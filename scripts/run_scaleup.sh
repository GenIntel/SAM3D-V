#!/usr/bin/env bash
#
# Runs the rows of the consistency tables on one sequence, then measures it.
# One after the other on one gpu: SAM3D per frame, the warm starts pose only, shape only and full
# (the full warm start is Lift4D's single view prior), and SAM 3D-V (the sculpting task) on the per
# frame run. Then the consistency reporter measures this sequence into its cache. With --tables in
# place of a sequence, the consistency reporter writes the final tables over every finished sequence.
# Writes one log per step under logs/scaleup/<dataset>/<sequence>/ and the sequence's five run ids
# to logs/scaleup/<dataset>/<sequence>.runs. A finished step leaves <log>.done beside its log and is
# kept when the command runs again, so an interrupted sequence continues at the step it stopped in.
# HEADS names the folder of the visibility heads, the released ones under weights/visibility_probe
# unless set, or a visibility_dense run with save: true.
#
# usage:
#   scripts/run_scaleup.sh co3d 373_41681_83189
#   HEADS=outputs/visibility_dense/<run> scripts/run_scaleup.sh dtc TeaPot_B00ESU7PFG_WhiteRoseFlowers_Lighting001_ring1
#   scripts/run_scaleup.sh co3d --tables

set -euo pipefail

DATASET=${1:?dataset, co3d or dtc}
SEQUENCE=${2:?sequence name, or --tables}

# dataset flags, frame step, heads
case "$DATASET" in
    co3d)
        ROOT=data/co3d_big
        DATA=(--set dataset.root_dir=$ROOT --set dataset.categories=null --set dataset.sequences=null)
        STRIDE=4
        ;;
    dtc)
        ROOT=data/dtc_prep
        DATA=(--set dataset.root_dir=$ROOT --set dataset.raw_dir=data/dtc
              --set dataset.categories=null --set inference.subset=test)
        STRIDE=1
        ;;
    *)
        echo "dataset must be co3d or dtc" >&2
        exit 1
        ;;
esac
FRAMES=(--set dataset.frame_stride=$STRIDE)

# let the allocator grow a segment instead of fragmenting
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# print lines as they happen
export PYTHONUNBUFFERED=1

# catch the wrong conda env
if ! command -v sam3dv >/dev/null; then
    echo "sam3dv is not on PATH, activate the sam3dv env first" >&2
    exit 1
fi

cd "$(dirname "$0")/.."
OUT=logs/scaleup/$DATASET
mkdir -p "$OUT"

# run a command into its log, once
step() {
    local log=$1
    shift
    if [ -f "$log.done" ]; then
        echo "=== $(date -u +%H:%M:%S) kept $log" >&2
        return
    fi
    echo "=== $(date -u +%H:%M:%S) $log" >&2
    if ! "$@" > "$log" 2>&1; then
        echo "failed, see $log" >&2
        exit 1
    fi
    touch "$log.done"
}

# the run id a log reported
run_id() {
    local found
    found=$(grep -oE "'run_id': '[^']*'|flip\.[a-z]+\.[0-9T]+Z-[0-9a-f]+\.json" "$1" | tail -1 \
        | grep -oE "[0-9]{8}T[0-9]{6}Z-[0-9a-f]{6}" || true)
    if [ -z "$found" ]; then
        echo "no run id in $1" >&2
        exit 1
    fi
    echo "$found"
}

# quoted id list from columns
id_list() {
    local ids
    ids=$(cut -d" " -f"$1" "$OUT"/*.runs | tr " " "\n" | sed 's/.*/"&"/' | paste -sd,)
    echo "[$ids]"
}

# final tables over finished sequences
if [ "$SEQUENCE" = "--tables" ]; then
    echo "$(ls "$OUT"/*.runs | wc -l) finished sequences"
    OMP_NUM_THREADS=1 sam3dv results consistency -c tasks/consistency "${DATA[@]}" \
        --set "tasks.consistency.runs=$(id_list 2)" \
        --set "tasks.consistency.read_runs=$(id_list 3-6)" \
        --set tasks.consistency.figures=false --set tasks.consistency.mosaics=false
    exit 0
fi

# catch a missing input before the gpu
HEADS=${HEADS:-weights/visibility_probe}
for stage in 1 2; do
    if [ ! -f "$HEADS/stage${stage}_context.pt" ]; then
        echo "no $HEADS/stage${stage}_context.pt, set HEADS to the heads folder" >&2
        exit 1
    fi
done
if ! ls "$ROOT"/meta/sequences/*/*/"$SEQUENCE".yaml >/dev/null 2>&1; then
    echo "no sequence $SEQUENCE under $ROOT/meta/sequences" >&2
    exit 1
fi

LOGS=$OUT/$SEQUENCE
mkdir -p "$LOGS"
PF=tasks.per_frame_reconstruction
WS=tasks.warm_start
SC=tasks.sculpting
CM=tasks.consistency

# 1 SAM3D per frame
step "$LOGS/1_sam3d.log" sam3dv infer -c tasks/sam3d_per_frame "${DATA[@]}" "${FRAMES[@]}" \
    --set "$PF.sequence=\"$SEQUENCE\"" \
    --set $PF.save.splat=false --set $PF.save.pointmap_colors=false \
    --set $PF.save.latent_stage1=false --set $PF.save.latent_stage2=false
SAM3D=$(run_id "$LOGS/1_sam3d.log")

# 2 to 4 warm starts
WARM=("${DATA[@]}" "${FRAMES[@]}" --set "$WS.sequence=\"$SEQUENCE\"" --set $WS.save.mesh=true
      --set $WS.flip_fix=true)
step "$LOGS/2_pose_only.log" sam3dv infer -c tasks/warm_start "${WARM[@]}" \
    --set $WS.mode=repaint --set "$WS.groups=[6drotation_normalized,translation,scale]"
POSE=$(run_id "$LOGS/2_pose_only.log")
step "$LOGS/3_shape_only.log" sam3dv infer -c tasks/warm_start "${WARM[@]}" \
    --set $WS.mode=repaint --set "$WS.groups=[shape]"
SHAPE=$(run_id "$LOGS/3_shape_only.log")
step "$LOGS/4_full.log" sam3dv infer -c tasks/warm_start "${WARM[@]}" \
    --set $WS.mode=sdedit \
    --set "$WS.groups=[shape,6drotation_normalized,translation,scale,translation_scale]"
FULL=$(run_id "$LOGS/4_full.log")

# 5 sculpting on the per frame run
step "$LOGS/5_ours.log" sam3dv infer -c tasks/sculpting "${DATA[@]}" "${FRAMES[@]}" \
    --set "$SC.sequence=\"$SEQUENCE\"" --set "$SC.raw_run=\"$SAM3D\"" \
    --set "$SC.seen.probe.heads=$HEADS"
OURS=$(run_id "$LOGS/5_ours.log")

# keep the five run ids
echo "$SEQUENCE $SAM3D $POSE $SHAPE $FULL $OURS" > "$OUT/$SEQUENCE.runs"

# measure this sequence into the cache
READ="[\"$POSE\",\"$SHAPE\",\"$FULL\",\"$OURS\"]"
step "$LOGS/6_measure.log" env OMP_NUM_THREADS=1 sam3dv results consistency -c tasks/consistency \
    "${DATA[@]}" --set "$CM.runs=[\"$SAM3D\"]" --set "$CM.read_runs=$READ" \
    --set $CM.figures=false --set $CM.mosaics=false --out-dir "$LOGS/report"
echo "=== $(date -u +%H:%M:%S) done $SEQUENCE"

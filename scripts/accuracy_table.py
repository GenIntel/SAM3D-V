"""Accuracy of every method on DTC, the right half of the paper's main table.

Three steps, run from the repository root after scripts/run_scaleup.sh finished its sequences:

    config   writes config/_table.yaml for the single object reporter from the .runs files of
             scripts/run_scaleup.sh and, optionally, lists of "<sequence> <run id>" lines naming
             the baselines' runs. `sam3dv results mv_sam3d -c _table` then measures one object
             per video for every method, and every frame of SAM3D.
    frames   measures every frame's object of the warm start and of SAM 3D-V, and every chunk of
             Stream3D, of one video, each with its own fitted placement. One json per video.
    summary  mean and standard deviation over the frames of every online row.

    python scripts/accuracy_table.py config logs/scaleup/dtc [baseline run lists ...]
    sam3dv results mv_sam3d -c _table
    python scripts/accuracy_table.py frames logs/scaleup/dtc <video index> outputs/frames
    python scripts/accuracy_table.py summary outputs/frames \
        data/dtc_prep/eval/mv_sam3d/measure_cache_table
"""

import csv
import functools
import json
import sys
from pathlib import Path
from statistics import mean, pstdev

CONFIG = Path("config/_table.yaml")
# measured columns: shape F-score and Chamfer on the whole surface, texture against the photos
COLUMNS = ["acc_whole_f_1", "acc_whole_chamfer", "tex_acc_psnr", "tex_acc_lpips"]
# position of each run in a .runs line, after the sequence name
SAM3D, WARM, OURS = 0, 3, 4
HEAD = """defaults:
  - tasks/mv_sam3d
  - datasets/dtc
  - _self_

inference:
  subset: test

dataset:
  categories: null
  sequences: null
  frame_stride: 1

tasks:
  mv_sam3d:
    report:
      baselines: [stream3d, reconviagen, v2m4]
      cache: measure_cache_table
      ours: [{ours}]
      runs: [{runs}]
"""


# sequence and run ids of each finished video
def finished(folder):
    return [path.read_text().split() for path in sorted(Path(folder).glob("*.runs"))]


# reporter config over all videos
def config(folder, lists):
    videos = finished(folder)
    runs = []
    for name in lists:
        runs += [line.split()[1] for line in Path(name).read_text().splitlines() if line.strip()]
    quoted = ", ".join(f'"{r}"' for r in runs)
    ours = ", ".join(f'"{v[1 + OURS]}"' for v in videos)
    CONFIG.write_text(HEAD.format(ours=ours, runs=quoted))
    print(f"wrote {CONFIG}: {len(videos)} videos, {len(runs)} baseline runs")


# every frame of one video
def frames(folder, index, out_dir):
    sys.path.insert(0, "src")
    import cli
    from lib import measurement as measure
    from lib import shape_score as score
    from lib import voxel as voxel_lib
    from lib.pose import frames_of
    from reporters import mv_sam3d as rep
    from reporters.sculpting import keys_of, subset_of, truth_of
    from reporters.warm_start import _category
    from tasks.visibility_labeling import VisibilityLabelingTask

    sequence, *runs = finished(folder)[int(index)]
    out = Path(out_dir) / f"{sequence}.json"
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    reporter = rep.MVSAM3DResults.from_config(cli._load_cfg(CONFIG.stem, None, None))
    reporter.name = "mv_sam3d"
    layout = reporter.layout
    raw_run, warm_run, ours_run = runs[SAM3D], runs[WARM], runs[OURS]
    ours_path = next(layout.eval_dir(rep.OURS).glob(f"{rep.OURS}.*.{ours_run}.json"))
    subset = subset_of(ours_path)
    category = _category(layout, subset, sequence)
    ours = json.loads(ours_path.read_text())["results"][0]
    ours_frames = frames_of({"results": [ours]}, sequence)
    names = [f["frame"] for f in ours_frames]
    record = layout.eval_dir(rep.BASELINE) / f"{rep.BASELINE}.{subset}.{raw_run}.json"
    raw = {f["frame"]: f for f in frames_of(json.loads(record.read_text()), sequence, "sam3d")}
    raw_folder = layout.eval_dir(rep.BASELINE) / raw_run / "sam3d" / sequence
    first = keys_of(raw_folder, [raw[names[0]]])[0]
    rows, sources = {}, {}

    # every frame of a per frame record
    def add(method, run, method_frames, where):
        for frame, keys in zip(method_frames, keys_of(where, method_frames)):
            name = f"{method} {frame['frame']}"
            rows[name], sources[name] = rep._row(frame, keys, where / frame["frame"]), run

    record = layout.eval_dir("warm_start") / f"warm_start.{subset}.{warm_run}.json"
    warm = {f["frame"]: f for f in frames_of(json.loads(record.read_text()), sequence)}
    add(
        "warm_start",
        warm_run,
        [warm[n] for n in names],
        layout.eval_dir("warm_start") / warm_run / "sam3d" / sequence,
    )
    add(
        "sam3dv",
        ours_run,
        ours_frames,
        layout.eval_dir(rep.OURS) / ours_run / ours["method"] / sequence,
    )
    # every chunk of the latest Stream3D run of the video
    for path in sorted(layout.eval_dir("stream3d").glob("stream3d.*.json"))[::-1]:
        result = json.loads(path.read_text())["results"][0]
        if result.get("sequence") != sequence:
            continue
        run = path.stem.split(".")[-1]
        for chunk in result["chunks"]:
            where = layout.eval_dir("stream3d") / run / sequence / "chunks" / chunk["chunk"]
            keys = voxel_lib.keys(voxel_lib.load(where, "processed"))
            keys = voxel_lib.restore(keys, chunk["downsample_factor"])
            name = f"stream3d {chunk['chunk']}"
            rows[name], sources[name] = rep._row(chunk, keys, where), run
        break

    truth = truth_of(layout, reporter.raw_dir, subset, category, sequence)
    median = measure.cloud_ratio(first, truth) > score.CLOUD_RATIO
    signature = [names, truth.cell, len(truth.points), int(truth.seen.sum())]
    signature += ["median start"] if median else []
    metas = VisibilityLabelingTask._get_frames_meta(layout, subset, sequence)[1]
    views = functools.cache(
        lambda: measure.photo_views(layout, [metas[n] for n in names], reporter.mask)
    )
    video = {
        "sequence": sequence,
        "region": measure.main_region(truth.regions),
        "truth": truth,
        "median": median,
        "signature": signature,
        "views": views,
    }
    measured = reporter._measure(rows, sources, 1, video)
    values = {name: rep._at(series, 0) for name, series in measured.items()}
    out.write_text(json.dumps({"sequence": sequence, "values": values}))
    print(sequence, len(rows), "objects measured")


# mean and deviation per online row
def summary(frames_dir, cache_dir):
    values, videos = {}, set()
    for path in sorted(Path(frames_dir).glob("*.json")):
        got = json.loads(path.read_text())
        videos.add(got["sequence"])
        for name, row in got["values"].items():
            values.setdefault(name.split()[0], []).append(row)
    # SAM3D's frames, measured by the reporter
    for path in Path(cache_dir).glob("*.sam3d_alone.json"):
        if path.name.split(".")[1] not in videos:
            continue
        series = json.loads(path.read_text())["series"]
        for i in range(len(series[COLUMNS[0]])):
            values.setdefault("sam3d", []).append({c: series[c][i] for c in COLUMNS})
    table = [["row", "objects", *[f"{c}_{s}" for c in COLUMNS for s in ("mean", "std")]]]
    for name, rows in sorted(values.items()):
        cells = []
        for column in COLUMNS:
            kept = [r[column] for r in rows if r[column] is not None and r[column] == r[column]]
            cells += [mean(kept), pstdev(kept)]
        table.append([name, len(rows), *[f"{x:.4f}" for x in cells]])
    print(len(videos), "videos")
    csv.writer(sys.stdout).writerows(table)


if __name__ == "__main__":
    step, *args = sys.argv[1:]
    if step == "config":
        config(args[0], args[1:])
    elif step == "frames":
        frames(*args)
    elif step == "summary":
        summary(*args)
    else:
        raise SystemExit(__doc__)

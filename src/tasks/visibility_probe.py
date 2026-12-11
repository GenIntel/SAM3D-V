"""
Linear probes of where SAM3D holds visibility, per stage, block and flow time.

Reads visibility capture runs and rebuilds, from each frame's saved condition input and the model's
own weights, what every captured token reads from the image and where it looks. Fits one logistic
probe per stage, block, time and readout, the state, the read and the look, on each token's share
of seen cells, for the fitted and the own pose labels, and scores it by AUC on the pure seen and
pure hidden tokens of the test sequences. Controls: a probe on the token's grid position and the
own pose ray cast as a score of the fitted labels. Writes the record under eval and one heatmap per
label variant under out_dir.

    sam3dv infer -c tasks/visibility_probe
"""

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from core.base_task import TASKS, BaseTask
from core.config_utils import section
from core.errors import ConfigError
from core.layout import Layout
from lib import visibility_labeling as vis
from lib import visibility_probe as vp
from lib import voxel as voxel_lib
from lib.record import record_path
from lib.sam3d import stream_layout
from tasks.visibility_labeling import VisibilityLabelingTask

# label variants
VARIANTS = ("fitted", "sam3d_pose")
# readouts of a token
READOUTS = ("state", "read", "look")
# grid side per stage
SIDES = {1: voxel_lib.TOKENS, 2: voxel_lib.GRID // 2}
# heatmap colour range
_AUC_RANGE = (0.5, 1.0)
# heatmap figure size, inches
_FIGURE_SIZE = (12, 14)
# heatmap resolution
_DPI = 120
# cell value font size
_FONT = 6


# empty score grids
def _grids(blocks, times):
    return {
        v: {s: {r: [[None] * len(times) for _ in blocks] for r in READOUTS} for s in SIDES}
        for v in VARIANTS
    }


# targets per token
def token_targets(tokens, saved, side):
    seen, hidden = vis.token_counts(saved["cells"], saved["cell_labels"], side)
    seen, hidden = seen[tokens], hidden[tokens]
    labelled = seen + hidden
    share = np.where(labelled > 0, seen / np.maximum(labelled, 1), np.nan)
    classes = vis.token_classes(seen, hidden)
    pure = np.where(classes == vis.PURE_SEEN, 1, np.where(classes == vis.PURE_HIDDEN, 0, -1))
    return share, pure


# one labeling run of a per frame run, pinned to run_id when given
def labeling_run(layout, source_run, ray_cast, run_id=None):
    found = []
    for path in (layout.root / layout.eval_dirname / "visibility_labeling").glob("*.json"):
        payload = json.loads(path.read_text())
        if payload["source_run"] != source_run or payload.get("ray_cast") != ray_cast:
            continue
        if run_id is None or payload["run_id"] == run_id:
            found.append(payload)
    if len(found) != 1:
        raise ConfigError(f"run {source_run!r} needs one {ray_cast} labeling, found {len(found)}")
    return found[0]


def probe_frames(layout, subset, captures, test_sequences):
    """Kept frames of the capture runs with their files, split and fitted labeling row, and the
    block and time grid per stage."""
    test = set(test_sequences)
    frames, grids = [], []
    for capture in captures:
        payload = json.loads(record_path(layout, subset, capture).read_text())
        sequence, source = payload["sequence"], payload["source_run"]
        # fitted labels from the run the capture picked from
        runs = [
            labeling_run(layout, source, variant, payload["label_run"] if i == 0 else None)
            for i, variant in enumerate(VARIANTS)
        ]
        labels = {
            variant: record_path(layout, subset, r["run_id"]).parent / r["run_id"] / sequence
            for variant, r in zip(VARIANTS, runs)
        }
        _, folder = VisibilityLabelingTask._get_records(layout, subset, source, sequence)
        split = "test" if sequence in test else "train"
        for row in runs[0]["frames"]:
            if row["kept"]:
                name = row["frame"]
                frames.append(
                    {
                        "split": split,
                        "sequence": sequence,
                        "category": Path(payload["out_dir"]).parts[-2],
                        "row": row,
                        "capture": Path(payload["out_dir"]) / f"{name}.npz",
                        "condition": folder / name / "condition_input.npz",
                        "labels": {v: f / name / "visibility.npz" for v, f in labels.items()},
                    }
                )
        grids.append({stage: payload[f"attention_stage{stage}"] for stage in SIDES})
    if any(g != grids[0] for g in grids):
        raise ConfigError("captures were made over different blocks or times")
    return frames, grids[0]


# a block's cross attention
def cross_attention(pipeline, stage, block):
    if stage == 1:
        backbone = pipeline.models["ss_generator"].reverse_fn.backbone
        return backbone.blocks[block].cross_attn[backbone.latent_names[0]]
    return pipeline.models["slat_generator"].reverse_fn.backbone.blocks[block].cross_attn


def image_tokens(pipeline, stage, condition):
    """A frame's image tokens for one stage, rebuilt by SAM3D's embedder, and their geometry."""
    if stage == 1:
        embedder = pipeline.condition_embedders["ss_condition_embedder"]
        mapping = pipeline.ss_condition_input_mapping
        backbone = pipeline.models["ss_generator"].reverse_fn.backbone
        entries = condition
    else:
        embedder = pipeline.condition_embedders["slat_condition_embedder"]
        mapping = pipeline.slat_condition_input_mapping
        backbone = pipeline.models["slat_generator"].reverse_fn.backbone
        entries = {name: v for name, v in condition.items() if "pointmap" not in name}
    args, _ = pipeline.get_condition_input(embedder, entries, mapping)
    context = args[0][0].to(backbone.dtype).float()
    return context, vp.geometry(stream_layout(embedder), condition)


# state and read projections per stage
def projections(pipeline, blocks, dims, seed):
    stream = torch.Generator().manual_seed(int(seed))
    out = {}
    for stage in SIDES:
        width = cross_attention(pipeline, stage, blocks[0]).channels
        out[stage] = (torch.randn(width, dims, generator=stream) / dims**0.5).cuda()
    return out


@TASKS.register("visibility_probe")
class VisibilityProbeTask(BaseTask):
    """Fits and scores the visibility probes over visibility capture runs."""

    # Get token targets per stage
    @staticmethod
    def _tokens(frames):
        out = {}
        for stage, side in SIDES.items():
            rows = {"split": [], "position": []}
            rows.update({f"{kind}_{v}": [] for kind in ("share", "pure") for v in VARIANTS})
            for frame in frames:
                tokens = np.load(frame["capture"])[f"stage{stage}_tokens"]
                for variant in VARIANTS:
                    share, pure = token_targets(tokens, np.load(frame["labels"][variant]), side)
                    rows[f"share_{variant}"].append(share)
                    rows[f"pure_{variant}"].append(pure)
                rows["split"].append(np.full(len(tokens), frame["split"]))
                rows["position"].append(np.stack(np.unravel_index(tokens, (side,) * 3), 1) / side)
            out[stage] = {key: np.concatenate(value) for key, value in rows.items()}
        return out

    # Get readouts at one time
    def _readouts(self, pipeline, frames, stage, time, blocks, projection):
        prefix = "stage1_shape." if stage == 1 else "stage2_"
        out = {name: [[] for _ in blocks] for name in READOUTS}
        for frame in frames:
            captured = np.load(frame["capture"])
            saved = np.load(frame["condition"])
            condition = {name: torch.from_numpy(saved[name]).cuda() for name in saved.files}
            with torch.no_grad():
                context, streams = image_tokens(pipeline, stage, condition)
                for i, block in enumerate(blocks):
                    query = torch.from_numpy(captured[f"{prefix}b{block}_t{time}"]).cuda().float()
                    module = cross_attention(pipeline, stage, block)
                    read, look = vp.read_look(module, query, context, streams)
                    out["state"][i].append((query @ projection).half().cpu().numpy())
                    out["read"][i].append((read @ projection).half().cpu().numpy())
                    out["look"][i].append(look.half().cpu().numpy())
        return {name: [np.concatenate(rows) for rows in value] for name, value in out.items()}

    # Get a probe's test AUC
    @staticmethod
    def _score(x, tokens, variant, strength):
        share, pure, split = tokens[f"share_{variant}"], tokens[f"pure_{variant}"], tokens["split"]
        labelled = ~np.isnan(share)
        x = np.nan_to_num(x.astype(np.float32))
        train, test = labelled & (split == "train"), labelled & (split == "test")
        model = vp.fit(x[train], share[train], strength)
        return vp.auc(vp.predict(model, x[test]), pure[test])

    # Draw one variant's heatmaps
    @staticmethod
    def _figure(path, scores, times, blocks, variant, controls):
        figure, axes = plt.subplots(len(SIDES), len(READOUTS), figsize=_FIGURE_SIZE, squeeze=False)
        for row, stage in enumerate(SIDES):
            for column, readout in enumerate(READOUTS):
                grid = np.array(scores[variant][stage][readout], dtype=float)
                axis = axes[row, column]
                image = axis.imshow(
                    grid, vmin=_AUC_RANGE[0], vmax=_AUC_RANGE[1], cmap="viridis", aspect="auto"
                )
                for (b, t), value in np.ndenumerate(grid):
                    axis.text(
                        t,
                        b,
                        f"{value:.2f}",
                        ha="center",
                        va="center",
                        fontsize=_FONT,
                        color="white",
                    )
                axis.set_xticks(range(len(times)), [f"{t:g}" for t in times])
                axis.set_yticks(range(len(blocks)), blocks)
                axis.set_xlabel("flow time")
                axis.set_ylabel("block")
                axis.set_title(f"stage {stage}, {readout}")
            figure.colorbar(image, ax=axes[row].tolist(), label="test AUC")
        text = "; ".join(
            f"stage {s}: " + ", ".join(f"{name} {value:.2f}" for name, value in c.items())
            for s, c in controls[variant].items()
        )
        figure.suptitle(f"visibility probe, {variant} labels\ncontrols {text}")
        figure.savefig(path, dpi=_DPI)
        plt.close(figure)

    def run(self, cfg, **kwargs):
        # Read config parameters
        options = section(cfg, "tasks", self.name)
        subset = kwargs.get("subset") or options.get("subset")
        strength = float(options["strength"])
        dims = int(options["dims"])
        layout = Layout.from_config(cfg)

        # Get frames, grid and targets
        frames, grid = probe_frames(layout, subset, options["captures"], options["test_sequences"])
        for split in ("train", "test"):
            if not any(f["split"] == split for f in frames):
                raise ConfigError(f"no captured sequence to {split} on")
        if grid[1] != grid[2]:
            raise ConfigError("the probe draws one block and time grid for both stages")
        blocks, times = grid[1]["blocks"], grid[1]["times"]
        tokens = self._tokens(frames)

        # Load pipeline, seed and projections
        method = self.resolve_methods(cfg, default=("sam3d",))[0]
        pipeline = method.load()
        projection = projections(pipeline, blocks, dims, method.run_args["seed"])

        # Score every place
        scores = _grids(blocks, times)
        for stage in SIDES:
            for t, time in enumerate(times):
                readouts = self._readouts(pipeline, frames, stage, time, blocks, projection[stage])
                for name, per_block in readouts.items():
                    for b, x in enumerate(per_block):
                        for variant in VARIANTS:
                            auc = self._score(x, tokens[stage], variant, strength)
                            scores[variant][stage][name][b][t] = auc
                print(f"stage {stage}, time {time}: scored")

        # Score the controls
        controls = {v: {} for v in VARIANTS}
        for variant in VARIANTS:
            for stage, t in tokens.items():
                controls[variant][stage] = {
                    "position": self._score(t["position"], t, variant, strength)
                }
        for stage, t in tokens.items():
            test = (t["split"] == "test") & ~np.isnan(t["share_sam3d_pose"])
            controls["fitted"][stage]["pose ray cast"] = vp.auc(
                t["share_sam3d_pose"][test], t["pure_fitted"][test]
            )

        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
        out_dir = Path(options["out_dir"]) / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        for variant in VARIANTS:
            path = out_dir / f"heatmap_{variant}.png"
            self._figure(path, scores, times, blocks, variant, controls)

        counts = {
            s: {split: int((t["split"] == split).sum()) for split in ("train", "test")}
            for s, t in tokens.items()
        }
        payload = {
            "captures": list(options["captures"]),
            "test_sequences": list(options["test_sequences"]),
            "blocks": list(blocks),
            "times": list(times),
            "dims": dims,
            "tokens": counts,
            "auc": scores,
            "strength": strength,
            "controls": controls,
            "out_dir": str(out_dir),
        }
        self.write_record(cfg, payload, subset=subset, run_id=run_id)
        return f"run {run_id}, heatmaps in {out_dir}"

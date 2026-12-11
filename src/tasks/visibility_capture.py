"""
What SAM3D holds about picked tokens of one recorded sequence, at every block, time and stage.

Reads a per frame run that saved its latents and condition input, picks tokens per stage and
frame, at random or balanced over pure seen, mixed and pure hidden from a labeling run of the same
per frame run, or takes the picks of an earlier capture run, or every occupied token. Then either
runs the method's attention capture over the saved latent, one extra pass per flow time, or runs
SAM3D's normal sampling again on the frame with the recorded seed and keeps the queries at chosen
sampling steps, checking the cells it regenerates against the recorded run. Writes one file per
frame under out_dir, the record under eval.

    sam3dv infer -c tasks/visibility_capture
"""

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from core.base_task import TASKS, BaseTask
from core.config_utils import section
from core.errors import ConfigError
from core.layout import Layout
from lib import visibility_labeling as vis
from lib import voxel as voxel_lib
from lib.record import record_path
from lib.sam3d import SamplingCapture, capture_stage1, capture_stage2, stream_layout
from tasks.visibility_labeling import VisibilityLabelingTask

# token classes from labels
_CLASSES = ("pure_seen", "mixed", "pure_hidden")
# grid side per stage
_SIDES = {1: voxel_lib.TOKENS, 2: voxel_lib.GRID // 2}


# occupied tokens in raster order
def _units(cells, side):
    return np.unique(np.ravel_multi_index((cells // (voxel_lib.GRID // side)).T, (side,) * 3))


# pick tokens, balanced when classed
def _pick(units, classes, count, rng):
    if classes is None:
        return np.sort(rng.choice(units, min(count, len(units)), replace=False))
    groups = [rng.permutation(np.flatnonzero(classes == c)) for c in range(len(_CLASSES))]
    share = count // len(groups)
    taken = [g[:share] for g in groups]
    # fill short classes from others
    rest = rng.permutation(np.concatenate([g[share:] for g in groups]))
    missing = count - sum(len(t) for t in taken)
    return np.sort(units[np.concatenate([*taken, rest[:missing]])])


# capture tensors as arrays
def _numpy(tensors, prefix=""):
    return {f"{prefix}{name}": value.numpy() for name, value in tensors.items()}


# raster index of 32^3 cells
def _raster(cells, side):
    return np.ravel_multi_index(np.asarray(cells, np.int64).T, (side,) * 3)


@TASKS.register("visibility_capture")
class VisibilityCaptureTask(BaseTask):
    """Captures the picked tokens on every frame of one recorded sequence."""

    # Get the checked label folder and labeled frames
    @staticmethod
    def _label_folder(layout, subset, label_run, run, sequence):
        path = record_path(layout, subset, label_run)
        with open(path) as handle:
            payload = json.load(handle)
        if payload["source_run"] != run:
            source = payload["source_run"]
            raise ConfigError(f"label run {label_run!r} labels run {source!r}, not {run!r}")
        return path.parent / label_run / sequence, {row["frame"] for row in payload["frames"]}

    # Load latents and condition input
    @staticmethod
    def _load_frame(folder, device):
        if not (folder / "condition_input.npz").is_file():
            raise ConfigError(
                f"no condition_input.npz in {folder}, record with save.condition_input"
            )
        stage1 = np.load(folder / "latent_stage1.npz")
        stage2 = np.load(folder / "latent_stage2.npz")
        saved = np.load(folder / "condition_input.npz")
        condition = {name: torch.from_numpy(saved[name]).to(device) for name in saved.files}
        ss = {
            "input": condition,
            "latents": {name: torch.from_numpy(stage1[name]).to(device) for name in stage1.files},
        }
        slat = {
            "input": {name: v for name, v in condition.items() if "pointmap" not in name},
            "coords": torch.from_numpy(stage2["coords"]).to(device),
            "feats": torch.from_numpy(stage2["feats"]).to(device),
        }
        return ss, slat

    def run(self, cfg, **kwargs):
        # Read config parameters
        options = section(cfg, "tasks", self.name)
        subset = kwargs.get("subset") or options.get("subset")
        run = options["run"]
        sequence = str(options["sequence"])
        mode = options["label_mode"]
        if mode not in ("random", "balanced"):
            raise ConfigError(f"label_mode {mode!r} is neither 'random' nor 'balanced'")
        count = int(options["tokens"])
        features = options["features"]
        if features not in ("capture", "sampling"):
            raise ConfigError(f"features {features!r} is neither 'capture' nor 'sampling'")
        picks_from, dense = options["picks_from"], bool(options["dense"])
        layout = Layout.from_config(cfg)

        # Get frames, category and labels
        records, folder = VisibilityLabelingTask._get_records(layout, subset, run, sequence)
        category, _ = VisibilityLabelingTask._get_frames_meta(layout, subset, sequence)
        labels = None
        if mode == "balanced":
            labels, labeled = self._label_folder(
                layout, subset, options["label_run"], run, sequence
            )
            # only frames the labeling labeled
            records = [r for r in records if r["frame"] in labeled]

        # Get earlier picks
        earlier = None
        if picks_from:
            payload = json.loads(record_path(layout, subset, picks_from).read_text())
            if payload["source_run"] != run:
                raise ConfigError(f"picks of {picks_from!r} were made on another per frame run")
            earlier = Path(payload["out_dir"])
            records = [r for r in records if (earlier / f"{r['frame']}.npz").is_file()]

        # Load pipeline, seed and the sampling hooks
        method = self.resolve_methods(cfg, default=("sam3d",))[0]
        pipeline = method.load()
        seed = int(method.run_args["seed"])
        rng = np.random.default_rng(seed)
        samples, hooks = {}, None
        if features == "sampling":
            grid = {int(k[-1]): v for k, v in dict(options["sampling"]).items()}
            hooks = SamplingCapture(pipeline, grid)
            method.stage1_args, method.stage2_args = {}, {}
            dataset = self.build_dataset(
                cfg, subset=subset, methods=[method], sequences=(sequence,)
            )
            wanted = {r["frame"] for r in records}
            samples = {
                s.get("name"): s
                for s in dataset
                if s.get("sequence") == sequence and s.get("name") in wanted
            }

        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
        out_dir = Path(options["out_dir"]) / run_id / category / sequence
        out_dir.mkdir(parents=True, exist_ok=True)

        # Capture every frame
        rows, streams = [], {}
        for record in records:
            name = record["frame"]
            ss, slat = self._load_frame(folder / name, pipeline.device)
            cells = slat["coords"][:, 1:].cpu().numpy().astype(np.int64)
            row = {"frame": name}
            picked = {}
            for stage, side in _SIDES.items():
                units = _units(cells, side)
                if dense:
                    picked[stage] = None
                    continue
                if earlier is not None:
                    picked[stage] = np.load(earlier / f"{name}.npz")[f"stage{stage}_tokens"]
                    continue
                if labels is None:
                    picked[stage] = _pick(units, None, count, rng)
                    continue
                saved = np.load(labels / name / "visibility.npz")
                seen, hidden = vis.token_counts(saved["cells"], saved["cell_labels"], side)
                classes = vis.token_classes(seen[units], hidden[units])
                picked[stage] = _pick(units[classes >= 0], classes[classes >= 0], count, rng)
                kinds = classes[np.searchsorted(units, picked[stage])]
                for c, kind in enumerate(_CLASSES):
                    row[f"stage{stage}_{kind}"] = int((classes == c).sum())
                    row[f"stage{stage}_picked_{kind}"] = int((kinds == c).sum())

            device = pipeline.device
            rows_1 = None if picked[1] is None else torch.as_tensor(picked[1], device=device)
            cells_2 = None
            if picked[2] is not None:
                cells_2 = np.stack(np.unravel_index(picked[2], (_SIDES[2],) * 3), axis=1)
                cells_2 = torch.as_tensor(cells_2, dtype=torch.int32, device=device)
            if features == "capture":
                one = capture_stage1(pipeline, ss, seed=seed, rows=rows_1, **method.stage1_args)
                two = capture_stage2(pipeline, slat, seed=seed, cells=cells_2, **method.stage2_args)
                kept = {1: one, 2: two}
                grids = {s: dict(getattr(method, f"stage{s}_args")) for s in _SIDES}
                streams = {"stage1": one["layout"], "stage2": two["layout"]}
            else:
                hooks.attach(rows={1: rows_1}, cells={2: cells_2})
                output = method.predict_object(samples[name])
                kept = hooks.detach()
                grids = {
                    s: {"blocks": hooks.grid[s]["blocks"], "times": kept[s]["times"]}
                    for s in _SIDES
                }
                again = method.slat["coords"][:, 1:].cpu().numpy().astype(np.int64)
                old, new = set(map(tuple, cells)), set(map(tuple, again))
                row.update(
                    cells_recorded=len(old), cells_sampled=len(new), cells_shared=len(old & new)
                )
                streams = {
                    f"stage{s}": stream_layout(pipeline.condition_embedders[e])
                    for s, e in ((1, "ss_condition_embedder"), (2, "slat_condition_embedder"))
                }
                if dense:
                    tokens_1 = _units(again, _SIDES[1])
                    kept[1]["inputs"] = {k: v[tokens_1] for k, v in kept[1]["inputs"].items()}
                    picked[1] = tokens_1
                    picked[2] = _raster(kept[2]["coords"].numpy(), _SIDES[2])
                del output
            np.savez(
                out_dir / f"{name}.npz",
                stage1_tokens=picked[1],
                stage2_tokens=picked[2],
                stage2_coords=np.asarray(kept[2]["coords"]),
                **_numpy(
                    kept[1]["inputs"], "stage1_shape." if features == "sampling" else "stage1_"
                ),
                **_numpy(kept[2]["inputs"], "stage2_"),
            )
            print(
                f"{name}  stage 1 {len(picked[1])} tokens, stage 2 {len(picked[2])} tokens"
                + (
                    f", cells shared {row['cells_shared']} of {row['cells_recorded']}"
                    if features == "sampling"
                    else ""
                )
            )
            rows.append(row)

        payload = {
            "sequence": sequence,
            "source_run": run,
            "label_mode": mode,
            "label_run": options["label_run"] if labels is not None else None,
            "features": features,
            "picks_from": picks_from or None,
            "dense": dense,
            "attention_stage1": grids[1],
            "attention_stage2": grids[2],
            "streams": streams,
            "out_dir": str(out_dir),
            "frames": rows,
        }
        self.write_record(cfg, payload, subset=subset, run_id=run_id)
        return f"run {run_id}, {len(rows)} frames captured"

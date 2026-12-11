"""
Online visibility: SAM3D's own sampling run returns the visibility of every token it produced.

The visibility head loads heads a visibility dense run saved, attaches sampling hooks at their
places, and after the run scores every occupied stage 1 token and every stage 2 cell. The task runs
it over the frames of one recorded sequence, times every frame with and without the head, scores
the predictions against the fitted labels, and compares them with the dense run's offline scores.

    sam3dv infer -c tasks/visibility_online
"""

import json
import time
import types
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from core.base_task import TASKS, BaseTask
from core.config_utils import section
from core.errors import ConfigError
from core.layout import Layout
from lib import visibility_dense as vd
from lib import visibility_probe as vp
from lib.record import record_path
from lib.sam3d import SamplingCapture, step_name, step_times
from tasks.visibility_capture import _raster, _units
from tasks.visibility_labeling import VisibilityLabelingTask
from tasks.visibility_probe import SIDES, projections, token_targets

# flow time match tolerance
_TOLERANCE = 1e-3


# a saved head and its model
def _load(folder, stage, kind):
    path = Path(folder) / f"stage{stage}_{kind}.pt"
    if not path.is_file():
        raise ConfigError(f"no saved {kind} head for stage {stage} in {folder}")
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if any(readout != "state" for _, _, readout in saved["groups"]):
        raise ConfigError(f"{path} reads more than the state, which the online head does not")
    model = vd.build(kind, saved["width"], saved["head"], saved["parent_width"])
    model.load_state_dict(saved["state_dict"])
    saved["model"] = model.cuda().eval()
    return saved


class VisibilityHead:
    """Visibility of every stage 1 token and stage 2 cell, read during SAM3D's own sampling."""

    def __init__(self, pipeline, folder, kinds, seed):
        self.pipeline = pipeline
        self.heads = {stage: _load(folder, stage, kind) for stage, kind in kinds.items()}
        # the joint stage 2 head reads its stage 1 parent head
        self.parent = None
        if self.heads[2]["kind"] == "joint":
            self.parent = _load(folder, 1, self.heads[2]["parent_head"])
        used = {1: [self.heads[1]] + ([self.parent] if self.parent else []), 2: [self.heads[2]]}

        # sampling steps and blocks the heads read
        grid, self.keys = {}, {}
        for stage, heads in used.items():
            times = step_times(pipeline, stage)
            steps, blocks = set(), set()
            for head in heads:
                for block, t, _ in head["groups"]:
                    step = int(np.abs(times - float(t)).argmin())
                    if abs(times[step] - float(t)) > _TOLERANCE:
                        raise ConfigError(f"flow time {t} is not a step of stage {stage}")
                    steps.add(step)
                    blocks.add(int(block))
                    self.keys[(stage, int(block), float(t))] = f"b{block}_{step_name(times[step])}"
            grid[stage] = {"blocks": sorted(blocks), "steps": sorted(steps)}
        self.capture = SamplingCapture(pipeline, grid)
        dims = {head["dims"] for heads in used.values() for head in heads}
        if len(dims) != 1:
            raise ConfigError(f"the heads were trained on different projection sizes {dims}")
        self.projection = projections(pipeline, grid[1]["blocks"], dims.pop(), seed)

    # standardised features of a head's groups
    def _features(self, head, kept, stage, rows=None):
        parts = []
        for block, t, _ in head["groups"]:
            query = kept[stage]["inputs"][self.keys[(stage, int(block), float(t))]]
            query = query if rows is None else query[rows]
            parts.append(query.cuda().float() @ self.projection[stage])
        x = torch.cat(parts, 1)
        return vd.standardise(x, head["mean"].cuda(), head["std"].cuda())

    # raw logits of a head over one frame
    @staticmethod
    def _logits(head, x, tokens, side, parent=None):
        position = np.stack(np.unravel_index(tokens, (side,) * 3), 1) / side
        batch = {
            "x": x[None],
            "position": torch.as_tensor(position, dtype=torch.float32, device="cuda")[None],
            "pad": torch.zeros(1, len(tokens), dtype=torch.bool, device="cuda"),
        }
        if parent is not None:
            batch["parent"] = parent.cuda()[None]
        with torch.no_grad():
            return head["model"](batch)[0]

    def attach(self):
        self.capture.attach()

    # flow time after which stage 2 is readable
    @property
    def stage2_after(self):
        return max(float(t) for _, t, _ in self.heads[2]["groups"])

    def stage2_now(self):
        """Stage 2 cells on the 32^3 grid and their visibility, from the steps captured so far."""
        if self.parent is not None:
            raise ConfigError("a joint stage 2 head needs stage 1, read it after the run")
        kept = self.capture.kept[2]
        inputs = {2: {"inputs": {k: v for k, v in kept.items() if k != "coords"}}}
        tokens = _raster(np.asarray(kept["coords"]), SIDES[2])
        x = self._features(self.heads[2], inputs, 2)
        logits = self._logits(self.heads[2], x, tokens, SIDES[2]).float().cpu().numpy()
        return tokens, 1 / (1 + np.exp(-logits / self.heads[2]["temperature"]))

    def detach(self, cells):
        """Visibility per stage after the run: the tokens, stage 2 cells and seen probabilities.

        `cells` are the run's occupied cells on the 64^3 grid, as SAM3D returns them.
        """
        kept = self.capture.detach()
        out = {}

        # stage 1, the occupied tokens only
        tokens_1 = _units(cells, SIDES[1])
        rows = torch.as_tensor(tokens_1)
        x_1 = self._features(self.heads[1], kept, 1, rows)
        logits_1 = self._logits(self.heads[1], x_1, tokens_1, SIDES[1])
        out[1] = {"tokens": tokens_1, "logits": logits_1}

        # stage 2, every cell, with its stage 1 parent when joint
        coords = np.asarray(kept[2]["coords"])
        tokens_2 = _raster(coords, SIDES[2])
        x_2 = self._features(self.heads[2], kept, 2)
        parent = None
        if self.parent is not None:
            x_p = self._features(self.parent, kept, 1, rows)
            scores = self._logits(self.parent, x_p, tokens_1, SIDES[1])
            features = torch.cat([scores[:, None], x_p], 1).cpu().numpy()
            frame = types.SimpleNamespace
            parent = vd.parents(
                frame(tokens={"frame": np.zeros(len(tokens_2), int), "token": tokens_2}),
                frame(tokens={"frame": np.zeros(len(tokens_1), int), "token": tokens_1}),
                features,
            )
        logits_2 = self._logits(self.heads[2], x_2, tokens_2, SIDES[2], parent)
        out[2] = {"tokens": tokens_2, "cells": coords, "logits": logits_2}

        for stage, result in out.items():
            scale = self.heads[stage]["temperature"]
            result["logits"] = result["logits"].float().cpu().numpy()
            result["visibility"] = 1 / (1 + np.exp(-result["logits"] / scale))
        return out


@TASKS.register("visibility_online")
class VisibilityOnlineTask(BaseTask):
    """Runs the online visibility head over one recorded sequence, timed and scored."""

    def run(self, cfg, **kwargs):
        # Read config parameters
        options = section(cfg, "tasks", self.name)
        subset = kwargs.get("subset") or options.get("subset")
        run, sequence = options["run"], str(options["sequence"])
        kinds = {int(k[-1]): str(v) for k, v in dict(options["heads"]).items()}
        layout = Layout.from_config(cfg)
        dense = json.loads(record_path(layout, subset, options["dense"]).read_text())

        # Get frames and their fitted labels
        records, _ = VisibilityLabelingTask._get_records(layout, subset, run, sequence)
        labeling = json.loads(record_path(layout, subset, options["label_run"]).read_text())
        if labeling["source_run"] != run:
            raise ConfigError(f"labeling {options['label_run']!r} labels another per frame run")
        labels = record_path(layout, subset, options["label_run"]).parent / labeling["run_id"]
        kept = {row["frame"] for row in labeling["frames"] if row["kept"]}
        records = [r for r in records if r["frame"] in kept]
        if int(options["frames"]):
            records = records[: int(options["frames"])]

        # Load pipeline, dataset and the head
        method = self.resolve_methods(cfg, default=("sam3d",))[0]
        pipeline = method.load()
        method.stage1_args, method.stage2_args = {}, {}
        dataset = self.build_dataset(cfg, subset=subset, methods=[method], sequences=(sequence,))
        wanted = {r["frame"] for r in records}
        samples = {
            s.get("name"): s
            for s in dataset
            if s.get("sequence") == sequence and s.get("name") in wanted
        }
        head = VisibilityHead(pipeline, dense["out_dir"], kinds, method.run_args["seed"])

        # Run every frame plainly and with the head
        rows, scored = [], {stage: {"logits": [], "share": [], "pure": []} for stage in SIDES}
        for record in records:
            name = record["frame"]
            row = {"frame": name}
            if options["timing"]:
                torch.cuda.synchronize()
                start = time.perf_counter()
                plain = method.predict_object(samples[name])
                torch.cuda.synchronize()
                row["plain_s"] = time.perf_counter() - start
                del plain
            torch.cuda.synchronize()
            start = time.perf_counter()
            head.attach()
            output = method.predict_object(samples[name])
            cells = method.slat["coords"][:, 1:].cpu().numpy().astype(np.int64)
            middle = time.perf_counter()
            result = head.detach(cells)
            torch.cuda.synchronize()
            end = time.perf_counter()
            row.update(with_head_s=end - start, head_s=end - middle)
            del output

            # Score against the fitted labels
            saved = np.load(labels / sequence / name / "visibility.npz")
            for stage, side in SIDES.items():
                share, pure = token_targets(result[stage]["tokens"], saved, side)
                scored[stage]["logits"].append(result[stage]["logits"])
                scored[stage]["share"].append(share)
                scored[stage]["pure"].append(pure)
                row[f"stage{stage}_tokens"] = int(len(result[stage]["tokens"]))
            rows.append(row)
            print(
                f"{name}  stage 1 {row['stage1_tokens']} tokens, stage 2 {row['stage2_tokens']}"
                f" cells, head {row['head_s']:.2f} s"
                + (f", plain {row['plain_s']:.2f} s" if "plain_s" in row else "")
            )

        # Summarise scores and times
        summary = {}
        for stage in SIDES:
            logits = np.concatenate(scored[stage]["logits"])
            pure = np.concatenate(scored[stage]["pure"])
            kind = kinds[stage]
            offline = dense["results"][str(stage)].get(kind, {}).get("test", {})
            summary[stage] = {
                "head": kind,
                "auc": float(vp.auc(logits, pure)),
                "offline_auc": offline.get("per_sequence", {}).get(sequence),
                "tokens": int(len(logits)),
            }
        timed = rows[1:] if len(rows) > 1 else rows
        times = {
            k: float(np.mean([r[k] for r in timed]))
            for k in ("plain_s", "with_head_s", "head_s")
            if all(k in r for r in timed)
        }
        for stage, values in summary.items():
            print(
                f"stage {stage}, {values['head']}: online AUC {values['auc']:.4f}, offline"
                f" {values['offline_auc']}"
            )
        print("mean seconds per frame after the first:", times)

        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
        payload = {
            "dense": options["dense"],
            "heads": {str(k): v for k, v in kinds.items()},
            "source_run": run,
            "sequence": sequence,
            "label_run": options["label_run"],
            "scores": {str(k): v for k, v in summary.items()},
            "seconds": times,
            "frames": rows,
        }
        self.write_record(cfg, payload, subset=subset, run_id=run_id)
        return f"run {run_id}, {len(rows)} frames"

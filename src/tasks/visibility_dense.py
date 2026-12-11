"""
Dense visibility probe: every token of a frame in, its seen share out, for both stages.

Reads a visibility features run made over dense sampling captures, every occupied stage 1 token
and every stage 2 cell at the chosen places, takes the chosen groups per stage and trains each
head of the ladder on a sequence fold: linear and MLP per token, a transformer over a frame's
tokens, and for stage 2 the transformer with every cell given its parent stage 1 token's features
and score. Scores every head and the controls on the test sequences over the natural mix of
tokens, with paired bootstrap differences. Writes the record under eval and a figure under out_dir.

    sam3dv infer -c tasks/visibility_dense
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
from sklearn.metrics import average_precision_score

from core.base_task import TASKS, BaseTask
from core.config_utils import section
from core.errors import ConfigError
from core.layout import Layout
from lib import visibility_dense as vd
from lib import visibility_probe as vp
from lib import visibility_selection as vs
from lib.record import record_path
from tasks.visibility_probe import READOUTS, SIDES
from tasks.visibility_selection import VisibilitySelectionTask

# heads that need the parent stage
_JOINT = "joint"
# figure size, inches
_SIZE = (12, 5)
# figure resolution
_DPI = 120
# share kept off zero and one before its logit
_CLIP = 1e-3


# place index of a block and time on a stage grid
def _place(grid, block, time):
    times = [round(float(t), 3) for t in grid["times"]]
    if block not in grid["blocks"] or round(float(time), 3) not in times:
        raise ConfigError(f"block {block} at time {time} is not in the features grid")
    return times.index(round(float(time), 3)) * len(grid["blocks"]) + grid["blocks"].index(block)


# AUC difference of two scores over paired sequence draws
def _paired(a, b, pure, sequences, draws, seed=0):
    if not draws:
        return {"mean": vp.auc(a, pure) - vp.auc(b, pure), "ci": None}
    names = np.unique(sequences)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(draws):
        index = np.concatenate(
            [np.nonzero(sequences == n)[0] for n in rng.choice(names, len(names))]
        )
        out.append(vp.auc(a[index], pure[index]) - vp.auc(b[index], pure[index]))
    return {"mean": float(np.mean(out)), "ci": np.quantile(out, [0.025, 0.975]).tolist()}


# average precision of seen against hidden among pure tokens
def _precision(logits, pure):
    keep = pure >= 0
    return float(average_precision_score(pure[keep], logits[keep]))


@TASKS.register("visibility_dense")
class VisibilityDenseTask(BaseTask):
    """Trains and scores the dense visibility heads per stage on one sequence fold."""

    def run(self, cfg, **kwargs):
        # Read config parameters
        options = section(cfg, "tasks", self.name)
        subset = kwargs.get("subset") or options.get("subset")
        variant, fold = options["variant"], int(options["fold"])
        layout = Layout.from_config(cfg)
        features = json.loads(record_path(layout, subset, options["features"]).read_text())
        folds = [list(f) for f in options["folds"]]
        # naming sequences here trains one head on everything else and scores nothing
        validation_only = [str(x) for x in (options.get("validation_sequences") or [])]
        head = dict(options["head"])
        draws = int(options["draws"])

        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
        out_dir = Path(options["out_dir"]) / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        results, controls, counts, kept = {}, {}, {}, {}
        for stage in SIDES:
            # Get the stage's tokens and frame split
            cache = vs.Cache(Path(features["out_dir"]), stage, features.get("readouts", READOUTS))
            grid = features["grids"][str(stage)]
            groups = [(_place(grid, b, t), r) for b, t, r in options["groups"][f"stage{stage}"]]
            if validation_only:
                sides = {
                    f["sequence"]: "val" if f["sequence"] in validation_only else "train"
                    for f in cache.frames
                }
            else:
                sides = vs.split(cache.frames, folds, fold, bool(options["validation"]))
            names = np.array([f["sequence"] for f in cache.frames])
            splits = {
                k: np.nonzero(np.array([sides[n] for n in names]) == k)[0]
                for k in ("train", "val", "test")
            }
            share = cache.tokens[f"share_{variant}"]
            pure = cache.tokens[f"pure_{variant}"]
            sequences = cache.sequences()
            index = {
                k: np.nonzero(np.isin(cache.tokens["frame"], v) & ~np.isnan(share))[0]
                for k, v in splits.items()
            }
            counts[stage] = {k: int(len(v)) for k, v in index.items()}

            # Score the controls
            own = cache.tokens["share_sam3d_pose"]
            if len(splits["test"]):
                labelled = np.nonzero(~np.isnan(share))[0]
                local = {k: np.searchsorted(labelled, v) for k, v in index.items()}
                controls[stage] = VisibilitySelectionTask._controls(
                    cache, labelled, local, sequences[labelled], SIDES[stage], variant, options
                )
                print(f"stage {stage}: controls scored")
            else:
                controls[stage] = {}
                print(f"stage {stage}: no test split, training one head on every other sequence")

            # Train every head
            parent = None
            if stage == 2 and 1 in kept:
                parent = vd.parents(cache, kept[1]["cache"], kept[1]["parent"])
            frames = vd.Frames(cache, groups, share, splits["train"], parent)
            width = frames.x.shape[1]
            results[stage] = {}
            pieces = [
                np.arange(frames.slices[int(f)].start, frames.slices[int(f)].stop)
                for f in splits["test"]
            ]
            test_rows = np.concatenate(pieces) if pieces else np.zeros(0, int)
            scored = ~np.isnan(share[test_rows])
            for kind in options["heads"]:
                if kind == _JOINT and parent is None:
                    continue
                parent_width = parent.shape[1] if parent is not None else 0
                model = vd.build(kind, width, head, parent_width)
                model, history = vd.fit(model, frames, splits, head, int(options["seed"]))
                size = int(head["frames_per_batch"])
                scale = 1.0
                if len(splits["val"]):
                    logits = vd.predict(model, frames, splits["val"], size)
                    val_share = torch.cat(
                        [frames.share[frames.slices[int(f)]] for f in splits["val"]]
                    )
                    keep = ~torch.isnan(val_share)
                    scale = vs.temperature(logits[keep].cuda(), val_share[keep].cuda())
                if len(splits["test"]):
                    logits = vd.predict(model, frames, splits["test"], size).numpy()
                    rows, rows_pure = test_rows[scored], pure[test_rows][scored]
                    metrics = vs.metrics(
                        logits[scored],
                        share[rows],
                        rows_pure,
                        sequences[rows],
                        scale=scale,
                        draws=draws,
                    )
                    metrics["ap"] = _precision(logits[scored], rows_pure)
                    results[stage][kind] = {
                        "test": metrics,
                        "history": history,
                        "logits": logits[scored],
                    }
                else:
                    # trained on everything, so the validation loss is all there is to report
                    results[stage][kind] = {
                        "test": {},
                        "history": history,
                        "logits": np.zeros(0, np.float32),
                        "temperature": float(scale),
                    }
                # head, standardisation and temperature for online use
                if options["save"]:
                    torch.save(
                        {
                            "stage": stage,
                            "kind": kind,
                            "groups": [list(g) for g in options["groups"][f"stage{stage}"]],
                            "head": head,
                            "width": width,
                            "parent_width": parent_width,
                            "parent_head": options["parent_head"],
                            "dims": int(features["dims"]),
                            "mean": frames.mean,
                            "std": frames.std,
                            "temperature": float(scale),
                            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                        },
                        out_dir / f"stage{stage}_{kind}.pt",
                    )
                if len(splits["test"]):
                    print(
                        f"stage {stage}, {kind}: test AUC {metrics['auc']:.3f}, "
                        f"AP {metrics['ap']:.3f}"
                    )
                else:
                    print(
                        f"stage {stage}, {kind}: trained, best val bce "
                        f"{min(h['val_bce'] for h in history):.4f}, temperature {scale:.3f}"
                    )
                # parent scores only for a joint head
                if stage == 1 and kind == options["parent_head"] and _JOINT in options["heads"]:
                    everything = vd.predict(model, frames, frames.frame_ids, size).numpy()
                    kept[1] = {
                        "cache": cache,
                        "parent": np.concatenate([everything[:, None], frames.x.numpy()], 1),
                    }

            # Paired differences on the test tokens
            logits = {kind: result.pop("logits") for kind, result in results[stage].items()}
            if not len(splits["test"]):
                continue
            rows = test_rows[scored]
            first = options["heads"][0]
            raycast = own[rows]
            ray_keep = ~np.isnan(raycast)
            clipped = np.clip(raycast[ray_keep], _CLIP, 1 - _CLIP)
            for kind, result in results[stage].items():
                if kind != first and first in logits:
                    result["against_first"] = _paired(
                        logits[kind], logits[first], pure[rows], sequences[rows], draws
                    )
                result["against_raycast"] = _paired(
                    logits[kind][ray_keep],
                    np.log(clipped / (1 - clipped)),
                    pure[rows][ray_keep],
                    sequences[rows][ray_keep],
                    draws,
                )
                np.save(out_dir / f"stage{stage}_{kind}.npy", logits[kind])

        # Draw the scores, only when something was held out to score on
        scored_any = any(controls[stage] for stage in results)
        figure, axes = plt.subplots(1, len(results), figsize=_SIZE, squeeze=False)
        if not scored_any:
            plt.close(figure)
        for axis, (stage, heads) in zip(axes[0], results.items() if scored_any else []):
            names = list(heads) + list(controls[stage])
            values = [h["test"] for h in heads.values()] + list(controls[stage].values())
            axis.bar(
                names,
                [v["auc"] for v in values],
                yerr=[v["auc_se"] or 0 for v in values],
                capsize=3,
            )
            axis.set_ylim(0.5, 1.0)
            axis.set_title(f"stage {stage}")
            axis.set_ylabel("test AUC, pure seen against pure hidden")
            axis.tick_params(axis="x", rotation=30)
        if scored_any:
            figure.tight_layout()
            figure.savefig(out_dir / "dense_auc.png", dpi=_DPI)
            plt.close(figure)

        payload = {
            "features": options["features"],
            "variant": variant,
            "fold": fold,
            "folds": folds,
            "groups": {k: [list(g) for g in v] for k, v in dict(options["groups"]).items()},
            "heads": list(options["heads"]),
            "head": head,
            "tokens": counts,
            "controls": controls,
            "results": results,
            "out_dir": str(out_dir),
        }
        self.write_record(cfg, payload, subset=subset, run_id=run_id)
        return f"run {run_id}, scores in {out_dir}"

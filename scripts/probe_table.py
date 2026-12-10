"""The generalisation table of the visibility probe (area under the ROC curve).

Per stage and fold, every head (linear and context, trained on CO3D and on DTC) is scored on the
held out sequences of both datasets against the pseudo labels, and on the DTC sequences that have
true visibility against the truth, beside the pseudo labels and the own pose ray cast scored
against the same truth. A transferred head carries its own standardisation. Writes one json.

The spec names the runs, one visibility_dense run id per fold and head kind:

    {"heads": "outputs/visibility_dense",
     "truth": "data/dtc_prep/eval/visibility_truth",
     "co3d": {"eval": "data/co3d_prep/eval/visibility_dense",
              "linear": ["<run>", "<run>", "<run>"], "context": ["<run>", "<run>", "<run>"]},
     "dtc": {"eval": "data/dtc_prep/eval/visibility_dense",
             "linear": ["<run>", "<run>", "<run>"], "context": ["<run>", "<run>", "<run>"]}}

    python scripts/probe_table.py <stage> <spec.json> <out.json>
"""

import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "src")
from lib import visibility_dense as vd  # noqa: E402
from lib import visibility_labeling as vis  # noqa: E402
from lib import visibility_probe as vp  # noqa: E402
from lib import visibility_selection as vs  # noqa: E402
from tasks.visibility_probe import READOUTS  # noqa: E402

SPEC = json.loads(Path(sys.argv[2]).read_text())
OUT = Path(SPEC["heads"])
TRUTH = Path(SPEC["truth"])
# run holding each kind's saved head, per dataset and fold
RUNS = {name: {**SPEC[name], "eval": Path(SPEC[name]["eval"])} for name in ("co3d", "dtc")}
# tokens along one side of each stage's grid
SIDES = {1: 16, 2: 32}


def record(dataset, run):
    found = list(RUNS[dataset]["eval"].glob(f"*.{run}.json"))
    payload = json.loads(found[0].read_text())
    config = found[0].with_suffix("").with_suffix(".config.yaml")
    text = config.read_text() if config.is_file() else ""
    payload["validation"] = "validation: false" not in text
    return payload


def cache_of(dataset, run, stage):
    payload = record(dataset, run)
    features = json.loads(
        next(
            (RUNS[dataset]["eval"].parent / "visibility_features").glob(
                f"*.{payload['features']}.json"
            )
        ).read_text()
    )
    readouts = features.get("readouts", READOUTS)
    return vs.Cache(Path(features["out_dir"]), stage, readouts), payload, features


def places(features, stage, groups):
    grid = features["grids"][str(stage)]
    times = [round(float(t), 3) for t in grid["times"]]
    return [
        (times.index(round(float(t), 3)) * len(grid["blocks"]) + grid["blocks"].index(b), r)
        for b, t, r in groups
    ]


def load(dataset, kind, fold, stage):
    saved = torch.load(
        OUT / RUNS[dataset][kind][fold] / f"stage{stage}_{kind}.pt",
        map_location="cpu",
        weights_only=False,
    )
    model = vd.build(kind, saved["width"], saved["head"], saved["parent_width"])
    model.load_state_dict(saved["state_dict"])
    saved["model"] = model.cuda().eval()
    return saved


def logits_of(head, cache, features, stage, splits, own):
    """Test logits of one head, the rows they belong to."""
    groups = places(features, stage, head["groups"])
    share = cache.tokens["share_fitted"]
    stats = None if own else (head["mean"], head["std"])
    frames = vd.Frames(cache, groups, share, splits["train"], stats=stats)
    rows = np.concatenate(
        [np.arange(frames.slices[int(f)].start, frames.slices[int(f)].stop) for f in splits["test"]]
    )
    scored = ~np.isnan(share[rows])
    logits = vd.predict(head["model"], frames, splits["test"], 2).numpy()[scored]
    del frames
    gc.collect()
    return logits, rows[scored]


def truth_records():
    out = {}
    for path in TRUTH.glob("visibility_truth.test.*.json"):
        payload = json.loads(path.read_text())
        out[payload["sequence"]] = payload
    return out


def true_pure(payload, sequence, frame, side):
    saved = np.load(TRUTH / payload["run_id"] / sequence / frame / "visibility.npz")
    seen, hidden = vis.token_counts(saved["cells"], saved["cell_labels"], side)
    classes = vis.token_classes(seen, hidden)
    return np.where(classes == vis.PURE_SEEN, 1, np.where(classes == vis.PURE_HIDDEN, 0, -1))


def auc(score, pure):
    keep = (pure >= 0) & np.isfinite(score)
    if len(np.unique(pure[keep])) < 2:
        return None
    return float(vp.auc(score[keep], pure[keep].astype(bool)))


def main():
    stage = int(sys.argv[1])
    truth = truth_records()
    out = {"stage": stage, "pseudo": [], "truth": []}
    for target in ("co3d", "dtc"):
        source = "dtc" if target == "co3d" else "co3d"
        for fold in (0, 1, 2):
            cache, payload, features = cache_of(target, RUNS[target]["context"][fold], stage)
            sides = vs.split(
                cache.frames,
                [list(f) for f in payload["folds"]],
                payload["fold"],
                bool(payload["validation"]),
            )
            names = np.array([f["sequence"] for f in cache.frames])
            splits = {
                k: np.nonzero(np.array([sides[n] for n in names]) == k)[0]
                for k in ("train", "val", "test")
            }
            pure = cache.tokens["pure_fitted"]
            got, rows = {}, None
            for trained, own in ((target, True), (source, False)):
                for kind in ("linear", "context"):
                    head = load(trained, kind, fold, stage)
                    logits, rows = logits_of(head, cache, features, stage, splits, own)
                    got[(trained, kind)] = logits
                    del head
                    torch.cuda.empty_cache()
            row = {"target": target, "fold": fold, "tokens": int(len(rows))}
            for (trained, kind), logits in got.items():
                row[f"{trained}_{kind}"] = float(vp.auc(logits, pure[rows]))
            own_share = cache.tokens["share_sam3d_pose"][rows]
            keep = ~np.isnan(own_share)
            row["ray_cast"] = float(vp.auc(own_share[keep], pure[rows][keep]))
            out["pseudo"].append(row)
            print(row, flush=True)
            if target != "dtc":
                continue
            # the truth, on the test sequences that have it
            seq_rows = names[cache.tokens["frame"][rows]]
            for s, tp in truth.items():
                inside = np.nonzero(seq_rows == s)[0]
                if not len(inside):
                    continue
                bad = {r["frame"] for r in tp["frames"] if r["ambiguous"]}
                cache_frames = cache.tokens["frame"][rows[inside]]
                pure_true = np.full(len(inside), -1)
                for f in np.unique(cache_frames):
                    name = cache.frames[int(f)]["frame"]
                    if name in bad:
                        continue
                    here = np.nonzero(cache_frames == f)[0]
                    pure_true[here] = true_pure(tp, s, name, SIDES[stage])[
                        cache.tokens["token"][rows[inside[here]]]
                    ]
                trow = {"sequence": s, "fold": fold, "tokens": int((pure_true >= 0).sum())}
                for (trained, kind), logits in got.items():
                    trow[f"{trained}_{kind}"] = auc(logits[inside], pure_true)
                trow["pseudo_labels"] = auc(cache.tokens["share_fitted"][rows[inside]], pure_true)
                trow["ray_cast"] = auc(cache.tokens["share_sam3d_pose"][rows[inside]], pure_true)
                out["truth"].append(trow)
                print(trow, flush=True)
            del cache
    Path(sys.argv[3]).write_text(json.dumps(out, indent=1))


main()

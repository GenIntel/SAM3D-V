"""
Where SAM3D holds visibility, found by a probe that reads every place at once and prunes them.

Reads a visibility features run and, per stage, scores one of four modes on a sequence fold:
- marginal: one linear probe per place and readout, the reference map
- gated: one probe over every place under hard concrete gates, pruned to each budget of open
  groups, then refit on the open groups
- lasso: an L1 path of a logistic stacker over every group's pre fitted probe, the first groups to
  enter kept per budget and refit
- stability: the gated probe at one budget, refit on bootstrap draws of the training sequences,
  giving how often each group stays open
Every mode also scores the controls: grid position, the own pose ray cast, and an MLP on position
and SAM3D's own pose. Writes the record under eval and the maps under out_dir.

    sam3dv infer -c tasks/visibility_selection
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
from lib import visibility_probe as vp
from lib import visibility_selection as vs
from lib.record import record_path
from tasks.visibility_probe import READOUTS, SIDES

# map colour range per kind
_RANGE = {"auc": (0.5, 1.0), "open": (0.0, 1.0), "frequency": (0.0, 1.0)}
# map figure size per stage row, inches
_ROW_SIZE = (12, 7)
# figure resolution
_DPI = 120
# cell value font size
_FONT = 6
# share kept off zero and one before its logit
_CLIP = 1e-3


# token rows of the fold, split by side
def _rows(cache, sides, variant, keep):
    sequences = cache.sequences()
    share = cache.tokens[f"share_{variant}"]
    used = np.isin(sequences, sorted(keep)) & ~np.isnan(share)
    rows = np.nonzero(used)[0]
    side = np.array([sides[s] for s in sequences[rows]])
    index = {name: np.nonzero(side == name)[0] for name in ("train", "val", "test")}
    return rows, index, sequences[rows]


# AUC grid of a group score list, blocks by times per readout
def _grid(values, blocks, times, readouts=READOUTS):
    out = {}
    for r, readout in enumerate(readouts):
        cells = np.array([v[r] for v in values], dtype=float).reshape(len(times), len(blocks))
        out[readout] = cells.T.tolist()
    return out


# draw block by time maps per stage and readout
def _figure(path, maps, grids, kind, title, readouts=READOUTS):
    figure, axes = plt.subplots(
        len(maps), len(readouts), figsize=(_ROW_SIZE[0], _ROW_SIZE[1] * len(maps)), squeeze=False
    )
    for row, (stage, per_readout) in enumerate(maps.items()):
        blocks, times = grids[stage]["blocks"], grids[stage]["times"]
        for column, readout in enumerate(readouts):
            grid = np.array(per_readout[readout], dtype=float)
            axis = axes[row, column]
            image = axis.imshow(
                grid, vmin=_RANGE[kind][0], vmax=_RANGE[kind][1], cmap="viridis", aspect="auto"
            )
            for (b, t), value in np.ndenumerate(grid):
                if not np.isnan(value) and value > 0:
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
        figure.colorbar(image, ax=axes[row].tolist(), label=kind)
    figure.suptitle(title)
    figure.savefig(path, dpi=_DPI)
    plt.close(figure)


# test AUC against open groups, with the controls
def _curve(path, results, controls):
    figure, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 5), squeeze=False)
    for axis, (stage, runs) in zip(axes[0], results.items()):
        done = [r for r in runs if r["test"] is not None]
        x = [r["open"] for r in done]
        y = [r["test"]["auc"] for r in done]
        error = [r["test"]["auc_se"] or np.nan for r in done]
        axis.errorbar(x, y, yerr=error, marker="o", capsize=3, label="gated probe")
        for name, value in controls[stage].items():
            axis.axhline(value["auc"], linestyle="--", color="grey")
            axis.text(max(x + [1]), value["auc"], name, fontsize=8, va="bottom", ha="right")
        axis.set_xscale("symlog", linthresh=1)
        axis.set_xlabel("open groups")
        axis.set_ylabel("test AUC, pure seen against pure hidden")
        axis.set_title(f"stage {stage}")
    figure.savefig(path, dpi=_DPI)
    plt.close(figure)


@TASKS.register("visibility_selection")
class VisibilitySelectionTask(BaseTask):
    """Finds the places a visibility probe needs, per stage, on one sequence fold."""

    # scores of the controls
    @staticmethod
    def _controls(cache, rows, index, sequences, side, variant, options):
        tokens = cache.tokens
        share, pure = tokens[f"share_{variant}"][rows], tokens[f"pure_{variant}"][rows]
        train, val, test = index["train"], index["val"], index["test"]
        draws = int(options["draws"])
        out = {}

        # position probe
        position = tokens["position"][rows]
        model = vp.fit(position[train], share[train], float(options["strength"]))
        out["position"] = vs.metrics(
            vp.predict(model, position[test]), share[test], pure[test], sequences[test], draws=draws
        )

        # own pose ray cast as a score
        own = tokens["share_sam3d_pose"][rows][test]
        labelled = ~np.isnan(own)
        clipped = np.clip(own[labelled], _CLIP, 1 - _CLIP)
        logits = np.log(clipped / (1 - clipped))
        out["own pose ray cast"] = vs.metrics(
            logits,
            share[test][labelled],
            pure[test][labelled],
            sequences[test][labelled],
            draws=draws,
        )

        # position and own pose MLP
        x = vs.pose_features(position, side, cache.frames, tokens["frame"][rows])
        fit_on = val if len(val) else train
        settings = options["control"]
        predict = vs.fit_mlp(
            x[train],
            share[train],
            x[fit_on],
            share[fit_on],
            int(settings["hidden"]),
            int(settings["steps"]),
            float(settings["lr"]),
        )
        with torch.no_grad():
            logits = predict(x[test]).squeeze(-1).cpu().numpy()
        out["position and own pose"] = vs.metrics(
            logits, share[test], pure[test], sequences[test], draws=draws
        )
        return out

    # one linear probe per group
    @staticmethod
    def _marginal(cache, rows, index, sequences, variant, options, readouts=READOUTS):
        share, pure = cache.tokens[f"share_{variant}"][rows], cache.tokens[f"pure_{variant}"][rows]
        train, test = index["train"], index["test"]
        dims = int(options["dims"])
        scores = []
        for p in range(cache.places):
            per_readout = []
            for readout in readouts:
                array = cache.arrays[readout]
                width = array.shape[2] if readout == "look" else min(dims, array.shape[2])
                x = np.nan_to_num(array[p, rows, :width].astype(np.float32))
                model = vp.fit(x[train], share[train], float(options["strength"]))
                logits = vp.predict(model, x[test])
                per_readout.append(
                    vs.metrics(logits, share[test], pure[test], sequences[test], draws=0)
                )
            scores.append(per_readout)
            print(f"place {p + 1}/{cache.places}: scored")
        return scores

    # initial gate log alpha from a marginal run
    @staticmethod
    def _init(layout, subset, options, stage, places):
        if options["init"] == "uniform":
            return None
        payload = json.loads(record_path(layout, subset, options["init"]).read_text())
        if payload["mode"] != "marginal" or payload["fold"] != options["fold"]:
            raise ConfigError("init needs a marginal run of the same fold")
        auc = np.array(payload["places"][str(stage)]["auc"], dtype=float)
        z = (auc - np.nanmedian(auc)) / np.nanstd(auc)
        start = vs.OPEN + float(options["init_spread"]) * np.nan_to_num(z)
        return torch.as_tensor(start.reshape(places, len(READOUTS)))

    # score a trained probe on val and test
    @staticmethod
    def _evaluate(model, data, stats, index, share, pure, sequences, size, draws):
        device = share.device
        out = {}
        val = torch.as_tensor(index["val"], device=device)
        scale = 1.0
        if len(val):
            logits = vs.predict(model, data, stats, val, size, "test")
            scale = vs.temperature(logits, share[val])
            out["val"] = vs.metrics(
                logits.cpu().numpy(),
                share[val].cpu().numpy(),
                pure[index["val"]],
                sequences[index["val"]],
                scale=scale,
                draws=0,
            )
        test = torch.as_tensor(index["test"], device=device)
        logits = vs.predict(model, data, stats, test, size, "test")
        out["test"] = vs.metrics(
            logits.cpu().numpy(),
            share[test].cpu().numpy(),
            pure[index["test"]],
            sequences[index["test"]],
            scale=scale,
            draws=draws,
        )
        return out

    # lasso entry order, then a refit stacker per budget
    @staticmethod
    def _lasso(data, stats, fitted, index, split_index, share, pure, sequences, options):
        size, draws = int(options["probe"]["batch"]), int(options["draws"])
        settings = options["lasso"]
        scores = {
            k: vs.group_scores(data, stats, fitted, v, size).flatten(1).cpu().numpy()
            for k, v in split_index.items()
            if len(v)
        }
        shares = {k: share[v].cpu().numpy() for k, v in split_index.items()}
        order, path = vs.lasso_path(
            torch.as_tensor(scores["train"], device="cuda"),
            share[split_index["train"]],
            torch.as_tensor(scores.get("val", scores["train"][:0]), device="cuda"),
            share[split_index["val"]],
            int(settings["count"]),
            float(settings["ratio"]),
            int(settings["steps"]),
        )
        shape = fitted[1].shape
        runs = []
        for budget in options["budgets"]:
            support = order if budget is None else order[: int(budget)]
            mask = np.zeros(shape[0] * shape[1], int)
            mask[support] = 1
            labelled = ~np.isnan(shares["train"])
            model = vp.fit(
                scores["train"][labelled][:, support],
                shares["train"][labelled],
                float(options["strength"]),
            )
            run = {
                "budget": budget,
                "open": len(support),
                "order": order[:64],
                "path": path,
                "groups": mask.reshape(shape).tolist(),
                "val": None,
            }
            scale = 1.0
            if "val" in scores:
                logits = vp.predict(model, scores["val"][:, support])
                keep = ~np.isnan(shares["val"])
                scale = vs.temperature(
                    torch.as_tensor(logits[keep], device="cuda"),
                    torch.as_tensor(shares["val"][keep], device="cuda"),
                )
                run["val"] = vs.metrics(
                    logits,
                    shares["val"],
                    pure[index["val"]],
                    sequences[index["val"]],
                    scale=scale,
                    draws=0,
                )
            run["test"] = vs.metrics(
                vp.predict(model, scores["test"][:, support]),
                shares["test"],
                pure[index["test"]],
                sequences[index["test"]],
                scale=scale,
                draws=draws,
            )
            runs.append(run)
            print(
                f"lasso, budget {budget}: {len(support)} groups, test AUC {run['test']['auc']:.3f}"
            )
        return runs

    def run(self, cfg, **kwargs):
        # Read config parameters
        options = section(cfg, "tasks", self.name)
        subset = kwargs.get("subset") or options.get("subset")
        mode, variant, fold = options["mode"], options["variant"], int(options["fold"])
        if mode not in ("marginal", "gated", "lasso", "stability"):
            raise ConfigError(f"mode {mode!r} is not marginal, gated, lasso or stability")
        if options["probe"]["prefit"] and int(options["probe"]["hidden"]) != 1:
            raise ConfigError("pre fitted probes need probe.hidden 1")
        layout = Layout.from_config(cfg)
        features = json.loads(record_path(layout, subset, options["features"]).read_text())
        # the cache may hold fewer readouts than the probe knows
        readouts = [r for r in READOUTS if r in features.get("readouts", READOUTS)]
        # one grid for both stages in features runs written before per stage grids
        shared = {"blocks": features.get("blocks"), "times": features.get("times")}
        grids = {s: features.get("grids", {}).get(str(s), shared) for s in SIDES}
        folds = [list(f) for f in options["folds"]]
        device = "cuda" if options["device_cache"] else "cpu"
        settings = dict(options["probe"])
        size, draws = int(settings["batch"]), int(options["draws"])

        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
        out_dir = Path(options["out_dir"]) / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        results, controls, places, counts = {}, {}, {}, {}
        for stage in options["stages"]:
            blocks = grids[stage]["blocks"]
            settings["time_of"] = [
                p // len(blocks) for p in range(len(blocks) * len(grids[stage]["times"]))
            ]
            # Get the fold's rows
            cache = vs.Cache(Path(features["out_dir"]), stage, readouts)
            sides = vs.split(cache.frames, folds, fold, bool(options["validation"]))
            keep = set(options["sequences"]) or set(sides)
            rows, index, sequences = _rows(cache, sides, variant, keep)
            counts[stage] = {k: int(len(v)) for k, v in index.items()}
            for name in ("train", "test"):
                if not len(index[name]):
                    raise ConfigError(f"stage {stage}: no token to {name} on")
            controls[stage] = self._controls(
                cache, rows, index, sequences, SIDES[stage], variant, options
            )
            print(f"stage {stage}: controls scored")
            pure = cache.tokens[f"pure_{variant}"][rows]

            if mode == "marginal":
                scores = self._marginal(cache, rows, index, sequences, variant, options, readouts)
                places[stage] = {
                    "auc": [[s["auc"] for s in p] for p in scores],
                    "spearman_mixed": [[s["spearman_mixed"] for s in p] for p in scores],
                }
                continue

            # Load the fold's features
            data = vs.load(cache.arrays, rows, int(options["dims"]), device)
            share = torch.as_tensor(cache.tokens[f"share_{variant}"][rows], device="cuda")
            split_index = {k: torch.as_tensor(v, device="cuda") for k, v in index.items()}
            stats = vs.statistics(data, split_index["train"])
            init = self._init(layout, subset, options, stage, cache.places)
            strength = float(options["strength"])
            prefit = settings["prefit"] or mode == "lasso"
            fitted = None
            if prefit and mode != "stability":
                fitted = vs.prefit(data, stats, split_index["train"], share, strength)
                print(f"stage {stage}: probes pre fitted")

            runs = []
            if mode == "lasso":
                runs = self._lasso(
                    data, stats, fitted, index, split_index, share, pure, sequences, options
                )
            elif mode == "gated":
                for budget in options["budgets"]:
                    model, history = vs.train(
                        data,
                        stats,
                        split_index,
                        share,
                        settings,
                        budget,
                        init,
                        int(options["seed"]),
                        fitted,
                    )
                    mask = model.gates("test") > 0
                    run = {
                        "budget": budget,
                        "open": int(mask.sum()),
                        "groups": mask.cpu().numpy().astype(int).tolist(),
                        "history": history,
                        "val": None,
                        "test": None,
                    }
                    if mask.any():
                        run.update(
                            self._evaluate(
                                model, data, stats, index, share, pure, sequences, size, draws
                            )
                        )
                    runs.append(run)
                    print(f"stage {stage}, budget {budget}: {run['open']} open")
            else:
                train_names = sorted({sequences[i] for i in index["train"]})
                rng = np.random.default_rng(int(options["seed"]))
                for draw in range(int(options["bootstraps"])):
                    picked = rng.choice(train_names, len(train_names))
                    rows_of = np.concatenate(
                        [index["train"][sequences[index["train"]] == n] for n in picked]
                    )
                    drawn = dict(split_index, train=torch.as_tensor(rows_of, device="cuda"))
                    if prefit:
                        fitted = vs.prefit(data, stats, drawn["train"], share, strength)
                    model, history = vs.train(
                        data, stats, drawn, share, settings, options["budget"], init, draw, fitted
                    )
                    mask = model.gates("test") > 0
                    runs.append(
                        {
                            "draw": draw,
                            "open": int(mask.sum()),
                            "groups": mask.cpu().numpy().astype(int).tolist(),
                        }
                    )
                    print(f"stage {stage}, draw {draw}: {runs[-1]['open']} open")
            results[stage] = runs
            del data
            torch.cuda.empty_cache()

        # Draw the maps
        title = f"visibility selection, {mode}, {variant} labels, fold {fold}"
        if mode == "marginal":
            maps = {s: _grid(p["auc"], **grids[s], readouts=readouts) for s, p in places.items()}
            _figure(out_dir / "marginal_auc.png", maps, grids, "auc", title, readouts)
        elif mode in ("gated", "lasso"):
            for i, budget in enumerate(options["budgets"]):
                maps = {
                    s: _grid(r[i]["groups"], **grids[s], readouts=readouts)
                    for s, r in results.items()
                }
                _figure(
                    out_dir / f"open_budget_{budget}.png",
                    maps,
                    grids,
                    "open",
                    f"{title}, budget {budget}",
                    readouts,
                )
            _curve(out_dir / "auc_by_open_groups.png", results, {s: c for s, c in controls.items()})
        else:
            maps = {
                s: _grid(
                    np.mean([r["groups"] for r in runs], axis=0), **grids[s], readouts=readouts
                )
                for s, runs in results.items()
            }
            _figure(
                out_dir / "selection_frequency.png",
                maps,
                grids,
                "frequency",
                f"{title}, budget {options['budget']}",
                readouts,
            )

        payload = {
            "mode": mode,
            "features": options["features"],
            "variant": variant,
            "fold": fold,
            "folds": folds,
            "validation": bool(options["validation"]),
            "grids": grids,
            "readouts": list(readouts),
            "tokens": counts,
            "controls": controls,
            "places": places,
            "results": results,
            "settings": {k: v for k, v in settings.items() if k != "time_of"},
            "out_dir": str(out_dir),
        }
        self.write_record(cfg, payload, subset=subset, run_id=run_id)
        return f"run {run_id}, maps in {out_dir}"

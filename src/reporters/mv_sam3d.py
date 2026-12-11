"""
Measures MV-SAM3D's fused objects against SAM3D per frame and our final object, one object each.

Per video every object is measured alone by lib/measurement.py, the measurement of the consistency
and sculpting reporters, as a row of one frame: its own placement, fitted under several RANSAC
seeds with the best ranked kept, shape accuracy on the dataset's cloud, texture accuracy of its mesh
against every frame's photo, on the frames of the sculpting run. The objects: every SAM3D frame of
the per frame run, of which the worst and best by shape accuracy are reported; our final
object, the sculpt and fill after the last frame with the last accepted frame's mesh; and each
MV-SAM3D run of the sequence, the latest per selection and view count. SAM3D's shape accuracy per
frame is kept as <per frame run>.<sequence>.sam3d_alone.json in the cache, the scores the task's
best and worst selections read.

Writes under <dataset.root_dir>/eval/mv_sam3d/report/: mv_sam3d.md (one table per video, the fused
frames of each MV-SAM3D run, and the mean over the videos) and mv_sam3d.csv (every reported
object's values on every region).

    sam3dv results mv_sam3d -c tasks/mv_sam3d
"""

import contextlib
import csv
import functools
import json
from pathlib import Path

import numpy as np

from core.base_results import RESULTS, BaseResults
from core.config_utils import section
from core.errors import ConfigError
from core.layout import Layout
from lib import measurement as measure
from lib import shape_score as score
from lib import voxel as voxel_lib
from lib.pose import frames_of
from reporters.sculpting import keys_of, run_id, subset_of, truth_of
from reporters.warm_start import _category
from tasks.visibility_labeling import VisibilityLabelingTask

# the task whose per frame run gives SAM3D's frames
BASELINE = "per_frame_reconstruction"
# the task giving our final object
OURS = "sculpting"
# SAM3D's frames reported, by rank of shape accuracy
PICKS = ("worst", "best")
# file of SAM3D's shape alone per frame, under the cache folder
SAM3D_ALONE = "sam3d_alone"
# shape columns of the tables, on the video's main region
SHAPE = (f"f_{measure.TAU}", f"precision_{measure.TAU}", f"recall_{measure.TAU}", "chamfer")
# texture columns of the tables
TEXTURE = ("tex_acc_psnr", "tex_acc_lpips")
# the label of each baseline task's object
BASELINES = {
    "lift4d": "Lift4D",
    "reconviagen": "ReconViaGen",
    "stream3d": "Stream3D",
    "v2m4": "V2M4",
}
# table header of every column
HEADER = {
    f"f_{measure.TAU}": f"F@{measure.TAU} ↑",
    f"precision_{measure.TAU}": f"Precision@{measure.TAU} ↑",
    f"recall_{measure.TAU}": f"Recall@{measure.TAU} ↑",
    "chamfer": "Chamfer (cells) ↓",
    "tex_acc_psnr": "Texture PSNR ↑",
    "tex_acc_lpips": "Texture LPIPS ↓",
}


# name of an MV-SAM3D run's variant
def variant(result):
    if result["method"] in BASELINES:
        own = " own matting" if result.get("input") == "full" else ""
        # an object the method left without its refinement is its own row
        rough = " unrefined" if result.get("refined") is False else ""
        return BASELINES[result["method"]] + own + rough
    if len(result["fused"]) == len(result["frames"]):
        return "MV-SAM3D every frame"
    return f"MV-SAM3D {result['selection']} {len(result['fused'])}"


# cache file of one row's series measured under one fit seed
def _cache_file(cache, source, sequence, name, seed):
    name = name.lower().replace(" ", "_").replace("-", "_")
    return cache / f"{source}.{sequence}.{name}.seed{seed}.json"


# the shared registration run under one RANSAC seed
@contextlib.contextmanager
def _seed(seed):
    kept = score.ALIGN_SEED
    score.ALIGN_SEED = seed
    try:
        yield
    finally:
        score.ALIGN_SEED = kept


# a placement's rank by the shared rule, median F at the widest tolerance on every few frames
def _rank(series, region):
    values = series[f"acc_{region}_f_{score.TAUS[-1]}"][:: measure.RANK_STEP]
    return float(np.nanmedian(values))


# one frame's values of a row's series
def _at(series, index):
    return {key: values[index] for key, values in series.items()}


# one object as a one frame row
def _row(frame, keys, folder):
    return measure.Row([frame], [frame["rotation"]], [keys], [(folder, None)])


@RESULTS.register("mv_sam3d")
class MVSAM3DResults(BaseResults):
    """Measure each MV-SAM3D object against SAM3D's frames and our final object."""

    def __init__(self, layout, raw_dir, settings, mask):
        self.layout, self.raw_dir, self.settings, self.mask = layout, raw_dir, settings, mask

    @classmethod
    def from_config(cls, cfg, **common):
        dataset = section(cfg, "dataset")
        options = section(cfg, "tasks", "mv_sam3d")
        return cls(
            Layout.from_config(cfg), dataset.get("raw_dir"), options["report"], dataset["mask_type"]
        )

    # the sculpting run giving our object of a sequence
    def _ours(self, subset, sequence):
        folder = self.layout.eval_dir(OURS)
        chosen = self.settings.get("ours")
        paths = sorted(folder.glob(f"{OURS}.{subset}.*.json"))
        paths = [p for p in paths if json.loads(p.read_text())["sequence"] == sequence]
        if chosen:
            paths = [p for p in paths if run_id(p) in chosen]
        if not paths:
            raise ConfigError(f"no {OURS} run of {sequence!r} under {folder}")
        return paths[-1]

    # rows measured under one placement each, fitted under every seed, the best ranked kept
    def _measure(self, rows, sources, every, video):
        cache = self.layout.eval_dir(self.name) / self.settings["cache"]
        best = {}
        for seed in range(self.settings["seeds"]):
            series, missing = {}, {}
            for name in rows:
                path = _cache_file(cache, sources[name], video["sequence"], name, seed)
                series[name] = measure.cached(path, video["signature"])
                if series[name] is None:
                    missing[name] = rows[name]
            if missing:
                with _seed(seed):
                    measured = measure.measure(
                        missing,
                        video["truth"],
                        video["views"](),
                        every,
                        self.settings["workers"],
                        self.settings["fit_workers"],
                        video["median"],
                    )
                for name in missing:
                    path = _cache_file(cache, sources[name], video["sequence"], name, seed)
                    measure.keep(path, video["signature"], measured[name])
                    series[name] = measured[name]
            for name, values in series.items():
                rank = _rank(values, video["region"])
                if name not in best or rank > _rank(best[name], video["region"]):
                    best[name] = values
        return best

    # every object of one video a row of its own: each SAM3D frame, our final object and each
    # MV-SAM3D object
    def _video(self, sequence, variants):
        subset = subset_of(next(iter(variants.values()))[0])
        category = _category(self.layout, subset, sequence)
        ours_path = self._ours(subset, sequence)
        ours = json.loads(ours_path.read_text())["results"][0]
        ours_frames = frames_of({"results": [ours]}, sequence)
        names = [f["frame"] for f in ours_frames]
        for path, result in variants.values():
            if result["frames"] != names:
                raise ConfigError(f"{path.name} holds other frames than {ours_path.name}")
        raw_run = ours["raw_run"]
        record = self.layout.eval_dir(BASELINE) / f"{BASELINE}.{subset}.{raw_run}.json"
        raw = {f["frame"]: f for f in frames_of(json.loads(record.read_text()), sequence, "sam3d")}
        raw_frames = [raw[name] for name in names]
        raw_folder = self.layout.eval_dir(BASELINE) / raw_run / "sam3d" / sequence
        print(f"  {category} {sequence}: {len(names)} frames, ours {run_id(ours_path)}")

        rows, sources, fused = {}, {}, {}
        for frame, keys in zip(raw_frames, keys_of(raw_folder, raw_frames)):
            name = f"sam3d {frame['frame']}"
            rows[name], sources[name] = _row(frame, keys, raw_folder / frame["frame"]), raw_run
        folder = self.layout.eval_dir(OURS) / run_id(ours_path) / ours["method"] / sequence
        last = [f for f in ours_frames if f.get("added", True)][-1]
        cells = np.load(folder / "object" / "cells.npz")
        keys = np.concatenate([cells["sculpt"], cells["fill"]])
        rows["ours final"] = _row(last, keys, folder / last["frame"])
        sources["ours final"] = run_id(ours_path)
        for label, (path, result) in variants.items():
            obj = self.layout.eval_dir(result["method"]) / run_id(path) / sequence / "object"
            keys = voxel_lib.keys(voxel_lib.load(obj, "processed"))
            keys = voxel_lib.restore(keys, result["downsample_factor"])
            rows[label], sources[label] = _row(result, keys, obj), run_id(path)
            fused[label] = (run_id(path), result["fused"])

        truth = truth_of(self.layout, self.raw_dir, subset, category, sequence)
        region = measure.main_region(truth.regions)
        median = measure.cloud_ratio(rows[f"sam3d {names[0]}"].keys[0], truth) > score.CLOUD_RATIO
        signature = [names, truth.cell, len(truth.points), int(truth.seen.sum())]
        signature += ["median start"] if median else []
        metas = VisibilityLabelingTask._get_frames_meta(self.layout, subset, sequence)[1]
        video = {
            "sequence": sequence,
            "region": region,
            "truth": truth,
            "median": median,
            "signature": signature,
            # every frame's photo, loaded once when a row is measured
            "views": functools.cache(
                lambda: measure.photo_views(self.layout, [metas[n] for n in names], self.mask)
            ),
        }
        values = {n: _at(s, 0) for n, s in self._measure(rows, sources, 1, video).items()}

        # SAM3D's shape alone per frame, in a measured row's form, read by the task's selection
        frames = [f"sam3d {n}" for n in names]
        alone = {key: [values[f][key] for f in frames] for key in values[frames[0]]}
        path = self.layout.eval_dir(self.name) / self.settings["cache"]
        measure.keep(path / f"{raw_run}.{sequence}.{SAM3D_ALONE}.json", signature, alone)

        ranked = sorted(frames, key=lambda f: values[f][f"acc_{region}_f_{measure.TAU}"])
        picks = zip(PICKS, (ranked[0], ranked[-1]))
        reported = {f"SAM3D {pick} ({f.split()[1]})": values[f] for pick, f in picks}
        reported["Ours"] = values["ours final"]
        reported.update({label: values[label] for label in sorted(fused)})
        return {
            "category": category,
            "sequence": sequence,
            "region": region,
            "ours": run_id(ours_path),
            "fused": fused,
            "values": reported,
        }

    def load(self, paths: list[Path]):
        for task in self.settings.get("baselines") or []:
            paths = [*paths, *self.layout.eval_dir(task).glob(f"{task}.*.json")]
        runs = self.settings.get("runs")
        chosen = [p for p in paths if run_id(p) in runs] if runs else paths
        videos = {}
        for path in sorted(chosen):
            payload = json.loads(path.read_text())
            result = payload["results"][0]
            videos.setdefault(payload["sequence"], {})[variant(result)] = (path, result)
        return [self._video(sequence, variants) for sequence, variants in videos.items()]

    def plot(self, data, out_dir: Path, **opts) -> list[Path]:
        return []

    # one table row of an object's values
    @staticmethod
    def _cells(values, region):
        shape = [values[f"acc_{region}_{key}"] for key in SHAPE]
        return [*shape, *(values[key] for key in TEXTURE)]

    def table(self, data, out_dir: Path, **opts) -> list[Path]:
        columns = [*SHAPE, *TEXTURE]
        head = ["| Object | " + " | ".join(HEADER[c] for c in columns) + " |"]
        head.append("|---" * (len(columns) + 1) + "|")
        lines = ["# Multi view baselines against SAM3D per frame and ours", ""]
        means = {}
        for video in data:
            region = video["region"]
            lines += ["", f"## {video['category']} `{video['sequence']}`", ""]
            lines += [f"Shape on the {region} cloud, ours run `{video['ours']}`.", "", *head]
            for label, values in video["values"].items():
                cells = self._cells(values, region)
                lines.append(f"| {label} | " + " | ".join(f"{v:.3f}" for v in cells) + " |")
                key = label.split(" (")[0]
                means.setdefault(key, []).append(cells)
            lines += ["", "Fused frames:", ""]
            for label, (run, frames) in sorted(video["fused"].items()):
                shown = ", ".join(frames) if len(frames) <= 10 else f"{len(frames)} frames"
                lines.append(f"- {label} `{run}`: {shown}")
        lines += ["", "## Mean over the videos", "", *head]
        for key, rows in means.items():
            mean = np.nanmean(np.asarray(rows, np.float64), axis=0)
            lines.append(f"| {key} ({len(rows)}) | " + " | ".join(f"{v:.3f}" for v in mean) + " |")
        markdown = out_dir / "mv_sam3d.md"
        markdown.write_text("\n".join(lines) + "\n")

        summary = out_dir / "mv_sam3d.csv"
        keys = sorted({k for video in data for v in video["values"].values() for k in v})
        with open(summary, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["sequence", "object", *keys])
            for video in data:
                for label, values in video["values"].items():
                    writer.writerow([video["sequence"], label, *(values.get(k) for k in keys)])
        return [markdown, summary]

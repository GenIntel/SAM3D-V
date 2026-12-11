"""
Measures every sculpting run against SAM3D per frame on shape, pose and texture.

Two rows per video on the run's frames: SAM3D's frames of the recorded per frame run, and ours, the
sculpt of the record after the frame plus its fill, each unit's cells from the last accepted frame
that saw it, starting from the burn-in's anchor, without those the sculpt holds or the record calls
empty (a rejected frame keeps the last accepted object). Both rows are reported from the first frame
after the burn-in. Both are measured by lib/measurement.py, the same measurement as the
consistency reporter. Beside the shared tables: accuracy per region, the frames ours beats SAM3D's
same frame, our final object against SAM3D's best and worst frame, and the frames the gate accepted.

Writes under <dataset.root_dir>/eval/sculpting/report/: sculpting.md (the tables over every object,
the best mean of each column in bold, accuracy per object and region, and the videos whose cloud
holds more than the object), sculpting.csv (per object and row), shape.png, sculpt.png, pose.png and
texture.png (every object's figure of that kind), and per object <category>/ with its own tables,
frames.csv and four figures.

    sam3dv results sculpting -c tasks/sculpting
"""

import json
from pathlib import Path

import numpy as np
from plyfile import PlyData

from core import meta as meta_io
from core.base_results import RESULTS, BaseResults
from core.config_utils import section
from core.layout import Layout
from lib import dtc, sculpting
from lib import measurement as measure
from lib import shape_score as score
from lib import visibility_labeling as vis
from lib import voxel as voxel_lib
from lib.evidence import Evidence
from lib.pose import frames_of
from reporters.warm_start import _category
from tasks.visibility_labeling import VisibilityLabelingTask
from tasks.visibility_probe import SIDES

# the task whose per frame run is the baseline
BASELINE = "per_frame_reconstruction"
# the rows and their names
ROWS = ("sam3d", "ours")
LABELS = {"sam3d": "SAM3D per frame", "ours": "sculpting (ours)"}


# run id of record
def run_id(path):
    return path.stem.split(".")[-1]


# subset of record
def subset_of(path):
    return path.stem.split(".")[1]


# read cloud points
def _cloud(path):
    vertex = PlyData.read(str(path))["vertex"]
    return np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=1).astype(np.float64)


# the ground truth cloud with seen flags
def truth_of(layout, raw_dir, subset, category, sequence):
    meta = meta_io.load_meta(layout.sequence_meta_file(subset, category, sequence, processed=True))
    cloud = layout.root / "point_cloud" / subset / category / f"{sequence}.ply"
    if "T_world_object" not in meta:
        return score.Truth(_cloud(cloud))
    pose = np.asarray(meta["T_world_object"])
    vertices, faces = dtc.mesh_world(dtc.model_path(raw_dir, meta["model"]), pose)
    scene = dtc.raycast_scene(vertices, faces)
    return score.Truth(_cloud(cloud), lambda p: dtc.seen_counts(scene, p, meta["frames"]) > 0)


# frame loader on the dataset's masks, depths, cameras and a run's pointmaps
def labeler_of(layout, dataset, border, subset, sequence, folder):
    labeler = VisibilityLabelingTask()
    labeler.variants = {"mask": dataset.get("mask_type"), "depth": dataset.get("depth_type")}
    labeler.border, labeler.reference, labeler.stride = border, "moge", 1
    labeler.layout, labeler.folder = layout, folder
    _, labeler.meta = labeler._get_frames_meta(layout, subset, sequence)
    return labeler


# MoGe's camera onto the true one, per frame, none where the dataset has no depth
def camera_fixes(labeler, frames):
    fixes = []
    for frame in frames:
        meta = labeler.meta[frame["frame"]]
        if meta_io.rpath(meta, "depth", labeler.variants["depth"]) is None:
            fixes.append(None)
            continue
        meta, _, depth = labeler._mask_and_depth(frame["frame"])
        pointmap = labeler._load_pointmap(frame)
        fixes.append(score.camera_fix(pointmap, depth, meta["camera"], meta["size"]))
    return fixes


# every frame's full size cells
def keys_of(folder, frames):
    return [
        voxel_lib.restore(
            voxel_lib.keys(voxel_lib.load(folder / f["frame"], "processed")), measure.downsample(f)
        )
        for f in frames
    ]


# a frame's seen cells, from its probe units or its labels
def _seen(folder, keys, probe):
    if probe is None:
        labels = np.load(folder / "visibility.npz")
        return voxel_lib.keys(labels["cells"][labels["cell_labels"] == vis.SEEN])
    stage = int(probe["stage"])
    saved = np.load(folder / "probe.npz")
    seen = saved[f"stage{stage}_tokens"][saved[f"stage{stage}_visibility"] >= probe["threshold"]]
    side = SIDES[stage]
    units = np.ravel_multi_index(
        (voxel_lib.unpack(keys) // (voxel_lib.GRID // side)).T, (side,) * 3
    )
    return keys[np.isin(units, seen)]


# frames the burn-in leaves out
def burn_in_frames(result):
    return (result["sculpting"].get("burn_in") or {}).get("frames", 0)


# our row of a sculpting run: the sculpt and its fill from the last frame that saw each unit,
# without the cells the record calls empty; a rejected frame keeps the last accepted object and its
# scale
def ours_row(result, frames, folder):
    options = result["sculpting"]
    probe = options.get("probe")
    side = SIDES[int(probe["stage"])] if probe else SIDES[2]
    start = min(burn_in_frames(result), len(frames) - 1)
    anchor = (options.get("burn_in") or {}).get("anchor")
    fill = voxel_lib.keys(voxel_lib.load(folder / anchor, "processed")) if anchor else None
    sculpts, objects, meshes, poses, last = [], [], [], [], frames[max(start - 1, 0)]
    for f in frames[start:]:
        record = Evidence(**options["evidence"]).load(folder / f["frame"] / "evidence.npz")
        sculpt = record.sculpt(options["sculpt_views"])
        if f.get("added", True):
            last = f
            keys = voxel_lib.keys(voxel_lib.load(folder / last["frame"], "processed"))
            seen = _seen(folder / last["frame"], keys, probe)
            fill = sculpting.update_fill(keys if fill is None else fill, keys, seen, side)
        sculpts.append(sculpt)
        objects.append(np.concatenate([sculpt, record.fill(fill, sculpt)]))
        meshes.append((folder / last["frame"], None))
        # shown object's scale and factor
        poses.append({**f, "scale": last["scale"], "downsample_factor": measure.downsample(last)})
    shown = [[items[0]] * start + items for items in (poses, objects, meshes, sculpts)]
    return measure.Row(shown[0], [f["rotation"] for f in frames], shown[1], shown[2], shown[3])


# the latest record of each sequence
def latest(paths):
    found = {}
    for path in sorted(paths):
        found[json.loads(path.read_text())["sequence"]] = path
    return sorted(found.values())


# shape, texture, flips and pose of the rows of one video, SAM3D's row giving the pointmaps
# and the flip allowance of every row
def measure_video(
    rows, sources, sequence, truth, labeler, metas, settings, cache, strides, mask, start=0
):
    names = [meta["name"] for meta in metas]
    # flagged cloud, median start
    median = measure.cloud_ratio(rows["sam3d"].keys[0], truth) > score.CLOUD_RATIO
    signature = [names, truth.cell, len(truth.points), int(truth.seen.sum())]
    signature += ["median start"] if median else []
    series, missing = {}, {}
    for name, row in rows.items():
        series[name] = measure.cached(cache / f"{sources[name]}.{sequence}.{name}.json", signature)
        if series[name] is None:
            missing[name] = row
    if missing:
        views = measure.photo_views(labeler.layout, metas, mask)
        measured = measure.measure(
            missing,
            truth,
            views,
            settings["every"],
            settings["workers"],
            settings["fit_workers"],
            median,
        )
        for name in missing:
            measure.keep(
                cache / f"{sources[name]}.{sequence}.{name}.json", signature, measured[name]
            )
            series[name] = measured[name]
    cameras = [meta["camera"] for meta in metas]
    turns = [camera["R"] for camera in cameras]
    fixes = camera_fixes(labeler, rows["sam3d"].frames)
    flips, allowance = {}, None
    for name in sorted(rows, key=lambda n: n != "sam3d"):
        row = rows[name]
        kinds, found = measure.flip_kinds(row.rotations, turns, row.keys, strides, allowance)
        flips[name] = kinds[start:]
        allowance = found if allowance is None else allowance
        series[name].update(
            measure.world_series(row.frames, row.rotations, fixes, cameras, truth.cell)
        )
    # rows after the burn-in
    series = {name: measure.crop(values, start) for name, values in series.items()}
    return series, flips


# accuracy per object and region
def _regions(videos):
    lines = [
        "| Object | Region | SAM3D | Ours | Wins | Final object, ours / SAM3D best / worst "
        "| Accepted |",
        "|---|---|---|---|---|---|---|",
    ]
    for video in videos:
        head, series = video["head"], video["series"]
        for region in head["regions"]:
            sam3d = np.asarray(series["sam3d"][f"acc_{region}_f_{measure.TAU}"], np.float64)
            ours = np.asarray(series["ours"][f"acc_{region}_f_{measure.TAU}"], np.float64)
            both = np.isfinite(sam3d) & np.isfinite(ours)
            wins = f"{int((ours[both] > sam3d[both]).sum())}/{int(both.sum())}"
            final = f"{ours[-1]:.3f} / {np.nanmax(sam3d):.3f} / {np.nanmin(sam3d):.3f}"
            lines.append(
                f"| {head['category']} | {region} | {np.nanmean(sam3d):.3f} ± "
                f"{np.nanstd(sam3d):.3f} | {np.nanmean(ours):.3f} ± {np.nanstd(ours):.3f} "
                f"| {wins} | {final} | {head['accepted']}/{len(video['names'])} |"
            )
    return lines


@RESULTS.register("sculpting")
class SculptingResults(BaseResults):
    """Measure each sculpting run against SAM3D per frame on the same frames."""

    def __init__(self, layout, raw_dir, settings, dataset, border, strides):
        self.layout, self.raw_dir, self.settings = layout, raw_dir, settings
        self.dataset, self.border, self.strides = dataset, border, strides

    @classmethod
    def from_config(cls, cfg, **common):
        options = section(cfg, "tasks", "sculpting")
        strides = list(options["strides"]) if options.get("temporal_window") else [1]
        return cls(
            Layout.from_config(cfg),
            section(cfg, "dataset").get("raw_dir"),
            options["report"],
            section(cfg, "dataset"),
            options["seen"]["border_pixels"],
            strides,
        )

    # one video's two rows measured
    def _video(self, path):
        payload = json.loads(path.read_text())
        sequence, subset, run = payload["sequence"], subset_of(path), run_id(path)
        category = _category(self.layout, subset, sequence)
        result = payload["results"][0]
        ours = frames_of(payload, sequence, result["method"])
        names = [f["frame"] for f in ours]
        raw_run = result["raw_run"]
        record = self.layout.eval_dir(BASELINE) / f"{BASELINE}.{subset}.{raw_run}.json"
        raw = {f["frame"]: f for f in frames_of(json.loads(record.read_text()), sequence, "sam3d")}
        raw_frames = [raw[name] for name in names]
        folder = self.layout.eval_dir("sculpting") / run / result["method"] / sequence
        raw_folder = self.layout.eval_dir(BASELINE) / raw_run / "sam3d" / sequence
        labeler = labeler_of(self.layout, self.dataset, self.border, subset, sequence, raw_folder)
        print(f"  {category} {sequence} run {run}, {len(names)} frames")

        rows = {
            "sam3d": measure.Row(
                raw_frames,
                [f["rotation"] for f in raw_frames],
                keys_of(raw_folder, raw_frames),
                [(raw_folder / n, None) for n in names],
            ),
            "ours": ours_row(result, ours, folder),
        }
        sources = {"sam3d": raw_run, "ours": run}
        truth = truth_of(self.layout, self.raw_dir, subset, category, sequence)
        metas = [labeler.meta[name] for name in names]
        cache = self.layout.eval_dir("sculpting") / self.settings["cache"]
        start = burn_in_frames(result)
        series, flips = measure_video(
            rows,
            sources,
            sequence,
            truth,
            labeler,
            metas,
            self.settings,
            cache,
            self.strides,
            self.dataset.get("mask_type"),
            start,
        )
        kept = ours[start:]
        head = {
            "category": category,
            "sequence": sequence,
            "run": run,
            "runs": sources,
            "accepted": sum(bool(f.get("added", True)) for f in kept),
            "regions": list(truth.regions),
            "cloud_ratio": measure.cloud_ratio(rows["sam3d"].keys[0], truth),
            "halved": {"sam3d": measure.halved(raw_frames[start:]), "ours": measure.halved(kept)},
        }
        region = measure.main_region(truth.regions)
        return {
            "head": head,
            "names": names[start:],
            "series": series,
            "flips": flips,
            "region": region,
        }

    def load(self, paths: list[Path]):
        runs = self.settings.get("runs")
        chosen = [p for p in sorted(paths) if run_id(p) in runs] if runs else latest(paths)
        return [self._video(path) for path in chosen]

    # each object's per frame values, figures and tables with its accuracy per region, and one
    # mosaic per kind of figure
    def plot(self, data, out_dir: Path, **opts) -> list[Path]:
        written = []
        for video in data:
            extra = ["", f"*Shape accuracy F@{measure.TAU} per region*", "", *_regions([video])]
            written += measure.write_video(out_dir, video, data, ROWS, LABELS, "sculpting", extra)
        if self.settings.get("mosaics"):
            written += measure.draw_mosaics(out_dir, data, LABELS)
        return written

    # the tables over every object, accuracy per object and region, and the csv
    def table(self, data, out_dir: Path, **opts) -> list[Path]:
        summary = out_dir / "sculpting.csv"
        measure.write_summary(summary, data, ROWS)
        lines = ["# Sculpting measurement", ""]
        lines += [", ".join(f"{v['head']['category']} `{v['head']['run']}`" for v in data)]
        lines += measure.cloud_notes(data)
        lines += measure.halved_notes(data)
        lines += ["", *measure.tables(data, ROWS, LABELS)]
        lines += ["", "## Sculpt over the video", "", *measure.sculpt_table(data, LABELS)]
        lines += [
            "",
            f"## Shape accuracy F@{measure.TAU} per object and region",
            "",
            *_regions(data),
        ]
        markdown = out_dir / "sculpting.md"
        markdown.write_text("\n".join(lines) + "\n")
        return [summary, markdown]

"""
Measures Stream3D's chunk objects on the consistency tables' shape, pose and texture measures.

One output per chunk: each chunk's object is a row frame and consecutive chunks are consecutive
frames. Stream3D's pose is in the camera of the chunk's pose frame, the first frame of its stage 1
bundle. Four rows per video, all measured by lib/measurement.py as the consistency reporter
measures its rows, one output per chunk each:
    stream3d     every chunk's object, its world pose through a camera fix of Depth Anything 3's
                 pointmap of the pose frame, the pointmap Stream3D gave SAM3D, against the dataset
                 depth, and the pose frame's true camera
    sam3d_pose   SAM3D per frame of the video's per frame run at each chunk's pose frame
    sam3d_last   SAM3D per frame at each chunk's last frame, the newest frame the chunk saw
    ours_last    sculpting at each chunk's last frame, the object the sculpting reporter measures
The SAM3D and sculpting rows take their world pose through MoGe's pointmap of their frame, as the
consistency reporter fixes them. Texture accuracy renders every output into every frame of the per
frame run, as the other rows. Flips run the offline detector with the jump allowance of SAM3D's row
over every frame of the video. Beside the tables' series, the stream3d row keeps its world size over
SAM3D's at the same pose frame and the gap of the two world centres, a check of the camera fix.

Writes under the out dir: stream3d_consistency.md (the tables over every video with F@2 pooled over
every output), stream3d_consistency.csv (per video and row), and per video <category>/ with
frames.csv (every chunk's series per row, with its flip kind) and chunks.csv (each chunk's frames).

    sam3dv results stream3d_consistency -c tasks/stream3d \
        --set 'tasks.stream3d.consistency.raw_runs=[<run>]' \
        --set 'tasks.stream3d.consistency.ours_runs=[<run>]'
"""

import csv
import json
from pathlib import Path

import numpy as np

from core import meta as meta_io
from core.base_results import RESULTS, BaseResults
from core.config_utils import section
from core.errors import ConfigError
from core.layout import Layout
from lib import measurement as measure
from lib import shape_score as score
from lib import visibility_labeling as vis
from lib import voxel as voxel_lib
from lib.pose import frames_of, to_matrix
from reporters.sculpting import (
    camera_fixes,
    keys_of,
    labeler_of,
    latest,
    ours_row,
    run_id,
    subset_of,
    truth_of,
)
from reporters.warm_start import _category

# the task whose runs give SAM3D's frames, and the one giving ours
BASELINE, OURS = "per_frame_reconstruction", "sculpting"
# the rows and their names
ROWS = ("stream3d", "sam3d_pose", "sam3d_last", "ours_last")
LABELS = {
    "stream3d": "Stream3D (per chunk)",
    "sam3d_pose": "SAM3D per frame at the chunks' pose frames",
    "sam3d_last": "SAM3D per frame at the chunks' last frames",
    "ours_last": "sculpting (ours) at the chunks' last frames",
}
# the rows standing at the pose frames, the others at the last frames
AT_POSE = ("stream3d", "sam3d_pose")
# Stream3D's depth files of the stream
STREAM, DA3 = "scene/stream/da3/results_output", "frame_{}.npz"
# the second tolerance the paper's table reads, cells
TAU_WIDE = 2


# a chunk's object packed cells at full size
def _chunk_keys(folder, chunk):
    cells = voxel_lib.keys(voxel_lib.load(folder, "processed"))
    return voxel_lib.restore(cells, measure.downsample(chunk))


# Depth Anything 3's pointmap of one stream frame in SAM3D's camera convention, x left, y up
def _da3_pointmap(path):
    saved = np.load(path)
    depth, k = np.asarray(saved["depth"], np.float64), np.asarray(saved["intrinsics"], np.float64)
    rows, cols = np.indices(depth.shape, dtype=np.float64)
    xyz = np.stack(
        [-(cols - k[0, 2]) * depth / k[0, 0], -(rows - k[1, 2]) * depth / k[1, 1], depth], axis=2
    )
    height, width = depth.shape
    normalised = np.array(
        [[k[0, 0] / width, 0.0, k[0, 2] / width], [0.0, k[1, 1] / height, k[1, 2] / height]]
    )
    return xyz, normalised


# DA3's camera onto the true one at every chunk's pose frame, none where the dataset has no depth
def _da3_fixes(labeler, work, names, poses):
    fixes = []
    for name in poses:
        if meta_io.rpath(labeler.meta[name], "depth", labeler.variants["depth"]) is None:
            fixes.append(None)
            continue
        meta, mask, depth = labeler._mask_and_depth(name)
        xyz, normalised = _da3_pointmap(work / STREAM / DA3.format(names.index(name)))
        frame = vis.Frame(xyz, mask, depth, meta["camera"], normalised, labeler.border)
        fixes.append(score.camera_fix(frame, depth, meta["camera"], meta["size"]))
    return fixes


# world centre and size of every output, nan without a camera fix
def _world(row, fixes, cameras):
    found = []
    for frame, rotation, fix, camera in zip(row.frames, row.rotations, fixes, cameras):
        if fix is None:
            found.append((np.full(3, np.nan), np.nan))
            continue
        pose = (
            to_matrix(rotation)[0],
            np.asarray(frame["translation"], np.float64).reshape(3),
            np.mean(frame["scale"]) / measure.downsample(frame),
        )
        found.append(score.world_pose(pose, fix, camera))
    return found


# a row's outputs at the given frame indices
def _pick(row, picked):
    sculpt = None if row.sculpt is None else [row.sculpt[i] for i in picked]
    return measure.Row(
        [row.frames[i] for i in picked],
        [row.rotations[i] for i in picked],
        [row.keys[i] for i in picked],
        [row.meshes[i] for i in picked],
        sculpt,
    )


@RESULTS.register("stream3d_consistency")
class Stream3DConsistencyResults(BaseResults):
    """Measure every Stream3D run's chunk objects against SAM3D and ours at the chunks' frames."""

    records = "stream3d"

    def __init__(self, layout, raw_dir, settings, dataset, strides):
        self.layout, self.raw_dir, self.settings = layout, raw_dir, settings
        self.dataset, self.strides = dataset, strides
        self._listed = {}

    @classmethod
    def from_config(cls, cfg, **common):
        options = section(cfg, "tasks", "stream3d")["consistency"]
        strides = list(options["strides"]) if options.get("temporal_window") else [1]
        dataset = section(cfg, "dataset")
        return cls(Layout.from_config(cfg), dataset.get("raw_dir"), options, dataset, strides)

    # a listed run of a task on a sequence, the listed records read once
    def _run(self, task, key, subset, sequence):
        if task not in self._listed:
            self._listed[task] = {}
            for run in self.settings[key]:
                path = self.layout.eval_dir(task) / f"{task}.{subset}.{run}.json"
                if path.is_file():
                    payload = json.loads(path.read_text())
                    self._listed[task][payload["sequence"]] = (run, payload)
        if sequence not in self._listed[task]:
            raise ConfigError(f"no listed {task} run of {sequence!r}")
        return self._listed[task][sequence]

    # the four rows of one Stream3D run's video
    def _video(self, path):
        payload = json.loads(path.read_text())
        sequence, subset, run = payload["sequence"], subset_of(path), run_id(path)
        result = payload["results"][0]
        category = _category(self.layout, subset, sequence)
        raw, raw_payload = self._run(BASELINE, "raw_runs", subset, sequence)
        ours, ours_payload = self._run(OURS, "ours_runs", subset, sequence)
        every = frames_of(raw_payload, sequence, "sam3d")
        names = [f["frame"] for f in every]
        if names != result["frames"]:
            raise ConfigError(f"{path.name} streams other frames than per frame run {raw}")
        ours_result = ours_payload["results"][0]
        ours_frames = frames_of(ours_payload, sequence, ours_result["method"])
        if [f["frame"] for f in ours_frames] != names or ours_result.get("raw_run") != raw:
            raise ConfigError(f"sculpting run {ours} is not on per frame run {raw}")
        raw_folder = self.layout.eval_dir(BASELINE) / raw / "sam3d" / sequence
        ours_folder = self.layout.eval_dir(OURS) / ours / ours_result["method"] / sequence
        work = path.parent / run / sequence
        labeler = labeler_of(
            self.layout, self.dataset, self.settings["border_pixels"], subset, sequence, raw_folder
        )
        chunks = result["chunks"]
        frames = {
            "pose": [chunk["stage1"][0] for chunk in chunks],
            "last": [chunk["frames"][-1] for chunk in chunks],
        }
        print(f"  {category} {sequence} run {run}, {len(chunks)} chunks, per frame run {raw}")

        # rows, one output per chunk
        every_keys = keys_of(raw_folder, every)
        sam3d = measure.Row(
            every,
            [f["rotation"] for f in every],
            every_keys,
            [(raw_folder / n, None) for n in names],
        )
        index = {kind: [names.index(n) for n in shown] for kind, shown in frames.items()}
        rows = {
            "stream3d": measure.Row(
                [{**c, "frame": p} for c, p in zip(chunks, frames["pose"])],
                [c["rotation"] for c in chunks],
                [_chunk_keys(work / "chunks" / c["chunk"], c) for c in chunks],
                [(work / "chunks" / c["chunk"], None) for c in chunks],
            ),
            "sam3d_pose": _pick(sam3d, index["pose"]),
            "sam3d_last": _pick(sam3d, index["last"]),
            "ours_last": _pick(ours_row(ours_result, ours_frames, ours_folder), index["last"]),
        }
        sources = {"stream3d": run, "sam3d_pose": raw, "sam3d_last": raw, "ours_last": ours}

        # shape and texture, cached, every output against every frame's photo
        truth = truth_of(self.layout, self.raw_dir, subset, category, sequence)
        median = measure.cloud_ratio(every_keys[0], truth) > score.CLOUD_RATIO
        signature = [[c["chunk"] for c in chunks], frames, names, truth.cell, len(truth.points)]
        signature += [int(truth.seen.sum()), self.settings["every"]]
        signature += ["median start"] if median else []
        cache = self.layout.eval_dir("stream3d") / self.settings["cache"]
        series, missing = {}, {}
        for name, row in rows.items():
            series[name] = measure.cached(cache / f"{sources[name]}.{run}.{name}.json", signature)
            if series[name] is None:
                missing[name] = row
        if missing:
            metas = [labeler.meta[n] for n in names]
            measured = measure.measure(
                missing,
                truth,
                measure.photo_views(self.layout, metas, self.dataset.get("mask_type")),
                self.settings["every"],
                self.settings["workers"],
                self.settings["fit_workers"],
                median,
            )
            for name in missing:
                measure.keep(
                    cache / f"{sources[name]}.{run}.{name}.json", signature, measured[name]
                )
                series[name] = measured[name]

        # flips against SAM3D's allowance over every frame, and the world pose
        cameras = {
            kind: [labeler.meta[n]["camera"] for n in shown] for kind, shown in frames.items()
        }
        every_turns = [labeler.meta[n]["camera"]["R"] for n in names]
        full, allowance = measure.flip_kinds(sam3d.rotations, every_turns, every_keys, self.strides)
        moge = camera_fixes(labeler, every)
        fixes = {
            "stream3d": _da3_fixes(labeler, work, names, frames["pose"]),
            "sam3d_pose": [moge[i] for i in index["pose"]],
            "sam3d_last": [moge[i] for i in index["last"]],
            "ours_last": [moge[i] for i in index["last"]],
        }
        flips = {}
        for name, row in rows.items():
            shown = cameras["pose" if name in AT_POSE else "last"]
            turns = [camera["R"] for camera in shown]
            found = measure.flip_kinds(row.rotations, turns, row.keys, self.strides, allowance)
            flips[name] = found[0]
            series[name].update(
                measure.world_series(row.frames, row.rotations, fixes[name], shown, truth.cell)
            )

        # the camera fix against SAM3D's at the same pose frame
        mine = _world(rows["stream3d"], fixes["stream3d"], cameras["pose"])
        theirs = _world(rows["sam3d_pose"], fixes["sam3d_pose"], cameras["pose"])
        series["stream3d"]["fix_size_over_sam3d"] = [a[1] / b[1] for a, b in zip(mine, theirs)]
        series["stream3d"]["fix_centre_gap_cells"] = [
            float(np.linalg.norm(a[0] - b[0])) / truth.cell for a, b in zip(mine, theirs)
        ]

        head = {"category": category, "sequence": sequence, "run": run, "runs": sources}
        head["halved"] = {name: measure.halved(row.frames) for name, row in rows.items()}
        head["cloud_ratio"] = measure.cloud_ratio(every_keys[0], truth)
        head["fixed"] = {name: sum(f is not None for f in found) for name, found in fixes.items()}
        head["full_flips"] = full
        return {
            "head": head,
            "names": [c["chunk"] for c in chunks],
            "chunks": chunks,
            "frames": frames,
            "series": series,
            "flips": flips,
            "region": measure.main_region(truth.regions),
        }

    def load(self, paths: list[Path]):
        runs = self.settings.get("runs")
        chosen = [p for p in sorted(paths) if run_id(p) in runs] if runs else latest(paths)
        return [self._video(path) for path in chosen]

    # each video's per chunk values and chunk frames
    def plot(self, data, out_dir: Path, **opts) -> list[Path]:
        written = []
        for video in data:
            folder = measure.video_folder(out_dir, video, data)
            folder.mkdir(parents=True, exist_ok=True)
            frames = folder / "frames.csv"
            measure.write_frames(frames, video["names"], video["series"], video["flips"], ROWS)
            listed = folder / "chunks.csv"
            with open(listed, "w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(("chunk", "pose_frame", "first_frame", "last_frame"))
                shown = zip(video["chunks"], video["frames"]["pose"])
                for chunk, pose in shown:
                    writer.writerow((chunk["chunk"], pose, chunk["frames"][0], chunk["frames"][-1]))
            written += [frames, listed]
        return written

    # the tables over every video, F@2 pooled over every output, flips of SAM3D over every frame,
    # the camera fix check, and the csv
    def table(self, data, out_dir: Path, **opts) -> list[Path]:
        summary = out_dir / "stream3d_consistency.csv"
        measure.write_summary(summary, data, ROWS)
        counts = [len(v["names"]) for v in data]
        lines = ["# Stream3D per chunk, consistency measures", ""]
        lines += [
            f"{len(data)} videos, {sum(counts)} chunk outputs, "
            f"{min(counts)} to {max(counts)} per video",
            "",
        ]
        lines += measure.cloud_notes(data) + measure.halved_notes(data)
        lines += ["", *measure.tables(data, ROWS, LABELS), ""]
        lines += [
            f"| Method | Shape accuracy, F@{TAU_WIDE} pooled ↑ | outputs with a world pose |",
            "|---|---|---|",
        ]
        for row in ROWS:
            pooled = np.concatenate(
                [v["series"][row][f"acc_{v['region']}_f_{TAU_WIDE}"] for v in data]
            )
            fixed = sum(v["head"]["fixed"][row] for v in data)
            lines.append(
                f"| {LABELS[row]} | {measure.nanmean(pooled):.3f} | {fixed}/{sum(counts)} |"
            )
        full = [v["head"]["full_flips"] for v in data]
        canon = np.mean([measure.flip_share(kinds, measure.CANONICAL) for kinds in full])
        pose = np.mean([measure.flip_share(kinds, ("pose",)) for kinds in full])
        ratio = np.concatenate([v["series"]["stream3d"]["fix_size_over_sam3d"] for v in data])
        gap = np.concatenate([v["series"]["stream3d"]["fix_centre_gap_cells"] for v in data])
        lines += [
            "",
            f"SAM3D per frame over every frame of the same videos: canonical flips {canon:.1f} %, "
            f"pose flips {pose:.1f} % (mean over videos).",
            "",
            "Camera fix check, Stream3D's world pose through DA3 against SAM3D's through MoGe at "
            f"the same pose frame: world size ratio median {np.nanmedian(ratio):.3f} "
            f"(quartiles {np.nanpercentile(ratio, 25):.3f}, {np.nanpercentile(ratio, 75):.3f}), "
            f"world centre gap median {np.nanmedian(gap):.2f} cells "
            f"(quartiles {np.nanpercentile(gap, 25):.2f}, {np.nanpercentile(gap, 75):.2f}).",
        ]
        markdown = out_dir / "stream3d_consistency.md"
        markdown.write_text("\n".join(lines) + "\n")
        return [summary, markdown]

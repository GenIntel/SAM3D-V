"""
Measures SAM3D per frame, the warm starts and sculpting on the same frames of every
video, for the tables of SAM3D's limits and of the warm start ablation.

Anchored on the per frame runs: every `dataset.frame_stride`-th frame of a run is measured. Five
rows, each read from its records:
    sam3d        the per frame run
    pose_only    the latest warm start run with the pose groups by RePaint and the same frames
    shape_only   the same with the shape by RePaint
    full         the same with every group by SDEdit
    ours         the latest sculpting run on this per frame run with the same frames, the sculpt
                 and its fill as the sculpting reporter builds them
With `read_runs` set only the listed runs are read. A row without a matching run stays empty. Every
row is measured by lib/measurement.py, the same measurement as the sculpting reporter. When ours ran
with a burn-in, every row is reported from the first frame after it.

Writes under <dataset.root_dir>/eval/consistency/report/: consistency.md (SAM3D against our methods
and the warm start ablation over every object, the best mean of each column in bold, and the videos
whose cloud holds more than the object), consistency.csv (per object and row), shape.png,
sculpt.png, pose.png and texture.png (every object's figure of that kind under a header saying how
to read it), and per object <category>/ with consistency.md (its tables), frames.csv and its four
figures.

    sam3dv results consistency -c tasks/consistency
"""

import json
from pathlib import Path

from core.base_results import RESULTS, BaseResults
from core.config_utils import section
from core.layout import Layout
from lib import measurement as measure
from lib.pose import frames_of
from reporters.sculpting import (
    burn_in_frames,
    keys_of,
    labeler_of,
    latest,
    measure_video,
    ours_row,
    run_id,
    subset_of,
    truth_of,
)
from reporters.warm_start import _category

# the task whose runs anchor every video
BASELINE = "per_frame_reconstruction"
# the rows of every table, in order, and their names
ROWS = ("sam3d", "pose_only", "shape_only", "full", "ours")
LABELS = {
    "sam3d": "SAM3D per frame",
    "pose_only": "warm start, pose only (RePaint)",
    "shape_only": "warm start, shape only (RePaint)",
    "full": "warm start, full (SDEdit)",
    "ours": "sculpting (ours)",
}
# the rows of SAM3D against our methods, and of the warm start ablation
TABLE_1 = ("sam3d", "ours")
TABLE_2 = ("sam3d", "pose_only", "shape_only", "full")
# the task and the setting each read row comes from
POSE_GROUPS = {"6drotation_normalized", "translation", "scale"}
SOURCES = {
    "pose_only": ("warm_start", ("repaint", POSE_GROUPS)),
    "shape_only": ("warm_start", ("repaint", {"shape"})),
    "full": ("warm_start", ("sdedit", {"shape", *POSE_GROUPS, "translation_scale"})),
    "ours": ("sculpting", None),
}
# tasks run over a per frame run, matched to it
ON_RUN = ("sculpting",)
# tasks that fix every frame of a per frame run, the measured frames read from it
WHOLE_RUN = ()


# a warm start record's setting matches
def _setting(result, setting):
    if setting is None:
        return True
    found = result.get("warm_start", {})
    return found.get("mode") == setting[0] and set(found.get("groups", [])) == setting[1]


@RESULTS.register("consistency")
class ConsistencyResults(BaseResults):
    """Measure every method row of the per frame runs' videos on the same frames."""

    records = BASELINE

    def __init__(self, layout, raw_dir, settings, dataset, strides):
        self.layout, self.raw_dir, self.settings = layout, raw_dir, settings
        self.dataset, self.strides = dataset, strides

    @classmethod
    def from_config(cls, cfg, **common):
        options = section(cfg, "tasks", "consistency")
        strides = list(options["strides"]) if options.get("temporal_window") else [1]
        return cls(
            Layout.from_config(cfg),
            section(cfg, "dataset").get("raw_dir"),
            options,
            section(cfg, "dataset"),
            strides,
        )

    # the latest run of a task on the sequence with the measured frames and the setting
    def _read(self, task, setting, subset, sequence, names, raw_run):
        found = None
        listed = self.settings.get("read_runs")
        for path in sorted(self.layout.eval_dir(task).glob(f"{task}.{subset}.*.json")):
            if listed and run_id(path) not in listed:
                continue
            payload = json.loads(path.read_text())
            if payload.get("sequence") != sequence:
                continue
            result = payload["results"][0]
            frames = {f["frame"]: f for f in frames_of(payload, sequence, result["method"])}
            covered = set(names) <= set(frames) if task in WHOLE_RUN else list(frames) == names
            if not covered or not _setting(result, setting):
                continue
            if task in ON_RUN and result.get("raw_run") != raw_run:
                continue
            folder = path.parent / run_id(path) / result["method"] / sequence
            found = (run_id(path), result, [frames[n] for n in names], folder)
        return found

    # every row of one per frame run's video
    def _video(self, path):
        payload = json.loads(path.read_text())
        sequence, subset, raw_run = payload["sequence"], subset_of(path), run_id(path)
        category = _category(self.layout, subset, sequence)
        every = frames_of(payload, sequence, "sam3d")
        stride = self.dataset.get("frame_stride") or 1
        chosen = list(range(0, len(every), stride))
        names = [every[i]["frame"] for i in chosen]
        raw_folder = self.layout.eval_dir(BASELINE) / raw_run / "sam3d" / sequence
        labeler = labeler_of(
            self.layout, self.dataset, self.settings["border_pixels"], subset, sequence, raw_folder
        )
        print(f"  {category} {sequence} run {raw_run}, {len(names)} frames")

        frames = [every[i] for i in chosen]
        rows = {
            "sam3d": measure.Row(
                frames,
                [f["rotation"] for f in frames],
                keys_of(raw_folder, frames),
                [(raw_folder / n, None) for n in names],
            )
        }
        sources, read_frames, start = {"sam3d": raw_run}, {"sam3d": frames}, 0

        # rows read from their own runs
        for row, (task, setting) in SOURCES.items():
            found = self._read(task, setting, subset, sequence, names, raw_run)
            if found is None:
                continue
            run, result, read, folder = found
            sources[row], read_frames[row] = run, read
            if row == "ours":
                rows[row] = ours_row(result, read, folder)
                start = burn_in_frames(result)
                continue
            rows[row] = measure.Row(
                read,
                [f["rotation"] for f in read],
                keys_of(folder, read),
                [(folder / n, None) for n in names],
            )

        truth = truth_of(self.layout, self.raw_dir, subset, category, sequence)
        metas = [labeler.meta[name] for name in names]
        cache = self.layout.eval_dir("consistency") / self.settings["cache"]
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
        head = {"category": category, "sequence": sequence, "run": raw_run, "runs": sources}
        head["halved"] = {row: measure.halved(read[start:]) for row, read in read_frames.items()}
        head["cloud_ratio"] = measure.cloud_ratio(rows["sam3d"].keys[0], truth)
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

    # each object's per frame values, figures and tables, and one mosaic per kind of figure
    def plot(self, data, out_dir: Path, **opts) -> list[Path]:
        written, figures = [], self.settings["figures"]
        for video in data:
            written += measure.write_video(
                out_dir, video, data, ROWS, LABELS, "consistency", figures=figures
            )
        if figures and self.settings.get("mosaics"):
            written += measure.draw_mosaics(out_dir, data, LABELS)
        return written

    # SAM3D against our methods and the warm start ablation over every object, and the csv
    def table(self, data, out_dir: Path, **opts) -> list[Path]:
        summary = out_dir / "consistency.csv"
        measure.write_summary(summary, data, ROWS)
        lines = ["# Consistency measurement", ""]
        lines += [", ".join(f"{v['head']['category']} `{v['head']['run']}`" for v in data)]
        lines += measure.cloud_notes(data)
        lines += measure.halved_notes(data)
        lines += ["", "## Table 1: SAM3D compared to our methods", ""]
        lines += measure.tables(data, TABLE_1, LABELS)
        lines += ["", "## Table 2: warm start", ""]
        lines += measure.tables(data, TABLE_2, {**LABELS, "sam3d": "None (SAM3D per frame)"})
        lines += ["", "## Sculpt over the video", ""]
        lines += measure.sculpt_table(data, LABELS)
        markdown = out_dir / "consistency.md"
        markdown.write_text("\n".join(lines) + "\n")
        return [summary, markdown]

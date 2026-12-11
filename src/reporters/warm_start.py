"""
Reads every warm start record and measures it against the per frame run of its sequence.

One row per run, its setting as recorded, the rotation flips before and after the flip fix, how far
its pose moved from the per frame run, and how steady its shape stayed. Rows go by category and
sequence, each sequence opening with its per frame run measured the same way. Reads the voxels
each run saved.

Writes warm_start.csv and warm_start.md under <dataset.root_dir>/eval/warm_start/report/

    sam3dv results warm_start -c tasks/warm_start
"""

import csv
import json
from pathlib import Path

import numpy as np

from core.base_results import RESULTS, BaseResults
from core.layout import Layout
from lib import voxel as voxel_lib
from lib.pose import angle_between, canonical, frames_of

# frame to frame turn counted as a flip, degrees
FLIP_DEG = 20.0
# the task each warm start is measured against
BASELINE = "per_frame_reconstruction"
# the columns of a row
COLUMNS = (
    "category",
    "sequence",
    "run",
    "mode",
    "t0",
    "weight",
    "groups",
    "flip_fix",
    "flips",
    "flips_fixed",
    "rotation_gap_deg",
    "translation_gap",
    "scale_gap",
    "voxels_last",
    "voxel_iou",
)


# the run id a record file is named after
def _run_id(path):
    return path.stem.split(".")[-1]


# the category whose folder holds the sequence's meta
def _category(layout, subset, sequence):
    found = next(layout.sequences_dir(subset, processed=True).glob(f"*/{sequence}.yaml"), None)
    return found.parent.name if found else None


# the latest per frame record of each sequence
def _baselines(folder):
    found = {}
    for path in sorted(folder.glob("*.json")):
        found[json.loads(path.read_text())["sequence"]] = path
    return found


# frames turning more than a flip from the frame before
def _flips(rotations):
    quaternions = canonical(rotations)
    return int((angle_between(quaternions[1:], quaternions[:-1]) > FLIP_DEG).sum())


# median pose difference to the baseline, frame by frame
def _pose_gap(frames, base):
    rotation = angle_between(
        canonical([f.get("sam3d_rotation", f["rotation"]) for f in frames]),
        canonical([b["rotation"] for b in base]),
    )
    translation = np.linalg.norm(
        np.asarray([f["translation"] for f in frames], np.float64).reshape(len(frames), -1)
        - np.asarray([b["translation"] for b in base], np.float64).reshape(len(base), -1),
        axis=1,
    )
    scale = np.abs(
        np.asarray([f["scale"] for f in frames], np.float64).reshape(len(frames), -1).mean(axis=1)
        - np.asarray([b["scale"] for b in base], np.float64).reshape(len(base), -1).mean(axis=1)
    )
    return {
        "rotation_gap_deg": float(np.median(rotation)),
        "translation_gap": float(np.median(translation)),
        "scale_gap": float(np.median(scale)),
    }


# last frame voxel count and median IoU of neighbouring frames
def _shape(folder, frames):
    cells = [voxel_lib.keys(voxel_lib.load(folder / f["frame"], "raw")) for f in frames]
    iou = [voxel_lib.compare(a, b)["iou"] for a, b in zip(cells[1:], cells[:-1])]
    return {"voxels_last": len(cells[-1]), "voxel_iou": float(np.median(iou))}


# one run measured, against the baseline frames when given
def _row(path, sequence, base=None):
    payload = json.loads(path.read_text())
    result = payload["results"][0]
    frames = frames_of(payload, sequence, result["method"])
    setting = result.get("warm_start", {})
    fixed = setting.get("flip_fix", False)
    row = {
        "sequence": sequence,
        "run": _run_id(path),
        "mode": setting.get("mode", "per frame"),
        "t0": setting.get("t0"),
        "weight": setting.get("weight"),
        "groups": " ".join(setting.get("groups", [])),
        "flip_fix": fixed if setting else None,
        "flips": _flips([f.get("sam3d_rotation", f["rotation"]) for f in frames]),
        "flips_fixed": _flips([f["rotation"] for f in frames]) if fixed else None,
        **_shape(path.parent / _run_id(path) / result["method"] / sequence, frames),
    }
    if base is not None:
        row.update(_pose_gap(frames, base))
    return row


# a cell as text, blank when not measured
def _text(value):
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


@RESULTS.register("warm_start")
class WarmStartResults(BaseResults):
    """Measure each warm start run against the per frame run of its sequence."""

    def __init__(self, layout):
        self.layout = layout

    @classmethod
    def from_config(cls, cfg, **common):
        return cls(Layout.from_config(cfg))

    def load(self, paths: list[Path]):
        runs = {}
        for path in paths:
            payload = json.loads(path.read_text())
            sequence = payload["sequence"]
            category = _category(self.layout, payload["subset"], sequence)
            runs.setdefault((category or "", sequence), []).append(path)
        baselines = _baselines(self.layout.eval_dir(BASELINE))
        rows = []
        for (category, sequence), found in sorted(runs.items()):
            if sequence not in baselines:
                print(f"  no {BASELINE} run for {sequence}, skipped")
                continue
            base_path = baselines[sequence]
            base_payload = json.loads(base_path.read_text())
            base = frames_of(base_payload, sequence, base_payload["results"][0]["method"])
            measured = [_row(base_path, sequence)]
            measured += [_row(path, sequence, base) for path in sorted(found)]
            rows += [{"category": category or None, **row} for row in measured]
        return rows

    # no visual
    def plot(self, data, out_dir: Path, **opts) -> list[Path]:
        return []

    # result is csv and markdown table
    def table(self, data, out_dir: Path, **opts) -> list[Path]:
        table = out_dir / "warm_start.csv"
        with open(table, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(COLUMNS)
            for row in data:
                writer.writerow([_text(row.get(column)) for column in COLUMNS])

        summary = out_dir / "warm_start.md"
        lines = ["# Warm start", "", "| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
        for row in data:
            lines.append("| " + " | ".join(_text(row.get(column)) for column in COLUMNS) + " |")
        summary.write_text("\n".join(lines) + "\n")
        return [table, summary]

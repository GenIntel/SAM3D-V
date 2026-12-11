"""
Reads every visibility labeling record and sums up how each sequence was labeled.

One row per run: the pose its labels are cast from, the frames the gate kept, the gate and the
median soft VSD, the shares of seen, not seen and unknown cells and tokens, and how far the fit
moved SAM3D's pose. Every number is over the kept frames, the shares pooled over their counts.
Rows go by category and sequence.

Writes visibility_labeling.csv and visibility_labeling.md under
<dataset.root_dir>/eval/visibility_labeling/report/

    sam3dv results visibility_labeling -c tasks/visibility_labeling
"""

import csv
import json
from pathlib import Path

import numpy as np

from core.base_results import RESULTS, BaseResults
from core.layout import Layout

# the labels a share is taken of
LABELS = ("seen", "not_seen", "unknown")
# the fit change per frame
FIT = ("fit_rotation_deg", "fit_scale", "fit_shift_cells")
# the columns of a row
COLUMNS = (
    "category",
    "sequence",
    "source_run",
    "run",
    "ray_cast",
    "frames",
    "kept",
    "gate",
    "vsd",
    *(f"{unit}_{label}" for unit in ("cells", "tokens") for label in LABELS),
    *FIT,
)


# the category whose folder holds the sequence's meta
def _category(layout, subset, sequence):
    found = next(layout.sequences_dir(subset, processed=True).glob(f"*/{sequence}.yaml"), None)
    return found.parent.name if found else None


# label shares pooled over frames
def _shares(frames, unit):
    counts = np.array([[f[f"{unit}_{label}"] for label in LABELS] for f in frames], np.float64)
    totals = counts.sum(axis=0)
    return {f"{unit}_{label}": float(share) for label, share in zip(LABELS, totals / totals.sum())}


# one run summed up over its kept frames
def _row(payload, category):
    kept = [f for f in payload["frames"] if f["kept"]]
    return {
        "category": category,
        "sequence": payload["sequence"],
        "source_run": payload["source_run"],
        "run": payload["run_id"],
        "ray_cast": payload["ray_cast"],
        "frames": len(payload["frames"]),
        "kept": len(kept),
        "gate": payload["gate"],
        "vsd": float(np.median([f["vsd"] for f in kept])),
        **_shares(kept, "cells"),
        **_shares(kept, "tokens"),
        **{key: float(np.median([f[key] for f in kept])) for key in FIT},
    }


# a cell as text, blank when not measured
def _text(value):
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


@RESULTS.register("visibility_labeling")
class VisibilityLabelingResults(BaseResults):
    """Sum up each visibility labeling run over its kept frames."""

    def __init__(self, layout):
        self.layout = layout

    @classmethod
    def from_config(cls, cfg, **common):
        return cls(Layout.from_config(cfg))

    def load(self, paths: list[Path]):
        rows = []
        for path in paths:
            payload = json.loads(path.read_text())
            category = _category(self.layout, payload["subset"], payload["sequence"])
            rows.append(_row(payload, category))
        return sorted(rows, key=lambda row: (row["category"] or "", row["sequence"], row["run"]))

    # no visual
    def plot(self, data, out_dir: Path, **opts) -> list[Path]:
        return []

    # result is csv and markdown table
    def table(self, data, out_dir: Path, **opts) -> list[Path]:
        table = out_dir / "visibility_labeling.csv"
        with open(table, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(COLUMNS)
            for row in data:
                writer.writerow([_text(row.get(column)) for column in COLUMNS])

        summary = out_dir / "visibility_labeling.md"
        lines = [
            "# Visibility labeling",
            "",
            "| " + " | ".join(COLUMNS) + " |",
            "|" + "---|" * len(COLUMNS),
        ]
        for row in data:
            lines.append("| " + " | ".join(_text(row.get(column)) for column in COLUMNS) + " |")
        summary.write_text("\n".join(lines) + "\n")
        return [table, summary]

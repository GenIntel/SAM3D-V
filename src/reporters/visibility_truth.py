"""
Collects every visibility truth record's table and pools all sequences into one more.

The rows of each record are its sequence's table, one per labeling source, frame set and unit.
The rows named all pool every sequence's newest run.

Writes visibility_truth.csv and visibility_truth.md under
<dataset.root_dir>/eval/visibility_truth/report/

    sam3dv results visibility_truth -c tasks/visibility_truth --set dataset.root_dir=data/dtc_prep
"""

import csv
import json
from pathlib import Path

from core.base_results import RESULTS, BaseResults
from tasks.visibility_truth import COUNTS, METRICS, POSE, table

# the name of the pooled rows
ALL = "all"
# the columns of a row
COLUMNS = (
    "category",
    "sequence",
    "run",
    "source",
    "frames",
    "count",
    "unit",
    *COUNTS,
    "unknown",
    *METRICS,
    *POSE,
    "off_surface",
    "ambiguous",
)


# a cell as text, blank when not measured
def _text(value):
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


@RESULTS.register("visibility_truth")
class VisibilityTruthResults(BaseResults):
    """Every run's sequence table, and all sequences pooled."""

    def load(self, paths: list[Path]):
        payloads = sorted(
            (json.loads(path.read_text()) for path in paths),
            key=lambda p: (p["category"], p["sequence"], p["run_id"]),
        )
        rows, newest = [], {}
        for p in payloads:
            head = {"category": p["category"], "sequence": p["sequence"], "run": p["run_id"]}
            rows += [{**head, **row} for row in p["table"]]
            newest[p["sequence"]] = p
        if newest:
            frames = [f for p in newest.values() for f in p["frames"]]
            sources = next(iter(newest.values()))["labels"]
            rows += table(frames, sources, {"category": ALL, "sequence": ALL, "run": ALL})
        return rows

    # no visual
    def plot(self, data, out_dir: Path, **opts) -> list[Path]:
        return []

    # result is csv and markdown table
    def table(self, data, out_dir: Path, **opts) -> list[Path]:
        path = out_dir / "visibility_truth.csv"
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(COLUMNS)
            for row in data:
                writer.writerow([_text(row.get(column)) for column in COLUMNS])

        summary = out_dir / "visibility_truth.md"
        lines = [
            "# Visibility truth",
            "",
            "| " + " | ".join(COLUMNS) + " |",
            "|" + "---|" * len(COLUMNS),
        ]
        for row in data:
            lines.append("| " + " | ".join(_text(row.get(column)) for column in COLUMNS) + " |")
        summary.write_text("\n".join(lines) + "\n")
        return [path, summary]

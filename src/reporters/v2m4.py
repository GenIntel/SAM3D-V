"""
Measures V2M4's rest frame objects as the mv_sam3d reporter measures MV-SAM3D's.

Every V2M4 run's object is one row beside SAM3D's worst and best frame and our final object, each
measured alone by lib/measurement.py. Settings, cache and report sit under the v2m4 task.

Writes under <dataset.root_dir>/eval/v2m4/report/: mv_sam3d.md and mv_sam3d.csv, as the mv_sam3d
reporter writes them.

    sam3dv results v2m4 -c tasks/v2m4
"""

import json
from pathlib import Path

from core.base_results import RESULTS
from core.config_utils import section
from core.layout import Layout
from reporters.mv_sam3d import MVSAM3DResults
from reporters.sculpting import run_id

# row name of a V2M4 object
LABEL = "V2M4"


@RESULTS.register("v2m4")
class V2M4Results(MVSAM3DResults):
    """Measure each V2M4 object against SAM3D's frames and our final object."""

    @classmethod
    def from_config(cls, cfg, **common):
        dataset = section(cfg, "dataset")
        options = section(cfg, "tasks", "v2m4")
        return cls(
            Layout.from_config(cfg), dataset.get("raw_dir"), options["report"], dataset["mask_type"]
        )

    def load(self, paths: list[Path]):
        runs = self.settings.get("runs")
        chosen = [p for p in paths if run_id(p) in runs] if runs else paths
        videos = {}
        for path in sorted(chosen):
            payload = json.loads(path.read_text())
            videos.setdefault(payload["sequence"], {})[LABEL] = (path, payload["results"][0])
        return [self._video(sequence, variants) for sequence, variants in videos.items()]

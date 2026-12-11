"""
Measures Stream3D's objects as the MV-SAM3D reporter measures its own, against SAM3D per frame and
our final object, reading the stream3d records and the MV-SAM3D report settings.

Writes under <dataset.root_dir>/eval/stream3d/report/: mv_sam3d.md and mv_sam3d.csv.

    sam3dv results stream3d -c tasks/mv_sam3d
"""

from core.base_results import RESULTS
from reporters.mv_sam3d import MVSAM3DResults


@RESULTS.register("stream3d")
class Stream3DResults(MVSAM3DResults):
    """Measure each Stream3D object against SAM3D's frames and our final object."""

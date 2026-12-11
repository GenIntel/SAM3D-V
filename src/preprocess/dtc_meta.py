"""
DTC bootstrap stage.

Reads every raw Digital Twin Catalog DSLR capture and writes one metadata file per camera ring of
the capture rig, named <capture>_ring<k> with ring 0 the lowest. Rings are found along the
turntable axis the cameras turn around, and a camera whose pose leaves its ring's orbit is
dropped and named in the record. Cameras are converted into the CO3D camera record, so every later
stage and task reads them as it reads CO3D. The category is the scanned object's own.

    sam3dv preprocess -c datasets/dtc -m meta
"""

from pathlib import Path

import numpy as np

from core import meta as meta_io
from core.base_preprocessor import PREPROCESSORS, BaseSequencePreprocessor
from core.config_utils import section
from core.errors import DataError
from lib import dtc
from lib.co3d import camera_path_stats


@PREPROCESSORS.register("dtc_meta")
class DTCMetaPreprocessor(BaseSequencePreprocessor):
    """Bootstraps meta/sequences, one sequence per ring of every DTC DSLR capture."""

    produces = "meta"

    def __init__(self, *args, raw_dir=None, rings=3, **kwargs):
        super().__init__(*args, **kwargs)
        if not raw_dir:
            raise DataError("dtc_meta needs dataset.raw_dir")
        self.raw_dir = Path(raw_dir)
        # camera rings of the capture rig
        self.rings = int(rings)

    @classmethod
    def resolve_params(cls, stage, cfg):
        params = dict(stage)
        params.setdefault("raw_dir", section(cfg, "dataset").get("raw_dir"))
        params.setdefault("sequences", section(cfg, "dataset").get("sequences"))
        return params

    # downloaded captures with their poses
    def _captures(self):
        folder = self.raw_dir / "sequences"
        return sorted(p.name for p in folder.iterdir() if (p / "camera_poses.json").is_file())

    # model and every image of a capture on disk
    def _complete(self, data):
        if not dtc.model_path(self.raw_dir, data["model"]).with_name("metadata.json").is_file():
            return False
        return all((data["images"] / c["image"]).is_file() for c in data["cameras"])

    # one frame record from a raw camera
    @staticmethod
    def _frame(camera):
        return {
            "name": Path(camera["image"]).stem,
            "size": [int(camera["height"]), int(camera["width"])],
            "depth_scale": 1.0,
            "camera": dtc.to_co3d(camera),
        }

    def preprocess(self) -> int:
        written, incomplete = 0, []
        for capture in self._captures():
            data = dtc.load_capture(self.raw_dir, capture)
            if not self._complete(data):
                incomplete.append(capture)
                continue
            category = dtc.model_category(self.raw_dir, data["model"])
            if self.categories and category not in self.categories:
                continue
            axis = dtc.turntable_axis(data["cameras"], data["T_world_object"])
            rings = dtc.split_rings(data["cameras"], data["T_world_object"], axis, self.rings)
            for index, ring in enumerate(rings):
                name = f"{capture}_ring{index}"
                if self.sequences and name not in self.sequences.get(category, ()):
                    continue
                out = self.layout.meta_path(
                    self.subset, category, name, self.level, processed=False
                )
                if out.is_file() and not self.force:
                    continue
                off = dtc.off_orbit(ring["cameras"], axis)
                cameras = [c for i, c in enumerate(ring["cameras"]) if i not in off]
                elevation = np.delete(ring["elevation"], off)
                frames = [self._frame(camera) for camera in cameras]
                steps = dtc.azimuth_steps(cameras, axis)
                meta_io.save_meta(
                    out,
                    {
                        "name": name,
                        "category": category,
                        "subset": self.subset,
                        "capture": capture,
                        "model": data["model"],
                        "lighting": data["lighting"],
                        "ring": index,
                        "T_world_object": data["T_world_object"].tolist(),
                        "turntable_axis": axis.round(6).tolist(),
                        "dropped_frames": [Path(ring["cameras"][i]["image"]).stem for i in off],
                        "elevation_mean": round(float(np.mean(elevation)), 2),
                        "elevation_std": round(float(np.std(elevation)), 2),
                        "azimuth_step_mean": round(float(np.mean(steps)), 2),
                        "azimuth_step_std": round(float(np.std(steps)), 2),
                        **camera_path_stats([frame["camera"] for frame in frames]),
                        "frames": frames,
                    },
                )
                written += 1
        if incomplete:
            import warnings

            warnings.warn(f"dtc_meta: {len(incomplete)} capture(s) without model or images skipped")
        return written

"""
DTC frame stages.

Fills the payload trees of the DTC sequences from the raw captures and the scanned meshes. Images
are taken across untouched. Mask and depth are ray cast from the mesh placed by the capture's
object pose: the mask is every pixel whose ray hits it, the depth its camera z inside the mask,
zero elsewhere.
The point cloud is sampled over the whole mesh surface, so it also covers what no camera sees.

    sam3dv preprocess -c datasets/dtc -m rgb,mask,depth,point_cloud
"""

import os
import shutil
import threading
from pathlib import Path

import numpy as np

from core import meta as meta_io
from core.base_preprocessor import PREPROCESSORS, BaseSequencePreprocessor
from core.config_utils import section
from core.errors import DataError
from lib import dtc

# mask value of a mesh pixel
_FOREGROUND = 255


class DTCStage(BaseSequencePreprocessor):
    """Shared plumbing for the stages that read the raw DTC tree."""

    def __init__(self, *args, raw_dir=None, **kwargs):
        super().__init__(*args, **kwargs)
        if not raw_dir:
            raise DataError(f"{self.name} needs dataset.raw_dir")
        self.raw_dir = Path(raw_dir)

    @classmethod
    def resolve_params(cls, stage, cfg):
        params = dict(stage)
        params.setdefault("raw_dir", section(cfg, "dataset").get("raw_dir"))
        params.setdefault("sequences", section(cfg, "dataset").get("sequences"))
        return params

    # placed mesh of one sequence
    def mesh(self, seq_meta):
        path = dtc.model_path(self.raw_dir, seq_meta["model"])
        return dtc.mesh_world(path, np.asarray(seq_meta["T_world_object"]))


class DTCMeshStage(DTCStage):
    """Ray casting stages, one scene per sequence and worker."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._local = threading.local()

    # scene and raw cameras of the sequence this worker is on
    def scene(self, seq_meta):
        if getattr(self._local, "name", None) != seq_meta["name"]:
            self._local.scene = dtc.raycast_scene(*self.mesh(seq_meta))
            cameras = dtc.load_capture(self.raw_dir, seq_meta["capture"])["cameras"]
            self._local.cameras = {Path(c["image"]).stem: c for c in cameras}
            self._local.name = seq_meta["name"]
        return self._local.scene, self._local.cameras

    def _one_sequence(self, seq_path, seq_meta, is_sequence_level):
        try:
            return super()._one_sequence(seq_path, seq_meta, is_sequence_level)
        finally:
            self._local.__dict__.clear()


@PREPROCESSORS.register("dtc_rgb")
class DTCRGBStage(DTCStage):
    """Reference images of every sequence frame."""

    produces = "rgb"
    ext = ".png"

    def __init__(self, *args, mode="link", **kwargs):
        super().__init__(*args, **kwargs)
        if mode not in ("link", "copy"):
            raise DataError(f"mode must be link or copy, got {mode!r}")
        self.mode = mode

    def process_frame(self, seq_meta, index, frame, category, sequence):
        source = dtc.capture_dir(self.raw_dir, seq_meta["capture"]) / "png" / f"{frame['name']}.png"
        if not source.is_file():
            return False
        target, rel = self.frame_output_path(category, sequence, frame["name"])
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            target.unlink()
        if self.mode == "copy":
            shutil.copy2(source, target)
        else:
            os.symlink(os.path.relpath(source.resolve(), target.parent.resolve()), target)
        self.record_frame(seq_meta, index, rel, mode=self.mode)
        return True


@PREPROCESSORS.register("dtc_mask")
class DTCMaskStage(DTCMeshStage):
    """Object mask, every pixel whose ray hits the placed mesh."""

    produces = "mask"
    ext = ".png"

    def process_frame(self, seq_meta, index, frame, category, sequence):
        from PIL import Image

        scene, cameras = self.scene(seq_meta)
        hit = dtc.depth(cameras[frame["name"]], scene) > 0
        target, rel = self.frame_output_path(category, sequence, frame["name"])
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.where(hit, _FOREGROUND, 0).astype(np.uint8)).save(target)
        self.record_frame(seq_meta, index, rel, source="mesh", pixels=int(hit.sum()))
        return True


@PREPROCESSORS.register("dtc_depth")
class DTCDepthStage(DTCMeshStage):
    """Camera z depth of the placed mesh inside the mask, zero elsewhere, on the chosen rings."""

    produces = "depth"
    requires = ("rgb", "mask")
    ext = ".npy"

    def __init__(self, *args, dtype="float16", rings=None, mask_type="gt", **kwargs):
        super().__init__(*args, **kwargs)
        self.dtype = np.dtype(dtype)
        # rig rings that get depth, every ring when unset
        self.rings = None if rings is None else {int(r) for r in rings}
        self.mask_type = mask_type

    @classmethod
    def resolve_params(cls, stage, cfg):
        params = super().resolve_params(stage, cfg)
        params.setdefault("mask_type", section(cfg, "dataset").get("mask_type", "gt"))
        return params

    def process_frame(self, seq_meta, index, frame, category, sequence):
        from PIL import Image

        if self.rings is not None and seq_meta["ring"] not in self.rings:
            return False
        scene, cameras = self.scene(seq_meta)
        mask = self.layout.resolve(meta_io.rpath(frame, "mask", self.mask_type))
        inside = np.asarray(Image.open(mask)) > 0
        depth = np.where(inside, dtc.depth(cameras[frame["name"]], scene), 0.0)
        target, rel = self.frame_output_path(category, sequence, frame["name"])
        target.parent.mkdir(parents=True, exist_ok=True)
        np.save(target, depth.astype(self.dtype))
        self.record_frame(seq_meta, index, rel, scale=frame["depth_scale"], dtype=str(self.dtype))
        return True


@PREPROCESSORS.register("dtc_point_cloud")
class DTCPointCloudStage(DTCStage):
    """Points over the whole placed mesh surface, one cloud per sequence."""

    produces = "point_cloud"
    ext = ".ply"

    def __init__(self, *args, points=1_000_000, seed=0, **kwargs):
        super().__init__(*args, **kwargs)
        self.points = int(points)
        self.seed = int(seed)

    def process_sequence(self, seq_path, seq_meta, category, sequence):
        import trimesh

        cloud = dtc.sample_surface(*self.mesh(seq_meta), self.points, self.seed)
        target, rel = self.sequence_output_path(category, sequence)
        target.parent.mkdir(parents=True, exist_ok=True)
        trimesh.PointCloud(cloud).export(str(target))
        self.record_sequence(seq_meta, rel, points=self.points, source="mesh surface")
        return True

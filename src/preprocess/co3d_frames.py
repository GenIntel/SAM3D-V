"""
CO3D frame stages.

Fills the payload trees from the raw CO3D files listed in the sequence metadata. Images and masks
are taken across untouched, depth is converted to a metric array with the CO3D scale applied and
the invalid pixels zeroed.

    sam3dv preprocess -c datasets/co3d -m rgb,mask,depth -s train
"""

import os
import shutil
from pathlib import Path

import numpy as np

from core.base_preprocessor import PREPROCESSORS, BaseSequencePreprocessor
from core.config_utils import section
from core.errors import DataError
from lib.co3d import raw_paths, raw_point_cloud, read_depth_png


class CO3DStage(BaseSequencePreprocessor):
    """Shared plumbing for the stages that read the raw CO3D tree."""

    # which entry of lib.co3d.raw_paths this stage consumes
    source_key = None

    def __init__(self, *args, raw_dir=None, mode="link", **kwargs):
        super().__init__(*args, **kwargs)
        if not raw_dir:
            raise DataError(f"{self.name} needs dataset.raw_dir")
        if mode not in ("link", "copy"):
            raise DataError(f"mode must be link or copy, got {mode!r}")
        self.raw_dir = Path(raw_dir)
        self.mode = mode

    @classmethod
    def resolve_params(cls, stage, cfg):
        params = dict(stage)
        params.setdefault("raw_dir", section(cfg, "dataset").get("raw_dir"))
        params.setdefault("sequences", section(cfg, "dataset").get("sequences"))
        return params

    # absolute path of the raw file backing one frame
    def source(self, category, sequence, name):
        return raw_paths(self.raw_dir, category, sequence, name)[self.source_key]

    # places the payload, replacing whatever was there before
    def place(self, source, target):
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            target.unlink()
        if self.mode == "copy":
            shutil.copy2(source, target)
        else:
            os.symlink(os.path.relpath(source.resolve(), target.parent.resolve()), target)

    def process_frame(self, seq_meta, index, frame, category, sequence):
        source = self.source(category, sequence, frame["name"])
        if not source.is_file():
            return False
        target, rel = self.frame_output_path(category, sequence, frame["name"])
        self.place(source, target)
        self.record_frame(seq_meta, index, rel, mode=self.mode)
        return True


@PREPROCESSORS.register("rgb_video")
class CO3DRGBStage(CO3DStage):
    """Reference images of every sequence frame."""

    produces = "rgb"
    source_key = "rgb"
    ext = ".jpg"


@PREPROCESSORS.register("mask_video")
class CO3DMaskStage(CO3DStage):
    """Object masks CO3D ships with each frame."""

    produces = "mask"
    source_key = "mask"
    ext = ".png"


@PREPROCESSORS.register("depth_video")
class CO3DDepthStage(CO3DStage):
    """Metric depth, scale applied and invalid pixels zeroed."""

    produces = "depth"
    source_key = "depth"
    ext = ".npy"

    def __init__(self, *args, dtype="float16", **kwargs):
        super().__init__(*args, **kwargs)
        self.dtype = np.dtype(dtype)

    def process_frame(self, seq_meta, index, frame, category, sequence):
        paths = raw_paths(self.raw_dir, category, sequence, frame["name"])
        if not paths["depth"].is_file() or not paths["depth_mask"].is_file():
            return False

        from PIL import Image

        depth = read_depth_png(paths["depth"], frame["depth_scale"])
        valid = np.array(Image.open(paths["depth_mask"])) > 0
        depth = np.where(valid, depth, 0.0)

        # redacted sequences ship blank depth, leave them unproduced
        if not depth.any():
            return False

        target, rel = self.frame_output_path(category, sequence, frame["name"])
        target.parent.mkdir(parents=True, exist_ok=True)
        np.save(target, depth.astype(self.dtype))
        self.record_frame(seq_meta, index, rel, scale=frame["depth_scale"], dtype=str(self.dtype))
        return True


@PREPROCESSORS.register("co3d_point_cloud")
class CO3DPointCloudStage(CO3DStage):
    """One sfm cloud per capture, whole or decimated to max_points."""

    produces = "point_cloud"
    ext = ".ply"

    def __init__(self, *args, max_points="max", **kwargs):
        super().__init__(*args, **kwargs)
        # max keeps every point
        self.max_points = 0 if str(max_points) == "max" else int(max_points)

    def process_sequence(self, seq_path, seq_meta, category, sequence):
        source = raw_point_cloud(self.raw_dir, category, sequence)
        if not seq_meta.get("point_cloud_points") or not source.is_file():
            return False

        target, rel = self.sequence_output_path(category, sequence)
        target.parent.mkdir(parents=True, exist_ok=True)

        if self.max_points and seq_meta["point_cloud_points"] > self.max_points:
            import trimesh

            cloud = trimesh.load(str(source), process=False)
            keep = np.random.default_rng(0).choice(
                len(cloud.vertices), self.max_points, replace=False
            )
            trimesh.PointCloud(
                np.asarray(cloud.vertices)[keep],
                colors=np.asarray(cloud.colors)[keep] if len(cloud.colors) else None,
            ).export(str(target))
            self.record_sequence(seq_meta, rel, points=self.max_points, decimated=True)
        else:
            self.place(source, target)
            self.record_sequence(seq_meta, rel, points=seq_meta["point_cloud_points"])
        return True

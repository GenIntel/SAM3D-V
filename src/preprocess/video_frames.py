"""
Video stages.

Reads the videos tools/mask_video.py split and masked, one sequence per video and masked object,
and links their frames and masks into the payload trees. A video has no cameras and no depth.

    sam3dv preprocess -c datasets/videos -m meta
    sam3dv preprocess -c datasets/videos
"""

import os
from pathlib import Path

import yaml
from PIL import Image

from core import meta as meta_io
from core.base_preprocessor import PREPROCESSORS, BaseSequencePreprocessor
from core.config_utils import section
from core.errors import DataError


class VideoStage(BaseSequencePreprocessor):
    """Shared plumbing for the stages that read the masking tool's tree."""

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

    # the tool's file of one frame, the rgb or the object's mask
    def source(self, seq_meta, frame, modality):
        folder = self.raw_dir / modality / seq_meta["video"]
        if modality == "mask":
            folder = folder / seq_meta["category"]
        return folder / f"{frame['name']}.png"

    # one frame's file linked into the payload tree
    def link(self, seq_meta, index, frame, category, sequence):
        source = self.source(seq_meta, frame, self.modality)
        if not source.is_file():
            return False
        target, rel = self.frame_output_path(category, sequence, frame["name"])
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            target.unlink()
        os.symlink(os.path.relpath(source.resolve(), target.parent.resolve()), target)
        self.record_frame(seq_meta, index, rel, mode="link")
        return True


@PREPROCESSORS.register("video_meta")
class VideoMetaPreprocessor(VideoStage):
    """Bootstraps meta/sequences, one sequence per video and masked object."""

    produces = "meta"

    def preprocess(self) -> int:
        written = 0
        for path in sorted((self.raw_dir / "meta").glob("*.yaml")):
            with open(path) as handle:
                video = yaml.safe_load(handle)
            frames = sorted((self.raw_dir / "rgb" / path.stem).glob("*.png"))
            if not frames:
                continue
            height, width = Image.open(frames[0]).size[::-1]
            for item in video["objects"]:
                category = str(item["label"])
                if self.categories and category not in self.categories:
                    continue
                out = self.layout.meta_path(
                    self.subset, category, path.stem, self.level, processed=False
                )
                if out.is_file() and not self.force:
                    continue
                meta_io.save_meta(
                    out,
                    {
                        "name": path.stem,
                        "category": category,
                        "subset": self.subset,
                        "video": path.stem,
                        "fps": video["fps"],
                        "frames": [{"name": f.stem, "size": [height, width]} for f in frames],
                    },
                )
                written += 1
        return written


@PREPROCESSORS.register("video_rgb")
class VideoRGBStage(VideoStage):
    """The video's frames."""

    produces = "rgb"
    ext = ".png"

    def process_frame(self, seq_meta, index, frame, category, sequence):
        return self.link(seq_meta, index, frame, category, sequence)


@PREPROCESSORS.register("video_mask")
class VideoMaskStage(VideoStage):
    """The masking tool's object mask of every frame."""

    produces = "mask"
    ext = ".png"

    def process_frame(self, seq_meta, index, frame, category, sequence):
        return self.link(seq_meta, index, frame, category, sequence)

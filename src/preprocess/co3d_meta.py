"""
CO3D bootstrap stage.

Reads the two gzipped annotation archives a CO3D category ships and writes one metadata file per
sequence, carrying the per frame cameras and the sequence health numbers. This is the source of
truth every later stage reads, so it writes the plain sequence tree, not the processed one.

    sam3dv preprocess -c datasets/co3d -m meta -s train
"""

import gzip
import json
from pathlib import Path

from core import meta as meta_io
from core.base_preprocessor import PREPROCESSORS, BaseSequencePreprocessor
from core.config_utils import section
from core.errors import DataError
from lib.co3d import camera_path_stats, raw_paths

# splits CO3D names its set list files after, mapped to our subsets
_SPLIT_MAP = {"dev": "train", "test": "test"}


# the split a set list is named after, set_lists_<task>_<split>[_<n>].json
def _split_of(stem):
    parts = stem.removeprefix("set_lists_").split("_")
    if parts[-1].isdigit():
        parts = parts[:-1]
    return parts[-1]


# reads a gzipped json annotation file
def _read_jgz(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


@PREPROCESSORS.register("co3d_meta")
class CO3DMetaPreprocessor(BaseSequencePreprocessor):
    """Bootstraps meta/sequences from the CO3D annotation archives."""

    produces = "meta"

    def __init__(self, *args, raw_dir=None, split_map=None, **kwargs):
        super().__init__(*args, **kwargs)
        if not raw_dir:
            raise DataError("co3d_meta needs dataset.raw_dir")
        self.raw_dir = Path(raw_dir)
        self.split_map = dict(split_map or _SPLIT_MAP)

    # pulls raw_dir out of the dataset block, it is not a stage parameter
    @classmethod
    def resolve_params(cls, stage, cfg):
        params = dict(stage)
        params.setdefault("raw_dir", section(cfg, "dataset").get("raw_dir"))
        params.setdefault("sequences", section(cfg, "dataset").get("sequences"))
        return params

    # categories present in the raw tree
    def _categories(self):
        if self.categories:
            return list(self.categories)
        return sorted(
            p.name
            for p in self.raw_dir.iterdir()
            if p.is_dir() and (p / "frame_annotations.jgz").is_file()
        )

    # maps every sequence of a category to a subset, read off the set list filenames
    def _subsets(self, category):
        folder = self.raw_dir / category / "set_lists"
        if not folder.is_dir():
            raise DataError(f"no set_lists in {folder}")

        mapping = {}
        for path in sorted(folder.glob("set_lists_*.json")):
            subset = self.split_map.get(_split_of(path.stem))
            if subset is None:
                continue
            entries = json.load(open(path))
            for group in entries.values():
                for sequence, _, _ in group:
                    # sorted names put dev first, so it claims a sequence the test lists repeat
                    mapping.setdefault(sequence, subset)
        return mapping

    # builds one frame record from a CO3D frame annotation
    def _frame(self, record):
        view = record["viewpoint"]
        if view["intrinsics_format"] != "ndc_isotropic":
            raise DataError(f"unsupported intrinsics format {view['intrinsics_format']}")
        return {
            "name": Path(record["image"]["path"]).stem,
            "size": list(record["image"]["size"]),
            "depth_scale": record["depth"]["scale_adjustment"],
            "camera": {
                "R": view["R"],
                "T": view["T"],
                "focal_length": view["focal_length"],
                "principal_point": view["principal_point"],
            },
        }

    # counts the raw files that are present and the frames carrying real depth
    def _health(self, category, sequence, frames):
        missing = 0
        for frame in frames:
            for path in raw_paths(self.raw_dir, category, sequence, frame["name"]).values():
                if not path.is_file():
                    missing += 1
        numbers = [frame["name"] for frame in frames]
        return {
            "frames": len(frames),
            "missing_files": missing,
            "duplicate_frames": len(numbers) - len(set(numbers)),
            **camera_path_stats([frame["camera"] for frame in frames]),
        }

    def preprocess(self) -> int:
        written = 0
        for category in self._categories():
            root = self.raw_dir / category
            subsets = self._subsets(category)
            annotations = {
                r["sequence_name"]: r for r in _read_jgz(root / "sequence_annotations.jgz")
            }
            clouds = {name: r.get("point_cloud") for name, r in annotations.items()}

            grouped = {}
            for record in _read_jgz(root / "frame_annotations.jgz"):
                grouped.setdefault(record["sequence_name"], []).append(record)

            for sequence, records in sorted(grouped.items()):
                if subsets.get(sequence) != self.subset:
                    continue
                # only process what is present in the raw tree
                if not (root / sequence).is_dir():
                    continue
                chosen = self.sequences.get(category)
                if chosen and sequence not in chosen:
                    continue
                out = self.layout.meta_path(
                    self.subset, category, sequence, self.level, processed=False
                )
                if out.is_file() and not self.force:
                    continue

                records.sort(key=lambda r: r["frame_number"])
                frames = [self._frame(r) for r in records]
                cloud = clouds.get(sequence)
                meta_io.save_meta(
                    out,
                    {
                        "name": sequence,
                        "category": category,
                        "subset": self.subset,
                        "point_cloud_points": cloud["n_points"] if cloud else 0,
                        # CO3D's own score, what the downloader picks sequences by
                        "viewpoint_quality_score": annotations.get(sequence, {}).get(
                            "viewpoint_quality_score"
                        ),
                        **self._health(category, sequence, frames),
                        "frames": frames,
                    },
                )
                written += 1
        return written

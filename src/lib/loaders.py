"""
Generic payload loaders.

One loader per storage form, not per semantic meaning: a depth map and a NOCS map
are both "array-ish images" and share a loader. Projects wire these into
:data:`core.modalities.MODALITIES` and add their own for exotic formats.

Every heavyweight import (cv2, PIL, torch) is deferred to call time so that
importing this module — which the modality declaration does — stays cheap.
"""
import json
from pathlib import Path
from typing import Any


def load_path(path: Path) -> str:
    """No-op loader: hand the absolute path to whoever consumes it (meshes, video)."""
    return str(path)


def load_image(path: Path):
    """RGB image as a fully-decoded PIL ``Image``.

    ``Image.open`` is lazy: it leaves the file open until the data is touched.
    In a DataLoader with several workers over a few hundred thousand samples that
    is a file-descriptor leak, so decode before returning. ``convert`` already
    forces the read; the explicit ``load`` covers the already-RGB path.
    """
    from PIL import Image

    with Image.open(path) as img:
        return img.convert("RGB") if img.mode != "RGB" else img.copy()


def load_gray(path: Path):
    """Single-channel image (masks, id maps) as an integer array."""
    import numpy as np

    if path.suffix == ".npy":
        return np.load(path)
    import cv2

    arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise ValueError(f"unreadable image: {path}")
    if arr.ndim == 3:  # id maps are sometimes written as RGB; ids live in ch 0
        arr = arr[..., 0]
    return arr


def load_array(path: Path):
    """Dense numeric array: ``.npy`` / ``.npz`` / any depth-capable image format."""
    import numpy as np

    if path.suffix == ".npy":
        return np.load(path)
    if path.suffix == ".npz":
        return dict(np.load(path))
    import cv2

    arr = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_ANYCOLOR)
    if arr is None:
        raise ValueError(f"unreadable array: {path}")
    return arr


def load_tensor(path: Path):
    """Serialized tensors / feature dumps, always onto CPU."""
    import torch

    return torch.load(path, map_location="cpu")


def load_json(path: Path) -> Any:
    with open(path, "r") as f:
        return json.load(f)


def load_yaml(path: Path) -> Any:
    from lib.helper import safe_load_yaml

    with open(path, "r") as f:
        return safe_load_yaml(f)


def load_points(path: Path):
    """Point cloud / vertex array as ``[N, 3]``."""
    import numpy as np

    if path.suffix == ".npy":
        return np.load(path)
    import trimesh

    mesh = trimesh.load(str(path), process=False)
    return np.asarray(getattr(mesh, "vertices", mesh))

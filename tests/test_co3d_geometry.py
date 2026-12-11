"""
The CO3D camera and depth conventions, checked against the real hydrant sequence.

These are the two numbers that were measured before the geometry moved into lib/co3d.py, so this
is what proves the move changed nothing. Skipped when the preprocessed root is not on the machine.
"""

from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1] / "data" / "co3d_prep"
SEQUENCE = ROOT / "meta/sequences_processed/train/hydrant/167_18184_34441.yaml"


# the modalities these checks read, a partly preprocessed root skips rather than errors
def _ready():
    if not SEQUENCE.is_file():
        return False
    meta = yaml.safe_load(SEQUENCE.read_text())
    if "point_cloud" not in meta.get("modalities", {}):
        return False
    return all(m in meta["frames"][0].get("modalities", {}) for m in ("mask", "depth"))


pytestmark = pytest.mark.skipif(
    not _ready(), reason="CO3D not preprocessed on this machine, run sam3dv preprocess"
)


@pytest.fixture(scope="module")
def sequence():
    return yaml.safe_load(SEQUENCE.read_text())


@pytest.fixture(scope="module")
def cloud(sequence):
    import trimesh

    rel = sequence["modalities"]["point_cloud"]["rpath"]
    return np.asarray(trimesh.load(str(ROOT / rel), process=False).vertices)


def test_the_shipped_cloud_projects_inside_the_object_mask(sequence, cloud):
    """Cameras and intrinsics agree with the masks: 99.8% of the cloud lands on the object."""
    from PIL import Image

    from lib.co3d import project

    inside = total = 0
    for frame in sequence["frames"]:
        mask = np.array(Image.open(ROOT / frame["modalities"]["mask"]["gt"]["rpath"])) > 0
        pixels, depth = project(frame["camera"], frame["size"], cloud)
        height, width = frame["size"]

        x = np.round(pixels[:, 0]).astype(int)
        y = np.round(pixels[:, 1]).astype(int)
        keep = (depth > 0) & (x >= 0) & (x < width) & (y >= 0) & (y < height)
        inside += int(mask[y[keep], x[keep]].sum())
        total += int(keep.sum())

    assert total > 0
    assert inside / total > 0.99


def test_unprojected_depth_reproduces_the_shipped_cloud(sequence, cloud):
    """Depth, intrinsics and extrinsics agree: the unprojection lands on the cloud."""
    from PIL import Image
    from scipy.spatial import cKDTree

    from lib.co3d import unproject

    merged = []
    for frame in sequence["frames"][::20]:
        record = frame["modalities"].get("depth", {}).get("gt")
        if record is None:
            continue
        depth = np.load(ROOT / record["rpath"]).astype(np.float32)
        mask = np.array(Image.open(ROOT / frame["modalities"]["mask"]["gt"]["rpath"])) > 0
        points, _, _ = unproject(frame["camera"], frame["size"], depth, mask)
        if len(points):
            merged.append(points)

    merged = np.concatenate(merged)
    forward = cKDTree(merged).query(cloud)[0].mean()
    backward = cKDTree(cloud).query(merged)[0].mean()
    assert (forward + backward) / 2 < 0.01

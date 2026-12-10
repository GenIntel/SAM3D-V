"""
Pins the reference surfaces of src/lib/visibility_labeling.py.

A frame built from an exact depth map has to project its own surface back onto the pixels that
made it, at any stride, which is what catches a flipped sign or a misplaced principal point. Its
scale against that same depth has to be one. The fixed noise has to fall off instead of
collapsing the way the pooled model does on a surface that does not disagree with itself.

    pytest tests/test_visibility_labeling.py
"""

import numpy as np
import pytest

from lib import visibility_labeling as vis

# a camera that is not centred, so a principal point mistake shows
CAMERA = {
    "R": np.eye(3).tolist(),
    "T": [0.0, 0.0, 0.0],
    "focal_length": [2.2, 2.2],
    "principal_point": [0.07, -0.04],
}
# image size, rows by columns
SIZE = (120, 160)


# a depth map of a tilted plane inside a square mask
def _depth(size=SIZE):
    rows, cols = np.indices(size, dtype=np.float64)
    depth = 1.4 + 0.002 * rows + 0.001 * cols
    mask = np.zeros(size, np.uint8)
    mask[10 : size[0] - 10, 12 : size[1] - 12] = 255
    return np.where(mask > 0, depth, 0.0), mask


@pytest.mark.parametrize("stride", [1, 2, 4])
def test_from_depth_projects_back_onto_its_own_pixels(stride):
    """Every surface point lands on the pixel centre that produced it."""
    depth, mask = _depth()
    frame = vis.Frame.from_depth(depth, mask, CAMERA, SIZE, border=1, stride=stride)
    rows, cols, z = frame.project(frame.xyz[frame.core])
    want = np.argwhere(frame.core)
    assert np.allclose(rows, want[:, 0], atol=1e-6)
    assert np.allclose(cols, want[:, 1], atol=1e-6)
    assert np.allclose(z, frame.xyz[frame.core][:, 2])


def test_from_depth_is_already_in_the_datasets_units():
    """The scale against the depth that built the surface is one."""
    depth, mask = _depth()
    frame = vis.Frame.from_depth(depth, mask, CAMERA, SIZE, border=1)
    assert frame.scale == pytest.approx(1.0)


def test_from_depth_drops_the_empty_pixels():
    """Pixels the depth never reached carry no surface point."""
    depth, mask = _depth()
    frame = vis.Frame.from_depth(depth, mask, CAMERA, SIZE, border=1)
    assert np.isfinite(frame.xyz[depth > 0]).all()
    assert not np.isfinite(frame.xyz[depth == 0]).any()
    assert len(frame.seen) == int(frame.core.sum())


def test_fixed_noise_falls_off_instead_of_collapsing():
    """The fixed tolerance keeps a usable curve where the pooled model would read all zeros."""
    model = vis.FixedNoise(sigma_cells=1.0, bin_cells=0.1, reach=40)
    assert model.p_same(np.array([0.0]))[0] == pytest.approx(1.0, abs=2e-3)
    assert model.p_same(np.array([1.0]))[0] == pytest.approx(np.exp(-0.5), abs=0.05)
    assert model.p_same(np.array([10.0]))[0] < 1e-6
    assert model.half_distance() == pytest.approx(1.1774, abs=0.1)
    # the pooled model on a surface that never disagrees with itself
    pooled = vis.NoiseModel(np.full(1000, 0.01), bin_cells=0.1, reach=40)
    assert pooled.p_same(np.array([1.0]))[0] == 0.0

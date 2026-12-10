"""
Mesh maths behind the mesh viewer.

Pins the frame a saved mesh comes back in, since to_glb rotates it on the way out, how close the
quantized positions come back, and the two distance measures the panels draw.

    pytest tests/test_mesh.py
"""

import numpy as np
import pytest

from lib.mesh import chamfer, change, load, save, save_glb, stats

# the rotation to_glb applies on the way out, z up to y up
_Y_UP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)


# a cube saved the way the runner saves a reconstruction
@pytest.fixture
def cube(tmp_path):
    import trimesh

    box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    verts = np.asarray(box.vertices, np.float64)
    mesh = trimesh.Trimesh(verts @ _Y_UP, np.asarray(box.faces), process=False)
    mesh.visual.vertex_colors = np.tile([200, 100, 50, 255], (len(verts), 1))
    save_glb(tmp_path, mesh)
    return {"folder": tmp_path, "verts": verts}


def test_loading_undoes_the_rotation_to_glb_applies(cube):
    surface = load(cube["folder"])
    assert np.allclose(np.sort(surface["verts"], axis=0), np.sort(cube["verts"], axis=0), atol=1e-6)
    assert len(surface["colors"]) == len(surface["verts"])
    assert surface["colors"].max() <= 1.0


def test_positions_come_back_within_one_level_of_their_box(tmp_path):
    rng = np.random.default_rng(0)
    verts = rng.uniform(-0.5, 0.5, (1000, 3))
    colors = rng.integers(0, 256, (1000, 3)) / 255.0
    save(tmp_path, verts, np.arange(999).reshape(-1, 3), colors)
    surface = load(tmp_path)
    level = (verts.max(axis=0) - verts.min(axis=0)) / np.iinfo(np.uint16).max
    assert (np.abs(surface["verts"] - verts) <= level / 2 + 1e-12).all()
    assert np.allclose(surface["colors"], colors)


def test_a_surface_has_not_moved_from_itself(cube):
    verts = cube["verts"]
    assert change(verts, verts).max() == pytest.approx(0.0)
    assert chamfer(verts, verts) == pytest.approx(0.0)


def test_a_shifted_surface_moved_by_the_shift(cube):
    verts = cube["verts"]
    shift = np.array([0.25, 0.0, 0.0])
    # every corner's nearest neighbour is the corner it came from, one face apart
    assert change(verts + shift, verts).min() == pytest.approx(0.25)
    assert chamfer(verts + shift, verts) == pytest.approx(0.25)


def test_the_first_frame_has_moved_nowhere(cube):
    assert change(cube["verts"], None).max() == pytest.approx(0.0)


def test_extent_of_a_unit_cube_is_one(cube):
    shape = stats(cube["verts"])
    assert np.allclose(shape["extent"], 1.0)
    assert np.allclose(shape["centroid"], 0.0, atol=1e-9)

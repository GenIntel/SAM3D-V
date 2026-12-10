"""
Pins the cube building in src/lib/voxel.py the 3d views draw with.

A cell list becomes one cube each, painted either by the group it belongs to or by its own colour.
The per cell paint spreads one colour over eight corners, which is invisible in a figure and
wrong in a picture when it slips, so it is pinned here. Needs neither a checkpoint nor a gpu.

    pytest tests/test_voxel.py
"""

import numpy as np

from lib.voxel import cube_mesh, shaded_cubes

CELLS = np.array([[0, 0, 0], [4, 1, 2], [7, 7, 7]])


def test_one_cube_per_cell():
    """Every cell becomes eight corners and twelve triangles that index only its own corners."""
    verts, triangles, colors = shaded_cubes(CELLS, np.zeros((len(CELLS), 3)))

    assert verts.shape == (8 * len(CELLS), 3)
    assert triangles.shape == (12 * len(CELLS), 3)
    assert colors.shape == verts.shape
    for index in range(len(CELLS)):
        faces = triangles[12 * index : 12 * (index + 1)]
        assert faces.min() >= 8 * index and faces.max() < 8 * (index + 1)
        # corners sit on the cell they came from
        assert (verts[8 * index : 8 * (index + 1)].min(axis=0) == CELLS[index]).all()


def test_a_cell_carries_its_own_colour():
    """The paint repeats over that cell's corners, so no colour leaks into its neighbour."""
    picked = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]])
    _, _, colors = shaded_cubes(CELLS, picked)

    for index, color in enumerate(picked):
        assert (colors[8 * index : 8 * (index + 1)] == color).all()


def test_an_empty_cell_list_draws_nothing():
    """Both builders return the same empty triple, so a frame with no cells still renders."""
    for verts, triangles, colors in (
        shaded_cubes(np.empty((0, 3)), np.empty((0, 3))),
        cube_mesh({"shared": np.empty((0, 3))}, {"shared": (0.4, 0.4, 0.4)}),
    ):
        assert len(verts) == 0 and len(triangles) == 0 and len(colors) == 0


def test_a_group_paints_all_of_its_cells():
    """cube_mesh keeps its group behaviour, one colour over every cell of the group."""
    groups = {"shared": CELLS[:2], "added": CELLS[2:]}
    palette = {"shared": (1.0, 0.0, 0.0), "added": (0.0, 1.0, 0.0)}
    verts, _, colors = cube_mesh(groups, palette)

    assert verts.shape == (8 * len(CELLS), 3)
    assert (colors[:16] == palette["shared"]).all()
    assert (colors[16:] == palette["added"]).all()

"""
Reads the voxel lists a run saved and turns them into the arrays the views draw.

The per frame runner writes two sparse coordinate lists per frame, before and after the pipeline
cleanup. This file loads them, compares one frame against the one before it, turns cells into one
cube per cell painted by group or one colour each, runs a sequence in one pass, and cuts a mesh to
the faces near a set of cells. A frame SAM3D halved over its voxel limit is brought back to full
size by `restore` (cells) and `unshrink` (mesh vertices).

    from lib.voxel import change_cells, cube_mesh, faces_near, load, series, shaded_cubes
    from lib.voxel import turn_cells
    groups = change_cells(load(folder, "raw"), load(previous_folder, "raw"))
    turned = turn_cells(load(folder, "raw"), rotation)
    verts, triangles, colors = cube_mesh(groups, {"shared": (0.45, 0.45, 0.45)})
    verts, triangles, colors = shaded_cubes(cells, heat(mass, low, high, "Greens"))
    curves = series(folders, "raw")
    faces = faces_near(verts, faces, cells)
    cells = restore(keys(load(folder, "processed")), frame["downsample_factor"])
"""

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion

# sparse structure resolution
GRID = 64

# stage 1 token grid side, each token holds a cube of cells
TOKENS = 16

# the eight corners of one cell, as offsets from its index
_CORNERS = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float
)

# the twelve triangles over those corners, two per face, wound outward
_TRIANGLES = np.array(
    [
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [1, 2, 6],
        [1, 6, 5],
        [2, 3, 7],
        [2, 7, 6],
        [3, 0, 4],
        [3, 4, 7],
    ]
)


# one frame's voxel list
def load(folder, version):
    return np.asarray(np.load(folder / f"coords_{version}.npy"), np.int64)[:, 1:]


# cells turned about the middle of the grid, those turned out of it dropped
def turn_cells(cells, turn):
    middle = GRID / 2.0
    centres = np.asarray(cells, np.float64) + 0.5 - middle
    moved = np.rint(centres @ turn + middle - 0.5).astype(np.int64)
    return moved[np.all((moved >= 0) & (moved < GRID), axis=1)]


# one cell as one integer
def keys(coords):
    c = np.asarray(coords, np.int64)
    return np.unique(c[:, 0] * GRID * GRID + c[:, 1] * GRID + c[:, 2])


# integers back to cells
def unpack(packed):
    p = np.asarray(packed, np.int64)
    return np.stack([p // (GRID * GRID), (p // GRID) % GRID, p % GRID], axis=1)


# packed cell of each vertex of a mesh in the unit grid
def vertex_keys(verts):
    cells = np.clip(np.floor((np.asarray(verts) + 0.5) * GRID).astype(np.int64), 0, GRID - 1)
    return np.ravel_multi_index(cells.T, (GRID,) * 3)


# halved points back to full size
def unshrink(points, packed, factor):
    cells = unpack(packed)
    centre = (cells.min(axis=0) + cells.max(axis=0) + 1) / (2 * GRID) - 0.5
    return (np.asarray(points, np.float64) - centre) * factor + centre


# halved cells back to full size
def restore(packed, factor):
    if factor == 1:
        return packed
    steps = (np.arange(factor) - (factor - 1) / 2) / GRID
    offsets = np.stack(np.meshgrid(steps, steps, steps, indexing="ij"), axis=-1).reshape(-1, 3)
    centres = unshrink((unpack(packed) + 0.5) / GRID - 0.5, packed, factor)
    grid = np.zeros(GRID**3, bool)
    grid[vertex_keys((centres[:, None] + offsets).reshape(-1, 3))] = True
    grid = grid.reshape((GRID,) * 3)
    enclosed = binary_erosion(grid, np.ones((3, 3, 3), bool))
    return np.flatnonzero(grid & ~enclosed)


# every cell within one cell of packed cells
def near(packed):
    grid = np.zeros(GRID**3, bool)
    grid[packed] = True
    return binary_dilation(grid.reshape((GRID,) * 3), np.ones((3, 3, 3), bool)).ravel()


# which faces have every corner within one cell of packed cells
def faces_kept(verts, faces, packed):
    return near(packed)[vertex_keys(verts)][faces].all(axis=1)


# faces whose corners all lie within one cell of packed cells
def faces_near(verts, faces, packed):
    return faces[faces_kept(verts, faces, packed)]


def compare(current, previous):
    """How two cell sets overlap, as counts and as IoU."""
    shared = int(np.intersect1d(current, previous, assume_unique=True).size)
    union = int(current.size) + int(previous.size) - shared
    return {
        "n_shared": shared,
        "n_added": int(current.size) - shared,
        "n_removed": int(previous.size) - shared,
        "iou": shared / union if union else np.nan,
    }


def change_cells(current, previous):
    """The cells split into in both frames, new ones, and disappeared ones."""
    a = keys(current)
    # first frame counts as unchanged
    if previous is None:
        empty = np.empty((0, 3), np.int64)
        return {"shared": unpack(a), "added": empty, "removed": empty}

    b = keys(previous)
    shared = np.intersect1d(a, b, assume_unique=True)
    return {
        "shared": unpack(shared),
        "added": unpack(np.setdiff1d(a, shared, assume_unique=True)),
        "removed": unpack(np.setdiff1d(b, shared, assume_unique=True)),
    }


# corners and triangles of one cell list, numbered from an offset
def _cubes(cells, offset):
    corners = (cells[:, None, :] + _CORNERS[None, :, :]).reshape(-1, 3)
    faces = (_TRIANGLES[None, :, :] + 8 * np.arange(len(cells))[:, None, None]).reshape(-1, 3)
    return corners, faces + offset


def cube_mesh(groups, colors):
    """One cube per cell, as vertices, triangles and per vertex colour."""
    verts, triangles, painted, offset = [], [], [], 0
    for name, color in colors.items():
        cells = np.asarray(groups[name], np.int64).reshape(-1, 3)
        if not len(cells):
            continue
        corners, faces = _cubes(cells, offset)
        verts.append(corners)
        triangles.append(faces)
        painted.append(np.tile(color, (len(corners), 1)))
        offset += len(corners)
    if not verts:
        return np.empty((0, 3)), np.empty((0, 3), np.int64), np.empty((0, 3))
    return np.concatenate(verts), np.concatenate(triangles), np.concatenate(painted)


def shaded_cubes(cells, colors):
    """One cube per cell, each cell carrying its own colour."""
    corners, faces = _cubes(np.asarray(cells, np.int64).reshape(-1, 3), 0)
    # one colour over the eight corners
    return corners, faces, np.repeat(np.asarray(colors, np.float64), len(_CORNERS), axis=0)


def stats(coords):
    """Where the shape sits and how big it is, in grid cells."""
    c = np.asarray(coords, np.int64).reshape(-1, 3)
    if not len(c):
        return {"centroid": np.full(3, np.nan), "extent": np.full(3, np.nan)}
    return {"centroid": c.mean(axis=0), "extent": c.max(axis=0) - c.min(axis=0) + 1.0}


def series(folders, version):
    """One pass over the sequence: counts, IoU against the previous frame, and the shape stats."""
    n = len(folders)
    out = {
        "n_raw": np.zeros(n),
        "n_processed": np.zeros(n),
        "iou_raw": np.full(n, np.nan),
        "iou_processed": np.full(n, np.nan),
        "n_shared": np.full(n, np.nan),
        "n_added": np.full(n, np.nan),
        "n_removed": np.full(n, np.nan),
        "centroid": np.full((n, 3), np.nan),
        "extent": np.full((n, 3), np.nan),
    }
    previous = None
    for i, folder in enumerate(folders):
        raw, processed = load(folder, "raw"), load(folder, "processed")
        current = {"raw": keys(raw), "processed": keys(processed)}
        shape = stats(raw)
        out["n_raw"][i], out["n_processed"][i] = len(raw), len(processed)
        out["centroid"][i], out["extent"][i] = shape["centroid"], shape["extent"]
        if previous is not None:
            out["iou_raw"][i] = compare(current["raw"], previous["raw"])["iou"]
            out["iou_processed"][i] = compare(current["processed"], previous["processed"])["iou"]
            counts = compare(current[version], previous[version])
            for key in ("n_shared", "n_added", "n_removed"):
                out[key][i] = counts[key]
        previous = current

    out["iou"] = out[f"iou_{version}"]
    return out

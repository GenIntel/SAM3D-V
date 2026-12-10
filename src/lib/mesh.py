"""
Saves and reads the meshes a run writes and turns them into the arrays the views draw.

The per frame runner writes one surface per frame, in the frame the pose and the voxel cube share,
its positions quantized to 16 bits inside the surface's box and its colours to 8 bits. This file
writes and loads it, measures how far it moved from the frame before, runs a sequence in one pass,
and writes a surface turned about the grid middle or cut to a set of cells.

    from lib.mesh import change, load, save, save_glb, series, write_cut, write_turned
    save(folder, verts, faces, colors)
    save_glb(folder, glb)
    surface = load(folder)
    moved = change(surface["verts"], load(previous_folder)["verts"])
    curves = series(folders, 0.02)
    write_turned(folder, out_folder, turn)
    write_cut(folder, out_folder, packed)
"""

import numpy as np

# saved surface file
FILE = "mesh.npz"
# the rotation to_glb applies on the way out, z up to y up
_Y_UP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
# highest quantized position
_LEVELS = np.iinfo(np.uint16).max


# write a quantized surface
def save(folder, verts, faces, colors):
    verts = np.asarray(verts, np.float64).reshape(-1, 3)
    low, high = (verts.min(axis=0), verts.max(axis=0)) if len(verts) else (np.zeros(3),) * 2
    span = np.maximum(high - low, np.finfo(np.float32).eps)
    np.savez_compressed(
        folder / FILE,
        verts=np.round((verts - low) / span * _LEVELS).astype(np.uint16),
        low=low,
        span=span,
        faces=np.asarray(faces, np.int32),
        colors=np.round(np.asarray(colors, np.float64) * 255).astype(np.uint8),
    )


# glb into pose frame
def from_glb(glb):
    return {
        "verts": np.asarray(glb.vertices, np.float64) @ _Y_UP.T,
        "faces": np.asarray(glb.faces, np.int64),
        "colors": np.asarray(glb.visual.vertex_colors)[:, :3] / 255.0,
    }


# write a glb surface
def save_glb(folder, glb):
    save(folder, **from_glb(glb))


# read a saved surface
def load(folder):
    saved = np.load(folder / FILE)
    return {
        "verts": saved["verts"] * (saved["span"] / _LEVELS) + saved["low"],
        "faces": saved["faces"].astype(np.int64),
        "colors": saved["colors"] / 255.0,
    }


# one frame's surface turned about the grid middle, written as the runner writes it
def write_turned(folder, out_folder, turn):
    surface = load(folder)
    save(out_folder, surface["verts"] @ turn, surface["faces"], surface["colors"])


# one frame's surface cut to the faces near packed cells, written as the runner writes it
def write_cut(folder, out_folder, packed):
    from lib.voxel import faces_near

    surface = load(folder)
    faces = faces_near(surface["verts"], surface["faces"], packed)
    used, faces = np.unique(faces, return_inverse=True)
    save(out_folder, surface["verts"][used], faces.reshape(-1, 3), surface["colors"][used])


# points ready to be searched
def tree_of(points):
    from scipy.spatial import cKDTree

    return cKDTree(np.asarray(points).reshape(-1, 3))


def change(current, previous):
    """How far every vertex sits from the previous frame's surface, points or a built tree."""
    from scipy.spatial import cKDTree

    current = np.asarray(current).reshape(-1, 3)
    # first frame has moved nowhere
    if previous is None or (not isinstance(previous, cKDTree) and not len(previous)):
        return np.zeros(len(current))
    tree = previous if isinstance(previous, cKDTree) else tree_of(previous)
    return tree.query(current, workers=-1)[0]


# the two directions as one number
def _both_ways(forward, back):
    return 0.5 * float(forward.mean() + back.mean())


def chamfer(a, b):
    """Mean nearest neighbour distance between two surfaces, both directions."""
    if not len(a) or not len(b):
        return np.nan
    return _both_ways(change(a, b), change(b, a))


def stats(verts):
    """Where the surface sits and how big it is."""
    v = np.asarray(verts).reshape(-1, 3)
    if not len(v):
        return {"centroid": np.full(3, np.nan), "extent": np.full(3, np.nan)}
    return {"centroid": v.mean(axis=0), "extent": v.max(axis=0) - v.min(axis=0)}


def series(folders, scale):
    """One pass over the sequence: counts, chamfer against the previous frame, and shape stats."""
    n = len(folders)
    out = {
        "n_vertices": np.zeros(n),
        "n_triangles": np.zeros(n),
        "chamfer": np.full(n, np.nan),
        "moved": np.full(n, np.nan),
        "centroid": np.full((n, 3), np.nan),
        "extent": np.full((n, 3), np.nan),
    }
    previous, before = None, None
    for i, folder in enumerate(folders):
        surface = load(folder)
        verts, shape = surface["verts"], stats(surface["verts"])
        out["n_vertices"][i], out["n_triangles"][i] = len(verts), len(surface["faces"])
        out["centroid"][i], out["extent"][i] = shape["centroid"], shape["extent"]
        # this frame's tree serves the next one as the frame before
        here = tree_of(verts)
        if previous is not None:
            moved = change(verts, before)
            out["chamfer"][i] = _both_ways(moved, change(previous, here))
            out["moved"][i] = float((moved > scale).mean())
        previous, before = verts, here
    return out

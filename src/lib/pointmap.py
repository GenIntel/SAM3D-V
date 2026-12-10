"""
Reads the pointmaps a run saved and turns them into the arrays the views draw.

MoGe hands SAM3D one 3d point per pixel, in its own camera and its own units. This file keeps the
pixels inside the object mask, fits the one scale CO3D's depth pins, places them in the CO3D world
beside CO3D's own cloud, and runs a sequence in one pass.

    from lib.pointmap import frame_cloud, framing, reference_tree, series, view_frame
    cloud = frame_cloud(folder, mask_path, depth_path, camera)
    centre, distance = framing(reference, room)
    basis = view_frame(cameras)
    curves = series(entries, reference_tree(reference), 0.2)
"""

import numpy as np

from lib.co3d import camera_center, camera_centers, depth_scale, sample, unproject
from lib.render import FOV

# percentile of the cloud radius the view holds
_RADIUS = 90

# mask cut, half of the probability
_SOLID = 127

# camera marker distance and length, over the radius
_REACH, _LENGTH = 0.82, 0.22


# one frame's map, the points MoGe made and the colours beside them when saved
def load(folder):
    maps = {"xyz": np.load(folder / "pointmap.npy").astype(np.float64)}
    colors = folder / "pointmap_colors.npy"
    if colors.is_file():
        maps["colors"] = np.load(colors).astype(np.float64)
    return maps


# unit vector, safe on a zero
def _unit(vector):
    vector = np.asarray(vector, np.float64)
    return vector / max(np.linalg.norm(vector), 1e-9)


def place(points, scale, camera):
    """MoGe's camera frame points into the CO3D world, in CO3D's units."""
    rotation = np.asarray(camera["R"], np.float64)
    return (np.asarray(points, np.float64) * scale) @ rotation.T + camera_center(camera)


def frame_cloud(folder, mask_path, depth_path, camera):
    """One frame's masked map in the CO3D world, beside CO3D's own answer for the same pixels."""
    from lib.loaders import load_array, load_gray

    maps = load(folder)
    grid = maps["xyz"].shape[:2]
    mask = sample(load_gray(mask_path), grid) > _SOLID
    depth = sample(load_array(depth_path).astype(np.float64), grid)
    # the scale is fitted where CO3D has depth, the cloud is drawn over the whole mask
    scale = depth_scale(maps["xyz"], mask, depth)
    return {
        "world": place(maps["xyz"][mask], scale, camera),
        "colors": maps["colors"][mask],
        "truth": unproject(camera, grid, depth, mask)[0],
        "scale": scale,
    }


def view_frame(cameras):
    """The basis the viewpoints are read in, front, side and up, one per sequence."""
    centres = camera_centers(cameras)
    middle = centres.mean(axis=0)
    # normal of the plane the cameras lie in
    up = np.linalg.svd(centres - middle, full_matrices=False)[2][2]
    # mean of the cameras own up axes
    camera_up = np.mean([np.asarray(c["R"], np.float64)[:, 1] for c in cameras], axis=0)
    up = _unit(up if up @ camera_up > 0 else -up)
    start = centres[0] - middle
    front = _unit(start - up * (start @ up))
    return np.stack([front, np.cross(up, front), up])


def framing(reference, room=1.0):
    """Where the render camera looks, and how far back it stands to hold the reference cloud."""
    centre = np.median(np.asarray(reference, np.float64), axis=0)
    radius = np.percentile(np.linalg.norm(reference - centre, axis=1), _RADIUS)
    return centre, float(room * radius / np.tan(np.radians(FOV) / 2))


def frustum(camera, focal, size, centre, distance):
    """The camera as a pyramid, at MoGe's angle, in the direction the frame was shot from."""
    height, width = size
    radius = distance * np.tan(np.radians(FOV) / 2)
    length = _LENGTH * radius
    corners = length * np.array(
        [[x * width / (2 * focal), y * height / (2 * focal), 1.0] for x in (-1, 1) for y in (-1, 1)]
    )
    apex = centre + _unit(camera_center(camera) - centre) * _REACH * radius
    rotation = np.asarray(camera["R"], np.float64)
    points = np.vstack([np.zeros(3), corners]) @ rotation.T + apex
    return points, [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 4], [4, 3], [3, 1]]


def reference_tree(cloud):
    """The lookup both the error row and the trace measure against."""
    from scipy.spatial import cKDTree

    return cKDTree(np.asarray(cloud, np.float64))


def series(entries, tree, error_scale, centre):
    """One pass over the sequence: the fitted scale, the distance to CO3D and its ground floor."""
    n = len(entries)
    out = {
        "n_points": np.zeros(n),
        "scale": np.full(n, np.nan),
        "camera": np.full(n, np.nan),
        "distance": np.full(n, np.nan),
        "distance_p90": np.full(n, np.nan),
        "far": np.full(n, np.nan),
        "floor": np.full(n, np.nan),
    }
    for i, entry in enumerate(entries):
        cloud = frame_cloud(entry["folder"], entry["mask"], entry["depth"], entry["camera"])
        distance = tree.query(cloud["world"], workers=-1)[0]
        out["n_points"][i] = len(cloud["world"])
        out["scale"][i] = cloud["scale"]
        out["camera"][i] = np.linalg.norm(camera_center(entry["camera"]) - centre)
        out["distance"][i] = np.median(distance)
        out["distance_p90"][i] = np.percentile(distance, 90)
        out["far"][i] = float((distance > error_scale).mean())
        out["floor"][i] = np.median(tree.query(cloud["truth"], workers=-1)[0])
    # the two curves over their own medians, so one axis holds both
    out["scale_rel"] = out["scale"] / np.nanmedian(out["scale"])
    out["camera_rel"] = out["camera"] / np.nanmedian(out["camera"])
    # how far the two part, as one number per frame
    out["drift"] = out["scale_rel"] / out["camera_rel"]
    return out

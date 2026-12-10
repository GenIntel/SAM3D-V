"""
CO3D camera and depth math.

Converts the ndc_isotropic cameras CO3D ships into pixel intrinsics, moves points between world
and image space, and unpacks the depth maps. Every function takes the plain camera record stored
in the sequence metadata, so nothing here knows about the framework.

    from lib.co3d import depth_scale, intrinsics_pixels, project
    fx, fy, cx, cy = intrinsics_pixels(frame["camera"], frame["size"])
    pixels, depth = project(frame["camera"], frame["size"], points)
    scale = depth_scale(pointmap, mask, co3d_depth)
"""

from pathlib import Path

import numpy as np


# the four raw files CO3D ships for one frame
def raw_paths(raw_dir, category, sequence, name):
    folder = Path(raw_dir) / category / sequence
    return {
        "rgb": folder / "images" / f"{name}.jpg",
        "mask": folder / "masks" / f"{name}.png",
        "depth": folder / "depths" / f"{name}.jpg.geometric.png",
        "depth_mask": folder / "depth_masks" / f"{name}.png",
    }


# the sfm cloud CO3D ships for one sequence
def raw_point_cloud(raw_dir, category, sequence):
    return Path(raw_dir) / category / sequence / "pointcloud.ply"


# converts ndc_isotropic intrinsics to pixels
def intrinsics_pixels(camera, size):
    height, width = size
    half = min(height, width) / 2
    fx, fy = np.asarray(camera["focal_length"], dtype=np.float64) * half
    principal = np.asarray(camera["principal_point"], dtype=np.float64)
    cx = width / 2 - principal[0] * half
    cy = height / 2 - principal[1] * half
    return fx, fy, cx, cy


# camera center of one frame in world coordinates
def camera_center(camera):
    R = np.asarray(camera["R"], dtype=np.float64)
    T = np.asarray(camera["T"], dtype=np.float64)
    return -T @ R.T


# camera centers of a whole sequence
def camera_centers(cameras):
    return np.stack([camera_center(camera) for camera in cameras])


# radius and closure of the camera path around the object
def camera_path_stats(cameras):
    centers = camera_centers(cameras)
    radius = np.linalg.norm(centers - centers.mean(axis=0), axis=1)
    return {
        "camera_radius_mean": round(float(radius.mean()), 4),
        "camera_radius_std": round(float(radius.std()), 4),
        "loop_gap": round(float(np.linalg.norm(centers[0] - centers[-1])), 4),
    }


# projects world points into one frame, returns pixel coordinates and depth
def project(camera, size, points):
    R = np.asarray(camera["R"], dtype=np.float64)
    local = (points - camera_center(camera)) @ R
    fx, fy, cx, cy = intrinsics_pixels(camera, size)
    depth = local[:, 2]
    x = cx - fx * local[:, 0] / depth
    y = cy - fy * local[:, 1] / depth
    return np.stack([x, y], axis=1), depth


# unprojects a masked depth map into world points, returns the pixels it used
def unproject(camera, size, depth, mask):
    rows, cols = np.nonzero(mask & (depth > 0))
    z = depth[rows, cols]
    fx, fy, cx, cy = intrinsics_pixels(camera, size)
    local = np.stack([(cx - cols) * z / fx, (cy - rows) * z / fy, z], axis=1)

    R = np.asarray(camera["R"], dtype=np.float64)
    return local @ R.T + camera_center(camera), rows, cols


# an array read onto another grid, nearest so a mask stays a mask
def sample(array, shape):
    rows = ((np.arange(shape[0]) + 0.5) * array.shape[0] / shape[0]).astype(int)
    cols = ((np.arange(shape[1]) + 0.5) * array.shape[1] / shape[1]).astype(int)
    return array[rows[:, None], cols[None, :]]


def depth_scale(prediction, mask, depth):
    """The one number per frame that puts a predicted depth into CO3D's units."""
    pinned = mask & (depth > 0) & (prediction[:, :, 2] > 0)
    if not pinned.any():
        return np.nan
    return float(np.median(depth[pinned] / prediction[pinned][:, 2]))


# unpacks a CO3D depth png, float16 carried in uint16, and applies its scale
def read_depth_png(path, scale):
    from PIL import Image

    with Image.open(path) as image:
        depth = np.frombuffer(np.array(image, dtype=np.uint16), dtype=np.float16)
        depth = depth.astype(np.float32).reshape(image.size[1], image.size[0])
    return depth * scale

"""
Digital Twin Catalog (DTC) DSLR capture math.

Reads one raw DSLR capture, converts its OpenCV cameras into the CO3D camera record the rest of
the framework reads, splits the cameras into the rings of the capture rig, places the scanned
mesh in the capture's world frame, and ray casts its depth per camera, whose hits are the mask.
Pixel centres sit at integer coordinates, as in OpenCV. Ray casting runs one call at a time, each
call on every core.

    from lib import dtc
    capture = dtc.load_capture(raw_dir, "Airplane_B097C7SHJH_WhiteBlue_Lighting001")
    camera = dtc.to_co3d(capture["cameras"][0])
    axis = dtc.turntable_axis(capture["cameras"], capture["T_world_object"])
    rings = dtc.split_rings(capture["cameras"], capture["T_world_object"], axis, 3)
    path = dtc.model_path(raw_dir, capture["model"])
    vertices, faces = dtc.mesh_world(path, capture["T_world_object"])
    counts = dtc.seen_counts(dtc.raycast_scene(vertices, faces), points, frames)
"""

import json
import re
import threading
from pathlib import Path

import numpy as np

from lib.co3d import camera_center
from lib.co3d import project as project_co3d

# a point counts as seen when the first hit along its ray is this close to it, in metres
REACH = 2e-3
# OpenCV to PyTorch3D camera axes
_FLIP = np.diag([-1.0, -1.0, 1.0])
# one Open3D ray casting call at a time
_RAYCAST = threading.Lock()


# raw folder of one capture
def capture_dir(raw_dir, sequence):
    return Path(raw_dir) / "sequences" / sequence


# glb of one scanned object
def model_path(raw_dir, model):
    return Path(raw_dir) / "models" / model / "3d-asset.glb"


# lowercase words joined by underscores
def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def model_category(raw_dir, model):
    """Category of one scanned object as a folder name, from its first name word when unset."""
    meta = json.loads((Path(raw_dir) / "models" / model / "metadata.json").read_text())
    if meta.get("category"):
        return slug(meta["category"])
    return slug(re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", model.split("_")[0]))


def load_capture(raw_dir, sequence):
    """Cameras, object pose, object name and lighting of one raw DSLR capture."""
    folder = capture_dir(raw_dir, sequence)
    cameras = json.loads((folder / "camera_poses.json").read_text())["cameras"]
    pose = json.loads((folder / "object_pose.json").read_text())["mesh"]["T_world_object"]
    meta = json.loads((folder / "metadata.json").read_text())
    return {
        "cameras": sorted(cameras, key=lambda c: c["image"]),
        "T_world_object": np.asarray(pose, dtype=np.float64),
        "model": meta["model_name"][0],
        "lighting": meta["lighting"],
        "images": folder / "png",
    }


# pixel intrinsics matrix of one raw camera
def intrinsics(camera):
    k = camera["intrinsic"]
    return np.array([[k["fx"], 0.0, k["cx"]], [0.0, k["fy"], k["cy"]], [0.0, 0.0, 1.0]])


# world to camera rotation and translation of one raw camera
def extrinsics(camera):
    T = np.asarray(camera["T_camera_world"], dtype=np.float64)
    return T[:3, :3], T[:3, 3]


# camera centre in world coordinates
def centre(camera):
    R, t = extrinsics(camera)
    return -R.T @ t


def to_co3d(camera):
    """CO3D record of one OpenCV camera: PyTorch3D R and T, ndc_isotropic intrinsics."""
    R, t = extrinsics(camera)
    k = camera["intrinsic"]
    width, height = float(camera["width"]), float(camera["height"])
    half = min(width, height) / 2
    return {
        "R": (_FLIP @ R).T.tolist(),
        "T": (_FLIP @ t).tolist(),
        "focal_length": [k["fx"] / half, k["fy"] / half],
        "principal_point": [(width / 2 - k["cx"]) / half, (height / 2 - k["cy"]) / half],
    }


def turntable_axis(cameras, T_world_object):
    """Unit axis the rig's rings turn around, pointing from the object to the cameras.

    Consecutive cameras of a ring lie on a circle, so the cross product of two successive camera
    moves points along the axis. The dominant direction over all moves is refit on its better
    aligned half, which leaves the few moves between rings out.
    """
    centres = np.stack([centre(c) for c in cameras])
    moves = np.diff(centres, axis=0)
    normals = np.cross(moves[:-1], moves[1:])
    lengths = np.linalg.norm(normals, axis=1)
    normals = normals[lengths > 0] / lengths[lengths > 0, None]
    axis = np.linalg.svd(normals, full_matrices=False)[2][0]
    aligned = np.abs(normals @ axis)
    axis = np.linalg.svd(normals[aligned >= np.median(aligned)], full_matrices=False)[2][0]
    if np.median((centres - T_world_object[:3, 3]) @ axis) < 0:
        axis = -axis
    return axis


def split_rings(cameras, T_world_object, axis, count):
    """Cameras grouped into the rig's rings, lowest first, each in capture order.

    Rings are split at the largest gaps in camera height along the turntable axis. Elevation is
    taken from the object centre.
    """
    offsets = np.stack([centre(c) for c in cameras]) - T_world_object[:3, 3]
    height = offsets @ axis
    elevation = np.degrees(np.arcsin(height / np.linalg.norm(offsets, axis=1)))
    order = np.argsort(height)
    cuts = np.sort(np.argsort(np.diff(height[order]))[-(count - 1) :]) + 1
    rings = []
    for members in np.split(order, cuts):
        members = np.sort(members)
        rings.append({"cameras": [cameras[i] for i in members], "elevation": elevation[members]})
    return rings


# azimuth in degrees of every camera of one ring around the turntable axis
def azimuths(cameras, axis):
    centres = np.stack([centre(c) for c in cameras])
    flat = centres - centres.mean(axis=0)
    flat -= np.outer(flat @ axis, axis)
    u = flat[0] / np.linalg.norm(flat[0])
    return np.degrees(np.arctan2(flat @ np.cross(axis, u), flat @ u))


def off_orbit(cameras, axis):
    """Positions of the cameras of one ring whose pose leaves the orbit, worst first removed.

    A camera is off the orbit when its azimuth sits further than the ring's median step from the
    midpoint of its two neighbours in capture order, the ring closing on itself.
    """
    keep = list(range(len(cameras)))
    angles = azimuths(cameras, axis)
    while len(keep) > 2:
        a = angles[keep]
        before, after = np.roll(a, 1), np.roll(a, -1)
        middle = before + ((after - before + 180) % 360 - 180) / 2
        off = np.abs((a - middle + 180) % 360 - 180)
        step = np.median(np.abs((after - a + 180) % 360 - 180))
        worst = int(np.argmax(off))
        if off[worst] <= step:
            break
        keep.pop(worst)
    return sorted(set(range(len(cameras))) - set(keep))


def azimuth_steps(cameras, axis):
    """Angle in degrees between consecutive cameras of one ring around the turntable axis."""
    return np.abs((np.diff(azimuths(cameras, axis)) + 180) % 360 - 180)


def mesh_world(path, T_world_object):
    """Vertices in the capture's world frame and faces of one scanned object."""
    import trimesh

    mesh = trimesh.load(str(path), force="mesh", process=False)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    vertices = vertices @ T_world_object[:3, :3].T + T_world_object[:3, 3]
    return vertices, np.asarray(mesh.faces, dtype=np.int64)


# pixel coordinates and depth of world points in one camera
def project(camera, points):
    R, t = extrinsics(camera)
    local = points @ R.T + t
    pixels = local @ intrinsics(camera).T
    return pixels[:, :2] / pixels[:, 2:3], local[:, 2]


# ray casting scene of one placed mesh
def raycast_scene(vertices, faces):
    import open3d as o3d

    with _RAYCAST:
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(
            o3d.core.Tensor(vertices.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32))
        )
    return scene


def cast(scene, rays):
    """Hit parameter of every ray, in multiples of its direction, infinite where it misses."""
    import open3d as o3d

    with _RAYCAST:
        return scene.cast_rays(o3d.core.Tensor(np.ascontiguousarray(rays, np.float32)))[
            "t_hit"
        ].numpy()


def depth(camera, scene):
    """Camera z depth of the first mesh hit through every pixel centre, zero where none."""
    width, height = int(camera["width"]), int(camera["height"])
    rows, cols = np.mgrid[0:height, 0:width]
    pixels = np.stack([cols.ravel(), rows.ravel(), np.ones(rows.size)], axis=1)
    R, _ = extrinsics(camera)
    # directions with unit camera z, so the hit parameter is the z depth
    directions = pixels @ np.linalg.inv(intrinsics(camera)).T @ R
    origins = np.broadcast_to(centre(camera), directions.shape)
    hits = cast(scene, np.concatenate([origins, directions], axis=1)).reshape(height, width)
    return np.where(np.isfinite(hits), hits, 0.0)


def sample_surface(vertices, faces, count, seed=0):
    """Points spread over the whole mesh surface by area."""
    import trimesh

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    points, _ = trimesh.sample.sample_surface(mesh, count, seed=seed)
    return np.asarray(points)


# frames seeing each point
def seen_counts(scene, points, frames):
    counts = np.zeros(len(points), np.int32)
    for frame in frames:
        height, width = frame["size"]
        pixels, ahead = project_co3d(frame["camera"], frame["size"], points)
        inside = (
            (ahead > 0)
            & (pixels[:, 0] >= 0)
            & (pixels[:, 0] < width)
            & (pixels[:, 1] >= 0)
            & (pixels[:, 1] < height)
        )
        eye = camera_center(frame["camera"])
        offsets = points - eye
        distance = np.linalg.norm(offsets, axis=1)
        rays = np.concatenate([np.broadcast_to(eye, offsets.shape), offsets], axis=1)
        # the hit parameter counts in multiples of the ray, so the point sits at one
        reached = cast(scene, rays) * distance >= distance - REACH
        counts += (inside & reached).astype(np.int32)
    return counts

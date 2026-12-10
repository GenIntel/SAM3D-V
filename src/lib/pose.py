"""
Reads pose out of a runner record and turns it into plottable arrays.

A record stores one rotation, translation and scale per frame. This file picks the frames of one
sequence, puts them in order, and returns arrays ready to draw or write out: where the object is,
how far it has turned from the first frame, how big it is, and how much each of those changed since
the frame before, its orientation in the world, and where the camera sits around it.

    from lib.pose import frames_of, orbit, series
    curves = series(frames_of(payload, sequence="167_18184_34441"))
    path = orbit(frames, cameras)
"""

import numpy as np

from lib.render import FOV

# camera marker reach and length
_REACH, _LENGTH = 0.82, 0.22


# the frames of one sequence, in frame order
def frames_of(payload, sequence=None, method=None):
    found = []
    for result in payload.get("results", []):
        if method and result.get("method") != method:
            continue
        for frame in result.get("frames", []):
            if sequence and frame.get("sequence") != sequence:
                continue
            found.append(frame)
    return sorted(found, key=lambda f: str(f.get("frame")))


# put quaternions on one hemisphere
def canonical(quaternions):
    out = np.asarray(quaternions, np.float64).reshape(-1, 4)
    out = out / np.clip(np.linalg.norm(out, axis=1, keepdims=True), 1e-12, None)
    for i in range(1, len(out)):
        if float(out[i - 1] @ out[i]) < 0.0:
            out[i] = -out[i]
    return out


# angle in degrees between unit quaternions, row by row
def angle_between(a, b):
    dot = np.clip(np.abs(np.sum(np.atleast_2d(a) * np.atleast_2d(b), axis=1)), 0.0, 1.0)
    return np.degrees(2.0 * np.arccos(dot))


# steps, nan for the first frame
def _steps(values):
    out = np.full(len(values) + 1, np.nan)
    out[1:] = values
    return out


# change from the frame before, per row
def steps(values):
    values = np.asarray(values, np.float64)
    if values.ndim == 1:
        return _steps(np.abs(np.diff(values)))
    return _steps(np.linalg.norm(np.diff(values, axis=0), axis=1))


# rotation matrix from a quaternion
def to_matrix(quaternions):
    q = np.asarray(quaternions, np.float64).reshape(-1, 4)
    w, x, y, z = (q / np.clip(np.linalg.norm(q, axis=1, keepdims=True), 1e-12, None)).T
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], axis=-1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], axis=-1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=-1),
        ],
        axis=1,
    )


# angle in degrees of a rotation
def matrix_angle(matrices):
    trace = np.trace(np.asarray(matrices), axis1=1, axis2=2)
    return np.degrees(np.arccos(np.clip((trace - 1) / 2, -1.0, 1.0)))


# rotation axis of each matrix, unnormalised
def _axis(matrices):
    m = np.asarray(matrices)
    return np.stack(
        [m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]], axis=1
    )


def turn_deg(matrices):
    """Signed angle away from the first frame, within one half turn."""
    matrices = np.asarray(matrices, np.float64)
    if len(matrices) < 2:
        return np.zeros(len(matrices))

    # the axis the sequence turns around, from the step rotations
    steps_axis = _axis(np.einsum("nij,nkj->nik", matrices[1:], matrices[:-1]))
    axis = steps_axis / np.clip(np.linalg.norm(steps_axis, axis=1, keepdims=True), 1e-12, None)
    axis = axis.mean(axis=0)
    axis = axis / np.clip(np.linalg.norm(axis), 1e-12, None)

    relative = np.einsum("nij,kj->nik", matrices, matrices[0])
    sign = np.sign(_axis(relative) @ axis)
    sign[sign == 0] = 1.0
    return matrix_angle(relative) * sign


def world_series(frames, cameras):
    """Object orientation in the world, per frame, the same on every frame for a static object."""
    if not frames or not cameras:
        return {}

    R = np.asarray([c["R"] for c in cameras], np.float64)
    M = to_matrix(canonical([f["rotation"] for f in frames]))

    # object to world, one rotation per frame, measured against the middle one
    world_R = np.einsum("nij,nkj->nik", M, R)
    reference = world_R[len(world_R) // 2]
    return {
        "world_rotation_deg": matrix_angle(np.einsum("nij,kj->nik", world_R, reference)),
        "camera_step_deg": _steps(matrix_angle(np.einsum("nij,nkj->nik", R[:-1], R[1:]))),
    }


def align(source, target):
    """Umeyama similarity onto target, one rotation, scale and offset for the whole set."""
    source, target = np.asarray(source, np.float64), np.asarray(target, np.float64)
    a, b = source - source.mean(axis=0), target - target.mean(axis=0)
    u, singular, vt = np.linalg.svd(b.T @ a / len(a))
    flip = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    rotation = u @ flip @ vt
    scale = float(np.trace(np.diag(singular) @ flip) * len(a) / (a**2).sum())
    return scale * a @ rotation.T + target.mean(axis=0)


def orbit(frames, cameras):
    """Where the camera sits around the object, to compare SAM3D and CO3D trajectories."""
    if not frames or not cameras:
        return {}

    R = np.asarray([c["R"] for c in cameras], np.float64)
    T = np.asarray([c["T"] for c in cameras], np.float64)
    M = to_matrix(canonical([f["rotation"] for f in frames]))
    translation = np.asarray([f["translation"] for f in frames], np.float64)
    scale = (
        np.asarray([f["scale"] for f in frames], np.float64).reshape(len(frames), -1).mean(axis=1)
    )

    # the pose puts the object at (p * scale) @ M + t, so the camera sits at -(t @ M.T) / scale
    predicted = -np.einsum("nj,nkj->nk", translation, M) / scale[:, None]
    centres = -np.einsum("nj,nkj->nk", T, R)
    return {"orbit": align(predicted, centres), "reference_orbit": centres}


def camera_eye(frame, grid):
    """Predicted camera position, in grid cells."""
    rotation = to_matrix(frame["rotation"])[0]
    size = float(np.mean(frame["scale"]))
    translation = np.asarray(frame["translation"], np.float64).reshape(3)
    # camera position in grid cells
    return (-(translation @ rotation.T) / max(size, 1e-9) + 0.5) * grid


def camera_frustum(frame, centre, distance, grid):
    """Predicted camera as a pyramid, points and segments."""
    height, width = frame["image_size"]
    # focal in pixels
    focal = float(frame["intrinsics"][0][0]) * width
    radius = distance * np.tan(np.radians(FOV) / 2)
    length = _LENGTH * radius
    corners = length * np.array(
        [[x * width / (2 * focal), y * height / (2 * focal), 1.0] for x in (-1, 1) for y in (-1, 1)]
    )
    rotation = to_matrix(frame["rotation"])[0]
    offset = camera_eye(frame, grid) - centre
    apex = centre + offset / max(np.linalg.norm(offset), 1e-9) * _REACH * radius
    points = np.vstack([np.zeros(3), corners]) @ rotation.T + apex
    return points, [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 4], [4, 3], [3, 1]]


def reference_series(cameras, centre):
    """Object position, distance and camera turn, based on the CO3D."""
    if not cameras or centre is None:
        return {}

    R = np.asarray([c["R"] for c in cameras], np.float64)
    T = np.asarray([c["T"] for c in cameras], np.float64)
    centres = -np.einsum("nj,nkj->nk", T, R)
    offset = np.asarray(centre, np.float64) - centres
    return {
        "reference_translation": np.einsum("nj,njk->nk", offset, R),
        "reference_distance": np.linalg.norm(offset, axis=1),
        "reference_rotation_deg": turn_deg(R),
    }


# constant matching prediction to reference
def fit_constant(prediction, reference):
    a = np.asarray(prediction, np.float64).reshape(-1)
    b = np.asarray(reference, np.float64).reshape(-1)
    denominator = float(a @ a)
    return float(a @ b / denominator) if denominator > 1e-12 else 1.0


def series(frames):
    """Curves for one sequence: absolute pose per frame, plus the step from the frame before."""
    if not frames:
        return {}

    rotation = canonical([f["rotation"] for f in frames])
    translation = np.asarray([f["translation"] for f in frames], np.float64)
    scales = np.asarray([f["scale"] for f in frames], np.float64).reshape(len(frames), -1)
    return {
        "names": [str(f.get("frame")) for f in frames],
        "translation": translation,
        "rotation_deg": turn_deg(to_matrix(rotation)),
        # mean scale and its spread
        "scale": scales.mean(axis=1),
        "scale_spread": float(np.max(scales.max(axis=1) - scales.min(axis=1))),
        "translation_step": _steps(np.linalg.norm(np.diff(translation, axis=0), axis=1)),
        "rotation_step": _steps(angle_between(rotation[:-1], rotation[1:])),
        "scale_step": _steps(np.abs(np.diff(scales.mean(axis=1)))),
    }

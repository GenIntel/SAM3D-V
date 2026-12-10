"""
Pointmap maths behind the pointmap viewer.

Pins the scale CO3D's depth fits, the placement into the CO3D world, the basis the viewpoints are
read in, and the frustum the camera is drawn as.

    pytest tests/test_pointmap.py
"""

import numpy as np
import pytest

from lib.co3d import camera_center, intrinsics_pixels, project, sample
from lib.pointmap import frame_cloud, framing, frustum, place, view_frame

# a camera looking down the world z axis from six units back, x left and y up
_R = np.eye(3)
_CENTRE = np.array([0.0, 0.0, -6.0])
_CAMERA = {
    "R": _R.tolist(),
    "T": (-_CENTRE @ _R).tolist(),
    "focal_length": [2.0, 2.0],
    "principal_point": [0.0, 0.0],
}

# a grid of cameras standing around the origin, in a plane tilted off the world axes
_TILT = np.array([0.0, -0.86, -0.51])


# cameras on a circle in the plane the tilt is normal to
def _orbit(n=12, radius=5.0):
    up = _TILT / np.linalg.norm(_TILT)
    first = np.cross(up, [1.0, 0.0, 0.0])
    first /= np.linalg.norm(first)
    second = np.cross(up, first)
    cameras = []
    for angle in np.linspace(0, 2 * np.pi, n, endpoint=False):
        centre = radius * (np.cos(angle) * first + np.sin(angle) * second)
        forward = -centre / np.linalg.norm(centre)
        side = np.cross(up, forward)
        # columns are the camera axes in the world, x, y then z
        rotation = np.stack([side, up, forward], axis=1)
        cameras.append({"R": rotation.tolist(), "T": (-centre @ rotation).tolist()})
    return cameras


# a pointmap the way a camera makes one, every pixel on its own ray
def _pinhole(shape, depth):
    rows, cols = np.mgrid[0 : shape[0], 0 : shape[1]]
    fx, fy, cx, cy = intrinsics_pixels(_CAMERA, shape)
    return np.stack(
        [(cx - cols) * depth / fx, (cy - rows) * depth / fy, depth * np.ones(shape)], -1
    )


# a pointmap, mask and depth written the way a run and the dataset write them
def _write(folder, xyz, depth, mask):
    from PIL import Image

    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "pointmap.npy", np.asarray(xyz, np.float32))
    np.save(folder / "pointmap_colors.npy", np.zeros_like(np.asarray(xyz, np.float32)))
    np.save(folder / "depth.npy", np.asarray(depth, np.float32))
    Image.fromarray((np.asarray(mask) * 255).astype(np.uint8)).save(folder / "mask.png")
    return folder, folder / "mask.png", folder / "depth.npy"


def test_a_full_resolution_map_lands_on_the_pointmap_grid():
    array = np.arange(24).reshape(4, 6)
    # every cell of the small grid takes the source pixel its centre falls on
    assert sample(array, (2, 3)).tolist() == [[7, 9, 11], [19, 21, 23]]


def test_a_placed_point_projects_back_to_the_pixel_it_came_from():
    # one point four units down the camera axis, off to one side
    point = np.array([[0.5, 0.25, 4.0]])
    world = place(point, 2.0, _CAMERA)
    pixels, depth = project(_CAMERA, (100, 100), world)
    # the scale multiplies the distance, and the point keeps its place in the frame
    assert depth == pytest.approx(8.0)
    assert world[0] == pytest.approx([1.0, 0.5, 2.0])
    assert pixels[0] == pytest.approx(
        project(_CAMERA, (100, 100), place(point, 1.0, _CAMERA))[0][0]
    )


def test_the_view_frame_stands_up_and_faces_the_first_camera():
    cameras = _orbit()
    basis = view_frame(cameras)
    front, side, up = basis
    assert basis @ basis.T == pytest.approx(np.eye(3), abs=1e-9)
    # up is the normal of the plane the cameras orbit in, pointing the way they look up
    assert up == pytest.approx(_TILT / np.linalg.norm(_TILT), abs=1e-6)
    assert front == pytest.approx(camera_center(cameras[0]) / 5.0, abs=1e-6)
    assert np.cross(up, front) == pytest.approx(side, abs=1e-9)


def test_the_camera_stands_back_far_enough_to_hold_the_cloud():
    angles = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    shell = np.stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)], axis=1) + [1.0, 2, 3]
    centre, distance = framing(shell)
    assert centre == pytest.approx([1.0, 2.0, 3.0], abs=1e-6)
    # a unit radius at a 45 degree field of view sits at 1 / tan(22.5)
    assert distance == pytest.approx(2.4142, abs=1e-3)


def test_the_camera_is_drawn_in_its_own_direction_at_its_own_angle():
    points, segments = frustum(
        _CAMERA, focal=100.0, size=(400, 200), centre=np.zeros(3), distance=10.0
    )
    radius = 10.0 * np.tan(np.radians(45.0) / 2)
    assert len(points) == 5 and len(segments) == 8
    # the apex stands on the line to the camera, brought in to the edge of the framing
    assert points[0] == pytest.approx(_CENTRE / 6.0 * 0.82 * radius)
    # every corner opens by the half angle the focal gives, width then height
    rays = points[1:] - points[0]
    assert np.abs(rays[:, 0] / rays[:, 2]) == pytest.approx(1.0)
    assert np.abs(rays[:, 1] / rays[:, 2]) == pytest.approx(2.0)


def test_the_scale_comes_from_the_depth_inside_the_mask(tmp_path):
    xyz = _pinhole((4, 4), 2.0)
    mask = np.zeros((4, 4), bool)
    mask[1:3, 1:3] = True
    # co3d puts the masked pixels three times further away than moge did
    depth = np.where(mask, 6.0, 0.0)
    folder, mask_path, depth_path = _write(tmp_path / "frame000000", xyz, depth, mask)

    cloud = frame_cloud(folder, mask_path, depth_path, _CAMERA)
    assert cloud["scale"] == pytest.approx(3.0)
    assert len(cloud["world"]) == 4
    # the fitted cloud lands where co3d's own depth put it
    assert cloud["world"] == pytest.approx(cloud["truth"], abs=1e-6)


def test_a_pixel_off_the_surface_does_not_move_the_scale(tmp_path):
    xyz = _pinhole((4, 4), 2.0)
    mask = np.ones((4, 4), bool)
    depth = np.full((4, 4), 6.0)
    # one silhouette pixel left hanging between the object and what is behind it
    xyz[0, 0, 2] = 40.0
    folder, mask_path, depth_path = _write(tmp_path / "flying", xyz, depth, mask)
    assert frame_cloud(folder, mask_path, depth_path, _CAMERA)["scale"] == pytest.approx(3.0)


def test_a_frame_with_no_depth_fits_no_scale(tmp_path):
    folder, mask_path, depth_path = _write(
        tmp_path / "blank", _pinhole((2, 2), 1.0), np.zeros((2, 2)), np.ones((2, 2), bool)
    )
    assert np.isnan(frame_cloud(folder, mask_path, depth_path, _CAMERA)["scale"])

"""
Pins the DTC capture math in src/lib/dtc.py.

A converted camera has to project like the raw OpenCV camera through lib.co3d, ray cast depth has
to be the camera z of the mesh, and the ring split has to recover planted rings in capture order.

    pytest tests/test_dtc.py
"""

import json

import numpy as np

from lib import co3d, dtc

# planted rig: elevations in degrees, cameras per ring, ring radius in metres
ELEVATIONS, PER_RING, RADIUS = (3.0, 31.0, 51.0), 40, 0.7


# raw OpenCV camera looking from centre at target
def _camera(centre, target, up, focal=500.0, width=320, height=240, name="im_0001.png"):
    z = (target - centre) / np.linalg.norm(target - centre)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, -R @ centre
    return {
        "image": name,
        "T_camera_world": T.tolist(),
        "width": float(width),
        "height": float(height),
        "intrinsic": {"fx": focal, "fy": focal, "cx": width / 2 + 3.0, "cy": height / 2 - 5.0},
    }


def test_camera_conversion():
    """The CO3D record projects every point where the OpenCV camera does."""
    rng = np.random.default_rng(0)
    camera = _camera(np.array([0.3, 0.4, -1.5]), np.zeros(3), np.array([0.0, 1.0, 0.0]))
    points = rng.normal(scale=0.2, size=(100, 3))
    expected, z = dtc.project(camera, points)
    size = [int(camera["height"]), int(camera["width"])]
    pixels, depth = co3d.project(dtc.to_co3d(camera), size, points)
    assert np.allclose(pixels, expected, atol=1e-6)
    assert np.allclose(depth, z, atol=1e-9)


def test_depth_is_camera_z():
    """A plane facing the camera reads its distance inside its image and zero outside."""
    camera = _camera(np.zeros(3), np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0]))
    distance, half = 2.0, 0.2
    vertices = np.array(
        [
            [-half, -half, distance],
            [half, -half, distance],
            [half, half, distance],
            [-half, half, distance],
        ]
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    depth = dtc.depth(camera, dtc.raycast_scene(vertices, faces))
    k = camera["intrinsic"]
    centre = (int(round(k["cy"])), int(round(k["cx"])))
    assert abs(depth[centre] - distance) < 1e-4
    assert depth[0, 0] == 0
    # the plane covers its projected square, up to its border pixels
    side = 2 * half * k["fx"] / distance
    assert abs((depth > 0).sum() - side**2) < 4 * side


def test_parallel_casts_agree():
    """Depth cast from many threads at once matches the same cast from one thread."""
    from concurrent.futures import ThreadPoolExecutor

    rng = np.random.default_rng(2)
    vertices = rng.normal(scale=0.2, size=(3000, 3)) + [0.0, 0.0, 1.5]
    faces = rng.integers(0, len(vertices), size=(4000, 3))
    camera = _camera(np.zeros(3), np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0]))
    expected = dtc.depth(camera, dtc.raycast_scene(vertices, faces))

    def one(_):
        return dtc.depth(camera, dtc.raycast_scene(vertices, faces))

    with ThreadPoolExecutor(8) as pool:
        for depth in pool.map(one, range(16)):
            assert np.array_equal(depth, expected)


def test_model_category(tmp_path):
    """A category becomes a folder name, and a missing one comes from the object name."""
    for model, meta in [
        ("Mallard_B01_Green", {"category": "mallard (fake duck)"}),
        ("PlateHolder", {"license": "CC_BY-SA"}),
    ]:
        folder = tmp_path / "models" / model
        folder.mkdir(parents=True)
        (folder / "metadata.json").write_text(json.dumps(meta))
    assert dtc.model_category(tmp_path, "Mallard_B01_Green") == "mallard_fake_duck"
    assert dtc.model_category(tmp_path, "PlateHolder") == "plate_holder"


def test_split_rings():
    """Three planted rings come back grouped, lowest first, in capture order, with the object
    lying on its side so its own up axis is not the turntable's."""
    up = np.array([0.0, 1.0, 0.0])
    cameras, truth = [], []
    for ring, elevation in enumerate(ELEVATIONS):
        for i in range(PER_RING):
            a, e = np.radians(i * 360.0 / PER_RING), np.radians(elevation)
            centre = RADIUS * np.array([np.cos(e) * np.cos(a), np.sin(e), np.cos(e) * np.sin(a)])
            name = f"im_{ring * PER_RING + i + 1:04d}.png"
            cameras.append(_camera(centre, np.zeros(3), up, name=name))
            truth.append((ring, name))
    lying = np.eye(4)
    lying[:3, :3] = [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]
    axis = dtc.turntable_axis(cameras, lying)
    assert np.allclose(axis, up, atol=1e-6)
    rings = dtc.split_rings(cameras, lying, axis, len(ELEVATIONS))
    assert [len(r["cameras"]) for r in rings] == [PER_RING] * len(ELEVATIONS)
    for index, ring in enumerate(rings):
        assert [c["image"] for c in ring["cameras"]] == [n for r, n in truth if r == index]
        assert np.allclose(ring["elevation"], ELEVATIONS[index], atol=1e-6)
        assert np.allclose(dtc.azimuth_steps(ring["cameras"], axis), 360.0 / PER_RING)
        assert dtc.off_orbit(ring["cameras"], axis) == []


def test_off_orbit():
    """A camera whose pose jumps across the ring is found, a missing shot is not."""
    up = np.array([0.0, 1.0, 0.0])
    angles = [i * 360.0 / PER_RING for i in range(PER_RING) if i != 5]
    angles[20] = 135.0
    cameras = []
    for a in np.radians(angles):
        centre = RADIUS * np.array([np.cos(a), 0.3, np.sin(a)])
        cameras.append(_camera(centre, np.zeros(3), up))
    assert dtc.off_orbit(cameras, up) == [20]

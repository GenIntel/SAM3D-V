"""
Pins the ground truth visibility in src/tasks/visibility_truth.py on a planted scene.

A box shell is seen face on by one camera, so its front face cells are truly seen and the rest
not seen. Labels from that known visibility score perfectly, the same labels flipped score zero,
and cells placed off the box get no true label and leave the counts unchanged. A placement turned
into a camera pose lands every cell where the placement does, with no pose error.

    pytest tests/test_visibility_truth.py
"""

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from lib import dtc
from lib import visibility_labeling as vis
from lib.voxel import GRID
from tasks import visibility_truth as truth
from tests.test_dtc import _camera

# first and last shell cell of the planted box on each axis
LOW, HIGH = 16, 47
# points sampled over the box, and the camera distance in box sides
CLOUD_POINTS, DISTANCE = 200_000, 4.0
# largest distance to the surface with a true label, in cells
SURFACE_CELLS = 2.0
# side of the planted pointmap, its depth and the true depth
POINTMAP_SIDE, POINTMAP_Z, TRUE_Z = 8, 1.0, 2.5
# score counted as perfect
SAME = 1 - 1e-9
# round trip slack: rotation in degrees, shift in cells, scale ratio
ROUND_DEGREES, ROUND_CELLS, ROUND_SCALE = 1e-4, 1e-6, 1e-9


# box shell cells, the box placed at the unit cube
def _scene():
    axis = np.arange(LOW, HIGH + 1)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    cells = grid[((grid == LOW) | (grid == HIGH)).any(1)]
    side = (HIGH + 1 - LOW) / GRID
    box = trimesh.creation.box(extents=(side,) * 3)
    vertices, faces = np.asarray(box.vertices), np.asarray(box.faces)
    cloud = dtc.sample_surface(vertices, faces, CLOUD_POINTS)
    scene = dtc.raycast_scene(vertices, faces)
    raw = _camera(np.array([0.0, 0.0, DISTANCE * side]), np.zeros(3), np.array([0.0, 1.0, 0.0]))
    frame = {"camera": dtc.to_co3d(raw), "size": [int(raw["height"]), int(raw["width"])]}
    mask = np.where(dtc.depth(raw, scene) > 0, 255, 0)
    placement = {"scale": 1.0, "turn": np.eye(3), "shift": np.zeros(3)}
    return cells, (cloud, cKDTree(cloud), scene, frame, mask), placement


# known visibility, the front face seen and its rim undecided
def _known(cells):
    front = cells[:, 2] == HIGH
    rim = front & ((cells[:, :2] == LOW) | (cells[:, :2] == HIGH)).any(1)
    labels = np.where(front, vis.SEEN, vis.NOT_SEEN)
    labels[rim] = vis.UNKNOWN
    return labels.astype(np.int8)


# true labels of the planted cells
def _truth(cells, scan, placement):
    unit = (cells + 0.5) / GRID - 0.5
    cloud, tree, scene, frame, mask = scan
    return truth.true_cells(placement, unit, cloud, tree, scene, frame, mask, SURFACE_CELLS)[0]


def test_known_visibility_is_perfect():
    """Labels from the known visibility match the truth on every decided cell and token."""
    cells, scan, placement = _scene()
    true, known = _truth(cells, scan, placement), _known(cells)
    decided = known != vis.UNKNOWN
    assert np.array_equal(true[decided], known[decided])
    counts = truth.confusion(known, true)
    assert counts["fp"] == counts["fn"] == 0 and counts["tp"] > 0 and counts["tn"] > 0
    assert all(value > SAME for value in truth.metrics(counts).values())
    _, true_tokens = vis.label_tokens(cells, true)
    _, known_tokens = vis.label_tokens(cells, known)
    tokens = truth.metrics(truth.confusion(known_tokens, true_tokens))
    assert all(value > SAME for value in tokens.values())


def test_flipped_labels_score_zero():
    """Seen and not seen swapped gets every seen score to zero."""
    cells, scan, placement = _scene()
    true, known = _truth(cells, scan, placement), _known(cells)
    flipped = np.where(
        known == vis.SEEN, vis.NOT_SEEN, np.where(known == vis.NOT_SEEN, vis.SEEN, known)
    )
    scores = truth.metrics(truth.confusion(flipped, true))
    assert all(value == 0 for value in scores.values())


def test_off_surface_cells_are_excluded():
    """Cells deep inside the box get no true label and change no count."""
    cells, scan, placement = _scene()
    inside = np.array([[GRID // 2] * 3, [GRID // 2 + 1] * 3])
    both = np.concatenate([cells, inside])
    true = _truth(both, scan, placement)
    assert (true[len(cells) :] == vis.UNKNOWN).all()
    predicted = np.concatenate([_known(cells), np.full(len(inside), vis.SEEN, np.int8)])
    assert truth.confusion(predicted, true) == truth.confusion(_known(cells), true[: len(cells)])


def test_camera_pose_round_trip():
    """A placement as a camera pose places the cells in the world where the placement does."""
    rng = np.random.default_rng(0)
    rows, cols = np.mgrid[0:POINTMAP_SIDE, 0:POINTMAP_SIDE]
    pointmap = np.stack([cols, rows, np.full(rows.shape, POINTMAP_Z)], -1).astype(np.float64)
    full = np.full((POINTMAP_SIDE,) * 2, 255)
    depth = np.full((POINTMAP_SIDE,) * 2, TRUE_Z)
    _, scan, _ = _scene()
    frame = vis.Frame(pointmap, full, depth, scan[3]["camera"], np.eye(3), 0)
    turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    turn *= np.sign(np.linalg.det(turn))
    placement = {"scale": 0.3, "turn": turn, "shift": rng.normal(size=3)}
    pose = truth.camera_pose(placement, frame)
    unit = rng.random((100, 3)) - 0.5
    assert np.allclose(frame.to_world(vis.place(unit, pose)), truth.to_world(unit, placement))
    error = truth.pose_error(pose, frame, placement)
    assert error["rotation_deg"] < ROUND_DEGREES and error["shift_cells"] < ROUND_CELLS
    assert abs(error["scale_ratio"] - 1) < ROUND_SCALE

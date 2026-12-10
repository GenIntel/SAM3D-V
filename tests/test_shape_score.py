"""
Pins the shape scoring in src/lib/shape_score.py on known answers.

A cloud scores perfectly against itself, a plane shifted two cells off scores two cells of
Chamfer, alignment undoes a planted similarity, and the regions split a planted cloud at its seen
half.

    pytest tests/test_shape_score.py
"""

import numpy as np

from lib import shape_score as score

# points per box face, and the boxes of the planted shape as corner and size
FACE_POINTS = 4000
BOXES = (
    ((0.0, 0.0, 0.0), (1.0, 0.4, 0.3)),
    ((0.0, 0.0, 0.3), (0.3, 0.4, 0.7)),
    ((0.6, 0.1, 0.3), (0.2, 0.2, 0.2)),
)
# cells the shifted plane moves, and the Chamfer tolerance for its lateral gaps
SHIFT_CELLS, CHAMFER_SLACK = 2, 0.1
# planted similarity scale, points used and the median error allowed, in cells
PLANTED_SCALE, PLANTED_POINTS, ERROR_CELLS = 20.0, 6000, 0.5
# score counted as perfect
SAME = 1 - 1e-9


# surface points of the boxes
def _shape(seed=0):
    rng = np.random.default_rng(seed)
    points = []
    for corner, size in BOXES:
        for axis in range(3):
            for side in (0.0, 1.0):
                face = rng.random((FACE_POINTS, 3))
                face[:, axis] = side
                points.append(np.asarray(corner) + face * np.asarray(size))
    return np.concatenate(points)


def test_against_itself():
    """A cloud against itself is perfect on every metric."""
    truth = score.Truth(_shape())
    result = score.score_shape(truth, truth.points, truth.points)["seen"]
    assert result["iou"] > SAME and result["chamfer"] < 1e-9
    assert all(result[f"f_{tau}"] > SAME for tau in score.TAUS)


def test_shifted_plane():
    """A plane moved off itself by two cells has Chamfer two and no match at one cell."""
    rng = np.random.default_rng(0)
    plane = np.concatenate([rng.random((20000, 2)), np.zeros((20000, 1))], axis=1)
    truth = score.Truth(plane)
    moved = truth.points + np.array([0, 0, SHIFT_CELLS * truth.cell])
    result = score.score_shape(truth, moved, moved)["seen"]
    assert abs(result["chamfer"] - SHIFT_CELLS) < CHAMFER_SLACK
    assert result["f_1"] == 0.0 and result["iou"] == 0.0


def test_alignment_recovers_similarity():
    """Alignment undoes a random similarity from the shape and the cloud alone."""
    truth = score.Truth(_shape())
    rng = np.random.default_rng(1)
    points = truth.points[rng.permutation(len(truth.points))[:PLANTED_POINTS]]
    for seed in range(3):
        q = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))[0]
        q[:, 2] *= np.sign(np.linalg.det(q))
        start = (points - points.mean(axis=0)) @ q / PLANTED_SCALE + np.array([3.0, -2.0, 1.0])
        scale, turn, shift = score.fit_shape(start, truth, score.coarse_starts(start, truth))
        error = np.linalg.norm(scale * start @ turn + shift - points, axis=1) / truth.cell
        assert abs(scale - PLANTED_SCALE) / PLANTED_SCALE < 0.01
        assert np.median(error) < ERROR_CELLS


def test_regions():
    """A shape of the seen half has no hidden precision and no hidden recall."""
    cloud = _shape()
    truth = score.Truth(cloud, lambda p: p[:, 0] < np.median(cloud[:, 0]))
    assert truth.regions == score.REGIONS
    half = truth.points[truth.seen]
    result = score.score_shape(truth, half, half)
    assert result["seen"]["f_1"] > SAME
    assert np.isnan(result["hidden"]["precision_1"]) and result["hidden"]["recall_1"] < 0.5
    assert result["whole"]["recall_1"] < result["seen"]["recall_1"]


def test_all_seen_has_one_region():
    """A cloud with no seen flags has the seen region alone."""
    assert score.Truth(_shape()).regions == ("seen",)

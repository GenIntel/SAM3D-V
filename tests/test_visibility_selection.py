"""
Pins the visibility selection in src/lib/visibility_selection.py.

The hard concrete gate has to reach exact zeros and ones, the folds have to test every sequence once
and never validate on a test sequence, the pose features have to follow the labeling's placement,
and a gated probe has to find a signal planted in one known group. The planted group test, with
trained and pre fitted probes and on the lasso path, needs a gpu, the others do not.

    pytest tests/test_visibility_selection.py
"""

import numpy as np
import pytest
import torch

from lib import visibility_selection as vs
from lib.visibility_labeling import place

# planted signal test sizes
PLACES, TOKENS, PLANTED = 12, 6000, (7, 0)


def test_gate_ends():
    """A closed gate is exactly zero, an open one exactly one, and openness rises with log alpha."""
    log_alpha = torch.tensor([-10.0, 0.0, 10.0])
    value = vs.gate_value(log_alpha)
    assert value[0] == 0 and value[2] == 1
    assert (vs.open_probability(log_alpha).diff() > 0).all()


def test_split():
    """Every sequence tests in exactly one fold and never validates while it tests."""
    frames = [
        {"sequence": f"{c}{i}", "category": c} for c in ("a", "b", "c", "d") for i in range(3)
    ]
    folds = [[f"{c}{i}" for c in "abcd"] for i in range(3)]
    tested = []
    for fold in range(3):
        sides = vs.split(frames, folds, fold, validation=True)
        assert {s for s, v in sides.items() if v == "test"} == set(folds[fold])
        val = {s for s, v in sides.items() if v == "val"}
        assert len(val) == 2 and not val & set(folds[fold])
        tested += folds[fold]
    assert sorted(tested) == sorted(f["sequence"] for f in frames)


def test_pose_features():
    """The placed token matches the labeling placement and the view leaves the camera centre."""
    rotation = np.eye(3)[[1, 2, 0]]
    pose = (rotation, np.array([0.1, -0.2, 2.0]), 0.8)
    frames = [
        {
            "sam3d_pose": {
                "rotation": pose[0].tolist(),
                "translation": pose[1].tolist(),
                "scale": pose[2],
            }
        }
    ]
    position = np.array([[0.25, 0.5, 0.75]])
    x = vs.pose_features(position, 16, frames, np.array([0]))
    unit = position + 0.5 / 16 - 0.5
    assert np.allclose(x[0, 3:6], place(unit, pose)[0])
    camera = x[0, 9:12]
    assert np.allclose(place(camera[None], pose), 0)
    assert np.allclose(x[0, 6:9], (unit[0] - camera) / np.linalg.norm(unit[0] - camera))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a gpu")
def test_planted_group():
    """With the signal in one group only, a budget of one keeps exactly that group open."""
    rng = np.random.default_rng(0)
    arrays = {
        "state": rng.standard_normal((PLACES, TOKENS, 16)).astype(np.float16),
        "look": rng.standard_normal((PLACES, TOKENS, 8)).astype(np.float16),
    }
    signal = arrays["state"][PLANTED[0]].astype(np.float32) @ rng.standard_normal(16)
    share = torch.as_tensor(1 / (1 + np.exp(-2 * signal)), dtype=torch.float32, device="cuda")
    data = vs.load(arrays, np.arange(TOKENS), 16, "cuda")
    rows = {
        "train": torch.arange(4000, device="cuda"),
        "val": torch.arange(4000, 5000, device="cuda"),
    }
    options = {
        "time_of": [p // 4 for p in range(PLACES)],
        "hidden": 8,
        "head": "linear",
        "time_gates": False,
        "time_cost": 0.0,
        "dense_epochs": 2,
        "prune_epochs": 30,
        "refit_epochs": 3,
        "batch": 512,
        "lr": 1e-2,
        "weight_decay": 0.0,
        "gate_lr": 0.05,
        "anneal": 0.75,
        "pressure": 1.0,
    }
    model, _ = vs.train(data, vs.statistics(data, rows["train"]), rows, share, options, 1)
    opened = torch.nonzero(model.gates("test") > 0).tolist()
    assert opened == [list(PLANTED)]

    # pre fitted probes under uniform gates
    stats = vs.statistics(data, rows["train"])
    fitted = vs.prefit(data, stats, rows["train"], share, 0.1)
    options["hidden"] = 1
    model, _ = vs.train(data, stats, rows, share, options, 1, fitted=fitted)
    assert torch.nonzero(model.gates("test") > 0).tolist() == [list(PLANTED)]

    # the planted group enters the lasso path first
    scores = vs.group_scores(data, stats, fitted, rows["train"], 512).flatten(1)
    val = vs.group_scores(data, stats, fitted, rows["val"], 512).flatten(1)
    order, _ = vs.lasso_path(scores, share[rows["train"]], val, share[rows["val"]], 10, 1e-2, 100)
    assert order[0] == PLANTED[0] * len(arrays) + PLANTED[1]

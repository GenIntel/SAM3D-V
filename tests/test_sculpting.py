"""
Pins the sculpting record, hold memory, gate and carving on planted cells.

A cell seen once with SAM3D agreeing is certain, a flip flopping cell is not, a cell never seen
never enters the sculpt however often SAM3D predicts it, a capped cell can still be carved out,
a held token keeps the latent of the frame it turned certain, a token the model keeps disagreeing
with is released and blocked, the carving ray cast stops the margin short of the first hit, stage 2
features land on the cells of another frame by grid position, a cell's texture is certain only
when it was seen enough times alike, and the pose guidance pulls only its groups, only when set.
Needs neither a checkpoint nor a gpu.

    pytest tests/test_sculpting.py
"""

import numpy as np
import torch

from lib import sculpting
from lib import visibility_labeling as vis
from lib.evidence import Evidence
from lib.voxel import GRID, TOKENS
from methods.sam3d import SAM3DMethod, _on_cells

# the locked record settings
SETTINGS = {"prior": 1.0, "cap": 8, "decay": 0.8, "e_min": 1, "o_min": 0.5}
# most conflict of a certain cell, frames of release
C_MAX, RELEASE_FRAMES = 0.5, 3
CELL, NONE = np.array([0]), np.empty(0, np.int64)
EVERY = np.ones(GRID**3, bool)


# one frame of the planted cell
def _frame(record, occupied, seen=False, carved=False):
    record.predict(CELL if occupied else NONE, EVERY)
    record.observe(CELL if seen else NONE, CELL if carved else NONE)


def test_seen_once_agreeing_is_certain():
    """One view with SAM3D agreeing makes the cell certain and holds its token."""
    record = Evidence(**SETTINGS)
    _frame(record, True, seen=True)
    assert record.certain(C_MAX)[0]
    assert record.tokens(C_MAX, 1)[0]


def test_flip_flop_stays_uncertain():
    """Occupied, then predicted empty and carved, then occupied again is not certain."""
    record = Evidence(**SETTINGS)
    _frame(record, True, seen=True)
    _frame(record, False, carved=True)
    _frame(record, True, seen=True)
    assert record.conflict()[0] > C_MAX
    assert not record.certain(C_MAX)[0]


def test_never_seen_never_sculpted():
    """SAM3D predicting a cell a hundred times never puts it in the sculpt."""
    record = Evidence(**SETTINGS)
    for _ in range(100):
        _frame(record, True)
    assert not record.certain(C_MAX)[0]
    assert 0 not in record.sculpt(views=1)


def test_capped_cell_carved_out():
    """A cell seen twenty times is capped and leaves the sculpt after cap carvings."""
    record = Evidence(**SETTINGS)
    for _ in range(20):
        _frame(record, True, seen=True)
    assert record.alpha[0] == SETTINGS["cap"]
    for _ in range(SETTINGS["cap"]):
        assert 0 in record.sculpt(views=1)
        _frame(record, False, carved=True)
    assert 0 not in record.sculpt(views=1)


def test_sculpt_needs_its_views():
    """A cell seen once is held but enters a two view sculpt only after a second view."""
    record = Evidence(**SETTINGS)
    _frame(record, True, seen=True)
    assert 0 not in record.sculpt(views=2)
    _frame(record, True, seen=True)
    assert 0 in record.sculpt(views=2)


def test_hold_keeps_first_certain_latent():
    """A new hold takes this frame's latent, an existing one keeps its own."""
    memory = sculpting.Memory((1, TOKENS**3, 2), RELEASE_FRAMES)
    certain = np.zeros(TOKENS**3, bool)
    certain[0] = True
    assert memory.update(certain, np.ones((1, TOKENS**3, 2))) == (1, 0)
    certain[1] = True
    memory.update(certain, np.full((1, TOKENS**3, 2), 2.0))
    assert memory.latent[0, 0, 0] == 1 and memory.latent[0, 1, 0] == 2
    assert not memory.free_cells()[0]


def test_release_frees_and_blocks():
    """A held token far off for the release frames is freed, blocked, then held again."""
    memory = sculpting.Memory((1, TOKENS**3, 2), RELEASE_FRAMES)
    certain = np.zeros(TOKENS**3, bool)
    certain[:10] = True
    memory.update(certain, np.zeros((1, TOKENS**3, 2)))
    residual = np.zeros(TOKENS**3)
    residual[:10] = np.linspace(0.9, 1.1, 10)
    residual[0] = 100.0
    released = [memory.release(residual) for _ in range(RELEASE_FRAMES)]
    assert released == [0] * (RELEASE_FRAMES - 1) + [1]
    memory.update(certain, np.zeros((1, TOKENS**3, 2)))
    assert not memory.mask[0]
    for _ in range(RELEASE_FRAMES):
        memory.release(np.zeros(TOKENS**3))
    memory.update(certain, np.zeros((1, TOKENS**3, 2)))
    assert memory.mask[0]


def test_gate_below_the_middle():
    """The gate is the median when the past agrees and drops below it when the past spreads."""
    assert sculpting.dynamic_gate([0.6, 0.6, 0.6]) == 0.6
    assert sculpting.dynamic_gate([0.5, 0.6, 0.7, 0.8]) < np.median([0.5, 0.6, 0.7, 0.8])


class _Straight:
    """One core pixel looking straight down its axis."""

    grid = (1, 1)
    core = np.ones((1, 1), bool)

    @staticmethod
    def rays(rows, cols):
        return np.tile([0.0, 0.0, 1.0], (len(rows), 1))


def test_carving_stops_short_of_the_hit():
    """The ray crosses empty cells to the hit, carving all but the margin in front of it."""
    hit, margin = 40, 1.5
    occupancy = np.zeros((GRID,) * 3, bool)
    occupancy[GRID // 2, GRID // 2, hit] = True
    pose = (np.eye(3), np.array([0.0, 0.0, 2.0]), 1.0)
    first, _ = vis.raycast(_Straight, occupancy, pose)
    same, _, carved = vis.raycast(_Straight, occupancy, pose, margin=margin)
    assert np.array_equal(first, same)
    assert first[0, 0] == np.ravel_multi_index((GRID // 2, GRID // 2, hit), (GRID,) * 3)
    depths = carved % GRID
    assert depths.max() == hit - int(np.ceil(margin)) - 1
    assert len(carved) == hit - int(np.ceil(margin))


def test_features_matched_by_cell():
    given = {
        "coords": torch.tensor([[0, 1, 2, 3], [0, 0, 0, 0]]),
        "feats": torch.tensor([[5.0], [7.0]]),
    }
    feats, found = _on_cells(given, torch.tensor([[0, 0, 0, 0], [0, 4, 4, 4], [0, 1, 2, 3]]))
    assert feats[0, :, 0].tolist() == [7.0, 0.0, 5.0]
    assert found[0, :, 0].tolist() == [True, False, True]


def test_texture_certainty_needs_alike_looks():
    record = sculpting.TextureRecord(full_looks=2)
    cells = np.array([0, 1, 2])
    record.observe(cells, np.zeros((3, 8)))
    record.observe(cells[:2], np.stack([np.zeros(8), np.full(8, 0.8)]))
    certainty = record.certainty(cells)
    assert certainty[0] == 1.0 and 0.0 < certainty[1] < 1.0 and certainty[2] == 0.0


# a stage 1 generator moving every group by one
class _Generator:
    def _generate_dynamics(self, x_t, t, d):
        return {group: torch.ones_like(value) for group, value in x_t.items()}


def test_guidance_pulls_chosen_groups():
    method = SAM3DMethod(pipeline="unused")
    generator = _Generator()
    method._guide_pose(type("Pipeline", (), {"models": {"ss_generator": generator}})())
    x_t = {"translation": torch.full((1, 1, 3), 2.0), "shape": torch.zeros(1, 4, 8)}
    off = generator._generate_dynamics(x_t, 0.5, 0)
    assert torch.equal(off["translation"], torch.ones(1, 1, 3))
    method.pose_guidance = {"strength": 0.5, "latent": {"translation": torch.zeros(1, 1, 3)}}
    on = generator._generate_dynamics(x_t, 0.5, 0)
    assert torch.allclose(on["translation"], torch.zeros(1, 1, 3))
    assert torch.equal(on["shape"], torch.ones(1, 4, 8))

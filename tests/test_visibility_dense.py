"""
Pins the dense visibility probe in src/lib/visibility_dense.py.

Frames have to batch with padding that is never scored, a padded token must not change the scores
of the real ones, a head has to learn a planted signal, and every stage 2 cell has to find its
parent stage 1 token. The training tests need a gpu, the others do not.

    pytest tests/test_visibility_dense.py
"""

import types

import numpy as np
import pytest
import torch

from lib import visibility_dense as vd

# planted test sizes
FRAMES, TOKENS, WIDTH = 40, 50, 8
# head settings of the tests
HEAD = {
    "position": False,
    "hidden": 32,
    "layers": 1,
    "depth": 1,
    "heads": 2,
    "dropout": 0.0,
    "epochs": 15,
    "frames_per_batch": 4,
    "lr": 1e-2,
    "weight_decay": 0.0,
}


# a stand in cache with one place and readout
def _cache(seed=0):
    rng = np.random.default_rng(seed)
    counts = rng.integers(TOKENS // 2, TOKENS, FRAMES)
    frame = np.repeat(np.arange(FRAMES), counts)
    x = rng.standard_normal((1, len(frame), WIDTH)).astype(np.float16)
    tokens = {
        "frame": frame,
        "token": rng.integers(0, 16**3, len(frame)),
        "position": rng.random((len(frame), 3)),
    }
    share = 1 / (1 + np.exp(-3 * x[0, :, 0].astype(np.float32)))
    return types.SimpleNamespace(tokens=tokens, arrays={"state": x}), share


def test_batch_padding():
    """A batch holds every token of its frames once, and its padding carries no target."""
    cache, share = _cache()
    frames = vd.Frames(cache, [(0, "state")], share, np.arange(FRAMES))
    batch = frames.batch([0, 1, 2], "cpu")
    sizes = [frames.slices[f].stop - frames.slices[f].start for f in (0, 1, 2)]
    assert (~batch["pad"]).sum(1).tolist() == sizes
    assert torch.isnan(batch["share"][batch["pad"]]).all()


def test_padding_does_not_leak():
    """The transformer scores a frame the same alone or padded beside a longer one."""
    cache, share = _cache()
    frames = vd.Frames(cache, [(0, "state")], share, np.arange(FRAMES))
    model = vd.build("context", WIDTH, HEAD).eval()
    alone = vd.predict(model, frames, [0], 1, "cpu")
    together = vd.predict(
        model,
        frames,
        [0, int(np.argmax([s.stop - s.start for s in frames.slices.values()]))],
        2,
        "cpu",
    )
    assert torch.allclose(alone, together[: len(alone)], atol=1e-5)


def test_context_ignores_parent():
    """The plain transformer scores a batch carrying parent features, the joint one reads them."""
    cache, share = _cache()
    parent = torch.randn(len(share), 3)
    frames = vd.Frames(cache, [(0, "state")], share, np.arange(FRAMES), parent)
    batch = frames.batch([0, 1], "cpu")
    assert vd.build("context", WIDTH, HEAD, 3)(batch).shape == batch["share"].shape
    assert vd.build("joint", WIDTH, HEAD, 3)(batch).shape == batch["share"].shape


def test_parents():
    """A stage 2 cell's parent is the stage 1 token holding it in the same frame."""
    parent = types.SimpleNamespace(
        tokens={
            "frame": np.array([0, 0, 1]),
            "token": np.ravel_multi_index(([1, 2, 1], [1, 2, 1], [1, 2, 1]), (16,) * 3),
        }
    )
    child = types.SimpleNamespace(
        tokens={
            "frame": np.array([0, 1, 0]),
            "token": np.ravel_multi_index(([2, 3, 5], [3, 2, 4], [2, 3, 5]), (32,) * 3),
        }
    )
    scores = np.array([[1.0], [2.0], [3.0]], np.float32)
    out = vd.parents(child, parent, scores)
    assert out[:, 0].tolist() == [1.0, 3.0, 2.0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a gpu")
@pytest.mark.parametrize("kind", ["linear", "mlp", "context"])
def test_learns_planted_signal(kind):
    """Every head ranks tokens by the planted feature on held out frames."""
    cache, share = _cache()
    frames = vd.Frames(cache, [(0, "state")], share, np.arange(30))
    splits = {"train": np.arange(30), "val": np.arange(30, 35), "test": np.arange(35, 40)}
    model, _ = vd.fit(vd.build(kind, WIDTH, HEAD), frames, splits, HEAD)
    logits = vd.predict(model, frames, splits["test"], 4)
    target = torch.cat([frames.share[frames.slices[f]] for f in splits["test"]])
    assert np.corrcoef(logits.numpy(), target.numpy())[0, 1] > 0.9

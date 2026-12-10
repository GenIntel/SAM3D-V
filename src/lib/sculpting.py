"""
The sculpting task's frame gate, the memory of held tokens, the fill memory of the last frame that
saw each unit, and the record of seen textures.

    from lib import sculpting
    lowest = sculpting.dynamic_gate(past_vsds)
    fill = sculpting.update_fill(fill, frame_keys, seen_keys, side=32)
    memory = sculpting.Memory(shape=(1, 4096, 8), release_frames=3)
    released = memory.release(residual)
    new, dropped = memory.update(certain_tokens, latent)
    free = memory.free_cells()
    texture = sculpting.TextureRecord(full_looks=2)
    texture.observe(seen_cells, normalised_feats)
    certainty = texture.certainty(cells)
"""

from functools import cache

import numpy as np
from scipy.stats import norm

from lib import visibility_labeling as vis
from lib.voxel import GRID, TOKENS, unpack


# past median minus spread above
def dynamic_gate(past):
    values = np.asarray(past, np.float64)
    middle = np.median(values)
    # largest noise of the values, in MAD
    k = np.sqrt(2 * np.log(len(values))) / norm.ppf(0.75)
    return float(middle - k * np.median(values[values >= middle] - middle))


# token of every cell
@cache
def cell_tokens():
    cells = unpack(np.arange(GRID**3)) // (GRID // TOKENS)
    return np.ravel_multi_index(cells.T, (TOKENS,) * 3)


# a frame's cells in the units it sees replace the fill memory's cells there
def update_fill(memory, keys, seen, side):
    def units(packed):
        return np.ravel_multi_index((unpack(packed) // (GRID // side)).T, (side,) * 3)

    seen_units = np.unique(units(seen))
    kept = memory[~np.isin(units(memory), seen_units)]
    return np.union1d(kept, keys[np.isin(units(keys), seen_units)])


class Memory:
    """Held tokens, their latents and the release of persistently disagreeing ones."""

    def __init__(self, shape, release_frames):
        self.latent = np.zeros(shape, np.float32)
        self.mask = np.zeros(shape[1], bool)
        self.release_frames = release_frames
        self.strikes = np.zeros(shape[1], np.int64)
        self.blocked = np.zeros(shape[1], np.int64)

    # cells outside held tokens
    def free_cells(self):
        return ~self.mask[cell_tokens()]

    # release persistently large residuals
    def release(self, residual):
        self.blocked = np.maximum(self.blocked - 1, 0)
        if residual is None or self.mask.sum() < 2:
            return 0
        large = np.zeros(len(self.mask), bool)
        large[self.mask] = residual[self.mask] > vis.noise_bound(residual[self.mask])
        self.strikes = np.where(large, self.strikes + 1, 0)
        out = self.strikes >= self.release_frames
        self.blocked[out], self.strikes[out] = self.release_frames, 0
        return int(out.sum())

    # hold certain tokens, new ones take this latent
    def update(self, certain, latent):
        certain = certain & (self.blocked == 0)
        new = certain & ~self.mask
        self.latent[0, new] = latent[0, new]
        dropped = int((self.mask & ~certain).sum())
        self.mask = certain
        return int(new.sum()), dropped


class TextureRecord:
    """Looks, running mean and spread of each cell's seen stage 2 features, and their certainty."""

    def __init__(self, full_looks):
        self.full_looks = full_looks
        self.looks = np.zeros(GRID**3)
        self.mean = self.spread = None

    # seen cells add their normalised features
    def observe(self, cells, feats):
        if self.mean is None:
            self.mean = np.zeros((GRID**3, feats.shape[1]))
            self.spread = np.zeros_like(self.mean)
        self.looks[cells] += 1
        delta = feats - self.mean[cells]
        self.mean[cells] += delta / self.looks[cells, None]
        self.spread[cells] += delta * (feats - self.mean[cells])

    # seen enough and alike, 0 to 1
    def certainty(self, cells):
        looks = self.looks[cells]
        if self.spread is None:
            return np.zeros(len(cells))
        spread = self.spread[cells].mean(axis=1)
        variance = np.divide(spread, looks, out=np.ones(len(cells)), where=looks > 1)
        return np.minimum(looks, self.full_looks) / self.full_looks * np.clip(1 - variance, 0, 1)

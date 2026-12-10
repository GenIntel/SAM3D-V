"""
Per cell evidence over a video: capped observation counts read as occupancy and evidence, SAM3D's
decayed free predictions read as conflict.

    from lib.evidence import Evidence
    record = Evidence(prior=1.0, cap=8, decay=0.8, e_min=1, o_min=0.5)
    record.predict(occupied, free)
    record.observe(seen, carved)
    tokens, cells = record.tokens(c_max=0.5, k=1), record.sculpt(views=2)
    fill = record.fill(frame_keys, cells)
    record.save(folder / "evidence.npz")
"""

import numpy as np
from scipy.ndimage import binary_dilation

from lib.voxel import GRID, TOKENS, unpack

# the four counts a record saves
COUNTS = ("alpha", "beta", "plus", "minus")


class Evidence:
    """Capped counts read as occupancy, evidence and conflict."""

    def __init__(self, prior, cap, decay, e_min, o_min):
        self.prior, self.cap, self.decay = prior, cap, decay
        self.e_min, self.o_min = e_min, o_min
        self.alpha, self.beta, self.plus, self.minus = (np.zeros(GRID**3) for _ in COUNTS)

    # capped seen and carved counts
    def observe(self, seen, carved):
        self.alpha[seen] = np.minimum(self.alpha[seen] + 1, self.cap)
        self.beta[carved] = np.minimum(self.beta[carved] + 1, self.cap)

    # vote free cells near shape
    def predict(self, occupied, free):
        support = np.zeros(GRID**3, bool)
        support[occupied] = True
        support |= self.occupancy() > self.o_min
        support = binary_dilation(support.reshape((GRID,) * 3), np.ones((3, 3, 3), bool)).ravel()
        update = np.nonzero(support & free)[0]
        hit = np.isin(update, occupied)
        self.plus[update] = self.decay * self.plus[update] + hit
        self.minus[update] = self.decay * self.minus[update] + ~hit

    # occupancy from observations only
    def occupancy(self):
        return (self.prior / 2 + self.alpha) / (self.prior + self.alpha + self.beta)

    # observations per cell
    def evidence(self):
        return self.alpha + self.beta

    # split of free predictions
    def conflict(self):
        total = self.plus + self.minus
        split = 2 * np.minimum(self.plus, self.minus)
        return np.divide(split, total, out=np.zeros(GRID**3), where=total > 0)

    # seen, occupied, agreed cells
    def certain(self, c_max):
        seen = (self.evidence() >= self.e_min) & (self.occupancy() > self.o_min)
        return seen & (self.conflict() <= c_max)

    # tokens with k certain cells
    def tokens(self, c_max, k):
        cells = unpack(np.nonzero(self.certain(c_max))[0]) // (GRID // TOKENS)
        flat = np.ravel_multi_index(cells.T, (TOKENS,) * 3)
        return np.bincount(flat, minlength=TOKENS**3) >= k

    # occupied cells seen enough times
    def sculpt(self, views):
        return np.nonzero((self.evidence() >= views) & (self.occupancy() > self.o_min))[0]

    # a frame's cells beyond the sculpt, without those carved or voted free
    def fill(self, keys, sculpt):
        carved = (self.evidence() >= self.e_min) & (self.occupancy() <= self.o_min)
        empty = carved | (self.minus > self.plus)
        extra = np.setdiff1d(keys, sculpt)
        return extra[~empty[extra]]

    def save(self, path):
        np.savez_compressed(path, **{name: getattr(self, name) for name in COUNTS})

    # read saved counts
    def load(self, path):
        saved = np.load(path)
        for name in COUNTS:
            setattr(self, name, saved[name].copy())
        return self

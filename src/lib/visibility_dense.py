"""
Maths of the dense visibility probe: every token of a frame in, one seen share per token out.

Reads the chosen groups of a visibility features cache for every token, standardised on the
training frames, and trains one of four heads on a stage: a linear or MLP head per token, a
transformer over all tokens of a frame, or for stage 2 the same
transformer with every cell also given its parent stage 1 token. Frames are batched with padding.

    from lib import visibility_dense as vd
    frames = vd.Frames(cache, groups, share, train_frames)  # stats= to reuse another run's
    model = vd.build(kind, width, options)
    model, history = vd.fit(model, frames, splits, options)
    logits = vd.predict(model, frames, frame_ids)
"""

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from lib import visibility_selection as vs

# position encoding frequencies per axis
FREQUENCIES = 6
# padded share, never scored
PAD = float("nan")
# token rows read and standardised at once
CHUNK = 1 << 20


class Frames:
    """Standardised chosen groups of every token, with its frame, grid position and targets."""

    def __init__(self, cache, groups, share, train, parent=None, stats=None):
        frame = cache.tokens["frame"]
        self.frame_ids = np.unique(frame)
        self.slices = {
            int(f): slice(int(a), int(b))
            for f, a, b in zip(
                self.frame_ids,
                np.searchsorted(frame, self.frame_ids),
                np.searchsorted(frame, self.frame_ids, side="right"),
            )
        }
        # chosen groups side by side, filled in row chunks
        parts = [cache.arrays[readout][place] for place, readout in groups]
        x = torch.empty(len(frame), sum(p.shape[1] for p in parts))
        column = 0
        for part in parts:
            width = part.shape[1]
            for a in range(0, len(x), CHUNK):
                chunk = np.asarray(part[a : a + CHUNK], np.float32)
                x[a : a + CHUNK, column : column + width] = torch.from_numpy(chunk)
            column += width
        if stats is None:
            rows = np.concatenate(
                [np.arange(self.slices[int(f)].start, self.slices[int(f)].stop) for f in train]
            )
            mean, std = _moments(x, torch.from_numpy(rows))
        else:
            # a head trained elsewhere brings its own standardisation
            mean, std = (torch.as_tensor(v, dtype=torch.float32) for v in stats)
        self.mean, self.std = mean, std
        for a in range(0, len(x), CHUNK):
            x[a : a + CHUNK] = standardise(x[a : a + CHUNK], mean, std)
        self.x = x
        self.position = torch.as_tensor(cache.tokens["position"], dtype=torch.float32)
        self.share = torch.as_tensor(share, dtype=torch.float32)
        self.parent = parent

    # one padded batch of frames
    def batch(self, ids, device):
        rows = [self.slices[int(f)] for f in ids]
        longest = max(r.stop - r.start for r in rows)
        width = self.x.shape[1]
        x = torch.zeros(len(rows), longest, width)
        position = torch.zeros(len(rows), longest, 3)
        share = torch.full((len(rows), longest), PAD)
        pad = torch.ones(len(rows), longest, dtype=torch.bool)
        extra = None
        if self.parent is not None:
            extra = torch.zeros(len(rows), longest, self.parent.shape[1])
        for i, r in enumerate(rows):
            n = r.stop - r.start
            x[i, :n], position[i, :n], share[i, :n] = self.x[r], self.position[r], self.share[r]
            pad[i, :n] = False
            if extra is not None:
                extra[i, :n] = self.parent[r]
        out = {"x": x, "position": position, "share": share, "pad": pad}
        if extra is not None:
            out["parent"] = extra
        return {k: v.to(device) for k, v in out.items()}


# mean and spread of the rows, ignoring missing values, chunked
def _moments(x, rows):
    total = torch.zeros(x.shape[1], dtype=torch.float64)
    count = torch.zeros(x.shape[1], dtype=torch.float64)
    for a in range(0, len(rows), CHUNK):
        part = x[rows[a : a + CHUNK]].double()
        total += torch.nansum(part, 0)
        count += (~torch.isnan(part)).sum(0)
    mean = total / count
    square = torch.zeros(x.shape[1], dtype=torch.float64)
    for a in range(0, len(rows), CHUNK):
        square += torch.nansum((x[rows[a : a + CHUNK]].double() - mean) ** 2, 0)
    std = (square / count).sqrt().clamp_min(vs.vp.EPS)
    return mean.float(), std.float()


# standardised and clipped features
def standardise(x, mean, std):
    return torch.nan_to_num((x - mean) / std).clamp(-vs.CLIP, vs.CLIP)


# Fourier features of a grid position
def encode(position):
    scales = 2.0 ** torch.arange(FREQUENCIES, device=position.device) * math.pi
    angles = position[..., None] * scales
    return torch.cat([angles.sin(), angles.cos()], -1).flatten(-2)


class TokenHead(nn.Module):
    """Linear or MLP score per token, from its features and optionally its position."""

    def __init__(self, width, hidden, layers, position):
        super().__init__()
        size = width + (6 * FREQUENCIES if position else 0)
        self.position = position
        if layers == 0:
            self.net = nn.Linear(size, 1)
        else:
            parts, last = [], size
            for _ in range(layers):
                parts += [nn.Linear(last, hidden), nn.GELU()]
                last = hidden
            self.net = nn.Sequential(*parts, nn.Linear(last, 1))

    def forward(self, batch):
        x = batch["x"]
        if self.position:
            x = torch.cat([x, encode(batch["position"])], -1)
        return self.net(x).squeeze(-1)


class ContextHead(nn.Module):
    """Transformer over all tokens of a frame, optionally with their grid position, then a score
    per token."""

    def __init__(self, width, hidden, depth, heads, dropout, parent_width=0, position=True):
        super().__init__()
        self.position, self.parented = position, parent_width > 0
        self.embed = nn.Linear(width + (6 * FREQUENCIES if position else 0) + parent_width, hidden)
        layer = nn.TransformerEncoderLayer(
            hidden, heads, 4 * hidden, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 1))

    def forward(self, batch):
        parts = [batch["x"]]
        if self.position:
            parts.append(encode(batch["position"]))
        if self.parented:
            parts.append(batch["parent"])
        h = self.encoder(self.embed(torch.cat(parts, -1)), src_key_padding_mask=batch["pad"])
        return self.out(h).squeeze(-1)


def build(kind, width, options, parent_width=0):
    """A head by kind: linear, mlp, context, or joint (context with the parent's features)."""
    if kind == "linear":
        return TokenHead(width, 0, 0, options["position"])
    if kind == "mlp":
        return TokenHead(width, options["hidden"], options["layers"], options["position"])
    return ContextHead(
        width,
        options["hidden"],
        options["depth"],
        options["heads"],
        options["dropout"],
        parent_width if kind == "joint" else 0,
        options["position"],
    )


# soft target loss over the labelled tokens of a batch
def _loss(logits, share):
    keep = ~torch.isnan(share)
    return F.binary_cross_entropy_with_logits(logits[keep], share[keep])


def predict(model, frames, ids, size, device="cuda"):
    """Logits of every token of the frames, concatenated in frame order."""
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(ids), size):
            part = ids[start : start + size]
            batch = frames.batch(part, device)
            logits = model(batch)
            out += [logits[i][~batch["pad"][i]].float().cpu() for i in range(len(part))]
    return torch.cat(out)


def fit(model, frames, splits, options, seed=0, device="cuda"):
    """AdamW on the training frames, the epoch with the lowest validation loss kept."""
    torch.manual_seed(seed)
    model = model.to(device)
    solver = torch.optim.AdamW(
        model.parameters(), lr=options["lr"], weight_decay=options["weight_decay"]
    )
    train, val = np.asarray(splits["train"]), np.asarray(splits["val"])
    size = int(options["frames_per_batch"])
    rng = np.random.default_rng(seed)
    best, state, history = math.inf, None, []
    for epoch in range(int(options["epochs"])):
        model.train()
        for start in range(0, len(train), size):
            batch = frames.batch(rng.permutation(train)[start : start + size], device)
            loss = _loss(model(batch), batch["share"])
            solver.zero_grad()
            loss.backward()
            solver.step()
        if len(val):
            logits = predict(model, frames, val, size, device)
            share = torch.cat([frames.share[frames.slices[int(f)]] for f in val])
            score = _loss(logits, share).item()
        else:
            score = loss.item()
        history.append({"epoch": epoch, "val_bce": score})
        print(f"  epoch {epoch}: val bce {score:.4f}")
        if score < best:
            best, state = score, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return model, history


def parents(child_cache, parent_cache, parent_scores):
    """Every stage 2 cell's parent stage 1 token score, matched by frame and grid position."""
    side_child, side_parent = 32, 16
    out = np.zeros((len(child_cache.tokens["frame"]), parent_scores.shape[1]), np.float32)
    lookup = {
        (int(f), int(t)): i
        for i, (f, t) in enumerate(zip(parent_cache.tokens["frame"], parent_cache.tokens["token"]))
    }
    cells = np.stack(np.unravel_index(child_cache.tokens["token"], (side_child,) * 3), 1)
    raster = np.ravel_multi_index((cells // (side_child // side_parent)).T, (side_parent,) * 3)
    for i, (f, t) in enumerate(zip(child_cache.tokens["frame"], raster)):
        j = lookup.get((int(f), int(t)))
        if j is not None:
            out[i] = parent_scores[j]
    return torch.from_numpy(out)

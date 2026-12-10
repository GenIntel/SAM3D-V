"""
Maths of the visibility selection: one probe over every place of a stage whose gates switch whole
places off while it trains, so the places that stay open are where visibility is read.

A group is one place and readout. Each group has a small encoder and a hard concrete gate
(Louizos et al. 2018, arXiv:1712.01312). Training runs dense first, then prunes the gates with a
penalty on how far their expected count exceeds a target that falls geometrically from every group
to the budget, then keeps the budget's most open groups and refits on them alone.

    from lib import visibility_selection as vs
    cache = vs.Cache(folder, stage)
    sides = vs.split(cache.frames, folds, fold, validation=True)
    data = vs.load(cache.arrays, rows, dims, "cuda")
    model, history = vs.train(data, vs.statistics(data, train), index, share, options, budget)
    scores = vs.metrics(logits, share, pure, sequences)
"""

import json
import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch import nn

from lib import visibility_probe as vp

# hard concrete temperature, stretch low and high
BETA, GAMMA, ZETA = 2 / 3, -0.1, 1.1
# gate log alpha of an open gate at the start
OPEN = 3.0
# smallest uniform draw
EPS = 1e-6
# calibration bins
BINS = 15
# standardised values clipped to this many spreads
CLIP = 10.0


class Cache:
    """One stage of a feature cache: the readout arrays, token table and frame table."""

    def __init__(self, folder, stage, readouts):
        self.folder = folder / f"stage{stage}"
        self.tokens = dict(np.load(self.folder / "tokens.npz"))
        self.frames = json.loads((folder / "frames.json").read_text())
        self.arrays = {r: np.load(self.folder / f"{r}.npy", mmap_mode="r") for r in readouts}
        self.places = next(iter(self.arrays.values())).shape[0]

    # sequence of every token
    def sequences(self):
        names = np.array([f["sequence"] for f in self.frames])
        return names[self.tokens["frame"]]


def split(frames, folds, fold, validation):
    """Train, val or test per sequence: the fold's sequences test, half the classes validate."""
    test = set(folds[fold])
    following = set(folds[(fold + 1) % len(folds)]) if validation else set()
    categories = sorted({f["category"] for f in frames})
    out = {}
    for f in frames:
        name = f["sequence"]
        odd = categories.index(f["category"]) % 2 == fold % 2
        out[name] = "test" if name in test else "val" if name in following and odd else "train"
    return out


def load(arrays, rows, dims, device):
    """Readouts of the rows on the device, half precision, places by rows by numbers."""
    data = {}
    for name, array in arrays.items():
        width = array.shape[2] if name == "look" else min(dims, array.shape[2])
        data[name] = torch.from_numpy(np.ascontiguousarray(array[:, rows, :width])).to(device)
    return data


# per place mean and spread over the training rows, on the GPU
def statistics(data, index):
    stats = {}
    for name, x in data.items():
        means, stds = [], []
        for p in range(x.shape[0]):
            part = x[p, index.to(x.device)].to("cuda").float()
            mean = torch.nanmean(part, 0)
            means.append(mean)
            stds.append(torch.nanmean((part - mean) ** 2, 0).sqrt().clamp_min(vp.EPS))
        stats[name] = (torch.stack(means)[:, None], torch.stack(stds)[:, None])
    return stats


# standardised and clipped readouts
def _standard(part, mean, std):
    return torch.nan_to_num((part - mean) / std).clamp(-CLIP, CLIP)


# batch of standardised readouts, on the GPU
def batch(data, stats, index):
    out = {}
    for name, x in data.items():
        part = x[:, index.to(x.device)].to("cuda", non_blocking=True).float()
        out[name] = _standard(part, *stats[name])
    return out


def prefit(data, stats, index, share, strength):
    """Each group's own linear probe on the training rows, as weights on standardised readouts."""
    keep = index[~torch.isnan(share[index])]
    weights, biases = {}, []
    for name, x in data.items():
        per_place, bias = [], []
        for p in range(x.shape[0]):
            part = x[p, keep.to(x.device)].to("cuda").float()
            part = _standard(part, stats[name][0][p, 0], stats[name][1][p, 0])
            model = vp.fit(part, share[keep], strength)
            per_place.append(model["weight"] / model["std"])
            bias.append(model["bias"] - (model["mean"] / model["std"]) @ model["weight"])
        weights[name] = torch.stack(per_place)[:, :, None]
        biases.append(torch.cat(bias))
    return weights, torch.stack(biases, 1)


def group_scores(data, stats, fitted, rows, size):
    """Every group's pre fitted probe logit for the rows, rows by places by readouts."""
    weights, biases = fitted
    out = []
    with torch.no_grad():
        for start in range(0, len(rows), size):
            x = batch(data, stats, rows[start : start + size])
            per = [torch.einsum("pbd,pd->bp", x[n], weights[n][..., 0]) for n in weights]
            out.append(torch.stack(per, 2) + biases)
    return torch.cat(out)


# open probability of a hard concrete gate
def open_probability(log_alpha):
    return torch.sigmoid(log_alpha - BETA * math.log(-GAMMA / ZETA))


# test time gate, exactly zero or one at the ends
def gate_value(log_alpha):
    return (torch.sigmoid(log_alpha) * (ZETA - GAMMA) + GAMMA).clamp(0, 1)


# training gate sample
def gate_sample(log_alpha):
    u = torch.rand_like(log_alpha).clamp(EPS, 1 - EPS)
    s = torch.sigmoid((u.log() - (1 - u).log() + log_alpha) / BETA)
    return (s * (ZETA - GAMMA) + GAMMA).clamp(0, 1)


class GatedProbe(nn.Module):
    """Group encoders summed under hard concrete gates, then a linear or MLP head."""

    def __init__(self, widths, places, times, hidden, head, time_gates, init=None, fitted=None):
        super().__init__()
        self.names = list(widths)
        groups = places * len(widths)
        if fitted is None:
            start = {
                n: torch.randn(places, d, hidden) / (d * groups) ** 0.5 for n, d in widths.items()
            }
            self.bias, self.scale = None, None
        else:
            start = {n: w.detach().clone() for n, w in fitted[0].items()}
            self.bias = nn.Parameter(fitted[1].detach().clone())
            self.scale = nn.Parameter(torch.full_like(fitted[1], 1 / groups))
        self.encoders = nn.ParameterDict({n: nn.Parameter(w) for n, w in start.items()})
        start = torch.full((places, len(widths)), OPEN) if init is None else init.float()
        self.log_alpha = nn.Parameter(start.clone())
        self.register_buffer("time_of", torch.as_tensor(times))
        count = int(self.time_of.max()) + 1
        self.time_alpha = nn.Parameter(torch.full((count,), OPEN)) if time_gates else None
        if head == "linear":
            self.head = nn.Linear(hidden, 1)
        else:
            self.head = nn.Sequential(
                nn.Linear(hidden, head),
                nn.GELU(),
                nn.Linear(head, head),
                nn.GELU(),
                nn.Linear(head, 1),
            )
        self.mask = None

    # gates per group, sampled, test time, dense or fixed
    def gates(self, mode):
        if self.mask is not None:
            return self.mask
        if mode == "dense":
            return torch.ones_like(self.log_alpha)
        pick = gate_sample if mode == "sample" else gate_value
        z = pick(self.log_alpha)
        if self.time_alpha is not None:
            z = z * pick(self.time_alpha)[self.time_of][:, None]
        return z

    # expected open groups and times
    def expected(self):
        p = open_probability(self.log_alpha)
        if self.time_alpha is None:
            return p.sum(), torch.zeros(())
        t = open_probability(self.time_alpha)
        return (p * t[self.time_of][:, None]).sum(), t.sum()

    def forward(self, x, mode):
        z = self.gates(mode)
        h = 0
        for r, name in enumerate(self.names):
            keep = torch.nonzero(z[:, r]).squeeze(1)
            if len(keep):
                e = torch.einsum("pbd,pdh->pbh", x[name][keep], self.encoders[name][keep])
                if self.bias is not None:
                    e = (e + self.bias[keep, r][:, None, None]) * self.scale[keep, r][:, None, None]
                h = h + (e * z[keep, r][:, None, None]).sum(0)
        if not torch.is_tensor(h):
            width = next(iter(self.encoders.values())).shape[2]
            h = torch.zeros(x[self.names[0]].shape[1], width, device=z.device)
        return self.head(h).squeeze(-1)

    # freeze or free the pre fitted probes
    def hold_probes(self, held):
        if self.bias is not None:
            self.encoders.requires_grad_(not held)
            self.bias.requires_grad_(not held)

    # open probability per group, times its flow time's
    def openness(self):
        p = open_probability(self.log_alpha)
        if self.time_alpha is not None:
            p = p * open_probability(self.time_alpha)[self.time_of][:, None]
        return p

    # fix the most open groups as a binary mask
    def freeze(self, count):
        with torch.no_grad():
            score = self.openness().flatten()
            mask = torch.zeros_like(score)
            mask[score.topk(count).indices] = 1
            self.mask = mask.view_as(self.log_alpha)


# soft target loss over labelled tokens
def soft_bce(logits, share):
    keep = ~torch.isnan(share)
    return F.binary_cross_entropy_with_logits(logits[keep], share[keep])


# logits over every row, in batches
def predict(model, data, stats, rows, size, mode):
    out = []
    with torch.no_grad():
        for start in range(0, len(rows), size):
            out.append(model(batch(data, stats, rows[start : start + size]), mode))
    return torch.cat(out)


def train(data, stats, rows, share, options, budget, init=None, seed=0, fitted=None):
    """Dense epochs, pruning to the budget of open groups, then a refit on the open groups.

    With pre fitted probes, the probes stay fixed while the dense and pruning epochs fit only their
    scales, the head and the gates, and are freed for the refit.
    """
    torch.manual_seed(seed)
    device = share.device
    widths = {n: x.shape[2] for n, x in data.items()}
    places = next(iter(data.values())).shape[0]
    model = GatedProbe(
        widths,
        places,
        options["time_of"],
        options["hidden"],
        options["head"],
        options["time_gates"] and budget is not None,
        init,
        fitted,
    ).to(device)
    gate_params = [model.log_alpha] + ([model.time_alpha] if model.time_alpha is not None else [])
    weights = [p for n, p in model.named_parameters() if "alpha" not in n]
    model.hold_probes(True)
    solver = torch.optim.AdamW(
        [
            {"params": weights, "lr": options["lr"], "weight_decay": options["weight_decay"]},
            {"params": gate_params, "lr": options["gate_lr"], "weight_decay": 0.0},
        ]
    )
    if budget is None:
        model.mask = torch.ones_like(model.log_alpha)
    train_rows, val_rows = rows["train"], rows["val"]
    size = options["batch"]
    history, target = [], None
    groups, times = model.expected()
    start_cost = groups.item() + options["time_cost"] * times.item()
    steps = options["prune_epochs"] * math.ceil(len(train_rows) / size)
    reach = max(1, int(options["anneal"] * steps))
    done = 0

    # one pass over the training rows
    def epoch(mode, prune):
        nonlocal target, done
        order = train_rows[torch.randperm(len(train_rows), device=device)]
        for start in range(0, len(order), size):
            index = order[start : start + size]
            loss = soft_bce(model(batch(data, stats, index), mode), share[index])
            if prune:
                target = budget * (start_cost / budget) ** max(0.0, 1 - done / reach)
                groups, times = model.expected()
                cost = groups + options["time_cost"] * times
                loss = loss + options["pressure"] * F.relu((cost - target) / target)
                done += 1
            solver.zero_grad()
            loss.backward()
            solver.step()

    # validation loss and open groups
    def log(phase, mode):
        logits = predict(model, data, stats, val_rows, size, mode) if len(val_rows) else None
        loss = soft_bce(logits, share[val_rows]).item() if logits is not None else None
        groups, times = model.expected()
        row = {
            "phase": phase,
            "val_bce": loss,
            "target": target,
            "expected_groups": groups.item(),
            "expected_times": times.item(),
            "open": int((model.gates(mode) > 0).sum()),
        }
        history.append(row)
        print(
            f"  budget {budget} {phase}: "
            + ", ".join(
                f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}"
                for k, v in row.items()
                if k != "phase"
            )
        )

    for _ in range(options["dense_epochs"]):
        epoch("dense", False)
    log("dense", "dense")
    if budget is not None:
        for _ in range(options["prune_epochs"]):
            epoch("sample", True)
            log("prune", "test")
        model.freeze(int(budget))
    model.hold_probes(False)
    for _ in range(options["refit_epochs"]):
        epoch("dense" if model.mask is None else "test", False)
    log("refit", "test" if model.mask is not None else "dense")
    return model, history


def lasso_path(scores, share, val_scores, val_share, count, ratio, steps):
    """L1 path of a logistic stacker over the group scores: the order in which groups enter."""
    keep = ~torch.isnan(share)
    x, y = scores[keep].float(), share[keep].float()
    val_scores, val_share = val_scores.float(), val_share.float()
    mean, std = x.mean(0), x.std(0).clamp_min(vp.EPS)
    x = (x - mean) / std
    xv = (val_scores - mean) / std
    beta = torch.zeros(x.shape[1], device=x.device)
    bias = torch.logit(y.mean().clamp(vp.EPS, 1 - vp.EPS)).reshape(1)
    gradient = x.T @ (torch.sigmoid(bias) - y) / len(y)
    top = gradient.abs().max().item()
    step = 4 * len(y) / torch.linalg.matrix_norm(x, ord=2).item() ** 2
    entered, path = {}, []
    for lam in np.geomspace(top, top * ratio, count):
        momentum, previous, t = beta.clone(), beta.clone(), 1.0
        for _ in range(steps):
            residual = torch.sigmoid(x @ momentum + bias) - y
            bias = bias - step * residual.mean()
            moved = momentum - step * (x.T @ residual / len(y))
            beta = torch.sign(moved) * F.relu(moved.abs() - step * lam)
            t_next = (1 + math.sqrt(1 + 4 * t * t)) / 2
            momentum = beta + (t - 1) / t_next * (beta - previous)
            previous, t = beta.clone(), t_next
        active = torch.nonzero(beta).squeeze(1).tolist()
        for g in active:
            entered.setdefault(g, float(lam))
        val = soft_bce(xv @ beta + bias, val_share).item() if len(val_share) else None
        path.append({"lambda": float(lam), "active": len(active), "val_bce": val})
    order = sorted(entered, key=lambda g: -entered[g])
    return order, path


def temperature(logits, share):
    """Scale of the logits that best fits the soft target."""
    t = torch.ones(1, device=logits.device, requires_grad=True)
    solver = torch.optim.LBFGS([t], max_iter=vp.STEPS, line_search_fn="strong_wolfe")

    # calibrated loss
    def loss():
        solver.zero_grad()
        value = soft_bce(logits / t.clamp_min(vp.EPS), share)
        value.backward()
        return value

    solver.step(loss)
    return float(t.detach().clamp_min(vp.EPS))


# expected calibration error on the soft target
def calibration(probability, share):
    keep = ~np.isnan(share)
    p, s = probability[keep], share[keep]
    edges = np.minimum((p * BINS).astype(int), BINS - 1)
    total = 0.0
    for b in range(BINS):
        inside = edges == b
        if inside.any():
            total += inside.mean() * abs(p[inside].mean() - s[inside].mean())
    return float(total)


def metrics(logits, share, pure, sequences, scale=1.0, draws=1000, seed=0):
    """Pure AUC with a bootstrap over sequences, mixed Spearman, soft loss, calibration."""
    logits, share = np.asarray(logits, np.float64), np.asarray(share, np.float64)
    labelled = ~np.isnan(share)
    mixed = labelled & (pure < 0)
    bce = F.binary_cross_entropy_with_logits(
        torch.from_numpy(logits[labelled] / scale), torch.from_numpy(share[labelled])
    ).item()
    names = np.unique(sequences)
    per_sequence = {}
    for name in names:
        inside = sequences == name
        if len(np.unique(pure[inside][pure[inside] >= 0])) == 2:
            per_sequence[str(name)] = vp.auc(logits[inside], pure[inside])
    rng = np.random.default_rng(seed)
    draws_auc = []
    for _ in range(draws):
        picked = rng.choice(names, len(names))
        index = np.concatenate([np.nonzero(sequences == n)[0] for n in picked])
        draws_auc.append(vp.auc(logits[index], pure[index]))
    probability = 1 / (1 + np.exp(-logits / scale))
    spread = np.quantile(draws_auc, [0.025, 0.975]).tolist() if draws else None
    return {
        "auc": vp.auc(logits, pure),
        "auc_se": float(np.std(draws_auc)) if draws else None,
        "auc_ci": spread,
        "spearman_mixed": float(spearmanr(logits[mixed], share[mixed])[0]),
        "bce": bce,
        "ece": calibration(probability, share),
        "per_sequence": per_sequence,
    }


def pose_features(position, side, frames, frame_of):
    """Token centre, its place and view direction in SAM3D's own camera, and the camera centre."""
    unit = position + 0.5 / side - 0.5
    rotation = np.array([f["sam3d_pose"]["rotation"] for f in frames])[frame_of]
    translation = np.array([f["sam3d_pose"]["translation"] for f in frames])[frame_of]
    scale = np.array([f["sam3d_pose"]["scale"] for f in frames], np.float64).reshape(-1)[frame_of]
    placed = np.einsum("ni,nij->nj", unit * scale[:, None], rotation) + translation
    camera = -np.einsum("nj,nij->ni", translation, rotation) / scale[:, None]
    view = unit - camera
    view /= np.linalg.norm(view, axis=1, keepdims=True)
    return np.concatenate([unit, placed, view, camera], 1)


def fit_mlp(x, target, x_val, target_val, hidden, steps, lr):
    """Small MLP on the soft target, the step with the lowest validation loss kept."""
    x, x_val = (torch.as_tensor(v, dtype=torch.float32, device="cuda") for v in (x, x_val))
    y, y_val = (
        torch.as_tensor(v, dtype=torch.float32, device="cuda") for v in (target, target_val)
    )
    mean, std = x.mean(0), x.std(0).clamp_min(vp.EPS)
    model = nn.Sequential(
        nn.Linear(x.shape[1], hidden),
        nn.GELU(),
        nn.Linear(hidden, hidden),
        nn.GELU(),
        nn.Linear(hidden, 1),
    ).cuda()
    solver = torch.optim.Adam(model.parameters(), lr=lr)
    best, state = math.inf, None
    for _ in range(steps):
        loss = soft_bce(model((x - mean) / std).squeeze(-1), y)
        solver.zero_grad()
        loss.backward()
        solver.step()
        with torch.no_grad():
            val = soft_bce(model((x_val - mean) / std).squeeze(-1), y_val).item()
        if val < best:
            best, state = val, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return lambda v: model((torch.as_tensor(v, dtype=torch.float32, device="cuda") - mean) / std)

"""
Maths of the visibility probe: what a captured token reads from the image and where it looks,
and the linear probes scored against the visibility labels.

    from lib import visibility_probe as vp
    streams = vp.geometry(layout, condition)
    read, look = vp.read_look(module, query, context, streams)
    model = vp.fit(x, target, strength)
    auc = vp.auc(vp.predict(model, x), pure)
"""

import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

# look numbers per head
LOOK = ("mask", "edge", "entropy", "peak", "top8", "spread", "depth")
# top mass patch count
TOP = 8
# smallest divisor
EPS = 1e-12
# solver steps per fit
STEPS = 200


def geometry(layout, condition):
    """Per patch mask coverage, edge, depth and position of every stream of the image tokens."""
    streams = []
    for stream in layout:
        full = stream["name"].startswith("rgb_")
        mask = condition["rgb_image_mask" if full else "mask"].float()
        points = condition["rgb_pointmap" if full else "pointmap"].float()
        grid = stream["grid"]
        cover = F.adaptive_avg_pool2d(mask, grid).reshape(-1)
        depth = points[:, 2:3]
        valid = torch.isfinite(depth).float()
        total = F.adaptive_avg_pool2d(torch.nan_to_num(depth) * valid, grid).reshape(-1)
        share = F.adaptive_avg_pool2d(valid, grid).reshape(-1)
        side = (torch.arange(grid, device=mask.device, dtype=torch.float32) + 0.5) / grid
        rows, cols = torch.meshgrid(side, side, indexing="ij")
        streams.append(
            {
                "start": stream["start"],
                "tokens": stream["tokens"],
                "prefix": stream["prefix"],
                "cover": cover,
                "edge": ((cover > 0) & (cover < 1)).float(),
                "depth": total / share.clamp_min(EPS),
                "has_depth": (share > 0).float(),
                "position": torch.stack([rows.reshape(-1), cols.reshape(-1)], dim=-1),
            }
        )
    return streams


# look numbers per query
def _look(attention, streams):
    numbers = []
    for s in streams:
        share = attention[..., s["start"] : s["start"] + s["tokens"]]
        share = share / share.sum(-1, keepdim=True).clamp_min(EPS)
        patch = share[..., s["prefix"] :]
        weight = patch / patch.sum(-1, keepdim=True).clamp_min(EPS)
        centre = weight @ s["position"]
        offset = s["position"][None, None] - centre[..., None, :]
        deep = weight * s["has_depth"]
        numbers.append(
            torch.stack(
                [
                    (patch * s["cover"]).sum(-1),
                    (patch * s["edge"]).sum(-1),
                    -(share * share.clamp_min(EPS).log()).sum(-1),
                    share.max(-1).values,
                    share.topk(TOP, dim=-1).values.sum(-1),
                    (weight * (offset**2).sum(-1)).sum(-1).sqrt(),
                    (deep * s["depth"]).sum(-1) / deep.sum(-1).clamp_min(EPS),
                ],
                dim=-1,
            )
        )
    return torch.stack(numbers, dim=2).permute(1, 0, 2, 3)


def read_look(module, query, context, streams):
    """What the queries read from the image tokens and their look numbers, at one block."""
    if module.qk_rms_norm:
        raise ValueError("cross attention carries a qk norm, the read would be wrong")
    heads = module.num_heads
    q = F.linear(query, module.to_q.weight.float(), module.to_q.bias.float())
    kv = F.linear(context, module.to_kv.weight.float(), module.to_kv.bias.float())
    q = q.reshape(len(q), heads, -1).transpose(0, 1)
    k, v = kv.reshape(len(kv), 2, heads, -1).unbind(1)
    attention = torch.softmax(q @ k.permute(1, 2, 0) / q.shape[-1] ** 0.5, dim=-1)
    read = (attention @ v.transpose(0, 1)).transpose(0, 1).reshape(len(query), -1)
    return read, _look(attention, streams).reshape(len(query), -1)


def fit(x, target, strength):
    """Logistic probe on a soft target with an L2 penalty, on standardised features."""
    x = torch.as_tensor(x, dtype=torch.float32, device="cuda")
    y = torch.as_tensor(target, dtype=torch.float32, device="cuda")
    mean, std = x.mean(0), x.std(0).clamp_min(EPS)
    x = (x - mean) / std
    weight = torch.zeros(x.shape[1], device=x.device, requires_grad=True)
    bias = torch.zeros(1, device=x.device, requires_grad=True)
    solver = torch.optim.LBFGS([weight, bias], max_iter=STEPS, line_search_fn="strong_wolfe")

    # soft target loss and penalty
    def loss():
        solver.zero_grad()
        value = F.binary_cross_entropy_with_logits(x @ weight + bias, y)
        value = value + strength * (weight**2).sum()
        value.backward()
        return value

    solver.step(loss)
    return {"weight": weight.detach(), "bias": bias.detach(), "mean": mean, "std": std}


def predict(model, x):
    """Logits of a fitted probe."""
    x = torch.as_tensor(x, dtype=torch.float32, device="cuda")
    x = (x - model["mean"]) / model["std"]
    return (x @ model["weight"] + model["bias"]).cpu().numpy()


def auc(scores, pure):
    """AUC of the scores on pure seen against pure hidden tokens."""
    keep = pure >= 0
    return float(roc_auc_score(pure[keep], scores[keep]))

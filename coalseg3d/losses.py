import torch
from torch.nn import functional as F


def affinity_pairs(prob, target, offsets):
    positive = []
    negative = []
    for axis, step in offsets:
        width = target.shape[axis] - step
        a = prob.narrow(axis, 0, width)
        b = prob.narrow(axis, step, width)
        x = target.narrow(axis, 0, width)
        y = target.narrow(axis, step, width)
        both = x * y
        other = (x - y).abs()
        q = a * b
        positive.append(((1 - q) * both).sum() / both.sum().clamp_min(1))
        negative.append((q * other).sum() / other.sum().clamp_min(1))
    return (torch.stack(positive).mean() + torch.stack(negative).mean()) / 2


def balanced_links(logits, target):
    return affinity_pairs(
        logits.float().sigmoid(), target, [(a, d) for a in (2, 3, 4) for d in (1, 2, 4)]
    )


def objective(z, y, stage, weight):
    if stage == "slab":
        mid = y.shape[2] // 2
        z, y = z[:, :, mid], y[:, :, mid]
    p = z.float().sigmoid()
    tp = (p * y).sum()
    b = F.binary_cross_entropy_with_logits(z.float(), y, reduction="none").mean()
    if stage in ("2d", "25d"):
        return b + 1 - (2 * tp + 1) / (p.sum() + y.sum() + 1), {}
    fp = (p * (1 - y)).sum()
    fn = ((1 - p) * y).sum()
    dice = 1 - (2 * tp + 1) / (2 * tp + fp + fn + 1)
    if stage == "slab":
        return b + dice, {}
    link = balanced_links(z, y)
    return b + dice + weight * link, {"balanced_links": link}

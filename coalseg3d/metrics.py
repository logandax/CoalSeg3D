"""Voxel, surface and connected-component metrics on binary ZYX arrays."""

from collections import defaultdict
from typing import Any

import numpy as np
from scipy import ndimage as ndi

from .preprocessing import spacing_xyz

Record = dict[str, Any]


def ratio(a: int, b: int) -> float | None:
    return a / b if b else None


def pairs(counts: np.ndarray) -> float:
    """Count unordered distinct voxel pairs in the same component."""
    n = np.asarray(counts, dtype=np.float64)
    return float((n * (n - 1) / 2).sum())


def connectivity(pred: np.ndarray, gt: np.ndarray, hit: np.ndarray) -> float | None:
    """Pair F1 with face-connected components in each mask."""
    left, _ = ndi.label(pred)
    right, n = ndi.label(gt)
    links = left[hit].astype(np.int64) * (n + 1) + right[hit]
    common = pairs(np.unique(links, return_counts=True)[1])
    denom = pairs(np.bincount(left[pred])) + pairs(np.bincount(right[gt]))
    if denom:
        return 2 * common / denom
    return 0.0 if pred.any() != gt.any() else None


def measure(
    prediction: np.ndarray,
    reference: np.ndarray,
    spacing: tuple | list | None = None,
    group: str = "single",
) -> Record:
    """Evaluate a single crop. Physical metrics need explicit XYZ spacing in mm."""
    if (
        prediction.shape != reference.shape
        or prediction.ndim != 3
        or not prediction.size
    ):
        raise ValueError("Masks must have the same nonempty ZYX shape")
    if not all(np.isin(a, [0, 1]).all() for a in (prediction, reference)):
        raise ValueError("Masks must contain only zero and one")
    pred, gt = prediction.astype(bool), reference.astype(bool)
    hit = pred & gt
    tp, p, t = map(int, (hit.sum(), pred.sum(), gt.sum()))
    support = ndi.generate_binary_structure(3, 1)
    thin_hits = thin_count = surface = assd = hd95 = None
    if spacing is not None:
        sampling = spacing_xyz(spacing)[::-1]
        thin = (
            gt & (ndi.distance_transform_edt(gt, sampling=sampling) <= 0.10)
            if t
            else gt
        )
        thin_hits, thin_count = int((thin & pred).sum()), int(thin.sum())
        if p and t:
            ps = pred ^ ndi.binary_erosion(pred, structure=support)
            ts = gt ^ ndi.binary_erosion(gt, structure=support)
            a = ndi.distance_transform_edt(~ps, sampling=sampling)[ts]
            b = ndi.distance_transform_edt(~ts, sampling=sampling)[ps]
            surface = float(
                ((a <= 0.10).sum() + (b <= 0.10).sum()) / (ps.sum() + ts.sum())
            )
            assd = float((a.mean() + b.mean()) / 2)
            hd95 = float(max(np.quantile(a, 0.95), np.quantile(b, 0.95)))
        else:
            surface = float(p == t)
    return dict(
        group=group,
        tp=tp,
        predicted=p,
        target=t,
        dice=2 * tp / (p + t) if p + t else 1.0,
        iou=tp / (p + t - tp) if p + t else 1.0,
        precision=ratio(tp, p),
        recall=ratio(tp, t),
        target_phi=t / gt.size,
        predicted_phi=p / pred.size,
        phi_abs_error=abs(p - t) / pred.size,
        thin_hits=thin_hits,
        thin_count=thin_count,
        thin_fracture_recall=ratio(thin_hits, thin_count),
        empty_fp=int(p > 0) if not t else None,
        empty_fp_fraction=p / pred.size if not t else None,
        surface_dice=surface,
        connectivity_pair_f1=connectivity(pred, gt, hit),
        assd_mm=assd,
        hd95_mm=hd95,
    )


def summary(records: list[Record]) -> Record:
    """Aggregate specimen groups equally, pool voxel counts and skip undefined means."""
    if not records:
        raise ValueError("Empty cohort")

    def avg(key: str, items: list[Record] = records) -> float | None:
        data = [r[key] for r in items if r[key] is not None]
        return float(np.mean(data)) if data else None

    groups = defaultdict(list)
    for r in records:
        groups[r["group"]].append(r)
    scores = {k: avg("dice", items) for k, items in groups.items()}
    values = np.asarray(list(scores.values()))
    bootstrap = (
        np.random.default_rng(910)
        .choice(values, size=(2000, len(values)), replace=True)
        .mean(axis=1)
    )
    tp, p, t = [sum(r[k] for r in records) for k in ("tp", "predicted", "target")]
    physical = all(r["thin_count"] is not None for r in records)
    return dict(
        samples=len(records),
        group_macro_dice=float(np.mean(values)),
        group_dice=scores,
        group_dice_bootstrap_95=np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        sample_macro_dice=avg("dice"),
        positive_sample_dice=avg("dice", [r for r in records if r["target"]]),
        micro_dice=ratio(2 * tp, p + t),
        iou=ratio(tp, p + t - tp),
        precision=ratio(tp, p),
        recall=ratio(tp, t),
        thin_fracture_recall=(
            ratio(
                sum(r["thin_hits"] for r in records),
                sum(r["thin_count"] for r in records),
            )
            if physical
            else None
        ),
        empty_sample_false_positive_rate=avg("empty_fp"),
        empty_foreground_fraction=avg("empty_fp_fraction"),
        surface_dice=avg("surface_dice") if physical else None,
        connectivity_pair_f1=avg("connectivity_pair_f1"),
        phi_abs_error=avg("phi_abs_error"),
        assd_mm=avg("assd_mm") if physical else None,
        hd95_mm=avg("hd95_mm") if physical else None,
    )


def validation_score(metrics: Record) -> float:
    """Combine full validation scores for checkpoint comparison."""
    weights = dict(
        group_macro_dice=0.35,
        positive_sample_dice=0.15,
        micro_dice=0.15,
        connectivity_pair_f1=0.15,
        surface_dice=0.15,
    )
    value = sum((metrics.get(k) or 0) * w for k, w in weights.items())
    rate = metrics["empty_sample_false_positive_rate"]
    return value / 0.95 if rate is None else value + 0.05 * (1 - rate)

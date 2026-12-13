"""Intensity statistics for the crop benchmark and native volumes."""

import numpy as np


def normalize(x: np.ndarray, roi: np.ndarray | None = None) -> np.ndarray:
    """Use population statistics over the input crop, jointly over all planes."""
    a = x.astype(np.float32)
    if not np.isfinite(a).all():
        raise ValueError("CT contains non-finite intensities")
    if roi is None:
        return (a - a.mean()) / max(float(a.std()), 1e-6)
    if a.shape != roi.shape or not roi.any():
        raise ValueError("ROI must be nonempty and match the scan")
    values = a[roi].astype(np.float64)
    mean = values.sum() / values.size
    sigma = max(max(0, np.square(values).sum() / values.size - mean**2) ** 0.5, 1e-6)
    return (a - np.float32(mean)) / np.float32(sigma)


def spacing_xyz(
    values: tuple[float, ...] | list[float] | None
) -> tuple[float, ...] | None:
    """Validate positive physical voxel dimensions in mm."""
    if values is None:
        return None
    if len(values) != 3 or not all(np.isfinite(s) and s > 0 for s in values):
        raise ValueError(
            "Spacing must contain three positive finite values in X Y Z order"
        )
    return tuple(map(float, values))

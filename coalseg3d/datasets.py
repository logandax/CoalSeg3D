import numpy as np, torch, tifffile


def normalize(a):
    a = a.astype(np.float32)
    return (a - a.mean()) / max(float(a.std()), 1e-6)


def tensors(row, device, rng=None, patch=None, positive=False, layers=None):
    reader = tifffile.imread
    x = reader(row["input"])
    y = reader(row["gt"])
    if layers is not None:
        half = layers // 2
        x = x[4 - half : 5 + half]
    else:
        x = x[None]
    if rng is not None:
        positions = np.flatnonzero(y) if positive else []
        center = (
            np.unravel_index(rng.choice(positions), y.shape) if len(positions) else None
        )
        start = (
            [
                int(np.clip(c - patch // 2, 0, n - patch))
                for c, n in zip(center, y.shape)
            ]
            if center
            else [int(rng.integers(n - patch + 1)) for n in y.shape]
        )
        index = tuple(slice(s, s + patch) for s in start)
        y, x = y[index], x[(slice(None), *index)]
        axes = tuple(i for i in range(y.ndim) if rng.random() < 0.5)
        x, y = np.flip(x, tuple(i + 1 for i in axes)), np.flip(y, axes)
    return torch.from_numpy(normalize(x))[None].to(device), torch.from_numpy(
        y.astype(np.float32)
    )[None, None].to(device)

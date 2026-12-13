"""Strict tensor loading, including consistency of shared DynUNet parameters."""

from collections.abc import Mapping
from pathlib import Path

import torch
from torch import nn, Tensor


def read_weights(path: str | Path) -> dict[str, Tensor]:
    """Read the tensor-only export or the model field of a training checkpoint."""
    from .identity import MODEL
    import hashlib

    path = Path(path)
    if (
        path.name.lower() == MODEL["filename"].lower()
        and hashlib.sha256(path.read_bytes()).hexdigest() != MODEL["sha256"]
    ):
        raise ValueError(
            "Reserved release filename with unexpected digest. Use a separate name for your own checkpoint."
        )
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(obj, Mapping):
        raise ValueError("Expected a checkpoint mapping")
    state = obj.get("model", obj)
    if (
        not isinstance(state, Mapping)
        or not state
        or not all(
            isinstance(k, str) and isinstance(t, Tensor) for k, t in state.items()
        )
    ):
        raise ValueError("Expected a mapping from parameter names to tensors")
    # A uniform DataParallel wrapper is unambiguous. Keep the real core prefix.
    if all(k.startswith("module.") for k in state):
        return {k.removeprefix("module."): t for k, t in state.items()}
    return dict(state)


def load_strict(net: nn.Module, state: Mapping[str, Tensor]) -> None:
    """Reject implicit casts, missing keys and conflicting alias values."""
    expected = net.state_dict()
    if state.keys() != expected.keys():
        raise ValueError(
            f"Missing {sorted(expected.keys()-state.keys())}, unexpected {sorted(state.keys()-expected.keys())}"
        )
    aliases = {}
    for key, t in expected.items():
        value = state[key]
        if t.shape != value.shape or t.dtype != value.dtype:
            raise ValueError(
                f"{key} requires {tuple(t.shape)} {t.dtype}, received {tuple(value.shape)} {value.dtype}"
            )
        if not torch.isfinite(value).all():
            raise ValueError(f"Non-finite values in {key}")
        first = aliases.setdefault(t.data_ptr(), key)
        if key != first and not torch.equal(value, state[first]):
            raise ValueError(f"Inconsistent shared weights {key} and {first}")
    net.load_state_dict(state, strict=True)

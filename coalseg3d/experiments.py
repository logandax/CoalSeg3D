"""Explicit opt-in controls for transfer and inference ablations."""

import torch
from .checkpoint import load_strict


def perturb(x, mode, generator=None):
    """Perturb a normalized B,K,H,W input while holding the middle plane fixed."""
    k = x.shape[1]
    center = k // 2
    if mode == "true":
        return x
    if mode == "repeat":
        return x[:, center : center + 1].expand_as(x)
    if mode == "reverse":
        return x.flip(1)
    if mode != "shuffle":
        raise ValueError(mode)
    indices = torch.arange(k)
    near = indices[indices != center]
    indices[near] = near[torch.randperm(len(near), generator=generator)]
    return x[:, indices]


def selective(net, source, method, second=None):
    """Map a subset of the canonical parameter names."""
    if method == "select_PZ" and second is None:
        raise ValueError("Specify depth_weights in this experiment configuration")
    names = net.state_dict()
    state = dict(names)
    identity = {}
    log = []
    for k, dst in names.items():
        identifier = (
            dst.untyped_storage().data_ptr(),
            dst.storage_offset(),
            tuple(dst.shape),
        )
        key = identity.setdefault(identifier, k)
        plain = key.removeprefix("core.").replace(".plane.", ".")
        axis = "Z" if ".depth." in key else "P" if ".plane." in key else "other"
        module = (
            "H" if ".output_block." in key else "D" if ".upsamples." in key else "E"
        )
        normalization = "norm" in key
        allowed = {
            "select_P": axis == "P",
            "select_Z": axis == "Z",
            "select_PZ": axis in ("P", "Z"),
            "select_E": module == "E",
            "select_D": module == "D",
        }[method]
        origin = (
            (second or source).get(key)
            if axis == "Z"
            else source.get(plain, source.get(key))
        )
        action = "random"
        if allowed and origin is not None:
            if origin.shape == dst.shape:
                state[k] = origin
                action = "copy"
            elif (
                dst.ndim == 5
                and origin.ndim == 4
                and dst.shape[:2] == origin.shape[:2]
                and dst.shape[-2:] == origin.shape[-2:]
            ):
                state[k] = torch.zeros_like(dst)
                state[k][:, :, dst.shape[2] // 2] = origin
                action = "center_plane"
        log.append(
            dict(
                name=k,
                canonical_name=key,
                axis=axis,
                module=module,
                norm=normalization,
                action=action,
                target_parameters=dst.numel(),
                target_shape=list(dst.shape),
                source_shape=list(origin.shape) if origin is not None else None,
            )
        )
    load_strict(net, state)
    return log

import torch
from .checkpoint import load_strict


def mapping(net, source, explicit=False):
    if explicit:
        load_strict(net, source)
        info = [
            dict(
                name=k,
                source=k,
                action="copy_explicit",
                target_parameters=v.numel(),
                source_shape=list(v.shape),
                target_shape=list(v.shape),
            )
            for k, v in source.items()
        ]
    else:
        target = net.state_dict()
        info = []
        for key, dest in target.items():
            plain = key.removeprefix("core.").replace(".plane.", ".")
            origin = source.get(plain)
            action = "random"
            if origin is not None:
                if origin.shape == dest.shape:
                    target[key] = origin
                    action = "copy"
                elif (
                    dest.ndim == 5
                    and origin.ndim == 4
                    and dest.shape[:2] == origin.shape[:2]
                    and dest.shape[-2:] == origin.shape[-2:]
                ):
                    value = torch.zeros_like(dest)
                    value[:, :, dest.shape[2] // 2] = origin
                    target[key] = value
                    action = "center_plane"
            info.append(
                dict(
                    source=plain if origin is not None else None,
                    name=key,
                    action=action,
                    target_parameters=dest.numel(),
                    target_shape=list(dest.shape),
                    source_shape=list(origin.shape) if origin is not None else None,
                )
            )
        load_strict(net, target)

    for row in info:
        n = row["target_parameters"]
        row["inherited"] = 0 if row["action"] == "random" else n
        row["new"] = n - row["inherited"]
    return dict(
        mappings=info,
        inherited_target_fraction=sum(r["inherited"] for r in info)
        / sum(r["target_parameters"] for r in info),
    )

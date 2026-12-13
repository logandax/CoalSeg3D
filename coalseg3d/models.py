"""Planar DynUNet and the depth-preserving DynFactor network."""

from pathlib import Path
from typing import Any, Self

import numpy as np
import torch
from monai.networks.nets import DynUNet
from torch import Tensor, nn

from .checkpoint import load_strict, read_weights

from .identity import MODEL

FILTERS = tuple(MODEL["filters"])
NORM = ("group", {"num_groups": MODEL["groups"]})
STRIDE = tuple(MODEL["stride"])


def planar_model() -> DynUNet:
    """Construct the one-channel planar source network."""
    return DynUNet(
        2,
        1,
        1,
        [MODEL["kernel"]] * 4,
        [1, 2, 2, 2],
        [2] * 3,
        filters=FILTERS,
        norm_name=NORM,
    )


class Factor(nn.Module):
    """Factor a spatial kernel, initially preserving depth with a delta filter."""

    def __init__(self, conv: nn.Conv3d):
        super().__init__()
        channels = conv.out_channels
        self.plane = nn.Conv3d(
            conv.in_channels,
            channels,
            (1, *conv.kernel_size[1:]),
            conv.stride,
            (0, *conv.padding[1:]),
            bias=conv.bias is not None,
        )
        self.depth = nn.Conv3d(
            channels,
            channels,
            (3, 1, 1),
            padding=(1, 0, 0),
            groups=channels,
            bias=False,
        )
        with torch.no_grad():
            self.depth.weight.zero_()
            self.depth.weight[:, :, 1] = 1

    def forward(self, x: Tensor) -> Tensor:
        return self.depth(self.plane(x))


def _factorize(module: nn.Module) -> None:
    # DynUNet registers the same blocks under its skip hierarchy. The second
    # traversal factors the first depth kernel into dense mixing + depthwise Z.
    # Deduplicating this traversal would change the trained architecture.
    for key, child in list(module.named_children()):
        if isinstance(child, nn.Conv3d) and child.kernel_size[0] > 1:
            setattr(module, key, Factor(child))
        else:
            _factorize(child)


class CoalSeg3D(nn.Module):
    """DynFactor with optional center-plane output for explicit 2.5D learning."""

    def __init__(self, center_only: bool = False):
        super().__init__()
        self.center_only = center_only
        self.core = DynUNet(
            3,
            1,
            1,
            [MODEL["kernel"]] * 4,
            [(1, 1, 1)] + [STRIDE] * 3,
            [STRIDE] * 3,
            filters=FILTERS,
            norm_name=NORM,
        )
        _factorize(self.core)

    def forward(self, x: Tensor) -> Tensor:
        """Return raw logits. Center mode accepts B,K,Y,X and inserts C=1."""
        if self.center_only:
            if x.ndim != 4 or x.shape[1] not in (3, 5, 9):
                raise ValueError(
                    "Expected 3, 5 or 9 adjacent planes with shape B,K,Y,X"
                )
            x = x.unsqueeze(1)
        if x.ndim != 5 or x.shape[1] != 1 or any(n % 8 for n in x.shape[-2:]):
            raise ValueError("Expected B,1,Z,Y,X with Y and X divisible by 8")
        z = self.core(x)
        return z[:, :, z.shape[2] // 2] if self.center_only else z

    @classmethod
    def from_pretrained(
        cls, path: str | Path, device: str | torch.device = "cpu"
    ) -> Self:
        """Strictly restore FP32 model parameters on CPU, then place the network."""
        net = cls()
        load_strict(net, read_weights(path))
        return net.to(device).eval()

    def segment(self, volume: str | Path | np.ndarray, **options: Any) -> np.ndarray:
        """Segment a ZYX array or path and return the uint8 mask in the same grid."""
        from .inference import predict

        return predict(self, volume, **options).mask


def build_model(stage: str) -> nn.Module:
    """Build the exact training graph for one transition."""
    if stage == "2d":
        return planar_model()
    if stage in ("25d", "slab", "3d"):
        return CoalSeg3D(center_only=stage == "25d")
    raise ValueError(f"Unknown stage {stage}")

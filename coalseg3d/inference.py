"""Benchmark inference using Gaussian-weighted logit fusion."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from monai.inferers import sliding_window_inference
import yaml

from .identity import MODEL
from .io import Volume, open_volume, read_volume
from .preprocessing import normalize, spacing_xyz


@dataclass(frozen=True)
class Settings:
    patch_size: int = MODEL["inference"]["patch_size"]
    overlap: float = MODEL["inference"]["overlap"]
    threshold: float = MODEL["inference"]["threshold"]
    batch_size: int = MODEL["inference"]["batch_size"]

    def __post_init__(self) -> None:
        if type(self.patch_size) != int or self.patch_size < 8 or self.patch_size % 8:
            raise ValueError("Patch size must be a positive multiple of eight")
        if not (0 <= self.overlap < 1 and 0 < self.threshold < 1):
            raise ValueError("Require 0 <= overlap < 1 and 0 < threshold < 1")
        if type(self.batch_size) != int or self.batch_size < 1:
            raise ValueError("Window batch size must be a positive integer")

    @classmethod
    def from_config(cls, path: Path | None = None, **overrides: Any) -> "Settings":
        options = yaml.safe_load(path.read_text(encoding="utf-8")) if path else {}
        return cls(
            **{**options, **{k: v for k, v in overrides.items() if v is not None}}
        )


@dataclass
class Prediction:
    mask: np.ndarray
    probability: np.ndarray
    spacing: tuple | None


def precision(device: torch.device):
    """Use the reference BF16 autocast on capable CUDA devices, otherwise FP32."""
    if device.type == "cuda":
        with torch.cuda.device(device):
            if torch.cuda.is_bf16_supported(including_emulation=False):
                return torch.autocast("cuda", dtype=torch.bfloat16)
    from contextlib import nullcontext

    return nullcontext()


def fused_logits(net: nn.Module, x: Tensor, cfg: Settings) -> Tensor:
    """Fuse raw network outputs on the input device. The caller controls AMP."""
    return sliding_window_inference(
        x,
        (cfg.patch_size,) * 3,
        cfg.batch_size,
        net,
        overlap=cfg.overlap,
        mode="gaussian",
    )[0, 0].float()


@torch.inference_mode()
def predict(
    net: nn.Module,
    volume: Volume,
    *,
    roi_mask: Volume | None = None,
    spacing: tuple | None = None,
    dataset: str = "gray",
    roi_dataset: str = "valid_roi",
    raw_metadata: str | Path | None = None,
    **options: Any
) -> Prediction:
    """Run the crop protocol, using valid-region statistics if a mask is given."""
    cfg = Settings(**options)
    device = next(net.parameters()).device
    net.eval()
    with open_volume(volume, dataset, raw_metadata) as (data, stored):
        spacing = spacing_xyz(spacing) or stored
        if raw_metadata and stored and not np.allclose(spacing, stored):
            raise ValueError("Spacing disagrees with VOL metadata")
        roi = None if roi_mask is None else read_volume(roi_mask, roi_dataset) > 0
        x = torch.from_numpy(normalize(np.asarray(data[:]), roi))[None, None].to(device)
        with precision(device):
            p = fused_logits(net, x, cfg).sigmoid().cpu().numpy()
    if roi is not None:
        p[~roi] = 0
    return Prediction((p >= cfg.threshold).astype(np.uint8), p, spacing)

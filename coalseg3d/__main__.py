"""Command-line tools for coal CT segmentation."""

import argparse
import hashlib
import json
from pathlib import Path
import yaml
import torch
from .identity import MODEL
from .models import CoalSeg3D
from .io import read_volume, write_tiff, open_volume
from .inference import predict, Settings


def main():
    parser = argparse.ArgumentParser(prog="coalseg3d")
    commands = parser.add_subparsers(dest="task", required=True)
    for name in ("train", "predict", "verify", "evaluate"):
        p = commands.add_parser(name)
        if name != "evaluate":
            p.add_argument("--weights", type=Path, required=name != "train")
        if name in ("train", "predict"):
            p.add_argument(
                "--device", default="cuda" if torch.cuda.is_available() else "cpu"
            )
            p.add_argument("--output", type=Path, required=True)
            p.add_argument("--config", type=Path, required=name == "train")
        if name == "train":
            p.add_argument("--data-root", type=Path, required=True)
            p.add_argument("--manifests", type=Path)
            p.add_argument("--resume", action="store_true")
            p.add_argument("--updates", type=int)
        if name in ("predict", "evaluate"):
            p.add_argument("--input", type=Path, required=True)
        if name == "predict":
            p.add_argument("--probability", type=Path)
            p.add_argument("--roi", type=Path)
            p.add_argument("--raw-metadata", type=Path)
            p.add_argument("--dataset", default="gray")
        if name == "evaluate":
            p.add_argument("--gt", type=Path, required=True)
            p.add_argument("--spacing", type=float, nargs=3)
    a = parser.parse_args()
    if a.task == "verify":
        if hashlib.sha256(a.weights.read_bytes()).hexdigest() != MODEL["sha256"]:
            parser.error("Unexpected checkpoint digest")
        CoalSeg3D.from_pretrained(a.weights)
        print(MODEL["sha256"])
    elif a.task == "predict":
        if a.output.exists() or (
            a.probability
            and (
                a.probability.exists() or a.output.resolve() == a.probability.resolve()
            )
        ):
            raise FileExistsError("Choose unused output paths")
        result = predict(
            CoalSeg3D.from_pretrained(a.weights, a.device),
            a.input,
            roi_mask=a.roi,
            dataset=a.dataset,
            raw_metadata=a.raw_metadata,
            **vars(Settings.from_config(a.config))
        )
        write_tiff(a.output, result.mask, result.spacing)
        if a.probability:
            write_tiff(a.probability, result.probability, result.spacing)
    elif a.task == "evaluate":
        from .metrics import measure

        with open_volume(a.input) as (data, spacing):
            print(
                json.dumps(
                    measure(data[:], read_volume(a.gt), a.spacing or spacing), indent=2
                )
            )
    else:
        from .training import train

        cfg = yaml.safe_load(a.config.read_text())
        if a.updates:
            cfg["updates"] = a.updates
        train(a.data_root, a.output, cfg, a.device, a.weights, a.manifests, a.resume)


if __name__ == "__main__":
    main()

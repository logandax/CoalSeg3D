"""Progressive training and supervised 3D adaptation."""

import csv
import json
import platform
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from monai.inferers import sliding_window_inference

from .checkpoint import load_strict, read_weights
from .datasets import tensors
from .identity import MODEL
from .inference import precision
from .losses import objective
from .models import build_model
from .transfer import mapping


def records(root, folder, split, modality):
    path = folder / f"{split}_{modality}.csv"
    with path.open(encoding="utf-8-sig") as stream:
        return [
            dict(
                r,
                input=root / r["relative_image_path"],
                gt=root / r["relative_label_path"],
            )
            for r in csv.DictReader(stream)
        ]


def train(root, out, config, device, weights=None, manifests=None, resume=False):
    settings = {**MODEL["training"], **config}
    from contextlib import nullcontext

    def autocast():
        return precision(device) if settings["amp"] == "bf16" else nullcontext()

    for key in ("batch", "flip", "optimizer", "schedule", "selection", "loss"):
        if settings[key] != MODEL["training"][key]:
            raise ValueError(f"Unsupported {key} setting")
    if settings["amp"] not in ("bf16", "fp32"):
        raise ValueError("Choose bf16 or fp32")
    mode = settings["stage"]
    stages = list(MODEL["steps"]) if mode == "progressive" else [mode]
    device = torch.device(device)
    if mode == "progressive" and weights is not None:
        raise ValueError("Use the fine-tuning configuration to start with weights")
    if mode == "finetune" and weights:
        from hashlib import sha256

        if sha256(Path(weights).read_bytes()).hexdigest() != MODEL["sha256"]:
            raise ValueError(
                "Fine-tuning expects official weights. Use stage 3d for custom initialization."
            )
    for stage in stages:
        if stage == "finetune":
            if not weights:
                raise ValueError("Fine-tuning requires --weights")
            stage = "3d"
        folder = out / stage
        folder.mkdir(parents=True, exist_ok=True)
        last = folder / "last.pt"
        if last.exists() and not resume:
            raise FileExistsError("Choose a fresh output or --resume")
        seed = settings.get("seed", MODEL["seed"])
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = build_model(stage).to(device)
        opt = torch.optim.AdamW(
            net.parameters(),
            lr=settings["lr"],
            weight_decay=settings["weight_decay"],
            betas=tuple(settings["betas"]),
        )
        start, best = 0, -1.0
        if resume and last.exists():
            state = torch.load(last, map_location="cpu", weights_only=True)
            load_strict(net, state["model"])
            opt.load_state_dict(state["optimizer"])
            start, best = state["step"], state["best"]
            rng.bit_generator.state = state["rng"]
            torch.set_rng_state(state["torch"])
            if device.type == "cuda" and state["cuda"] is not None:
                torch.cuda.set_rng_state(state["cuda"], device)
        elif weights:
            if settings.get("select"):
                from .experiments import selective

                depth = settings.get("depth_weights")
                report = selective(
                    net,
                    read_weights(weights),
                    settings["select"],
                    read_weights(depth) if depth else None,
                )
            else:
                report = mapping(net, read_weights(weights), stage != "25d")
            (folder / "transfer.json").write_text(json.dumps(report, indent=2))
        elif stage != "2d" and not settings.get("scratch"):
            raise ValueError("Supply the previous stage checkpoint via --weights")
        modality = "3d" if stage == "slab" else stage
        layers = settings.get("layers", 3) if stage == "25d" else None
        data, valid = [
            records(root, manifests or root / "manifests", split, modality)
            for split in ("train", "validation")
        ]
        positive = [r for r in data if int(r["foreground"]) > 0]
        groups = defaultdict(list)
        for row in valid:
            groups[row["anonymous_group_id"]].append(row)
        probe = [
            r for _, g in sorted(groups.items()) for r in g[:: max(1, len(g) // 2)][:2]
        ][: settings.get("probe_limit")]
        if (
            not probe
            or not data
            or set(groups) & {r["anonymous_group_id"] for r in data}
        ):
            raise ValueError("Require nonempty specimen-disjoint splits")
        steps = settings.get("updates") or MODEL["steps"][stage]
        patch = settings["patch"]
        (folder / "run.json").write_text(
            json.dumps(
                dict(
                    settings=settings,
                    stage=stage,
                    steps=steps,
                    torch=str(torch.__version__),
                    python=platform.python_version(),
                    device=str(device),
                ),
                indent=2,
            )
        )
        for step in range(start + 1, steps + 1):
            net.train()
            force = rng.random() < settings["foreground"]
            pool = positive if force and positive else data
            x, y = tensors(
                pool[int(rng.integers(len(pool)))], device, rng, patch, force, layers
            )
            if stage == "slab":
                mid = x.shape[2] // 2
                x, y = x[:, :, mid - 1 : mid + 2], y[:, :, mid - 1 : mid + 2]
            opt.zero_grad()
            with autocast():
                z = net(x)
            loss, parts = objective(
                z, y, stage, settings.get("weight", MODEL["weight"])
            )
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                net.parameters(), float("inf"), error_if_nonfinite=True
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(step)
            opt.step()
            event = dict(
                stage=stage,
                step=step,
                loss=loss.item(),
                grad=norm.item(),
                **{k: v.item() for k, v in parts.items()},
            )
            if (
                step == 1
                or step
                % (
                    100
                    if steps <= 500 and settings["validation"] == 500
                    else settings["validation"]
                )
                == 0
                or step == steps
            ):
                net.eval()
                scores = defaultdict(list)
                with torch.inference_mode(), autocast():
                    for r in probe:
                        x, y = tensors(r, device, layers=layers)
                        pred = (
                            sliding_window_inference(
                                x,
                                (patch,) * (x.ndim - 2),
                                2,
                                net,
                                overlap=0.25,
                                mode="gaussian",
                            )
                            >= 0
                        )
                        total = int(pred.sum() + y.sum())
                        scores[r["anonymous_group_id"]].append(
                            2 * int((pred & (y > 0)).sum()) / total if total else 1.0
                        )
                score = float(np.mean([np.mean(g) for g in scores.values()]))
                event["group_dice"] = score
                improved = score > best
                best = max(best, score)
                state = dict(
                    model=net.state_dict(),
                    optimizer=opt.state_dict(),
                    step=step,
                    best=best,
                    rng=rng.bit_generator.state,
                    torch=torch.get_rng_state(),
                    cuda=(
                        torch.cuda.get_rng_state(device)
                        if device.type == "cuda"
                        else None
                    ),
                )
                for name in ["best.pt", "last.pt"] if improved else ["last.pt"]:
                    torch.save(state, folder / "pending.tmp")
                    (folder / "pending.tmp").replace(folder / name)
            print(json.dumps(event), flush=True)
            with (folder / "events.jsonl").open("a") as f:
                print(json.dumps(event), file=f)
        (folder / "result.json").write_text(
            json.dumps(dict(best=best, updates=max(start, steps)))
        )
        weights = last

# CoalSeg3D

**Progressive Cross-Dimensional Transfer Learning with Structural Supervision for 3D Fracture Segmentation in Coal CT Images**

CoalSeg3D segments fractures in coal X-ray CT scans. It learns planar features, adapts them to explicit neighboring planes and matched slabs, then learns local connections in 3D. Native volumetric prediction returns a binary mask on the input grid.

![Five stages from planar features to volumetric prediction](assets/workflow.png)

## First prediction

In a Python 3.11 environment install the matching PyTorch build and run the commands below from the repository root. Obtain CoalSeg3D.pth separately from the v1.0.0 release assets when available and place it under weights. Supply a grayscale ZYX TIFF named scan.tif.

```sh
python -m pip install .
python -m coalseg3d verify --weights weights/CoalSeg3D.pth
python -m coalseg3d predict --input scan.tif --output mask.tif --weights weights/CoalSeg3D.pth
python -m coalseg3d evaluate --input mask.tif --gt reference.tif
```

Supply a registered binary reference for evaluation. See [installation](docs/installation.md), [input and output](docs/inference.md) and [metrics](docs/evaluation.md).

## Train or adapt

Prepare DATA using the [manifest specification](docs/data_format.md). Run each command with a fresh output path. The short run exercises all stages. The full schedule starts with random planar weights. Fine-tuning starts with pretrained 3D weights.

```sh
python scripts/verify_dataset.py DATA
python -m coalseg3d train --config configs/smoke_tests/quick.yaml --data-root DATA --output runs/check
python -m coalseg3d train --config configs/training/progressive.yaml --data-root DATA --output runs/full
python -m coalseg3d train --config configs/training/finetune.yaml --weights weights/CoalSeg3D.pth --data-root DATA --output runs/adapt
```

Read the [training guide](docs/training.md), [transfer method](docs/progressive_transfer.md), [link objective](docs/structural_loss.md) and [experiment guide](docs/reproduction.md).

## Data and evidence

Real data and Quick Start images are pending separate permission. Every candidate subset partition comes from original training groups. Pretrained results there demonstrate operation only. Use a fresh model for subgroup holdout studies.

The locked internal test set includes 61 volumetric blocks from 8 specimen groups. Results come from the full internal cohort after model development. They do not establish external validity.

| Group Dice | Micro Dice | Surface Dice | Thin recall | Connectivity F1 | Precision | Recall | IoU | Volume fraction MAE |
|---|---|---|---|---|---|---|---|---|
| 0.6409 | 0.8959 | 0.7006 | 0.8364 | 0.4325 | 0.8976 | 0.8941 | 0.8114 | 0.05445 percentage points |

See the [model card](docs/model_card.md) for limitations.

## Citation and license

Developed by Yifan Tang. Cite the software using CITATION.cff or the following entry.

```bibtex
@software{tang_coalseg3d,
  author = {Tang, Yifan},
  title = {CoalSeg3D},
  year = {2026},
  version = {1.0.0}
}
```

[MIT](LICENSE) covers software and weights. CT and reference annotations require separate authorization. We thank the [dependency maintainers](docs/third_party_notices.md).

AI-assisted programming tools, including OpenAI Codex, were used during software implementation and debugging. The research design, dataset preparation, experimental decisions, model training and scientific interpretation were conducted under the developer's responsibility.

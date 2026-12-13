# Model Card

CoalSeg3D v1.0.0 is a binary segmentation research model for coal CT. The final 136,609 trainable parameters occupy 148 state entries including aliases. Training ran for 20,000 3D updates with seed 910. The validation probe selected update 16,000. The tensor-only file has 581,988 bytes and SHA-256 `5ea172f88168b642f03aad87a8e66951b73e53bc6bcb25590d8c86e44b2d2401`.

The locked internal test set includes 61 volumetric blocks from 8 specimen groups. Results come from the full internal cohort after model development. They do not establish external validity.

| Group Dice | Micro Dice | Surface Dice | Thin recall | Connectivity F1 | Precision | Recall | IoU | Volume fraction MAE |
|---|---|---|---|---|---|---|---|---|
| 0.6409 | 0.8959 | 0.7006 | 0.8364 | 0.4325 | 0.8976 | 0.8941 | 0.8114 | 0.05445 percentage points |

Scanner changes, mineral inclusions, uncertain references and near-resolution fractures can affect reliability. Assess each domain separately. Local supervision cannot guarantee global topology, permeability or hydraulic accuracy. MIT covers model weights.

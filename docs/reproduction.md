# Reproduction

## What can be reproduced

A. Use the verified weights and the README prediction command for frozen inference on your own CT.
B. Run the quick preset and evaluate a reference to check software behavior. All candidate subset partitions were drawn from the original training data.
C. Use new specimen-disjoint data and the progressive preset to reproduce the method. Retraining can select another step.
D. Numerical replication of Table 4 requires the private original ordered manifests, CT, references, spacing and locked checkpoint. A full internal replay recovered the reported metrics. Historical model selection limits the interpretation of internal test performance.

## Experimental protocol

Partition original specimens before extracting aligned regions and orthogonal planes. Keep adjacent stacks and all derived samples together. Original train/validation/test counts were 3576/1282/1300 planar, 3534/1267/1285 stacks and 168/60/61 volumes. Review uncertain labels before freezing manifests. See training.md for normalization, optimizer, schedules, probe selection and saved outputs. Reserve calibration for validation. Apply one fixed threshold and overlap to all test blocks. Aggregate using evaluation.md.

Use the following pattern to run an explicit control with a checkpoint. Substitute the configuration and source below, using a separate output per run.

```sh
python -m coalseg3d train --config configs/experiments/no_links.yaml --data-root DATA --weights runs/full/slab/last.pt --output runs/control
```

| Question | Protocol and scope |
|---|---|
| Baseline architecture | scratch.yaml runs random 3D DynFactor for 5,000 steps without links or --weights. Other backbone comparisons require their original implementations. |
| Progressive adaptation | Use the 2D, explicit K=3, matched slab and final 3D stages. Compare the no_links control at identical volume budget. See progressive_transfer.md. |
| Neighbor count | explicit_3, explicit_5 and explicit_9 YAMLs use the same nine-plane source and planar checkpoint. The larger explicit variants are extensions. Historical channel-stacked controls used another graph. |
| Neighbor order | Apply experiments.perturb to normalized validation stacks before forward. Compare true, repeat, reverse and shuffle using a seeded generator while retaining center labels. This is an inference control. |
| Reconstruction | Compare axial planar predictions stacked in acquisition order, center-stack predictions and native volumes on a common valid support. Original boundary and multiview reconstruction drivers are outside this release. |
| Selective inheritance | select_P copies eligible in-plane kernels from planar training. select_Z, select_E and select_D target depth, encoder and decoder from an explicit checkpoint. select_PZ requires the planar source and a depth_weights path in YAML. Use 5,000 updates without links. Historical depth sources used a separate auxiliary checkpoint unavailable here. A matched checkpoint changes that control. |
| Local constraints | Compare no_links to the final run. For sensitivity vary weight in a copy of 3d.yaml with identical initialization. Earlier affinity sweeps used a distinct objective. Do not attribute their coefficients to the link model. |
| Annotation efficiency | Freeze a grouped 84-block subset versus all 168 training blocks. Preserve validation and test. Compare scratch and progressive initialization at 5,000 final updates via --updates on individual stages. Historical subset IDs and auxiliary initializers stay private. |
| Seeds | seed_910, seed_911 and seed_912 run independent end-to-end schedules. Record means and dispersion. Historical runs may reuse upstream checkpoints. |
| Budget | Report updates per stage, crop dimensions, measured wall time, hardware and peak memory separately. Approximate multiply-accumulate matching cannot guarantee equal training compute. |
| Structural agreement | Compare fraction error, thin recall and pair F1 by specimen alongside overlap. Additional topology and physical analyses need separate validated tools. |
| Native characterization | Use valid ROI and physical spacing. Benchmark memory before larger scans. The original production pipeline and its engineering measurements are excluded. |

Only the locked 3D result is quoted in the model card. The controls above specify research procedures and implementation limits. No full retraining, external validation or full ablation rerun is claimed.

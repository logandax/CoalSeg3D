# Inference

The predict command accepts a TIFF volume, naturally ordered TIFF folder, NPY, HDF5 (--dataset gray) or raw uint16 VOL. For VOL pass --raw-metadata layout.json specifying shape_xyz, dtype (including byte order), offset in bytes and spacing_xyz_mm. Use only contiguous X-fastest arrays. Provide --roi for a registered nonempty mask. ROI statistics exclude outside values and predictions outside the ROI become zero. Input spacing is propagated for recognized spacing_xyz_mm metadata. Supply physical spacing explicitly if absent.

The default is a 96 cubed window, two windows per batch, 50% overlap and Gaussian averaging of logits before sigmoid. Threshold at probability >=0.60. The output is uint8 with background 0 and fracture 1. Use --probability probability.tif to save FP32 values and --config configs/inference/default.yaml for explicit settings. Existing destinations are refused.

```python
from coalseg3d import CoalSeg3D
net = CoalSeg3D.from_pretrained("weights/CoalSeg3D.pth", device="cuda")
mask = net.segment(volume)
```

The reader may memory-map files but normalization and fusion still materialize full arrays. Each FP32 array costs four bytes per voxel, about 4 GiB at 1024 cubed. Allow several such arrays on host and device plus activations. Reducing window batch size helps activations only. Native whole-scan streaming is outside this release.

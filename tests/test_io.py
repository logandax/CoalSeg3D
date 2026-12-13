"""Exercise supported layouts without private data."""
import json
import h5py
import numpy as np
import tifffile
import torch
from coalseg3d.io import open_volume, write_tiff
from coalseg3d.inference import predict
from coalseg3d.datasets import tensors


def test_layouts(tmp_path):
    x = np.arange(12 * 16 * 16, dtype=np.uint16).reshape(12, 16, 16)
    spacing = (0.06, 0.07, 0.08)
    folder = tmp_path / "slices"
    folder.mkdir()
    for i, frame in enumerate(x):
        tifffile.imwrite(folder / f"{i}.tif", frame)
    write_tiff(tmp_path / "x.tif", x, spacing)
    np.save(tmp_path / "x.npy", x)
    with h5py.File(tmp_path / "x.h5", "w") as file:
        file["gray"] = x
        file.attrs["spacing_xyz_mm"] = spacing
    x.tofile(tmp_path / "x.vol")
    meta = tmp_path / "layout.json"
    meta.write_text(json.dumps(dict(shape_xyz=x.shape[::-1], dtype="<u2",
                                    offset=0, spacing_xyz_mm=spacing)))
    for path in [folder, *tmp_path.glob("x.*")]:
        with open_volume(path, raw_metadata=meta) as (volume, stored):
            assert np.array_equal(volume[:], x)
            if path.suffix in (".vol", ".tif", ".h5"):
                assert stored == spacing
    roi = x > 100
    net = torch.nn.Conv3d(1, 1, 1)
    result = predict(net, x, roi_mask=roi, patch_size=8)
    assert not result.mask[~roi].any()
    assert np.array_equal(result.probability >= 0.6, result.mask)


def test_stack(tmp_path):
    x = np.arange(9 * 32 * 32, dtype=np.uint16).reshape(9, 32, 32)
    paths = dict(input=tmp_path / "x.tif", gt=tmp_path / "gt.tif")
    tifffile.imwrite(paths["input"], x, photometric="minisblack")
    tifffile.imwrite(paths["gt"], (x[4] % 2).astype("uint8"))
    for k in (3, 5, 9):
        a, b = tensors(paths, "cpu", np.random.default_rng(910), 16, True, k)
        assert a.shape == (1, k, 16, 16) and b.shape == (1, 1, 16, 16)
        assert abs(a.mean().item()) < 1e-5


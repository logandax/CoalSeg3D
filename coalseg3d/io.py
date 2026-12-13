"""Array and lazy volume readers. All volumes retain their original ZYX grid."""

import json
import re
from contextlib import contextmanager, ExitStack
from pathlib import Path
from typing import Any, Iterator

import h5py
import numpy as np
import tifffile

from .preprocessing import spacing_xyz

Volume = str | Path | np.ndarray
FORMATS = (".tif", ".tiff", ".npy", ".h5", ".hdf5", ".vol")


class SliceStack:
    """Read a natural-sorted folder or an open TIFF series one plane at a time."""

    def __init__(self, source: Path | tifffile.TiffFile):
        self.paths = None
        if isinstance(source, Path):
            self.paths = sorted(
                (p for p in source.iterdir() if p.suffix.lower() in FORMATS[:2]),
                key=lambda p: [
                    int(c) if c.isdigit() else c.lower()
                    for c in re.split(r"(\d+)", p.name)
                ],
            )
            if not self.paths:
                raise ValueError(f"No TIFF slices in {source}")
            first = tifffile.imread(self.paths[0])
            if first.ndim != 2:
                raise ValueError("Each slice must be one grayscale image")
            self.shape = (len(self.paths), *first.shape)
            self.dtype = first.dtype
        else:
            series = source.series[0]
            self.pages = series.pages
            self.shape = series.shape
            self.dtype = series.dtype
            if len(self.shape) != 3 or len(self.pages) != self.shape[0]:
                raise ValueError("Expected one grayscale TIFF page per plane")

    def __getitem__(self, index: slice | tuple) -> np.ndarray:
        z, *yx = index if isinstance(index, tuple) else (index,)
        planes = []
        for i in range(*z.indices(self.shape[0])):
            a = (
                tifffile.imread(self.paths[i])
                if self.paths
                else self.pages[i].asarray()
            )
            if a.shape != self.shape[1:] or a.dtype != self.dtype:
                raise ValueError(f"Inconsistent slice at index {i}")
            planes.append(a[tuple(yx)])
        return np.stack(planes)


@contextmanager
def open_volume(
    source: Volume, dataset: str = "gray", raw_metadata: str | Path | None = None
) -> Iterator[tuple[Any, tuple | None]]:
    """Open a lazy three-dimensional source and optional spacing metadata."""
    spacing = None
    with ExitStack() as stack:
        if isinstance(source, np.ndarray):
            volume = source
        else:
            path = Path(source)
            suffix = path.suffix.lower()
            if path.is_dir():
                volume = SliceStack(path)
            elif suffix == ".npy":
                volume = np.load(path, mmap_mode="r", allow_pickle=False)
            elif suffix in (".h5", ".hdf5"):
                h = stack.enter_context(h5py.File(path, "r"))
                if dataset not in h or not isinstance(h[dataset], h5py.Dataset):
                    raise ValueError(f"Missing HDF5 dataset {dataset}")
                volume = h[dataset]
                spacing = volume.attrs.get(
                    "spacing_xyz_mm", h.attrs.get("spacing_xyz_mm")
                )
            elif suffix in (".tif", ".tiff"):
                tf = stack.enter_context(tifffile.TiffFile(path))
                if tf.pages[0].samplesperpixel != 1:
                    raise ValueError("CT input must be grayscale")
                if tf.shaped_metadata:
                    spacing = (tf.shaped_metadata[0] or {}).get("spacing_xyz_mm")
                try:
                    volume = tifffile.memmap(path, mode="r")
                except ValueError:
                    volume = SliceStack(tf)
            elif suffix == ".vol":
                if raw_metadata is None:
                    raise ValueError("Raw VOL requires a JSON layout file")
                meta = json.loads(Path(raw_metadata).read_text(encoding="utf-8-sig"))
                shape = tuple(reversed(meta["shape_xyz"]))
                dtype = np.dtype(meta["dtype"])
                offset = int(meta["offset"])
                spacing = meta["spacing_xyz_mm"]
                if (
                    len(shape) != 3
                    or min(shape) < 1
                    or dtype.kind != "u"
                    or dtype.itemsize != 2
                    or offset < 0
                    or offset + int(np.prod(shape)) * dtype.itemsize
                    != path.stat().st_size
                ):
                    raise ValueError("Raw uint16 layout disagrees with VOL size")
                volume = np.memmap(
                    path, mode="r", dtype=dtype, offset=offset, shape=shape
                )
            else:
                raise ValueError(f"Unsupported volume format {path}")
        if (
            len(volume.shape) != 3
            or min(volume.shape) < 1
            or volume.dtype.kind not in "buif"
        ):
            raise ValueError("Expected a nonempty, real-valued ZYX volume")
        yield volume, spacing_xyz(spacing)


def read_volume(source: Volume, dataset: str = "gray") -> np.ndarray:
    """Materialize a volume, including a stack of TIFF slices."""
    with open_volume(source, dataset) as (volume, _):
        return np.asarray(volume[:])


def write_tiff(
    path: str | Path, array: np.ndarray, spacing: tuple | None = None
) -> None:
    """Write a scalar ZYX TIFF with optional voxel spacing in millimeters."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"axes": "ZYX"}
    options = {}
    if spacing is not None:
        sx, sy, sz = spacing_xyz(spacing)
        metadata.update(spacing_xyz_mm=[sx, sy, sz], spacing=sz, unit="mm")
        options.update(resolution=(10 / sx, 10 / sy), resolutionunit="CENTIMETER")
    tifffile.imwrite(
        path, array, photometric="minisblack", metadata=metadata, **options
    )

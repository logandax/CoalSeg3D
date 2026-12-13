"""Validate a subset export before training."""

from pathlib import Path
import argparse, csv, hashlib, json
import numpy as np
import tifffile


def verify(root, modality=None):
    groups = {}
    pairs = {}
    index = {}
    for file in sorted((root / "manifests").glob("*_" + (modality or "*") + ".csv")):
        with file.open(encoding="utf-8-sig") as stream:
            for r in csv.DictReader(stream):
                sid = r["sample_id"]
                m = r["modality"]

                def check(condition):
                    if not condition:
                        raise ValueError(f"Invalid record {sid} in {file}")

                check(sid not in index and file.stem == r["split"] + "_" + m)
                check(
                    groups.setdefault(r["anonymous_group_id"], r["split"]) == r["split"]
                )

                def read(k):
                    path = (root / r["relative_" + k + "_path"]).resolve()
                    check(path.is_relative_to(root.resolve()))
                    check(
                        hashlib.sha256(path.read_bytes()).hexdigest()
                        == r[k + "_sha256"]
                    )
                    return tifffile.imread(path)

                x, y = read("image"), read("label")
                check(
                    x.dtype == np.uint16
                    and y.dtype == np.uint8
                    and y.max() <= 1
                    and int(y.sum()) == int(r["foreground"])
                )
                check(y.shape == (200,) * (3 if m == "3d" else 2))
                check(
                    list(x.shape) == json.loads(r["shape"])
                    and min(json.loads(r["spacing_xyz_mm"])) > 0
                )
                if m == "25d":
                    check(
                        x.shape == (9, 200, 200)
                        and float(r["center_index"]) == 4
                        and np.all(np.any(x[1:] != x[:-1], axis=(1, 2)))
                    )
                    x = x[4]
                check(
                    x.shape == y.shape
                    and hashlib.sha256(x.tobytes()).hexdigest() == r["center_sha256"]
                )
                key = (r["center_sha256"], r["label_sha256"], r["anonymous_group_id"])
                check(pairs.setdefault(r["pair_id"], key) == key)
                index[sid] = r
    if not index:
        raise ValueError("No manifests found")
    return index


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--modality", choices=["2d", "25d", "3d"])
    a = p.parse_args()
    print(len(verify(a.root, a.modality)), "verified pairs")

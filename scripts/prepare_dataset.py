"""Index an existing manifest dataset after verification."""

from verify_dataset import verify, Path, json, argparse

p = argparse.ArgumentParser()
p.add_argument("root", type=Path)
p.add_argument("output", type=Path)
a = p.parse_args()
index = verify(a.root)
with a.output.open("x") as f:
    json.dump(index, f, indent=2)

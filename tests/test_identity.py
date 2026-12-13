from coalseg3d.identity import MODEL
from pathlib import Path
import yaml, pytest
from coalseg3d.checkpoint import read_weights


def test_identity(tmp_path):
    root = Path(__file__).resolve().parents[1]
    assert (
        yaml.safe_load((root / "configs/model/coalseg3d_v1.yaml").read_text()) == MODEL
    )
    assert (
        yaml.safe_load((root / "configs/inference/default.yaml").read_text())
        == MODEL["inference"]
    )
    bad = tmp_path / MODEL["filename"]
    bad.write_bytes(b"wrong")
    with pytest.raises(ValueError):
        read_weights(bad)

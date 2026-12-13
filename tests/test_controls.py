import torch
from coalseg3d.experiments import perturb, selective
from coalseg3d.models import build_model


def test_controls():
    x = torch.randn(1, 9, 32, 32)
    for mode in ("true", "repeat", "reverse", "shuffle"):
        assert torch.equal(perturb(x, mode)[:, 4], x[:, 4])
    net = build_model("3d")
    state = net.state_dict()
    for method in ("select_P", "select_Z", "select_PZ", "select_E", "select_D"):
        assert (
            len(
                selective(
                    net,
                    build_model("2d").state_dict() if "P" in method else state,
                    method,
                    state,
                )
            )
            == 148
        )

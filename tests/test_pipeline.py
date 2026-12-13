import numpy as np
import torch
from coalseg3d.models import build_model
from coalseg3d.transfer import mapping
from coalseg3d.metrics import measure, summary
from coalseg3d.losses import objective
from coalseg3d.inference import Settings


def test_transfer():
    net = build_model("25d")
    assert (
        len(net.state_dict()) == 148
        and sum(p.numel() for p in net.parameters()) == 136609
    )
    assert (
        mapping(net, build_model("2d").state_dict())["inherited_target_fraction"]
        == 0.9034849799232068
    )
    for k in (3, 5, 9):
        assert net(torch.randn(1, k, 32, 32)).shape == (1, 1, 32, 32)


def test_loss():
    x = torch.randn(1, 1, 8, 8, 8, requires_grad=True)
    for y in (torch.zeros_like(x), torch.ones_like(x)):
        loss, parts = objective(x, y, "3d", 0.1)
        loss.backward()
        assert torch.isfinite(x.grad).all() and parts["balanced_links"].isfinite()


def test_metrics():
    x = np.zeros((8, 8, 8), np.uint8)
    a = measure(x, x)
    assert a["dice"] == 1 and summary([a])["micro_dice"] is None
    assert Settings().threshold == 0.6

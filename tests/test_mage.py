"""Standalone unit tests for MAGE linear contraction, cal_outer, and forward/backward."""
import pathlib
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.MAGE import MAGE, MAGE_Block


@pytest.mark.parametrize("device_name", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_mage_block_linear_contraction_and_cal_outer(device_name):
    torch.manual_seed(0)
    device = torch.device(device_name)
    blk = MAGE_Block(dim=16, expert_num=4, node_num=12, depth=1, model_dim=16, graph_gen_dim=8, topk=2).to(device)
    x = torch.randn(3, 12, 16, device=device, requires_grad=True)
    got, idx = blk(x, bias=0)

    # cal_outer must blend identity (outer2) with learned projection (outer1)
    outer = blk.cal_outer()
    assert not torch.allclose(outer, blk.outer2)

    # Reference 6-way einsum (identical formula)
    route, _ = blk.selector(x, 0)
    want = torch.einsum(
        "bik, e, ekid, ekdj, bjf, fc -> bic",
        route, blk.cal_coefficient(),
        torch.softmax(blk.E1, dim=-1),
        torch.softmax(blk.E2, dim=-1),
        x, outer,
    )
    torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)
    got.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert blk.outer1.grad is not None and blk.outer1.grad.abs().sum().item() > 0
    assert idx.shape == (3, 12, 2)


@pytest.mark.parametrize("device_name", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_mage_forward_backward_partial_batch(device_name):
    torch.manual_seed(1)
    device = torch.device(device_name)
    margs = SimpleNamespace(
        model_dim=16, recur_num=4, topk=2, node_num=10, feature_dim=1,
        second=0, minute=0, hour=24, day=0, week=0, weekday=7, month=0, quarter=0, year=0,
    )
    model = MAGE(margs, node_num=10, input_dim=3, output_dim=1, seq_len=6, horizon=4).to(device)
    x = torch.rand(3, 6, 10, 3, device=device)
    out, counts = model(x)
    assert out.shape == (3, 4, 10, 1)
    assert counts.shape == (3, 4)
    assert torch.isfinite(out).all()
    out.square().mean().backward()

    model.eval()
    eval_out = model(x)
    assert eval_out.shape == (3, 4, 10, 1)

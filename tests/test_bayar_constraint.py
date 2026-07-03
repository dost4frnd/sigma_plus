"""Tests for the constrained Bayar convolution and SRM front-end."""

import numpy as np
import torch

from sigma.preprocessing import BayarConv2d, SRMConv2d, SemanticSuppressor
from sigma.preprocessing.srm_filters import get_srm_kernels


def test_bayar_constraint_holds():
    b = BayarConv2d(in_channels=1, out_channels=6)
    w = b.constrained_weight()
    c = b.kernel_size // 2
    centre = w[:, :, c, c]
    neigh_sum = w.sum(dim=(2, 3)) - centre
    assert torch.allclose(centre, torch.full_like(centre, -1.0), atol=1e-5)
    assert torch.allclose(neigh_sum, torch.ones_like(neigh_sum), atol=1e-4)


def test_bayar_gradients_flow_to_free_param():
    b = BayarConv2d(1, 4)
    x = torch.randn(2, 1, 16, 16)
    b(x).pow(2).mean().backward()
    assert b.raw_weight.grad is not None
    assert torch.isfinite(b.raw_weight.grad).all()


def test_bayar_constraint_survives_optimizer_step():
    b = BayarConv2d(1, 4)
    opt = torch.optim.SGD(b.parameters(), lr=0.5)
    x = torch.randn(2, 1, 16, 16)
    for _ in range(3):
        opt.zero_grad()
        b(x).pow(2).mean().backward()
        opt.step()
    w = b.constrained_weight()
    c = b.kernel_size // 2
    assert torch.allclose(w[:, :, c, c], torch.full((4, 1), -1.0), atol=1e-5)


def test_srm_kernels_are_high_pass():
    bank = get_srm_kernels()
    sums = np.abs(bank.reshape(bank.shape[0], -1).sum(axis=1))
    assert (sums < 1e-5).all()   # every kernel is zero-sum => genuine high-pass


def test_srm_conv_is_fixed():
    s = SRMConv2d(num_filters=12)
    assert not s.weight.requires_grad
    out = s(torch.randn(2, 1, 32, 32))
    assert out.shape[1] == 12


def test_suppressor_channel_count():
    s = SemanticSuppressor(num_srm=30, num_bayar=4)
    assert s.out_channels == 34
    out = s(torch.randn(2, 1, 32, 32))
    assert out.shape[1] == 34

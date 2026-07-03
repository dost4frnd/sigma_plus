"""Tests that GSP moments match reference (population) definitions."""

import numpy as np
import torch

from sigma.models.pooling import GSPHead, _population_moments


def _ref_moments(x_np):
    """Reference population variance, skewness, excess kurtosis over last axis."""
    mean = x_np.mean(axis=-1, keepdims=True)
    c = x_np - mean
    var = (c ** 2).mean(axis=-1)
    std = np.sqrt(var + 1e-5)
    skew = (c ** 3).mean(axis=-1) / (std ** 3 + 1e-5)
    kurt = (c ** 4).mean(axis=-1) / (std ** 4 + 1e-5) - 3.0
    return var, skew, kurt


def test_population_moments_match_numpy():
    torch.manual_seed(0)
    f = torch.randn(2, 5, 64)                 # (B, C, N)
    var, skew, kurt = _population_moments(f, eps=1e-5, which=("var", "skew", "kurt"))
    rv, rs, rk = _ref_moments(f.numpy())
    assert np.allclose(var.numpy(), rv, atol=1e-4)
    assert np.allclose(skew.numpy(), rs, atol=1e-3)
    assert np.allclose(kurt.numpy(), rk, atol=1e-3)


def test_gsp_output_dim_scales_with_moments():
    dims = [16, 32, 64]
    assert GSPHead(moments=("var",)).out_dim(dims) == sum(dims)
    assert GSPHead(moments=("var", "skew")).out_dim(dims) == sum(dims) * 2
    assert GSPHead(moments=("var", "skew", "kurt")).out_dim(dims) == sum(dims) * 3


def test_gaussian_excess_kurtosis_near_zero():
    # A large Gaussian sample should have excess kurtosis close to 0.
    torch.manual_seed(1)
    f = torch.randn(1, 1, 200000)
    _, _, kurt = _population_moments(f, eps=1e-8, which=("var", "skew", "kurt"))
    assert abs(kurt.item()) < 0.1

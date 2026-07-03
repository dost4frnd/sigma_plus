"""Shape and integration tests for the SIGMA+ model."""

import torch

from sigma.models import SigmaPlus
from sigma.utils.logging_utils import count_parameters

BASE = dict(dim=16, num_stages=3, num_srm=12, num_bayar=4, d_state=8, force_fallback=True)


def _model(**kw):
    cfg = {**BASE, **kw}
    return SigmaPlus(cfg=cfg)


def test_forward_output_shape():
    m = _model(pooling="gsp_full")
    x = torch.randn(3, 1, 32, 32)
    out = m(x)
    assert out.shape == (3, 1)


def test_all_pooling_variants_build_and_run():
    expected_multiplier = {"gap": 1, "gsp_var": 1, "gsp_var_skew": 2,
                           "gsp_full": 3, "gsp_adaptive": 3}
    x = torch.randn(2, 1, 32, 32)
    for pooling, mult in expected_multiplier.items():
        m = _model(pooling=pooling)
        out = m(x)
        assert out.shape == (2, 1)
        # classifier_in must equal sum(stage_dims) * moment multiplier
        assert m.classifier_in == sum(m.stage_dims) * mult


def test_backward_produces_finite_grads():
    m = _model(pooling="gsp_full")
    x = torch.randn(2, 1, 32, 32)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        m(x), torch.zeros(2, 1))
    loss.backward()
    grads = [p.grad for p in m.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)


def test_logits_are_well_scaled():
    # Power-norm + descriptor LayerNorm should keep logits O(1) even for
    # raw [0,255]-scale inputs (regression test for the exploding-logit bug).
    m = _model(pooling="gsp_full")
    x = torch.rand(4, 1, 32, 32) * 255.0
    with torch.no_grad():
        out = m(x)
    assert out.abs().max().item() < 50.0


def test_weight_sharing_reduces_params():
    shared = _model(pooling="gsp_full", directions=4, share_weights=True)
    unshared = _model(pooling="gsp_full", directions=4, share_weights=False)
    assert count_parameters(unshared) > count_parameters(shared)


def test_two_vs_four_directions_both_run():
    x = torch.randn(2, 1, 32, 32)
    for d in (2, 4):
        m = _model(pooling="gsp_full", directions=d)
        assert m(x).shape == (2, 1)

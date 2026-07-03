"""Tests for the spatial-fix additions: mean-augmented GSP, the BN residual
amplifier, the shared-crop paired dataset, and the pair-constraint loss."""

import numpy as np
import torch
from PIL import Image

from sigma.data import PairedSteganalysisDataset
from sigma.losses import pair_loss
from sigma.models.pooling import GSPHead, build_pool
from sigma.models.sigma_plus import SigmaPlus
from sigma.preprocessing import ResidualAmplifier


# --- mean-augmented GSP ---------------------------------------------------------
def test_gsp_mean_adds_one_stat_per_channel():
    dims = [8, 16]
    plain = build_pool("gsp_full", dims)
    withmean = build_pool("gsp_full_mean", dims)
    # gsp_full = 3 stats/channel; gsp_full_mean = 4 (mean + var + skew + kurt).
    assert plain.out_dim(dims) == sum(dims) * 3
    assert withmean.out_dim(dims) == sum(dims) * 4


def test_gsp_mean_prepends_gap():
    torch.manual_seed(0)
    f = [torch.randn(2, 4, 6, 6)]
    head = GSPHead(moments=("var", "skew", "kurt"), include_mean=True)
    out = head(f)
    assert out.shape == (2, 4 * 4)
    # first C columns must equal the plain per-channel spatial mean (GAP).
    assert torch.allclose(out[:, :4], f[0].flatten(2).mean(dim=2), atol=1e-5)


def test_adaptive_mean_out_dim():
    dims = [8]
    assert build_pool("gsp_adaptive_mean", dims).out_dim(dims) == sum(dims) * 4


# --- residual amplifier ---------------------------------------------------------
def test_amplifier_shape_and_channels():
    amp = ResidualAmplifier(in_channels=34, channels=32, depth=3)
    x = torch.randn(2, 34, 32, 32)
    y = amp(x)
    assert y.shape == (2, 32, 32, 32)          # resolution preserved, channels remapped
    assert amp.out_channels == 32
    assert any(isinstance(m, torch.nn.BatchNorm2d) for m in amp.modules())


def test_model_wires_amplifier_into_classifier_dim():
    cfg = dict(dim=16, num_stages=2, num_srm=8, force_fallback=True,
               pooling="gsp_full_mean", amplifier=dict(enabled=True, channels=24, depth=2))
    m = SigmaPlus(cfg=cfg)
    assert m.amplifier is not None
    x = torch.randn(2, 1, 24, 24)
    assert m(x).shape == (2, 1)
    # amplifier off => path still valid and classifier dim recomputed.
    m2 = SigmaPlus(cfg={**cfg, "amplifier": dict(enabled=False)})
    assert m2.amplifier is None
    assert m2(x).shape == (2, 1)


# --- paired dataset -------------------------------------------------------------
def test_paired_dataset_shared_crop(tmp_path):
    cover_dir = tmp_path / "cover"
    stego_dir = tmp_path / "stego"
    cover_dir.mkdir(); stego_dir.mkdir()
    rng = np.random.RandomState(0)
    for stem in ("1", "2", "3"):
        cov = rng.randint(0, 255, (40, 40), dtype=np.uint8)
        ste = cov.astype(np.int16)
        ste[::3, ::3] += 1                     # a known, deterministic "embedding"
        ste = np.clip(ste, 0, 255).astype(np.uint8)
        Image.fromarray(cov, "L").save(cover_dir / f"{stem}.png")
        Image.fromarray(ste, "L").save(stego_dir / f"{stem}.png")

    ds = PairedSteganalysisDataset(str(cover_dir), str(stego_dir), crop_size=32, train=True)
    assert len(ds) == 3
    assert sorted(ds.get_identities()) == ["1", "2", "3"]
    images, labels = ds[0]
    assert images.shape == (2, 1, 32, 32)
    assert labels.tolist() == [[0.0], [1.0]]
    # Shared crop+aug: cover and stego crops must differ ONLY by the embedding,
    # i.e. the per-pixel difference is in {0, 1} everywhere (never a content shift).
    diff = (images[1] - images[0]).abs()
    assert torch.all((diff == 0) | (diff == 1))
    assert diff.sum() > 0                       # the embedding is actually present


# --- pair loss ------------------------------------------------------------------
def test_pair_loss_rewards_correct_ranking():
    # stego logits above cover logits => low loss; reversed => high loss.
    cover = torch.full((8,), -2.0)
    stego = torch.full((8,), 2.0)
    good = pair_loss(cover, stego, anchor_weight=0.3)
    bad = pair_loss(stego, cover, anchor_weight=0.3)
    assert good < bad
    assert good.item() >= 0.0


def test_pair_loss_gradients_flow():
    cover = torch.zeros(4, requires_grad=True)
    stego = torch.zeros(4, requires_grad=True)
    loss = pair_loss(cover, stego, anchor_weight=0.3)
    loss.backward()
    assert cover.grad is not None and stego.grad is not None
    assert torch.isfinite(cover.grad).all() and torch.isfinite(stego.grad).all()

"""SIGMA+ network assembly (Phases 1-4).

Wires the semantic suppressor, multi-scale Mamba backbone, a configurable pooling
head (GAP / GSP variants / adaptive fusion), and a lightweight MLP classifier.

The classifier input dimension is computed from the backbone's ``stage_dims`` and
the pooling head's ``out_dim`` — no hand-maintained magic constants. This is what
replaces the prototype's "uncomment one of four variants and match the number by
hand" ablation mechanism: the ablation is now selected by a single config field.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn

from ..preprocessing import ResidualAmplifier, SemanticSuppressor
from .backbone import MambaBackbone
from .pooling import build_pool


class SigmaPlus(nn.Module):
    def __init__(self, cfg: Optional[Dict] = None, **overrides):
        super().__init__()
        cfg = dict(cfg or {})
        cfg.update(overrides)

        # --- config with defaults ---
        in_channels = cfg.get("in_channels", 1)
        num_srm = cfg.get("num_srm", 30)
        num_bayar = cfg.get("num_bayar", 4)
        use_srm = cfg.get("use_srm", True)
        use_bayar = cfg.get("use_bayar", True)

        dim = cfg.get("dim", 64)
        num_stages = cfg.get("num_stages", 4)
        d_state = cfg.get("d_state", 16)
        d_conv = cfg.get("d_conv", 4)
        expand = cfg.get("expand", 2)
        directions = cfg.get("directions", 4)
        share_weights = cfg.get("share_weights", True)
        widen = cfg.get("widen", False)
        drop_backbone = cfg.get("drop_backbone", 0.0)
        force_fallback = cfg.get("force_fallback", False)

        pooling = cfg.get("pooling", "gsp_full")
        classifier_hidden = cfg.get("classifier_hidden", 256)
        classifier_drop = cfg.get("classifier_drop", 0.4)
        eps = cfg.get("moment_eps", 1e-5)

        amp_cfg = cfg.get("amplifier", {}) or {}
        if hasattr(amp_cfg, "to_dict"):
            amp_cfg = amp_cfg.to_dict()
        amp_enabled = amp_cfg.get("enabled", False)
        amp_channels = amp_cfg.get("channels", 32)
        amp_depth = amp_cfg.get("depth", 4)

        # --- Phase 1 ---
        self.suppressor = SemanticSuppressor(
            in_channels=in_channels, num_srm=num_srm, num_bayar=num_bayar,
            use_srm=use_srm, use_bayar=use_bayar,
        )

        # --- Phase 1.5 (optional): BN-whitened residual amplifier ---
        # Conditions the suppressor residual (whitens content, learns to amplify
        # the embedding-correlated component) so the weak stego signal survives the
        # global backbone + statistical pooling. See preprocessing/amplifier.py.
        if amp_enabled:
            self.amplifier = ResidualAmplifier(
                in_channels=self.suppressor.out_channels,
                channels=amp_channels, depth=amp_depth,
            )
            backbone_in = self.amplifier.out_channels
        else:
            self.amplifier = None
            backbone_in = self.suppressor.out_channels

        # --- Phase 2 ---
        self.backbone = MambaBackbone(
            in_channels=backbone_in, dim=dim, num_stages=num_stages,
            d_state=d_state, d_conv=d_conv, expand=expand, directions=directions,
            share_weights=share_weights, widen=widen, drop=drop_backbone,
            force_fallback=force_fallback,
        )
        self.stage_dims: List[int] = self.backbone.stage_dims

        # --- Phase 3 ---
        self.pool = build_pool(pooling, self.stage_dims, eps=eps)
        classifier_in = self.pool.out_dim(self.stage_dims)

        # Normalise the pooled descriptor before the classifier. Combined with the
        # signed-sqrt power normalisation inside the GSP head, this keeps the
        # logit scale well-conditioned regardless of input intensity range, which
        # is what prevents the higher-order moments from driving logits to
        # extreme values.
        self.descriptor_norm = nn.LayerNorm(classifier_in)

        # --- Phase 4 ---
        self.classifier = nn.Sequential(
            nn.Linear(classifier_in, classifier_hidden),
            nn.GELU(),
            nn.Dropout(classifier_drop),
            nn.Linear(classifier_hidden, 1),          # single logit (BCEWithLogitsLoss)
        )
        self.classifier_in = classifier_in

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.suppressor(x)
        if self.amplifier is not None:
            x = self.amplifier(x)
        features = self.backbone(x)
        stats = self.pool(features)
        stats = self.descriptor_norm(stats)
        return self.classifier(stats)                 # (B, 1) logits

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(x)).squeeze(-1)


def build_model(cfg: Dict) -> SigmaPlus:
    """Build a ``SigmaPlus`` from a (possibly nested) config's ``model`` section."""
    model_cfg = cfg.get("model", cfg)
    if hasattr(model_cfg, "to_dict"):
        model_cfg = model_cfg.to_dict()
    return SigmaPlus(cfg=dict(model_cfg))

"""Diagnose the AMP/fp16 NaN in SIGMA+.

Two probes:
  (A) Single fp16-autocast forward on raw-[0,255]-scale input, with forward
      hooks that report the magnitude of every submodule output and flag the
      FIRST module whose output contains inf/nan.
  (B) Overfit probe: 16 fixed images, lr=1e-3, AMP on, ~60 steps. Logs per-step
      loss, whether logits/loss/grads are finite, and the GradScaler scale.

Run:  python scripts/diag_amp_nan.py
"""
from __future__ import annotations

import torch
import torch.nn as nn

from sigma.models.sigma_plus import build_model
from sigma.utils.config import load_config
from sigma.utils.seed import seed_everything


def build(device):
    cfg = load_config("configs/default.yaml")
    model = build_model(cfg).to(device)
    return cfg, model


def probe_forward(device):
    print("=" * 70)
    print("PROBE A: single fp16-autocast forward, per-module magnitude + nan/inf")
    print("=" * 70)
    seed_everything(42)
    cfg, model = build(device)
    model.eval()
    # Raw [0,255]-scale grayscale input, like the real dataset default.
    x = torch.randint(0, 256, (4, 1, 256, 256), device=device).float()

    first_bad = {"name": None}
    logs = []

    def hook(name):
        def _h(mod, inp, out):
            t = out[0] if isinstance(out, (tuple, list)) else out
            if not torch.is_tensor(t):
                return
            tf = t.float()
            finite = torch.isfinite(tf).all().item()
            amax = tf.abs().max().item() if tf.numel() else 0.0
            logs.append((name, type(mod).__name__, amax, finite))
            if not finite and first_bad["name"] is None:
                first_bad["name"] = name
        return _h

    handles = []
    for name, mod in model.named_modules():
        if name and len(list(mod.children())) == 0:  # leaf modules only
            handles.append(mod.register_forward_hook(hook(name)))

    with torch.no_grad(), torch.amp.autocast("cuda", enabled=True):
        logits = model(x)

    for h in handles:
        h.remove()

    print(f"logits finite={torch.isfinite(logits).all().item()} "
          f"amax={logits.float().abs().max().item():.3e}")
    print(f"FIRST module with non-finite output: {first_bad['name']}")
    print("\nTop-15 modules by output magnitude (|max|):")
    for name, cls, amax, finite in sorted(logs, key=lambda r: -r[2])[:15]:
        flag = "" if finite else "  <-- NON-FINITE"
        print(f"  {amax:12.3e}  {cls:24s} {name}{flag}")


def probe_overfit(device):
    print("\n" + "=" * 70)
    print("PROBE B: overfit 16 imgs, lr=1e-3, AMP on, 60 steps")
    print("=" * 70)
    seed_everything(42)
    cfg, model = build(device)
    model.train()
    x = torch.randint(0, 256, (16, 1, 256, 256), device=device).float()
    y = torch.zeros(16, 1, device=device)
    y[::2] = 1.0
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    crit = nn.BCEWithLogitsLoss()

    for step in range(60):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=True):
            logits = model(x)
            loss = crit(logits, y)
        scaler.scale(loss).backward()
        # inspect grads before step
        gmax = 0.0
        gfinite = True
        for p in model.parameters():
            if p.grad is not None:
                gmax = max(gmax, p.grad.float().abs().max().item())
                if not torch.isfinite(p.grad).all():
                    gfinite = False
        scaler.step(opt)
        scaler.update()
        lg_finite = torch.isfinite(logits).all().item()
        if step < 5 or step % 5 == 0 or not (lg_finite and gfinite):
            print(f"step {step:3d}  loss={loss.item():.5f}  logits_finite={lg_finite}  "
                  f"grad_finite={gfinite}  gmax={gmax:.2e}  scale={scaler.get_scale():.0f}")
        if not lg_finite:
            print(f"  -> logits went non-finite at step {step}; stopping")
            break


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, "| cuda:", torch.cuda.is_available())
    probe_forward(device)
    probe_overfit(device)

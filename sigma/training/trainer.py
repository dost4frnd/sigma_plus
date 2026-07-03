"""Training loop.

Improvements over the prototype:
* Modern ``torch.amp`` API (the prototype used the deprecated
  ``torch.cuda.amp.*``), gated so it is a no-op on CPU.
* Gradient accumulation that always flushes a trailing partial group (the
  prototype could skip the final ``optimizer.step`` when the batch count was not
  divisible by the accumulation factor).
* Cosine LR schedule with warmup and optional early stopping on validation P_E.
* Best-checkpoint tracking by validation metric rather than saving every epoch.
* Deterministic dataloaders (seeded generator + worker init).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from ..losses import build_loss, pair_loss
from ..utils.logging_utils import get_logger
from ..utils.metrics import compute_metrics
from ..utils.seed import make_generator, seed_worker

logger = get_logger("sigma.train")


@dataclass
class TrainState:
    epoch: int
    best_metric: float
    best_epoch: int


def _make_loader(dataset: Dataset, indices, batch_size: int, shuffle: bool,
                 num_workers: int, seed: int) -> DataLoader:
    subset = Subset(dataset, indices)
    kwargs = dict(batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                  drop_last=False, pin_memory=False)
    if num_workers > 0:
        kwargs.update(worker_init_fn=seed_worker, generator=make_generator(seed))
    return DataLoader(subset, **kwargs)


def _cosine_warmup_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * base_lr * (1.0 + math.cos(math.pi * min(1.0, progress)))


@torch.no_grad()
def evaluate_loader(model, loader, device) -> Dict[str, object]:
    model.eval()
    scores, targets = [], []
    for images, labels in loader:
        images = images.to(device)
        logits = model(images)
        probs = torch.sigmoid(logits).squeeze(-1)
        scores.append(probs.detach().cpu().numpy())
        targets.append(labels.squeeze(-1).cpu().numpy())
    y_score = np.concatenate(scores)
    y_true = np.concatenate(targets)
    return compute_metrics(y_true, y_score).to_dict()


def train_model(
    model: torch.nn.Module,
    dataset: Dataset,
    splits: Dict[str, list],
    cfg: Dict,
    device: torch.device,
    output_dir: str | Path,
    eval_dataset: Optional[Dataset] = None,
    paired_train_dataset: Optional[Dataset] = None,
) -> Dict[str, object]:
    """Train ``model`` and return a run summary dict (also written to disk).

    ``eval_dataset``, if given, is a deterministic (eval-transform) view of the
    same underlying data used for the per-epoch validation loader. Without it,
    validation would see the training transforms (random crop + augmentation),
    making the best-checkpoint selection and early stopping non-deterministic.

    ``paired_train_dataset``, if given, switches *training* to pair-constraint
    mode: each item is a matched (cover, stego) shared-crop pair, and the loss is
    ``losses.pair_loss`` instead of per-sample BCE. Validation/eval stay unpaired
    and deterministic (they use ``eval_dataset`` exactly as before), so metrics
    and checkpoint selection are unchanged.
    """
    output_dir = Path(output_dir)
    (output_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    train_cfg = cfg.get("train", {})
    if hasattr(train_cfg, "to_dict"):
        train_cfg = train_cfg.to_dict()
    epochs = int(train_cfg.get("epochs", 50))
    batch_size = int(train_cfg.get("batch_size", 16))
    accum = int(train_cfg.get("accum_steps", 1))
    lr = float(train_cfg.get("lr", 1e-4))
    weight_decay = float(train_cfg.get("weight_decay", 0.05))
    num_workers = int(train_cfg.get("num_workers", 4))
    warmup_frac = float(train_cfg.get("warmup_frac", 0.05))
    use_amp = bool(train_cfg.get("amp", True)) and device.type == "cuda"
    patience = int(train_cfg.get("early_stop_patience", 0))   # 0 disables
    seed = int(cfg.get("seed", 42))
    grad_clip = float(train_cfg.get("grad_clip", 0.0))
    pair_anchor = float(train_cfg.get("pair_anchor", 0.3))

    loss_cfg = cfg.get("loss", {"name": "bce"})
    if hasattr(loss_cfg, "to_dict"):
        loss_cfg = loss_cfg.to_dict()
    criterion = build_loss(**{**loss_cfg}).to(device)

    paired = paired_train_dataset is not None
    if paired:
        logger.info("pair-constraint training: %d matched pairs, anchor=%.2f",
                    len(paired_train_dataset), pair_anchor)
        train_loader = _make_loader(paired_train_dataset, list(range(len(paired_train_dataset))),
                                    batch_size, True, num_workers, seed)
    else:
        train_loader = _make_loader(dataset, splits["train"], batch_size, True, num_workers, seed)
    val_indices = splits.get("val") or splits.get("test")
    val_loader = _make_loader(eval_dataset if eval_dataset is not None else dataset,
                              val_indices, batch_size, False, num_workers, seed)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    steps_per_epoch = max(1, math.ceil(len(train_loader) / accum))
    total_steps = steps_per_epoch * epochs
    warmup_steps = int(warmup_frac * total_steps)

    state = TrainState(epoch=0, best_metric=float("inf"), best_epoch=-1)
    history = []
    global_step = 0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running = 0.0
        n_batches = len(train_loader)

        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                if paired:
                    # images: (P, 2, C, H, W) -> (2P, C, H, W); index 0=cover,1=stego
                    imgs = images.reshape(-1, *images.shape[2:])
                    logits = model(imgs)
                    loss = pair_loss(logits[0::2], logits[1::2], pair_anchor) / accum
                else:
                    logits = model(images)
                    loss = criterion(logits, labels) / accum
            scaler.scale(loss).backward()
            running += loss.item() * accum

            is_accum_step = ((i + 1) % accum == 0)
            is_last_batch = (i + 1 == n_batches)
            if is_accum_step or is_last_batch:      # flush trailing partial group
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                # apply LR schedule at each optimizer step
                cur_lr = _cosine_warmup_lr(global_step, total_steps, warmup_steps, lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

        val_metrics = evaluate_loader(model, val_loader, device)
        val_pe = val_metrics.get("pe_min", float("nan"))
        train_loss = running / max(1, n_batches)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, **val_metrics})
        logger.info(
            "epoch %d/%d  loss=%.4f  val_acc=%.2f%%  val_P_E=%.4f  val_AUC=%.4f",
            epoch + 1, epochs, train_loss,
            100 * val_metrics.get("accuracy", float("nan")),
            val_pe, val_metrics.get("roc_auc", float("nan")),
        )

        # checkpoint best-by-val-P_E (lower is better)
        improved = np.isfinite(val_pe) and val_pe < state.best_metric
        if improved:
            state.best_metric = val_pe
            state.best_epoch = epoch + 1
            torch.save({"model": model.state_dict(), "epoch": epoch + 1,
                        "val_metrics": val_metrics, "config": cfg if isinstance(cfg, dict) else dict(cfg)},
                       output_dir / "checkpoints" / "best.pt")
        torch.save({"model": model.state_dict(), "epoch": epoch + 1},
                   output_dir / "checkpoints" / "last.pt")

        if patience > 0 and (epoch + 1 - state.best_epoch) >= patience and state.best_epoch > 0:
            logger.info("early stopping at epoch %d (no val improvement for %d epochs)",
                        epoch + 1, patience)
            break

    summary = {
        "best_epoch": state.best_epoch,
        "best_val_pe": state.best_metric,
        "history": history,
        "amp": use_amp,
    }
    with open(output_dir / "train_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary

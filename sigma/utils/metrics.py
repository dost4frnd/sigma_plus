"""Steganalysis evaluation metrics.

Implements the metrics named in the deliverable: accuracy, precision, recall,
F1, ROC-AUC, PR-AUC, and the field-standard minimum average detection error

    P_E = 0.5 * (P_FA + P_MD)

where P_FA is the false-alarm rate (cover classified as stego) and P_MD is the
missed-detection rate (stego classified as cover). We report P_E at the 0.5
threshold *and* the minimum P_E over all thresholds, because the steganalysis
literature usually means the latter by "P_E".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


@dataclass
class MetricResult:
    """Container for a full evaluation, JSON-serialisable via ``to_dict``."""

    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    pr_auc: float
    pe_half: float          # P_E at threshold 0.5
    pe_min: float           # minimum P_E over thresholds
    pe_min_threshold: float
    confusion: List[List[int]] = field(default_factory=list)
    roc: Dict[str, List[float]] = field(default_factory=dict)
    pr: Dict[str, List[float]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "roc_auc": self.roc_auc,
            "pr_auc": self.pr_auc,
            "pe_half": self.pe_half,
            "pe_min": self.pe_min,
            "pe_min_threshold": self.pe_min_threshold,
            "confusion": self.confusion,
        }

    def summary(self) -> str:
        return (
            f"acc={self.accuracy*100:.2f}%  P_E(min)={self.pe_min:.4f}  "
            f"AUC={self.roc_auc:.4f}  F1={self.f1:.4f}"
        )


def detection_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """P_E = 0.5 * (P_FA + P_MD) at the given hard predictions."""
    y_true = np.asarray(y_true).astype(int).ravel()
    y_pred = np.asarray(y_pred).astype(int).ravel()
    n_cover = int((y_true == 0).sum())
    n_stego = int((y_true == 1).sum())
    if n_cover == 0 or n_stego == 0:
        return float("nan")
    p_fa = float(((y_pred == 1) & (y_true == 0)).sum()) / n_cover
    p_md = float(((y_pred == 0) & (y_true == 1)).sum()) / n_stego
    return 0.5 * (p_fa + p_md)


def min_detection_error(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[float, float]:
    """Minimum P_E over all decision thresholds, and the threshold achieving it.

    Uses the ROC curve: at each threshold, P_FA = fpr and P_MD = 1 - tpr, so
    P_E = 0.5 * (fpr + (1 - tpr)).
    """
    y_true = np.asarray(y_true).astype(int).ravel()
    y_score = np.asarray(y_score).astype(float).ravel()
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    pe = 0.5 * (fpr + (1.0 - tpr))
    idx = int(np.argmin(pe))
    return float(pe[idx]), float(thresholds[idx])


def compute_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
    with_curves: bool = True,
) -> MetricResult:
    """Compute the full metric bundle from labels and predicted stego-probabilities."""
    y_true = np.asarray(y_true).astype(int).ravel()
    y_score = np.asarray(y_score).astype(float).ravel()
    y_pred = (y_score >= threshold).astype(int)

    # roc_auc / pr_auc require both classes to be present.
    both_classes = len(np.unique(y_true)) == 2
    roc_auc_val = float(roc_auc_score(y_true, y_score)) if both_classes else float("nan")

    if both_classes:
        prec_curve, rec_curve, _ = precision_recall_curve(y_true, y_score)
        pr_auc_val = float(auc(rec_curve, prec_curve))
        fpr, tpr, _ = roc_curve(y_true, y_score)
        pe_min, pe_thr = min_detection_error(y_true, y_score)
    else:
        prec_curve, rec_curve = np.array([]), np.array([])
        fpr, tpr = np.array([]), np.array([])
        pr_auc_val = float("nan")
        pe_min, pe_thr = float("nan"), float("nan")

    result = MetricResult(
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        roc_auc=roc_auc_val,
        pr_auc=pr_auc_val,
        pe_half=detection_error(y_true, y_pred),
        pe_min=pe_min,
        pe_min_threshold=pe_thr,
        confusion=confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    )

    if with_curves and both_classes:
        result.roc = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
        result.pr = {"recall": rec_curve.tolist(), "precision": prec_curve.tolist()}

    return result

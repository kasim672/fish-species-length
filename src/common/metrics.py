"""Classification metrics with bootstrap confidence intervals.

All functions take integer label arrays. ``num_classes`` fixes the label set so that
classes absent from a test set are handled explicitly.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

import numpy as np


def confusion_matrix(y_true, y_pred, num_classes: int) -> np.ndarray:
    """Rows are true classes, columns are predicted classes (same as scikit-learn)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if y_true.size and (min(y_true.min(), y_pred.min()) < 0 or max(y_true.max(), y_pred.max()) >= num_classes):
        raise ValueError("labels outside [0, num_classes)")
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def top1_accuracy(y_true, y_pred) -> float:
    y_true = np.asarray(y_true)
    if y_true.size == 0:
        return float("nan")
    return float((y_true == np.asarray(y_pred)).mean())


def per_class_recall(y_true, y_pred, num_classes: int) -> np.ndarray:
    """Recall per class; NaN for classes with no test images."""
    cm = confusion_matrix(y_true, y_pred, num_classes)
    support = cm.sum(axis=1).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(support > 0, np.diag(cm) / support, np.nan)


def macro_f1(y_true, y_pred, num_classes: int, present_only: bool = True) -> float:
    """Macro F1. F1 of a class with zero precision and recall is 0.

    present_only=True averages over classes that occur in y_true or y_pred, which matches
    scikit-learn's default ``f1_score(average='macro')``. False averages over all num_classes.
    """
    cm = confusion_matrix(y_true, y_pred, num_classes).astype(float)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.where(denom > 0, denom, 1), 0.0)
    if present_only:
        mask = denom > 0
        return float(f1[mask].mean()) if mask.any() else float("nan")
    return float(f1.mean())


def classification_report(y_true, y_pred, num_classes: int) -> Dict:
    return {
        "top1": top1_accuracy(y_true, y_pred),
        "macro_f1": macro_f1(y_true, y_pred, num_classes),
        "per_class_recall": per_class_recall(y_true, y_pred, num_classes).tolist(),
        "n": int(np.asarray(y_true).size),
    }


def bootstrap_ci(y_true, y_pred, num_classes: int,
                 metric: Callable[[np.ndarray, np.ndarray, int], float] = lambda t, p, c: top1_accuracy(t, p),
                 n_boot: int = 1000, alpha: float = 0.05, seed: int = 0) -> Tuple[float, float, float]:
    """Percentile bootstrap over test images. Returns (point estimate, low, high)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    n = y_true.size
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        stats[b] = metric(y_true[idx], y_pred[idx], num_classes)
    lo, hi = np.nanpercentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(metric(y_true, y_pred, num_classes)), float(lo), float(hi)


def summarize_with_ci(y_true, y_pred, num_classes: int, n_boot: int = 1000, seed: int = 0) -> Dict:
    """Top-1 and macro-F1 with 95% bootstrap CIs, plus per-class recall and confusion matrix."""
    acc, a_lo, a_hi = bootstrap_ci(y_true, y_pred, num_classes, lambda t, p, c: top1_accuracy(t, p), n_boot, seed=seed)
    f1, f_lo, f_hi = bootstrap_ci(y_true, y_pred, num_classes, macro_f1, n_boot, seed=seed)
    return {
        "top1": acc, "top1_ci95": [a_lo, a_hi],
        "macro_f1": f1, "macro_f1_ci95": [f_lo, f_hi],
        "per_class_recall": per_class_recall(y_true, y_pred, num_classes).tolist(),
        "confusion_matrix": confusion_matrix(y_true, y_pred, num_classes).tolist(),
        "n": int(np.asarray(y_true).size),
    }


def accuracy_drop(clean_acc: float, perturbed_acc: float) -> float:
    """Absolute drop in top-1 accuracy (percentage points as a fraction; positive = worse)."""
    return float(clean_acc - perturbed_acc)

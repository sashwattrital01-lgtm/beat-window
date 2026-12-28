"""Pure-NumPy evaluation metrics for multiclass and binary abnormal beat detection."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from engine.constants import CLASS_NAMES, CLASSES


def safe_pct(num: float, den: float, digits: int = 2) -> float | None:
    """Return 0-100 percentage rounded to `digits`, or None when denominator is zero."""
    if den <= 0:
        return None
    val = 100.0 * float(num) / float(den)
    if not math.isfinite(val):
        return None
    return round(val, digits)


def round_finite(val: float | None, digits: int = 4) -> float | None:
    """Return rounded finite float or None."""
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), digits)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 4) -> np.ndarray:
    """Compute integer confusion matrix [true_idx, pred_idx]."""
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    if len(y_true) == 0:
        return cm
    idx = y_true.astype(np.int64) * n_classes + y_pred.astype(np.int64)
    counts = np.bincount(idx, minlength=n_classes * n_classes)
    return counts.reshape((n_classes, n_classes))


def multiclass_report(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Compute per-class precision, recall, F1, support, and macro-F1 over present classes."""
    n_classes = len(CLASSES)
    cm = confusion_matrix(y_true, y_pred, n_classes=n_classes)
    per_class: list[dict[str, Any]] = []
    f1_present: list[float] = []
    recall_present: list[float] = []

    for i, code in enumerate(CLASSES):
        tp = int(cm[i, i])
        support = int(np.sum(cm[i, :]))
        pred_total = int(np.sum(cm[:, i]))
        recall = safe_pct(tp, support, 2)
        precision = safe_pct(tp, pred_total, 2)
        f1 = safe_pct(2 * tp, support + pred_total, 2)
        if support > 0 and f1 is not None:
            f1_present.append(f1)
        if support > 0 and recall is not None:
            recall_present.append(recall)
        per_class.append(
            {
                "class_code": code,
                "class_name": CLASS_NAMES[code],
                "support": support,
                "predicted": pred_total,
                "tp": tp,
                "recall_pct": recall,
                "precision_pct": precision,
                "f1_pct": f1,
            }
        )

    total = int(np.sum(cm))
    correct = int(np.trace(cm))
    macro_f1 = round(sum(f1_present) / len(f1_present), 2) if f1_present else None
    macro_recall = round(sum(recall_present) / len(recall_present), 2) if recall_present else None
    return {
        "total": total,
        "accuracy_pct": safe_pct(correct, total, 2),
        "macro_f1_pct": macro_f1,
        "macro_recall_pct": macro_recall,
        "classes_present": len(f1_present),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def binary_auroc(y_bin: np.ndarray, scores: np.ndarray) -> float | None:
    """Exact Mann-Whitney AUROC with average-rank tie handling."""
    y = y_bin.astype(np.int64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return None
    s = scores.astype(np.float64)
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    n = len(sorted_s)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0  # 1-indexed average rank
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = float(np.sum(ranks[y == 1]))
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return round_finite(auc, 4)


def binary_average_precision(y_bin: np.ndarray, scores: np.ndarray) -> float | None:
    """Exact step-wise Average Precision (PR-AUC) over descending score order."""
    y = y_bin.astype(np.int64)
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        return None
    order = np.argsort(-scores.astype(np.float64), kind="mergesort")
    y_sorted = y[order]
    tp_cum = np.cumsum(y_sorted)
    ranks = np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    precisions = tp_cum / ranks
    ap = float(np.sum(precisions[y_sorted == 1])) / float(n_pos)
    return round_finite(ap, 4)


def brier_score(y_bin: np.ndarray, probs: np.ndarray) -> float | None:
    """Mean squared probability error for binary abnormal detection."""
    if len(y_bin) == 0:
        return None
    diff = probs.astype(np.float64) - y_bin.astype(np.float64)
    return round_finite(float(np.mean(diff * diff)), 4)


def binary_abnormal_metrics(
    y_true_idx: np.ndarray,
    probs: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute binary abnormal (class != N) detection metrics at threshold on 1 - P(N)."""
    y_bin = (y_true_idx != 0).astype(np.int64)
    if len(y_bin) == 0:
        return {
            "total": 0,
            "positives": 0,
            "negatives": 0,
            "tp": 0,
            "fp": 0,
            "tn": 0,
            "fn": 0,
            "threshold": round(threshold, 2),
            "sensitivity_pct": None,
            "specificity_pct": None,
            "precision_pct": None,
            "f1_pct": None,
            "false_alarm_rate_pct": None,
            "flagged_rate_pct": None,
            "abnormal_prevalence_pct": None,
            "auroc": None,
            "pr_auc": None,
            "brier": None,
        }
    p_abn = np.clip(1.0 - probs[:, 0], 0.0, 1.0)
    pred_abn = (p_abn >= threshold).astype(np.int64)
    tp = int(np.sum((y_bin == 1) & (pred_abn == 1)))
    fp = int(np.sum((y_bin == 0) & (pred_abn == 1)))
    tn = int(np.sum((y_bin == 0) & (pred_abn == 0)))
    fn = int(np.sum((y_bin == 1) & (pred_abn == 0)))
    total = len(y_bin)
    pos = tp + fn
    neg = tn + fp
    return {
        "total": total,
        "positives": pos,
        "negatives": neg,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "threshold": round(threshold, 2),
        "sensitivity_pct": safe_pct(tp, pos, 2),
        "specificity_pct": safe_pct(tn, neg, 2),
        "precision_pct": safe_pct(tp, tp + fp, 2),
        "f1_pct": safe_pct(2 * tp, 2 * tp + fp + fn, 2),
        "false_alarm_rate_pct": safe_pct(fp, neg, 2),
        "flagged_rate_pct": safe_pct(tp + fp, total, 2),
        "abnormal_prevalence_pct": safe_pct(pos, total, 2),
        "auroc": binary_auroc(y_bin, p_abn),
        "pr_auc": binary_average_precision(y_bin, p_abn),
        "brier": brier_score(y_bin, p_abn),
    }


def predict_with_abnormal_threshold(probs: np.ndarray, threshold: float) -> np.ndarray:
    """Assign class labels consistent with binary abnormal threshold on 1 - P(N).

    If 1 - P(N) >= threshold, pick the highest-probability abnormal class (S, V, or F);
    otherwise predict Normal (N). At threshold = 0.5 this aligns abnormal flagging
    exactly with the displayed 4-class confusion matrix.
    """
    if len(probs) == 0:
        return np.zeros((0,), dtype=np.int64)
    p_abn = 1.0 - probs[:, 0]
    best_abn = 1 + np.argmax(probs[:, 1:], axis=1)
    return np.where(p_abn >= threshold, best_abn, 0).astype(np.int64)

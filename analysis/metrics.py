"""Classification metrics. Convention: the POSITIVE class is "fake" (label 1); "real" is label 0.

Precision = of the images the model called fake, how many really were fake.
Recall     = of the really-fake images, how many the model caught.
Specificity = of the really-real images, how many the model correctly left alone (1 - false positive rate).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

from config.settings import SETTINGS


def compute_metrics(y_true, p_fake, threshold: float = 0.5) -> dict:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(p_fake, dtype=float)
    if len(y) == 0 or len(y) != len(p):
        raise ValueError("Need equal, non-zero numbers of labels and scores.")
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    div = lambda a, b: (a / b) if b else None
    precision, recall = div(tp, tp + fp), div(tp, tp + fn)
    f1 = div(2 * precision * recall, precision + recall) if precision is not None and recall is not None else None
    auc = float(roc_auc_score(y, p)) if len(set(y.tolist())) == 2 else None
    return {
        "n": int(len(y)), "n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum()), "threshold": float(threshold),
        "accuracy": (tp + tn) / len(y), "precision": precision, "recall": recall, "f1": f1,
        "specificity": div(tn, tn + fp), "false_positive_rate": div(fp, fp + tn), "roc_auc": auc,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def band_coverage(y_true, p_fake, low: float | None = None, high: float | None = None) -> dict:
    """How the provisional Real/Inconclusive/Fake bands behave: share left inconclusive, accuracy on the rest."""
    lo = SETTINGS.uncertain_low if low is None else low
    hi = SETTINGS.uncertain_high if high is None else high
    y, p = np.asarray(y_true, dtype=int), np.asarray(p_fake, dtype=float)
    decided = (p <= lo) | (p >= hi)
    acc = float(((p[decided] >= hi).astype(int) == y[decided]).mean()) if decided.any() else None
    return {"low": lo, "high": hi, "share_inconclusive": float((~decided).mean()), "accuracy_on_decided": acc,
            "n_decided": int(decided.sum())}


def youden_threshold(y_true, p_fake) -> float:
    """Threshold maximising (recall + specificity - 1). Use ONLY on a validation split, never on the test split.

    Candidates are the MIDPOINTS between neighbouring validation scores, not the scores themselves: a threshold
    sitting exactly on one validation sample is fitted to that sample and generalises worse. Ties go to the
    candidate closest to 0.5.
    """
    y, p = np.asarray(y_true, dtype=int), np.asarray(p_fake, dtype=float)
    if len(set(y.tolist())) < 2:
        raise ValueError("Validation split needs both real and fake examples to pick a threshold.")
    uniq = np.unique(p)
    candidates = (uniq[:-1] + uniq[1:]) / 2 if len(uniq) > 1 else uniq
    best_t, best_j = 0.5, -2.0
    for t in candidates:
        pred = (p >= t).astype(int)
        tp, fn = ((pred == 1) & (y == 1)).sum(), ((pred == 0) & (y == 1)).sum()
        tn, fp = ((pred == 0) & (y == 0)).sum(), ((pred == 1) & (y == 0)).sum()
        j = tp / max(tp + fn, 1) + tn / max(tn + fp, 1) - 1
        if j > best_j + 1e-12 or (abs(j - best_j) <= 1e-12 and abs(t - 0.5) < abs(best_t - 0.5)):
            best_t, best_j = float(t), float(j)
    return best_t


def check_no_leakage(manifest: pd.DataFrame) -> None:
    """Every `group` (e.g. one source video or one person) must live in exactly one split."""
    if "split" not in manifest or "group" not in manifest:
        return
    spread = manifest.groupby("group")["split"].nunique()
    bad = spread[spread > 1].index.tolist()
    if bad:
        raise ValueError(f"Data leakage: {len(bad)} group(s) appear in more than one split, e.g. {bad[:3]}")

"""Decision thresholds, the prediction rule and metrics (CLAUDE.md §8, §13).

The model outputs one probability per label. A label is "on" when its probability is at least
that label's threshold. Thresholds are tuned on **val** only, one per label, to maximise F1.

Prediction rule: if any issue label is on, ``normal`` is off; if no issue is on, the image is
``normal`` (whatever the normal probability says).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import f1_score, precision_recall_fscore_support


def tune_thresholds(probs: np.ndarray, targets: np.ndarray, label_keys: Sequence[str],
                    step: float = 0.01) -> dict[str, float]:
    """Best-F1 threshold per label on the given (validation) predictions."""
    grid = np.arange(step, 1.0, step)
    out = {}
    for j, k in enumerate(label_keys):
        scores = [f1_score(targets[:, j], probs[:, j] >= t, zero_division=0) for t in grid]
        out[k] = round(float(grid[int(np.argmax(scores))]), 4)
    return out


def final_labels(probs: np.ndarray, thresholds: dict[str, float], label_keys: Sequence[str],
                 normal_key: str = "normal") -> np.ndarray:
    """Apply thresholds and the prediction rule. Returns a 0/1 array shaped like ``probs``."""
    probs = np.atleast_2d(probs)
    t = np.array([thresholds[k] for k in label_keys])
    pred = (probs >= t).astype(int)
    issue_cols = [j for j, k in enumerate(label_keys) if k != normal_key]
    if normal_key in label_keys:
        any_issue = pred[:, issue_cols].any(axis=1) if issue_cols else np.zeros(len(pred), bool)
        pred[:, label_keys.index(normal_key)] = (~any_issue).astype(int)
    return pred


def metrics(pred: np.ndarray, targets: np.ndarray, label_keys: Sequence[str]) -> dict[str, float]:
    """Per-label precision / recall / F1, macro F1 (headline) and exact-match accuracy."""
    p, r, f, n = precision_recall_fscore_support(targets, pred, average=None, zero_division=0)
    out: dict[str, float] = {}
    for j, k in enumerate(label_keys):
        out[f"{k}_precision"] = round(float(p[j]), 4)
        out[f"{k}_recall"] = round(float(r[j]), 4)
        out[f"{k}_f1"] = round(float(f[j]), 4)
        out[f"{k}_support"] = int(n[j])
    out["macro_f1"] = round(float(np.mean(f)), 4)
    out["accuracy"] = round(float((pred == targets).all(axis=1).mean()), 4)
    return out

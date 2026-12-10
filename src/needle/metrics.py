"""Ranking and calibration metrics used by the J2 addendum."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score


def pr_auc(gold, score) -> float:
    """Average precision (area under the precision-recall curve)."""
    gold = np.asarray(gold, dtype=int)
    score = np.asarray(score, dtype=float)
    if len(gold) != len(score):
        raise ValueError("gold and score lengths differ")
    if gold.sum() == 0:
        return float("nan")
    return float(average_precision_score(gold, score))


def brier_score(gold, score) -> float:
    gold = np.asarray(gold, dtype=float)
    score = np.asarray(score, dtype=float)
    if len(gold) != len(score):
        raise ValueError("gold and score lengths differ")
    return float(np.mean((score - gold) ** 2))


def _bin_index(score: np.ndarray, n_bins: int) -> np.ndarray:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.digitize(score, edges[1:-1], right=True)
    return np.clip(idx, 0, n_bins - 1)


def reliability_curve(gold, score, n_bins: int = 10) -> list[dict]:
    gold = np.asarray(gold, dtype=float)
    score = np.asarray(score, dtype=float)
    if len(gold) != len(score):
        raise ValueError("gold and score lengths differ")
    idx = _bin_index(score, n_bins)
    out = []
    for b in range(n_bins):
        mask = idx == b
        n = int(mask.sum())
        out.append(
            {
                "bin": b,
                "lo": b / n_bins,
                "hi": (b + 1) / n_bins,
                "n": n,
                "mean_score": float(score[mask].mean()) if n else float("nan"),
                "observed": float(gold[mask].mean()) if n else float("nan"),
            }
        )
    return out


def ece(gold, score, n_bins: int = 10) -> float:
    """Expected calibration error with equal-width bins over [0, 1]."""
    gold = np.asarray(gold, dtype=float)
    score = np.asarray(score, dtype=float)
    if len(gold) != len(score):
        raise ValueError("gold and score lengths differ")
    if len(gold) == 0:
        return float("nan")
    total = 0.0
    for row in reliability_curve(gold, score, n_bins):
        if row["n"]:
            total += (row["n"] / len(gold)) * abs(row["mean_score"] - row["observed"])
    return float(total)

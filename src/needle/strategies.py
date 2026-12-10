"""Strategies S1, S2, S5 and S5b.

Only Oracle labels are used inside S1/S2. S5/S5b read the cached Jev `noul`
values (not gold); the perfect verifier in S5b is handed the gold map by the
runner, which is the explicit oracle=gold verification step.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors

from .harness import Evaluator, StrategyInput, StrategyResult


def _lr() -> LogisticRegression:
    return LogisticRegression(class_weight="balanced", max_iter=1000)


def h1_signals(X_sample: np.ndarray, y: np.ndarray, run_seed: int) -> dict:
    X_sample = np.asarray(X_sample, dtype=np.float32)
    y = np.asarray(y, dtype=np.int8)
    n = len(y)
    n_pos = int(y.sum())
    n_neg = n - n_pos
    pos = X_sample[y == 1]
    if n_pos >= 2:
        sim = pos @ pos.T
        iu = np.triu_indices(len(pos), k=1)
        mean_cos = float(sim[iu].mean())
    else:
        mean_cos = float("nan")

    if n_pos >= 1 and n >= 2:
        k = min(10, n - 1)
        nn = NearestNeighbors(n_neighbors=k + 1).fit(X_sample)
        _, idx = nn.kneighbors(pos, return_distance=True)
        neighbor_labels = y[idx[:, 1:]]
        purity = float(neighbor_labels.mean())
    else:
        purity = float("nan")

    if n_pos >= 5 and n_neg >= 5:
        n_splits = min(5, n_pos, n_neg)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=run_seed)
        try:
            proba = cross_val_predict(_lr(), X_sample, y, cv=cv, method="predict_proba")[:, 1]
            cv_auc = float(roc_auc_score(y, proba))
        except ValueError:
            cv_auc = float("nan")
    else:
        cv_auc = float("nan")

    return {
        "n_pos_sample": n_pos,
        "n_pos_frac": n_pos / n if n else float("nan"),
        "cv_auc": cv_auc,
        "mean_pair_cos_pos": mean_cos,
        "knn_purity": purity,
    }


def s1(inputs: StrategyInput) -> StrategyResult:
    y = inputs.meter.buy(inputs.row_ids, "s1")
    out = inputs.row_ids[y == 1]
    return StrategyResult(
        strategy="S1",
        output_ids=out,
        labels_used=inputs.meter.total_charged,
        decision="all_labels",
        n_pos_sample=int(y.sum()),
        n_sample=len(y),
        accepted=True,
    )


def s2_chung(inputs: StrategyInput, n: int = 200, run_seed: int = 0) -> StrategyResult:
    ids = inputs.row_ids
    X = inputs.X
    N = len(ids)
    n = min(int(n), N)
    perm = np.random.default_rng(int(run_seed)).permutation(N)
    sample_idx = perm[:n]
    rest_idx = perm[n:]
    sample_ids = ids[sample_idx]
    y = inputs.meter.buy(sample_ids, "training")
    n_pos = int(y.sum())
    n_neg = n - n_pos
    signals = h1_signals(X[sample_idx], y, run_seed)

    if n_pos == 0 or n_neg == 0:
        rest_ids = ids[rest_idx]
        y_rest = inputs.meter.buy(rest_ids, "fallback")
        out = np.concatenate([sample_ids[y == 1], rest_ids[y_rest == 1]])
        return StrategyResult(
            strategy="S2",
            output_ids=out,
            labels_used=inputs.meter.total_charged,
            decision="one_class",
            n_pos_sample=n_pos,
            n_sample=n,
            accepted=False,
            proxy_remaining_ids=rest_ids,
            proxy_remaining_pred=None,
            extra=signals,
        )

    model = _lr().fit(X[sample_idx], y)
    acc = float(model.score(X[sample_idx], y))
    proxy_all = model.predict(X).astype(np.int8)
    rest_ids = ids[rest_idx]
    proxy_rest = proxy_all[rest_idx]
    accepted = acc >= 0.90
    if accepted:
        out = np.concatenate([sample_ids[y == 1], rest_ids[proxy_rest == 1]])
        decision = "accepted"
    else:
        y_rest = inputs.meter.buy(rest_ids, "fallback")
        out = np.concatenate([sample_ids[y == 1], rest_ids[y_rest == 1]])
        decision = "fell_back"
    return StrategyResult(
        strategy="S2",
        output_ids=out,
        labels_used=inputs.meter.total_charged,
        decision=decision,
        n_pos_sample=n_pos,
        n_sample=n,
        accepted=accepted,
        sample_accuracy=acc,
        proxy_remaining_ids=rest_ids,
        proxy_remaining_pred=proxy_rest,
        extra=signals,
    )


def s5_yes(noul: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    return np.asarray(noul, dtype=float) >= threshold


def s5b_perfect_verifier(yes: np.ndarray, evaluator: Evaluator, row_ids: np.ndarray) -> dict:
    """Gold verifies only Jev's yeses; output is the true positives among them."""
    gold = evaluator.labels(row_ids)
    keep = np.asarray(yes, dtype=bool) & (gold == 1)
    out = row_ids[keep]
    y_yes = gold[np.asarray(yes, dtype=bool)]
    tp = int(keep.sum())
    recall = tp / int(gold.sum()) if int(gold.sum()) else float("nan")
    precision = 1.0
    return {
        "output_ids": out,
        "precision": precision,
        "recall": float(recall),
        "f1": 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0,
        "verification_labels": int(np.asarray(yes, dtype=bool).sum()),
        "jev_calls": int(len(row_ids)),
        "precision_verified": float((y_yes == 1).mean()) if len(y_yes) else float("nan"),
    }

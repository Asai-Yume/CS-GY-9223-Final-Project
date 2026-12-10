"""Stratified certification (brief §7) and its coverage test.

The audit is drawn uniformly without replacement inside five strata.  For the
grid we draw the audit's positive counts from the hypergeometric distribution;
that is the count distribution of a uniform sample without replacement and lets
the 9,000-run S3 grid stay tractable.  The actual audit rows are never fed back
into any strategy.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist

from .config import REPORTS

R_STAR = 0.90
DELTA = 0.05
BUDGETS = [500, 1000, 2000, 5000, 10000, 20000, 50000]
N_STRATA = 5
# Coverage-test score distributions, recorded in DECISIONS.md.
COVERAGE_BETA_POS = (6.0, 2.0)
COVERAGE_BETA_NEG = (2.0, 6.0)


@dataclass
class Strata:
    indices: list[np.ndarray]
    sizes: np.ndarray
    means: np.ndarray


@dataclass
class CertResult:
    budget: int
    n_h: np.ndarray
    x_h: np.ndarray
    recall_lb: float
    accepted: bool
    n_audit: int
    census: bool
    labels_audit: int
    labels_fallback: int
    a_lb: float
    b_ub: float
    r: int
    a_pos: int
    total_pos: int


def stratify_scores(scores: np.ndarray) -> Strata:
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or len(scores) == 0:
        raise ValueError("scores must be a non-empty 1-D array")
    accepted = np.flatnonzero(scores >= 0.5)
    rejected = np.flatnonzero(scores < 0.5)
    rejected = rejected[np.argsort(-scores[rejected], kind="stable")]
    n = len(rejected)
    if n == 0:
        parts = [np.empty(0, dtype=np.int64) for _ in range(4)]
    elif n < 4:
        raise ValueError("certification needs at least four rejected rows")
    else:
        s1 = max(1, int(np.floor(0.01 * n)))
        s2 = max(1, int(np.floor(0.04 * n)))
        s3 = max(1, int(np.floor(0.15 * n)))
        if s1 + s2 + s3 > n:
            s1 = s2 = s3 = 1
        s4 = n - s1 - s2 - s3
        parts = [
            rejected[:s1],
            rejected[s1:s1 + s2],
            rejected[s1 + s2:s1 + s2 + s3],
            rejected[s1 + s2 + s3:s1 + s2 + s3 + s4],
        ]
    indices = [accepted, *parts]
    sizes = np.asarray([len(x) for x in indices], dtype=np.int64)
    means = np.asarray(
        [float(scores[x].mean()) if len(x) else 0.0 for x in indices],
        dtype=float,
    )
    return Strata(indices=indices, sizes=sizes, means=np.clip(means, 0.001, 0.999))


def allocation(N_h: np.ndarray, m_h: np.ndarray, budget: int) -> np.ndarray:
    """Allocate an audit budget with the §7 base and proportional rules."""
    N_h = np.asarray(N_h, dtype=np.int64)
    m_h = np.clip(np.asarray(m_h, dtype=float), 0.001, 0.999)
    U = int(N_h.sum())
    if budget < 0:
        raise ValueError("budget must be non-negative")
    if budget >= U:
        return N_h.copy()
    base = np.minimum(N_h, 20)
    if int(base.sum()) <= budget:
        n = base.astype(np.int64).copy()
        remaining = int(budget - n.sum())
    else:
        n = np.zeros(len(N_h), dtype=np.int64)
        remaining = int(budget)
    weights = N_h.astype(float) * np.sqrt(m_h * (1.0 - m_h))
    weights = np.where(N_h > 0, weights, 0.0)
    while remaining > 0:
        room = N_h - n
        active = (room > 0) & (weights > 0)
        if not active.any():
            active = room > 0
            ww = N_h[active].astype(float)
        else:
            ww = weights[active]
        if len(ww) == 0:
            raise RuntimeError("allocation cannot place the remaining budget")
        quota = remaining * ww / ww.sum()
        add = np.floor(quota).astype(np.int64)
        add = np.minimum(add, room[active])
        placed = int(add.sum())
        if placed == 0:
            j = int(np.argmax(ww))
            idx = np.flatnonzero(active)[j]
            n[idx] += 1
            remaining -= 1
            continue
        n[active] += add
        remaining -= placed
    if int(n.sum()) != int(budget):
        raise RuntimeError(f"allocation sum {n.sum()} != budget {budget}")
    if np.any(n > N_h):
        raise RuntimeError("allocation exceeds a stratum")
    return n


def audit_counts(N_h: np.ndarray, P_h: np.ndarray, n_h: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    N_h = np.asarray(N_h, dtype=np.int64)
    P_h = np.asarray(P_h, dtype=np.int64)
    n_h = np.asarray(n_h, dtype=np.int64)
    if np.any(P_h < 0) or np.any(P_h > N_h) or np.any(n_h < 0) or np.any(n_h > N_h):
        raise ValueError("invalid stratum population or audit size")
    return np.asarray(rng.hypergeometric(P_h, N_h - P_h, n_h), dtype=np.int64)


def cp_bounds(x_h: np.ndarray, n_h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x_h = np.asarray(x_h, dtype=np.int64)
    n_h = np.asarray(n_h, dtype=np.int64)
    alpha = DELTA / N_STRATA
    lo = np.zeros(len(x_h), dtype=float)
    hi = np.ones(len(x_h), dtype=float)
    for h in range(len(x_h)):
        x, n = int(x_h[h]), int(n_h[h])
        if n == 0:
            lo[h], hi[h] = 0.0, 1.0
            continue
        if x > 0:
            lo[h] = float(beta_dist.ppf(alpha, x, n - x + 1))
        if x < n:
            hi[h] = float(beta_dist.ppf(1.0 - alpha, x + 1, n - x))
    return lo, hi


def recall_lb(
    N_h: np.ndarray,
    n_h: np.ndarray,
    x_h: np.ndarray,
    K: int,
) -> tuple[float, float, float, int]:
    lo, hi = cp_bounds(x_h, n_h)
    a_lb = float(x_h[0] + (N_h[0] - n_h[0]) * lo[0])
    r = int(x_h[1:].sum())
    b_ub = float(np.sum((N_h[1:] - n_h[1:]) * hi[1:]))
    denom = K + a_lb + r + b_ub
    lb = (K + a_lb + r) / denom if denom > 0 else 1.0
    return float(lb), a_lb, b_ub, r


def certify_population(
    N_h: np.ndarray,
    P_h: np.ndarray,
    m_h: np.ndarray,
    K: int,
    U: int,
    budget: int,
    rng: np.random.Generator,
) -> CertResult:
    N_h = np.asarray(N_h, dtype=np.int64)
    P_h = np.asarray(P_h, dtype=np.int64)
    n_h = allocation(N_h, m_h, budget)
    x_h = audit_counts(N_h, P_h, n_h, rng)
    lb, a_lb, b_ub, r = recall_lb(N_h, n_h, x_h, K)
    accepted = bool(lb >= R_STAR)
    n_audit = int(n_h.sum())
    census = bool(n_audit >= U)
    labels_fallback = 0 if accepted else int(U - n_audit)
    return CertResult(
        budget=int(budget),
        n_h=n_h,
        x_h=x_h,
        recall_lb=float(lb),
        accepted=accepted,
        n_audit=n_audit,
        census=census,
        labels_audit=n_audit,
        labels_fallback=labels_fallback,
        a_lb=a_lb,
        b_ub=b_ub,
        r=r,
        a_pos=int(P_h[0]),
        total_pos=int(P_h.sum()),
    )


class IndexGoldOracle:
    """Gold Oracle over a label array; strategies receive this object, not y."""

    tag = "gold"

    def __init__(self, labels: np.ndarray):
        self._y = np.asarray(labels, dtype=np.int8)

    def label_indices(self, idx: np.ndarray) -> np.ndarray:
        return self._y[np.asarray(idx, dtype=np.int64)]

    def count_positive_indices(self, idx: np.ndarray) -> int:
        idx = np.asarray(idx, dtype=np.int64)
        return int(self._y[idx].sum()) if len(idx) else 0


class IndexMeter:
    """Array-backed Meter: buys labels once and charges each phase."""

    def __init__(self, oracle: IndexGoldOracle, n: int):
        self.oracle = oracle
        self.n = int(n)
        self.known = np.zeros(self.n, dtype=bool)
        self.labels = np.full(self.n, -1, dtype=np.int8)
        self.charges: Counter = Counter()

    def buy_indices(self, idx: np.ndarray, phase: str) -> np.ndarray:
        idx = np.asarray(idx, dtype=np.int64)
        new = np.unique(idx[~self.known[idx]])
        if len(new):
            vals = self.oracle.label_indices(new)
            self.labels[new] = vals
            self.known[new] = True
            self.charges[phase] += int(len(new))
        return self.labels[idx]

    @property
    def total_charged(self) -> int:
        return int(sum(self.charges.values()))

    def by_phase(self) -> dict[str, int]:
        return {k: int(v) for k, v in sorted(self.charges.items())}


def certify_scores(
    scores: np.ndarray,
    known: np.ndarray,
    K: int,
    oracle: IndexGoldOracle,
    budgets: list[int],
    rng: np.random.Generator,
    U_idx: np.ndarray | None = None,
) -> tuple[list[CertResult], Strata]:
    known = np.asarray(known, dtype=bool)
    if U_idx is None:
        U_idx = np.flatnonzero(~known)
    else:
        U_idx = np.asarray(U_idx, dtype=np.int64)
    if len(U_idx) == 0:
        raise ValueError("no unlabeled rows to certify")
    if len(scores) != len(U_idx):
        raise ValueError("scores length does not match U_idx")
    strata = stratify_scores(scores)
    # Re-index strata to positions in U_idx.
    strata = Strata(
        indices=[U_idx[s] for s in strata.indices],
        sizes=strata.sizes,
        means=strata.means,
    )
    P_h = np.asarray([oracle.count_positive_indices(s) for s in strata.indices], dtype=np.int64)
    results = [
        certify_population(
            N_h=strata.sizes,
            P_h=P_h,
            m_h=strata.means,
            K=int(K),
            U=len(U_idx),
            budget=int(b),
            rng=rng,
        )
        for b in budgets
    ]
    return results, strata


def output_metrics_with_N(
    N_h: np.ndarray,
    total_pos: int,
    K: int,
    a_pos: int,
    n_h: np.ndarray,
    x_h: np.ndarray,
    accepted: bool,
) -> dict:
    if accepted:
        n_a = int(n_h[0])
        x_a = int(x_h[0])
        r = int(x_h[1:].sum())
        tp = int(K + a_pos + r)
        pred_pos = int(K + N_h[0] - n_a + x_a + r)
        precision = tp / pred_pos if pred_pos else float("nan")
        recall = tp / total_pos if total_pos else 1.0
    else:
        precision, recall = 1.0, 1.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1), "tp": int(tp) if accepted else int(total_pos), "pred_pos": int(pred_pos) if accepted else int(total_pos)}


def _simulate_trial(N: int, p: float, rng: np.random.Generator) -> tuple[Strata, np.ndarray, np.ndarray]:
    y = (rng.random(N) < p).astype(np.int8)
    scores = np.empty(N, dtype=float)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    scores[pos] = rng.beta(*COVERAGE_BETA_POS, size=len(pos))
    scores[neg] = rng.beta(*COVERAGE_BETA_NEG, size=len(neg))
    return stratify_scores(scores), y, scores


def coverage_test(
    trials: int = 1000,
    N: int = 100_000,
    p_values: tuple[float, ...] = (0.001, 0.01, 0.10),
    budgets: list[int] | None = None,
    seed: int = 20261206,
) -> pd.DataFrame:
    budgets = BUDGETS if budgets is None else budgets
    rows = []
    for pi, p in enumerate(p_values):
        rng = np.random.default_rng(seed + pi)
        stats = {b: {"covered": 0, "accepted": 0, "lb": [], "true": []} for b in budgets}
        for _ in range(trials):
            strata, y, scores = _simulate_trial(N, p, rng)
            P_h = np.asarray([int(y[s].sum()) for s in strata.indices], dtype=np.int64)
            total_pos = int(P_h.sum())
            for b in budgets:
                cr = certify_population(
                    N_h=strata.sizes,
                    P_h=P_h,
                    m_h=strata.means,
                    K=0,
                    U=N,
                    budget=b,
                    rng=rng,
                )
                if cr.accepted:
                    true_recall = (cr.a_pos + cr.r) / total_pos if total_pos else 1.0
                else:
                    true_recall = 1.0
                stats[b]["covered"] += int(cr.recall_lb <= true_recall + 1e-12)
                stats[b]["accepted"] += int(cr.accepted)
                stats[b]["lb"].append(cr.recall_lb)
                stats[b]["true"].append(true_recall)
        for b in budgets:
            s = stats[b]
            rows.append({
                "p": p,
                "N": N,
                "trials": trials,
                "budget": b,
                "coverage_rate": s["covered"] / trials,
                "accept_rate": s["accepted"] / trials,
                "mean_recall_lb": float(np.mean(s["lb"])) if s["lb"] else float("nan"),
                "mean_true_recall": float(np.mean(s["true"])) if s["true"] else float("nan"),
                "beta_pos_a": COVERAGE_BETA_POS[0],
                "beta_pos_b": COVERAGE_BETA_POS[1],
                "beta_neg_a": COVERAGE_BETA_NEG[0],
                "beta_neg_b": COVERAGE_BETA_NEG[1],
            })
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage", action="store_true", help="run the required coverage test")
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--N", type=int, default=100_000)
    args = parser.parse_args(argv)
    if not args.coverage:
        parser.error("use --coverage")
    df = coverage_test(trials=args.trials, N=args.N)
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / "j4_coverage.csv"
    df.to_csv(out, index=False)
    summary = {
        "trials": args.trials,
        "N": args.N,
        "budgets": BUDGETS,
        "min_coverage": float(df["coverage_rate"].min()),
        "all_pass": bool((df["coverage_rate"] >= 0.95).all()),
        "by_p_min": df.groupby("p")["coverage_rate"].min().to_dict(),
    }
    (REPORTS / "j4_coverage.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(df.to_string(index=False))
    print(json.dumps(summary, indent=2))
    return 0 if summary["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

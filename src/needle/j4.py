"""J4: S3 certification and S4 discovery with oracle=gold.

No paid calls.  S3 reuses S2's training sample; S4 uses a filter-text seed plus
the same row embeddings.  Certification audits are simulated exactly by their
hypergeometric positive counts (uniform sampling without replacement within the
five strata).  Audit labels are evaluation-side copies and never feed back into
discovery.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .certify import (
    BUDGETS,
    IndexGoldOracle,
    IndexMeter,
    certify_scores,
    output_metrics_with_N,
)
from .config import CACHE, DATA_PROCESSED, REPORTS, datasets_config
from .j3 import Cell, cells, load_embedding, _noul_map, _pool_for
from .tables import make_table

SEEDS = [0, 1, 2, 3, 4]
S3_RUN_SEEDS = list(range(20))
S4_RUN_SEEDS_FULL = list(range(20))
S4_RUN_SEEDS_REDUCED = list(range(4))
S4_CHECKPOINTS = [200, 500, 1000]
S4_BATCH = 50
S4_TOP_FRAC = 0.85
S4_TOP_N = int(S4_BATCH * S4_TOP_FRAC)  # 42; 8 uniform rows (85/15 split)
S4_RAND_N = S4_BATCH - S4_TOP_N
DATASETS = ["toxic", "jigsaw", "dbpedia"]


def _lr():
    return LogisticRegression(class_weight="balanced", max_iter=1000)


def _filter_vectors() -> dict[str, np.ndarray]:
    v = np.load(CACHE / "embeddings" / "filter_texts.npy").astype(np.float32)
    ids = np.load(CACHE / "embeddings" / "filter_texts_ids.npy", allow_pickle=False)
    return {str(k): v[i] for i, k in enumerate(ids)}


def _table_arrays(cell: Cell, table_seed: int, vec, index, pool):
    table = make_table(cell.dataset, cell.filter_id, cell.p, cell.N, table_seed, pool=pool)
    if table is None:
        return None
    frame = table.frame
    row_ids = frame["row_id"].astype(str).to_numpy()
    positions = index.reindex(row_ids).to_numpy()
    if np.isnan(positions).any():
        raise RuntimeError(f"{cell.filter_id}: embedding mapping missing")
    X = np.asarray(vec[positions.astype(np.int64)], dtype=np.float32)
    gold_col = datasets_config()["datasets"][cell.dataset]["predicates"][cell.filter_id]["gold_column"]
    y = frame[gold_col].to_numpy(dtype=np.int8)
    subtypes = frame["subtype"].astype(str).to_numpy()
    return row_ids, X, y, subtypes, table


def _subtype_count(subtypes: np.ndarray, positive_idx: np.ndarray) -> int:
    if len(positive_idx) == 0:
        return 0
    vals = [s for s in subtypes[positive_idx] if s and s != "nan"]
    return len(set(vals))


def _proxy_metrics(scores: np.ndarray, y_u: np.ndarray) -> dict:
    pred = scores >= 0.5
    tp = int(np.sum(pred & (y_u == 1)))
    pp = int(pred.sum())
    pos = int(y_u.sum())
    return {
        "proxy_precision": tp / pp if pp else float("nan"),
        "proxy_recall": tp / pos if pos else float("nan"),
        "proxy_tp": tp,
        "proxy_pred_pos": pp,
    }


def _cert_rows(
    cell: Cell,
    table_seed: int,
    run_seed: int,
    n: int | None,
    checkpoint: int | None,
    K: int,
    total_pos: int,
    certs,
    strata,
    y: np.ndarray,
    subtypes: np.ndarray,
    sample_idx: np.ndarray | None,
    checkpoint_labels: int | None,
    s2_compute_s: float,
    compute_s: float,
    proxy: dict,
) -> list[dict]:
    rows = []
    for cr in certs:
        met = output_metrics_with_N(
            N_h=strata.sizes,
            total_pos=total_pos,
            K=K,
            a_pos=cr.a_pos,
            n_h=cr.n_h,
            x_h=cr.x_h,
            accepted=cr.accepted,
        )
        would = output_metrics_with_N(
            N_h=strata.sizes,
            total_pos=total_pos,
            K=K,
            a_pos=cr.a_pos,
            n_h=cr.n_h,
            x_h=cr.x_h,
            accepted=True,
        )
        labels_total = (
            (checkpoint_labels if checkpoint_labels is not None else int(n or 0))
            + cr.labels_audit
            + cr.labels_fallback
        )
        false_accept = bool(cr.accepted and met["recall"] < 0.90)
        # Judge a rejected/fallback run on what it would have delivered.
        false_reject = bool((not cr.accepted) and would["recall"] >= 0.90)
        rows.append({
            "dataset": cell.dataset,
            "filter": cell.filter_id,
            "p": cell.p,
            "N": cell.N,
            "table_seed": table_seed,
            "run_seed": run_seed,
            "n": n,
            "checkpoint": checkpoint,
            "budget": cr.budget,
            "certified": bool(cr.accepted),
            "accepted": bool(cr.accepted),
            "fallback": bool(not cr.accepted),
            "has_proxy": True,
            "one_class": False,
            "census": bool(cr.census),
            "recall_lb": float(cr.recall_lb),
            "n_audit": int(cr.labels_audit),
            "labels_training": int(checkpoint_labels if checkpoint_labels is not None else int(n or 0)),
            "labels_audit": int(cr.labels_audit),
            "labels_fallback": int(cr.labels_fallback),
            "labels_total": int(labels_total),
            "K": int(K),
            "total_pos": int(total_pos),
            "recall": float(met["recall"]),
            "precision": float(met["precision"]),
            "f1": float(met["f1"]),
            "tp": int(met["tp"]),
            "pred_pos": int(met["pred_pos"]),
            "would_be_recall": float(would["recall"]),
            "would_be_precision": float(would["precision"]),
            "would_be_f1": float(would["f1"]),
            "would_be_tp": int(would["tp"]),
            "would_be_pred_pos": int(would["pred_pos"]),
            "false_accept": false_accept,
            "false_reject": false_reject,
            "positives_found": int(K),
            "subtypes_found": _subtype_count(subtypes, sample_idx if sample_idx is not None else np.empty(0, dtype=int)),
            "s2_compute_s": float(s2_compute_s),
            "compute_s": float(compute_s),
            **proxy,
        })
    return rows


def _one_class_rows(
    cell: Cell,
    table_seed: int,
    run_seed: int,
    n: int | None,
    checkpoint: int | None,
    N: int,
    K: int,
    total_pos: int,
    subtypes: np.ndarray,
    sample_idx: np.ndarray,
    checkpoint_labels: int | None,
    s2_compute_s: float,
    compute_s: float,
) -> list[dict]:
    rows = []
    labels_total = N
    for b in BUDGETS:
        rows.append({
            "dataset": cell.dataset, "filter": cell.filter_id, "p": cell.p, "N": cell.N,
            "table_seed": table_seed, "run_seed": run_seed, "n": n, "checkpoint": checkpoint,
            "budget": b, "certified": False, "accepted": False, "fallback": True,
            "has_proxy": False, "one_class": True, "census": False,
            "recall_lb": float("nan"), "n_audit": 0,
            "labels_training": int(checkpoint_labels if checkpoint_labels is not None else int(n or 0)),
            "labels_audit": 0, "labels_fallback": int(labels_total - (checkpoint_labels if checkpoint_labels is not None else int(n or 0))),
            "labels_total": int(labels_total), "K": int(K), "total_pos": int(total_pos),
            "recall": 1.0, "precision": 1.0, "f1": 1.0, "tp": int(total_pos), "pred_pos": int(total_pos),
            "would_be_recall": float("nan"), "would_be_precision": float("nan"),
            "would_be_f1": float("nan"), "would_be_tp": 0, "would_be_pred_pos": 0,
            "false_accept": False, "false_reject": False,
            "positives_found": int(K), "subtypes_found": _subtype_count(subtypes, sample_idx),
            "s2_compute_s": float(s2_compute_s), "compute_s": float(compute_s),
            "proxy_precision": float("nan"), "proxy_recall": float("nan"),
            "proxy_tp": 0, "proxy_pred_pos": 0,
        })
    return rows


def run_s3_table(cell: Cell, table_seed: int, vec, index, pool) -> list[dict]:
    data = _table_arrays(cell, table_seed, vec, index, pool)
    if data is None:
        return []
    row_ids, X, y, subtypes, table = data
    N = len(y)
    oracle = IndexGoldOracle(y)
    out = []
    for run_seed in S3_RUN_SEEDS:
        perm = np.random.default_rng(run_seed).permutation(N)
        for n in [200, 1000]:
            sample_idx = perm[:n]
            rest_idx = perm[n:]
            meter = IndexMeter(oracle, N)
            t0 = time.perf_counter()
            y_sample = meter.buy_indices(sample_idx, "training")
            K = int(y_sample.sum())
            n_pos = K
            n_neg = n - K
            pos_sample_idx = sample_idx[y_sample == 1]
            s2_time = time.perf_counter() - t0
            if K == 0 or n_neg == 0:
                out += _one_class_rows(
                    cell, table_seed, run_seed, n, None, N, K, int(y.sum()), subtypes,
                    pos_sample_idx, None, s2_time, s2_time,
                )
                continue
            t0 = time.perf_counter()
            model = _lr().fit(X[sample_idx], y_sample)
            scores = model.predict_proba(X[rest_idx])[:, 1].astype(float)
            s2_time = time.perf_counter() - t0
            rng = np.random.default_rng([table_seed, run_seed, n, 4])
            t1 = time.perf_counter()
            certs, strata = certify_scores(scores, meter.known, K, oracle, BUDGETS, rng, U_idx=rest_idx)
            cert_time = time.perf_counter() - t1
            proxy = _proxy_metrics(scores, y[rest_idx])
            out += _cert_rows(
                cell, table_seed, run_seed, n, None, K, int(y.sum()), certs, strata, y, subtypes,
                pos_sample_idx, None, s2_time, s2_time + cert_time, proxy,
            )
    return out


class DiscoveryState:
    """Discovery labels; certification operates on copies and never updates this."""

    def __init__(self, X: np.ndarray, y: np.ndarray, oracle: IndexGoldOracle):
        self.X = X
        self.y = y
        self.oracle = oracle
        self.meter = IndexMeter(oracle, len(y))

    @property
    def known(self) -> np.ndarray:
        return self.meter.known

    @property
    def labels(self) -> np.ndarray:
        return self.meter.labels

    @property
    def positives(self) -> int:
        return int(np.sum(self.labels[self.known] == 1))

    @property
    def negatives(self) -> int:
        return int(np.sum(self.labels[self.known] == 0))

    def buy(self, idx: np.ndarray, phase: str = "discovery") -> None:
        self.meter.buy_indices(idx, phase)

    def train(self):
        if self.positives == 0 or self.negatives == 0:
            return None
        idx = np.flatnonzero(self.known)
        return _lr().fit(self.X[idx], self.labels[idx])

    def scores(self, idx: np.ndarray, model) -> np.ndarray:
        return model.predict_proba(self.X[idx])[:, 1].astype(float)


def select_batch(state: DiscoveryState, sim: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    unlab = np.flatnonzero(~state.known)
    if len(unlab) == 0:
        return unlab
    model = state.train() if state.positives and state.negatives else None
    if state.meter.total_charged == 0:
        score = sim
        n_top, n_rand = 25, 25
    elif model is not None:
        score = np.full(state.X.shape[0], -np.inf, dtype=float)
        score[unlab] = state.scores(unlab, model)
        n_top, n_rand = S4_TOP_N, S4_RAND_N
    else:
        score = sim
        n_top, n_rand = S4_BATCH, 0
    order = unlab[np.argsort(-score[unlab], kind="stable")]
    top = order[: min(n_top, len(order))]
    remainder = np.setdiff1d(order, top, assume_unique=False)
    rand = rng.choice(remainder, size=min(n_rand, len(remainder)), replace=False) if len(remainder) else np.empty(0, dtype=int)
    batch = np.concatenate([top, rand])
    if len(batch) < S4_BATCH:
        extra = np.setdiff1d(unlab, batch, assume_unique=False)[: S4_BATCH - len(batch)]
        batch = np.concatenate([batch, extra])
    return batch.astype(np.int64)


def checkpoint_rows(
    state: DiscoveryState,
    sim: np.ndarray,
    cell: Cell,
    table_seed: int,
    run_seed: int,
    checkpoint: int,
    subtypes: np.ndarray,
    compute_s: float,
) -> tuple[dict, list[dict]]:
    N = len(state.y)
    known = state.known
    K = state.positives
    total_pos = int(state.y.sum())
    both = K > 0 and state.negatives > 0
    model = state.train() if both else None
    U_idx = np.flatnonzero(~known)
    if model is None:
        certs = _one_class_rows(
            cell, table_seed, run_seed, None, checkpoint, N, K, total_pos, subtypes,
            np.flatnonzero(known & (state.labels == 1)), checkpoint, 0.0, compute_s,
        )
        proxy = {"proxy_precision": float("nan"), "proxy_recall": float("nan"), "proxy_tp": 0, "proxy_pred_pos": 0}
        summary = {
            "dataset": cell.dataset, "filter": cell.filter_id, "p": cell.p, "N": cell.N,
            "table_seed": table_seed, "run_seed": run_seed, "checkpoint": checkpoint,
            "discovery_labels": checkpoint, "positives_found": K,
            "positives_per_label": K / checkpoint if checkpoint else float("nan"),
            "subtypes_found": _subtype_count(subtypes, np.flatnonzero(known & (state.labels == 1))),
            "both_classes": False, "proxy_precision": float("nan"), "proxy_recall": float("nan"),
            "compute_s": float(compute_s),
        }
        return summary, certs
    scores = state.scores(U_idx, model)
    rng = np.random.default_rng([table_seed, run_seed, checkpoint, 5])
    certs, strata = certify_scores(scores, known, K, state.oracle, BUDGETS, rng, U_idx=U_idx)
    proxy = _proxy_metrics(scores, state.y[U_idx])
    rows = _cert_rows(
        cell, table_seed, run_seed, None, checkpoint, K, total_pos, certs, strata,
        state.y, subtypes, np.flatnonzero(known & (state.labels == 1)), checkpoint,
        0.0, compute_s, proxy,
    )
    summary = {
        "dataset": cell.dataset, "filter": cell.filter_id, "p": cell.p, "N": cell.N,
        "table_seed": table_seed, "run_seed": run_seed, "checkpoint": checkpoint,
        "discovery_labels": checkpoint, "positives_found": K,
        "positives_per_label": K / checkpoint if checkpoint else float("nan"),
        "subtypes_found": _subtype_count(subtypes, np.flatnonzero(known & (state.labels == 1))),
        "both_classes": True, "proxy_precision": proxy["proxy_precision"],
        "proxy_recall": proxy["proxy_recall"], "compute_s": float(compute_s),
    }
    return summary, rows


def run_s4_table(cell: Cell, table_seed: int, vec, index, pool, filter_vec, run_seeds: list[int]) -> tuple[list[dict], list[dict]]:
    data = _table_arrays(cell, table_seed, vec, index, pool)
    if data is None:
        return [], []
    row_ids, X, y, subtypes, table = data
    sim = X @ filter_vec
    summaries, certs = [], []
    for run_seed in run_seeds:
        state = DiscoveryState(X, y, IndexGoldOracle(y))
        rng = np.random.default_rng([table_seed, run_seed, 9])
        t0 = time.perf_counter()
        for batch_i in range(1, 20 + 1):
            batch = select_batch(state, sim, rng)
            state.buy(batch)
            B = batch_i * S4_BATCH
            if B in S4_CHECKPOINTS:
                summary, rows = checkpoint_rows(
                    state, sim, cell, table_seed, run_seed, B, subtypes,
                    time.perf_counter() - t0,
                )
                summaries.append(summary)
                certs += rows
    return summaries, certs


def run_grid(strategy: str, jobs: int, limit: int | None, s4_run_seeds: list[int]) -> int:
    filter_vecs = _filter_vectors()
    cache = pd.read_parquet(CACHE / "labels" / "jev.parquet")
    noul = _noul_map(cache)
    cell_list = cells()
    if limit:
        cell_list = cell_list[:limit]
    s3_rows, s3_summaries = [], []
    s4_rows, s4_summaries = [], []
    for i, cell in enumerate(cell_list, 1):
        vec, ids, index = load_embedding(cell.dataset)
        pool = _pool_for(cell.dataset, cell.filter_id, cache, noul)
        t0 = time.perf_counter()
        if strategy == "s3":
            with ThreadPoolExecutor(max_workers=jobs) as ex:
                results = list(ex.map(
                    lambda seed: run_s3_table(cell, seed, vec, index, pool),
                    SEEDS,
                ))
            for rows in results:
                s3_rows += rows
        elif strategy == "s4":
            fv = filter_vecs[cell.filter_id]
            with ThreadPoolExecutor(max_workers=jobs) as ex:
                results = list(ex.map(
                    lambda seed: run_s4_table(cell, seed, vec, index, pool, fv, s4_run_seeds),
                    SEEDS,
                ))
            for summ, rows in results:
                s4_summaries += summ
                s4_rows += rows
        else:
            raise ValueError(strategy)
        print(f"[{i}/{len(cell_list)}] {strategy} {cell.filter_id} p={cell.p} N={cell.N} cell {time.perf_counter()-t0:.1f}s", flush=True)

    REPORTS.mkdir(parents=True, exist_ok=True)
    if strategy == "s3":
        df = pd.DataFrame(s3_rows)
        df.to_parquet(REPORTS / "j4_s3_cert.parquet", index=False)
        summary = {"strategy": "S3", "cells": len(cell_list), "runs": len(df) // len(BUDGETS) if len(df) else 0,
                   "budgets": BUDGETS, "run_seeds": S3_RUN_SEEDS, "n_values": [200, 1000]}
    else:
        pd.DataFrame(s4_summaries).to_parquet(REPORTS / "j4_s4_checkpoints.parquet", index=False)
        pd.DataFrame(s4_rows).to_parquet(REPORTS / "j4_s4_cert.parquet", index=False)
        summary = {"strategy": "S4", "cells": len(cell_list), "run_seeds": s4_run_seeds,
                   "checkpoints": S4_CHECKPOINTS, "budgets": BUDGETS}
    (REPORTS / f"j4_{strategy}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=["s3", "s4"], required=True)
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--s4-run-seeds", type=int, default=4)
    args = parser.parse_args(argv)
    seeds = S4_RUN_SEEDS_REDUCED if args.s4_run_seeds <= 4 else list(range(args.s4_run_seeds))
    return run_grid(args.strategy, args.jobs, args.limit, seeds)


if __name__ == "__main__":
    raise SystemExit(main())

"""J5 matches-per-table grid: S2/S3/S4 on full DBpedia, oracle=gold.

No API calls.  Every table is drawn from the 630k-row train+test corpus.  S2
and S3 share the same 1,000-row sample; S4 runs the standard 20-batch
trajectory and certifies at checkpoint 1,000.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .certify import BUDGETS, DELTA, R_STAR, IndexGoldOracle, certify_scores, output_metrics_with_N
from .config import CACHE, DATA_PROCESSED, REPORTS
from .j4 import DiscoveryState, S4_BATCH, S4_CHECKPOINTS, S4_RUN_SEEDS_REDUCED, select_batch
from .tables import make_table

FILTERS = ["dbpedia.film", "dbpedia.plant", "dbpedia.person", "dbpedia.organization"]
PREVALENCES = [0.001, 0.005, 0.01]
TABLE_SIZES = [10_000, 25_000, 50_000, 100_000, 250_000, 500_000]
TABLE_SEEDS = [0, 1, 2, 3, 4]
N_TRAIN = 1000
S2S3_RUN_SEEDS = list(range(20))
S4_RUN_SEEDS = list(range(4))
FLOOR = R_STAR / (1.0 - R_STAR) * math.log(1.0 / DELTA)


def _lr():
    return LogisticRegression(class_weight="balanced", max_iter=1000)


def proxy_metrics(scores: np.ndarray, y: np.ndarray) -> dict:
    pred = scores >= 0.5
    tp = int(np.sum(pred & (y == 1)))
    pp = int(pred.sum())
    pos = int(y.sum())
    return {"proxy_precision": tp / pp if pp else float("nan"),
            "proxy_recall": tp / pos if pos else float("nan"),
            "proxy_tp": tp, "proxy_pred_pos": pp}


def output_metrics(tp: int, pred: int, total: int) -> tuple[float, float, float]:
    precision = tp / pred if pred else float("nan")
    recall = tp / total if total else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return float(precision), float(recall), float(f1)


def cert_record(cell, table_seed, run_seed, method, budget, K, total, labels_train,
                labels_audit, labels_fallback, accepted, would_tp, would_pred,
                proxy_precision, proxy_recall, one_class=False):
    wp, wr, wf1 = output_metrics(would_tp, would_pred, total)
    return {
        "dataset": "dbpedia", "filter": cell[0], "p": cell[1], "N": cell[2],
        "table_seed": table_seed, "run_seed": run_seed, "method": method, "budget": budget,
        "checkpoint": N_TRAIN if method == "S4" else np.nan,
        "K": int(K), "total_pos": int(total), "one_class": bool(one_class),
        "labels_training": int(labels_train), "labels_audit": int(labels_audit),
        "labels_fallback": int(labels_fallback),
        "labels_total": int(labels_train + labels_audit + labels_fallback),
        "accepted": bool(accepted), "would_be_recall": wr, "would_be_precision": wp,
        "would_be_f1": wf1, "proxy_precision": proxy_precision, "proxy_recall": proxy_recall,
        "false_accept": bool(accepted and not one_class and wr < 0.90),
        "false_reject": bool((not accepted) and (not one_class) and wr >= 0.90),
    }


def run_s2s3(cell, X, y, table_seed, run_seed):
    N = len(y)
    perm = np.random.default_rng(run_seed).permutation(N)
    sample_idx, rest_idx = perm[:N_TRAIN], perm[N_TRAIN:]
    y = np.asarray(y, dtype=np.int8)
    K = int(y[sample_idx].sum())
    total = int(y.sum())
    rows = []
    if K == 0 or K == N_TRAIN:
        rows.append(cert_record(cell, table_seed, run_seed, "S2", np.nan, K, total,
                                N, 0, 0, False, 0, 0, float("nan"), float("nan"), True))
        for b in BUDGETS:
            rows.append(cert_record(cell, table_seed, run_seed, "S3", b, K, total,
                                    N_TRAIN, 0, N - N_TRAIN, False, 0, 0,
                                    float("nan"), float("nan"), True))
        return rows
    model = _lr().fit(X[sample_idx], y[sample_idx])
    acc = float(model.score(X[sample_idx], y[sample_idx]))
    scores = model.predict_proba(X[rest_idx])[:, 1].astype(float)
    pm = proxy_metrics(scores, y[rest_idx])
    rem = N - N_TRAIN
    tp_rem = pm["proxy_recall"] * (total - K)
    pred_rem = tp_rem / pm["proxy_precision"] if pm["proxy_precision"] > 0 else 0.0
    would_tp = K + tp_rem
    would_pred = K + pred_rem
    s2_accept = bool(acc >= 0.90)
    rows.append(cert_record(cell, table_seed, run_seed, "S2", np.nan, K, total,
                            N_TRAIN, 0, 0 if s2_accept else rem, s2_accept,
                            would_tp, would_pred, pm["proxy_precision"], pm["proxy_recall"]))
    known = np.zeros(N, dtype=bool)
    known[sample_idx] = True
    certs, strata = certify_scores(scores, known, K, IndexGoldOracle(y), BUDGETS,
                                   np.random.default_rng([table_seed, run_seed, 4]), U_idx=rest_idx)
    for cr in certs:
        met = output_metrics_with_N(strata.sizes, total, K, cr.a_pos, cr.n_h, cr.x_h, accepted=True)
        rows.append(cert_record(cell, table_seed, run_seed, "S3", cr.budget, K, total,
                                N_TRAIN, cr.labels_audit, cr.labels_fallback, cr.accepted,
                                met["tp"], met["pred_pos"], pm["proxy_precision"], pm["proxy_recall"]))
    return rows


def run_s4(cell, X, y, sim, table_seed, run_seed):
    N = len(y)
    total = int(np.asarray(y).sum())
    state = DiscoveryState(X, y, IndexGoldOracle(y))
    rng = np.random.default_rng([table_seed, run_seed, 9])
    for _ in range(20):
        state.buy(select_batch(state, sim, rng))
        if state.meter.total_charged >= N_TRAIN:
            break
    K = state.positives
    rows = []
    if K == 0 or state.negatives == 0:
        for b in BUDGETS:
            rows.append(cert_record(cell, table_seed, run_seed, "S4", b, K, total,
                                    N_TRAIN, 0, N - N_TRAIN, False, 0, 0,
                                    float("nan"), float("nan"), True))
        return rows
    known = state.known
    U_idx = np.flatnonzero(~known)
    model = state.train()
    scores = model.predict_proba(X[U_idx])[:, 1].astype(float)
    pm = proxy_metrics(scores, np.asarray(y)[U_idx])
    certs, strata = certify_scores(scores, known, K, IndexGoldOracle(y), BUDGETS,
                                   np.random.default_rng([table_seed, run_seed, 5]), U_idx=U_idx)
    for cr in certs:
        met = output_metrics_with_N(strata.sizes, total, K, cr.a_pos, cr.n_h, cr.x_h, accepted=True)
        rows.append(cert_record(cell, table_seed, run_seed, "S4", cr.budget, K, total,
                                N_TRAIN, cr.labels_audit, cr.labels_fallback, cr.accepted,
                                met["tp"], met["pred_pos"], pm["proxy_precision"], pm["proxy_recall"]))
    return rows


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--filter", default=None, help="one DBpedia filter; split the grid across processes")
    parser.add_argument("--out", default=str(REPORTS / "j5_runs.parquet"))
    args = parser.parse_args()

    vec = np.load(CACHE / "embeddings" / "dbpedia_all.npy", mmap_mode="r")
    ids = np.load(CACHE / "embeddings" / "dbpedia_all_row_ids.npy", allow_pickle=True)
    index = pd.Series(np.arange(len(ids)), index=[str(x) for x in ids])
    pool = pd.read_parquet(DATA_PROCESSED / "dbpedia_all.parquet")
    fv = np.load(CACHE / "embeddings" / "filter_texts.npy").astype(np.float32)
    fids = [str(x) for x in np.load(CACHE / "embeddings" / "filter_texts_ids.npy", allow_pickle=False)]
    fmap = {k: fv[i] for i, k in enumerate(fids)}

    filters = [args.filter] if args.filter else FILTERS
    cells = [(f, p, N) for f in filters for p in PREVALENCES for N in TABLE_SIZES]
    if args.limit:
        cells = cells[: args.limit]
    all_rows = []
    t0 = time.time()
    for ci, cell in enumerate(cells, 1):
        filt, p, N = cell
        for ts in TABLE_SEEDS:
            table = make_table("dbpedia", filt, p, N, ts, pool=pool)
            if table is None:
                continue
            frame = table.frame
            pos = index.reindex(frame["row_id"].astype(str)).to_numpy()
            if np.isnan(pos).any():
                raise RuntimeError(f"missing embedding for {filt} {p} {N}")
            X = np.asarray(vec[pos.astype(np.int64)], dtype=np.float32)
            y = frame["gold_film" if filt == "dbpedia.film" else
                      "gold_plant" if filt == "dbpedia.plant" else
                      "gold_person" if filt == "dbpedia.person" else "gold_organization"].to_numpy()
            s23_seeds = S2S3_RUN_SEEDS if N < 250_000 else S2S3_RUN_SEEDS[:10]
            s4_seeds = S4_RUN_SEEDS if N < 250_000 else S4_RUN_SEEDS[:2]
            for rs in s23_seeds:
                all_rows.extend(run_s2s3(cell, X, y, ts, rs))
            sim = X @ fmap[filt]
            for rs in s4_seeds:
                all_rows.extend(run_s4(cell, X, y, sim, ts, rs))
        print(f"[{ci}/{len(cells)}] {filt} p={p} N={N} rows={len(all_rows)} elapsed={time.time()-t0:.0f}s", flush=True)
        if ci % 4 == 0:
            pd.DataFrame(all_rows).to_parquet(args.out, index=False)
    out = pd.DataFrame(all_rows)
    out.to_parquet(args.out, index=False)
    print(f"wrote {args.out}: {out.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

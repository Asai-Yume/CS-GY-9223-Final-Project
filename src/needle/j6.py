"""J6 replay: DeepSeek is the oracle; gold is only the evaluator.

Every table is the same J3/J4 table (same table seeds and run seeds) restricted to
the four labeled filters.  S2/S3/S4 receive only DeepSeek labels; the evaluator
reads gold separately.  S5b receives Jev yeses and DeepSeek verification.
"""

from __future__ import annotations

import argparse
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

from .cache import read_cache
from .certify import BUDGETS, R_STAR, allocation, recall_lb, stratify_scores
from .config import CACHE, DATA_PROCESSED, LABEL_CACHE, REPORTS
from .j3 import cells as j3_cells, load_embedding
from .j4 import DiscoveryState, select_batch
from .tables import make_table

FILTERS = {"toxic.toxic", "jigsaw.threat", "dbpedia.film", "dbpedia.organism"}
TABLE_SEEDS = list(range(5))
S2_RUN_SEEDS = list(range(20))
S3_RUN_SEEDS = list(range(20))
S4_RUN_SEEDS = list(range(4))


def _lr():
    return LogisticRegression(class_weight="balanced", max_iter=1000)


def score_mask(mask: np.ndarray, y: np.ndarray) -> dict:
    mask = np.asarray(mask, dtype=bool)
    y = np.asarray(y, dtype=np.int8)
    tp = int(np.sum(mask & (y == 1)))
    fp = int(np.sum(mask & (y == 0)))
    fn = int(np.sum((~mask) & (y == 1)))
    tn = int(np.sum((~mask) & (y == 0)))
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    f1_pos = f1
    f1_neg = 2 * tn / (2 * tn + fp + fn) if (2 * tn + fp + fn) > 0 else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": float(precision), "recall": float(recall),
            "f1": float(f1), "macro_f1": float((f1_pos + f1_neg) / 2)}


def _record(cell, table_seed, run_seed, method, n, budget, K, ds_y, gold_y,
            mask, labels_training, labels_audit, labels_fallback, accepted,
            jev_calls=0, ds_calls=None, one_class=False):
    ds = score_mask(mask, ds_y)
    gd = score_mask(mask, gold_y)
    out_yes = np.asarray(mask, dtype=bool) & (np.asarray(ds_y) == 1)
    if ds_calls is None:
        ds_calls = int(labels_training + labels_audit + labels_fallback)
    return {
        "dataset": cell.dataset, "filter": cell.filter_id, "p": cell.p, "N": cell.N,
        "table_seed": table_seed, "run_seed": run_seed, "method": method, "n": n,
        "budget": budget, "K": int(K), "ds_pos": int(ds_y.sum()), "gold_pos": int(gold_y.sum()),
        "accepted": bool(accepted), "one_class": bool(one_class),
        "labels_training": int(labels_training), "labels_audit": int(labels_audit),
        "labels_fallback": int(labels_fallback),
        "labels_total": int(labels_training + labels_audit + labels_fallback),
        "ds_calls": int(ds_calls), "jev_calls": int(jev_calls),
        "recall_ds": ds["recall"], "precision_ds": ds["precision"], "f1_ds": ds["f1"],
        "macro_f1_ds": ds["macro_f1"],
        "recall_gold": gd["recall"], "precision_gold": gd["precision"], "f1_gold": gd["f1"],
        "macro_f1_gold": gd["macro_f1"],
        "output_rows": int(np.asarray(mask, dtype=bool).sum()),
        "output_labeler_yes": int(out_yes.sum()),
        "output_labeler_yes_gold_neg": int((out_yes & (np.asarray(gold_y) == 0)).sum()),
        "gold_below_90": bool(accepted and gd["recall"] < 0.90),
    }


def actual_audit(scores: np.ndarray, U_idx: np.ndarray, known: np.ndarray, K: int,
                 ds_y: np.ndarray, rng: np.random.Generator, budgets=BUDGETS):
    strata = stratify_scores(scores)
    N_h = strata.sizes
    U_idx = np.asarray(U_idx, dtype=np.int64)
    out = []
    for budget in budgets:
        n_h = allocation(N_h, strata.means, budget)
        audit_sets = []
        x_h = []
        for h in range(5):
            idx = strata.indices[h]
            take = int(n_h[h])
            if take >= len(idx):
                sel = idx
            else:
                sel = rng.choice(idx, size=take, replace=False)
            rows = U_idx[sel]
            audit_sets.append(rows)
            x_h.append(int(ds_y[rows].sum()))
        x_h = np.asarray(x_h, dtype=np.int64)
        lb, a_lb, b_ub, r = recall_lb(N_h, n_h, x_h, K)
        accepted = bool(lb >= R_STAR)
        audit_idx = int(n_h.sum())
        mask = np.zeros(len(ds_y), dtype=bool)
        if accepted:
            mask[known & (ds_y == 1)] = True
            mask[U_idx[strata.indices[0]]] = True
            for h in range(1, 5):
                rows = audit_sets[h]
                mask[rows[ds_y[rows] == 1]] = True
            fallback = 0
        else:
            mask = ds_y == 1
            fallback = int(len(U_idx) - audit_idx)
        out.append({"budget": int(budget), "accepted": accepted, "mask": mask,
                    "labels_audit": audit_idx, "labels_fallback": fallback,
                    "recall_lb": float(lb), "n_h": n_h, "x_h": x_h,
                    "a_lb": float(a_lb), "b_ub": float(b_ub), "r": int(r)})
    return out


def _one_class_records(cell, table_seed, run_seed, method, n, K, ds_y, gold_y, checkpoint=1000):
    rows = []
    for b in BUDGETS:
        rows.append(_record(cell, table_seed, run_seed, method, n, b, K, ds_y, gold_y,
                            ds_y == 1, 1000 if method == "S4" else n, 0,
                            (cell.N - (1000 if method == "S4" else n)), False, one_class=True))
    return rows


def run_s2s3(cell, X, ds_y, gold_y, table_seed, run_seed, n):
    N = len(ds_y)
    perm = np.random.default_rng(run_seed).permutation(N)
    sample, rest = perm[:n], perm[n:]
    K = int(ds_y[sample].sum())
    rows = []
    if K == 0 or K == n:
        rows.append(_record(cell, table_seed, run_seed, "S2", n, np.nan, K, ds_y, gold_y,
                            ds_y == 1, n, 0, N - n, False, one_class=True))
        for b in BUDGETS:
            rows.append(_record(cell, table_seed, run_seed, "S3", 1000, b, K, ds_y, gold_y,
                                ds_y == 1, 1000, 0, N - 1000, False, one_class=True))
        return rows
    model = _lr().fit(X[sample], ds_y[sample])
    acc = float(model.score(X[sample], ds_y[sample]))
    scores = model.predict_proba(X[rest])[:, 1].astype(float)
    s2_accept = bool(acc >= 0.90)
    s2_mask = np.zeros(N, dtype=bool)
    s2_mask[sample[ds_y[sample] == 1]] = True
    if s2_accept:
        s2_mask[rest[scores >= 0.5]] = True
    else:
        s2_mask = ds_y == 1
    rows.append(_record(cell, table_seed, run_seed, "S2", n, np.nan, K, ds_y, gold_y,
                        s2_mask, n, 0, 0 if s2_accept else N - n, s2_accept))
    if n == 1000:
        known = np.zeros(N, dtype=bool)
        known[sample] = True
        for cr in actual_audit(scores, rest, known, K, ds_y,
                               np.random.default_rng([table_seed, run_seed, 41])):
            rows.append(_record(cell, table_seed, run_seed, "S3", 1000, cr["budget"], K,
                                ds_y, gold_y, cr["mask"], 1000, cr["labels_audit"],
                                cr["labels_fallback"], cr["accepted"]))
    return rows


def run_s4(cell, X, ds_y, gold_y, sim, table_seed, run_seed):
    N = len(ds_y)
    state = DiscoveryState(X, ds_y, None)
    # DiscoveryState expects an oracle; use a tiny adapter instead of gold.
    class _Oracle:
        def label_indices(self, idx):
            return np.asarray(ds_y)[np.asarray(idx, dtype=int)]
        def count_positive_indices(self, idx):
            return int(np.asarray(ds_y)[np.asarray(idx, dtype=int)].sum())
    state.oracle = _Oracle()
    state.meter.oracle = state.oracle
    rng = np.random.default_rng([table_seed, run_seed, 9])
    for _ in range(20):
        state.buy(select_batch(state, sim, rng))
        if state.meter.total_charged >= 1000:
            break
    K = state.positives
    if K == 0 or state.negatives == 0:
        return _one_class_records(cell, table_seed, run_seed, "S4", 1000, K, ds_y, gold_y)
    known = state.known
    U_idx = np.flatnonzero(~known)
    model = state.train()
    scores = model.predict_proba(X[U_idx])[:, 1].astype(float)
    rows = []
    for cr in actual_audit(scores, U_idx, known, K, ds_y,
                           np.random.default_rng([table_seed, run_seed, 51])):
        rows.append(_record(cell, table_seed, run_seed, "S4", 1000, cr["budget"], K,
                            ds_y, gold_y, cr["mask"], 1000, cr["labels_audit"],
                            cr["labels_fallback"], cr["accepted"]))
    return rows


def run_s5b(cell, table_seed, ds_y, gold_y, jev):
    mask = (jev >= 0.5) & (ds_y == 1)
    yes = int((jev >= 0.5).sum())
    return [_record(cell, table_seed, 0, "S5b", np.nan, np.nan, int(ds_y.sum()), ds_y, gold_y,
                    mask, 0, 0, yes, True, jev_calls=len(jev), ds_calls=yes)]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default=str(REPORTS / "j6_runs.parquet"))
    args = parser.parse_args(argv)
    llm = read_cache(LABEL_CACHE / "deepseek.parquet")
    llm = llm[(llm["run"] == 1) & (llm["status"] == "ok") & (llm["prompt_id"] == "j5_v1")]
    lmap = {(d, p): g.set_index("row_id")["value"] for (d, p), g in llm.groupby(["dataset", "predicate_id"])}
    jev = read_cache(LABEL_CACHE / "jev.parquet")
    jev = jev[(jev["run"] == 1) & (jev["status"] == "ok")]
    jmap = {(d, p): g.set_index("row_id")["value"] for (d, p), g in jev.groupby(["dataset", "predicate_id"])}
    fv = np.load(CACHE / "embeddings" / "filter_texts.npy").astype(np.float32)
    fids = [str(x) for x in np.load(CACHE / "embeddings" / "filter_texts_ids.npy", allow_pickle=False)]
    fmap = {k: fv[i] for i, k in enumerate(fids)}

    all_cells = [c for c in j3_cells() if c.filter_id in FILTERS]
    if args.limit:
        all_cells = all_cells[: args.limit]
    pools, indexes, vecs = {}, {}, {}
    for c in all_cells:
        if c.dataset not in pools:
            pools[c.dataset] = pd.read_parquet(DATA_PROCESSED / f"{c.dataset}.parquet")
            vecs[c.dataset], _, indexes[c.dataset] = load_embedding(c.dataset)
    rows = []
    t0 = time.time()
    for ci, cell in enumerate(all_cells, 1):
        pred = cell.filter_id
        if (cell.dataset, pred) not in lmap:
            raise RuntimeError(f"missing DeepSeek labels for {cell.dataset}/{pred}")
        gold_col = {"dbpedia.film": "gold_film", "dbpedia.organism": "gold_organism"}.get(pred, "gold_" + pred.split(".")[-1])
        pool = pools[cell.dataset]
        for ts in TABLE_SEEDS:
            table = make_table(cell.dataset, pred, cell.p, cell.N, ts, pool=pool)
            if table is None:
                continue
            frame = table.frame
            pos = indexes[cell.dataset].reindex(frame.row_id.astype(str)).to_numpy()
            X = np.asarray(vecs[cell.dataset][pos.astype(np.int64)], dtype=np.float32)
            ds_y = lmap[(cell.dataset, pred)].reindex(frame.row_id.astype(str)).to_numpy()
            if np.isnan(ds_y).any():
                raise RuntimeError(f"missing DeepSeek label in {pred}")
            ds_y = ds_y.astype(np.int8)
            gold_y = frame[gold_col].to_numpy(dtype=np.int8)
            jev_y = jmap[(cell.dataset, pred)].reindex(frame.row_id.astype(str)).to_numpy()
            if np.isnan(jev_y).any():
                raise RuntimeError(f"missing Jev label in {pred}")
            for rs in S2_RUN_SEEDS:
                rows.extend(run_s2s3(cell, X, ds_y, gold_y, ts, rs, 200))
            for rs in S3_RUN_SEEDS:
                rows.extend(run_s2s3(cell, X, ds_y, gold_y, ts, rs, 1000))
            sim = X @ fmap[pred]
            for rs in S4_RUN_SEEDS:
                rows.extend(run_s4(cell, X, ds_y, gold_y, sim, ts, rs))
            rows.extend(run_s5b(cell, ts, ds_y, gold_y, jev_y))
        print(f"[{ci}/{len(all_cells)}] {pred} p={cell.p} N={cell.N} rows={len(rows)} elapsed={time.time()-t0:.0f}s", flush=True)
        if ci % 2 == 0:
            pd.DataFrame(rows).to_parquet(args.out, index=False)
    out = pd.DataFrame(rows)
    out.to_parquet(args.out, index=False)
    print(f"wrote {args.out}: {out.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""J3: embedding-based ease metrics and the S2 Chung proxy grid.

Everything after the saved embeddings runs on the CPU. No API calls.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass

# Each joblib thread runs one logistic regression; keep BLAS single-threaded.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .cache import read_cache
from .config import CACHE, DATA_PROCESSED, REPORTS, datasets_config
from .harness import Evaluator, GoldOracle, make_strategy_input
from .s5 import s5_metrics
from .strategies import h1_signals, s1, s2_chung, s5b_perfect_verifier
from .tables import make_table

EMB_DIR = CACHE / "embeddings"
SEEDS = [0, 1, 2, 3, 4]
RUN_SEEDS = list(range(20))
N_S2 = [200, 1000]
N_GRID = 100_000
N_TOXIC_GRID = 40_000
DATASETS = ["toxic", "jigsaw", "dbpedia"]


@dataclass(frozen=True)
class Cell:
    dataset: str
    filter_id: str
    p: float
    N: int


def _pred_cfg(dataset: str, filter_id: str) -> dict:
    return datasets_config()["datasets"][dataset]["predicates"][filter_id]


def cells() -> list[Cell]:
    cfg = datasets_config()
    out: list[Cell] = []
    # Jigsaw: the J2 grid, with threat stopping at 0.25%.
    jig = {"jigsaw.threat": [0.001, 0.0025],
           "jigsaw.identity_hate": [0.001, 0.0025, 0.005, 0.01],
           "jigsaw.severe_toxic": [0.001, 0.0025, 0.005, 0.01]}
    for pid, ps in jig.items():
        for p in ps:
            out.append(Cell("jigsaw", pid, p, N_GRID))
    # DBpedia: the J2 grid.
    for pid in cfg["datasets"]["dbpedia"]["predicates"]:
        for p in [0.001, 0.005, 0.01, 0.05, 0.10]:
            out.append(Cell("dbpedia", pid, p, N_GRID))
    # Toxic: natural prevalence plus the new 40K grid.
    stats = json.loads((REPORTS / "data_stats_j1.json").read_text())["datasets"]["toxic"]
    p_nat = stats["predicates"]["toxic.toxic"]["positives"] / stats["rows"]
    out.append(Cell("toxic", "toxic.toxic", p_nat, stats["rows"]))
    for p in [0.001, 0.005, 0.01, 0.05]:
        out.append(Cell("toxic", "toxic.toxic", p, N_TOXIC_GRID))
    return out


def load_embedding(dataset: str) -> tuple[np.ndarray, np.ndarray, pd.Series]:
    vec = np.load(EMB_DIR / f"{dataset}.npy", mmap_mode="r")
    ids = np.load(EMB_DIR / f"{dataset}_row_ids.npy", allow_pickle=False)
    ids = np.asarray([str(x) for x in ids])
    index = pd.Series(np.arange(len(ids)), index=ids)
    return vec, ids, index


def _noul_map(cache: pd.DataFrame) -> dict[str, pd.Series]:
    run1 = cache[(cache["run"] == 1) & (cache["status"] == "ok")]
    return {pid: g.set_index("row_id")["value"] for pid, g in run1.groupby("predicate_id")}


def _pool_for(dataset: str, filter_id: str, cache: pd.DataFrame, noul: dict[str, pd.Series]) -> pd.DataFrame:
    cfg = datasets_config()
    pool = pd.read_parquet(DATA_PROCESSED / f"{dataset}.parquet", columns=["row_id", "subtype", _pred_cfg(dataset, filter_id)["gold_column"]])
    pool = pool.merge(
        noul[filter_id].rename("noul").reset_index(),
        on="row_id",
        how="left",
        validate="one_to_one",
    )
    if pool["noul"].isna().any():
        raise RuntimeError(f"{filter_id}: missing Jev values")
    return pool


def run_s2_cell(cell: Cell, table_seed: int, vec, index: pd.Series, pool: pd.DataFrame) -> tuple[list[dict], dict, dict, dict, dict]:
    gold_col = _pred_cfg(cell.dataset, cell.filter_id)["gold_column"]
    table = make_table(cell.dataset, cell.filter_id, cell.p, cell.N, table_seed, pool=pool)
    if table is None:
        return [], {}, {}, {}, {}
    frame = table.frame
    row_ids = frame["row_id"].astype(str).to_numpy()
    positions = index.reindex(row_ids).to_numpy()
    if np.isnan(positions).any():
        raise RuntimeError(f"{cell.filter_id}: embedding row_id mapping missing")
    positions = positions.astype(np.int64)
    X = np.asarray(vec[positions], dtype=np.float32)
    gold = {r: int(v) for r, v in zip(row_ids, frame[gold_col].to_numpy())}
    evaluator = Evaluator(gold)
    noul = frame["noul"].to_numpy(dtype=float)

    # S1: label every row.
    oracle = GoldOracle(gold)
    inputs = make_strategy_input(pd.DataFrame({"row_id": row_ids}), X, oracle, cell.dataset, cell.filter_id)
    r1 = s1(inputs)
    m1 = evaluator.metrics(r1.output_ids, row_ids)

    # S5 and S5b from the cached Jev values.
    yes = np.asarray(noul >= 0.5, dtype=bool)
    m5 = s5_metrics(np.asarray([gold[r] for r in row_ids]), noul)
    b5 = s5b_perfect_verifier(yes, evaluator, row_ids)

    s1_row = {
        "dataset": cell.dataset, "filter": cell.filter_id, "p": cell.p, "N": cell.N,
        "table_seed": table_seed, "strategy": "S1",
        "recall": m1["recall"], "precision": m1["precision"], "f1": m1["f1"],
        "labels": r1.labels_used, "jev_calls": 0,
    }
    s5_row = {
        "dataset": cell.dataset, "filter": cell.filter_id, "p": cell.p, "N": cell.N,
        "table_seed": table_seed, "strategy": "S5",
        "recall": m5["tpr"], "precision": m5["precision"], "f1": m5["f1"],
        "labels": 0, "jev_calls": len(row_ids), "jev_yeses": int(yes.sum()),
    }
    s5b_row = {
        "dataset": cell.dataset, "filter": cell.filter_id, "p": cell.p, "N": cell.N,
        "table_seed": table_seed, "strategy": "S5b",
        "recall": b5["recall"], "precision": 1.0, "f1": b5["f1"],
        "labels": b5["verification_labels"], "jev_calls": len(row_ids),
        "jev_yeses": int(yes.sum()),
    }

    s2_rows = []
    for run_seed in RUN_SEEDS:
        for n in N_S2:
            oracle = GoldOracle(gold)
            inputs = make_strategy_input(pd.DataFrame({"row_id": row_ids}), X, oracle, cell.dataset, cell.filter_id)
            result = s2_chung(inputs, n=n, run_seed=run_seed)
            delivered = evaluator.metrics(result.output_ids, row_ids)
            if result.proxy_remaining_ids is not None and result.proxy_remaining_pred is not None:
                proxy_sel = result.proxy_remaining_ids[result.proxy_remaining_pred == 1]
                proxy = evaluator.metrics(proxy_sel, result.proxy_remaining_ids)
            else:
                proxy = {"precision": float("nan"), "recall": float("nan"), "f1": float("nan"), "tp": 0, "fp": 0, "fn": 0}
            false_accept = bool(result.accepted and proxy["recall"] == proxy["recall"] and proxy["recall"] < 0.90)
            extra = result.extra or {}
            s2_rows.append({
                "dataset": cell.dataset, "filter": cell.filter_id, "p": cell.p, "N": cell.N,
                "table_seed": table_seed, "run_seed": run_seed, "n": n,
                "strategy": "S2", "decision": result.decision, "accepted": bool(result.accepted),
                "one_class": result.decision == "one_class", "sample_accuracy": result.sample_accuracy,
                "n_pos_sample": result.n_pos_sample, "n_pos_frac": result.n_pos_sample / n,
                "labels": result.labels_used,
                "delivered_precision": delivered["precision"], "delivered_recall": delivered["recall"],
                "delivered_f1": delivered["f1"],
                "proxy_precision": proxy["precision"], "proxy_recall": proxy["recall"],
                "proxy_f1": proxy["f1"], "false_accept": false_accept,
                **extra,
            })
    return s2_rows, s1_row, s5_row, s5b_row, {"table_seed": table_seed, "n_pos": table.n_pos}


def run_ease(cache: pd.DataFrame) -> pd.DataFrame:
    cfg = datasets_config()
    rows = []
    for ds in DATASETS:
        vec, ids, index = load_embedding(ds)
        for pid, pred in cfg["datasets"][ds]["predicates"].items():
            pool = pd.read_parquet(DATA_PROCESSED / f"{ds}.parquet", columns=["row_id", pred["gold_column"]])
            pos_ids = pool.loc[pool[pred["gold_column"]] == 1, "row_id"].astype(str).to_numpy()
            neg_ids = pool.loc[pool[pred["gold_column"]] == 0, "row_id"].astype(str).to_numpy()
            p_idx = index.reindex(pos_ids).to_numpy()
            n_idx = index.reindex(neg_ids).to_numpy()
            mu1 = np.asarray(vec[p_idx], dtype=np.float32).mean(axis=0)
            mu0 = np.asarray(vec[n_idx], dtype=np.float32).mean(axis=0)
            between = float(np.linalg.norm(mu1 - mu0))
            x1 = np.asarray(vec[p_idx], dtype=np.float32)
            x0 = np.asarray(vec[n_idx], dtype=np.float32)
            within = float((np.sum((x1 - mu1) ** 2) + np.sum((x0 - mu0) ** 2)) / (len(x1) + len(x0)))
            sep = between / within if within > 0 else float("nan")

            rng = np.random.default_rng(0)
            n_pos = min(1000, len(p_idx))
            n_neg = min(1000, n_pos, len(n_idx))
            sample_pos = rng.choice(p_idx, size=n_pos, replace=False)
            sample_neg = rng.choice(n_idx, size=n_neg, replace=False)
            idx = np.concatenate([sample_pos, sample_neg])
            y = np.concatenate([np.ones(n_pos, dtype=np.int8), np.zeros(n_neg, dtype=np.int8)])
            Xs = np.asarray(vec[idx], dtype=np.float32)
            if n_pos >= 5 and n_neg >= 5:
                cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
                proba = cross_val_predict(
                    LogisticRegression(class_weight="balanced", max_iter=1000),
                    Xs, y, cv=cv, method="predict_proba",
                )[:, 1]
                cv_auc = float(roc_auc_score(y, proba))
            else:
                cv_auc = float("nan")
            rows.append({
                "dataset": ds, "filter": pid, "positives": len(p_idx), "negatives": len(n_idx),
                "separability": sep, "cv_auc_balanced": cv_auc,
                "cv_n_pos": n_pos, "cv_n_neg": n_neg,
            })
    return pd.DataFrame(rows)


def aggregate(s2: pd.DataFrame, s1: pd.DataFrame, s5: pd.DataFrame, s5b: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    group = ["dataset", "filter", "p", "N", "n"]
    agg = s2.groupby(group, as_index=False).agg(
        runs=("run_seed", "count"),
        accept_rate=("accepted", "mean"),
        fallback_rate=("decision", lambda s: float((s == "fell_back").mean())),
        one_class_rate=("one_class", "mean"),
        false_accept_rate=("false_accept", "mean"),
        sample_accuracy_mean=("sample_accuracy", "mean"),
        labels_mean=("labels", "mean"),
        n_pos_mean=("n_pos_sample", "mean"),
        delivered_recall_mean=("delivered_recall", "mean"),
        delivered_precision_mean=("delivered_precision", "mean"),
        delivered_f1_mean=("delivered_f1", "mean"),
        proxy_recall_mean=("proxy_recall", "mean"),
        proxy_recall_min=("proxy_recall", "min"),
        proxy_recall_max=("proxy_recall", "max"),
        proxy_precision_mean=("proxy_precision", "mean"),
        proxy_precision_min=("proxy_precision", "min"),
        proxy_precision_max=("proxy_precision", "max"),
        proxy_f1_mean=("proxy_f1", "mean"),
        proxy_f1_min=("proxy_f1", "min"),
        proxy_f1_max=("proxy_f1", "max"),
    )
    s1m = s1.groupby(["dataset", "filter", "p", "N"], as_index=False).agg(
        s1_recall=("recall", "mean"), s1_precision=("precision", "mean"), s1_f1=("f1", "mean"),
        s1_labels=("labels", "mean"),
    )
    s5m = s5.groupby(["dataset", "filter", "p", "N"], as_index=False).agg(
        s5_recall=("recall", "mean"), s5_precision=("precision", "mean"), s5_f1=("f1", "mean"),
        s5_labels=("labels", "mean"), s5_jev_calls=("jev_calls", "mean"),
    )
    s5bm = s5b.groupby(["dataset", "filter", "p", "N"], as_index=False).agg(
        s5b_recall=("recall", "mean"), s5b_precision=("precision", "mean"), s5b_f1=("f1", "mean"),
        s5b_labels=("labels", "mean"), s5b_jev_calls=("jev_calls", "mean"),
    )
    comp = s1m.merge(s5m, on=["dataset", "filter", "p", "N"]).merge(s5bm, on=["dataset", "filter", "p", "N"])
    for n in N_S2:
        sub = agg[agg["n"] == n].rename(columns={
            "delivered_recall_mean": f"s2_{n}_recall",
            "delivered_precision_mean": f"s2_{n}_precision",
            "delivered_f1_mean": f"s2_{n}_f1",
            "labels_mean": f"s2_{n}_labels",
            "accept_rate": f"s2_{n}_accept_rate",
            "false_accept_rate": f"s2_{n}_false_accept_rate",
            "one_class_rate": f"s2_{n}_one_class_rate",
            "proxy_recall_mean": f"s2_{n}_proxy_recall",
        })[["dataset", "filter", "p", "N", f"s2_{n}_recall", f"s2_{n}_precision", f"s2_{n}_f1",
            f"s2_{n}_labels", f"s2_{n}_accept_rate", f"s2_{n}_false_accept_rate",
            f"s2_{n}_one_class_rate", f"s2_{n}_proxy_recall"]]
        comp = comp.merge(sub, on=["dataset", "filter", "p", "N"])
    return agg, comp


def h1_relation(s2: pd.DataFrame) -> pd.DataFrame:
    d = s2[s2["proxy_recall"].notna()].copy()
    d["failure"] = (d["proxy_recall"] < 0.90).astype(int)
    rows = []
    for sig in ["n_pos_sample", "n_pos_frac", "cv_auc", "mean_pair_cos_pos", "knn_purity"]:
        v = d[sig].to_numpy(dtype=float)
        f = d["failure"].to_numpy(dtype=int)
        ok = np.isfinite(v)
        v, f = v[ok], f[ok]
        if len(v) == 0 or len(np.unique(f)) < 2:
            corr = float("nan")
            auc = float("nan")
        else:
            corr = float(np.corrcoef(v, f)[0, 1])
            auc = float(roc_auc_score(f, v))
        rows.append({
            "signal": sig,
            "n_runs": int(len(v)),
            "failure_rate": float(f.mean()) if len(f) else float("nan"),
            "mean_failure": float(v[f == 1].mean()) if (f == 1).any() else float("nan"),
            "mean_success": float(v[f == 0].mean()) if (f == 0).any() else float("nan"),
            "point_biserial_corr": corr,
            "univariate_auc": auc,
        })
    return pd.DataFrame(rows)


def figure(agg: pd.DataFrame) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = []
    fig, axes = plt.subplots(3, 1, figsize=(8, 11), sharex=True)
    for ax, ds in zip(axes, DATASETS):
        sub = agg[agg["dataset"] == ds].copy()
        # One point per (p, n): average the filters at that p for readability.
        g = sub.groupby(["p", "n"], as_index=False).agg(
            proxy=("proxy_recall_mean", "mean"),
            accept=("accept_rate", "mean"),
            false=("false_accept_rate", "mean"),
        )
        for n, style in [(200, "-"), (1000, "--")]:
            s = g[g["n"] == n].sort_values("p")
            ax.plot(s["p"], s["proxy"], style, marker="o", label=f"proxy recall n={n}")
            ax.plot(s["p"], s["accept"], ":", marker=".", label=f"accept n={n}")
            ax.plot(s["p"], s["false"], "-.", marker=".", label=f"false accept n={n}")
        ax.set_xscale("log")
        ax.set_ylim(0, 1.02)
        ax.set_ylabel("rate")
        ax.set_title(ds)
        ax.grid(alpha=0.25, which="both")
    axes[-1].set_xlabel("true prevalence (log scale)")
    axes[0].legend(fontsize=6, ncol=2, loc="best")
    fig.suptitle("S2 proxy-only recall, acceptance and false-accept vs prevalence", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    png = REPORTS / "figures" / "j3_s2_proxy_recall.png"
    png.parent.mkdir(parents=True, exist_ok=True)
    pdf = png.with_suffix(".pdf")
    fig.savefig(png, dpi=200)
    fig.savefig(pdf)
    plt.close(fig)
    out += [str(png), str(pdf)]
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="debug: first N cells")
    parser.add_argument("--jobs", type=int, default=5, help="threads for the 5 table seeds")
    args = parser.parse_args(argv)
    REPORTS.mkdir(parents=True, exist_ok=True)
    cache = read_cache()
    noul = _noul_map(cache)
    all_s2, all_s1, all_s5, all_s5b, diag = [], [], [], [], []
    cell_list = cells()
    if args.limit:
        cell_list = cell_list[: args.limit]
    t0 = time.perf_counter()
    for i, cell in enumerate(cell_list, 1):
        ds = cell.dataset
        vec, ids, index = load_embedding(ds)
        pool = _pool_for(ds, cell.filter_id, cache, noul)
        tcell = time.perf_counter()
        with ThreadPoolExecutor(max_workers=args.jobs) as ex:
            futures = [
                ex.submit(run_s2_cell, cell, table_seed, vec, index, pool)
                for table_seed in SEEDS
            ]
            results = [f.result() for f in futures]
        for s2, r1, r5, r5b, d in results:
            all_s2 += s2
            if r1:
                all_s1.append(r1); all_s5.append(r5); all_s5b.append(r5b); diag.append(d)
        print(
            f"[{i}/{len(cell_list)}] {cell.filter_id} p={cell.p} N={cell.N} "
            f"cell {time.perf_counter()-tcell:.1f}s elapsed {time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    s2 = pd.DataFrame(all_s2)
    s1 = pd.DataFrame(all_s1)
    s5 = pd.DataFrame(all_s5)
    s5b = pd.DataFrame(all_s5b)
    agg, comp = aggregate(s2, s1, s5, s5b)
    h1 = h1_relation(s2)
    ease = run_ease(cache)
    s2.to_parquet(REPORTS / "j3_s2_runs.parquet", index=False)
    s1.to_csv(REPORTS / "j3_s1_runs.csv", index=False)
    s5.to_csv(REPORTS / "j3_s5_runs.csv", index=False)
    s5b.to_csv(REPORTS / "j3_s5b_runs.csv", index=False)
    agg.to_csv(REPORTS / "j3_s2_agg.csv", index=False)
    comp.to_csv(REPORTS / "j3_comparison.csv", index=False)
    h1.to_csv(REPORTS / "j3_h1.csv", index=False)
    ease.to_csv(REPORTS / "j3_ease.csv", index=False)
    figs = figure(agg)
    summary = {
        "cells": len(cell_list),
        "s2_runs": len(s2),
        "table_seeds": SEEDS,
        "run_seeds": RUN_SEEDS,
        "n_values": N_S2,
        "figures": figs,
        "elapsed_s": time.perf_counter() - t0,
    }
    (REPORTS / "j3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

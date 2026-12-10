"""S5 Jev baseline evaluation at natural prevalence and on prevalence tables.

Gold labels are read only here, for evaluation. S5 = rows with noul >= 0.5.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from .cache import read_cache
from .config import DATA_PROCESSED, REPORTS, datasets_config
from .tables import make_table

Z95 = norm.ppf(0.975)
GRID_SEEDS = [0, 1, 2, 3, 4]
N_GRID = 100_000
J1_PROBE_CALLS_PER_S = 314.4230902256254


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def s5_metrics(gold, noul, threshold: float = 0.5) -> dict:
    gold = np.asarray(gold, dtype=int)
    noul = np.asarray(noul, dtype=float)
    if len(gold) != len(noul):
        raise ValueError("gold and noul lengths differ")
    n = len(gold)
    positives = int(gold.sum())
    negatives = n - positives
    yes = noul >= threshold
    tp = int(np.sum(yes & (gold == 1)))
    fp = int(np.sum(yes & (gold == 0)))
    fn = int(positives - tp)
    tn = int(negatives - fp)
    tpr = tp / positives if positives else float("nan")
    fpr = fp / negatives if negatives else float("nan")
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    f1 = (2 * precision * tpr / (precision + tpr)) if (precision + tpr) > 0 else 0.0
    try:
        auc = float(roc_auc_score(gold, noul)) if len(np.unique(gold)) == 2 else float("nan")
    except ValueError:
        auc = float("nan")
    tpr_ci = wilson(tp, positives)
    fpr_ci = wilson(fp, negatives)
    precision_ci = wilson(tp, tp + fp)
    return {
        "N": n,
        "positives": positives,
        "negatives": negatives,
        "jev_yeses": int(yes.sum()),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "tpr": tpr,
        "tpr_ci_lo": tpr_ci[0],
        "tpr_ci_hi": tpr_ci[1],
        "fpr": fpr,
        "fpr_ci_lo": fpr_ci[0],
        "fpr_ci_hi": fpr_ci[1],
        "precision": precision,
        "precision_ci_lo": precision_ci[0],
        "precision_ci_hi": precision_ci[1],
        "f1": f1,
        "roc_auc": auc,
        "mean_noul_pos": float(noul[gold == 1].mean()) if positives else float("nan"),
        "mean_noul_neg": float(noul[gold == 0].mean()) if negatives else float("nan"),
    }


def load_run1() -> pd.DataFrame:
    cache = read_cache()
    return cache[(cache["run"] == 1) & (cache["status"] == "ok")].copy()


def load_cache_all_run1() -> pd.DataFrame:
    cache = read_cache()
    return cache[cache["run"] == 1].copy()


def _pred_cfg(predicate_id: str) -> tuple[str, dict]:
    dataset = predicate_id.split(".")[0]
    cfg = datasets_config()
    return dataset, cfg["datasets"][dataset]["predicates"][predicate_id]


def filter_frame(predicate_id: str, cache: pd.DataFrame, ok_only: bool = True) -> tuple[pd.DataFrame, dict]:
    dataset, pred_cfg = _pred_cfg(predicate_id)
    pool = pd.read_parquet(
        DATA_PROCESSED / f"{dataset}.parquet",
        columns=["row_id", pred_cfg["gold_column"], "subtype"],
    )
    sub = cache[cache["predicate_id"] == predicate_id][["row_id", "value", "tokens_in", "status"]]
    merged = pool.merge(sub, on="row_id", how="left", validate="one_to_one")
    status_counts = merged["status"].fillna("missing").value_counts().to_dict()
    if ok_only:
        merged = merged[merged["status"] == "ok"].copy()
    return merged, {"status_counts": {k: int(v) for k, v in status_counts.items()}}


def evaluate_natural(cache: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    cfg = datasets_config()
    rows = []
    threshold_rows = []
    details: dict = {"thresholds": {}, "filters": {}}
    for dataset, ds_cfg in cfg["datasets"].items():
        for pred_id in ds_cfg["predicates"]:
            merged, meta = filter_frame(pred_id, cache)
            gold_col = ds_cfg["predicates"][pred_id]["gold_column"]
            metrics = s5_metrics(merged[gold_col], merged["value"])
            row = {
                "dataset": dataset,
                "predicate_id": pred_id,
                **meta["status_counts"],
                **metrics,
            }
            rows.append(row)
            details["filters"][pred_id] = row
            for t in (0.3, 0.5, 0.7):
                m = s5_metrics(merged[gold_col], merged["value"], threshold=t)
                threshold_rows.append(
                    {
                        "dataset": dataset,
                        "predicate_id": pred_id,
                        "threshold": t,
                        "tp": m["tp"], "fp": m["fp"], "tn": m["tn"], "fn": m["fn"],
                        "tpr": m["tpr"], "fpr": m["fpr"],
                        "precision": m["precision"], "f1": m["f1"], "roc_auc": m["roc_auc"],
                    }
                )
    natural = pd.DataFrame(rows).sort_values(["dataset", "predicate_id"])
    thresholds = pd.DataFrame(threshold_rows).sort_values(["dataset", "predicate_id", "threshold"])
    REPORTS.mkdir(parents=True, exist_ok=True)
    natural.to_csv(REPORTS / "j2_s5_natural.csv", index=False)
    thresholds.to_csv(REPORTS / "j2_s5_natural_thresholds.csv", index=False)
    (REPORTS / "j2_s5_natural.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    return natural, thresholds, details


def grid_spec() -> dict[str, list[float]]:
    return {
        "jigsaw": [0.001, 0.0025, 0.005, 0.01],
        "dbpedia": [0.001, 0.005, 0.01, 0.05, 0.10],
    }


def _throughput() -> float:
    path = REPORTS / "j2_full_pass_stats.json"
    if path.exists():
        stats = json.loads(path.read_text())
        tput = stats.get("total", {}).get("calls_per_s")
        if tput:
            return float(tput)
    return J1_PROBE_CALLS_PER_S


def evaluate_grid(cache: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    cfg = datasets_config()
    tput = _throughput()
    seed_rows = []
    skipped = []
    for dataset, ps in grid_spec().items():
        pool = pd.read_parquet(
            DATA_PROCESSED / f"{dataset}.parquet",
            columns=["row_id", "subtype", *[p["gold_column"] for p in cfg["datasets"][dataset]["predicates"].values()]],
        )
        for pred_id, pred_cfg in cfg["datasets"][dataset]["predicates"].items():
            sub = cache[cache["predicate_id"] == pred_id][["row_id", "value", "tokens_in"]]
            merged_pool = pool.merge(sub, on="row_id", how="left", validate="one_to_one")
            for p in ps:
                for seed in GRID_SEEDS:
                    table = make_table(dataset, pred_id, p, N_GRID, seed, pool=merged_pool)
                    if table is None:
                        skipped.append({"dataset": dataset, "predicate_id": pred_id, "p": p, "seed": seed})
                        continue
                    frame = table.frame
                    if frame["value"].isna().any():
                        missing = int(frame["value"].isna().sum())
                        raise RuntimeError(f"{pred_id} p={p} seed={seed}: {missing} selected rows not cached")
                    m = s5_metrics(frame[pred_cfg["gold_column"]], frame["value"])
                    tokens = int(frame["tokens_in"].sum())
                    yes_rate = float((frame["value"] >= 0.5).mean())
                    seed_rows.append(
                        {
                            "dataset": dataset,
                            "predicate_id": pred_id,
                            "p": p,
                            "N": N_GRID,
                            "table_seed": seed,
                            "truth_prevalence": table.prevalence,
                            "positives": m["positives"],
                            "tp": m["tp"], "fp": m["fp"], "tn": m["tn"], "fn": m["fn"],
                            "precision": m["precision"],
                            "recall": m["tpr"],
                            "f1": m["f1"],
                            "roc_auc": m["roc_auc"],
                            "jev_yeses": m["jev_yeses"],
                            "yes_rate": yes_rate,
                            "s5b_share": yes_rate,
                            "tokens": tokens,
                            "dollars_0042": tokens * 0.042 / 1e6,
                            "dollars_0040": tokens * 0.040 / 1e6,
                            "latency_s": N_GRID / tput if tput else float("nan"),
                        }
                    )
    per_seed = pd.DataFrame(seed_rows)
    group = per_seed.groupby(["dataset", "predicate_id", "p"], as_index=False)
    cells = group.agg(
        seeds=("table_seed", "nunique"),
        N=("N", "first"),
        truth_prevalence=("truth_prevalence", "mean"),
        positives_mean=("positives", "mean"),
        positives_min=("positives", "min"),
        positives_max=("positives", "max"),
        precision_mean=("precision", "mean"),
        precision_min=("precision", "min"),
        precision_max=("precision", "max"),
        recall_mean=("recall", "mean"),
        recall_min=("recall", "min"),
        recall_max=("recall", "max"),
        f1_mean=("f1", "mean"),
        f1_min=("f1", "min"),
        f1_max=("f1", "max"),
        yes_rate_mean=("yes_rate", "mean"),
        yes_rate_min=("yes_rate", "min"),
        yes_rate_max=("yes_rate", "max"),
        s5b_share_mean=("s5b_share", "mean"),
        s5b_share_min=("s5b_share", "min"),
        s5b_share_max=("s5b_share", "max"),
        tokens_mean=("tokens", "mean"),
        dollars_0042_mean=("dollars_0042", "mean"),
        dollars_0040_mean=("dollars_0040", "mean"),
        latency_s=("latency_s", "first"),
    )

    # Add toxic at natural prevalence as a single-point cell.
    natural, _, _ = evaluate_natural(cache)
    toxic = natural[natural["dataset"] == "toxic"]
    if not toxic.empty:
        t = toxic.iloc[0]
        N = int(t["N"])
        toxic_tokens = int(cache.loc[cache["predicate_id"] == "toxic.toxic", "tokens_in"].fillna(0).sum())
        row = {
            "dataset": "toxic",
            "predicate_id": "toxic.toxic",
            "p": t["positives"] / N,
            "N": N,
            "seeds": 1,
            "truth_prevalence": t["positives"] / N,
            "positives_mean": t["positives"],
            "positives_min": t["positives"],
            "positives_max": t["positives"],
            "precision_mean": t["precision"],
            "precision_min": t["precision"],
            "precision_max": t["precision"],
            "recall_mean": t["tpr"],
            "recall_min": t["tpr"],
            "recall_max": t["tpr"],
            "f1_mean": t["f1"],
            "f1_min": t["f1"],
            "f1_max": t["f1"],
            "yes_rate_mean": t["jev_yeses"] / N,
            "yes_rate_min": t["jev_yeses"] / N,
            "yes_rate_max": t["jev_yeses"] / N,
            "s5b_share_mean": t["jev_yeses"] / N,
            "s5b_share_min": t["jev_yeses"] / N,
            "s5b_share_max": t["jev_yeses"] / N,
            "tokens_mean": toxic_tokens,
            "dollars_0042_mean": toxic_tokens * 0.042 / 1e6,
            "dollars_0040_mean": toxic_tokens * 0.040 / 1e6,
            "latency_s": N / tput if tput else float("nan"),
        }
        cells = pd.concat([pd.DataFrame([row]), cells], ignore_index=True)

    cells = cells.sort_values(["dataset", "p", "predicate_id"]).reset_index(drop=True)
    per_seed.to_csv(REPORTS / "j2_s5_grid.csv", index=False)
    cells.to_csv(REPORTS / "j2_s5_grid_cells.csv", index=False)
    out = {
        "throughput_calls_per_s": tput,
        "N_grid": N_GRID,
        "seeds": GRID_SEEDS,
        "skipped_cells": skipped,
        "cells": cells.to_dict(orient="records"),
    }
    (REPORTS / "j2_s5_grid.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return per_seed, cells, out


def main() -> None:
    cache = load_run1()
    all_run1 = load_cache_all_run1()
    natural, thresholds, _ = evaluate_natural(cache)
    per_seed, cells, _ = evaluate_grid(cache)
    print("natural prevalence")
    print(natural.to_string(index=False))
    print("\ngrid cells")
    print(cells.to_string(index=False))
    print(f"run=1 rows total: {len(all_run1):,}; ok: {len(cache):,}")


if __name__ == "__main__":
    main()

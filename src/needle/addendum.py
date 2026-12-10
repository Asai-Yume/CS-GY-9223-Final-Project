"""J2 addendum: timing, ranking/calibration, cell PR-AUC and cost efficiency.

Reads only the cached labels/log records and the already-written J2 stats. Makes
no API calls.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .cache import read_cache
from .config import DATA_PROCESSED, LABEL_CACHE, REPORTS, datasets_config
from .metrics import brier_score, ece, pr_auc, reliability_curve
from .s5 import filter_frame, grid_spec, s5_metrics
from .tables import make_table

FIG_DIR = REPORTS / "figures"
GRID_SEEDS = [0, 1, 2, 3, 4]
N_GRID = 100_000
CONCURRENCY = 32


def _order() -> list[tuple[str, str]]:
    cfg = datasets_config()
    out = []
    for ds, ds_cfg in cfg["datasets"].items():
        for pid in ds_cfg["predicates"]:
            out.append((ds, pid))
    return out


def _load():
    cache = read_cache()
    run1 = cache[(cache["run"] == 1) & (cache["status"] == "ok")].copy()
    pilot = pd.read_parquet(LABEL_CACHE / "pilot_jobs.parquet", columns=["dataset", "predicate_id", "row_id"])
    pilot_idx = pd.MultiIndex.from_frame(pilot[["dataset", "predicate_id", "row_id"]])
    run1_idx = pd.MultiIndex.from_frame(run1[["dataset", "predicate_id", "row_id"]])
    j2 = run1[~run1_idx.isin(pilot_idx)].copy()
    stats = json.loads((REPORTS / "j2_full_pass_stats.json").read_text())
    return cache, run1, j2, stats


def timing_table(j2: pd.DataFrame, stats: dict) -> pd.DataFrame:
    rows = []
    for ds, pid in _order():
        d = j2[j2["predicate_id"] == pid]
        lat = d["latency_ms"].astype(float).to_numpy()
        wall = float(stats["filters"][pid]["wall_clock_s"])
        rows.append(
            {
                "dataset": ds,
                "filter": pid,
                "calls": int(len(d)),
                "p50_ms": float(np.percentile(lat, 50)),
                "p95_ms": float(np.percentile(lat, 95)),
                "p99_ms": float(np.percentile(lat, 99)),
                "wall_s": wall,
                "serial_s": float(lat.sum() / 1000.0),
                "rows_per_s": float(len(d) / wall) if wall else float("nan"),
                "concurrency": CONCURRENCY,
            }
        )
    total_lat = j2["latency_ms"].astype(float).to_numpy()
    total_wall = float(sum(r["wall_s"] for r in rows))
    rows.append(
        {
            "dataset": "ALL",
            "filter": "ALL",
            "calls": int(len(j2)),
            "p50_ms": float(np.percentile(total_lat, 50)),
            "p95_ms": float(np.percentile(total_lat, 95)),
            "p99_ms": float(np.percentile(total_lat, 99)),
            "wall_s": total_wall,
            "serial_s": float(total_lat.sum() / 1000.0),
            "rows_per_s": float(len(j2) / total_wall) if total_wall else float("nan"),
            "concurrency": CONCURRENCY,
        }
    )
    return pd.DataFrame(rows)


def ranking_calibration(run1: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = datasets_config()
    rows = []
    rel_rows = []
    for ds, pid in _order():
        gold_col = cfg["datasets"][ds]["predicates"][pid]["gold_column"]
        merged, _ = filter_frame(pid, run1)
        gold = merged[gold_col].to_numpy(dtype=int)
        score = merged["value"].to_numpy(dtype=float)
        m = s5_metrics(gold, score)
        rows.append(
            {
                "dataset": ds,
                "filter": pid,
                "N": len(merged),
                "positives": int(gold.sum()),
                "prevalence": float(gold.mean()),
                "pr_auc": pr_auc(gold, score),
                "roc_auc": m["roc_auc"],
                "brier": brier_score(gold, score),
                "ece_10": ece(gold, score, 10),
            }
        )
        for row in reliability_curve(gold, score, 10):
            rel_rows.append(
                {
                    "dataset": ds,
                    "filter": pid,
                    "bin": row["bin"],
                    "lo": row["lo"],
                    "hi": row["hi"],
                    "n": row["n"],
                    "mean_score": row["mean_score"],
                    "observed": row["observed"],
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(rel_rows)


def reliability_figure(ranking: pd.DataFrame, rel: pd.DataFrame) -> list[Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    order = _order()
    fig, axes = plt.subplots(2, 5, figsize=(16, 6.5), sharex=True, sharey=True)
    for ax, (ds, pid) in zip(axes.ravel(), order):
        r = rel[rel["filter"] == pid]
        valid = r[r["n"] > 0]
        ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, alpha=0.6)
        ax.plot(valid["mean_score"], valid["observed"], marker="o", linewidth=1.2)
        ax.set_title(pid.split(".", 1)[1], fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
        e = float(ranking.loc[ranking["filter"] == pid, "ece_10"].iloc[0])
        ax.text(0.04, 0.92, f"ECE={e:.3f}", fontsize=7, transform=ax.transAxes)
    for ax in axes[-1]:
        ax.set_xlabel("mean noul")
    for ax in axes[:, 0]:
        ax.set_ylabel("observed positive share")
    fig.suptitle("J2 reliability diagrams at natural prevalence (10 equal-width noul bins)")
    fig.tight_layout()
    png = FIG_DIR / "j2_reliability_diagrams.png"
    pdf = FIG_DIR / "j2_reliability_diagrams.pdf"
    fig.savefig(png, dpi=200)
    fig.savefig(pdf)
    plt.close(fig)
    return [png, pdf]


def grid_pr_auc(run1: pd.DataFrame, natural: pd.DataFrame) -> pd.DataFrame:
    cfg = datasets_config()
    seed_rows = []
    for ds, ps in grid_spec().items():
        pool = pd.read_parquet(
            DATA_PROCESSED / f"{ds}.parquet",
            columns=["row_id", "subtype", *[p["gold_column"] for p in cfg["datasets"][ds]["predicates"].values()]],
        )
        for pred_id, pred_cfg in cfg["datasets"][ds]["predicates"].items():
            sub = run1[run1["predicate_id"] == pred_id][["row_id", "value"]]
            merged_pool = pool.merge(sub, on="row_id", how="left", validate="one_to_one")
            for p in ps:
                for seed in GRID_SEEDS:
                    table = make_table(ds, pred_id, p, N_GRID, seed, pool=merged_pool)
                    if table is None:
                        continue
                    frame = table.frame
                    seed_rows.append(
                        {
                            "dataset": ds,
                            "filter": pred_id,
                            "p": p,
                            "seed": seed,
                            "positives": int(frame[pred_cfg["gold_column"]].sum()),
                            "pr_auc": pr_auc(frame[pred_cfg["gold_column"]], frame["value"]),
                        }
                    )
    per_seed = pd.DataFrame(seed_rows)
    cells = (
        per_seed.groupby(["dataset", "filter", "p"], as_index=False)
        .agg(
            seeds=("seed", "nunique"),
            positives=("positives", "mean"),
            pr_auc_mean=("pr_auc", "mean"),
            pr_auc_min=("pr_auc", "min"),
            pr_auc_max=("pr_auc", "max"),
        )
        .sort_values(["dataset", "filter", "p"])
        .reset_index(drop=True)
    )
    # Toxic natural prevalence is a single cell.
    t = natural[natural["filter"] == "toxic.toxic"].iloc[0]
    toxic = pd.DataFrame(
        [
            {
                "dataset": "toxic",
                "filter": "toxic.toxic",
                "p": t["prevalence"],
                "seeds": 1,
                "positives": t["positives"],
                "pr_auc_mean": t["pr_auc"],
                "pr_auc_min": t["pr_auc"],
                "pr_auc_max": t["pr_auc"],
            }
        ]
    )
    return pd.concat([cells, toxic], ignore_index=True).sort_values(["dataset", "p", "filter"]).reset_index(drop=True)


def cost_efficiency(run1: pd.DataFrame, ranking: pd.DataFrame, grid_auc: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cfg = datasets_config()
    # Text token counts per unique row, so repeated predicates reuse the work.
    text_tokens = {}
    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")
    for ds in cfg["datasets"]:
        txt = pd.read_parquet(DATA_PROCESSED / f"{ds}.parquet", columns=["row_id", "text"])
        counts = [len(x) for x in enc.encode_batch(txt["text"].fillna("").astype(str).tolist())]
        text_tokens[ds] = pd.Series(counts, index=txt["row_id"].astype(str).to_numpy())

    rows = []
    all_overhead = []
    all_tokens = 0
    for ds, pid in _order():
        d = run1[run1["predicate_id"] == pid]
        q_tokens = len(enc.encode(cfg["datasets"][ds]["predicates"][pid]["text"]))
        tt = text_tokens[ds].reindex(d["row_id"].astype(str).to_numpy()).to_numpy(dtype=float)
        overhead = d["tokens_in"].astype(float).to_numpy() - tt - q_tokens
        tokens = int(d["tokens_in"].sum())
        all_overhead.append(overhead)
        all_tokens += tokens
        rows.append(
            {
                "dataset": ds,
                "filter": pid,
                "calls": int(len(d)),
                "rows": int(len(d)),
                "input_tokens": tokens,
                "dollars_0042": tokens * 0.042 / 1e6,
                "dollars_0040": tokens * 0.040 / 1e6,
                "dollars_per_1k_rows_0042": tokens * 0.042 / 1e6 / len(d) * 1000 if len(d) else float("nan"),
                "dollars_per_1k_rows_0040": tokens * 0.040 / 1e6 / len(d) * 1000 if len(d) else float("nan"),
                "median_overhead_tokens": float(np.median(overhead)),
                "mean_overhead_tokens": float(np.mean(overhead)),
                "overhead_share": float(overhead.sum() / tokens) if tokens else float("nan"),
            }
        )
    cost = pd.DataFrame(rows)
    flat = np.concatenate(all_overhead) if all_overhead else np.array([])
    overall = pd.DataFrame(
        [
            {
                "dataset": "ALL",
                "filter": "ALL",
                "calls": int(len(flat)),
                "rows": int(len(flat)),
                "input_tokens": int(all_tokens),
                "dollars_0042": all_tokens * 0.042 / 1e6,
                "dollars_0040": all_tokens * 0.040 / 1e6,
                "dollars_per_1k_rows_0042": all_tokens * 0.042 / 1e6 / len(flat) * 1000,
                "dollars_per_1k_rows_0040": all_tokens * 0.040 / 1e6 / len(flat) * 1000,
                "median_overhead_tokens": float(np.median(flat)),
                "mean_overhead_tokens": float(np.mean(flat)),
                "overhead_share": float(flat.sum() / all_tokens) if all_tokens else float("nan"),
            }
        ]
    )
    overhead_df = pd.concat([cost, overall], ignore_index=True)

    # Per-cell $/TP using the aggregate grid-cell table.
    cells = pd.read_csv(REPORTS / "j2_s5_grid_cells.csv")
    grid_auc = grid_auc.rename(columns={"filter": "predicate_id"})
    cells = cells.merge(grid_auc, on=["dataset", "predicate_id", "p"], how="left", suffixes=("", "_auc"))
    cells["cost_0042"] = cells["tokens_mean"] * 0.042 / 1e6
    cells["cost_0040"] = cells["tokens_mean"] * 0.040 / 1e6
    cells["true_positives"] = cells["recall_mean"] * cells["positives_mean"]
    cells["dollars_per_tp_0042"] = cells["cost_0042"] / cells["true_positives"]
    cells["dollars_per_tp_0040"] = cells["cost_0040"] / cells["true_positives"]
    cell_out = cells[
        [
            "dataset", "predicate_id", "p", "N", "seeds", "positives_mean", "precision_mean",
            "recall_mean", "f1_mean", "pr_auc_mean", "pr_auc_min", "pr_auc_max",
            "tokens_mean", "cost_0042", "cost_0040", "true_positives",
            "dollars_per_tp_0042", "dollars_per_tp_0040",
        ]
    ].copy()
    # Rename to match the grid table's filter column.
    cell_out = cell_out.rename(columns={"predicate_id": "filter"})
    return cost, overhead_df, cell_out


def main() -> None:
    cache, run1, j2, stats = _load()
    timing = timing_table(j2, stats)
    ranking, rel = ranking_calibration(run1)
    figs = reliability_figure(ranking, rel)
    naturals = []
    for ds, pid in _order():
        r = ranking[ranking["filter"] == pid].iloc[0]
        naturals.append(
            {
                "filter": pid,
                "N": int(r["N"]),
                "positives": int(r["positives"]),
                "prevalence": float(r["prevalence"]),
                "pr_auc": float(r["pr_auc"]),
            }
        )
    natural_df = pd.DataFrame(naturals)
    grid_auc = grid_pr_auc(run1, natural_df)
    cost, overhead, cell_cost = cost_efficiency(run1, ranking, grid_auc)

    timing.to_csv(REPORTS / "j2_timing.csv", index=False)
    ranking.to_csv(REPORTS / "j2_ranking_calibration.csv", index=False)
    rel.to_csv(REPORTS / "j2_reliability_bins.csv", index=False)
    grid_auc.to_csv(REPORTS / "j2_grid_pr_auc.csv", index=False)
    cost.to_csv(REPORTS / "j2_cost_efficiency.csv", index=False)
    overhead.to_csv(REPORTS / "j2_overhead.csv", index=False)
    cell_cost.to_csv(REPORTS / "j2_cell_cost.csv", index=False)

    summary = {
        "timing": timing.to_dict(orient="records"),
        "ranking": ranking.to_dict(orient="records"),
        "grid_pr_auc": grid_auc.to_dict(orient="records"),
        "cost": cost.to_dict(orient="records"),
        "overhead": overhead.to_dict(orient="records"),
        "cell_cost": cell_cost.to_dict(orient="records"),
        "figures": [str(p) for p in figs],
        "end_to_end_wall_s": float(stats["total"]["wall_clock_s"]),
    }
    (REPORTS / "j2_addendum.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(timing.to_string(index=False))
    print(ranking.to_string(index=False))
    print(overhead.tail(1).to_string(index=False))
    print(f"wrote {REPORTS/'j2_addendum.json'}")


if __name__ == "__main__":
    main()

"""J4 analysis: decision accuracy, S3/S4 comparison, F2/F3, H1 bins, macro F1."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .certify import BUDGETS
from .config import REPORTS
from .j4_metrics import aggregate_decision, s2_macro_f1, s2_truth

DATASETS = ["toxic", "jigsaw", "dbpedia"]


def _load():
    return (
        pd.read_parquet(REPORTS / "j4_s3_cert.parquet"),
        pd.read_parquet(REPORTS / "j4_s4_cert.parquet"),
        pd.read_parquet(REPORTS / "j4_s4_checkpoints.parquet"),
        pd.read_parquet(REPORTS / "j3_s2_runs.parquet"),
        pd.read_csv(REPORTS / "j3_comparison.csv"),
    )


def decision_accuracy(s3: pd.DataFrame, s4c: pd.DataFrame, s2: pd.DataFrame) -> pd.DataFrame:
    s2t = s2_truth(s2)
    g2 = aggregate_decision(s2t, ["dataset", "filter", "p", "N", "n"])
    g2["strategy"] = "S2"
    g2["budget"] = np.nan
    g2["checkpoint"] = np.nan
    g3 = aggregate_decision(s3, ["dataset", "filter", "p", "N", "n", "budget"])
    g3["strategy"] = "S3"
    g3["checkpoint"] = np.nan
    g4 = aggregate_decision(s4c, ["dataset", "filter", "p", "N", "checkpoint", "budget"])
    g4["strategy"] = "S4"
    g4["n"] = np.nan
    out = pd.concat([g2, g3, g4], ignore_index=True, sort=False)
    cols = ["dataset", "filter", "p", "N", "strategy", "n", "checkpoint", "budget",
            "runs", "accept_rate", "one_class_runs", "proxy_runs", "accepted_runs",
            "rejected_runs", "good_runs", "bad_runs", "clearly_good_runs",
            "accepted_good_runs", "false_accept_count", "false_reject_count",
            "false_reject_95_count", "false_accept_rate", "false_reject_rate",
            "false_reject_95_rate", "accept_precision", "would_be_recall_mean", "labels_mean"]
    out = out[cols]
    out["labels"] = out["labels_mean"]
    out.to_csv(REPORTS / "j4_decision_accuracy.csv", index=False)

    # Method-level aggregates, and per-prevalence aggregates.
    m2 = aggregate_decision(s2t, ["n"])
    m2["strategy"] = "S2"; m2["budget"] = np.nan; m2["checkpoint"] = np.nan
    m3 = aggregate_decision(s3, ["n", "budget"])
    m3["strategy"] = "S3"; m3["checkpoint"] = np.nan
    m4 = aggregate_decision(s4c, ["checkpoint", "budget"])
    m4["strategy"] = "S4"; m4["n"] = np.nan
    method = pd.concat([m2, m3, m4], ignore_index=True, sort=False)
    method = method[["strategy", "n", "checkpoint", "budget", "runs", "accept_rate",
                     "one_class_runs", "proxy_runs", "accepted_runs", "rejected_runs",
                     "good_runs", "bad_runs", "clearly_good_runs", "accepted_good_runs",
                     "false_accept_count", "false_reject_count", "false_reject_95_count",
                     "false_accept_rate", "false_reject_rate", "false_reject_95_rate",
                     "accept_precision", "would_be_recall_mean", "labels_mean"]]
    method.to_csv(REPORTS / "j4_decision_accuracy_method.csv", index=False)

    p2 = aggregate_decision(s2t, ["dataset", "p", "n"])
    p2["strategy"] = "S2"; p2["budget"] = np.nan; p2["checkpoint"] = np.nan
    p3 = aggregate_decision(s3, ["dataset", "p", "n", "budget"])
    p3["strategy"] = "S3"; p3["checkpoint"] = np.nan
    p4 = aggregate_decision(s4c, ["dataset", "p", "checkpoint", "budget"])
    p4["strategy"] = "S4"; p4["n"] = np.nan
    by_p = pd.concat([p2, p3, p4], ignore_index=True, sort=False)
    by_p = by_p[["dataset", "p", "strategy", "n", "checkpoint", "budget", "runs",
                 "accept_rate", "one_class_runs", "proxy_runs", "accepted_runs",
                 "rejected_runs", "good_runs", "bad_runs", "clearly_good_runs",
                 "accepted_good_runs", "false_accept_count", "false_reject_count",
                 "false_reject_95_count", "false_accept_rate", "false_reject_rate",
                 "false_reject_95_rate", "accept_precision", "would_be_recall_mean", "labels_mean"]]
    by_p.to_csv(REPORTS / "j4_decision_accuracy_by_p.csv", index=False)
    return out


def comparison(s3: pd.DataFrame, s4c: pd.DataFrame, s2: pd.DataFrame, comp: pd.DataFrame) -> pd.DataFrame:
    s2m = s2.groupby(["dataset", "filter", "p", "N", "n"], as_index=False).agg(
        runs=("run_seed", "count"),
        recall=("delivered_recall", "mean"),
        precision=("delivered_precision", "mean"),
        f1=("delivered_f1", "mean"),
        labels=("labels", "mean"),
    )
    s2m["strategy"] = "S2"
    s2m["budget"] = np.nan
    s2m["checkpoint"] = np.nan
    s3m = s3[s3["budget"].isin([2000, 20000])].groupby(
        ["dataset", "filter", "p", "N", "n", "budget"], as_index=False
    ).agg(
        runs=("run_seed", "count"),
        recall=("recall", "mean"),
        precision=("precision", "mean"),
        f1=("f1", "mean"),
        labels=("labels_total", "mean"),
    )
    s3m["strategy"] = "S3"
    s3m["checkpoint"] = np.nan
    s4m = s4c[(s4c["checkpoint"] == 1000) & s4c["budget"].isin([2000, 20000])].groupby(
        ["dataset", "filter", "p", "N", "budget"], as_index=False
    ).agg(
        runs=("run_seed", "count"),
        recall=("recall", "mean"),
        precision=("precision", "mean"),
        f1=("f1", "mean"),
        labels=("labels_total", "mean"),
    )
    s4m["strategy"] = "S4"
    s4m["checkpoint"] = 1000
    s4m["n"] = np.nan
    rows = []
    for _, r in comp.iterrows():
        key = (r["dataset"], r["filter"], r["p"], r["N"])
        rows += [
            {"dataset": key[0], "filter": key[1], "p": key[2], "N": key[3], "variant": "S1",
             "strategy": "S1", "n": np.nan, "checkpoint": np.nan, "budget": np.nan,
             "runs": 5, "recall": r["s1_recall"], "precision": r["s1_precision"], "f1": r["s1_f1"],
             "labels": r["s1_labels"], "jev_calls": 0},
            {"dataset": key[0], "filter": key[1], "p": key[2], "N": key[3], "variant": "S5",
             "strategy": "S5", "n": np.nan, "checkpoint": np.nan, "budget": np.nan,
             "runs": 5, "recall": r["s5_recall"], "precision": r["s5_precision"], "f1": r["s5_f1"],
             "labels": 0, "jev_calls": r["s5_jev_calls"]},
            {"dataset": key[0], "filter": key[1], "p": key[2], "N": key[3], "variant": "S5b",
             "strategy": "S5b", "n": np.nan, "checkpoint": np.nan, "budget": np.nan,
             "runs": 5, "recall": r["s5b_recall"], "precision": r["s5b_precision"], "f1": r["s5b_f1"],
             "labels": r["s5b_labels"], "jev_calls": r["s5b_jev_calls"]},
        ]
    for n in [200, 1000]:
        sub = s2m[s2m["n"] == n]
        for _, r in sub.iterrows():
            rows.append({"dataset": r["dataset"], "filter": r["filter"], "p": r["p"], "N": r["N"],
                         "variant": f"S2-{n}", "strategy": "S2", "n": n, "checkpoint": np.nan,
                         "budget": np.nan, "runs": int(r["runs"]), "recall": r["recall"],
                         "precision": r["precision"], "f1": r["f1"], "labels": r["labels"], "jev_calls": 0})
    for n in [200, 1000]:
        for b in [2000, 20000]:
            sub = s3m[(s3m["n"] == n) & (s3m["budget"] == b)]
            for _, r in sub.iterrows():
                rows.append({"dataset": r["dataset"], "filter": r["filter"], "p": r["p"], "N": r["N"],
                             "variant": f"S3-{n}-{b//1000}k", "strategy": "S3", "n": n,
                             "checkpoint": np.nan, "budget": b, "runs": int(r["runs"]),
                             "recall": r["recall"], "precision": r["precision"], "f1": r["f1"],
                             "labels": r["labels"], "jev_calls": 0})
    for b in [2000, 20000]:
        sub = s4m[s4m["budget"] == b]
        for _, r in sub.iterrows():
            rows.append({"dataset": r["dataset"], "filter": r["filter"], "p": r["p"], "N": r["N"],
                         "variant": f"S4-{b//1000}k", "strategy": "S4", "n": np.nan,
                         "checkpoint": 1000, "budget": b, "runs": int(r["runs"]),
                         "recall": r["recall"], "precision": r["precision"], "f1": r["f1"],
                         "labels": r["labels"], "jev_calls": 0})
    out = pd.DataFrame(rows)
    out.to_csv(REPORTS / "j4_comparison.csv", index=False)
    return out


def f2_data(s3: pd.DataFrame, s4s: pd.DataFrame) -> pd.DataFrame:
    s2 = s3.drop_duplicates(["dataset", "filter", "p", "N", "table_seed", "run_seed", "n"]).copy()
    s2["strategy"] = "S2"
    s2["budget"] = s2["n"].astype(int)
    s2["positives_per_label"] = s2["positives_found"] / s2["budget"]
    s4 = s4s.copy()
    s4["strategy"] = "S4"
    s4["budget"] = s4["checkpoint"].astype(int)
    s4["positives_per_label"] = s4["positives_found"] / s4["budget"]
    keep = ["dataset", "filter", "p", "strategy", "budget", "positives_per_label", "subtypes_found"]
    both = pd.concat([s2[keep], s4[keep]], ignore_index=True)
    agg = both.groupby(["dataset", "strategy", "budget"], as_index=False).agg(
        runs=("filter", "count"),
        positives_per_label=("positives_per_label", "mean"),
        subtypes_found=("subtypes_found", "mean"),
    )
    agg.to_csv(REPORTS / "j4_f2.csv", index=False)
    return agg


def f3_data(s3: pd.DataFrame, s4c: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    s3g = s3.groupby(["dataset", "filter", "p", "N", "n", "budget"], as_index=False).agg(
        runs=("run_seed", "count"), cert_rate=("certified", "mean")
    )
    s3g["strategy"] = "S3"
    s3g["checkpoint"] = np.nan
    s3g["train_labels"] = s3g["n"]
    s4g = s4c.groupby(["dataset", "filter", "p", "N", "checkpoint", "budget"], as_index=False).agg(
        runs=("run_seed", "count"), cert_rate=("certified", "mean")
    )
    s4g["strategy"] = "S4"
    s4g["n"] = np.nan
    s4g["train_labels"] = s4g["checkpoint"]
    share = pd.concat([s3g, s4g], ignore_index=True, sort=False)
    share = share[["dataset", "filter", "p", "N", "strategy", "n", "checkpoint", "budget", "runs", "cert_rate", "train_labels"]]
    share.to_csv(REPORTS / "j4_f3_share.csv", index=False)
    rows = []
    group = ["dataset", "filter", "p", "N", "strategy", "n", "checkpoint", "train_labels"]
    for key, g in share.groupby(group, dropna=False):
        g = g.sort_values("budget")
        r = dict(zip(group, key))
        for th in [0.5, 0.9]:
            hit = g[g["cert_rate"] >= th]
            r[f"min_budget_{int(th*100)}"] = float(hit["budget"].min()) if len(hit) else float("nan")
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(REPORTS / "j4_f3_thresholds.csv", index=False)
    return share, out


def s4_recall(s4c: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Discovery and found recall per run and per cell/checkpoint.

    Discovery recall is positives found by discovery / all positives in the
    table.  Found recall adds the proxy's true positives among the rows that
    discovery did not label; no audit is involved.
    """
    keys = ["dataset", "filter", "p", "N", "table_seed", "run_seed", "checkpoint"]
    d = s4c.drop_duplicates(keys).copy()
    d["total_pos"] = d["total_pos"].astype(int)
    d["discovery_recall"] = d["positives_found"] / d["total_pos"]
    d["found_tp"] = d["positives_found"] + d["proxy_tp"].fillna(0).astype(int)
    d["found_recall"] = d["found_tp"] / d["total_pos"]
    d["zero_proxy"] = d["has_proxy"] & (d["proxy_pred_pos"].fillna(0).astype(int) == 0)
    run_cols = keys + ["total_pos", "positives_found", "proxy_tp",
                       "proxy_pred_pos", "discovery_recall", "found_recall",
                       "zero_proxy", "one_class"]
    runs = d[run_cols].copy()
    runs.to_csv(REPORTS / "j4_s4_recall_runs.csv", index=False)

    group = ["dataset", "filter", "p", "N", "checkpoint"]
    rows = []
    for key, g in d.groupby(group, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(group, key))
        row.update({
            "runs": int(len(g)),
            "discovery_recall_mean": float(g["discovery_recall"].mean()),
            "found_recall_mean": float(g["found_recall"].mean()),
            "positives_found_mean": float(g["positives_found"].mean()),
            "total_pos": int(g["total_pos"].iloc[0]),
            "zero_proxy_runs": int(g["zero_proxy"].sum()),
            "zero_proxy_share": float(g["zero_proxy"].mean()),
            "zero_proxy_discovery_recall_mean": float(g.loc[g["zero_proxy"], "discovery_recall"].mean()) if g["zero_proxy"].any() else float("nan"),
            "one_class_runs": int(g["one_class"].sum()),
        })
        rows.append(row)
    cell = pd.DataFrame(rows).sort_values(group)
    cell.to_csv(REPORTS / "j4_s4_recall_cell.csv", index=False)
    ckpt = cell[cell["checkpoint"] == 1000].copy()
    ckpt.to_csv(REPORTS / "j4_s4_recall_ckpt1000.csv", index=False)
    return cell, ckpt


def h1_bins(s2: pd.DataFrame) -> pd.DataFrame:
    """Within-bin AUCs in the success direction (higher = better)."""
    d = s2[s2["proxy_recall"].notna()].copy()
    d["failure"] = (d["proxy_recall"] < 0.90).astype(int)
    d["success"] = 1 - d["failure"]
    bins = [(-1, 2, "0–2"), (2, 5, "3–5"), (5, 10, "6–10"), (10, 20, "11–20"), (20, 10**9, ">20")]
    rows = []
    for lo, hi, label in bins:
        q = d[(d["n_pos_sample"] > lo) & (d["n_pos_sample"] <= hi)]
        row = {"bin": label, "runs": len(q), "failure_rate": float(q["failure"].mean()) if len(q) else float("nan")}
        for sig in ["knn_purity", "cv_auc"]:
            v = q[sig].to_numpy(dtype=float)
            y = q["success"].to_numpy(dtype=int)
            ok = np.isfinite(v)
            v, y = v[ok], y[ok]
            if len(v) and len(np.unique(y)) == 2:
                from sklearn.metrics import roc_auc_score
                auc_success = float(roc_auc_score(y, v))
                row[f"auc_{sig}"] = auc_success
                row[f"auc_{sig}_failure"] = 1.0 - auc_success
                row[f"n_{sig}"] = int(len(v))
            else:
                row[f"auc_{sig}"] = float("nan")
                row[f"auc_{sig}_failure"] = float("nan")
                row[f"n_{sig}"] = int(len(v))
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(REPORTS / "j4_h1_bins.csv", index=False)
    return out


def chung_macro(s2: pd.DataFrame) -> pd.DataFrame:
    out = s2_macro_f1(s2)
    # These two numbers are the old J4 report's pooled all-five-toxic-tables
    # delivered-output values, not the natural-table comparison.
    old_pooled = {200: 0.724382, 1000: 0.640366}
    pooled_proxy = {200: 0.637640, 1000: 0.639121}
    out["j4_old_pooled_macro_f1"] = out["n"].map(old_pooled)
    out["j4b_pooled_proxy_macro_f1"] = out["n"].map(pooled_proxy)
    out.to_csv(REPORTS / "j4_chung_macro.csv", index=False)
    return out


def compute_times(s3: pd.DataFrame, s4s: pd.DataFrame) -> pd.DataFrame:
    s2 = s3.drop_duplicates(["dataset", "filter", "p", "N", "table_seed", "run_seed", "n"])
    s3u = s3.drop_duplicates(["dataset", "filter", "p", "N", "table_seed", "run_seed", "n"])
    s4u = s4s[s4s["checkpoint"] == 1000].drop_duplicates(["dataset", "filter", "p", "N", "table_seed", "run_seed"])
    rows = []
    for n in [200, 1000]:
        v = s2[s2["n"] == n]["s2_compute_s"].to_numpy(dtype=float)
        rows.append({"strategy": "S2", "variant": f"n={n}", "runs": len(v),
                     "median_s": float(np.median(v)), "mean_s": float(np.mean(v)),
                     "p95_s": float(np.quantile(v, 0.95))})
        v = s3u[s3u["n"] == n]["compute_s"].to_numpy(dtype=float)
        rows.append({"strategy": "S3", "variant": f"n={n}", "runs": len(v),
                     "median_s": float(np.median(v)), "mean_s": float(np.mean(v)),
                     "p95_s": float(np.quantile(v, 0.95))})
    v = s4u["compute_s"].to_numpy(dtype=float)
    rows.append({"strategy": "S4", "variant": "checkpoint=1000", "runs": len(v),
                 "median_s": float(np.median(v)), "mean_s": float(np.mean(v)),
                 "p95_s": float(np.quantile(v, 0.95))})
    out = pd.DataFrame(rows)
    out.to_csv(REPORTS / "j4_compute.csv", index=False)
    return out


def make_figures(f2: pd.DataFrame, share: pd.DataFrame, thresholds: pd.DataFrame) -> list[str]:
    out = []
    # F2
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, ds in zip(axes.flat[:3], DATASETS):
        for strategy, marker in [("S2", "o"), ("S4", "s")]:
            s = f2[(f2["dataset"] == ds) & (f2["strategy"] == strategy)].sort_values("budget")
            ax.plot(s["budget"], s["positives_per_label"], marker=marker, label=strategy)
        ax.set_xscale("log")
        ax.set_xlabel("oracle labels")
        ax.set_ylabel("positives per label")
        ax.set_title(ds)
        ax.grid(alpha=0.25)
        ax.legend()
    ax = axes.flat[3]
    for strategy, marker in [("S2", "o"), ("S4", "s")]:
        s = f2[(f2["dataset"] == "dbpedia") & (f2["strategy"] == strategy)].sort_values("budget")
        ax.plot(s["budget"], s["subtypes_found"], marker=marker, label=strategy)
    ax.set_xscale("log")
    ax.set_xlabel("oracle labels")
    ax.set_ylabel("distinct DBpedia subtypes")
    ax.set_title("DBpedia subtypes")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.suptitle("F2: random (S2) vs discovery (S4) labels")
    fig.tight_layout()
    p = REPORTS / "figures" / "j4_f2_positives_vs_budget.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=200)
    fig.savefig(p.with_suffix(".pdf"))
    plt.close(fig)
    out += [str(p), str(p.with_suffix(".pdf"))]

    # F3
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    variants = [
        ("S3", 200, np.nan, "S3 n=200 (train 200)", "-"),
        ("S3", 1000, np.nan, "S3 n=1000 (train 1000)", "-"),
        ("S4", np.nan, 200, "S4 ckpt=200", "--"),
        ("S4", np.nan, 500, "S4 ckpt=500", "--"),
        ("S4", np.nan, 1000, "S4 ckpt=1000", "--"),
    ]
    for strategy, n, ck, label, style in variants:
        q = share[share["strategy"] == strategy]
        q = q[q["n"] == n] if strategy == "S3" else q[q["checkpoint"] == ck]
        g = q.groupby("budget", as_index=False)["cert_rate"].mean()
        axes[0].plot(g["budget"], g["cert_rate"], style, marker="o", label=label)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("audit budget")
    axes[0].set_ylabel("share certified")
    axes[0].set_title("certification share vs audit budget")
    axes[0].set_ylim(0, 1.02)
    axes[0].grid(alpha=0.25)

    for ax, col, title in [(axes[1], "min_budget_50", "smallest budget for ≥50% certified"),
                           (axes[2], "min_budget_90", "smallest budget for ≥90% certified")]:
        for strategy, n, ck, label, style in variants:
            q = thresholds[thresholds["strategy"] == strategy]
            q = q[q["n"] == n] if strategy == "S3" else q[q["checkpoint"] == ck]
            g = q.groupby("p", as_index=False)[col].mean()
            ax.plot(g["p"], g[col], style, marker="o", label=label)
        ax.set_xscale("log")
        vals = pd.to_numeric(thresholds[col], errors="coerce")
        if len(vals) and np.isfinite(vals[vals > 0]).any():
            ax.set_yscale("log")
        ax.set_xlabel("true prevalence")
        ax.set_ylabel("audit budget")
        ax.set_title(title)
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=6)
    fig.suptitle("F3: certification budget vs prevalence (training labels in legend)")
    fig.tight_layout()
    p = REPORTS / "figures" / "j4_f3_certification.png"
    fig.savefig(p, dpi=200)
    fig.savefig(p.with_suffix(".pdf"))
    plt.close(fig)
    out += [str(p), str(p.with_suffix(".pdf"))]
    return out


def main() -> int:
    s3, s4c, s4s, s2, comp = _load()
    dec = decision_accuracy(s3, s4c, s2)
    cmp = comparison(s3, s4c, s2, comp)
    f2 = f2_data(s3, s4s)
    share, thresholds = f3_data(s3, s4c)
    h1 = h1_bins(s2)
    macro = chung_macro(s2)
    s4rec, s4rec1k = s4_recall(s4c)
    compute = compute_times(s3, s4s)
    figs = make_figures(f2, share, thresholds)
    summary = {
        "decision_rows": len(dec), "comparison_rows": len(cmp),
        "h1_rows": len(h1), "macro": macro.to_dict(orient="records"),
        "s4_recall_rows": len(s4rec), "s4_recall_ckpt1000_rows": len(s4rec1k),
        "compute": compute.to_dict(orient="records"), "figures": figs,
    }
    (REPORTS / "j4_analysis_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

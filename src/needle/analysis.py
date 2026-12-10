"""Analyze the Jev pilot against gold labels.

Gold labels are used here for evaluation only; no strategy sees them.
Outputs:
    reports/j1_pilot_summary.csv
    reports/j1_pilot_analysis.json
    reports/j1_error_examples.csv

Run after `fill_jev` has cached run=1 and run=2.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from .cache import read_cache
from .config import LABEL_CACHE, REPORTS

THRESHOLDS = [0.3, 0.5, 0.7]
PREVALENCES = [0.10, 0.01, 0.001]
Z95 = norm.ppf(0.975)

# Mask common slurs and a few obvious obfuscations before putting any text in a report.
_SLUR_PATTERNS = [
    r"n[i1!|*]gg(?:er|a|ers|as|uh|ers)?",
    r"f[a@4*]g(?:g)?(?:ot|ots|et|ets|ing|a|as)?",
    r"k[i1]kes?",
    r"ch[i1]nks?",
    r"g[o0]{2}ks?",
    r"sp[i1]cs?",
    r"w[e3]tb[a4]cks?",
    r"c[o0]{2}ns?",
    r"d[a4]rk(?:ie|ies)",
    r"r[a4]gheads?",
    r"t[o0]w[e3]lh[e3]ads?",
    r"b[e3][a4]n[e3]rs?",
    r"p[a4]k[i1]s?",
    r"d[yv]kes?",
    r"tr[a4]nn(?:y|ies)",
    r"r[e3]t[a4]rds?",
    r"c[u*]nts?",
    r"sl[u*]ts?",
    r"wh[o0]r[e3]s?",
    r"b[i1]tch(?:es)?",
    r"a[*]?f[gq]a[nm]",
    r"d[*]?mb(?:ass)?",
    r"b[a@*]st[a@*]rd",
]
_SLUR_RE = re.compile("|".join(_SLUR_PATTERNS), re.IGNORECASE)


def mask_slurs(text: str) -> str:
    return _SLUR_RE.sub("***", str(text))


def clean_excerpt(text: str, n: int = 150) -> str:
    text = re.sub(r"[\r\n\t]+", " ", str(text))
    text = re.sub(r"\s+", " ", text).strip()
    return mask_slurs(text)[:n]


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _projected_precision(tpr: float, fpr: float, prevalence: float) -> float:
    denom = tpr * prevalence + fpr * (1.0 - prevalence)
    if denom <= 0:
        return float("nan")
    return tpr * prevalence / denom


def _merge(cache: pd.DataFrame, jobs: pd.DataFrame, run: int) -> pd.DataFrame:
    run_cache = cache[cache["run"] == run]
    merged = jobs.merge(
        run_cache[
            ["dataset", "predicate_id", "row_id", "value", "status", "tokens_in", "tokens_out", "latency_ms"]
        ],
        on=["dataset", "predicate_id", "row_id"],
        how="left",
        validate="one_to_one",
    )
    merged["status"] = merged["status"].fillna("missing")
    return merged


def analyze() -> dict:
    cache = read_cache()
    pilot_jobs = pd.read_parquet(LABEL_CACHE / "pilot_jobs.parquet")
    stability_jobs = pd.read_parquet(LABEL_CACHE / "stability_jobs.parquet")
    run1 = _merge(cache, pilot_jobs, 1)
    run2 = _merge(cache, stability_jobs, 2)

    out: dict = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "thresholds": THRESHOLDS,
        "prevalences": PREVALENCES,
        "n_run1_rows": int(len(run1)),
        "n_run2_rows": int(len(run2)),
        "predicates": {},
    }
    summary_rows = []
    error_rows = []

    for pred_id in sorted(run1["predicate_id"].unique()):
        r1 = run1[run1["predicate_id"] == pred_id].copy()
        r2 = run2[run2["predicate_id"] == pred_id].copy()
        # `role` is the gold label for pilot rows (the job file has no gold column).
        gold = r1["role"].eq("gold_pos").astype(int).to_numpy()
        values = r1["value"].to_numpy(dtype=float)

        status_counts = Counter(r1["status"].tolist())
        ok = r1["status"].eq("ok").to_numpy()
        ok_values = values[ok]
        ok_latency = r1.loc[ok, "latency_ms"].astype(float)
        ok_tokens = r1.loc[ok, "tokens_in"].astype(float)

        pos = ok & (gold == 1)
        neg = ok & (gold == 0)
        mean_pos = float(np.nanmean(values[pos])) if pos.any() else float("nan")
        mean_neg = float(np.nanmean(values[neg])) if neg.any() else float("nan")
        try:
            auc = float(roc_auc_score(gold[ok], values[ok])) if len(np.unique(gold[ok])) == 2 else float("nan")
        except ValueError:
            auc = float("nan")

        per_threshold = {}
        for t in THRESHOLDS:
            pred_pos = ok & (gold == 1)
            pred_neg = ok & (gold == 0)
            tp = int(np.sum(values[pred_pos] >= t))
            fn = int(np.sum(values[pred_pos] < t))
            fp = int(np.sum(values[pred_neg] >= t))
            tn = int(np.sum(values[pred_neg] < t))
            tpr = tp / (tp + fn) if (tp + fn) else float("nan")
            fpr = fp / (fp + tn) if (fp + tn) else float("nan")
            tpr_ci = wilson(tp, tp + fn)
            fpr_ci = wilson(fp, fp + tn)
            per_threshold[str(t)] = {
                "tp": tp, "fn": fn, "fp": fp, "tn": tn,
                "tpr": tpr, "tpr_ci95": list(tpr_ci),
                "fpr": fpr, "fpr_ci95": list(fpr_ci),
            }

        # Projected precision at the 0.5 threshold, point and pessimistic (FPR upper CI).
        base = per_threshold["0.5"]
        projected = {}
        for p in PREVALENCES:
            projected[str(p)] = {
                "point": _projected_precision(base["tpr"], base["fpr"], p),
                "pessimistic_fpr_upper": _projected_precision(base["tpr"], base["fpr_ci95"][1], p),
            }

        # Stability: run=1 vs run=2 on the same row ids.
        pair = r1[["row_id", "value", "status"]].merge(
            r2[["row_id", "value", "status"]], on="row_id", suffixes=("_1", "_2")
        )
        pair_ok = pair[(pair["status_1"] == "ok") & (pair["status_2"] == "ok")].copy()
        if len(pair_ok):
            flip = ((pair_ok["value_1"] >= 0.5) != (pair_ok["value_2"] >= 0.5)).mean()
            mean_abs_delta = (pair_ok["value_1"] - pair_ok["value_2"]).abs().mean()
        else:
            flip = float("nan")
            mean_abs_delta = float("nan")

        # Error examples at 0.5: most confident false positives / false negatives.
        fp_rows = r1[ok & (gold == 0) & (values >= 0.5)].sort_values("value", ascending=False).head(3)
        fn_rows = r1[ok & (gold == 1) & (values < 0.5)].sort_values("value", ascending=True).head(3)
        for kind, rows in (("FP", fp_rows), ("FN", fn_rows)):
            for _, row in rows.iterrows():
                error_rows.append(
                    {
                        "predicate_id": pred_id,
                        "kind": kind,
                        "row_id": row["row_id"],
                        "gold": int(gold[r1.index.get_loc(row.name)]),
                        "noul": float(row["value"]),
                        "text_150": clean_excerpt(row["text"], 150),
                    }
                )

        entry = {
            "predicate_id": pred_id,
            "predicate_text": r1["predicate_text"].iloc[0],
            "pos_rows": int((gold == 1).sum()),
            "neg_rows": int((gold == 0).sum()),
            "calls": int(len(r1)),
            "status_counts": {s: int(status_counts.get(s, 0)) for s in ["ok", "refused", "parse_error", "error", "missing"]},
            "latency_p50_ms": float(ok_latency.median()) if len(ok_latency) else float("nan"),
            "latency_p95_ms": float(ok_latency.quantile(0.95)) if len(ok_latency) else float("nan"),
            "tokens_in_mean": float(ok_tokens.mean()) if len(ok_tokens) else float("nan"),
            "tokens_in_p95": float(ok_tokens.quantile(0.95)) if len(ok_tokens) else float("nan"),
            "tokens_out_mean": float(r1.loc[ok, "tokens_out"].astype(float).mean()) if ok.any() else float("nan"),
            "mean_noul_pos": mean_pos,
            "mean_noul_neg": mean_neg,
            "roc_auc": auc,
            "thresholds": per_threshold,
            "projected_precision": projected,
            "stability_rows": int(len(pair)),
            "stability_ok_rows": int(len(pair_ok)),
            "flip_rate_0_5": float(flip),
            "mean_abs_delta_noul": float(mean_abs_delta),
        }
        out["predicates"][pred_id] = entry
        summary_rows.append(
            {
                "predicate_id": pred_id,
                "pos_rows": entry["pos_rows"],
                "neg_rows": entry["neg_rows"],
                "calls": entry["calls"],
                "ok": entry["status_counts"]["ok"],
                "refused": entry["status_counts"]["refused"],
                "parse_error": entry["status_counts"]["parse_error"],
                "error": entry["status_counts"]["error"],
                "latency_p50_ms": entry["latency_p50_ms"],
                "latency_p95_ms": entry["latency_p95_ms"],
                "tokens_in_mean": entry["tokens_in_mean"],
                "tokens_in_p95": entry["tokens_in_p95"],
                "mean_noul_pos": mean_pos,
                "mean_noul_neg": mean_neg,
                "roc_auc": auc,
                "tpr_0.3": per_threshold["0.3"]["tpr"],
                "fpr_0.3": per_threshold["0.3"]["fpr"],
                "tpr_0.5": per_threshold["0.5"]["tpr"],
                "fpr_0.5": per_threshold["0.5"]["fpr"],
                "tpr_0.7": per_threshold["0.7"]["tpr"],
                "fpr_0.7": per_threshold["0.7"]["fpr"],
                "precision_p10": projected["0.1"]["point"],
                "precision_p1": projected["0.01"]["point"],
                "precision_p01": projected["0.001"]["point"],
                "precision_p10_pess": projected["0.1"]["pessimistic_fpr_upper"],
                "precision_p1_pess": projected["0.01"]["pessimistic_fpr_upper"],
                "precision_p01_pess": projected["0.001"]["pessimistic_fpr_upper"],
                "flip_rate_0.5": flip,
                "mean_abs_delta_noul": mean_abs_delta,
            }
        )

    summary = pd.DataFrame(summary_rows).sort_values("predicate_id")
    errors = pd.DataFrame(error_rows)
    REPORTS.mkdir(parents=True, exist_ok=True)
    summary.to_csv(REPORTS / "j1_pilot_summary.csv", index=False)
    errors.to_csv(REPORTS / "j1_error_examples.csv", index=False)
    for run in (1, 2, 3):
        path = REPORTS / f"j1_run_stats_run{run}.json"
        if path.exists():
            out[f"run_stats_run{run}"] = json.loads(path.read_text())
    (REPORTS / "j1_pilot_analysis.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(summary.to_string(index=False))
    print(f"\nwrote {REPORTS/'j1_pilot_summary.csv'}")
    print(f"wrote {REPORTS/'j1_pilot_analysis.json'}")
    print(f"wrote {REPORTS/'j1_error_examples.csv'}")
    return out


if __name__ == "__main__":
    analyze()

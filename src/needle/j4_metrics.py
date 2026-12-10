"""Corrected decision-accuracy and macro-F1 metrics for J4c.

Truth is the output a method *would* deliver if it accepted.  A run that was
rejected (and therefore fell back) is still judged on that would-be output: if
the would-be recall is >= 0.90, the rejection is a false reject.  One-class runs
have no proxy and are excluded from both rates and counted separately.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = 0.90
CLEARLY_GOOD = 0.95
NATURAL_P = 0.0793


def s2_truth(s2: pd.DataFrame) -> pd.DataFrame:
    """Attach the S2 would-be accepted output recall and eligibility flags."""
    d = s2.copy()
    P = np.rint(d["p"].to_numpy(float) * d["N"].to_numpy(float)).astype(np.int64)
    K = d["n_pos_sample"].to_numpy(float)
    rem_pos = P - K
    proxy_recall = d["proxy_recall"].to_numpy(float)
    has_proxy = np.isfinite(proxy_recall) & (d["decision"].to_numpy() != "one_class")
    proxy_tp_rem = np.where(has_proxy, proxy_recall * rem_pos, np.nan)
    d["would_be_recall"] = (K + proxy_tp_rem) / P
    d["would_be_recall"] = d["would_be_recall"].where(has_proxy)
    d["has_proxy"] = has_proxy
    d["one_class"] = d["decision"].to_numpy() == "one_class"
    d["fallback"] = d["decision"].to_numpy() == "fell_back"
    d["accepted"] = d["accepted"].astype(bool)
    return d


def decision_counts(d: pd.DataFrame) -> dict:
    """Counts and conditional rates under the corrected truth definition."""
    accepted_all = d["accepted"].to_numpy(bool)
    fallback = d["fallback"].to_numpy(bool) if "fallback" in d else np.zeros(len(d), bool)
    has_proxy = d["has_proxy"].to_numpy(bool) if "has_proxy" in d else np.ones(len(d), bool)
    one_class = d["one_class"].to_numpy(bool) if "one_class" in d else ~has_proxy
    wb = d["would_be_recall"].to_numpy(float)
    eligible = has_proxy & (~one_class) & np.isfinite(wb)
    good = eligible & (wb >= TARGET)
    bad = eligible & (wb < TARGET)
    clearly_good = eligible & (wb >= CLEARLY_GOOD)
    accepted = eligible & accepted_all
    rejected = eligible & (~accepted_all)
    fa = accepted & bad
    fr = rejected & good
    fr95 = rejected & clearly_good
    accepted_good = accepted & good
    n_good = int(good.sum())
    n_bad = int(bad.sum())
    n_accepted = int(accepted.sum())
    n_clear = int(clearly_good.sum())
    return {
        "runs": int(len(d)),
        "accept_rate": float(accepted_all.mean()),
        "one_class_runs": int(one_class.sum()),
        "proxy_runs": int(eligible.sum()),
        "accepted_runs": n_accepted,
        "rejected_runs": int(rejected.sum()),
        "fallback_runs": int(fallback.sum()),
        "good_runs": n_good,
        "bad_runs": n_bad,
        "clearly_good_runs": n_clear,
        "accepted_good_runs": int(accepted_good.sum()),
        "false_accept_count": int(fa.sum()),
        "false_reject_count": int(fr.sum()),
        "false_reject_95_count": int(fr95.sum()),
        "false_accept_rate": float(fa.sum() / n_bad) if n_bad else float("nan"),
        "false_reject_rate": float(fr.sum() / n_good) if n_good else float("nan"),
        "false_reject_95_rate": float(fr95.sum() / n_clear) if n_clear else float("nan"),
        "accept_precision": float(accepted_good.sum() / n_accepted) if n_accepted else float("nan"),
        "would_be_recall_mean": float(wb[eligible].mean()) if eligible.any() else float("nan"),
        "labels_mean": float(d["labels_total"].mean()) if "labels_total" in d else (
            float(d["labels"].mean()) if "labels" in d else float("nan")
        ),
    }


def aggregate_decision(d: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows = []
    for key, g in d.groupby(group_cols, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(group_cols, key))
        row.update(decision_counts(g))
        rows.append(row)
    return pd.DataFrame(rows)


def s2_macro_f1(s2: pd.DataFrame) -> pd.DataFrame:
    """Macro F1 of the S2 would-be accepted output on the toxic natural table only.

    The natural table is 50,000 rows at 7.93% prevalence and has no one-class
    runs.  All 100 runs per n that produced a proxy are included, accepted or
    rejected; the proxy's predictions are scored on the rows outside its
    training sample.
    """
    d = s2_truth(s2)
    d = d[
        (d["filter"] == "toxic.toxic")
        & np.isclose(d["p"].to_numpy(float), NATURAL_P, atol=1e-4)
        & d["has_proxy"]
        & (~d["one_class"])
    ].copy()
    rows = []
    for n in [200, 1000]:
        q = d[d["n"] == n]
        vals = []
        for _, r in q.iterrows():
            P = int(round(float(r["p"]) * float(r["N"])))
            K = int(r["n_pos_sample"])
            rem_pos = P - K
            pr = float(r["proxy_recall"])
            pp = float(r["proxy_precision"])
            tp_rem = pr * rem_pos
            pred_rem = (tp_rem / pp) if pp > 0 else 0.0
            tp = K + tp_rem
            pred = K + pred_rem
            fp = pred - tp
            fn = P - tp
            tn = r["N"] - P - fp
            f1_pos = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
            f1_neg = 2 * tn / (2 * tn + fp + fn) if (2 * tn + fp + fn) > 0 else 0.0
            vals.append((f1_pos + f1_neg) / 2)
        rows.append({
            "sample": "toxic natural (7.93%, 50,000)",
            "n": n,
            "runs": len(vals),
            "macro_f1_mean": float(np.mean(vals)) if vals else float("nan"),
            "macro_f1_median": float(np.median(vals)) if vals else float("nan"),
            "macro_f1_min": float(np.min(vals)) if vals else float("nan"),
            "macro_f1_max": float(np.max(vals)) if vals else float("nan"),
            "chung": 0.653,
        })
    return pd.DataFrame(rows)

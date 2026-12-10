"""Cost ledger for J1 + J2.

One detail row per (stage, who, dataset, filter, purpose). J1 pilot rows are
charged under stage=J1/purpose=pilot; J2 full-pass rows count only calls that
were not already cached. The committed ledger is detail-only so a union merge
can append rows without duplicating totals; totals are written to the ignored
`reports/cost_ledger_summary.csv`.
"""

from __future__ import annotations

import pandas as pd

from .cache import read_cache
from .config import LABEL_CACHE, REPORTS

PRICE_OFFICIAL = 0.042
PRICE_BILLED = 0.040


def _row(stage, dataset, filter_id, purpose, calls, tokens_in, tokens_out, who="kai") -> dict:
    return {
        "stage": stage,
        "who": who,
        "dataset": dataset,
        "filter": filter_id,
        "purpose": purpose,
        "calls": int(calls),
        "input_tokens": int(tokens_in),
        "output_tokens": int(tokens_out),
        "dollars_0042": float(tokens_in) * PRICE_OFFICIAL / 1_000_000,
        "dollars_0040": float(tokens_in) * PRICE_BILLED / 1_000_000,
    }


def _group_rows(df: pd.DataFrame, stage: str, purpose: str) -> list[dict]:
    rows = []
    for (dataset, filter_id), group in df.groupby(["dataset", "predicate_id"], sort=True):
        rows.append(
            _row(
                stage,
                dataset,
                filter_id,
                purpose,
                len(group),
                group["tokens_in"].fillna(0).sum(),
                group["tokens_out"].fillna(0).sum(),
            )
        )
    return rows


def detail_from_cache() -> pd.DataFrame:
    cache = read_cache()
    pilot = pd.read_parquet(LABEL_CACHE / "pilot_jobs.parquet", columns=["dataset", "predicate_id", "row_id"])
    pilot_idx = pd.MultiIndex.from_frame(pilot[["dataset", "predicate_id", "row_id"]])
    run1 = cache[cache["run"] == 1].copy()
    run1_idx = pd.MultiIndex.from_frame(run1[["dataset", "predicate_id", "row_id"]])
    is_pilot = run1_idx.isin(pilot_idx)
    j1_pilot = run1[is_pilot]
    j2_full = run1[~is_pilot]
    run2 = cache[cache["run"] == 2]
    run3 = cache[cache["run"] == 3]

    rows = []
    rows += _group_rows(j1_pilot, "J1", "pilot")
    rows += _group_rows(run2, "J1", "stability")
    rows += _group_rows(run3, "J1", "throughput")
    rows += _group_rows(j2_full, "J2", "full-pass")
    # The one SDK probe used the toxic predicate but a synthetic 50-char state.
    rows.append(_row("J1", "toxic", "toxic.toxic", "probe", 1, 283, 20))
    return pd.DataFrame(rows).sort_values(["stage", "dataset", "filter", "purpose"]).reset_index(drop=True)


def add_totals(detail: pd.DataFrame) -> pd.DataFrame:
    parts = [detail]
    for dataset, group in detail.groupby("dataset", sort=True):
        parts.append(
            pd.DataFrame(
                [
                    _row(
                        "TOTAL",
                        dataset,
                        "ALL",
                        "dataset_total",
                        group["calls"].sum(),
                        group["input_tokens"].sum(),
                        group["output_tokens"].sum(),
                    )
                ]
            )
        )
    for stage, group in detail.groupby("stage", sort=True):
        parts.append(
            pd.DataFrame(
                [
                    _row(
                        "TOTAL",
                        "ALL",
                        "ALL",
                        f"{stage}_total",
                        group["calls"].sum(),
                        group["input_tokens"].sum(),
                        group["output_tokens"].sum(),
                    )
                ]
            )
        )
    parts.append(
        pd.DataFrame(
            [
                _row(
                    "TOTAL",
                    "ALL",
                    "ALL",
                    "grand_total",
                    detail["calls"].sum(),
                    detail["input_tokens"].sum(),
                    detail["output_tokens"].sum(),
                )
            ]
        )
    )
    return pd.concat(parts, ignore_index=True)


def build_ledger() -> pd.DataFrame:
    detail = detail_from_cache()
    REPORTS.mkdir(parents=True, exist_ok=True)
    detail.to_csv(REPORTS / "cost_ledger.csv", index=False)
    ledger = add_totals(detail)
    ledger.to_csv(REPORTS / "cost_ledger_summary.csv", index=False)
    return ledger


def grand_total(ledger: pd.DataFrame) -> pd.Series:
    return ledger[ledger["purpose"] == "grand_total"].iloc[0]


if __name__ == "__main__":
    df = build_ledger()
    print(df.to_string(index=False))

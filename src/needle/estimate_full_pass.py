"""Project the cost of a full Jev pass (every pool row x every predicate).

No API calls. Uses the measured run=1 tokens/call per predicate and the
measured throughput from the pilot. One call per (row, predicate): the literal
S5 baseline, not a batched multi-question request.
"""

from __future__ import annotations

import json

import pandas as pd

from .cache import read_cache
from .config import DATA_PROCESSED, REPORTS, datasets_config, models_config


def _throughput(run: int, concurrency: int) -> float | None:
    path = REPORTS / f"j1_run_stats_run{run}.json"
    if not path.exists():
        return None
    stats = json.loads(path.read_text())
    return float(stats.get("calls_per_s") or 0.0) or None


def build() -> dict:
    cfg = datasets_config()
    price = float(models_config()["jev"]["price_usd_per_1m_input_tokens"])
    cache = read_cache()
    run1 = cache[(cache["run"] == 1) & (cache["status"] == "ok")]
    tokens_by_pred = run1.groupby("predicate_id")["tokens_in"].mean().to_dict()
    counts_by_pred = run1.groupby("predicate_id").size().to_dict()

    rows_by_dataset = {
        name: len(pd.read_parquet(DATA_PROCESSED / f"{name}.parquet")) for name in cfg["datasets"]
    }
    tput16 = _throughput(1, 16)
    tput32 = _throughput(3, 32)
    tput = tput16 or 1.0

    per_dataset = {}
    total_calls = total_tokens = 0
    for dataset, ds_cfg in cfg["datasets"].items():
        rows = rows_by_dataset[dataset]
        calls = rows * len(ds_cfg["predicates"])
        tokens = sum(rows * float(tokens_by_pred.get(pid, 0.0)) for pid in ds_cfg["predicates"])
        dollars = tokens * price / 1_000_000
        wall16 = calls / tput16 if tput16 else float("nan")
        wall32 = calls / tput32 if tput32 else float("nan")
        per_dataset[dataset] = {
            "rows": rows,
            "predicates": len(ds_cfg["predicates"]),
            "calls": calls,
            "tokens": int(round(tokens)),
            "dollars": dollars,
            "wall_clock_s_at_16": wall16,
            "wall_clock_h_at_16": wall16 / 3600 if wall16 == wall16 else float("nan"),
            "wall_clock_s_at_32": wall32,
            "wall_clock_h_at_32": wall32 / 3600 if wall32 == wall32 else float("nan"),
            "tokens_per_row_mean_measured": {
                pid: float(tokens_by_pred.get(pid, 0.0)) for pid in ds_cfg["predicates"]
            },
            "pilot_ok_rows": {pid: int(counts_by_pred.get(pid, 0)) for pid in ds_cfg["predicates"]},
        }
        total_calls += calls
        total_tokens += tokens

    out = {
        "price_usd_per_1m_input_tokens": price,
        "model": models_config()["jev"]["model"],
        "throughput_calls_per_s_at_16": tput16,
        "throughput_calls_per_s_at_32": tput32,
        "per_dataset": per_dataset,
        "total": {
            "calls": total_calls,
            "tokens": int(round(total_tokens)),
            "dollars": total_tokens * price / 1_000_000,
            "wall_clock_h_at_16": total_calls / tput16 / 3600 if tput16 else float("nan"),
            "wall_clock_h_at_32": total_calls / tput32 / 3600 if tput32 else float("nan"),
        },
        "note": "Tokens per call are measured run=1 pilot means (Jev usage.input_tokens); "
                "one call per (row, predicate). A batched multi-question request would share "
                "the state tokens and is not modeled here.",
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "j1_full_pass_estimate.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    rows = []
    for name, d in per_dataset.items():
        rows.append(
            {
                "dataset": name,
                "rows": d["rows"],
                "predicates": d["predicates"],
                "calls": d["calls"],
                "tokens": d["tokens"],
                "dollars": d["dollars"],
                "wall_clock_h_at_16": d["wall_clock_h_at_16"],
                "wall_clock_h_at_32": d["wall_clock_h_at_32"],
            }
        )
    pd.DataFrame(rows).to_csv(REPORTS / "j1_full_pass_estimate.csv", index=False)
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    build()

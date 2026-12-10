"""Build the J1 Jev pilot job lists.

Run=1: up to 250 gold positives + 2,000 gold negatives per predicate (seed 0).
Run=2: 250 rows sampled uniformly from each predicate's run=1 pilot rows.
Run=3: 250 fresh DBpedia-film negatives for a brief concurrency-32 probe.

Writes parquet job files under cache/labels/ and a manifest under reports/.
No API calls.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import DATA_PROCESSED, LABEL_CACHE, REPORTS, datasets_config

RUN1_MAX_POS = 250
RUN1_MAX_NEG = 2_000
STABILITY_N = 250
PROBE32_N = 250
PROBE32_PREDICATE = "dbpedia.film"
SEED = 0


def _rng(seed: int = SEED) -> np.random.Generator:
    return np.random.default_rng(seed)


def _sample_table(dataset: str, pred_id: str, pred_cfg: dict, pool: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    col = pred_cfg["gold_column"]
    labels = pool[col].to_numpy()
    pos_idx = np.flatnonzero(labels == 1)
    neg_idx = np.flatnonzero(labels == 0)
    rng = _rng()
    n_pos = min(RUN1_MAX_POS, len(pos_idx))
    n_neg = min(RUN1_MAX_NEG, len(neg_idx))
    chosen_pos = rng.choice(pos_idx, size=n_pos, replace=False)
    chosen_neg = rng.choice(neg_idx, size=n_neg, replace=False)
    chosen = np.concatenate([chosen_pos, chosen_neg])
    frame = pool.iloc[chosen][["row_id", "text"]].copy()
    frame["dataset"] = dataset
    frame["predicate_id"] = pred_id
    frame["predicate_text"] = pred_cfg["text"]
    frame["run"] = 1
    frame["role"] = ["gold_pos"] * n_pos + ["gold_neg"] * n_neg
    meta = {
        "pool_positives": int(len(pos_idx)),
        "pool_negatives": int(len(neg_idx)),
        "sampled_pos": int(n_pos),
        "sampled_neg": int(n_neg),
    }
    return frame, meta


def build() -> dict:
    cfg = datasets_config()
    LABEL_CACHE.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    rng = _rng()

    run1_parts: list[pd.DataFrame] = []
    manifest: dict = {
        "seed": SEED,
        "run1_max_pos": RUN1_MAX_POS,
        "run1_max_neg": RUN1_MAX_NEG,
        "stability_n": STABILITY_N,
        "probe32_n": PROBE32_N,
        "probe32_predicate": PROBE32_PREDICATE,
        "predicates": {},
    }
    for dataset, ds_cfg in cfg["datasets"].items():
        pool = pd.read_parquet(DATA_PROCESSED / f"{dataset}.parquet")
        for pred_id, pred_cfg in ds_cfg["predicates"].items():
            frame, meta = _sample_table(dataset, pred_id, pred_cfg, pool)
            run1_parts.append(frame)
            manifest["predicates"][pred_id] = meta
            print(f"{pred_id}: pos {meta['sampled_pos']}/{meta['pool_positives']}, neg {meta['sampled_neg']}/{meta['pool_negatives']}")
    run1 = pd.concat(run1_parts, ignore_index=True)
    run1.to_parquet(LABEL_CACHE / "pilot_jobs.parquet", index=False)

    stability_parts: list[pd.DataFrame] = []
    for pred_id, group in run1.groupby("predicate_id", sort=True):
        n = min(STABILITY_N, len(group))
        idx = np.sort(rng.choice(len(group), size=n, replace=False))
        sub = group.iloc[idx][["dataset", "predicate_id", "row_id", "text", "predicate_text"]].copy()
        sub["run"] = 2
        sub["role"] = "stability"
        stability_parts.append(sub)
        manifest["predicates"][pred_id]["stability_rows"] = int(n)
    stability = pd.concat(stability_parts, ignore_index=True)
    stability.to_parquet(LABEL_CACHE / "stability_jobs.parquet", index=False)

    # Fresh negatives for the 32-concurrency probe: exclude all pilot/stability rows.
    used = set(run1["row_id"]) | set(stability["row_id"])
    pool = pd.read_parquet(DATA_PROCESSED / "dbpedia.parquet")
    pred_cfg = cfg["datasets"]["dbpedia"]["predicates"][PROBE32_PREDICATE]
    candidates = pool.loc[
        (pool[pred_cfg["gold_column"]] == 0) & (~pool["row_id"].isin(used))
    ]
    n = min(PROBE32_N, len(candidates))
    idx = np.sort(rng.choice(len(candidates), size=n, replace=False))
    probe = candidates.iloc[idx][["row_id", "text"]].copy()
    probe["dataset"] = "dbpedia"
    probe["predicate_id"] = PROBE32_PREDICATE
    probe["predicate_text"] = pred_cfg["text"]
    probe["run"] = 3
    probe["role"] = "probe32"
    probe.to_parquet(LABEL_CACHE / "probe32_jobs.parquet", index=False)
    manifest["probe32_rows"] = int(n)

    manifest["run1_rows"] = int(len(run1))
    manifest["stability_rows"] = int(len(stability))
    (REPORTS / "j1_pilot_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {LABEL_CACHE/'pilot_jobs.parquet'} ({len(run1)} rows)")
    print(f"wrote {LABEL_CACHE/'stability_jobs.parquet'} ({len(stability)} rows)")
    print(f"wrote {LABEL_CACHE/'probe32_jobs.parquet'} ({len(probe)} rows)")
    return manifest


if __name__ == "__main__":
    build()

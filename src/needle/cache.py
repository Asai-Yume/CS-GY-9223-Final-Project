"""Label-cache schema and atomic parquet persistence.

Physical key: (dataset, predicate_id, row_id, source, model, prompt_id, run).
The `run` column is part of the key so the run=1 pilot and the run=2 stability
re-query can coexist without overwriting each other (DECISIONS.md D-010).
`model` stores the requested model; `model_reported` stores what the API echoed.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import pandas as pd

from .config import LABEL_CACHE

KEY = ["dataset", "predicate_id", "row_id", "source", "model", "prompt_id", "run"]
SHARD_GLOB = "part-*.parquet"
COLUMNS = [
    "dataset",
    "predicate_id",
    "row_id",
    "source",
    "model",
    "model_reported",
    "prompt_id",
    "value",
    "status",
    "tokens_in",
    "tokens_out",
    "latency_ms",
    "timestamp",
    "run",
    "error",
]
DTYPES = {
    "dataset": "string",
    "predicate_id": "string",
    "row_id": "string",
    "source": "string",
    "model": "string",
    "model_reported": "string",
    "prompt_id": "string",
    "value": "float64",
    "status": "string",
    "tokens_in": "Int64",
    "tokens_out": "Int64",
    "latency_ms": "float64",
    "timestamp": "string",
    "run": "int64",
    "error": "string",
}


def empty_cache() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype=DTYPES[c]) for c in COLUMNS})


def _coerce_frame(df: pd.DataFrame) -> pd.DataFrame:
    for col in COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
    df = df[COLUMNS]
    for col, dtype in DTYPES.items():
        df[col] = df[col].astype(dtype)
    return df


def records_to_frame(records: list[dict]) -> pd.DataFrame:
    if not records:
        return empty_cache()
    return _coerce_frame(pd.DataFrame(records))


def read_cache(path: str | Path | None = None) -> pd.DataFrame:
    path = Path(path) if path is not None else LABEL_CACHE / "jev.parquet"
    if not path.exists():
        return empty_cache()
    return _coerce_frame(pd.read_parquet(path))


def cached_keys(df: pd.DataFrame) -> set[tuple]:
    if df.empty:
        return set()
    return set(map(tuple, df[KEY].itertuples(index=False, name=None)))


def upsert(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    if new.empty:
        return old
    combined = pd.concat([old, new], ignore_index=True)
    combined = combined.drop_duplicates(subset=KEY, keep="last")
    return combined.sort_values(KEY, kind="stable").reset_index(drop=True)


def write_cache_atomic(df: pd.DataFrame, path: str | Path | None = None) -> Path:
    path = Path(path) if path is not None else LABEL_CACHE / "jev.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    df.to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, path)
    return path


def read_shards(shard_dir: str | Path | None = None) -> pd.DataFrame:
    shard_dir = Path(shard_dir) if shard_dir is not None else LABEL_CACHE / "shards"
    files = sorted(shard_dir.glob(SHARD_GLOB))
    if not files:
        return empty_cache()
    return _coerce_frame(pd.concat([pd.read_parquet(f) for f in files], ignore_index=True))


def read_shard_keys(shard_dir: str | Path | None = None) -> set[tuple]:
    shard_dir = Path(shard_dir) if shard_dir is not None else LABEL_CACHE / "shards"
    keys: set[tuple] = set()
    for path in sorted(shard_dir.glob(SHARD_GLOB)):
        df = pd.read_parquet(path, columns=KEY)
        keys.update(map(tuple, df[KEY].itertuples(index=False, name=None)))
    return keys


def load_cache_keys(
    cache_path: str | Path | None = None,
    shard_dir: str | Path | None = None,
) -> set[tuple]:
    keys = cached_keys(read_cache(cache_path))
    keys |= read_shard_keys(shard_dir)
    return keys


def write_shard(records: list[dict], shard_dir: str | Path | None = None) -> Path:
    shard_dir = Path(shard_dir) if shard_dir is not None else LABEL_CACHE / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    path = shard_dir / f"part-{time.time_ns()}-{os.getpid()}.parquet"
    records_to_frame(records).to_parquet(path, index=False, compression="zstd")
    return path


def merge_shards(
    cache_path: str | Path | None = None,
    shard_dir: str | Path | None = None,
    *,
    archive: bool = True,
) -> pd.DataFrame:
    """Merge base cache + shards into the main parquet, then archive the shards."""
    cache_path = Path(cache_path) if cache_path is not None else LABEL_CACHE / "jev.parquet"
    shard_dir = Path(shard_dir) if shard_dir is not None else LABEL_CACHE / "shards"
    base = read_cache(cache_path)
    shards = read_shards(shard_dir)
    merged = upsert(base, shards)
    if not shards.empty:
        write_cache_atomic(merged, cache_path)
        if archive:
            dest = LABEL_CACHE / "shards_merged" / f"shards-{time.time_ns()}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(shard_dir), str(dest))
    return merged


def append_call_log(records: list[dict], path: str | Path | None = None) -> Path:
    path = Path(path) if path is not None else LABEL_CACHE / "jev_calls.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, default=str, ensure_ascii=False) + "\n")
    return path

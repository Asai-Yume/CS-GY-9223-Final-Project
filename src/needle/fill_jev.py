"""Fill the Jev label cache (resumable, rate-limited, dry-run capable).

Usage:
    python -m needle.fill_jev --jobs cache/labels/pilot_jobs.parquet --run 1 --dry-run
    python -m needle.fill_jev --jobs cache/labels/pilot_jobs.parquet --run 1 --concurrency 16

The cache is append-only in effect: every existing key is filtered out before a
call is scheduled, so a cached key is never re-queried. Results are flushed to
`cache/labels/jev.parquet` every `--flush-every` calls; a per-call audit record
is appended to `cache/labels/jev_calls.jsonl`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .cache import (
    COLUMNS,
    DTYPES,
    KEY,
    append_call_log,
    cached_keys,
    read_cache,
    upsert,
    write_cache_atomic,
)
from .config import LABEL_CACHE, REPORTS, datasets_config, models_config
from .env import load_env

log = logging.getLogger("needle.fill_jev")

SOURCE = "jev"
PROMPT_ID = "noul_v1"
# Calibrated from the real probe call on 2026-12-05: 283 input tokens for a
# 50-char state plus a 6-token predicate. The fixed part covers the model's
# system/format overhead. Used only for dry-run estimates, never for billing.
OVERHEAD_TOKENS = 260

JOB_COLUMNS = ["dataset", "predicate_id", "row_id", "text", "run"]


@lru_cache(maxsize=1)
def _token_encoder():
    import tiktoken

    return tiktoken.get_encoding("cl100k_base")


@lru_cache(maxsize=1)
def predicate_texts() -> dict[str, str]:
    out: dict[str, str] = {}
    for ds in datasets_config()["datasets"].values():
        for pred_id, pred in ds["predicates"].items():
            out[pred_id] = pred["text"]
    return out


def estimate_input_tokens(text: str, predicate_text: str) -> int:
    """Estimate Jev input tokens (tiktoken + a fixed overhead)."""
    enc = _token_encoder()
    return len(enc.encode(str(text))) + len(enc.encode(predicate_text)) + OVERHEAD_TOKENS


@dataclass(frozen=True)
class DryRunEstimate:
    n_rows: int
    total_tokens: int
    usd: float
    wall_clock_s: float
    concurrency: int
    latency_ms: float
    tokens_per_row: float


def dry_run_estimate(
    n_rows: int,
    total_tokens: int,
    price_usd_per_1m_input_tokens: float,
    concurrency: int,
    latency_ms: float,
) -> DryRunEstimate:
    """Pure arithmetic: dollars = tokens * price / 1M; wall = rows * latency / (1000*C)."""
    if n_rows <= 0:
        raise ValueError("n_rows must be positive")
    if concurrency <= 0:
        raise ValueError("concurrency must be positive")
    usd = total_tokens * price_usd_per_1m_input_tokens / 1_000_000
    wall = n_rows * latency_ms / 1000.0 / concurrency
    return DryRunEstimate(
        n_rows=n_rows,
        total_tokens=int(total_tokens),
        usd=float(usd),
        wall_clock_s=float(wall),
        concurrency=int(concurrency),
        latency_ms=float(latency_ms),
        tokens_per_row=total_tokens / n_rows,
    )


def estimate_jobs(jobs: pd.DataFrame, tokens_per_row: float | None = None) -> int:
    n = len(jobs)
    if n == 0:
        return 0
    if tokens_per_row is not None:
        return int(round(n * tokens_per_row))
    texts = jobs["text"].fillna("").astype(str).tolist()
    preds = jobs["predicate_id"].map(predicate_texts()).fillna("").astype(str).tolist()
    return int(sum(estimate_input_tokens(t, p) for t, p in zip(texts, preds)))


def normalize_jobs(jobs: pd.DataFrame, run: int | None = None) -> pd.DataFrame:
    missing = [c for c in JOB_COLUMNS if c not in jobs.columns]
    if missing:
        raise ValueError(f"jobs missing columns: {missing}")
    out = jobs.copy()
    if run is not None:
        out["run"] = int(run)
    out["text"] = out["text"].fillna("").astype(str)
    out["dataset"] = out["dataset"].astype(str)
    out["predicate_id"] = out["predicate_id"].astype(str)
    out["row_id"] = out["row_id"].astype(str)
    out["run"] = out["run"].astype(int)
    if "predicate_text" not in out.columns:
        out["predicate_text"] = out["predicate_id"].map(predicate_texts())
    missing_text = out["predicate_text"].isna()
    if missing_text.any():
        bad = sorted(out.loc[missing_text, "predicate_id"].unique().tolist())
        raise KeyError(f"no predicate text in config for {bad}")
    out["source"] = SOURCE
    out["model"] = models_config()["jev"]["model"]
    out["prompt_id"] = PROMPT_ID
    return out


def pending_jobs(jobs: pd.DataFrame, cache: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    keys = cached_keys(cache)
    job_keys = list(map(tuple, jobs[KEY].itertuples(index=False, name=None)))
    mask = [k not in keys for k in job_keys]
    pending = jobs.loc[mask].drop_duplicates(subset=KEY, keep="first").reset_index(drop=True)
    return pending, int(len(jobs) - len(pending))


def _record_base(job: Any) -> dict:
    return {
        "dataset": job.dataset,
        "predicate_id": job.predicate_id,
        "row_id": job.row_id,
        "source": SOURCE,
        "model": models_config()["jev"]["model"],
        "model_reported": "",
        "prompt_id": PROMPT_ID,
        "value": np.nan,
        "status": "error",
        "tokens_in": 0,
        "tokens_out": 0,
        "latency_ms": np.nan,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "run": int(job.run),
        "error": "",
    }


async def _one_call(client: Any, job: Any, sem: asyncio.Semaphore, Noul: Any) -> dict:
    rec = _record_base(job)
    async with sem:
        t0 = time.perf_counter()
        try:
            response = await client.system_one(
                state=job.text,
                questions={"match": Noul(instructions=job.predicate_text)},
            )
            rec["latency_ms"] = (time.perf_counter() - t0) * 1000.0
            rec["model_reported"] = str(getattr(response, "model", "") or "")
            usage = getattr(response, "usage", None)
            rec["tokens_in"] = int(getattr(usage, "input_tokens", 0) or 0)
            rec["tokens_out"] = int(getattr(usage, "output_tokens", 0) or 0)
            answers = getattr(response, "answers", None) or {}
            answer = answers.get("match") if hasattr(answers, "get") else None
            if answer is None:
                rec["status"] = "parse_error"
                rec["error"] = "missing answers['match']"
            else:
                value = getattr(answer, "noul", None)
                if value is None or not np.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0:
                    rec["status"] = "parse_error"
                    rec["error"] = f"invalid noul={value!r}"
                else:
                    rec["value"] = float(value)
                    rec["status"] = "ok"
        except Exception as exc:  # noqa: BLE001 - recorded per row, never aborts the batch
            rec["latency_ms"] = (time.perf_counter() - t0) * 1000.0
            rec["status"] = "error"
            rec["error"] = f"{type(exc).__name__}: {exc}"[:300]
    return rec


def _flush_sync(records: list[dict], cache: pd.DataFrame, cache_path: Path, call_log_path: Path) -> pd.DataFrame:
    new = pd.DataFrame(records)
    for col in COLUMNS:
        if col not in new.columns:
            new[col] = pd.NA
    new = new[COLUMNS]
    for col, dtype in DTYPES.items():
        new[col] = new[col].astype(dtype)
    merged = upsert(cache, new)
    write_cache_atomic(merged, cache_path)
    append_call_log(records, call_log_path)
    return merged


class _FileLock:
    def __init__(self, path: Path):
        self.path = path
        self.fd: int | None = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise RuntimeError(
                f"cache lock {self.path} exists; another fill is running (delete the lock if stale)"
            ) from exc
        os.write(self.fd, str(os.getpid()).encode())
        return self

    def __exit__(self, *exc):
        if self.fd is not None:
            os.close(self.fd)
        self.path.unlink(missing_ok=True)


async def run_jobs(
    jobs: pd.DataFrame,
    *,
    client: Any,
    concurrency: int = 16,
    cache_path: str | Path | None = None,
    call_log_path: str | Path | None = None,
    flush_every: int = 50,
    use_lock: bool = True,
) -> dict:
    """Run uncached jobs through `client`, flushing results as they arrive."""
    from typesafe_sdk import Noul

    cache_path = Path(cache_path) if cache_path is not None else LABEL_CACHE / "jev.parquet"
    call_log_path = Path(call_log_path) if call_log_path is not None else LABEL_CACHE / "jev_calls.jsonl"
    jobs = normalize_jobs(jobs)
    lock = _FileLock(Path(str(cache_path) + ".lock")) if use_lock else None
    if lock is not None:
        lock.__enter__()
    try:
        cache = read_cache(cache_path)
        pending, n_cached = pending_jobs(jobs, cache)
        if pending.empty:
            log.info("all %d job rows are already cached; 0 calls", len(jobs))
            return {
                "requested": len(jobs),
                "already_cached": n_cached,
                "called": 0,
                "status_counts": {},
                "tokens_in": 0,
                "tokens_out": 0,
                "wall_clock_s": 0.0,
                "calls_per_s": 0.0,
                "concurrency": concurrency,
            }

        log.info("%d job rows: %d cached, %d to call", len(jobs), n_cached, len(pending))
        sem = asyncio.Semaphore(concurrency)
        tasks = [
            asyncio.create_task(_one_call(client, job, sem, Noul))
            for job in pending.itertuples(index=False)
        ]
        start = time.perf_counter()
        records: list[dict] = []
        all_new_records: list[dict] = []
        for fut in asyncio.as_completed(tasks):
            rec = await fut
            records.append(rec)
            all_new_records.append(rec)
            if flush_every and len(records) >= flush_every:
                cache = await asyncio.to_thread(_flush_sync, records, cache, cache_path, call_log_path)
                records = []
        if records:
            cache = await asyncio.to_thread(_flush_sync, records, cache, cache_path, call_log_path)
        wall = time.perf_counter() - start
        status_counts = Counter(r["status"] for r in all_new_records)
        tokens_in = int(sum(int(r["tokens_in"] or 0) for r in all_new_records))
        tokens_out = int(sum(int(r["tokens_out"] or 0) for r in all_new_records))
        return {
            "requested": len(jobs),
            "already_cached": n_cached,
            "called": len(pending),
            "status_counts": dict(status_counts),
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "wall_clock_s": wall,
            "calls_per_s": len(pending) / wall if wall > 0 else 0.0,
            "concurrency": concurrency,
        }
    finally:
        if lock is not None:
            lock.__exit__(None, None, None)


def print_estimate(jobs: pd.DataFrame, est: DryRunEstimate) -> None:
    print(
        f"dry-run: {est.n_rows:,} rows, {est.total_tokens:,} input tokens "
        f"({est.tokens_per_row:.1f}/row), ${est.usd:.4f} at "
        f"${models_config()['jev']['price_usd_per_1m_input_tokens']}/Mtok; "
        f"wall clock ~{est.wall_clock_s/60:.1f} min at concurrency {est.concurrency} "
        f"and {est.latency_ms:.0f} ms/call"
    )
    if "predicate_id" in jobs.columns:
        for pred_id, group in jobs.groupby("predicate_id", sort=True):
            sub = estimate_jobs(group)
            e = dry_run_estimate(
                len(group), sub, models_config()["jev"]["price_usd_per_1m_input_tokens"],
                est.concurrency, est.latency_ms,
            )
            print(f"  {pred_id}: {len(group):,} rows, {sub:,} tokens, ${e.usd:.4f}, {e.wall_clock_s/60:.2f} min")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", required=True, help="parquet/csv with dataset,predicate_id,row_id,text,run")
    parser.add_argument("--run", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--tokens-per-row", type=float, default=None)
    parser.add_argument("--latency-ms", type=float, default=450.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--flush-every", type=int, default=100)
    parser.add_argument("--cache", default=None)
    parser.add_argument("--call-log", default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    # The SDK logs every HTTP request at INFO; keep the run log readable.
    for noisy in ("typesafe_sdk", "httpx2", "httpcore2", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    path = Path(args.jobs)
    jobs = pd.read_parquet(path) if path.suffix in {".parquet", ".pq"} else pd.read_csv(path)
    jobs = normalize_jobs(jobs, run=args.run)
    if args.limit is not None:
        jobs = jobs.head(args.limit).copy()
    cache_path = Path(args.cache) if args.cache else LABEL_CACHE / "jev.parquet"
    call_log_path = Path(args.call_log) if args.call_log else LABEL_CACHE / "jev_calls.jsonl"

    est = dry_run_estimate(
        len(jobs),
        estimate_jobs(jobs, args.tokens_per_row),
        models_config()["jev"]["price_usd_per_1m_input_tokens"],
        args.concurrency,
        args.latency_ms,
    )
    print_estimate(jobs, est)
    if args.dry_run:
        return 0

    load_env()
    from typesafe_sdk import AsyncTypeSafeClient, RetryPolicy

    retry = RetryPolicy(max_retries=5, backoff_initial=1.0, backoff_max=30.0, timeout=180.0)
    started = datetime.now(timezone.utc).isoformat()

    async def _run() -> dict:
        async with AsyncTypeSafeClient(model=models_config()["jev"]["model"], retry=retry) as client:
            return await run_jobs(
                jobs,
                client=client,
                concurrency=args.concurrency,
                cache_path=cache_path,
                call_log_path=call_log_path,
                flush_every=args.flush_every,
            )

    stats = asyncio.run(_run())
    stats.update({"started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
                  "run": args.run, "model": models_config()["jev"]["model"]})
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / f"j1_run_stats_run{args.run}.json"
    out.write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

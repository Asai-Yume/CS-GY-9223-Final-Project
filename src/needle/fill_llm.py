"""Fill the DeepSeek label cache (resumable, async, dry-run capable).

The endpoint is DeepSeek's OpenAI-compatible chat-completions API.  Each job is
one predicate/text pair and asks for exactly `yes` or `no`; any other content is
stored as `parse_error` and is never guessed.

Usage:
    python -m needle.fill_llm --jobs cache/labels/j5_pilot_jobs.parquet --dry-run
    python -m needle.fill_llm --jobs cache/labels/j5_pilot_jobs.parquet --concurrency 16

The physical cache key is the same idea as Jev's:
(dataset, predicate_id, row_id, source, model, prompt_id, run).  A cached key
is filtered out before scheduling, so a second run makes zero calls.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import time
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .cache import COLUMNS, DTYPES, KEY, append_call_log
from .config import LABEL_CACHE, REPORTS, datasets_config, models_config
from .env import load_env

log = logging.getLogger("needle.fill_llm")

SOURCE = "deepseek"
MODEL = "deepseek-flash"
PROMPT_ID = "j5_v1"
PROMPT_VERSION = "v1"
PROMPT_B_ID = "j5_toxic_b_v1"
PROMPT_B_VERSION = "B"
SYSTEM = "You label rows for a database filter. Return exactly one lowercase word: yes or no. Do not explain."
USER_TEMPLATE = (
    "Condition: {predicate_text}\n"
    'Text: """{text}"""\n'
    "Does the text satisfy the condition? Answer yes or no only."
)
# Boqing's round-1 prompt B, copied from docs/project-6-reports-.../reports/toxic-prompt-ab.md.
USER_TEMPLATE_B = (
    "Condition: {predicate_text}\n"
    'Text: """{text}"""\n'
    "Predict the crowd label for this comment. Each independent reader rates it as "
    "very toxic, toxic, slightly toxic or hard to say, or not toxic. Only the first "
    "two ratings count as a positive vote. Answer yes if you expect at least half of "
    "readers to cast a positive vote, and no otherwise."
)
SCHEMA = COLUMNS + ["labeler", "prompt_version"]
PRICE_INPUT_OFFPEAK = 0.15
PRICE_OUTPUT_OFFPEAK = 0.60
PRICE_INPUT_PEAK = 0.30
PRICE_OUTPUT_PEAK = 1.20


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


def effective_concurrency(total: int, workers: int = 1) -> int:
    """Split one total in-flight limit across workers; default total is 32."""
    return max(1, int(total) // max(1, int(workers)))


def estimate_input_tokens(text: str, predicate_text: str, template: str = USER_TEMPLATE) -> int:
    enc = _token_encoder()
    return len(enc.encode(str(text))) + len(enc.encode(f"{SYSTEM}\n{template.format(predicate_text=predicate_text, text='')}"))


def normalize_jobs(jobs: pd.DataFrame, run: int | None = None, prompt_version: str = PROMPT_VERSION) -> pd.DataFrame:
    need = ["dataset", "predicate_id", "row_id", "text"]
    missing = [c for c in need if c not in jobs.columns]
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
    if out["predicate_text"].isna().any():
        bad = sorted(out.loc[out["predicate_text"].isna(), "predicate_id"].unique().tolist())
        raise KeyError(f"no predicate text for {bad}")
    if prompt_version == PROMPT_B_VERSION:
        prompt_id = PROMPT_B_ID
    else:
        prompt_id = PROMPT_ID
    out["source"] = SOURCE
    out["model"] = MODEL
    out["prompt_id"] = prompt_id
    out["labeler"] = "deepseek"
    out["prompt_version"] = prompt_version
    return out


def parse_reply(content: Any) -> float:
    """Return 1.0/0.0 for exactly yes/no, otherwise NaN (never guessed)."""
    if not isinstance(content, str):
        return float("nan")
    value = content.strip().lower()
    if value == "yes":
        return 1.0
    if value == "no":
        return 0.0
    return float("nan")


def empty_cache() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype=DTYPES.get(c, "object")) for c in SCHEMA})


def read_cache(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return empty_cache()
    df = pd.read_parquet(path)
    for col in SCHEMA:
        if col not in df.columns:
            df[col] = pd.NA
    for col, dtype in DTYPES.items():
        if col in df.columns:
            df[col] = df[col].astype(dtype)
    return df[SCHEMA]


def write_cache(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    df[SCHEMA].to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, path)


def cached_keys(df: pd.DataFrame) -> set[tuple]:
    if df.empty:
        return set()
    return set(map(tuple, df[KEY].itertuples(index=False, name=None)))


def pending_jobs(jobs: pd.DataFrame, cache: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    keys = cached_keys(cache)
    mask = [tuple(k) not in keys for k in jobs[KEY].itertuples(index=False, name=None)]
    pending = jobs.loc[mask].drop_duplicates(subset=KEY, keep="first").reset_index(drop=True)
    return pending, int(len(jobs) - len(pending))


def dry_run_estimate(
    n_rows: int,
    tokens_in: int,
    tokens_out: int,
    price_in_per_m: float,
    price_out_per_m: float,
    concurrency: int,
    latency_ms: float,
) -> dict:
    if n_rows <= 0 or concurrency <= 0:
        raise ValueError("n_rows and concurrency must be positive")
    usd = (tokens_in * price_in_per_m + tokens_out * price_out_per_m) / 1_000_000
    wall = n_rows * latency_ms / 1000.0 / concurrency
    return {
        "rows": n_rows,
        "tokens_in": int(tokens_in),
        "tokens_out": int(tokens_out),
        "usd": float(usd),
        "wall_clock_s": float(wall),
        "concurrency": int(concurrency),
        "latency_ms": float(latency_ms),
        "tokens_per_row": tokens_in / n_rows,
    }


def _record_base(job: Any) -> dict:
    return {
        "dataset": job.dataset,
        "predicate_id": job.predicate_id,
        "row_id": job.row_id,
        "source": SOURCE,
        "model": MODEL,
        "model_reported": "",
        "prompt_id": job.prompt_id,
        "labeler": "deepseek",
        "prompt_version": job.prompt_version,
        "value": np.nan,
        "status": "error",
        "tokens_in": 0,
        "tokens_out": 0,
        "latency_ms": np.nan,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "run": int(job.run),
        "error": "",
    }


class _Budget:
    def __init__(self, limit_usd: float):
        self.limit = float(limit_usd)
        self.spent = 0.0
        self.lock = asyncio.Lock()
        self.stopped = False

    async def can_call(self) -> bool:
        async with self.lock:
            if self.spent >= self.limit:
                self.stopped = True
                return False
            return True

    async def charge(self, usd: float) -> None:
        async with self.lock:
            self.spent += float(usd)
            if self.spent >= self.limit:
                self.stopped = True


async def _one_call(session: Any, job: Any, sem: asyncio.Semaphore, max_retries: int,
                    budget: _Budget | None = None) -> dict:
    rec = _record_base(job)
    if budget is not None and not await budget.can_call():
        rec["status"] = "budget_stop"
        rec["error"] = "budget ceiling reached before call"
        return rec
    body = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": (USER_TEMPLATE_B if job.prompt_id == PROMPT_B_ID else USER_TEMPLATE).format(predicate_text=job.predicate_text, text=job.text[:2000])},
        ],
        "temperature": 0,
        "max_tokens": 8,
        "thinking": {"type": "disabled"},
    }
    async with sem:
        t0 = time.perf_counter()
        last = ""
        for attempt in range(max_retries + 1):
            try:
                async with session.post(
                    "https://api.deepseek.com/chat/completions",
                    headers={"Authorization": f"Bearer {os.environ['DEEPSEEK_API_KEY']}", "Content-Type": "application/json"},
                    json=body,
                ) as resp:
                    text = await resp.text()
                    if resp.status in (429, 500, 502, 503, 504):
                        last = f"HTTP {resp.status}: {text[:180]}"
                        if attempt < max_retries:
                            await asyncio.sleep(min(30.0, 1.5 * (2**attempt)) + 0.15 * np.random.random())
                            continue
                        rec["status"] = "error"
                        rec["error"] = last
                        break
                    if resp.status != 200:
                        rec["status"] = "error"
                        rec["error"] = f"HTTP {resp.status}: {text[:300]}"
                        break
                    data = json.loads(text)
                    rec["model_reported"] = str(data.get("model", ""))
                    if rec["model_reported"] != MODEL:
                        rec["status"] = "error"
                        rec["error"] = f"model changed: {rec['model_reported']!r} != {MODEL!r}"
                        break
                    usage = data.get("usage") or {}
                    rec["tokens_in"] = int(usage.get("prompt_tokens", 0) or 0)
                    rec["tokens_out"] = int(usage.get("completion_tokens", 0) or 0)
                    content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content", "")
                    value = parse_reply(content)
                    if np.isfinite(value):
                        rec["value"] = value
                        rec["status"] = "ok"
                    else:
                        rec["status"] = "parse_error"
                        rec["error"] = f"non-yes/no content: {content!r}"[:300]
                    break
            except Exception as exc:  # noqa: BLE001
                last = f"{type(exc).__name__}: {exc}"[:300]
                if attempt < max_retries:
                    await asyncio.sleep(min(30.0, 1.5 * (2**attempt)) + 0.15 * np.random.random())
                    continue
                rec["status"] = "error"
                rec["error"] = last
        rec["latency_ms"] = (time.perf_counter() - t0) * 1000.0
    if budget is not None:
        await budget.charge((int(rec["tokens_in"] or 0) * PRICE_INPUT_PEAK
                             + int(rec["tokens_out"] or 0) * PRICE_OUTPUT_PEAK) / 1_000_000)
    return rec


def _flush(records: list[dict], cache: pd.DataFrame, cache_path: Path, call_log_path: Path) -> pd.DataFrame:
    new = pd.DataFrame(records)
    for col in SCHEMA:
        if col not in new.columns:
            new[col] = pd.NA
    for col, dtype in DTYPES.items():
        if col in new.columns:
            new[col] = new[col].astype(dtype)
    merged = pd.concat([cache, new[SCHEMA]], ignore_index=True)
    merged = merged.drop_duplicates(subset=KEY, keep="last").sort_values(KEY, kind="stable").reset_index(drop=True)
    write_cache(merged, cache_path)
    append_call_log(records, call_log_path)
    return merged


async def run_jobs(
    jobs: pd.DataFrame,
    *,
    concurrency: int = 16,
    cache_path: str | Path = LABEL_CACHE / "deepseek.parquet",
    call_log_path: str | Path = LABEL_CACHE / "deepseek_calls.jsonl",
    flush_every: int = 5000,
    chunk_size: int = 5000,
    max_retries: int = 5,
    max_usd: float | None = None,
    workers: int = 1,
) -> dict:
    import aiohttp

    cache_path, call_log_path = Path(cache_path), Path(call_log_path)
    cache = read_cache(cache_path)
    pending, n_cached = pending_jobs(jobs, cache)
    if pending.empty:
        log.info("all %d job rows are already cached; 0 calls", len(jobs))
        return {"requested": len(jobs), "already_cached": n_cached, "called": 0,
                "status_counts": {}, "tokens_in": 0, "tokens_out": 0,
                "wall_clock_s": 0.0, "calls_per_s": 0.0, "concurrency": concurrency,
                "spent_peak_usd": 0.0, "budget_stopped": False}
    log.info("%d job rows: %d cached, %d to call", len(jobs), n_cached, len(pending))
    per_worker = effective_concurrency(concurrency, workers)
    sem = asyncio.Semaphore(per_worker)
    budget = _Budget(max_usd) if max_usd is not None else None
    timeout = aiohttp.ClientTimeout(total=180)
    records: list[dict] = []
    status_counts: Counter = Counter()
    tokens_in = tokens_out = n_called = 0
    start = time.perf_counter()
    async with aiohttp.ClientSession(timeout=timeout) as session:
        for start_i in range(0, len(pending), chunk_size):
            chunk = pending.iloc[start_i:start_i + chunk_size]
            tasks = [asyncio.create_task(_one_call(session, job, sem, max_retries, budget))
                     for job in chunk.itertuples(index=False)]
            for fut in asyncio.as_completed(tasks):
                rec = await fut
                records.append(rec)
                status_counts[rec["status"]] += 1
                tokens_in += int(rec["tokens_in"] or 0)
                tokens_out += int(rec["tokens_out"] or 0)
                if rec["status"] not in ("budget_stop",):
                    n_called += 1
                if len(records) >= flush_every:
                    cache = await asyncio.to_thread(_flush, records, cache, cache_path, call_log_path)
                    records = []
            if budget is not None and budget.stopped:
                log.warning("budget ceiling %.2f reached; stopping before next chunk", budget.limit)
                break
    if records:
        cache = await asyncio.to_thread(_flush, records, cache, cache_path, call_log_path)
    wall = time.perf_counter() - start
    return {
        "requested": len(jobs), "already_cached": n_cached, "called": n_called,
        "status_counts": dict(status_counts),
        "tokens_in": int(tokens_in), "tokens_out": int(tokens_out),
        "wall_clock_s": wall, "calls_per_s": n_called / wall if wall else 0.0,
        "concurrency": concurrency,
        "spent_peak_usd": float(budget.spent) if budget is not None else float("nan"),
        "budget_stopped": bool(budget.stopped) if budget is not None else False,
    }


def estimate_jobs(jobs: pd.DataFrame, tokens_per_row: float | None = None) -> tuple[int, int]:
    if tokens_per_row is not None:
        return int(round(len(jobs) * tokens_per_row)), int(len(jobs) * 2)
    tin = sum(estimate_input_tokens(t, p) for t, p in zip(jobs["text"], jobs["predicate_text"]))
    return int(tin), int(len(jobs) * 2)


def print_estimate(jobs: pd.DataFrame, tokens_in: int, tokens_out: int, concurrency: int, latency_ms: float) -> dict:
    est = dry_run_estimate(len(jobs), tokens_in, tokens_out, PRICE_INPUT_PEAK, PRICE_OUTPUT_PEAK, concurrency, latency_ms)
    print(f"dry-run: {len(jobs):,} rows, {tokens_in:,} input + {tokens_out:,} output tokens")
    print(f"  ${est['usd']:.4f} at peak ${PRICE_INPUT_PEAK}/M input + ${PRICE_OUTPUT_PEAK}/M output; "
          f"wall ~{est['wall_clock_s']/60:.1f} min at C={concurrency}, {latency_ms:.0f} ms/call")
    for pred_id, g in jobs.groupby("predicate_id", sort=True):
        tin, tout = estimate_jobs(g)
        e = dry_run_estimate(len(g), tin, tout, PRICE_INPUT_PEAK, PRICE_OUTPUT_PEAK, concurrency, latency_ms)
        print(f"  {pred_id}: {len(g):,} rows, {tin:,} in, ${e['usd']:.4f}, {e['wall_clock_s']/60:.2f} min")
    return est


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", required=True)
    parser.add_argument("--run", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--tokens-per-row", type=float, default=None)
    parser.add_argument("--latency-ms", type=float, default=750.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--flush-every", type=int, default=5000)
    parser.add_argument("--chunk-size", type=int, default=5000)
    parser.add_argument("--cache", default=None)
    parser.add_argument("--call-log", default=None)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--max-usd", type=float, default=25.0)
    parser.add_argument("--workers", type=int, default=1,
                        help="split the total in-flight limit across this many workers")
    parser.add_argument("--prompt-version", choices=["v1", "B"], default="v1")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for noisy in ("aiohttp", "httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    path = Path(args.jobs)
    jobs = pd.read_parquet(path) if path.suffix in {".parquet", ".pq"} else pd.read_csv(path)
    jobs = normalize_jobs(jobs, run=args.run, prompt_version=args.prompt_version)
    if args.limit:
        jobs = jobs.head(args.limit).copy()
    cache_path = Path(args.cache) if args.cache else LABEL_CACHE / "deepseek.parquet"
    cache = read_cache(cache_path)
    pending, n_cached = pending_jobs(jobs, cache)
    est_jobs = pending if len(pending) else jobs
    tin, tout = estimate_jobs(est_jobs, args.tokens_per_row)
    print(f"cached keys: {n_cached:,}; pending: {len(pending):,}", flush=True)
    est = print_estimate(est_jobs, tin, tout, args.concurrency, args.latency_ms)
    if args.dry_run:
        return 0

    load_env()
    if not os.environ.get("DEEPSEEK_API_KEY"):
        raise SystemExit("DEEPSEEK_API_KEY is missing from .env")
    stats = asyncio.run(run_jobs(
        jobs, concurrency=args.concurrency,
        cache_path=args.cache or LABEL_CACHE / "deepseek.parquet",
        call_log_path=args.call_log or LABEL_CACHE / "deepseek_calls.jsonl",
        flush_every=args.flush_every, max_retries=args.max_retries,
        chunk_size=args.chunk_size, max_usd=args.max_usd, workers=args.workers,
    ))
    stats.update({"started_utc": datetime.now(timezone.utc).isoformat(),
                  "run": args.run, "model": MODEL,
                  "prompt_id": jobs["prompt_id"].iloc[0] if len(jobs) else PROMPT_ID,
                  "prompt_version": args.prompt_version})
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / f"j6_fill_stats_run{args.run}_c{args.concurrency}.json"
    out.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

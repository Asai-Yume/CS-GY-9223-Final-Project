"""J2 full Jev pass: preflight, sharded resumable fill, and run stats.

Preflight counts only uncached keys and prints calls/tokens/$ per dataset and in
total. The fill writes append-only parquet shards, then merges them into the main
cache. No cached key is re-queried.

Run:
    python -m needle.full_pass --preflight
    python -m needle.full_pass --concurrency 32 --max-usd 23
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import httpx2

from .cache import (
    KEY,
    append_call_log,
    load_cache_keys,
    merge_shards,
    write_shard,
)
from .config import DATA_PROCESSED, LABEL_CACHE, REPORTS, datasets_config, models_config
from .env import load_env
from .fill_jev import (
    OVERHEAD_TOKENS,
    _FileLock,
    _one_call,
    estimate_input_tokens,
    normalize_jobs,
)

log = logging.getLogger("needle.full_pass")

SHARD_DIR = LABEL_CACHE / "shards"
STATS_PATH = REPORTS / "j2_full_pass_stats.json"
PREFLIGHT_PATH = REPORTS / "j2_preflight.json"
J1_PROBE_CALLS_PER_S = 314.4230902256254


def _read_run3_throughput() -> float:
    path = REPORTS / "j1_run_stats_run3.json"
    if path.exists():
        stats = json.loads(path.read_text())
        if stats.get("calls_per_s"):
            return float(stats["calls_per_s"])
    return J1_PROBE_CALLS_PER_S


def build_jobs(pool: pd.DataFrame, dataset: str, pred_id: str) -> pd.DataFrame:
    pred_cfg = datasets_config()["datasets"][dataset]["predicates"][pred_id]
    jobs = pd.DataFrame(
        {
            "dataset": dataset,
            "predicate_id": pred_id,
            "row_id": pool["row_id"].astype(str).to_numpy(),
            "text": pool["text"].fillna("").astype(str).to_numpy(),
            "run": 1,
        }
    )
    jobs["predicate_text"] = pred_cfg["text"]
    return jobs


def filter_pending(jobs: pd.DataFrame, cache_keys: set[tuple]) -> tuple[pd.DataFrame, int]:
    job_keys = list(map(tuple, jobs[KEY].itertuples(index=False, name=None)))
    mask = [k not in cache_keys for k in job_keys]
    pending = jobs.loc[mask].drop_duplicates(subset=KEY, keep="first").reset_index(drop=True)
    return pending, int(len(jobs) - len(pending))


def estimate_jobs_fast(jobs: pd.DataFrame) -> int:
    """Estimated Jev input tokens: tiktoken batch + per-call overhead."""
    if jobs.empty:
        return 0
    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")
    text_counts = [len(x) for x in enc.encode_batch(jobs["text"].tolist())]
    pred_tokens = {p: len(enc.encode(p)) for p in jobs["predicate_text"].unique()}
    pred_part = sum(int(pred_tokens[p]) + OVERHEAD_TOKENS for p in jobs["predicate_text"])
    return int(sum(text_counts) + pred_part)


def preflight() -> dict:
    cfg = datasets_config()
    price = float(models_config()["jev"]["price_usd_per_1m_input_tokens"])
    cached = load_cache_keys()
    tput = _read_run3_throughput()
    per_filter: dict[str, dict] = {}
    per_dataset: dict[str, dict] = {}

    print("=== J2 preflight (uncached keys only) ===")
    for dataset, ds_cfg in cfg["datasets"].items():
        pool = pd.read_parquet(DATA_PROCESSED / f"{dataset}.parquet")
        ds_row = {"rows": int(len(pool)), "calls": 0, "tokens": 0, "cached": 0}
        for pred_id in ds_cfg["predicates"]:
            jobs = build_jobs(pool, dataset, pred_id)
            jobs = normalize_jobs(jobs, run=1)
            pending, n_cached = filter_pending(jobs, cached)
            tokens = estimate_jobs_fast(pending)
            entry = {
                "dataset": dataset,
                "predicate_id": pred_id,
                "pool_rows": int(len(pool)),
                "cached": int(n_cached),
                "calls": int(len(pending)),
                "tokens": int(tokens),
                "dollars_0042": tokens * price / 1e6,
                "dollars_0040": tokens * 0.040 / 1e6,
                "wall_clock_s_at_32": len(pending) / tput if tput else float("nan"),
            }
            per_filter[pred_id] = entry
            ds_row["calls"] += entry["calls"]
            ds_row["tokens"] += entry["tokens"]
            ds_row["cached"] += entry["cached"]
            print(
                f"  {pred_id:24s} calls {entry['calls']:>7,}  tokens {entry['tokens']:>12,}  "
                f"$0.042 {entry['dollars_0042']:>7.2f}  $0.040 {entry['dollars_0040']:>7.2f}"
            )
        ds_row["dollars_0042"] = ds_row["tokens"] * price / 1e6
        ds_row["dollars_0040"] = ds_row["tokens"] * 0.040 / 1e6
        ds_row["wall_clock_s_at_32"] = ds_row["calls"] / tput if tput else float("nan")
        per_dataset[dataset] = ds_row
        print(
            f"{dataset}: calls {ds_row['calls']:,}, tokens {ds_row['tokens']:,}, "
            f"$0.042 {ds_row['dollars_0042']:.2f}, $0.040 {ds_row['dollars_0040']:.2f}"
        )

    totals = {
        "calls": int(sum(d["calls"] for d in per_dataset.values())),
        "tokens": int(sum(d["tokens"] for d in per_dataset.values())),
        "dollars_0042": sum(d["tokens"] for d in per_dataset.values()) * price / 1e6,
        "dollars_0040": sum(d["tokens"] for d in per_dataset.values()) * 0.040 / 1e6,
        "cached": int(sum(d["cached"] for d in per_dataset.values())),
    }
    totals["wall_clock_s_at_32"] = totals["calls"] / tput if tput else float("nan")
    print(
        f"TOTAL: calls {totals['calls']:,}, tokens {totals['tokens']:,}, "
        f"$0.042 {totals['dollars_0042']:.2f}, $0.040 {totals['dollars_0040']:.2f}, "
        f"wall ~{totals['wall_clock_s_at_32']/60:.1f} min at 32"
    )
    out = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "price_0042": price,
        "price_0040": 0.040,
        "throughput_calls_per_s_at_32": tput,
        "per_filter": per_filter,
        "per_dataset": per_dataset,
        "totals": totals,
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    PREFLIGHT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


class CountingTransport(httpx2.AsyncBaseTransport):
    """Wrap httpx2's transport to count status codes and total requests."""

    def __init__(self):
        self._inner = httpx2.AsyncHTTPTransport()
        self.requests = 0
        self.status_counts: Counter = Counter()

    async def handle_async_request(self, request):
        self.requests += 1
        response = await self._inner.handle_async_request(request)
        self.status_counts[response.status_code] += 1
        return response

    async def aclose(self):
        await self._inner.aclose()

    def snapshot(self) -> dict:
        return {"requests": self.requests, "status_counts": dict(self.status_counts)}

    def reset(self) -> None:
        self.requests = 0
        self.status_counts = Counter()

    def delta(self, before: dict) -> dict:
        return {
            "requests": self.requests - before["requests"],
            "status_counts": {
                k: v - before["status_counts"].get(k, 0)
                for k, v in self.status_counts.items()
                if v - before["status_counts"].get(k, 0) > 0
            },
        }


async def run_sharded(
    jobs: pd.DataFrame,
    *,
    client: Any,
    cache_keys: set[tuple],
    concurrency: int,
    shard_dir: Path,
    call_log_path: Path,
    flush_every: int = 10_000,
    max_usd: float | None = None,
    price_usd_per_mtok: float = 0.042,
) -> dict:
    """Run uncached jobs, writing each flush to a new parquet shard."""
    from typesafe_sdk import Noul

    jobs = normalize_jobs(jobs, run=1)
    pending, n_cached = filter_pending(jobs, cache_keys)
    if pending.empty:
        log.info("all %d rows already cached; 0 calls", len(jobs))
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
            "budget_exceeded": False,
            "shards_written": 0,
        }

    log.info("%d rows: %d cached, %d to call", len(jobs), n_cached, len(pending))
    sem = asyncio.Semaphore(concurrency)
    tasks = [asyncio.create_task(_one_call(client, job, sem, Noul)) for job in pending.itertuples(index=False)]
    start = time.perf_counter()
    records: list[dict] = []
    all_new: list[dict] = []
    shards = 0
    spent_tokens = 0
    budget_exceeded = False
    for fut in asyncio.as_completed(tasks):
        rec = await fut
        records.append(rec)
        all_new.append(rec)
        cache_keys.add(tuple(rec[k] for k in KEY))
        spent_tokens += int(rec["tokens_in"] or 0)
        if flush_every and len(records) >= flush_every:
            write_shard(records, shard_dir)
            append_call_log(records, call_log_path)
            shards += 1
            records = []
            if max_usd is not None and spent_tokens * price_usd_per_mtok / 1e6 > max_usd:
                budget_exceeded = True
                for t in tasks:
                    t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                break
    if records:
        write_shard(records, shard_dir)
        append_call_log(records, call_log_path)
        shards += 1
    wall = time.perf_counter() - start
    status_counts = Counter(r["status"] for r in all_new)
    tokens_in = int(sum(int(r["tokens_in"] or 0) for r in all_new))
    tokens_out = int(sum(int(r["tokens_out"] or 0) for r in all_new))
    return {
        "requested": len(jobs),
        "already_cached": n_cached,
        "called": len(all_new),
        "status_counts": dict(status_counts),
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "wall_clock_s": wall,
        "calls_per_s": len(all_new) / wall if wall > 0 else 0.0,
        "concurrency": concurrency,
        "budget_exceeded": budget_exceeded,
        "shards_written": shards,
        "dollars_0042": tokens_in * 0.042 / 1e6,
        "dollars_0040": tokens_in * 0.040 / 1e6,
    }


def _write_stats(stats: dict) -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--max-usd", type=float, default=23.0)
    parser.add_argument("--flush-every", type=int, default=10_000)
    parser.add_argument("--no-merge", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for noisy in ("typesafe_sdk", "httpx2", "httpcore2", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    pre = preflight()
    if args.preflight:
        return 0
    if pre["totals"]["dollars_0042"] > args.max_usd:
        print(
            f"STOP: preflight ${pre['totals']['dollars_0042']:.2f} exceeds max "
            f"${args.max_usd:.2f}; no calls made."
        )
        return 2

    load_env()
    from typesafe_sdk import AsyncTypeSafeClient, RetryPolicy

    cfg = datasets_config()
    transport = CountingTransport()
    retry = RetryPolicy(max_retries=5, backoff_initial=1.0, backoff_max=30.0, timeout=180.0)
    cache_path = LABEL_CACHE / "jev.parquet"
    call_log_path = LABEL_CACHE / "jev_calls.jsonl"
    cache_keys = load_cache_keys(cache_path, SHARD_DIR)
    stats: dict = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "concurrency": args.concurrency,
        "max_usd": args.max_usd,
        "preflight": pre,
        "filters": {},
    }
    spent_usd = 0.0
    lock = _FileLock(Path(str(cache_path) + ".lock"))
    lock.__enter__()
    try:
        async def _run() -> None:
            nonlocal spent_usd
            async with AsyncTypeSafeClient(
                model=models_config()["jev"]["model"], retry=retry, transport=transport
            ) as client:
                # A free models request verifies the counting transport before spending.
                try:
                    await client.models.list()
                    print("transport check:", transport.snapshot())
                    transport.reset()
                except Exception as exc:  # noqa: BLE001
                    print("transport check failed (continuing without counts):", type(exc).__name__)
                for dataset, ds_cfg in cfg["datasets"].items():
                    pool = pd.read_parquet(DATA_PROCESSED / f"{dataset}.parquet")
                    for pred_id in ds_cfg["predicates"]:
                        before = transport.snapshot()
                        jobs = build_jobs(pool, dataset, pred_id)
                        remaining = max(0.0, args.max_usd - spent_usd)
                        res = await run_sharded(
                            jobs,
                            client=client,
                            cache_keys=cache_keys,
                            concurrency=args.concurrency,
                            shard_dir=SHARD_DIR,
                            call_log_path=call_log_path,
                            flush_every=args.flush_every,
                            max_usd=remaining,
                            price_usd_per_mtok=0.042,
                        )
                        delta = transport.delta(before)
                        res["http_requests"] = delta["requests"]
                        res["http_status_counts"] = delta["status_counts"]
                        res["http_429"] = int(delta["status_counts"].get(429, 0))
                        res["retries"] = int(max(0, delta["requests"] - res["called"]))
                        stats["filters"][pred_id] = res
                        spent_usd += res["dollars_0042"]
                        stats["spent_usd"] = spent_usd
                        stats["updated_utc"] = datetime.now(timezone.utc).isoformat()
                        _write_stats(stats)
                        print(
                            f"{pred_id}: called {res['called']:,}, ok {res['status_counts'].get('ok', 0):,}, "
                            f"tokens {res['tokens_in']:,}, ${res['dollars_0042']:.2f}, "
                            f"{res['calls_per_s']:.0f} calls/s, 429 {res['http_429']}, "
                            f"retries {res['retries']}, cumulative ${spent_usd:.2f}"
                        )
                        if res["budget_exceeded"] or spent_usd > args.max_usd:
                            print(f"STOP: stage spend ${spent_usd:.2f} would exceed ${args.max_usd:.2f}")
                            return

        asyncio.run(_run())
    finally:
        lock.__exit__(None, None, None)
        stats["finished_utc"] = datetime.now(timezone.utc).isoformat()
        stats["total"] = {
            "called": int(sum(r["called"] for r in stats["filters"].values())),
            "tokens_in": int(sum(r["tokens_in"] for r in stats["filters"].values())),
            "tokens_out": int(sum(r["tokens_out"] for r in stats["filters"].values())),
            "dollars_0042": float(sum(r["dollars_0042"] for r in stats["filters"].values())),
            "dollars_0040": float(sum(r["dollars_0040"] for r in stats["filters"].values())),
            "wall_clock_s": float(sum(r["wall_clock_s"] for r in stats["filters"].values())),
            "http_429": int(sum(r["http_429"] for r in stats["filters"].values())),
            "retries": int(sum(r["retries"] for r in stats["filters"].values())),
        }
        stats["total"]["calls_per_s"] = (
            stats["total"]["called"] / stats["total"]["wall_clock_s"]
            if stats["total"]["wall_clock_s"]
            else 0.0
        )
        stats["complete"] = len(stats["filters"]) == sum(
            len(d["predicates"]) for d in cfg["datasets"].values()
        ) and not any(r.get("budget_exceeded") for r in stats["filters"].values())
        _write_stats(stats)
        if not args.no_merge and (stats["total"]["called"] > 0 or any(SHARD_DIR.glob("part-*.parquet"))):
            merged = merge_shards(cache_path, SHARD_DIR)
            stats["merged_cache_rows"] = int(len(merged))
            _write_stats(stats)
    print(json.dumps(stats.get("total", {}), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

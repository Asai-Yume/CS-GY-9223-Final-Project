import numpy as np
import pandas as pd

from needle.fill_llm import dry_run_estimate, effective_concurrency, normalize_jobs, parse_reply, pending_jobs


def test_parse_reply_yes_no_unparseable():
    assert parse_reply("yes") == 1.0
    assert parse_reply(" No\n") == 0.0
    assert np.isnan(parse_reply("maybe"))
    assert np.isnan(parse_reply("Yes, because..."))
    assert np.isnan(parse_reply(None))


def test_dry_run_arithmetic():
    e = dry_run_estimate(
        n_rows=1000, tokens_in=1_000_000, tokens_out=100_000,
        price_in_per_m=0.30, price_out_per_m=1.20,
        concurrency=16, latency_ms=800.0,
    )
    assert e["usd"] == 0.30 + 0.12
    assert e["wall_clock_s"] == 50.0
    assert e["tokens_per_row"] == 1000.0


def test_concurrency_is_total_across_workers():
    assert effective_concurrency(32, 1) == 32
    assert effective_concurrency(32, 4) == 8
    assert effective_concurrency(32, 40) == 1
    assert 4 * effective_concurrency(32, 4) == 32


def test_second_run_makes_zero_calls():
    jobs = normalize_jobs(pd.DataFrame({
        "dataset": ["toxic"], "predicate_id": ["toxic.toxic"],
        "row_id": ["toxic:1"], "text": ["x"],
    }), run=1)
    pending, cached = pending_jobs(jobs, jobs.copy())
    assert len(pending) == 0
    assert cached == 1

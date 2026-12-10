import asyncio
import shutil
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from needle.cache import read_cache
from needle.fill_jev import dry_run_estimate, estimate_jobs, run_jobs


@pytest.fixture
def workdir(request):
    """Workspace-local temp dir; avoids Windows tempfile ACLs in the sandbox."""
    path = Path("tests/_tmp") / request.node.name
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)
    yield path
    shutil.rmtree(path, ignore_errors=True)


class FakeClient:
    def __init__(self, noul=0.9, fail=False):
        self.calls = 0
        self.noul = noul
        self.fail = fail

    async def system_one(self, *, state, questions):
        self.calls += 1
        await asyncio.sleep(0)
        if self.fail:
            raise RuntimeError("fake API failure")
        return SimpleNamespace(
            model="jev-fake",
            usage=SimpleNamespace(input_tokens=100, output_tokens=5),
            answers={"match": SimpleNamespace(type="noul", noul=self.noul)},
        )


def jobs_frame(n=3, predicate_id="dbpedia.organism"):
    return pd.DataFrame(
        {
            "dataset": ["dbpedia"] * n,
            "predicate_id": [predicate_id] * n,
            "row_id": [f"dbpedia:{i}" for i in range(n)],
            "text": [f"article number {i}" for i in range(n)],
            "run": [1] * n,
        }
    )


@pytest.mark.asyncio
async def test_first_run_calls_and_second_run_makes_zero_calls(workdir):
    jobs = jobs_frame(3)
    cache_path = workdir / "jev.parquet"
    log_path = workdir / "calls.jsonl"

    first = FakeClient()
    stats1 = await run_jobs(
        jobs, client=first, cache_path=cache_path, call_log_path=log_path, flush_every=2, use_lock=False
    )
    assert first.calls == 3
    assert stats1["called"] == 3
    assert stats1["status_counts"] == {"ok": 3}
    assert stats1["tokens_in"] == 300
    assert len(read_cache(cache_path)) == 3

    second = FakeClient()
    stats2 = await run_jobs(
        jobs, client=second, cache_path=cache_path, call_log_path=log_path, use_lock=False
    )
    assert second.calls == 0, "a cached key must never be re-queried"
    assert stats2["called"] == 0
    assert stats2["already_cached"] == 3


@pytest.mark.asyncio
async def test_error_status_is_logged(workdir):
    jobs = jobs_frame(1)
    stats = await run_jobs(
        jobs,
        client=FakeClient(fail=True),
        cache_path=workdir / "jev.parquet",
        call_log_path=workdir / "calls.jsonl",
        use_lock=False,
    )
    assert stats["status_counts"] == {"error": 1}
    df = read_cache(workdir / "jev.parquet")
    assert df.loc[0, "status"] == "error"
    assert "fake API failure" in df.loc[0, "error"]


@pytest.mark.asyncio
async def test_parse_error_status_is_logged(workdir):
    jobs = jobs_frame(1)
    stats = await run_jobs(
        jobs,
        client=FakeClient(noul=float("nan")),
        cache_path=workdir / "jev.parquet",
        call_log_path=workdir / "calls.jsonl",
        use_lock=False,
    )
    assert stats["status_counts"] == {"parse_error": 1}


def test_dry_run_arithmetic():
    est = dry_run_estimate(
        n_rows=1000,
        total_tokens=300_000,
        price_usd_per_1m_input_tokens=0.042,
        concurrency=16,
        latency_ms=400,
    )
    assert est.usd == pytest.approx(0.0126)
    assert est.wall_clock_s == pytest.approx(25.0)
    assert est.tokens_per_row == pytest.approx(300.0)


def test_dry_run_tokens_per_row_override():
    jobs = jobs_frame(1000)
    assert estimate_jobs(jobs, tokens_per_row=250) == 250_000

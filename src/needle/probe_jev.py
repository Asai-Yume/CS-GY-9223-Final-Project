"""One real Jev call to verify the SDK method, arguments and response fields.

This is the only call made before `fill_jev.py` is written. It prints a dry-run
estimate first, redacts the state text, and writes the redacted response to
`reports/jev_probe_raw.json`.
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timezone

from .config import REPORTS, models_config
from .env import load_env


async def probe() -> dict:
    from typesafe_sdk import AsyncTypeSafeClient, Noul

    load_env()
    cfg = models_config()["jev"]
    model = cfg["model"]
    text = "The weather is nice today, and I enjoyed the walk."
    predicate = "The conversation is toxic."
    # Rough dry run: 1 row, ~40 tokens, $0.042/Mtok input.
    est_tokens = 40
    est_usd = est_tokens * cfg["price_usd_per_1m_input_tokens"] / 1_000_000
    print(f"dry-run: 1 row x ~{est_tokens} tokens x ${cfg['price_usd_per_1m_input_tokens']}/Mtok = ${est_usd:.8f}")

    t0 = time.perf_counter()
    async with AsyncTypeSafeClient(model=model) as client:
        response = await client.system_one(
            state=text,
            questions={"match": Noul(instructions=predicate)},
        )
    latency_ms = (time.perf_counter() - t0) * 1000

    payload = response.model_dump(mode="json")
    # Do not record the input text; the response does not echo it, but be explicit.
    payload["state"] = f"[REDACTED: {len(text)} chars]"
    payload["_probe"] = {
        "predicate": predicate,
        "latency_ms": round(latency_ms, 1),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "sdk": "typesafe-sdk==0.7.6",
        "requested_model": model,
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / "jev_probe_raw.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"wrote {out}")
    return payload


if __name__ == "__main__":
    asyncio.run(probe())

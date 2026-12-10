"""Minimal `.env` loader (no python-dotenv dependency).

Reads KEY=VALUE lines from the repo `.env`, ignoring comments and blank lines.
Existing environment variables win; values are never logged.
"""

from __future__ import annotations

import os
from pathlib import Path

from .config import ROOT


def load_env(path: str | Path | None = None) -> Path | None:
    path = Path(path) if path is not None else ROOT / ".env"
    if not path.exists():
        return None
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value:
            os.environ.setdefault(key, value)
    return path

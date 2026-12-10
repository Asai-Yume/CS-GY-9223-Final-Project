#!/usr/bin/env python3
"""Verify local artifact files against ARTIFACTS.md (sizes and SHA-256)."""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

ROW = re.compile(r"^\|\s*`([^`]+)`\s*\|\s*(\d+)\s*\|\s*`([0-9a-fA-F]{64})`")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rows(text: str):
    for line in text.splitlines():
        m = ROW.match(line)
        if not m:
            continue
        rel, size, digest = m.group(1), int(m.group(2)), m.group(3).lower()
        # Archive-table rows hold bare names such as labels.zip; artifact rows
        # contain a directory component and are the ones this script checks.
        if "/" not in rel and "\\" not in rel:
            continue
        yield rel, size, digest


def check(artifacts: Path, root: Path, quiet: bool = False) -> int:
    text = artifacts.read_text(encoding="utf-8")
    bad = 0
    count = 0
    for rel, size, digest in rows(text):
        count += 1
        p = root / rel
        if not p.exists():
            print(f"MISSING {rel}")
            bad += 1
        elif p.stat().st_size != size:
            print(f"MISMATCH {rel}: size {p.stat().st_size} != {size}")
            bad += 1
        elif sha256(p) != digest:
            print(f"MISMATCH {rel}: sha256 differs")
            bad += 1
        elif not quiet:
            print(f"OK {rel}")
    if count == 0:
        print("MISSING ARTIFACTS.md rows")
        return 1
    print(f"{count} artifacts checked; {bad} problem(s)")
    return 1 if bad else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", default="ARTIFACTS.md")
    parser.add_argument("--root", default=".")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    return check(Path(args.artifacts), Path(args.root), args.quiet)


if __name__ == "__main__":
    sys.exit(main())

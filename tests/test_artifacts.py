import hashlib
import importlib.util
import shutil
import uuid
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "verify_artifacts.py"
spec = importlib.util.spec_from_file_location("verify_artifacts", SCRIPT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def _workspace():
    base = Path(__file__).resolve().parents[1] / "tmp"
    base.mkdir(exist_ok=True)
    root = base / f"g1_artifacts_{uuid.uuid4().hex}"
    root.mkdir()
    return root


def test_artifact_ok_and_mismatch():
    root = _workspace()
    try:
        p = root / "cache" / "thing.bin"
        p.parent.mkdir(parents=True)
        p.write_bytes(b"abc")
        digest = hashlib.sha256(b"abc").hexdigest()
        art = root / "ARTIFACTS.md"
        art.write_text(
            "| artifact | bytes | SHA-256 | rows |\n|---|---:|---|---:|\n"
            f"| `cache/thing.bin` | 3 | `{digest}` | 1 |\n",
            encoding="utf-8",
        )
        assert mod.check(art, root, quiet=True) == 0
        art.write_text(
            "| artifact | bytes | SHA-256 | rows |\n|---|---:|---|---:|\n"
            f"| `cache/thing.bin` | 4 | `{digest}` | 1 |\n",
            encoding="utf-8",
        )
        assert mod.check(art, root, quiet=True) == 1
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_missing_file(capsys):
    root = _workspace()
    try:
        art = root / "ARTIFACTS.md"
        art.write_text(
            "| artifact | bytes | SHA-256 | rows |\n|---|---:|---|---:|\n"
            "| `cache/nope.bin` | 1 | `" + "0" * 64 + "` | 1 |\n",
            encoding="utf-8",
        )
        assert mod.check(art, root, quiet=True) == 1
        assert "MISSING cache/nope.bin" in capsys.readouterr().out
    finally:
        shutil.rmtree(root, ignore_errors=True)

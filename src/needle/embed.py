"""Embed the three pools with the local EmbeddingGemma model.

No Hugging Face hub access: the model is loaded from models/embeddinggemma-300m
with offline mode forced. Activations use bfloat16 (the model card forbids
float16 activations); saved output vectors are float16 and L2-normalized.

Run:
    python -m needle.embed --dataset all
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Force offline before transformers/sentence-transformers are imported.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

from .config import CACHE, DATA_PROCESSED, ROOT, datasets_config  # noqa: E402

MODEL_DIR = ROOT / "models" / "embeddinggemma-300m"
EMB_DIR = CACHE / "embeddings"
PROMPT_NAME = "Classification"
PROMPT_TEXT = "task: classification | query: "
BATCH_CANDIDATES = [64, 128, 256, 512]


def _log(msg: str) -> None:
    print(msg, flush=True)


def _select_batch(model, texts: list[str], device: str) -> tuple[int, dict]:
    """Pick the largest candidate batch that runs on a 256-row sample."""
    import torch

    sample = texts[:256]
    best = BATCH_CANDIDATES[0]
    results = {}
    for batch in BATCH_CANDIDATES:
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            with torch.inference_mode():
                model.encode(
                    sample,
                    prompt_name=PROMPT_NAME,
                    batch_size=batch,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            peak = torch.cuda.max_memory_allocated() / 1024**3
            results[batch] = {"rows_s": len(sample) / dt, "peak_gb": peak}
            best = batch
            _log(f"    batch {batch}: {len(sample)/dt:.1f} rows/s, peak {peak:.2f} GB")
        except torch.OutOfMemoryError:
            results[batch] = {"oom": True}
            _log(f"    batch {batch}: OOM")
            torch.cuda.empty_cache()
    return best, results


def embed_dataset(name: str, batch_size: int | None, device: str, dtype: str) -> dict:
    import torch
    from sentence_transformers import SentenceTransformer

    if not MODEL_DIR.exists():
        raise FileNotFoundError(f"local model folder missing: {MODEL_DIR}")
    torch_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float32
    _log(f"[{name}] loading local model {MODEL_DIR} ({dtype})")
    model = SentenceTransformer(
        str(MODEL_DIR),
        device=device,
        model_kwargs={"dtype": torch_dtype},
        local_files_only=True,
        trust_remote_code=False,
    )
    model.eval()
    _log(f"[{name}] model dtype {next(model.parameters()).dtype}, device {model.device}")

    frame = pd.read_parquet(DATA_PROCESSED / f"{name}.parquet", columns=["row_id", "text"])
    texts = frame["text"].fillna("").astype(str).tolist()
    row_ids = np.asarray(frame["row_id"].astype(str).to_numpy(), dtype=str)

    selected_batch = batch_size
    batch_report = {}
    if selected_batch is None:
        _log(f"[{name}] selecting batch size on 256 rows")
        selected_batch, batch_report = _select_batch(model, texts, device)
    _log(f"[{name}] encoding {len(texts):,} rows with batch_size={selected_batch}")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with torch.inference_mode():
        vectors = model.encode(
            texts,
            prompt_name=PROMPT_NAME,
            batch_size=selected_batch,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    vectors = np.asarray(vectors, dtype=np.float32)
    peak = torch.cuda.max_memory_allocated() / 1024**3
    if vectors.shape != (len(texts), 768):
        raise RuntimeError(f"{name}: unexpected shape {vectors.shape}")
    if not np.isfinite(vectors).all():
        raise RuntimeError(f"{name}: non-finite embedding values")
    norms = np.linalg.norm(vectors, axis=1)
    vectors = vectors / norms[:, None]
    norms = np.linalg.norm(vectors, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-5):
        raise RuntimeError(f"{name}: norms not ~1 (min {norms.min()}, max {norms.max()})")

    EMB_DIR.mkdir(parents=True, exist_ok=True)
    vec_path = EMB_DIR / f"{name}.npy"
    ids_path = EMB_DIR / f"{name}_row_ids.npy"
    np.save(vec_path, vectors.astype(np.float16))
    np.save(ids_path, row_ids)
    meta = {
        "dataset": name,
        "rows": int(len(texts)),
        "dim": int(vectors.shape[1]),
        "elapsed_s": float(elapsed),
        "rows_per_s": float(len(texts) / elapsed),
        "batch_size": int(selected_batch),
        "batch_candidates": batch_report,
        "peak_gpu_gb": float(peak),
        "prompt_name": PROMPT_NAME,
        "prompt_text": PROMPT_TEXT,
        "activation_dtype": dtype,
        "storage_dtype": "float16",
        "normalized": True,
        "norm_min": float(norms.min()),
        "norm_max": float(norms.max()),
        "nan_count": 0,
        "model": "google/embeddinggemma-300m",
        "model_path": str(MODEL_DIR),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
    }
    (EMB_DIR / f"{name}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    _log(
        f"[{name}] wrote {vec_path} {vectors.shape} in {elapsed:.1f}s "
        f"({len(texts)/elapsed:.1f} rows/s), peak {peak:.2f} GB"
    )
    del model
    torch.cuda.empty_cache()
    return meta


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="all", choices=["toxic", "jigsaw", "dbpedia", "all"])
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    args = parser.parse_args(argv)

    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but torch.cuda.is_available() is False; stopping")
    names = ["toxic", "jigsaw", "dbpedia"] if args.dataset == "all" else [args.dataset]
    metas = {}
    for name in names:
        metas[name] = embed_dataset(name, args.batch_size, args.device, args.dtype)
    out = {
        "model": "google/embeddinggemma-300m",
        "model_path": str(MODEL_DIR),
        "prompt_name": PROMPT_NAME,
        "prompt_text": PROMPT_TEXT,
        "activation_dtype": args.dtype,
        "storage_dtype": "float16",
        "gpu": torch.cuda.get_device_name(0),
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "datasets": metas,
    }
    (EMB_DIR / "meta.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

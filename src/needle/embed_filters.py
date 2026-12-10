"""Embed each predicate's seed text once with the row-embedding model.

Same local EmbeddingGemma model, Classification prompt, bfloat16 activations and
float16 storage as the row embeddings.  This is the seed vector for S4 discovery.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import yaml

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from .config import CACHE, CONFIGS, ROOT  # noqa: E402

MODEL_DIR = ROOT / "models" / "embeddinggemma-300m"
OUT = CACHE / "embeddings"


def main() -> int:
    import torch
    from sentence_transformers import SentenceTransformer

    cfg = yaml.safe_load((CONFIGS / "datasets.yaml").read_text())
    ids, texts = [], []
    for ds, ds_cfg in cfg["datasets"].items():
        for pid, pred in ds_cfg["predicates"].items():
            ids.append(pid)
            texts.append(pred["text"])
    model = SentenceTransformer(
        str(MODEL_DIR),
        device="cuda",
        model_kwargs={"dtype": torch.bfloat16},
        local_files_only=True,
        trust_remote_code=False,
    )
    model.eval()
    with torch.inference_mode():
        v = model.encode(
            texts,
            prompt_name="Classification",
            batch_size=8,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
    v = np.asarray(v, dtype=np.float32)
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "filter_texts.npy", v.astype(np.float16))
    np.save(OUT / "filter_texts_ids.npy", np.asarray(ids, dtype=str))
    meta = {
        "model": "google/embeddinggemma-300m",
        "model_path": str(MODEL_DIR),
        "prompt_name": "Classification",
        "prompt_text": "task: classification | query: ",
        "activation_dtype": "bfloat16",
        "storage_dtype": "float16",
        "dim": int(v.shape[1]),
        "rows": len(ids),
        "ids": ids,
        "texts": texts,
        "norm_min": float(np.linalg.norm(v, axis=1).min()),
        "norm_max": float(np.linalg.norm(v, axis=1).max()),
        "gpu": torch.cuda.get_device_name(0),
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
    }
    (OUT / "filter_texts_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

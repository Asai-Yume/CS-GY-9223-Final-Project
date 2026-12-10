"""Download and normalize datasets into parquet.

Output schema (one file per dataset):
    row_id : str
    text   : str, truncated to `truncate_chars`
    gold_<predicate> : int8, one column per predicate in configs/datasets.yaml
    subtype : str, DBpedia ClassLabel name; "" for toxic/jigsaw

Run:
    python -m needle.data --dataset all
    python -m needle.data --dataset dbpedia --force

Downloads go through plain HTTP into `data/raw/` (no Hugging Face hub temp
files or symlinks, which the Windows sandbox cannot create). DBpedia's class
names are read from the dataset's declared `cardData.dataset_info.features`,
never hard-coded.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from .config import DATA_PROCESSED, DATA_RAW, REPORTS, datasets_config
from .env import load_env

log = logging.getLogger("needle.data")

TOXIC_URL = "https://huggingface.co/datasets/mteb/toxic_conversations_50k/resolve/main/train.jsonl"
DBPEDIA_URL = (
    "https://huggingface.co/datasets/fancyzhx/dbpedia_14/resolve/main/"
    "dbpedia_14/train-00000-of-00001.parquet"
)
DBPEDIA_API = "https://huggingface.co/api/datasets/fancyzhx/dbpedia_14"


def truncate_text(text: Any, n: int) -> str:
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    return text[:n]


def _token_lengths(texts: list[str]) -> np.ndarray:
    """Token counts with tiktoken cl100k_base (an estimate for Jev's tokenizer)."""
    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")
    return np.asarray([len(x) for x in enc.encode_batch(texts)], dtype=np.int64)


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        log.info("raw file already present: %s", dest)
        return dest
    log.info("downloading %s", url)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=180) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
    tmp.replace(dest)
    log.info("wrote %s (%d bytes)", dest, dest.stat().st_size)
    return dest


def _dbpedia_class_names() -> list[str]:
    """Read the ClassLabel names from the dataset's declared features."""
    resp = requests.get(DBPEDIA_API, timeout=60)
    resp.raise_for_status()
    info = resp.json()["cardData"]["dataset_info"]
    features = info["features"]
    label_feature = next(f for f in features if f["name"] == "label")
    names = label_feature["dtype"]["class_label"]["names"]
    return [names[str(i)] for i in range(len(names))]


def _expected_positives(predicate: dict[str, Any]) -> int | None:
    return predicate.get("expected_positives")


def _build_toxic(ds_cfg: dict[str, Any], truncate_chars: int) -> tuple[pd.DataFrame, dict]:
    raw_path = _download(TOXIC_URL, DATA_RAW / "toxic" / "train.jsonl")
    raw = pd.read_json(raw_path, lines=True)
    if len(raw) != ds_cfg.get("expected_rows", len(raw)):
        log.warning("toxic row count %d != expected %d", len(raw), ds_cfg.get("expected_rows"))

    if "label_text" in raw.columns and raw["label_text"].astype(str).str.lower().isin(["toxic", "not toxic"]).all():
        labels = (raw["label_text"].astype(str).str.strip().str.lower() == "toxic").astype("int8")
    else:
        labels = pd.to_numeric(raw["label"], errors="coerce").fillna(0).astype("int8")
    if not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError(f"unexpected toxic labels: {np.unique(labels)[:10]}")

    df = pd.DataFrame(
        {
            "row_id": [f"toxic:{i}" for i in range(len(raw))],
            "text": [truncate_text(t, truncate_chars) for t in raw["text"]],
            "gold_toxic": labels.to_numpy(),
            "subtype": "",
        }
    )
    meta = {
        "rows": len(df),
        "expected_rows": ds_cfg.get("expected_rows"),
        "positive_counts": {"toxic.toxic": int(labels.sum())},
        "negative_counts": {"toxic.toxic": int((labels == 0).sum())},
        "imbalance": float((labels == 0).sum() / max(int(labels.sum()), 1)),
        "expected_imbalance": ds_cfg.get("expected_imbalance"),
    }
    return df, meta


def _build_jigsaw(ds_cfg: dict[str, Any], truncate_chars: int) -> tuple[pd.DataFrame, dict]:
    raw_path = Path(ds_cfg["raw_path"])
    if not raw_path.is_absolute():
        raw_path = DATA_RAW.parent.parent / raw_path
    if not raw_path.exists():
        raise FileNotFoundError(
            f"{raw_path} missing. Put the Kaggle train.csv there or accept the competition rules "
            "and download it with the Kaggle CLI."
        )
    raw = pd.read_csv(raw_path, dtype={"id": str}, keep_default_na=False)
    if len(raw) != ds_cfg.get("expected_rows", len(raw)):
        log.warning("jigsaw row count %d != expected %d", len(raw), ds_cfg.get("expected_rows"))

    df = pd.DataFrame(
        {
            "row_id": "jigsaw:" + raw["id"].astype(str),
            "text": [truncate_text(t, truncate_chars) for t in raw[ds_cfg["text_field"]]],
        }
    )
    positives: dict[str, int] = {}
    for pred_id, pred in ds_cfg["predicates"].items():
        gold = (pd.to_numeric(raw[pred["name"]], errors="coerce").fillna(0).astype(int) == 1).astype("int8")
        df[pred["gold_column"]] = gold.to_numpy()
        positives[pred_id] = int(gold.sum())
    df["subtype"] = ""
    meta = {
        "rows": len(df),
        "expected_rows": ds_cfg.get("expected_rows"),
        "positive_counts": positives,
        "expected_positive_counts": {
            pid: _expected_positives(p) for pid, p in ds_cfg["predicates"].items()
        },
    }
    return df, meta


def _build_dbpedia(ds_cfg: dict[str, Any], truncate_chars: int) -> tuple[pd.DataFrame, dict]:
    raw_path = _download(DBPEDIA_URL, DATA_RAW / "dbpedia" / "train.parquet")
    raw = pd.read_parquet(raw_path)
    names = _dbpedia_class_names()
    class_ids = {name: i for i, name in enumerate(names)}
    labels = pd.to_numeric(raw["label"], errors="coerce").fillna(-1).astype(np.int64).to_numpy()
    full_counts = Counter(labels.tolist())

    pool = ds_cfg["pool"]
    pool_size = int(pool["size"])
    n_classes = len(names)
    base, rem = divmod(pool_size, n_classes)
    per_class_target = [base + (1 if i < rem else 0) for i in range(n_classes)]

    rng = np.random.default_rng(int(pool["seed"]))
    selected_parts = []
    for cid, target in enumerate(per_class_target):
        idx = np.flatnonzero(labels == cid)
        if len(idx) < target:
            raise ValueError(f"DBpedia class {names[cid]} has only {len(idx)} rows, need {target}")
        selected_parts.append(rng.choice(idx, size=target, replace=False))
    selected = np.sort(np.concatenate(selected_parts))

    sub = raw.iloc[selected].reset_index(drop=True)
    titles = sub["title"].fillna("").astype(str)
    contents = sub["content"].fillna("").astype(str)
    texts = [truncate_text(f"{t}. {c}", truncate_chars) for t, c in zip(titles, contents)]
    sub_labels = labels[selected]
    df = pd.DataFrame(
        {
            "row_id": [f"dbpedia:{int(i)}" for i in selected],
            "text": texts,
            "subtype": [names[int(x)] for x in sub_labels],
        }
    )
    positives: dict[str, int] = {}
    for pred_id, pred in ds_cfg["predicates"].items():
        want = [class_ids[c] for c in pred["gold_classes"]]
        gold = np.isin(sub_labels, want).astype("int8")
        df[pred["gold_column"]] = gold
        positives[pred_id] = int(gold.sum())

    meta = {
        "rows": len(df),
        "expected_train_rows": ds_cfg.get("expected_train_rows"),
        "train_rows": len(raw),
        "full_train_class_counts": {names[c]: int(full_counts.get(c, 0)) for c in range(n_classes)},
        "expected_train_rows_per_class": ds_cfg.get("expected_train_rows_per_class"),
        "class_ids": class_ids,
        "pool_per_class_target": {names[c]: int(per_class_target[c]) for c in range(n_classes)},
        "pool_class_counts": {names[c]: int((sub_labels == c).sum()) for c in range(n_classes)},
        "positive_counts": positives,
        "subtype_counts_by_predicate": {
            pred_id: dict(Counter(df.loc[df[pred["gold_column"]] == 1, "subtype"]))
            for pred_id, pred in ds_cfg["predicates"].items()
        },
    }
    return df, meta


BUILDERS = {
    "toxic": _build_toxic,
    "jigsaw": _build_jigsaw,
    "dbpedia": _build_dbpedia,
}


def _stats_for(name: str, df: pd.DataFrame, ds_cfg: dict[str, Any], truncate_chars: int) -> dict:
    token_lengths = _token_lengths(df["text"].tolist())
    stats: dict[str, Any] = {
        "dataset": name,
        "rows": int(len(df)),
        "truncate_chars": truncate_chars,
        "tokens_mean_tiktoken_estimate": float(token_lengths.mean()),
        "tokens_p95_tiktoken_estimate": float(np.percentile(token_lengths, 95)),
        "tokens_max_tiktoken_estimate": int(token_lengths.max()),
        "predicates": {},
    }
    for pred_id, pred in ds_cfg["predicates"].items():
        col = pred["gold_column"]
        n_pos = int(df[col].sum())
        entry = {
            "predicate_id": pred_id,
            "predicate_text": pred["text"],
            "positives": n_pos,
            "prevalence": n_pos / len(df) if len(df) else 0.0,
            "gold_column": col,
            "subtype_counts": dict(Counter(df.loc[df[col] == 1, "subtype"])),
        }
        expected = _expected_positives(pred)
        if expected is not None:
            entry["expected_positives"] = expected
            entry["positive_difference"] = n_pos - expected
        stats["predicates"][pred_id] = entry
    return stats


def build_one(name: str, *, force: bool = False) -> dict:
    cfg = datasets_config()
    truncate_chars = int(cfg["truncate_chars"])
    ds_cfg = cfg["datasets"][name]
    out = DATA_PROCESSED / f"{name}.parquet"
    stats_path = REPORTS / "data_stats_j1.json"
    if out.exists() and not force:
        log.info("%s already exists (use --force to rebuild)", out)
        if stats_path.exists():
            return json.loads(stats_path.read_text())["datasets"].get(name, {})
        return {}

    log.info("building %s", name)
    df, meta = BUILDERS[name](ds_cfg, truncate_chars)
    gold_cols = [p["gold_column"] for p in ds_cfg["predicates"].values()]
    missing = [c for c in gold_cols if c not in df.columns]
    if missing:
        raise RuntimeError(f"{name}: missing gold columns {missing}")
    df = df[["row_id", "text", *gold_cols, "subtype"]]
    if df["row_id"].duplicated().any():
        raise RuntimeError(f"{name}: duplicate row_id")
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False, compression="zstd")
    log.info("wrote %s (%d rows)", out, len(df))

    stats = _stats_for(name, df, ds_cfg, truncate_chars)
    stats["source"] = ds_cfg["source"]
    stats["meta"] = meta
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="all", choices=[*BUILDERS, "all"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    load_env()

    names = list(BUILDERS) if args.dataset == "all" else [args.dataset]
    stats_path = REPORTS / "data_stats_j1.json"
    all_stats = json.loads(stats_path.read_text()) if stats_path.exists() else {"datasets": {}}
    for name in names:
        all_stats["datasets"][name] = build_one(name, force=args.force)
    REPORTS.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(all_stats, indent=2))
    print(json.dumps(all_stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

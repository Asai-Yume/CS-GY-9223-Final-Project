"""Build evaluation tables with an exact number of positives.

`p` is a fraction in (0, 1], not a percentage: p=0.001 means 0.1%.
The table size is N and the number of positives is exactly round(p*N).
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import DATA_PROCESSED, datasets_config

log = logging.getLogger("needle.tables")


class InfeasibleCellError(ValueError):
    """Raised when a (dataset, predicate, p, N) cell cannot be built."""


@dataclass(frozen=True)
class Table:
    dataset: str
    predicate_id: str
    p: float
    N: int
    table_seed: int
    frame: pd.DataFrame
    n_pos: int
    n_neg: int
    subtype_counts: dict[str, int] = field(default_factory=dict)
    requested_pos: int = 0

    def __len__(self) -> int:
        return len(self.frame)

    @property
    def prevalence(self) -> float:
        return self.n_pos / len(self.frame) if len(self.frame) else float("nan")


def _predicate_config(dataset: str, predicate_id: str) -> dict:
    cfg = datasets_config()
    if dataset not in cfg["datasets"]:
        raise KeyError(f"unknown dataset {dataset!r}")
    preds = cfg["datasets"][dataset]["predicates"]
    if predicate_id not in preds:
        raise KeyError(f"unknown predicate {predicate_id!r} for dataset {dataset!r}")
    return preds[predicate_id]


def load_pool(dataset: str) -> pd.DataFrame:
    path = DATA_PROCESSED / f"{dataset}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run `python -m needle.data --dataset {dataset}` first")
    return pd.read_parquet(path)


def make_table(
    dataset: str,
    predicate: str,
    p: float,
    N: int,
    table_seed: int,
    *,
    pool: pd.DataFrame | None = None,
    on_infeasible: str = "skip",
) -> Table | None:
    """Draw a table with exactly round(p*N) positives and N - that negatives.

    Positives and negatives are drawn uniformly without replacement from the
    pool, then the selected rows are shuffled with the same seeded RNG. For
    union predicates (k > 1) the positive draw preserves the natural subtype
    mix; `subtype_counts` records what was drawn.

    If the cell is infeasible, return None and log why (default), or raise
    InfeasibleCellError when on_infeasible="raise".
    """
    if on_infeasible not in {"skip", "raise"}:
        raise ValueError("on_infeasible must be 'skip' or 'raise'")
    if not (0.0 < p <= 1.0):
        raise ValueError(f"p must be a fraction in (0, 1], got {p!r}")
    if N <= 0:
        raise ValueError(f"N must be positive, got {N!r}")

    pred_cfg = _predicate_config(dataset, predicate)
    gold_col = pred_cfg["gold_column"]
    if pool is None:
        pool = load_pool(dataset)
    if gold_col not in pool.columns:
        raise KeyError(f"pool has no {gold_col!r} column")

    labels = pool[gold_col].to_numpy()
    if not np.isin(labels, [0, 1]).all():
        raise ValueError(f"{gold_col} must be binary 0/1")
    pos_idx = np.flatnonzero(labels == 1)
    neg_idx = np.flatnonzero(labels == 0)

    requested_pos = int(round(p * N))
    reason: str | None = None
    if requested_pos < 1:
        reason = f"round(p*N)={requested_pos} < 1 positive; increase p or N"
    elif len(pos_idx) < requested_pos:
        reason = f"pool has {len(pos_idx)} positives, need {requested_pos}"
    elif len(pool) < N:
        reason = f"pool has {len(pool)} rows, need N={N}"
    elif len(neg_idx) < N - requested_pos:
        reason = f"pool has {len(neg_idx)} negatives, need {N - requested_pos}"

    if reason is not None:
        msg = f"infeasible cell {dataset}/{predicate} p={p} N={N}: {reason}"
        if on_infeasible == "raise":
            raise InfeasibleCellError(msg)
        log.warning("skipping %s", msg)
        return None

    rng = np.random.default_rng(int(table_seed))
    chosen_pos = rng.choice(pos_idx, size=requested_pos, replace=False)
    chosen_neg = rng.choice(neg_idx, size=N - requested_pos, replace=False)
    selected = np.concatenate([chosen_pos, chosen_neg])
    selected = selected[rng.permutation(len(selected))]

    frame = pool.iloc[selected].reset_index(drop=True)
    n_pos = int(frame[gold_col].sum())
    subtype_counts = dict(Counter(frame.loc[frame[gold_col] == 1, "subtype"]))
    return Table(
        dataset=dataset,
        predicate_id=predicate,
        p=float(p),
        N=int(N),
        table_seed=int(table_seed),
        frame=frame,
        n_pos=n_pos,
        n_neg=int(len(frame) - n_pos),
        subtype_counts=subtype_counts,
        requested_pos=requested_pos,
    )

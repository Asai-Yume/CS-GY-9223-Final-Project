"""Harness: Oracle, Meter, Evaluator, and the gold-free strategy input.

Strategies receive only row ids, embeddings and an Oracle. The Evaluator is the
only place that reads the gold map directly (besides the gold Oracle itself,
which is the explicit `oracle=gold` exception in the brief).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Mapping, Protocol, Sequence

import numpy as np


class Oracle(Protocol):
    tag: str

    def label(self, row_ids: Sequence[str]) -> np.ndarray: ...


class GoldOracle:
    """The `oracle=gold` exception: serves gold labels for requested ids."""

    tag = "gold"

    def __init__(self, gold: Mapping[str, int]):
        self._gold = dict(gold)

    def label(self, row_ids: Sequence[str]) -> np.ndarray:
        return np.asarray([self._gold[str(r)] for r in row_ids], dtype=np.int8)


class Meter:
    """Caches labels and charges each (row, phase) once.

    One label unit costs 1.0; this is a label meter, not a dollar meter.
    """

    def __init__(self, oracle: Oracle, unit_cost: float = 1.0):
        self.oracle = oracle
        self.unit_cost = float(unit_cost)
        self._labels: dict[str, int] = {}
        self.charges: Counter = Counter()
        self.cost: Counter = Counter()

    def buy(self, row_ids: Sequence[str], phase: str) -> np.ndarray:
        ids = [str(r) for r in row_ids]
        new = [r for r in dict.fromkeys(ids) if r not in self._labels]
        if new:
            vals = self.oracle.label(new)
            for row_id, value in zip(new, vals):
                self._labels[row_id] = int(value)
            self.charges[phase] += len(new)
            self.cost[phase] += len(new) * self.unit_cost
        return np.asarray([self._labels[r] for r in ids], dtype=np.int8)

    def labels_for(self, row_ids: Sequence[str]) -> np.ndarray:
        return np.asarray([self._labels[str(r)] for r in row_ids], dtype=np.int8)

    def has(self, row_id: str) -> bool:
        return str(row_id) in self._labels

    @property
    def total_charged(self) -> int:
        return int(sum(self.charges.values()))

    @property
    def total_cost(self) -> float:
        return float(sum(self.cost.values()))

    def by_phase(self) -> dict[str, dict[str, float]]:
        return {
            phase: {"labels": int(self.charges[phase]), "cost": float(self.cost[phase])}
            for phase in sorted(self.charges)
        }


class Evaluator:
    """The only class that reads the gold map for metric computation."""

    def __init__(self, gold: Mapping[str, int]):
        self._gold = dict(gold)

    def labels(self, row_ids: Sequence[str]) -> np.ndarray:
        return np.asarray([self._gold[str(r)] for r in row_ids], dtype=np.int8)

    def metrics(self, output_ids: Sequence[str], universe_ids: Sequence[str]) -> dict[str, float]:
        universe = [str(r) for r in universe_ids]
        chosen = set(str(r) for r in output_ids)
        y_true = self.labels(universe)
        y_pred = np.asarray([r in chosen for r in universe], dtype=np.int8)
        tp = int(np.sum((y_true == 1) & (y_pred == 1)))
        fp = int(np.sum((y_true == 0) & (y_pred == 1)))
        fn = int(np.sum((y_true == 1) & (y_pred == 0)))
        precision = tp / (tp + fp) if (tp + fp) else float("nan")
        recall = tp / (tp + fn) if (tp + fn) else float("nan")
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        return {
            "n": len(universe),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        }


@dataclass
class StrategyInput:
    row_ids: np.ndarray
    X: np.ndarray
    oracle: Oracle
    meter: Meter
    dataset: str = ""
    filter_id: str = ""


@dataclass
class StrategyResult:
    strategy: str
    output_ids: np.ndarray
    labels_used: int
    decision: str
    n_pos_sample: int = 0
    n_sample: int = 0
    accepted: bool = False
    sample_accuracy: float = float("nan")
    proxy_remaining_ids: np.ndarray | None = None
    proxy_remaining_pred: np.ndarray | None = None
    extra: dict | None = None


def make_strategy_input(frame, X, oracle: Oracle, dataset: str, filter_id: str) -> StrategyInput:
    """Build a strategy input that contains no gold column."""
    if "gold" in frame.columns:
        raise ValueError("strategy frame must not expose a gold column")
    row_ids = frame["row_id"].astype(str).to_numpy()
    if len(row_ids) != len(X):
        raise ValueError("row_ids and embeddings length mismatch")
    return StrategyInput(
        row_ids=row_ids,
        X=np.asarray(X, dtype=np.float32),
        oracle=oracle,
        meter=Meter(oracle),
        dataset=dataset,
        filter_id=filter_id,
    )

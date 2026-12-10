import numpy as np
import pandas as pd
import pytest

from needle.harness import Evaluator, GoldOracle, Meter, make_strategy_input
from needle.strategies import s1, s2_chung


def _toy_input(n=10, seed=0):
    rng = np.random.default_rng(seed)
    row_ids = np.array([f"r{i}" for i in range(n)])
    gold = {r: int(i % 2) for i, r in enumerate(row_ids)}
    frame = pd.DataFrame({"row_id": row_ids})
    X = rng.normal(size=(n, 4)).astype(np.float32)
    oracle = GoldOracle(gold)
    return frame, X, gold, oracle


def test_strategy_input_has_no_gold():
    frame, X, gold, oracle = _toy_input()
    inputs = make_strategy_input(frame, X, oracle, "toy", "toy.filter")
    assert not hasattr(inputs, "gold")
    assert "gold" not in frame.columns
    with pytest.raises(ValueError):
        make_strategy_input(pd.DataFrame({"row_id": ["a"], "gold": [1]}), np.zeros((1, 4)), oracle, "toy", "x")


def test_meter_buying_same_row_twice_is_charged_once():
    oracle = GoldOracle({"a": 1, "b": 0, "c": 1})
    meter = Meter(oracle)
    meter.buy(["a", "b", "a"], "training")
    meter.buy(["a", "c"], "fallback")
    assert meter.total_charged == 3
    assert meter.by_phase()["training"]["labels"] == 2
    assert meter.by_phase()["fallback"]["labels"] == 1


def test_meter_phase_cost_sums_to_total():
    oracle = GoldOracle({"a": 1, "b": 0, "c": 1, "d": 0})
    meter = Meter(oracle)
    meter.buy(["a", "b"], "training")
    meter.buy(["c", "d"], "fallback")
    assert sum(v["cost"] for v in meter.by_phase().values()) == meter.total_cost == 4


def test_evaluator_metrics_known():
    ev = Evaluator({"a": 1, "b": 0, "c": 1, "d": 0})
    m = ev.metrics(["a", "b"], ["a", "b", "c", "d"])
    assert m["tp"] == 1
    assert m["fp"] == 1
    assert m["fn"] == 1
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)
    assert m["f1"] == pytest.approx(0.5)


def test_s2_one_class_sample_falls_back():
    n = 20
    row_ids = np.array([f"r{i}" for i in range(n)])
    gold = {r: 0 for r in row_ids}  # all negatives -> any sample is one-class
    frame = pd.DataFrame({"row_id": row_ids})
    X = np.random.default_rng(0).normal(size=(n, 4)).astype(np.float32)
    oracle = GoldOracle(gold)
    inputs = make_strategy_input(frame, X, oracle, "toy", "toy.filter")
    result = s2_chung(inputs, n=5, run_seed=0)
    assert result.decision == "one_class"
    assert result.accepted is False
    assert result.labels_used == n
    assert len(result.output_ids) == 0


def test_s1_buys_every_label_once():
    frame, X, gold, oracle = _toy_input()
    inputs = make_strategy_input(frame, X, oracle, "toy", "toy.filter")
    result = s1(inputs)
    assert result.labels_used == len(gold)
    assert len(result.output_ids) == sum(gold.values())

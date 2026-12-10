import numpy as np
import pytest

from needle.certify import (
    BUDGETS,
    IndexGoldOracle,
    IndexMeter,
)
from needle.certify import allocation, certify_population, coverage_test
from needle.j4 import DiscoveryState, checkpoint_rows


def test_allocation_sums_to_budget_and_respects_caps():
    N_h = np.array([60000, 25000, 10000, 4000, 1000])
    m_h = np.array([0.9, 0.3, 0.1, 0.05, 0.01])
    for budget in [500, 1000, 5000, 20000, 50000]:
        n = allocation(N_h, m_h, budget)
        assert int(n.sum()) == budget
        assert np.all(n <= N_h)
        assert np.all(n >= 0)


def test_allocation_census_when_budget_exceeds_u():
    N_h = np.array([10, 20, 30, 40, 50])
    n = allocation(N_h, np.array([0.5] * 5), 200)
    assert np.array_equal(n, N_h)
    assert int(n.sum()) == int(N_h.sum())


def test_certify_population_census():
    N_h = np.array([40, 30, 20, 10, 5])
    P_h = np.array([10, 5, 2, 1, 0])
    U = int(N_h.sum())
    cr = certify_population(N_h, P_h, np.array([0.5] * 5), K=0, U=U, budget=U + 100, rng=np.random.default_rng(0))
    assert np.array_equal(cr.n_h, N_h)
    assert cr.n_audit == U
    assert cr.census is True
    assert cr.labels_audit == U
    assert cr.labels_fallback == 0
    assert cr.accepted is True
    assert cr.recall_lb == pytest.approx(1.0)


def test_coverage_smoke():
    df = coverage_test(trials=50, N=20000, p_values=(0.001, 0.01, 0.10), budgets=[500, 2000, 5000], seed=7)
    assert (df["coverage_rate"] >= 0.95).all()


def test_s4_never_rebuys_labels():
    y = np.array([1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0], dtype=np.int8)
    oracle = IndexGoldOracle(y)
    meter = IndexMeter(oracle, len(y))
    meter.buy_indices(np.array([0, 1, 2, 3, 4]), "discovery")
    meter.buy_indices(np.array([3, 4, 5, 6]), "discovery")
    assert meter.total_charged == 7
    assert meter.charges["discovery"] == 7
    assert meter.labels[3] == y[3] and meter.labels[4] == y[4]


def test_certification_at_checkpoint_does_not_change_discovery_state():
    rng = np.random.default_rng(0)
    N = 1000
    y = np.r_[np.ones(20, dtype=np.int8), np.zeros(N - 20, dtype=np.int8)]
    X = rng.normal(size=(N, 8)).astype(np.float32)
    state = DiscoveryState(X, y, IndexGoldOracle(y))
    state.buy(np.arange(100))
    before_known = state.known.copy()
    before_labels = state.labels.copy()
    before_charges = state.meter.total_charged
    cell = type("C", (), {"dataset": "toxic", "filter_id": "toxic.toxic", "p": 0.02, "N": N})()
    summary, rows = checkpoint_rows(
        state, X[:, 0], cell, 0, 0, 100, np.array([""] * N, dtype=object),
        compute_s=0.1,
    )
    assert len(rows) == len(BUDGETS)
    assert np.array_equal(state.known, before_known)
    assert np.array_equal(state.labels, before_labels)
    assert state.meter.total_charged == before_charges
    assert "positives_found" in summary

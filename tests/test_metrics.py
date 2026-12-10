import numpy as np
import pytest

from needle.metrics import brier_score, ece, pr_auc, reliability_curve


def test_pr_auc_toy():
    # Ranked: pos at 1 (P=1), neg at 2, pos at 3 (P=2/3), neg at 4.
    assert pr_auc([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.6]) == pytest.approx((1 + 2 / 3) / 2)


def test_brier_toy():
    assert brier_score([1, 0], [0.9, 0.2]) == pytest.approx((0.1**2 + 0.2**2) / 2)


def test_ece_toy():
    # Four points, one per bin: |0.05-0|, |0.15-0|, |0.85-1|, |0.95-1|, averaged.
    assert ece([0, 0, 1, 1], [0.05, 0.15, 0.85, 0.95]) == pytest.approx(0.10)


def test_reliability_curve_bins():
    curve = reliability_curve([0, 1], [0.05, 0.95])
    assert len(curve) == 10
    assert curve[0]["n"] == 1
    assert curve[0]["observed"] == 0
    assert curve[9]["n"] == 1
    assert curve[9]["observed"] == 1

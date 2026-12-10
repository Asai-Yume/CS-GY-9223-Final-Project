import numpy as np
import pytest

from needle.s5 import s5_metrics, wilson


def test_s5_metrics_toy_table():
    m = s5_metrics(
        gold=[1, 1, 0, 0],
        noul=[0.9, 0.2, 0.8, 0.1],
        threshold=0.5,
    )
    assert m["N"] == 4
    assert m["positives"] == 2
    assert m["negatives"] == 2
    assert m["jev_yeses"] == 2
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (1, 1, 1, 1)
    assert m["tpr"] == pytest.approx(0.5)
    assert m["fpr"] == pytest.approx(0.5)
    assert m["precision"] == pytest.approx(0.5)
    assert m["f1"] == pytest.approx(0.5)
    assert m["roc_auc"] == pytest.approx(0.75)
    assert m["tpr_ci_lo"] < 0.5 < m["tpr_ci_hi"]
    assert m["fpr_ci_lo"] < 0.5 < m["fpr_ci_hi"]


def test_s5_metrics_no_yeses_and_no_precision():
    m = s5_metrics(gold=[1, 0], noul=[0.2, 0.1], threshold=0.5)
    assert m["jev_yeses"] == 0
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (0, 0, 1, 1)
    assert m["tpr"] == 0
    assert m["fpr"] == 0
    assert np.isnan(m["precision"])
    assert m["f1"] == 0


def test_wilson_bounds():
    lo, hi = wilson(0, 10)
    assert lo == 0
    assert 0.2 < hi < 0.3
    lo, hi = wilson(10, 10)
    assert 0.7 < lo < 0.8
    assert hi == pytest.approx(1.0)

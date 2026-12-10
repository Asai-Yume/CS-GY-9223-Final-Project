import numpy as np
import pandas as pd

from needle.j4_metrics import decision_counts


def _row(**kw):
    base = {
        "accepted": False,
        "fallback": True,
        "has_proxy": True,
        "one_class": False,
        "would_be_recall": 0.95,
    }
    base.update(kw)
    return base


def test_rejected_good_run_is_false_reject_even_with_perfect_delivery():
    # The delivered output is perfect because the run fell back; the method
    # nevertheless rejected a run whose would-be output was good.
    d = pd.DataFrame([_row(accepted=False, fallback=True, would_be_recall=0.95)])
    c = decision_counts(d)
    assert c["good_runs"] == 1
    assert c["false_reject_count"] == 1
    assert c["false_reject_rate"] == 1.0
    assert c["false_accept_count"] == 0


def test_rejected_bad_run_is_a_correct_reject():
    d = pd.DataFrame([
        _row(accepted=False, fallback=True, would_be_recall=0.85),  # correct reject
        _row(accepted=True, fallback=False, would_be_recall=0.95),  # accepted good
    ])
    c = decision_counts(d)
    assert c["bad_runs"] == 1
    assert c["good_runs"] == 1
    assert c["false_reject_count"] == 0
    assert c["false_reject_rate"] == 0.0
    assert c["false_accept_count"] == 0


def test_one_class_run_is_in_neither_rate():
    d = pd.DataFrame([
        _row(has_proxy=False, one_class=True, fallback=True, would_be_recall=np.nan),
        _row(accepted=True, fallback=False, would_be_recall=0.50),   # false accept
        _row(accepted=False, fallback=True, would_be_recall=0.95),  # false reject
    ])
    c = decision_counts(d)
    assert c["one_class_runs"] == 1
    assert c["proxy_runs"] == 2
    assert c["bad_runs"] == 1
    assert c["good_runs"] == 1
    assert c["false_accept_count"] == 1
    assert c["false_accept_rate"] == 1.0
    assert c["false_reject_count"] == 1
    assert c["false_reject_rate"] == 1.0
    assert c["accept_precision"] == 0.0

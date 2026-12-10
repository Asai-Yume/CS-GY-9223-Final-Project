import numpy as np

from needle.j6 import score_mask


def test_evaluator_always_reads_gold():
    # The strategy's output was chosen from DeepSeek labels; gold disagrees.
    mask = np.array([True, True, False, True, False])
    ds = np.array([1, 1, 0, 0, 0], dtype=np.int8)
    gold = np.array([0, 1, 1, 0, 0], dtype=np.int8)
    d = score_mask(mask, ds)
    g = score_mask(mask, gold)
    assert d["recall"] == 1.0
    assert d["precision"] == 2 / 3
    assert g["recall"] == 0.5
    assert g["precision"] == 1 / 3
    assert d["tp"] == 2 and g["tp"] == 1

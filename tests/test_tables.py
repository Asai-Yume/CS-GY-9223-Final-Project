import numpy as np
import pandas as pd
import pytest

from needle.tables import InfeasibleCellError, make_table


def synthetic_pool(n_pos=40, n_neg=160, subtype_pos=("Animal", "Plant"), seed=0):
    rng = np.random.default_rng(seed)
    n = n_pos + n_neg
    labels = np.array([1] * n_pos + [0] * n_neg, dtype="int8")
    # Shuffle labels so positives are not the first rows.
    order = rng.permutation(n)
    labels = labels[order]
    subtypes = np.where(labels == 1, rng.choice(subtype_pos, size=n), "Other")
    return pd.DataFrame(
        {
            "row_id": [f"dbpedia:{i}" for i in range(n)],
            "text": [f"text {i}" for i in range(n)],
            "gold_organism": labels,
            "subtype": subtypes,
        }
    )


def test_exact_prevalence():
    pool = synthetic_pool()
    table = make_table("dbpedia", "dbpedia.organism", p=0.10, N=100, table_seed=0, pool=pool)
    assert table is not None
    assert table.n_pos == 10
    assert table.n_neg == 90
    assert table.prevalence == pytest.approx(0.10)
    assert int(table.frame["gold_organism"].sum()) == 10


def test_reproducible_with_fixed_seed():
    pool = synthetic_pool()
    a = make_table("dbpedia", "dbpedia.organism", p=0.25, N=80, table_seed=7, pool=pool)
    b = make_table("dbpedia", "dbpedia.organism", p=0.25, N=80, table_seed=7, pool=pool)
    c = make_table("dbpedia", "dbpedia.organism", p=0.25, N=80, table_seed=8, pool=pool)
    assert a is not None and b is not None and c is not None
    assert a.frame["row_id"].tolist() == b.frame["row_id"].tolist()
    assert a.frame["row_id"].tolist() != c.frame["row_id"].tolist()


def test_infeasible_cell_is_skipped_and_logged(caplog):
    pool = synthetic_pool(n_pos=5, n_neg=95)
    assert make_table("dbpedia", "dbpedia.organism", p=0.5, N=100, table_seed=0, pool=pool) is None
    assert any("infeasible" in rec.message.lower() for rec in caplog.records)


def test_infeasible_cell_can_raise():
    pool = synthetic_pool(n_pos=5, n_neg=95)
    with pytest.raises(InfeasibleCellError, match="need 90"):
        make_table(
            "dbpedia",
            "dbpedia.organism",
            p=0.9,
            N=100,
            table_seed=0,
            pool=pool,
            on_infeasible="raise",
        )


def test_per_subtype_counts():
    pool = synthetic_pool(n_pos=100, n_neg=100)
    table = make_table("dbpedia", "dbpedia.organism", p=0.5, N=100, table_seed=0, pool=pool)
    assert table is not None
    assert sum(table.subtype_counts.values()) == table.n_pos
    assert set(table.subtype_counts) <= {"Animal", "Plant"}


def test_negatives_exclude_all_k_classes():
    pool = synthetic_pool(n_pos=100, n_neg=100)
    table = make_table("dbpedia", "dbpedia.organism", p=0.5, N=100, table_seed=0, pool=pool)
    assert table is not None
    negatives = table.frame.loc[table.frame["gold_organism"] == 0, "subtype"]
    assert set(negatives) == {"Other"}


def test_table_larger_than_pool_is_infeasible():
    pool = synthetic_pool(n_pos=10, n_neg=10)
    assert make_table("dbpedia", "dbpedia.organism", p=0.5, N=100, table_seed=0, pool=pool) is None

import pandas as pd
import pytest

from needle.ledger import add_totals, grand_total


def _detail():
    return pd.DataFrame(
        [
            {
                "stage": "J1", "dataset": "toxic", "filter": "toxic.toxic", "purpose": "pilot",
                "calls": 2, "input_tokens": 100, "output_tokens": 10,
                "dollars_0042": 100 * 0.042 / 1e6, "dollars_0040": 100 * 0.040 / 1e6,
            },
            {
                "stage": "J2", "dataset": "toxic", "filter": "toxic.toxic", "purpose": "full-pass",
                "calls": 3, "input_tokens": 250, "output_tokens": 20,
                "dollars_0042": 250 * 0.042 / 1e6, "dollars_0040": 250 * 0.040 / 1e6,
            },
            {
                "stage": "J2", "dataset": "jigsaw", "filter": "jigsaw.threat", "purpose": "full-pass",
                "calls": 4, "input_tokens": 400, "output_tokens": 40,
                "dollars_0042": 400 * 0.042 / 1e6, "dollars_0040": 400 * 0.040 / 1e6,
            },
        ]
    )


def test_ledger_totals_equal_sum_of_detail_rows():
    detail = _detail()
    ledger = add_totals(detail)
    gt = grand_total(ledger)
    assert gt["calls"] == detail["calls"].sum() == 9
    assert gt["input_tokens"] == detail["input_tokens"].sum() == 750
    assert gt["output_tokens"] == detail["output_tokens"].sum() == 70
    assert gt["dollars_0042"] == pytest.approx(750 * 0.042 / 1e6)
    assert gt["dollars_0040"] == pytest.approx(750 * 0.040 / 1e6)


def test_ledger_has_dataset_and_stage_totals():
    ledger = add_totals(_detail())
    dataset_totals = ledger[ledger["purpose"] == "dataset_total"]
    assert set(dataset_totals["dataset"]) == {"toxic", "jigsaw"}
    assert dataset_totals["calls"].sum() == 9
    stage_totals = ledger[ledger["purpose"].str.endswith("_total") & (ledger["dataset"] == "ALL")]
    assert set(stage_totals["purpose"]) >= {"J1_total", "J2_total", "grand_total"}


def test_committed_ledger_is_detail_only_with_who():
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "reports" / "cost_ledger.csv"
    ledger = pd.read_csv(path)
    assert "who" in ledger.columns
    assert set(ledger["who"]) <= {"kai", "boqing"}
    assert not ledger["stage"].eq("TOTAL").any()
    assert not ledger["purpose"].astype(str).str.endswith("_total").any()

"""External schema compatibility: FOCUS adapter + validator on a hand-made FOCUS-like file and,
when downloaded (scripts/download_external.py), on the real FOCUS 1.0 sample."""

import json
from pathlib import Path

import pandas as pd
import pytest

from ccip.ingestion.focus import adapt_focus
from ccip.ingestion.focus_validate import validate
from ccip.pipeline import pandas_pipeline

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "external" / "focus_sample_100000.csv.gz"


def _focus_like():
    return pd.DataFrame({
        "Id": ["1", "2", "3", "4"],
        "ChargePeriodStart": ["2024-09-01T00:00:00Z", "2024-09-01T01:00:00Z", "2024-09-02T00:00:00Z", "2024-09-02T00:00:00Z"],
        "ChargeCategory": ["Usage", "Usage", "usage", "Credit"],
        "ServiceName": ["Virtual Machines"] * 4,
        "ServiceProviderName": ["Microsoft"] * 4,
        "ResourceId": ["vm-1", "vm-1", "vm-1", None],
        "BilledCost": [1.0, 2.0, 4.0, -0.5],
        "BillingCurrency": ["USD"] * 4,
        "Tags": [json.dumps({"team": "Data"})] * 3 + [None],
        "x_VendorColumn": ["a", "b", "c", "d"],
    })  # fmt: skip


def test_adapter_passes_rows_and_columns_through():
    billing, resources, report = adapt_focus(_focus_like())
    assert len(billing) == 4  # no aggregation
    assert "x_VendorColumn" in billing.columns  # vendor columns kept for de-duplication
    assert set(billing["ChargeCategory"]) == {"Usage", "usage", "Credit"}  # credits kept
    assert billing["ProviderName"].iloc[0] == "Microsoft"
    assert resources.loc[0, "department"] == "Data"
    assert report["exact_duplicate_rows_in_input"] == 0


def test_adapter_output_through_silver(tmp_path):
    billing, resources, _ = adapt_focus(
        pd.concat([_focus_like(), _focus_like().iloc[[0]]])
    )  # one re-ingested row
    billing.to_csv(tmp_path / "billing.csv", index=False)
    resources.to_csv(tmp_path / "resources.csv", index=False)
    silver, dq = pandas_pipeline.build_silver(pandas_pipeline.build_bronze(tmp_path))
    gold = pandas_pipeline.build_gold(silver)
    assert dq["duplicate_rows_removed"] == 1
    assert dq["base_currency"] == "USD"
    t = gold["gold_daily_total"].set_index("charge_date")
    assert t.loc["2024-09-01", "cost"] == pytest.approx(3.0)  # hourly rows rolled up per day
    assert t.loc["2024-09-02", "cost"] == pytest.approx(4.0)  # 'usage' normalised to Usage
    assert t.loc["2024-09-02", "net_cost"] == pytest.approx(3.5)


def test_adapter_rejects_non_focus():
    with pytest.raises(ValueError):
        adapt_focus(pd.DataFrame({"foo": [1]}))


def test_validator_flags_known_problems():
    res = validate(_focus_like().rename(columns={"ServiceProviderName": "ProviderName"}))
    failed = res["checks_failed"]
    assert "BillingPeriodEnd" in failed["missing_mandatory_columns"]
    assert failed["invalid_ChargeCategory_values"] == ["usage"]
    assert res["passes_checked_subset"] is False


@pytest.mark.skipif(not SAMPLE.exists(), reason="run scripts/download_external.py")
def test_real_focus_sample_reconciles(tmp_path):
    raw = pd.read_csv(SAMPLE, nrows=20000, low_memory=False, dtype=str)
    billing, resources, _ = adapt_focus(raw)
    billing.to_csv(tmp_path / "billing.csv", index=False)
    resources.to_csv(tmp_path / "resources.csv", index=False)
    silver, dq = pandas_pipeline.build_silver(pandas_pipeline.build_bronze(tmp_path))
    rec = dq["reconciliation"]
    assert rec["rows_balanced"] and rec["cost_balanced"]
    assert rec["bronze_cost_by_currency"]["USD"] == pytest.approx(
        pd.to_numeric(raw.loc[raw["BillingCurrency"] == "USD", "BilledCost"]).sum(), abs=0.01
    )

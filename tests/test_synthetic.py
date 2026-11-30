import hashlib

import numpy as np
import pandas as pd
import pytest

from ccip.data.scenarios import SCENARIOS
from ccip.data.synthetic import DEPARTMENTS, generate
from ccip.ingestion.focus_validate import validate


def _core_hash(ds) -> str:
    b = ds.billing
    k = pd.DataFrame(
        {
            "d": b["ChargePeriodStart"].str.slice(0, 10),
            "r": b["ResourceId"],
            "c": b["BilledCost"].round(4),
        }
    )
    return hashlib.sha256(k.sort_values(["d", "r", "c"]).to_csv(index=False).encode()).hexdigest()[
        :16
    ]


def test_reference_scenario_reproduces_phase1_data():
    """The reference scenario must stay identical to the Phase 1 generator (seed 42), so the
    original results remain reproducible. Hash recorded before Phase 2 changes."""
    assert _core_hash(generate()) == "3338605a72ed8bcb"


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_deterministic_per_scenario(scenario):
    a = generate(start="2025-01-01", end="2025-10-31", seed=11, scenario=scenario)
    b = generate(start="2025-01-01", end="2025-10-31", seed=11, scenario=scenario)
    pd.testing.assert_frame_equal(a.billing, b.billing)
    pd.testing.assert_frame_equal(a.events, b.events)
    c = generate(start="2025-01-01", end="2025-10-31", seed=12, scenario=scenario)
    assert not a.billing["BilledCost"].equals(c.billing["BilledCost"])


def test_schema_and_semantics(dataset):
    b = dataset.billing
    res = validate(b)
    # all FOCUS 1.0 Mandatory columns exist; the only failing check is the deliberately
    # injected lower-case currency code (a data-quality issue for Silver to fix)
    assert res["mandatory_columns_present"] == res["mandatory_columns_total"]
    assert set(res["checks_failed"]) == {"invalid_BillingCurrency_format"}
    usage = b[b["ChargeCategory"] == "Usage"]
    assert (usage["BilledCost"] > 0).all()
    assert set(dataset.resources["department"]) <= set(DEPARTMENTS)


def test_data_quality_issues_are_injected(dataset):
    b = dataset.billing
    assert b.duplicated().sum() > 0  # exact re-ingested rows
    assert b["RegionId"].isna().sum() > 0
    assert (b["BillingCurrency"] == "eur").sum() > 0


def test_labels_are_separate_from_inputs(tmp_path, dataset):
    paths = dataset.write_csv(tmp_path / "raw", tmp_path / "labels")
    assert paths["events"].parent == tmp_path / "labels"
    assert not any("event" in p.name or "label" in p.name for p in (tmp_path / "raw").iterdir())


def test_scenario_d_contents():
    ds = generate(start="2024-12-01", end="2026-11-30", seed=5, scenario="D_anomalies")
    ev = ds.events
    types = set(ev.loc[ev["category"] == "spending_anomaly", "type"])
    assert types == {"point_spike", "sustained", "accidental_provisioning", "drop"}
    assert {"missing_records", "duplicate_ingestion", "late_arriving_records"} <= set(
        ev.loc[ev["category"] == "data_quality", "type"]
    )
    credits = ds.billing[ds.billing["ChargeCategory"] == "Credit"]
    assert len(credits) > 0 and (credits["BilledCost"] < 0).all()
    late = pd.to_datetime(ds.billing["x_IngestionDate"]) - pd.to_datetime(
        ds.billing["ChargePeriodStart"]
    )
    assert (late.dt.days >= 5).sum() > 0
    drops = ev[ev["type"] == "drop"]
    assert (drops["magnitude_per_day"] < 0).all()


def test_scenario_b_services_have_distinct_weekly_shapes():
    def weekly_profiles(ds):
        u = ds.billing[ds.billing["ChargeCategory"] == "Usage"]
        d = (
            u.groupby([pd.to_datetime(u["ChargePeriodStart"].str.slice(0, 10)), "ServiceName"])[
                "BilledCost"
            ]
            .sum()
            .unstack()
        )
        prof = d.groupby(d.index.dayofweek).mean() / d.mean()
        return prof.std(axis=1).mean()

    ref = weekly_profiles(generate(seed=3, scenario="reference"))
    var = weekly_profiles(generate(seed=3, scenario="B_variable"))
    assert var > ref


def test_budgets_cover_forecast_window(dataset):
    months = pd.to_datetime(dataset.budgets["month"])
    assert months.max() > pd.Timestamp("2026-02-28")
    assert set(dataset.budgets["department"]) == set(DEPARTMENTS)
    assert np.isfinite(dataset.budgets["allocated_budget"]).all()

import pandas as pd

from ccip.data.synthetic import DEPARTMENTS, generate


def test_deterministic_for_same_seed():
    a = generate(start="2025-01-01", end="2025-06-30", seed=1, n_anomalies=3)
    b = generate(start="2025-01-01", end="2025-06-30", seed=1, n_anomalies=3)
    pd.testing.assert_frame_equal(a.billing, b.billing)
    pd.testing.assert_frame_equal(a.anomaly_labels, b.anomaly_labels)


def test_schema_and_coverage(dataset):
    b = dataset.billing
    for col in [
        "ChargePeriodStart",
        "ServiceName",
        "ResourceId",
        "BilledCost",
        "BillingCurrency",
        "RegionId",
    ]:
        assert col in b.columns
    assert (b["BilledCost"] > 0).all()
    assert set(dataset.resources["department"]) <= set(DEPARTMENTS)
    assert set(b["ResourceId"]) <= set(dataset.resources["resource_id"])


def test_data_quality_issues_are_injected(dataset):
    b = dataset.billing
    assert (
        b.duplicated().sum() > 0
        or b.drop(columns=["RegionName", "RegionId", "BillingCurrency"]).duplicated().sum() > 0
    )
    assert b["RegionId"].isna().sum() > 0
    assert (b["BillingCurrency"] == "eur").sum() > 0


def test_anomaly_labels_and_budgets(dataset):
    labels = dataset.anomaly_labels
    assert len(labels) == 6
    assert (pd.to_datetime(labels["end_date"]) >= pd.to_datetime(labels["start_date"])).all()
    months = pd.to_datetime(dataset.budgets["month"])
    # budgets extend beyond the data so forecasts can be compared with them
    assert months.max() > pd.Timestamp("2026-02-28")
    assert set(dataset.budgets["department"]) == set(DEPARTMENTS)

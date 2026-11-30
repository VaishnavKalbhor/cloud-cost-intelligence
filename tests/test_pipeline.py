"""Pipeline correctness against hand-calculated expectations (tests/fixtures.py) - for the
pandas engine always and the Spark engine when Java is available - plus integration checks
on generated data."""

import shutil

import numpy as np
import pandas as pd
import pytest

from ccip.pipeline import pandas_pipeline

from . import fixtures

ENGINES = ["pandas"] + (["spark"] if shutil.which("java") else [])


def run_engine(engine, raw):
    if engine == "pandas":
        silver, dq = pandas_pipeline.build_silver(pandas_pipeline.build_bronze(raw))
        return silver, pandas_pipeline.build_gold(silver), dq
    pytest.importorskip("pyspark")
    from ccip.io import normalise_dates
    from ccip.pipeline import spark_pipeline as sp

    spark = sp.get_spark("ccip-tests")
    silver, dq = sp.build_silver(sp.build_bronze(spark, raw))
    gold = sp.build_gold(spark, silver)
    return ({k: normalise_dates(v.toPandas()) for k, v in silver.items()},
            {k: normalise_dates(v.toPandas()) for k, v in gold.items()}, dq)  # fmt: skip


@pytest.fixture(scope="module", params=ENGINES)
def fixture_run(request, tmp_path_factory):
    raw = fixtures.write(tmp_path_factory.mktemp(f"fx_{request.param}"))
    return run_engine(request.param, raw)


def test_fixture_row_accounting(fixture_run):
    silver, _, dq = fixture_run
    assert dq["bronze_billing_rows"] == 10
    assert dq["silver_billing_rows"] == 7 == len(silver["silver_billing"])
    assert dq["duplicate_rows_removed"] == 1
    assert dq["quarantine_reasons"] == {"invalid_billed_cost": 1, "non_base_currency": 1}
    assert dq["base_currency"] == "EUR"
    rec = dq["reconciliation"]
    assert rec["rows_balanced"] and rec["cost_balanced"]
    assert rec["bronze_cost_by_currency"]["EUR"] == pytest.approx(54.0)
    assert rec["silver_cost"] == pytest.approx(44.0)
    assert rec["quarantined_cost_by_currency"]["USD"] == pytest.approx(99.0)
    assert rec["duplicate_cost_removed_by_currency"]["EUR"] == pytest.approx(10.0)


def test_fixture_legitimate_repeat_kept_and_normalisation(fixture_run):
    b = fixture_run[0]["silver_billing"]
    r1_day1 = b[(b["resource_id"] == "r1") & (b["charge_date"] == pd.Timestamp("2025-01-01"))]
    assert len(r1_day1) == 2  # sku-a kept once, sku-b (same cost) kept as a different line
    assert set(b["currency"]) == {"EUR"}
    assert set(b["charge_category"]) == {"Usage", "Credit"}
    r2 = b[(b["resource_id"] == "r2") & (b["charge_date"] == pd.Timestamp("2025-01-01"))]
    assert r2["region_id"].iloc[0] == "eu-central-1"  # imputed from metadata


def test_fixture_gold_values(fixture_run):
    _, gold, _ = fixture_run
    t = gold["gold_daily_total"].set_index("charge_date")
    assert t.loc["2025-01-01", "cost"] == pytest.approx(31.0)
    assert t.loc["2025-01-01", "net_cost"] == pytest.approx(28.0)
    assert t.loc["2025-01-02", "cost"] == pytest.approx(16.0)
    md = gold["gold_monthly_department"].set_index("department")
    assert md.loc["Engineering", "actual_cost"] == pytest.approx(32.0)
    assert md.loc["Engineering", "variance"] == pytest.approx(-8.0)
    assert md.loc["Engineering", "budget_utilisation_pct"] == pytest.approx(80.0)
    assert md.loc["Data Science", "actual_cost"] == pytest.approx(15.0)
    assert md.loc["Data Science", "budget_utilisation_pct"] == pytest.approx(150.0)
    assert md.loc["Unallocated", "net_cost"] == pytest.approx(-3.0)
    assert pd.isna(md.loc["Unallocated", "actual_cost"])
    rc = gold["gold_resource_cost"].set_index("resource_id")
    assert rc.loc["r1", "total_cost"] == pytest.approx(32.0)
    assert "r4" not in rc.index and "r5" not in rc.index


def test_empty_billing_file(tmp_path):
    raw = fixtures.write(tmp_path)
    pd.read_csv(raw / "billing.csv").iloc[0:0].to_csv(raw / "billing.csv", index=False)
    silver, gold, dq = run_engine("pandas", raw)
    assert dq["silver_billing_rows"] == 0 and dq["reconciliation"]["rows_balanced"]
    assert gold["gold_daily_total"].empty


def test_missing_optional_columns(tmp_path):
    """A minimal FOCUS-like file (no SkuId, region, quantity...) must still process."""
    raw = fixtures.write(tmp_path)
    df = pd.read_csv(raw / "billing.csv", dtype=str)
    df[
        [
            "ChargePeriodStart",
            "ServiceName",
            "ChargeCategory",
            "BilledCost",
            "BillingCurrency",
            "ResourceId",
        ]
    ].to_csv(raw / "billing.csv", index=False)
    silver, gold, dq = run_engine("pandas", raw)
    assert dq["reconciliation"]["rows_balanced"] and dq["reconciliation"]["cost_balanced"]
    # without SkuId the two r1 sku lines become identical -> collapsed (documented limitation)
    assert dq["duplicate_rows_removed"] == 2


def test_late_arriving_records_and_rerun(tmp_path):
    """Export as of a cutoff, then the full export: the rerun adds exactly the late records
    (counted once even if also re-delivered), and rerunning is idempotent."""
    from ccip.data.synthetic import generate

    ds = generate(start="2025-01-01", end="2025-09-30", seed=3, scenario="D_anomalies")
    full = ds.billing
    cutoff = "2025-06-01"
    early = full[full["x_IngestionDate"] < cutoff]
    d1, d2 = tmp_path / "a", tmp_path / "b"
    for d, rows in ((d1, early), (d2, full)):
        d.mkdir()
        rows.to_csv(d / "billing.csv", index=False)
        ds.resources.to_csv(d / "resources.csv", index=False)
        ds.budgets.to_csv(d / "budgets.csv", index=False)
    _, g1, _ = run_engine("pandas", d1)
    _, g2, dq2 = run_engine("pandas", d2)
    _, g3, dq3 = run_engine("pandas", d2)

    key = [c for c in full.columns if c != "x_IngestionDate"]
    early_keys = set(map(tuple, early[key].astype(str).to_numpy()))
    late = full[(full["x_IngestionDate"] >= cutoff) & (full["ChargePeriodStart"] < cutoff)]
    late = late[~late[key].astype(str).apply(tuple, axis=1).isin(early_keys)].drop_duplicates(key)
    late_usage = late.loc[late["ChargeCategory"] == "Usage", "BilledCost"].sum()
    assert late_usage > 0  # the scenario really has late records
    before = g1["gold_daily_total"].query("charge_date < @cutoff")["cost"].sum()
    after = g2["gold_daily_total"].query("charge_date < @cutoff")["cost"].sum()
    assert after - before == pytest.approx(late_usage, abs=0.01)
    pd.testing.assert_frame_equal(g2["gold_daily_total"], g3["gold_daily_total"])
    assert dq2 == dq3


def test_generated_data_reconciles(pandas_outputs):
    _, silver, gold, dq = pandas_outputs
    assert dq["reconciliation"]["rows_balanced"] and dq["reconciliation"]["cost_balanced"]
    assert dq["duplicate_rows_removed"] > 0 and dq["region_missing_after_imputation"] == 0
    total = silver["silver_billing"]["billed_cost"].sum()
    assert np.isclose(gold["gold_daily_total"]["net_cost"].sum(), total, rtol=1e-9)
    assert np.isclose(gold["gold_daily_cost"]["cost"].sum(), total, rtol=1e-9)


def test_month_over_month_growth(pandas_outputs):
    ms = pandas_outputs[2]["gold_monthly_service"].sort_values(["service_name", "month"])
    ec2 = ms[ms["service_name"] == "Amazon EC2"].reset_index(drop=True)
    assert pd.isna(ec2.loc[0, "mom_growth_pct"])
    manual = 100 * (ec2.loc[1, "cost"] - ec2.loc[0, "cost"]) / ec2.loc[0, "cost"]
    assert abs(manual - ec2.loc[1, "mom_growth_pct"]) < 0.05


def test_sql_files_parse():
    from ccip.pipeline import sql

    stmts = sql.statements(sql.load("transformations.sql"))
    assert len(stmts) == 5 and all(
        s.upper().startswith("CREATE OR REPLACE TEMP VIEW") for s in stmts
    )
    queries = sql.named_queries(sql.load("analytics.sql"))
    assert {"monthly_spend_trend", "budget_variance", "top_cost_drivers_last_30d"} <= set(queries)
    rendered = sql.render(sql.load("schema.sql"), catalog="workspace", schema="ccip")
    assert "{catalog}" not in rendered and "workspace.ccip.silver_billing" in rendered

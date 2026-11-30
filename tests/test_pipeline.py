import numpy as np
import pandas as pd


def test_silver_cleaning(pandas_outputs, dataset):
    _, silver, _, dq = pandas_outputs
    b = silver["silver_billing"]
    assert dq["duplicate_rows_removed"] > 0
    assert dq["region_missing_after_imputation"] == 0
    assert b["region_id"].notna().all()
    assert set(b["currency"]) == {"EUR"}  # 'eur' normalised
    assert not b.duplicated().any()
    assert dq["silver_billing_rows"] == len(b)


def test_gold_reconciles_with_silver(pandas_outputs):
    _, silver, gold, _ = pandas_outputs
    silver_total = silver["silver_billing"]["billed_cost"].sum()
    assert np.isclose(gold["gold_daily_total"]["cost"].sum(), silver_total, rtol=1e-6)
    assert np.isclose(gold["gold_daily_cost"]["cost"].sum(), silver_total, rtol=1e-6)
    md = gold["gold_monthly_department"]
    assert np.isclose(md["actual_cost"].sum(), silver_total, rtol=1e-6)


def test_budget_join_keeps_future_months(pandas_outputs):
    _, _, gold, _ = pandas_outputs
    md = gold["gold_monthly_department"]
    future = md[md["actual_cost"].isna()]
    assert len(future) > 0 and future["allocated_budget"].notna().all()
    with_both = md.dropna(subset=["actual_cost", "allocated_budget"])
    expected = with_both["actual_cost"] - with_both["allocated_budget"]
    assert np.allclose(with_both["variance"], expected, atol=0.02)


def test_month_over_month_growth(pandas_outputs):
    _, _, gold, _ = pandas_outputs
    ms = gold["gold_monthly_service"].sort_values(["service_name", "month"])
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

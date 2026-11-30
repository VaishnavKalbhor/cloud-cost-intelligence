import numpy as np
import pandas as pd
import pytest

from ccip import budget, savings


def _setup(as_of, daily_actual=100.0, daily_fc=100.0, budget_value=3000.0, fc_days=90):
    actual_days = pd.date_range("2026-11-01", as_of)
    actual = pd.DataFrame({"segment": "Eng", "charge_date": actual_days, "cost": daily_actual})
    ds = pd.date_range(pd.Timestamp(as_of) + pd.Timedelta(days=1), periods=fc_days)
    fc = pd.DataFrame(
        {
            "segment": "Eng",
            "ds": ds,
            "yhat": daily_fc,
            "yhat_lower": daily_fc * 0.9,
            "yhat_upper": daily_fc * 1.1,
        }
    )
    budgets = pd.DataFrame(
        {
            "department": "Eng",
            "month": pd.to_datetime(["2026-11-01", "2026-12-01"]),
            "allocated_budget": budget_value,
        }
    )
    return actual, fc, budgets


def test_mid_month_combines_actuals_and_forecast_without_double_counting():
    actual, fc, budgets = _setup("2026-11-10", daily_actual=100, daily_fc=120)
    out = budget.month_end_projection(actual, fc, budgets, "2026-11-10").set_index("month")
    nov = out.loc["2026-11-01"]
    assert nov["actual_to_date"] == 1000.0  # 10 observed days
    assert nov["forecast_remaining"] == 20 * 120.0  # Nov 11..30 only
    assert nov["projected_cost"] == 1000 + 2400
    assert nov["remaining_days"] == 20 and nov["forecast_days_available"] == 20


def test_end_of_month_projects_next_month_from_forecast_only():
    actual, fc, budgets = _setup("2026-11-30")
    out = budget.month_end_projection(actual, fc, budgets, "2026-11-30")
    first = out.iloc[0]
    assert first["month"] == pd.Timestamp("2026-12-01")
    assert first["actual_to_date"] == 0 and first["forecast_remaining"] == 31 * 100.0


def test_beginning_of_month():
    actual, fc, budgets = _setup("2026-11-01")
    nov = budget.month_end_projection(actual, fc, budgets, "2026-11-01").iloc[0]
    assert nov["actual_to_date"] == 100.0 and nov["remaining_days"] == 29


def test_already_exceeded_budget():
    actual, fc, budgets = _setup("2026-11-20", daily_actual=200, budget_value=3000)
    nov = budget.month_end_projection(actual, fc, budgets, "2026-11-20").iloc[0]
    assert nov["status"] == "EXCEEDED" and nov["overrun_probability"] == 1.0


def test_missing_budget_and_missing_forecast():
    actual, fc, budgets = _setup("2026-11-10", fc_days=5)
    out = budget.month_end_projection(actual, fc, budgets.iloc[:1], "2026-11-10").set_index("month")
    assert out.loc["2026-11-01", "status"] == "NO FORECAST"  # forecast covers only 5 of 20 days
    assert out.loc["2026-12-01", "status"] == "NO BUDGET"


def test_credits_reduce_actuals():
    actual, fc, budgets = _setup("2026-11-10")
    actual = pd.concat(
        [
            actual,
            pd.DataFrame(
                {"segment": ["Eng"], "charge_date": [pd.Timestamp("2026-11-03")], "cost": [-50.0]}
            ),
        ]
    )
    nov = budget.month_end_projection(actual, fc, budgets, "2026-11-10").iloc[0]
    assert nov["actual_to_date"] == 950.0


def test_overrun_probability():
    probs = [
        budget.overrun_probability(f, f - 100, f + 100, 1000) for f in (800, 950, 1000, 1050, 1200)
    ]
    assert probs == sorted(probs) and np.isclose(probs[2], 0.5)
    assert budget.overrun_probability(1200, 1200, 1200, 1000) == 1.0  # degenerate interval


def test_savings_arithmetic_hand_example():
    # 28 days; non-prod EC2 costs 10/day (8 weekend days, 20 weekdays), prod EC2 70/day, S3 20/day
    days = pd.date_range("2026-11-03", periods=28)
    rows = []
    for d in days:
        rows += [{"charge_date": d, "service_name": "Amazon EC2", "environment": "dev", "cost": 10.0},
                 {"charge_date": d, "service_name": "Amazon EC2", "environment": "prod", "cost": 70.0},
                 {"charge_date": d, "service_name": "Amazon S3", "environment": "prod", "cost": 20.0}]  # fmt: skip
    df = pd.DataFrame(rows)
    total = 28 * 100.0
    weekend = int((days.dayofweek >= 5).sum())
    removed = weekend * 10 + (28 - weekend) * 5
    est = savings.estimate(df, 10_000.0, rightsizing_pct=10, offhours=True, s3_pct=50)
    expected_share = removed / total + (28 * 80 - removed) / total * 0.10 + 28 * 20 / total * 0.5
    assert est["savings_share"] == pytest.approx(expected_share)
    assert est["forecast_after"] == pytest.approx(10_000 * (1 - expected_share))
    assert est["kind"] == "hypothetical estimate"

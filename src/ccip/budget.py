"""Budget outlook: compare forecast spend with allocated budgets."""

from __future__ import annotations

import math

import pandas as pd

Z_80 = 1.2816  # half-width of an 80% normal interval in standard deviations


def _normal_sf(x: float) -> float:
    return 0.5 * math.erfc(x / math.sqrt(2))


def overrun_probability(forecast: float, lower: float, upper: float, budget: float) -> float:
    """P(spend > budget), approximating the forecast distribution as normal with the
    80% interval [lower, upper]."""
    sigma = max((upper - lower) / (2 * Z_80), 1e-9)
    return float(_normal_sf((budget - forecast) / sigma))


def monthly_outlook(
    forecasts: pd.DataFrame, budgets: pd.DataFrame, segment_col: str = "segment"
) -> pd.DataFrame:
    """Aggregate daily forecasts to calendar months fully covered by the forecast window
    and compare with budgets.

    forecasts: columns [segment, ds, yhat, yhat_lower, yhat_upper]
    budgets:   columns [department, month, allocated_budget]

    Summing daily interval bounds assumes perfectly correlated daily errors - a
    conservative (wide) monthly interval, appropriate for budget risk.
    """
    fc = forecasts.copy()
    fc["month"] = fc["ds"].dt.to_period("M").dt.to_timestamp()
    days = fc.groupby([segment_col, "month"])["ds"].nunique()
    full = days[days == pd.DatetimeIndex(days.index.get_level_values("month")).days_in_month].index
    monthly = fc.groupby([segment_col, "month"])[["yhat", "yhat_lower", "yhat_upper"]].sum()
    monthly = monthly.loc[monthly.index.isin(full)].reset_index()
    out = monthly.merge(
        budgets.rename(columns={"department": segment_col})[
            [segment_col, "month", "allocated_budget"]
        ],
        on=[segment_col, "month"],
        how="left",
    )
    out["expected_variance"] = out["yhat"] - out["allocated_budget"]
    out["overrun_probability"] = [
        overrun_probability(r.yhat, r.yhat_lower, r.yhat_upper, r.allocated_budget)
        if pd.notna(r.allocated_budget)
        else float("nan")
        for r in out.itertuples()
    ]
    out["status"] = pd.cut(
        out["overrun_probability"],
        bins=[-0.01, 0.2, 0.5, 1.01],
        labels=["OK", "AT RISK", "LIKELY OVERRUN"],
    ).astype(str)
    return out.rename(
        columns={
            "yhat": "forecast_cost",
            "yhat_lower": "forecast_p10",
            "yhat_upper": "forecast_p90",
        }
    )

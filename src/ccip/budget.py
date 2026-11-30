"""Budget outlook: month-end projection = actual month-to-date + forecast for the remaining days.

Never double counts: actuals are used for days <= as_of, forecasts only for days > as_of.
Budgets are compared with *Usage* cost (credits/adjustments are reported separately in Gold and
are not deducted - a conservative choice).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

Z_80 = 1.2816  # half-width of an 80% normal interval in standard deviations


def _normal_sf(x: float) -> float:
    return 0.5 * math.erfc(x / math.sqrt(2))


def overrun_probability(forecast: float, lower: float, upper: float, budget: float) -> float:
    """P(spend > budget), approximating the forecast distribution as normal with the
    80% interval [lower, upper]. Zero-width interval -> deterministic 0/1."""
    width = upper - lower
    if width <= 1e-9:
        return float(forecast > budget)
    return float(_normal_sf((budget - forecast) / (width / (2 * Z_80))))


def month_end_projection(
    actual: pd.DataFrame,
    forecast: pd.DataFrame,
    budgets: pd.DataFrame,
    as_of: pd.Timestamp,
    n_months: int = 3,
) -> pd.DataFrame:
    """Project month-end spend per segment for the month containing `as_of + 1 day` and the
    following months (up to `n_months`).

    actual:   [segment, charge_date, cost]                 observed Usage cost
    forecast: [segment, ds, yhat, yhat_lower, yhat_upper]  daily forecasts made at `as_of`
    budgets:  [department, month, allocated_budget]        segment == department

    Status: EXCEEDED (actuals alone are over budget), LIKELY OVERRUN (P>0.5), AT RISK (P>0.2), OK,
    NO BUDGET, NO FORECAST (forecast does not cover every remaining day of the month).
    Summing daily interval bounds assumes perfectly correlated daily errors (wide intervals).
    """
    as_of = pd.Timestamp(as_of).normalize()
    first_month = (as_of + pd.Timedelta(days=1)).to_period("M").to_timestamp()
    months = pd.date_range(first_month, periods=n_months, freq="MS")
    segments = sorted(set(actual["segment"]) | set(forecast["segment"]))
    bud = budgets.rename(columns={"department": "segment"}).set_index(["segment", "month"])[
        "allocated_budget"
    ]
    rows = []
    for seg in segments:
        a = actual[actual["segment"] == seg]
        f = forecast[(forecast["segment"] == seg) & (forecast["ds"] > as_of)].set_index("ds")
        for m in months:
            m_end = m + pd.offsets.MonthEnd(0)
            in_month_actual = a[(a["charge_date"] >= m) & (a["charge_date"] <= min(as_of, m_end))][
                "cost"
            ].sum()
            remaining = pd.date_range(max(m, as_of + pd.Timedelta(days=1)), m_end, freq="D")
            covered = f.index.intersection(remaining)
            fc_ok = len(covered) == len(remaining)
            fr = f.loc[covered]
            projected = in_month_actual + fr["yhat"].sum()
            p10 = in_month_actual + fr["yhat_lower"].sum()
            p90 = in_month_actual + fr["yhat_upper"].sum()
            budget = bud.get((seg, m), np.nan)
            if pd.isna(budget):
                prob, status = np.nan, "NO BUDGET"
            elif in_month_actual > budget:
                prob, status = 1.0, "EXCEEDED"
            elif not fc_ok:
                prob, status = np.nan, "NO FORECAST"
            else:
                prob = overrun_probability(projected, p10, p90, budget)
                status = "LIKELY OVERRUN" if prob > 0.5 else "AT RISK" if prob > 0.2 else "OK"
            rows.append({
                "segment": seg, "month": m, "as_of": as_of, "actual_to_date": round(float(in_month_actual), 2),
                "forecast_remaining": round(float(fr["yhat"].sum()), 2), "remaining_days": len(remaining),
                "forecast_days_available": len(covered), "projected_cost": round(float(projected), 2),
                "projected_p10": round(float(p10), 2), "projected_p90": round(float(p90), 2),
                "allocated_budget": budget, "expected_variance": projected - budget if pd.notna(budget) else np.nan,
                "overrun_probability": prob, "status": status,
            })  # fmt: skip
    return pd.DataFrame(rows)

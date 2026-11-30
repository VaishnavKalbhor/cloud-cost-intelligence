"""Hypothetical cost-reduction scenarios (what-if estimates, NOT realised savings).

All shares are measured on the trailing `window_days` of observed Usage cost and applied to a
forecast total. Assumptions (shown in the dashboard next to the result):

* off-hours scheduling: non-prod EC2/RDS/EKS would run 12 of 24 hours on weekdays and not at all
  at weekends -> removes 50% of their weekday cost and 100% of their weekend cost;
* EC2 rightsizing: removes `rightsizing_pct` of the EC2 cost that remains *after* scheduling
  (so the two levers never count the same euro twice);
* S3 lifecycle/tiering: removes `s3_pct` of S3 cost.
"""

from __future__ import annotations

import pandas as pd

SCHEDULABLE = ("Amazon EC2", "Amazon RDS", "Amazon EKS")


def estimate(daily_cost: pd.DataFrame, forecast_total: float, rightsizing_pct: float = 0.0,
             offhours: bool = False, s3_pct: float = 0.0, window_days: int = 28) -> dict:  # fmt: skip
    """daily_cost: gold_daily_cost rows (Usage) with charge_date, service_name, environment, cost."""
    d = (
        daily_cost[daily_cost.get("charge_category", "Usage") == "Usage"]
        if "charge_category" in daily_cost
        else daily_cost
    )
    recent = d[d["charge_date"] > d["charge_date"].max() - pd.Timedelta(days=window_days)]
    total = recent["cost"].sum()
    if total <= 0:
        return {
            "forecast_before": forecast_total,
            "forecast_after": forecast_total,
            "savings": 0.0,
            "savings_share": 0.0,
        }
    sched = recent[(recent["environment"] != "prod") & recent["service_name"].isin(SCHEDULABLE)]
    weekend = sched["charge_date"].dt.dayofweek >= 5
    removed = sched["cost"].where(weekend, sched["cost"] * 0.5)
    offhours_share = removed.sum() / total if offhours else 0.0
    offhours_ec2 = removed[sched["service_name"] == "Amazon EC2"].sum() / total if offhours else 0.0
    ec2_share = recent.loc[recent["service_name"] == "Amazon EC2", "cost"].sum() / total
    s3_share = recent.loc[recent["service_name"] == "Amazon S3", "cost"].sum() / total
    parts = {
        "offhours": offhours_share,
        "rightsizing": (ec2_share - offhours_ec2) * rightsizing_pct / 100,
        "s3_lifecycle": s3_share * s3_pct / 100,
    }
    share = sum(parts.values())
    return {
        "forecast_before": forecast_total,
        "forecast_after": forecast_total * (1 - share),
        "savings": forecast_total * share,
        "savings_share": share,
        "savings_by_lever": {k: forecast_total * v for k, v in parts.items()},
        "kind": "hypothetical estimate",
    }

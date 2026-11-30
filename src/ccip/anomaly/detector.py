"""Spending anomaly detection with a seasonality-aware robust z-score.

For each service and day t:

    expected_t = median(cost_{t-7}, cost_{t-14}, cost_{t-21}, cost_{t-28})   # same weekday
                 x calendar factor (month-end uplift learned from history)
    residual_t = cost_t - expected_t - median(residuals over the previous `mad_window` days)
    scale_t    = 1.4826 * MAD(residuals over the previous `mad_window` days)
    robust_z   = residual_t / scale_t

A day is flagged when robust_z > threshold AND the absolute excess exceeds a minimum
amount (so tiny services don't generate noise). Newly launched services are not scored
until they have `warmup_days` of history. Only past data is used for day t, so the
detector can run daily in production. Medians/MAD are robust to the anomalies themselves.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ccip import config


def _same_weekday_median(s: pd.Series) -> pd.Series:
    lagged = pd.concat([s.shift(k) for k in (7, 14, 21, 28)], axis=1)
    return lagged.median(axis=1, skipna=False)


def _month_end_factor(s: pd.Series, base: pd.Series, window: int = 180) -> pd.Series:
    """Trailing median ratio actual/base on month-end days (last 3 days of month)."""
    idx = pd.DatetimeIndex(s.index)
    month_end = pd.Series((idx.days_in_month - idx.day) <= 2, index=s.index)
    ratio = (s / base).where(month_end)
    factor = ratio.shift(1).rolling(window, min_periods=3).median()
    return pd.Series(np.where(month_end, factor.fillna(1.0), 1.0), index=s.index)


def score_series(s: pd.Series, cfg: config.AnomalyConfig | None = None) -> pd.DataFrame:
    cfg = cfg or config.SETTINGS.anomaly
    s = s.asfreq("D").fillna(0.0)
    base = _same_weekday_median(s)
    expected = base * _month_end_factor(s, base)
    resid = s - expected
    past = resid.shift(1).rolling(cfg.mad_window, min_periods=28)
    # Centre on the recent median residual: removes the systematic lag of the same-weekday
    # baseline when spend is growing (otherwise steady growth looks like excess spend).
    bias = past.median()
    mad = past.apply(lambda x: np.median(np.abs(x - np.median(x))), raw=True)
    expected = expected + bias
    resid = s - expected
    scale = (1.4826 * mad).clip(lower=max(1e-6, 0.01 * float(s.median())))
    z = resid / scale
    out = pd.DataFrame({"cost": s, "expected_cost": expected, "deviation": resid, "robust_z": z})
    # Warm-up per segment: a newly launched service has no baseline yet ("new spend",
    # handled separately from anomalies), so only score once it has `warmup_days` history.
    active = s.to_numpy() > 0
    first_active = s.index[int(np.argmax(active))] if active.any() else s.index[-1]
    out["scorable"] = (out.index >= first_active + pd.Timedelta(days=cfg.warmup_days)) & out[
        "robust_z"
    ].notna()
    out["is_anomaly"] = flag(out, cfg.z_threshold, cfg.min_abs_deviation)
    return out


def flag(scored: pd.DataFrame, z_threshold: float, min_abs_deviation: float) -> pd.Series:
    """Apply thresholds to scored days (used for the dashboard slider and threshold sweeps)."""
    return (
        (
            scored["scorable"]
            & (scored["robust_z"] > z_threshold)
            & (scored["deviation"] > min_abs_deviation)
        )
        .fillna(False)
        .astype(bool)
    )


def detect(
    daily_cost: pd.DataFrame, by: str = "service_name", cfg: config.AnomalyConfig | None = None
) -> pd.DataFrame:
    """Score every segment of gold_daily_cost. Returns all scored days (flag in `is_anomaly`)."""
    series = daily_cost.groupby(["charge_date", by])["cost"].sum().unstack(by).fillna(0.0)
    frames = []
    for seg in series.columns:
        scored = score_series(series[seg], cfg)
        scored[by] = seg
        frames.append(scored.reset_index(names="charge_date"))
    return pd.concat(frames, ignore_index=True)


def attribute_drivers(anomalies: pd.DataFrame, billing: pd.DataFrame) -> pd.DataFrame:
    """For each flagged service-day, find the resource with the largest jump vs its own
    same-weekday median over the previous 4 weeks (the likely root cause)."""
    if anomalies.empty:
        return anomalies.assign(
            driver_resource_id=pd.Series(dtype=str), driver_excess=pd.Series(dtype=float)
        )
    res_daily = billing.groupby(["resource_id", "service_name", "charge_date"])["billed_cost"].sum()
    drivers = []
    for row in anomalies.itertuples():
        day = row.charge_date
        window = [day - pd.Timedelta(days=k) for k in (0, 7, 14, 21, 28)]
        try:
            sub = res_daily.xs(row.service_name, level="service_name")
        except KeyError:
            drivers.append((None, np.nan))
            continue
        sub = sub[sub.index.get_level_values("charge_date").isin(window)].unstack("charge_date")
        sub = sub.reindex(columns=window).fillna(0.0)
        excess = sub[day] - sub[window[1:]].median(axis=1)
        drivers.append((excess.idxmax(), float(excess.max())))
    out = anomalies.copy()
    out["driver_resource_id"] = [d[0] for d in drivers]
    out["driver_excess"] = [d[1] for d in drivers]
    return out


def evaluate(
    flags: pd.DataFrame, labels: pd.DataFrame, by: str = "service_name"
) -> dict[str, float]:
    """Event-level recall and day-level precision against injected ground-truth labels."""
    truth_days = set()
    events = []
    for r in labels.itertuples():
        days = pd.date_range(r.start_date, r.end_date, freq="D")
        events.append({(d, getattr(r, by)) for d in days})
        truth_days |= events[-1]
    flagged = {(pd.Timestamp(r.charge_date), getattr(r, by)) for r in flags.itertuples()}
    hits = [bool(e & flagged) for e in events]
    detected_events = sum(hits)
    missed = labels.loc[[not h for h in hits]]
    tp_days = len(flagged & truth_days)
    precision = tp_days / len(flagged) if flagged else float("nan")
    recall = detected_events / len(events) if events else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if precision and recall else 0.0
    return {
        "labelled_events": len(events),
        "detected_events": detected_events,
        "flagged_days": len(flagged),
        "true_positive_days": tp_days,
        "false_positive_days": len(flagged) - tp_days,
        "precision": round(precision, 4),
        "event_recall": round(recall, 4),
        "f1": round(f1, 4),
        "missed_events": [
            f"{r.start_date:%Y-%m-%d} {getattr(r, by)} (+{r.extra_cost_per_day:.0f} EUR/day)"
            if "extra_cost_per_day" in labels.columns
            else f"{r.start_date:%Y-%m-%d} {getattr(r, by)}"
            for r in missed.itertuples()
        ],
    }

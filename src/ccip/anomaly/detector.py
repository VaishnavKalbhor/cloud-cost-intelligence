"""Spending anomaly detection: two simple, comparable approaches.

A) Rolling statistical detector (`method="rolling"`) - for each service and day t:

    expected_t = median(cost_{t-7}, cost_{t-14}, cost_{t-21}, cost_{t-28})   # same weekday
                 x month-end uplift learned from the previous 180 days
                 + median of the previous `mad_window` residuals              # growth bias
    scale_t    = 1.4826 * MAD(previous `mad_window` residuals)
    z_t        = (cost_t - expected_t) / scale_t

B) Forecast-residual detector (`method="residual"`): Prophet is refitted every `refit_days`
   on all data *before* the refit date and forecasts the next `refit_days`; residuals are
   calibrated the same way (median/MAD of the previous `mad_window` out-of-sample residuals).

Both are two-sided (spikes and drops) and use only data available before day t. A day is
flagged when |z| > z_threshold AND |cost - expected| > max(min_abs, min_rel * expected).
Newly launched services are not scored for `warmup_days` (A) / `min_history` days (B).
Ground-truth labels are never used here; see anomaly/evaluation.py.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ccip import config


def _mad(x: np.ndarray) -> float:
    return float(np.median(np.abs(x - np.median(x))))


def _same_weekday_median(s: pd.Series) -> pd.Series:
    lagged = pd.concat([s.shift(k) for k in (7, 14, 21, 28)], axis=1)
    return lagged.median(axis=1, skipna=False)


def _month_end_factor(s: pd.Series, base: pd.Series, window: int = 180) -> pd.Series:
    """Month-end uplift (last 3 days of a month), learned from the previous `window` days as
    median(actual/base on month-end days) / median(actual/base on other days).

    Dividing by the ratio on normal days removes the trend lag of the same-weekday baseline,
    which `_calibrate` already corrects; without it growth was corrected twice on month-end
    days (bug found by tests/test_anomaly.py after the first held-out run, see docs).
    """
    idx = pd.DatetimeIndex(s.index)
    month_end = pd.Series((idx.days_in_month - idx.day) <= 2, index=s.index)
    ratio = (s / base).replace([np.inf, -np.inf], np.nan)
    me = ratio.where(month_end).shift(1).rolling(window, min_periods=3).median()
    normal = ratio.where(~month_end).shift(1).rolling(window, min_periods=7).median()
    factor = (me / normal).fillna(1.0)
    return pd.Series(np.where(month_end, factor, 1.0), index=s.index)


def _calibrate(s: pd.Series, raw_expected: pd.Series, mad_window: int) -> pd.DataFrame:
    resid = s - raw_expected
    past = resid.shift(1).rolling(mad_window, min_periods=28)
    expected = raw_expected + past.median()
    # floor for the scale: 1% of the typical level so far (expanding median of *past* days only;
    # an earlier version used the median of the whole series, i.e. future data - found by tests)
    floor = (0.01 * s.shift(1).expanding().median()).clip(lower=1e-6)
    scale = np.maximum(1.4826 * past.apply(_mad, raw=True), floor)
    dev = s - expected
    return pd.DataFrame(
        {"cost": s, "expected_cost": expected, "deviation": dev, "robust_z": dev / scale}
    )


def _first_active(s: pd.Series) -> pd.Timestamp:
    active = s.to_numpy() > 0
    return s.index[int(np.argmax(active))] if active.any() else s.index[-1]


def score_series(s: pd.Series, cfg: config.AnomalyConfig | None = None) -> pd.DataFrame:
    """Approach A: rolling same-weekday median / MAD."""
    cfg = cfg or config.SETTINGS.anomaly
    s = s.asfreq("D").fillna(0.0)
    base = _same_weekday_median(s)
    out = _calibrate(s, base * _month_end_factor(s, base), cfg.mad_window)
    out["scorable"] = (out.index >= _first_active(s) + pd.Timedelta(days=cfg.warmup_days)) & out[
        "robust_z"
    ].notna()
    out["is_anomaly"] = flag(out, cfg.z_threshold, cfg.min_abs_deviation, cfg.min_rel_deviation)
    return out


def score_series_residual(s: pd.Series, refit_days: int = 28, min_history: int = 120,
                          mad_window: int = 56, cfg: config.AnomalyConfig | None = None) -> pd.DataFrame:  # fmt: skip
    """Approach B: out-of-sample Prophet forecast residuals, refitted every `refit_days`."""
    from ccip.forecasting.models import ProphetModel

    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    cfg = cfg or config.SETTINGS.anomaly
    s = s.asfreq("D").fillna(0.0)
    start = _first_active(s)
    pred = pd.Series(np.nan, index=s.index)
    t = start + pd.Timedelta(days=min_history)
    while t <= s.index[-1]:
        train = s[(s.index >= start) & (s.index < t)]
        fc = (
            ProphetModel(changepoint_prior_scale=0.05)
            .fit(train)
            .predict(refit_days)
            .set_index("ds")["yhat"]
        )
        fc = fc[fc.index <= s.index[-1]]
        pred.loc[fc.index] = fc.to_numpy()
        t += pd.Timedelta(days=refit_days)
    out = _calibrate(s, pred, mad_window)
    out["scorable"] = out["robust_z"].notna()
    out["is_anomaly"] = flag(out, cfg.z_threshold, cfg.min_abs_deviation, cfg.min_rel_deviation)
    return out


def flag(
    scored: pd.DataFrame,
    z_threshold: float,
    min_abs_deviation: float,
    min_rel_deviation: float = 0.0,
) -> pd.Series:
    """Two-sided thresholding of scored days (dashboard slider, threshold comparison)."""
    floor = np.maximum(min_abs_deviation, min_rel_deviation * scored["expected_cost"].abs())
    return (
        (
            scored["scorable"]
            & (scored["robust_z"].abs() > z_threshold)
            & (scored["deviation"].abs() > floor)
        )
        .fillna(False)
        .astype(bool)
    )


def detect(daily_cost: pd.DataFrame, by: str = "service_name", cfg: config.AnomalyConfig | None = None,
           method: str = "rolling", **kwargs) -> pd.DataFrame:  # fmt: skip
    """Score every segment of Usage cost. Returns all scored days (flag in `is_anomaly`)."""
    if "charge_category" in daily_cost.columns:
        daily_cost = daily_cost[daily_cost["charge_category"] == "Usage"]
    series = daily_cost.groupby(["charge_date", by])["cost"].sum().unstack(by).fillna(0.0)
    scorer = score_series if method == "rolling" else score_series_residual
    frames = []
    for seg in series.columns:
        scored = scorer(series[seg], cfg=cfg, **kwargs)
        scored[by] = seg
        frames.append(scored.reset_index(names="charge_date"))
    out = pd.concat(frames, ignore_index=True)
    out["direction"] = np.where(out["deviation"] >= 0, "up", "down")
    return out


def attribute_drivers(anomalies: pd.DataFrame, billing: pd.DataFrame) -> pd.DataFrame:
    """For each flagged service-day, the resource with the largest change vs its own
    same-weekday median over the previous 4 weeks (the likely root cause)."""
    if anomalies.empty:
        return anomalies.assign(
            driver_resource_id=pd.Series(dtype=str), driver_excess=pd.Series(dtype=float)
        )
    b = billing[billing["charge_category"] == "Usage"] if "charge_category" in billing else billing
    res_daily = b.groupby(["resource_id", "service_name", "charge_date"])["billed_cost"].sum()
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
        change = sub[day] - sub[window[1:]].median(axis=1)
        idx = change.abs().idxmax() if len(change) else None
        drivers.append((idx, float(change[idx]) if idx is not None else np.nan))
    out = anomalies.copy()
    out["driver_resource_id"] = [d[0] for d in drivers]
    out["driver_excess"] = [d[1] for d in drivers]
    return out

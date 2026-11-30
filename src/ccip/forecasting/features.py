"""Leakage-safe feature engineering for daily cost forecasting.

Every feature for day t is computed only from observations strictly before t
(lags >= 1, rolling windows shifted by one day) or from the calendar, which is known
in advance. tests/test_features.py checks this property explicitly.

Target transform: trees cannot extrapolate beyond the range seen in training, which is a
problem for a growing cost series. The model therefore predicts the *ratio* of the day's
cost to its trailing 28-day level, and the level is re-applied afterwards.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LAGS = (1, 2, 7, 14, 21, 28)
LEVEL_WINDOW = 28


def calendar_features(dates: pd.DatetimeIndex) -> pd.DataFrame:
    dates = pd.DatetimeIndex(dates)
    days_to_month_end = (dates.days_in_month - dates.day).to_numpy()
    return pd.DataFrame(
        {
            "dow": dates.dayofweek,
            "is_weekend": (dates.dayofweek >= 5).astype(int),
            "day_of_month": dates.day,
            "days_to_month_end": days_to_month_end,
            "is_month_end_window": (days_to_month_end <= 2).astype(int),
            "month": dates.month,
            "doy_sin": np.sin(2 * np.pi * dates.dayofyear / 365.25),
            "doy_cos": np.cos(2 * np.pi * dates.dayofyear / 365.25),
        },
        index=dates,
    )


def lag_features(y: pd.Series) -> pd.DataFrame:
    """Lag/rolling features scaled by the trailing level (all shifted >= 1 day)."""
    level = y.shift(1).rolling(LEVEL_WINDOW, min_periods=LEVEL_WINDOW).mean()
    safe_level = level.where(level > 1e-9)
    feats = {f"lag_{k}_ratio": y.shift(k) / safe_level for k in LAGS}
    feats["roll7_ratio"] = y.shift(1).rolling(7).mean() / safe_level
    feats["level_change_28"] = safe_level / safe_level.shift(LEVEL_WINDOW)
    out = pd.DataFrame(feats, index=y.index)
    out["level"] = level
    return out


def make_supervised(y: pd.Series) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return (X, target_ratio, level) for rows with complete history."""
    lf = lag_features(y)
    X = pd.concat([lf.drop(columns="level"), calendar_features(y.index)], axis=1)
    target = y / lf["level"]
    mask = X.notna().all(axis=1) & target.notna() & np.isfinite(target)
    return X[mask], target[mask], lf["level"][mask]


def feature_row(history: pd.Series, date: pd.Timestamp) -> tuple[pd.DataFrame, float]:
    """Features for a single future `date` given history up to the day before."""
    extended = pd.concat([history, pd.Series([np.nan], index=[date])])
    lf = lag_features(extended).iloc[[-1]]
    level = float(lf["level"].iloc[0])
    X = pd.concat([lf.drop(columns="level"), calendar_features(pd.DatetimeIndex([date]))], axis=1)
    return X, level

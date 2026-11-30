"""Rolling-origin backtesting, scoring, model selection and empirical intervals."""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
import pandas as pd

from ccip import config
from ccip.forecasting.metrics import all_metrics

ModelFactory = Callable[[], object]


def make_cutoffs(index: pd.DatetimeIndex, cfg: config.BacktestConfig) -> list[pd.Timestamp]:
    """Cutoffs (last training day) spaced `step_days` apart, newest first then sorted.

    The newest cutoff leaves exactly `horizon` days of test data; every fold keeps at
    least `min_train_days` of history so yearly patterns are visible.
    """
    last = index[-1] - pd.Timedelta(days=cfg.horizon)
    cutoffs = []
    for i in range(cfg.n_folds):
        c = last - pd.Timedelta(days=i * cfg.step_days)
        if (c - index[0]).days + 1 >= cfg.min_train_days:
            cutoffs.append(c)
    if not cutoffs:
        raise ValueError("Series too short for the requested backtest configuration")
    return sorted(cutoffs)


def rolling_backtest(
    y: pd.Series,
    factories: dict[str, ModelFactory],
    cfg: config.BacktestConfig | None = None,
    train_series_at: Callable[[pd.Timestamp], pd.Series] | None = None,
) -> pd.DataFrame:
    """Fit each model at every cutoff and forecast `horizon` days ahead.

    Returns one row per (model, cutoff, forecast day) with the actual value attached, plus fit
    and predict wall-clock time and, if the model provides them, its native interval bounds.
    Training data is strictly <= cutoff; test data strictly > cutoff. `train_series_at(cutoff)`
    can supply the series *as it was known at the cutoff* (e.g. without late-arriving records);
    by default the final series truncated at the cutoff is used.
    """
    cfg = cfg or config.SETTINGS.backtest
    rows = []
    for cutoff in make_cutoffs(y.index, cfg):
        train = train_series_at(cutoff) if train_series_at else y[y.index <= cutoff]
        train = train[train.index <= cutoff]
        test = y[(y.index > cutoff) & (y.index <= cutoff + pd.Timedelta(days=cfg.horizon))]
        for name, factory in factories.items():
            t0 = time.perf_counter()
            model = factory().fit(train)
            t1 = time.perf_counter()
            fc = model.predict(cfg.horizon)
            t2 = time.perf_counter()
            fc = fc.set_index("ds").reindex(test.index)
            frame = pd.DataFrame(
                {
                    "model": name,
                    "cutoff": cutoff,
                    "ds": test.index,
                    "h": np.arange(1, len(test) + 1),
                    "y": test.to_numpy(),
                    "yhat": fc["yhat"].to_numpy(),
                    "fit_seconds": t1 - t0,
                    "predict_seconds": t2 - t1,
                }
            )
            if "yhat_lower_native" in fc:
                frame["native_lower"] = fc["yhat_lower_native"].to_numpy()
                frame["native_upper"] = fc["yhat_upper_native"].to_numpy()
            rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def score(preds: pd.DataFrame, horizons: tuple[int, ...] = config.HORIZONS) -> pd.DataFrame:
    """Metrics per model and horizon, pooling days 1..H across all folds."""
    out = []
    for (model,), grp in preds.groupby(["model"]):
        for H in horizons:
            sub = grp[grp["h"] <= H]
            m = all_metrics(sub["y"], sub["yhat"])
            # error of the *total* spend over the horizon (what budget owners care about)
            totals = sub.groupby("cutoff")[["y", "yhat"]].sum()
            m["total_spend_ape"] = float(
                np.mean(np.abs(totals["yhat"] - totals["y"]) / totals["y"])
            )
            out.append({"model": model, "horizon": H, **m, "n_folds": sub["cutoff"].nunique()})
    return pd.DataFrame(out)


def select_best(scores: pd.DataFrame, metric: str = "wape") -> dict[int, str]:
    best = scores.loc[scores.groupby("horizon")[metric].idxmin()]
    return {int(r.horizon): str(r.model) for r in best.itertuples()}


def relative_error_quantiles(
    preds: pd.DataFrame, lower_q: float = 0.1, upper_q: float = 0.9, smooth: int = 3
) -> pd.DataFrame:
    """Empirical quantiles of relative error (y / yhat - 1) by forecast step h.

    Pooled over a +/- `smooth` day window around each h to stabilise estimates.
    Used to put model-agnostic 80% intervals around any point forecast.
    """
    preds = preds[preds["yhat"] > 0].assign(rel=lambda d: d["y"] / d["yhat"] - 1)
    rows = []
    for (model,), grp in preds.groupby(["model"]):
        max_h = int(grp["h"].max())
        for h in range(1, max_h + 1):
            window = grp[(grp["h"] >= h - smooth) & (grp["h"] <= h + smooth)]["rel"]
            rows.append(
                {
                    "model": model,
                    "h": h,
                    "q_lower": window.quantile(lower_q),
                    "q_upper": window.quantile(upper_q),
                }
            )
    return pd.DataFrame(rows, columns=["model", "h", "q_lower", "q_upper"])


def apply_intervals(forecast: pd.DataFrame, quantiles: pd.DataFrame, model: str) -> pd.DataFrame:
    q = quantiles[quantiles["model"] == model].set_index("h")
    h = np.arange(1, len(forecast) + 1)
    q = q.reindex(h, method="ffill")
    out = forecast.copy()
    out["yhat_lower"] = np.clip(out["yhat"].to_numpy() * (1 + q["q_lower"].to_numpy()), 0, None)
    out["yhat_upper"] = out["yhat"].to_numpy() * (1 + q["q_upper"].to_numpy())
    return out

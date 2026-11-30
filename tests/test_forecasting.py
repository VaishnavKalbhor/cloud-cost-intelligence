import numpy as np
import pandas as pd
import pytest

from ccip import config
from ccip.forecasting import backtest, features, metrics, models


def test_metrics_known_values():
    y, yhat = np.array([100.0, 200.0]), np.array([110.0, 180.0])
    assert metrics.mae(y, yhat) == 15
    assert np.isclose(metrics.rmse(y, yhat), np.sqrt((100 + 400) / 2))
    assert np.isclose(metrics.wape(y, yhat), 30 / 300)
    assert np.isclose(metrics.bias(y, yhat), -10 / 300)  # under-forecast overall
    assert np.isclose(metrics.cumulative_ape(y, yhat), 10 / 300)  # errors partly cancel
    for f in (metrics.wape, metrics.bias, metrics.cumulative_ape):
        assert np.isnan(f(np.zeros(3), np.ones(3)))  # zero denominator -> NaN, not inf


def test_features_do_not_leak_future(weekly_series):
    """Changing y[t] must not change any feature row at t or before."""
    X1, _, _ = features.make_supervised(weekly_series)
    tampered = weekly_series.copy()
    t = weekly_series.index[300]
    tampered.loc[t] *= 10
    X2, _, _ = features.make_supervised(tampered)
    upto = X1.index <= t
    pd.testing.assert_frame_equal(X1[upto], X2[upto])
    assert not X1.loc[X1.index > t].equals(X2.loc[X2.index > t])


@pytest.mark.parametrize("name", ["seasonal_naive", "xgboost", "prophet"])
def test_forecast_unchanged_when_future_changes(name, weekly_series):
    """Leakage regression test: a forecast made at cutoff t must not depend on any value
    after t. We forecast from the same cutoff using a series whose future part is replaced
    by garbage; the forecasts must be identical."""
    if name == "prophet" and not models.prophet_available():
        pytest.skip("prophet not installed")
    cutoff = weekly_series.index[400]
    params = {"n_estimators": 60} if name == "xgboost" else {}
    tampered = weekly_series.copy()
    tampered[tampered.index > cutoff] = 1e6
    a = models.build(name, **params).fit(weekly_series[weekly_series.index <= cutoff]).predict(60)
    b = models.build(name, **params).fit(tampered[tampered.index <= cutoff]).predict(60)
    # point forecasts must be identical (Prophet's native intervals are Monte-Carlo sampled and
    # differ run to run even on identical input, so they are not compared here)
    pd.testing.assert_frame_equal(a[["ds", "yhat"]], b[["ds", "yhat"]])
    # and the backtest itself only hands models data up to the cutoff
    cfg = config.BacktestConfig(n_folds=1, step_days=30, horizon=60, min_train_days=300)
    p1 = backtest.rolling_backtest(
        weekly_series.iloc[:461], {name: lambda: models.build(name, **params)}, cfg
    )
    p2 = backtest.rolling_backtest(
        tampered.iloc[:461], {name: lambda: models.build(name, **params)}, cfg
    )
    assert np.allclose(p1["yhat"], p2["yhat"])


def test_seasonal_naive_long_horizon_repeats_last_week(weekly_series):
    fc = models.SeasonalNaive().fit(weekly_series).predict(90)
    last_week = weekly_series.iloc[-7:].to_numpy()
    assert np.allclose(fc["yhat"].to_numpy(), np.resize(last_week, 90))
    assert fc["ds"].iloc[0] == weekly_series.index[-1] + pd.Timedelta(days=1)
    # weekday alignment: forecast for a Monday equals the last observed Monday
    mondays = fc[fc["ds"].dt.dayofweek == 0]["yhat"]
    assert np.allclose(mondays, weekly_series[weekly_series.index.dayofweek == 0].iloc[-1])


def test_xgboost_forecast_shape_and_accuracy(weekly_series):
    train, test = weekly_series.iloc[:-30], weekly_series.iloc[-30:]
    fc = models.XGBoostModel(n_estimators=150).fit(train).predict(30)
    assert len(fc) == 30 and (fc["yhat"] >= 0).all()
    assert metrics.wape(test, fc["yhat"]) < 0.08


@pytest.mark.skipif(not models.prophet_available(), reason="prophet not installed")
def test_prophet_forecast_and_native_interval(weekly_series):
    train, test = weekly_series.iloc[:-30], weekly_series.iloc[-30:]
    fc = models.ProphetModel().fit(train).predict(30)
    assert metrics.wape(test, fc["yhat"]) < 0.05
    assert (fc["yhat_lower_native"] <= fc["yhat"]).all() and (
        fc["yhat"] <= fc["yhat_upper_native"]
    ).all()


def test_cutoffs_and_no_overlap(weekly_series):
    cfg = config.BacktestConfig(n_folds=3, step_days=30, horizon=30, min_train_days=200)
    cutoffs = backtest.make_cutoffs(weekly_series.index, cfg)
    assert len(cutoffs) == 3 and cutoffs == sorted(cutoffs)
    assert cutoffs[-1] == weekly_series.index[-1] - pd.Timedelta(days=30)
    preds = backtest.rolling_backtest(weekly_series, {"naive": models.SeasonalNaive}, cfg)
    assert (preds["ds"] > preds["cutoff"]).all()
    assert preds.groupby("cutoff")["h"].max().eq(30).all()
    assert {"fit_seconds", "predict_seconds"} <= set(preds.columns)


def test_backtest_uses_as_known_series(weekly_series):
    """train_series_at lets the backtest train on data as known at the cutoff (late records)."""
    cfg = config.BacktestConfig(n_folds=1, step_days=30, horizon=14, min_train_days=200)
    seen = {}

    def known(c):
        s = weekly_series[weekly_series.index <= c].copy()
        s.iloc[-1] = 0.0  # pretend the last day is not fully billed yet
        seen[c] = s
        return s

    preds = backtest.rolling_backtest(
        weekly_series, {"naive": models.SeasonalNaive}, cfg, train_series_at=known
    )
    c = next(iter(seen))
    assert preds.loc[preds["h"] == 7, "yhat"].iloc[0] == 0.0  # naive repeats the incomplete day
    assert (
        preds["y"] == weekly_series[weekly_series.index > c].iloc[:14].to_numpy()
    ).all()  # truth = final data


def test_empirical_intervals_from_earlier_folds(weekly_series):
    cfg = config.BacktestConfig(n_folds=3, step_days=30, horizon=30, min_train_days=200)
    preds = backtest.rolling_backtest(weekly_series, {"naive": models.SeasonalNaive}, cfg)
    q = backtest.relative_error_quantiles(preds)
    fc = backtest.apply_intervals(models.SeasonalNaive().fit(weekly_series).predict(30), q, "naive")
    assert (fc["yhat_lower"] <= fc["yhat_upper"]).all()
    assert (q["q_upper"] > 0).all()  # naive under-forecasts a growing series


def test_quantiles_of_all_zero_segment_are_empty_not_crash():
    """Regression: a sparse segment (zero forecasts) produced a column-less frame -> KeyError."""
    preds = pd.DataFrame({"model": "m", "h": [1, 2], "y": [0.0, 5.0], "yhat": [0.0, 0.0]})
    q = backtest.relative_error_quantiles(preds)
    assert q.empty and list(q.columns) == ["model", "h", "q_lower", "q_upper"]

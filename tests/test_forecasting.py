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
    assert np.isnan(metrics.wape(np.zeros(2), np.ones(2)))


def test_features_do_not_leak_future(weekly_series):
    """Changing y[t] must not change any feature row at t or before."""
    X1, _, _ = features.make_supervised(weekly_series)
    tampered = weekly_series.copy()
    t = weekly_series.index[300]
    tampered.loc[t] *= 10
    X2, _, _ = features.make_supervised(tampered)
    upto = X1.index <= t
    pd.testing.assert_frame_equal(X1[upto], X2[upto])
    assert not X1.loc[X1.index > t].equals(X2.loc[X2.index > t])  # but later rows do change


def test_seasonal_naive_repeats_last_week(weekly_series):
    fc = models.SeasonalNaive().fit(weekly_series).predict(14)
    last_week = weekly_series.iloc[-7:].to_numpy()
    assert np.allclose(fc["yhat"].to_numpy(), np.tile(last_week, 2))
    assert fc["ds"].iloc[0] == weekly_series.index[-1] + pd.Timedelta(days=1)


def test_xgboost_forecast_shape_and_accuracy(weekly_series):
    train, test = weekly_series.iloc[:-30], weekly_series.iloc[-30:]
    fc = models.XGBoostModel(n_estimators=150).fit(train).predict(30)
    assert len(fc) == 30 and (fc["yhat"] >= 0).all()
    assert metrics.wape(test, fc["yhat"]) < 0.08


@pytest.mark.skipif(not models.prophet_available(), reason="prophet not installed")
def test_prophet_forecast(weekly_series):
    train, test = weekly_series.iloc[:-30], weekly_series.iloc[-30:]
    fc = models.ProphetModel().fit(train).predict(30)
    assert metrics.wape(test, fc["yhat"]) < 0.05


def test_cutoffs_and_no_overlap(weekly_series):
    cfg = config.BacktestConfig(n_folds=3, step_days=30, horizon=30, min_train_days=200)
    cutoffs = backtest.make_cutoffs(weekly_series.index, cfg)
    assert len(cutoffs) == 3 and cutoffs == sorted(cutoffs)
    assert cutoffs[-1] == weekly_series.index[-1] - pd.Timedelta(days=30)
    preds = backtest.rolling_backtest(weekly_series, {"naive": models.SeasonalNaive}, cfg)
    assert (preds["ds"] > preds["cutoff"]).all()
    assert preds.groupby("cutoff")["h"].max().eq(30).all()
    scores = backtest.score(preds, horizons=(7, 30))
    assert set(scores["horizon"]) == {7, 30}
    assert backtest.select_best(scores) == {7: "naive", 30: "naive"}


def test_cutoffs_require_enough_history(weekly_series):
    cfg = config.BacktestConfig(n_folds=3, horizon=30, min_train_days=10_000)
    with pytest.raises(ValueError):
        backtest.make_cutoffs(weekly_series.index, cfg)


def test_empirical_intervals_bracket_forecast(weekly_series):
    cfg = config.BacktestConfig(n_folds=3, step_days=30, horizon=30, min_train_days=200)
    preds = backtest.rolling_backtest(weekly_series, {"naive": models.SeasonalNaive}, cfg)
    q = backtest.relative_error_quantiles(preds)
    fc = backtest.apply_intervals(models.SeasonalNaive().fit(weekly_series).predict(30), q, "naive")
    assert (fc["yhat_lower"] <= fc["yhat_upper"]).all()
    # the naive model under-forecasts a growing series; empirical intervals capture that bias
    assert (q["q_upper"] > 0).all()
    assert (fc["yhat_upper"] > fc["yhat"]).all()

"""Forecasting models sharing one interface: fit(series) -> predict(horizon)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ccip import config
from ccip.forecasting.features import calendar_features, feature_row, make_supervised


def _future_index(y: pd.Series, horizon: int) -> pd.DatetimeIndex:
    return pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")


@dataclass
class SeasonalNaive:
    """Baseline: next week looks exactly like the last observed week."""

    season_length: int = config.SEASON_LENGTH
    name: str = "seasonal_naive"
    _y: pd.Series | None = field(default=None, repr=False)

    def fit(self, y: pd.Series) -> SeasonalNaive:
        self._y = y.astype(float)
        return self

    def predict(self, horizon: int) -> pd.DataFrame:
        assert self._y is not None, "fit() first"
        last_season = self._y.iloc[-self.season_length :].to_numpy()
        yhat = np.resize(last_season, horizon)
        return pd.DataFrame({"ds": _future_index(self._y, horizon), "yhat": yhat})

    def params(self) -> dict:
        return {"season_length": self.season_length}


@dataclass
class ProphetModel:
    """Prophet with weekly seasonality, piecewise-linear trend and a month-end calendar regressor."""

    changepoint_prior_scale: float = 0.05
    seasonality_prior_scale: float = 10.0
    seasonality_mode: str = "multiplicative"
    name: str = "prophet"
    _model: object | None = field(default=None, repr=False)
    _y: pd.Series | None = field(default=None, repr=False)

    def _frame(self, ds: pd.DatetimeIndex) -> pd.DataFrame:
        cal = calendar_features(ds)
        return pd.DataFrame({"ds": ds, "month_end": cal["is_month_end_window"].to_numpy()})

    def fit(self, y: pd.Series) -> ProphetModel:
        from prophet import Prophet

        logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
        logging.getLogger("prophet").setLevel(logging.WARNING)
        self._y = y.astype(float)
        m = Prophet(
            weekly_seasonality=True,
            # Off by design: with <= 2 years of history Prophet cannot separate yearly
            # seasonality from trend (it warns about this) and backtests got worse with it on.
            yearly_seasonality=False,
            daily_seasonality=False,
            changepoint_prior_scale=self.changepoint_prior_scale,
            seasonality_prior_scale=self.seasonality_prior_scale,
            seasonality_mode=self.seasonality_mode,
            interval_width=0.8,
        )
        m.add_regressor("month_end", mode=self.seasonality_mode)
        df = self._frame(pd.DatetimeIndex(y.index))
        df["y"] = y.to_numpy()
        m.fit(df)
        self._model = m
        return self

    def predict(self, horizon: int) -> pd.DataFrame:
        assert self._model is not None and self._y is not None, "fit() first"
        fut = self._frame(_future_index(self._y, horizon))
        fc = self._model.predict(fut)
        return pd.DataFrame(
            {
                "ds": fut["ds"].to_numpy(),
                "yhat": np.clip(fc["yhat"].to_numpy(), 0, None),
                "yhat_lower_native": np.clip(fc["yhat_lower"].to_numpy(), 0, None),
                "yhat_upper_native": fc["yhat_upper"].to_numpy(),
            }
        )

    def params(self) -> dict:
        return {
            "changepoint_prior_scale": self.changepoint_prior_scale,
            "seasonality_prior_scale": self.seasonality_prior_scale,
            "seasonality_mode": self.seasonality_mode,
        }


@dataclass
class XGBoostModel:
    """Gradient-boosted trees on lag ratios + calendar features, forecast recursively."""

    n_estimators: int = 400
    max_depth: int = 4
    learning_rate: float = 0.05
    subsample: float = 0.9
    colsample_bytree: float = 0.9
    random_state: int = config.SETTINGS.random_seed
    name: str = "xgboost"
    _model: object | None = field(default=None, repr=False)
    _y: pd.Series | None = field(default=None, repr=False)
    _columns: list[str] | None = field(default=None, repr=False)

    def fit(self, y: pd.Series) -> XGBoostModel:
        from xgboost import XGBRegressor

        self._y = y.astype(float)
        X, target, _ = make_supervised(self._y)
        self._columns = list(X.columns)
        self._model = XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            random_state=self.random_state,
            objective="reg:squarederror",
            n_jobs=2,
        )
        self._model.fit(X, target)
        return self

    def predict(self, horizon: int) -> pd.DataFrame:
        assert self._model is not None and self._y is not None, "fit() first"
        history = self._y.copy()
        preds = []
        for ds in _future_index(self._y, horizon):
            X, level = feature_row(history, ds)
            ratio = float(self._model.predict(X[self._columns])[0])
            value = max(ratio * level, 0.0)
            preds.append(value)
            history.loc[ds] = value  # recursive: prediction feeds the next step's lags
        return pd.DataFrame({"ds": _future_index(self._y, horizon), "yhat": preds})

    def feature_importance(self) -> pd.Series:
        assert self._model is not None
        return pd.Series(self._model.feature_importances_, index=self._columns).sort_values(
            ascending=False
        )

    def params(self) -> dict:
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
        }


MODEL_CLASSES = {"seasonal_naive": SeasonalNaive, "prophet": ProphetModel, "xgboost": XGBoostModel}


def build(name: str, **params) -> SeasonalNaive | ProphetModel | XGBoostModel:
    return MODEL_CLASSES[name](**params)


def prophet_available() -> bool:
    try:
        import prophet  # noqa: F401
    except ImportError:
        return False
    return True

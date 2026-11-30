"""Forecast error metrics."""

from __future__ import annotations

import numpy as np


def mae(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(yhat))))


def rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(yhat)) ** 2)))


def wape(y: np.ndarray, yhat: np.ndarray) -> float:
    """Weighted absolute percentage error = sum|y - yhat| / sum|y|.

    Preferred over MAPE for cost data: robust to near-zero days and directly
    interpretable as "% of spend mis-forecast".
    """
    y, yhat = np.asarray(y, dtype=float), np.asarray(yhat, dtype=float)
    denom = np.sum(np.abs(y))
    if denom == 0:
        return float("nan")
    return float(np.sum(np.abs(y - yhat)) / denom)


def all_metrics(y: np.ndarray, yhat: np.ndarray) -> dict[str, float]:
    return {"mae": mae(y, yhat), "rmse": rmse(y, yhat), "wape": wape(y, yhat)}

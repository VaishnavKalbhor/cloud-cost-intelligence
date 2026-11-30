"""Forecast error metrics.

All percentage-type metrics divide by sum(|y|). When that denominator is ~0 (e.g. a service
with no spend in the window) they return NaN rather than an infinite or misleading value.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-9


def _arr(y, yhat) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(y, dtype=float), np.asarray(yhat, dtype=float)


def mae(y, yhat) -> float:
    y, yhat = _arr(y, yhat)
    return float(np.mean(np.abs(y - yhat)))


def rmse(y, yhat) -> float:
    y, yhat = _arr(y, yhat)
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def wape(y, yhat) -> float:
    """Weighted absolute percentage error = sum|y - yhat| / sum|y| (daily accuracy)."""
    y, yhat = _arr(y, yhat)
    denom = np.sum(np.abs(y))
    return float("nan") if denom < EPS else float(np.sum(np.abs(y - yhat)) / denom)


def bias(y, yhat) -> float:
    """Signed: sum(yhat - y) / sum|y|. Positive = over-forecast."""
    y, yhat = _arr(y, yhat)
    denom = np.sum(np.abs(y))
    return float("nan") if denom < EPS else float(np.sum(yhat - y) / denom)


def cumulative_ape(y, yhat) -> float:
    """|sum(yhat) - sum(y)| / |sum(y)|: error of the total spend over the window (budgeting view).
    Daily errors of opposite sign cancel here, unlike WAPE."""
    y, yhat = _arr(y, yhat)
    denom = abs(np.sum(y))
    return float("nan") if denom < EPS else float(abs(np.sum(yhat) - np.sum(y)) / denom)


def all_metrics(y, yhat) -> dict[str, float]:
    return {"mae": mae(y, yhat), "rmse": rmse(y, yhat), "wape": wape(y, yhat), "bias": bias(y, yhat),
            "cumulative_ape": cumulative_ape(y, yhat)}  # fmt: skip

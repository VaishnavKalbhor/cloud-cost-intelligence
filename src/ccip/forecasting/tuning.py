"""Modest hyperparameter tuning on a validation window that ends before the first backtest
cutoff, so backtest/test folds never influence the chosen parameters."""

from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd

from ccip import config, tracking
from ccip.forecasting import backtest, models
from ccip.forecasting.metrics import all_metrics


def tune(
    y: pd.Series, model_names: list[str], cfg: config.BacktestConfig, grids: dict
) -> tuple[dict, pd.DataFrame]:
    first_cutoff = backtest.make_cutoffs(y.index, cfg)[0]
    val_end = first_cutoff
    train = y[y.index <= val_end - pd.Timedelta(days=cfg.horizon)]
    valid = y[(y.index > train.index[-1]) & (y.index <= val_end)]
    rows, best = [], {}
    for name in model_names:
        grid = grids.get(name, {})
        combos = [dict(zip(grid, v, strict=True)) for v in itertools.product(*grid.values())] or [
            {}
        ]
        for params in combos:
            fc = models.build(name, **params).fit(train).predict(len(valid))
            scores = {
                f"wape_{h}": all_metrics(valid.iloc[:h], fc["yhat"].iloc[:h])["wape"]
                for h in config.HORIZONS
            }
            objective = float(np.mean(list(scores.values())))
            rows.append(
                {"model": name, "params": json.dumps(params), **scores, "objective": objective}
            )
            with tracking.run(f"tune-{name}", nested=True, tags={"stage": "tuning"}):
                tracking.log_params({"model": name, **params})
                tracking.log_metrics({**scores, "objective": objective})
        table = pd.DataFrame([r for r in rows if r["model"] == name])
        best[name] = json.loads(table.loc[table["objective"].idxmin(), "params"])
    return best, pd.DataFrame(rows)

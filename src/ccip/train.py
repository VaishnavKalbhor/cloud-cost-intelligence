"""End-to-end ML workflow on the Gold layer.

1. Hyperparameter tuning on a validation window that ends *before* the first backtest
   cutoff (so test folds never influence tuning).
2. Rolling-origin backtest of all models -> MAE / RMSE / WAPE at 7, 30 and 90 days.
3. Model selection per horizon + empirical 80% intervals from backtest residuals.
4. Final forecasts: company total (every model) and per service / department
   (best 30-day model, with its own segment-level backtest for interval calibration).
5. Anomaly detection (+ evaluation against injected labels when available).
6. Budget outlook per department.

Everything is logged to MLflow and written to data/processed + reports/.
"""

from __future__ import annotations

import itertools
import json
import logging
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from ccip import budget, config, tracking
from ccip.anomaly import detector
from ccip.forecasting import backtest, models
from ccip.forecasting.metrics import all_metrics
from ccip.io import read_table, write_table

log = logging.getLogger("ccip.train")

GRIDS = {
    "xgboost": {"max_depth": [3, 4, 6], "learning_rate": [0.03, 0.08], "n_estimators": [300, 600]},
    "prophet": {
        "changepoint_prior_scale": [0.01, 0.05, 0.2],
        "seasonality_prior_scale": [1.0, 10.0],
    },
    "seasonal_naive": {},
}
QUICK_GRIDS = {
    "xgboost": {"max_depth": [3], "learning_rate": [0.08], "n_estimators": [100]},
    "prophet": {"changepoint_prior_scale": [0.05]},
    "seasonal_naive": {},
}


def _series(df: pd.DataFrame, date_col: str = "charge_date", value_col: str = "cost") -> pd.Series:
    s = df.groupby(date_col)[value_col].sum().sort_index()
    s.index = pd.DatetimeIndex(s.index)
    s = s.asfreq("D").fillna(0.0)
    nonzero = np.flatnonzero(s.to_numpy() > 0)
    return s.iloc[nonzero[0] :] if len(nonzero) else s  # trim pre-launch zeros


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


def _factory(name: str, params: dict):
    return lambda: models.build(name, **params)


def forecast_with_intervals(
    y: pd.Series, name: str, params: dict, quantiles: pd.DataFrame, horizon: int
) -> pd.DataFrame:
    fc = models.build(name, **params).fit(y).predict(horizon)[["ds", "yhat"]]
    return backtest.apply_intervals(fc, quantiles, name)


def run_training(
    processed_dir: Path = config.PROCESSED_DIR,
    reports_dir: Path = config.REPORTS_DIR,
    raw_dir: Path = config.RAW_DIR,
    quick: bool = False,
) -> dict:
    t0 = time.time()
    processed_dir, reports_dir, raw_dir = Path(processed_dir), Path(reports_dir), Path(raw_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    cfg = config.SETTINGS.backtest
    if quick:
        cfg = replace(cfg, n_folds=2)
    grids = QUICK_GRIDS if quick else GRIDS

    daily_total = read_table("gold_daily_total", processed_dir)
    daily_cost = read_table("gold_daily_cost", processed_dir)
    billing = read_table("silver_billing", processed_dir)
    budgets = read_table("silver_budgets", processed_dir)
    y = _series(daily_total)

    model_names = ["seasonal_naive", "xgboost"] + (
        ["prophet"] if models.prophet_available() else []
    )
    tracking.setup()
    with tracking.run("training-pipeline", tags={"quick": str(quick)}):
        tracking.log_params({"train_start": y.index[0].date(), "train_end": y.index[-1].date(),
                             "n_days": len(y), "n_folds": cfg.n_folds, "models": ",".join(model_names)})  # fmt: skip

        # 1) tuning
        best_params, tuning_table = tune(y, model_names, cfg, grids)
        tracking.log_dict(best_params, "best_params.json")

        # 2) backtest
        factories = {n: _factory(n, best_params[n]) for n in model_names}
        preds = backtest.rolling_backtest(y, factories, cfg)
        scores = backtest.score(preds)
        selection = backtest.select_best(scores)
        for r in scores.itertuples():
            tracking.log_metrics(
                {f"{r.model}_{m}_{r.horizon}d": getattr(r, m) for m in ("mae", "rmse", "wape")}
            )
        tracking.log_dict({str(k): v for k, v in selection.items()}, "model_selection.json")
        quantiles = backtest.relative_error_quantiles(preds)

        # 3) final company-level forecasts (all models, for comparison)
        frames = []
        for n in model_names:
            fc = forecast_with_intervals(y, n, best_params[n], quantiles, config.MAX_HORIZON)
            frames.append(fc.assign(segment_type="total", segment="All", model=n))
        importance = models.build("xgboost", **best_params["xgboost"]).fit(y).feature_importance()

        # 4) segment forecasts with the best 30-day model
        seg_model = selection[30]
        seg_cfg = replace(cfg, n_folds=min(cfg.n_folds, 3))
        seg_metrics = []
        for seg_type, col in (("service", "service_name"), ("department", "department")):
            for seg, grp in daily_cost.groupby(col):
                ys = _series(grp)
                if len(ys) < seg_cfg.min_train_days + seg_cfg.horizon:
                    # too short to backtest -> borrow total-level interval calibration
                    q = quantiles
                else:
                    seg_preds = backtest.rolling_backtest(
                        ys, {seg_model: _factory(seg_model, best_params[seg_model])}, seg_cfg
                    )
                    q = backtest.relative_error_quantiles(seg_preds)
                    for r in backtest.score(seg_preds).itertuples():
                        seg_metrics.append({"segment_type": seg_type, "segment": seg, "model": seg_model,
                                            "horizon": r.horizon, "wape": r.wape, "mae": r.mae})  # fmt: skip
                fc = forecast_with_intervals(
                    ys, seg_model, best_params[seg_model], q, config.MAX_HORIZON
                )
                frames.append(fc.assign(segment_type=seg_type, segment=seg, model=seg_model))
        forecasts = pd.concat(frames, ignore_index=True)[
            ["segment_type", "segment", "model", "ds", "yhat", "yhat_lower", "yhat_upper"]
        ]

        # 5) anomalies
        scored = detector.detect(daily_cost)
        flagged = detector.attribute_drivers(
            scored[scored["is_anomaly"]].reset_index(drop=True), billing
        )
        anomaly_eval = None
        labels_path = raw_dir / config.RAW_ANOMALY_LABELS
        if labels_path.exists():
            labels = pd.read_csv(labels_path, parse_dates=["start_date", "end_date"])
            anomaly_eval = detector.evaluate(flagged, labels)
            sweep = []
            for z, m in itertools.product((3.0, 4.0, 6.0, 10.0), (25.0, 50.0, 100.0)):
                sub = scored[detector.flag(scored, z, m)]
                sweep.append(
                    {"z_threshold": z, "min_abs_deviation": m, **detector.evaluate(sub, labels)}
                )
            anomaly_eval["threshold_sweep"] = sweep
            tracking.log_metrics(
                {f"anomaly_{k}": v for k, v in anomaly_eval.items() if isinstance(v, (int, float))}
            )
            write_table(labels, "ml_anomaly_labels", processed_dir)

        # 6) budget outlook per department
        dept_fc = forecasts[forecasts["segment_type"] == "department"]
        outlook = budget.monthly_outlook(dept_fc, budgets)

        # ---- persist
        write_table(forecasts, "ml_forecasts", processed_dir)
        write_table(preds, "ml_backtest_predictions", processed_dir)
        write_table(scores, "ml_backtest_metrics", processed_dir)
        write_table(pd.DataFrame(seg_metrics), "ml_segment_metrics", processed_dir)
        write_table(tuning_table, "ml_tuning_results", processed_dir)
        write_table(scored, "ml_anomaly_scores", processed_dir)
        write_table(flagged, "ml_anomalies", processed_dir)
        write_table(outlook, "ml_budget_outlook", processed_dir)
        write_table(
            importance.rename_axis("feature").reset_index(name="importance"),
            "ml_feature_importance",
            processed_dir,
        )

        summary = {
            "data_window": [str(y.index[0].date()), str(y.index[-1].date())],
            "models": model_names,
            "best_params": best_params,
            "selected_model_per_horizon": {str(k): v for k, v in selection.items()},
            "backtest": scores.round(4).to_dict(orient="records"),
            "anomaly_evaluation": anomaly_eval,
            "runtime_seconds": round(time.time() - t0, 1),
        }
        (reports_dir / "model_selection.json").write_text(
            json.dumps(summary, indent=2, default=str)
        )
        _write_results_md(
            reports_dir / "results.md", summary, scores, pd.DataFrame(seg_metrics), outlook, flagged
        )
        tracking.log_artifact(reports_dir / "results.md")
    return summary


def _fmt_value(v: object) -> str:
    if isinstance(v, float):
        return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.4g}"
    return str(v)


def _fmt_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(_fmt_value(v) for v in row) + " |")
    return "\n".join(lines)


def _write_results_md(path: Path, summary: dict, scores: pd.DataFrame, seg: pd.DataFrame,
                      outlook: pd.DataFrame, flagged: pd.DataFrame) -> None:  # fmt: skip
    s = scores.copy()
    s["wape"] = (s["wape"] * 100).round(2).astype(str) + "%"
    s["total_spend_ape"] = (s["total_spend_ape"] * 100).round(2).astype(str) + "%"
    s = s.round({"mae": 1, "rmse": 1}).sort_values(["horizon", "model"])
    parts = [
        "# Results (auto-generated by `ccip train`)",
        f"Data window: **{summary['data_window'][0]} → {summary['data_window'][1]}** (synthetic, see README).",
        "## Backtest: company-level daily spend",
        "Rolling-origin backtest; metrics pool forecast days 1..H across folds. "
        "`total_spend_ape` = error of the summed spend over the horizon.",
        _fmt_table(s),
        "## Selected model per horizon (lowest WAPE)",
        "\n".join(
            f"- **{h} days**: `{m}`" for h, m in summary["selected_model_per_horizon"].items()
        ),
        "## Tuned hyperparameters",
        "```json\n" + json.dumps(summary["best_params"], indent=2) + "\n```",
    ]
    if not seg.empty:
        seg30 = seg[seg["horizon"] == 30].assign(
            wape=lambda d: (d["wape"] * 100).round(2).astype(str) + "%"
        )
        parts += [
            "## Segment-level 30-day WAPE",
            _fmt_table(seg30[["segment_type", "segment", "model", "wape"]]),
        ]
    ev = summary.get("anomaly_evaluation")
    if ev:
        parts += [
            "## Anomaly detection vs injected ground truth",
            f"- Events detected: **{ev['detected_events']}/{ev['labelled_events']}** (event recall {ev['event_recall']:.0%})",
            f"- Flagged days: {ev['flagged_days']} — precision {ev['precision']:.0%}, F1 {ev['f1']:.2f}",
            f"- Missed: {', '.join(ev['missed_events']) or 'none'}",
            "- Threshold sweep:",
            _fmt_table(
                pd.DataFrame(ev["threshold_sweep"])[
                    [
                        "z_threshold",
                        "min_abs_deviation",
                        "flagged_days",
                        "precision",
                        "event_recall",
                        "f1",
                    ]
                ]
            ),  # fmt: skip
        ]
    if not outlook.empty:
        o = outlook[
            [
                "segment",
                "month",
                "forecast_cost",
                "allocated_budget",
                "overrun_probability",
                "status",
            ]
        ].copy()
        o["month"] = o["month"].dt.strftime("%Y-%m")
        o = o.round({"forecast_cost": 0, "overrun_probability": 2})
        parts += ["## Budget outlook (department forecasts vs budget)", _fmt_table(o)]
    parts += [f"\n_Runtime: {summary['runtime_seconds']} s_"]
    path.write_text("\n\n".join(parts) + "\n", encoding="utf-8")

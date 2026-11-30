"""Forecasting experiment: 3 models x 5 scenarios x seeds x 6 rolling origins x 7/30/90 days.

For every (scenario, seed):
  generate data -> pandas Bronze/Silver/Gold -> company daily Usage cost
  -> tune each model on the 90-day window before the first cutoff (configs/experiments.yaml)
  -> rolling-origin backtest, training on data *as known at the cutoff* (late-arriving records
     excluded until their x_IngestionDate)

Seed-level metrics are averaged over folds; uncertainty is reported across independent seeds
(the 6 folds overlap and are not independent). Ground-truth event labels are never loaded.

Usage:
  python experiments/run_forecasting.py --seeds dev            # smoke run while developing
  python experiments/run_forecasting.py --freeze               # record config hash before final run
  python experiments/run_forecasting.py --seeds evaluation     # final held-out run (checks freeze)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
CFG_PATH = REPO / "configs" / "experiments.yaml"
OUT = REPO / "results" / "forecasting"
MODELS = ["seasonal_naive", "prophet", "xgboost"]
COLORS = {"prophet": "#257de0", "seasonal_naive": "#f47230", "xgboost": "#00b894"}


def config_hash() -> str:
    return hashlib.sha256(CFG_PATH.read_bytes()).hexdigest()


def run_series(scenario: str, seed: int) -> dict:
    os.environ["CCIP_DISABLE_MLFLOW"] = "1"
    from ccip import config
    from ccip.data.synthetic import generate
    from ccip.forecasting import backtest, models
    from ccip.forecasting.tuning import tune
    from ccip.pipeline import pandas_pipeline as pp

    cfg = yaml.safe_load(CFG_PATH.read_text())
    fcfg = cfg["forecasting"]
    t0 = time.time()
    ds = generate(seed=seed, scenario=scenario, **cfg["data_window"])
    tmp = REPO / ".cache" / f"{scenario}_{seed}"
    ds.write_csv(tmp / "raw", tmp / "labels")  # labels written aside, never read here
    silver, _ = pp.build_silver(pp.build_bronze(tmp / "raw"))
    b = silver["silver_billing"]
    usage = b[b["charge_category"] == "Usage"]
    y = usage.groupby("charge_date")["billed_cost"].sum().asfreq("D").fillna(0.0)

    avail = usage.assign(ing=usage["ingestion_date"].fillna(usage["charge_date"]))
    by_day_ing = avail.groupby(["charge_date", "ing"])["billed_cost"].sum().reset_index()

    def as_known_at(cutoff: pd.Timestamp) -> pd.Series:
        known = by_day_ing[by_day_ing["ing"] <= cutoff + pd.Timedelta(days=1)]
        s = (
            known.groupby("charge_date")["billed_cost"]
            .sum()
            .reindex(y.index[y.index <= cutoff])
            .fillna(0.0)
        )
        return s

    bcfg = replace(config.SETTINGS.backtest, **fcfg["backtest"])
    names = [m for m in MODELS if m != "prophet" or models.prophet_available()]
    best, tuning = tune(y, names, bcfg, fcfg["grids"])
    factories = {n: (lambda n=n: models.build(n, **best[n])) for n in names}
    preds = backtest.rolling_backtest(y, factories, bcfg, train_series_at=as_known_at)
    preds.insert(0, "seed", seed)
    preds.insert(0, "scenario", scenario)
    known_gap = {
        str(c.date()): float(y[y.index <= c].sum() - as_known_at(c).sum())
        for c in preds["cutoff"].unique()
    }
    return {"scenario": scenario, "seed": seed, "preds": preds, "best_params": best,
            "tuning": tuning.assign(scenario=scenario, seed=seed), "late_cost_missing_at_cutoff": known_gap,
            "seconds": time.time() - t0}  # fmt: skip


# ----------------------------------------------------------------------------- metrics
def fold_metrics(preds: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    from ccip.forecasting.metrics import all_metrics

    rows = []
    for (sc, seed, model, cutoff), g in preds.groupby(["scenario", "seed", "model", "cutoff"]):
        for H in horizons:
            sub = g[g["h"] <= H]
            rows.append({"scenario": sc, "seed": seed, "model": model, "cutoff": cutoff, "horizon": H,
                         **all_metrics(sub["y"], sub["yhat"]),
                         "fit_seconds": g["fit_seconds"].iloc[0], "predict_seconds": g["predict_seconds"].iloc[0]})  # fmt: skip
    return pd.DataFrame(rows)


def coverage(preds: pd.DataFrame, horizons: list[int], level: float) -> pd.DataFrame:
    """Empirical coverage of 80% intervals.
    native    = Prophet's own uncertainty interval
    empirical = quantiles of relative errors from *earlier* folds only (needs >= 2 earlier folds)"""
    from ccip.forecasting.backtest import apply_intervals, relative_error_quantiles

    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    rows = []
    for (sc, seed, model), g in preds.groupby(["scenario", "seed", "model"]):
        cutoffs = sorted(g["cutoff"].unique())
        for k, c in enumerate(cutoffs):
            fold = g[g["cutoff"] == c].sort_values("h")
            for H in horizons:
                sub = fold[fold["h"] <= H]
                if "native_lower" in sub and sub["native_lower"].notna().any():
                    inside = (sub["y"] >= sub["native_lower"]) & (sub["y"] <= sub["native_upper"])
                    rows.append({"scenario": sc, "seed": seed, "model": model, "method": "native", "horizon": H,
                                 "cutoff": c, "coverage": inside.mean(),
                                 "mean_width_pct": ((sub["native_upper"] - sub["native_lower"]) / sub["y"]).mean()})  # fmt: skip
            if k >= 2:
                q = relative_error_quantiles(g[g["cutoff"].isin(cutoffs[:k])], lo, hi)
                iv = apply_intervals(fold[["ds", "yhat"]].reset_index(drop=True), q, model)
                for H in horizons:
                    m = fold["h"].to_numpy() <= H
                    yv = fold["y"].to_numpy()[m]
                    inside = (yv >= iv["yhat_lower"].to_numpy()[m]) & (
                        yv <= iv["yhat_upper"].to_numpy()[m]
                    )
                    rows.append({"scenario": sc, "seed": seed, "model": model, "method": "empirical", "horizon": H,
                                 "cutoff": c, "coverage": inside.mean(),
                                 "mean_width_pct": ((iv["yhat_upper"].to_numpy()[m] - iv["yhat_lower"].to_numpy()[m]) / yv).mean()})  # fmt: skip
    return pd.DataFrame(rows)


def ci95(x: pd.Series) -> float:
    x = x.dropna()
    if len(x) < 2:
        return float("nan")
    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def summarise(fm: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics = ["wape", "mae", "rmse", "bias", "cumulative_ape", "fit_seconds", "predict_seconds"]
    seed_level = fm.groupby(["scenario", "model", "horizon", "seed"])[metrics].mean().reset_index()
    agg = seed_level.groupby(["scenario", "model", "horizon"])
    summary = agg[metrics].mean().add_suffix("_mean")
    summary = summary.join(agg[["wape", "bias", "cumulative_ape"]].std().add_suffix("_sd"))
    summary = summary.join(agg["wape"].apply(ci95).rename("wape_ci95"))
    summary = summary.join(agg["cumulative_ape"].apply(ci95).rename("cumulative_ape_ci95"))
    summary["n_seeds"] = agg.size()
    return seed_level, summary.reset_index()


def paired_wins(seed_level: pd.DataFrame) -> pd.DataFrame:
    """For each scenario/horizon: how many seeds each model has the lowest WAPE, and the
    per-seed WAPE difference of every model to the best-on-average model (mean, CI)."""
    rows = []
    for (sc, H), g in seed_level.groupby(["scenario", "horizon"]):
        piv = g.pivot(index="seed", columns="model", values="wape")
        winners = piv.idxmin(axis=1).value_counts()
        best = piv.mean().idxmin()
        for m in piv.columns:
            d = piv[m] - piv[best]
            rows.append({"scenario": sc, "horizon": H, "model": m, "seeds_won": int(winners.get(m, 0)),
                         "n_seeds": len(piv), "best_on_average": best, "wape_diff_vs_best_mean": d.mean(),
                         "wape_diff_vs_best_ci95": ci95(d)})  # fmt: skip
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- plots
def plots(preds: pd.DataFrame, fm: pd.DataFrame, summary: pd.DataFrame, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scenarios = list(dict.fromkeys(preds["scenario"]))
    # error vs horizon
    fig, axes = plt.subplots(1, len(scenarios), figsize=(3.2 * len(scenarios), 3.2), sharey=True)
    p = preds.assign(ape=lambda d: (d["y"] - d["yhat"]).abs() / d["y"].abs())
    for ax, sc in zip(np.atleast_1d(axes), scenarios, strict=True):
        for m in MODELS:
            s = (
                p[(p["scenario"] == sc) & (p["model"] == m)]
                .groupby("h")["ape"]
                .mean()
                .rolling(7, min_periods=1)
                .mean()
            )
            ax.plot(s.index, 100 * s.values, color=COLORS[m], lw=2, label=m)
        ax.set_title(sc, fontsize=9, loc="left")
        ax.set_xlabel("days ahead")
        ax.grid(alpha=0.2)
    np.atleast_1d(axes)[0].set_ylabel("mean abs. % error (7-day smoothed)")
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "error_vs_horizon.png", dpi=120)
    plt.close(fig)

    # WAPE with CI per scenario, one panel per horizon
    horizons = sorted(summary["horizon"].unique())
    fig, axes = plt.subplots(1, len(horizons), figsize=(5 * len(horizons), 3.6), sharey=False)
    for ax, H in zip(np.atleast_1d(axes), horizons, strict=True):
        x = np.arange(len(scenarios))
        for i, m in enumerate(MODELS):
            s = (
                summary[(summary["horizon"] == H) & (summary["model"] == m)]
                .set_index("scenario")
                .reindex(scenarios)
            )
            ax.bar(x + (i - 1) * 0.27, 100 * s["wape_mean"], 0.25, yerr=100 * s["wape_ci95"], color=COLORS[m],
                   label=m, capsize=3, error_kw={"elinewidth": 1})  # fmt: skip
        ax.set_xticks(x, [s.replace("_", "\n") for s in scenarios], fontsize=8)
        ax.set_title(f"{H}-day WAPE (mean ± 95% CI over seeds)", fontsize=9, loc="left")
        ax.grid(axis="y", alpha=0.2)
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "wape_by_scenario.png", dpi=120)
    plt.close(fig)

    # error distribution (fold level, 30 d)
    f30 = fm[fm["horizon"] == 30]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    pos, data, cols = [], [], []
    for i, sc in enumerate(scenarios):
        for j, m in enumerate(MODELS):
            data.append(100 * f30[(f30["scenario"] == sc) & (f30["model"] == m)]["wape"].to_numpy())
            pos.append(i * 4 + j)
            cols.append(COLORS[m])
    bp = ax.boxplot(data, positions=pos, widths=0.8, patch_artist=True, showfliers=True)
    for patch, c in zip(bp["boxes"], cols, strict=True):
        patch.set_facecolor(c)
        patch.set_alpha(0.7)
    ax.set_xticks([i * 4 + 1 for i in range(len(scenarios))], scenarios, fontsize=8)
    ax.set_ylabel("30-day WAPE per fold (%)")
    ax.set_title(
        "Distribution of fold-level 30-day WAPE (all seeds x 6 folds)", fontsize=9, loc="left"
    )
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "error_distribution.png", dpi=120)
    plt.close(fig)

    # actual vs forecast: one seed, last fold, per scenario
    seed0 = sorted(preds["seed"].unique())[0]
    fig, axes = plt.subplots(len(scenarios), 1, figsize=(10, 2.4 * len(scenarios)))
    for ax, sc in zip(np.atleast_1d(axes), scenarios, strict=True):
        g = preds[(preds["scenario"] == sc) & (preds["seed"] == seed0)]
        c = g["cutoff"].max()
        g = g[g["cutoff"] == c]
        a = g[g["model"] == MODELS[0]]
        ax.plot(a["ds"], a["y"], color="#4d4d4d", lw=1.6, label="actual")
        for m in MODELS:
            s = g[g["model"] == m]
            ax.plot(s["ds"], s["yhat"], color=COLORS[m], lw=1.4, label=m)
        ax.set_title(
            f"{sc}, seed {seed0}, cutoff {pd.Timestamp(c):%Y-%m-%d}: 90-day forecast vs actual",
            fontsize=9,
            loc="left",
        )
        ax.grid(alpha=0.2)
    np.atleast_1d(axes)[0].legend(fontsize=7, ncol=4)
    fig.tight_layout()
    fig.savefig(out / "actual_vs_forecast_examples.png", dpi=120)
    plt.close(fig)

    # worst folds (failure examples)
    worst = f30.sort_values("wape", ascending=False).head(4)
    fig, axes = plt.subplots(len(worst), 1, figsize=(10, 2.4 * len(worst)))
    for ax, r in zip(np.atleast_1d(axes), worst.itertuples(), strict=True):
        g = preds[
            (preds["scenario"] == r.scenario)
            & (preds["seed"] == r.seed)
            & (preds["cutoff"] == r.cutoff)
        ]
        a = g[g["model"] == r.model]
        ax.plot(a["ds"], a["y"], color="#4d4d4d", lw=1.6, label="actual")
        ax.plot(a["ds"], a["yhat"], color=COLORS[r.model], lw=1.6, label=r.model)
        ax.set_title(f"Failure: {r.model} on {r.scenario} seed {r.seed}, cutoff {pd.Timestamp(r.cutoff):%Y-%m-%d} "
                     f"(30-d WAPE {100 * r.wape:.1f}%)", fontsize=9, loc="left")  # fmt: skip
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "failure_examples.png", dpi=120)
    plt.close(fig)


def log_mlflow(seed_level: pd.DataFrame, best_params: list[dict], tag: str) -> int:
    os.environ.pop("CCIP_DISABLE_MLFLOW", None)
    from ccip import tracking

    tracking.setup("ccip-phase2-forecasting")
    n = 0
    params = {(b["scenario"], b["seed"]): b["best_params"] for b in best_params}
    for (sc, seed, model), g in seed_level.groupby(["scenario", "seed", "model"]):
        with tracking.run(f"{sc}-{seed}-{model}", tags={"seed_set": tag, "scenario": sc}):
            tracking.log_params(
                {"scenario": sc, "seed": seed, "model": model, **params[(sc, seed)][model]}
            )
            for r in g.itertuples():
                tracking.log_metrics({f"wape_{r.horizon}d": r.wape, f"bias_{r.horizon}d": r.bias,
                                      f"cumulative_ape_{r.horizon}d": r.cumulative_ape})  # fmt: skip
            tracking.log_metrics(
                {
                    "fit_seconds": g["fit_seconds"].mean(),
                    "predict_seconds": g["predict_seconds"].mean(),
                }
            )
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="dev", choices=["dev", "selection", "evaluation"])
    ap.add_argument("--scenarios", nargs="*")
    ap.add_argument("--freeze", action="store_true", help="record config hash + commit, then exit")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    cfg = yaml.safe_load(CFG_PATH.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    freeze_path = OUT / "freeze.json"
    if args.freeze:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=REPO
        ).stdout.strip()
        freeze_path.write_text(json.dumps({"config_sha256": config_hash(), "git_commit": commit,
                                           "frozen_at": pd.Timestamp.now(tz="UTC").isoformat()}, indent=2))  # fmt: skip
        print(freeze_path.read_text())
        return
    if args.seeds == "evaluation":
        frozen = json.loads(freeze_path.read_text()) if freeze_path.exists() else None
        if not frozen or frozen["config_sha256"] != config_hash():
            raise SystemExit(
                "Evaluation run refused: config not frozen or changed since freeze (run --freeze)."
            )
    out = OUT / args.seeds
    out.mkdir(parents=True, exist_ok=True)
    scenarios = args.scenarios or cfg["scenarios"]
    jobs = [(sc, seed) for sc in scenarios for seed in cfg["seeds"][args.seeds]]
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(run_series, *zip(*jobs, strict=True)):
            print(f"{r['scenario']:13s} seed {r['seed']}: {r['seconds']:.0f}s", flush=True)
            results.append(r)
    preds = pd.concat([r["preds"] for r in results], ignore_index=True)
    horizons = cfg["forecasting"]["horizons"]
    fm = fold_metrics(preds, horizons)
    seed_level, summary = summarise(fm)
    wins = paired_wins(seed_level)
    cov = coverage(preds, horizons, cfg["forecasting"]["interval_level"])
    cov_summary = (
        cov.groupby(["scenario", "model", "method", "horizon"])[["coverage", "mean_width_pct"]]
        .mean()
        .reset_index()
    )

    preds.to_parquet(out / "predictions.parquet", index=False)
    fm.to_csv(out / "fold_metrics.csv", index=False)
    seed_level.to_csv(out / "seed_metrics.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    wins.to_csv(out / "paired_comparison.csv", index=False)
    cov_summary.to_csv(out / "interval_coverage.csv", index=False)
    pd.concat([r["tuning"] for r in results]).to_csv(out / "tuning.csv", index=False)
    (out / "run_info.json").write_text(json.dumps({
        "seed_set": args.seeds, "seeds": cfg["seeds"][args.seeds], "scenarios": scenarios,
        "config_sha256": config_hash(), "runtime_seconds": round(time.time() - t0, 1),
        "best_params": [{"scenario": r["scenario"], "seed": r["seed"], "best_params": r["best_params"]} for r in results],
        "late_cost_missing_at_cutoff": {f"{r['scenario']}-{r['seed']}": r["late_cost_missing_at_cutoff"] for r in results},
    }, indent=2, default=str))  # fmt: skip
    plots(preds, fm, summary, out)
    n_runs = log_mlflow(
        seed_level,
        [
            {"scenario": r["scenario"], "seed": r["seed"], "best_params": r["best_params"]}
            for r in results
        ],
        args.seeds,
    )
    print(f"MLflow runs logged: {n_runs}")
    show = summary[summary["horizon"] == 30][
        ["scenario", "model", "wape_mean", "wape_ci95", "bias_mean", "cumulative_ape_mean"]
    ]
    print(show.round(4).to_string(index=False))
    print(f"total {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()

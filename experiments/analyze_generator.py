"""Statistical audit of the synthetic generator (all scenarios, analysis seeds) and comparison
with the only real daily cost series available (AWS rows of the FOCUS 1.0 sample, 30 days).

Outputs: results/generator_analysis/{summary.csv, summary.json, *.png}
Usage:   python experiments/analyze_generator.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from ccip.data.synthetic import generate  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "generator_analysis"
CFG = yaml.safe_load((REPO / "configs" / "experiments.yaml").read_text())
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def acf(x: np.ndarray, lag: int) -> float:
    x = x - x.mean()
    return float(np.sum(x[lag:] * x[:-lag]) / np.sum(x * x))


def decompose(y: pd.Series, window: int = 28) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Multiplicative: trend (centred MA), weekly profile, remainder (all ratios)."""
    trend = y.rolling(window, center=True, min_periods=window // 2).mean()
    detr = y / trend
    profile = detr.groupby(detr.index.dayofweek).mean()
    seasonal = pd.Series(profile.reindex(y.index.dayofweek).to_numpy(), index=y.index)
    remainder = detr / seasonal
    return trend, seasonal, remainder


def series_stats(y: pd.Series, window: int = 28) -> dict:
    _, seasonal, rem = decompose(y, window)
    detr = (rem * seasonal).dropna()
    r = rem.dropna()
    strength = max(0.0, 1 - np.var(np.log(r)) / np.var(np.log(detr)))
    q = y.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    return {
        "days": len(y),
        "mean": y.mean(), "median": y.median(), "std": y.std(), "cv": y.std() / y.mean(),
        "q05": q[0.05], "q95": q[0.95],
        "weekly_seasonal_strength": strength,
        "remainder_cv_pct": 100 * r.std(),
        "median_abs_daily_change_pct": 100 * y.pct_change().abs().median(),
        "acf_lag1": acf(y.to_numpy(), 1), "acf_lag7": acf(y.to_numpy(), 7),
        "remainder_acf_lag1": acf(np.log(r.to_numpy()), 1),
        "spike_days_pct": 100 * float((np.abs(np.log(r)) > 4 * 1.4826 * np.median(np.abs(np.log(r)))).mean()),
    }  # fmt: skip


def dataset_stats(ds) -> tuple[dict, pd.DataFrame]:
    b = ds.billing.copy()
    b["day"] = pd.to_datetime(b["ChargePeriodStart"].str.slice(0, 10))
    usage = b[b["ChargeCategory"] == "Usage"]
    y = usage.groupby("day")["BilledCost"].sum().asfreq("D").fillna(0.0)
    s = series_stats(y)
    monthly = y.resample("MS").sum()
    s["monthly_growth_last3_vs_first3"] = monthly.iloc[-3:].mean() / monthly.iloc[:3].mean()
    s["monthly_min"], s["monthly_max"] = monthly.min(), monthly.max()
    # services: are they copies of each other?
    svc = usage.groupby(["day", "ServiceName"])["BilledCost"].sum().unstack().fillna(0.0)
    svc = svc.loc[:, (svc > 0).mean() > 0.9]  # services present most of the time
    rems = pd.DataFrame({c: np.log(decompose(svc[c])[2]) for c in svc.columns}).dropna()
    corr_rem = rems.corr().to_numpy()[np.triu_indices(rems.shape[1], 1)]
    corr_raw = svc.pct_change().dropna().corr().to_numpy()[np.triu_indices(svc.shape[1], 1)]
    profiles = pd.DataFrame(
        {c: decompose(svc[c])[1].groupby(svc.index.dayofweek).first() for c in svc.columns}
    )
    s["service_remainder_corr_mean"] = float(np.mean(corr_rem))
    s["service_daily_change_corr_mean"] = float(np.mean(corr_raw))
    s["service_weekly_profile_spread"] = float(
        profiles.std(axis=1).mean()
    )  # 0 = identical weekly shapes
    shares = usage.groupby("ServiceName")["BilledCost"].sum() / usage["BilledCost"].sum()
    s["top_service"], s["top_service_share"] = shares.idxmax(), shares.max()
    res = usage.groupby("ResourceId")["BilledCost"].sum().sort_values(ascending=False)
    s["top10pct_resources_share"] = res.iloc[: max(1, len(res) // 10)].sum() / res.sum()
    s["raw_rows"] = len(b)
    s["exact_duplicate_rows"] = int(b.drop(columns=["day"]).duplicated().sum())
    s["missing_region_rows"] = int(b["RegionId"].isna().sum())
    s["currency_values"] = ",".join(sorted(b["BillingCurrency"].dropna().unique()))
    s["credit_rows"] = int((b["ChargeCategory"] == "Credit").sum())
    an = ds.anomaly_labels
    s["n_spending_anomalies"] = len(an)
    s["anomaly_mag_median"] = float(an["magnitude_per_day"].abs().median()) if len(an) else np.nan
    s["n_legitimate_changes"] = int((ds.events["category"] == "legitimate_change").sum())
    s["n_data_quality_events"] = int((ds.events["category"] == "data_quality").sum())
    return s, svc


def real_aws_series() -> pd.Series | None:
    p = REPO / "data" / "external" / "focus_full_daily.parquet"
    if not p.exists():
        return None
    d = pd.read_parquet(p)
    d = d[
        (d["ProviderName"] == "AWS")
        & (d["ChargeCategory"].str.lower() == "usage")
        & (d["day"] != "<null>")
    ]
    y = d.groupby("day")["BilledCost"].sum()
    y.index = pd.to_datetime(y.index)
    return y.asfreq("D")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, examples = [], {}
    for scenario in CFG["scenarios"]:
        for seed in CFG["seeds"]["analysis"]:
            ds = generate(seed=seed, scenario=scenario, **CFG["data_window"])
            s, svc = dataset_stats(ds)
            rows.append({"scenario": scenario, "seed": seed, **s})
            if seed == CFG["seeds"]["analysis"][0]:
                examples[scenario] = (ds, svc)
            print(scenario, seed, f"remainder CV {s['remainder_cv_pct']:.2f}%", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "summary_per_seed.csv", index=False)
    num = df.select_dtypes("number").drop(columns="seed")
    agg = num.groupby(df["scenario"]).agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.to_csv(OUT / "summary_by_scenario.csv")

    real = real_aws_series()
    comparison = {}
    if real is not None:
        comparison["real_aws_focus_sample_30d"] = series_stats(real, window=7)
        for scenario, (ds, _) in examples.items():
            b = ds.billing[ds.billing["ChargeCategory"] == "Usage"]
            y = (
                b.groupby(pd.to_datetime(b["ChargePeriodStart"].str.slice(0, 10)))["BilledCost"]
                .sum()
                .asfreq("D")
            )
            comparison[f"synthetic_{scenario}_last30d"] = series_stats(y.iloc[-30:], window=7)
        pd.DataFrame(comparison).T.to_csv(OUT / "real_vs_synthetic_30d.csv")
    (OUT / "summary.json").write_text(json.dumps({
        "by_scenario_mean": num.groupby(df["scenario"]).mean().round(4).to_dict(orient="index"),
        "real_vs_synthetic_30d": {k: {kk: round(float(vv), 4) for kk, vv in v.items()} for k, v in comparison.items()},
    }, indent=2))  # fmt: skip

    # ---- plots
    fig, axes = plt.subplots(len(examples), 1, figsize=(11, 2.3 * len(examples)), sharex=True)
    for ax, (scenario, (_ds, svc)) in zip(axes, examples.items(), strict=True):
        tot = svc.sum(axis=1)
        ax.plot(tot.index, tot.values, color="#4d4d4d", lw=0.8)
        ax.set_title(
            f"{scenario} (seed {CFG['seeds']['analysis'][0]}): daily Usage cost",
            fontsize=9,
            loc="left",
        )
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "daily_totals_by_scenario.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (scenario, (_, svc)) in enumerate(examples.items()):
        rem = np.log(decompose(svc.sum(axis=1))[2].dropna())
        ax.hist(
            rem * 100,
            bins=60,
            histtype="step",
            lw=1.5,
            color=COLORS[i],
            label=scenario,
            density=True,
        )
    if real is not None:
        rem = np.log(decompose(real, 7)[2].dropna())
        ax.hist(
            rem * 100,
            bins=15,
            histtype="step",
            lw=2,
            color="black",
            label="real AWS sample (30 d)",
            density=True,
        )
    ax.set_xlabel("remainder after trend & weekly pattern (%)")
    ax.set_ylabel("density")
    ax.set_xlim(-60, 60)
    ax.legend(fontsize=8)
    ax.set_title("How much is left unexplained by trend + weekly pattern?", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "remainder_distribution.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, scenario in zip(axes, ["reference", "B_variable"], strict=True):
        svc = examples[scenario][1]
        rems = pd.DataFrame(
            {
                c.replace("Amazon ", "").replace("AWS ", ""): np.log(decompose(svc[c])[2])
                for c in svc.columns
            }
        ).dropna()
        c = rems.corr()
        im = ax.imshow(c, vmin=-1, vmax=1, cmap="RdBu_r")
        ax.set_xticks(range(len(c)), c.columns, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(c)), c.columns, fontsize=8)
        ax.set_title(f"{scenario}: correlation of service remainders", fontsize=9, loc="left")
    fig.colorbar(im, ax=axes, shrink=0.8)
    fig.savefig(OUT / "service_remainder_correlation.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    if real is not None:
        fig, ax = plt.subplots(figsize=(9, 3.5))
        ax.plot(
            range(30),
            real.values / real.mean(),
            color="black",
            lw=2,
            label="real AWS (FOCUS sample, Sep 2024)",
        )
        for i, (scenario, (_, svc)) in enumerate(examples.items()):
            t = svc.sum(axis=1).iloc[-30:]
            ax.plot(
                range(30),
                t.values / t.mean(),
                color=COLORS[i],
                lw=1.2,
                label=f"synthetic {scenario}",
            )
        ax.set_xlabel("day")
        ax.set_ylabel("cost / 30-day mean")
        ax.legend(fontsize=7, ncol=2)
        ax.grid(alpha=0.2)
        ax.set_title(
            "30 days of daily cost, normalised: real sample vs synthetic scenarios",
            fontsize=10,
            loc="left",
        )
        fig.tight_layout()
        fig.savefig(OUT / "real_vs_synthetic_30d.png", dpi=120)
        plt.close(fig)
    print(agg.filter(like="_mean").round(3).T.to_string())


if __name__ == "__main__":
    main()

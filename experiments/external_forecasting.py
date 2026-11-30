"""Short-horizon forecasting on the only real (anonymised) daily cost series available:
AWS Usage cost from the full FOCUS 1.0 sample (30 days, September 2024).

With 30 days of history only 1-day and 7-day horizons are meaningful. XGBoost cannot be
evaluated: its features need >= 56 days of history (28-day level + 28-day lags).
Rolling origin: first cutoff after 14 days of training; every later day is a cutoff.
No anomaly labels exist: large residuals are reported as *candidate* anomalies only.

Usage: python experiments/external_forecasting.py   (needs experiments/profile_focus_full.py output)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ccip.forecasting import metrics, models

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "external"
MIN_TRAIN = 14


def load_series() -> pd.Series:
    d = pd.read_parquet(REPO / "data" / "external" / "focus_full_daily.parquet")
    d = d[
        (d["ProviderName"] == "AWS")
        & (d["ChargeCategory"].str.lower() == "usage")
        & (d["day"] != "<null>")
    ]
    y = d.groupby("day")["BilledCost"].sum()
    y.index = pd.to_datetime(y.index)
    return y.asfreq("D")


def main() -> None:
    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    y = load_series()
    rows, preds = [], []
    for H in (1, 7):
        for i in range(MIN_TRAIN, len(y) - H + 1):
            train, test = y.iloc[:i], y.iloc[i : i + H]
            for name in ("seasonal_naive", "prophet"):
                fc = models.build(name).fit(train).predict(H)["yhat"].to_numpy()
                rows.append(
                    {
                        "horizon": H,
                        "cutoff": train.index[-1],
                        "model": name,
                        **metrics.all_metrics(test, fc),
                    }
                )
                preds += [{"horizon": H, "cutoff": train.index[-1], "model": name, "ds": d, "y": a, "yhat": p}
                          for d, a, p in zip(test.index, test.to_numpy(), fc, strict=True)]  # fmt: skip
            # persistence (yesterday's value) as an extra reference for very short horizons
            fc = np.repeat(train.iloc[-1], H)
            rows.append(
                {
                    "horizon": H,
                    "cutoff": train.index[-1],
                    "model": "last_value",
                    **metrics.all_metrics(test, fc),
                }
            )
    fm = pd.DataFrame(rows)
    summary = fm.groupby(["horizon", "model"]).agg(folds=("wape", "size"), wape_mean=("wape", "mean"), wape_median=("wape", "median"),
                                                   bias_mean=("bias", "mean"), mae_mean=("mae", "mean")).reset_index()  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    fm.to_csv(OUT / "aws_short_horizon_folds.csv", index=False)
    summary.to_csv(OUT / "aws_short_horizon_summary.csv", index=False)

    # candidate anomalies: 1-day-ahead Prophet residuals beyond 3 robust SD of earlier residuals
    p = pd.DataFrame(preds)
    one = p[(p["horizon"] == 1) & (p["model"] == "prophet")].set_index("ds")
    resid = one["y"] - one["yhat"]
    scale = (
        resid.shift(1)
        .expanding(min_periods=5)
        .apply(lambda x: 1.4826 * np.median(np.abs(x - np.median(x))), raw=True)
    )
    cand = one.assign(residual=resid, robust_z=resid / scale)
    cand = cand[cand["robust_z"].abs() > 3][["y", "yhat", "residual", "robust_z"]].round(2)
    cand.to_csv(OUT / "aws_candidate_anomalies.csv")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(y.index, y.values, color="#4d4d4d", lw=2, label="actual AWS Usage cost (USD)")
    for name, c in (("seasonal_naive", "#f47230"), ("prophet", "#257de0")):
        s = p[(p["horizon"] == 1) & (p["model"] == name)]
        ax.plot(
            s["ds"], s["yhat"], color=c, lw=1.4, marker="o", ms=3, label=f"{name} (1-day ahead)"
        )
    ax.scatter(
        cand.index,
        cand["y"],
        s=80,
        facecolors="none",
        edgecolors="#dc3c3d",
        lw=2,
        label="candidate anomaly",
        zorder=4,
    )
    ax.set_title(
        "Real FOCUS sample (AWS, Sep 2024): 1-day-ahead forecasts", fontsize=10, loc="left"
    )
    ax.grid(alpha=0.2)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "aws_short_horizon.png", dpi=120)
    plt.close(fig)
    (OUT / "aws_short_horizon.json").write_text(json.dumps({
        "series": "AWS Usage BilledCost, FOCUS 1.0 sample", "days": len(y), "first": str(y.index[0].date()),
        "last": str(y.index[-1].date()), "min_train_days": MIN_TRAIN, "xgboost": "not evaluated: needs >= 56 days of history",
        "summary": summary.round(4).to_dict(orient="records"), "candidate_anomalies": len(cand),
    }, indent=2))  # fmt: skip
    print(summary.round(4).to_string(index=False))
    print(cand)


if __name__ == "__main__":
    main()

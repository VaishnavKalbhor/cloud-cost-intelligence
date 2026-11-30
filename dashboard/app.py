"""Cloud Cost Intelligence dashboard (Streamlit + Plotly).

Reads the artifacts produced by `ccip pipeline` + `ccip train` (or Databricks notebook 05)
from data/processed. Run:  streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ccip import config  # noqa: E402
from ccip.anomaly.detector import evaluate, flag  # noqa: E402
from ccip.io import read_table  # noqa: E402

st.set_page_config(page_title="Cloud Cost Intelligence", page_icon="☁️", layout="wide")

# ---------------------------------------------------------------- palette (validated reference instance)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
ACTUAL = "#4d4d4d"
GRID = "rgba(128,128,128,0.18)"
STATUS = {"OK": ("#0aac23", "✅"), "AT RISK": ("#fbb315", "⚠️"), "LIKELY OVERRUN": ("#dc3c3d", "⛔")}
CRITICAL = "#dc3c3d"


def color_map(names: list[str]) -> dict[str, str]:
    """Colour follows the entity (sorted name order), never its rank or the filter."""
    return {n: SERIES[i % len(SERIES)] for i, n in enumerate(sorted(names))}


def style(fig: go.Figure, height: int = 380, y_title: str = "EUR") -> go.Figure:
    fig.update_layout(
        height=height,
        margin={"l": 10, "r": 10, "t": 48, "b": 10},
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "top", "y": -0.12, "x": 0},
        bargap=0.25,
        font={"size": 13},
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, title_text=y_title, rangemode="tozero")
    return fig


def eur(x: float) -> str:
    return f"€{x:,.0f}"


# ---------------------------------------------------------------- data
@st.cache_data(show_spinner=False)
def load() -> dict[str, pd.DataFrame]:
    names = [
        "gold_daily_cost", "gold_daily_total", "gold_monthly_department", "gold_monthly_service",
        "gold_resource_cost", "silver_budgets", "ml_forecasts", "ml_backtest_metrics",
        "ml_backtest_predictions", "ml_segment_metrics", "ml_anomaly_scores", "ml_anomalies",
        "ml_budget_outlook", "ml_feature_importance",
    ]  # fmt: skip
    data = {n: read_table(n) for n in names}
    try:
        data["labels"] = read_table("ml_anomaly_labels")
    except FileNotFoundError:
        data["labels"] = pd.DataFrame()
    return data


try:
    D = load()
except FileNotFoundError as exc:
    st.error(f"No processed data found ({exc}). Run `ccip all` first (see README).")
    st.stop()

daily = D["gold_daily_cost"]
fc_all = D["ml_forecasts"]
metrics = D["ml_backtest_metrics"]
last_date = pd.Timestamp(daily["charge_date"].max())
services = sorted(daily["service_name"].unique())
departments = sorted(daily["department"].unique())
SERVICE_COLORS = color_map(services)
best = (
    metrics.loc[metrics.groupby("horizon")["wape"].idxmin()].set_index("horizon")["model"].to_dict()
)
segment_model = fc_all.loc[fc_all["segment_type"] == "service", "model"].iloc[0]

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Filters")
    sel_services = st.multiselect("Cloud services", services, default=services)
    sel_depts = st.multiselect("Departments", departments, default=departments)
    models_available = sorted(fc_all.loc[fc_all["segment_type"] == "total", "model"].unique())
    model = st.selectbox(
        "Forecast model (company total)",
        models_available,
        index=models_available.index(best[30]),
        help="Default = lowest 30-day WAPE in the backtest. Filtered views use the segment model.",
    )
    history_days = st.slider("History shown (days)", 60, 730, 180, step=30)
    st.divider()
    st.caption(
        f"Data: **synthetic FOCUS-style billing** {daily['charge_date'].min():%d %b %Y} – {last_date:%d %b %Y}. "
        "Figures are demonstration values, not real company spend."
    )

sel_services = sel_services or services
sel_depts = sel_depts or departments
all_services, all_depts = len(sel_services) == len(services), len(sel_depts) == len(departments)
view = daily[daily["service_name"].isin(sel_services) & daily["department"].isin(sel_depts)]
actual = view.groupby("charge_date")["cost"].sum().asfreq("D").fillna(0.0)


def filtered_forecast() -> tuple[pd.DataFrame, str]:
    """Forecast for the current filter: total, sum of service or department segment
    forecasts, or (both filtered) service forecasts x trailing-28-day department share."""
    cols = ["yhat", "yhat_lower", "yhat_upper"]
    if all_services and all_depts:
        f = fc_all[(fc_all["segment_type"] == "total") & (fc_all["model"] == model)]
        return f[["ds", *cols]].reset_index(drop=True), model
    if all_depts:
        f = fc_all[(fc_all["segment_type"] == "service") & fc_all["segment"].isin(sel_services)]
        return f.groupby("ds", as_index=False)[cols].sum(), segment_model
    if all_services:
        f = fc_all[(fc_all["segment_type"] == "department") & fc_all["segment"].isin(sel_depts)]
        return f.groupby("ds", as_index=False)[cols].sum(), segment_model
    recent = daily[
        (daily["charge_date"] > last_date - pd.Timedelta(days=28))
        & daily["service_name"].isin(sel_services)
    ]
    share = recent.groupby("service_name").apply(
        lambda g: g.loc[g["department"].isin(sel_depts), "cost"].sum() / g["cost"].sum(),
        include_groups=False,
    )
    f = fc_all[(fc_all["segment_type"] == "service") & fc_all["segment"].isin(sel_services)].copy()
    f[cols] = f[cols].mul(f["segment"].map(share).fillna(0.0), axis=0)
    return f.groupby("ds", as_index=False)[cols].sum(), f"{segment_model} × dept share"


forecast, fc_label = filtered_forecast()

# ---------------------------------------------------------------- header + KPIs
st.title("☁️ Cloud Cost Intelligence")
st.caption("Infrastructure expenditure overview · forecasts · anomalies · budget risk")

month_start = last_date.to_period("M").to_timestamp()
cur_month = actual[actual.index >= month_start].sum()
prev_month = actual[
    (actual.index >= month_start - pd.DateOffset(months=1)) & (actual.index < month_start)
].sum()
next_month = forecast[
    forecast["ds"].dt.to_period("M") == (last_date + pd.Timedelta(days=1)).to_period("M")
]
next_total = next_month["yhat"].sum()
scores_view = D["ml_anomaly_scores"]
default_flags = scores_view[
    scores_view["is_anomaly"] & scores_view["service_name"].isin(sel_services)
]
recent_anoms = default_flags[default_flags["charge_date"] > last_date - pd.Timedelta(days=90)]

k1, k2, k3, k4 = st.columns(4)
k1.metric(
    f"Spend {month_start:%B %Y}",
    eur(cur_month),
    f"{(cur_month / prev_month - 1) * 100:+.1f}% vs prior month" if prev_month else None,
    delta_color="inverse",
)
k2.metric(
    f"Forecast {(last_date + pd.Timedelta(days=1)):%B %Y}",
    eur(next_total),
    f"{(next_total / cur_month - 1) * 100:+.1f}%" if cur_month else None,
    delta_color="inverse",
    help=f"80% interval {eur(next_month['yhat_lower'].sum())} – {eur(next_month['yhat_upper'].sum())} · model: {fc_label}",
)
w30 = metrics[(metrics["model"] == model) & (metrics["horizon"] == 30)]["wape"].iloc[0]
k3.metric(
    "Forecast error (30-day WAPE)",
    f"{w30 * 100:.1f}%",
    help=f"Rolling-origin backtest, company total, model: {model}",
)
k4.metric(
    "Anomalies (last 90 days)",
    f"{len(recent_anoms)} days",
    help="Service-days flagged by the robust same-weekday detector",
)

tab_overview, tab_breakdown, tab_models, tab_anoms, tab_budget = st.tabs(
    ["Overview", "Cost breakdown", "Forecast & models", "Anomalies", "Budget & scenarios"]
)

# ================================================================ Overview
with tab_overview:
    hist = actual[actual.index > last_date - pd.Timedelta(days=history_days)]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=pd.concat([forecast["ds"], forecast["ds"][::-1]]),
        y=pd.concat([forecast["yhat_upper"], forecast["yhat_lower"][::-1]]),
        fill="toself", fillcolor="rgba(37,125,224,0.15)", line={"width": 0}, name="80% interval", hoverinfo="skip",
    ))  # fmt: skip
    fig.add_trace(
        go.Scatter(x=hist.index, y=hist.values, name="Actual", line={"color": ACTUAL, "width": 2})
    )
    fig.add_trace(go.Scatter(x=forecast["ds"], y=forecast["yhat"], name=f"Forecast ({fc_label})",
                             line={"color": SERIES[0], "width": 2}))  # fmt: skip
    fig.add_vline(x=last_date, line={"color": GRID, "dash": "dot"})
    st.plotly_chart(
        style(fig.update_layout(title="Actual vs. predicted daily expenditure"), 420, "EUR / day"),
        width="stretch",
    )

    c1, c2 = st.columns([3, 2])
    with c1:
        ms = (
            view.assign(month=view["charge_date"].dt.to_period("M").dt.to_timestamp())
            .groupby(["month", "service_name"])["cost"]
            .sum()
            .reset_index()
        )
        fig = go.Figure()
        for svc in sorted(ms["service_name"].unique()):
            s = ms[ms["service_name"] == svc]
            fig.add_trace(
                go.Bar(
                    x=s["month"],
                    y=s["cost"],
                    name=svc,
                    marker={"color": SERVICE_COLORS[svc], "line": {"width": 1, "color": "white"}},
                )
            )
        fig.update_layout(barmode="stack", title="Monthly expenditure by cloud service")
        st.plotly_chart(style(fig, 380), width="stretch")
    with c2:
        outlook = D["ml_budget_outlook"]
        nxt = outlook[outlook["month"] == outlook["month"].min()]
        st.subheader(f"Budget outlook · {outlook['month'].min():%B %Y}")
        total_fc, total_budget = nxt["forecast_cost"].sum(), nxt["allocated_budget"].sum()
        if total_fc > total_budget:
            st.error(
                f"⛔ **Budget warning** — department forecasts total {eur(total_fc)}, exceeding the allocated {eur(total_budget)} by {eur(total_fc - total_budget)}."
            )
        else:
            st.success(f"✅ Forecast {eur(total_fc)} within the allocated {eur(total_budget)}.")
        for r in nxt.sort_values("overrun_probability", ascending=False).itertuples():
            colour, icon = STATUS.get(r.status, ("#999", "•"))
            st.markdown(f"{icon} **{r.segment}** — {eur(r.forecast_cost)} vs {eur(r.allocated_budget)} · "
                        f"P(overrun) {r.overrun_probability:.0%} · *{r.status}*")  # fmt: skip

# ================================================================ Breakdown
with tab_breakdown:
    last90 = view[view["charge_date"] > last_date - pd.Timedelta(days=90)]
    c1, c2 = st.columns(2)
    with c1:
        by_svc = last90.groupby("service_name")["cost"].sum().sort_values()
        fig = go.Figure(go.Bar(x=by_svc.values, y=by_svc.index, orientation="h",
                               marker={"color": [SERVICE_COLORS[s] for s in by_svc.index], "cornerradius": 4},
                               text=[eur(v) for v in by_svc.values], textposition="outside"))  # fmt: skip
        fig.update_layout(title="Cost by service · last 90 days", hovermode="closest")
        st.plotly_chart(
            style(fig, 340, "").update_xaxes(title_text="EUR", showgrid=True, gridcolor=GRID),
            width="stretch",
        )
    with c2:
        by_de = last90.groupby(["department", "environment"])["cost"].sum().reset_index()
        envs = ["prod", "staging", "dev"]
        env_colors = {"prod": SERIES[0], "staging": SERIES[2], "dev": SERIES[1]}
        fig = go.Figure()
        for env in [e for e in envs if e in by_de["environment"].unique()]:
            s = by_de[by_de["environment"] == env]
            fig.add_trace(go.Bar(y=s["department"], x=s["cost"], name=env, orientation="h",
                                 marker={"color": env_colors[env], "line": {"width": 1, "color": "white"}}))  # fmt: skip
        fig.update_layout(
            barmode="stack",
            title="Cost by department and environment · last 90 days",
            hovermode="closest",
        )
        st.plotly_chart(
            style(fig, 340, "").update_xaxes(title_text="EUR", showgrid=True, gridcolor=GRID),
            width="stretch",
        )

    st.subheader("Top cost drivers (last 30 days)")
    rc = D["gold_resource_cost"]
    rc = rc[rc["service_name"].isin(sel_services) & rc["department"].isin(sel_depts)]
    st.dataframe(
        rc.sort_values("last_30d_cost", ascending=False).head(15)[
            ["resource_name", "service_name", "department", "environment", "last_30d_cost", "total_cost"]
        ],
        hide_index=True, width="stretch",
        column_config={"last_30d_cost": st.column_config.NumberColumn("Last 30 d (€)", format="%.0f"),
                       "total_cost": st.column_config.NumberColumn("Lifetime (€)", format="%.0f")},
    )  # fmt: skip
    st.subheader("Month-over-month growth by service")
    mg = D["gold_monthly_service"]
    mg = mg[mg["service_name"].isin(sel_services)].pivot(
        index="month", columns="service_name", values="mom_growth_pct"
    )
    st.dataframe(
        mg.tail(6).sort_index(ascending=False).style.format("{:+.1f}%", na_rep="–"),
        width="stretch",
    )

# ================================================================ Models
with tab_models:
    st.markdown(
        "**Rolling-origin backtest** — models are refit at 6 cutoffs (30 days apart) and forecast 90 days ahead; "
        "metrics pool days 1…H across folds. WAPE = Σ|error| / Σ actual."
    )
    model_names = sorted(metrics["model"].unique())
    model_colors = color_map(model_names)
    fig = go.Figure()
    for m in model_names:
        s = metrics[metrics["model"] == m]
        fig.add_trace(go.Bar(x=[f"{h} days" for h in s["horizon"]], y=s["wape"] * 100, name=m,
                             marker={"color": model_colors[m], "cornerradius": 4},
                             hovertemplate="%{y:.2f}%<extra>" + m + "</extra>"))  # fmt: skip
    fig.update_layout(
        barmode="group",
        title="Backtest WAPE by forecast horizon (lower is better)",
        hovermode="closest",
    )
    c1, c2 = st.columns([3, 2])
    c1.plotly_chart(style(fig, 360, "WAPE (%)"), width="stretch")
    with c2:
        tbl = metrics.copy()
        tbl["wape"] = tbl["wape"] * 100
        tbl["total_spend_ape"] = tbl["total_spend_ape"] * 100
        st.dataframe(tbl.sort_values(["horizon", "wape"])[["horizon", "model", "mae", "rmse", "wape", "total_spend_ape"]],
                     hide_index=True, width="stretch",
                     column_config={"wape": st.column_config.NumberColumn("WAPE %", format="%.2f"),
                                    "total_spend_ape": st.column_config.NumberColumn("Total-spend error %", format="%.2f"),
                                    "mae": st.column_config.NumberColumn("MAE €", format="%.1f"),
                                    "rmse": st.column_config.NumberColumn("RMSE €", format="%.1f")})  # fmt: skip
        st.caption(
            "Selected per horizon: "
            + ", ".join(f"{h} d → **{m}**" for h, m in sorted(best.items()))
        )

    preds = D["ml_backtest_predictions"]
    cutoffs = sorted(preds["cutoff"].unique())
    cut = st.select_slider(
        "Backtest fold (training cutoff)",
        options=cutoffs,
        value=cutoffs[-1],
        format_func=lambda d: f"{pd.Timestamp(d):%d %b %Y}",
    )
    fold = preds[preds["cutoff"] == cut]
    ctx = D["gold_daily_total"].set_index("charge_date")["cost"]
    ctx = ctx[
        (ctx.index > pd.Timestamp(cut) - pd.Timedelta(days=60)) & (ctx.index <= fold["ds"].max())
    ]
    fig = go.Figure(
        go.Scatter(x=ctx.index, y=ctx.values, name="Actual", line={"color": ACTUAL, "width": 2})
    )
    for m in model_names:
        f = fold[fold["model"] == m]
        fig.add_trace(
            go.Scatter(x=f["ds"], y=f["yhat"], name=m, line={"color": model_colors[m], "width": 2})
        )
    fig.add_vline(x=pd.Timestamp(cut), line={"color": GRID, "dash": "dot"})
    st.plotly_chart(
        style(
            fig.update_layout(title="Backtest fold: what each model predicted vs. what happened"),
            380,
            "EUR / day",
        ),
        width="stretch",
    )

    c1, c2 = st.columns(2)
    with c1:
        fi = D["ml_feature_importance"].head(10).iloc[::-1]
        fig = go.Figure(
            go.Bar(
                x=fi["importance"],
                y=fi["feature"],
                orientation="h",
                marker={"color": SERIES[0], "cornerradius": 4},
            )
        )
        fig.update_layout(title="XGBoost feature importance (gain share)", hovermode="closest")
        st.plotly_chart(style(fig, 360, ""), width="stretch")
    with c2:
        seg = D["ml_segment_metrics"]
        if not seg.empty:
            st.markdown(
                f"**Segment forecasts** (`{segment_model}`) — 30-day WAPE from a 3-fold backtest per segment"
            )
            s30 = seg[seg["horizon"] == 30].assign(wape=lambda d: d["wape"] * 100)
            st.dataframe(s30[["segment_type", "segment", "wape"]], hide_index=True, width="stretch",
                         column_config={"wape": st.column_config.NumberColumn("WAPE %", format="%.2f")})  # fmt: skip

# ================================================================ Anomalies
with tab_anoms:
    c1, c2, c3 = st.columns([1, 1, 2])
    z_thr = c1.slider(
        "Robust z threshold", 2.0, 15.0, float(config.SETTINGS.anomaly.z_threshold), 0.5
    )
    min_abs = c2.slider(
        "Minimum excess (€/day)", 0, 300, int(config.SETTINGS.anomaly.min_abs_deviation), 10
    )
    scores = D["ml_anomaly_scores"].copy()
    scores["is_anomaly"] = flag(scores, z_thr, min_abs)
    flagged = scores[scores["is_anomaly"] & scores["service_name"].isin(sel_services)]
    labels = D["labels"]
    if not labels.empty:
        ev = evaluate(flagged, labels[labels["service_name"].isin(sel_services)])
        c3.markdown(
            f"**vs. injected ground truth** (synthetic data only): detected **{ev['detected_events']}/{ev['labelled_events']}** "
            f"events · precision **{ev['precision']:.0%}** · F1 **{ev['f1']:.2f}**"
            + (f"  \nMissed: {', '.join(ev['missed_events'])}" if ev["missed_events"] else "")
        )
    svc = st.selectbox(
        "Service",
        sel_services,
        index=sel_services.index("Amazon EC2") if "Amazon EC2" in sel_services else 0,
    )
    s = scores[
        (scores["service_name"] == svc)
        & (scores["charge_date"] > last_date - pd.Timedelta(days=history_days))
    ]
    a = s[s["is_anomaly"]]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=s["charge_date"],
            y=s["expected_cost"],
            name="Expected (same-weekday baseline)",
            line={"color": "#9c9c9c", "width": 2, "dash": "dot"},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=s["charge_date"],
            y=s["cost"],
            name="Actual",
            line={"color": SERVICE_COLORS[svc], "width": 2},
        )
    )
    fig.add_trace(go.Scatter(x=a["charge_date"], y=a["cost"], mode="markers", name="Anomaly",
                             marker={"color": CRITICAL, "size": 11, "symbol": "diamond", "line": {"width": 2, "color": "white"}}))  # fmt: skip
    st.plotly_chart(
        style(fig.update_layout(title=f"{svc}: daily cost vs. expected"), 380, "EUR / day"),
        width="stretch",
    )

    st.subheader(f"Spending anomaly alerts ({len(flagged)} service-days)")
    drivers = D["ml_anomalies"][["charge_date", "service_name", "driver_resource_id"]]
    names = D["gold_resource_cost"].set_index("resource_id")["resource_name"]
    alerts = flagged.merge(drivers, on=["charge_date", "service_name"], how="left")
    alerts["likely_driver"] = (
        alerts["driver_resource_id"].map(names).fillna("– (recompute in pipeline)")
    )
    st.dataframe(
        alerts.sort_values("charge_date", ascending=False)[["charge_date", "service_name", "cost", "expected_cost", "deviation", "robust_z", "likely_driver"]],
        hide_index=True, width="stretch",
        column_config={"charge_date": st.column_config.DateColumn("Date"),
                       "cost": st.column_config.NumberColumn("Actual €", format="%.0f"),
                       "expected_cost": st.column_config.NumberColumn("Expected €", format="%.0f"),
                       "deviation": st.column_config.NumberColumn("Excess €", format="%.0f"),
                       "robust_z": st.column_config.NumberColumn("Robust z", format="%.1f")},
    )  # fmt: skip

# ================================================================ Budget & scenarios
with tab_budget:
    outlook = D["ml_budget_outlook"].copy()
    months = sorted(outlook["month"].unique())
    st.markdown(
        "**Department budget outlook** — monthly sums of the department forecasts; P(overrun) assumes a normal distribution fitted to the 80% interval."
    )
    mth = st.selectbox("Month", months, format_func=lambda d: f"{pd.Timestamp(d):%B %Y}")
    o = outlook[outlook["month"] == mth].sort_values("forecast_cost", ascending=False)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=o["segment"],
            y=o["forecast_cost"],
            name="Forecast (80% interval)",
            marker={"color": SERIES[0], "cornerradius": 4},
            error_y={
                "type": "data",
                "symmetric": False,
                "array": o["forecast_p90"] - o["forecast_cost"],
                "arrayminus": o["forecast_cost"] - o["forecast_p10"],
                "color": ACTUAL,
                "thickness": 1.5,
            },
            customdata=o[["overrun_probability", "status"]].to_numpy(),
            hovertemplate="%{x}<br>Forecast €%{y:,.0f}<br>P(overrun) %{customdata[0]:.0%} · %{customdata[1]}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=o["segment"],
            y=o["allocated_budget"],
            mode="markers",
            name="Allocated budget",
            marker={"symbol": "line-ew", "size": 60, "line": {"width": 3, "color": ACTUAL}},
            hovertemplate="%{x}<br>Budget €%{y:,.0f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"Forecast vs. allocated budget · {pd.Timestamp(mth):%B %Y}", hovermode="closest"
    )
    st.plotly_chart(style(fig, 400), width="stretch")
    show = outlook.assign(
        status=lambda d: d["status"].map(lambda s: f"{STATUS.get(s, ('', '•'))[1]} {s}")
    )
    st.dataframe(show[["month", "segment", "forecast_cost", "forecast_p10", "forecast_p90", "allocated_budget", "overrun_probability", "status"]],
                 hide_index=True, width="stretch",
                 column_config={"month": st.column_config.DateColumn("Month", format="MMM YYYY"),
                                "forecast_cost": st.column_config.NumberColumn("Forecast €", format="%.0f"),
                                "forecast_p10": st.column_config.NumberColumn("P10 €", format="%.0f"),
                                "forecast_p90": st.column_config.NumberColumn("P90 €", format="%.0f"),
                                "allocated_budget": st.column_config.NumberColumn("Budget €", format="%.0f"),
                                "overrun_probability": st.column_config.ProgressColumn("P(overrun)", min_value=0, max_value=1, format="%.2f")})  # fmt: skip

    st.divider()
    st.subheader("Cost-reduction scenarios (next month)")
    st.caption(
        "Savings are applied to next month's company forecast using each lever's share of spend over the last 28 days."
    )
    c1, c2, c3 = st.columns(3)
    rightsizing = c1.slider("EC2 rightsizing (% of EC2 spend)", 0, 40, 10)
    offhours = c2.checkbox("Schedule non-prod compute off nights & weekends", value=True,
                           help="Assumes non-prod EC2/RDS/EKS runs 12h on weekdays and 0h at weekends")  # fmt: skip
    s3_lifecycle = c3.slider("S3 lifecycle / tiering (% of S3 spend)", 0, 50, 20)
    recent = daily[daily["charge_date"] > last_date - pd.Timedelta(days=28)]
    total_recent = recent["cost"].sum()
    ec2_share = recent.loc[recent["service_name"] == "Amazon EC2", "cost"].sum() / total_recent
    s3_share = recent.loc[recent["service_name"] == "Amazon S3", "cost"].sum() / total_recent
    np_compute = recent[
        (recent["environment"] != "prod")
        & recent["service_name"].isin(["Amazon EC2", "Amazon RDS", "Amazon EKS"])
    ]
    weekend = np_compute["charge_date"].dt.dayofweek >= 5
    removed = np_compute["cost"].where(
        weekend, np_compute["cost"] * 0.5
    )  # weekend fully off, weekdays half
    offhours_share = removed.sum() / total_recent if offhours else 0.0
    offhours_ec2 = (
        removed[np_compute["service_name"] == "Amazon EC2"].sum() / total_recent
        if offhours
        else 0.0
    )
    company_next = fc_all[(fc_all["segment_type"] == "total") & (fc_all["model"] == model)]
    company_next = company_next[
        company_next["ds"].dt.to_period("M") == (last_date + pd.Timedelta(days=1)).to_period("M")
    ]["yhat"].sum()
    # levers overlap on non-prod EC2: rightsizing applies to the EC2 spend left after scheduling
    savings_share = (
        offhours_share
        + (ec2_share - offhours_ec2) * rightsizing / 100
        + s3_share * s3_lifecycle / 100
    )
    remaining = 1.0 - savings_share
    after = company_next * remaining
    budget_next = outlook.loc[outlook["month"] == months[0], "allocated_budget"].sum()
    m1, m2, m3 = st.columns(3)
    m1.metric("Forecast before", eur(company_next))
    m2.metric(
        "Forecast after scenario",
        eur(after),
        f"-{eur(company_next - after)} ({(1 - remaining) * 100:.1f}%)",
        delta_color="inverse",
    )
    m3.metric("Allocated budget", eur(budget_next),
              "within budget" if after <= budget_next else f"{eur(after - budget_next)} over", delta_color="normal" if after <= budget_next else "inverse")  # fmt: skip
    if after <= budget_next < company_next:
        st.success("✅ This scenario brings next month's forecast back within budget.")
    elif after > budget_next:
        st.warning("⚠️ Still over budget with these levers.")

st.caption("Built with Databricks · PySpark · Delta Lake · SQL · Prophet · XGBoost · MLflow · Streamlit. "
           "Synthetic data — illustrative numbers only.")  # fmt: skip

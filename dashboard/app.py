"""Cloud Cost Intelligence dashboard (Streamlit + Plotly).

Presentation layer only: everything shown is read from the artifacts written by
`ccip pipeline` + `ccip train` (or experiments/external_validation.py for external data).
Run:  streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ccip import config, savings  # noqa: E402
from ccip.anomaly.detector import flag  # noqa: E402
from ccip.io import read_table  # noqa: E402

st.set_page_config(page_title="Cloud Cost Intelligence", page_icon="☁️", layout="wide")

# ---------------------------------------------------------------- palette (validated reference instance)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
ACTUAL = "#4d4d4d"
GRID = "rgba(128,128,128,0.18)"
STATUS = {
    "OK": "✅",
    "AT RISK": "⚠️",
    "LIKELY OVERRUN": "⛔",
    "EXCEEDED": "⛔",
    "NO BUDGET": "➖",
    "NO FORECAST": "❔",
}
CRITICAL = "#dc3c3d"
SYMBOLS = {"EUR": "€", "USD": "$", "GBP": "£"}


def color_map(names) -> dict[str, str]:
    """Colour follows the entity (sorted name order), never its rank or the filter."""
    return {n: SERIES[i % len(SERIES)] for i, n in enumerate(sorted(names))}


def style(fig: go.Figure, height: int = 380, y_title: str = "") -> go.Figure:
    fig.update_layout(height=height, margin={"l": 10, "r": 10, "t": 48, "b": 10}, hovermode="x unified",
                      legend={"orientation": "h", "yanchor": "top", "y": -0.12, "x": 0}, bargap=0.25, font={"size": 13})  # fmt: skip
    fig.update_xaxes(showgrid=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, title_text=y_title, rangemode="tozero")
    return fig


# ---------------------------------------------------------------- data source
def available_sources() -> dict[str, Path]:
    sources = {}
    default = Path(os.environ.get("CCIP_PROCESSED_DIR", config.PROCESSED_DIR))
    if (default / "gold_daily_cost.parquet").exists():
        sources["data/processed (latest `ccip all` run)"] = default
    ext = REPO / "data" / "processed_external"
    for d in sorted(ext.glob("*")) if ext.exists() else []:
        if (d / "gold_daily_cost.parquet").exists():
            sources[f"external: {d.name}"] = d
    return sources


@st.cache_data(show_spinner=False)
def load(path: str) -> dict:
    p = Path(path)
    data = {}
    for n in [
        "gold_daily_cost",
        "gold_daily_total",
        "gold_monthly_service",
        "gold_resource_cost",
        "silver_budgets",
    ]:
        data[n] = read_table(n, p)
    for n in ["ml_forecasts", "ml_backtest_metrics", "ml_backtest_predictions", "ml_segment_metrics", "ml_anomaly_scores",
              "ml_anomalies", "ml_budget_outlook", "ml_feature_importance", "ml_events"]:  # fmt: skip
        try:
            data[n] = read_table(n, p)
        except FileNotFoundError:
            data[n] = None
    meta_file = next(
        (f for f in (p / "run_metadata.json", p / "metadata.json") if f.exists()), None
    )
    data["meta"] = json.loads(meta_file.read_text()) if meta_file else {"source": "unknown"}
    return data


sources = available_sources()
if not sources:
    st.error(
        "No processed data found. Run `ccip all` (synthetic) or `python experiments/external_validation.py` first."
    )
    st.stop()
with st.sidebar:
    st.header("Data")
    src_label = st.selectbox("Data source", list(sources))
D = load(str(sources[src_label]))
meta = D["meta"]
currency = (meta.get("data_quality") or {}).get(
    "base_currency", "EUR"
)  # written by the pipeline run
SYM = SYMBOLS.get(currency, currency + " ")


def money(x: float) -> str:
    return "–" if pd.isna(x) else f"{'-' if x < 0 else ''}{SYM}{abs(x):,.0f}"


all_daily = D["gold_daily_cost"]
providers = (
    all_daily.groupby("provider_name", dropna=False)["cost"].sum().sort_values(ascending=False)
)
if len(providers) > 1:  # never silently add different providers' billing into one series
    with st.sidebar:
        sel_providers = st.multiselect("Provider", list(providers.index), default=[providers.index[0]],
                                       help="Defaults to the largest provider. Each provider is a separate billing series.")  # fmt: skip
    if len(sel_providers) > 1:
        st.warning("Several providers selected: their costs are summed for display only. They are separate billing "
                   "series with different periods and should not be read as one continuous time series.")  # fmt: skip
    all_daily = all_daily[all_daily["provider_name"].isin(sel_providers or [providers.index[0]])]
daily = all_daily[all_daily["charge_category"] == "Usage"]
non_usage = all_daily[all_daily["charge_category"] != "Usage"]
fc_all, metrics = D["ml_forecasts"], D["ml_backtest_metrics"]
has_ml = fc_all is not None and metrics is not None
last_date = pd.Timestamp(daily["charge_date"].max())
services = sorted(daily["service_name"].unique())
departments = sorted(daily["department"].unique())
SERVICE_COLORS = color_map(services)
if has_ml:
    best = (
        metrics.loc[metrics.groupby("horizon")["wape"].idxmin()]
        .set_index("horizon")["model"]
        .to_dict()
    )
    segment_model = fc_all.loc[fc_all["segment_type"] == "service", "model"].iloc[0]

kind = {
    "synthetic": "SYNTHETIC data",
    "external": "EXTERNAL billing sample",
    "derived": "DERIVED cost data",
}.get(meta.get("source"), "UNKNOWN source")

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.caption(f"**{kind}** — {meta.get('description', '')}")
    st.header("Filters")
    sel_services = st.multiselect("Cloud services", services, default=services)
    sel_depts = st.multiselect("Departments", departments, default=departments)
    if has_ml:
        models_available = sorted(fc_all.loc[fc_all["segment_type"] == "total", "model"].unique())
        model = st.selectbox("Forecast model (company total)", models_available, index=models_available.index(best[30]),
                             help="Default = lowest 30-day WAPE in this dataset's backtest. Filtered views use the segment model.")  # fmt: skip
    span = (last_date - daily["charge_date"].min()).days + 1
    history_days = st.slider(
        "History shown (days)", min(14, span), max(span, 15), min(180, span), step=1
    )

sel_services = sel_services or services
sel_depts = sel_depts or departments
all_services, all_depts = len(sel_services) == len(services), len(sel_depts) == len(departments)
view = daily[daily["service_name"].isin(sel_services) & daily["department"].isin(sel_depts)]
actual = view.groupby("charge_date")["cost"].sum().asfreq("D").fillna(0.0)


def filtered_forecast() -> tuple[pd.DataFrame | None, str]:
    """Forecast for the current filter: total, sum of service or department segment
    forecasts, or (both filtered) service forecasts x trailing-28-day department share."""
    if not has_ml:
        return None, ""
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
st.caption(f"Showing **{kind}** · currency {currency} · Usage cost unless stated otherwise")
if meta.get("source") != "synthetic":
    st.info("External/derived data: forecasts, anomaly alerts and budgets appear only where the dataset has enough "
            "history and budget information. Detected events would be *candidate* anomalies (no labels).")  # fmt: skip

month_start = last_date.to_period("M").to_timestamp()
cur_month = actual[actual.index >= month_start].sum()
prev_month = actual[
    (actual.index >= month_start - pd.DateOffset(months=1)) & (actual.index < month_start)
].sum()
credits_month = non_usage[(non_usage["charge_date"] >= month_start)]["cost"].sum()
k1, k2, k3, k4 = st.columns(4)
k1.metric(f"Usage cost {month_start:%B %Y}" + (" (month to date)" if last_date != last_date + pd.offsets.MonthEnd(0) else ""),
          money(cur_month), f"{(cur_month / prev_month - 1) * 100:+.1f}% vs prior month" if prev_month else None,
          delta_color="inverse", help=f"Credits/tax/adjustments this month (not included): {money(credits_month)}")  # fmt: skip
if has_ml:
    nxt_mask = forecast["ds"].dt.to_period("M") == (last_date + pd.Timedelta(days=1)).to_period("M")
    next_month = forecast[nxt_mask]
    k2.metric(f"Forecast {(last_date + pd.Timedelta(days=1)):%B %Y}", money(next_month["yhat"].sum()),
              help=f"80% interval {money(next_month['yhat_lower'].sum())} – {money(next_month['yhat_upper'].sum())} · model: {fc_label}")  # fmt: skip
    w30 = metrics[(metrics["model"] == model) & (metrics["horizon"] == 30)]["wape"].iloc[0]
    k3.metric(
        "Backtest 30-day WAPE (this dataset)",
        f"{w30 * 100:.1f}%",
        help=f"Rolling-origin backtest, company total, {model}",
    )
else:
    k2.metric(
        "Forecast",
        "not available",
        help="Not enough history for the 7/30/90-day backtest (needs ≥ 455 days)",
    )
    k3.metric("Days of data", f"{daily['charge_date'].nunique()}")
if D["ml_anomaly_scores"] is not None:
    sv = D["ml_anomaly_scores"]
    recent = sv[
        sv["is_anomaly"]
        & sv["service_name"].isin(sel_services)
        & (sv["charge_date"] > last_date - pd.Timedelta(days=90))
    ]
    k4.metric("Anomaly alerts (last 90 days)", f"{len(recent)} service-days")
else:
    k4.metric("Credits & other charges (month)", money(credits_month))

tab_overview, tab_breakdown, tab_models, tab_anoms, tab_budget = st.tabs(
    ["Overview", "Cost breakdown", "Forecast & models", "Anomalies", "Budget & scenarios"]
)

# ================================================================ Overview
with tab_overview:
    hist = actual[actual.index > last_date - pd.Timedelta(days=history_days)]
    fig = go.Figure()
    if forecast is not None:
        fig.add_trace(go.Scatter(x=pd.concat([forecast["ds"], forecast["ds"][::-1]]),
                                 y=pd.concat([forecast["yhat_upper"], forecast["yhat_lower"][::-1]]),
                                 fill="toself", fillcolor="rgba(37,125,224,0.15)", line={"width": 0},
                                 name="80% interval (empirical)", hoverinfo="skip"))  # fmt: skip
    fig.add_trace(
        go.Scatter(
            x=hist.index,
            y=hist.values,
            name="Actual (observed)",
            line={"color": ACTUAL, "width": 2},
        )
    )
    if forecast is not None:
        fig.add_trace(
            go.Scatter(
                x=forecast["ds"],
                y=forecast["yhat"],
                name=f"Forecast ({fc_label})",
                line={"color": SERIES[0], "width": 2},
            )
        )
        fig.add_vline(x=last_date, line={"color": GRID, "dash": "dot"})
    st.plotly_chart(
        style(
            fig.update_layout(title="Daily Usage cost: observed and predicted"),
            420,
            f"{currency} / day",
        ),
        width="stretch",
    )
    if forecast is not None:
        st.caption("Interval note: in the held-out experiment these empirical 80% intervals covered fewer than 80% of "
                   "actual values (see docs/experimental_results.md); treat them as optimistic.")  # fmt: skip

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
        fig.update_layout(barmode="stack", title="Monthly Usage cost by cloud service")
        st.plotly_chart(style(fig, 380, currency), width="stretch")
    with c2:
        outlook = D["ml_budget_outlook"]
        if outlook is None or outlook.empty or outlook["allocated_budget"].isna().all():
            st.subheader("Budget outlook")
            st.info("No budgets or forecasts available for this data source.")
        else:
            m0 = outlook["month"].min()
            cur = outlook[outlook["month"] == m0]
            st.subheader(f"Budget outlook · {m0:%B %Y}")
            tot_p, tot_b = cur["projected_cost"].sum(), cur["allocated_budget"].sum()
            note = f"(actual to date {money(cur['actual_to_date'].sum())} + forecast {money(cur['forecast_remaining'].sum())})"
            if tot_p > tot_b:
                st.error(
                    f"⛔ **Budget warning** — projected {money(tot_p)} {note} exceeds the allocated {money(tot_b)} by {money(tot_p - tot_b)}."
                )
            else:
                st.success(
                    f"✅ Projected {money(tot_p)} {note} is within the allocated {money(tot_b)}."
                )
            for r in cur.sort_values("overrun_probability", ascending=False).itertuples():
                p = "–" if pd.isna(r.overrun_probability) else f"{r.overrun_probability:.0%}"
                st.markdown(f"{STATUS.get(r.status, '•')} **{r.segment}** — {money(r.projected_cost)} vs {money(r.allocated_budget)} · "
                            f"P(overrun) {p} · *{r.status}*")  # fmt: skip

# ================================================================ Breakdown
with tab_breakdown:
    last90 = view[view["charge_date"] > last_date - pd.Timedelta(days=90)]
    c1, c2 = st.columns(2)
    with c1:
        by_svc = last90.groupby("service_name")["cost"].sum().sort_values().tail(15)
        fig = go.Figure(go.Bar(x=by_svc.values, y=by_svc.index, orientation="h",
                               marker={"color": [SERVICE_COLORS[s] for s in by_svc.index], "cornerradius": 4},
                               text=[money(v) for v in by_svc.values], textposition="outside"))  # fmt: skip
        fig.update_layout(
            title="Usage cost by service · last 90 days (top 15)", hovermode="closest"
        )
        st.plotly_chart(
            style(fig, 380).update_xaxes(title_text=currency, showgrid=True, gridcolor=GRID),
            width="stretch",
        )
    with c2:
        by_de = last90.groupby(["department", "environment"])["cost"].sum().reset_index()
        envs = sorted(by_de["environment"].unique())
        env_colors = color_map(envs)
        fig = go.Figure()
        for env in envs:
            s = by_de[by_de["environment"] == env]
            fig.add_trace(go.Bar(y=s["department"], x=s["cost"], name=env, orientation="h",
                                 marker={"color": env_colors[env], "line": {"width": 1, "color": "white"}}))  # fmt: skip
        fig.update_layout(
            barmode="stack",
            title="Usage cost by department and environment · last 90 days",
            hovermode="closest",
        )
        st.plotly_chart(
            style(fig, 380).update_xaxes(title_text=currency, showgrid=True, gridcolor=GRID),
            width="stretch",
        )
    if len(non_usage):
        st.subheader("Non-usage charges (credits, tax, adjustments, purchases)")
        nu = (
            non_usage.groupby(
                ["charge_category", non_usage["charge_date"].dt.to_period("M").astype(str)]
            )["cost"]
            .sum()
            .unstack(0)
            .fillna(0.0)
        )
        st.dataframe(nu.style.format("{:,.2f}"), width="stretch")
    st.subheader("Top cost drivers (last 30 days)")
    rc = D["gold_resource_cost"]
    rc = rc[rc["service_name"].isin(sel_services) & rc["department"].isin(sel_depts)]
    st.dataframe(rc.sort_values("last_30d_cost", ascending=False).head(15)[
        ["resource_name", "service_name", "department", "environment", "last_30d_cost", "total_cost"]],
        hide_index=True, width="stretch",
        column_config={"last_30d_cost": st.column_config.NumberColumn(f"Last 30 d ({currency})", format="%.2f"),
                       "total_cost": st.column_config.NumberColumn(f"Total ({currency})", format="%.2f")})  # fmt: skip

# ================================================================ Models
with tab_models:
    if not has_ml:
        st.info(
            "No forecasting results for this data source (insufficient history for the backtest)."
        )
    else:
        st.markdown("**Rolling-origin backtest on this dataset** — models are refit at each cutoff (30 days apart) and forecast "
                    "90 days ahead; metrics pool days 1…H across folds. The controlled multi-seed comparison is in "
                    "`docs/experimental_results.md`.")  # fmt: skip
        model_names = sorted(metrics["model"].unique())
        model_colors = color_map(model_names)
        fig = go.Figure()
        for m in model_names:
            s = metrics[metrics["model"] == m]
            fig.add_trace(go.Bar(x=[f"{h} days" for h in s["horizon"]], y=s["wape"] * 100, name=m,
                                 marker={"color": model_colors[m], "cornerradius": 4}, hovertemplate="%{y:.2f}%<extra>" + m + "</extra>"))  # fmt: skip
        fig.update_layout(
            barmode="group",
            title="Backtest WAPE by forecast horizon (lower is better)",
            hovermode="closest",
        )
        c1, c2 = st.columns([3, 2])
        c1.plotly_chart(style(fig, 360, "WAPE (%)"), width="stretch")
        with c2:
            tbl = metrics.copy()
            for c in ("wape", "bias", "total_spend_ape"):
                tbl[c] = tbl[c] * 100
            st.dataframe(tbl.sort_values(["horizon", "wape"])[["horizon", "model", "mae", "wape", "bias", "total_spend_ape"]],
                         hide_index=True, width="stretch",
                         column_config={"wape": st.column_config.NumberColumn("WAPE %", format="%.2f"),
                                        "bias": st.column_config.NumberColumn("Bias %", format="%+.2f"),
                                        "total_spend_ape": st.column_config.NumberColumn("Total-spend error %", format="%.2f"),
                                        "mae": st.column_config.NumberColumn(f"MAE {currency}", format="%.1f")})  # fmt: skip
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
            (ctx.index > pd.Timestamp(cut) - pd.Timedelta(days=60))
            & (ctx.index <= fold["ds"].max())
        ]
        fig = go.Figure(
            go.Scatter(x=ctx.index, y=ctx.values, name="Actual", line={"color": ACTUAL, "width": 2})
        )
        for m in model_names:
            f = fold[fold["model"] == m]
            fig.add_trace(
                go.Scatter(
                    x=f["ds"], y=f["yhat"], name=m, line={"color": model_colors[m], "width": 2}
                )
            )
        fig.add_vline(x=pd.Timestamp(cut), line={"color": GRID, "dash": "dot"})
        st.plotly_chart(
            style(
                fig.update_layout(title="Backtest fold: predictions vs. what happened"),
                380,
                f"{currency} / day",
            ),
            width="stretch",
        )
        if D["ml_feature_importance"] is not None:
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
            st.plotly_chart(style(fig, 340), width="stretch")

# ================================================================ Anomalies
with tab_anoms:
    if D["ml_anomaly_scores"] is None:
        st.info("No anomaly scores for this data source.")
    else:
        acfg = config.SETTINGS.anomaly
        c1, c2, c3 = st.columns(3)
        z_thr = c1.slider("Robust |z| threshold", 2.0, 15.0, float(acfg.z_threshold), 0.5)
        min_abs = c2.slider(
            f"Minimum change ({currency}/day)", 0, 300, int(acfg.min_abs_deviation), 10
        )
        min_rel = (
            c3.slider("Minimum change (% of expected)", 0, 50, int(acfg.min_rel_deviation * 100), 5)
            / 100
        )
        scores = D["ml_anomaly_scores"].copy()
        scores["is_anomaly"] = flag(scores, z_thr, min_abs, min_rel)
        flagged = scores[scores["is_anomaly"] & scores["service_name"].isin(sel_services)]
        events = D["ml_events"]
        if events is not None and meta.get("source") == "synthetic":
            from ccip.anomaly.evaluation import evaluate

            ev = evaluate(scores[scores["service_name"].isin(sel_services)], events)["summary"]
            st.markdown(f"**vs. synthetic ground truth (this dataset only):** detected **{ev['events_detected']}/{ev['events_scorable']}** "
                        f"anomaly events · episode precision **{ev['episode_precision']:.0%}** · "
                        f"false alerts per month **{ev['false_alerts_per_month']:.2f}**")  # fmt: skip
        else:
            st.markdown(
                "Alerts below are **candidate anomalies** — no ground truth is available for this data."
            )
        svc = st.selectbox("Service", sel_services)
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
                name="Expected",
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
        fig.add_trace(go.Scatter(x=a["charge_date"], y=a["cost"], mode="markers", name="Alert",
                                 marker={"color": CRITICAL, "size": 11, "symbol": "diamond", "line": {"width": 2, "color": "white"}}))  # fmt: skip
        st.plotly_chart(
            style(
                fig.update_layout(title=f"{svc}: daily Usage cost vs. expected"),
                380,
                f"{currency} / day",
            ),
            width="stretch",
        )
        st.subheader(f"Alerts ({len(flagged)} service-days)")
        st.dataframe(flagged.sort_values("charge_date", ascending=False)[["charge_date", "service_name", "direction", "cost", "expected_cost", "deviation", "robust_z"]],
                     hide_index=True, width="stretch",
                     column_config={"charge_date": st.column_config.DateColumn("Date"),
                                    "cost": st.column_config.NumberColumn(f"Actual {currency}", format="%.0f"),
                                    "expected_cost": st.column_config.NumberColumn(f"Expected {currency}", format="%.0f"),
                                    "deviation": st.column_config.NumberColumn(f"Change {currency}", format="%+.0f"),
                                    "robust_z": st.column_config.NumberColumn("Robust z", format="%.1f")})  # fmt: skip

# ================================================================ Budget & scenarios
with tab_budget:
    outlook = D["ml_budget_outlook"]
    if outlook is None or outlook.empty or outlook["allocated_budget"].isna().all():
        st.info("No budget outlook for this data source (no budgets and/or no forecasts).")
    else:
        st.markdown("**Projected month-end cost = observed cost to date + forecast for the remaining days** (no double counting). "
                    "P(overrun) assumes a normal distribution fitted to the summed 80% interval.")  # fmt: skip
        months = sorted(outlook["month"].unique())
        mth = st.selectbox("Month", months, format_func=lambda d: f"{pd.Timestamp(d):%B %Y}")
        o = outlook[outlook["month"] == mth].sort_values("projected_cost", ascending=False)
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=o["segment"],
                y=o["actual_to_date"],
                name="Observed to date",
                marker={"color": ACTUAL},
            )
        )
        fig.add_trace(go.Bar(x=o["segment"], y=o["forecast_remaining"], name="Forecast (remaining days)", marker={"color": SERIES[0]},
                             error_y={"type": "data", "symmetric": False, "array": o["projected_p90"] - o["projected_cost"],
                                      "arrayminus": o["projected_cost"] - o["projected_p10"], "color": ACTUAL, "thickness": 1.5}))  # fmt: skip
        fig.add_trace(go.Scatter(x=o["segment"], y=o["allocated_budget"], mode="markers", name="Allocated budget",
                                 marker={"symbol": "line-ew", "size": 60, "line": {"width": 3, "color": CRITICAL}}))  # fmt: skip
        fig.update_layout(
            barmode="stack",
            title=f"Projected month-end Usage cost vs. budget · {pd.Timestamp(mth):%B %Y}",
            hovermode="closest",
        )
        st.plotly_chart(style(fig, 400, currency), width="stretch")
        show = outlook.assign(
            status=lambda d: d["status"].map(lambda s: f"{STATUS.get(s, '•')} {s}")
        )
        st.dataframe(show[["month", "segment", "actual_to_date", "forecast_remaining", "projected_cost", "allocated_budget", "overrun_probability", "status"]],
                     hide_index=True, width="stretch",
                     column_config={"month": st.column_config.DateColumn("Month", format="MMM YYYY"),
                                    "actual_to_date": st.column_config.NumberColumn("Observed", format="%.0f"),
                                    "forecast_remaining": st.column_config.NumberColumn("Forecast rest", format="%.0f"),
                                    "projected_cost": st.column_config.NumberColumn("Projected", format="%.0f"),
                                    "allocated_budget": st.column_config.NumberColumn("Budget", format="%.0f"),
                                    "overrun_probability": st.column_config.ProgressColumn("P(overrun)", min_value=0, max_value=1, format="%.2f")})  # fmt: skip

        st.divider()
        st.subheader("Cost-reduction what-if (hypothetical estimate)")
        st.warning("These are **hypothetical estimates** from simple assumptions, not realised savings. "
                   "Off-hours assumes non-prod EC2/RDS/EKS run 12 h on weekdays and 0 h at weekends; rightsizing applies to "
                   "EC2 cost left after scheduling; shares come from the last 28 days of observed Usage cost.")  # fmt: skip
        c1, c2, c3 = st.columns(3)
        rightsizing = c1.slider("EC2 rightsizing (% of EC2 cost)", 0, 40, 10)
        offhours = c2.checkbox("Schedule non-prod compute off nights & weekends", value=True)
        s3_pct = c3.slider("S3 lifecycle / tiering (% of S3 cost)", 0, 50, 0)
        nxt = outlook[outlook["month"] == months[0]]
        est = savings.estimate(
            daily, float(nxt["projected_cost"].sum()), rightsizing, offhours, s3_pct
        )
        budget_next = nxt["allocated_budget"].sum()
        m1, m2, m3 = st.columns(3)
        m1.metric("Projected (no action)", money(est["forecast_before"]))
        m2.metric(
            "Projected with what-if",
            money(est["forecast_after"]),
            f"-{money(est['savings'])} ({est['savings_share'] * 100:.1f}%)",
            delta_color="inverse",
        )
        m3.metric("Allocated budget", money(budget_next))
        st.caption("Note: applies the saving share to the whole projected month, including days already observed — an upper "
                   "bound for a mid-month decision.")  # fmt: skip

st.caption(
    f"Data source: {kind}. Built with PySpark/pandas · SQL · Prophet · XGBoost · MLflow · Streamlit."
)

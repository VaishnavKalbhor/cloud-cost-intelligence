"""Anomaly-detection comparison: rolling median/MAD (A) vs forecast residual (B).

* selection run (selection seeds): every predetermined threshold candidate in
  configs/experiments.yaml is scored; the best mean event-F1 per method is written to
  results/anomaly/selected_thresholds.json.
* evaluation run (held-out seeds): requires the freeze file and the selected thresholds;
  reports the selected setting as the headline and all candidates as a sensitivity table.

Detection uses the Silver/Gold Usage cost per service produced by the real pipeline (so
duplicate ingestion is removed and credits are excluded before detection). Labels are only
loaded in the evaluation step.

Usage:
  python experiments/run_anomaly.py --seeds selection
  python experiments/run_anomaly.py --seeds evaluation
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
CFG_PATH = REPO / "configs" / "experiments.yaml"
OUT = REPO / "results" / "anomaly"
METHOD_COLORS = {"rolling": "#257de0", "residual": "#f47230"}


def score_dataset(scenario: str, seed: int) -> dict:
    os.environ["CCIP_DISABLE_MLFLOW"] = "1"
    from ccip.anomaly import detector
    from ccip.data.synthetic import generate
    from ccip.pipeline import pandas_pipeline as pp

    cfg = yaml.safe_load(CFG_PATH.read_text())
    t0 = time.time()
    ds = generate(seed=seed, scenario=scenario, **cfg["data_window"])
    tmp = REPO / ".cache" / f"anom_{scenario}_{seed}"
    paths = ds.write_csv(tmp / "raw", tmp / "labels")
    silver, _ = pp.build_silver(pp.build_bronze(tmp / "raw"))
    gold = pp.build_gold(silver)
    daily = gold["gold_daily_cost"]
    timings = {}
    scored = {}
    t = time.time()
    scored["rolling"] = detector.detect(daily, method="rolling")
    timings["rolling"] = time.time() - t
    t = time.time()
    scored["residual"] = detector.detect(
        daily, method="residual", refit_days=cfg["anomaly_detection"]["residual_refit_days"]
    )
    timings["residual"] = time.time() - t
    return {"scenario": scenario, "seed": seed, "scored": scored, "events_path": str(paths["events"]),
            "timings": timings, "seconds": time.time() - t0}  # fmt: skip


def evaluate_all(results: list[dict], candidates: dict) -> tuple[pd.DataFrame, dict]:
    from ccip.anomaly.detector import flag
    from ccip.anomaly.evaluation import evaluate

    rows, details = [], {}
    for r in results:
        events = pd.read_csv(r["events_path"])  # ground truth: evaluation only
        for method, scored in r["scored"].items():
            for c in candidates[method]:
                z = c.get("z", c.get("k"))
                s = scored.assign(is_anomaly=flag(scored, z, c["min_abs"], c["min_rel"]))
                res = evaluate(s, events)
                rows.append({"scenario": r["scenario"], "seed": r["seed"], "method": method, "candidate": c["name"],
                             **{k: v for k, v in res["summary"].items() if k != "false_alert_causes"},
                             **{f"fa_{k}": v for k, v in res["summary"]["false_alert_causes"].items()}})  # fmt: skip
                details[(r["scenario"], r["seed"], method, c["name"])] = (s, res, events)
    return pd.DataFrame(rows).fillna(
        {c: 0 for c in ["fa_noise", "fa_legitimate_change", "fa_data_quality"]}
    ), details


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="selection", choices=["dev", "selection", "evaluation"])
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    cfg = yaml.safe_load(CFG_PATH.read_text())
    acfg = cfg["anomaly_detection"]
    OUT.mkdir(parents=True, exist_ok=True)
    sel_path = OUT / "selected_thresholds.json"
    if args.seeds == "evaluation":
        import hashlib

        frozen = json.loads((REPO / "results" / "forecasting" / "freeze.json").read_text())
        if (
            frozen["config_sha256"] != hashlib.sha256(CFG_PATH.read_bytes()).hexdigest()
            or not sel_path.exists()
        ):
            raise SystemExit(
                "Refused: config changed since freeze, or thresholds not selected yet."
            )
    out = OUT / args.seeds
    out.mkdir(parents=True, exist_ok=True)

    jobs = [(sc, seed) for sc in acfg["scenarios"] for seed in cfg["seeds"][args.seeds]]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(score_dataset, *zip(*jobs, strict=True)))
    for r in results:
        print(
            f"{r['scenario']:13s} seed {r['seed']}: rolling {r['timings']['rolling']:.1f}s, residual {r['timings']['residual']:.1f}s"
        )
    metrics, details = evaluate_all(results, acfg["candidates"])
    metrics.to_csv(out / "candidate_metrics.csv", index=False)
    cols = ["event_recall", "episode_precision", "event_f1", "false_alerts_per_month", "day_precision",
            "day_recall", "false_positive_rate", "median_delay_days", "fa_noise", "fa_legitimate_change", "fa_data_quality"]  # fmt: skip
    table = metrics.groupby(["method", "candidate"])[cols].mean().reset_index()
    table.to_csv(out / "candidate_summary.csv", index=False)
    print(table.round(3).to_string(index=False))

    if args.seeds in ("dev", "selection"):
        chosen = {
            m: str(g.sort_values("event_f1", ascending=False).iloc[0]["candidate"])
            for m, g in table.groupby("method")
        }
        target = (
            sel_path if args.seeds == "selection" else out / "dev_selected.json"
        )  # dev: only to exercise the code
        target.write_text(json.dumps({"selected_on": f"{args.seeds} seeds", "metric": acfg["selection_metric"], "selected": chosen,
                                      "selection_table": table.round(4).to_dict(orient="records")}, indent=2))  # fmt: skip
        print("selected:", chosen)
        if args.seeds == "selection":
            return
    else:
        chosen = json.loads(sel_path.read_text())["selected"]
    from ccip.anomaly.evaluation import structural_alerting

    ev_frames, ep_frames, struct = [], [], []
    for (sc, seed, method, cand), (s, res, events) in details.items():
        if chosen[method] != cand:
            continue
        ev_frames.append(res["events"].assign(scenario=sc, seed=seed, method=method))
        ep_frames.append(res["episodes"].assign(scenario=sc, seed=seed, method=method))
        struct.append(structural_alerting(s, events).assign(scenario=sc, seed=seed, method=method))
    ev = pd.concat(ev_frames, ignore_index=True)
    ep = pd.concat(ep_frames, ignore_index=True)
    st = pd.concat(struct, ignore_index=True)
    ev.to_csv(out / "event_outcomes.csv", index=False)
    ep.to_csv(out / "alert_episodes.csv", index=False)
    st.to_csv(out / "structural_change_alerting.csv", index=False)
    headline = metrics[metrics.apply(lambda r: chosen[r["method"]] == r["candidate"], axis=1)]
    head = headline.groupby(["method", "scenario"])[cols].agg(["mean", "std"])
    head.columns = [f"{a}_{b}" for a, b in head.columns]
    head.reset_index().to_csv(out / "headline_by_scenario.csv", index=False)
    ev["size_bucket"] = pd.cut(
        ev["relative_size"],
        [0, 0.1, 0.3, np.inf],
        labels=["small(<10%)", "medium(10-30%)", "large(>30%)"],
    )
    by_type = ev[ev["scorable"]].groupby(["method", "type"]).agg(events=("detected", "size"), recall=("detected", "mean"),
                                                                  median_delay=("delay_days", "median")).reset_index()  # fmt: skip
    by_size = (
        ev[ev["scorable"]]
        .groupby(["method", "size_bucket"], observed=True)
        .agg(events=("detected", "size"), recall=("detected", "mean"))
        .reset_index()
    )
    by_type.to_csv(out / "recall_by_type.csv", index=False)
    by_size.to_csv(out / "recall_by_size.csv", index=False)
    st_sum = st.groupby(["method", "type"]).agg(changes=("alert_days_next_60d", "size"), mean_alert_days=("alert_days_next_60d", "mean"),
                                               max_alert_days=("alert_days_next_60d", "max")).reset_index()  # fmt: skip
    st_sum.to_csv(out / "structural_change_summary.csv", index=False)
    missed = ev[ev["scorable"] & ~ev["detected"]].sort_values("relative_size").head(12)
    missed.to_csv(out / "missed_examples.csv", index=False)
    fps = ep[ep["cause"] != "true_anomaly"].head(30)
    fps.to_csv(out / "false_alert_examples.csv", index=False)
    print(head.round(3).to_string())
    print(by_type.round(3).to_string(index=False))
    print(by_size.round(3).to_string(index=False))
    print(st_sum.round(2).to_string(index=False))
    plots(metrics, ev, details, chosen, out)
    (out / "run_info.json").write_text(json.dumps({"seeds": cfg["seeds"][args.seeds], "selected": chosen,
                                                   "runtime_seconds": round(time.time() - t0, 1)}, indent=2))  # fmt: skip


def plots(metrics: pd.DataFrame, ev: pd.DataFrame, details: dict, chosen: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = (
        metrics.groupby(["method", "candidate"])[
            ["event_recall", "episode_precision", "false_alerts_per_month"]
        ]
        .mean()
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for m, g in t.groupby("method"):
        ax.scatter(
            g["false_alerts_per_month"], g["event_recall"], s=60, color=METHOD_COLORS[m], label=m
        )
        for r in g.itertuples():
            ax.annotate(r.candidate + (" *" if chosen[m] == r.candidate else ""), (r.false_alerts_per_month, r.event_recall),
                        fontsize=7, xytext=(4, 3), textcoords="offset points")  # fmt: skip
    ax.set_xlabel("false alert episodes per month (all services)")
    ax.set_ylabel("event recall")
    ax.set_title(
        "Alert fatigue vs missed anomalies (evaluation seeds; * = selected)", fontsize=9, loc="left"
    )
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "threshold_tradeoff.png", dpi=120)
    plt.close(fig)

    by = ev[ev["scorable"]].groupby(["type", "method"])["detected"].mean().unstack()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(by))
    for i, m in enumerate(by.columns):
        ax.bar(x + (i - 0.5) * 0.38, 100 * by[m], 0.36, color=METHOD_COLORS[m], label=m)
    ax.set_xticks(x, by.index, fontsize=8)
    ax.set_ylabel("event recall (%)")
    ax.set_title(
        "Recall by anomaly type (selected thresholds, evaluation seeds)", fontsize=9, loc="left"
    )
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "recall_by_type.png", dpi=120)
    plt.close(fig)

    key = next(
        k
        for k in details
        if k[0] == "D_anomalies" and k[2] == "rolling" and k[3] == chosen["rolling"]
    )
    sc, seed = key[0], key[1]
    events = details[key][2]
    services = ["Amazon EC2", "Amazon RDS"]
    fig, axes = plt.subplots(len(services), 1, figsize=(11, 3 * len(services)))
    for ax, svc in zip(axes, services, strict=True):
        for method in ("rolling", "residual"):
            s = details[(sc, seed, method, chosen[method])][0]
            s = s[s["service_name"] == svc]
            if method == "rolling":
                ax.plot(s["charge_date"], s["cost"], color="#4d4d4d", lw=0.9, label="Usage cost")
            f = s[s["is_anomaly"]]
            ax.scatter(f["charge_date"], f["cost"], s=28 if method == "rolling" else 12, color=METHOD_COLORS[method],
                       label=f"{method} alert", zorder=3)  # fmt: skip
        for e in events[
            (events["service_name"] == svc) & (events["category"] != "data_quality")
        ].itertuples():
            color = "#ec4647" if e.category == "spending_anomaly" else "#00b894"
            ax.axvspan(
                pd.Timestamp(e.start_date),
                pd.Timestamp(e.end_date) + pd.Timedelta(days=1),
                color=color,
                alpha=0.25,
            )
        ax.set_title(
            f"{svc} - {sc} seed {seed} (red = labelled anomaly, green = legitimate change)",
            fontsize=9,
            loc="left",
        )
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "detector_examples.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()

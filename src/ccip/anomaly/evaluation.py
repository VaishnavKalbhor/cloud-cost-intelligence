"""Evaluate anomaly flags against ground-truth events (synthetic data only).

Definitions
* Alert episode: consecutive flagged days of one service (a 1-day gap still merges).
* Event detected: at least one flagged day of the same service inside [start_date, end_date].
  Detection delay = first flagged day - start_date (days).
* Episode precision: an episode is a true positive when it overlaps a spending-anomaly window
  of the same service; otherwise it is a false alert. False alerts are attributed to the
  nearest explanation: legitimate change (within 60 days after its start), data-quality
  event (overlapping), else "noise".
* Day level: precision/recall over service-days, false-positive rate over scorable normal days.
* Alerts per month: false alert episodes per 30.44 scored days (all services together).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def episodes(flags: pd.DataFrame, by: str = "service_name") -> pd.DataFrame:
    rows = []
    for seg, g in flags.sort_values("charge_date").groupby(by):
        dates = pd.DatetimeIndex(g["charge_date"])
        start = prev = dates[0]
        for d in dates[1:]:
            if (d - prev).days > 2:
                rows.append({by: seg, "start": start, "end": prev})
                start = d
            prev = d
        rows.append({by: seg, "start": start, "end": prev})
    return pd.DataFrame(rows, columns=[by, "start", "end"])


def _windows(events: pd.DataFrame, category: str, by: str) -> pd.DataFrame:
    e = events[events["category"] == category].copy()
    e["start"] = pd.to_datetime(e["start_date"])
    e["end"] = pd.to_datetime(e["end_date"])
    return e


def evaluate(scored: pd.DataFrame, events: pd.DataFrame, by: str = "service_name") -> dict:
    """scored: detector output with charge_date, <by>, scorable, is_anomaly, cost."""
    flags = scored[scored["is_anomaly"]]
    anom = _windows(events, "spending_anomaly", by)
    legit = _windows(events, "legitimate_change", by)
    dq = _windows(events, "data_quality", by)

    # --- event level
    ev_rows = []
    for e in anom.itertuples():
        f = flags[
            (flags[by] == getattr(e, by))
            & (flags["charge_date"] >= e.start)
            & (flags["charge_date"] <= e.end)
        ]
        ser = scored[(scored[by] == getattr(e, by)) & (scored["charge_date"] < e.start)]
        base = ser[ser["charge_date"] >= e.start - pd.Timedelta(days=28)]["cost"].median()
        rel = abs(e.magnitude_per_day) / base if base and base > 0 else np.nan
        scorable = bool(scored[(scored[by] == getattr(e, by)) & (scored["charge_date"] >= e.start)
                               & (scored["charge_date"] <= e.end)]["scorable"].any())  # fmt: skip
        ev_rows.append({"event_id": e.event_id, "type": e.type, by: getattr(e, by), "start": e.start,
                        "magnitude_per_day": e.magnitude_per_day, "relative_size": rel, "scorable": scorable,
                        "detected": len(f) > 0,
                        "delay_days": (f["charge_date"].min() - e.start).days if len(f) else np.nan})  # fmt: skip
    ev = pd.DataFrame(ev_rows)

    # --- episode level
    ep = episodes(flags, by) if len(flags) else pd.DataFrame(columns=[by, "start", "end"])
    causes = []
    for p in ep.itertuples():
        seg = getattr(p, by)
        if ((anom[by] == seg) & (anom["start"] <= p.end) & (anom["end"] >= p.start)).any():
            causes.append("true_anomaly")
        elif (
            (dq[by].isin([seg, "ALL"]))
            & (dq["start"] <= p.end)
            & (dq["end"] >= p.start)
            & (dq["type"] != "late_arriving_records")
        ).any():
            causes.append("data_quality")
        elif (
            (legit[by].isin([seg, "ALL"]))
            & (legit["start"] <= p.end)
            & (legit["start"] + pd.Timedelta(days=60) >= p.start)
        ).any():
            causes.append("legitimate_change")
        else:
            causes.append("noise")
    ep["cause"] = causes

    # --- day level
    truth = set()
    for e in anom.itertuples():
        for d in pd.date_range(e.start, e.end):
            truth.add((d, getattr(e, by)))
    sc = scored[scored["scorable"]]
    is_true = pd.Series(
        [(d, s) in truth for d, s in zip(sc["charge_date"], sc[by], strict=True)], index=sc.index
    )
    tp = int((sc["is_anomaly"] & is_true).sum())
    fp = int((sc["is_anomaly"] & ~is_true).sum())
    fn = int((~sc["is_anomaly"] & is_true).sum())
    n_normal = int((~is_true).sum())
    scored_days = sc["charge_date"].nunique()

    n_ep = len(ep)
    tp_ep = int((ep["cause"] == "true_anomaly").sum()) if n_ep else 0
    det = ev[ev["scorable"]] if len(ev) else ev
    recall = float(det["detected"].mean()) if len(det) else np.nan
    precision = tp_ep / n_ep if n_ep else np.nan
    f1 = 2 * precision * recall / (precision + recall) if n_ep and recall and precision else 0.0
    out = {
        "events": len(ev),
        "events_scorable": len(det),
        "events_detected": int(det["detected"].sum()) if len(det) else 0,
        "event_recall": recall,
        "alert_episodes": n_ep,
        "episode_precision": precision,
        "event_f1": f1,
        "false_alert_episodes": n_ep - tp_ep,
        "false_alerts_per_month": (n_ep - tp_ep) / (scored_days / 30.44) if scored_days else np.nan,
        "false_alert_causes": ep[ep["cause"] != "true_anomaly"]["cause"].value_counts().to_dict()
        if n_ep
        else {},
        "day_precision": tp / (tp + fp) if tp + fp else np.nan,
        "day_recall": tp / (tp + fn) if tp + fn else np.nan,
        "false_positive_rate": fp / n_normal if n_normal else np.nan,
        "median_delay_days": float(det.loc[det["detected"], "delay_days"].median())
        if len(det) and det["detected"].any()
        else np.nan,
    }
    return {"summary": out, "events": ev, "episodes": ep}


def structural_alerting(
    scored: pd.DataFrame, events: pd.DataFrame, by: str = "service_name", days: int = 60
) -> pd.DataFrame:
    """For each legitimate change, how many alert days in the following `days` days (repeated
    alerting on what becomes normal spend)."""
    legit = _windows(events, "legitimate_change", by)
    legit = legit[legit["type"] != "credit"]
    rows = []
    for e in legit.itertuples():
        seg = getattr(e, by)
        m = (scored["charge_date"] >= e.start) & (
            scored["charge_date"] < e.start + pd.Timedelta(days=days)
        )
        if seg != "ALL":
            m &= scored[by] == seg
        f = scored[m & scored["is_anomaly"]]
        rows.append({"type": e.type, by: seg, "start": e.start, "alert_days_next_60d": len(f),
                     "last_alert_after_days": (f["charge_date"].max() - e.start).days if len(f) else np.nan})  # fmt: skip
    return pd.DataFrame(rows)

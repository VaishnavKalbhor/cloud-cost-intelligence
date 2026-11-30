import numpy as np
import pandas as pd

from ccip import budget
from ccip.anomaly import detector


def _daily(weekly_series, spike_day=None, extra=0.0):
    s = weekly_series.copy()
    if spike_day is not None:
        s.iloc[spike_day] += extra
    return pd.DataFrame({"charge_date": s.index, "service_name": "Svc", "cost": s.to_numpy()})


def test_detects_injected_spike(weekly_series):
    scored = detector.detect(_daily(weekly_series, 400, 400.0))
    flagged = scored[scored["is_anomaly"]]
    assert weekly_series.index[400] in set(flagged["charge_date"])
    assert len(flagged) <= 3  # clean series otherwise


def test_clean_series_has_no_flags(weekly_series):
    scored = detector.detect(_daily(weekly_series))
    assert scored["is_anomaly"].sum() == 0


def test_new_service_is_not_flagged_during_warmup(weekly_series):
    s = weekly_series.copy()
    s.iloc[:200] = 0.0  # service launched on day 200
    scored = detector.detect(
        pd.DataFrame({"charge_date": s.index, "service_name": "New", "cost": s.to_numpy()})
    )
    assert not scored.loc[scored["charge_date"] < s.index[235], "is_anomaly"].any()


def test_evaluate_counts():
    labels = pd.DataFrame({"start_date": pd.to_datetime(["2025-01-10", "2025-02-01"]),
                           "end_date": pd.to_datetime(["2025-01-11", "2025-02-01"]),
                           "service_name": ["A", "B"]})  # fmt: skip
    flags = pd.DataFrame(
        {"charge_date": pd.to_datetime(["2025-01-11", "2025-03-01"]), "service_name": ["A", "A"]}
    )
    ev = detector.evaluate(flags, labels)
    assert ev["detected_events"] == 1 and ev["precision"] == 0.5 and ev["event_recall"] == 0.5
    assert len(ev["missed_events"]) == 1


def test_overrun_probability_monotonic():
    probs = [
        budget.overrun_probability(f, f - 100, f + 100, 1000) for f in (800, 950, 1000, 1050, 1200)
    ]
    assert probs == sorted(probs)
    assert np.isclose(probs[2], 0.5)


def test_monthly_outlook_only_full_months():
    ds = pd.date_range("2026-12-01", "2027-01-15", freq="D")
    fc = pd.DataFrame(
        {"segment": "Eng", "ds": ds, "yhat": 100.0, "yhat_lower": 90.0, "yhat_upper": 110.0}
    )
    budgets = pd.DataFrame(
        {"department": ["Eng"], "month": [pd.Timestamp("2026-12-01")], "allocated_budget": [2000.0]}
    )
    out = budget.monthly_outlook(fc, budgets)
    assert list(out["month"]) == [pd.Timestamp("2026-12-01")]  # January is partial -> excluded
    assert out["forecast_cost"].iloc[0] == 3100.0
    assert out["status"].iloc[0] == "LIKELY OVERRUN"

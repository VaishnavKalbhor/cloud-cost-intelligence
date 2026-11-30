import numpy as np
import pandas as pd

from ccip.anomaly import detector
from ccip.anomaly.evaluation import episodes, evaluate


def _frame(s, name="Svc"):
    return pd.DataFrame({"charge_date": s.index, "service_name": name, "cost": s.to_numpy()})


def test_detects_spike_and_drop_two_sided(weekly_series):
    s = weekly_series.copy()
    s.iloc[400] += 400.0
    s.iloc[450] *= 0.3
    scored = detector.detect(_frame(s))
    flagged = scored[scored["is_anomaly"]].set_index("charge_date")
    assert s.index[400] in flagged.index and flagged.loc[s.index[400], "direction"] == "up"
    assert s.index[450] in flagged.index and flagged.loc[s.index[450], "direction"] == "down"
    assert len(flagged) <= 2 + 1  # at most one extra alert elsewhere on a clean series


def test_clean_series_has_no_flags(weekly_series):
    assert detector.detect(_frame(weekly_series))["is_anomaly"].sum() == 0


def test_rolling_detector_uses_only_past(weekly_series):
    """Changing future values must not change today's score (detector runs daily)."""
    a = detector.score_series(weekly_series)
    t = weekly_series.index[350]
    tampered = weekly_series.copy()
    tampered[tampered.index > t] *= 3
    b = detector.score_series(tampered)
    pd.testing.assert_frame_equal(a.loc[:t], b.loc[:t])


def test_residual_detector_uses_only_past(weekly_series):
    a = detector.score_series_residual(weekly_series, refit_days=60)
    t = weekly_series.index[320]
    tampered = weekly_series.copy()
    tampered[tampered.index > t] *= 3
    b = detector.score_series_residual(tampered, refit_days=60)
    pd.testing.assert_frame_equal(a.loc[:t], b.loc[:t])


def test_new_service_not_flagged_during_warmup(weekly_series):
    s = weekly_series.copy()
    s.iloc[:200] = 0.0
    scored = detector.detect(_frame(s, "New"))
    assert not scored.loc[scored["charge_date"] < s.index[235], "is_anomaly"].any()


def test_relative_threshold_floor():
    scored = pd.DataFrame({"scorable": [True, True], "robust_z": [8.0, 8.0], "deviation": [60.0, 60.0],
                           "expected_cost": [1000.0, 100.0]})  # fmt: skip
    # 60 is above the 50 absolute floor, but below 10% of 1000 -> only the second row flags
    assert detector.flag(scored, 5.0, 50.0, 0.10).tolist() == [False, True]


def test_evaluation_hand_example():
    days = pd.date_range("2025-01-01", periods=60)
    scored = pd.DataFrame({"charge_date": np.tile(days, 1), "service_name": "A", "scorable": True, "cost": 100.0,
                           "is_anomaly": False})  # fmt: skip
    scored.loc[
        scored["charge_date"].isin(pd.to_datetime(["2025-01-11", "2025-01-12", "2025-02-20"])),
        "is_anomaly",
    ] = True
    events = pd.DataFrame([
        {"event_id": "E1", "category": "spending_anomaly", "type": "sustained", "start_date": "2025-01-10", "end_date": "2025-01-14",
         "service_name": "A", "magnitude_per_day": 50.0},
        {"event_id": "E2", "category": "spending_anomaly", "type": "drop", "start_date": "2025-02-01", "end_date": "2025-02-02",
         "service_name": "A", "magnitude_per_day": -30.0},
    ])  # fmt: skip
    res = evaluate(scored, events)
    s = res["summary"]
    assert s["events_detected"] == 1 and s["event_recall"] == 0.5
    assert (
        s["alert_episodes"] == 2 and s["episode_precision"] == 0.5
    )  # Jan 11-12 = one episode (TP), Feb 20 = FP
    assert s["median_delay_days"] == 1.0
    assert s["day_recall"] == 2 / 7 and s["day_precision"] == 2 / 3
    assert s["false_alert_causes"] == {"noise": 1}


def test_episodes_merge_one_day_gaps():
    f = pd.DataFrame(
        {
            "charge_date": pd.to_datetime(["2025-01-01", "2025-01-03", "2025-01-10"]),
            "service_name": "A",
        }
    )
    assert len(episodes(f)) == 2

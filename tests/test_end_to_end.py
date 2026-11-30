"""Integration: generate -> pipeline -> train (quick) -> dashboard renders without errors."""

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from ccip.io import read_table, write_table
from ccip.train import run_training


@pytest.fixture(scope="module")
def trained(tmp_path_factory, pandas_outputs, raw_dir):
    _, silver, gold, dq = pandas_outputs
    base = tmp_path_factory.mktemp("e2e")
    processed = base / "processed"
    for name, df in {**silver, **gold}.items():
        write_table(df, name, processed)
    (processed / "run_metadata.json").write_text(
        json.dumps({"source": "synthetic", "description": "test", "data_quality": dq}, default=str)
    )
    summary = run_training(processed, base / "reports", raw_dir.parent / "labels", quick=True)
    return processed, base, summary


def test_training_workflow(trained):
    processed, base, summary = trained
    assert set(summary["selected_model_per_horizon"]) == {"7", "30", "90"}
    fc = read_table("ml_forecasts", processed)
    assert {"total", "service", "department"} <= set(fc["segment_type"])
    assert (fc.groupby(["segment_type", "segment", "model"]).size() == 90).all()
    assert (fc["yhat_lower"] <= fc["yhat_upper"]).all()
    assert summary["anomaly_evaluation"]["events"] == 6
    outlook = read_table("ml_budget_outlook", processed)
    assert not outlook.empty and (outlook["projected_cost"] >= outlook["actual_to_date"]).all()
    assert (base / "reports" / "results.md").exists()


APP = str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py")


def _apptest(path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("CCIP_PROCESSED_DIR", str(path))
    return AppTest.from_file(APP, default_timeout=180).run()


def test_dashboard_renders_synthetic_results(trained, monkeypatch):
    processed, _, _ = trained
    at = _apptest(processed, monkeypatch)
    assert not at.exception, [e.value for e in at.exception]
    labels = [m.label for m in at.metric]
    assert any("Usage cost" in label for label in labels)
    # totals shown equal the pipeline output
    daily = read_table("gold_daily_cost", processed)
    usage = daily[daily["charge_category"] == "Usage"]
    last = usage["charge_date"].max()
    month = usage[usage["charge_date"] >= last.to_period("M").to_timestamp()]["cost"].sum()
    assert at.metric[0].value == f"€{month:,.0f}"
    at.sidebar.multiselect[1].set_value([sorted(usage["department"].unique())[0]]).run()
    assert not at.exception


def test_dashboard_pipeline_only_source(tmp_path, pandas_outputs, monkeypatch):
    """External data without forecasts/budgets: dashboard must show empty states, not crash."""
    _, silver, gold, dq = pandas_outputs
    p = tmp_path / "processed"
    for name, df in {**silver, **gold}.items():
        write_table(df, name, p)
    shutil.rmtree(p / "silver_budgets.parquet", ignore_errors=True)
    write_table(
        pd.DataFrame(columns=["department", "month", "allocated_budget", "currency"]),
        "silver_budgets",
        p,
    )
    (p / "run_metadata.json").write_text(
        json.dumps({"source": "external", "description": "test", "data_quality": dq}, default=str)
    )
    at = _apptest(p, monkeypatch)
    assert not at.exception, [e.value for e in at.exception]
    assert any("not available" in str(m.value) for m in at.metric)

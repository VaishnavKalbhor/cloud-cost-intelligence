"""Quick end-to-end smoke test of the training workflow (tiny grids, 2 folds)."""

import json

from ccip.io import read_table, write_table
from ccip.train import run_training


def test_training_workflow(tmp_path, pandas_outputs, raw_dir):
    _, silver, gold, _ = pandas_outputs
    processed = tmp_path / "processed"
    for name, df in {**silver, **gold}.items():
        write_table(df, name, processed)
    summary = run_training(processed, tmp_path / "reports", raw_dir, quick=True)

    assert set(summary["selected_model_per_horizon"]) == {"7", "30", "90"}
    fc = read_table("ml_forecasts", processed)
    assert {"total", "service", "department"} <= set(fc["segment_type"])
    assert (fc.groupby(["segment_type", "segment", "model"]).size() == 90).all()
    assert (fc["yhat_lower"] <= fc["yhat_upper"]).all()
    assert summary["anomaly_evaluation"]["labelled_events"] == 6
    assert not read_table("ml_budget_outlook", processed).empty
    assert json.loads((tmp_path / "reports" / "model_selection.json").read_text())["models"]
    assert (tmp_path / "reports" / "results.md").exists()

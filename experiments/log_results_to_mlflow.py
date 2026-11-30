"""Re-log saved forecasting results (seed_metrics.csv + run_info.json) into MLflow.

Used once after the local mlflow.db was deleted by mistake after the evaluation run; the
metrics themselves come unchanged from results/forecasting/<seed_set>/.
Usage: python experiments/log_results_to_mlflow.py evaluation
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_forecasting import OUT, log_mlflow  # noqa: E402

seed_set = sys.argv[1] if len(sys.argv) > 1 else "evaluation"
d = OUT / seed_set
seed_level = pd.read_csv(d / "seed_metrics.csv")
info = json.loads((d / "run_info.json").read_text())
print(
    "MLflow runs logged:",
    log_mlflow(seed_level, info["best_params"], f"{seed_set} (re-logged from saved results)"),
)

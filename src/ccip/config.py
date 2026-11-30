"""Central configuration: paths, table names and modelling constants."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _path_from_env(var: str, default: Path) -> Path:
    value = os.environ.get(var)
    return Path(value) if value else default


RAW_DIR = _path_from_env("CCIP_RAW_DIR", REPO_ROOT / "data" / "raw")
LABELS_DIR = _path_from_env("CCIP_LABELS_DIR", REPO_ROOT / "data" / "labels")
PROCESSED_DIR = _path_from_env("CCIP_PROCESSED_DIR", REPO_ROOT / "data" / "processed")
REPORTS_DIR = _path_from_env("CCIP_REPORTS_DIR", REPO_ROOT / "reports")
SQL_DIR = REPO_ROOT / "sql"

# Raw file names (written by the generator / expected by ingestion)
RAW_BILLING = "billing.csv"
RAW_RESOURCES = "resources.csv"
RAW_BUDGETS = "budgets.csv"
RAW_METADATA = "metadata.json"  # data source description shown by the dashboard
LABELS_EVENTS = "events.csv"  # synthetic ground truth (separate folder), never a model input

# Medallion table names
BRONZE_TABLES = ("bronze_billing", "bronze_resources", "bronze_budgets")
SILVER_TABLES = ("silver_billing", "silver_resources", "silver_budgets", "silver_quarantine")
GOLD_TABLES = (
    "gold_daily_cost",
    "gold_daily_total",
    "gold_monthly_department",
    "gold_monthly_service",
    "gold_resource_cost",
)

# Forecasting
HORIZONS = (7, 30, 90)
MAX_HORIZON = max(HORIZONS)
SEASON_LENGTH = 7  # weekly seasonality for the seasonal naive baseline


@dataclass(frozen=True)
class BacktestConfig:
    n_folds: int = 6
    step_days: int = 30
    horizon: int = MAX_HORIZON
    min_train_days: int = 365


@dataclass(frozen=True)
class AnomalyConfig:
    # Defaults = candidate "z5_abs50_rel10", selected on the selection seeds
    # (results/anomaly/selected_thresholds.json) before the held-out evaluation.
    z_threshold: float = 5.0
    min_abs_deviation: float = 50.0  # currency/day
    min_rel_deviation: float = 0.10  # and at least 10% of the expected daily cost
    mad_window: int = 56
    warmup_days: int = 35


@dataclass(frozen=True)
class Settings:
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    anomaly: AnomalyConfig = field(default_factory=AnomalyConfig)
    random_seed: int = 42
    mlflow_experiment: str = os.environ.get("CCIP_MLFLOW_EXPERIMENT", "ccip-forecasting")


SETTINGS = Settings()

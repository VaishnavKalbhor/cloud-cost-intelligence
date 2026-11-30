"""Thin MLflow wrapper: logs to Databricks when running there, to ./mlflow.db locally,
and silently does nothing if MLflow is not installed."""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

from ccip import config

try:
    import mlflow
except ImportError:  # pragma: no cover
    mlflow = None


def enabled() -> bool:
    return mlflow is not None and os.environ.get("CCIP_DISABLE_MLFLOW") != "1"


def setup(experiment: str | None = None) -> None:
    if not enabled():
        return
    on_databricks = "DATABRICKS_RUNTIME_VERSION" in os.environ or Path("/databricks").exists()
    if not on_databricks and not os.environ.get("MLFLOW_TRACKING_URI"):
        # local SQLite backend (the plain file store is deprecated in recent MLflow)
        mlflow.set_tracking_uri(f"sqlite:///{(config.REPO_ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment(experiment or config.SETTINGS.mlflow_experiment)


@contextlib.contextmanager
def run(name: str, nested: bool = False, tags: dict | None = None) -> Iterator[None]:
    if not enabled():
        yield
        return
    with mlflow.start_run(run_name=name, nested=nested, tags=tags or {}):
        yield


def log_params(params: dict) -> None:
    if enabled():
        mlflow.log_params({k: v for k, v in params.items() if v is not None})


def log_metrics(metrics: dict, step: int | None = None) -> None:
    if enabled():
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()}, step=step)


def log_dict(data: dict, filename: str) -> None:
    if enabled():
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / filename
            p.write_text(json.dumps(data, indent=2, default=str))
            mlflow.log_artifact(str(p))


def log_artifact(path: Path) -> None:
    if enabled():
        mlflow.log_artifact(str(path))

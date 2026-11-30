"""Smoke-run the Databricks notebooks locally with a stubbed Databricks runtime.

Executes notebooks/0*.py cell by cell against a local SparkSession, with:
  * `dbutils` stubbed (widgets, notebook path, fs.ls, restartPython),
  * `display()` printing a preview,
  * Unity Catalog emulated by `spark_catalog.<schema>` and Delta replaced by Parquet,
  * `/Volumes/...` paths redirected to a local folder.

It catches broken imports, typos and API misuse in the notebooks without a workspace.
It does NOT prove Databricks-specific behaviour (serverless limits, UC permissions).

Usage:  python scripts/run_notebooks_locally.py [--keep]
Requires Java 17+ and pyspark. Linux/macOS (needs a writable /Volumes).
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NOTEBOOKS = [
    "01_ingestion.py",
    "02_transformation.py",
    "03_eda.py",
    "04_forecasting.py",
    "05_evaluation.py",
]


class _Widgets:
    def __init__(self) -> None:
        self.values: dict[str, str] = {"catalog": "spark_catalog", "schema": "ccip"}

    def text(self, name, default, label=None):
        self.values.setdefault(name, default)

    def dropdown(self, name, default, choices, label=None):
        self.values.setdefault(name, default)

    def get(self, name):
        return self.values[name]


def make_dbutils(notebook_path: str) -> types.SimpleNamespace:
    ctx = types.SimpleNamespace(
        notebookPath=lambda: types.SimpleNamespace(get=lambda: notebook_path)
    )
    entry = types.SimpleNamespace(
        getDbutils=lambda: types.SimpleNamespace(
            notebook=lambda: types.SimpleNamespace(getContext=lambda: ctx)
        )
    )
    return types.SimpleNamespace(
        widgets=_Widgets(),
        notebook=types.SimpleNamespace(entry_point=entry),
        fs=types.SimpleNamespace(ls=lambda p: sorted(os.listdir(p))),
        library=types.SimpleNamespace(restartPython=lambda: None),
    )


def display(obj) -> None:
    head = (
        obj.limit(5).toPandas()
        if hasattr(obj, "toPandas")
        else getattr(obj, "head", lambda *_: obj)(5)
    )
    print(head if not isinstance(head, list) else head[:5])


def cells(path: Path) -> list[str]:
    return [c.strip() for c in path.read_text().split("# COMMAND ----------")]


def run_notebook(path: Path, ns: dict) -> None:
    for i, cell in enumerate(cells(path)):
        body = cell.replace("# Databricks notebook source", "").strip()
        if not body or body.startswith("# MAGIC %md") or body.startswith("# MAGIC %pip"):
            continue
        if body.startswith("# MAGIC %run ./_setup"):
            run_notebook(path.parent / "_setup.py", ns)
            continue
        if body.startswith("# MAGIC"):
            raise RuntimeError(f"{path.name} cell {i}: unsupported magic {body.splitlines()[0]}")
        print(f"--- {path.name} cell {i}")
        exec(compile(body, f"{path.name}[cell {i}]", "exec"), ns)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true", help="keep the emulated warehouse afterwards")
    args = ap.parse_args()

    sys.path.insert(0, str(REPO / "src"))
    os.environ["CCIP_DISABLE_MLFLOW"] = "1"
    from pyspark.sql import SparkSession

    warehouse = REPO / ".local_databricks"
    shutil.rmtree(warehouse, ignore_errors=True)
    spark = (
        SparkSession.builder.master("local[2]")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.sql.warehouse.dir", str(warehouse / "warehouse"))
        .getOrCreate()
    )
    spark.sql("CREATE DATABASE IF NOT EXISTS ccip")
    original_sql = spark.sql

    def sql(query: str, *a, **kw):
        if re.match(r"\s*CREATE (SCHEMA|VOLUME)", query, re.I):
            return original_sql("SELECT 1")
        query = query.replace("USING DELTA", "USING PARQUET").replace(
            "current_user()", "'local-user'"
        )
        if re.match(r"\s*CREATE TABLE", query, re.I):
            query = re.sub(r"\bNOT NULL\b", "", query)  # column constraints unsupported for parquet
        return original_sql(query, *a, **kw)

    spark.sql = sql
    Path("/Volumes/spark_catalog/ccip/files").mkdir(parents=True, exist_ok=True)

    # notebooks reference mlflow directly in 04 -> provide a no-op stand-in
    fake_mlflow = types.SimpleNamespace(
        set_experiment=lambda *a, **k: None,
        start_run=lambda *a, **k: __import__("contextlib").nullcontext(),
        log_params=lambda *a, **k: None,
        log_metrics=lambda *a, **k: None,
    )
    sys.modules["mlflow"] = fake_mlflow  # type: ignore[assignment]

    for nb in NOTEBOOKS:
        nb_path = f"/Users/local/cloud-cost-intelligence/notebooks/{nb[:-3]}"
        ns = {
            "spark": spark,
            "dbutils": make_dbutils(nb_path),
            "display": display,
            "__name__": "__main__",
        }
        # _setup computes REPO_ROOT as "/Workspace/..."; point it at the real repo instead
        os.makedirs("/Workspace/Users/local", exist_ok=True)
        link = Path("/Workspace/Users/local/cloud-cost-intelligence")
        if not link.exists():
            link.symlink_to(REPO)
        print(f"\n===== {nb} =====")
        run_notebook(REPO / "notebooks" / nb, ns)
    print("\nAll notebooks executed successfully.")
    if not args.keep:
        shutil.rmtree(warehouse, ignore_errors=True)


if __name__ == "__main__":
    main()

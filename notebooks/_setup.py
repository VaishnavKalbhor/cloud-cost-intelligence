# Databricks notebook source
# MAGIC %md
# MAGIC ### Shared setup (run via `%run ./_setup` from the other notebooks)
# MAGIC Makes the repo's `src/` importable on serverless compute (where the working directory
# MAGIC is not guaranteed) and defines the catalog / schema / volume paths.

# COMMAND ----------

import os
import sys

dbutils.widgets.text("catalog", "workspace", "Unity Catalog")  # noqa: F821
dbutils.widgets.text("schema", "ccip", "Schema")  # noqa: F821

CATALOG = dbutils.widgets.get("catalog")  # noqa: F821
SCHEMA = dbutils.widgets.get("schema")  # noqa: F821
FQ = f"{CATALOG}.{SCHEMA}"

_nb_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()  # noqa: F821
REPO_ROOT = "/Workspace" + _nb_path.rsplit("/notebooks/", 1)[0]
if f"{REPO_ROOT}/src" not in sys.path:
    sys.path.insert(0, f"{REPO_ROOT}/src")

VOLUME = f"/Volumes/{CATALOG}/{SCHEMA}/files"
RAW_DIR = f"{VOLUME}/input"
LABELS_DIR = f"{VOLUME}/labels"  # synthetic ground truth, kept outside the model inputs
PROCESSED_DIR = f"{VOLUME}/processed"
REPORTS_DIR = f"{VOLUME}/reports"
os.environ["MLFLOW_TRACKING_URI"] = "databricks"
os.environ["CCIP_MLFLOW_EXPERIMENT"] = (
    f"/Users/{spark.sql('SELECT current_user()').first()[0]}/ccip-forecasting"  # noqa: F821
)


def save_table(df, name: str) -> None:
    """Overwrite a Delta table in Unity Catalog."""
    (df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{FQ}.{name}"))


print(f"Repo: {REPO_ROOT}\nTarget: {FQ}\nVolume: {VOLUME}")

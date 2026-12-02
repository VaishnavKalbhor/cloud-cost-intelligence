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

dbutils.widgets.text("repo_root", "", "Repo root (only if auto-detect fails)")  # noqa: F821


def _find_repo_root() -> str:
    """Absolute path of the Git folder (serverless does not guarantee the working directory)."""
    manual = dbutils.widgets.get("repo_root").strip()  # noqa: F821
    if manual:
        return manual.rstrip("/")
    candidates = []
    try:
        nb = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()  # noqa: F821
        candidates.append("/Workspace" + nb.rsplit("/notebooks/", 1)[0])
    except Exception as exc:  # noqa: BLE001 - context API can be restricted on some compute
        print(f"notebook context unavailable ({type(exc).__name__}); trying the working directory")
    cwd = os.getcwd()
    if "/notebooks" in cwd:
        candidates.append(cwd.rsplit("/notebooks", 1)[0])
    candidates.append(os.path.dirname(cwd))
    for c in candidates:
        if os.path.isdir(os.path.join(c, "src", "ccip")):
            return c
    raise RuntimeError(f"Could not find the repo (tried {candidates}). Fill the 'repo_root' widget with the "
                       "Git folder path, e.g. /Workspace/Users/<you>/cloud-cost-intelligence")  # fmt: skip


REPO_ROOT = _find_repo_root()
if f"{REPO_ROOT}/src" not in sys.path:
    sys.path.insert(0, f"{REPO_ROOT}/src")

import pandas as _pd  # noqa: E402

if int(_pd.__version__.split(".")[0]) < 2:
    raise RuntimeError(f"pandas {_pd.__version__} found; this project needs pandas >= 2. In the notebook's "
                       "Environment side panel choose the newest base environment version, then re-run.")  # fmt: skip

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

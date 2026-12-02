# Databricks notebook source
# MAGIC %md
# MAGIC # 05 · Tuning, backtesting, anomalies, budget outlook → publish
# MAGIC
# MAGIC Runs the same tested workflow as `ccip train` locally (`ccip.train.run_training`):
# MAGIC tuning on a pre-backtest validation window → rolling-origin backtest (MAE/RMSE/WAPE at
# MAGIC 7/30/90 days) → model selection → forecasts with empirical intervals → anomaly
# MAGIC detection → budget outlook. Results are logged to MLflow, saved as Delta tables and
# MAGIC exported as Parquet to the volume for the Streamlit dashboard.

# COMMAND ----------

# MAGIC %pip install -q prophet xgboost plotly

# COMMAND ----------

dbutils.library.restartPython()  # noqa: F821

# COMMAND ----------

# MAGIC %run ./_setup

# COMMAND ----------

from pathlib import Path

from ccip import config
from ccip.io import read_table, write_table

# Export Silver/Gold to Parquet in the volume (input for the training workflow + dashboard)
for name in config.SILVER_TABLES + config.GOLD_TABLES:
    write_table(spark.table(f"{FQ}.{name}").toPandas(), name, Path(PROCESSED_DIR))  # noqa: F821
print("Exported to", PROCESSED_DIR)  # noqa: F821

# COMMAND ----------

from ccip.train import run_training

summary = run_training(Path(PROCESSED_DIR), Path(REPORTS_DIR), Path(LABELS_DIR))  # noqa: F821
print(summary["selected_model_per_horizon"])

# COMMAND ----------

# MAGIC %md ## Backtest metrics

# COMMAND ----------

ML_TABLES = ["ml_forecasts", "ml_backtest_metrics", "ml_backtest_predictions", "ml_segment_metrics",
             "ml_anomalies", "ml_anomaly_scores", "ml_budget_outlook", "ml_feature_importance"]  # fmt: skip
# ground-truth events (synthetic only) stay in the volume and are NOT published as a model table
for name in ML_TABLES:
    pdf = read_table(name, Path(PROCESSED_DIR))  # noqa: F821
    save_table(spark.createDataFrame(pdf), name)  # noqa: F821

display(spark.table(f"{FQ}.ml_backtest_metrics").orderBy("horizon", "wape"))  # noqa: F821

# COMMAND ----------

# MAGIC %md ## Anomalies and budget outlook

# COMMAND ----------

display(spark.table(f"{FQ}.ml_anomalies").orderBy("charge_date"))  # noqa: F821
display(spark.table(f"{FQ}.ml_budget_outlook").orderBy("month", "segment"))  # noqa: F821
print(summary["anomaly_evaluation"])

# COMMAND ----------

# MAGIC %md
# MAGIC ### Run the dashboard on these results
# MAGIC Download `/Volumes/<catalog>/<schema>/files/processed/` (Catalog Explorer → volume → download)
# MAGIC into the repo's `data/processed/` folder and run `streamlit run dashboard/app.py`.

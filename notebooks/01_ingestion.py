# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Ingestion → Bronze
# MAGIC
# MAGIC 1. Create the schema and a Unity Catalog volume for raw files.
# MAGIC 2. Land raw CSVs in the volume — either **generate** the synthetic FOCUS-style dataset
# MAGIC    (default) or upload a converted real FOCUS export (`ccip focus --input ...`) to `/input`.
# MAGIC 3. Ingest the files as-is into Bronze Delta tables with ingestion metadata.
# MAGIC
# MAGIC **Serverless setup:** in the Environment side panel pick the newest base environment. Only the
# MAGIC packages in the `%pip` cell are installed — never `pip install -r requirements.txt` here (it
# MAGIC contains pyspark, which must not be installed on serverless).

# COMMAND ----------

# MAGIC %pip install -q prophet xgboost plotly

# COMMAND ----------

dbutils.library.restartPython()  # noqa: F821

# COMMAND ----------

# MAGIC %run ./_setup

# COMMAND ----------

dbutils.widgets.dropdown("source", "synthetic", ["synthetic", "uploaded"], "Raw data source")  # noqa: F821
dbutils.widgets.dropdown("scenario", "reference", ["reference", "A_stable", "B_variable", "C_structural", "D_anomalies"], "Scenario")  # noqa: F821
SOURCE = dbutils.widgets.get("source")  # noqa: F821
SCENARIO = dbutils.widgets.get("scenario")  # noqa: F821

# COMMAND ----------

# MAGIC %md ## 1 · Schema, volume and table contracts (`sql/schema.sql`)

# COMMAND ----------

from ccip.pipeline import sql as sqlutil

for stmt in sqlutil.statements(
    sqlutil.render(sqlutil.load("schema.sql"), catalog=CATALOG, schema=SCHEMA)
):  # noqa: F821
    spark.sql(stmt)  # noqa: F821
print("Schema, volume and tables ready")

# COMMAND ----------

# MAGIC %md ## 2 · Land raw files

# COMMAND ----------

from pathlib import Path

if SOURCE == "synthetic":
    from ccip.data.synthetic import generate

    ds = generate(scenario=SCENARIO)
    paths = ds.write_csv(Path(RAW_DIR), Path(LABELS_DIR))  # noqa: F821  (labels kept apart)
    print(f"Generated {len(ds.billing):,} billing rows -> {RAW_DIR}")  # noqa: F821
else:
    print("Using files already uploaded to", RAW_DIR)  # noqa: F821

display(dbutils.fs.ls(RAW_DIR))  # noqa: F821

# COMMAND ----------

# MAGIC %md ## 3 · Bronze: raw strings + `_source_file`, `_ingested_at`

# COMMAND ----------

from ccip.pipeline.spark_pipeline import build_bronze

bronze = build_bronze(spark, RAW_DIR)  # noqa: F821
for name, df in bronze.items():
    save_table(df, name)  # noqa: F821
    print(f"{name:20s} {spark.table(f'{FQ}.{name}').count():>8,} rows")  # noqa: F821

# COMMAND ----------

display(spark.table(f"{FQ}.bronze_billing").limit(10))  # noqa: F821

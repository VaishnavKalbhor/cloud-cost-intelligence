# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Transformation → Silver & Gold
# MAGIC
# MAGIC * **Silver** (PySpark): type casting, trimming, missing-region imputation from resource
# MAGIC   metadata, currency normalisation, de-duplication, data-quality report.
# MAGIC * **Gold** (Spark SQL, `sql/transformations.sql`): billing ⨝ resources ⨝ budgets →
# MAGIC   daily / monthly aggregates, budget variance, cost drivers.

# COMMAND ----------

# MAGIC %run ./_setup

# COMMAND ----------

import json

from pyspark.sql import functions as F

from ccip import config
from ccip.pipeline.spark_pipeline import build_gold, build_silver

bronze = {name: spark.table(f"{FQ}.{name}") for name in config.BRONZE_TABLES}  # noqa: F821
silver, dq = build_silver(bronze)
for name, df in silver.items():
    save_table(df, name)  # noqa: F821

print(json.dumps(dq, indent=2))

# COMMAND ----------

# MAGIC %md ### Data-quality history (appended every run)

# COMMAND ----------

dq_row = spark.createDataFrame([{k: str(v) for k, v in dq.items()}]).withColumn(
    "run_at", F.current_timestamp()
)  # noqa: F821
dq_row.write.mode("append").option("mergeSchema", "true").saveAsTable(f"{FQ}.ops_data_quality")  # noqa: F821
display(spark.table(f"{FQ}.ops_data_quality").orderBy(F.desc("run_at")))  # noqa: F821

# COMMAND ----------

# MAGIC %md ## Gold via SQL

# COMMAND ----------

silver_tables = {name: spark.table(f"{FQ}.{name}") for name in config.SILVER_TABLES}  # noqa: F821
gold = build_gold(spark, silver_tables)  # noqa: F821
for name, df in gold.items():
    save_table(df, name)  # noqa: F821
    print(f"{name:26s} {spark.table(f'{FQ}.{name}').count():>8,} rows")  # noqa: F821

# COMMAND ----------

# sanity check: Gold total equals Silver total (no rows lost or duplicated in the joins)
check = spark.sql(f"""
    SELECT (SELECT ROUND(SUM(billed_cost), 2) FROM {FQ}.silver_billing) AS silver_total,
           (SELECT ROUND(SUM(cost), 2)        FROM {FQ}.gold_daily_total) AS gold_total
""").first()  # noqa: F821
assert abs(check.silver_total - check.gold_total) < 1, check
print(check)

# COMMAND ----------

display(spark.table(f"{FQ}.gold_monthly_department").orderBy("month", "department"))  # noqa: F821

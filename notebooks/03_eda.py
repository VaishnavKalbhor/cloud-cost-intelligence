# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Exploratory data analysis
# MAGIC
# MAGIC Questions: where does the money go, how does spend move over the week / month / year,
# MAGIC how fast is it growing, which resources drive it, and what looks unusual?
# MAGIC All queries live in `sql/analytics.sql`.

# COMMAND ----------

# MAGIC %pip install -q plotly

# COMMAND ----------

dbutils.library.restartPython()  # noqa: F821

# COMMAND ----------

# MAGIC %run ./_setup

# COMMAND ----------

from ccip.pipeline import sql as sqlutil

QUERIES = sqlutil.named_queries(
    sqlutil.render(sqlutil.load("analytics.sql"), catalog=CATALOG, schema=SCHEMA)
)  # noqa: F821
print(list(QUERIES))


def q(name):
    return spark.sql(QUERIES[name])  # noqa: F821


# COMMAND ----------

# MAGIC %md ## Spend trend and growth

# COMMAND ----------

import plotly.express as px

trend = q("monthly_spend_trend").toPandas()
trend["mom_growth_pct"] = trend["cost"].pct_change() * 100
px.bar(trend, x="month", y="cost", title="Monthly cloud spend (EUR)").show()
print(f"Average month-over-month growth: {trend['mom_growth_pct'].mean():.2f}%")

# COMMAND ----------

# MAGIC %md ## Cost by service, department and environment (last 90 days)

# COMMAND ----------

display(q("spend_by_service_last_90d"))  # noqa: F821
display(q("spend_by_department_and_environment"))  # noqa: F821

# COMMAND ----------

# MAGIC %md ## Seasonality: weekday profile and month-end effect

# COMMAND ----------

display(q("weekday_profile"))  # noqa: F821

daily = spark.table(f"{FQ}.gold_daily_total").toPandas()  # noqa: F821
daily["days_to_month_end"] = (
    daily["charge_date"].astype("datetime64[ns]").dt.days_in_month
    - daily["charge_date"].astype("datetime64[ns]").dt.day
)
daily["level"] = daily["cost"].rolling(28, center=True, min_periods=7).mean()
daily["ratio_to_level"] = daily["cost"] / daily["level"]
px.box(daily[daily["days_to_month_end"] <= 6], x="days_to_month_end", y="ratio_to_level",
       title="Month-end uplift: spend relative to 28-day level").show()  # fmt: skip

# COMMAND ----------

# MAGIC %md ## Cost drivers, growth and budget variance

# COMMAND ----------

display(q("top_cost_drivers_last_30d"))  # noqa: F821
display(q("fastest_growing_services"))  # noqa: F821
display(q("budget_variance"))  # noqa: F821
display(q("nonprod_weekend_waste"))  # noqa: F821
display(q("non_usage_charges"))  # noqa: F821

# COMMAND ----------

# MAGIC %md ## Statistical anomaly candidates (simple global z-score, before the real detector)

# COMMAND ----------

svc = (
    spark.table(f"{FQ}.gold_daily_cost")
    .groupBy("charge_date", "service_name")
    .sum("cost")
    .toPandas()
)  # noqa: F821
svc.columns = ["charge_date", "service_name", "cost"]
svc["z"] = svc.groupby("service_name")["cost"].transform(
    lambda s: (s - s.rolling(28).mean()) / s.rolling(28).std()
)
display(svc[svc["z"] > 4].sort_values("charge_date"))  # noqa: F821
# Note: this naive version ignores weekday effects and is distorted by the anomalies
# themselves - which motivates the robust, same-weekday detector in ccip.anomaly.

# Databricks notebook source
# MAGIC %md
# MAGIC # 04 · Forecasting models
# MAGIC
# MAGIC Three models behind one interface (`fit(series) -> predict(horizon)`):
# MAGIC
# MAGIC | Model | Idea |
# MAGIC |---|---|
# MAGIC | Seasonal naive | next week = last week (the baseline every model must beat) |
# MAGIC | Prophet | piecewise-linear trend × weekly seasonality + month-end regressor |
# MAGIC | XGBoost | lag ratios + calendar features, recursive multi-step, predicts ratio to trailing level |
# MAGIC
# MAGIC Chronological split only; all lag features use data strictly before the forecast day.

# COMMAND ----------

# MAGIC %pip install -q prophet xgboost plotly

# COMMAND ----------

dbutils.library.restartPython()  # noqa: F821

# COMMAND ----------

# MAGIC %run ./_setup

# COMMAND ----------

import mlflow
import pandas as pd
import plotly.graph_objects as go

from ccip import config
from ccip.forecasting import models
from ccip.forecasting.metrics import all_metrics

daily = spark.table(f"{FQ}.gold_daily_total").toPandas()  # noqa: F821
y = (
    daily.set_index(pd.to_datetime(daily["charge_date"]))["cost"]
    .sort_index()
    .asfreq("D")
    .fillna(0.0)
)

HOLDOUT = 90
train, test = y.iloc[:-HOLDOUT], y.iloc[-HOLDOUT:]
print(
    f"train {train.index.min().date()} → {train.index.max().date()} | test {test.index.min().date()} → {test.index.max().date()}"
)

# COMMAND ----------

mlflow.set_experiment(config.SETTINGS.mlflow_experiment)
fig = go.Figure(
    go.Scatter(x=y.index[-240:], y=y.iloc[-240:], name="actual", line={"color": "#444"})
)
results = {}
for name in ["seasonal_naive", "prophet", "xgboost"]:
    with mlflow.start_run(run_name=f"holdout-{name}"):
        model = models.build(name).fit(train)
        fc = model.predict(HOLDOUT)
        scores = {
            f"{k}_{h}d": all_metrics(test.iloc[:h], fc["yhat"].iloc[:h])[k]
            for h in config.HORIZONS
            for k in ("mae", "wape")
        }
        mlflow.log_params({"model": name, **model.params()})
        mlflow.log_metrics(scores)
        results[name] = scores
        fig.add_trace(go.Scatter(x=fc["ds"], y=fc["yhat"], name=name))
fig.update_layout(title="90-day hold-out forecast", yaxis_title="EUR / day").show()
display(pd.DataFrame(results).T.round(3))  # noqa: F821

# COMMAND ----------

# MAGIC %md ## What drives the XGBoost model?

# COMMAND ----------

xgb = models.build("xgboost").fit(train)
display(xgb.feature_importance().rename_axis("feature").reset_index(name="importance"))  # noqa: F821

# COMMAND ----------

# MAGIC %md
# MAGIC Single hold-out results are noisy — notebook **05** runs hyperparameter tuning and a
# MAGIC 6-fold rolling-origin backtest before selecting a model per horizon.

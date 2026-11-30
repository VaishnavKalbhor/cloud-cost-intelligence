# Architecture

```mermaid
flowchart LR
    subgraph Sources
        A1[FOCUS billing export<br/>or synthetic generator]
        A2[Resource metadata<br/>dept · env · owner]
        A3[Department budgets]
    end

    subgraph Databricks["Databricks (Free Edition, serverless) · Unity Catalog"]
        V[(UC Volume<br/>files/input)]
        B[Bronze Delta<br/>raw strings + ingestion metadata]
        S[Silver Delta<br/>typed · quarantined · deduped (full record) · region-imputed<br/>PySpark]
        G[Gold Delta<br/>daily/monthly aggregates · budget variance<br/>Spark SQL]
        ML[ML workflow<br/>tuning → rolling backtest → selection<br/>Seasonal naive · Prophet · XGBoost]
        AN[Anomaly detector<br/>robust same-weekday z-score]
        BU[Budget outlook<br/>P overrun]
        MF[(MLflow<br/>experiments)]
        MLT[ML Delta tables<br/>forecasts · metrics · anomalies]
    end

    subgraph Serving
        P[(Parquet export)]
        D[Streamlit + Plotly dashboard<br/>Docker]
    end

    A1 & A2 & A3 --> V --> B --> S --> G
    G --> ML --> MLT
    G --> AN --> MLT
    ML --> BU --> MLT
    ML -.-> MF
    MLT --> P --> D
```

## Layers

| Layer | Implementation | Contents |
|---|---|---|
| Bronze | `spark_pipeline.build_bronze` | CSVs as strings, `_source_file`, `_ingested_at` |
| Silver | `spark_pipeline.build_silver` (PySpark) | `silver_billing`, `silver_resources`, `silver_budgets`, `silver_quarantine` + data-quality & reconciliation report |
| Gold | `sql/transformations.sql` (Spark SQL) | `gold_daily_cost`, `gold_daily_total`, `gold_monthly_department`, `gold_monthly_service`, `gold_resource_cost` |
| ML | `ccip.train` | `ml_forecasts`, `ml_backtest_*`, `ml_segment_metrics`, `ml_anomalies`, `ml_anomaly_scores`, `ml_budget_outlook`, `ml_feature_importance` |

## Two engines, one contract

The pipeline exists twice on purpose:

* **Spark engine** (`ccip.pipeline.spark_pipeline` + `sql/transformations.sql`) — what runs on
  Databricks. Only the DataFrame API and SQL are used (no RDDs / caching) so it runs on serverless.
* **Pandas engine** (`ccip.pipeline.pandas_pipeline`) — the default for local runs, because
  PySpark on Windows needs extra Hadoop binaries.

`tests/test_pipeline_parity.py` runs both on the same input and asserts identical data-quality
reports and Gold tables, so the local results are representative of the Databricks run.

## Forecasting design

* **Target**: company-level daily spend, plus per-service and per-department series.
* **Validation**: tuning uses a 90-day window that ends *before* the first backtest cutoff;
  the backtest uses 6 rolling origins, 30 days apart, each forecasting 90 days ahead.
* **XGBoost** predicts the ratio of a day's cost to its trailing 28-day level (trees cannot
  extrapolate a growing series), with lag ratios and calendar features, recursively.
* **Prophet** uses weekly seasonality, a piecewise-linear trend and a month-end regressor;
  yearly seasonality is off because two years are not enough to separate it from trend.
* **Intervals**: model-agnostic 80% intervals from the empirical distribution of relative
  backtest errors per forecast step (they also absorb systematic bias).

## Anomaly detection design

Two detectors (see `src/ccip/anomaly/detector.py` and `docs/experimental_methodology.md`):
a rolling same-weekday median/MAD z-score (default, used by the dashboard) and a Prophet
forecast-residual detector. Both are two-sided and past-only. Default thresholds (|z| > 5, change > 50/day
and > 10% of expected) were selected on separate seeds before the held-out evaluation.
Each alert is attributed to the resource with the largest change versus its own same-weekday baseline.

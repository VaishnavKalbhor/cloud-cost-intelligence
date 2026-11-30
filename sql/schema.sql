-- =====================================================================
-- Delta Lake table definitions (Unity Catalog).
-- {catalog} and {schema} are substituted by ccip.pipeline.sql.render()
-- (Databricks Free Edition default catalog: `workspace`).
-- Tables are written with saveAsTable(mode="overwrite") by the notebooks;
-- these DDLs document the contract and can be run up-front to create them.
-- =====================================================================

CREATE SCHEMA IF NOT EXISTS {catalog}.{schema};
CREATE VOLUME IF NOT EXISTS {catalog}.{schema}.files;  -- input/, processed/, reports/

-- ---------- Silver ----------
CREATE TABLE IF NOT EXISTS {catalog}.{schema}.silver_billing (
    charge_date        DATE    NOT NULL,
    billing_month      DATE,
    sub_account_id     STRING,
    provider_name      STRING,
    charge_category    STRING,
    service_category   STRING,
    service_name       STRING  NOT NULL,
    region_id          STRING,
    region_name        STRING,
    resource_id        STRING  NOT NULL,
    resource_type      STRING,
    consumed_quantity  DOUBLE,
    consumed_unit      STRING,
    billed_cost        DOUBLE  NOT NULL,
    effective_cost     DOUBLE,
    currency           STRING
) USING DELTA
COMMENT 'Cleaned, de-duplicated daily resource-level billing (FOCUS-aligned)';

CREATE TABLE IF NOT EXISTS {catalog}.{schema}.silver_resources (
    resource_id          STRING NOT NULL,
    resource_name        STRING,
    service_name         STRING,
    resource_type        STRING,
    department           STRING,
    environment          STRING,
    cost_center          STRING,
    region_id            STRING,
    created_date         DATE,
    decommissioned_date  DATE
) USING DELTA
COMMENT 'Resource metadata used for cost allocation';

CREATE TABLE IF NOT EXISTS {catalog}.{schema}.silver_budgets (
    department        STRING NOT NULL,
    month             DATE   NOT NULL,
    allocated_budget  DOUBLE NOT NULL,
    currency          STRING
) USING DELTA
COMMENT 'Monthly allocated budget per department';

-- ---------- Gold ----------
CREATE TABLE IF NOT EXISTS {catalog}.{schema}.gold_daily_cost (
    charge_date DATE, service_name STRING, service_category STRING, department STRING,
    environment STRING, region_id STRING, cost DOUBLE, usage_quantity DOUBLE, resource_count BIGINT
) USING DELTA;

CREATE TABLE IF NOT EXISTS {catalog}.{schema}.gold_daily_total (
    charge_date DATE, cost DOUBLE
) USING DELTA;

CREATE TABLE IF NOT EXISTS {catalog}.{schema}.gold_monthly_department (
    month DATE, department STRING, actual_cost DOUBLE, allocated_budget DOUBLE,
    variance DOUBLE, budget_utilisation_pct DOUBLE
) USING DELTA;

CREATE TABLE IF NOT EXISTS {catalog}.{schema}.gold_monthly_service (
    month DATE, service_name STRING, cost DOUBLE, mom_growth_pct DOUBLE
) USING DELTA;

CREATE TABLE IF NOT EXISTS {catalog}.{schema}.gold_resource_cost (
    resource_id STRING, resource_name STRING, service_name STRING, department STRING,
    environment STRING, first_seen DATE, last_seen DATE, total_cost DOUBLE, last_30d_cost DOUBLE
) USING DELTA;

-- ---------- ML outputs ----------
CREATE TABLE IF NOT EXISTS {catalog}.{schema}.ml_forecasts (
    segment_type STRING, segment STRING, model STRING, ds DATE,
    yhat DOUBLE, yhat_lower DOUBLE, yhat_upper DOUBLE
) USING DELTA;

CREATE TABLE IF NOT EXISTS {catalog}.{schema}.ml_backtest_metrics (
    model STRING, horizon INT, mae DOUBLE, rmse DOUBLE, wape DOUBLE, n_folds INT
) USING DELTA;

CREATE TABLE IF NOT EXISTS {catalog}.{schema}.ml_anomalies (
    charge_date DATE, service_name STRING, cost DOUBLE, expected_cost DOUBLE,
    deviation DOUBLE, robust_z DOUBLE
) USING DELTA;

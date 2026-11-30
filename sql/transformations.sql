-- =====================================================================
-- Silver -> Gold transformations (Spark SQL / Databricks SQL)
-- Executed by ccip.pipeline.spark_pipeline.build_gold() against the
-- temp views silver_billing, silver_resources, silver_budgets.
-- The pandas engine (ccip.pipeline.pandas_pipeline) mirrors this logic and
-- tests/test_pipeline_parity.py asserts both engines produce identical Gold.
-- =====================================================================

-- Daily cost by service, department, environment and region.
-- Billing is joined to resource metadata to attribute spend to departments.
CREATE OR REPLACE TEMP VIEW gold_daily_cost AS
SELECT
    b.charge_date,
    b.service_name,
    b.service_category,
    COALESCE(r.department, 'Unallocated')  AS department,
    COALESCE(r.environment, 'unknown')     AS environment,
    b.region_id,
    ROUND(SUM(b.billed_cost), 4)           AS cost,
    ROUND(SUM(b.consumed_quantity), 4)     AS usage_quantity,
    COUNT(DISTINCT b.resource_id)          AS resource_count
FROM silver_billing b
LEFT JOIN silver_resources r
    ON b.resource_id = r.resource_id
GROUP BY b.charge_date, b.service_name, b.service_category,
         COALESCE(r.department, 'Unallocated'), COALESCE(r.environment, 'unknown'), b.region_id;

-- Company-level daily spend: the main forecasting target.
CREATE OR REPLACE TEMP VIEW gold_daily_total AS
SELECT
    charge_date,
    ROUND(SUM(cost), 4) AS cost
FROM gold_daily_cost
GROUP BY charge_date;

-- Monthly actuals vs allocated budget per department.
-- FULL OUTER JOIN keeps future budget months (no actuals yet) for forecast comparison.
CREATE OR REPLACE TEMP VIEW gold_monthly_department AS
WITH spend AS (
    SELECT
        CAST(date_trunc('MONTH', charge_date) AS DATE) AS month,
        department,
        SUM(cost) AS actual_cost
    FROM gold_daily_cost
    GROUP BY CAST(date_trunc('MONTH', charge_date) AS DATE), department
)
SELECT
    COALESCE(s.month, bu.month)              AS month,
    COALESCE(s.department, bu.department)    AS department,
    ROUND(s.actual_cost, 2)                  AS actual_cost,
    bu.allocated_budget,
    ROUND(s.actual_cost - bu.allocated_budget, 2)                  AS variance,
    ROUND(100.0 * s.actual_cost / NULLIF(bu.allocated_budget, 0), 2) AS budget_utilisation_pct
FROM spend s
FULL OUTER JOIN silver_budgets bu
    ON s.month = bu.month AND s.department = bu.department;

-- Monthly cost per service with month-over-month growth (window function).
CREATE OR REPLACE TEMP VIEW gold_monthly_service AS
WITH m AS (
    SELECT
        CAST(date_trunc('MONTH', charge_date) AS DATE) AS month,
        service_name,
        SUM(cost) AS cost
    FROM gold_daily_cost
    GROUP BY CAST(date_trunc('MONTH', charge_date) AS DATE), service_name
)
SELECT
    month,
    service_name,
    ROUND(cost, 2) AS cost,
    ROUND(100.0 * (cost - LAG(cost) OVER (PARTITION BY service_name ORDER BY month))
          / NULLIF(LAG(cost) OVER (PARTITION BY service_name ORDER BY month), 0), 2) AS mom_growth_pct
FROM m;

-- Resource-level cost drivers (lifetime and trailing 30 days).
CREATE OR REPLACE TEMP VIEW gold_resource_cost AS
WITH bounds AS (
    SELECT MAX(charge_date) AS max_date FROM silver_billing
)
SELECT
    b.resource_id,
    COALESCE(r.resource_name, b.resource_id)  AS resource_name,
    b.service_name,
    COALESCE(r.department, 'Unallocated')     AS department,
    COALESCE(r.environment, 'unknown')        AS environment,
    MIN(b.charge_date)                        AS first_seen,
    MAX(b.charge_date)                        AS last_seen,
    ROUND(SUM(b.billed_cost), 2)              AS total_cost,
    ROUND(SUM(CASE WHEN b.charge_date > date_sub(bo.max_date, 30) THEN b.billed_cost ELSE 0 END), 2)
                                              AS last_30d_cost
FROM silver_billing b
CROSS JOIN bounds bo
LEFT JOIN silver_resources r
    ON b.resource_id = r.resource_id
GROUP BY b.resource_id, COALESCE(r.resource_name, b.resource_id), b.service_name,
         COALESCE(r.department, 'Unallocated'), COALESCE(r.environment, 'unknown');

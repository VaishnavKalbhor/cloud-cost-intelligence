-- =====================================================================
-- Analytical queries used in notebooks/03_eda.py (and handy in Databricks SQL).
-- {catalog}.{schema} is substituted at runtime. Each query is separated by
-- a line "-- name: <query_name>" so the notebook can run them by name.
-- =====================================================================

-- name: monthly_spend_trend
-- cost = Usage charges; net_cost = after credits, tax, adjustments, purchases
SELECT CAST(date_trunc('MONTH', charge_date) AS DATE) AS month,
       ROUND(SUM(cost), 2) AS cost,
       ROUND(SUM(net_cost), 2) AS net_cost
FROM {catalog}.{schema}.gold_daily_total
GROUP BY 1
ORDER BY 1;

-- name: spend_by_service_last_90d
SELECT service_name,
       ROUND(SUM(cost), 2) AS cost,
       ROUND(100.0 * SUM(cost) / SUM(SUM(cost)) OVER (), 2) AS share_pct
FROM {catalog}.{schema}.gold_daily_cost
WHERE charge_category = 'Usage'
  AND charge_date > date_sub((SELECT MAX(charge_date) FROM {catalog}.{schema}.gold_daily_cost), 90)
GROUP BY service_name
ORDER BY cost DESC;

-- name: spend_by_department_and_environment
SELECT department, environment, ROUND(SUM(cost), 2) AS cost
FROM {catalog}.{schema}.gold_daily_cost
WHERE charge_category = 'Usage'
  AND charge_date > date_sub((SELECT MAX(charge_date) FROM {catalog}.{schema}.gold_daily_cost), 90)
GROUP BY department, environment
ORDER BY cost DESC;

-- name: weekday_profile
SELECT date_format(charge_date, 'E') AS weekday,
       dayofweek(charge_date)        AS dow,
       ROUND(AVG(cost), 2)           AS avg_daily_cost
FROM {catalog}.{schema}.gold_daily_total
GROUP BY 1, 2
ORDER BY dow;

-- name: top_cost_drivers_last_30d
SELECT resource_name, service_name, department, environment, last_30d_cost,
       RANK() OVER (ORDER BY last_30d_cost DESC) AS cost_rank
FROM {catalog}.{schema}.gold_resource_cost
ORDER BY last_30d_cost DESC
LIMIT 15;

-- name: fastest_growing_services
SELECT service_name, month, cost, mom_growth_pct
FROM {catalog}.{schema}.gold_monthly_service
WHERE month = (SELECT MAX(month) FROM {catalog}.{schema}.gold_monthly_service)
ORDER BY mom_growth_pct DESC;

-- name: budget_variance
SELECT month, department, actual_cost, allocated_budget, variance, budget_utilisation_pct,
       CASE WHEN budget_utilisation_pct > 100 THEN 'OVER BUDGET'
            WHEN budget_utilisation_pct > 90  THEN 'AT RISK'
            ELSE 'OK' END AS status
FROM {catalog}.{schema}.gold_monthly_department
WHERE actual_cost IS NOT NULL
ORDER BY month DESC, budget_utilisation_pct DESC;

-- name: nonprod_weekend_waste
-- Non-prod spend on weekends: candidates for scheduled shutdown.
SELECT environment,
       ROUND(SUM(CASE WHEN dayofweek(charge_date) IN (1, 7) THEN cost ELSE 0 END), 2) AS weekend_cost,
       ROUND(SUM(cost), 2) AS total_cost
FROM {catalog}.{schema}.gold_daily_cost
WHERE environment <> 'prod'
  AND charge_category = 'Usage'
  AND charge_date > date_sub((SELECT MAX(charge_date) FROM {catalog}.{schema}.gold_daily_cost), 90)
GROUP BY environment;

-- name: non_usage_charges
SELECT CAST(date_trunc('MONTH', charge_date) AS DATE) AS month, charge_category, ROUND(SUM(cost), 2) AS cost
FROM {catalog}.{schema}.gold_daily_cost
WHERE charge_category <> 'Usage'
GROUP BY 1, 2
ORDER BY 1, 2;

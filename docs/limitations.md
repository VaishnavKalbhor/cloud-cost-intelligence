# Limitations

## Data

* **No long, real, labelled billing history.** All multi-month forecasting and anomaly results come
  from synthetic data. The only real daily series (AWS, FOCUS sample) covers 30 days, so it supports
  1-/7-day forecasts only and has no anomaly labels.
* **Synthetic data is smoother than reality.** After removing trend and weekly pattern, the leftover
  variation is 2–7% per day in the scenarios, against about 19% in the real 30-day AWS sample
  (`results/generator_analysis/real_vs_synthetic_30d.csv`). That comparison uses one anonymised account
  and one month, so it is indicative rather than conclusive. Even so, absolute error levels on synthetic data should not be read
  as achievable accuracy on real bills.
* **The generator shares structure with Prophet.** The reference and A scenarios are a multiplicative trend ×
  weekly pattern. Scenarios B–D were added to break this, but the shared calendar effects remain.
* **Not validated against real behaviour**: anomaly frequency and size, credit patterns, the
  migration/rightsizing effects, and budget-setting practice. Budgets are generated from the generator's
  own noise-free expected cost, so they are better informed than real plans.
* **FOCUS compatibility is partial.** The synthetic data has all 23 Mandatory columns with plausible values.
  Only a subset of FOCUS rules is checked (`ccip.ingestion.focus_validate`). Commitment discounts, amortisation,
  ListCost/ContractedCost semantics and SKU rules are not modelled. Even the official sample fails some checks.
* The Microsoft example appears obfuscated (40k negative Usage rows, flat daily totals). It is used for
  schema testing only. The Hugging Face GCP dataset was not downloaded (blocked network, unknown provenance).

## Methodology

* 5 seeds per scenario gives wide confidence intervals. Differences smaller than the CI are not
  claimed as findings.
* The rolling-origin folds overlap. Uncertainty is computed across seeds only, which is conservative.
* Hyperparameter grids are deliberately small. A larger search might change the XGBoost results.
* XGBoost uses a recursive strategy only. Direct multi-horizon models were not tried.
* Empirical intervals are estimated from 2–5 earlier folds, which is too few for stable quantiles. Their measured
  coverage is below nominal (see results).
* **Anomaly thresholds**: the candidates were predetermined, but the selection seeds come from the same
  generator as the evaluation seeds. Thresholds have not been calibrated on real data.
* **Post-hoc detector fix**: two bugs in the rolling detector were found by new unit tests *after* the
  frozen held-out anomaly run: double-counted growth on month-end days, and a scale floor computed from the whole
  series (minor future-data leak). The frozen-run results are reported as primary. The post-fix rerun
  reuses the evaluation seeds and is labelled as post hoc.
* Detection runs on finished data (retrospective). Late-arriving records were simulated for
  forecasting (as-known training data) but not for daily anomaly scoring.
* Anomaly labels are per resource but detection is per service. Small resource-level anomalies are
  diluted in large services by design. This is visible in the recall-by-size results.

## Engineering

* **Databricks**: the notebooks have never run in a real workspace. They were executed locally against a stubbed
  `dbutils`/Unity Catalog (`scripts/run_notebooks_locally.py`). Delta writes, serverless limits, UC
  permissions and `%pip` behaviour on serverless are unverified. So is the `databricks.yml` bundle.
* **Docker**: no Docker daemon was available, so `docker build`/`run` are unverified. The dashboard was run
  with only the container's dependency set.
* **CI**: the GitHub Actions workflows have never run (there is no remote repository yet).
* Spark was tested in local mode (Spark 4.3, 2 cores) on at most 100k rows. No claim is made about
  performance at production scale. The full 5.5M-row FOCUS table was only streamed through a pandas
  aggregation, not through the row-level pipeline.
* Identical repeated charges cannot be told apart from re-ingestion when an export has no
  distinguishing column. They are collapsed (documented, tested).
* Budget comparisons use Usage cost. Credits are reported separately, not deducted.
* The cost-saving scenarios are arithmetic what-ifs based on stated assumptions, not measured savings.

# Cloud Cost Intelligence & Forecasting Platform

![python](https://img.shields.io/badge/python-3.10%2B-blue) ![tests](https://img.shields.io/badge/tests-72%20passing%20(local)-brightgreen)

An individual Master's-level engineering project. It asks **how cloud billing data can be processed,
analysed and used to forecast spend and detect unusual spending with a few practical techniques.**

* **Pipeline**: FOCUS-style billing exports → Bronze/Silver/Gold. A pandas engine runs locally; PySpark + SQL target Databricks.
  It quarantines bad rows, keeps currencies apart, separates credits from usage, de-duplicates on the full record, and
  reconciles rows and cost on every run.
* **Forecasting**: seasonal naive vs Prophet vs XGBoost, rolling-origin backtests at 7/30/90 days.
* **Anomaly detection**: rolling median/MAD vs Prophet forecast residuals, evaluated per event, episode and day.
* **Budget**: month-end projection = observed month-to-date + forecast for the remaining days.
* **Dashboard**: Streamlit + Plotly. It shows whether data is synthetic or external.

![Dashboard](docs/screenshots/overview.png)

## Key results (held-out seeds; details in [docs/experimental_results.md](docs/experimental_results.md))

| | Prophet | XGBoost | Seasonal naive |
|---|---|---|---|
| 30-day WAPE, reference scenario, **original single-seed (in-sample)** | 1.41% | 2.78% | 5.64% |
| 30-day WAPE, reference scenario, **5 unseen seeds** (mean ± 95% CI) | 2.40 ± 0.90% | 3.29 ± 1.42% | 5.02 ± 2.07% |
| 30-day WAPE, variable-workload scenario (B) | 6.64 ± 1.53% | 8.45 ± 1.21% | 8.05 ± 2.10% |
| 90-day error of the *total* spend, reference | 2.63% | 4.61% | 1.99% |

* Prophet has the lowest daily error on average in every scenario at 30/90 days. XGBoost ties at 7 days, then drifts upward.
  The naive baseline often gives the best *monthly total*.
* Prediction intervals under-cover (Prophet native: 77% at 30 days for a nominal 80%).
* Anomaly detectors are close (event F1 0.56–0.66). Thresholds matter more than the method: relaxing them adds about 15 points of recall
  and about 3× the false alerts. Small (< 10% of a service) anomalies and drops are mostly missed.
* On real data (FOCUS sample, 30 days of AWS) 1-day/7-day WAPE is 24–40%, because real spend is far less regular than the synthetic data.

## Data

Synthetic scenarios (reference, stable, variable, structural changes, anomalies + data-quality issues) drive the controlled experiments.
Public data: the FinOps Foundation FOCUS 1.0 sample (CC BY 4.0) and a Microsoft FinOps toolkit FOCUS example validate the pipeline.
Neither contains long history or anomaly labels. See [docs/dataset_sources.md](docs/dataset_sources.md).

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .

ccip all                              # 1. original demo: generate → pipeline → train (~30 s)
streamlit run dashboard/app.py        # 5. dashboard
pytest                                # 4. automated tests (Spark tests need Java 17+)

make generator-analysis               # synthetic-data statistics and plots
make experiments-anomaly              # 2. anomaly comparison (selection + held-out)
make experiments-forecasting          # 2. forecasting comparison (~35-45 min on 2 cores)
make external                         # 3. download public FOCUS data, pipeline validation, short-horizon forecasts
```

Other scenarios: `ccip generate --scenario D_anomalies`. Real FOCUS export: `ccip focus --input export.csv --out data/raw_focus`.
Databricks: notebooks `01`–`05` in source format plus `databricks.yml`.

## Documentation

| Document | Content |
|---|---|
| [docs/initial_audit.md](docs/initial_audit.md) | What was wrong with the first version, and how it was resolved |
| [docs/experimental_methodology.md](docs/experimental_methodology.md) | Scenarios, seeds, splits, metrics, leakage checklist |
| [docs/experimental_results.md](docs/experimental_results.md) | All results and their interpretation |
| [docs/validation_report.md](docs/validation_report.md) | Validation matrix, commands, failures found and fixed |
| [docs/limitations.md](docs/limitations.md) | What this does not show |
| [docs/dataset_sources.md](docs/dataset_sources.md) | Provenance, licences and checks of every dataset |
| [docs/architecture.md](docs/architecture.md) | Components and design decisions |
| [docs/interview_preparation.md](docs/interview_preparation.md) | Technical decisions explained |

## Verification status

Verified locally: pipeline (both engines, local Spark), experiments, tests, dashboard, and a clean install from scratch.
**Not verified**: execution in a real Databricks workspace (notebooks only ran against a local stub), the Docker build
(no daemon available) and GitHub Actions (never run). Details: [docs/validation_report.md](docs/validation_report.md).

## Repository layout

```
src/ccip/        data/ (generator, scenarios) · ingestion/ (FOCUS adapter, validator) · pipeline/ (pandas, Spark, SQL)
                 forecasting/ · anomaly/ · budget.py · savings.py · train.py · cli.py
sql/             schema.sql · transformations.sql (Gold) · analytics.sql
experiments/     analyze_generator · run_forecasting · run_anomaly · external_validation · external_forecasting · profile_focus_full
configs/         experiments.yaml (seeds, grids, thresholds; frozen before evaluation)
results/         machine-readable metrics, plots and logs of every run
notebooks/       Databricks notebooks 01–05 (+ _setup)
dashboard/       Streamlit app
tests/           unit, fixture, parity, leakage, end-to-end and dashboard tests
```

MIT licence. Public data: FOCUS sample © FinOps Foundation (CC BY 4.0); Microsoft FinOps toolkit (MIT).

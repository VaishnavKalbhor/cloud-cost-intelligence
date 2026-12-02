# Validation report

Every claim points to an execution log in `results/logs/` or a results file. Environment: Linux,
Python 3.13, 2 CPU cores, Java 21, PySpark 4.3 (local mode), pandas 2.3, Prophet 1.5, XGBoost 3.4,
MLflow 3.18, Streamlit 1.67. No Docker daemon, no Databricks workspace, no GitHub remote.

## Validation matrix

| Component | Status | Evidence |
|---|---|---|
| Baseline reproduction (MVP) | **Verified** | `baseline_pytest.log` (38 passed), `baseline_ccip_all.log`, identical numbers in `results/baseline_original/` |
| Reference generator unchanged | **Verified** | `test_reference_scenario_reproduces_phase1_data` (hash of date/resource/cost) |
| Scenarios A–D, determinism | **Verified** | `test_deterministic_per_scenario[*]`, `test_scenario_d_contents`, `test_scenario_b_services_have_distinct_weekly_shapes` |
| Ground truth kept apart from inputs | **Verified** | `test_labels_are_separate_from_inputs`. Runners read labels only in evaluation |
| FOCUS compatibility | **Partially verified** | Subset of FOCUS 1.0 rules (`focus_validate.py`). Synthetic passes all checked rules except the injected `eur`. Not full compliance |
| Bronze/Silver/Gold, pandas | **Verified** | Hand-calculated fixture (`test_fixture_*[pandas]`), reconciliation on every run, `test_late_arriving_records_and_rerun`, `test_empty_billing_file`, `test_missing_optional_columns` |
| Bronze/Silver/Gold, Spark (local) | **Verified (local mode only)** | `test_fixture_*[spark]`, `test_pipeline_parity` (DQ report identical; Gold within 0.011), FOCUS 100k parity in `external_validation.json` |
| Currency separation / quarantine | **Verified** | Fixture: USD row quarantined, EUR/`eur` merged. External: 4 null-currency rows quarantined |
| De-duplication rule | **Verified, with documented limitation** | Fixture (duplicate removed, SKU-distinct line kept). Microsoft export: 0 false removals after the fix. Identical lines without a distinguishing column are collapsed |
| Credits / net vs usage | **Verified** | Fixture (usage 31, net 28). Scenario D: 23 credit rows kept and excluded from forecasting |
| External ingestion (FOCUS 100k, Microsoft) | **Verified** | `external_validation.log`, `external_validation.json` (rows and cost balanced) |
| Full FOCUS table (5.5M rows) | **Partially verified** | Streamed profile and daily aggregation only (`focus_full_profile.json`). Not run through the row-level pipeline |
| HF GCP dataset | **Not tested** | Download blocked (HTTP 403 from the proxy). Provenance unknown |
| Forecasting models | **Verified** | `test_forecasting.py` incl. leakage regression for all 3 models and the backtest |
| Forecasting experiment (held-out) | **Verified** | `forecasting_evaluation.log`, `results/forecasting/evaluation/*`, config frozen beforehand (`freeze.json`) |
| Interval coverage | **Verified (measured; under-covers)** | `interval_coverage.csv` |
| External short-horizon forecasting | **Verified** | `external_forecasting.log`, `aws_short_horizon_*.csv` |
| Anomaly detectors | **Verified** | `test_anomaly.py` (two-sided, past-only for both detectors, warm-up, relative floor, hand-made evaluation example) |
| Anomaly experiment, frozen run | **Verified** | `anomaly_selection.log`, `anomaly_evaluation.log`, `results/anomaly/evaluation_v1_frozen/` |
| Anomaly experiment, post-fix rerun | **Verified (post hoc)** | `anomaly_*_v2_postfix.log`, `results/anomaly/evaluation/`. Reuses evaluation seeds |
| Budget projection (MTD + forecast) | **Verified** | `test_budget_savings.py`: mid-month, first/last day, exceeded, missing budget, missing forecast, credits |
| Savings what-if arithmetic | **Verified** | `test_savings_arithmetic_hand_example`. Labelled hypothetical in the UI |
| `ccip train` demo workflow | **Verified** | `demo_ccip_all.log` (reference), `demo_scenario_D.log` (found and fixed a sparse-segment crash) |
| MLflow logging | **Verified (local SQLite)** | 75 runs in `ccip-phase2-forecasting` (re-logged from saved metrics after the local DB was deleted by mistake; see below), 40 in `ccip-forecasting`. Clean env: `clean_environment_run.log` |
| Dashboard | **Verified (local)** | `test_dashboard_renders_synthetic_results` (KPI equals the Gold total), `test_dashboard_pipeline_only_source` (empty states), screenshots in `docs/screenshots/`. AWS Usage total in the UI ($2,028) matches the Gold summary (2,027.73) |
| Clean-environment install and run | **Verified** | `clean_environment_run.log`: fresh venv + fresh clone → `ccip all --quick` exit 0, pytest 71 passed + 1 skipped (external data not downloaded), dashboard health 200 |
| Databricks notebooks | **Partially verified** | Compile test + `notebooks_local_stub.log` (all 5 executed against a stubbed `dbutils`/UC with Parquet). **Not equivalent to a real Databricks run** |
| `databricks.yml` bundle | **Not tested** | No workspace / CLI |
| Dockerfile | **Not tested** | No Docker daemon. Dashboard ran with only `requirements-dashboard.txt` dependencies (Phase 1) |
| GitHub Actions CI | **Not tested** | No remote repository. Workflows never ran |
| Failed checks during Phase 2 | – | See "Failures and fixes" below. None remain open |

## Commands and results (final state)

| Command | Exit | Result | Log |
|---|---|---|---|
| `python -m pytest -q` | 0 | 72 passed | `pytest_final.log` |
| `ruff check . && ruff format --check .` | 0 | clean | `pytest_final.log`, `lint.log` |
| `ccip all` | 0 | demo outputs in `reports/` | `demo_ccip_all.log` |
| `python experiments/run_forecasting.py --seeds evaluation` | 0 | 25 series, 1,853 s | `forecasting_evaluation.log` |
| `python experiments/run_anomaly.py --seeds evaluation` | 0 | 10 datasets | `anomaly_evaluation.log` (v1), `anomaly_evaluation_v2_postfix.log` |
| `python experiments/external_validation.py` | 0 | 2 exports | `external_validation.log` |
| `python experiments/external_forecasting.py` | 0 | 26 folds | `external_forecasting.log` |
| `python scripts/run_notebooks_locally.py` | 0 | 5 notebooks | `notebooks_local_stub.log` |
| clean clone + venv: `ccip all --quick`, `pytest`, dashboard health | 0 / 0 / 200 | | `clean_environment_run.log` |

## Failures and fixes during Phase 2 (in order of discovery)

1. Spark could not parse JSON tags in CSV (default escape character). Fixed with RFC 4180 options (`escape='"'`, `multiLine`).
2. Spark under ANSI mode failed on malformed timestamps instead of quarantining them. Fixed with `try_to_timestamp` / `try_cast`.
3. pandas summed all-NULL quantities to 0 where SQL returns NULL (credits). Fixed to SQL semantics (found by the parity check).
4. **De-duplication removed 46,153 distinct rows of the Microsoft export** (keyed on Silver columns). The adapter also dropped columns.
   Fixed: key on the full normalised raw record, and the adapter keeps every column.
5. Floating-point noise made the DQ reports differ (`-0.0` vs absent). Fixed with a 1e-6 threshold.
6. The rolling detector double-corrected growth on month-end days (found by `test_clean_series_has_no_flags` after the frozen run). Fixed.
7. The detector's scale floor used the median of the whole series (future data; found by `test_rolling_detector_uses_only_past`). Fixed.
8. Detector defaults ignored the relative floor. Fixed (found by the same test).
9. Typed anomaly placement raised an error on short windows. Now skips.
10. `ccip train` crashed on scenario D (sparse `Unallocated` segment → empty quantile table). Fixed, with a regression test.
11. Dashboard summed different providers into one series for external data. Fixed with a provider selector (largest provider by default).
12. Process slip: the local `mlflow.db` (75 evaluation runs) was deleted before the demo run. The runs were re-logged from the saved
    `seed_metrics.csv`/`run_info.json` (`experiments/log_results_to_mlflow.py`); the metrics are unchanged.

## Still unverified

Real Databricks execution, the bundle deployment, the Docker build/run, GitHub Actions, Spark on more than 100k rows,
the Hugging Face dataset, and any real-world anomaly labels. Commands to reproduce elsewhere:

```bash
docker build -t ccip-dashboard . && docker run -p 8501:8501 -v "$PWD/data/processed:/app/data/processed:ro" ccip-dashboard
databricks bundle validate && databricks bundle deploy -t dev && databricks bundle run ccip_daily
huggingface-cli download sairamn/gcp-cloud-billing-cost --repo-type dataset --local-dir data/external/hf_gcp
```

## Note on commit hashes

On 2 Dec 2026 the commit messages (trailer lines removed) and author email were edited and the history rewritten, which changed every
commit hash without changing any file content. Hashes recorded before that date map as follows:
`e0228c9` → `65a2362` (MVP, also in `results/baseline_original/commit.txt`) and `561872e` → `041221d`
(the commit recorded in `results/forecasting/freeze.json`).

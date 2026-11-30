# Experimental methodology

Research question: *how can cloud billing data be processed, analysed and used to forecast
future cloud expenditure and detect unusual spending, using a small number of practical
techniques?*

## 1. Data

* **Synthetic** (`src/ccip/data/`): 24 months (2024-12-01 → 2026-11-30), daily, resource-level,
  FOCUS 1.0-style rows. There are five scenarios:

  | Scenario | What changes compared with the reference | Purpose |
  |---|---|---|
  | reference | Phase 1 generator, unchanged (hash-tested) | Compare with original results |
  | A_stable | Half the noise, 8 short spikes | Best case for every model |
  | B_variable | Service-specific weekly shapes with week-to-week jitter, AR(1) service-level noise (σ 0.06, φ 0.7), 3 random 14–60-day regime changes per service (×0.7–1.4, unlabelled), 2× noise | Irregular workloads |
  | C_structural | New service mid-way, permanent ±level shifts, growth-rate change, weekend-shutdown removal, EC2→EKS migration (all labelled *legitimate*) | Structural breaks |
  | D_anomalies | 4 types × 4 spending anomalies (1-day spike, 7–21-day sustained, accidental provisioning of an untagged resource, drop), monthly credits, a legitimate level shift, plus data-quality events (missing records, duplicate ingestion of a whole day, 2% of rows arriving 5–15 days late) | Anomaly detection and pipeline robustness |

  Scenario parameters were set once, from the description in the brief, before any model was run on
  scenario data. They were not adjusted afterwards. Scenario-specific randomness uses a separate
  generator seeded from (seed, scenario), so the reference stream is untouched.

* **External**: FOCUS 1.0 sample (100k rows and the full 5.5M-row table) and the Microsoft
  FinOps toolkit FOCUS example. See `docs/dataset_sources.md`.

## 2. Seeds and freezing

`configs/experiments.yaml` splits seeds by purpose and never reuses them:

| Purpose | Seeds | Used for |
|---|---|---|
| analysis | 1–5 | Generator statistics only |
| dev | 100–102 | Writing and debugging the experiment code |
| selection | 200–202 | Choosing anomaly thresholds among predetermined candidates |
| evaluation | 1000–1004 | Final held-out comparison |

Before the evaluation runs, `python experiments/run_forecasting.py --freeze` stored the SHA-256 of the
config and the git commit (`results/forecasting/freeze.json`). Both evaluation runners refuse to
run if the config hash differs.

## 3. Forecasting experiment (`experiments/run_forecasting.py`)

* **Target**: company-level daily **Usage** cost (BilledCost, `ChargeCategory = Usage`) from
  the real pipeline (Bronze → Silver → Gold). Credits are excluded because they are booked
  monthly and would look like spend drops (audit finding P1).
* **Models**:
  1. *Seasonal naive*: repeats the last observed week (tested correct for 90-day horizons).
  2. *Prophet*: piecewise-linear trend with changepoints, weekly seasonality (multiplicative),
     a month-end regressor, and yearly seasonality **off** (2 years are not enough to identify it).
     Native 80% intervals.
  3. *XGBoost*: predicts the ratio of a day's cost to its trailing 28-day mean, using lag ratios
     (1, 2, 7, 14, 21, 28), a 7-day rolling mean, level change and calendar features. It forecasts recursively,
     feeding its own predictions back as lags.
* **Splits**: rolling origin, 6 cutoffs 30 days apart, 90 days forecast from each, at least 365
  training days. All models share identical cutoffs and evaluation windows.
* **As-known training data**: at cutoff *c* a model only sees rows whose `x_IngestionDate ≤ c + 1`.
  In scenario D, late-arriving records are therefore missing from the most recent training days,
  as they would be in production. Evaluation uses the final, complete data.
* **Tuning**: small grids (Prophet `changepoint_prior_scale` ∈ {0.01, 0.05, 0.2}; XGBoost
  `max_depth` ∈ {3, 5} × `n_estimators` ∈ {300, 600}). Each series is tuned on the 90 days that end at
  the first cutoff, training on everything before them. Test folds are never used for tuning.
* **Metrics** (pooled over days 1…H of each fold, H ∈ {7, 30, 90}): WAPE = Σ|y−ŷ|/Σ|y|, MAE, RMSE,
  bias = Σ(ŷ−y)/Σ|y|, cumulative error = |Σŷ−Σy|/|Σy| (the budgeting view; errors can cancel),
  fit and predict wall-clock time. Zero denominators return NaN rather than infinity.
* **Uncertainty**: the 6 folds overlap (90-day windows, 30-day steps), so they are **not**
  treated as independent. Each seed's metric is the mean over its folds. The reported mean ± 95%
  t-interval is computed across the 5 independent evaluation seeds. A paired comparison counts per-seed wins.
* **Intervals**: Prophet native 80% intervals, and empirical 80% intervals built *only from earlier
  folds* of the same series (evaluated on folds 3–6). Reported as empirical coverage and mean width.

### Leakage checklist

| Risk | Status |
|---|---|
| Global normalisation before splitting | None used. XGBoost scales by the trailing mean of *past* days only |
| Rolling features including the target | All lags ≥ 1 and windows shifted by one day; `test_features_do_not_leak_future` |
| Future exogenous variables | Only calendar features (known in advance) |
| Feature engineering across split boundaries | Features recomputed from the training series inside each fold |
| Interpolation with future values | None; missing days are filled with 0 |
| Hyperparameter selection on test results | Tuned on a pre-backtest window; evaluation seeds held out |
| Recursive forecasts using actual future values | `test_forecast_unchanged_when_future_changes` (all 3 models + backtest) |
| Anomaly labels as inputs | Labels are written to a separate folder; forecasting code never reads them |
| Detector using future data | `test_rolling_detector_uses_only_past`, `test_residual_detector_uses_only_past` (this test found one leak, see results §5) |

## 4. Anomaly-detection experiment (`experiments/run_anomaly.py`)

* **Input**: daily Usage cost per service from the real pipeline, so duplicate ingestion is removed and
  credits are excluded *before* detection, as in production.
* **Approach A (rolling)**: same-weekday median of the previous 4 weeks × learned month-end uplift,
  bias-corrected. Scale = 1.4826·MAD of the previous 56 residuals.
* **Approach B (forecast residual)**: Prophet refitted every 28 days on data before the refit date.
  Its out-of-sample residuals are calibrated the same way.
* Both are two-sided. Flag if |z| > threshold **and** |deviation| > max(absolute floor, relative
  floor × expected).
* **Threshold selection**: 4 predetermined candidates per approach, including the original
  `z4_abs50` (the MVP's €50/day rule). The best mean event-F1 on the *selection* seeds was chosen, then frozen.
  The evaluation seeds report the selected setting as the headline and every candidate as a sensitivity table.
  Nothing was tuned on evaluation labels.
* **Scenarios**: C (structural changes → false-alert behaviour) and D (all anomaly types,
  data-quality events), 5 evaluation seeds each.
* **Evaluation units**:
  * *Event*: detected if ≥ 1 flagged day of the same service falls inside the event window.
    Delay = first flag − start. Recall is computed over events the detector could score (B needs
    about 150 days of warm-up; this is reported).
  * *Alert episode*: consecutive flagged days of a service (1-day gaps merged). An episode is a true
    positive if it overlaps an anomaly window. Otherwise its cause is attributed to a legitimate change
    (≤ 60 days after it started), a data-quality event, or noise.
  * *Day*: precision, recall and false-positive rate over scorable service-days.
  * False alerts per month, recall by type and by relative size (|magnitude| / median service
    cost in the previous 28 days: < 10%, 10–30%, > 30%). Alert days in the 60 days after each legitimate change
    measure repeated alerting.

## 5. Pipeline validation

* Hand-calculated fixture (`tests/fixtures.py`) run through **both** engines. It covers duplicates vs a
  legitimate repeated line, credits, lower-case currency/category, missing region, a foreign currency and an unparseable
  cost. Expected values were computed by hand, independently of the code.
* Spark vs pandas parity on generated data and on the real FOCUS 100k sample. Tolerance is 0.011 on columns rounded
  to 2 decimals.
* Reconciliation in every run: rows (bronze = silver + quarantine + duplicates) and cost per
  currency (bronze = silver + quarantine + removed duplicates).
* Late-arriving data, idempotent reruns, empty input and missing optional columns are covered by tests.

## 6. External data

* FOCUS rule checks (subset) on synthetic and external files.
* External exports → adapter → Bronze/Silver/Gold (pandas; Spark too for the 100k sample) → dashboard.
* Forecasting on the 30-day AWS series: 1-day and 7-day horizons only, rolling origin from day 14.
  XGBoost is not applicable (it needs ≥ 56 days). No labels exist, so large residuals are reported as candidates only.

## 7. Reproduction

```bash
python experiments/analyze_generator.py                    # generator statistics (~40 s)
python scripts/download_external.py --full                 # external data (~700 MB)
python experiments/profile_focus_full.py data/external/focus_data_table.csv.gz   # ~90 s
python experiments/external_validation.py                  # ~2 min (incl. Spark)
python experiments/external_forecasting.py                 # ~30 s
python experiments/run_anomaly.py --seeds selection        # ~1 min
python experiments/run_forecasting.py --seeds evaluation   # ~35-45 min on 2 cores
python experiments/run_anomaly.py --seeds evaluation       # ~1 min
```

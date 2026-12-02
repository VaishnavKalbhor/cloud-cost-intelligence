# Initial audit (Phase 2)

Audit of the MVP at commit `65a2362` (originally `e0228c9`, see note in the validation report; branch `main`), done **before** any Phase 2 change.
Baseline reproduced on 30 Nov 2026 with `python -m pytest` (38 passed, exit 0) and `ccip all`
(exit 0). Output identical to the MVP report and saved in `results/baseline_original/`. Logs are in
`results/logs/baseline_*.log`. The edge-case probes cited below are in `experiments/audit_probes.py`,
with output in `results/logs/audit_probes_original.log`.

Severity: **Critical** = results or claims are invalid · **High** = wrong behaviour on realistic
input or a misleading claim · **Medium** = weak methodology or missing coverage · **Low** = cleanliness.

## 1. Evaluation methodology

| # | Finding | Severity | Correction |
|---|---|---|---|
| E1 | **Development and evaluation used the same data (seed 42).** Detector design decisions were made *after* looking at precision/recall on the seed-42 labels: the per-service warm-up, bias-centring of residuals, `min_abs_deviation` raised from 40 to 50, and a generator change that made anomaly sizes varied. The Prophet `yearly_seasonality=False` decision was also made from the seed-42 backtest. The reported 13/14 events / 96% precision and the WAPE numbers are therefore **in-sample** results. | Critical | Separate dev / selection / final-evaluation seeds. Freeze the config before the final run. Report the original numbers only as "original, in-sample". |
| E2 | Model selection (`select_best`) and the reported metrics use the same backtest folds, so the selected model's score is optimistically biased. | Medium | Report all models on held-out seeds. Selection is informative only. |
| E3 | Only one synthetic series, one seed and one workload type, so there is no variability estimate. The generator is a multiplicative trend × weekly pattern, which is Prophet's own model structure. | Critical | Four scenarios × 5 unseen seeds; mean ± CI across seeds (not across overlapping folds). |
| E4 | Prediction intervals (empirical quantiles) are estimated from **all** backtest folds and their coverage was never measured. Prophet's native intervals are computed then discarded (`yhat_lower_native` is dead code). | Medium | Estimate quantiles only from earlier folds; report empirical 80% coverage for both interval types. |
| E5 | Missing metrics: forecast bias, training/inference time, and cumulative (monthly-total) error for budgeting. | Medium | Add them to the experiment runner. |
| E6 | Anomaly evaluation counts any flagged day overlapping a label. There is no false-positive rate, no alerts/month, no detection delay and no per-type results. Only positive deviations are detected (drops are invisible). | High | Event (episode) and day-level metrics, detection delay, per type; two-sided detection. |
| E7 | Only one anomaly method exists, so there is nothing to compare against. | Medium | Add a forecast-residual detector, with thresholds chosen on dev seeds. |

## 2. Data generator and billing semantics

| # | Finding | Severity | Correction |
|---|---|---|---|
| G1 | Described as "FOCUS-aligned", but 10 of the 23 FOCUS 1.0 *Mandatory* columns are missing (BillingAccountName, BillingPeriodEnd, ChargeClass, ChargeDescription, ContractedCost, InvoiceIssuerName, ListCost, PricingQuantity, PricingUnit, PublisherName). Date columns are `YYYY-MM-DD`, not ISO 8601 UTC datetimes (`...T00:00:00Z`). It is really "FOCUS-style column names". | High | Add the missing mandatory columns and ISO datetimes, write a validator, and describe the result as *partial* compatibility. |
| G2 | All services and departments share the same calendar multipliers (weekend factor, month-end, December dip) with independent lognormal noise. Service series are therefore near-copies of each other at different scales (quantified in `docs/experimental_results.md` §2). | High | Scenario B with service-specific patterns and regime changes. |
| G3 | Budgets are computed from the generator's *noise-free future expected cost* × headroom. The plans are unrealistically well informed. This is not leakage into models (budgets are legitimate inputs), but it is unrealistic. | Low | Document it. Keep it for comparability. |
| G4 | No credits, refunds, purchases, discounts (EffectiveCost == BilledCost), late records or missing days. | Medium | Scenario D adds credits, missing data, duplicate ingestion and late-arriving records, labelled separately as *data-quality* events. |
| G5 | `_make_budgets` takes an unused `rng` argument. | Low | Remove it. |

## 3. Pipeline

| # | Finding | Severity | Correction |
|---|---|---|---|
| P1 | **Credits/adjustments are netted into the forecasting target.** `gold_daily_total` sums every charge category, so a credit appears as a spending drop (probe 3: usage 10 + credit −5 → 5). | High | Add `charge_category` to Gold. Forecast and detect on Usage. Report net cost separately. |
| P2 | **Silent currency dropping.** Silver keeps the most frequent currency and drops the rest without quarantining them. With a tie, the "base" currency is arbitrary (probe 2). | High | Quarantine table with reason. Configurable base currency. Report quarantined totals per currency. |
| P3 | Deduplication logic is undocumented: full-row duplicates after normalisation are dropped (probe 1). Legitimate identical line items would be lost. FOCUS exports carry no row identifier in 1.0 (the sample has a non-standard `Id`). | Medium | Document the rule (exact duplicate of all business columns after normalisation = re-ingestion). Keep distinguishing columns (SkuId, ChargeDescription, Id) so legitimate lines differ. Report counts. |
| P4 | **FOCUS adapter sums duplicate raw rows and drops credits** (probes 5–6), so duplicate ingestion is undetectable and totals don't reconcile with the source. | High | Adapter: no aggregation-based dedupe. Keep all charge categories. Deduplicate exact raw duplicates and report them. |
| P5 | Invalid rows are counted but discarded, with no quarantine to reconcile against. | Medium | Quarantine table. Reconciliation report: bronze = silver + quarantine + duplicates (rows and cost). |
| P6 | Parity test shows the Spark and pandas engines agree, but nothing checks that either is *correct*. | Medium | Hand-calculable fixture with independently computed expected Gold values. |
| P7 | Late-arriving records and repeated runs are untested. | Medium | Tests: partial export then full export, and idempotent reruns. |

## 4. Forecasting implementation

| # | Finding | Severity | Correction |
|---|---|---|---|
| F1 | No test checks that a *forecast* (not just a feature row) is unchanged when future observations change. The XGBoost recursion looks correct (`history.loc[ds] = value` uses predictions). | Medium | Leakage regression test across all three models and the backtest. |
| F2 | Hyperparameters are tuned per series on a validation window before the first cutoff (good). Segment models reuse the total-level parameters (acceptable, but undocumented). | Low | Document it. |
| F3 | `feature_row` recomputes features over the whole history at every recursive step (O(n·h)). Correct but slow. | Low | Accept. Recording inference time makes the cost visible. |

## 5. Budget and scenarios

| # | Finding | Severity | Correction |
|---|---|---|---|
| B1 | **The budget outlook ignores month-to-date actuals.** Only months *fully* inside the forecast window are evaluated. Mid-month there is no projection for the current month, which is the one budget owners care about. | High | `actual MTD + forecast(remaining days)`, never double counting. Tests: first/last day of month, already exceeded, missing budget, no forecast, credits. |
| B2 | Scenario panel shows "Forecast after scenario" with no label saying it is a hypothetical estimate. The off-hours lever assumes 12 h/day weekday runtime without saying so in the output. | Medium | Label as hypothetical with the assumptions shown. Unit-test the arithmetic. |
| B3 | The dashboard budget box (sum of department forecasts) and the KPI (company model) show different December totals (€61,259 vs €61,285). | Low | Label which forecast each figure uses. |

## 6. Dashboard, tests, docs, CI

| # | Finding | Severity | Correction |
|---|---|---|---|
| D1 | The data-source label ("synthetic FOCUS-style billing") is hard-coded, so it would be wrong for external data. | Medium | Write `run_metadata.json` in the pipeline. The dashboard reads it. |
| D2 | No dashboard test in the suite (AppTest was only run manually). | Medium | Add an AppTest smoke test. |
| T1 | `test_data_quality_issues_are_injected` uses an `or` that passes even if no exact duplicates exist. `test_detects_injected_spike` tolerates 3 flags on a clean series. `test_notebooks_compile` checks syntax only. | Low | Tighten them or drop them where they validate nothing. |
| T2 | No test for empty input, credits, mixed currency, budget MTD or scenario arithmetic. | Medium | Add them (see §3/§5). |
| R1 | README/CV text implies the pipeline was **built on Databricks** and "reconciles to the cent". The notebooks were only executed against a local stub, and reconciliation was tested with `rtol=1e-6`. | High | Reword: "Databricks-ready notebooks (validated locally with a stubbed runtime)". |
| R2 | CI and Docker are unverified (no runner, no Docker daemon). This is stated in the README. | — | Keep stating it. |

## Summary

The engineering is broadly sound (chronological splits, shifted features, recursive XGBoost
using its own predictions, tested SQL/pandas parity). The **headline numbers are not trustworthy
evidence**, for three reasons: (1) they are in-sample with respect to the design decisions; (2) a
single, smooth synthetic series matches Prophet's model structure; (3) credits, currencies and
duplicates were handled in ways that would distort real billing data. Phase 2 addresses these
in the order E1/E3 → P1/P2/P4 → B1 → E4–E7 → documentation.

## Resolution (added after the Phase 2 work)

| Finding | Resolution | Where |
|---|---|---|
| E1, E3 | Seed sets per purpose, frozen config hash, 4 scenarios × 5 held-out seeds | `configs/experiments.yaml`, `results/forecasting/freeze.json` |
| E2 | All models reported on held-out seeds; paired per-seed comparison | `results/forecasting/evaluation/paired_comparison.csv` |
| E4 | Empirical intervals from earlier folds only; native vs empirical coverage measured | `interval_coverage.csv` |
| E5 | Bias, cumulative (budget) error, fit/predict time added | `src/ccip/forecasting/metrics.py` |
| E6, E7 | Two-sided detectors, residual detector added, event/episode/day metrics, delay, per type/size | `src/ccip/anomaly/`, `results/anomaly/` |
| G1 | All 23 Mandatory columns, ISO timestamps, subset validator, wording changed to "partial compatibility" | `focus_validate.py` |
| G2, G4 | Scenarios B–D | `src/ccip/data/scenarios.py` |
| G3 | Kept and documented | `docs/limitations.md` |
| G5 | Removed | |
| P1 | `charge_category` in Gold, Usage vs net cost | `sql/transformations.sql` |
| P2, P5 | Quarantine table + reconciliation report | `pandas_pipeline.py`, `spark_pipeline.py` |
| P3, P4 | Full-record de-duplication; adapter passes rows and columns through (the first fix attempt was itself wrong, see validation report) | `focus.py` |
| P6, P7 | Hand-calculated fixture for both engines; late-arrival and rerun tests | `tests/test_pipeline.py` |
| F1 | Leakage regression test for all models | `tests/test_forecasting.py` |
| B1 | Month-to-date + remaining-forecast projection | `src/ccip/budget.py` |
| B2, B3 | Savings module with stated assumptions and a "hypothetical" label; dashboard labels the forecast used | `src/ccip/savings.py`, `dashboard/app.py` |
| D1, D2 | Source metadata shown; provider selector; AppTest tests | `dashboard/app.py`, `tests/test_end_to_end.py` |
| T1, T2 | Tests tightened or replaced | `tests/` |
| R1 | README and CV wording corrected | `README.md` |

# Experimental results

All numbers below come from files in `results/`. File paths are given for each table. Methodology:
`docs/experimental_methodology.md`. Limitations: `docs/limitations.md`.

## 1. Problem and motivation

Cloud bills are large, grow quickly and are hard to predict. Teams need to know (a) where the money goes,
(b) what next month will cost compared with the budget, and (c) when spend does something unexpected.
This project builds a reproducible pipeline from FOCUS-style billing exports to those three answers,
and compares a small number of understandable techniques for (b) and (c) under controlled conditions.

## 2. Synthetic-data validation (`results/generator_analysis/`)

Statistics over 5 analysis seeds per scenario (`summary_by_scenario.csv`):

| Metric (mean over seeds) | reference | A_stable | B_variable | C_structural | D_anomalies |
|---|---|---|---|---|---|
| Weekly seasonal strength (0–1) | 0.88 | 0.90 | 0.78 | 0.78 | 0.76 |
| Remainder after trend+weekly (% CV) | 4.1 | 3.7 | 6.6 | 5.2 | 6.2 |
| Median absolute day-to-day change (%) | 1.8 | 1.3 | 10.6 | 2.0 | 1.9 |
| Autocorrelation lag 1 / lag 7 | 0.84 / 0.94 | 0.84 / 0.94 | 0.80 / 0.91 | 0.92 / 0.95 | 0.84 / 0.91 |
| Spend growth, last 3 vs first 3 months | ×2.0 | ×2.0 | ×2.1 | ×2.4 | ×2.1 |
| Mean correlation of service remainders | 0.21 | 0.27 | 0.07 | 0.23 | 0.29 |
| Spread of service weekly profiles | 0.058 | 0.057 | 0.120 | 0.052 | 0.057 |
| Share of top 10% resources | 0.30 | 0.30 | 0.30 | 0.31 | 0.31 |

Findings:

* **The original generator is very regular.** The weekly pattern explains 88% of detrended variance, and only
  about 4% day-level variation remains. Spend doubles over 24 months through a smooth exponential trend.
* **Services are not exact copies, but they share structure.** Remainders correlate weakly (0.2–0.3)
  because noise is drawn per resource. Weekly *shapes* are nearly identical across services (profile spread 0.058)
  because every service uses the same calendar multipliers. Scenario B doubles the spread (0.120) and
  decorrelates services (0.07).
* **Synthetic vs the only real daily series** (AWS Usage, FOCUS sample, 30 days; `real_vs_synthetic_30d.csv`):
  the real series has a remainder CV of 19.3% and a 11.4% median daily change. The synthetic scenarios over their last
  30 days have 2.1–4.3% and 1.0–10.6%. Real spend grew about 8× within the month, and credits offset most of it.
  **The synthetic data is much smoother than this real account**, so synthetic error levels are optimistic.
* Realistic by design: weekend shutdown of non-prod, month-end batch peaks, long-tail resource costs
  (top 10% ≈ 30% of spend), duplicate rows (≈ 0.4%), missing regions (≈ 0.3%), lower-case currency codes.
  Simplified: no commitment discounts or amortisation (EffectiveCost = BilledCost), one currency, one provider,
  budgets derived from the generator's own expected cost. Not validated without real data: anomaly
  frequency and size, credit patterns, how often structural changes happen.
* FOCUS semantics: the Phase 1 data had 13 of the 23 Mandatory columns and date-only timestamps. Phase 2 adds the missing
  columns with plausible values and ISO 8601 UTC timestamps. The subset validator now passes, apart from the deliberately injected
  `eur` currency codes. This is **partial compatibility**, not full compliance (see `focus_validate.py`).

## 3. External data (`results/external/`)

| Dataset | Rows | Bronze → Silver | Quarantined | Duplicates removed | Reconciles | Spark = pandas |
|---|---|---|---|---|---|---|
| FOCUS 1.0 sample (100k) | 100,000 | 99,996 | 4 (no currency, zero cost) | 0 | rows ✔ cost ✔ (1,426.92 USD) | DQ report identical; Gold max diff 0.01 (rounding) |
| Microsoft FOCUS example | 135,272 | 135,272 | 0 | 0 | rows ✔ cost ✔ (35,445.86 USD) | not run |

* Schema mismatches handled: `ServiceProviderName` alias, hourly timestamps without `T`/`Z`, a `usage` category in lower case,
  null ResourceIds (467k in the full table), JSON tags, provider-specific `x_` columns, null currency.
* **Pipeline bug found by external data**: the Phase 2 de-duplication first keyed on the columns Silver
  keeps. On the Microsoft export that removed 46,153 distinct rows (34% of the cost). Keying on the complete raw record fixed it
  (0 removed, exact reconciliation). The same issue existed in the MVP's adapter, which summed rows.
* Multiple providers are kept apart. Gold carries `provider_name`, and the dashboard selects one provider by default.
* Short-horizon forecasting on real AWS data (30 days; `aws_short_horizon_summary.csv`):

  | Horizon | last value | seasonal naive | Prophet | folds |
  |---|---|---|---|---|
  | 1 day, WAPE | **23.6%** | 40.5% | 28.7% | 16 |
  | 7 days, WAPE | 35.5% | 39.2% | **27.5%** | 10 |

  Errors are an order of magnitude larger than on synthetic data. With 14–29 training days, Prophet has
  almost no history to separate trend from weekly pattern. XGBoost could not be evaluated (it needs ≥ 56 days).
  No large residuals passed the candidate-anomaly rule (|z| > 3 against earlier residuals), because the series
  is noisy throughout. The 24–25 September jump stands out visually but is within the scale of the other errors.

## 4. Forecasting (`results/forecasting/evaluation/`, 5 held-out seeds × 6 folds per scenario)

### Original vs revised

| | Prophet 30-d WAPE | XGBoost | Seasonal naive |
|---|---|---|---|
| Original MVP (reference, seed 42, in-sample, `results/baseline_original/`) | 1.41% | 2.78% | 5.64% |
| Revised, reference scenario, 5 unseen seeds (mean ± 95% CI) | **2.40 ± 0.90%** | 3.29 ± 1.42% | 5.02 ± 2.07% |

The ranking holds, but the original Prophet figure was about 40% better than what unseen seeds give.

### WAPE by scenario and horizon (mean ± 95% CI across seeds, `summary.csv`)

| Scenario | Model | 7 days | 30 days | 90 days |
|---|---|---|---|---|
| reference | seasonal naive | 4.71 ± 1.98 | 5.02 ± 2.07 | 5.16 ± 1.45 |
| | Prophet | 2.06 ± 0.62 | **2.40 ± 0.90** | **3.11 ± 1.57** |
| | XGBoost | **1.93 ± 0.66** | 3.29 ± 1.42 | 5.54 ± 4.00 |
| A_stable | seasonal naive | 4.10 ± 1.10 | 4.57 ± 1.12 | 4.81 ± 0.81 |
| | Prophet | 1.60 ± 0.58 | **2.01 ± 0.77** | **2.76 ± 1.38** |
| | XGBoost | **1.47 ± 0.66** | 2.62 ± 0.45 | 5.28 ± 1.31 |
| B_variable | seasonal naive | 6.93 ± 1.62 | 8.05 ± 2.10 | 8.69 ± 1.66 |
| | Prophet | **4.95 ± 1.25** | **6.64 ± 1.53** | **7.35 ± 2.56** |
| | XGBoost | 5.33 ± 0.97 | 8.45 ± 1.21 | 12.05 ± 2.88 |
| C_structural | seasonal naive | 5.95 ± 0.92 | 6.40 ± 0.96 | 6.28 ± 0.62 |
| | Prophet | 2.39 ± 0.63 | **2.78 ± 0.63** | **3.64 ± 0.49** |
| | XGBoost | **2.34 ± 0.45** | 3.36 ± 0.56 | 5.89 ± 1.59 |
| D_anomalies | seasonal naive | 5.23 ± 2.07 | 6.02 ± 1.76 | 6.70 ± 1.31 |
| | Prophet | 2.56 ± 1.42 | **3.17 ± 1.45** | **4.13 ± 2.10** |
| | XGBoost | **2.51 ± 0.49** | 3.37 ± 0.81 | 4.59 ± 2.10 |

Paired view at 30 days (`paired_comparison.csv`): Prophet has the lowest WAPE in 3–4 of 5 seeds in every scenario.
XGBoost's mean disadvantage at 30 days is 0.2–1.8 points, and its 95% CI includes 0 in A, C, D and reference.
In B the lower bound is about 0, so that difference is borderline. At 90 days XGBoost is clearly worse than Prophet in A
(+2.5 ± 2.4 points), B (+4.7 ± 3.4) and C (+2.3 ± 1.9), but not in D or reference.

### Budget view: error of the *total* spend (cumulative error, 90 days)

| Scenario | seasonal naive | Prophet | XGBoost |
|---|---|---|---|
| reference | **1.99%** | 2.63% | 4.61% |
| A_stable | **1.72%** | 2.41% | 4.56% |
| B_variable | 5.19% | **4.97%** | 9.50% |
| C_structural | **2.51%** | 2.64% | 4.72% |
| D_anomalies | 4.16% | 3.35% | **3.32%** |

Daily errors of the naive model cancel out over a month. For budget totals it is as good as Prophet in four scenarios,
even though its daily WAPE is about twice as high. **The right model depends on whether you need the
daily shape or the monthly total.**

### Bias and timing

* XGBoost over-forecasts at 90 days (+3.2% to +5.9% bias in A, B, C and reference). The recursive
  level-ratio target compounds a slight upward drift. Prophet's bias stays within ±1.7%.
* Mean fit / predict time per fold (2 cores, 2 workers): seasonal naive < 0.01 s; Prophet 0.10 s / 0.06 s;
  XGBoost 13.2 s / 1.5 s (600 trees plus 90 recursive single-row predictions; contention from parallel workers inflates it).

### Prediction intervals (nominal 80%, `interval_coverage.csv`)

| Interval | 7 days | 30 days | 90 days |
|---|---|---|---|
| Prophet native | 85% | 77% | 69% |
| Empirical, Prophet residuals | 64% | 59% | 53% |
| Empirical, XGBoost residuals | 64% | 59% | 54% |
| Empirical, seasonal naive residuals | 74% | 73% | 71% |

Every interval under-covers at longer horizons. Empirical intervals from 2–5 earlier folds are too narrow.
Prophet's own intervals are closest to nominal. In the structural (C) and variable (B) scenarios they fall to 67–69%
at 30 days. The dashboard shows a warning next to its interval.

### Interpretation

* **Prophet** suits this problem because spend here is trend × weekly pattern plus calendar effects, which is its model
  structure. Low `changepoint_prior_scale` (0.01) was chosen for 17 of 25 series: a smooth trend generalises best.
  It degrades most in B (irregular, persistent deviations) and when structural changes happen near the cutoff
  (`failure_examples.png`).
* **XGBoost** is the best or tied at 7 days (it reacts to the latest lags) but has the steepest error growth
  (`error_vs_horizon.png`): recursive forecasting feeds its own errors back as lags, and it extrapolates the
  last ratios. Three of the four worst 30-day folds are XGBoost (two in B, one in reference).
* **Seasonal naive** cannot follow growth or month-end peaks (periodic bumps in `error_vs_horizon.png`),
  but it is unbiased in total, cheap and robust. It is a strong baseline for monthly budget totals.
* **Late-arriving records** (D): at a cutoff a median of €350 (up to €793) of the last days' usage
  was not yet ingested. Training on "as-known" data did not change the ranking.

## 5. Anomaly detection (`results/anomaly/`)

Thresholds were selected on the selection seeds before evaluation. Both methods picked the strictest candidate
(`|z| > 5`, change > €50/day **and** > 10% of expected; `selected_thresholds.json`).

### Primary result: frozen held-out run (`evaluation_v1_frozen/`)

| Method | Scenario | Event recall | Episode precision | Event F1 | False alerts / month | Day FPR | Median delay |
|---|---|---|---|---|---|---|---|
| Rolling (A) | C_structural | 0.78 | 0.44 | 0.56 | 0.38 | 1.2% | 0 d |
| Rolling (A) | D_anomalies | 0.66 | 0.56 | 0.60 | 0.42 | 1.0% | 0 d |
| Residual (B) | C_structural | 0.75 | 0.34 | 0.46 | 0.68 | 1.5% | 0 d |
| Residual (B) | D_anomalies | 0.67 | 0.67 | 0.66 | 0.30 | 0.7% | 0 d |

### Post-hoc rerun after bug fixes (`evaluation/`, same evaluation seeds, so not strictly unseen)

After the frozen run, new unit tests found two bugs in the rolling detector: (1) growth corrected twice on month-end days,
and (2) a minimum-scale floor computed from the median of the *whole* series, a small use of future data. The fixed version
gives rolling F1 0.56 (C) and 0.59 (D), against 0.56 and 0.60 before. The residual detector is unchanged (0.46 / 0.66).
**The bugs had a negligible effect on these metrics. The fix matters for correctness, not for the comparison.**

### By anomaly type (post-fix, selected thresholds, `recall_by_type.csv`)

| Type | Rolling recall | Residual recall | Note |
|---|---|---|---|
| accidental provisioning | 0.95 | 0.94 | New untagged resources: large and obvious |
| point spike (1 day) | 0.90 | 0.84 | |
| spike 1–3 days (C) | 0.78 | 0.74 | |
| sustained (7–21 days) | 0.70 | 0.80 | Residual is better: the rolling baseline absorbs the new level after about 3 weeks |
| drop | 0.10 | 0.06 | Median drop is €11.5/day (11.5% of the service). The €50 floor makes most drops undetectable |

On the 110 events both methods could score (the residual detector needs about 150 days of warm-up), recall is
0.71 (rolling) vs 0.69 (residual).

### By relative size (`recall_by_size.csv`)

| Size (vs service daily cost) | Rolling | Residual |
|---|---|---|
| < 10% | 0.13 | 0.15 |
| 10–30% | 0.50 | 0.44 |
| > 30% | 0.93 | 0.94 |

### Threshold trade-off (evaluation seeds, all predetermined candidates; `threshold_tradeoff.png`)

| Candidate | Rolling recall | Rolling false alerts / month | Residual recall | Residual false alerts / month |
|---|---|---|---|---|
| original MVP rule: z > 4, > €50 | 0.76 | 0.66 | 0.76 | 0.75 |
| z > 4, > 10% | 0.86 | 1.00 | 0.83 | 1.59 |
| z > 3, > €25 and > 5% | 0.88 | 1.17 | 0.84 | 1.79 |
| **z > 5, > €50 and > 10% (selected)** | 0.72 | 0.42 | 0.71 | 0.49 |

Relaxing the thresholds raises recall by about 15 points but roughly triples false alerts. A relative floor (10%) adapts to
service size better than the MVP's single euro floor, which stops small services alerting at all and lets large services
alert on noise.

### False alerts and structural changes

* Causes of false alert episodes per run (post-fix, `headline_by_scenario.csv`): in C, rolling had 3.2 noise + 5.0 from
  legitimate changes, residual 7.2 + 5.2. In D, the data-quality "missing records" events caused 1.6–1.8
  false alerts per run: a drop in delivered data looks like a spend drop. Duplicate ingestion caused none (Silver removes it).
* Repeated alerting after legitimate changes (`structural_change_summary.csv`): migrations triggered on average 13 (rolling)
  and 15 (residual) alert days in the following 60 days, up to 55 for one residual case. Level increases triggered 8.3 vs 5.5.
  New services triggered almost none (warm-up). The rolling detector stops alerting after about 3 weeks because
  its 4-week median catches up. The residual detector stops after its next monthly refit, but a migration
  that changes the trend can keep it alerting for longer.
* Unlabelled seasonal campaigns produce false alerts too (e.g. RDS 24–30 Nov, the Black Friday uplift in
  `false_alert_examples.csv`). A real deployment needs a calendar of known events.

### Interpretation

Neither detector dominates. The residual detector has better precision in D and catches sustained anomalies better.
The rolling detector is far cheaper (0.2 s vs 12 s per dataset), needs no warm-up, and produces fewer false alerts after
structural change. For a small FinOps team the rolling detector with a relative floor is the pragmatic default. The bigger
lever is threshold choice, not the method.

## 6. Pipeline validation summary

See `docs/validation_report.md`. All reconciliation checks balance on synthetic data, both external datasets and the
hand-built fixture. Spark and pandas agree exactly on data-quality counts and within 0.01 on rounded Gold columns.

## 7. Observed weaknesses and future work

* Real long billing history is the main gap. The next step is a multi-month export from a real account, or a usage trace with
  transparent pricing, to recalibrate thresholds and see whether the ranking survives.
* Try a direct multi-horizon XGBoost (one model per horizon bucket) to remove recursive drift. Report Prophet native intervals
  with a calibration factor learned on validation folds.
* Anomaly detection: two-stage alerting (alert, then suppress once a new level persists for N days); per-service relative
  thresholds; a known-events calendar; data-completeness checks before scoring the latest days.
* Budget: deduct expected credits (they are large in the real AWS sample) when forecasting net cost.

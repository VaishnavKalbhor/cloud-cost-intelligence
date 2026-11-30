# Interview preparation

Short answers to the questions this project is likely to raise. Numbers are from `docs/experimental_results.md`.

## What is the project, in one minute?

A reproducible pipeline that takes FOCUS-format cloud billing exports through Bronze/Silver/Gold layers
(pandas locally, PySpark + SQL for Databricks), then answers three questions: where the money goes, what
the next 7/30/90 days will cost against budget, and when spend is unusual. It compares three forecasting
methods and two anomaly detectors under controlled synthetic scenarios with held-out seeds, and validates
the pipeline on public FOCUS sample data.

## Why FOCUS?

It is the FinOps Foundation's open billing schema, supported by AWS, Azure, GCP and Oracle exports. Building on it means
the same pipeline accepts several providers. Be precise: the synthetic data is *partially compatible*. It has all
Mandatory columns and passes the checked subset of rules. Even the official sample fails some rules (timestamp format, a
lower-case `usage`).

## Why both pandas and Spark?

Databricks runs Spark. A laptop (especially on Windows) runs pandas more easily. Both engines implement the same rules.
A parity test checks they agree, and a hand-calculated fixture checks that each is actually *correct*, because agreement
alone could hide a shared bug.

## Tricky data decisions

* **Duplicates**: a row is a duplicate only if the whole raw record repeats (ignoring ingestion metadata). Keying on fewer
  columns wrongly removed 34% of a real Microsoft export. The trade-off: truly identical repeated charges without any
  distinguishing column are collapsed.
* **Credits**: kept, but forecasting uses Usage cost. In the real AWS sample, credits cancel most of the usage, so netting
  them would make spend look like it collapses.
* **Currencies**: never summed together. Non-base currency rows go to a quarantine table with a reason, and every run reconciles
  rows and cost per currency.
* **Late data**: forecasts at a cutoff only see rows ingested by then (the `x_IngestionDate` simulation).

## Forecasting: what did you learn?

* Held-out results differ from the first single-seed result: Prophet's 30-day WAPE on the reference scenario went from 1.41%
  (in-sample) to 2.40 ± 0.90% across 5 unseen seeds. **Evaluate on data you did not design against.**
* Prophet was best on average at 30 and 90 days in every scenario. Its structure (trend × weekly + calendar) matches how
  cloud spend behaves here. A smooth trend (`changepoint_prior_scale` 0.01) was chosen for most series.
* XGBoost ties or wins at 7 days but degrades with horizon: recursive forecasting feeds its own errors back, and it drifted
  upward (+3–6% bias at 90 days). A direct multi-horizon model is the obvious next step.
* Seasonal naive has twice the daily error but often the *best monthly total*, because errors cancel. Pick the metric that
  matches the decision: daily shape vs. budget total.
* Uncertainty intervals under-cover (Prophet native 77% at 30 days for a nominal 80%; empirical 53–74%). Say this
  openly instead of presenting the bands as reliable.
* On 30 real AWS days, errors are 24–40%. The synthetic data is far smoother than reality.

## Anomaly detection

* Two approaches: a rolling same-weekday median/MAD z-score, and residuals from a monthly-refit Prophet forecast. Both are two-sided
  and use only past data (tested).
* Thresholds were chosen on separate seeds before evaluation. The strictest candidate (|z| > 5, > €50 **and** > 10%) won.
  Relaxing it raises recall by about 15 points but triples false alerts. The relative floor is better than one euro value for all services.
* Neither method dominates (F1 0.56–0.66). The residual detector is better on sustained anomalies. The rolling one is 60× cheaper and needs no
  warm-up. Small anomalies (< 10% of a service) and drops are mostly missed. Structural changes like migrations cause about 2 weeks of
  repeated alerts, which suggests suppressing alerts once a new level persists.
* Data-quality problems look like spend drops (missing records). Duplicate ingestion did not cause alerts because Silver removes it first.

## What went wrong, and how did you handle it?

* An audit found the first results were in-sample, the generator matched Prophet's assumptions, and credits/currencies were mishandled.
* Tests written in Phase 2 found real bugs: a detector that used a whole-series median (future data), and double-counted growth on
  month-end days. These were found *after* the frozen evaluation, so the frozen results stay primary and the post-fix rerun is labelled post hoc.
  The fix changed F1 by about 0.01.
* The MLflow store was deleted once by mistake. The runs were re-logged from the saved metrics. Results stored as CSV/JSON made that possible.

## Limitations to state up front

No long real billing history and no real anomaly labels. Databricks, Docker and CI are written but not executed. Spark was only
tested locally on up to 100k rows. Savings figures are hypothetical what-ifs, not measured savings.

## Likely follow-up questions

* *Why WAPE and not MAPE?* MAPE explodes on near-zero days and weights all days equally. WAPE is "% of spend mis-forecast".
* *Why not LSTM or Transformers?* Two years of daily data is about 700 points per series. Simpler models are competitive, cheaper and explainable.
  The brief also asked for three well-evaluated methods rather than many.
* *How do you avoid leakage?* Chronological rolling origin, features shifted by ≥ 1 day, calendar-only exogenous features, tuning on a
  pre-backtest window, separate seed sets, a frozen config hash, and a test that replaces future values and checks forecasts don't change.
* *How would you productionise it?* A daily Databricks job (bundle included), the Gold tables as the contract, alerts with suppression rules,
  and a known-events calendar. Monitor interval coverage and recalibrate.

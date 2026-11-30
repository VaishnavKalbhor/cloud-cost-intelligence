# Dataset sources

Every dataset used or considered, with what was actually checked. Downloads are reproducible with
`python scripts/download_external.py [--full]`, which verifies SHA-256 checksums. Raw files are
git-ignored and never committed.

## Summary

| Dataset | Provenance | Licence | Rows | Days | Used for |
|---|---|---|---|---|---|
| FOCUS 1.0 sample, 100k rows | Anonymised real billing (per its README) | CC BY 4.0 | 100,000 | 30 (AWS) | Pipeline validation (pandas + Spark), FOCUS checks |
| FOCUS 1.0 sample, full table | Same | CC BY 4.0 | 5,488,359 | 30 (AWS, Oracle), 19 (Microsoft), 2 (Google) | Streaming profile; 1-/7-day forecasting on AWS |
| Microsoft FinOps toolkit `EA-Cost-FOCUS_1.0.csv` | Microsoft sample export; anonymisation/obfuscation suspected (see below) | MIT (finops-toolkit repo) | 135,272 | 19 | Pipeline validation, de-duplication bug discovery |
| Microsoft FinOps toolkit open data (PricingUnits, Regions, Services, ResourceTypes) | Reference/mapping tables, not billing | MIT | 383–2,014 per file | – | Inspected only (no billing data) |
| `sairamn/gcp-cloud-billing-cost` (Hugging Face) | Unknown, empty dataset card | MIT | 124,275 (per HF viewer) | not verified | **Not used**: download blocked here, provenance unknown |
| Synthetic generator (this repo) | Synthetic | MIT | ~60k per dataset | 730 | All forecasting and anomaly experiments |

No public dataset had both (a) more than about one month of continuous daily history and (b) labelled anomalies.
The multi-month forecasting and anomaly experiments therefore use synthetic data only (see `docs/limitations.md`).

## 1. FinOps Foundation FOCUS Sample Data

* Source: https://github.com/FinOps-Open-Cost-and-Usage-Spec/FOCUS-Sample-Data (folder `FOCUS-1.0`)
* Download URLs:
  `https://raw.githubusercontent.com/FinOps-Open-Cost-and-Usage-Spec/FOCUS-Sample-Data/main/FOCUS-1.0/focus_sample_100000.csv.gz` (9.2 MB,
  sha256 `76e91586…bf6f8a`) and the Git-LFS object
  `https://media.githubusercontent.com/media/FinOps-Open-Cost-and-Usage-Spec/FOCUS-Sample-Data/main/FOCUS-1.0/focus_data_table.csv.gz`
  (496 MB gzip, sha256 `c198cda7…1018c`). A plain `git clone` only fetches an LFS pointer for the full table.
* Licence: CC BY 4.0 (`license.md`). Attribution: FinOps Foundation.
* Provenance: the repository README calls it "anonymized real world FOCUS data". AWS is "full month",
  Google "partial month", Oracle "full month", and Microsoft comes from the Microsoft FinOps Toolkit sample.
  This README claim could not be verified independently.
* Facts measured here (`results/external/focus_full_profile.json`, streamed in chunks):
  * 5,488,359 rows. AWS 5,181,336 · Microsoft 270,492 · Oracle 36,416 · Google Cloud 115.
  * Date ranges: AWS 2024-09-01 → 09-30 (30 days) · Oracle 30 days · Microsoft 09-01 → 09-19 · Google 2024-03-20/21.
  * Currency: USD only. 227 rows have no BillingCurrency (all with zero cost).
  * Charge categories: Usage 5,457,377 · Credit 17,334 · Adjustment 12,740 · Tax 515 · Purchase 278, plus 115 rows `usage` in lower case (invalid in FOCUS).
  * BilledCost 103,121.71 USD vs EffectiveCost 74,923.44 USD (commitment discounts / amortisation).
  * **Credits are large.** For AWS, daily Usage grows from about 1,000 to 8,000 USD within the month, while credits offset most of it
    (e.g. 2024-09-25: Usage 8,759, Credit −6,307). Forecasting net cost and forecasting usage are very different problems.
  * ResourceId is null in 467,554 rows. The `Id` column (a row identifier, not part of FOCUS 1.0) has no duplicates.
  * Hourly granularity (ChargePeriodStart such as `2024-09-17 15:00:00`).
* FOCUS rule checks (subset, `ccip.ingestion.focus_validate`): all 21 Mandatory columns are present. Failures:
  timestamps not in `YYYY-MM-DDTHH:mm:ssZ` format (all rows), nulls in ContractedCost (683), ServiceCategory (27),
  PublisherName (12), ListCost (6), InvoiceIssuerName (2), BillingCurrency (4); ChargeCategory `usage`;
  ServiceCategory values `GCP` and `Others` (not in the 1.0 list); 37 charges outside their billing period.
  **The official sample is itself not fully FOCUS-conformant.**
* Suitability: good for ingestion testing (real schema, real messiness, four providers). Forecasting is limited to
  1-day and 7-day horizons on 30 days of AWS data. There are no anomaly labels.

## 2. Microsoft FinOps toolkit: open data and example exports

* Source: https://github.com/microsoft/finops-toolkit (`src/open-data`); documentation:
  https://learn.microsoft.com/en-us/cloud-computing/finops/toolkit/open-data (the learn.microsoft.com page could not be fetched from this environment, so the files were taken from the GitHub repository).
* Licence: MIT (repository licence).
* `PricingUnits.csv`, `Regions.csv`, `Services.csv`, `ResourceTypes.csv`: reference mappings for normalising Azure data.
  **They are not billing data.** They were inspected but not used.
* `dataset-examples/EA-Cost-FOCUS_1.0.csv` (LFS object, 204 MB, sha256 `9b192e20…a8603`):
  * 135,272 rows, 96 columns (FOCUS columns plus many `x_` provider columns), USD, 2024-06-01 → 06-19 (19 days, last day partial).
  * Usage 135,271 rows, Purchase 1. **40,143 Usage rows have negative BilledCost**, with ChargeClass empty and PricingCategory `Standard`
    (mostly Storage, Defender, Bandwidth meters). Daily totals are almost constant (about 1,905 USD/day).
    Both observations suggest values were obfuscated for publication. **Treat this as a schema sample, not as real spending behaviour.**
  * FOCUS checks: all 21 Mandatory columns present. Timestamps use `2024-06-01T00:00Z` (no seconds), so they fail the strict format check.
    PublisherName is null in 637 rows.
  * **It exposed a real pipeline bug**: the first Phase 2 de-duplication key used only the columns that Silver keeps.
    It removed 46,153 (34%) rows that are distinct in the source. A second version keyed on the adapter's reduced columns still removed 18,040.
    Keying on the complete normalised raw record removes 0 rows and Silver reconciles exactly to the source total (35,445.86 USD).
* Suitability: ingestion and schema testing only.

## 3. Hugging Face `sairamn/gcp-cloud-billing-cost`

* Source: https://huggingface.co/datasets/sairamn/gcp-cloud-billing-cost
* Metadata (from the dataset page, viewed through a web fetch): MIT licence, 124,275 rows, 15 columns
  (Resource ID, Service Name, Usage Quantity, Usage Unit, Region/Zone, CPU/Memory Utilization, network bytes,
  usage start/end dates, cost columns in USD and a "Total Cost (INR)" column). The preview starts 2022-01-01.
  The dataset card is empty, so provenance and creation method are not stated.
* Download: **blocked in this environment** (HTTP 403 from the network proxy for huggingface.co). To reproduce elsewhere:
  `python -c "import pandas as pd; pd.read_parquet('hf://datasets/sairamn/gcp-cloud-billing-cost/...')"` or
  `huggingface-cli download sairamn/gcp-cloud-billing-cost --repo-type dataset`.
* Assessment: not FOCUS. Provenance is unknown. Utilisation metrics alongside cost and a mixed USD/INR currency
  suggest generated data. **Not used.** It should not be presented as real billing data without
  verification.

## 4. FOCUS specification

* Source: https://focus.finops.org/ and the specification source
  https://github.com/FinOps-Open-Cost-and-Usage-Spec/FOCUS_Spec (tag `v1.0`, cloned here). Column feature levels,
  nullability and allowed values were read from `specification/columns/*.md`. Date/time and currency rules come from
  `specification/attributes/`.
* Used to build `src/ccip/ingestion/focus_validate.py`, which covers a **subset** of the rules (listed in its docstring).

## 5. Not attempted

* Public cluster/usage traces (Google cluster-data, Alibaba) converted to estimated costs: optional in the brief and
  not done, to keep scope small. If added, costs must be labelled as derived from pricing assumptions.

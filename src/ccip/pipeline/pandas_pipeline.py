"""Pandas implementation of the medallion pipeline (local engine).

Mirrors spark_pipeline.py + sql/transformations.sql, so the project can be run on a laptop
without Java/Spark. tests/test_pipeline_parity.py checks both engines agree and
tests/test_pipeline.py checks both against hand-calculated expected values.

Silver rules (identical in both engines, documented in docs/experimental_methodology.md):
1. Type and normalise: trim strings, upper-case currency, canonical ChargeCategory case,
   timestamps parsed as UTC.
2. Quarantine invalid rows with a reason: missing/unparseable charge period, missing service,
   unparseable BilledCost, currency not a 3-letter ISO code.
3. Impute missing RegionId from resource metadata, RegionName from observed id->name pairs.
4. De-duplicate: two rows are duplicates when *every column of the raw record* is equal after
   light normalisation (trim, empty -> null, upper-case currency, canonical ChargeCategory).
   All source columns count, not only the ones Silver keeps - an earlier version keyed on the
   Silver columns and wrongly removed 34% of a real Microsoft FOCUS export whose rows differ
   only in columns Silver drops. Ingestion metadata (_source_file, _ingested_at,
   x_IngestionDate) is excluded, so a record re-delivered in a later export is a duplicate;
   the earliest ingestion date is kept. Genuinely identical repeated charges are
   indistinguishable from re-ingestion and would be collapsed - a documented limitation.
5. Currency separation: rows not in the base currency are quarantined (never summed together).
6. Credits, refunds and other charge categories are kept; Gold separates Usage from net cost.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from ccip import config
from ccip.io import write_table

SILVER_BILLING_COLUMNS = [
    "charge_period_start", "charge_date", "billing_month", "ingestion_date", "row_id", "sub_account_id",
    "provider_name", "charge_category", "charge_description", "service_category", "service_name", "sku_id",
    "region_id", "region_name", "resource_id", "resource_type", "consumed_quantity", "consumed_unit",
    "billed_cost", "effective_cost", "currency",
]  # fmt: skip
INGESTION_METADATA = ("_source_file", "_ingested_at", "x_IngestionDate")


def record_columns(columns) -> list[str]:
    """Raw columns that identify a billing record (everything except ingestion metadata)."""
    return sorted(c for c in columns if c not in INGESTION_METADATA)


def _clean_str(s: pd.Series) -> pd.Series:
    s = s.astype("string").str.strip()
    return s.mask(s == "")


def _to_ts(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce", utc=True, format="ISO8601").dt.tz_localize(None)


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    return df[name] if name in df.columns else pd.Series(pd.NA, index=df.index, dtype="string")


def base_currency_from(counts: pd.Series) -> str:
    """Configured base currency, else the most frequent one (ties broken alphabetically)."""
    configured = os.environ.get("CCIP_BASE_CURRENCY")
    if configured:
        return configured.upper()
    if counts.empty:
        return "EUR"
    top = counts[counts == counts.max()].index
    return str(sorted(top)[0])


def build_bronze(raw_dir: Path) -> dict[str, pd.DataFrame]:
    raw_dir = Path(raw_dir)
    now = pd.Timestamp.now(tz="UTC")

    def read(name: str) -> pd.DataFrame:
        path = raw_dir / name
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        df["_source_file"] = str(path)
        df["_ingested_at"] = now
        return df

    budgets_path = raw_dir / config.RAW_BUDGETS
    budgets = (
        read(config.RAW_BUDGETS)
        if budgets_path.exists()
        else pd.DataFrame(columns=["department", "month", "allocated_budget", "currency"])
    )
    return {
        "bronze_billing": read(config.RAW_BILLING),
        "bronze_resources": read(config.RAW_RESOURCES),
        "bronze_budgets": budgets,
    }


def _resources(r: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "resource_id": _clean_str(r["resource_id"]),
            "resource_name": _clean_str(r["resource_name"]),
            "service_name": _clean_str(r["service_name"]),
            "resource_type": _clean_str(r["resource_type"]),
            "department": _clean_str(r["department"]),
            "environment": _clean_str(r["environment"]).str.lower(),
            "cost_center": _clean_str(r["cost_center"]),
            "region_id": _clean_str(r["region_id"]),
            "created_date": _to_ts(r["created_date"]).dt.normalize(),
            "decommissioned_date": _to_ts(r["decommissioned_date"]).dt.normalize(),
        }
    )
    return out[out["resource_id"].notna()].drop_duplicates("resource_id")


def build_silver(bronze: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], dict]:
    raw = bronze["bronze_billing"]
    resources = _resources(bronze["bronze_resources"])
    cps = _to_ts(_col(raw, "ChargePeriodStart"))
    norm = raw[record_columns(raw.columns)].apply(_clean_str)
    for c, f in (("BillingCurrency", str.upper), ("ChargeCategory", str.title)):
        if c in norm:
            norm[c] = norm[c].map(lambda v, f=f: f(v) if isinstance(v, str) else v)
    b = pd.DataFrame(
        {
            "charge_period_start": cps,
            "charge_date": cps.dt.normalize(),
            "billing_month": _to_ts(_col(raw, "BillingPeriodStart")).dt.normalize(),
            "ingestion_date": _to_ts(_col(raw, "x_IngestionDate")).dt.normalize(),
            "row_id": _clean_str(_col(raw, "Id")),
            "sub_account_id": _clean_str(_col(raw, "SubAccountId")),
            "provider_name": _clean_str(_col(raw, "ProviderName")),
            "charge_category": _clean_str(_col(raw, "ChargeCategory")).str.title(),
            "charge_description": _clean_str(_col(raw, "ChargeDescription")),
            "service_category": _clean_str(_col(raw, "ServiceCategory")),
            "service_name": _clean_str(_col(raw, "ServiceName")),
            "sku_id": _clean_str(_col(raw, "SkuId")),
            "region_id": _clean_str(_col(raw, "RegionId")),
            "region_name": _clean_str(_col(raw, "RegionName")),
            "resource_id": _clean_str(_col(raw, "ResourceId")),
            "resource_type": _clean_str(_col(raw, "ResourceType")),
            "consumed_quantity": pd.to_numeric(_col(raw, "ConsumedQuantity"), errors="coerce"),
            "consumed_unit": _clean_str(_col(raw, "ConsumedUnit")),
            "billed_cost": pd.to_numeric(_col(raw, "BilledCost"), errors="coerce"),
            "effective_cost": pd.to_numeric(_col(raw, "EffectiveCost"), errors="coerce"),
            "currency": _clean_str(_col(raw, "BillingCurrency")).str.upper(),
            "_record_key": pd.util.hash_pandas_object(norm, index=False).to_numpy()
            if len(norm.columns)
            else 0,
        }
    )
    valid_ccy = b["currency"].fillna("").str.fullmatch(r"[A-Z]{3}")
    reason = np.select(
        [b["charge_date"].isna(), b["service_name"].isna(), b["billed_cost"].isna(), ~valid_ccy],
        [
            "invalid_charge_period",
            "missing_service_name",
            "invalid_billed_cost",
            "invalid_currency",
        ],
        default="",
    )
    quarantine = b[reason != ""].assign(quarantine_reason=reason[reason != ""])
    valid = b[reason == ""].copy()

    region_missing_before = int(valid["region_id"].isna().sum())
    res_region = resources.set_index("resource_id")["region_id"]
    valid["region_id"] = valid["region_id"].fillna(valid["resource_id"].map(res_region))
    names = (
        valid.dropna(subset=["region_id", "region_name"]).groupby("region_id")["region_name"].min()
    )
    valid["region_name"] = valid["region_name"].fillna(valid["region_id"].map(names))

    before = len(valid)
    cost_before = valid.groupby("currency")["billed_cost"].sum()
    valid = valid.sort_values("ingestion_date", na_position="last").drop_duplicates(
        "_record_key", keep="first"
    )
    duplicate_cost = (cost_before - valid.groupby("currency")["billed_cost"].sum()).fillna(0.0)

    counts = valid["currency"].value_counts()
    base = base_currency_from(counts)
    foreign = valid[valid["currency"] != base].assign(quarantine_reason="non_base_currency")
    billing = valid[valid["currency"] == base][SILVER_BILLING_COLUMNS]
    billing = billing.sort_values(
        ["charge_period_start", "service_name", "resource_id"], na_position="first"
    )
    quarantine = pd.concat([quarantine, foreign], ignore_index=True)[
        SILVER_BILLING_COLUMNS + ["quarantine_reason"]
    ]

    dq = {
        "bronze_billing_rows": len(raw),
        "silver_billing_rows": len(billing),
        "quarantined_rows": len(quarantine),
        "quarantine_reasons": {
            k: int(v)
            for k, v in quarantine["quarantine_reason"].value_counts().sort_index().items()
        },
        "duplicate_rows_removed": before - len(valid),
        "region_missing_before_imputation": region_missing_before,
        "region_missing_after_imputation": int(billing["region_id"].isna().sum()),
        "base_currency": base,
        "charge_categories": {
            k: int(v) for k, v in billing["charge_category"].value_counts().sort_index().items()
        },
        "negative_cost_rows": int((billing["billed_cost"] < 0).sum()),
    }
    dq["reconciliation"] = reconcile(
        b, billing, quarantine, duplicate_cost, base, dq["duplicate_rows_removed"]
    )

    bu = bronze["bronze_budgets"]
    budgets = pd.DataFrame(
        {
            "department": _clean_str(bu["department"]),
            "month": _to_ts(bu["month"]).dt.normalize(),
            "allocated_budget": pd.to_numeric(bu["allocated_budget"], errors="coerce"),
            "currency": _clean_str(bu["currency"]).str.upper(),
        }
    )
    budgets = budgets[budgets["department"].notna() & budgets["month"].notna()].drop_duplicates(
        ["department", "month"]
    )
    silver = {
        "silver_billing": billing.reset_index(drop=True),
        "silver_resources": resources.reset_index(drop=True),
        "silver_budgets": budgets.reset_index(drop=True),
        "silver_quarantine": quarantine.reset_index(drop=True),
    }
    return silver, dq


def reconcile(typed: pd.DataFrame, billing: pd.DataFrame, quarantine: pd.DataFrame,
              duplicate_cost: pd.Series, base: str, duplicates: int) -> dict:  # fmt: skip
    """Rows: bronze = silver + quarantine + duplicates. Cost (per currency, parseable rows):
    bronze = silver + quarantine + removed duplicates."""
    rows_ok = len(typed) == len(billing) + len(quarantine) + duplicates
    bronze_cost = typed.groupby(typed["currency"].fillna("<invalid>"))["billed_cost"].sum()
    accounted = (
        billing.groupby("currency")["billed_cost"].sum()
        .add(quarantine.groupby(quarantine["currency"].fillna("<invalid>"))["billed_cost"].sum(), fill_value=0.0)
        .add(duplicate_cost, fill_value=0.0)
    )  # fmt: skip
    diff = bronze_cost.sub(accounted, fill_value=0.0)
    return {
        "rows_balanced": bool(rows_ok),
        "cost_balanced": bool((diff.abs() < 0.01).all()),
        "bronze_cost_by_currency": {k: round(float(v), 4) for k, v in bronze_cost.items()},
        "silver_cost": round(float(billing["billed_cost"].sum()), 4),
        "silver_currency": base,
        "quarantined_cost_by_currency": {
            k: round(float(v), 4)
            for k, v in quarantine.groupby(quarantine["currency"].fillna("<invalid>"))[
                "billed_cost"
            ]
            .sum()
            .items()
        },
        "duplicate_cost_removed_by_currency": {
            k: round(float(v), 4) for k, v in duplicate_cost.items() if abs(v) > 1e-6
        },
    }


def _round(s: pd.Series, n: int) -> pd.Series:
    return s.astype(float).round(n)


def build_gold(silver: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    billing, resources, budgets = (
        silver["silver_billing"],
        silver["silver_resources"],
        silver["silver_budgets"],
    )
    enriched = billing.merge(
        resources[["resource_id", "resource_name", "department", "environment"]],
        on="resource_id",
        how="left",
    )
    enriched["department"] = enriched["department"].fillna("Unallocated")
    enriched["environment"] = enriched["environment"].fillna("unknown")

    keys = [
        "charge_date",
        "provider_name",
        "charge_category",
        "service_name",
        "service_category",
        "department",
        "environment",
        "region_id",
    ]
    daily = (
        enriched.groupby(keys, dropna=False)
        .agg(cost=("billed_cost", "sum"), usage_quantity=("consumed_quantity", "sum"),
             _qty_n=("consumed_quantity", "count"), resource_count=("resource_id", "nunique"))
        .reset_index()
    )  # fmt: skip
    # SQL semantics: SUM over only-NULL values is NULL (e.g. credits have no quantity)
    daily["usage_quantity"] = daily["usage_quantity"].where(daily.pop("_qty_n") > 0)
    daily["cost"] = _round(daily["cost"], 4)
    daily["usage_quantity"] = _round(daily["usage_quantity"], 4)

    is_usage = daily["charge_category"] == "Usage"
    total = (
        daily.assign(usage=daily["cost"].where(is_usage, 0.0))
        .groupby("charge_date", as_index=False)
        .agg(cost=("usage", "sum"), net_cost=("cost", "sum"))
    )
    total["cost"] = _round(total["cost"], 4)
    total["net_cost"] = _round(total["net_cost"], 4)

    usage = daily[is_usage].copy()
    usage["month"] = usage["charge_date"].dt.to_period("M").dt.to_timestamp()
    net = daily.assign(month=daily["charge_date"].dt.to_period("M").dt.to_timestamp())
    spend = (
        usage.groupby(["month", "department"], as_index=False)["cost"]
        .sum()
        .rename(columns={"cost": "actual_cost"})
    )
    net_spend = (
        net.groupby(["month", "department"], as_index=False)["cost"]
        .sum()
        .rename(columns={"cost": "net_cost"})
    )
    spend = spend.merge(net_spend, on=["month", "department"], how="outer")
    md = spend.merge(
        budgets[["month", "department", "allocated_budget"]],
        on=["month", "department"],
        how="outer",
    )
    md["variance"] = _round(md["actual_cost"] - md["allocated_budget"], 2)
    md["budget_utilisation_pct"] = _round(
        100.0 * md["actual_cost"] / md["allocated_budget"].replace(0, np.nan), 2
    )
    md["actual_cost"] = _round(md["actual_cost"], 2)
    md["net_cost"] = _round(md["net_cost"], 2)
    md = md[
        [
            "month",
            "department",
            "actual_cost",
            "net_cost",
            "allocated_budget",
            "variance",
            "budget_utilisation_pct",
        ]
    ]

    ms = (
        usage.groupby(["month", "service_name"], as_index=False)["cost"]
        .sum()
        .sort_values(["service_name", "month"])
    )
    prev = ms.groupby("service_name")["cost"].shift(1)
    ms["mom_growth_pct"] = _round(100.0 * (ms["cost"] - prev) / prev.replace(0, np.nan), 2)
    ms["cost"] = _round(ms["cost"], 2)

    eu = enriched[(enriched["charge_category"] == "Usage") & enriched["resource_id"].notna()].copy()
    max_date = billing["charge_date"].max()
    eu["resource_name"] = eu["resource_name"].fillna(eu["resource_id"])
    eu["_last30"] = np.where(
        eu["charge_date"] > max_date - pd.Timedelta(days=30), eu["billed_cost"], 0.0
    )
    rc = (
        eu.groupby(["resource_id", "resource_name", "service_name", "department", "environment"], dropna=False)
        .agg(first_seen=("charge_date", "min"), last_seen=("charge_date", "max"),
             total_cost=("billed_cost", "sum"), last_30d_cost=("_last30", "sum"))
        .reset_index()
    )  # fmt: skip
    rc["total_cost"] = _round(rc["total_cost"], 2)
    rc["last_30d_cost"] = _round(rc["last_30d_cost"], 2)

    return {
        "gold_daily_cost": daily,
        "gold_daily_total": total,
        "gold_monthly_department": md.reset_index(drop=True),
        "gold_monthly_service": ms.reset_index(drop=True),
        "gold_resource_cost": rc,
    }


def run(raw_dir: Path, out_dir: Path) -> dict:
    bronze = build_bronze(raw_dir)
    silver, dq = build_silver(bronze)
    gold = build_gold(silver)
    for name, df in {**silver, **gold}.items():
        write_table(df, name, Path(out_dir))
    return dq

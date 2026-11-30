"""Pandas implementation of the medallion pipeline (local engine).

Mirrors spark_pipeline.py + sql/transformations.sql exactly, so the project can be run
on a laptop without Java/Spark (PySpark on Windows needs extra Hadoop binaries).
tests/test_pipeline_parity.py asserts both engines produce the same Gold tables.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ccip import config
from ccip.io import write_table

SILVER_BILLING_COLUMNS = [
    "charge_date", "billing_month", "sub_account_id", "provider_name", "charge_category",
    "service_category", "service_name", "region_id", "region_name", "resource_id",
    "resource_type", "consumed_quantity", "consumed_unit", "billed_cost", "effective_cost",
    "currency",
]  # fmt: skip


def _clean_str(s: pd.Series) -> pd.Series:
    s = s.astype("string").str.strip()
    return s.mask(s == "")


def _to_date(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce").dt.normalize()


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


def build_silver(
    bronze: dict[str, pd.DataFrame],
) -> tuple[dict[str, pd.DataFrame], dict[str, int | str]]:
    raw = bronze["bronze_billing"]
    dq: dict[str, int | str] = {"bronze_billing_rows": len(raw)}

    r = bronze["bronze_resources"]
    resources = pd.DataFrame(
        {
            "resource_id": _clean_str(r["resource_id"]),
            "resource_name": _clean_str(r["resource_name"]),
            "service_name": _clean_str(r["service_name"]),
            "resource_type": _clean_str(r["resource_type"]),
            "department": _clean_str(r["department"]),
            "environment": _clean_str(r["environment"]).str.lower(),
            "cost_center": _clean_str(r["cost_center"]),
            "region_id": _clean_str(r["region_id"]),
            "created_date": _to_date(r["created_date"]),
            "decommissioned_date": _to_date(r["decommissioned_date"]),
        }
    )
    resources = resources[resources["resource_id"].notna()].drop_duplicates("resource_id")

    b = pd.DataFrame(
        {
            "charge_date": _to_date(raw["ChargePeriodStart"]),
            "billing_month": _to_date(raw["BillingPeriodStart"]),
            "sub_account_id": _clean_str(raw["SubAccountId"]),
            "provider_name": _clean_str(raw["ProviderName"]),
            "charge_category": _clean_str(raw["ChargeCategory"]),
            "service_category": _clean_str(raw["ServiceCategory"]),
            "service_name": _clean_str(raw["ServiceName"]),
            "region_id": _clean_str(raw["RegionId"]),
            "region_name": _clean_str(raw["RegionName"]),
            "resource_id": _clean_str(raw["ResourceId"]),
            "resource_type": _clean_str(raw["ResourceType"]),
            "consumed_quantity": pd.to_numeric(raw["ConsumedQuantity"], errors="coerce"),
            "consumed_unit": _clean_str(raw["ConsumedUnit"]),
            "billed_cost": pd.to_numeric(raw["BilledCost"], errors="coerce"),
            "effective_cost": pd.to_numeric(raw["EffectiveCost"], errors="coerce"),
            "currency": _clean_str(raw["BillingCurrency"]).str.upper(),
        }
    )
    valid = b[
        b["charge_date"].notna()
        & b["resource_id"].notna()
        & b["service_name"].notna()
        & b["billed_cost"].notna()
    ].copy()
    dq["invalid_rows_dropped"] = len(b) - len(valid)
    dq["region_missing_before_imputation"] = int(valid["region_id"].isna().sum())

    res_region = resources.set_index("resource_id")["region_id"]
    valid["region_id"] = valid["region_id"].fillna(valid["resource_id"].map(res_region))
    names = (
        valid.dropna(subset=["region_id", "region_name"])
        .groupby("region_id")["region_name"]
        .first()
    )
    valid["region_name"] = valid["region_name"].fillna(valid["region_id"].map(names))
    dq["region_missing_after_imputation"] = int(valid["region_id"].isna().sum())

    deduped = valid.drop_duplicates()
    dq["duplicate_rows_removed"] = len(valid) - len(deduped)

    counts = deduped["currency"].value_counts()
    base_currency = str(counts.index[0]) if len(counts) else "EUR"
    billing = deduped[deduped["currency"] == base_currency]
    dq["base_currency"] = base_currency
    dq["foreign_currency_rows_dropped"] = int(counts.iloc[1:].sum())
    dq["negative_cost_rows"] = int((billing["billed_cost"] < 0).sum())
    billing = billing[SILVER_BILLING_COLUMNS].reset_index(drop=True)
    dq["silver_billing_rows"] = len(billing)

    bu = bronze["bronze_budgets"]
    budgets = pd.DataFrame(
        {
            "department": _clean_str(bu["department"]),
            "month": _to_date(bu["month"]),
            "allocated_budget": pd.to_numeric(bu["allocated_budget"], errors="coerce"),
            "currency": _clean_str(bu["currency"]).str.upper(),
        }
    )
    budgets = budgets[budgets["department"].notna() & budgets["month"].notna()].drop_duplicates(
        ["department", "month"]
    )
    return {"silver_billing": billing, "silver_resources": resources, "silver_budgets": budgets}, dq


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
        "service_name",
        "service_category",
        "department",
        "environment",
        "region_id",
    ]
    daily = (
        enriched.groupby(keys, dropna=False)
        .agg(cost=("billed_cost", "sum"), usage_quantity=("consumed_quantity", "sum"),
             resource_count=("resource_id", "nunique"))
        .reset_index()
    )  # fmt: skip
    daily["cost"] = _round(daily["cost"], 4)
    daily["usage_quantity"] = _round(daily["usage_quantity"], 4)

    total = daily.groupby("charge_date", as_index=False)["cost"].sum()
    total["cost"] = _round(total["cost"], 4)

    daily["month"] = daily["charge_date"].dt.to_period("M").dt.to_timestamp()
    spend = (
        daily.groupby(["month", "department"], as_index=False)["cost"]
        .sum()
        .rename(columns={"cost": "actual_cost"})
    )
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
    md = md[
        [
            "month",
            "department",
            "actual_cost",
            "allocated_budget",
            "variance",
            "budget_utilisation_pct",
        ]
    ]

    ms = (
        daily.groupby(["month", "service_name"], as_index=False)["cost"]
        .sum()
        .sort_values(["service_name", "month"])
    )
    prev = ms.groupby("service_name")["cost"].shift(1)
    ms["mom_growth_pct"] = _round(100.0 * (ms["cost"] - prev) / prev.replace(0, np.nan), 2)
    ms["cost"] = _round(ms["cost"], 2)
    daily = daily.drop(columns="month")

    max_date = billing["charge_date"].max()
    enriched["resource_name"] = enriched["resource_name"].fillna(enriched["resource_id"])
    enriched["_last30"] = np.where(
        enriched["charge_date"] > max_date - pd.Timedelta(days=30), enriched["billed_cost"], 0.0
    )
    rc = (
        enriched.groupby(["resource_id", "resource_name", "service_name", "department", "environment"], dropna=False)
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


def run(raw_dir: Path, out_dir: Path) -> dict[str, int | str]:
    bronze = build_bronze(raw_dir)
    silver, dq = build_silver(bronze)
    gold = build_gold(silver)
    for name, df in {**silver, **gold}.items():
        write_table(df, name, Path(out_dir))
    return dq

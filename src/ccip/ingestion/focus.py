"""Adapter for real FOCUS exports (e.g. the FinOps Foundation FOCUS-Sample-Data repo).

Maps a FOCUS 1.x CSV to the raw billing layout this project ingests, so the same
pipeline runs on the synthetic data and on real FOCUS data. Column names changed slightly
between FOCUS versions (e.g. ProviderName -> ServiceProviderName), so aliases are handled.

Usage:
    python -m ccip.cli focus --input path/to/focus.csv --out data/raw_focus
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ccip import config

RAW_BILLING_COLUMNS = [
    "BillingAccountId",
    "SubAccountId",
    "ProviderName",
    "BillingPeriodStart",
    "ChargePeriodStart",
    "ChargePeriodEnd",
    "ChargeCategory",
    "ServiceCategory",
    "ServiceName",
    "RegionId",
    "RegionName",
    "ResourceId",
    "ResourceName",
    "ResourceType",
    "ConsumedQuantity",
    "ConsumedUnit",
    "ListUnitPrice",
    "BilledCost",
    "EffectiveCost",
    "BillingCurrency",
]

ALIASES = {
    "ServiceProviderName": "ProviderName",
    "InvoiceIssuerName": "ProviderName",
    "Region": "RegionName",
}


def _department_from_tags(tags: object, keys: tuple[str, ...]) -> str:
    if not isinstance(tags, str) or not tags.strip():
        return "Unallocated"
    try:
        parsed = json.loads(tags)
    except (ValueError, TypeError):
        return "Unallocated"
    if isinstance(parsed, dict):
        lowered = {str(k).lower(): v for k, v in parsed.items()}
        for key in keys:
            if key in lowered and lowered[key]:
                return str(lowered[key])
    return "Unallocated"


def adapt_focus(
    df: pd.DataFrame,
    department_tag_keys: tuple[str, ...] = ("department", "team", "costcenter", "application"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (billing, resources) frames in the project's raw layout.

    * keeps Usage charges with a ResourceId,
    * rolls hourly/sub-daily rows up to one row per resource, service and day,
    * derives a resource metadata table, taking the department from resource Tags when present.
    """
    df = df.rename(
        columns={k: v for k, v in ALIASES.items() if k in df.columns and v not in df.columns}
    )
    missing = {"ChargePeriodStart", "ServiceName", "BilledCost"} - set(df.columns)
    if missing:
        raise ValueError(f"Not a FOCUS export, missing required columns: {sorted(missing)}")

    for col in RAW_BILLING_COLUMNS + ["Tags"]:
        if col not in df.columns:
            df[col] = None
    df = df[df["ChargeCategory"].fillna("Usage").str.lower() == "usage"].copy()
    df = df[df["ResourceId"].notna() & (df["ResourceId"].astype(str).str.len() > 0)]

    charge_day = (
        pd.to_datetime(df["ChargePeriodStart"], utc=True, errors="coerce")
        .dt.tz_localize(None)
        .dt.normalize()
    )
    df["ChargePeriodStart"] = charge_day.dt.strftime("%Y-%m-%d")
    df["ChargePeriodEnd"] = (charge_day + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    df["BillingPeriodStart"] = (
        charge_day.dt.to_period("M").dt.to_timestamp().dt.strftime("%Y-%m-%d")
    )
    for col in ("BilledCost", "EffectiveCost", "ConsumedQuantity", "ListUnitPrice"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["EffectiveCost"] = df["EffectiveCost"].fillna(df["BilledCost"])

    keys = [
        c
        for c in RAW_BILLING_COLUMNS
        if c not in ("ConsumedQuantity", "BilledCost", "EffectiveCost", "ListUnitPrice")
    ]
    billing = (
        df.fillna({c: "" for c in keys})
        .groupby(keys, as_index=False)
        .agg(
            ConsumedQuantity=("ConsumedQuantity", "sum"),
            BilledCost=("BilledCost", "sum"),
            EffectiveCost=("EffectiveCost", "sum"),
            ListUnitPrice=("ListUnitPrice", "mean"),
        )[RAW_BILLING_COLUMNS]
        .replace({"": None})
    )

    first = df.sort_values("ChargePeriodStart").groupby("ResourceId", as_index=False).first()
    resources = pd.DataFrame(
        {
            "resource_id": first["ResourceId"],
            "resource_name": first["ResourceName"].fillna(first["ResourceId"]),
            "service_name": first["ServiceName"],
            "resource_type": first["ResourceType"],
            "department": first["Tags"].map(
                lambda t: _department_from_tags(t, department_tag_keys)
            ),
            "environment": "unknown",
            "cost_center": first["SubAccountId"],
            "region_id": first["RegionId"],
            "created_date": first["ChargePeriodStart"],
            "decommissioned_date": None,
        }
    )
    return billing, resources


def convert_focus_file(input_csv: Path, out_dir: Path) -> dict[str, Path]:
    raw = pd.read_csv(input_csv, low_memory=False)
    billing, resources = adapt_focus(raw)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"billing": out_dir / config.RAW_BILLING, "resources": out_dir / config.RAW_RESOURCES}
    billing.to_csv(paths["billing"], index=False)
    resources.to_csv(paths["resources"], index=False)
    return paths

"""Adapter for real FOCUS exports (e.g. the FinOps Foundation FOCUS-Sample-Data repo).

Maps a FOCUS 1.x CSV to the raw layout this project ingests, so the same pipeline runs on the
synthetic data and on real FOCUS data.

Design (changed in Phase 2 after the audit):
* rows and *all source columns* are passed through 1:1 - no aggregation and no column
  dropping, so Silver can tell genuine duplicates from distinct lines (dropping unmapped
  columns made 18k distinct rows of the Microsoft example look identical);
* all charge categories are kept (Usage, Credit, Tax, Adjustment, Purchase);
* known version aliases are renamed (e.g. ServiceProviderName -> ProviderName);
* a resource metadata table is derived, taking the department from resource Tags when present.

Usage:
    python -m ccip.cli focus --input path/to/focus.csv --out data/raw_focus
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ccip import config

RAW_BILLING_COLUMNS = [
    "Id", "BillingAccountId", "BillingAccountName", "SubAccountId", "ProviderName", "PublisherName",
    "InvoiceIssuerName", "BillingPeriodStart", "BillingPeriodEnd", "ChargePeriodStart", "ChargePeriodEnd",
    "ChargeCategory", "ChargeClass", "ChargeDescription", "ChargeFrequency", "ServiceCategory", "ServiceName",
    "SkuId", "RegionId", "RegionName", "ResourceId", "ResourceName", "ResourceType", "ConsumedQuantity",
    "ConsumedUnit", "PricingQuantity", "PricingUnit", "ListUnitPrice", "ListCost", "ContractedCost",
    "BilledCost", "EffectiveCost", "BillingCurrency", "Tags",
]  # fmt: skip

ALIASES = {"ServiceProviderName": "ProviderName", "Region": "RegionName"}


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
    department_tag_keys: tuple[str, ...] = (
        "department",
        "team",
        "business_unit",
        "costcenter",
        "cost_center",
    ),
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (billing, resources, report) in the project's raw layout."""
    df = df.rename(
        columns={k: v for k, v in ALIASES.items() if k in df.columns and v not in df.columns}
    )
    missing = {"ChargePeriodStart", "ServiceName", "BilledCost"} - set(df.columns)
    if missing:
        raise ValueError(f"Not a FOCUS export, missing required columns: {sorted(missing)}")
    report = {
        "input_rows": len(df),
        "exact_duplicate_rows_in_input": int(df.duplicated().sum()),
        "columns_not_used_by_silver_but_kept": sorted(set(df.columns) - set(RAW_BILLING_COLUMNS)),
        "expected_columns_absent": sorted(set(RAW_BILLING_COLUMNS) - set(df.columns)),
    }
    for col in RAW_BILLING_COLUMNS:
        if col not in df.columns:
            df[col] = None
    billing = df[
        RAW_BILLING_COLUMNS + [c for c in df.columns if c not in RAW_BILLING_COLUMNS]
    ].copy()

    usage = df[df["ResourceId"].notna()]
    first = usage.sort_values("ChargePeriodStart").groupby("ResourceId", as_index=False).first()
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
            "created_date": pd.to_datetime(
                first["ChargePeriodStart"], utc=True, errors="coerce"
            ).dt.strftime("%Y-%m-%d"),
            "decommissioned_date": None,
        }
    )
    report["resources_derived"] = len(resources)
    report["resources_with_department_tag"] = int((resources["department"] != "Unallocated").sum())
    return billing, resources, report


def convert_focus_file(input_csv: Path, out_dir: Path, nrows: int | None = None) -> dict:
    raw = pd.read_csv(input_csv, low_memory=False, nrows=nrows)
    billing, resources, report = adapt_focus(raw)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    billing.to_csv(out_dir / config.RAW_BILLING, index=False)
    resources.to_csv(out_dir / config.RAW_RESOURCES, index=False)
    meta = {
        "source": "external",
        "description": f"External FOCUS export: {Path(input_csv).name}",
        "file": str(input_csv),
    }
    (out_dir / config.RAW_METADATA).write_text(json.dumps(meta, indent=2))
    return {"paths": {"billing": str(out_dir / config.RAW_BILLING), "resources": str(out_dir / config.RAW_RESOURCES)},
            "report": report}  # fmt: skip

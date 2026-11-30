"""Check a billing table against a *subset* of the FOCUS 1.0 rules.

Checked (from the FOCUS 1.0 specification column pages):
* presence of the 21 Mandatory columns,
* non-null values for the Mandatory columns whose spec says "Allows nulls: False",
* ChargeCategory in {Usage, Purchase, Tax, Credit, Adjustment} (case-sensitive),
* ServiceCategory in the FOCUS 1.0 allowed list,
* date/time columns in extended ISO 8601 UTC format 'YYYY-MM-DDTHH:mm:ssZ',
* BillingCurrency is a three-letter upper-case code,
* ChargePeriodStart < ChargePeriodEnd and BillingPeriodStart <= ChargePeriodStart < BillingPeriodEnd.

Not checked (so passing this is NOT full FOCUS compliance): Conditional-column rules, commitment
discount semantics, ListCost/ContractedCost/EffectiveCost relationships, unit-format rules, SKU
rules, tag key-value format, and every other normative statement in the spec.
"""

from __future__ import annotations

import re

import pandas as pd

MANDATORY = {  # column -> allows nulls (FOCUS 1.0)
    "BilledCost": False, "BillingAccountId": False, "BillingAccountName": True, "BillingCurrency": False,
    "BillingPeriodEnd": False, "BillingPeriodStart": False, "ChargeCategory": False, "ChargeClass": True,
    "ChargeDescription": True, "ChargePeriodEnd": False, "ChargePeriodStart": False, "ContractedCost": False,
    "EffectiveCost": False, "InvoiceIssuerName": False, "ListCost": False, "PricingQuantity": True,
    "PricingUnit": True, "ProviderName": False, "PublisherName": False, "ServiceCategory": False,
    "ServiceName": False,
}  # fmt: skip
CHARGE_CATEGORIES = {"Usage", "Purchase", "Tax", "Credit", "Adjustment"}
SERVICE_CATEGORIES = {
    "AI and Machine Learning", "Analytics", "Business Applications", "Compute", "Databases", "Developer Tools",
    "Multicloud", "Identity", "Integration", "Internet of Things", "Management and Governance", "Media",
    "Migration", "Mobile", "Networking", "Security", "Storage", "Web", "Other",
}  # fmt: skip
DATETIME_COLUMNS = [
    "BillingPeriodStart",
    "BillingPeriodEnd",
    "ChargePeriodStart",
    "ChargePeriodEnd",
]
ISO_UTC = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


def validate(df: pd.DataFrame) -> dict:
    n = len(df)
    issues: dict[str, int | list] = {}
    missing = [c for c in MANDATORY if c not in df.columns]
    issues["missing_mandatory_columns"] = missing
    present = [c for c in MANDATORY if c in df.columns]
    for c in present:
        if not MANDATORY[c]:
            nulls = int(df[c].isna().sum() + (df[c].astype(str).str.strip() == "").sum())
            if nulls:
                issues[f"nulls_in_{c}"] = nulls
    if "ChargeCategory" in df:
        issues["invalid_ChargeCategory_values"] = sorted(
            set(df["ChargeCategory"].dropna().astype(str)) - CHARGE_CATEGORIES
        )
    if "ServiceCategory" in df:
        issues["invalid_ServiceCategory_values"] = sorted(
            set(df["ServiceCategory"].dropna().astype(str)) - SERVICE_CATEGORIES
        )
    for c in DATETIME_COLUMNS:
        if c in df:
            bad = int((~df[c].dropna().astype(str).str.match(ISO_UTC)).sum())
            if bad:
                issues[f"non_iso_utc_{c}"] = bad
    if "BillingCurrency" in df:
        bad = int((~df["BillingCurrency"].dropna().astype(str).str.fullmatch(r"[A-Z]{3}")).sum())
        if bad:
            issues["invalid_BillingCurrency_format"] = bad
    if set(DATETIME_COLUMNS) <= set(df.columns):
        t = {c: pd.to_datetime(df[c], utc=True, errors="coerce") for c in DATETIME_COLUMNS}
        issues["charge_period_not_increasing"] = int(
            (t["ChargePeriodStart"] >= t["ChargePeriodEnd"]).sum()
        )
        outside = (t["ChargePeriodStart"] < t["BillingPeriodStart"]) | (
            t["ChargePeriodStart"] >= t["BillingPeriodEnd"]
        )
        issues["charge_outside_billing_period"] = int(outside.sum())
    failed = {k: v for k, v in issues.items() if v not in (0, [], None)}
    return {
        "rows": n,
        "mandatory_columns_present": len(present),
        "mandatory_columns_total": len(MANDATORY),
        "checks_failed": failed,
        "passes_checked_subset": not failed,
        "note": "Subset of FOCUS 1.0 rules only - passing is not full compliance (see module docstring).",
    }

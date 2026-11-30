"""Edge-case probes run against the ORIGINAL pipeline during the audit (evidence for docs/initial_audit.md).

Usage: python experiments/audit_probes.py   (output saved in results/logs/audit_probes_original.log)
"""

import tempfile
from pathlib import Path

import pandas as pd

from ccip.ingestion.focus import adapt_focus
from ccip.pipeline import pandas_pipeline as pp

COLS = ["BillingAccountId", "SubAccountId", "ProviderName", "BillingPeriodStart", "ChargePeriodStart",
        "ChargePeriodEnd", "ChargeCategory", "ServiceCategory", "ServiceName", "RegionId", "RegionName",
        "ResourceId", "ResourceName", "ResourceType", "ConsumedQuantity", "ConsumedUnit", "ListUnitPrice",
        "BilledCost", "EffectiveCost", "BillingCurrency"]  # fmt: skip
RES = ["resource_id", "resource_name", "service_name", "resource_type", "department", "environment",
       "cost_center", "region_id", "created_date", "decommissioned_date"]  # fmt: skip


def run(rows):
    d = Path(tempfile.mkdtemp())
    pd.DataFrame(rows, columns=COLS).to_csv(d / "billing.csv", index=False)
    pd.DataFrame([], columns=RES).to_csv(d / "resources.csv", index=False)
    silver, dq = pp.build_silver(pp.build_bronze(d))
    return silver, pp.build_gold(silver), dq


r = ["1", "A", "AWS", "2025-01-01", "2025-01-01", "2025-01-02", "Usage", "Compute", "EC2", "eu", "EU",
     "i-1", "n", "vm", "1", "h", "1", "10.0", "10.0", "EUR"]  # fmt: skip
s, g, dq = run([r, r])
print(
    "1) two identical rows -> silver rows",
    len(s["silver_billing"]),
    "| removed as duplicate:",
    dq["duplicate_rows_removed"],
)
r2 = r.copy()
r2[-1], r2[-3], r2[11] = "USD", "99", "i-2"
s, g, dq = run([r, r2])
print(
    "2) 1 EUR + 1 USD row -> base currency",
    dq["base_currency"],
    "| USD rows dropped:",
    dq["foreign_currency_rows_dropped"],
    "| no quarantine table",
)
r3 = r.copy()
r3[6], r3[-3], r3[-2] = "Credit", "-5", "-5"
s, g, dq = run([r, r3])
print(
    "3) usage 10 + credit -5 -> gold_daily_total (forecast target):",
    g["gold_daily_total"]["cost"].tolist(),
)
s, g, dq = run([])
print("4) empty billing file -> silver rows", dq["silver_billing_rows"])
raw = pd.DataFrame({"ChargePeriodStart": ["2024-09-01T00:00:00Z"] * 2, "ChargeCategory": ["Usage"] * 2,
                    "ServiceName": ["S"] * 2, "ResourceId": ["r"] * 2, "BilledCost": [1.0, 1.0], "BillingCurrency": ["USD"] * 2})  # fmt: skip
b, _ = adapt_focus(raw)
print(
    "5) FOCUS adapter, same raw row ingested twice -> BilledCost",
    b["BilledCost"].tolist(),
    "(summed, not deduplicated)",
)
raw.loc[1, ["ChargeCategory", "BilledCost"]] = ["Credit", -0.5]
b, _ = adapt_focus(raw)
print(
    "6) FOCUS adapter with a credit row -> rows kept",
    len(b),
    "| total",
    b["BilledCost"].sum(),
    "(credit silently dropped)",
)

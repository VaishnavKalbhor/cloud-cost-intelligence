"""Small hand-built billing fixture with independently calculated expected results.

Day 2025-01-01 (EUR unless noted):
  r1 EC2  Usage  10.00  (Engineering/prod)
  r1 EC2  Usage  10.00  exact re-ingestion of the row above      -> duplicate, removed
  r1 EC2  Usage  10.00  same resource, different SkuId           -> legitimate, kept
  r2 S3   Usage   4.00  RegionId missing -> imputed 'eu-central-1' from metadata
  --  EC2 Credit -3.00  no ResourceId (credits often have none)
  r3 RDS  Usage   7.00  currency 'eur' (lower case)              -> normalised to EUR
  r4 RDS  Usage  99.00  USD                                       -> quarantined (non-base)
  r5 EC2  Usage  'abc'  unparseable cost                          -> quarantined (invalid)
Day 2025-01-02:
  r1 EC2  usage  12.00  ChargeCategory lower case                -> 'Usage'
  r2 S3   Usage   4.00

Expected (hand-calculated):
  rows:  bronze 10 = silver 7 + quarantined 2 (USD row, 'abc' cost) + duplicates 1
  EUR cost: bronze 10+10+10+4-3+7+12+4 = 54 = silver 44 + removed duplicate 10 ; USD 99 quarantined
  usage 2025-01-01 = 10 + 10 + 4 + 7 = 31.00 ; net = 31 - 3 = 28.00 ; usage 2025-01-02 = 12 + 4 = 16.00
  January usage: Engineering 10+10+12 = 32 (budget 40 -> variance -8, 80%)
                 Data Science 4+7+4 = 15 (budget 10 -> variance +5, 150%)
                 Unallocated: no usage, net -3 (the credit)
"""

from pathlib import Path

import pandas as pd

ROWS = [
    # resource, service, category, cost, currency, region, sku, day
    ("r1", "Amazon EC2", "Usage", "10.00", "EUR", "eu-central-1", "sku-a", "2025-01-01"),
    ("r1", "Amazon EC2", "Usage", "10.00", "EUR", "eu-central-1", "sku-a", "2025-01-01"),
    ("r1", "Amazon EC2", "Usage", "10.00", "EUR", "eu-central-1", "sku-b", "2025-01-01"),
    ("r2", "Amazon S3", "Usage", "4.00", "EUR", "", "sku-s", "2025-01-01"),
    ("", "Amazon EC2", "Credit", "-3.00", "EUR", "", "", "2025-01-01"),
    ("r3", "Amazon RDS", "Usage", "7.00", "eur", "eu-west-1", "sku-d", "2025-01-01"),
    ("r4", "Amazon RDS", "Usage", "99.00", "USD", "us-east-1", "sku-d", "2025-01-01"),
    ("r5", "Amazon EC2", "Usage", "abc", "EUR", "eu-central-1", "sku-a", "2025-01-01"),
    ("r1", "Amazon EC2", "usage", "12.00", "EUR", "eu-central-1", "sku-a", "2025-01-02"),
    ("r2", "Amazon S3", "Usage", "4.00", "EUR", "eu-central-1", "sku-s", "2025-01-02"),
]
RESOURCES = [
    (
        "r1",
        "web-1",
        "Amazon EC2",
        "VM",
        "Engineering",
        "prod",
        "CC-0100",
        "eu-central-1",
        "2024-01-01",
        "",
    ),
    (
        "r2",
        "bucket",
        "Amazon S3",
        "Bucket",
        "Data Science",
        "prod",
        "CC-0200",
        "eu-central-1",
        "2024-01-01",
        "",
    ),
    (
        "r3",
        "db-1",
        "Amazon RDS",
        "DB",
        "Data Science",
        "dev",
        "CC-0200",
        "eu-west-1",
        "2024-01-01",
        "",
    ),
]
BUDGETS = [("Engineering", "2025-01-01", "40", "EUR"), ("Data Science", "2025-01-01", "10", "EUR")]


def write(d: Path) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "ResourceId": r,
                "ServiceName": s,
                "ServiceCategory": "Compute",
                "ChargeCategory": c,
                "BilledCost": cost,
                "EffectiveCost": cost,
                "BillingCurrency": ccy,
                "RegionId": reg,
                "RegionName": "",
                "SkuId": sku,
                "ChargePeriodStart": f"{day}T00:00:00Z",
                "BillingPeriodStart": "2025-01-01T00:00:00Z",
                "ProviderName": "AWS",
                "ConsumedQuantity": "1",
            }
            for r, s, c, cost, ccy, reg, sku, day in ROWS
        ]  # fmt: skip
    ).to_csv(d / "billing.csv", index=False)
    pd.DataFrame(RESOURCES, columns=["resource_id", "resource_name", "service_name", "resource_type", "department",
                                     "environment", "cost_center", "region_id", "created_date", "decommissioned_date"]).to_csv(d / "resources.csv", index=False)  # fmt: skip
    pd.DataFrame(BUDGETS, columns=["department", "month", "allocated_budget", "currency"]).to_csv(
        d / "budgets.csv", index=False
    )
    return d

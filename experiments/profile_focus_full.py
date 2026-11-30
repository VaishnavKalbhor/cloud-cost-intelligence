"""Stream the full FOCUS 1.0 sample (~4 GB CSV) and build a small daily aggregate + profile.

The full file is too large to load into memory, so it is read in chunks with only the columns
needed for profiling and daily aggregation. Output:
  data/external/focus_full_daily.parquet   daily cost per provider/service/charge category/currency
  results/external/focus_full_profile.json row counts, nulls, date ranges, duplicate Ids

Usage: python experiments/profile_focus_full.py data/external/focus_data_table.csv.gz
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
COLS = ["Id", "ChargePeriodStart", "ProviderName", "ServiceName", "ServiceCategory", "ChargeCategory",
        "BillingCurrency", "BilledCost", "EffectiveCost", "SubAccountId", "ResourceId"]  # fmt: skip
KEYS = [
    "day",
    "ProviderName",
    "ServiceCategory",
    "ServiceName",
    "ChargeCategory",
    "BillingCurrency",
]


def main(path: str) -> None:
    t0 = time.time()
    parts, n_rows, nulls, ids_seen, dup_ids = [], 0, None, set(), 0
    rows_per_provider: dict[str, int] = {}
    for chunk in pd.read_csv(path, usecols=COLS, chunksize=500_000, low_memory=False, dtype=str):
        n_rows += len(chunk)
        nulls = chunk.isna().sum() if nulls is None else nulls + chunk.isna().sum()
        ids = chunk["Id"].dropna()
        dup_ids += int(ids.isin(ids_seen).sum() + ids.duplicated().sum())
        ids_seen.update(ids.tolist())
        for k, v in chunk["ProviderName"].value_counts(dropna=False).items():
            rows_per_provider[str(k)] = rows_per_provider.get(str(k), 0) + int(v)
        chunk["day"] = pd.to_datetime(
            chunk["ChargePeriodStart"], utc=True, errors="coerce"
        ).dt.strftime("%Y-%m-%d")
        for c in ("BilledCost", "EffectiveCost"):
            chunk[c] = pd.to_numeric(chunk[c], errors="coerce")
        agg = chunk.fillna({k: "<null>" for k in KEYS}).groupby(KEYS, as_index=False).agg(
            BilledCost=("BilledCost", "sum"), EffectiveCost=("EffectiveCost", "sum"), rows=("Id", "size"),
            resources=("ResourceId", "nunique"),
        )  # fmt: skip
        parts.append(agg)
        print(f"{n_rows:,} rows processed ({time.time() - t0:.0f}s)", flush=True)
    daily = (
        pd.concat(parts)
        .groupby(KEYS, as_index=False)[["BilledCost", "EffectiveCost", "rows"]]
        .sum()
    )
    out = REPO / "data" / "external"
    out.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(out / "focus_full_daily.parquet", index=False)

    prov = (
        daily[daily["day"] != "<null>"]
        .groupby("ProviderName")["day"]
        .agg(["min", "max", "nunique"])
    )
    profile = {
        "file": str(path),
        "rows": n_rows,
        "rows_per_provider": rows_per_provider,
        "null_counts": {k: int(v) for k, v in nulls.items()},
        "duplicate_Id_values": dup_ids,
        "date_range_per_provider": prov.reset_index().to_dict(orient="records"),
        "currencies": daily.groupby("BillingCurrency")["BilledCost"].sum().round(2).to_dict(),
        "charge_categories": daily.groupby("ChargeCategory")["rows"].sum().to_dict(),
        "billed_cost_total": round(float(daily["BilledCost"].sum()), 2),
        "effective_cost_total": round(float(daily["EffectiveCost"].sum()), 2),
        "runtime_seconds": round(time.time() - t0, 1),
    }
    res = REPO / "results" / "external"
    res.mkdir(parents=True, exist_ok=True)
    (res / "focus_full_profile.json").write_text(json.dumps(profile, indent=2, default=str))
    print(json.dumps(profile, indent=2, default=str))


if __name__ == "__main__":
    main(sys.argv[1])

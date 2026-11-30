"""External-data validation: FOCUS rule checks + running real exports through the pipeline.

Steps
1. FOCUS 1.0 subset validator on synthetic data and on the external exports.
2. External exports -> adapter -> Bronze/Silver/Gold with the pandas engine (and Spark for the
   FOCUS 100k sample, to check engine parity on real data).
3. Reconciliation and data-quality reports; Gold written to data/processed_external/<name>/ so
   the dashboard can show it (labelled as external data).

Usage: python experiments/external_validation.py [--no-spark]
Needs: python scripts/download_external.py
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from ccip.data.synthetic import generate
from ccip.ingestion.focus import convert_focus_file
from ccip.ingestion.focus_validate import validate
from ccip.io import normalise_dates
from ccip.pipeline import pandas_pipeline

REPO = Path(__file__).resolve().parents[1]
EXT = REPO / "data" / "external"
OUT = REPO / "results" / "external"
EXTERNAL = {
    "focus_sample_100k": EXT / "focus_sample_100000.csv.gz",
    "microsoft_ea_focus_example": EXT / "ms_EA-Cost-FOCUS_1.0.csv",
}


def gold_summary(gold: dict[str, pd.DataFrame]) -> dict:
    d = gold["gold_daily_cost"]
    by_provider = d.groupby(["provider_name", "charge_category"])["cost"].sum().round(2)
    days = d.groupby("provider_name")["charge_date"].agg(["min", "max", "nunique"])
    return {
        "cost_by_provider_and_category": {
            f"{p} | {c}": float(v) for (p, c), v in by_provider.items()
        },
        "days_per_provider": {
            p: {
                "first": str(r["min"].date()),
                "last": str(r["max"].date()),
                "unique_days": int(r["nunique"]),
            }
            for p, r in days.iterrows()
        },  # fmt: skip
        "unallocated_usage_share": round(
            float(
                d.loc[
                    (d["charge_category"] == "Usage") & (d["department"] == "Unallocated"), "cost"
                ].sum()
                / max(d.loc[d["charge_category"] == "Usage", "cost"].sum(), 1e-9)
            ),
            4,
        ),  # fmt: skip
    }


def spark_parity(raw_dir: Path, pandas_dq: dict, pandas_gold: dict) -> dict:
    from ccip.pipeline import spark_pipeline as sp

    spark = sp.get_spark()
    t0 = time.time()
    silver, dq = sp.build_silver(sp.build_bronze(spark, raw_dir))
    gold = {k: normalise_dates(v.toPandas()) for k, v in sp.build_gold(spark, silver).items()}
    out = {"spark_seconds": round(time.time() - t0, 1), "dq_equal": dq == pandas_dq, "tables": {}}
    keys = {"gold_daily_total": ["charge_date"], "gold_monthly_service": ["month", "service_name"]}
    for t, k in keys.items():
        a = normalise_dates(pandas_gold[t].copy()).sort_values(k).reset_index(drop=True)
        b = gold[t].sort_values(k).reset_index(drop=True)[a.columns]
        num = a.select_dtypes("number").columns
        out["tables"][t] = {"rows_pandas": len(a), "rows_spark": len(b),
                            "max_abs_diff": float((a[num] - b[num]).abs().max().max()) if len(a) == len(b) else None}  # fmt: skip
    d1 = pandas_gold["gold_daily_cost"]["cost"].sum()
    d2 = gold["gold_daily_cost"]["cost"].sum()
    out["gold_daily_cost_total_diff"] = float(abs(d1 - d2))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-spark", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    report: dict = {"focus_rule_checks": {}, "pipeline": {}}

    for name, ds in {
        "synthetic_reference_seed42": generate(),
        "synthetic_D_seed1000": generate(seed=1000, scenario="D_anomalies"),
    }.items():
        report["focus_rule_checks"][name] = validate(ds.billing)
    for name, path in EXTERNAL.items():
        df = pd.read_csv(path, low_memory=False, dtype=str)
        report["focus_rule_checks"][name] = validate(df)
        print(name, "validated", flush=True)

        raw_dir = REPO / "data" / "raw_external" / name
        t0 = time.time()
        conv = convert_focus_file(path, raw_dir)
        bronze = pandas_pipeline.build_bronze(raw_dir)
        silver, dq = pandas_pipeline.build_silver(bronze)
        gold = pandas_pipeline.build_gold(silver)
        elapsed = time.time() - t0
        processed = REPO / "data" / "processed_external" / name
        from ccip.io import write_table

        for t, frame in {**silver, **gold}.items():
            write_table(frame, t, processed)
        source = json.loads((raw_dir / "metadata.json").read_text())
        (processed / "run_metadata.json").write_text(
            json.dumps({**source, "engine": "pandas", "data_quality": dq}, indent=2, default=str)
        )
        entry = {"adapter_report": conv["report"], "pandas_seconds": round(elapsed, 1), "data_quality": dq,
                 "gold_summary": gold_summary(gold)}  # fmt: skip
        if name == "focus_sample_100k" and not args.no_spark:
            entry["spark_parity"] = spark_parity(raw_dir, dq, gold)
        report["pipeline"][name] = entry
        print(name, "pipeline done", flush=True)

    (OUT / "external_validation.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps({k: {kk: vv.get("checks_failed") for kk, vv in v.items()} if k == "focus_rule_checks" else
                      {kk: vv["data_quality"]["reconciliation"] for kk, vv in v.items()} for k, v in report.items()}, indent=1, default=str))  # fmt: skip


if __name__ == "__main__":
    main()

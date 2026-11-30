"""Spark engine (PySpark + sql/transformations.sql) vs pandas engine on generated data.
Agreement alone does not prove correctness - test_pipeline.py checks both engines against
hand-calculated values. Tolerance: 0.011 on columns rounded to 2 decimals (sums of the same
values in a different order can land on the other side of a rounding boundary)."""

import shutil

import pandas as pd
import pytest

pyspark = pytest.importorskip("pyspark")
if shutil.which("java") is None:
    pytest.skip("Java not available for local Spark", allow_module_level=True)

KEYS = {
    "gold_daily_cost": [
        "charge_date",
        "provider_name",
        "charge_category",
        "service_name",
        "department",
        "environment",
        "region_id",
    ],
    "gold_daily_total": ["charge_date"],
    "gold_monthly_department": ["month", "department"],
    "gold_monthly_service": ["month", "service_name"],
    "gold_resource_cost": ["resource_id"],
}


@pytest.fixture(scope="module")
def spark_outputs(raw_dir):
    from ccip.pipeline import spark_pipeline

    spark = spark_pipeline.get_spark("ccip-tests")
    silver, dq = spark_pipeline.build_silver(spark_pipeline.build_bronze(spark, raw_dir))
    gold = spark_pipeline.build_gold(spark, silver)
    return {k: v.toPandas() for k, v in gold.items()}, dq


def test_data_quality_reports_match(spark_outputs, pandas_outputs):
    assert spark_outputs[1] == pandas_outputs[3]


@pytest.mark.parametrize("table", list(KEYS))
def test_gold_tables_match(table, spark_outputs, pandas_outputs):
    from ccip.io import normalise_dates

    keys = KEYS[table]
    p = normalise_dates(pandas_outputs[2][table].copy()).sort_values(keys).reset_index(drop=True)
    s = (
        normalise_dates(spark_outputs[0][table].copy())
        .sort_values(keys)
        .reset_index(drop=True)[p.columns]
    )
    for df in (p, s):
        for c in df.select_dtypes(include=["string", "object"]).columns:
            df[c] = df[c].astype(object).where(df[c].notna(), None)
    pd.testing.assert_frame_equal(p, s, check_dtype=False, atol=0.011, rtol=0, check_exact=False)

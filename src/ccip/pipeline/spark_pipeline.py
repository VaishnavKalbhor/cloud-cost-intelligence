"""PySpark implementation of the Bronze -> Silver -> Gold medallion pipeline.

* Bronze: raw CSVs ingested as-is (all strings) plus ingestion metadata.
* Silver: typed, cleaned, region-imputed, de-duplicated data (PySpark DataFrame API).
* Gold:   business aggregates produced by sql/transformations.sql (Spark SQL).

On Databricks the notebooks persist each layer as Delta tables in Unity Catalog;
locally `run()` writes Parquet so the pipeline also works without Delta.
Only the DataFrame API is used (no RDDs, no caching) so it runs on serverless compute.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

from ccip import config
from ccip.pipeline import sql as sqlutil
from ccip.pipeline.pandas_pipeline import SILVER_BILLING_COLUMNS, base_currency_from, record_columns

BUDGET_SCHEMA = T.StructType(
    [
        T.StructField("department", T.StringType()),
        T.StructField("month", T.StringType()),
        T.StructField("allocated_budget", T.StringType()),
        T.StructField("currency", T.StringType()),
    ]
)


def get_spark(app_name: str = "ccip") -> SparkSession:
    """Return the active session (Databricks) or create a small local one."""
    active = SparkSession.getActiveSession()
    if active is not None:
        return active
    return (
        SparkSession.builder.master("local[2]")
        .appName(app_name)
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )


# --------------------------------------------------------------------------- Bronze
def _read_csv(spark: SparkSession, path: str) -> DataFrame:
    return (
        spark.read.option("header", True)
        .option("inferSchema", False)  # bronze keeps raw strings; typing happens in silver
        .option("escape", '"')  # RFC 4180 quoting (e.g. JSON in the FOCUS Tags column)
        .option("multiLine", True)
        .csv(path)
        .withColumn("_source_file", F.col("_metadata.file_path"))
        .withColumn("_ingested_at", F.current_timestamp())
    )


def build_bronze(spark: SparkSession, raw_dir: str | Path) -> dict[str, DataFrame]:
    raw_dir = str(raw_dir).rstrip("/")
    budgets_path = f"{raw_dir}/{config.RAW_BUDGETS}"
    try:
        budgets = _read_csv(spark, budgets_path)
    except Exception:  # noqa: BLE001 - budgets are optional (e.g. real FOCUS data)
        budgets = spark.createDataFrame([], BUDGET_SCHEMA)
    return {
        "bronze_billing": _read_csv(spark, f"{raw_dir}/{config.RAW_BILLING}"),
        "bronze_resources": _read_csv(spark, f"{raw_dir}/{config.RAW_RESOURCES}"),
        "bronze_budgets": budgets,
    }


# --------------------------------------------------------------------------- Silver
def _clean_str(col: str | F.Column) -> F.Column:
    c = F.trim(F.col(col) if isinstance(col, str) else col)
    return F.when(c == "", None).otherwise(c)


def _raw(df: DataFrame, name: str, kind: str = "string") -> F.Column:
    """Typed raw column; malformed values become NULL (and are then quarantined) instead of
    failing the job under ANSI mode. Absent optional columns are NULL."""
    if name not in df.columns:
        return F.lit(None).cast(
            "timestamp" if kind == "ts" else "double" if kind == "num" else "string"
        )
    if kind == "ts":  # ISO 8601 incl. trailing 'Z'; session time zone is UTC
        return F.expr(f"try_to_timestamp(nullif(trim(`{name}`), ''))")
    if kind == "num":
        return F.expr(f"try_cast(nullif(trim(`{name}`), '') AS DOUBLE)")
    return _clean_str(name)


def build_silver(bronze: dict[str, DataFrame]) -> tuple[dict[str, DataFrame], dict]:
    """Clean and conform bronze data (same rules as pandas_pipeline - see its docstring)."""
    raw = bronze["bronze_billing"]
    n_bronze = raw.count()

    resources = (
        bronze["bronze_resources"]
        .select(
            _clean_str("resource_id").alias("resource_id"),
            _clean_str("resource_name").alias("resource_name"),
            _clean_str("service_name").alias("service_name"),
            _clean_str("resource_type").alias("resource_type"),
            _clean_str("department").alias("department"),
            F.lower(_clean_str("environment")).alias("environment"),
            _clean_str("cost_center").alias("cost_center"),
            _clean_str("region_id").alias("region_id"),
            F.to_date(_raw(bronze["bronze_resources"], "created_date", "ts")).alias("created_date"),
            F.to_date(_raw(bronze["bronze_resources"], "decommissioned_date", "ts")).alias(
                "decommissioned_date"
            ),
        )
        .where(F.col("resource_id").isNotNull())
        .dropDuplicates(["resource_id"])
    )

    cps = _raw(raw, "ChargePeriodStart", "ts")

    def _norm(c: str) -> F.Column:
        v = _clean_str(c)
        v = F.upper(v) if c == "BillingCurrency" else F.initcap(v) if c == "ChargeCategory" else v
        return F.coalesce(v, F.lit("\u0000"))  # distinguish NULL from empty

    record_key = F.sha2(
        F.concat_ws("\u0001", *[_norm(c) for c in record_columns(raw.columns)]), 256
    )
    typed = raw.select(
        cps.alias("charge_period_start"),
        F.to_date(cps).alias("charge_date"),
        F.to_date(_raw(raw, "BillingPeriodStart", "ts")).alias("billing_month"),
        F.to_date(_raw(raw, "x_IngestionDate", "ts")).alias("ingestion_date"),
        _raw(raw, "Id").alias("row_id"),
        _raw(raw, "SubAccountId").alias("sub_account_id"),
        _raw(raw, "ProviderName").alias("provider_name"),
        F.initcap(_raw(raw, "ChargeCategory")).alias("charge_category"),
        _raw(raw, "ChargeDescription").alias("charge_description"),
        _raw(raw, "ServiceCategory").alias("service_category"),
        _raw(raw, "ServiceName").alias("service_name"),
        _raw(raw, "SkuId").alias("sku_id"),
        _raw(raw, "RegionId").alias("region_id"),
        _raw(raw, "RegionName").alias("region_name"),
        _raw(raw, "ResourceId").alias("resource_id"),
        _raw(raw, "ResourceType").alias("resource_type"),
        _raw(raw, "ConsumedQuantity", "num").alias("consumed_quantity"),
        _raw(raw, "ConsumedUnit").alias("consumed_unit"),
        _raw(raw, "BilledCost", "num").alias("billed_cost"),
        _raw(raw, "EffectiveCost", "num").alias("effective_cost"),
        F.upper(_raw(raw, "BillingCurrency")).alias("currency"),
        record_key.alias("_record_key"),
    )
    reason = (
        F.when(F.col("charge_date").isNull(), "invalid_charge_period")
        .when(F.col("service_name").isNull(), "missing_service_name")
        .when(F.col("billed_cost").isNull(), "invalid_billed_cost")
        .when(~F.coalesce(F.col("currency").rlike("^[A-Z]{3}$"), F.lit(False)), "invalid_currency")
    )
    typed = typed.withColumn("quarantine_reason", reason)
    invalid = typed.where(F.col("quarantine_reason").isNotNull())
    valid = typed.where(F.col("quarantine_reason").isNull()).drop("quarantine_reason")
    region_missing_before = valid.where(F.col("region_id").isNull()).count()

    region_names = (
        valid.where(F.col("region_id").isNotNull() & F.col("region_name").isNotNull())
        .groupBy("region_id")
        .agg(F.min("region_name").alias("_region_name"))
    )
    imputed = (
        valid.join(
            resources.select("resource_id", F.col("region_id").alias("_res_region")),
            "resource_id",
            "left",
        )
        .withColumn("region_id", F.coalesce("region_id", "_res_region"))
        .drop("_res_region")
        .join(region_names, "region_id", "left")
        .withColumn("region_name", F.coalesce("region_name", "_region_name"))
        .drop("_region_name")
    )
    n_before = imputed.count()
    cost_before = {
        r["currency"]: r["c"]
        for r in imputed.groupBy("currency").agg(F.sum("billed_cost").alias("c")).collect()
    }
    # duplicate = identical normalised raw record; keep the earliest ingestion date
    keep = [c for c in SILVER_BILLING_COLUMNS if c != "ingestion_date"]
    deduped = imputed.groupBy("_record_key", *keep).agg(
        F.min("ingestion_date").alias("ingestion_date")
    )
    n_after = deduped.count()
    cost_after = {
        r["currency"]: r["c"]
        for r in deduped.groupBy("currency").agg(F.sum("billed_cost").alias("c")).collect()
    }

    counts = pd.Series(
        {r["currency"]: r["count"] for r in deduped.groupBy("currency").count().collect()},
        dtype="int64",
    )
    base = base_currency_from(counts)
    billing = deduped.where(F.col("currency") == base).select(*SILVER_BILLING_COLUMNS)
    foreign = deduped.where(F.col("currency") != base).withColumn(
        "quarantine_reason", F.lit("non_base_currency")
    )
    quarantine = invalid.select(*SILVER_BILLING_COLUMNS, "quarantine_reason").unionByName(
        foreign.select(*SILVER_BILLING_COLUMNS, "quarantine_reason")
    )

    # data-quality report + reconciliation (collected to the driver: small aggregates only)
    q_pdf = (
        quarantine.groupBy("quarantine_reason", "currency")
        .agg(F.count("*").alias("n"), F.sum("billed_cost").alias("c"))
        .toPandas()
    )
    bronze_cost = typed.groupBy("currency").agg(F.sum("billed_cost").alias("c")).toPandas()
    n_silver = billing.count()
    n_quarantine = int(q_pdf["n"].sum()) if len(q_pdf) else 0
    silver_cost = billing.agg(F.sum("billed_cost")).first()[0] or 0.0
    dup_cost = {k: (cost_before.get(k) or 0.0) - (cost_after.get(k) or 0.0) for k in cost_before}
    bronze_by = {
        (k if k is not None else "<invalid>"): float(v or 0.0)
        for k, v in zip(bronze_cost["currency"], bronze_cost["c"], strict=True)
    }
    q_by: dict[str, float] = {}
    for r in q_pdf.itertuples():
        key = r.currency if isinstance(r.currency, str) else "<invalid>"
        q_by[key] = q_by.get(key, 0.0) + (0.0 if pd.isna(r.c) else float(r.c))
    accounted = dict(q_by)
    accounted[base] = accounted.get(base, 0.0) + float(silver_cost)
    for k, v in dup_cost.items():
        accounted[k] = accounted.get(k, 0.0) + float(v)
    dq = {
        "bronze_billing_rows": n_bronze,
        "silver_billing_rows": n_silver,
        "quarantined_rows": n_quarantine,
        "quarantine_reasons": {k: int(v) for k, v in q_pdf.groupby("quarantine_reason")["n"].sum().sort_index().items()} if len(q_pdf) else {},
        "duplicate_rows_removed": n_before - n_after,
        "region_missing_before_imputation": region_missing_before,
        "region_missing_after_imputation": billing.where(F.col("region_id").isNull()).count(),
        "base_currency": base,
        "charge_categories": {r["charge_category"]: int(r["count"]) for r in billing.groupBy("charge_category").count().orderBy("charge_category").collect()},
        "negative_cost_rows": billing.where(F.col("billed_cost") < 0).count(),
        "reconciliation": {
            "rows_balanced": n_bronze == n_silver + n_quarantine + (n_before - n_after),
            "cost_balanced": all(abs(bronze_by.get(k, 0.0) - accounted.get(k, 0.0)) < 0.01 for k in set(bronze_by) | set(accounted)),
            "bronze_cost_by_currency": {k: round(v, 4) for k, v in bronze_by.items()},
            "silver_cost": round(float(silver_cost), 4),
            "silver_currency": base,
            "quarantined_cost_by_currency": {k: round(v, 4) for k, v in q_by.items()},
            "duplicate_cost_removed_by_currency": {k: round(float(v), 4) for k, v in dup_cost.items() if abs(v) > 1e-6},
        },
    }  # fmt: skip

    budgets = (
        bronze["bronze_budgets"]
        .select(
            _clean_str("department").alias("department"),
            F.to_date(_raw(bronze["bronze_budgets"], "month", "ts")).alias("month"),
            _raw(bronze["bronze_budgets"], "allocated_budget", "num").alias("allocated_budget"),
            F.upper(_clean_str("currency")).alias("currency"),
        )
        .where(F.col("department").isNotNull() & F.col("month").isNotNull())
        .dropDuplicates(["department", "month"])
    )
    silver = {
        "silver_billing": billing,
        "silver_resources": resources,
        "silver_budgets": budgets,
        "silver_quarantine": quarantine,
    }
    return silver, dq


# --------------------------------------------------------------------------- Gold
def build_gold(spark: SparkSession, silver: dict[str, DataFrame]) -> dict[str, DataFrame]:
    """Register silver as temp views and run sql/transformations.sql."""
    for name in ("silver_billing", "silver_resources", "silver_budgets"):
        silver[name].createOrReplaceTempView(name)
    for stmt in sqlutil.statements(sqlutil.load("transformations.sql")):
        spark.sql(stmt)
    return {name: spark.table(name) for name in config.GOLD_TABLES}


# --------------------------------------------------------------------------- Local runner
def run(raw_dir: Path, out_dir: Path, fmt: str = "parquet") -> dict[str, int | str]:
    spark = get_spark()
    bronze = build_bronze(spark, raw_dir)
    silver, dq = build_silver(bronze)
    gold = build_gold(spark, silver)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in {**silver, **gold}.items():
        df.coalesce(1).write.mode("overwrite").format(fmt).save(str(out_dir / f"{name}.{fmt}"))
    return dq

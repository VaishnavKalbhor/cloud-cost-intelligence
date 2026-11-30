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

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

from ccip import config
from ccip.pipeline import sql as sqlutil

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
def _clean_str(col: str) -> F.Column:
    c = F.trim(F.col(col))
    return F.when(c == "", None).otherwise(c)


def build_silver(bronze: dict[str, DataFrame]) -> tuple[dict[str, DataFrame], dict[str, int | str]]:
    """Clean and conform bronze data. Returns (tables, data-quality report)."""
    raw_billing = bronze["bronze_billing"]
    dq: dict[str, int | str] = {"bronze_billing_rows": raw_billing.count()}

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
            F.to_date("created_date").alias("created_date"),
            F.to_date("decommissioned_date").alias("decommissioned_date"),
        )
        .where(F.col("resource_id").isNotNull())
        .dropDuplicates(["resource_id"])
    )

    typed = raw_billing.select(
        F.to_date("ChargePeriodStart").alias("charge_date"),
        F.to_date("BillingPeriodStart").alias("billing_month"),
        _clean_str("SubAccountId").alias("sub_account_id"),
        _clean_str("ProviderName").alias("provider_name"),
        _clean_str("ChargeCategory").alias("charge_category"),
        _clean_str("ServiceCategory").alias("service_category"),
        _clean_str("ServiceName").alias("service_name"),
        _clean_str("RegionId").alias("region_id"),
        _clean_str("RegionName").alias("region_name"),
        _clean_str("ResourceId").alias("resource_id"),
        _clean_str("ResourceType").alias("resource_type"),
        F.col("ConsumedQuantity").cast("double").alias("consumed_quantity"),
        _clean_str("ConsumedUnit").alias("consumed_unit"),
        F.col("BilledCost").cast("double").alias("billed_cost"),
        F.col("EffectiveCost").cast("double").alias("effective_cost"),
        F.upper(_clean_str("BillingCurrency")).alias("currency"),
    )

    valid = typed.where(
        F.col("charge_date").isNotNull()
        & F.col("resource_id").isNotNull()
        & F.col("service_name").isNotNull()
        & F.col("billed_cost").isNotNull()
    )
    dq["invalid_rows_dropped"] = dq["bronze_billing_rows"] - valid.count()
    dq["region_missing_before_imputation"] = valid.where(F.col("region_id").isNull()).count()

    # Impute missing region from resource metadata, region name from observed id->name pairs
    region_names = (
        valid.where(F.col("region_id").isNotNull() & F.col("region_name").isNotNull())
        .groupBy("region_id")
        .agg(F.first("region_name", ignorenulls=True).alias("_region_name"))
    )
    imputed = (
        valid.alias("b")
        .join(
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
    dq["region_missing_after_imputation"] = imputed.where(F.col("region_id").isNull()).count()

    before_dedup = imputed.count()
    deduped = imputed.dropDuplicates()
    dq["duplicate_rows_removed"] = before_dedup - deduped.count()

    currency_counts = deduped.groupBy("currency").count().orderBy(F.desc("count")).collect()
    base_currency = currency_counts[0]["currency"] if currency_counts else "EUR"
    billing = deduped.where(F.col("currency") == base_currency)
    dq["base_currency"] = base_currency
    dq["foreign_currency_rows_dropped"] = sum(r["count"] for r in currency_counts[1:])
    dq["negative_cost_rows"] = billing.where(F.col("billed_cost") < 0).count()
    columns = [
        "charge_date", "billing_month", "sub_account_id", "provider_name", "charge_category",
        "service_category", "service_name", "region_id", "region_name", "resource_id",
        "resource_type", "consumed_quantity", "consumed_unit", "billed_cost", "effective_cost",
        "currency",
    ]  # fmt: skip
    billing = billing.select(*columns)
    dq["silver_billing_rows"] = billing.count()

    budgets = (
        bronze["bronze_budgets"]
        .select(
            _clean_str("department").alias("department"),
            F.to_date("month").alias("month"),
            F.col("allocated_budget").cast("double").alias("allocated_budget"),
            F.upper(_clean_str("currency")).alias("currency"),
        )
        .where(F.col("department").isNotNull() & F.col("month").isNotNull())
        .dropDuplicates(["department", "month"])
    )
    return {"silver_billing": billing, "silver_resources": resources, "silver_budgets": budgets}, dq


# --------------------------------------------------------------------------- Gold
def build_gold(spark: SparkSession, silver: dict[str, DataFrame]) -> dict[str, DataFrame]:
    """Register silver as temp views and run sql/transformations.sql."""
    for name, df in silver.items():
        df.createOrReplaceTempView(name)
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

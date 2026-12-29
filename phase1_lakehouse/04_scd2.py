import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from delta import configure_spark_with_delta_pip, DeltaTable

ACCOUNT = "gmartcw2ahalya9"
KEY = os.environ["AZURE_STORAGE_KEY"]
SILVER = f"abfss://silver@{ACCOUNT}.dfs.core.windows.net/electronics_sales"
DIM = f"abfss://gold@{ACCOUNT}.dfs.core.windows.net/dim_product_state"

builder = (
    SparkSession.builder.master("local[*]")
    .appName("phase1_scd2")
    .config("spark.ui.showConsoleProgress", "false")
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
    .config("spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog")
    .config(f"spark.hadoop.fs.azure.account.key.{ACCOUNT}.dfs.core.windows.net", KEY)
)
spark = configure_spark_with_delta_pip(
    builder, extra_packages=["org.apache.hadoop:hadoop-azure:3.3.4"]
).getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

silver = spark.read.format("delta").load(SILVER)

# 1. Build the initial dimension from Silver (rebuilt every run, so re-running is safe)
initial = silver.select(
    "product_id",
    "scd_value",
    F.col("event_timestamp").alias("valid_from"),          # simulated timestamp
    F.lit(None).cast("timestamp").alias("valid_to"),
    F.lit(True).alias("is_current"),
)
initial.write.format("delta").mode("overwrite").option("overwriteSchema", "true").save(DIM)

# 2. Deterministic synthetic change batch: first 500 products in file order.
#    Prices move by -10%, -5%, +5% or +10% depending on row number (no randomness).
CHANGE_TIME = "2026-03-01 00:00:00"
factors = F.array(F.lit(0.90), F.lit(0.95), F.lit(1.05), F.lit(1.10))
changes = (
    silver.orderBy("source_row_number").limit(500)
    .withColumn("factor", F.element_at(factors, (F.col("source_row_number") % 4 + 1).cast("int")))
    .select(
        "product_id",
        F.round(F.col("scd_value") * F.col("factor"), 2).alias("new_value"),
        F.lit(CHANGE_TIME).cast("timestamp").alias("change_time"),
    )
)

# 3. Change detection: only keep products whose price really differs from the current version
current = spark.read.format("delta").load(DIM).filter("is_current = true")
changed = (
    changes.alias("c").join(current.alias("d"), F.col("c.product_id") == F.col("d.product_id"))
    .filter(F.col("c.new_value") != F.col("d.scd_value"))
    .select("c.product_id", "c.new_value", "c.change_time")
).cache()
n_changed = changed.count()

sample_ids = [r["product_id"] for r in changed.orderBy("product_id").limit(3).collect()]
print("### BEFORE MERGE (sample products)")
spark.read.format("delta").load(DIM).filter(F.col("product_id").isin(sample_ids)) \
    .orderBy("product_id", "valid_from").show(truncate=False)

# 4. Atomic MERGE. Each changed product appears twice in the staged data:
#    - merge_key = product_id  -> matches the current row, which gets closed
#    - merge_key = NULL        -> matches nothing, so it is inserted as the new current row
staged = (
    changed.selectExpr("product_id AS merge_key", "product_id", "new_value", "change_time")
    .unionByName(changed.selectExpr("CAST(NULL AS STRING) AS merge_key",
                                    "product_id", "new_value", "change_time"))
)

dim = DeltaTable.forPath(spark, DIM)
(
    dim.alias("t")
    .merge(staged.alias("s"), "t.product_id = s.merge_key AND t.is_current = true")
    .whenMatchedUpdate(set={"is_current": "false", "valid_to": "s.change_time"})
    .whenNotMatchedInsert(values={
        "product_id": "s.product_id",
        "scd_value": "s.new_value",
        "valid_from": "s.change_time",
        "valid_to": "CAST(NULL AS TIMESTAMP)",
        "is_current": "true",
    })
    .execute()
)

print("### AFTER MERGE (same products, all versions)")
after = spark.read.format("delta").load(DIM)
after.filter(F.col("product_id").isin(sample_ids)).orderBy("product_id", "valid_from").show(truncate=False)

print("### Products with a price change:", n_changed)
print("### Total dimension rows:", after.count(), "(expected", 9000 + n_changed, ")")
print("### Current rows:", after.filter("is_current = true").count(), "(expected 9000)")
print("### Closed rows:", after.filter("is_current = false").count(), "(expected", n_changed, ")")
dim.history(3).select("version", "operation").show(truncate=False)
import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from delta import configure_spark_with_delta_pip

ACCOUNT = "gmartcw2ahalya9"
KEY = os.environ["AZURE_STORAGE_KEY"]
BRONZE = f"abfss://bronze@{ACCOUNT}.dfs.core.windows.net/electronics_sales"
SILVER = f"abfss://silver@{ACCOUNT}.dfs.core.windows.net/electronics_sales"

builder = (
    SparkSession.builder.master("local[*]")
    .appName("phase1_silver")
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
    .config("spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog")
    .config(f"spark.hadoop.fs.azure.account.key.{ACCOUNT}.dfs.core.windows.net", KEY)
)
spark = configure_spark_with_delta_pip(
    builder, extra_packages=["org.apache.hadoop:hadoop-azure:3.3.4"]
).getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

bronze = spark.read.format("delta").load(BRONZE)

# 1. Cast native columns from text to proper types (keep the original names)
typed = (
    bronze
    .withColumn("ProductID", F.trim(F.col("ProductID")))
    .withColumn("ProductCategory", F.trim(F.col("ProductCategory")))
    .withColumn("ProductBrand", F.trim(F.col("ProductBrand")))
    .withColumn("ProductPrice", F.col("ProductPrice").cast("double"))
    .withColumn("CustomerAge", F.col("CustomerAge").cast("int"))
    .withColumn("CustomerGender", F.col("CustomerGender").cast("int"))
    .withColumn("PurchaseFrequency", F.col("PurchaseFrequency").cast("int"))
    .withColumn("CustomerSatisfaction", F.col("CustomerSatisfaction").cast("int"))
    .withColumn("PurchaseIntent", F.col("PurchaseIntent").cast("int"))
)

# 2. Reject rows with a missing or empty product id
valid = typed.filter(F.col("ProductID").isNotNull() & (F.col("ProductID") != ""))
rejected_count = typed.count() - valid.count()

# 3. Derived columns (Table 3 of the brief). Generated values are flagged.
BASE_TIME = "2026-01-01 00:00:00"   # fixed replay start so results are deterministic
silver = (
    valid
    .withColumn("record_id",
                F.concat_ws("-", F.col("source_file"), F.col("source_row_number")))
    .withColumn("product_id", F.col("ProductID").cast("string"))
    .withColumn("category", F.col("ProductCategory"))
    .withColumn("primary_metric", F.col("ProductPrice"))
    .withColumn("secondary_metric", F.col("CustomerSatisfaction").cast("double"))
    .withColumn("target_label", F.col("PurchaseIntent"))
    # GENERATED: one event every 5 minutes from the fixed start time, in source-file order
    .withColumn("event_timestamp",
                (F.lit(BASE_TIME).cast("timestamp").cast("long")
                 + (F.col("source_row_number") - 1) * 300).cast("timestamp"))
    .withColumn("event_timestamp_is_simulated", F.lit(True))
    # GENERATED: factual sentence built only from native fields
    .withColumn("summary_context",
                F.concat(F.lit("Brand "), F.col("ProductBrand"),
                         F.lit(" "), F.col("ProductCategory"),
                         F.lit(" priced at "), F.round("ProductPrice", 2).cast("string"),
                         F.lit(" with customer satisfaction "),
                         F.col("CustomerSatisfaction").cast("string"),
                         F.lit(" out of 5.")))
    .withColumn("summary_context_is_generated", F.lit(True))
    .withColumn("scd_value", F.col("ProductPrice"))
)

silver.write.format("delta").mode("overwrite").partitionBy("category").save(SILVER)

out = spark.read.format("delta").load(SILVER)
total = out.count()
print("Bronze rows:", bronze.count())
print("Rejected (invalid product_id):", rejected_count)
print("Silver rows:", total)
print("Distinct record_id:", out.select("record_id").distinct().count())
print("Distinct product_id:", out.select("product_id").distinct().count())
out.orderBy("source_row_number").select(
    "source_row_number", "record_id", "product_id", "category", "event_timestamp"
).show(5, truncate=False)
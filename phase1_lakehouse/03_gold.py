import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from delta import configure_spark_with_delta_pip

ACCOUNT = "gmartcw2ahalya9"
KEY = os.environ["AZURE_STORAGE_KEY"]
SILVER = f"abfss://silver@{ACCOUNT}.dfs.core.windows.net/electronics_sales"
GOLD_PRODUCT = f"abfss://gold@{ACCOUNT}.dfs.core.windows.net/product_summary"
GOLD_CATEGORY = f"abfss://gold@{ACCOUNT}.dfs.core.windows.net/category_summary"

builder = (
    SparkSession.builder.master("local[*]")
    .appName("phase1_gold")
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

# Gold 1 (required by the brief): group by category and product_id
gold_product = (
    silver.groupBy("category", "product_id")
    .agg(
        F.count("*").alias("record_count"),
        F.round(F.avg("primary_metric"), 2).alias("avg_price"),
        F.round(F.avg("secondary_metric"), 3).alias("avg_satisfaction_1_to_5"),
        F.round(F.avg("target_label"), 4).alias("purchase_intent_rate"),
    )
)
gold_product.write.format("delta").mode("overwrite").save(GOLD_PRODUCT)

# Gold 2 (extra): the same measures per category, which is more useful to read
gold_category = (
    silver.groupBy("category")
    .agg(
        F.count("*").alias("record_count"),
        F.countDistinct("product_id").alias("distinct_products"),
        F.round(F.avg("primary_metric"), 2).alias("avg_price"),
        F.round(F.avg("secondary_metric"), 3).alias("avg_satisfaction_1_to_5"),
        F.round(F.avg("target_label"), 4).alias("purchase_intent_rate"),
    )
    .orderBy("category")
)
gold_category.write.format("delta").mode("overwrite").save(GOLD_CATEGORY)

print("Gold product_summary rows:", spark.read.format("delta").load(GOLD_PRODUCT).count())
print("Gold category_summary rows:", spark.read.format("delta").load(GOLD_CATEGORY).count())
spark.read.format("delta").load(GOLD_CATEGORY).show(truncate=False)
spark.read.format("delta").load(GOLD_PRODUCT).show(5, truncate=False)
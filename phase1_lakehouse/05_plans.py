import os
import sys
import time
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from delta import configure_spark_with_delta_pip

ACCOUNT = "gmartcw2ahalya9"
KEY = os.environ["AZURE_STORAGE_KEY"]
SILVER = f"abfss://silver@{ACCOUNT}.dfs.core.windows.net/electronics_sales"
os.environ["PYSPARK_PYTHON"] = sys.executable   # makes RDD lambdas work on Windows

builder = (
    SparkSession.builder.master("local[*]")
    .appName("phase1_plans")
    .config("spark.ui.showConsoleProgress", "false")
    .config("spark.sql.adaptive.enabled", "false")
    .config("spark.sql.codegen.wholeStage", "true")
    .config("spark.python.use.daemon", "false")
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
low = silver.filter(F.col("CustomerSatisfaction") <= 2)   # low-outcome records
print("### Low-satisfaction records:", low.count(), "of", silver.count())

# ---------- Approach 1: RDD (map + reduceByKey) ----------
rdd_counts = (
    low.select("category", "ProductBrand").rdd
    .map(lambda row: ((row["category"], row["ProductBrand"]), 1))
    .reduceByKey(lambda a, b: a + b)
)
print("\n### RDD LINEAGE (toDebugString)")
print(rdd_counts.toDebugString().decode("utf-8"))

# ---------- Approach 2: DataFrame (Catalyst) ----------
df_counts = low.groupBy("category", "ProductBrand").agg(F.count("*").alias("n"))
print("\n### DATAFRAME PLAN (explain extended)")
print("### Plan config: AQE disabled; whole-stage code generation enabled")
df_counts.explain(extended=True)

# ---------- Same answer? ----------
rdd_result = dict(rdd_counts.collect())
df_result = {(r["category"], r["ProductBrand"]): r["n"] for r in df_counts.collect()}
print("\n### Groups:", len(rdd_result), "| identical results:", rdd_result == df_result)

# ---------- Timing: actions only, four runs each, alternating which runs first ----------
rdd_times = []
df_times = []
for run in range(4):
    if run % 2 == 0:
        approaches = (("RDD", rdd_counts.collect, rdd_times),
                      ("DataFrame", df_counts.collect, df_times))
    else:
        approaches = (("DataFrame", df_counts.collect, df_times),
                      ("RDD", rdd_counts.collect, rdd_times))
    for _, action, timings in approaches:
        start = time.perf_counter()
        action()
        timings.append(round(time.perf_counter() - start, 3))

print("### RDD run times (s):      ", rdd_times)
print("### DataFrame run times (s):", df_times)

print("\n### Top 5 groups")
df_counts.orderBy(F.desc("n")).show(5, truncate=False)

if os.environ.get("KEEP_UI"):
    ui_url = spark.sparkContext.uiWebUrl
    if ui_url is None:
        raise RuntimeError("Spark UI did not start")
    input(f"### Spark UI Stages: {ui_url}/stages - press Enter here to finish... ")
spark.stop()

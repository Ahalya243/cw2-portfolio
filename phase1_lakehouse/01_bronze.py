import csv
import os
import sys
from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import LongType, StringType, StructField, StructType
from delta import configure_spark_with_delta_pip

ACCOUNT = "gmartcw2ahalya9"


def read_source_rows(raw_file):
    with raw_file.open("r", newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {raw_file}")
        if "source_row_number" in reader.fieldnames:
            raise ValueError("Source CSV already contains source_row_number")

        columns = reader.fieldnames
        rows = []
        for source_row_number, row in enumerate(reader, start=1):
            if None in row:
                raise ValueError(
                    f"CSV row {source_row_number} has more fields than its header"
                )
            rows.append(tuple(row[column] for column in columns) + (source_row_number,))
    return columns, rows


def main():
    os.environ["PYSPARK_PYTHON"] = sys.executable
    raw_dir = Path(__file__).resolve().parents[1] / "data" / "raw"
    raw_files = sorted(raw_dir.glob("*.csv"))
    if len(raw_files) != 1:
        raise FileNotFoundError(
            f"Expected exactly one raw CSV in {raw_dir}, found {len(raw_files)}"
        )
    raw_file = raw_files[0]
    columns, rows = read_source_rows(raw_file)

    schema = StructType(
        [StructField(column, StringType(), True) for column in columns]
        + [StructField("source_row_number", LongType(), False)]
    )

    key = os.environ["AZURE_STORAGE_KEY"]  # read from the environment, never hardcoded
    builder = (
        SparkSession.builder.master("local[*]")
        .appName("phase1_bronze")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog",
                "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .config(f"spark.hadoop.fs.azure.account.key.{ACCOUNT}.dfs.core.windows.net", key)
    )
    spark = configure_spark_with_delta_pip(
        builder, extra_packages=["org.apache.hadoop:hadoop-azure:3.3.4"]
    ).getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    df = spark.createDataFrame(rows, schema=schema)

    bronze = (
        df.withColumn("ingest_timestamp", F.current_timestamp())
          .withColumn("source_file", F.lit(raw_file.name))
          .withColumn("source_dataset",
                      F.lit("kaggle:rabieelkharoua/consumer-electronics-sales-dataset"))
    )

    path = f"abfss://bronze@{ACCOUNT}.dfs.core.windows.net/electronics_sales"
    bronze.write.format("delta").mode("overwrite").option("overwriteSchema", "true").save(path)
    written = spark.read.format("delta").load(path)
    print("Bronze rows written:", written.count())
    written.select("source_row_number", "ProductID", "ProductCategory") \
        .orderBy("source_row_number").show(5, truncate=False)
    spark.stop()


if __name__ == "__main__":
    main()

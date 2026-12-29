from pathlib import Path

import pandas as pd

SOURCE_COLUMNS = (
    "ProductID",
    "ProductCategory",
    "ProductBrand",
    "ProductPrice",
    "CustomerAge",
    "CustomerGender",
    "PurchaseFrequency",
    "CustomerSatisfaction",
    "PurchaseIntent",
)
NUMERIC_COLUMNS = (
    "ProductPrice",
    "CustomerAge",
    "CustomerGender",
    "PurchaseFrequency",
    "CustomerSatisfaction",
    "PurchaseIntent",
)
BASE_TIME = pd.Timestamp("2026-01-01T00:00:00Z")


def build_silver(raw_csv: Path) -> pd.DataFrame:
    source = pd.read_csv(raw_csv, dtype={"ProductID": "string"})
    missing_columns = set(SOURCE_COLUMNS).difference(source.columns)
    if missing_columns:
        raise ValueError(f"Source CSV is missing columns: {sorted(missing_columns)}")

    data = source.loc[:, SOURCE_COLUMNS].copy()
    data["ProductID"] = data["ProductID"].str.strip()
    data["ProductCategory"] = data["ProductCategory"].astype("string").str.strip()
    data["ProductBrand"] = data["ProductBrand"].astype("string").str.strip()
    data.insert(0, "source_row_number", range(1, len(data) + 1))
    data = data.loc[data["ProductID"].notna() & data["ProductID"].ne("")].copy()

    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data["source_file"] = raw_csv.name
    data["record_id"] = (
        data["source_file"] + "-" + data["source_row_number"].astype(str)
    )
    data["product_id"] = data["ProductID"]
    data["category"] = data["ProductCategory"]
    data["primary_metric"] = data["ProductPrice"]
    data["secondary_metric"] = data["CustomerSatisfaction"].astype("float64")
    data["target_label"] = data["PurchaseIntent"].astype("Int64")
    data["event_timestamp"] = (
        BASE_TIME
        + pd.to_timedelta((data["source_row_number"] - 1) * 5, unit="min")
    ).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    data["event_timestamp_is_simulated"] = True
    data["summary_context"] = data.apply(
        lambda row: (
            f"Brand {row['ProductBrand']} {row['ProductCategory']} priced at "
            f"{row['ProductPrice']:.2f} with customer satisfaction "
            f"{int(row['CustomerSatisfaction']) if pd.notna(row['CustomerSatisfaction']) else 'unknown'} "
            "out of 5."
        ),
        axis=1,
    )
    data["summary_context_is_generated"] = True
    return data


def build_gold(silver: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    grouped = silver.groupby(["category", "product_id"], as_index=False).agg(
        record_count=("record_id", "count"),
        avg_price=("primary_metric", "mean"),
        avg_satisfaction_1_to_5=("secondary_metric", "mean"),
        purchase_intent_rate=("target_label", "mean"),
    )
    grouped["avg_price"] = grouped["avg_price"].round(2)
    grouped["avg_satisfaction_1_to_5"] = grouped[
        "avg_satisfaction_1_to_5"
    ].round(3)
    grouped["purchase_intent_rate"] = grouped["purchase_intent_rate"].round(4)

    category = silver.groupby("category", as_index=False).agg(
        record_count=("record_id", "count"),
        distinct_products=("product_id", "nunique"),
        avg_price=("primary_metric", "mean"),
        avg_satisfaction_1_to_5=("secondary_metric", "mean"),
        purchase_intent_rate=("target_label", "mean"),
    )
    category["avg_price"] = category["avg_price"].round(2)
    category["avg_satisfaction_1_to_5"] = category[
        "avg_satisfaction_1_to_5"
    ].round(3)
    category["purchase_intent_rate"] = category[
        "purchase_intent_rate"
    ].round(4)
    return grouped, category.sort_values("category").reset_index(drop=True)

from pathlib import Path

from phase3_serving.data import build_gold, build_silver


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    raw_files = sorted((project_root / "data" / "raw").glob("*.csv"))
    if len(raw_files) != 1:
        raise FileNotFoundError(
            f"Expected exactly one source CSV in data/raw, found {len(raw_files)}"
        )

    output_dir = project_root / "data" / "exports"
    output_dir.mkdir(parents=True, exist_ok=True)
    silver = build_silver(raw_files[0])
    gold_product, gold_category = build_gold(silver)

    silver_path = output_dir / "silver_export.csv"
    gold_parquet_path = output_dir / "gold_product_export.parquet"
    product_path = output_dir / "gold_product_export.csv"
    category_path = output_dir / "gold_category_export.csv"
    silver.to_csv(silver_path, index=False)
    gold_product.to_parquet(gold_parquet_path, index=False)
    gold_product.to_csv(product_path, index=False)
    gold_category.to_csv(category_path, index=False)

    print(f"Silver export: {silver_path} ({len(silver)} rows)")
    print(f"Gold product Parquet: {gold_parquet_path} ({len(gold_product)} rows)")
    print(f"Gold product export: {product_path} ({len(gold_product)} rows)")
    print(f"Gold category export: {category_path} ({len(gold_category)} rows)")
    print(
        "Generated fields: event_timestamp (simulated) and "
        "summary_context (generated from native fields)"
    )


if __name__ == "__main__":
    main()

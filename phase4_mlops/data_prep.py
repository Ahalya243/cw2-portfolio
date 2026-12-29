import argparse
import json
import random
from pathlib import Path

import pandas as pd

GROUP_COLUMN = "ProductID"
TARGET_COLUMN = "PurchaseIntent"
FEATURE_COLUMNS = (
    "ProductCategory",
    "ProductBrand",
    "ProductPrice",
    "CustomerAge",
    "CustomerGender",
    "PurchaseFrequency",
    "CustomerSatisfaction",
)
NUMERIC_COLUMNS = (
    "ProductPrice",
    "CustomerAge",
    "CustomerGender",
    "PurchaseFrequency",
    "CustomerSatisfaction",
    TARGET_COLUMN,
)
SPLIT_SEED = 42
N_SPLITS = 5


def load_source_data(source_path: Path) -> pd.DataFrame:
    required = {GROUP_COLUMN, TARGET_COLUMN, *FEATURE_COLUMNS}
    data = pd.read_csv(source_path, dtype={GROUP_COLUMN: "string"})
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Source CSV is missing columns: {sorted(missing)}")
    if data.empty:
        raise ValueError("Source CSV contains no data rows")

    data = data.loc[:, [GROUP_COLUMN, *FEATURE_COLUMNS, TARGET_COLUMN]].copy()
    data[GROUP_COLUMN] = data[GROUP_COLUMN].str.strip()
    if data[GROUP_COLUMN].isna().any() or data[GROUP_COLUMN].eq("").any():
        raise ValueError("ProductID contains missing or empty values")
    if data[GROUP_COLUMN].duplicated().any():
        raise ValueError(
            "ProductID must be unique for the planned group-aware split"
        )

    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="raise")
    if data.isna().any().any():
        missing_values = data.columns[data.isna().any()].tolist()
        raise ValueError(f"Source data contains missing values: {missing_values}")
    if not set(data[TARGET_COLUMN].unique()).issubset({0, 1}):
        raise ValueError("PurchaseIntent must contain only binary 0/1 labels")
    data[TARGET_COLUMN] = data[TARGET_COLUMN].astype("int64")
    return data


def _class_counts(data: pd.DataFrame) -> dict[str, int]:
    counts = data[TARGET_COLUMN].value_counts().sort_index()
    return {str(label): int(count) for label, count in counts.items()}


def create_group_stratified_split(
    data: pd.DataFrame,
    n_splits: int = N_SPLITS,
    random_state: int = SPLIT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    if GROUP_COLUMN not in data or TARGET_COLUMN not in data:
        raise ValueError(f"Split data must include {GROUP_COLUMN} and {TARGET_COLUMN}")
    if data[GROUP_COLUMN].isna().any() or data[GROUP_COLUMN].duplicated().any():
        raise ValueError("ProductID must be unique and present for group splitting")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    if len(data) < n_splits:
        raise ValueError("There are fewer rows than requested split folds")
    if data[TARGET_COLUMN].value_counts().min() < n_splits:
        raise ValueError(
            "Each target class must contain at least one row per split fold"
        )

    data = data.reset_index(drop=True)
    randomizer = random.Random(random_state)
    validation_groups: list[str] = []
    for label in sorted(data[TARGET_COLUMN].unique()):
        class_groups = data.loc[
            data[TARGET_COLUMN].eq(label),
            GROUP_COLUMN,
        ].tolist()
        randomizer.shuffle(class_groups)
        validation_group_count = max(1, round(len(class_groups) / n_splits))
        validation_groups.extend(class_groups[:validation_group_count])

    validation_mask = data[GROUP_COLUMN].isin(validation_groups)
    train_source = data.loc[~validation_mask]
    validation_source = data.loc[validation_mask]

    train_groups = set(train_source[GROUP_COLUMN])
    validation_groups = set(validation_source[GROUP_COLUMN])
    overlap = train_groups.intersection(validation_groups)
    if overlap:
        raise RuntimeError(f"Group leakage detected for {len(overlap)} products")

    model_columns = [*FEATURE_COLUMNS, TARGET_COLUMN]
    train = train_source.loc[:, model_columns].reset_index(drop=True)
    validation = validation_source.loc[:, model_columns].reset_index(drop=True)
    report: dict[str, object] = {
        "method": "seeded_stratified_group_holdout",
        "group_column": GROUP_COLUMN,
        "n_splits": n_splits,
        "random_state": random_state,
        "validation_fraction": round(1 / n_splits, 4),
        "source_rows": len(data),
        "unique_product_ids": int(data[GROUP_COLUMN].nunique()),
        "training_rows": len(train),
        "validation_rows": len(validation),
        "group_overlap_count": 0,
        "product_id_used_as_feature": False,
        "target_column": TARGET_COLUMN,
        "feature_columns": list(FEATURE_COLUMNS),
        "class_counts": {
            "source": _class_counts(data),
            "training": _class_counts(train),
            "validation": _class_counts(validation),
        },
    }
    return train, validation, report


def _write_mltable(directory: Path, csv_name: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    contents = (
        "$schema: https://azuremlschemas.azureedge.net/latest/MLTable.schema.json\n"
        "paths:\n"
        f"  - file: ./{csv_name}\n"
        "transformations:\n"
        "  - read_delimited:\n"
        "      delimiter: ','\n"
        "      encoding: 'utf8'\n"
        "      header: all_files_same_headers\n"
    )
    (directory / "MLTable").write_text(contents, encoding="utf-8")


def prepare_automl_data(
    source_path: Path,
    output_dir: Path,
    n_splits: int = N_SPLITS,
    random_state: int = SPLIT_SEED,
) -> dict[str, object]:
    source_data = load_source_data(source_path)
    training, validation, report = create_group_stratified_split(
        source_data,
        n_splits=n_splits,
        random_state=random_state,
    )

    training_dir = output_dir / "training_mltable"
    validation_dir = output_dir / "validation_mltable"
    training_dir.mkdir(parents=True, exist_ok=True)
    validation_dir.mkdir(parents=True, exist_ok=True)
    training.to_csv(training_dir / "training.csv", index=False)
    validation.to_csv(validation_dir / "validation.csv", index=False)
    _write_mltable(training_dir, "training.csv")
    _write_mltable(validation_dir, "validation.csv")
    (output_dir / "split_report.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    raw_files = sorted((project_root / "data" / "raw").glob("*.csv"))
    if len(raw_files) != 1:
        raise FileNotFoundError(
            f"Expected exactly one source CSV in data/raw, found {len(raw_files)}"
        )

    parser = argparse.ArgumentParser(
        description="Create a deterministic, group-aware AutoML split."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=raw_files[0],
        help="Source CSV (defaults to the only CSV in data/raw)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "data" / "exports" / "phase4",
    )
    args = parser.parse_args()

    report = prepare_automl_data(args.source, args.output_dir)
    print(json.dumps(report, indent=2))
    print(f"MLTable inputs written to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

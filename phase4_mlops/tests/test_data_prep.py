import tempfile
import unittest
from pathlib import Path

import pandas as pd

from phase4_mlops.data_prep import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    create_group_stratified_split,
    load_source_data,
    prepare_automl_data,
)


def sample_source(rows: int = 100) -> pd.DataFrame:
    return pd.DataFrame({
        "ProductID": [f"p-{index:04}" for index in range(rows)],
        "ProductCategory": [
            ("Smartphones", "Laptops")[index % 2]
            for index in range(rows)
        ],
        "ProductBrand": ["Brand A", "Brand B"] * (rows // 2),
        "ProductPrice": [100.0 + index for index in range(rows)],
        "CustomerAge": [20 + index % 40 for index in range(rows)],
        "CustomerGender": [index % 2 for index in range(rows)],
        "PurchaseFrequency": [index % 8 for index in range(rows)],
        "CustomerSatisfaction": [1 + index % 5 for index in range(rows)],
        "PurchaseIntent": [index % 2 for index in range(rows)],
    })


class DataPreparationTests(unittest.TestCase):
    def test_split_is_deterministic_group_disjoint_and_excludes_product_id(self):
        data = sample_source()
        training, validation, report = create_group_stratified_split(data)
        second_training, second_validation, _ = create_group_stratified_split(data)

        self.assertEqual(len(training), 80)
        self.assertEqual(len(validation), 20)
        self.assertNotIn("ProductID", training.columns)
        self.assertEqual(
            list(training.columns),
            [*FEATURE_COLUMNS, TARGET_COLUMN],
        )
        self.assertEqual(report["group_overlap_count"], 0)
        self.assertFalse(report["product_id_used_as_feature"])
        self.assertEqual(
            training.to_dict(orient="records"),
            second_training.to_dict(orient="records"),
        )
        self.assertEqual(
            validation.to_dict(orient="records"),
            second_validation.to_dict(orient="records"),
        )
        self.assertEqual(report["class_counts"]["source"], {"0": 50, "1": 50})

    def test_duplicate_group_ids_are_rejected(self):
        data = sample_source(20)
        data.loc[1, "ProductID"] = data.loc[0, "ProductID"]
        with self.assertRaisesRegex(ValueError, "ProductID must be unique"):
            create_group_stratified_split(data)

    def test_prepare_writes_mltable_inputs_and_split_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.csv"
            output = root / "prepared"
            sample_source().to_csv(source, index=False)

            report = prepare_automl_data(source, output)

            self.assertEqual(report["source_rows"], 100)
            self.assertTrue((output / "training_mltable" / "MLTable").is_file())
            self.assertTrue((output / "validation_mltable" / "MLTable").is_file())
            training = pd.read_csv(
                output / "training_mltable" / "training.csv"
            )
            self.assertNotIn("ProductID", training.columns)
            self.assertEqual(len(training), 80)
            self.assertTrue((output / "split_report.json").is_file())

    def test_source_loader_rejects_missing_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.csv"
            pd.DataFrame({"ProductID": ["1"]}).to_csv(source, index=False)
            with self.assertRaisesRegex(ValueError, "missing columns"):
                load_source_data(source)


if __name__ == "__main__":
    unittest.main()

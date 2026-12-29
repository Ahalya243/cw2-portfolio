import tempfile
import unittest
from pathlib import Path

from phase3_serving.cosmos_load import make_documents
from phase3_serving.data import build_gold, build_silver


class ServingDataTests(unittest.TestCase):
    def test_silver_derivations_are_sequential_and_marked_generated(self):
        csv_text = (
            "ProductID,ProductCategory,ProductBrand,ProductPrice,CustomerAge,"
            "CustomerGender,PurchaseFrequency,CustomerSatisfaction,PurchaseIntent\n"
            "5874,Smartphones,Samsung,312.949,18,0,2,1,0\n"
            "5875,Tablets,Apple,100.5,35,1,7,2,1\n"
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "sample.csv"
            source.write_text(csv_text, encoding="utf-8")
            silver = build_silver(source)

        self.assertEqual(silver["source_row_number"].tolist(), [1, 2])
        self.assertEqual(silver["event_timestamp"].tolist(), [
            "2026-01-01T00:00:00Z",
            "2026-01-01T00:05:00Z",
        ])
        self.assertEqual(silver["record_id"].tolist(), ["sample.csv-1", "sample.csv-2"])
        self.assertTrue(silver["event_timestamp_is_simulated"].all())
        self.assertTrue(silver["summary_context_is_generated"].all())
        self.assertIn("Brand Samsung Smartphones priced at 312.95", silver.iloc[0]["summary_context"])

    def test_gold_exports_keep_product_and_category_counts(self):
        csv_text = (
            "ProductID,ProductCategory,ProductBrand,ProductPrice,CustomerAge,"
            "CustomerGender,PurchaseFrequency,CustomerSatisfaction,PurchaseIntent\n"
            "5874,Smartphones,Samsung,100,18,0,2,1,0\n"
            "5875,Smartphones,Apple,200,35,1,7,3,1\n"
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "sample.csv"
            source.write_text(csv_text, encoding="utf-8")
            silver = build_silver(source)
        product, category = build_gold(silver)

        self.assertEqual(len(product), 2)
        self.assertEqual(len(category), 1)
        self.assertEqual(int(category.iloc[0]["record_count"]), 2)
        self.assertEqual(int(category.iloc[0]["distinct_products"]), 2)
        self.assertEqual(float(category.iloc[0]["avg_price"]), 150.0)

    def test_rejected_product_id_does_not_renumber_source_rows(self):
        csv_text = (
            "ProductID,ProductCategory,ProductBrand,ProductPrice,CustomerAge,"
            "CustomerGender,PurchaseFrequency,CustomerSatisfaction,PurchaseIntent\n"
            ",Smartphones,Samsung,100,18,0,2,1,0\n"
            "5875,Tablets,Apple,200,35,1,7,2,1\n"
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "sample.csv"
            source.write_text(csv_text, encoding="utf-8")
            silver = build_silver(source)

        self.assertEqual(silver["source_row_number"].tolist(), [2])
        self.assertEqual(silver.iloc[0]["event_timestamp"], "2026-01-01T00:05:00Z")

    def test_cosmos_documents_use_product_id_as_id_and_partition_value(self):
        csv_text = (
            "ProductID,ProductCategory,ProductBrand,ProductPrice,CustomerAge,"
            "CustomerGender,PurchaseFrequency,CustomerSatisfaction,PurchaseIntent\n"
            "5874,Smartphones,Samsung,100,18,0,2,1,0\n"
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "sample.csv"
            source.write_text(csv_text, encoding="utf-8")
            documents = make_documents(build_silver(source))

        self.assertEqual(documents, [{
            "id": "5874",
            "product_id": "5874",
            "category": "Smartphones",
            "primary_metric": 100.0,
            "secondary_metric": 1.0,
            "target_label": 0,
        }])


if __name__ == "__main__":
    unittest.main()

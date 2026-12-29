import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from phase4_mlops.llm_inference import (
    build_facts,
    generate_summary,
    validate_summary,
)

FIXTURE = Path(__file__).parent / "fixtures" / "valid_summary.json"


def sample_rows(rows: int = 12) -> pd.DataFrame:
    return pd.DataFrame({
        "ProductCategory": ["Smartphones"] * rows,
        "ProductBrand": ["Brand A" if index % 2 == 0 else "Brand B" for index in range(rows)],
        "ProductPrice": [100.0 + index for index in range(rows)],
        "CustomerSatisfaction": [1 + index % 5 for index in range(rows)],
        "PurchaseIntent": [index % 2 for index in range(rows)],
    })


class LlmSummaryTests(unittest.TestCase):
    def test_facts_use_exactly_ten_source_records_and_native_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.csv"
            sample_rows().to_csv(source, index=False)

            facts = build_facts(source)

        self.assertEqual(facts["sample_size"], 10)
        self.assertEqual(len(facts["records"]), 10)
        self.assertAlmostEqual(facts["aggregates"]["mean_price"], 104.5)
        self.assertAlmostEqual(facts["aggregates"]["purchase_intent_rate"], 0.5)
        self.assertIn("ProductBrand", facts["available_evidence_fields"])
        self.assertNotIn("ProductID", facts["available_evidence_fields"])

    def test_saved_response_validates_against_schema_and_available_evidence(self):
        facts = {
            "available_evidence_fields": ["record_count"],
        }
        summary = json.loads(FIXTURE.read_text(encoding="utf-8"))
        self.assertEqual(validate_summary(summary, facts), summary)

    def test_unknown_evidence_field_is_rejected(self):
        facts = {"available_evidence_fields": ["record_count"]}
        summary = json.loads(FIXTURE.read_text(encoding="utf-8"))
        summary["evidence_fields"] = ["customer_reviews"]
        summary["key_findings"][0]["evidence_fields"] = ["customer_reviews"]
        with self.assertRaisesRegex(ValueError, "absent from supplied facts"):
            validate_summary(summary, facts)

    def test_generation_checks_input_and_output_before_returning_schema_valid_json(self):
        facts = {"available_evidence_fields": ["record_count"]}
        response = FIXTURE.read_text(encoding="utf-8")
        checks = []

        summary = generate_summary(
            facts,
            complete=lambda _system, _user: response,
            safety_check=checks.append,
        )

        self.assertEqual(len(checks), 2)
        self.assertEqual(summary["evidence_fields"], ["record_count"])

    def test_unsafe_input_is_blocked_before_model_call(self):
        facts = {"available_evidence_fields": ["record_count"]}
        model_called = False

        def reject_input(_text):
            raise ValueError("blocked")

        def complete(_system, _user):
            nonlocal model_called
            model_called = True
            return "{}"

        with self.assertRaisesRegex(ValueError, "blocked"):
            generate_summary(facts, complete, reject_input)
        self.assertFalse(model_called)

    def test_unsafe_output_is_blocked_before_json_validation(self):
        facts = {"available_evidence_fields": ["record_count"]}
        checks = 0

        def reject_output(_text):
            nonlocal checks
            checks += 1
            if checks == 2:
                raise ValueError("blocked output")

        with self.assertRaisesRegex(ValueError, "blocked output"):
            generate_summary(
                facts,
                complete=lambda _system, _user: "{}",
                safety_check=reject_output,
            )
        self.assertEqual(checks, 2)


if __name__ == "__main__":
    unittest.main()

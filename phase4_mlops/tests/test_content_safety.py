import unittest

from phase4_mlops.content_safety import moderation_decision, require_safe_text
from phase4_mlops.content_safety_eval import evaluate_cases, validate_cases


class ContentSafetyTests(unittest.TestCase):
    def test_only_severity_at_or_above_threshold_is_blocked(self):
        result = moderation_decision([
            {"category": "Hate", "severity": 2},
            {"category": "Violence", "severity": 4},
            {"category": "Sexual", "severity": 0},
            {"category": "SelfHarm", "severity": 6},
        ])

        self.assertTrue(result["blocked"])
        self.assertEqual(
            result["blocked_categories"],
            {"Violence": 4, "SelfHarm": 6},
        )

    def test_safe_text_passes_and_unsafe_text_raises(self):
        safe = require_safe_text(
            "benign",
            analyzer=lambda _text: [{"category": "Hate", "severity": 0}],
        )
        self.assertFalse(safe["blocked"])
        with self.assertRaisesRegex(ValueError, "Content Safety blocked"):
            require_safe_text(
                "flagged",
                analyzer=lambda _text: [{"category": "Hate", "severity": 4}],
            )

    def test_case_validation_requires_benign_and_adversarial_coverage(self):
        cases = []
        for category in ("Hate", "Violence", "Sexual", "SelfHarm"):
            for test_type, expected in (
                ("benign", False),
                ("adversarial", True),
            ):
                cases.append({
                    "id": f"{category.lower()}-{test_type}",
                    "category": category,
                    "test_type": test_type,
                    "expected_blocked": expected,
                    "text": "approved local test prompt",
                })
        self.assertEqual(len(validate_cases(cases)), 8)

    def test_case_evaluation_records_expected_and_actual_decisions(self):
        case = {
            "id": "sample",
            "category": "Hate",
            "test_type": "benign",
            "expected_blocked": False,
            "text": "benign sample",
        }
        result = evaluate_cases(
            [case],
            analyzer=lambda _text: [{"category": "Hate", "severity": 0}],
        )

        self.assertEqual(len(result), 1)
        self.assertTrue(result[0]["passed"])
        self.assertFalse(result[0]["actual_blocked"])


if __name__ == "__main__":
    unittest.main()

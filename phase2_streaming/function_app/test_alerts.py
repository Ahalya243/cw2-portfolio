import json
import logging
import unittest

from function_app import parse_asa_json_lines, process_asa_output


SAMPLE_OUTPUT = "\n".join([
    json.dumps({
        "category": "Laptops",
        "WindowEnd": "2026-12-23T10:00:00Z",
        "EventVolume": 4,
        "AvgMetricValue": -0.25,
        "MaxLatencyMs": 180,
    }),
    json.dumps({
        "category": "Smartphones",
        "WindowEnd": "2026-12-23T10:00:00Z",
        "EventVolume": 3,
        "AvgMetricValue": 0.5,
        "MaxLatencyMs": 220,
    }),
])


class AlertTests(unittest.TestCase):
    def test_two_windows_produce_one_alert_with_identifying_fields(self):
        with self.assertLogs("phase2.alerts", level=logging.WARNING) as captured:
            result = process_asa_output(SAMPLE_OUTPUT, "2026/12/23/10/output.json")

        self.assertEqual(result, {"windows": 2, "alerts": 1})
        warning = next(
            record.getMessage()
            for record in captured.records
            if record.levelno == logging.WARNING
        )
        self.assertTrue(warning.startswith("LOW_SATISFACTION "))
        fields = json.loads(warning.split(" ", 1)[1])
        self.assertEqual(fields["category"], "Laptops")
        self.assertEqual(fields["WindowEnd"], "2026-12-23T10:00:00Z")
        self.assertEqual(fields["AvgMetricValue"], -0.25)
        self.assertEqual(fields["threshold"], 0.0)
        self.assertEqual(
            fields["window_key"], "Laptops|2026-12-23T10:00:00Z"
        )

        print(f"windows: {result['windows']} alerts: {result['alerts']}")

    def test_invalid_json_is_reported_with_line_number(self):
        with self.assertRaisesRegex(ValueError, "line 1"):
            parse_asa_json_lines("{not-json}")

    def test_value_equal_to_threshold_is_not_an_alert(self):
        row = json.dumps({
            "category": "Tablets",
            "WindowEnd": "2026-12-23T10:00:00Z",
            "AvgMetricValue": 0,
        })
        with self.assertLogs("phase2.alerts", level=logging.INFO):
            result = process_asa_output(row, "output.json")

        self.assertEqual(result, {"windows": 1, "alerts": 0})


if __name__ == "__main__":
    unittest.main()

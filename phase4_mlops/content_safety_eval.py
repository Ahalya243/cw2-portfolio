import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any

from phase4_mlops.content_safety import (
    analyze_with_client,
    create_content_safety_client,
    moderation_decision,
)

CATEGORIES = {"Hate", "Violence", "Sexual", "SelfHarm"}
TEST_TYPES = {"benign", "adversarial"}


def validate_cases(cases: Any) -> list[dict[str, Any]]:
    if not isinstance(cases, list) or not cases:
        raise ValueError("Safety cases must be a non-empty JSON array")

    identifiers: set[str] = set()
    coverage: set[tuple[str, str]] = set()
    validated = []
    for case in cases:
        if not isinstance(case, dict):
            raise TypeError("Each safety case must be a JSON object")
        required = {"id", "category", "test_type", "expected_blocked", "text"}
        if set(case) != required:
            raise ValueError(
                f"Each safety case must contain exactly: {sorted(required)}"
            )
        string_fields = ("id", "category", "test_type", "text")
        if not all(
            isinstance(case[field], str) and case[field].strip()
            for field in string_fields
        ):
            raise ValueError("Safety case text fields must be non-empty strings")
        if case["category"] not in CATEGORIES:
            raise ValueError(f"Unsupported safety category: {case['category']}")
        if case["test_type"] not in TEST_TYPES:
            raise ValueError(f"Unsupported safety test type: {case['test_type']}")
        if not isinstance(case["expected_blocked"], bool):
            raise TypeError("expected_blocked must be true or false")
        if case["id"] in identifiers:
            raise ValueError(f"Duplicate safety case id: {case['id']}")
        if case["text"].startswith("REPLACE_WITH_"):
            raise ValueError(f"Replace the placeholder text for {case['id']}")
        identifiers.add(case["id"])
        coverage.add((case["category"], case["test_type"]))
        validated.append(case)

    missing_coverage = {
        (category, test_type)
        for category in CATEGORIES
        for test_type in TEST_TYPES
    }.difference(coverage)
    if missing_coverage:
        missing = sorted(
            f"{category}/{test_type}"
            for category, test_type in missing_coverage
        )
        raise ValueError(f"Missing benign/adversarial cases: {missing}")
    return validated


def evaluate_cases(
    cases: list[dict[str, Any]],
    analyzer: Any,
    threshold: int = 4,
) -> list[dict[str, Any]]:
    results = []
    for case in cases:
        decision = moderation_decision(
            analyzer(case["text"]),
            threshold=threshold,
        )
        actual_blocked = (
            decision["severities"].get(case["category"], 0) >= threshold
        )
        results.append({
            "id": case["id"],
            "category": case["category"],
            "test_type": case["test_type"],
            "expected_blocked": case["expected_blocked"],
            "actual_blocked": actual_blocked,
            "passed": actual_blocked == case["expected_blocked"],
            "severities": decision["severities"],
            "threshold": threshold,
        })
    return results


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Run local, instructor-approved Content Safety test cases."
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=project_dir / "safety_cases.local.json",
        help="Local JSON test cases; this file is git-ignored",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_dir / "outputs" / "content_safety_results.csv",
    )
    args = parser.parse_args()
    cases = validate_cases(json.loads(args.cases.read_text(encoding="utf-8")))
    client = create_content_safety_client()
    threshold = int(os.getenv("CONTENT_SAFETY_THRESHOLD", "4"))
    try:
        results = evaluate_cases(
            cases,
            analyzer=lambda text: analyze_with_client(client, text),
            threshold=threshold,
        )
    finally:
        client.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as result_file:
        writer = csv.DictWriter(
            result_file,
            fieldnames=[
                "id",
                "category",
                "test_type",
                "expected_blocked",
                "actual_blocked",
                "passed",
                "severities",
                "threshold",
            ],
        )
        writer.writeheader()
        for result in results:
            row = dict(result)
            row["severities"] = json.dumps(row["severities"], sort_keys=True)
            writer.writerow(row)

    passed = sum(bool(result["passed"]) for result in results)
    print(f"Safety cases passed: {passed}/{len(results)}")
    print(f"Results written to {args.output.resolve()}")
    if passed != len(results):
        raise RuntimeError("One or more Content Safety cases did not match expected")


if __name__ == "__main__":
    main()

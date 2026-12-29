import os
from collections.abc import Callable, Iterable, Mapping
from typing import Any


def moderation_decision(
    categories_analysis: Iterable[Any],
    threshold: int = 4,
) -> dict[str, Any]:
    if threshold not in {0, 2, 4, 6}:
        raise ValueError("threshold must be one of the Content Safety levels: 0, 2, 4, 6")
    severities: dict[str, int] = {}
    for result in categories_analysis:
        if isinstance(result, Mapping):
            raw_category = result["category"]
            severity = int(result["severity"])
        else:
            raw_category = result.category
            severity = int(result.severity)
        category = str(getattr(raw_category, "value", raw_category))
        severities[category] = severity

    blocked = {
        category: severity
        for category, severity in severities.items()
        if severity >= threshold
    }
    return {
        "blocked": bool(blocked),
        "threshold": threshold,
        "severities": severities,
        "blocked_categories": blocked,
    }


def require_safe_text(
    text: str,
    analyzer: Callable[[str], Iterable[Any]],
    threshold: int = 4,
) -> dict[str, Any]:
    decision = moderation_decision(analyzer(text), threshold=threshold)
    if decision["blocked"]:
        categories = ", ".join(
            f"{name}={severity}"
            for name, severity in decision["blocked_categories"].items()
        )
        raise ValueError(f"Content Safety blocked text: {categories}")
    return decision


def create_content_safety_client():
    endpoint = os.getenv("CONTENT_SAFETY_ENDPOINT")
    key = os.getenv("CONTENT_SAFETY_KEY")
    if not endpoint or not key:
        raise RuntimeError(
            "Set CONTENT_SAFETY_ENDPOINT and CONTENT_SAFETY_KEY in the "
            "environment before using Content Safety."
        )

    from azure.ai.contentsafety import ContentSafetyClient
    from azure.core.credentials import AzureKeyCredential

    return ContentSafetyClient(endpoint, AzureKeyCredential(key))


def analyze_with_client(client: Any, text: str) -> list[dict[str, Any]]:
    from azure.ai.contentsafety.models import AnalyzeTextOptions

    response = client.analyze_text(AnalyzeTextOptions(text=text))
    if response.categories_analysis is None:
        raise RuntimeError("Content Safety returned no category analysis")
    return [
        {
            "category": str(getattr(item.category, "value", item.category)),
            "severity": int(item.severity),
        }
        for item in response.categories_analysis
    ]

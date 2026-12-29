import json
import logging
import math
from typing import Any

import azure.functions as func

ALERT_THRESHOLD = 0.0
logger = logging.getLogger("phase2.alerts")
app = func.FunctionApp()


def parse_asa_json_lines(text: str) -> list[dict[str, Any]]:
    windows = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue

        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_number}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"Expected a JSON object on line {line_number}")

        category = row.get("category")
        window_end = row.get("WindowEnd")
        average = row.get("AvgMetricValue")
        if not isinstance(category, str) or not category:
            raise ValueError(f"Missing or invalid category on line {line_number}")
        if not isinstance(window_end, str) or not window_end:
            raise ValueError(f"Missing or invalid WindowEnd on line {line_number}")
        if isinstance(average, bool):
            raise ValueError(f"Missing or invalid AvgMetricValue on line {line_number}")
        try:
            average = float(average)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Missing or invalid AvgMetricValue on line {line_number}"
            ) from exc
        if not math.isfinite(average):
            raise ValueError(f"Non-finite AvgMetricValue on line {line_number}")

        windows.append({
            "category": category,
            "WindowEnd": window_end,
            "AvgMetricValue": average,
        })
    return windows


def process_asa_output(text: str, source_blob: str) -> dict[str, int]:
    windows = parse_asa_json_lines(text)
    alerts = 0

    for window in windows:
        category = window["category"]
        window_end = window["WindowEnd"]
        average = window["AvgMetricValue"]
        fields = {
            **window,
            "threshold": ALERT_THRESHOLD,
            "window_key": f"{category}|{window_end}",
            "source_blob": source_blob,
        }
        structured_fields = json.dumps(fields, sort_keys=True)

        if average < ALERT_THRESHOLD:
            logger.warning("LOW_SATISFACTION %s", structured_fields)
            alerts += 1
        else:
            logger.info("WINDOW_PROCESSED %s", structured_fields)

    return {"windows": len(windows), "alerts": alerts}


@app.blob_trigger(
    arg_name="myblob",
    path="streaming-sink/{name}",
    connection="SINK_STORAGE",
    source=func.BlobSource.EVENT_GRID,
)
def process_blob(myblob: func.InputStream) -> None:
    content = myblob.read()
    text = content.decode("utf-8-sig")
    result = process_asa_output(text, myblob.name)
    logger.info(
        "BLOB_PROCESSED %s",
        json.dumps({"source_blob": myblob.name, **result}, sort_keys=True),
    )
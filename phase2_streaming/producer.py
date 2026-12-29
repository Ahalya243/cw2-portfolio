"""Phase 2.1: asynchronous event producer for Azure Event Hubs (Track ODD).

Events are SIMULATED from the Kaggle electronics records. They are not a real
clickstream. Everything is deterministic from the seed.
"""
import argparse
import asyncio
import itertools
import json
import logging
import os
import random
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from azure.eventhub import EventData
from azure.eventhub.aio import EventHubProducerClient

ORIGIN = "SIMULATED: derived from Kaggle electronics records, not a real clickstream"
LAT_MEAN = {"view": 120, "cart": 180, "purchase": 250}   # simulated page latency (ms)
LAT_SD = {"view": 30, "cart": 40, "purchase": 60}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(),
              logging.FileHandler(Path(__file__).with_name("producer.log"))],
)
log = logging.getLogger("producer")


def iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def load_data():
    raw_dir = Path(__file__).resolve().parents[1] / "data" / "raw"
    csv_file = sorted(raw_dir.glob("*.csv"))[0]
    log.info("Reading source file: %s", csv_file.name)
    return pd.read_csv(csv_file)


def generate_events(df, rng):
    """Rule (documented, deterministic):
    - every record produces a 'view'
    - PurchaseIntent == 1 also produces a 'cart'
    - PurchaseIntent == 1 and CustomerSatisfaction >= 3 also produces a 'purchase'
    metric_value = (CustomerSatisfaction - 3) / 2, range [-1, 1].
    """
    for i, row in enumerate(df.itertuples(index=False), start=1):
        sat = int(row.CustomerSatisfaction)
        intent = int(row.PurchaseIntent)
        types = ["view"]
        if intent == 1:
            types.append("cart")
            if sat >= 3:
                types.append("purchase")
        for t in types:
            yield {
                "event_id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"cw2-odd-{i}-{t}")),
                "product_id": str(row.ProductID),
                "category": row.ProductCategory,
                "event_type": t,
                "metric_value": (sat - 3) / 2,
                "latency_ms": max(20, int(rng.gauss(LAT_MEAN[t], LAT_SD[t]))),
                "source_row_number": i,
            }


async def send_with_retry(producer, events, max_retries=5):
    """Send one batch. Retries with exponential backoff. Returns True if sent."""
    for attempt in range(1, max_retries + 1):
        try:
            batch = await producer.create_batch()
            for e in events:
                batch.add(EventData(json.dumps(e)))
            await producer.send_batch(batch)
            return True
        except Exception as ex:   # network, auth, throttling...
            wait = min(2 ** attempt, 30)
            log.warning("Send failed (attempt %d/%d): %s. Retrying in %ds",
                        attempt, max_retries, ex, wait)
            await asyncio.sleep(wait)
    return False


async def run(args):
    df = load_data()
    rng = random.Random(args.seed)
    events = generate_events(df, rng)
    replay_start = datetime.now(timezone.utc)
    log.info("Replay start time (UTC): %s | rate=%d/s | max_events=%d | seed=%d",
             iso(replay_start), args.rate, args.max_events, args.seed)

    producer = None
    if not args.dry_run:
        conn = os.environ["EVENTHUB_CONNECTION_STRING"]
        kwargs = {} if "EntityPath=" in conn else {"eventhub_name": os.environ["EVENTHUB_NAME"]}
        producer = EventHubProducerClient.from_connection_string(conn, **kwargs)

    sent = failed = index = 0
    loop = asyncio.get_running_loop()
    try:
        while sent + failed < args.max_events:
            tick = loop.time()
            take = min(args.rate, args.max_events - sent - failed)
            chunk = list(itertools.islice(events, take))
            if not chunk:
                break
            for e in chunk:
                # replay timestamp = recorded replay start + position / rate
                e["event_timestamp"] = iso(replay_start + timedelta(seconds=index / args.rate))
                e["replay_start_time"] = iso(replay_start)
                e["origin"] = ORIGIN
                index += 1

            if args.dry_run:
                if sent == 0:
                    for e in chunk[:3]:
                        print(json.dumps(e, indent=2))
                sent += len(chunk)
            elif await send_with_retry(producer, chunk):
                sent += len(chunk)
            else:
                failed += len(chunk)
                log.error("Gave up on a batch of %d events", len(chunk))

            log.info("sent=%d failed=%d", sent, failed)
            await asyncio.sleep(max(0, 1 - (loop.time() - tick)))   # keep the rate steady
    except asyncio.CancelledError:
        log.info("Shutdown requested, stopping cleanly")
    finally:
        if producer is not None:
            await producer.close()
        log.info("FINISHED: sent=%d failed=%d (dry_run=%s)", sent, failed, args.dry_run)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rate", type=int, default=10, help="events per second (5 to 20)")
    p.add_argument("--max-events", type=int, default=600)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true", help="print events, do not send")
    args = p.parse_args()
    if not 5 <= args.rate <= 20:
        p.error("--rate must be between 5 and 20")
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
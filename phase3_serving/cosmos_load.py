import os
from pathlib import Path
from typing import Any

import pandas as pd
from azure.cosmos import CosmosClient

from phase3_serving.data import build_silver


def cosmos_container():
    endpoint = os.environ["COSMOS_ENDPOINT"]
    key = os.environ["COSMOS_KEY"]
    database_name = os.getenv("COSMOS_DATABASE", "cw2serving")
    container_name = os.getenv("COSMOS_CONTAINER", "products")
    client = CosmosClient(endpoint, credential=key)
    container = client.get_database_client(database_name).get_container_client(
        container_name
    )
    return client, container


def make_documents(silver: pd.DataFrame, limit: int = 1000) -> list[dict[str, Any]]:
    documents = []
    for row in silver.head(limit).itertuples(index=False):
        if pd.isna(row.primary_metric) or pd.isna(row.secondary_metric):
            raise ValueError(
                f"Cannot upload product {row.product_id}: metric is missing"
            )
        if pd.isna(row.target_label):
            raise ValueError(
                f"Cannot upload product {row.product_id}: target_label is missing"
            )
        documents.append({
            "id": str(row.product_id),
            "product_id": str(row.product_id),
            "category": str(row.category),
            "primary_metric": float(row.primary_metric),
            "secondary_metric": float(row.secondary_metric),
            "target_label": int(row.target_label),
        })
    return documents


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    raw_files = sorted((project_root / "data" / "raw").glob("*.csv"))
    if len(raw_files) != 1:
        raise FileNotFoundError(
            f"Expected exactly one source CSV in data/raw, found {len(raw_files)}"
        )

    documents = make_documents(build_silver(raw_files[0]), limit=1000)
    client, container = cosmos_container()
    try:
        for document in documents:
            container.upsert_item(body=document)
    finally:
        client.close()

    print(f"Upserted {len(documents)} curated Cosmos DB documents.")
    print("Partition key: /product_id")


if __name__ == "__main__":
    main()

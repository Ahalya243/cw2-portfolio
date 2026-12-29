import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from azure.cosmos import CosmosClient

from phase3_serving.cosmos_load import make_documents
from phase3_serving.data import build_silver


def request_charge_collector(charges: list[float]):
    def collect(headers: Mapping[str, Any], body: Any) -> None:
        del body
        charge = headers.get("x-ms-request-charge")
        if charge is not None:
            charges.append(float(charge))

    return collect


def measure_ru(operation) -> tuple[float, Any]:
    charges: list[float] = []
    result = operation(request_charge_collector(charges))
    if not charges:
        raise RuntimeError("Cosmos DB response did not include request charge")
    return sum(charges), result


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    raw_files = sorted((project_root / "data" / "raw").glob("*.csv"))
    if len(raw_files) != 1:
        raise FileNotFoundError(
            f"Expected exactly one source CSV in data/raw, found {len(raw_files)}"
        )
    documents = make_documents(build_silver(raw_files[0]), limit=1000)
    sample = documents[0]

    endpoint = os.environ["COSMOS_ENDPOINT"]
    key = os.environ["COSMOS_KEY"]
    database_name = os.getenv("COSMOS_DATABASE", "cw2serving")
    container_name = os.getenv("COSMOS_CONTAINER", "products")
    client = CosmosClient(endpoint, credential=key)
    container = client.get_database_client(database_name).get_container_client(
        container_name
    )

    def point_read(response_hook):
        return container.read_item(
            item=sample["id"],
            partition_key=sample["product_id"],
            response_hook=response_hook,
        )

    def single_partition_query(response_hook):
        return list(container.query_items(
            query=(
                "SELECT TOP 1 c.id, c.category, c.secondary_metric "
                "FROM c WHERE c.product_id = @product_id"
            ),
            parameters=[{"name": "@product_id", "value": sample["product_id"]}],
            partition_key=sample["product_id"],
            enable_cross_partition_query=False,
            response_hook=response_hook,
        ))

    def cross_partition_query(response_hook):
        return list(container.query_items(
            query=(
                "SELECT TOP 100 c.id, c.product_id, c.secondary_metric "
                "FROM c WHERE c.secondary_metric <= @threshold"
            ),
            parameters=[{"name": "@threshold", "value": 2}],
            enable_cross_partition_query=True,
            max_item_count=100,
            response_hook=response_hook,
        ))

    try:
        point_ru, point_result = measure_ru(point_read)
        single_ru, single_result = measure_ru(single_partition_query)
        cross_ru, cross_result = measure_ru(cross_partition_query)
    finally:
        client.close()

    print("Operation,RequestChargeRU,ResultCount")
    print(f"Point read by id + partition key,{point_ru:.2f},1")
    print(
        "Projected single-partition query,"
        f"{single_ru:.2f},{len(single_result)}"
    )
    print(
        "Cross-partition query on secondary_metric,"
        f"{cross_ru:.2f},{len(cross_result)}"
    )
    if point_result["id"] != sample["id"]:
        raise RuntimeError("Point read returned a different document")


if __name__ == "__main__":
    main()

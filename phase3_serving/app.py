import os
from pathlib import Path

import pandas as pd
import streamlit as st


@st.cache_data
def load_exported_gold(path: str) -> pd.DataFrame:
    data_path = Path(path)
    if not data_path.is_file():
        raise FileNotFoundError(
            f"Gold Parquet export not found at {data_path}. "
            "Run `python phase3_serving\\export_data.py` first."
        )
    gold = pd.read_parquet(data_path)
    return gold.rename(columns={
        "avg_price": "primary_metric",
        "avg_satisfaction_1_to_5": "secondary_metric",
        "purchase_intent_rate": "target_label",
    })


@st.cache_data
def load_cosmos_products() -> pd.DataFrame:
    from azure.cosmos import CosmosClient

    endpoint = os.environ["COSMOS_ENDPOINT"]
    key = os.environ["COSMOS_KEY"]
    database_name = os.getenv("COSMOS_DATABASE", "cw2serving")
    container_name = os.getenv("COSMOS_CONTAINER", "products")
    client = CosmosClient(endpoint, credential=key)
    try:
        container = client.get_database_client(database_name).get_container_client(
            container_name
        )
        rows = list(container.query_items(
            query=(
                "SELECT c.product_id, c.category, c.primary_metric, "
                "c.secondary_metric, c.target_label FROM c"
            ),
            enable_cross_partition_query=True,
        ))
    finally:
        client.close()
    return pd.DataFrame(rows)


def load_products() -> tuple[pd.DataFrame, str]:
    endpoint = os.getenv("COSMOS_ENDPOINT")
    key = os.getenv("COSMOS_KEY")
    if bool(endpoint) != bool(key):
        raise RuntimeError(
            "Set both COSMOS_ENDPOINT and COSMOS_KEY, or unset both to use the "
            "local Gold Parquet export."
        )
    if endpoint and key:
        return load_cosmos_products(), "Cosmos DB"

    project_root = Path(__file__).resolve().parents[1]
    export_path = os.getenv(
        "GOLD_EXPORT_PATH",
        str(project_root / "data" / "exports" / "gold_product_export.parquet"),
    )
    return load_exported_gold(export_path), "Gold product Parquet"


st.set_page_config(page_title="Consumer Electronics Sales", layout="wide")
st.title("Consumer Electronics Sales Dashboard")
st.caption(
    "Satisfaction is measured from 1 to 5. Product price is in the dataset's "
    "published currency; the source does not specify a currency code."
)

products, data_source = load_products()
required = {
    "product_id",
    "category",
    "primary_metric",
    "secondary_metric",
    "target_label",
}
missing = required.difference(products.columns)
if missing:
    raise ValueError(f"Data source is missing required columns: {sorted(missing)}")
st.caption(f"Data source: {data_source} · Records loaded: {len(products):,}")

categories = ["All categories", *sorted(products["category"].dropna().unique())]
selected_category = st.selectbox("Category", categories)
filtered = products
if selected_category != "All categories":
    filtered = products.loc[products["category"] == selected_category]

distribution = (
    filtered.groupby("secondary_metric")
    .size()
    .rename("records")
    .rename_axis("Customer satisfaction (1–5)")
    .to_frame()
)
st.subheader("Customer satisfaction distribution")
st.bar_chart(distribution)

st.subheader("10 lowest-rated products")
lowest = filtered.assign(
    _product_id_order=pd.to_numeric(filtered["product_id"], errors="coerce")
).sort_values(
    ["secondary_metric", "_product_id_order", "product_id"],
    kind="stable",
    na_position="last",
).head(10)
lowest = lowest.rename(columns={
    "product_id": "Product ID",
    "category": "Category",
    "primary_metric": "Average product price (dataset currency)",
    "secondary_metric": "Customer satisfaction (1–5)",
    "target_label": "Purchase-intent rate (0–1)",
})
st.dataframe(
    lowest[[
        "Product ID",
        "Category",
        "Average product price (dataset currency)",
        "Customer satisfaction (1–5)",
        "Purchase-intent rate (0–1)",
    ]],
    hide_index=True,
    use_container_width=True,
)
st.caption(
    "Ties are ordered by numeric Product ID ascending, then Product ID text."
)

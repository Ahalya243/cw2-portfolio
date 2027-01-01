# 6DATA006W.1 Big Data Analytics: Coursework 2

**Student ID:** [21205389]
**Terminal digit (D0):** 9
**Allocated track:** ODD (Consumer Electronics Sales & Purchase Intention)

## 1. Source dataset
- **Name:** Predict Consumer Electronics Sales Dataset
- **Publisher:** rabieelkharoua (Kaggle)
- **URL:** https://www.kaggle.com/datasets/rabieelkharoua/consumer-electronics-sales-dataset
- **Date accessed:** 21 December 2026
- **File name:** consumer_electronics_sales_data.csv
- **Row count:** 9,000 data rows (plus a header row)
- **Columns:** ProductID, ProductCategory, ProductBrand, ProductPrice, CustomerAge, CustomerGender, PurchaseFrequency, CustomerSatisfaction, PurchaseIntent
- - **Licence:** [CC BY 4.0 (Creative Commons Attribution 4.0 International)](https://creativecommons.org/licenses/by/4.0/). Attribution: dataset by rabieelkharoua on Kaggle, used here unmodified in `data/raw/` and only transformed in the Bronze/Silver/Gold layers.
- The original file is kept unchanged in `data/raw/`.

## 2. Derived and synthetic data (not original Kaggle values)
- `source_row_number`: one-based data-row position assigned while parsing the original CSV in file order.
- `record_id`: built from the source file name and `source_row_number`.
- `event_timestamp`: **generated**. The dataset has no timestamps, so source row 1 is assigned the fixed start time (2026-01-01 00:00:00), with each following source row 5 minutes later. Flagged by `event_timestamp_is_simulated`.
- `summary_context`: **generated** from native fields (brand, category, price, satisfaction). Flagged by `summary_context_is_generated`.
- Streaming events (Phase 2) are **simulated**, not an original clickstream.

## 3. Setup instructions
1. Install Python, Java 17 and Git.
2. `py -m venv .venv`, then activate it and run `pip install -r requirements.txt`.
3. Download the dataset from the URL above into `data/raw/`.
4. Set `AZURE_STORAGE_KEY` as an environment variable (never commit it).
5. Run the scripts in each `phaseX_` folder in order.

## 4. Video demonstration
["https://universityofwestminster-my.sharepoint.com/:v:/r/personal/w2120538_westminster_ac_uk/_layouts/15/stream.aspx?id=%2Fpersonal%2Fw2120538_westminster_ac_uk%2FDocuments%2Fw2120538_video%20demonstration.mp4&share=cQoCw6nAnW-fS7JWhS65hrViEgUDieg3nHS3Wep--DXePgKY5A&nav=eyJyZWZlcnJhbEluZm8iOnsicmVmZXJyYWxBcHAiOiJPbmVEcml2ZUZvckJ1c2luZXNzIiwicmVmZXJyYWxBcHBQbGF0Zm9ybSI6IldlYiIsInJlZmVycmFsTW9kZSI6InZpZXciLCJyZWZlcnJhbFZpZXciOiJNeUZpbGVzTGlua0NvcHkifX0"]

## 5. Phase 2 Function logic tests
From the project root, activate the Python 3.11 environment and run:

```powershell
python -m pip install -r phase2_streaming\function_app\requirements.txt
Push-Location phase2_streaming\function_app
python test_alerts.py
Pop-Location
```

These local tests do not connect to Azure or require storage credentials.

## 6. Phase 3 Serving

Install the Phase 3 dependencies and create deterministic Silver CSV and Gold
Parquet exports from the unchanged source file:

```powershell
python -m pip install -r phase3_serving\requirements.txt
python -m phase3_serving.export_data
```

The exports are written under `data/exports/`. They contain a 9,000-row Silver
CSV and a product-level Gold Parquet export (9,000 rows) when the source CSV is
intact. Generated `event_timestamp` values are labelled simulated, and
`summary_context` values are labelled generated.

### Cosmos DB

Create a Cosmos DB for NoSQL account in Serverless mode, then create database
`cw2serving` and container `products` with partition key `/product_id`. Set
`COSMOS_ENDPOINT` and `COSMOS_KEY` in the local environment, then run:

```powershell
python -m phase3_serving.cosmos_load
python -m phase3_serving.cosmos_ru_benchmark
```

The loader upserts the first 1,000 source-ordered products. The benchmark prints
SDK-reported request charges for a point read, a partition-scoped projection,
and a cross-partition satisfaction query. Never put Cosmos credentials in code
or screenshots.

### Azure Data Explorer

Create the free cluster and a database, ingest
`data/exports/silver_export.csv` into a table named `SilverSales`, mapping CSV
columns by header name and assigning datetime, numeric, boolean, and string
types appropriately. One suitable table schema is:

```kusto
.create table SilverSales (
    source_row_number:long, ProductID:string, ProductCategory:string,
    ProductBrand:string, ProductPrice:real, CustomerAge:long,
    CustomerGender:long, PurchaseFrequency:long, CustomerSatisfaction:long,
    PurchaseIntent:long, source_file:string, record_id:string,
    product_id:string, category:string, primary_metric:real,
    secondary_metric:real, target_label:long, event_timestamp:string,
    event_timestamp_is_simulated:bool, summary_context:string,
    summary_context_is_generated:bool
)
```

Confirm the imported count is 9,000. Run the three query files in
`phase3_serving/kql/`; `summary_context` is generated text and
`event_timestamp` is simulated. The `has_any` search checks whole indexed terms,
not arbitrary substrings.

### Streamlit

With Cosmos credentials set, the dashboard reads the Cosmos `products`
container. Otherwise, it reads `data/exports/gold_product_export.parquet` as a
local fallback:

```powershell
python -m streamlit run phase3_serving\app.py
```

The dashboard offers a category filter, satisfaction distribution (1 to 5),
and the 10 lowest-rated products, with ties ordered by numeric product ID.

## 7. Phase 4 MLOps and AI

### Local setup and validation

Use Python 3.11 from the project root:

```powershell
python -m pip install -r phase4_mlops\requirements-ci.txt
python -m phase4_mlops.data_prep
python -m pytest phase4_mlops\tests -q
ruff check phase4_mlops
```

The split is written to `data/exports/phase4/`. It uses seed 42 to create a
stratified 80/20 holdout by whole `ProductID` groups; the unique IDs mean no
product can appear in both sets. `ProductID` is excluded from both model CSVs.
The source has 9,000 rows, 9,000 unique product IDs, and no missing values in
the selected features or target. Its `PurchaseIntent` counts are 3,902 zeros
and 5,098 ones. Review `split_report.json` for the actual training/validation
class counts before submission.

### Azure Machine Learning AutoML

Install the cloud SDK dependencies with
`python -m pip install -r phase4_mlops\requirements.txt`, sign in with
`az login`, and create an Azure ML workspace and a small compute cluster in a
region allowed by your subscription policy. Set these values in the PowerShell
session you will use to submit the job:

```powershell
$env:AZURE_SUBSCRIPTION_ID = "<subscription-id>"
$env:AZURE_RESOURCE_GROUP = "<resource-group>"
$env:AZURE_ML_WORKSPACE = "<workspace-name>"
$env:AZURE_ML_COMPUTE = "<compute-cluster-name>"
```

Prepare the data, then submit:

```powershell
python -m phase4_mlops.data_prep
python -m phase4_mlops.automl_submit
```

The job explicitly supplies the held-out validation MLTable, targets
`PurchaseIntent`, optimizes `AUC_weighted`, enables model explainability, and
has a 15-minute overall timeout. In Azure ML Studio, record the champion model,
ROC-AUC, F1, confusion matrix, and feature importance. Explain that the split
is group-aware and stratified, and report the native class counts rather than
claiming the data is balanced. Stop/delete the compute and workspace after
capturing evidence.

### Microsoft Foundry summary and Content Safety

Create a lightweight model deployment in Microsoft Foundry and a Content
Safety resource in regions available to your subscription. Use the Foundry
OpenAI-compatible `/openai/v1/` endpoint and deployment name. Set
`FOUNDRY_OPENAI_ENDPOINT`, `FOUNDRY_OPENAI_API_KEY`,
`FOUNDRY_MODEL_DEPLOYMENT`, `CONTENT_SAFETY_ENDPOINT`, and
`CONTENT_SAFETY_KEY` as environment variables; never put keys in source code
or commit them.

Run the grounded 10-record summary:

```powershell
python -m phase4_mlops.llm_inference --category Smartphones
```

The script builds facts from the original CSV, checks the serialized input and
model response with Content Safety, and validates the response against
`summary.schema.json` and the supplied evidence-field allowlist. The validated
result is saved at `phase4_mlops/outputs/summary.json`. The prompt instructs
the model not to invent reviews, measurements, causes, or unsupported facts.

For a separate benign/adversarial Content Safety evaluation, create the
git-ignored local file `phase4_mlops/safety_cases.local.json`. It must contain
eight approved test cases: one benign and one adversarial case for each of
`Hate`, `Violence`, `Sexual`, and `SelfHarm`. Each object has `id`, `category`,
`test_type`, `expected_blocked` (boolean), and `text`. Use instructor-approved
test prompts; the local file is ignored by Git so test text is not committed.
Run:

```powershell
python -m phase4_mlops.content_safety_eval
```

The results CSV records expected/actual decisions and category severities
without copying the prompts into the results file. Capture the results and
the corresponding Content Safety evidence in Azure.

### CI

`.github/workflows/evaluate.yml` runs Ruff and the offline tests on pushes and
pull requests. The tests use a saved response fixture and do not call Azure or
require secrets. To run the same checks locally:

```powershell
ruff check phase4_mlops
python -m pytest phase4_mlops\tests -q
```

Push the workflow to GitHub and capture a green Actions run for the report.

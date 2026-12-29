import os
from pathlib import Path


def _required_environment_value(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Required environment variable {name} is not set")
    return value


def main() -> None:
    from azure.ai.ml import Input, MLClient, automl
    from azure.ai.ml.constants import AssetTypes
    from azure.identity import DefaultAzureCredential

    project_root = Path(__file__).resolve().parents[1]
    training_path = (
        project_root / "data" / "exports" / "phase4" / "training_mltable"
    )
    validation_path = (
        project_root / "data" / "exports" / "phase4" / "validation_mltable"
    )
    for path in (training_path / "MLTable", validation_path / "MLTable"):
        if not path.is_file():
            raise FileNotFoundError(
                "AutoML split files are missing. Run "
                "`python -m phase4_mlops.data_prep` first."
            )

    client = MLClient(
        DefaultAzureCredential(),
        subscription_id=_required_environment_value("AZURE_SUBSCRIPTION_ID"),
        resource_group_name=_required_environment_value("AZURE_RESOURCE_GROUP"),
        workspace_name=_required_environment_value("AZURE_ML_WORKSPACE"),
    )
    job = automl.classification(
        compute=_required_environment_value("AZURE_ML_COMPUTE"),
        experiment_name="phase4-purchase-intent",
        training_data=Input(
            type=AssetTypes.MLTABLE,
            path=str(training_path),
        ),
        validation_data=Input(
            type=AssetTypes.MLTABLE,
            path=str(validation_path),
        ),
        target_column_name="PurchaseIntent",
        primary_metric="AUC_weighted",
        enable_model_explainability=True,
        tags={
            "split_method": "seeded_stratified_group_holdout",
            "split_seed": "42",
            "source_rows": "9000",
        },
    )
    job.set_limits(
        timeout_minutes=15,
        trial_timeout_minutes=15,
        max_trials=10,
        max_concurrent_trials=1,
        max_cores_per_trial=1,
        enable_early_termination=True,
    )
    submitted = client.jobs.create_or_update(job)
    print(f"Submitted AutoML job: {submitted.name}")
    print("Open this job in Azure ML Studio to review metrics and explanations.")


if __name__ == "__main__":
    main()

```python
#!/usr/bin/env python3
"""
Production MLflow Deployment Script
-----------------------------------

Purpose
-------
This script runs in the PROD environment and:

1. Reads exported model artifacts generated from the STAGE environment
   and downloaded from Azure DevOps artifacts.

2. Creates a NEW MLflow run in the PROD Databricks workspace.

3. Uploads:
    - MLflow model artifacts
    - Spark ML pipeline artifacts
    - Encoding CSV files
    - Deployment manifest

4. Uses timestamped run names so weekly deployments are fully traceable.

5. Preserves ALL historical deployment runs.

Expected Azure DevOps Artifact Structure
----------------------------------------

stage_model_artifact/
├── encodings/
│   └── bmi_band_encoding.csv
├── manifest.json
└── model/
    ├── model/
    │   └── MLmodel
    ├── conda.yaml
    ├── python_env.yaml
    ├── requirements.txt
    └── sparkml/
        ├── metadata/
        └── stages/

Final MLflow Artifact Structure
-------------------------------

model/
├── MLmodel
├── conda.yaml
├── python_env.yaml
├── requirements.txt
├── sparkml/
│   ├── metadata/
│   └── stages/

model_artifacts/
└── bmi_band_encoding.csv

deployment_metadata/
└── manifest.json

Usage
-----

python deploy_to_production.py \
    --artifact-dir stage_model_artifact \
    --config-file config/config.json \
    --env prod
"""

import os
import sys
import json
import argparse
from datetime import datetime

import mlflow
from mlflow.tracking import MlflowClient


# ---------------------------------------------------------
# LOAD CONFIG
# ---------------------------------------------------------
def load_config(config_file: str, env: str) -> dict:

    if not os.path.exists(config_file):
        raise FileNotFoundError(
            f"Config file not found: {config_file}"
        )

    with open(config_file, "r") as f:
        config = json.load(f)

    if env not in config:
        raise ValueError(
            f"Environment '{env}' not found in config"
        )

    return config[env]


# ---------------------------------------------------------
# VALIDATE ARTIFACT STRUCTURE
# ---------------------------------------------------------
def validate_artifact_structure(artifact_dir: str):

    required_paths = [
        os.path.join(artifact_dir, "model"),
        os.path.join(artifact_dir, "model", "model"),
        os.path.join(artifact_dir, "encodings"),
    ]

    for path in required_paths:

        if not os.path.exists(path):

            raise FileNotFoundError(
                f"Required artifact path missing: {path}"
            )

    print("✓ Artifact structure validation passed")


# ---------------------------------------------------------
# GENERATE RUN NAME
# ---------------------------------------------------------
def generate_run_name() -> str:

    timestamp = datetime.now().strftime(
        "%Y_%m_%d_%H_%M_%S"
    )

    return f"Prod_registration_{timestamp}"


# ---------------------------------------------------------
# CREATE PRODUCTION RUN
# ---------------------------------------------------------
def create_production_run(
    artifact_dir: str,
    config: dict,
) -> str:

    print("Connecting to Databricks MLflow...")

    mlflow.set_tracking_uri("databricks")

    client = MlflowClient()

    experiment_name = config.get("experiment_name")

    if not experiment_name:

        raise ValueError(
            "experiment_name missing from config"
        )

    print(f"Experiment Name: {experiment_name}")

    # -----------------------------------------------------
    # FIND OR CREATE EXPERIMENT
    # -----------------------------------------------------
    experiment = client.get_experiment_by_name(
        experiment_name
    )

    if experiment is None:

        print(
            f"Experiment not found. "
            f"Creating: {experiment_name}"
        )

        experiment_id = client.create_experiment(
            experiment_name
        )

        experiment = client.get_experiment(
            experiment_id
        )

    experiment_id = experiment.experiment_id

    print(f"Experiment ID: {experiment_id}")

    # -----------------------------------------------------
    # PATHS
    # -----------------------------------------------------

    # Root exported model folder
    model_root_dir = os.path.join(
        artifact_dir,
        "model"
    )

    # Actual MLflow model directory
    inner_model_dir = os.path.join(
        model_root_dir,
        "model"
    )

    # Spark ML directory
    sparkml_dir = os.path.join(
        model_root_dir,
        "sparkml"
    )

    # Encoding CSV directory
    encodings_dir = os.path.join(
        artifact_dir,
        "encodings"
    )

    # Manifest
    manifest_path = os.path.join(
        artifact_dir,
        "manifest.json"
    )

    # -----------------------------------------------------
    # RUN NAME
    # -----------------------------------------------------
    run_name = generate_run_name()

    print(f"Run Name: {run_name}")

    # -----------------------------------------------------
    # START RUN
    # -----------------------------------------------------
    with mlflow.start_run(
        experiment_id=experiment_id,
        run_name=run_name,
    ) as run:

        run_id = run.info.run_id

        print(f"Created PROD run: {run_id}")

        # -------------------------------------------------
        # TAGS
        # -------------------------------------------------
        mlflow.set_tag(
            "deployment_environment",
            "prod"
        )

        mlflow.set_tag(
            "deployment_type",
            "weekly_model_promotion"
        )

        mlflow.set_tag(
            "deployment_source",
            "azure_devops_artifacts"
        )

        mlflow.set_tag(
            "is_production_deployment",
            "true"
        )

        mlflow.set_tag(
            "run_origin",
            "deploy_to_production.py"
        )

        # -------------------------------------------------
        # LOAD MANIFEST
        # -------------------------------------------------
        if os.path.exists(manifest_path):

            print("Loading manifest.json")

            with open(manifest_path, "r") as f:
                manifest = json.load(f)

            source_run_id = manifest.get("run_id")

            source_experiment = manifest.get(
                "experiment_name"
            )

            source_environment = manifest.get(
                "environment"
            )

            if source_run_id:

                mlflow.set_tag(
                    "source_stage_run_id",
                    source_run_id
                )

            if source_experiment:

                mlflow.set_tag(
                    "source_stage_experiment",
                    source_experiment
                )

            if source_environment:

                mlflow.set_tag(
                    "source_environment",
                    source_environment
                )

        # -------------------------------------------------
        # LOG CORE MODEL
        # -------------------------------------------------
        print("Uploading core MLflow model...")

        mlflow.log_artifacts(
            local_dir=inner_model_dir,
            artifact_path="model"
        )

        print("✓ Core MLflow model uploaded")

        # -------------------------------------------------
        # LOG ENVIRONMENT FILES
        # -------------------------------------------------
        print("Uploading environment files...")

        extra_model_files = [
            "conda.yaml",
            "python_env.yaml",
            "requirements.txt"
        ]

        for file_name in extra_model_files:

            file_path = os.path.join(
                model_root_dir,
                file_name
            )

            if os.path.exists(file_path):

                mlflow.log_artifact(
                    local_path=file_path,
                    artifact_path="model"
                )

                print(f"Uploaded: {file_name}")

        print("✓ Environment files uploaded")

        # -------------------------------------------------
        # LOG SPARK ML PIPELINE
        # -------------------------------------------------
        if os.path.exists(sparkml_dir):

            print("Uploading SparkML artifacts...")

            mlflow.log_artifacts(
                local_dir=sparkml_dir,
                artifact_path="model/sparkml"
            )

            print("✓ SparkML artifacts uploaded")

        # -------------------------------------------------
        # LOG ENCODING FILES
        # -------------------------------------------------
        print("Uploading encoding CSV files...")

        mlflow.log_artifacts(
            local_dir=encodings_dir,
            artifact_path="model_artifacts"
        )

        print("✓ Encoding CSV files uploaded")

        # -------------------------------------------------
        # LOG MANIFEST
        # -------------------------------------------------
        if os.path.exists(manifest_path):

            print("Uploading deployment manifest...")

            mlflow.log_artifact(
                local_path=manifest_path,
                artifact_path="deployment_metadata"
            )

            print("✓ Manifest uploaded")

        # -------------------------------------------------
        # COMPLETE
        # -------------------------------------------------
        print("\n===================================")
        print("PRODUCTION DEPLOYMENT COMPLETE")
        print("===================================")

        print(f"Run ID: {run_id}")
        print(f"Run Name: {run_name}")
        print(f"Experiment: {experiment_name}")

        return run_id


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------
def main():

    parser = argparse.ArgumentParser(
        description="Deploy MLflow artifacts to PROD"
    )

    parser.add_argument(
        "--artifact-dir",
        type=str,
        required=True,
        help="Path to Azure DevOps artifact directory"
    )

    parser.add_argument(
        "--config-file",
        type=str,
        default="config/config.json",
        help="Path to config file"
    )

    parser.add_argument(
        "--env",
        type=str,
        default="prod",
        help="Environment name"
    )

    args = parser.parse_args()

    try:

        print("\n===================================")
        print("STARTING PROD DEPLOYMENT")
        print("===================================\n")

        # -------------------------------------------------
        # LOAD CONFIG
        # -------------------------------------------------
        config = load_config(
            args.config_file,
            args.env
        )

        print(
            f"Loaded configuration for "
            f"environment: {args.env}"
        )

        # -------------------------------------------------
        # VALIDATE ARTIFACT DIRECTORY
        # -------------------------------------------------
        if not os.path.exists(args.artifact_dir):

            raise FileNotFoundError(
                f"Artifact directory not found: "
                f"{args.artifact_dir}"
            )

        validate_artifact_structure(
            args.artifact_dir
        )

        # -------------------------------------------------
        # CREATE PROD RUN
        # -------------------------------------------------
        prod_run_id = create_production_run(
            artifact_dir=args.artifact_dir,
            config=config,
        )

        # -------------------------------------------------
        # SUCCESS OUTPUT
        # -------------------------------------------------
        print("\n===================================")
        print("SUCCESS")
        print("===================================")

        print(f"PROD_RUN_ID={prod_run_id}")

        sys.exit(0)

    except Exception as e:

        print("\n===================================")
        print("DEPLOYMENT FAILED")
        print("===================================")

        print(f"ERROR: {str(e)}")

        sys.exit(1)


# ---------------------------------------------------------
# ENTRYPOINT
# ---------------------------------------------------------
if __name__ == "__main__":
    main()
```

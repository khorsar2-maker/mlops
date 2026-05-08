# export_latest_model_from_stage.py

import os
import json
import mlflow
from mlflow.tracking import MlflowClient


# ---------------------------------------------------------
# LOAD CONFIG
# ---------------------------------------------------------
def load_config(environment=None):
    """
    Load configuration from config/config.json
    based on the requested environment.
    """

    if environment is None:
        environment = os.getenv("ENVIRONMENT", "main").lower()

    current_dir = os.path.dirname(os.path.abspath(__file__))

    # Go up 3 levels to project root
    project_root = os.path.dirname(
        os.path.dirname(
            os.path.dirname(current_dir)
        )
    )

    config_path = os.path.join(
        project_root,
        "config",
        "config.json"
    )

    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"Config file not found at: {config_path}"
        )

    with open(config_path, "r") as f:
        config = json.load(f)

    if environment not in config:
        raise ValueError(
            f"Environment '{environment}' "
            f"not found in config.json. "
            f"Available: {list(config.keys())}"
        )

    return config[environment]


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------
def main():

    # -----------------------------------------------------
    # LOAD ENV CONFIG
    # -----------------------------------------------------
    env_name = os.getenv("ENVIRONMENT", "main").lower()

    config = load_config(env_name)

    print(f"Loaded configuration for environment: {env_name}")

    # -----------------------------------------------------
    # CONFIGURE MLFLOW
    # -----------------------------------------------------
    mlflow.set_tracking_uri("databricks")

    client = MlflowClient()

    EXP_NAME = config.get("experiment_name")
    ARTIFACT_PATH = config.get("artifact_path")

    # Local export directory
    EXPORT_PATH = "exported_model"

    print(f"Experiment Name: {EXP_NAME}")
    print(f"Artifact Path: {ARTIFACT_PATH}")
    print(f"Export Path: {EXPORT_PATH}")

    # -----------------------------------------------------
    # FIND EXPERIMENT
    # -----------------------------------------------------
    experiment = mlflow.get_experiment_by_name(EXP_NAME)

    if experiment is None:
        raise ValueError(
            f"Experiment '{EXP_NAME}' not found"
        )

    print(
        f"Found experiment: "
        f"{experiment.name}"
    )

    # -----------------------------------------------------
    # GET LATEST RUN
    # -----------------------------------------------------
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="tags.is_model_training_run = 'true'",
        order_by=["start_time DESC"],
        max_results=1,
    )

    if not runs:
        raise RuntimeError(
            "No runs found in experiment"
        )

    latest_run = runs[0]

    run_id = latest_run.info.run_id

    print(f"Latest run ID: {run_id}")

    # -----------------------------------------------------
    # LIST ARTIFACTS FROM LATEST RUN
    # -----------------------------------------------------
    try:

        artifacts = client.list_artifacts(run_id)

    except Exception as err:

        err_name = type(err).__name__
        msg = str(err)

        print(
            f"Error listing artifacts for run "
            f"{run_id}: {err_name}: {msg}"
        )

        host = os.environ.get(
            "DATABRICKS_HOST",
            "<missing>"
        )

        client_id = os.environ.get(
            "DATABRICKS_CLIENT_ID",
            "<missing>"
        )

        print("---- Diagnostic help ----")
        print(f"Databricks host: {host}")
        print(f"Databricks client_id: {client_id}")

        print(
            "Verify service principal permissions "
            "for MLflow experiment and DBFS access."
        )

        print("---- end diagnostic ----")

        raise

    # -----------------------------------------------------
    # FIND MODEL + ENCODING FILES
    # -----------------------------------------------------
    model_uri = None
    encoding_artifacts = []

    for artifact in artifacts:

        artifact_path = artifact.path
        lower_path = artifact_path.lower()

        print(f"Found artifact: {artifact_path}")

        # ---------------------------------------------
        # DETECT MODEL
        # ---------------------------------------------
        if (
            artifact_path.startswith("final_model_")
            or artifact_path == "model"
            or lower_path.endswith("mlmodel")
            or "model" in lower_path
        ):

            # Prefer top-level model directory
            if artifact_path == "model":

                model_uri = (
                    f"runs:/{run_id}/model"
                )

            else:

                model_uri = (
                    f"runs:/{run_id}/{artifact_path}"
                )

        # ---------------------------------------------
        # DETECT ENCODING CSV FILES
        # ---------------------------------------------
        if (
            lower_path.endswith(".csv")
            or "encoding" in lower_path
        ):

            encoding_artifacts.append(
                artifact_path
            )

    # -----------------------------------------------------
    # VALIDATE MODEL FOUND
    # -----------------------------------------------------
    if not model_uri:
        raise RuntimeError(
            f"No model artifact found "
            f"in latest run: {run_id}"
        )

    print(f"Model URI: {model_uri}")

    print(
        f"Found {len(encoding_artifacts)} "
        f"encoding artifact(s)"
    )

    # -----------------------------------------------------
    # CREATE EXPORT DIRECTORY
    # -----------------------------------------------------
    os.makedirs(EXPORT_PATH, exist_ok=True)

    # -----------------------------------------------------
    # DOWNLOAD MODEL
    # -----------------------------------------------------
    print(
        "⬇ Downloading model "
        "from latest run..."
    )

    model_local_path = (
        mlflow.artifacts.download_artifacts(
            artifact_uri=model_uri,
            dst_path=EXPORT_PATH
        )
    )

    print(
        f"Model downloaded to: "
        f"{model_local_path}"
    )

    # -----------------------------------------------------
    # DOWNLOAD ENCODING FILES
    # -----------------------------------------------------
    downloaded_encodings = []

    if encoding_artifacts:

        encoding_export_dir = os.path.join(
            EXPORT_PATH,
            "encodings"
        )

        os.makedirs(
            encoding_export_dir,
            exist_ok=True
        )

        print(
            f"⬇ Downloading "
            f"{len(encoding_artifacts)} "
            f"encoding file(s)..."
        )

        for artifact_path in encoding_artifacts:

            try:

                encoding_uri = (
                    f"runs:/{run_id}/{artifact_path}"
                )

                local_encoding_path = (
                    mlflow.artifacts.download_artifacts(
                        artifact_uri=encoding_uri,
                        dst_path=encoding_export_dir
                    )
                )

                downloaded_encodings.append(
                    local_encoding_path
                )

                print(
                    f"Downloaded encoding: "
                    f"{local_encoding_path}"
                )

            except Exception as err:

                print(
                    f"Failed to download "
                    f"encoding artifact "
                    f"{artifact_path}: {err}"
                )

    else:

        print(
            "No encoding CSV files found "
            "in latest run"
        )

    # -----------------------------------------------------
    # WRITE MANIFEST
    # -----------------------------------------------------
    manifest = {
        "environment": env_name,
        "run_id": run_id,
        "experiment_name": EXP_NAME,
        "model_uri": model_uri,
        "encoding_files": downloaded_encodings,
    }

    manifest_path = os.path.join(
        EXPORT_PATH,
        "manifest.json"
    )

    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"Manifest written to: {manifest_path}")

    # -----------------------------------------------------
    # SUMMARY
    # -----------------------------------------------------
    print("\n===================================")
    print("EXPORT COMPLETE")
    print("===================================")

    print(f"Run ID: {run_id}")

    print(f"Model Path: {model_local_path}")

    if downloaded_encodings:

        print("Encoding Files:")

        for path in downloaded_encodings:
            print(f"  - {path}")

    else:

        print("Encoding Files: none")

    print(f"Export Directory: {EXPORT_PATH}")


# ---------------------------------------------------------
# ENTRYPOINT
# ---------------------------------------------------------
if __name__ == "__main__":
    main()
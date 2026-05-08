import os
import json
import mlflow
from mlflow.tracking import MlflowClient


# ---------------------------------------------------------
# LOAD CONFIG
# ---------------------------------------------------------
def load_config(environment=None):

    if environment is None:
        environment = os.getenv("ENVIRONMENT", "main").lower()

    current_dir = os.path.dirname(os.path.abspath(__file__))

    project_root = os.path.dirname(
        os.path.dirname(
            os.path.dirname(current_dir)
        )
    )

    config_path = os.path.join(project_root, "config", "config.json")

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        config = json.load(f)

    if environment not in config:
        raise ValueError(f"Unknown environment: {environment}")

    return config[environment]


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------
def main():

    env_name = os.getenv("ENVIRONMENT", "main").lower()
    config = load_config(env_name)

    print(f"Loaded configuration for environment: {env_name}")

    mlflow.set_tracking_uri("databricks")
    client = MlflowClient()

    EXP_NAME = config.get("experiment_name")
    EXPORT_PATH = "exported_model"

    print(f"Experiment Name: {EXP_NAME}")
    print(f"Export Path: {EXPORT_PATH}")

    # -----------------------------------------------------
    # FIND EXPERIMENT
    # -----------------------------------------------------
    experiment = mlflow.get_experiment_by_name(EXP_NAME)

    if experiment is None:
        raise ValueError(f"Experiment not found: {EXP_NAME}")

    print(f"Found experiment: {experiment.name}")

    # -----------------------------------------------------
    # GET LATEST TRAINING RUN
    # -----------------------------------------------------
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="tags.is_model_training_run = 'true'",
        order_by=["start_time DESC"],
        max_results=1,
    )

    if not runs:
        raise RuntimeError("No training runs found")

    run_id = runs[0].info.run_id

    print(f"Latest run ID: {run_id}")

    # -----------------------------------------------------
    # MODEL URI (SIMPLE & CORRECT)
    # -----------------------------------------------------
    model_uri = f"runs:/{run_id}/model"

    print(f"Model URI: {model_uri}")

    # -----------------------------------------------------
    # DOWNLOAD MODEL
    # -----------------------------------------------------
    os.makedirs(EXPORT_PATH, exist_ok=True)

    print("⬇ Downloading model...")

    model_local_path = mlflow.artifacts.download_artifacts(
        artifact_uri=model_uri,
        dst_path=os.path.join(EXPORT_PATH, "model")
    )

    print(f"Model downloaded to: {model_local_path}")

    # -----------------------------------------------------
    # DOWNLOAD ENCODING FILES
    # -----------------------------------------------------
    downloaded_encodings = []

    encoding_dir = os.path.join(EXPORT_PATH, "encodings")
    os.makedirs(encoding_dir, exist_ok=True)

    try:
        sub_artifacts = client.list_artifacts(run_id, "model_artifacts")

        for sub in sub_artifacts:

            print(f"Found encoding artifact: {sub.path}")

            if sub.path.endswith(".csv"):

                encoding_uri = f"runs:/{run_id}/{sub.path}"

                local_path = mlflow.artifacts.download_artifacts(
                    artifact_uri=encoding_uri,
                    dst_path=encoding_dir
                )

                downloaded_encodings.append(local_path)

                print(f"Downloaded encoding: {local_path}")

    except Exception as e:
        print(f"Warning: encoding download failed: {e}")

    # -----------------------------------------------------
    # WRITE MANIFEST
    # -----------------------------------------------------
    manifest = {
        "environment": env_name,
        "run_id": run_id,
        "experiment_name": EXP_NAME,
        "model_uri": model_uri,
        "model_path": model_local_path,
        "encoding_files": downloaded_encodings,
    }

    manifest_path = os.path.join(EXPORT_PATH, "manifest.json")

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
    print(f"Encoding Files: {downloaded_encodings}")
    print(f"Export Directory: {EXPORT_PATH}")


# ---------------------------------------------------------
# ENTRYPOINT
# ---------------------------------------------------------
if __name__ == "__main__":
    main()
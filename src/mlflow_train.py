
import json
import os

import joblib
import mlflow
import mlflow.sklearn
import numpy as np

from mlflow.models import infer_signature
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from src.pipeline import get_data

MODEL_PATH = "models/best_model.joblib"
CONFIG_PATH = "models/best_model_config.json"
EXPERIMENT_NAME = "Telco-Churn-Day9"
REGISTERED_MODEL_NAME = "TelcoChurnBestModel"


def main():
    # 1. Load the existing data split
    X_train, X_test, y_train, y_test = get_data()

    # 2. Load the saved model and its configuration
    model = joblib.load(MODEL_PATH)

    with open(CONFIG_PATH) as f:
        config = json.load(f)

    threshold = float(config["threshold"])

    # 3. Configure local MLflow tracking and registry
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)

    # 4. Generate predictions on the held-out test set
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    # 5. Calculate evaluation metrics
    metrics = {
        "test_pr_auc": average_precision_score(y_test, probabilities),
        "test_roc_auc": roc_auc_score(y_test, probabilities),
        "test_accuracy": accuracy_score(y_test, predictions),
        "test_precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "test_recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "test_f1": f1_score(
            y_test, predictions, zero_division=0
        ),
    }

    # 6. Log experiment and model
    with mlflow.start_run(run_name="best_saved_pipeline") as run:

        mlflow.log_param("model_type", config["model"])
        mlflow.log_param("threshold", threshold)
        mlflow.log_param("test_size", 0.2)
        mlflow.log_param("random_state", 42)

        for key, value in config["params"].items():
            if value is not None and isinstance(
                value, (str, int, float, bool)
            ):
                mlflow.log_param(f"model_{key}", value)

        for name, value in metrics.items():
            mlflow.log_metric(name, float(value))

        mlflow.log_metric(
            "recorded_cv_pr_auc",
            float(config["cv_pr_auc"])
        )

        mlflow.log_artifact(CONFIG_PATH)

        input_example = X_train.head(3)
        signature = infer_signature(
            input_example,
            model.predict(input_example)
        )

        # Support both newer and older MLflow versions
        import inspect

        log_args = {
            "sk_model": model,
            "signature": signature,
            "input_example": input_example,
        }

        if "name" in inspect.signature(
            mlflow.sklearn.log_model
        ).parameters:
            log_args["name"] = "model"
        else:
            log_args["artifact_path"] = "model"

        mlflow.sklearn.log_model(**log_args)

        run_id = run.info.run_id

    # 7. Register the logged model
    model_uri = f"runs:/{run_id}/model"

    registered = mlflow.register_model(
        model_uri=model_uri,
        name=REGISTERED_MODEL_NAME
    )

    print("\nMLflow run completed!")
    print("Run ID:", run_id)
    print("Registered model:", registered.name)
    print("Model version:", registered.version)

    print("\nTest metrics:")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")


if __name__ == "__main__":
    main()

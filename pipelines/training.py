"""Training pipeline: validate -> train -> evaluate -> register.

A real Prefect flow executing real scikit-learn training. Deterministic by
construction (fixed random_state everywhere), so every environment produces
identical metrics. When MLflow is configured the run and model are logged
and registered there; when the control plane is configured the model version
is registered against the submitting project.
"""

from __future__ import annotations

import os
from typing import Any

from prefect import flow, task

from .report import report_training_output, reported_step

RANDOM_STATE = 7
MODEL_NAME = "churn-classifier"
# Training rows saved with the model as its input example. The features come
# from make_classification, so they are synthetic and hold no personal data.
INPUT_EXAMPLE_ROWS = 3


@task
def validate_data() -> dict[str, Any]:
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split

    features, labels = make_classification(
        n_samples=1000,
        n_features=12,
        n_informative=6,
        n_clusters_per_class=1,
        class_sep=1.5,
        random_state=RANDOM_STATE,
    )
    if features.shape[0] != labels.shape[0]:
        raise ValueError("feature/label row mismatch")
    train_x, test_x, train_y, test_y = train_test_split(
        features, labels, test_size=0.25, random_state=RANDOM_STATE
    )
    return {"train_x": train_x, "test_x": test_x, "train_y": train_y, "test_y": test_y}


@task
def train_model(data: dict[str, Any]):
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(max_iter=500, random_state=RANDOM_STATE)
    model.fit(data["train_x"], data["train_y"])
    return model


@task
def evaluate(model: Any, data: dict[str, Any]) -> dict[str, float]:
    from sklearn.metrics import accuracy_score, roc_auc_score

    predictions = model.predict(data["test_x"])
    scores = model.predict_proba(data["test_x"])[:, 1]
    return {
        "accuracy": round(float(accuracy_score(data["test_y"], predictions)), 4),
        "auc": round(float(roc_auc_score(data["test_y"], scores)), 4),
    }


def log_to_mlflow(
    model: Any, metrics: dict[str, float], data: dict[str, Any]
) -> tuple[str, str]:
    """Log the trained model and metrics to MLflow; returns (artifact URI,
    registered version). MLflow assigns the next model version, which keeps
    every run's registration unique. Empty strings when MLflow is not
    configured.

    The model is logged with a signature inferred from the training features
    and the model's predictions on them, and with the first
    INPUT_EXAMPLE_ROWS training rows as its input example, so the console's
    Test dialog can offer this model's own sample request."""
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        return "", ""
    import mlflow
    from mlflow.models import infer_signature

    train_x = data["train_x"]
    signature = infer_signature(train_x, model.predict(train_x))
    mlflow.set_experiment("training-pipeline")
    with mlflow.start_run():
        mlflow.log_params({"model": "LogisticRegression", "random_state": RANDOM_STATE})
        mlflow.log_metrics(metrics)
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            registered_model_name=MODEL_NAME,
            signature=signature,
            input_example=train_x[:INPUT_EXAMPLE_ROWS],
        )
        version = str(getattr(info, "registered_model_version", "") or "")
        return info.model_uri, version


def register_with_control_plane(
    project_id: str, artifact_uri: str, metrics: dict[str, float], version: str = ""
) -> str:
    """Return the gateway model ID only after registering a concrete artifact."""
    gateway = os.environ.get("KIONGA_URL")
    if not gateway or not project_id:
        return ""
    if not artifact_uri:
        raise ValueError("Cannot register without an MLflow artifact URI")
    import time as _time

    import httpx

    response = httpx.post(
        f"{gateway.rstrip('/')}/api/v1/models",
        json={
            "project_id": project_id,
            "name": MODEL_NAME,
            "version": version or os.environ.get("KIONGA_MODEL_VERSION") or str(int(_time.time())),
            "artifact_uri": artifact_uri,
            "metrics": metrics,
        },
        headers={"X-Kionga-Actor": "pipeline-engine", **({"Authorization": f"Bearer {os.environ['KIONGA_TOKEN']}"} if os.environ.get("KIONGA_TOKEN") else {})},
        timeout=10,
    ).raise_for_status()
    return response.json().get("id", "")


@flow(name="training-pipeline")
def training_pipeline(
    run_id: str = "",
    project_id: str = "",
    parameters: dict[str, Any] | None = None,
) -> dict[str, float]:
    # Name-only runs keep this legacy deployment. The gateway sends the same
    # parameter envelope as definition-backed runs, so accept user parameters even
    # though the deterministic example flow does not consume them yet.
    _ = parameters
    with reported_step(run_id, "validate-data"):
        if run_id:
            for key in ("KIONGA_URL", "MLFLOW_TRACKING_URI"):
                if not os.environ.get(key, "").strip():
                    raise ValueError(f"Set {key} on the training runner before submitting a run")
            if not project_id:
                raise ValueError("A managed training run requires project_id")
        data = validate_data()
        rows, features = data["train_x"].shape
        report_training_output(run_id, "validate-data", f"Training rows={rows} features={features}")
    with reported_step(run_id, "train-model"):
        model = train_model(data)
        report_training_output(run_id, "train-model", f"Fitted LogisticRegression rows={rows}")
    with reported_step(run_id, "evaluate"):
        metrics = evaluate(model, data)
        report_training_output(
            run_id, "evaluate", f"accuracy={metrics['accuracy']} auc={metrics['auc']}"
        )
    with reported_step(run_id, "register-model"):
        artifact_uri, version = log_to_mlflow(model, metrics, data)
        if run_id and (not artifact_uri or not version):
            raise ValueError("MLflow did not return a model URI and registered version")
        model_id = register_with_control_plane(project_id, artifact_uri, metrics, version)
        if run_id:
            if not model_id:
                raise ValueError("The gateway did not return a registered model ID")
            report_training_output(
                run_id, "register-model", f"Registered {MODEL_NAME} version={version} model_id={model_id}"
            )
    return metrics

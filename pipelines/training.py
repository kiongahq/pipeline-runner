"""Training pipeline: validate -> train -> evaluate -> register.

A real Prefect flow executing real scikit-learn training. Deterministic by
construction (fixed random_state everywhere), so every environment produces
identical metrics. When MLflow is configured the run and model are logged
and registered there; when the control plane is configured the model version
is registered against the submitting project.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from typing import Any

from prefect import flow, task

from .redact import runner_redactor
from .report import (
    auth_headers,
    check_gateway_credential,
    credential_error,
    credential_refused,
    report_step,
    reported_step,
)

RANDOM_STATE = 7
MODEL_NAME = "churn-classifier"
# The form of a model ID that the gateway gives.
MODEL_ID = re.compile(r"mdl-[A-Za-z0-9-]{1,64}")
# Training rows saved with the model as its input example. The features come
# from make_classification, so they are synthetic and hold no personal data.
INPUT_EXAMPLE_ROWS = 3
# Ignored parameter names listed in the validate-data output, and their length.
SHOWN_PARAMETERS = 5
SHOWN_PARAMETER_CHARS = 40
NO_MODEL_STORE = (
    "no model store is connected (MLFLOW_TRACKING_URI is not set on the pipeline runner)"
)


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


def describe_data(data: dict[str, Any]) -> str:
    """Rows, features, split sizes and class balance, counted from the data."""
    train_rows, features = data["train_x"].shape
    test_rows = data["test_x"].shape[0]
    labels = Counter([*data["train_y"].tolist(), *data["test_y"].tolist()])
    total = sum(labels.values())
    balance = ", ".join(
        f"{label}={count} ({count / total:.1%})" for label, count in sorted(labels.items())
    )
    return (
        f"{train_rows + test_rows} rows, {features} features. "
        f"Split: {train_rows} training rows, {test_rows} test rows. Class balance: {balance}."
    )


def describe_model(model: Any, data: dict[str, Any]) -> str:
    """The fitted estimator as it reports itself, not as this file configures it."""
    return (
        f"Fitted {type(model).__name__} on {data['train_x'].shape[0]} rows and "
        f"{model.n_features_in_} features, random_state={model.get_params()['random_state']}"
    )


def _shown_name(name: str) -> str:
    """A parameter name on one line, masked, then cut. Escapes count towards the
    length and are never cut in half; readable characters of any script stay as typed."""
    shown = ""
    for char in runner_redactor().redact(name):
        piece = char if char.isprintable() and char not in '"\\' else json.dumps(char)[1:-1]
        if len(shown) + len(piece) > SHOWN_PARAMETER_CHARS:
            break
        shown += piece
    return f'"{shown}"'


def ignored_parameters(parameters: dict[str, Any] | None) -> str:
    """Say which run parameters had no effect. Names only: a value may be private."""
    if not parameters:
        return ""
    names = sorted(str(name) for name in parameters)
    shown = ", ".join(_shown_name(name) for name in names[:SHOWN_PARAMETERS])
    more = len(names) - SHOWN_PARAMETERS
    return (
        f" The built-in flow uses no parameters. Ignored: {shown}"
        + (f" and {more} more." if more > 0 else ".")
    )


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


def _unconfirmed(reason: str, artifact_uri: str) -> RuntimeError:
    """The gateway may have stored the model before the answer was lost or replaced."""
    return RuntimeError(
        f"Kionga did not confirm the model registration ({reason}), so it may or may not be "
        f"registered. The model is saved at {artifact_uri}; check the Models page before running again."
    )


def register_with_control_plane(
    project_id: str, artifact_uri: str, metrics: dict[str, float], version: str = ""
) -> str:
    """Return the gateway model ID only after registering a concrete artifact.

    The gateway requires an artifact URI and marks the quality gate as passed
    from the metrics alone: it never checks that the artifact exists. So this
    refuses to register anything that was not saved."""
    gateway = os.environ.get("KIONGA_URL")
    if not gateway or not project_id:
        return ""
    if not artifact_uri.strip():
        raise ValueError("Cannot register without an MLflow artifact URI")
    import time as _time

    import httpx

    saved = f"The model is saved at {artifact_uri}"
    body = {
        "project_id": project_id,
        "name": MODEL_NAME,
        "version": version or os.environ.get("KIONGA_MODEL_VERSION") or str(int(_time.time())),
        "artifact_uri": artifact_uri,
        "metrics": metrics,
    }
    try:
        response = httpx.post(
            f"{gateway.rstrip('/')}/api/v1/models",
            json=body,
            headers=auth_headers(),
            timeout=10,
        )
    except httpx.HTTPError as error:
        # Status codes and types only: an error or an answer can quote the request.
        raise _unconfirmed(type(error).__name__, artifact_uri) from None
    status = response.status_code
    if credential_refused(response):
        raise credential_error(status, f"register the model. {saved} but is not registered")
    if status == 409:
        raise RuntimeError(
            f"Kionga already has {MODEL_NAME} version {body['version']} in this project (HTTP 409), "
            f"so this one was not registered. {saved}."
        )
    if 400 <= status < 500 and status != 408:
        raise RuntimeError(f"Kionga did not register the model (HTTP {status}). {saved}.")
    if not response.is_success:
        raise _unconfirmed(f"HTTP {status}", artifact_uri)
    try:
        answer = response.json()
    except ValueError:
        answer = None
    # Only the form the gateway gives: anything else is not its answer and is not shown.
    model_id = answer.get("id") if isinstance(answer, dict) else None
    return model_id if isinstance(model_id, str) and MODEL_ID.fullmatch(model_id) else ""


@flow(name="training-pipeline")
def training_pipeline(
    run_id: str = "",
    project_id: str = "",
    parameters: dict[str, Any] | None = None,
) -> dict[str, float]:
    # Name-only runs keep this legacy deployment. The gateway sends the same
    # parameter envelope as definition-backed runs, but the deterministic example
    # flow uses none of it; the validate-data output says so.
    if run_id:
        check_gateway_credential(run_id)
    with reported_step(run_id, "validate-data") as step:
        if run_id:
            if not os.environ.get("KIONGA_URL", "").strip():
                raise ValueError("Set KIONGA_URL on the training runner before submitting a run")
            if not os.environ.get("MLFLOW_TRACKING_URI", "").strip():
                # Reported here because the run stops before the register step.
                report_step(run_id, "register-model", "skipped", f"Nothing was registered: {NO_MODEL_STORE}.")
                raise ValueError(f"Nothing was trained: {NO_MODEL_STORE}, so the model could not be saved.")
            if not project_id:
                raise ValueError("A managed training run requires project_id")
        data = validate_data()
        step.result(describe_data(data) + ignored_parameters(parameters))
    with reported_step(run_id, "train-model") as step:
        model = train_model(data)
        step.result(describe_model(model, data))
    with reported_step(run_id, "evaluate") as step:
        metrics = evaluate(model, data)
        step.result(
            f"accuracy={metrics['accuracy']} auc={metrics['auc']} on {data['test_x'].shape[0]} test rows"
        )
    with reported_step(run_id, "register-model") as step:
        artifact_uri, version = log_to_mlflow(model, metrics, data)
        if run_id and (not artifact_uri or not version):
            raise ValueError(
                "MLflow did not return a model URI and registered version, so the model was not sent to "
                "Kionga. MLflow may still have saved it: check there before running again."
            )
        model_id = register_with_control_plane(project_id, artifact_uri, metrics, version)
        if run_id:
            if not model_id:
                raise _unconfirmed("the answer had no valid model ID", artifact_uri)
            step.result(
                f"Registered {MODEL_NAME} version={version} model_id={model_id} artifact={artifact_uri}"
            )
    return metrics

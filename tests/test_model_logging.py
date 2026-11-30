"""The training pipeline logs its model to MLflow with a signature and an input
example, so the console's Test dialog can offer the model's own sample request
(the gateway reads both from the registered version's MLmodel file).

MLflow runs against a SQLite file in a temporary folder, with artifacts beside it:
no server, no network. (MLflow 3.17 refuses the plain folder backend.)"""

from __future__ import annotations

import json
from pathlib import Path

import mlflow
import pytest
import yaml
from mlflow.tracking import MlflowClient

from pipelines.training import (
    INPUT_EXAMPLE_ROWS,
    MODEL_NAME,
    log_to_mlflow,
    train_model,
    validate_data,
)


@pytest.fixture
def local_mlflow(monkeypatch, tmp_path):
    # Artifacts default to ./mlruns, so the run's files stay in tmp_path too.
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    yield uri
    mlflow.set_tracking_uri(None)
    mlflow.set_registry_uri(None)


@pytest.fixture(scope="module")
def trained():
    data = validate_data.fn()
    return train_model.fn(data), data


def _registered_model_files(tmp_path: Path, version: str) -> tuple[dict, Path]:
    """The MLmodel file of the registered version, read through the registry the
    way the gateway reads it, and the folder it was downloaded to."""
    folder = mlflow.artifacts.download_artifacts(
        artifact_uri=f"models:/{MODEL_NAME}/{version}", dst_path=str(tmp_path / "download")
    )
    folder = Path(folder)
    return yaml.safe_load((folder / "MLmodel").read_text()), folder


def test_logged_model_has_signature_and_input_example(local_mlflow, trained, tmp_path):
    model, data = trained
    artifact_uri, version = log_to_mlflow(model, {"accuracy": 0.9}, data)

    assert artifact_uri and version == "1"
    assert MlflowClient().get_model_version(MODEL_NAME, version).name == MODEL_NAME

    info = mlflow.models.get_model_info(f"models:/{MODEL_NAME}/{version}")
    assert info.signature is not None, "model logged without a signature"
    inputs = json.loads(info.signature.inputs.to_json())
    assert inputs == [{"type": "tensor", "tensor-spec": {"dtype": "float64", "shape": [-1, 12]}}]
    outputs = json.loads(info.signature.outputs.to_json())
    assert outputs[0]["type"] == "tensor" and outputs[0]["tensor-spec"]["shape"] == [-1]
    assert info.saved_input_example_info is not None, "model logged without an input example"

    mlmodel, folder = _registered_model_files(tmp_path, version)
    example_info = mlmodel["saved_input_example_info"]
    expected_rows = data["train_x"][:INPUT_EXAMPLE_ROWS].tolist()
    raw = json.loads((folder / example_info["artifact_path"]).read_text())
    assert raw == expected_rows
    # The scoring payload the gateway hands to the console: real training rows.
    serving = json.loads((folder / example_info["serving_input_path"]).read_text())
    assert serving == {"inputs": expected_rows}


def test_input_example_scores_with_the_logged_model(local_mlflow, trained):
    model, data = trained
    artifact_uri, _ = log_to_mlflow(model, {"accuracy": 0.9}, data)
    loaded = mlflow.pyfunc.load_model(artifact_uri)
    example = data["train_x"][:INPUT_EXAMPLE_ROWS]
    assert list(loaded.predict(example)) == list(model.predict(example))


def test_nothing_logged_without_tracking_uri(monkeypatch, trained):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    model, data = trained
    assert log_to_mlflow(model, {"accuracy": 0.9}, data) == ("", "")

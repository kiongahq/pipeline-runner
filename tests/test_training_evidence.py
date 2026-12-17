"""Fresh managed training should produce verifiable, run-scoped evidence."""

import httpx
import pytest

from pipelines import report, training


@pytest.fixture
def managed(monkeypatch):
    for name in ("validate_data", "train_model", "evaluate"):
        monkeypatch.setattr(training, name, getattr(training, name).fn)
    monkeypatch.setenv("KIONGA_URL", "http://gateway")
    monkeypatch.setenv("KIONGA_TOKEN", "private-runner-value")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow")
    monkeypatch.setenv("KIONGA_PIPELINE_REPORT_OUTBOX", "")
    events = []

    def post(url, **kw):
        assert kw["headers"]["Authorization"] == "Bearer private-runner-value"
        events.append((url.removeprefix("http://gateway/api/v1/"), kw["json"]))
        return httpx.Response(201, json={"id": "mdl-1"}, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(report, "_client", lambda: httpx)
    monkeypatch.setattr(training, "log_to_mlflow", lambda *_: ("models:/m-abc", "7"))
    return events


def test_training_evidence(managed):
    metrics = training.training_pipeline.fn("run-1", "prj-1", {"opaque": "do-not-print"})
    logs = [data["entries"][0] for url, data in managed if url == "pipelines/runs/run-1/logs"]
    assert [entry["node"] for entry in logs] == [
        "validate-data", "train-model", "evaluate", "register-model"
    ]
    assert "750" in logs[0]["message"] and "12" in logs[0]["message"]
    assert "LogisticRegression" in logs[1]["message"]
    assert f"accuracy={metrics['accuracy']}" in logs[2]["message"]
    assert f"auc={metrics['auc']}" in logs[2]["message"]
    assert logs[3]["message"] == "Registered churn-classifier version=7 model_id=mdl-1"
    assert "do-not-print" not in str(managed) and "private-runner-value" not in str(managed)
    assert managed[-1][1]["status"] == "succeeded"
    assert [obj["artifact_uri"] for path, obj in managed if path == "models"] == ["models:/m-abc"]


@pytest.mark.parametrize("missing", ["MLFLOW_TRACKING_URI", "KIONGA_URL", "project_id"])
def test_incomplete_managed_run_never_registers_latest(managed, monkeypatch, missing):
    monkeypatch.delenv(missing, raising=False)
    with pytest.raises(ValueError, match=missing):
        training.training_pipeline.fn("run-1", "" if missing == "project_id" else "prj-1")
    assert not any(path == "models" for path, _ in managed)
    if missing != "KIONGA_URL":
        assert managed[-1][1]["status"] == "failed"


def test_offline_training_still_returns_metrics(managed, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI")
    monkeypatch.setattr(training, "log_to_mlflow", lambda *_: ("", ""))
    assert training.training_pipeline.fn()["accuracy"] > 0.8
    assert managed == []


def test_no_registration_evidence_on_gateway_failure(managed, monkeypatch):
    def fail(*_):
        raise RuntimeError("registration failed")

    monkeypatch.setattr(training, "register_with_control_plane", fail)
    with pytest.raises(RuntimeError, match="registration failed"):
        training.training_pipeline.fn("run-1", "prj-1")
    assert managed[-1][1]["status"] == "failed"
    assert "model_id=" not in str(managed)


@pytest.mark.parametrize("result", [("", ""), ("models:/m-example", "")])
def test_missing_mlflow_identity_is_not_a_registration(managed, monkeypatch, result):
    monkeypatch.setattr(training, "log_to_mlflow", lambda *_: result)
    with pytest.raises(ValueError, match="registered version"):
        training.training_pipeline.fn("run-1", "prj-1")
    assert managed[-1][1]["status"] == "failed"
    assert not any(path == "models" for path, _ in managed)


def test_result_log_is_bounded_and_redacted(managed):
    report.report_training_output("run-1", "train-model", "private-runner-value" + "x" * 2000)
    message = managed[0][1]["entries"][0]["message"]
    assert message.startswith("***")
    assert len(message) == 512

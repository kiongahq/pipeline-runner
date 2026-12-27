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


def _logs(managed):
    """Result lines sent to the run log, one per step (the credential check sends none)."""
    return [entry for url, data in managed if url == "pipelines/runs/run-1/logs" for entry in data["entries"]]


def _messages(managed, status="succeeded"):
    """The message the gateway stores on each step, by step name."""
    return {
        data["step"]: data["message"]
        for url, data in managed
        if url == "pipelines/runs/run-1/steps" and data["status"] == status
    }


def test_training_evidence(managed):
    metrics = training.training_pipeline.fn("run-1", "prj-1", {"opaque": "do-not-print"})
    logs = _logs(managed)
    assert [entry["node"] for entry in logs] == [
        "validate-data", "train-model", "evaluate", "register-model"
    ]
    assert "750" in logs[0]["message"] and "12" in logs[0]["message"]
    assert "LogisticRegression" in logs[1]["message"]
    assert f"accuracy={metrics['accuracy']}" in logs[2]["message"]
    assert f"auc={metrics['auc']}" in logs[2]["message"]
    assert logs[3]["message"] == (
        "Registered churn-classifier version=7 model_id=mdl-1 artifact=models:/m-abc"
    )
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
    # MLflow may have saved the model before it answered without these.
    assert "MLflow may still have saved" in managed[-1][1]["message"]
    assert "nothing was registered" not in managed[-1][1]["message"]
    assert managed[-1][1]["status"] == "failed"
    assert not any(path == "models" for path, _ in managed)


def test_result_log_is_bounded_and_redacted(managed):
    report.report_training_output("run-1", "train-model", "private-runner-value" + "x" * 2000)
    message = managed[0][1]["entries"][0]["message"]
    assert message.startswith("***")
    assert len(message) == 512


def test_each_step_reports_its_computed_result(managed):
    metrics = training.training_pipeline.fn("run-1", "prj-1")
    messages = _messages(managed)
    # The run log and the step output carry the same line.
    assert messages == {entry["node"]: entry["message"] for entry in _logs(managed)}

    data = training.validate_data()
    zeros = int((data["train_y"] == 0).sum() + (data["test_y"] == 0).sum())
    ones = 1000 - zeros
    assert messages["validate-data"] == (
        "1000 rows, 12 features. Split: 750 training rows, 250 test rows. "
        f"Class balance: 0={zeros} ({zeros / 10:.1f}%), 1={ones} ({ones / 10:.1f}%)."
    )
    assert messages["train-model"] == (
        "Fitted LogisticRegression on 750 rows and 12 features, random_state=7"
    )
    assert messages["evaluate"] == (
        f"accuracy={metrics['accuracy']} auc={metrics['auc']} on 250 test rows"
    )
    assert messages["register-model"].endswith("artifact=models:/m-abc")


def test_reported_numbers_come_from_the_data(managed, monkeypatch):
    """Different data gives different numbers: nothing in the message is fixed text."""
    import numpy as np

    rng = np.random.default_rng(0)
    labels = np.array([0, 1, 1, 1] * 10)
    features = rng.normal(size=(40, 3)) + labels[:, None]
    monkeypatch.setattr(training, "validate_data", lambda: {
        "train_x": features[:32], "test_x": features[32:], "train_y": labels[:32], "test_y": labels[32:],
    })
    training.training_pipeline.fn("run-1", "prj-1")
    messages = _messages(managed)
    assert messages["validate-data"] == (
        "40 rows, 3 features. Split: 32 training rows, 8 test rows. "
        "Class balance: 0=10 (25.0%), 1=30 (75.0%)."
    )
    assert "32 rows and 3 features" in messages["train-model"]
    assert messages["evaluate"].endswith("on 8 test rows")


def test_ignored_parameters_are_named_without_their_values(managed):
    training.training_pipeline.fn("run-1", "prj-1", {"max_iter": 90210, "C": "do-not-print"})
    for message in (_messages(managed)["validate-data"], _logs(managed)[0]["message"]):
        assert message.endswith('The built-in flow uses no parameters. Ignored: "C", "max_iter".')
    assert "do-not-print" not in str(managed) and "90210" not in str(managed)


def test_many_or_long_parameter_names_stay_bounded(managed):
    names = {f"p{index:03d}" + "x" * 500: 1 for index in range(300)}
    training.training_pipeline.fn("run-1", "prj-1", {**names, "a\nb": 1})
    message = _messages(managed)["validate-data"]
    assert '"a\\nb"' in message and "\n" not in message
    assert message.endswith("and 296 more.")
    assert len(message) <= 512 and _logs(managed)[0]["message"] == message


@pytest.mark.parametrize("name", [
    "é" * 500, "\U0001f40d" * 500, "\x00" * 500, "\u2028" * 500, "\ud800" * 500, '"' * 500,
], ids=["accented", "emoji", "control", "line-separator", "surrogate", "quotes"])
def test_the_notice_stays_bounded_for_any_characters(managed, name):
    training.training_pipeline.fn("run-1", "prj-1", {f"{index}{name}": 1 for index in range(300)})
    message = _messages(managed)["validate-data"]
    assert len(message) <= 512 and _logs(managed)[0]["message"] == message
    assert message.endswith("and 295 more.") and message.isprintable()


def test_a_readable_name_is_shown_as_typed(managed):
    training.training_pipeline.fn("run-1", "prj-1", {"größe": 1})
    assert _messages(managed)["validate-data"].endswith('Ignored: "größe".')


def test_a_secret_used_as_a_parameter_name_is_masked_before_it_is_cut(managed, monkeypatch):
    secret = "synthetic-" + "s" * 60
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", secret)
    training.training_pipeline.fn("run-1", "prj-1", {secret: 1})
    assert "synthetic-" not in str(managed)


def test_a_long_result_is_the_same_in_the_log_and_the_step(managed):
    with report.reported_step("run-1", "train-model") as step:
        step.result("private-runner-value" + "x" * 2000)
    message = _messages(managed)["train-model"]
    assert message == _logs(managed)[0]["message"] == "***" + "x" * 509


@pytest.mark.parametrize("parameters", [None, {}])
def test_no_parameters_no_notice(managed, parameters):
    training.training_pipeline.fn("run-1", "prj-1", parameters)
    assert "parameters" not in _messages(managed)["validate-data"]


def test_without_a_model_store_the_register_step_says_nothing_was_registered(managed, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI")
    with pytest.raises(ValueError, match="MLFLOW_TRACKING_URI"):
        training.training_pipeline.fn("run-1", "prj-1")
    reason = _messages(managed, "skipped")["register-model"]
    assert "Nothing was registered" in reason and "no model store is connected" in reason
    assert "no model store is connected" in _messages(managed, "failed")["validate-data"]
    assert not any(path == "models" for path, _ in managed)


@pytest.mark.parametrize("artifact_uri", ["", "  "])
def test_registration_refuses_an_artifact_that_was_not_saved(managed, artifact_uri):
    with pytest.raises(ValueError, match="artifact"):
        training.register_with_control_plane("prj-1", artifact_uri, {"accuracy": 0.9}, "7")
    assert managed == []

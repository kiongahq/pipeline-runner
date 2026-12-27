"""A missing or refused KIONGA_TOKEN stops the runner before any work starts.

The fake gateway below answers like the real one: with sign-in on, every /api/
request needs the service token before routing happens, so an unknown run is a
404 only for a caller whose credential was accepted."""

from __future__ import annotations

import json
import re

import httpx
import pytest

from pipelines import definition as definition_module
from pipelines import report as report_module
from pipelines import serve as serve_module
from pipelines import training
from tests.test_pipeline_definition import container_job

TOKEN = "fake-service-value-for-tests"


class FakeGateway:
    def __init__(self, sign_in: bool):
        self.sign_in = sign_in
        self.known_runs = {"run-1"}
        self.outages: list = []  # answered in order before anything else
        self.refuse_models: int | None = None
        self.requests: list[tuple[str, dict]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path, body = request.url.path, json.loads(request.content)
        self.requests.append((path, body))
        if self.outages:
            outcome = self.outages.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return httpx.Response(outcome)
        if self.sign_in and request.headers.get("Authorization") != f"Bearer {TOKEN}":
            return httpx.Response(401, json={"error": "Unauthorized", "message": "Sign in to continue."})
        if path == "/api/v1/models":
            if self.refuse_models:
                return httpx.Response(self.refuse_models, json={"message": "no"})
            return httpx.Response(201, json={"id": "mdl-1"})
        run = re.fullmatch(r"/api/v1/pipelines/runs/([^/]+)/(steps|logs)", path)
        if not run or run[1] not in self.known_runs:
            return httpx.Response(404, json={"error": "not_found"})
        return httpx.Response(202 if run[2] == "logs" else 200, json={})

    def steps(self) -> list[tuple[str, str]]:
        return [(body["step"], body["status"]) for path, body in self.requests if path.endswith("/steps")]


@pytest.fixture
def install(monkeypatch):
    """Point the runner at a fake gateway, with or without sign-in."""
    clients = []

    def _install(sign_in: bool, token: str | None = None) -> FakeGateway:
        gateway = FakeGateway(sign_in)
        client = httpx.Client(transport=httpx.MockTransport(gateway))
        clients.append(client)
        monkeypatch.setattr(report_module, "_client", lambda: client)
        monkeypatch.setattr(httpx, "post", client.post)
        monkeypatch.setattr(report_module.time, "sleep", lambda seconds: None)
        monkeypatch.setenv("KIONGA_URL", "http://gateway")
        monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow")
        if token is None:
            monkeypatch.delenv("KIONGA_TOKEN", raising=False)
        else:
            monkeypatch.setenv("KIONGA_TOKEN", token)
        return gateway

    yield _install
    for client in clients:
        client.close()


@pytest.fixture
def trained(monkeypatch):
    """Run the training tasks without Prefect; records whether training started."""
    calls = []
    fit = training.train_model.fn

    def train(data):
        calls.append("train")
        return fit(data)

    monkeypatch.setattr(training, "validate_data", training.validate_data.fn)
    monkeypatch.setattr(training, "train_model", train)
    monkeypatch.setattr(training, "evaluate", training.evaluate.fn)
    monkeypatch.setattr(training, "log_to_mlflow", lambda *_: ("models:/m-abc", "7"))
    return calls


@pytest.fixture
def served(monkeypatch):
    """serve.main without a Prefect server; records whether it started serving."""
    calls = []

    class Flow:
        def to_deployment(self, name):
            return name

    monkeypatch.setattr(serve_module, "training_pipeline", Flow())
    monkeypatch.setattr(serve_module, "pipeline_definition", Flow())
    monkeypatch.setattr(serve_module, "replay_outbox_forever", lambda stop: None)
    monkeypatch.setattr(serve_module, "serve", lambda *deployments: calls.append(deployments))
    return calls


BAD_TOKENS = [
    pytest.param(None, id="missing"),
    pytest.param("wrong-value-for-tests", id="refused"),
    # A secret file read with its newline: the HTTP library refuses to send it and
    # quotes the whole header in its own error.
    pytest.param(TOKEN + "\n", id="trailing-newline"),
]


@pytest.mark.parametrize("token", BAD_TOKENS)
def test_runner_stops_at_startup_with_a_plain_message(install, served, capsys, token):
    install(sign_in=True, token=token)
    with pytest.raises(SystemExit) as stopped:
        serve_module.main()
    assert served == []
    message = str(stopped.value)
    assert "KIONGA_TOKEN" in message
    printed = message + "".join(capsys.readouterr())
    assert TOKEN not in printed and "wrong-value-for-tests" not in printed


@pytest.mark.parametrize("token", BAD_TOKENS)
def test_training_stops_before_the_first_step(install, trained, capsys, token):
    gateway = install(sign_in=True, token=token)
    with pytest.raises(RuntimeError, match="KIONGA_TOKEN") as stopped:
        training.training_pipeline.fn("run-1", "prj-1")
    assert trained == [] and gateway.steps() == []
    printed = str(stopped.value) + "".join(capsys.readouterr())
    assert TOKEN not in printed and "wrong-value-for-tests" not in printed


def test_container_pipeline_stops_before_the_first_container(install, monkeypatch):
    install(sign_in=True)
    started = []
    monkeypatch.setattr(definition_module.run_container_job, "submit", lambda *args: started.append(args))
    with pytest.raises(RuntimeError, match="KIONGA_TOKEN"):
        definition_module.pipeline_definition.fn(
            "run-1", "prj-1", {}, {"jobs": [container_job(name="only", depends_on=[])]}
        )
    assert started == []


@pytest.mark.parametrize("sign_in,token", [(True, TOKEN), (False, None)], ids=["accepted", "no-sign-in"])
def test_a_working_setup_serves_and_trains(install, served, trained, sign_in, token):
    gateway = install(sign_in=sign_in, token=token)
    serve_module.main()
    assert len(served) == 1
    training.training_pipeline.fn("run-1", "prj-1")
    assert trained == ["train"]
    assert gateway.steps()[-1] == ("register-model", "succeeded")


def test_no_gateway_needs_no_token(install, served, monkeypatch):
    gateway = install(sign_in=True)
    monkeypatch.delenv("KIONGA_URL")
    serve_module.main()
    assert len(served) == 1 and gateway.requests == []


@pytest.mark.parametrize("outage", [503, httpx.ConnectError("refused")], ids=["503", "unreachable"])
def test_startup_retries_an_unreachable_gateway_then_reads_its_answer(install, served, outage):
    gateway = install(sign_in=True)
    gateway.outages = [outage]
    with pytest.raises(SystemExit, match="KIONGA_TOKEN"):
        serve_module.main()
    assert len(gateway.requests) == 2


def test_a_gateway_that_stays_down_does_not_stop_the_runner(install, served, monkeypatch, capsys):
    gateway = install(sign_in=True)
    ticks = iter(range(0, 10_000, 2))
    monkeypatch.setattr(report_module.time, "monotonic", lambda: next(ticks))
    gateway.outages = [httpx.ConnectError("refused")] * 100
    serve_module.main()
    assert len(served) == 1
    assert "before each run" in capsys.readouterr().out


@pytest.mark.parametrize("status", [401, 403])
def test_refusal_at_registration_names_the_variable(install, trained, status):
    gateway = install(sign_in=True, token=TOKEN)
    gateway.refuse_models = status
    with pytest.raises(RuntimeError, match="KIONGA_TOKEN") as stopped:
        training.training_pipeline.fn("run-1", "prj-1")
    assert not isinstance(stopped.value, httpx.HTTPError) and TOKEN not in str(stopped.value)
    path, last = gateway.requests[-1]
    assert (last["step"], last["status"]) == ("register-model", "failed")
    assert "KIONGA_TOKEN" in last["message"] and "models:/m-abc" in last["message"]


def test_registration_conflict_is_reported_in_plain_words(install, trained):
    gateway = install(sign_in=True, token=TOKEN)
    gateway.refuse_models = 409
    with pytest.raises(RuntimeError, match="HTTP 409"):
        training.training_pipeline.fn("run-1", "prj-1")
    assert "models:/m-abc" in gateway.requests[-1][1]["message"]


def test_unanswered_registration_is_not_called_a_registration(install, trained, monkeypatch):
    gateway = install(sign_in=True, token=TOKEN)

    def lost(*args, **kwargs):
        if args[0].endswith("/models"):
            raise httpx.ReadTimeout("slow")
        return httpx.Response(202, request=httpx.Request("POST", args[0]))

    monkeypatch.setattr(httpx, "post", lost)
    with pytest.raises(RuntimeError, match="did not confirm"):
        training.training_pipeline.fn("run-1", "prj-1")
    assert gateway.steps()[-1] == ("register-model", "failed")

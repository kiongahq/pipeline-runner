"""A missing or refused KIONGA_TOKEN stops the runner before any work starts.

The fake gateway below answers like the real one: with sign-in on, every /api/
request needs the service token before routing happens, so an unknown run is a
404 only for a caller whose credential was accepted. Its refusals echo the request's
Authorization header, as a diagnostic proxy might, so any test that prints one fails."""

from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import httpx
import pytest

from pipelines import definition as definition_module
from pipelines import report as report_module
from pipelines import serve as serve_module
from pipelines import training
from tests.test_pipeline_definition import FakeDockerClient, container_job

TOKEN = "fake-service-value-for-tests"


class FakeGateway:
    def __init__(self, sign_in: bool):
        self.sign_in = sign_in
        self.known_runs = {"run-1"}
        self.outages: list = []  # answered in order before anything else
        self.refusal = 401
        # Called with (path, body) before sign-in; an answer or exception replaces the
        # gateway's own.
        self.script = lambda path, body: None
        self.models_answer: httpx.Response | None = None
        self.requests: list[tuple[str, dict]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path, body = request.url.path, json.loads(request.content)
        self.requests.append((path, body))
        if self.outages:
            outcome = self.outages.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return httpx.Response(outcome)
        scripted = self.script(path, body)
        if isinstance(scripted, Exception):
            raise scripted
        if scripted is not None:
            return scripted
        if self.sign_in and request.headers.get("Authorization") != f"Bearer {TOKEN}":
            return self.refused(request.headers.get("Authorization"))
        if path == "/api/v1/models":
            if self.models_answer is not None:
                return self.models_answer
            return httpx.Response(201, json={"id": "mdl-1798367634010493000"})
        run = re.fullmatch(r"/api/v1/pipelines/runs/([^/]+)/(steps|logs)", path)
        if not run or run[1] not in self.known_runs:
            return httpx.Response(404, json={"error": "not_found"})
        return httpx.Response(202 if run[2] == "logs" else 200, json={})

    def refused(self, authorization: str | None = f"Bearer {TOKEN}") -> httpx.Response:
        return httpx.Response(self.refusal, text=f"refused, you sent {authorization}")

    def refuse_from(self, step: str, status: str) -> None:
        """Revoke the credential when this transition is reported, and from then on."""
        revoked = []

        def script(path, body):
            if (body.get("step"), body.get("status")) == (step, status):
                revoked.append(True)
            return self.refused() if revoked else None

        self.script = script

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
def test_a_working_setup_serves_and_trains(install, served, trained, monkeypatch, sign_in, token):
    gateway = install(sign_in=sign_in, token=token)
    seen_when_serving = []
    monkeypatch.setattr(serve_module, "serve", lambda *flows: seen_when_serving.extend(gateway.requests))
    serve_module.main()
    # The credential was checked, with a request that stores nothing, before serving.
    assert seen_when_serving == [("/api/v1/pipelines/runs/credential-check/logs", {"entries": []})]

    gateway.requests.clear()
    training.training_pipeline.fn("run-1", "prj-1")
    assert gateway.requests[0] == ("/api/v1/pipelines/runs/run-1/logs", {"entries": []})
    assert gateway.requests[1][1]["step"] == "validate-data"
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
    gateway.models_answer = httpx.Response(status, text=f"refused, you sent Bearer {TOKEN}")
    with pytest.raises(RuntimeError, match="KIONGA_TOKEN") as stopped:
        training.training_pipeline.fn("run-1", "prj-1")
    assert not isinstance(stopped.value, httpx.HTTPError) and TOKEN not in str(stopped.value)
    path, last = gateway.requests[-1]
    assert (last["step"], last["status"]) == ("register-model", "failed")
    assert "KIONGA_TOKEN" in last["message"] and "models:/m-abc" in last["message"]


def test_registration_conflict_is_reported_in_plain_words(install, trained):
    gateway = install(sign_in=True, token=TOKEN)
    gateway.models_answer = httpx.Response(409, json={"error": "conflict"})
    with pytest.raises(RuntimeError, match="HTTP 409"):
        training.training_pipeline.fn("run-1", "prj-1")
    message = gateway.requests[-1][1]["message"]
    assert "already has" in message and "models:/m-abc" in message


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


@pytest.mark.parametrize("answer", [
    *(pytest.param(httpx.Response(status, text="from a proxy"), id=str(status)) for status in (302, 408, 500, 502, 504)),
    pytest.param(httpx.Response(200, text="<html>hello</html>"), id="200-not-json"),
    pytest.param(httpx.Response(201, json=["mdl-1"]), id="201-not-an-object"),
    pytest.param(httpx.Response(201, json={}), id="201-without-id"),
    *(pytest.param(httpx.Response(201, json={"id": value}), id=f"201-id-{name}") for name, value in {
        "object": {"diagnostic": "proxy answer abcde"}, "list": ["mdl-1"], "true": True, "number": 7,
        "blank": "  ", "other": "abcde", "long": "mdl-" + "1" * 100, "two-lines": "mdl-1\nabcde",
        "words": "mdl-proxy-error", "letters": "mdl-1a", "dashes": "mdl--", "other-digits": "mdl-\u0661",
    }.items()),
])
def test_an_unclear_registration_answer_is_called_unconfirmed(install, trained, answer):
    gateway = install(sign_in=True, token=TOKEN)
    gateway.models_answer = answer
    with pytest.raises(RuntimeError, match="did not confirm"):
        training.training_pipeline.fn("run-1", "prj-1")
    path, last = gateway.requests[-1]
    assert (last["step"], last["status"]) == ("register-model", "failed")
    assert "Models page" in last["message"] and "models:/m-abc" in last["message"]
    assert "did not register" not in last["message"] and "not registered" not in last["message"]
    assert "abcde" not in json.dumps(gateway.requests)


def test_a_rejected_registration_is_called_a_rejection(install, trained):
    gateway = install(sign_in=True, token=TOKEN)
    gateway.models_answer = httpx.Response(422, json={"error": "validation_error"})
    with pytest.raises(RuntimeError, match="did not register the model .HTTP 422"):
        training.training_pipeline.fn("run-1", "prj-1")


@pytest.fixture
def one_attempt(monkeypatch):
    """The credential check tries once, so a single outage leaves it without an answer."""
    monkeypatch.setattr(report_module, "CREDENTIAL_CHECK_SECONDS", 0)


# Nothing the gateway or a proxy sends back is printed: it may quote the request.

ECHO = f"proxy diagnostic: authorization was Bearer {TOKEN}"
ECHOES = [
    *(pytest.param(lambda status=status: httpx.Response(status, text=ECHO), id=str(status))
      for status in (302, 400, 401, 403, 404, 409, 422, 500, 502)),
    pytest.param(lambda: httpx.ReadTimeout(ECHO), id="timeout"),
    pytest.param(lambda: httpx.LocalProtocolError(ECHO), id="protocol-error"),
    pytest.param(lambda: httpx.DecodingError(ECHO), id="decoding-error"),
]


@pytest.mark.parametrize("answer", ECHOES)
def test_no_gateway_answer_is_printed_raised_or_stored(install, trained, one_attempt, monkeypatch, capsys, answer):
    gateway = install(sign_in=True, token=TOKEN)
    ticks = iter(range(0, 1_000_000, 500))
    monkeypatch.setattr(report_module.time, "monotonic", lambda: next(ticks))
    raised = []

    def attempt(call, *args):
        try:
            call(*args)
        except Exception as error:
            raised.append("".join(traceback.format_exception(error)))

    # Only the models endpoint misbehaves, so its error reaches a step message.
    gateway.script = lambda path, body: answer() if path.endswith("/models") else None
    attempt(training.training_pipeline.fn, "run-1", "prj-1")
    sent = json.dumps([body for _, body in gateway.requests])

    gateway.script = lambda path, body: answer()
    attempt(report_module.report_step, "run-1", "train-model", "running")
    attempt(report_module.report_step, "run-1", "train-model", "succeeded")
    attempt(report_module.replay_outbox)
    attempt(report_module.report_training_output, "run-1", "train-model", "ok")
    attempt(report_module.check_gateway_credential, "run-1")
    attempt(training.training_pipeline.fn, "run-1", "prj-1")
    stored = "".join(path.read_text() for path in report_module._outbox_dir().glob("*"))
    printed = "".join(capsys.readouterr())
    assert printed and "register-model" in sent
    for text in (printed, sent, stored, *raised):
        assert TOKEN not in text and "proxy diagnostic" not in text


# A refusal that arrives after the check gave no answer, or in the middle of a run.


def _saved() -> list[tuple[str, str]]:
    paths = sorted(report_module._outbox_dir().glob("*.json"))
    payloads = [json.loads(path.read_text())["payload"] for path in paths]
    return [(payload["step"], payload["status"]) for payload in payloads]


@contextlib.contextmanager
def _turn(run_id, step):
    """Another report of the step is on its way."""
    turn = report_module._Turn()
    report_module._step_turns.join(turn, run_id, step, 0)
    try:
        yield turn
    finally:
        report_module._step_turns.leave(turn, run_id, step)


def _save_report(step: str, seq: int) -> None:
    report_module._outbox_write({
        "run_id": "run-1", "payload": {"step": step, "status": "succeeded", "message": ""},
        "idempotency_key": report_module.report_key("run-1", step, 0, "succeeded"), "seq": seq,
    }, 0)


@pytest.mark.parametrize("status", [401, 403])
def test_saved_reports_survive_a_refusal_after_an_unanswered_start(
    install, served, one_attempt, monkeypatch, capsys, status
):
    gateway = install(sign_in=True, token="wrong-value-for-tests")
    gateway.refusal = status
    _save_report("train-model", 1)
    _save_report("evaluate", 2)
    replayed = threading.Event()

    def one_pass(stop):
        report_module.replay_outbox()
        replayed.set()

    monkeypatch.setattr(serve_module, "replay_outbox_forever", one_pass)
    monkeypatch.setattr(serve_module, "serve", lambda *flows: replayed.wait(5))

    gateway.outages = [httpx.ConnectError("refused")]
    serve_module.main()
    assert replayed.is_set()
    assert _saved() == [("train-model", "succeeded"), ("evaluate", "succeeded")]
    # The first refusal holds the rest back instead of trying each of them.
    assert gateway.steps() == [("train-model", "succeeded")]
    printed = "".join(capsys.readouterr())
    assert "KIONGA_TOKEN" in printed and "wrong-value-for-tests" not in printed

    # Corrected and restarted: both arrive, in order.
    monkeypatch.setenv("KIONGA_TOKEN", TOKEN)
    gateway.requests.clear()
    replayed.clear()
    serve_module.main()
    assert gateway.steps() == [("train-model", "succeeded"), ("evaluate", "succeeded")]
    assert _saved() == []


@pytest.mark.parametrize("status", [401, 403])
def test_a_refusal_after_an_unanswered_check_stops_before_the_work(
    install, trained, one_attempt, monkeypatch, status
):
    gateway = install(sign_in=True, token="wrong-value-for-tests")
    gateway.refusal = status
    gateway.outages = [httpx.ConnectError("refused")]
    prepared = []
    monkeypatch.setattr(training, "validate_data", lambda: prepared.append("data"))
    with pytest.raises(report_module.GatewayCredentialError, match="KIONGA_TOKEN"):
        training.training_pipeline.fn("run-1", "prj-1")
    assert prepared == [] and trained == []

    # Kionga learns how the run ended once the token is right.
    monkeypatch.setenv("KIONGA_TOKEN", TOKEN)
    gateway.requests.clear()
    report_module.replay_outbox()
    assert gateway.steps() == [("validate-data", "failed")]
    assert "KIONGA_TOKEN" in gateway.requests[-1][1]["message"]


@pytest.mark.parametrize("step,status,ran,saved", [
    ("validate-data", "succeeded", [], [("validate-data", "succeeded"), ("train-model", "failed")]),
    ("train-model", "running", [], [("train-model", "failed")]),
    ("train-model", "succeeded", ["train"], [("train-model", "succeeded"), ("evaluate", "failed")]),
    ("register-model", "running", ["train"], [("register-model", "failed")]),
])
def test_a_token_revoked_during_a_run_stops_the_next_step(install, trained, monkeypatch, step, status, ran, saved):
    gateway = install(sign_in=True, token=TOKEN)
    gateway.refuse_from(step, status)
    logged = []
    monkeypatch.setattr(training, "log_to_mlflow", lambda *_: logged.append("saved"))
    with pytest.raises(report_module.GatewayCredentialError, match="KIONGA_TOKEN"):
        training.training_pipeline.fn("run-1", "prj-1")
    assert trained == ran and logged == []
    assert _saved() == saved


@pytest.mark.parametrize("refused_log", [False, True], ids=["report", "log"])
def test_an_outage_after_a_refusal_stops_the_next_step(install, trained, monkeypatch, refused_log):
    gateway = install(sign_in=True, token=TOKEN)
    refused = []

    def script(path, body):
        if refused:
            return httpx.Response(503)
        if (path.endswith("/logs") and body["entries"]) if refused_log else body.get("status") == "succeeded":
            refused.append(True)
            return gateway.refused()
        return None

    gateway.script = script
    ticks = iter(range(0, 1_000_000, 500))
    monkeypatch.setattr(report_module.time, "monotonic", lambda: next(ticks))
    with pytest.raises(report_module.GatewayCredentialError, match="KIONGA_TOKEN"):
        training.training_pipeline.fn("run-1", "prj-1")
    assert trained == []
    assert _saved() == [("validate-data", "succeeded"), ("train-model", "failed")]


def test_a_run_goes_on_once_the_credential_is_accepted_again(install, trained, monkeypatch):
    """A refusal is forgotten after an answered report, so a later outage is only an outage."""
    gateway = install(sign_in=True, token=TOKEN)
    refused = []

    def script(path, body):
        transition = (body.get("step"), body.get("status"))
        if transition == ("validate-data", "succeeded") and not refused:
            refused.append(True)
            return gateway.refused()
        return httpx.Response(503) if transition == ("evaluate", "running") else None

    gateway.script = script
    ticks = iter(range(0, 1_000_000, 500))
    monkeypatch.setattr(report_module.time, "monotonic", lambda: next(ticks))
    assert training.training_pipeline.fn("run-1", "prj-1")["accuracy"] > 0.8


def _in_another_process(code: str, status: int = 200, ends: int = 0) -> list[str]:
    """Run code in a process of its own, as Prefect does with each flow, while the gateway
    answers with status. Returns the step reports it sent."""
    script = f"""
import httpx, json, os
from pipelines import report
def answer(request):
    body = json.loads(request.content)
    print("sent", body["step"], body["status"], flush=True)
    return httpx.Response({status})
client = httpx.Client(transport=httpx.MockTransport(answer))
report._client = lambda: client
report.PROGRESS_DEADLINE_SECONDS = 0
report._terminal_deadline = lambda: 0
{code}
"""
    done = subprocess.run([sys.executable, "-c", script], timeout=60, cwd=Path(__file__).parents[1],
                          stdout=subprocess.PIPE, text=True)
    assert done.returncode == ends
    return [line.removeprefix("sent ") for line in done.stdout.splitlines() if line.startswith("sent ")]


REPLAY = "report.replay_outbox()"


def _outbox_files(kind: str) -> list[Path]:
    return list(report_module._outbox_dir().glob(f"*.{kind}"))


@pytest.mark.parametrize("retried,ran", [(401, []), (503, ["train"]), (200, ["train"])],
                         ids=["refused", "outage", "accepted"])
def test_a_run_sends_its_own_saved_reports_and_learns_the_answer(install, trained, monkeypatch, retried, ran):
    """Prefect runs the flow in one process while another one replays reports. If that one
    sent the reports of a live run, the run would not know that they were refused."""
    gateway = install(sign_in=True, token=TOKEN)
    tried = []

    def script(path, body):
        transition = (body.get("step"), body.get("status"))
        if transition == ("validate-data", "succeeded"):
            tried.append(transition)
            if len(tried) > 1:
                return httpx.Response(retried)
        elif transition == ("train-model", "running"):
            assert _in_another_process(REPLAY, 401) == []
        return httpx.Response(503) if tried and path.endswith("/steps") else None

    gateway.script = script
    ticks = iter(range(0, 1_000_000, 500))
    monkeypatch.setattr(report_module.time, "monotonic", lambda: next(ticks))
    if ran:
        training.training_pipeline.fn("run-1", "prj-1")
    else:
        with pytest.raises(report_module.GatewayCredentialError, match="KIONGA_TOKEN"):
            training.training_pipeline.fn("run-1", "prj-1")
    assert trained == ran and len(tried) > 1


@pytest.mark.parametrize("end,ends", [("", 0), ("os._exit(9)", 9)], ids=["finished", "killed"])
def test_reports_of_an_ended_process_are_sent_by_the_next(install, end, ends):
    gateway = install(sign_in=True, token=TOKEN)
    assert _in_another_process(f'report.report_step("run-1", "train-model", "failed", "x")\n{end}', 503, ends)
    [saved], [lock] = _outbox_files("json"), _outbox_files("lock")
    assert saved.stat().st_mode & 0o777 == lock.stat().st_mode & 0o777 == 0o600
    assert report_module.replay_outbox() == {"delivered": 1, "rejected": 0, "pending": 0}
    assert gateway.steps() == [("train-model", "failed")]
    assert list(report_module._outbox_dir().iterdir()) == []


@pytest.mark.parametrize("answers,starts", [
    ((401,), False),       # refused in its own process
    ((503, 401), False),   # refused when the serving process sent it
    ((401, 503), False),   # an outage says nothing about the credential
    ((401, 200), True),    # accepted since
    ((503, 503), True),    # never refused
], ids=str)
def test_the_next_process_of_a_run_knows_about_a_refusal(install, monkeypatch, answers, starts):
    """A run can be resumed in a new process, and the gateway can be away by then."""
    gateway = install(sign_in=True, token=TOKEN)
    first, *replays = answers
    _in_another_process('report.report_step("run-1", "validate-data", "succeeded")', first)
    for status in replays:
        assert _in_another_process(REPLAY, status) == ["validate-data succeeded"]
    gateway.script = lambda path, body: httpx.Response(503)
    monkeypatch.setattr(report_module, "PROGRESS_DEADLINE_SECONDS", 0)
    if starts:
        report_module.report_step("run-1", "train-model", "running")
    else:
        with pytest.raises(report_module.GatewayCredentialError, match="KIONGA_TOKEN"):
            report_module.report_step("run-1", "train-model", "running")
    assert all(TOKEN not in path.read_text() for path in _outbox_files("lock"))
    # Once everything is accepted nothing is left behind.
    report_module._run_locks.close()
    gateway.script = lambda path, body: None
    report_module.replay_outbox()
    assert list(report_module._outbox_dir().iterdir()) == []


def test_an_accepted_report_clears_the_note_for_the_next_process(install, one_attempt, monkeypatch):
    gateway = install(sign_in=True, token=TOKEN)
    gateway.script = lambda path, body: gateway.refused()
    report_module.report_step("run-1", "validate-data", "succeeded")
    [lock] = _outbox_files("lock")
    assert "KIONGA_TOKEN" in lock.read_text()
    # The saved report still waits, but the gateway accepts the credential.
    gateway.requests.clear()
    gateway.script = lambda path, body: httpx.Response(503) if path.endswith("/steps") else None
    report_module.report_step("run-1", "train-model", "running")
    assert lock.read_text() == "" and _saved() == [("validate-data", "succeeded")]
    assert gateway.steps() == [("validate-data", "succeeded")]  # nothing overtakes it


@pytest.mark.parametrize("kind", ["pread", "pwrite"])
def test_a_note_that_cannot_be_used_is_no_permission(install, monkeypatch, capsys, kind):
    """Reading it fails: the refusal may be in it. Clearing it fails: the log says so."""
    gateway = install(sign_in=True, token=TOKEN)
    monkeypatch.setattr(report_module, "PROGRESS_DEADLINE_SECONDS", 0)
    monkeypatch.setattr(report_module, "CREDENTIAL_CHECK_SECONDS", 0)
    monkeypatch.setattr(report_module, "_terminal_deadline", lambda: 0)

    def broken(*_):
        raise OSError(5, "Input/output error")

    if kind == "pwrite":
        monkeypatch.setattr(report_module.os, "pwrite", broken)
        gateway.script = lambda path, body: gateway.refused()
        report_module.report_step("run-1", "validate-data", "succeeded")
        assert "note not updated" in capsys.readouterr().out
        return
    _in_another_process('report.report_step("run-1", "validate-data", "succeeded")', 401)
    monkeypatch.setattr(report_module.os, "pread", broken)
    gateway.script = lambda path, body: httpx.Response(503)
    with pytest.raises(report_module.GatewayCredentialError, match="KIONGA_TOKEN.*Input/output error"):
        report_module.report_step("run-1", "train-model", "running")


@pytest.mark.parametrize("reason", ["unreadable", "outage"])
def test_no_report_overtakes_a_saved_one(install, monkeypatch, reason):
    """The end of a first attempt that arrives after the start of the second would fail the run."""
    gateway = install(sign_in=True, token=TOKEN)
    monkeypatch.setattr(report_module, "CREDENTIAL_CHECK_SECONDS", 0)
    monkeypatch.setattr(report_module, "_terminal_deadline", lambda: 0)
    _save_report("train-model", 1)
    with monkeypatch.context() as broken:
        if reason == "unreadable":
            _unreadable(broken, OSError(5, "Input/output error"))
        else:
            gateway.script = lambda path, body: httpx.Response(503) if body.get("step") == "train-model" else None
        report_module.report_step("run-1", "evaluate", "running")
        report_module.report_step("run-1", "evaluate", "succeeded")
    assert {step for step, _ in gateway.steps()} <= {"train-model"}
    gateway.requests.clear()
    gateway.script = lambda path, body: None
    report_module.report_step("run-1", "register-model", "running")
    assert gateway.steps() == [("train-model", "succeeded"), ("evaluate", "succeeded"), ("register-model", "running")]
    assert _saved() == []


def test_a_final_report_waits_for_the_earlier_ones_until_its_deadline(install, monkeypatch):
    """An outage that ends within the deadline of the last report delays no report beyond it."""
    gateway = install(sign_in=True, token=TOKEN)
    monkeypatch.setattr(report_module, "_terminal_deadline", lambda: 60)
    clock = [0.0]
    monkeypatch.setattr(report_module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(report_module.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    _save_report("train-model", 1)
    gateway.script = lambda path, body: httpx.Response(503) if clock[0] < 20 else None
    report_module.report_step("run-1", "evaluate", "succeeded")
    assert _saved() == [] and gateway.steps()[-2:] == [("train-model", "succeeded"), ("evaluate", "succeeded")]
    _save_report("train-model", 2)
    gateway.script = lambda path, body: httpx.Response(503)
    began = clock[0]
    report_module.report_step("run-1", "evaluate", "succeeded")
    assert 40 <= clock[0] - began <= 60 and len(_saved()) == 2


@pytest.mark.parametrize(("status", "deadline"), [("running", 15), ("succeeded", 60)])
@pytest.mark.parametrize("answer", [200, 503])
def test_a_long_backlog_does_not_stretch_the_deadline(install, monkeypatch, status, deadline, answer):
    """Slow answers to 100 earlier reports count towards the deadline of the step that sends them."""
    gateway = install(sign_in=True, token=TOKEN)
    monkeypatch.setattr(report_module, "PROGRESS_DEADLINE_SECONDS", 15)
    monkeypatch.setattr(report_module, "_terminal_deadline", lambda: 60)
    clock = [0.0]
    monkeypatch.setattr(report_module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(report_module.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    for seq in range(1, 101):
        _save_report(f"node-{seq}", seq)

    def slow(path, body):
        clock[0] += 4
        return httpx.Response(answer) if path.endswith("/steps") else None

    gateway.script = slow
    report_module.report_step("run-1", "evaluate", status)
    assert clock[0] <= deadline + 2 * 4  # the request under way and one last one
    if answer == 200:
        assert clock[0] >= deadline - 4, "the time it has goes to the earlier reports"
    assert ("evaluate", status) not in gateway.steps(), "it must not overtake the ones that are left"
    assert (("evaluate", status) in _saved()) == (status == "succeeded")


def _report_elsewhere(monkeypatch, status: str, deadline: float = 0.2) -> threading.Thread:
    """evaluate reports in a thread of its own, which has a moment more than its deadline."""
    monkeypatch.setattr(report_module, "PROGRESS_DEADLINE_SECONDS", deadline)
    monkeypatch.setattr(report_module, "_terminal_deadline", lambda: deadline)
    step = threading.Thread(target=report_module.report_step, args=("run-1", "evaluate", status), daemon=True)
    step.start()
    step.join(deadline + 2)
    return step


@pytest.mark.parametrize("held", ["another step's backlog", "an earlier report of the step"])
@pytest.mark.parametrize("status", ["running", "succeeded"])
def test_a_wait_for_another_thread_ends_with_the_deadline(install, monkeypatch, status, held):
    gateway = install(sign_in=True, token=TOKEN)
    _save_report("train-model", 1)
    backlog = held == "another step's backlog"
    with report_module._saved_lock if backlog else _turn("run-1", "evaluate"):
        step = _report_elsewhere(monkeypatch, status)
        waited_too_long = step.is_alive()
    step.join(10)
    assert not waited_too_long
    assert gateway.steps() == []
    left = [("train-model", "succeeded")] + [("evaluate", "succeeded")] * (status == "succeeded")
    assert _saved() == left
    report_module.report_step("run-1", "register-model", "running")
    assert gateway.steps() == [*left, ("register-model", "running")]


@pytest.mark.parametrize("status", ["running", "succeeded"])
def test_a_step_never_waits_for_the_reports_of_other_steps(install, monkeypatch, status):
    """Many other steps are in the middle of a report."""
    gateway = install(sign_in=True, token=TOKEN)
    with contextlib.ExitStack() as others:
        for number in range(2, 500):
            others.enter_context(_turn("run-1", f"node-{number}"))
            others.enter_context(_turn(f"run-{number}", "evaluate"))
        step = _report_elsewhere(monkeypatch, status)
        waited = step.is_alive()
    step.join(10)
    assert not waited
    assert gateway.steps() == [("evaluate", status)] and _saved() == []


def test_nothing_is_kept_of_a_step_after_its_reports(install):
    install(sign_in=True, token=TOKEN)
    report_module.report_step("run-1", "evaluate", "running")
    report_module.report_step("run-1", "evaluate", "succeeded")
    assert not report_module._step_turns._active


def test_a_saved_report_waits_while_its_step_sends_an_earlier_one(install, monkeypatch):
    """Two attempts of one step end: the second is saved while the first is on its way."""
    gateway = install(sign_in=True, token=TOKEN)
    with _turn("run-1", "train-model"):
        _save_report("train-model", report_module._sequence.next("run-1"))
        assert not _report_elsewhere(monkeypatch, "running").is_alive()
        sent = []

        def replay():
            sent.append(report_module.replay_outbox())

        serving = threading.Thread(target=replay, daemon=True)
        serving.start()
        serving.join(10)
    assert sent == [{"delivered": 0, "rejected": 0, "pending": 1}]
    assert gateway.steps() == [] and _saved() == [("train-model", "succeeded")]


def _attempt(number: int, status: str = "succeeded") -> threading.Thread:
    """One attempt of evaluate reports from a thread of its own."""

    def report():
        with contextlib.suppress(report_module.GatewayCredentialError):
            report_module.report_step("run-1", "evaluate", status, attempt=number)

    thread = threading.Thread(target=report, daemon=True)
    thread.start()
    return thread


def _until(happened) -> None:
    end = time.monotonic() + 10
    while not happened():
        assert time.monotonic() < end
        threading.Event().wait(0.005)


def _waiting() -> int:
    """How many reports of evaluate have a number and are not done."""
    return len(report_module._step_turns._active.get(("run-1", "evaluate"), ()))


def _attempts(gateway) -> list[int]:
    return [body["attempt"] for path, body in gateway.requests if body.get("step") == "evaluate"]


def test_a_step_does_not_send_its_later_reports_first(install, monkeypatch):
    """The second attempt gives up waiting and is saved before the first one looks for saved reports."""
    gateway = install(sign_in=True, token=TOKEN)
    write = report_module._outbox_write

    def outbox_write(report, until):
        path = write(report, until)
        if report["payload"]["attempt"] == 1:
            monkeypatch.setattr(report_module, "_terminal_deadline", lambda: 0.05)
            second = _attempt(2)
            second.join(10)
            assert not second.is_alive()
        return path

    monkeypatch.setattr(report_module, "_outbox_write", outbox_write)
    report_module.report_step("run-1", "evaluate", "succeeded", attempt=1)
    assert _attempts(gateway) == [1] and _saved() == [("evaluate", "succeeded")]
    monkeypatch.setattr(report_module, "_terminal_deadline", lambda: 10)
    report_module.report_step("run-1", "evaluate", "succeeded", attempt=3)
    assert _attempts(gateway) == [1, 2, 3] and _saved() == []


@pytest.mark.parametrize("found", ["saved and on its way", "not saved yet"])
@pytest.mark.parametrize("sender", ["a later step", "the replay"])
def test_an_attempt_that_ends_during_a_scan_is_not_overtaken(install, sender, found):
    """The scan has passed the first attempt when that one gives up and leaves its report behind."""
    gateway = install(sign_in=True, token=TOKEN)

    def save(step, seq, attempt):
        return report_module._outbox_write({
            "run_id": "run-1", "payload": {"step": step, "status": "succeeded", "message": "", "attempt": attempt},
            "idempotency_key": report_module.report_key("run-1", step, attempt, "succeeded"), "seq": seq,
        }, 0)

    turn = _turn("run-1", "evaluate")
    first_turn = turn.__enter__()
    seq = first_turn.seq
    first = save("evaluate", seq, 1)
    report_module._sending[first] = first_turn
    save("train-model", report_module._sequence.next("run-1"), 1)
    save("evaluate", report_module._sequence.next("run-1"), 2)
    if found == "not saved yet":
        first.unlink()

    def give_up(path, body):
        if body.get("step") == "train-model" and _waiting():
            save("evaluate", seq, 1)
            report_module._sending.pop(first)
            turn.__exit__(None, None, None)

    gateway.script = give_up
    if sender == "the replay":
        assert report_module.replay_outbox()["pending"] == 1
        assert _attempts(gateway) == []
        report_module.replay_outbox()
    else:
        report_module.report_step("run-1", "register-model", "succeeded")
    assert _attempts(gateway) == [1, 2] and _saved() == []


@pytest.mark.parametrize("status", ["running", "succeeded"])
def test_an_interrupt_at_any_line_changes_no_other_turn(install, monkeypatch, status):
    """Ctrl-C can come between any two lines, and a future can keep its traceback, with every
    local value of the calls. The turn of the interrupted report ends all the same, and an
    earlier one of the step keeps its own. A report that was saved goes out before a later one."""
    gateway = install(sign_in=True, token=TOKEN)
    monkeypatch.setattr(report_module, "PROGRESS_DEADLINE_SECONDS", 0)
    # Their own lock: stopped where it lets go of a lock, the thread of this test keeps it.
    turns, kept = report_module._StepTurns(), []
    monkeypatch.setattr(report_module, "_step_turns", turns)
    followed = {"report_step", "join", "leave", "_earlier", "_sends", "<lambda>", "<genexpr>", "<listcomp>"}

    def give_up(_, report, terminal, *__):
        """Leave a terminal report in the outbox, as during an outage."""
        if terminal:
            report_module._outbox_write(report, 0)

    def interrupted_at(line):
        """Report a step and stop at that line, counted as they run. The lines that ran."""
        ran = []

        def trace(frame, event, _):
            if frame.f_code.co_filename != report_module.__file__ or frame.f_code.co_name not in followed:
                return None
            if event == "line":
                ran.append(frame.f_lineno)
                if len(ran) == line:
                    raise KeyboardInterrupt
            return trace

        before = sys.gettrace()
        sys.settrace(trace)
        try:
            report_module.report_step("run-1", "evaluate", status, attempt=1)
        except KeyboardInterrupt as error:
            kept.append(error)
        finally:
            sys.settrace(before)
        return len(ran)

    with monkeypatch.context() as only, _turn("run-1", "evaluate") as first:
        only.setattr(report_module, "_send_report", give_up)
        only.setattr(report_module, "_terminal_deadline", lambda: 0)
        lines = interrupted_at(0)
        for line in range(1, lines + 1):
            interrupted_at(line)
            later = report_module._sequence.next("run-1")
            assert turns.waits("run-1", "evaluate", later), f"line {line}: the earlier report lost its turn"
            first.over = True
            assert not turns.waits("run-1", "evaluate", later), f"line {line}: the interrupted report kept its turn"
            first.over = False
            held = [path.name for path in list(report_module._sending) if report_module._is_sent(path)]
            assert not held, f"line {line}: the interrupted report still counts as being sent"
        assert len(kept) == lines > 30, "every line was tried"
    assert not turns.waits("run-1", "evaluate", report_module._sequence.next("run-1"))
    saved = len(_saved())
    assert bool(saved) == (status == "succeeded")
    report_module.report_step("run-1", "evaluate", status, attempt=2)
    assert _attempts(gateway) == [1] * saved + [2] and _saved() == []
    assert not turns._active, "the next report tidies up"


def test_a_report_that_gave_up_waiting_is_not_overtaken_while_it_is_saved(install, monkeypatch):
    """The first attempt ends and a third one starts before the second has put its report away."""
    gateway = install(sign_in=True, token=TOKEN)
    sending, go_on, later = threading.Event(), threading.Event(), []

    def slow(path, body):
        if body.get("attempt") == 1:
            sending.set()
            go_on.wait(10)

    gateway.script = slow
    monkeypatch.setattr(report_module, "_terminal_deadline", lambda: 10)
    first = _attempt(1)
    assert sending.wait(10)
    kept = report_module._kept

    def keep(report):
        monkeypatch.setattr(report_module, "_terminal_deadline", lambda: 10)
        go_on.set()
        first.join(10)
        later.append(_attempt(3))
        _until(lambda: _waiting() == 2 or 3 in _attempts(gateway))  # it waits, or has overtaken
        return kept(report)

    monkeypatch.setattr(report_module, "_kept", keep)
    monkeypatch.setattr(report_module, "_terminal_deadline", lambda: 0.05)
    _attempt(2).join(10)
    later[0].join(10)
    assert _attempts(gateway) == [1, 2, 3] and _saved() == []


def test_the_failure_of_a_refused_start_comes_before_the_next_attempt(install, monkeypatch):
    gateway = install(sign_in=True, token=TOKEN)
    sending, go_on = threading.Event(), threading.Event()

    def refuse(path, body):
        if body.get("status") == "running":
            sending.set()
            go_on.wait(10)
        return gateway.refused()

    gateway.script = refuse
    first = _attempt(1, "running")
    assert sending.wait(10)
    second = _attempt(2)
    _until(lambda: _waiting() == 2)
    go_on.set()
    first.join(10)
    second.join(10)
    assert _saved() == [("evaluate", "failed"), ("evaluate", "succeeded")]


@pytest.mark.parametrize(("status", "answer"), [("running", 200), ("running", 401), ("succeeded", 200)])
def test_a_report_waits_once_for_a_run_that_another_process_holds(install, monkeypatch, status, answer):
    gateway = install(sign_in=True, token=TOKEN)
    monkeypatch.setattr(report_module, "PROGRESS_DEADLINE_SECONDS", 1)
    monkeypatch.setattr(report_module, "_terminal_deadline", lambda: 1)
    clock = [0.0]
    monkeypatch.setattr(report_module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(report_module.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    _save_report("train-model", 1)
    report_module._run_locks.close()
    monkeypatch.setattr(report_module._RunLocks, "_open", staticmethod(lambda path: None))
    if answer == 401:
        gateway.script = lambda path, body: gateway.refused()
        with pytest.raises(report_module.GatewayCredentialError, match="KIONGA_TOKEN"):
            report_module.report_step("run-1", "evaluate", status)
    else:
        report_module.report_step("run-1", "evaluate", status)
    assert report_module.RUN_LOCK_SECONDS <= clock[0] <= report_module.RUN_LOCK_SECONDS + 1
    assert gateway.steps() == [("evaluate", "succeeded")] * (status == "succeeded")
    assert _saved() == [("train-model", "succeeded")]


@pytest.mark.parametrize("moment", ["saved", "delivered"])
def test_a_parallel_step_does_not_send_the_same_report_too(install, monkeypatch, moment):
    """The other step reports just after the file is there, or just before it is removed."""
    gateway = install(sign_in=True, token=TOKEN)
    other, reported = "evaluate", []

    def report_other():
        if not reported:
            reported.append(other)
            step = threading.Thread(target=report_module.report_step, args=("run-1", other, "running"), daemon=True)
            step.start()
            step.join(10)
            assert not step.is_alive()

    write, unlink = report_module._outbox_write, Path.unlink

    def outbox_write(report, until):
        path = write(report, until)
        if moment == "saved":
            report_other()
        return path

    def remove(self, *args, **kwargs):
        if moment == "delivered" and self.suffix == ".json":
            report_other()
        return unlink(self, *args, **kwargs)

    monkeypatch.setattr(report_module, "_outbox_write", outbox_write)
    monkeypatch.setattr(Path, "unlink", remove)
    report_module.report_step("run-1", "train-model", "succeeded")
    assert sorted(gateway.steps()) == sorted([("train-model", "succeeded"), (other, "running")])
    assert _saved() == []


def test_a_refusal_note_that_cannot_be_cleared_needs_an_accepted_report(install, one_attempt, monkeypatch, capsys):
    """The next process still reads the old refusal, so an outage does not let it start work."""
    gateway = install(sign_in=True, token=TOKEN)
    monkeypatch.setattr(report_module, "_terminal_deadline", lambda: 0)
    monkeypatch.setattr(report_module, "PROGRESS_DEADLINE_SECONDS", 0)
    gateway.script = lambda path, body: gateway.refused()
    report_module.report_step("run-1", "validate-data", "succeeded")
    [lock] = _outbox_files("lock")

    def broken(*_):
        raise OSError(5, "Input/output error")

    with monkeypatch.context() as failing:
        failing.setattr(report_module.os, "ftruncate", broken)
        gateway.script = lambda path, body: httpx.Response(503) if path.endswith("/steps") else None
        report_module.report_step("run-1", "train-model", "running")
    assert "KIONGA_TOKEN" in lock.read_text() and "note not updated" in capsys.readouterr().out

    def next_process():
        report_module._run_locks.close()
        monkeypatch.setattr(report_module, "_refusals", report_module._Refusals())

    next_process()
    gateway.script = lambda path, body: httpx.Response(503)
    with pytest.raises(report_module.GatewayCredentialError, match="KIONGA_TOKEN"):
        report_module.report_step("run-1", "evaluate", "running")
    next_process()
    monkeypatch.setattr(report_module, "PROGRESS_DEADLINE_SECONDS", 15)
    gateway.script = lambda path, body: None
    report_module.report_step("run-1", "register-model", "running")
    assert gateway.steps()[-1] == ("register-model", "running") and _saved() == []
    assert lock.read_text() == ""


def test_without_the_outbox_a_final_report_is_sent_at_once(install, monkeypatch):
    gateway = install(sign_in=True, token=TOKEN)
    _save_report("train-model", 1)
    monkeypatch.setattr(report_module, "_outbox_write", lambda report, until: None)
    gateway.script = lambda path, body: httpx.Response(503) if body["step"] == "train-model" else None
    report_module.report_step("run-1", "evaluate", "succeeded")
    assert ("evaluate", "succeeded") in gateway.steps()


def test_a_run_that_ends_during_a_replay_keeps_its_order(install, monkeypatch):
    """The first report was skipped because the run went on. The second must not overtake it."""
    gateway = install(sign_in=True, token=TOKEN)
    for seq, step in enumerate(("validate-data", "train-model"), 1):
        _save_report(step, seq)
    [lock] = _outbox_files("lock")
    report_module._run_locks.close()
    run, real = report_module._RunLocks(), report_module._RunLocks.borrow
    assert run.hold(lock, 0)

    @report_module.contextmanager
    def borrow(self, path):
        with real(self, path) as free:
            yield free
        run.close()  # the flow ends here

    monkeypatch.setattr(report_module._RunLocks, "borrow", borrow)
    report_module.replay_outbox()
    assert gateway.steps() == []
    report_module.replay_outbox()
    assert gateway.steps() == [("validate-data", "succeeded"), ("train-model", "succeeded")]


def _unreadable(monkeypatch, error: Exception):
    real = Path.read_text

    def read_text(self, *args, **kwargs):
        if self.suffix == ".json":
            raise error
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)


@pytest.mark.parametrize("send", ["replay", "next step"])
def test_a_report_that_cannot_be_read_now_is_kept(install, monkeypatch, capsys, send):
    gateway = install(sign_in=True, token=TOKEN)
    _save_report("validate-data", 1)
    with monkeypatch.context() as broken:
        _unreadable(broken, OSError(5, "Input/output error"))
        if send == "replay":
            report_module.replay_outbox()
        else:
            report_module.report_step("run-1", "train-model", "running")
    assert "Input/output error" in capsys.readouterr().out
    assert _saved() == [("validate-data", "succeeded")]
    report_module.replay_outbox()
    assert ("validate-data", "succeeded") in gateway.steps() and _saved() == []


def test_only_the_owner_of_a_run_removes_a_damaged_report(install):
    install(sign_in=True, token=TOKEN)
    _save_report("validate-data", 1)
    [saved] = _outbox_files("json")
    saved.write_text("{")
    assert _in_another_process(REPLAY) == [] and saved.exists()
    report_module.replay_outbox()
    assert not saved.exists()


@pytest.mark.parametrize("status", [401, 503])
def test_one_waiting_run_does_not_hold_back_the_others(install, status):
    gateway = install(sign_in=True, token=TOKEN)
    for seq, run in enumerate(("run-1", "run-1", "run-2"), 1):
        report_module._outbox_write({
            "run_id": run, "payload": {"step": f"step-{seq}", "status": "succeeded", "message": ""},
            "idempotency_key": report_module.report_key(run, f"step-{seq}", 0, "succeeded"), "seq": seq,
        }, 0)
    tried = []

    def script(path, body):
        tried.append(body["step"])
        return httpx.Response(status if "/run-1/" in path else 200)

    gateway.script = script
    assert report_module.replay_outbox() == {"delivered": 1, "rejected": 0, "pending": 1}
    assert tried == ["step-1", "step-3"]
    assert _saved() == [("step-1", "succeeded"), ("step-2", "succeeded")]


def test_a_replay_during_an_outage_ends(install, monkeypatch):
    """Each run is tried on its own, so many waiting runs could take a long time."""
    gateway = install(sign_in=True, token=TOKEN)
    for seq in range(1, 6):
        report_module._outbox_write({
            "run_id": f"run-{seq}", "payload": {"step": "train", "status": "succeeded", "message": ""},
            "idempotency_key": report_module.report_key(f"run-{seq}", "train", 0, "succeeded"), "seq": seq,
        }, 0)
    clock = [0.0]

    def script(path, body):
        clock[0] += report_module.OUTBOX_REPLAY_INTERVAL_SECONDS / 2 + 1
        return httpx.Response(503)

    gateway.script = script
    monkeypatch.setattr(report_module.time, "monotonic", lambda: clock[0])
    assert report_module.replay_outbox()["pending"] == 2 and len(_saved()) == 5
    # The next passes go on with the others, also when the first ones never get through.
    for _ in range(2):
        report_module.replay_outbox()
    assert [path.split("/")[-2] for path, _ in gateway.requests] == ["run-1", "run-2", "run-3", "run-4", "run-5", "run-1"]


def test_reports_of_an_earlier_release_are_sent(install):
    """Their file name does not say which run they belong to."""
    gateway = install(sign_in=True, token=TOKEN)
    _save_report("validate-data", 1)
    [saved] = _outbox_files("json")
    saved.rename(saved.with_name(f"{saved.name[:21]}{saved.name[58:]}"))
    report_module.replay_outbox()
    assert gateway.steps() == [("validate-data", "succeeded")] and _outbox_files("json") == []


def test_a_run_id_never_leaves_the_outbox(install, one_attempt):
    gateway = install(sign_in=True, token=TOKEN)
    gateway.script = lambda path, body: gateway.refused()
    report_module.report_step("../run/1", "train-model", "failed", "x")
    assert len(_outbox_files("json")) == len(_outbox_files("lock")) == 1


def test_a_run_that_starts_again_takes_over_its_saved_reports(install):
    gateway = install(sign_in=True, token=TOKEN)
    _in_another_process('report.report_step("run-1", "train-model", "failed", "x", attempt=1)', 503)
    report_module.report_step("run-1", "train-model", "running", attempt=2)
    assert gateway.steps() == [("train-model", "failed"), ("train-model", "running")]
    assert _in_another_process(REPLAY) == [] and _saved() == []


def test_only_one_process_sends_the_reports_of_a_run(install):
    install(sign_in=True, token=TOKEN)
    _save_report("train-model", 1)
    assert _in_another_process(REPLAY) == []
    report_module._run_locks.close()
    assert _in_another_process(REPLAY) == ["train-model succeeded"]
    assert _in_another_process(REPLAY) == []


def test_a_lock_that_was_removed_meanwhile_is_not_a_lock(tmp_path, monkeypatch):
    """Tidying removes a lock file. A process that opened it before must not rely on it."""
    path, real, removed = tmp_path / "run.lock", report_module.fcntl.flock, []

    def flock(descriptor, how):
        if not removed:
            removed.append(path.unlink())
        real(descriptor, how)

    monkeypatch.setattr(report_module.fcntl, "flock", flock)
    locks, other = report_module._RunLocks(), report_module._RunLocks()
    assert locks.hold(path, 0) and path.exists()
    assert not other.hold(path, 0)
    with other.borrow(path) as free:
        assert not free
    assert path.exists()


def test_a_borrowed_run_can_be_kept(tmp_path):
    path = tmp_path / "run.lock"
    locks, other = report_module._RunLocks(), report_module._RunLocks()
    with locks.borrow(path) as free:
        assert free and not other.hold(path, 0) and locks.hold(path, 0)
    assert not other.hold(path, 0)
    with locks.borrow(path) as free:
        assert free
    assert path.exists()


@pytest.mark.parametrize("broken", ["replace", "open"])
def test_a_report_that_cannot_be_saved_leaves_nothing_behind(install, one_attempt, monkeypatch, capsys, broken):
    gateway = install(sign_in=True, token=TOKEN)
    gateway.script = lambda path, body: gateway.refused()

    def fail(*_):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(report_module.os, broken, fail)
    for _ in range(2):
        report_module.report_step("run-1", "validate-data", "succeeded")
    monkeypatch.undo()
    printed = capsys.readouterr().out
    assert "No space left on device" in printed and "step report lost" in printed and "kept" not in printed


def test_failed_saves_do_not_pile_up(install, monkeypatch):
    install(sign_in=True, token=TOKEN)
    _save_report("validate-data", 1)
    with monkeypatch.context() as broken:
        broken.setattr(report_module.os, "replace", lambda *_: (_ for _ in ()).throw(OSError(28, "full")))
        for seq in range(2, 5):
            _save_report("train-model", seq)
    assert _outbox_files("tmp") == [] and len(_outbox_files("json")) == 1
    old, new = (report_module._outbox_dir() / name for name in ("a.tmp", "b.tmp"))
    for path, age in ((old, report_module.PARTIAL_FILE_SECONDS + 60), (new, 0)):
        path.write_text("partial")
        os.utime(path, (time.time() - age, time.time() - age))
    report_module.replay_outbox()
    assert _outbox_files("tmp") == [new]


def test_an_accepted_run_does_not_regain_an_old_refusal(install, one_attempt, monkeypatch):
    """Another step of the run is accepted while this one waits for its answer."""
    gateway = install(sign_in=True, token=TOKEN)
    report_module._refusals.add("run-1", report_module.credential_error(401, "report runs"))
    monkeypatch.setattr(report_module, "PROGRESS_DEADLINE_SECONDS", 0)
    real = report_module._refusals.get

    def get(run_id):
        earlier = real(run_id)
        report_module._refusals.clear(run_id)
        return earlier

    gateway.script = lambda path, body: httpx.Response(503)
    with monkeypatch.context() as patch:
        patch.setattr(report_module._refusals, "get", get)
        with pytest.raises(report_module.GatewayCredentialError):
            report_module.report_step("run-1", "train-model", "running")
    report_module.report_step("run-1", "evaluate", "running")


def test_one_run_does_not_stop_for_the_refusal_of_another():
    refusals = report_module._Refusals(keep=2)
    for run in ("run-1", "run-2", "run-3"):
        refusals.add(run, report_module.credential_error(401, "report runs"))
    assert refusals.get("run-1") is None and refusals.get("run-3") and refusals.get("other") is None
    refusals.clear("run-3")
    assert refusals.get("run-3") is None and refusals.get("run-2")


@pytest.mark.parametrize("answer,saved", [
    (400, [("train-model", "failed")]),  # the gateway read the first report and said no
    (503, [("validate-data", "succeeded"), ("train-model", "failed")]),
])
def test_a_refused_replay_stops_only_its_own_run(install, one_attempt, monkeypatch, answer, saved):
    """Each run is judged by its own reports."""
    gateway = install(sign_in=True, token=TOKEN)
    _save_report("validate-data", 1)
    gateway.script = lambda path, body: gateway.refused()
    report_module.replay_outbox(deadline=0)

    gateway.script = lambda path, body: httpx.Response(answer)
    monkeypatch.setattr(report_module, "PROGRESS_DEADLINE_SECONDS", 0)
    report_module.report_step("run-2", "train-model", "running")
    with pytest.raises(report_module.GatewayCredentialError, match="KIONGA_TOKEN"):
        report_module.report_step("run-1", "train-model", "running")
    assert _saved() == saved

    # Accepted once, the run is an ordinary one again.
    gateway.script = lambda path, body: None
    report_module.report_step("run-1", "train-model", "running")
    gateway.script = lambda path, body: httpx.Response(answer)
    report_module.report_step("run-1", "evaluate", "running")


def test_a_long_outage_with_immediate_retries_does_not_end_the_run(install, monkeypatch):
    gateway = install(sign_in=True, token=TOKEN)
    left = [1500]

    def script(path, body):
        left[0] -= 1
        return httpx.Response(503, headers={"Retry-After": "0"}) if left[0] else None

    gateway.script = script
    report_module.report_step("run-1", "validate-data", "succeeded")
    assert left == [0] and _saved() == []


@pytest.mark.parametrize("status", [408, 425, 429])
def test_a_report_the_gateway_did_not_take_is_kept(install, monkeypatch, status):
    gateway = install(sign_in=True, token=TOKEN)
    gateway.script = lambda path, body: httpx.Response(status)
    _save_report("train-model", 1)
    assert report_module.replay_outbox(deadline=0)["pending"] == 1
    assert _saved() == [("train-model", "succeeded")]
    gateway.script = lambda path, body: None
    assert report_module.replay_outbox(deadline=0)["delivered"] == 1
    assert _saved() == []


@pytest.mark.parametrize("wait", ["NaN", "inf", "-inf", "1e999", "-5", "soon"])
def test_an_unusable_retry_wait_does_not_end_the_run(install, monkeypatch, wait):
    gateway = install(sign_in=True, token=TOKEN)
    answers = [httpx.Response(503, headers={"Retry-After": wait})]
    gateway.script = lambda path, body: answers.pop() if answers else None
    waits = []
    monkeypatch.setattr(report_module.time, "sleep", waits.append)
    report_module.report_step("run-1", "validate-data", "succeeded")
    assert _saved() == [] and len(waits) == 1 and 0 <= waits[0] <= 1


def test_a_short_token_is_masked(install, monkeypatch):
    gateway = install(sign_in=False, token="abcde")
    monkeypatch.setenv("API_KEY", "local")
    report_module.report_step("run-1", "train-model", "succeeded", "sent abcde to local")
    report_module.report_training_output("run-1", "train-model", "sent abcde to local")
    sent = json.dumps(gateway.requests)
    assert "abcde" not in sent and sent.count("sent *** to local") == 2
    assert report_module.runner_redactor().extend(["another-secret"]).redact("abcde another-secret") == "*** ***"


def test_a_refused_failure_report_does_not_hide_the_failure(install, trained, monkeypatch):
    gateway = install(sign_in=True, token=TOKEN)
    gateway.refuse_from("train-model", "failed")

    def broken(data):
        raise ValueError("the data is unusable")

    monkeypatch.setattr(training, "train_model", broken)
    with pytest.raises(ValueError, match="the data is unusable"):
        training.training_pipeline.fn("run-1", "prj-1")
    assert _saved() == [("train-model", "failed")]


def test_an_outage_during_a_run_does_not_stop_it(install, trained, monkeypatch):
    gateway = install(sign_in=True, token=TOKEN)
    gateway.script = lambda path, body: httpx.Response(503) if path.endswith("/steps") else None
    ticks = iter(range(0, 1_000_000, 500))
    monkeypatch.setattr(report_module.time, "monotonic", lambda: next(ticks))
    assert training.training_pipeline.fn("run-1", "prj-1")["accuracy"] > 0.8
    assert [status for _, status in _saved()] == ["succeeded"] * 4


def test_a_token_revoked_during_a_container_stops_the_next_container(install, monkeypatch):
    gateway = install(sign_in=True, token=TOKEN)
    gateway.refuse_from("extract", "succeeded")
    clients = []

    def docker_client():
        clients.append(FakeDockerClient([(0, [b"done\n"])]))
        return clients[-1]

    class Done:
        def __init__(self, outcome):
            self.outcome = outcome

        def result(self):
            if isinstance(self.outcome, Exception):
                raise self.outcome
            return self.outcome

    def submit(*args):
        try:
            return Done(definition_module.run_container_job.fn(*args))
        except Exception as error:
            return Done(error)

    monkeypatch.setattr(definition_module, "_docker_client", docker_client)
    monkeypatch.setattr(definition_module.run_container_job, "submit", submit)
    jobs = [
        container_job(name="extract", depends_on=[], resources={}),
        container_job(name="train", depends_on=["extract"], resources={}),
        container_job(name="publish", depends_on=["train"], resources={}),
    ]
    with pytest.raises(definition_module.ContainerJobError, match="KIONGA_TOKEN"):
        definition_module.pipeline_definition.fn("run-1", "prj-1", {}, {"jobs": jobs})
    assert [len(client.containers.created) for client in clients] == [1, 0]
    assert _saved() == [("extract", "succeeded"), ("train", "failed"), ("publish", "skipped")]


def test_a_redirect_is_neither_an_accepted_credential_nor_a_delivery(install, one_attempt, monkeypatch):
    """A sign-in proxy in front of the gateway answers with a redirect to its login page."""
    gateway = install(sign_in=True, token=TOKEN)
    gateway.script = lambda path, body: httpx.Response(302, headers={"Location": "http://login"})
    _save_report("evaluate", 1)
    assert report_module.check_gateway_credential() is False
    assert report_module.replay_outbox(deadline=0) == {"delivered": 0, "rejected": 0, "pending": 1}
    assert _saved() == [("evaluate", "succeeded")]

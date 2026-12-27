"""Step reporting from inside executing pipelines.

Each flow reports its own step transitions to the control plane
(``POST /api/v1/pipelines/runs/{id}/steps``), which recomputes run status and
progress deterministically. A gateway outage never fails a run. A refused
credential (401 or 403) does: no step starts after one, because nothing it did would
reach Kionga. ``check_gateway_credential`` asks before the first step, and a refused
``running`` report stops the run later. After a refused report of any kind, the next
step starts only if the gateway accepts its ``running`` report. Reporting is reliable:

- Every report carries an ``Idempotency-Key`` (uuid5 of run, step, attempt and
  status), so a retried request names the same logical report, and an
  ``X-Kionga-Report-Seq`` header that increases strictly per run.
- Transitions of one step are sent one at a time in the order they happened, so
  a late ``running`` can never overtake that step's ``succeeded``.
- 5xx, 408, 425, 429, redirects and transport errors are retried with exponential backoff and
  jitter up to a deadline; other 4xx responses are not retried.
- Diagnostics give a status code or an error type, never what the gateway or a proxy
  answered: that text can quote the request, credential included.
- Terminal reports (succeeded, failed, skipped) are written to an on-disk outbox
  before sending and removed once the gateway accepts or rejects them, so a report
  lost to a gateway outage, a refused credential or a runner restart is replayed at
  startup and every minute.

The idempotency key and sequence travel as headers because the gateway rejects
unknown JSON fields in the report body.
"""

from __future__ import annotations

import json
import math
import os
import random
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from contextlib import contextmanager, suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx

from .redact import Redactor, runner_redactor

TERMINAL_STATUSES = frozenset({"succeeded", "failed", "skipped"})
REPORT_NAMESPACE = uuid.UUID("6f6b8a52-58f5-4b55-9d0e-0c6a3f1e2b7d")
OUTBOX_VARIABLE = "KIONGA_PIPELINE_REPORT_OUTBOX"
DEADLINE_VARIABLE = "KIONGA_PIPELINE_REPORT_DEADLINE_SECONDS"
DEFAULT_TERMINAL_DEADLINE_SECONDS = 120.0
MAX_TERMINAL_DEADLINE_SECONDS = 3600.0
PROGRESS_DEADLINE_SECONDS = 15.0
BACKOFF_BASE_SECONDS = 0.5
BACKOFF_CAP_SECONDS = 15.0
REQUEST_TIMEOUT_SECONDS = 5.0
OUTBOX_REPLAY_INTERVAL_SECONDS = 60.0
# A refusal is normally removed with the next accepted report of its run. One whose run
# never reports again is removed after this time.
REFUSAL_KEPT_SECONDS = 30 * 24 * 3600.0
CREDENTIAL_CHECK_SECONDS = 5.0
# Stands in for a run ID at startup. The gateway checks the caller before it looks
# the run up, so "run not found" is the answer to an accepted credential.
CREDENTIAL_CHECK_RUN = "credential-check"
# Longest result line of an in-process step, in the run log and in the step message.
MAX_RESULT_CHARS = 512

_client_lock = threading.Lock()
_shared_client: httpx.Client | None = None


def _client() -> httpx.Client:
    """One connection-reusing client for every report from this process."""
    global _shared_client
    with _client_lock:
        if _shared_client is None:
            _shared_client = httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS)
        return _shared_client


class _Sequence:
    """Strictly increasing per-run sequence numbers.

    Seeded from the wall clock in microseconds, so numbers also keep increasing
    across a runner restart; the per-run counter guarantees strictness when two
    threads report within the same microsecond.
    """

    def __init__(self, clock: Callable[[], int] = time.time_ns, keep: int = 4096):
        self._clock, self._keep = clock, keep
        self._last: OrderedDict[str, int] = OrderedDict()
        self._lock = threading.Lock()

    def next(self, run_id: str) -> int:
        with self._lock:
            value = max(self._last.get(run_id, 0) + 1, self._clock() // 1000)
            self._last[run_id] = value
            self._last.move_to_end(run_id)
            while len(self._last) > self._keep:
                self._last.popitem(last=False)
            return value


_sequence = _Sequence()
# Striped locks serialise the transitions of one step without a lock per step.
_step_locks = tuple(threading.Lock() for _ in range(64))


def _step_lock(run_id: str, step: str) -> threading.Lock:
    return _step_locks[hash((run_id, step)) % len(_step_locks)]


def report_key(run_id: str, step: str, attempt: Any, status: str) -> str:
    """Idempotency key of one logical step transition."""
    return str(uuid.uuid5(REPORT_NAMESPACE, "\x1f".join([run_id, step, str(attempt or 0), status])))


def _terminal_deadline() -> float:
    try:
        configured = float(os.environ.get(DEADLINE_VARIABLE, DEFAULT_TERMINAL_DEADLINE_SECONDS))
    except ValueError:
        configured = DEFAULT_TERMINAL_DEADLINE_SECONDS
    return min(max(configured, 1.0), MAX_TERMINAL_DEADLINE_SECONDS)


def _outbox_dir() -> Path | None:
    """Outbox directory; KIONGA_PIPELINE_REPORT_OUTBOX="" disables it."""
    configured = os.environ.get(OUTBOX_VARIABLE)
    if configured is None:
        return Path.home() / ".kionga" / "report-outbox"
    return Path(configured) if configured.strip() else None


def _outbox_write(report: dict[str, Any]) -> Path | None:
    return _outbox_save(f"{report['seq']:020d}-{report['idempotency_key']}.json", json.dumps(report))


def _outbox_save(name: str, text: str) -> Path | None:
    """Write one private file in the outbox, whole or not at all."""
    directory = _outbox_dir()
    if directory is None:
        return None
    try:
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        path = directory / name
        # Two processes may save the same name at once.
        temporary = directory / f"{path.stem}.{os.getpid()}-{threading.get_ident()}.tmp"
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "w") as handle:
            handle.write(text)
        os.replace(temporary, path)
        return path
    except OSError as error:
        print(f"step report outbox unavailable ({directory}): {error.strerror or type(error).__name__}")
        return None


def auth_headers() -> dict[str, str]:
    """Who is calling. The credential is read at send time, so a replayed report
    uses the current one and the outbox never stores one."""
    headers = {"X-Kionga-Actor": "pipeline-engine"}
    if token := os.environ.get("KIONGA_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _headers(report: dict[str, Any]) -> dict[str, str]:
    return {
        **auth_headers(),
        "Idempotency-Key": report["idempotency_key"],
        "X-Kionga-Report-Seq": str(report["seq"]),
    }


class GatewayCredentialError(RuntimeError):
    """The gateway does not let this runner act."""


def credential_error(status: int | None, action: str) -> GatewayCredentialError:
    """Plain words for a refused credential: names KIONGA_TOKEN, never its value.
    No status means the value cannot be sent at all."""
    if status is None:
        problem = "KIONGA_TOKEN ends in a space or line break, or has a character that cannot be sent"
    elif os.environ.get("KIONGA_TOKEN"):
        problem = f"Kionga refused the KIONGA_TOKEN set on the pipeline runner (HTTP {status})"
    else:
        problem = f"Kionga requires sign-in and KIONGA_TOKEN is not set on the pipeline runner (HTTP {status})"
    return GatewayCredentialError(
        f"{problem}, so the runner cannot {action}. Set KIONGA_TOKEN to the gateway's "
        "KIONGA_INTERNAL_TOKEN and restart the runner."
    )


def credential_refused(response: httpx.Response) -> bool:
    return response.status_code in (401, 403)


def _answered(response: httpx.Response) -> bool:
    """The gateway read the request and said no. A redirect is not that: it comes from
    something in front of it, such as a sign-in proxy, and nothing was stored. 408
    (timeout), 425 (too early) and 429 (too many requests) ask for another try."""
    return 400 <= response.status_code < 500 and response.status_code not in (408, 425, 429)


class _Refusals:
    """Runs with a refused report and none accepted since, so an outage or an error of a
    proxy that follows does not look like a gateway that would accept the next one.

    Prefect runs each flow in a process of its own, and saved reports are sent again by
    the serving process, so a refusal is a file in the outbox that both can see. Without
    an outbox nothing is sent again, and the memory of the flow's process is enough."""

    def __init__(self, keep: int = 4096):
        self._runs: OrderedDict[str, str] = OrderedDict()
        self._keep, self._lock = keep, threading.Lock()

    @staticmethod
    def _name(run_id: str) -> str:
        return f"{uuid.uuid5(REPORT_NAMESPACE, run_id)}.refused"

    def add(self, run_id: str, refusal: GatewayCredentialError) -> None:
        if _outbox_save(self._name(run_id), str(refusal)):
            return
        with self._lock:
            self._runs[run_id] = str(refusal)
            self._runs.move_to_end(run_id)
            while len(self._runs) > self._keep:
                self._runs.popitem(last=False)

    def get(self, run_id: str) -> GatewayCredentialError | None:
        with self._lock:
            text = self._runs.get(run_id)
        if text is None and (directory := _outbox_dir()):
            try:
                text = (directory / self._name(run_id)).read_text()
            except (OSError, ValueError):
                return None
        return None if text is None else GatewayCredentialError(text)

    def clear(self, run_id: str) -> None:
        with self._lock:
            self._runs.pop(run_id, None)
        if directory := _outbox_dir():
            with suppress(OSError):
                (directory / self._name(run_id)).unlink()

    @staticmethod
    def prune(directory: Path) -> None:
        for path in directory.glob("*.refused"):
            with suppress(OSError):
                if time.time() - path.stat().st_mtime > REFUSAL_KEPT_SECONDS:
                    path.unlink()


_refusals = _Refusals()


def check_gateway_credential(run_id: str = "") -> bool:
    """Ask the gateway whether this runner may report, before any work starts.

    Posts an empty log batch: it passes the same sign-in and role checks as every
    report and stores nothing. (GET /health is public and GET /me answers callers
    that may not report, so neither proves it.) A gateway without sign-in accepts
    it with no token.

    Raises GatewayCredentialError when the gateway refuses the caller. Returns
    False when it gave no answer within CREDENTIAL_CHECK_SECONDS, which is an
    outage and not a refusal; the caller carries on.
    """
    gateway = os.environ.get("KIONGA_URL")
    if not gateway:
        return True
    token = os.environ.get("KIONGA_TOKEN", "")
    # The HTTP library would refuse these and quote the value in its error.
    if token != token.rstrip() or not (token.isascii() and token.isprintable()):
        raise credential_error(None, "report runs")
    url = f"{gateway.rstrip('/')}/api/v1/pipelines/runs/{run_id or CREDENTIAL_CHECK_RUN}/logs"
    end = time.monotonic() + CREDENTIAL_CHECK_SECONDS
    delay = BACKOFF_BASE_SECONDS
    while True:
        try:
            response = _client().post(url, json={"entries": []}, headers=auth_headers())
        except (httpx.HTTPError, httpx.InvalidURL) as error:
            reason = type(error).__name__
        else:
            if credential_refused(response):
                raise credential_error(response.status_code, "report runs")
            if response.is_success or _answered(response):
                return True
            reason = f"HTTP {response.status_code}"
        if time.monotonic() + delay > end:
            print(f"Kionga gave no answer to the KIONGA_TOKEN check: {reason}")
            return False
        time.sleep(delay)
        delay *= 2


def _retry_after(response: httpx.Response) -> float | None:
    try:
        seconds = float(response.headers.get("Retry-After", ""))
    except ValueError:
        return None
    return max(seconds, 0.0) if math.isfinite(seconds) else None


def _deliver(gateway: str, report: dict[str, Any], deadline: float) -> str:
    """Send one report. Returns "delivered", "rejected" (a non-retryable
    answer) or "pending" (the deadline passed while the gateway was failing). Raises
    GatewayCredentialError when the credential is refused: that says nothing about the
    report, which can still be delivered with the right one."""
    sleep, clock = time.sleep, time.monotonic
    url = f"{gateway.rstrip('/')}/api/v1/pipelines/runs/{report['run_id']}/steps"
    label = f"{report['payload']['step']} -> {report['payload']['status']}"
    end = clock() + deadline
    failures = 0
    while True:
        wait: float | None = None
        try:
            response = _client().post(url, json=report["payload"], headers=_headers(report))
        except (httpx.HTTPError, httpx.InvalidURL) as error:
            reason = type(error).__name__
        else:
            if response.is_success:
                return "delivered"
            if credential_refused(response):
                raise credential_error(response.status_code, "report runs")
            if _answered(response):
                print(f"step report rejected ({label}): HTTP {response.status_code}")
                return "rejected"
            reason, wait = f"HTTP {response.status_code}", _retry_after(response)
        failures += 1
        backoff = min(BACKOFF_CAP_SECONDS, BACKOFF_BASE_SECONDS * 2 ** min(failures - 1, 16))
        # Full jitter spreads retries from concurrent nodes; not security relevant.
        delay = wait if wait is not None else random.uniform(0, backoff)  # nosec B311
        remaining = end - clock()
        if delay > remaining:
            print(f"step report pending after {failures} attempts ({label}): {reason}")
            return "pending"
        sleep(delay)


def report_step(run_id: str, step: str, status: str, message: str = "", **facts) -> None:
    """Report a step transition. Optional facts: attempt, exit_code,
    workload_kind, workload_id, image_digest, at (ISO-8601 UTC).

    Raises GatewayCredentialError when the gateway refuses the credential of a
    ``running`` report, or does not accept it after it refused an earlier one of this
    run, so the step does not start; its failure is kept in the outbox.
    A refused terminal report is kept there too, without an error: that step is over,
    and the next one stops at its own ``running`` report."""
    gateway = os.environ.get("KIONGA_URL")
    if not gateway or not run_id:
        return
    payload = {"step": step, "status": status, "message": runner_redactor().redact(message)}
    payload.update({key: value for key, value in facts.items() if value is not None})
    terminal = status in TERMINAL_STATUSES
    with _step_lock(run_id, step):
        report = {
            "run_id": run_id,
            "payload": payload,
            "idempotency_key": report_key(run_id, step, facts.get("attempt"), status),
            "seq": _sequence.next(run_id),
        }
        path = _outbox_write(report) if terminal else None
        try:
            outcome = _deliver(gateway, report, _terminal_deadline() if terminal else PROGRESS_DEADLINE_SECONDS)
            if outcome == "delivered":
                _refusals.clear(run_id)
            elif not terminal and (earlier := _refusals.get(run_id)):
                raise earlier
        except GatewayCredentialError as refusal:
            _refusals.add(run_id, refusal)
            if terminal:
                print(f"step report kept for later ({step} -> {status}): {refusal}")
                return
            _outbox_write({
                "run_id": run_id,
                "payload": {**payload, "status": "failed", "message": f"Not started. {refusal}"},
                "idempotency_key": report_key(run_id, step, facts.get("attempt"), "failed"),
                "seq": _sequence.next(run_id),
            })
            raise
        if path is not None and outcome != "pending":
            path.unlink(missing_ok=True)


def replay_outbox(deadline: float | None = None) -> dict[str, int]:
    """Resend terminal reports a previous runner process could not deliver,
    oldest first. Stops at the first report that is still pending or whose
    credential is refused, and keeps the rest, so the gateway receives them in their
    original order. Both count as pending."""
    counts = {"delivered": 0, "rejected": 0, "pending": 0}
    directory, gateway = _outbox_dir(), os.environ.get("KIONGA_URL")
    if directory is None or not gateway or not directory.is_dir():
        return counts
    _refusals.prune(directory)
    for path in sorted(directory.glob("*.json")):
        try:
            report = json.loads(path.read_text())
            _ = (report["payload"]["step"], report["run_id"], int(report["seq"]), report["idempotency_key"])
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"discarding unreadable step report {path.name}: {type(error).__name__}")
            path.unlink(missing_ok=True)
            continue
        try:
            outcome = _deliver(gateway, report, _terminal_deadline() if deadline is None else deadline)
        except GatewayCredentialError as refusal:
            print(f"step reports kept for later: {refusal}")
            _refusals.add(report["run_id"], refusal)
            outcome = "pending"
        if outcome == "delivered":
            _refusals.clear(report["run_id"])
        counts[outcome] += 1
        if outcome == "pending":
            break
        path.unlink(missing_ok=True)
    return counts


def replay_outbox_forever(stop: threading.Event, interval: float = OUTBOX_REPLAY_INTERVAL_SECONDS) -> None:
    """Replay at startup and then periodically, so a run whose final report
    outlasted its retry deadline finishes once the gateway is back, without
    waiting for a runner restart. A report still being sent may go out twice with
    the same Idempotency-Key; applying the same transition again is harmless."""
    while True:
        try:
            counts = replay_outbox()
            if counts["delivered"] or counts["rejected"]:
                print(f"replayed undelivered step reports: {counts}")
        except Exception as error:  # reporting never takes the runner down
            print(f"step report replay failed: {type(error).__name__}")
        if stop.wait(interval):
            return


class StepResult:
    """What one in-process step computed, for the run log and the step output."""

    def __init__(self, run_id: str, step: str):
        self.run_id, self.step, self.message = run_id, step, ""

    def result(self, message: str) -> None:
        self.message = _result_line(message)
        report_training_output(self.run_id, self.step, self.message)


def _result_line(message: str) -> str:
    """Masked before it is cut, so no part of a secret is left at the end."""
    return runner_redactor().redact(message)[:MAX_RESULT_CHARS]


@contextmanager
def reported_step(run_id: str, step: str):
    """running -> succeeded/failed bracket around one pipeline step. The step
    calls result() on the yielded object to show what it computed; the message
    goes to the run log at once and to the step output when the step succeeds.

    Prefect logs and stores the exception a step raises, with its causes, so one that
    holds a credential is replaced by a masked one."""
    report_step(run_id, step, "running")
    output = StepResult(run_id, step)
    try:
        yield output
    except Exception as error:
        report_step(run_id, step, "failed", str(error))
        redactor, text = runner_redactor(), "".join(traceback.format_exception(error))
        if redactor.redact(text) != text:
            raise RuntimeError(redactor.redact(f"{type(error).__name__}: {error}")) from None
        raise
    report_step(run_id, step, "succeeded", output.message)


def report_training_output(run_id: str, step: str, message: str) -> None:
    """One bounded, redacted result for an in-process Prefect training task."""
    if run_id:
        _post_logs(run_id, [{
            "ts": datetime.now(timezone.utc).isoformat(),
            "node": step, "attempt": 1, "workload_kind": "prefect-task",
            "message": _result_line(message),
        }])


class LogShipper:
    """Batches node output to the control plane's log store.

    Lines are sent at most every `interval` seconds or `batch` lines, from a
    background thread, so a slow gateway never blocks the container. Like
    step reports, shipping is best-effort: failures are printed and dropped
    rather than failing the run.
    """

    def __init__(self, run_id: str, node: str, attempt: int, workload_id: str = "",
                 batch: int = 200, interval: float = 1.0, post=None, redactor: Redactor | None = None):
        self.run_id, self.node, self.attempt, self.workload_id = run_id, node, attempt, workload_id
        self.redactor = redactor if redactor is not None else runner_redactor()
        self.batch, self.interval = batch, interval
        self._post = post or _post_logs
        self._pending: list[dict] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def add(self, message: str, stream: str = "", partial: bool = False) -> None:
        """Queue one line. `partial` marks a line cut at a length cap, so a
        trailing fragment of a secret is masked as well."""
        message = self.redactor.redact(message, partial_end=partial)
        entry = {"ts": datetime.now(timezone.utc).isoformat(), "node": self.node, "attempt": self.attempt,
                 "workload_kind": "docker-container", "workload_id": self.workload_id, "message": message}
        if stream:
            entry["stream"] = stream
        with self._lock:
            self._pending.append(entry)
            full = len(self._pending) >= self.batch
        if full:
            self.flush()

    def flush(self) -> None:
        with self._lock:
            entries, self._pending = self._pending, []
        for start in range(0, len(entries), 500):
            self._post(self.run_id, entries[start:start + 500])

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self.flush()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        self.flush()


def _post_logs(run_id: str, entries: list[dict]) -> None:
    gateway = os.environ.get("KIONGA_URL")
    if not gateway or not run_id or not entries:
        return
    try:
        response = httpx.post(f"{gateway.rstrip('/')}/api/v1/pipelines/runs/{run_id}/logs",
                              json={"entries": entries}, headers=auth_headers(), timeout=10)
    except (httpx.HTTPError, httpx.InvalidURL) as error:
        print(f"log shipping failed ({len(entries)} lines): {type(error).__name__}")
        return
    # A refused credential stops the run at the next step report, not here.
    if credential_refused(response):
        _refusals.add(run_id, credential_error(response.status_code, "report runs"))
    if not response.is_success:
        print(f"log shipping failed ({len(entries)} lines): HTTP {response.status_code}")

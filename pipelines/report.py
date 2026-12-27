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
  before sending and removed once the gateway accepts or rejects them, so none is lost
  to a gateway outage, a refused credential or a runner restart.
- While a run's process lives, only that process sends its saved reports: before its next
  one, so they stay in order and it learns of every refusal itself. The serving process
  sends those of ended processes, at startup and every minute. A process that takes a
  run over reads in its lock file whether the gateway refused the last report.

The idempotency key and sequence travel as headers because the gateway rejects
unknown JSON fields in the report body.
"""

from __future__ import annotations

import fcntl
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
# How long a report waits for its run's lock. The serving process holds it for one
# request at a time, and only when the run's previous process has ended.
RUN_LOCK_SECONDS = 30.0
# A process that was killed while it saved a report leaves a partial file behind.
PARTIAL_FILE_SECONDS = 3600.0
NOTE_BYTES = 1024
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

    def next(self, run_id: str, count: int = 1) -> int:
        """The next number, and nobody else gets the ones up to count after it."""
        with self._lock:
            value = max(self._last.get(run_id, 0) + 1, self._clock() // 1000)
            self._last[run_id] = value + count - 1
            self._last.move_to_end(run_id)
            while len(self._last) > self._keep:
                self._last.popitem(last=False)
            return value


_sequence = _Sequence()


class _Turn:
    """The place of one report among the reports of its step."""

    seq = 0
    over = False


class _StepTurns:
    """The reports of one step take turns, in the order they were made. Other steps never wait.

    A report gets its sequence number as it joins, and stays until it is sent, saved or
    dropped. A lock would not keep the order: whoever gets it next may have come later.
    The number after its own is for the failure of a step that may not start.

    An interrupt can stop every call here half way, also leave. So the caller marks its turn
    as over itself, and a turn that is over holds nobody up, wherever it is still listed."""

    def __init__(self):
        self._active: dict[tuple[str, str], list[_Turn]] = {}
        self._changed = threading.Condition()

    def join(self, turn: _Turn, run_id: str, step: str, until: float) -> bool:
        """Wait until then for the earlier reports of the step. Says whether they are done."""
        with self._changed:
            turn.seq = _sequence.next(run_id, 2)
            self._active.setdefault((run_id, step), []).append(turn)
            return self._changed.wait_for(
                lambda: not self._earlier(run_id, step, turn.seq), max(0.0, until - time.monotonic())
            )

    def leave(self, turn: _Turn, run_id: str, step: str) -> None:
        with self._changed:
            turn.over = True
            active = self._active.get((run_id, step), [])
            active[:] = [other for other in active if not other.over]
            if not active:
                self._active.pop((run_id, step), None)
            self._changed.notify_all()

    def _earlier(self, run_id: str, step: str, seq: int) -> bool:
        return any(turn.seq < seq and not turn.over for turn in self._active.get((run_id, step), ()))

    def waits(self, run_id: str, step: str, seq: int) -> bool:
        """An earlier report of the step is still on its way."""
        with self._changed:
            return self._earlier(run_id, step, seq)


_step_turns = _StepTurns()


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


def _run_name(run_id: str) -> str:
    """The run in a file name: a run ID can hold any character."""
    return str(uuid.uuid5(REPORT_NAMESPACE, run_id))


class _RunLocks:
    """Which process may send the saved reports of a run.

    A process locks a run before it saves the first report of it and keeps the lock until
    it ends, however it ends. Prefect runs each flow in a process of its own, so the
    serving process cannot take over the reports of a run that is still going.

    The lock file holds a note for the run's next process: why the gateway refused the
    last report, or nothing."""

    def __init__(self):
        self._held: dict[Path, int] = {}
        self._borrowed: set[Path] = set()
        self._lock = threading.Lock()

    @staticmethod
    def _open(path: Path) -> int | None:
        """A locked file, or None while another process has it."""
        while True:
            descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                # The holder before may have removed the file after it was opened here.
                with suppress(FileNotFoundError):
                    if os.fstat(descriptor).st_ino == path.stat().st_ino:
                        return descriptor
            except BlockingIOError:
                os.close(descriptor)
                return None
            except OSError:
                os.close(descriptor)
                raise
            os.close(descriptor)

    def note(self, path: Path) -> str:
        """A note that cannot be read may name a refusal, so it counts as one."""
        with self._lock:
            if path not in self._held:
                return ""
            try:
                return os.pread(self._held[path], NOTE_BYTES, 0).decode(errors="replace")
            except OSError as error:
                return (
                    "Kionga may have refused the KIONGA_TOKEN set on the pipeline runner: the note about it"
                    f" in the report outbox cannot be read ({error.strerror or type(error).__name__})."
                )

    def set_note(self, path: Path, note: str) -> None:
        """Only the process that holds the run writes to it."""
        with self._lock:
            if path not in self._held:
                return
            try:
                written = os.pwrite(self._held[path], note.encode()[:NOTE_BYTES], 0) if note else 0
                os.ftruncate(self._held[path], written)
            except OSError as error:
                print(f"step report outbox note not updated ({path}): {error.strerror or type(error).__name__}")

    def close(self) -> None:
        """What the end of the process does."""
        with self._lock:
            while self._held:
                os.close(self._held.popitem()[1])

    def hold(self, path: Path, until: float) -> bool:
        """Lock a run for the rest of this process. It tries once, and again until then."""
        while True:
            with self._lock:
                self._borrowed.discard(path)
                if path not in self._held and (descriptor := self._open(path)) is not None:
                    self._held[path] = descriptor
                if path in self._held:
                    return True
            if time.monotonic() >= until:
                return False
            time.sleep(0.05)

    @contextmanager
    def borrow(self, path: Path):
        """Lock a run for a moment, if no other process has it. The process that made the
        lock file has ended, so it goes too, unless its note still explains a saved report."""
        with self._lock:
            mine = path in self._held
            if not mine and (descriptor := self._open(path)) is not None:
                self._held[path] = descriptor
                self._borrowed.add(path)
            free = path in self._held
        try:
            yield free
        finally:
            with self._lock:
                if path in self._borrowed and not mine:
                    self._borrowed.discard(path)
                    descriptor = self._held.pop(path)
                    with suppress(OSError):
                        if not os.fstat(descriptor).st_size or not any(path.parent.glob(f"*-{path.stem}-*.json")):
                            path.unlink()
                    os.close(descriptor)


_run_locks = _RunLocks()
# Saved reports that a step of this process is sending itself, with the turn of each. A
# report is in here from before its file exists until after the file is gone, so nobody else
# sends it too. An interrupt can leave one behind: it counts only while its turn is not over.
_sending: dict[Path, _Turn] = {}
# Held by the thread that sends other steps' saved reports.
_saved_lock = threading.Lock()
# The runs that a replay tries, in this order. The ones it tried go to the end.
_turns: list[str] = []
_note_lock = threading.Lock()


def _lock_path(directory: Path, run_id: str) -> Path:
    return directory / f"{_run_name(run_id)}.lock"


def _hold_run(directory: Path, run_id: str, until: float) -> bool:
    """Lock a run for this process, and learn what the process before it was told."""
    path = _lock_path(directory, run_id)
    if not _run_locks.hold(path, until):
        return False
    if _refusals.get(run_id) is None and (note := _run_locks.note(path)):
        _refusals.add(run_id, GatewayCredentialError(note))
    return True


def _refused(run_id: str, refusal: GatewayCredentialError | None) -> None:
    """Remember a refusal for this run, or with None that the gateway accepted a report."""
    if refusal is None:
        _refusals.clear(run_id)
    else:
        _refusals.add(run_id, refusal)
    _leave_note(run_id)


def _leave_note(run_id: str) -> None:
    """Tell the run's next process what this one knows. Does nothing until the run is
    locked, which it is once a report is saved."""
    if directory := _outbox_dir():
        with _note_lock:
            _run_locks.set_note(_lock_path(directory, run_id), str(_refusals.get(run_id) or ""))


@contextmanager
def _sends(path: Path | None, turn: _Turn):
    """During its turn this thread alone sends the report that has, or will have, this file."""
    if path is not None:
        _sending[path] = turn
    try:
        yield
    finally:
        _sending.pop(path, None)


def _is_sent(path: Path) -> bool:
    """A step of this process is sending this saved report itself, right now."""
    turn = _sending.get(path)
    return turn is not None and not turn.over


def _saved_path(report: dict[str, Any]) -> Path | None:
    """The file that a report is saved in, or None without an outbox."""
    if (directory := _outbox_dir()) is None:
        return None
    return directory / f"{report['seq']:020d}-{_run_name(report['run_id'])}-{report['idempotency_key']}.json"


def _outbox_write(report: dict[str, Any], until: float) -> Path | None:
    """Save one report, whole or not at all, in a file only this user can read. While
    another process has the run it waits until then."""
    path = _saved_path(report)
    if path is None:
        return None
    directory = path.parent
    temporary = path.with_suffix(f".{os.getpid()}-{threading.get_ident()}.tmp")
    try:
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not _hold_run(directory, report["run_id"], until):
            print(f"step report outbox unavailable ({directory}): another process sends the reports of this run")
            return None
        try:
            descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(descriptor, "w") as handle:
                handle.write(json.dumps(report))
            os.replace(temporary, path)
        except OSError:
            with suppress(OSError):
                temporary.unlink()
            raise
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
    A run's process sends all of its reports. The next one reads the note in the lock file."""

    def __init__(self, keep: int = 4096):
        self._runs: OrderedDict[str, str] = OrderedDict()
        self._keep, self._lock = keep, threading.Lock()

    def add(self, run_id: str, refusal: GatewayCredentialError) -> None:
        with self._lock:
            self._runs[run_id] = str(refusal)
            self._runs.move_to_end(run_id)
            while len(self._runs) > self._keep:
                self._runs.popitem(last=False)

    def get(self, run_id: str) -> GatewayCredentialError | None:
        with self._lock:
            text = self._runs.get(run_id)
        return None if text is None else GatewayCredentialError(text)

    def clear(self, run_id: str) -> None:
        with self._lock:
            self._runs.pop(run_id, None)


_refusals = _Refusals()


def check_gateway_credential(run_id: str = "", seconds: float | None = None) -> bool:
    """Ask the gateway whether this runner may report, before any work starts.

    Posts an empty log batch: it passes the same sign-in and role checks as every
    report and stores nothing. (GET /health is public and GET /me answers callers
    that may not report, so neither proves it.) A gateway without sign-in accepts
    it with no token.

    Raises GatewayCredentialError when the gateway refuses the caller. Returns
    False when it gave no answer within CREDENTIAL_CHECK_SECONDS, or the shorter time
    given, which is an outage and not a refusal; the caller carries on. It always asks
    once.
    """
    gateway = os.environ.get("KIONGA_URL")
    if not gateway:
        return True
    token = os.environ.get("KIONGA_TOKEN", "")
    # The HTTP library would refuse these and quote the value in its error.
    if token != token.rstrip() or not (token.isascii() and token.isprintable()):
        raise credential_error(None, "report runs")
    url = f"{gateway.rstrip('/')}/api/v1/pipelines/runs/{run_id or CREDENTIAL_CHECK_RUN}/logs"
    limit = CREDENTIAL_CHECK_SECONDS if seconds is None else min(max(seconds, 0.0), CREDENTIAL_CHECK_SECONDS)
    end = time.monotonic() + limit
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
    and the next one stops at its own ``running`` report.

    No report overtakes a saved one of its run, unless another step is sending that one
    right now. A terminal report waits for them in the outbox. A ``running`` one is
    dropped, and the credential is checked without it.

    All of it, the earlier reports included, shares one deadline. What may pass it is a
    request that has begun, one last request (this report, or the credential check), and
    one wait of RUN_LOCK_SECONDS for a run that another process holds."""
    gateway = os.environ.get("KIONGA_URL")
    if not gateway or not run_id:
        return
    payload = {"step": step, "status": status, "message": runner_redactor().redact(message)}
    payload.update({key: value for key, value in facts.items() if value is not None})
    terminal = status in TERMINAL_STATUSES
    end = time.monotonic() + (_terminal_deadline() if terminal else PROGRESS_DEADLINE_SECONDS)
    report = {
        "run_id": run_id,
        "payload": payload,
        "idempotency_key": report_key(run_id, step, facts.get("attempt"), status),
    }
    turn = _Turn()
    try:
        try:
            first = _step_turns.join(turn, run_id, step, end)
            report["seq"] = turn.seq
            with _sends(_saved_path(report) if terminal else None, turn):
                _send_report(gateway, report, terminal, end, not first)
        finally:
            _step_turns.leave(turn, run_id, step)
    finally:
        turn.over = True  # also when an interrupt stops leave


def _send_report(gateway: str, report: dict[str, Any], terminal: bool, end: float, behind: bool) -> None:
    """Send one report of report_step before end. A terminal one is saved first, so it
    outlives this process while the earlier ones are sent. Behind an earlier report of its
    own step, which another thread is still working on, it is only saved."""
    # One wait for a run that another process holds, however often the run is needed.
    until = time.monotonic() + RUN_LOCK_SECONDS
    run_id, payload = report["run_id"], report["payload"]
    step, status = payload["step"], payload["status"]
    path = _outbox_write(report, until) if terminal else None
    try:
        if path is not None:
            outcome = _kept(report) if behind else _deliver_after(gateway, report, end, until)
        else:
            older = "pending" if behind else _send_saved_of(gateway, report, end, until)
            if older == "refused" and not terminal:
                outcome = "pending"  # the refusal is known and stops the step below
            elif older and not terminal:
                outcome = "accepted" if check_gateway_credential(run_id, end - time.monotonic()) else "pending"
            else:
                # Without the outbox a late order is better than no report.
                outcome = _deliver(gateway, report, max(0.0, end - time.monotonic()))
    except GatewayCredentialError as error:
        outcome, refusal = "refused", error
        _refused(run_id, refusal)
    else:
        refusal = _refusals.get(run_id)
    if outcome in ("delivered", "accepted"):
        _refused(run_id, None)
    if outcome in ("delivered", "rejected") and path is not None:
        path.unlink(missing_ok=True)
    if terminal:
        if outcome == "refused":
            kept = "kept for later" if path else "lost"
            print(f"step report {kept} ({step} -> {status}): {refusal}")
    elif outcome not in ("delivered", "accepted") and refusal is not None:
        _outbox_write({
            "run_id": run_id,
            "payload": {**payload, "status": "failed", "message": f"Not started. {refusal}"},
            "idempotency_key": report_key(run_id, step, payload.get("attempt"), "failed"),
            "seq": report["seq"] + 1,  # before any later attempt
        }, until)
        _leave_note(run_id)
        raise refusal


def _kept(report: dict[str, Any]) -> str:
    print(f"step report kept behind an earlier one ({report['payload']['step']} -> {report['payload']['status']})")
    return "pending"


def _deliver_after(gateway: str, report: dict[str, Any], end: float, until: float) -> str:
    """Send a saved terminal report once no earlier one of its run waits."""
    delay = BACKOFF_BASE_SECONDS
    while (
        older := _send_saved_of(gateway, report, end, until)
    ) == "pending" and time.monotonic() + delay < end:
        time.sleep(delay)
        delay = min(BACKOFF_CAP_SECONDS, 2 * delay)
    if not older:
        return _deliver(gateway, report, max(0.0, end - time.monotonic()))
    if older == "refused" and (refusal := _refusals.get(report["run_id"])):
        raise refusal
    return _kept(report)


def _behind(path: Path, report: dict[str, Any]) -> bool:
    """An earlier report of the same step is on its way, or saved. In this order: a report is
    saved before it leaves its turn, so it cannot be missed in between. A list of files from
    before does not tell, because the earlier one may have been saved, or given up, since."""
    run_id, step = report["run_id"], report["payload"]["step"]
    if _step_turns.waits(run_id, step, int(report["seq"])):
        return True
    older = (other for other in path.parent.glob(f"*-{_run_name(run_id)}-*.json") if other.name < path.name)
    return any(saved["payload"]["step"] == step for other in older if (saved := _read_saved(other)))


def _send_saved(gateway: str, path: Path, report: dict[str, Any], deadline: float) -> str:
    """Send one saved report. Returns what _deliver does, or "refused". Behind an earlier
    report of its step it is "pending". Call it with the run and _saved_lock held."""
    if _behind(path, report):
        return "pending"
    try:
        outcome = _deliver(gateway, report, deadline)
    except GatewayCredentialError as refusal:
        print(f"step reports kept for later: {refusal}")
        _refused(report["run_id"], refusal)
        return "refused"
    if outcome == "delivered":
        _refused(report["run_id"], None)
    if outcome != "pending":
        path.unlink(missing_ok=True)
    return outcome


def _read_saved(path: Path) -> dict[str, Any] | None:
    """A saved report, or None when there is none any more. Call it with the run locked: it
    removes a file that is no report. One that cannot be read now stays: raises OSError."""
    try:
        report = json.loads(path.read_text())
        _ = (report["payload"]["step"], report["run_id"], int(report["seq"]), report["idempotency_key"])
        return report
    except FileNotFoundError:
        return None  # delivered meanwhile
    except (ValueError, KeyError, TypeError) as error:
        print(f"discarding unreadable step report {path.name}: {type(error).__name__}")
        path.unlink(missing_ok=True)
        return None


def _send_saved_of(gateway: str, report: dict[str, Any], end: float, until: float) -> str:
    """Try each saved report of the same run that is older than this one, once, oldest
    first. Later ones are not for it to send. The first that stays holds back the rest. Returns why it stays, "pending", "refused" or
    "unavailable" for a file that cannot be used now, or nothing when none is left.
    After end it starts no further one, and those left are "pending" too. It waits until
    then for a run that another process holds."""
    run_id, directory = report["run_id"], _outbox_dir()
    if directory is None or not directory.is_dir():
        return ""
    if not _saved_lock.acquire(timeout=max(0.0, end - time.monotonic())):
        return "pending"  # another step is still sending them
    try:
        tried = False
        for path in sorted(directory.glob(f"*-{_run_name(run_id)}-*.json")):
            if _is_sent(path) or path.name >= f"{report['seq']:020d}":
                continue
            if tried and time.monotonic() >= end:
                return "pending"
            if not _hold_run(directory, run_id, until):
                return "unavailable"
            saved, tried = _read_saved(path), True
            if saved and (outcome := _send_saved(gateway, path, saved, 0)) in ("pending", "refused"):
                return outcome
    except OSError as error:
        print(f"step report outbox unavailable ({directory}): {error.strerror or type(error).__name__}")
        return "unavailable"
    finally:
        _saved_lock.release()
    return ""


def _saved_run(path: Path) -> str:
    """Which run a saved report belongs to, as in the name of its lock file. Releases before
    the locks named the file after the report only: those reports share one lock."""
    return path.stem[21:57] if len(path.stem) > 57 else "earlier-release"


def replay_outbox(deadline: float = 0) -> dict[str, int]:
    """Send the terminal reports that runs whose process has ended could not deliver,
    oldest first. The first report of a run that stays, because the gateway does not take
    it, refuses the credential, or the file cannot be read, holds back the rest of that
    run, so the gateway receives them in their original order. Other runs go on. A run that
    another process works on is left to that process, for this whole pass even if it ends
    meanwhile. During an outage a pass ends after OUTBOX_REPLAY_INTERVAL_SECONDS, and the
    next one starts with the runs that had no turn."""
    counts = {"delivered": 0, "rejected": 0, "pending": 0}
    directory, gateway = _outbox_dir(), os.environ.get("KIONGA_URL")
    if directory is None or not gateway or not directory.is_dir():
        return counts
    saved: dict[str, list[Path]] = {}
    for path in sorted(directory.glob("*.json")):
        saved.setdefault(_saved_run(path), []).append(path)
    _turns[:] = [run for run in _turns if run in saved] + [run for run in saved if run not in _turns]
    end = time.monotonic() + OUTBOX_REPLAY_INTERVAL_SECONDS
    for run in list(_turns):
        _turns.append(_turns.pop(0))
        for path in saved[run]:
            outcome = ""
            try:
                with _run_locks.borrow(directory / f"{run}.lock") as free, _saved_lock:
                    if free and not _is_sent(path) and (report := _read_saved(path)):
                        outcome = _send_saved(gateway, path, report, deadline)
            except OSError as error:
                print(f"step report kept for later ({path.name}): {error.strerror or type(error).__name__}")
                free = False
            if outcome:
                counts["pending" if outcome == "refused" else outcome] += 1
            if not free or outcome in ("pending", "refused"):
                break
        if time.monotonic() > end:
            break
    _tidy(directory)
    return counts


def _tidy(directory: Path) -> None:
    """Remove what ended processes left behind besides reports."""
    for path in directory.glob("*.lock"):
        with suppress(OSError), _run_locks.borrow(path):
            pass
    for path in directory.glob("*.tmp"):
        with suppress(OSError):
            if time.time() - path.stat().st_mtime > PARTIAL_FILE_SECONDS:
                path.unlink()


def replay_outbox_forever(stop: threading.Event, interval: float = OUTBOX_REPLAY_INTERVAL_SECONDS) -> None:
    """Replay at startup and then periodically, so a run whose final report
    outlasted its retry deadline finishes once the gateway is back, without
    waiting for a runner restart. A report can go out twice with the same
    Idempotency-Key when its answer was lost; applying the same transition again is
    harmless."""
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

"""Keep every test off the network and out of the real report outbox."""

from __future__ import annotations

import httpx
import pytest

from pipelines import report as report_module


def _no_network(request: httpx.Request) -> httpx.Response:
    raise AssertionError(f"unexpected step report to {request.url}; give the test a transport")


@pytest.fixture(autouse=True)
def isolated_reporting(monkeypatch, tmp_path):
    monkeypatch.setenv(report_module.OUTBOX_VARIABLE, str(tmp_path / "report-outbox"))
    client = httpx.Client(transport=httpx.MockTransport(_no_network))
    monkeypatch.setattr(report_module, "_client", lambda: client)
    # Tests share run IDs; a refusal in one must not reach the next.
    monkeypatch.setattr(report_module, "_refusals", report_module._Refusals())
    locks = report_module._RunLocks()
    monkeypatch.setattr(report_module, "_run_locks", locks)
    monkeypatch.setattr(report_module, "_turns", [])
    yield
    locks.close()
    client.close()

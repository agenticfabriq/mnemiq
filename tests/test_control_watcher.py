"""With a control database, a long-running server watches the published snapshot from a thread of its own.

A request then reads nothing from the control database: the watcher polls the pointer every `WATCH_POLL_S`, installs a
newer snapshot as the per-request reload did (metric withholding, Superset mode's refusal, the advisories, all on its
thread), and the request reads the installed one. During an outage reads keep serving the installed snapshot, and a
write is refused until the watcher hears again: its latest poll failed, or its last success is older than
`WATCH_STALE_S`, which also covers a poll that hangs. One-shot commands keep the per-request reload."""

from __future__ import annotations

import logging
import threading
import time

import pytest

import mnemiq.runtime as runtime_module
import mnemiq.store.control as control
from mnemiq.runtime import WATCH_STALE_S, SnapshotUnavailable
from tests.test_direct_doors_reload import REAL_POINTER, STARTER, WHO, _pointer, published  # noqa: F401 (fixture)

WRITE = "UPDATE claim SET status = 'open' WHERE id = 1"
REFUSAL = "its superset:source job names another schema"


def _superset_refuses(monkeypatch):
    """Superset mode, refusing every snapshot it is asked to install, by the rule it holds each swap to."""
    monkeypatch.setattr(runtime_module.Runtime, "_superset_mode", property(lambda self: True))
    monkeypatch.setattr(runtime_module, "_superset_swap_refusal", lambda snapshot, settings: REFUSAL)


@pytest.fixture
def watched(published):  # noqa: F811
    """`published`'s runtime with writes on and a watcher that polls only when a test says so."""
    rt, first, newer = published
    rt.settings = rt.settings.model_copy(update={"write_enabled": True})
    rt.start_watcher(interval_s=3600)
    yield rt, first, newer
    rt.stop_watcher()


def test_with_the_watcher_on_a_request_reads_nothing_from_the_control_database(watched, monkeypatch):
    rt, first, newer = watched

    def read(settings, con):
        raise AssertionError("a request read the control database")

    monkeypatch.setattr(runtime_module, "load_current_snapshot", read)
    assert STARTER in rt.scope(WHO)["starters"]
    rt.schema(WHO)
    assert rt.write(WRITE, WHO).refusal != SnapshotUnavailable.MESSAGE  # decided, never refused as unavailable


def test_a_poll_installs_the_newly_published_snapshot(watched, monkeypatch):
    rt, first, newer = watched
    _pointer(monkeypatch, newer.version)
    assert STARTER in rt.scope(WHO)["starters"]  # published, not yet polled: the installed snapshot serves
    rt._poll()
    assert STARTER not in rt.scope(WHO)["starters"]
    assert rt.snapshot.version == newer.version


def test_an_outage_keeps_reads_serving_and_refuses_a_write_until_the_watcher_hears_again(watched, monkeypatch):
    import psycopg

    rt, first, newer = watched
    monkeypatch.setattr(control, "current_pointer", REAL_POINTER)

    def down(*args, **kwargs):
        raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr(psycopg, "connect", down)
    rt._poll()  # fails
    assert STARTER in rt.scope(WHO)["starters"]  # reads serve the installed snapshot
    refused = rt.write(WRITE, WHO)
    assert refused.approved is False and refused.refusal == SnapshotUnavailable.MESSAGE
    _pointer(monkeypatch, first.version)
    rt._poll()  # heard again
    assert rt.write(WRITE, WHO).refusal != SnapshotUnavailable.MESSAGE


def test_a_poll_that_hangs_refuses_a_write_once_the_bound_has_passed(watched, monkeypatch):
    """A paused server never makes the poll fail: its last success only grows old."""
    rt, first, newer = watched
    assert rt.write(WRITE, WHO).refusal != SnapshotUnavailable.MESSAGE
    rt._heard = time.monotonic() - WATCH_STALE_S - 1
    refused = rt.write(WRITE, WHO)
    assert refused.approved is False and refused.refusal == SnapshotUnavailable.MESSAGE
    assert STARTER in rt.scope(WHO)["starters"]
    assert rt.control_status()["stale"] is True and rt.control_status()["heard_s_ago"] >= WATCH_STALE_S


def test_a_refusal_the_watcher_records_refuses_every_request_until_it_serves_one(watched, monkeypatch):
    from mnemiq.superset.settings import SupersetSnapshotRefused

    rt, first, newer = watched
    _superset_refuses(monkeypatch)
    _pointer(monkeypatch, newer.version)
    rt._poll()
    for _ in range(2):
        with pytest.raises(SupersetSnapshotRefused):
            rt.reload_if_stale()
    _pointer(monkeypatch, first.version)  # the snapshot installed is published again
    rt._poll()
    assert rt.reload_if_stale() is rt._installed[0] and rt.snapshot.version == first.version


def test_each_refused_request_gets_an_exception_of_its_own(watched, monkeypatch):
    """One exception object raised to every request would gather each request's frames, and the tokens in them, on its
    traceback for as long as the refusal lasts."""
    from mnemiq.superset.settings import SupersetSnapshotRefused

    rt, first, newer = watched
    _superset_refuses(monkeypatch)
    _pointer(monkeypatch, newer.version)
    rt._poll()
    caught = []
    for _ in range(3):
        with pytest.raises(SupersetSnapshotRefused) as info:
            rt.reload_if_stale()
        caught.append(info.value)
    assert len({id(exc) for exc in caught}) == 3
    assert {exc.detail for exc in caught} == {REFUSAL}


def test_an_outage_is_logged_once_as_it_starts_and_once_as_it_ends(watched, monkeypatch, caplog):
    """A poll every 2 s logging every failure would be thousands of lines an hour, each saying a request was refused
    while reads are being served."""
    import psycopg

    rt, first, newer = watched

    def down(*args, **kwargs):
        raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr(psycopg, "connect", down)
    monkeypatch.setattr(control, "current_pointer", REAL_POINTER)
    with caplog.at_level(logging.INFO, logger="mnemiq"):
        for _ in range(5):
            rt._poll()
        warned = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
        assert len(warned) == 1, warned
        assert "OperationalError" in warned[0] and "this request" not in warned[0]
        _pointer(monkeypatch, first.version)
        rt._poll()
        assert any("again" in r.getMessage() for r in caplog.records if r.levelno == logging.INFO)
        monkeypatch.setattr(control, "current_pointer", REAL_POINTER)
        rt._poll()
        rt._poll()
    assert len([r for r in caplog.records if r.levelno >= logging.WARNING]) == 2


def test_a_refusal_is_logged_once_by_the_watcher_never_per_poll_or_request(watched, monkeypatch, caplog):
    from mnemiq.superset.settings import SupersetSnapshotRefused

    rt, first, newer = watched
    _superset_refuses(monkeypatch)
    _pointer(monkeypatch, newer.version)
    with caplog.at_level(logging.WARNING, logger="mnemiq"):
        for _ in range(4):
            rt._poll()
        for _ in range(3):
            with pytest.raises(SupersetSnapshotRefused):
                rt.reload_if_stale()
    warned = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warned) == 1, warned
    assert REFUSAL in warned[0] and "this request" not in warned[0]


def test_the_age_bound_counts_from_the_read_not_from_the_install_after_it(watched, monkeypatch):
    """The advisories an install runs can take seconds (a chat server's tokenizer, a policy walk); the published
    snapshot was confirmed when it was read, and a write is not refused while it installs."""
    rt, first, newer = watched
    rt._heard = time.monotonic() - WATCH_STALE_S - 1  # the confirmation before this poll is old
    seen = []
    monkeypatch.setattr(rt, "_warn_prompt_windows", lambda snapshot: seen.append(rt.control_status()["stale"]))
    _pointer(monkeypatch, newer.version)
    rt._poll()
    assert seen == [False]


def test_a_watcher_that_stopped_unasked_says_so(watched, monkeypatch, caplog):
    """Requests fall back to reading the pointer themselves, which is right; the log and /healthz say why."""

    class _Fatal(BaseException):
        pass

    rt, first, newer = watched

    def fatal():
        raise _Fatal()

    monkeypatch.setattr(rt, "_poll", fatal)
    with caplog.at_level(logging.ERROR, logger="mnemiq"), pytest.raises(_Fatal):
        rt._watch(0.001, threading.Event())
    assert any("watcher stopped" in r.getMessage() for r in caplog.records)
    ended = threading.Thread(target=lambda: None)
    ended.start()
    ended.join()
    running, rt._watcher = rt._watcher, ended
    try:
        assert rt.control_status()["watching"] is False
    finally:
        rt._watcher = running


def test_the_watcher_thread_polls_on_its_own(published, monkeypatch):  # noqa: F811
    rt, first, newer = published
    _pointer(monkeypatch, newer.version)
    rt.start_watcher(interval_s=0.05)
    try:
        deadline = time.monotonic() + 10
        while rt.snapshot.version != newer.version and time.monotonic() < deadline:
            time.sleep(0.05)
        assert rt.snapshot.version == newer.version
    finally:
        rt.stop_watcher()
    assert rt.control_status() is None  # stopped: no watcher to report


def test_without_a_control_database_no_watcher_starts(published):  # noqa: F811
    rt, first, newer = published
    rt.settings = rt.settings.model_copy(update={"control_dsn": None})
    rt.start_watcher(interval_s=0.05)
    assert rt.control_status() is None


def test_healthz_says_how_long_since_the_watcher_heard():
    from fastapi.testclient import TestClient

    from mnemiq.server.app import build_app

    class _Watched:
        def control_status(self):
            return {"heard_s_ago": 3.0, "stale": False, "last_poll_ok": True}

    assert TestClient(build_app(_Watched(), WHO)).get("/healthz").json() == {
        "ok": True, "control": {"heard_s_ago": 3.0, "stale": False, "last_poll_ok": True}}

    class _Unwatched:
        def control_status(self):
            return None

    assert TestClient(build_app(_Unwatched(), WHO)).get("/healthz").json() == {"ok": True}


def test_serving_over_http_starts_the_watcher(tmp_path, monkeypatch):
    from mnemiq.server import app as app_module
    from tests.test_definition_codes import _boot

    started = []
    monkeypatch.setattr(runtime_module.Runtime, "start_watcher",
                        lambda self, **kwargs: started.append(self) or self)
    monkeypatch.setattr(app_module, "_run_uvicorn", lambda app, host, port: None)
    _pointer(monkeypatch, "v1")
    settings = _boot(tmp_path, []).model_copy(update={"control_dsn": "postgresql://pointer-unused"})
    app_module.serve_http(settings, "127.0.0.1", 0)
    assert len(started) == 1


def test_mcp_over_stdio_starts_the_watcher(tmp_path, monkeypatch):
    import mnemiq.mcp.server as mcp_server
    from tests.test_definition_codes import _boot

    started, built = [], []
    monkeypatch.setattr(runtime_module.Runtime, "start_watcher",
                        lambda self, **kwargs: started.append(self) or self)

    class _Server:
        def __init__(self, make_runtime):
            self.make_runtime = make_runtime

        def run(self):
            built.append(self.make_runtime())

    def build_mcp(make_runtime, identity):
        return _Server(make_runtime)

    monkeypatch.setattr(mcp_server, "build_mcp", build_mcp)
    _pointer(monkeypatch, "v1")
    settings = _boot(tmp_path, []).model_copy(update={"control_dsn": "postgresql://pointer-unused"})
    mcp_server.serve(settings)
    assert len(built) == 1 and started == built

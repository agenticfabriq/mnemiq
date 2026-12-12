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
from mnemiq.authz.grants import GrantSet
from mnemiq.runtime import WATCH_STALE_S, SnapshotUnavailable
from tests.test_direct_doors_reload import REAL_POINTER, STARTER, WHO, _pointer, published  # noqa: F401 (fixture)

WRITE = "UPDATE claim SET status = 'open' WHERE id = 1"
REFUSAL = "its superset:source job names another schema"


class _WritesClaims:
    def grants_for(self, identity):
        return GrantSet(frozenset({"claim"}), writable=frozenset({"claim"}))


def _may_write(rt, monkeypatch) -> list[str]:
    """Writes on, `claim` writable, and what the adapter is sent recorded rather than run: the statements a write sends
    (`_dispatched` leaves out the decider's EXPLAIN)."""
    sent: list[str] = []
    rt.settings = rt.settings.model_copy(update={"write_enabled": True})
    rt.authz = _WritesClaims()
    monkeypatch.setattr(rt.adapter, "execute", lambda sql, *a, **k: sent.append(sql) or [], raising=False)
    monkeypatch.setattr(rt.adapter, "execute_write", lambda sql, *a, **k: sent.append(sql) or [], raising=False)
    return sent


def _dispatched(sent: list[str]) -> list[str]:
    return [sql for sql in sent if not sql.lstrip().upper().startswith("EXPLAIN")]


def _superset_refuses(monkeypatch):
    """Superset mode, refusing every snapshot it is asked to install, by the rule it holds each swap to."""
    monkeypatch.setattr(runtime_module.Runtime, "_superset_mode", property(lambda self: True))
    monkeypatch.setattr(runtime_module, "_superset_swap_refusal", lambda snapshot, settings: REFUSAL)


@pytest.fixture
def watched(published, monkeypatch):  # noqa: F811
    """`published`'s runtime, writes on and `claim` writable (what a write sends is recorded on `rt.sent`), with a
    watcher that polls only when a test says so."""
    rt, first, newer = published
    rt.sent = _may_write(rt, monkeypatch)
    rt.start_watcher(interval_s=3600)
    rt._poll()  # its first poll: a runtime built here, not by build_runtime, has no confirmation of its own
    yield rt, first, newer
    rt.stop_watcher()


def test_with_the_watcher_on_a_request_reads_nothing_from_the_control_database(watched, monkeypatch):
    rt, first, newer = watched

    def read(settings, con):
        raise AssertionError("a request read the control database")

    monkeypatch.setattr(runtime_module, "load_current_snapshot", read)
    assert STARTER in rt.scope(WHO)["starters"]
    rt.schema(WHO)
    assert rt.write(WRITE, WHO).approved is True and _dispatched(rt.sent) == [WRITE]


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
    assert _dispatched(rt.sent) == []
    _pointer(monkeypatch, first.version)
    rt._poll()  # heard again
    assert rt.write(WRITE, WHO).approved is True and _dispatched(rt.sent) == [WRITE]


def test_a_poll_that_hangs_refuses_a_write_once_the_bound_has_passed(watched, monkeypatch):
    """A paused server never makes the poll fail: its last success only grows old."""
    rt, first, newer = watched
    assert rt.write(WRITE, WHO).approved is True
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
    assert rt.control_status()["watching"] is False and rt.control_status()["stale"] is True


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


def test_a_write_is_checked_again_as_it_is_sent(watched, monkeypatch):
    """The decision can take a while (it may ask the source); a poll that fails meanwhile stops the write at dispatch."""
    import psycopg

    rt, first, newer = watched
    decided = runtime_module.decide_write

    def deciding(*args, **kwargs):
        verdict = decided(*args, **kwargs)
        monkeypatch.setattr(control, "current_pointer", REAL_POINTER)

        def down(*a, **k):
            raise psycopg.OperationalError("connection refused")

        monkeypatch.setattr(psycopg, "connect", down)
        rt._poll()  # fails while the write is being decided
        return verdict

    monkeypatch.setattr(runtime_module, "decide_write", deciding)
    result = rt.write(WRITE, WHO)
    assert result.approved is False and result.refusal == SnapshotUnavailable.MESSAGE
    assert _dispatched(rt.sent) == []


def test_a_write_decided_against_a_snapshot_since_replaced_is_not_sent(watched, monkeypatch):
    rt, first, newer = watched
    decided = runtime_module.decide_write

    def deciding(*args, **kwargs):
        verdict = decided(*args, **kwargs)
        _pointer(monkeypatch, newer.version)
        rt._poll()  # a newer snapshot is installed while the write is being decided
        return verdict

    monkeypatch.setattr(runtime_module, "decide_write", deciding)
    result = rt.write(WRITE, WHO)
    assert result.approved is False and result.refusal == SnapshotUnavailable.MESSAGE
    assert _dispatched(rt.sent) == []


def test_the_confirmation_is_as_old_as_the_pointer_read_not_the_load_after_it(watched, monkeypatch):
    rt, first, newer = watched
    loaded = runtime_module.load_current_snapshot
    called = []

    def slow(settings, con):
        called.append(time.monotonic())
        result = loaded(settings, con)
        time.sleep(0.3)  # a large snapshot read and checked, or a federation merged
        return result

    monkeypatch.setattr(runtime_module, "load_current_snapshot", slow)
    rt._poll()
    assert rt._heard <= called[0]


def test_starting_the_watcher_confirms_nothing_by_itself(published, monkeypatch):  # noqa: F811
    """Its age counts from the boot read, however long boot took after it; a runtime with no read of its own refuses
    writes until its first poll."""
    rt, first, newer = published
    sent = _may_write(rt, monkeypatch)
    rt._heard = time.monotonic() - WATCH_STALE_S - 1  # boot read long ago
    rt.start_watcher(interval_s=3600)
    try:
        refused = rt.write(WRITE, WHO)
        assert refused.approved is False and refused.refusal == SnapshotUnavailable.MESSAGE
        assert _dispatched(sent) == []
        rt._poll()
        assert rt.write(WRITE, WHO).approved is True and _dispatched(sent) == [WRITE]
    finally:
        rt.stop_watcher()


def test_build_runtime_dates_its_confirmation_from_the_boot_read(tmp_path, monkeypatch):
    from mnemiq.runtime import build_runtime
    from tests.test_definition_codes import _boot

    loaded = runtime_module.load_current_snapshot
    called = []

    def recorded(settings, con):
        called.append(time.monotonic())
        return loaded(settings, con)

    monkeypatch.setattr(runtime_module, "load_current_snapshot", recorded)
    _pointer(monkeypatch, "v1")
    settings = _boot(tmp_path, []).model_copy(update={"control_dsn": "postgresql://pointer-unused"})
    rt = build_runtime(settings)
    assert called and called[0] - 1 <= rt._heard <= called[0]


def test_a_poll_publishes_its_confirmation_only_with_its_decision(watched, monkeypatch):
    """Recovering from a failed poll, the confirmation is not published while the snapshot it confirms is still being
    checked; and a refusal shows on /healthz."""
    import psycopg

    rt, first, newer = watched
    monkeypatch.setattr(control, "current_pointer", REAL_POINTER)

    def down(*args, **kwargs):
        raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr(psycopg, "connect", down)
    rt._poll()
    seen = []
    monkeypatch.setattr(runtime_module.Runtime, "_superset_mode", property(lambda self: True))

    def checking(snapshot, settings):
        seen.append(rt._last_poll_ok)
        return REFUSAL

    monkeypatch.setattr(runtime_module, "_superset_swap_refusal", checking)
    _pointer(monkeypatch, newer.version)
    rt._poll()
    assert seen == [False]
    assert rt.control_status()["refused"] is True


def test_a_refused_write_is_logged_once(published, monkeypatch, caplog):  # noqa: F811
    """On a runtime with no watcher (a one-shot command), the reload that refuses it logs it; the write does not again."""
    import psycopg

    rt, first, newer = published
    _may_write(rt, monkeypatch)
    monkeypatch.setattr(control, "current_pointer", REAL_POINTER)

    def down(*args, **kwargs):
        raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr(psycopg, "connect", down)
    with caplog.at_level(logging.WARNING, logger="mnemiq"):
        assert rt.write(WRITE, WHO).refusal == SnapshotUnavailable.MESSAGE
    warned = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warned) == 1 and "OperationalError" in warned[0], warned


def test_a_503_for_an_unavailable_snapshot_is_logged_once(published, monkeypatch, caplog):  # noqa: F811
    import psycopg
    from fastapi.testclient import TestClient

    from mnemiq.server.app import build_app

    rt, first, newer = published
    monkeypatch.setattr(control, "current_pointer", REAL_POINTER)

    def down(*args, **kwargs):
        raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr(psycopg, "connect", down)
    with caplog.at_level(logging.WARNING, logger="mnemiq"):
        assert TestClient(build_app(rt, WHO)).get("/v1/schema").status_code == 503
    warned = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warned) == 1 and "OperationalError" in warned[0], warned


def test_an_answer_is_recorded_against_the_snapshot_it_was_answered_from(published, monkeypatch):  # noqa: F811
    """The watcher can install a newer snapshot while the model writes; the trace names the one the answer read."""
    rt, first, newer = published
    events = []

    class _Sink:
        def record_answer(self, event):
            events.append(event)

    rt.trace_sink = _Sink()
    from mnemiq.agent.loop import AgentAnswer
    from mnemiq.contract.semantic import CertifiedRef

    def certified(snapshot, version_hash):
        return snapshot.model_copy(update={"certified_refs": [
            CertifiedRef(object_type="metric", object_id="claim_count", version_hash=version_hash)]})

    read, installed = certified(first, "hash-the-answer-read"), certified(newer, "hash-installed-since")
    rt.snapshot, rt._installed = installed, (installed, rt._installed[1])  # installed while the model wrote
    rt._record(AgentAnswer(answer="2.", mode="instant"), "instant", rt.authz.grants_for(WHO), WHO, "q", None,
               time.perf_counter(), None, served=read)
    assert [ref.version_hash for ref in events[0].certified_refs] == ["hash-the-answer-read"]


def test_a_write_whose_watcher_stopped_during_its_decision_is_not_sent(watched, monkeypatch):
    """Its snapshot came from the watcher; with the watcher gone at dispatch, nothing vouches for it, and the request
    made no pointer read of its own."""
    import psycopg

    rt, first, newer = watched
    decided = runtime_module.decide_write

    def deciding(*args, **kwargs):
        verdict = decided(*args, **kwargs)
        monkeypatch.setattr(control, "current_pointer", REAL_POINTER)

        def down(*a, **k):
            raise psycopg.OperationalError("connection refused")

        monkeypatch.setattr(psycopg, "connect", down)
        rt._poll()
        rt.stop_watcher()
        return verdict

    monkeypatch.setattr(runtime_module, "decide_write", deciding)
    result = rt.write(WRITE, WHO)
    assert result.approved is False and result.refusal == SnapshotUnavailable.MESSAGE
    assert _dispatched(rt.sent) == []


def test_a_watcher_starts_once_and_its_refusal_outlives_its_stop(watched, monkeypatch):
    """No restart to race: a second start is refused, running or stopped, and a stopped watcher's refusal stands."""
    from mnemiq.superset.settings import SupersetSnapshotRefused

    rt, first, newer = watched
    _superset_refuses(monkeypatch)
    _pointer(monkeypatch, newer.version)
    rt._poll()
    with pytest.raises(RuntimeError):
        rt.start_watcher(interval_s=3600)  # while running
    rt.stop_watcher()
    with pytest.raises(RuntimeError):
        rt.start_watcher(interval_s=3600)  # once stopped
    with pytest.raises(SupersetSnapshotRefused):
        rt.reload_if_stale()
    assert rt.control_status()["refused"] is True


def test_a_runtime_never_confirmed_reports_no_age_and_refuses_writes(published, monkeypatch):  # noqa: F811
    """Built by hand, it holds no confirmation: not one dated at the clock's zero."""
    rt, first, newer = published
    sent = _may_write(rt, monkeypatch)
    rt.start_watcher(interval_s=3600)
    try:
        status = rt.control_status()
        assert status["heard_s_ago"] is None and status["stale"] is True and status["last_poll_ok"] is False
        refused = rt.write(WRITE, WHO)
        assert refused.approved is False and refused.refusal == SnapshotUnavailable.MESSAGE
        assert _dispatched(sent) == []
    finally:
        rt.stop_watcher()


def test_a_superset_refusal_answered_503_is_not_logged_again_at_the_door(caplog):
    """The reload logged it (or the watcher, once): the door answers its sentence and adds no warning per request."""
    from mnemiq.server.v1_refusals import refused
    from mnemiq.superset.settings import SupersetSnapshotRefused

    with caplog.at_level(logging.INFO, logger="mnemiq"):
        answered = refused(SupersetSnapshotRefused(REFUSAL), None)
    assert answered.status_code == 503
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING] == []


def test_a_write_is_refused_while_this_replica_serves_a_version_not_published(published, monkeypatch):  # noqa: F811
    """A replica that does not hold the published version serves its own newest snapshot to reads; a write decided
    against it could pass a check the published one would fail, so none is decided until the published one arrives."""
    rt, first, newer = published
    sent = _may_write(rt, monkeypatch)
    _pointer(monkeypatch, "a-version-this-replica-lacks")
    refused = rt.write(WRITE, WHO)
    assert refused.approved is False and refused.refusal == SnapshotUnavailable.MESSAGE
    rt.scope(WHO)  # reads still serve
    assert _dispatched(sent) == []


def test_a_watched_replica_serving_a_version_not_published_refuses_writes_and_says_so(watched, monkeypatch):
    rt, first, newer = watched
    _pointer(monkeypatch, "a-version-this-replica-lacks")
    rt._poll()
    refused = rt.write(WRITE, WHO)
    assert refused.approved is False and refused.refusal == SnapshotUnavailable.MESSAGE
    status = rt.control_status()
    assert status["serves_published"] is False and status["stale"] is True
    assert _dispatched(rt.sent) == []
    _pointer(monkeypatch, first.version)
    rt._poll()
    assert rt.control_status()["serves_published"] is True
    assert rt.write(WRITE, WHO).approved is True


def test_a_write_is_checked_against_the_publication_its_own_reload_found(published, monkeypatch):  # noqa: F811
    """Without a watcher, another request's reload can install a published snapshot while this write's install (of an
    unpublished fallback) runs its advisories: the write is decided against the fallback it got, so it is refused."""
    rt, first, newer = published
    sent = _may_write(rt, monkeypatch)
    _pointer(monkeypatch, "a-version-this-replica-lacks")
    nested = []

    def advise(snapshot):
        if not nested:  # once: another request's reload, while this write's install advises
            nested.append(snapshot.version)
            _pointer(monkeypatch, snapshot.version)  # the fallback this write got is published now
            rt.reload_if_stale()

    monkeypatch.setattr(rt, "_warn_prompt_windows", advise)
    refused = rt.write(WRITE, WHO)
    assert nested, "the interleaving did not happen"
    assert refused.approved is False and refused.refusal == SnapshotUnavailable.MESSAGE
    assert _dispatched(sent) == []


def test_a_write_begun_before_the_watcher_started_is_not_sent_on_its_word(published, monkeypatch):  # noqa: F811
    """The write read the pointer itself; while it was decided the watcher started and confirmed. Nothing confirms the
    snapshot the write was decided against, so it is not sent."""
    rt, first, newer = published
    sent = _may_write(rt, monkeypatch)
    decided = runtime_module.decide_write

    def deciding(*args, **kwargs):
        verdict = decided(*args, **kwargs)
        rt.start_watcher(interval_s=3600)
        rt._poll()
        return verdict

    monkeypatch.setattr(runtime_module, "decide_write", deciding)
    try:
        result = rt.write(WRITE, WHO)
        assert result.approved is False and result.refusal == SnapshotUnavailable.MESSAGE
        assert _dispatched(sent) == []
    finally:
        rt.stop_watcher()


def test_once_watched_a_runtime_never_reads_the_pointer_per_request(watched, monkeypatch):
    """A stopped watcher leaves reads serving the snapshot installed and its refusal standing: no request reads the
    pointer itself afterwards."""
    from mnemiq.superset.settings import SupersetSnapshotRefused

    rt, first, newer = watched
    _superset_refuses(monkeypatch)
    _pointer(monkeypatch, newer.version)
    rt._poll()
    rt.stop_watcher()

    def read(settings, con):
        raise AssertionError("a request read the pointer after the runtime was watched")

    monkeypatch.setattr(runtime_module, "load_current_snapshot", read)
    with pytest.raises(SupersetSnapshotRefused):
        rt.reload_if_stale()  # the recorded refusal, never a read of the pointer


def test_health_says_a_replica_serves_the_published_snapshot_only_when_it_does(watched, monkeypatch):
    rt, first, newer = watched
    _superset_refuses(monkeypatch)
    _pointer(monkeypatch, newer.version)
    rt._poll()
    assert rt.control_status()["serves_published"] is False  # its installed snapshot is not the one published
    _pointer(monkeypatch, first.version)
    rt._poll()
    assert rt.control_status()["serves_published"] is True


def test_health_does_not_say_a_never_confirmed_replica_serves_the_published_snapshot(published, monkeypatch):  # noqa: F811
    rt, first, newer = published
    rt.start_watcher(interval_s=3600)
    try:
        assert rt.control_status()["serves_published"] is None
    finally:
        rt.stop_watcher()


def test_a_stopped_watcher_vouches_for_no_write(watched, monkeypatch):
    """Its last poll failed; with the watcher stopped there is still nothing that confirms the snapshot, so no check
    reads its absence as leave to write."""
    import psycopg

    rt, first, newer = watched
    monkeypatch.setattr(control, "current_pointer", REAL_POINTER)

    def down(*args, **kwargs):
        raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr(psycopg, "connect", down)
    rt._poll()
    rt.stop_watcher()
    assert rt._unconfirmed() is not None
    refused = rt.write(WRITE, WHO)
    assert refused.approved is False and refused.refusal == SnapshotUnavailable.MESSAGE
    assert _dispatched(rt.sent) == []


def test_a_read_still_in_flight_when_the_watcher_starts_changes_nothing_shared(published, monkeypatch):  # noqa: F811
    """A request reading the pointer itself (A) while a watcher starts and refuses a newer publication (B): when it
    finishes, the watcher's decision stands."""
    from mnemiq.superset.settings import SupersetSnapshotRefused

    rt, first, newer = published
    loaded = runtime_module.load_current_snapshot
    started = []

    def slow(settings, con):
        result = loaded(settings, con)  # A, read
        if not started:
            started.append(True)
            rt.start_watcher(interval_s=3600)  # meanwhile the watcher starts...
            _superset_refuses(monkeypatch)
            _pointer(monkeypatch, newer.version)
            rt._poll()  # ...and refuses B
        return result

    monkeypatch.setattr(runtime_module, "load_current_snapshot", slow)
    try:
        rt.reload_if_stale()  # A finishes
        with pytest.raises(SupersetSnapshotRefused):
            rt.reload_if_stale()
        assert rt.control_status()["refused"] is True and rt.control_status()["serves_published"] is False
    finally:
        rt.stop_watcher()


def test_two_first_starts_at_once_start_one_watcher(published, monkeypatch):  # noqa: F811
    """Both calls reach the start together: one starts the watcher, the other is refused, and a stop leaves none."""
    rt, first, newer = published
    barrier = threading.Barrier(2)

    def marking(self, name, value):
        if name == "_watcher_started" and value is True:
            try:
                barrier.wait(timeout=1)  # each caller, between its check and its mark, waits for the other if it can
            except threading.BrokenBarrierError:
                pass
        object.__setattr__(self, name, value)

    monkeypatch.setattr(runtime_module.Runtime, "__setattr__", marking)
    outcomes = []

    def start():
        try:
            rt.start_watcher(interval_s=3600)
            outcomes.append("started")
        except RuntimeError:
            outcomes.append("refused")

    callers = [threading.Thread(target=start) for _ in range(2)]
    for caller in callers:
        caller.start()
    for caller in callers:
        caller.join(10)
    try:
        assert sorted(outcomes) == ["refused", "started"]
    finally:
        assert rt.stop_watcher()
    assert not [t for t in threading.enumerate() if t.name == "mnemiq-snapshot-watcher" and t.is_alive()]


def test_a_reload_in_flight_as_the_watcher_starts_never_overwrites_its_failed_poll(published, monkeypatch):  # noqa: F811
    """The request's reload decides it may still publish, then the watcher starts and its poll fails: the request's
    confirmation lands before the start, or not at all, never after the failed poll."""
    import psycopg

    rt, first, newer = published
    sent = _may_write(rt, monkeypatch)
    confirmed = rt._confirmed
    other: list[threading.Thread] = []

    def watcher_starts_and_fails():
        monkeypatch.setattr(control, "current_pointer", REAL_POINTER)

        def down(*args, **kwargs):
            raise psycopg.OperationalError("connection refused")

        monkeypatch.setattr(psycopg, "connect", down)
        rt.start_watcher(interval_s=3600)
        rt._poll()

    def confirming(read_at):
        if not other:  # the request's own reload, about to publish its confirmation
            other.append(threading.Thread(target=watcher_starts_and_fails))
            other[0].start()
            other[0].join(0.5)  # meanwhile, on another thread, the watcher starts and its poll fails
        confirmed(read_at)

    monkeypatch.setattr(rt, "_confirmed", confirming)
    try:
        rt.reload_if_stale()  # unchanged: the request confirms the snapshot installed
        other[0].join(10)
        assert rt._last_poll_ok is False
        refused = rt.write(WRITE, WHO)
        assert refused.approved is False and _dispatched(sent) == []
    finally:
        rt.stop_watcher()

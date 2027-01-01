"""A watched write is checked once more inside the adapter: after the wait for a connection and the setup, right before
its statement is sent. A watcher that stopped vouching while the write waited (a failed poll, a newer snapshot, the
watcher stopped) stops the write there, and a transaction the call began is rolled back.

The check is a keyword only that final send passes, and only on a watched runtime: the decider's EXPLAIN read and an
unwatched write pass nothing."""

from __future__ import annotations

from contextlib import contextmanager

import duckdb
import pytest

import mnemiq.runtime as runtime_module
import mnemiq.store.control as control
from mnemiq.adapters.duckdb import execute_rows_bounded
from mnemiq.authz.grants import GrantSet
from mnemiq.runtime import SnapshotUnavailable
from tests.test_direct_doors_reload import REAL_POINTER, WHO, _pointer, published  # noqa: F401 (fixture)

WRITE = "UPDATE claim SET status = 'open' WHERE id = 1"


class _NotNow(Exception):
    pass


def _refuse():
    raise _NotNow()


class _Waiting:
    """An admission that runs `meanwhile` while the call waits to be let in, then lets it in."""

    def __init__(self, meanwhile, pooled: bool = False):
        self.meanwhile, self.pooled = meanwhile, pooled

    @contextmanager
    def admitted(self, timeout_s):
        self.meanwhile()
        yield


class _WritesClaims:
    def grants_for(self, identity):
        return GrantSet(frozenset({"claim"}), writable=frozenset({"claim"}))


def _may_write(rt, tmp_path) -> None:
    """Writes on, `claim` writable, and the source opened writable: the fixture's adapter reads it read-only, and one
    file opens with one configuration in a process, so that connection is closed first."""
    from mnemiq.adapters.duckdb import DuckDBAdapter

    rt.settings = rt.settings.model_copy(update={"write_enabled": True})
    rt.authz = _WritesClaims()
    rt.adapter._con.close()
    rt.adapter = DuckDBAdapter.duckdb(str(tmp_path / "claims.duckdb"), read_only=False)


def test_a_check_that_refuses_sends_nothing_and_rolls_back_the_calls_setup(tmp_path):
    con = duckdb.connect(str(tmp_path / "source.duckdb"))
    con.execute("CREATE TABLE t (v INTEGER)")
    pooled = _Waiting(lambda: None, pooled=True)  # a transaction of its own, as a pooled source's call takes
    with pytest.raises(_NotNow):
        execute_rows_bounded(con, "INSERT INTO t VALUES (2)", None, ("INSERT INTO t VALUES (1)",), pooled,
                             before_send=_refuse)
    assert con.execute("SELECT count(*) FROM t").fetchone() == (0,)  # neither the statement nor the setup's row
    execute_rows_bounded(con, "INSERT INTO t VALUES (2)", None, ("INSERT INTO t VALUES (1)",), pooled,
                         before_send=lambda: None)
    assert con.execute("SELECT count(*) FROM t").fetchone() == (2,)


def test_the_check_runs_after_the_wait_for_a_connection(tmp_path):
    con = duckdb.connect(str(tmp_path / "source.duckdb"))
    order = []
    execute_rows_bounded(con, "SELECT 1", None, (), _Waiting(lambda: order.append("let in")),
                         before_send=lambda: order.append("checked"))
    assert order == ["let in", "checked"]


def test_a_federated_write_hands_the_check_to_the_call(monkeypatch):
    import mnemiq.adapters.federated as federated
    from mnemiq.adapters.federated import FederatedAdapter

    handed = {}
    monkeypatch.setattr(federated, "execute_rows_bounded",
                        lambda con, sql, timeout_s, setup=(), admission=None, before_send=None, checked=False,
                        targets=(): handed.update(before_send=before_send, checked=checked, targets=targets) or [])
    adapter = FederatedAdapter.__new__(FederatedAdapter)
    adapter._con, adapter._admission, adapter._checked = duckdb.connect(), None, True
    adapter.registry, adapter._postgres = {"claims": "public", "notes": "main"}, {"claims"}
    adapter.execute_write("UPDATE claims.public.claim SET status = 'open'", ["notes", "claims"], before_send=_refuse)
    # And the check of the write's projected columns, which a federation with a PostgreSQL source runs, with the
    # PostgreSQL ones of its catalogs, where the table it writes is compared.
    assert handed["before_send"] is _refuse and handed["checked"] is True and handed["targets"] == ["claims"]


def test_an_oracle_write_is_checked_after_its_connection_and_before_its_statement(monkeypatch):
    import tests.test_oracle_call_timeout_on_a_closed_connection as fake

    executed: list[str] = []
    monkeypatch.setattr(fake._Cursor, "execute", lambda self, sql, **binds: executed.append(sql))
    monkeypatch.setattr(fake._Connection, "commit", lambda self: executed.append("COMMIT"), raising=False)
    adapter = fake._pooled(fake._Connection(), read_only=False)
    with pytest.raises(_NotNow):
        adapter.execute("UPDATE claim SET status = 'open'", before_send=_refuse)
    assert "UPDATE claim SET status = 'open'" not in executed and "COMMIT" not in executed
    adapter.execute("UPDATE claim SET status = 'open'", before_send=lambda: None)
    assert executed[-2:] == ["UPDATE claim SET status = 'open'", "COMMIT"]


@pytest.fixture
def watched_source(published, tmp_path):  # noqa: F811
    """`published`'s runtime over its real DuckDB source, `claim` writable, with a watcher that polls only when a test
    says so."""
    rt, first, newer = published
    _may_write(rt, tmp_path)
    rt.start_watcher(interval_s=3600)
    rt._poll()
    yield rt, first, newer
    rt.stop_watcher()


def _status(rt) -> str:
    return rt.adapter.execute("SELECT status FROM claim WHERE id = 1")[0][0]


def _failed_poll(rt, monkeypatch):
    import psycopg

    def down(*args, **kwargs):
        raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr(control, "current_pointer", REAL_POINTER)
    monkeypatch.setattr(psycopg, "connect", down)
    rt._poll()


@pytest.mark.parametrize("meanwhile", ["a failed poll", "a newer snapshot", "the watcher stopped"])
def test_a_watched_write_is_not_sent_when_the_watcher_stopped_vouching_while_it_waited(watched_source, monkeypatch,
                                                                                        meanwhile):
    rt, first, newer = watched_source
    sending, changed = [], []
    execute = rt.adapter.execute

    def marking(sql, *args, **kwargs):
        if sql.lstrip().upper().startswith("UPDATE"):  # the write itself, not a read the decision made
            sending.append(sql)
        return execute(sql, *args, **kwargs)

    def while_waiting():
        if sending and not changed:  # the change comes while the write itself waits for its connection
            changed.append(meanwhile)
            if meanwhile == "a failed poll":
                _failed_poll(rt, monkeypatch)
            elif meanwhile == "a newer snapshot":
                _pointer(monkeypatch, newer.version)
                rt._poll()
            else:
                rt.stop_watcher()

    monkeypatch.setattr(rt.adapter, "execute", marking)
    rt.adapter._admission = _Waiting(while_waiting)
    result = rt.write(WRITE, WHO)
    assert changed, "the write never waited for its connection"
    assert result.approved is False and result.refusal == SnapshotUnavailable.MESSAGE
    assert _status(rt) == "withdrawn"


def test_a_watched_write_the_watcher_still_vouches_for_is_sent(watched_source):
    rt, first, newer = watched_source
    rt.adapter._admission = _Waiting(lambda: None)
    assert rt.write(WRITE, WHO).approved is True
    assert _status(rt) == "open"


def test_an_unwatched_write_hands_the_adapter_no_check(published, monkeypatch, tmp_path):  # noqa: F811
    """A runtime never watched (a one-shot command) calls its adapter as before, so an adapter that takes only the
    statement still writes."""
    rt, first, newer = published
    _may_write(rt, tmp_path)
    sent = []
    execute = rt.adapter.execute
    monkeypatch.setattr(rt.adapter, "execute", lambda sql: sent.append(sql) or execute(sql))
    assert rt.write(WRITE, WHO).approved is True
    assert WRITE in sent and _status(rt) == "open"


def test_the_runtime_check_is_the_one_its_dispatch_reads(watched_source, monkeypatch):
    """The check handed to the adapter refuses for the reasons the dispatch refuses: run on its own after a failed
    poll, it raises."""
    rt, first, newer = watched_source
    handed = {}
    execute = rt.adapter.execute

    def keeping(sql, timeout_s=None, before_send=None):
        if before_send is not None:
            handed["check"] = before_send
        return execute(sql, timeout_s)

    monkeypatch.setattr(rt.adapter, "execute", keeping)
    assert rt.write(WRITE, WHO).approved is True
    _failed_poll(rt, monkeypatch)
    with pytest.raises(runtime_module.WriteNotVouched):
        handed["check"]()

"""Each call an adapter makes on a DuckDB source runs on a cursor of its own.

DuckDB documents a connection as used by one thread at a time, and a cursor -- a connection of its own on the same
database -- as the way for several threads to use one database. The server answers requests on worker threads through
one adapter over one DuckDB connection: a DuckDB file, a PostgreSQL or SQLite source attached through DuckDB, or
several sources attached at once (`FederatedAdapter`). Each call the adapter makes -- a statement, its EXPLAIN proof, a
catalogue or column listing, a value probe -- opens a cursor of that connection, set up as the connection is (its
`USE`), and closes it after the call: calls run side by side, a statement in flight holds up no other call, and a
timeout interrupts its own statement. On an attached PostgreSQL source each call is one transaction on one server
connection, and at most `pg_pool_max` calls run on the source at once: a call waits to be let in no longer than its own
time limit, and a call let in waits for no other call's connection -- it takes one the pool holds free or opens one of
its own, a statement scanning a large table holding every pooled connection or not. The server then holds at most
`pg_pool_max` x (2 + k) - 1 connections to the source, k being the most scans of large tables in one statement reading
the source more than once. A call on a DuckDB file opens no transaction; one on a SQLite file, or a federation of them, is
one transaction, and waits for no other; in a federation with a PostgreSQL source every call waits its turn, calls to its
other sources too.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import threading
import time
import types
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import duckdb
import pytest

from mnemiq.adapters import call_locks, federated
from mnemiq.adapters import duckdb as duckdb_module
from mnemiq.adapters.duckdb import DuckDBAdapter
from mnemiq.adapters.duckdb_file import MAY_BE_CALLED
from mnemiq.adapters.federated import FederatedAdapter
from mnemiq.config import SourceSpec
from mnemiq.duckdb_extensions import connect_duckdb
from tests.concurrency import HELD_ROW, Call, Held, answered_while_busy, hammer, needs_fifo

PARTS = 8
ROWS_EACH = 300
# A statement that runs for seconds and stops at an interrupt: long enough to overrun a short timeout on any machine.
LONG = "SELECT count(*) FROM range(2000) a, range(2000) b, range(2000) c WHERE a.range + b.range + c.range < 0"


def _rows(part: int) -> list[tuple]:
    """Part `part`'s rows in id order; each label names its part and position, so a result shows the statement that
    produced it."""
    return [(part * ROWS_EACH + k, f"part{part}", f"label-{part}-{k}") for k in range(ROWS_EACH)]


def _reads(part: int, catalog: str = "") -> str:
    """The statement reading part `part`'s rows, in a stable order."""
    table = f"{catalog}.claim" if catalog else "claim"
    return f"SELECT id, part, label FROM {table} WHERE part = 'part{part}' ORDER BY id"


def _duckdb_file(path: Path) -> str:
    con = duckdb.connect(str(path))
    con.execute("CREATE TABLE claim (id INTEGER, part VARCHAR, label VARCHAR)")
    con.executemany("INSERT INTO claim VALUES (?, ?, ?)", [r for p in range(PARTS) for r in _rows(p)])
    con.execute("CREATE MACRO doubled(x) AS x * 2")
    con.execute("CREATE VIEW recent AS SELECT id FROM claim WHERE id > 100")
    con.execute("COMMENT ON TABLE claim IS 'one row per claim'")
    con.close()
    return str(path)


def _sqlite_file(path: Path) -> str:
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE claim (id INTEGER, part TEXT, label TEXT)")
    con.executemany("INSERT INTO claim VALUES (?, ?, ?)", [r for p in range(PARTS) for r in _rows(p)])
    con.commit()
    con.close()
    return str(path)


@pytest.fixture(autouse=True)
def _the_pipe_may_be_read(monkeypatch):
    monkeypatch.setattr("mnemiq.adapters.duckdb_file.MAY_BE_CALLED", MAY_BE_CALLED | {"read_csv"})


def _source(kind: str, tmp_path: Path):
    """An adapter of `kind` over a source holding every part's rows, as a deployment builds it. Its connection opens no
    other file, so the folder of the pipe a statement is held on (`Held`) is left open (`_reading`), and over a DuckDB
    file the function that reads it may be called (`_the_pipe_may_be_read`)."""
    with pytest.MonkeyPatch.context() as patched:
        for module in (duckdb_module, federated):
            patched.setattr(module, "connect_duckdb", lambda **how: _reading(tmp_path, connect_duckdb(**how)))
        if kind == "duckdb":
            return DuckDBAdapter.duckdb(_duckdb_file(tmp_path / "claims.duckdb"))
        if kind == "sqlite":
            return DuckDBAdapter.sqlite(_sqlite_file(tmp_path / "claims.sqlite"))
        assert kind == "federated", kind
        specs = [SourceSpec(id=name, kind="sqlite", target=_sqlite_file(tmp_path / f"{name}.sqlite"), catalog=name,
                            schema="main") for name in ("a", "b")]
        return FederatedAdapter(specs)


def _reading(folder: Path, con):
    """`con`, which reads the files of `folder` though its external access is turned off after."""
    con.execute(f"SET allowed_directories = ['{folder}']")
    return con


def _statement(kind: str, part: int) -> str:
    """Part `part`'s statement on a source of `kind`; a federated one names its catalog, half on each."""
    return _reads(part, "ab"[part % 2] if kind == "federated" else "")


def _arrow_rows(table) -> list[tuple]:
    return [tuple(row.values()) for row in table.to_pylist()]


RUNS = {"execute": lambda adapter: adapter.execute,
        "execute_arrow": lambda adapter: (lambda sql, timeout_s=None: _arrow_rows(
            adapter.execute_arrow(sql, timeout_s=timeout_s)))}


@needs_fifo
@pytest.mark.parametrize("run", sorted(RUNS))
@pytest.mark.parametrize("kind", ["duckdb", "sqlite", "federated"])
def test_a_call_answers_while_another_statement_is_in_flight(tmp_path, kind, run):
    adapter = _source(kind, tmp_path)
    execute = RUNS[run](adapter)
    with Held(tmp_path, execute) as held:
        other = Call(lambda: execute(_statement(kind, 3), timeout_s=30))
        answered_while_held = other.join(20)
        held.release()
        assert other.join(60)
    assert answered_while_held, "a call waited on another call's statement"
    assert other.raised is None and other.value == _rows(3)
    assert held.call.raised is None and held.call.value == [(HELD_ROW,)]


@needs_fifo
@pytest.mark.parametrize("kind", ["duckdb", "federated"])
def test_a_timeout_interrupts_its_own_statement_and_no_other(tmp_path, kind):
    adapter = _source(kind, tmp_path)
    execute = RUNS["execute_arrow"](adapter)
    with Held(tmp_path, execute) as held:
        started = time.monotonic()
        timed = Call(lambda: adapter.execute_arrow(LONG, timeout_s=0.2))
        ended_while_held = timed.join(20)
        took = time.monotonic() - started
        held.release()
        assert timed.join(120)
    assert ended_while_held and took < 20, "a timeout waited on another call's statement"
    assert isinstance(timed.raised, duckdb.InterruptException), timed.raised
    assert held.call.raised is None, f"a timeout interrupted a statement other than its own: {held.call.raised!r}"
    assert held.call.value == [(HELD_ROW,)]


# Every catalogue read an adapter of the kind has, each as it is asked; sorted where the read promises no order (the
# function catalogue's names come back in any order, even on one thread).
CATALOGUE = {"list_columns": lambda a: a.list_columns(), "introspect": lambda a: sorted(a.introspect()),
             "user_functions": lambda a: sorted(a.user_functions()),
             "builtin_functions": lambda a: sorted(a.builtin_functions()),
             "reachable_user_functions": lambda a: sorted(a.reachable_user_functions()),
             "view_definitions": lambda a: a.view_definitions(), "foreign_keys": lambda a: a.foreign_keys(),
             "comments": lambda a: a.comments(["claim"]), "copy_state": lambda a: a.copy_state()}


def _every_path(adapter, kind: str) -> Callable[[int, int], bool]:
    """Each thread its own part's statement, through the result-set and the row path in turn, and now and then its
    EXPLAIN proof or one of the adapter's catalogue reads, each checked against what it answers alone."""
    from mnemiq.sql.prove import prove

    reads = {name: read for name, read in CATALOGUE.items() if hasattr(adapter, name)}
    alone = {name: read(adapter) for name, read in reads.items()}
    names = sorted(reads)

    def call(i: int, k: int) -> bool:
        sql = _statement(kind, i)
        if k % 20 == 1:
            return prove(adapter, sql) is None
        if k % 20 == 2:
            name = names[(i + k // 20) % len(names)]
            return reads[name](adapter) == alone[name]
        if k % 2:
            return adapter.execute(sql, timeout_s=30) == _rows(i)
        return _arrow_rows(adapter.execute_arrow(sql, timeout_s=30)) == _rows(i)

    return call


@pytest.mark.parametrize(("kind", "rounds"), [("duckdb", 1000), ("sqlite", 250), ("federated", 250)])
def test_calls_from_eight_threads_at_once_answer_as_each_does_alone(tmp_path, kind, rounds):
    adapter = _source(kind, tmp_path)
    assert hammer(PARTS, rounds, _every_path(adapter, kind)) == (0, 0, PARTS * rounds)


@pytest.mark.parametrize("kind", ["duckdb", "sqlite"])
def test_each_call_binds_names_as_the_adapters_connection_does(tmp_path, kind):
    """A bare table name, the current catalog and schema and the search path read the same on every call as on the
    connection the adapter set up, so a statement binds on a call as it did there."""
    adapter = _source(kind, tmp_path)
    probe = ("SELECT current_database(), current_schema(), current_setting('search_path'), count(*), "
             "min(label) FROM claim")
    alone = adapter._con.execute(probe).fetchall()
    assert alone[0][3] == PARTS * ROWS_EACH
    assert adapter.execute(probe) == alone
    assert _arrow_rows(adapter.execute_arrow(probe, timeout_s=30)) == alone


def test_a_macro_on_the_search_path_is_reachable_on_a_call(tmp_path):
    """The function catalogue reads the search path on the call's own cursor: a macro in the source's schema is
    reachable there as on the adapter's connection."""
    from mnemiq.adapters.duckdb import duckdb_reachable_user_functions

    adapter = _source("duckdb", tmp_path)
    assert duckdb_reachable_user_functions(adapter._con) == ["doubled"]
    assert adapter.reachable_user_functions() == ["doubled"]


def test_a_federated_call_reads_the_catalogs_as_the_adapters_connection_does(tmp_path):
    adapter = _source("federated", tmp_path)
    probe = ("SELECT current_database(), current_schema(), current_setting('search_path'), "
             "(SELECT count(*) FROM a.claim), (SELECT count(*) FROM b.claim)")
    assert adapter.execute(probe) == adapter._con.execute(probe).fetchall()


def test_a_local_only_adapter_refuses_a_set_on_every_call(tmp_path):
    """The configuration lock holds on the cursor a statement runs on, as on the adapter's connection. The file is
    trusted, so that DuckDB is given the SET: beside its view mnemiq sends a SELECT or a write alone."""
    adapter = DuckDBAdapter.duckdb(_duckdb_file(tmp_path / "claims.duckdb"), local_only=True, trust_views=True)
    for sql in ("SET autoload_known_extensions = true", "SET lock_configuration = false"):
        with pytest.raises(duckdb.InvalidInputException, match="Cannot change configuration option"):
            adapter.execute(sql)
        with pytest.raises(duckdb.InvalidInputException, match="Cannot change configuration option"):
            adapter.execute_arrow(sql, timeout_s=30)
    assert adapter.execute("SELECT current_setting('autoload_known_extensions'), "
                           "current_setting('lock_configuration'), count(*) FROM claim") == [
        (False, True, PARTS * ROWS_EACH)]


def _answers_while_its_connection_is_busy(adapter, kind: str, held: Held) -> None:
    """With a statement `held` in flight on the adapter's own connection, every read and statement the adapter makes
    still answers, each as it answers alone: none of them runs on that connection."""
    from mnemiq.sql.prove import prove

    reads = {name: read for name, read in CATALOGUE.items() if hasattr(adapter, name)}
    expected = {name: read(adapter) for name, read in reads.items()}
    calls = {name: (lambda read=read: read(adapter)) for name, read in reads.items()}
    sql = _statement(kind, 4)
    calls.update(execute=lambda: adapter.execute(sql, timeout_s=30),
                 execute_arrow=lambda: _arrow_rows(adapter.execute_arrow(sql, timeout_s=30)),
                 prove=lambda: prove(adapter, sql))
    expected.update(execute=_rows(4), execute_arrow=_rows(4), prove=None)
    with held:
        answered_while_busy(calls, expected)


@needs_fifo
@pytest.mark.parametrize("kind", ["duckdb", "sqlite", "federated"])
def test_every_call_answers_while_the_adapters_own_connection_is_busy(tmp_path, kind):
    adapter = _source(kind, tmp_path)
    _answers_while_its_connection_is_busy(adapter, kind, Held(tmp_path, lambda sql: adapter._con.execute(sql).fetchall()))


class _Opening:
    """A DuckDB connection that hands out its real cursors and keeps each one, so a test can ask whether it is closed."""

    def __init__(self, con) -> None:
        self._con, self.opened = con, []
        call_locks._SOURCES[self] = call_locks._sources(con)

    def cursor(self):
        cursor = self._con.cursor()
        self.opened.append(cursor)
        return cursor

    def __getattr__(self, name):
        return getattr(self._con, name)


def _closed(cursor) -> bool:
    try:
        cursor.execute("SELECT 1")
    except duckdb.ConnectionException:
        return True
    return False


@pytest.mark.parametrize("kind", ["duckdb", "federated"])
def test_every_calls_cursor_is_closed_after_it_whether_or_not_it_succeeds(tmp_path, kind):
    adapter = _source(kind, tmp_path)
    adapter._con = opening = _Opening(adapter._con)
    for name, read in CATALOGUE.items():
        if hasattr(adapter, name):
            read(adapter)
    assert adapter.execute(_statement(kind, 1)) == _rows(1)
    assert _arrow_rows(adapter.execute_arrow(_statement(kind, 2), timeout_s=30)) == _rows(2)
    for failing in (lambda: adapter.execute("SELECT * FROM nowhere"),
                    lambda: adapter.execute_arrow("SELECT * FROM nowhere", timeout_s=30),
                    lambda: adapter.execute_arrow(LONG, timeout_s=0.1)):
        with pytest.raises(duckdb.Error):
            failing()
    assert len(opening.opened) >= 6 and all(_closed(cursor) for cursor in opening.opened)
    assert adapter._con.execute("SELECT 2").fetchall() == [(2,)], "the adapter's own connection stays open"


def test_a_timer_that_fires_as_its_call_ends_finds_nothing_to_interrupt():
    """The timer interrupts the call's own cursor, and one that fires once the call has closed it raises nothing."""
    from mnemiq.adapters.duckdb import _interrupt

    cursor = duckdb.connect().cursor()
    cursor.close()
    _interrupt(cursor)



def test_a_calls_setup_and_statement_are_one_transaction_committed_at_its_end_and_rolled_back_on_a_fault():
    from mnemiq.duckdb_extensions import statement_cursor

    con = duckdb.connect()
    con.execute("CREATE TABLE t (x INTEGER)")
    with statement_cursor(con, ("CREATE TEMP TABLE seen AS SELECT txid_current() AS txid",), transaction=True) as cursor:
        assert cursor.execute("SELECT txid = txid_current() FROM seen").fetchone() == (True,)
        cursor.execute("INSERT INTO t VALUES (1)")
    assert con.execute("SELECT x FROM t").fetchall() == [(1,)], "committed at the call's end"
    with pytest.raises(RuntimeError, match="fault"):
        with statement_cursor(con, transaction=True) as cursor:
            cursor.execute("INSERT INTO t VALUES (2)")
            raise RuntimeError("fault")
    assert con.execute("SELECT x FROM t").fetchall() == [(1,)], "rolled back on the fault"



@pytest.mark.parametrize("fails", ["its statement", "its commit"])
def test_a_calls_transaction_is_rolled_back_by_a_statement_of_its_own_before_its_cursor_closes(fails):
    """So a rollback that fails, the source having ended the connection the transaction held, fails as a statement does,
    and the call's own error leaves: left to the closing of the cursor, it ends the process."""
    from mnemiq.duckdb_extensions import statement_cursor

    sent = []

    class _Cursor:
        def execute(self, sql):
            sent.append(sql)
            if sql == "ROLLBACK" or (sql == "COMMIT" and fails == "its commit"):
                raise duckdb.Error(f'Failed to execute query "{sql}": ')

        def close(self):
            sent.append("closed")

    con = types.SimpleNamespace(cursor=_Cursor)
    with pytest.raises(duckdb.Error if fails == "its commit" else RuntimeError):
        with statement_cursor(con, ("USE src",), transaction=True):
            if fails == "its statement":
                raise RuntimeError("fault")
    assert sent == ["BEGIN", "USE src", *(["COMMIT"] if fails == "its commit" else []), "ROLLBACK", "closed"]
    sent.clear()
    with pytest.raises(RuntimeError), statement_cursor(con, transaction=False):
        raise RuntimeError("fault")
    assert sent == ["closed"]


def test_a_calls_cursor_is_closed_though_its_rollback_is_interrupted():
    from mnemiq.duckdb_extensions import statement_cursor

    sent = []

    class _Cursor:
        def execute(self, sql):
            sent.append(sql)
            if sql == "ROLLBACK":
                raise KeyboardInterrupt

        def close(self):
            sent.append("closed")

    with pytest.raises(KeyboardInterrupt), statement_cursor(types.SimpleNamespace(cursor=_Cursor), transaction=True):
        raise RuntimeError("fault")
    assert sent == ["BEGIN", "ROLLBACK", "closed"]


class _Statements:
    """A DuckDB connection whose cursors are its own, each statement run on one recorded in `sent`."""

    def __init__(self, con) -> None:
        self._con, self.sent = con, []
        call_locks._SOURCES[self] = call_locks._sources(con)

    def cursor(self):
        return _RecordingCursor(self._con.cursor(), self.sent)

    def __getattr__(self, name):
        return getattr(self._con, name)


class _RecordingCursor:
    def __init__(self, cursor, sent) -> None:
        self._cursor, self._sent = cursor, sent

    def execute(self, sql, *args):
        self._sent.append(sql)
        return self._cursor.execute(sql, *args)

    def __getattr__(self, name):
        return getattr(self._cursor, name)


def _calls_on(adapter, kind: str) -> list[str]:
    """What a statement run both ways and a catalogue read send on their cursors."""
    adapter._con = statements = _Statements(adapter._con)
    assert adapter.execute(_statement(kind, 1), timeout_s=30) == _rows(1)
    assert _arrow_rows(adapter.execute_arrow(_statement(kind, 2), timeout_s=30)) == _rows(2)
    assert adapter.list_columns()
    return statements.sent



class _AdmittedSource:
    """An in-memory DuckDB source behind an admission of one slot, run as the adapters run a call."""

    def __init__(self) -> None:
        from mnemiq.adapters.duckdb import Admission

        self.con = duckdb.connect()
        self.admission = Admission(1, wait_s=10)
        self.setup: tuple[str, ...] = ()

    def with_setup(self, *statements: str) -> _AdmittedSource:
        """The source with `statements` run first on every call's cursor, as an adapter's `USE` is."""
        self.setup = statements
        return self

    def execute_arrow(self, sql, timeout_s=None):
        from mnemiq.adapters.duckdb import execute_bounded

        return execute_bounded(self.con, sql, timeout_s, setup=self.setup, admission=self.admission)

    def source_unavailable(self, exc):
        from mnemiq.adapters.duckdb import unavailable_fault

        return unavailable_fault(exc)

    def run_after_a_wait(self, hold_s: float):
        """A run with a 1 s limit, of a statement that takes seconds, while another call holds the one slot `hold_s`."""
        from mnemiq.execute.runner import run

        holding, release = threading.Event(), threading.Event()

        def hold() -> None:
            with self.admission.admitted(None):
                holding.set()
                release.wait(hold_s)

        holder = threading.Thread(target=hold, daemon=True)
        holder.start()
        assert holding.wait(10)
        try:
            return Call(lambda: run(self, LONG, timeout_s=1.0))
        finally:
            holder.join(10)


def test_a_call_cut_off_after_waiting_half_its_limit_or_more_is_answered_as_the_source_not_answering():
    """A run with a 1 s limit that waited 0.7 s to be let in has 0.3 s to run its statement and is cut off: the source
    did not answer in time, which no cheaper statement would change."""
    from mnemiq.execute.runner import SourceUnavailableError

    waiting = _AdmittedSource().run_after_a_wait(0.7)
    assert waiting.join(20)
    assert isinstance(waiting.raised, SourceUnavailableError), waiting.raised


def test_a_call_cut_off_after_a_short_wait_is_still_a_query_too_slow_to_finish():
    """A run with a 1 s limit that waited 0.1 s and is cut off ran most of its limit: it timed out, the statement's
    cost, and the answer says to make it cheaper."""
    from mnemiq.execute.runner import ExecutionError, SourceUnavailableError

    waiting = _AdmittedSource().run_after_a_wait(0.1)
    assert waiting.join(20)
    assert isinstance(waiting.raised, ExecutionError), waiting.raised
    assert not isinstance(waiting.raised, SourceUnavailableError), waiting.raised
    assert "timed out" in waiting.raised.repair_text

def test_a_federated_write_takes_each_of_its_catalogs_before_it_is_sent(tmp_path):
    """A write through a federation's write door runs, before the write, a `USE` of each catalog it is given, and of no
    other: the setup where a call takes each of its connections; then a reset of the search path, which returns the
    call to the catalog, schema and empty search path it started with. The write binds as it does without them, every
    name in it carrying its catalog and schema, and a context function -- read, written, or in a predicate choosing
    the rows -- reads what it reads without the door. The first such call is set up twice (`admitted_cursor`)."""
    specs = [SourceSpec(id=name, kind="sqlite", target=_sqlite_file(tmp_path / f"{name}.sqlite"), catalog=name,
                        schema="main") for name in ("a", "b")]
    adapter = FederatedAdapter(specs, read_only=False)
    write = "UPDATE a.main.claim SET label = 'written' WHERE id IN (SELECT id FROM b.main.claim WHERE part = 'part2')"
    adapter._con = statements = _Statements(adapter._con)
    adapter.execute_write(write, ("a", "b"))
    uses = [s for s in statements.sent if s.startswith(("USE", "RESET"))]
    assert uses == ['USE "a"."main"', 'USE "b"."main"', "RESET search_path"] * 2, uses
    assert statements.sent.index("RESET search_path") < statements.sent.index(write), statements.sent
    written = adapter.execute("SELECT id FROM a.main.claim WHERE label = 'written' ORDER BY id")
    assert written == [(row[0],) for row in _rows(2)], "the write changed the rows it names, as without a USE"
    context = ("SELECT current_database(), current_schema(), CAST(current_schemas(false) AS VARCHAR), "
               "current_setting('search_path')")
    assert adapter.execute_write(context, ("a", "b")) == adapter.execute(context) == [("memory", "main", "[]", "")]
    for door in (True, False):
        chosen = ("UPDATE b.main.claim SET label = 'chosen' WHERE len(current_schemas(false)) = 0 AND id = "
                  f"{2 if door else 3}")
        adapter.execute_write(chosen, ("b",)) if door else adapter.execute(chosen)
    assert adapter.execute("SELECT id FROM b.main.claim WHERE label = 'chosen' ORDER BY id") == [(2,), (3,)]


def test_a_federated_write_door_takes_the_catalogs_as_the_registry_spells_them(tmp_path):
    """The door takes each catalog by the name the federation attached it by, never another that folds to it -- `ss` is
    not `ß` -- and refuses a catalog it does not attach before anything is sent."""
    specs = [SourceSpec(id=name, kind="sqlite", target=_sqlite_file(tmp_path / f"{name}.sqlite"), catalog=catalog,
                        schema="main") for name, catalog in (("double-s", "ss"), ("sharp-s", "ß"))]
    adapter = FederatedAdapter(specs, read_only=False)
    adapter._con = statements = _Statements(adapter._con)
    adapter.execute_write('UPDATE "ss".main.claim SET label = \'ss\' WHERE id = 1', ("ss",))
    assert [s for s in statements.sent if s.startswith("USE")] == ['USE "ss"."main"'] * 2, statements.sent
    sent = len(statements.sent)
    with pytest.raises(LookupError, match="does not attach: SS"):
        adapter.execute_write('UPDATE "ss".main.claim SET label = \'SS\' WHERE id = 2', ("SS",))
    assert statements.sent[sent:] == [], "nothing is sent for a catalog the federation does not attach"
    assert adapter.execute('SELECT id FROM "ss".main.claim WHERE label IN (\'ss\', \'SS\') ORDER BY id') == [(1,)]


def test_a_federated_write_through_the_runtime_stores_what_the_plain_path_stores(tmp_path):
    """An approved federated write storing its context through `Runtime.write`, which sends it through the write door,
    stores what the same statement stores run without the door."""
    from mnemiq.authz.grants import GrantSet
    from mnemiq.contract import IdentityContext

    federation = _claims_federation(tmp_path)
    runtime = _runtime_writing(federation, GrantSet(frozenset({"b.note"}), writable=frozenset({"b.note"})))
    asked = "INSERT INTO b.note SELECT 1, CAST(current_schemas(false) AS VARCHAR) || current_schema()"
    result = runtime.write(asked, IdentityContext(tenant_id="t", principal_id="writer", roles=["writer"]))
    assert result.approved, result.refusal
    federation.execute(result.target_sql.replace("SELECT 1,", "SELECT 2,"))
    assert federation.execute("SELECT id, label FROM b.main.note ORDER BY id") == [(1, "[]main"), (2, "[]main")]


def _claims_federation(tmp_path: Path) -> FederatedAdapter:
    """Two SQLite files, `a` and `b`, each holding every part's claims, and `b` an empty `note` table too."""
    files = {name: _sqlite_file(tmp_path / f"{name}.sqlite") for name in ("a", "b")}
    with sqlite3.connect(files["b"]) as con:
        con.execute("CREATE TABLE note (id INTEGER, label TEXT)")
    specs = [SourceSpec(id=name, kind="sqlite", target=path, catalog=name, schema="main") for name, path in files.items()]
    return FederatedAdapter(specs, read_only=False)


def _runtime_writing(adapter, grants, catalogs=("a", "b")):
    """A runtime writing through `adapter` under `grants`, its snapshot every `claim` column of `catalogs` and
    `b.note`'s."""
    from mnemiq.contract import Column, Snapshot
    from mnemiq.runtime import Runtime

    class _Grants:
        def grants_for(self, _identity):
            return grants

    snapshot = Snapshot(version="v1", source_id="federated", created_at="t", columns=[
        Column(id=f"{catalog}.claim.{column}", object_id=f"{catalog}.claim", name=column)
        for catalog in catalogs for column in ("id", "part", "label")] + [
        Column(id=f"b.note.{column}", object_id="b.note", name=column) for column in ("id", "label")])
    return Runtime(con=None, snapshot=snapshot, adapter=adapter, agent=None, embedder=None, authz=_Grants(),
                   settings=_WritesEnabled())


class _RecordingDoor:
    """A federation whose write door records the catalogs each write is given."""

    def __init__(self, federation) -> None:
        self._federation, self.given = federation, []
        self.dialect, self.registry, self.catalogs = federation.dialect, federation.registry, federation.catalogs

    def __getattr__(self, attribute):
        return getattr(self._federation, attribute)

    def execute_write(self, sql, catalogs, timeout_s=None):
        self.given.append(tuple(catalogs))
        return self._federation.execute_write(sql, catalogs, timeout_s)


def test_a_federated_write_through_the_runtime_takes_every_catalog_it_reads(tmp_path):
    """`Runtime.write` sends a federated write through the federation's write door, naming every catalog the write
    reads as it is sent as well as the one it writes -- a catalog it reads only through a row filter among them -- so
    each catalog's connection is taken before the write is sent. Each write is applied once."""
    from mnemiq.authz.grants import GrantSet
    from mnemiq.contract import IdentityContext

    who = IdentityContext(tenant_id="t", principal_id="writer", roles=["writer"])
    federation = _claims_federation(tmp_path)
    door = _RecordingDoor(federation)
    reading = _runtime_writing(door, GrantSet(frozenset({"a.claim", "b.claim"}), writable=frozenset({"b.claim"})))
    result = reading.write("UPDATE b.claim SET label = (SELECT max(label) FROM a.claim) WHERE id = 1", who)
    assert result.approved, result.refusal
    highest = max(row[2] for part in range(PARTS) for row in _rows(part))
    assert federation.execute("SELECT label FROM b.main.claim WHERE id = 1") == [(highest,)]

    # The write names only `b`; the row filter on the table it reads, `b.claim`, reads `a`.
    filtered = _runtime_writing(door, GrantSet(frozenset({"b.claim", "b.note"}), writable=frozenset({"b.note"}),
                                               row_filters={"b.claim": "id IN (SELECT c.id FROM a.claim c "
                                                                       "WHERE c.part = 'part1')"}))
    result = filtered.write("INSERT INTO b.note SELECT id, label FROM b.claim", who)
    assert result.approved, result.refusal
    assert door.given == [("a", "b"), ("a", "b")], door.given
    added = federation.execute("SELECT id, label FROM b.main.note ORDER BY id")
    assert added == [(row[0], row[2]) for row in _rows(1)], "the filter, read from `a`, kept the rows it keeps"


def test_a_call_on_a_duckdb_file_opens_no_transaction(tmp_path):
    sent = _calls_on(_source("duckdb", tmp_path), "duckdb")
    assert not {"BEGIN", "COMMIT"} & set(sent), sent


@pytest.mark.parametrize("kind", ["sqlite", "federated"])
def test_a_call_on_sqlite_files_alone_is_one_transaction(tmp_path, kind):
    """A file is then to its statement as it was when it was asked for its views. The first call of each setup rolls its
    transaction back and is set up in another, as on an attached PostgreSQL (`admitted_cursor`): the look at the file and
    the statement are both in the last."""
    sent = _calls_on(_source(kind, tmp_path), kind)
    again = 2 if kind == "sqlite" else 0  # a read of a federation has no setup
    assert (sent.count("BEGIN"), sent.count("ROLLBACK"), sent.count("COMMIT")) == (3 + again, again, 3), sent
    assert sent[0] == "BEGIN" and sent[-1] == "COMMIT", sent
    for run, part in enumerate((1, 2)):
        ended = [i for i, sql in enumerate(sent) if sql == "COMMIT"][run]
        within = sent[max(i for i, sql in enumerate(sent[:ended]) if sql == "BEGIN"):ended]
        assert [i for i, sql in enumerate(within) if "sqlite_query" in sql][0] < within.index(_statement(kind, part)), sent


def test_a_call_waits_to_be_let_in_no_longer_than_its_own_time_limit():
    """With every slot taken, a call with a time limit of its own waits that long, and one without waits the
    statement limit; either then raises `NoConnectionInTime`, which is read as the source not answering. A slot that
    comes free lets the next call in."""
    from mnemiq.adapters.base import NoConnectionInTime
    from mnemiq.adapters.duckdb import Admission, unavailable_fault

    admission = Admission(1, wait_s=0.6)
    held, release = threading.Event(), threading.Event()

    def hold() -> None:
        with admission.admitted(None):
            held.set()
            release.wait(30)

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    assert held.wait(10)
    for own, waits in ((0.2, 0.2), (None, 0.6)):
        started = time.monotonic()
        with pytest.raises(NoConnectionInTime) as caught:
            with admission.admitted(own):
                pass
        took = time.monotonic() - started
        assert waits - 0.05 <= took < waits + 1.0, (own, took)
        assert unavailable_fault(caught.value)
    release.set()
    holder.join(10)
    with admission.admitted(0.2):
        pass


def test_a_setup_that_cannot_reach_the_source_sends_none_of_the_calls_statements(tmp_path):
    """A call whose setup cannot reach the source -- here a read of a file that is not there, an I/O fault as a refused
    connect is -- raises `SourceNotReached`, read as the source not answering, and its statement is never run. A setup
    failing for a reason of its own is raised as it is."""
    from mnemiq.adapters.base import NoConnectionInTime, SourceNotReached
    from mnemiq.adapters.duckdb import admitted_cursor, unavailable_fault
    from mnemiq.execute.runner import SourceUnavailableError, run

    source = _AdmittedSource()
    source.con.execute("CREATE TABLE written (x INTEGER)")
    unreachable = f"SELECT * FROM read_csv('{tmp_path / 'not-there.csv'}')"
    with pytest.raises(SourceNotReached) as caught:
        with admitted_cursor(source.con, (unreachable,), source.admission) as cursor:
            cursor.execute("INSERT INTO written VALUES (1)")
    assert isinstance(caught.value, NoConnectionInTime) and unavailable_fault(caught.value)
    assert isinstance(caught.value.__cause__, duckdb.IOException)
    assert "not-there.csv" in str(caught.value), "the source's own words, which say what was not reached, are kept"
    with pytest.raises(SourceUnavailableError):
        run(source.with_setup(unreachable), "INSERT INTO written VALUES (2)", timeout_s=5)
    assert source.con.execute("SELECT count(*) FROM written").fetchall() == [(0,)], "no statement was sent"
    with pytest.raises(duckdb.CatalogException):
        with admitted_cursor(source.con, ("USE nowhere.main",), source.admission):
            pass


def test_the_default_pg_pool_max_keeps_calls_times_one_plus_threads_within_90():
    """With no `pg_pool_max` set, a Postgres source runs the most calls at once whose calls x (1 + DuckDB's threads,
    counted up to 8) stays within 90 of PostgreSQL's default 100 connections, at most 12: 12 at 6 threads or fewer,
    11 at 7, and 10 at 8 or any number more."""
    from mnemiq.adapters.duckdb import (PG_CONNECTION_BUDGET, PG_POOL_MAX_CEILING, PG_POOL_THREADS_COUNTED,
                                        default_pg_pool_max)

    assert (PG_CONNECTION_BUDGET, PG_POOL_MAX_CEILING, PG_POOL_THREADS_COUNTED) == (90, 12, 8)
    assert [default_pg_pool_max(t) for t in (1, 4, 6, 7, 8, 16, 64, 512)] == [12, 12, 12, 11, 10, 10, 10, 10]
    for threads in range(1, 513):
        slots, counted = default_pg_pool_max(threads), min(threads, 8)
        assert 1 <= slots <= 12, (threads, slots)
        assert slots * (1 + counted) <= 90, (threads, slots)
        assert slots == 12 or (slots + 1) * (1 + counted) > 90, (threads, slots)  # the most that fit, not fewer
        assert threads < 8 or slots == 10, (threads, slots)


def test_pg_pool_max_unset_or_blank_is_the_default_and_set_is_the_deployments(monkeypatch):
    """Unset, and blank as a sourced copy of `.env.example` leaves it, the setting is None: the adapter sizes it from
    DuckDB's threads. A number is the deployment's own; fewer than one is refused."""
    import pydantic

    from mnemiq.config import Settings

    example = (Path(__file__).resolve().parents[1] / ".env.example").read_text().splitlines()
    (line,) = [ln for ln in example if ln.startswith("MNEMIQ_PG_POOL_MAX=")]
    copied = line.split("  #")[0].split("=", 1)[1]
    assert copied == ""
    monkeypatch.delenv("MNEMIQ_PG_POOL_MAX", raising=False)
    assert Settings().pg_pool_max is None
    monkeypatch.setenv("MNEMIQ_PG_POOL_MAX", copied)
    assert Settings().pg_pool_max is None
    monkeypatch.setenv("MNEMIQ_PG_POOL_MAX", "3")
    assert Settings().pg_pool_max == 3
    monkeypatch.setenv("MNEMIQ_PG_POOL_MAX", "0")
    with pytest.raises(pydantic.ValidationError):
        Settings()


def test_eight_identities_asking_at_once_are_answered_as_each_is_alone(tmp_path, monkeypatch):
    """Through `Runtime.ask`, as the server's doors call it: eight identities, each with a row filter keeping one part,
    ask at once, and each is answered with the rows it reads asking alone. The model is scripted and retrieval fixed,
    so every statement each request runs -- the catalogue reads, the proof, the run -- is the engine's own on the
    source."""
    from mnemiq.agent.modes import MODES, build_agent
    from mnemiq.agent.synthesize import FakeSynthesizer
    from mnemiq.authz.grants import GrantSet
    from mnemiq.contract import IdentityContext
    from mnemiq.enrichment.pipeline import enrich_structural
    from mnemiq.generate.generator import FakeGenerator
    from mnemiq.runtime import Runtime
    from mnemiq.semantic.retrieval import ContextPacket, RetrievedCard

    threads, rounds = PARTS, 25
    adapter = _source("duckdb", tmp_path)
    snapshot = enrich_structural(adapter, "claims", harvest_values=False)

    class _OnePart:
        def grants_for(self, identity):
            return GrantSet(frozenset({"claim"}), row_filters={"claim": f"part = '{identity.principal_id}'"})

    class _NoCache:
        def get(self, key):
            return None

        def put(self, key, value):
            pass

    def _packet(self, question, identity, authz, grants, *args, **kwargs):
        return ContextPacket(question=question, grant_fingerprint=grants.fingerprint, enrichment_version="v1",
                             cards=[RetrievedCard(object_id="claim", score=1.0,
                                                  card="TABLE claim: id INTEGER, part VARCHAR, label VARCHAR")],
                             withheld=None)

    monkeypatch.setattr(Runtime, "_retrieve", _packet)
    reply = json.dumps({"sql": "SELECT id, part, label FROM claim ORDER BY id"})
    agent = build_agent(MODES["instant"], generator=FakeGenerator([reply] * (threads * rounds * 4)),
                        synthesizer=FakeSynthesizer("answered"), adapter=adapter, cache=_NoCache(), corrector=None,
                        values=None, selector=None, verifier=None)
    runtime = Runtime(con=None, snapshot=snapshot, adapter=adapter, agent=agent, embedder=None, authz=_OnePart(),
                      settings=None)

    def ask(i: int, _k: int) -> bool:
        answer = runtime.ask("which claims are in my part?",
                             IdentityContext(tenant_id="t", principal_id=f"part{i}", roles=["reader"]))
        preview = answer.preview
        return (not answer.failed and not answer.deferred and preview is not None
                and preview.row_count == ROWS_EACH and [tuple(r) for r in preview.rows] == _rows(i)[:len(preview.rows)])

    assert ask(0, 0), "one identity asking alone reads its part's rows"
    assert hammer(threads, rounds, ask) == (0, 0, threads * rounds)


class _WritesEnabled:
    write_enabled = True
    source_id = "tally"
    control_dsn = None


def _writes_at_once(adapter, threads: int = 8, rounds: int = 25) -> tuple[int, set[str], int]:
    """`threads` threads at once each adding one to the same row through `Runtime.write`, `rounds` times: how many
    writes were applied, the refusals the rest got, and the row's value after."""
    from mnemiq.authz.grants import GrantSet
    from mnemiq.contract import IdentityContext
    from mnemiq.enrichment.pipeline import enrich_structural
    from mnemiq.runtime import Runtime

    class _Writer:
        def grants_for(self, _identity):
            return GrantSet(frozenset({"tally"}), writable=frozenset({"tally"}))

    snapshot = enrich_structural(adapter, "tally", harvest_values=False)
    runtime = Runtime(con=None, snapshot=snapshot, adapter=adapter, agent=None, embedder=None, authz=_Writer(),
                      settings=_WritesEnabled())
    who = IdentityContext(tenant_id="t", principal_id="writer", roles=["writer"])
    applied, refusals, lock = [0], set(), threading.Lock()

    def write(_i: int, _k: int) -> bool:
        result = runtime.write("UPDATE tally SET n = n + 1 WHERE id = 1", who)
        with lock:
            if result.approved:
                applied[0] += 1
            else:
                refusals.add(result.refusal)
        return True

    assert hammer(threads, rounds, write) == (0, 0, threads * rounds)
    return applied[0], refusals, adapter.execute("SELECT n FROM tally WHERE id = 1")[0][0]


def test_a_write_from_many_threads_at_once_is_applied_once_or_refused(tmp_path):
    """Writes to one row at once each either apply once or are refused as the source rejecting the write, and none is
    run again: the row ends at exactly the number applied."""
    path = tmp_path / "tally.duckdb"
    con = duckdb.connect(str(path))
    con.execute("CREATE TABLE tally (id INTEGER PRIMARY KEY, n INTEGER)")
    con.execute("INSERT INTO tally VALUES (1, 0)")
    con.close()
    applied, refusals, value = _writes_at_once(DuckDBAdapter.duckdb(str(path), read_only=False))
    assert applied >= 1 and value == applied
    assert refusals <= {"the source rejected the write"}, refusals




@pytest.mark.parametrize("set_up_before", [True, False])
def test_a_call_with_no_time_left_once_its_setup_is_done_is_answered_as_the_source_not_answering(set_up_before):
    """A run given 0.3 s whose setup outlasts its whole limit never runs its statement with no time left, to be read as a
    query too slow to finish: it is answered as the source not answering. The first call with a setup runs it twice, in a
    transaction of its own each time (`admitted_cursor`)."""
    from mnemiq.execute.runner import SourceUnavailableError, run

    setup, source = "SELECT 'set up'", _AdmittedSource()

    class Slow(list):
        def append(self, sql: str) -> None:
            super().append(sql)
            if sql == setup:
                time.sleep(0.6)

    source.with_setup(setup).con = _Statements(source.con)
    if set_up_before:
        source.execute_arrow("SELECT 1")
    source.con.sent = Slow()
    with pytest.raises(SourceUnavailableError):
        run(source, LONG, timeout_s=0.3)
    assert source.con.sent.count(setup) == (1 if set_up_before else 2) and LONG not in source.con.sent

@pytest.mark.parametrize("fault", ["no slot in time", "setup refused", "scan refused"])
def test_a_write_that_finds_no_connection_is_answered_by_whether_it_was_sent(fault):
    """The run of an approved write that finds no connection: never told the source rejected it, and run once. Before
    it was sent -- no slot in time, or its setup refused -- the caller is told it was not sent and may be sent again.
    After -- a connection its statement's scan needed, refused -- that its transaction was rolled back, so it was not
    applied, and to check before sending it again, with no promise that it may be."""
    from mnemiq.adapters.base import NoConnectionInTime, SourceNotReached, SourceStoppedAnswering
    from mnemiq.authz.grants import GrantSet
    from mnemiq.contract import Column, IdentityContext, Snapshot
    from mnemiq.runtime import WRITE_NOT_APPLIED, WRITE_NOT_SENT, Runtime

    raised, answer = {
        "no slot in time": (NoConnectionInTime("no connection to the source came free within 30s"), WRITE_NOT_SENT),
        "setup refused": (SourceNotReached("the call could not reach the source"), WRITE_NOT_SENT),
        "scan refused": (SourceStoppedAnswering("the source stopped answering"), WRITE_NOT_APPLIED),
    }[fault]
    snapshot = Snapshot(version="v1", source_id="tally", created_at="t", columns=[
        Column(id="tally.id", object_id="tally", name="id"), Column(id="tally.n", object_id="tally", name="n")])

    class _Writer:
        def grants_for(self, _identity):
            return GrantSet(frozenset({"tally"}), writable=frozenset({"tally"}))

    class _NoConnection:
        dialect = "duckdb"

        def __init__(self):
            self.runs = 0

        def execute(self, sql, timeout_s=None):
            if sql.startswith("EXPLAIN"):
                return []
            self.runs += 1
            raise raised

    adapter = _NoConnection()
    runtime = Runtime(con=None, snapshot=snapshot, adapter=adapter, agent=None, embedder=None, authz=_Writer(),
                      settings=_WritesEnabled())
    result = runtime.write("UPDATE tally SET n = n + 1 WHERE id = 1",
                           IdentityContext(tenant_id="t", principal_id="writer", roles=["writer"]))
    assert (result.approved, result.refusal, adapter.runs) == (False, answer, 1)
    assert "rejected" not in answer
    assert "was not sent" in WRITE_NOT_SENT and "may be sent again" in WRITE_NOT_SENT
    assert "rolled back" in WRITE_NOT_APPLIED and "check before sending it again" in WRITE_NOT_APPLIED
    assert "may be sent again" not in WRITE_NOT_APPLIED


def test_a_connect_refused_is_read_by_where_the_call_met_it():
    """A connect the scanner reports refused in a call's setup is `SourceNotReached`, nothing sent; in its statement,
    `SourceStoppedAnswering`, the statement sent and failed whole; both read as the source not answering. Any other
    I/O fault of the statement is raised as it is."""
    from mnemiq.adapters.base import NoConnectionInTime, SourceNotReached, SourceStoppedAnswering
    from mnemiq.adapters.duckdb import execute_rows_bounded, unavailable_fault

    refused = 'IO Error: Unable to connect to Postgres at "<connection string withheld: host=h port=5432 dbname=d>"'

    class _Refusing:
        def __init__(self, at: str, message: str = refused) -> None:
            self.at, self.message = at, message

        def cursor(self):  # each call runs on a cursor of the connection: this one stands in for both
            return self

        def close(self):
            pass

        def interrupt(self):
            pass

        def execute(self, sql, *args):
            if (self.at == "setup" and sql.startswith("USE")) or (self.at == "statement" and sql == "SELECT 1"):
                raise duckdb.IOException(self.message)
            return self

    with pytest.raises(SourceNotReached) as setup:
        execute_rows_bounded(_Refusing("setup"), "SELECT 1", timeout_s=5, setup=("USE src.public",))
    with pytest.raises(SourceStoppedAnswering) as statement:
        execute_rows_bounded(_Refusing("statement"), "SELECT 1", timeout_s=5, setup=("USE src.public",))
    assert not isinstance(statement.value, NoConnectionInTime), "a statement that was sent is not one not let in"
    assert unavailable_fault(setup.value) and unavailable_fault(statement.value)
    assert "Unable to connect to Postgres" in str(statement.value), "the source's own words are kept"
    with pytest.raises(duckdb.IOException, match="permission denied"):
        execute_rows_bounded(_Refusing("statement", "IO Error: permission denied for table t"), "SELECT 1",
                             timeout_s=5, setup=("USE src.public",))


# A PostgreSQL source attached through DuckDB, on a database made for this module on the server
# MNEMIQ_TEST_PG_KEYS_DSN names (tests/pg_server.py): skipped without one, failed where the switch says they must run.

@pytest.fixture(scope="module")
def postgres_server() -> str:
    from tests.pg_server import server_dsn

    return server_dsn()


@pytest.fixture(scope="module")
def postgres_claims(postgres_server) -> str:
    import psycopg
    from psycopg import sql as pgsql
    from psycopg.conninfo import make_conninfo

    name = f"mnemiq_cursor_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(postgres_server, autocommit=True) as admin:
        admin.execute(pgsql.SQL("CREATE DATABASE {}").format(pgsql.Identifier(name)))
    try:
        dsn = make_conninfo(postgres_server, dbname=name)
        with psycopg.connect(dsn, autocommit=True) as con:
            con.execute("CREATE TABLE claim (id INTEGER, part TEXT, label TEXT)")
            with con.cursor() as cur:
                cur.executemany("INSERT INTO claim VALUES (%s, %s, %s)",
                                [r for p in range(PARTS) for r in _rows(p)])
            con.execute("CREATE TABLE tally (id INTEGER PRIMARY KEY, n INTEGER)")
        yield dsn
    finally:
        with psycopg.connect(postgres_server, autocommit=True) as admin:
            admin.execute(pgsql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(pgsql.Identifier(name)))


class _HeldOnTheSource(Held):
    """A statement held in flight on `run` as `Held`'s is, by the source: it reads a view there, whose one row comes once
    `release` gives up a lock that the view asks for again and again, and never waits for. Entered once the source runs it."""

    def __init__(self, dsn: str, run: Callable[[str], object]) -> None:
        import psycopg

        self._source, self._key = psycopg.connect(dsn, autocommit=True), uuid.uuid4().int % 2**31
        self._source.execute("SELECT pg_advisory_lock(%s)", [self._key])
        asks, self._view = f"pg_catalog.pg_try_advisory_xact_lock_shared({self._key})", f"held_{self._key}"
        self._source.execute(
            f"CREATE VIEW public.{self._view} AS WITH RECURSIVE asked(given) AS (SELECT {asks} UNION ALL SELECT {asks} "
            "FROM asked WHERE NOT given AND pg_catalog.pg_sleep(0.01) IS NOT NULL) "
            f"SELECT {HELD_ROW} AS v FROM asked WHERE given")
        self._run, self._sql, self.call = run, f"SELECT v FROM {self._view}", None

    def __enter__(self) -> Held:
        self.call = Call(lambda: self._run(self._sql))
        _runs(self._source, self.call, self._view)
        return self

    def release(self) -> Call:
        if not self._source.closed:
            self._source.execute("SELECT pg_advisory_unlock(%s)", [self._key])
            assert self.call.join(60), "the held statement did not answer once released"
            self._source.execute(f"DROP VIEW public.{self._view}")
            self._source.close()
        return self.call


def _runs(con, call: Call, view: str) -> None:
    """Wait until the source `con` is connected to runs `call`'s read of `view`, which sleeps there."""
    deadline = time.monotonic() + 30
    while not con.execute("SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() AND state = 'active' "
                          "AND wait_event = 'PgSleep' AND query LIKE %s", [f"%{view}%"]).fetchone()[0]:
        assert time.monotonic() < deadline and not call.join(0), f"the source never ran the read: {call.raised!r}"
        time.sleep(0.005)


@contextmanager
def _let_in(adapter, claim: str = "claim") -> Iterator[None]:
    """A call on `adapter` let in, and its connection to the source in use, for as long as the block runs."""
    from mnemiq.adapters.duckdb import admitted_cursor

    with admitted_cursor(adapter._con, getattr(adapter, "_connection_state", ()), adapter._admission) as cursor:
        assert cursor.execute(f"SELECT count(*) FROM {claim}").fetchall() == [(PARTS * ROWS_EACH,)]
        yield


def _sleeper(dsn: str, seconds: float) -> str:
    """A view on the source, by name, whose one row comes after `seconds`."""
    import psycopg

    view = f"after_{round(seconds * 1000)}_ms"
    with psycopg.connect(dsn, autocommit=True) as con:
        con.execute(f"CREATE OR REPLACE VIEW public.{view} AS SELECT 1 AS n FROM pg_catalog.pg_sleep({seconds})")
    return view


BIG_ROWS = 1_000_000


@pytest.fixture(scope="module")
def postgres_big(postgres_claims) -> str:
    """The module's database with a large table as well: `big`, a million rows over about 4,400 pages -- 2,000 or more
    makes a table large -- which DuckDB scans in tasks of `pg_pages_per_task` (1,000) pages, each further task on a
    connection of the source's pool."""
    import psycopg

    with psycopg.connect(postgres_claims, autocommit=True) as con:
        con.execute(f"CREATE TABLE big AS SELECT g AS id, g % 97 AS k FROM generate_series(1, {BIG_ROWS}) g")
        con.execute("ANALYZE big")  # the page count the scanner splits its tasks by
    return postgres_claims


def _big_count(k: int) -> int:
    """How many rows of `big` have `k`."""
    return len(range(k or 97, BIG_ROWS + 1, 97))


def _named(dsn: str) -> tuple[str, str]:
    """`dsn` under an application name of its own, and that name: the server's count of one adapter's connections."""
    from psycopg.conninfo import make_conninfo

    name = f"mnemiq-test-{uuid.uuid4().hex[:10]}"
    return make_conninfo(dsn, application_name=name), name


def _connections_of(server: str, name: str) -> Callable[[], dict[str, int]]:
    """The server's connections under application name `name`, by state, asked over a connection of the test's own."""
    import psycopg

    admin = psycopg.connect(server, autocommit=True)
    return lambda: dict(admin.execute(
        "SELECT coalesce(state, 'starting'), count(*) FROM pg_stat_activity WHERE application_name = %s "
        "AND backend_type = 'client backend' GROUP BY 1", [name]).fetchall())


def _settles(connections: Callable[[], dict[str, int]], until: Callable[[dict[str, int]], bool],
             within_s: float = 10) -> dict[str, int]:
    """The connections once `until` holds of them, within `within_s`: a backend leaves the server's list a moment after
    its client closes it."""
    deadline = time.monotonic() + within_s
    seen = connections()
    while not until(seen) and time.monotonic() < deadline:
        time.sleep(0.02)
        seen = connections()
    return seen


def _in_use(seen: dict[str, int]) -> int:
    return sum(n for state, n in seen.items() if state != "idle")


def test_each_call_on_an_attached_postgres_binds_names_as_the_adapters_connection_does(postgres_claims):
    adapter = DuckDBAdapter.postgres(postgres_claims, statement_timeout_s=30)
    probe = ("SELECT current_database(), current_schema(), current_setting('search_path'), count(*), "
             "min(label) FROM claim")
    alone = adapter._con.execute(probe).fetchall()
    assert alone[0][3] == PARTS * ROWS_EACH
    assert adapter.execute(probe) == alone
    assert _arrow_rows(adapter.execute_arrow(probe, timeout_s=30)) == alone


def test_calls_from_eight_threads_at_once_on_an_attached_postgres_answer_as_each_does_alone(postgres_claims):
    adapter = DuckDBAdapter.postgres(postgres_claims, statement_timeout_s=30)
    rounds = 100
    assert hammer(PARTS, rounds, _every_path(adapter, "postgres")) == (0, 0, PARTS * rounds)


def test_a_call_on_an_attached_postgres_answers_while_another_statement_is_in_flight(postgres_claims):
    adapter = DuckDBAdapter.postgres(postgres_claims, statement_timeout_s=30)
    execute = RUNS["execute_arrow"](adapter)
    with _HeldOnTheSource(postgres_claims, execute) as held:
        other = Call(lambda: execute(_reads(5), timeout_s=30))
        answered_while_held = other.join(20)
        held.release()
        assert other.join(60)
    assert answered_while_held, "a call waited on another call's statement"
    assert other.raised is None and other.value == _rows(5)
    assert held.call.raised is None and held.call.value == [(HELD_ROW,)]


def test_every_call_on_an_attached_postgres_answers_while_the_adapters_own_connection_is_busy(postgres_claims):
    held = _HeldOnTheSource(postgres_claims, lambda sql: adapter._con.execute(sql).fetchall())
    adapter = DuckDBAdapter.postgres(postgres_claims, statement_timeout_s=30)  # its view there: in every list of tables
    _answers_while_its_connection_is_busy(adapter, "postgres", held)


def _pooled(dsn: str, pool_max: int | None, statement_timeout_s: float = 30, read_only: bool = True):
    """A PostgreSQL source on `dsn` as the serving runtime builds it, under a deployment setting `pg_pool_max`."""
    from mnemiq.adapters.resolve import adapter_for
    from mnemiq.config import Settings

    settings = Settings(llm_base_url=None, llm_api_key=None, llm_model=None, acme_data_dir=None,
                        pg_pool_max=pool_max)
    spec = SourceSpec(id="claims", kind="postgres", target=dsn, catalog="src", schema="public")
    return adapter_for(spec, settings, read_only=read_only, statement_timeout_s=statement_timeout_s)



def test_a_federated_deployment_holds_its_postgres_sources_to_the_setting(tmp_path, monkeypatch):
    """The runtime builds a federation of several sources with the deployment's `pg_pool_max`, as a single source."""
    from mnemiq.config import Settings
    from mnemiq.runtime import source_adapter

    built = []
    monkeypatch.setattr("mnemiq.adapters.federated.FederatedAdapter", lambda *a, **kw: built.append(kw))
    manifest = tmp_path / "sources.json"
    manifest.write_text(json.dumps([
        {"id": "a", "kind": "sqlite", "target": str(tmp_path / "a.db"), "catalog": "a", "schema": "main"},
        {"id": "b", "kind": "postgres", "target": "host=h dbname=d", "catalog": "b", "schema": "public"}]))
    settings = Settings(llm_base_url=None, llm_api_key=None, llm_model=None, acme_data_dir=None,
                        sources_path=str(manifest), pg_pool_max=5)
    source_adapter(settings, read_only=True)
    assert [kw["pg_pool_max"] for kw in built] == [5]

def test_more_calls_at_once_than_the_postgres_pool_holds_all_answer_within_it(postgres_server, postgres_claims):
    """Sixteen threads over a pool of two: every call answers as alone, without an error, and the server never holds
    more than two connections to the source. Each call's PostgreSQL work holds its connection a while."""
    dsn, name = _named(postgres_claims)  # another test's adapter may still hold connections to the same database
    adapter = _pooled(dsn, 2)
    connections, sleeper = _connections_of(postgres_server, name), _sleeper(postgres_claims, 0.02)
    peak, done = [0], threading.Event()

    def watch() -> None:
        while not done.is_set():
            peak[0] = max(peak[0], sum(connections().values()))
            time.sleep(0.002)

    def call(i: int, k: int) -> bool:
        part = (i + k) % PARTS
        held = f"SELECT c.id, c.part, c.label FROM claim c, {sleeper} s WHERE c.part = 'part{part}' ORDER BY c.id"
        return adapter.execute(held if k % 2 else _reads(part), timeout_s=30) == _rows(part)

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        outcome = hammer(16, 20, call)
    finally:
        done.set()
        watcher.join(10)
    assert outcome == (0, 0, 16 * 20)
    assert 1 <= peak[0] <= 2, f"the server held {peak[0]} connections to the source"


def test_a_call_let_in_while_the_pools_one_connection_is_held_outside_any_call_opens_its_own_and_answers(
        postgres_server, postgres_claims):
    """A pool of one, its connection held outside any call by a transaction left open on a cursor of the adapter's
    connection: a run given 1 s, where the statement limit is 3 s, opens a connection of its own and answers within
    its limit, and that connection is closed when the run ends, leaving the pool's one."""
    from mnemiq.execute.runner import run

    dsn, name = _named(postgres_claims)
    adapter = _pooled(dsn, 1, statement_timeout_s=3)
    connections = _connections_of(postgres_server, name)
    holder = adapter._con.cursor()
    holder.execute("BEGIN")
    assert holder.execute("SELECT count(*) FROM src.public.claim").fetchall() == [(PARTS * ROWS_EACH,)]
    try:
        assert _settles(connections, lambda seen: sum(seen.values()) == 1) == {"idle in transaction": 1}
        started = time.monotonic()
        answer = run(adapter, _reads(2), timeout_s=1.0)
        took = time.monotonic() - started
        after = _settles(connections, lambda seen: sum(seen.values()) == 1)
    finally:
        holder.execute("COMMIT")
        holder.close()
    assert _arrow_rows(answer.table) == _rows(2)
    assert took < 1.0, f"a run given 1 s answered after {took:.2f}s"
    assert after == {"idle in transaction": 1}, f"the run's own connection was left open: {after}"
    assert adapter.execute(_reads(2), timeout_s=30) == _rows(2), "the pool serves the next call"



def _pooled_one(dsn: str, statement_timeout_s: float, read_only: bool = True):
    """A PostgreSQL source on `dsn` built as the serving runtime builds it, over a pool of one."""
    from mnemiq.adapters.resolve import adapter_for
    from mnemiq.config import Settings

    settings = Settings(llm_base_url=None, llm_api_key=None, llm_model=None, acme_data_dir=None, pg_pool_max=1)
    spec = SourceSpec(id="claims", kind="postgres", target=dsn, catalog="src", schema="public")
    return adapter_for(spec, settings, read_only=read_only, statement_timeout_s=statement_timeout_s)


def _sleeping(adapter, dsn: str, seconds: float, catalog: str = "") -> Call:
    """A call holding the pool's one connection `seconds` in a statement on the server, returned once it is running
    there."""
    import psycopg

    view = _sleeper(dsn, seconds)
    call = Call(lambda: adapter.execute(f"SELECT n FROM {catalog}{view}", timeout_s=60))
    with psycopg.connect(dsn, autocommit=True) as con:
        _runs(con, call, view)
    return call



def test_each_call_on_an_attached_postgres_is_one_transaction(postgres_claims):
    """The first rolls its transaction back once it is set up, and is set up in another: DuckDB may have made the
    source's record for the setup, and the call would then see the source as it was before its check
    (`admitted_cursor`). So does mnemiq's first reading of DuckDB's catalogue, here the third call: its setup, which
    ends outside the source's schema, is another."""
    sent = _calls_on(DuckDBAdapter.postgres(postgres_claims, statement_timeout_s=30), "postgres")
    set_up = ["BEGIN", "CALL postgres_execute('src', $q$SET LOCAL lock_timeout = 0$q$)", "USE src.public"]
    assert sent[:7] == [*set_up, "ROLLBACK", *set_up], sent
    assert sent.count("USE src.public") == 5 and sent.count("RESET search_path") == 2, sent
    assert (sent.count("BEGIN"), sent.count("ROLLBACK"), sent.count("COMMIT")) == (5, 2, 3), sent


def test_a_call_spends_one_time_limit_on_its_wait_and_its_run(postgres_claims):
    """A run with a 1 s limit that waits most of it to be let in has what is left of that second to run, not a second
    more: it ends within about its limit, where the statement limit is 30 s."""
    from mnemiq.execute.runner import ExecutionError, run

    adapter = _pooled_one(postgres_claims, 30)
    holder = _sleeping(adapter, postgres_claims, 0.9)
    started = time.monotonic()
    waiting = Call(lambda: run(adapter, LONG, timeout_s=1.0))
    assert waiting.join(20)
    took = time.monotonic() - started
    assert holder.join(30) and holder.raised is None
    assert isinstance(waiting.raised, ExecutionError), waiting.raised
    assert took < 1.45, f"a run with a 1 s limit ended after {took:.2f}s"



def test_a_postgres_call_cut_off_after_waiting_most_of_its_limit_is_answered_as_the_source_not_answering(
        postgres_claims):
    from mnemiq.execute.runner import SourceUnavailableError, run

    adapter = _pooled_one(postgres_claims, 30)
    holder = _sleeping(adapter, postgres_claims, 0.8)
    waiting = Call(lambda: run(adapter, LONG, timeout_s=1.0))
    assert waiting.join(20)
    assert holder.join(30) and holder.raised is None
    assert isinstance(waiting.raised, SourceUnavailableError), waiting.raised

@pytest.mark.parametrize("read", ["view_definitions", "list_columns", "introspect", "user_functions"])
def test_a_catalogue_read_let_in_while_the_pools_one_connection_is_held_outside_any_call_answers(postgres_claims, read):
    """A pool of one, its connection held outside any call: a catalogue read let in opens a connection of its own and
    answers as it does alone, within the statement limit of 1.5 s, the view read as the others."""
    adapter = _pooled_one(postgres_claims, 1.5)
    alone = sorted(getattr(adapter, read)())
    holder = adapter._con.cursor()
    holder.execute("BEGIN")
    assert holder.execute("SELECT count(*) FROM src.public.claim").fetchall() == [(PARTS * ROWS_EACH,)]
    try:
        started = time.monotonic()
        answered = sorted(getattr(adapter, read)())
        took = time.monotonic() - started
    finally:
        holder.execute("COMMIT")
        holder.close()
    assert answered == alone
    assert took < 1.5, f"a catalogue read answered after {took:.2f}s"


def test_a_call_waits_for_a_postgres_connection_no_longer_than_its_own_time_limit(postgres_claims):
    """A pool of one, busy for seconds with another call's statement: a run with a 1 s time limit, its setup included,
    ends within about that second, read as the source not answering, where the statement limit is 30 s."""
    from mnemiq.execute.runner import SourceUnavailableError, run

    adapter = _pooled_one(postgres_claims, 30)
    holder = _sleeping(adapter, postgres_claims, 4)
    started = time.monotonic()
    waiting = Call(lambda: run(adapter, _reads(2), timeout_s=1.0))
    assert waiting.join(20)
    took = time.monotonic() - started
    assert holder.join(30) and holder.raised is None
    assert isinstance(waiting.raised, SourceUnavailableError), waiting.raised
    assert took < 2.5, f"a call with a 1 s limit waited {took:.2f}s for a connection"



def test_a_federated_call_waits_for_a_postgres_connection_no_longer_than_its_own_time_limit(
        tmp_path, postgres_claims):
    """A federation holding a PostgreSQL source over a pool of one, busy with another call: a run with a 1 s limit
    ends within about that second, read as the source not answering."""
    from mnemiq.execute.runner import SourceUnavailableError, run

    specs = [SourceSpec(id="pg", kind="postgres", target=postgres_claims, catalog="pg", schema="public"),
             SourceSpec(id="lite", kind="sqlite", target=_sqlite_file(tmp_path / "lite.sqlite"), catalog="lite",
                        schema="main")]
    adapter = FederatedAdapter(specs, statement_timeout_s=30, pg_pool_max=1)
    holder = _sleeping(adapter, postgres_claims, 4, "pg.public.")
    started = time.monotonic()
    waiting = Call(lambda: run(adapter, "SELECT count(*) FROM pg.public.claim", timeout_s=1.0))
    assert waiting.join(20)
    took = time.monotonic() - started
    assert holder.join(30) and holder.raised is None
    assert isinstance(waiting.raised, SourceUnavailableError), waiting.raised
    assert took < 2.5, took


def test_every_call_on_a_federation_with_a_postgres_source_waits_its_turn(tmp_path, postgres_claims):
    """A federation holding a PostgreSQL source over a pool of one, its one turn taken by another call: a
    catalogue read waits its turn too, up to the statement limit, and is answered as the source not answering."""
    from mnemiq.adapters.base import NoConnectionInTime

    specs = [SourceSpec(id="pg", kind="postgres", target=postgres_claims, catalog="pg", schema="public"),
             SourceSpec(id="lite", kind="sqlite", target=_sqlite_file(tmp_path / "lite.sqlite"), catalog="lite",
                        schema="main")]
    adapter = FederatedAdapter(specs, statement_timeout_s=1.5, pg_pool_max=1)
    assert adapter.list_columns(), "alone, the read answers"
    with _let_in(adapter, "pg.public.claim"):
        started = time.monotonic()
        with pytest.raises(NoConnectionInTime):
            adapter.list_columns()
        took = time.monotonic() - started
    assert 1.4 <= took < 5.0, took


def test_a_value_probe_with_the_pool_busy_answers_within_its_own_budget(postgres_claims):
    """A value probe given 1.5 s while another call holds the pool's one connection: it answers that it could not
    tell, within about its budget, where the statement limit is 30 s."""
    from mnemiq.sql.values_check import source_holds

    adapter = _pooled_one(postgres_claims, 30)
    holds = source_holds(adapter, "postgres", {}, timeout_s=1.5)
    with _let_in(adapter):
        started = time.monotonic()
        probe = Call(lambda: holds("claim", "part", "part3"))
        assert probe.join(20)
        took = time.monotonic() - started
    assert probe.raised is None and probe.value is None, (probe.raised, probe.value)
    assert took < 3.0, f"a probe given 1.5 s waited {took:.2f}s"
    assert holds("claim", "part", "part3") is True, "once the connection is free the probe answers"


@pytest.mark.parametrize("read", ["list_columns", "user_functions", "foreign_keys"])
def test_a_catalogue_read_with_the_pool_busy_waits_its_turn_as_every_call_does(postgres_claims, read):
    """A catalogue read while another call holds the pool's one connection waits to be let in, as every call does, no
    longer than the statement limit, and is answered as the source not answering."""
    from mnemiq.adapters.base import NoConnectionInTime

    adapter = _pooled_one(postgres_claims, 1.5)
    with _let_in(adapter):
        started = time.monotonic()
        if read == "foreign_keys":  # a read that fails answers no keys, and says why in the log
            assert adapter.foreign_keys() == []
        else:
            with pytest.raises(NoConnectionInTime):
                getattr(adapter, read)()
        took = time.monotonic() - started
    assert 1.4 <= took < 5.0, took


def test_a_write_with_the_pool_busy_is_not_sent_and_says_the_source_did_not_answer(postgres_claims):
    """A write while another call holds the pool's one connection waits the statement limit and is not sent: the
    caller is told the source did not answer -- here when the write's check first asks the source -- never that it
    rejected the write, and the row is as it was."""
    import psycopg

    from mnemiq.authz.grants import GrantSet
    from mnemiq.contract import IdentityContext
    from mnemiq.enrichment.pipeline import enrich_structural
    from mnemiq.runtime import Runtime

    with psycopg.connect(postgres_claims, autocommit=True) as con:
        con.execute("DELETE FROM tally")
        con.execute("INSERT INTO tally VALUES (1, 0)")
    adapter = _pooled_one(postgres_claims, 1.5, read_only=False)

    class _Writer:
        def grants_for(self, _identity):
            return GrantSet(frozenset({"tally"}), writable=frozenset({"tally"}))

    runtime = Runtime(con=None, snapshot=enrich_structural(adapter, "tally", harvest_values=False), adapter=adapter,
                      agent=None, embedder=None, authz=_Writer(), settings=_WritesEnabled())
    who = IdentityContext(tenant_id="t", principal_id="writer", roles=["writer"])
    with _let_in(adapter):
        started = time.monotonic()
        result = runtime.write("UPDATE tally SET n = n + 1 WHERE id = 1", who)
        took = time.monotonic() - started
    assert not result.approved and "did not answer" in result.refusal, result.refusal
    assert took < 5.0, took
    assert adapter.execute("SELECT n FROM tally WHERE id = 1") == [(0,)], "the write was not sent"
    assert runtime.write("UPDATE tally SET n = n + 1 WHERE id = 1", who).approved, "sent once the pool is free"


@pytest.mark.parametrize("policy", [False, True], ids=["no policy", "a policy on a table it reads"])
def test_a_write_mnemiq_refuses_is_answered_as_refused_before_it_was_sent_and_not_by_the_source(postgres_claims, caplog, policy):
    """The write reads a name DuckDB alone has a view of. Its caller is told who refused it and that nothing was written,
    and the log why."""
    import psycopg

    from mnemiq.authz.grants import GrantSet
    from mnemiq.contract import Column, IdentityContext, Snapshot
    from mnemiq.runtime import WRITE_REFUSED_UNSENT, Runtime

    with psycopg.connect(postgres_claims, autocommit=True) as con:
        con.execute("DELETE FROM tally")
        con.execute("INSERT INTO tally VALUES (1, 0)")
    columns = {"tally": ("id", "n"), "claim": ("id", "part", "label"), "pg_views": ("viewname",)}

    class _Writer:
        def grants_for(self, _identity):
            return GrantSet(frozenset(columns), writable=frozenset({"tally"}), row_filters={"claim": "id = 3"} if policy else {})

    snapshot = Snapshot(version="v1", source_id="tally", created_at="t", columns=[
        Column(id=f"{table}.{column}", object_id=table, name=column) for table, names in columns.items() for column in names])
    adapter = DuckDBAdapter.postgres(postgres_claims, read_only=False, statement_timeout_s=30)
    runtime = Runtime(con=None, snapshot=snapshot, adapter=adapter, agent=None, embedder=None, authz=_Writer(),
                      settings=_WritesEnabled())
    caplog.set_level("WARNING", logger="mnemiq.runtime")
    result = runtime.write("INSERT INTO tally (id) SELECT c.id FROM claim AS c CROSS JOIN pg_views AS v",
                           IdentityContext(tenant_id="t", principal_id="writer", roles=["writer"]))
    assert (result.approved, result.refusal) == (False, WRITE_REFUSED_UNSENT)
    assert "before it was sent" in result.refusal and "no such table" not in result.refusal
    assert "the source has no such table as it names" in caplog.text and "the source refused" not in caplog.text
    assert adapter.execute("SELECT id, n FROM tally") == [(1, 0)]


def test_a_write_on_an_attached_postgres_from_many_threads_at_once_is_applied_once_or_refused(postgres_claims):
    import psycopg

    with psycopg.connect(postgres_claims, autocommit=True) as con:
        con.execute("DELETE FROM tally")
        con.execute("INSERT INTO tally VALUES (1, 0)")
    adapter = DuckDBAdapter.postgres(postgres_claims, read_only=False, statement_timeout_s=30)
    applied, refusals, value = _writes_at_once(adapter)
    assert applied >= 1 and value == applied
    assert refusals <= {"the source rejected the write"}, refusals


def _pool_of(adapter, catalog: str) -> tuple[str, int]:
    """How the scanner's pool of attached catalog `catalog` acquires a connection, and its size."""
    cursor = adapter._con.cursor()
    try:
        return cursor.execute("SELECT acquire_mode, max_connections FROM "
                              f"postgres_configure_pool(catalog_name = '{catalog}')").fetchone()
    finally:
        cursor.close()


def _federation(tmp_path: Path, dsn: str, **kwargs) -> FederatedAdapter:
    specs = [SourceSpec(id="pg", kind="postgres", target=dsn, catalog="pg", schema="public"),
             SourceSpec(id="lite", kind="sqlite", target=_sqlite_file(tmp_path / f"lite-{uuid.uuid4().hex[:6]}.sqlite"),
                        catalog="lite", schema="main")]
    return FederatedAdapter(specs, statement_timeout_s=30, **kwargs)


def test_every_attached_postgres_catalog_opens_a_connection_rather_than_wait_for_one(tmp_path, postgres_claims):
    """Each Postgres catalog an adapter attaches, alone or in a federation, takes a connection from a pool the size of
    the calls let in at once, or opens one: no call waits in the scanner's pool, so its wait can time out none."""
    for adapter, catalog in ((_pooled(postgres_claims, 3), "src"), (_federation(tmp_path, postgres_claims,
                                                                                pg_pool_max=3), "pg")):
        assert _pool_of(adapter, catalog) == ("force", 3)
        assert adapter._admission.slots == 3


@pytest.mark.parametrize(("threads", "slots"), [(4, 12), (8, 10), (16, 10), (64, 10)])
def test_a_deployment_setting_no_pg_pool_max_gets_one_sized_by_duckdbs_threads(monkeypatch, tmp_path, postgres_claims,
                                                                               threads, slots):
    """Built as the serving runtime builds it with no `pg_pool_max`, a Postgres source, alone or in a federation, lets
    in 90 // (1 + DuckDB's threads counted up to 8) calls at once, at most 12, its pool that size: by the threads its
    DuckDB runs."""
    import mnemiq.adapters.duckdb as duckdb_adapter
    import mnemiq.adapters.federated as federated_adapter

    connect = duckdb_adapter.connect_duckdb

    def connect_with_threads(*args, **kwargs):
        con = connect(*args, **kwargs)
        con.execute(f"SET threads = {threads}")
        return con

    monkeypatch.setattr(duckdb_adapter, "connect_duckdb", connect_with_threads)
    monkeypatch.setattr(federated_adapter, "connect_duckdb", connect_with_threads)
    for adapter, catalog in ((_pooled(postgres_claims, None), "src"), (_federation(tmp_path, postgres_claims), "pg")):
        assert _pool_of(adapter, catalog) == ("force", slots)
        assert adapter._admission.slots == slots


def test_a_call_let_in_while_a_large_scan_holds_every_pooled_connection_answers_within_its_own_limit(
        postgres_server, postgres_big):
    """A statement scanning a large table, let in and left streaming, holds both connections of a pool of two. A run
    given 1 s, a value probe given 1.5 s and a catalogue read, each let in meanwhile, open a connection of their own
    and answer as alone within their own limits, where the statement limit is 3 s; each connection they opened is
    closed when they end, and the scan's are the pool's once it ends."""
    from mnemiq.adapters.duckdb import admitted_cursor
    from mnemiq.execute.runner import run
    from mnemiq.sql.values_check import source_holds

    dsn, name = _named(postgres_big)
    adapter = _pooled(dsn, 2, statement_timeout_s=3)
    if int(adapter._con.execute("SELECT current_setting('threads')").fetchone()[0]) < 2:
        adapter._con.execute("SET threads = 2")  # one thread runs every task of a scan on the call's own connection
    connections = _connections_of(postgres_server, name)
    columns = adapter.list_columns()
    holds = source_holds(adapter, "postgres", {}, timeout_s=1.5)
    took = {}
    with admitted_cursor(adapter._con, adapter._connection_state, adapter._admission) as scan:
        scan.execute("SELECT id FROM big")
        assert scan.fetchone() is not None
        held = _settles(connections, lambda seen: _in_use(seen) == 2)
        assert _in_use(held) == 2, f"the scan holds both pooled connections: {held}"
        for call, answers in (("run", lambda: _arrow_rows(run(adapter, _reads(3), timeout_s=1.0).table) == _rows(3)),
                              ("probe", lambda: holds("claim", "part", "part3") is True),
                              ("list_columns", lambda: adapter.list_columns() == columns)):
            started = time.monotonic()
            assert answers(), call
            took[call] = time.monotonic() - started
            after = _settles(connections, lambda seen: sum(seen.values()) == 2)
            assert sum(after.values()) == 2, f"the {call}'s own connection was left open: {after}"
    assert took["run"] < 1.0 and took["probe"] < 1.5 and took["list_columns"] < 3.0, took
    after = _settles(connections, lambda seen: _in_use(seen) == 0)
    assert after == {"idle": 2}, f"the pool keeps its two once the scan ends: {after}"


def test_large_scans_at_once_keep_the_server_within_the_bound_and_leave_no_connection_behind(postgres_server,
                                                                                             postgres_big):
    """Eight threads at once over a pool of two, each in turn running a statement scanning the large table, one scanning
    it twice and a short read: each answers as alone, and the server is never seen holding more than pg_pool_max x
    (2 + k) - 1 = 7 connections to the source, k = 2 being the most scans of a large table in one statement. Seen: the
    server's own count, sampled every 2 ms, so the peak asserted is a lower bound of the true one. Then statements cut
    off by their own limit mid-scan: afterwards the server holds only idle connections, no more than the pool's two,
    the next call answers, and once the adapter is closed none is left."""
    from mnemiq.adapters.base import NoConnectionInTime, QueryTimedOut

    dsn, name = _named(postgres_big)
    pool = 2
    adapter = _pooled(dsn, pool)
    connections = _connections_of(postgres_server, name)
    statements = [(f"SELECT count(*) FROM big WHERE k = {k}", [(_big_count(k),)]) for k in range(4)]
    statements += [(f"SELECT (SELECT count(*) FROM big WHERE k = {k}), (SELECT count(*) FROM big WHERE k = {k + 1})",
                    [(_big_count(k), _big_count(k + 1))]) for k in range(4)]
    statements += [(_reads(part), _rows(part)) for part in range(4)]
    peak, done = [0], threading.Event()

    def watch() -> None:
        while not done.is_set():
            peak[0] = max(peak[0], sum(connections().values()))
            time.sleep(0.002)

    def call(i: int, k: int) -> bool:
        sql, expected = statements[(i + 3 * k) % len(statements)]
        return adapter.execute(sql, timeout_s=60) == expected

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        outcome = hammer(PARTS, 6, call)
    finally:
        done.set()
        watcher.join(10)
    assert outcome == (0, 0, PARTS * 6)
    assert pool <= peak[0] <= pool * (2 + 2) - 1, f"the server held {peak[0]} connections to the source"
    after_load = _settles(connections, lambda seen: _in_use(seen) == 0)
    assert _in_use(after_load) == 0 and sum(after_load.values()) <= pool, after_load

    slow = "SELECT count(*) FROM big x, range(1000) t WHERE (x.k * t.range + x.id) % 1000003 = 7"
    cut = [Call(lambda: adapter.execute(slow, timeout_s=0.5)) for _ in range(4)]
    assert all(c.join(60) for c in cut)
    assert all(isinstance(c.raised, (QueryTimedOut, NoConnectionInTime)) for c in cut), [c.raised for c in cut]
    assert any(isinstance(c.raised, QueryTimedOut) for c in cut), "a scan was cut off by its own limit"
    after_cuts = _settles(connections, lambda seen: _in_use(seen) == 0)
    assert _in_use(after_cuts) == 0 and sum(after_cuts.values()) <= pool, after_cuts
    assert adapter.execute(_reads(5), timeout_s=30) == _rows(5), "the next call answers"
    adapter._con.close()
    assert _settles(connections, lambda seen: not seen) == {}, "every connection closes with the adapter"


def test_each_call_keeps_one_server_connection_and_transaction_while_others_open_their_own(postgres_server,
                                                                                           postgres_big):
    """A pool of two, both its connections held outside any call, and calls through the adapter's own door from eight
    threads at once, each opening a connection of its own: each reads its server connection and transaction start,
    scans the large table and reads them again, and both are the same at the end of the call as at its start."""
    from mnemiq.adapters.duckdb import admitted_cursor

    adapter = _pooled(postgres_big, 2, statement_timeout_s=5)
    holders = [adapter._con.cursor() for _ in range(2)]
    for holder in holders:
        holder.execute("BEGIN")
        assert holder.execute("SELECT count(*) FROM src.public.claim").fetchall() == [(PARTS * ROWS_EACH,)]
    whose = "SELECT * FROM postgres_query('src', 'SELECT pg_backend_pid() AS pid, now() AS started')"
    backends, lock = set(), threading.Lock()

    def call(i: int, k: int) -> bool:
        with admitted_cursor(adapter._con, adapter._connection_state, adapter._admission) as cursor:
            before = cursor.execute(whose).fetchall()
            scanned = cursor.execute(f"SELECT count(*) FROM big WHERE k = {i}").fetchall()
            after = cursor.execute(whose).fetchall()
        with lock:
            backends.add(before[0][0])
        return before == after and scanned == [(_big_count(i),)]

    try:
        outcome = hammer(PARTS, 4, call)
    finally:
        for holder in holders:
            holder.execute("COMMIT")
            holder.close()
    assert outcome == (0, 0, PARTS * 4)
    assert len(backends) > 2, f"the calls ran on {len(backends)} connections, never one of their own"


@contextmanager
def _limited_role(server: str, database: str, grants: str) -> Iterator[tuple[str, str]]:
    """A role the server lets hold two connections, granted `grants` on the module's database `database`: its DSN
    there, under an application name of its own, and that name. Its password is made here and never shown."""
    import secrets

    import psycopg
    from psycopg import sql as pgsql
    from psycopg.conninfo import make_conninfo

    role, password = f"mnemiq_limited_{uuid.uuid4().hex[:8]}", secrets.token_hex(16)
    with psycopg.connect(server, autocommit=True) as admin:
        admin.execute(pgsql.SQL("CREATE ROLE {} LOGIN PASSWORD {} CONNECTION LIMIT 2").format(
            pgsql.Identifier(role), pgsql.Literal(password)))
    try:
        with psycopg.connect(database, autocommit=True) as owner:
            owner.execute(pgsql.SQL(grants).format(pgsql.Identifier(role)))
        yield _named(make_conninfo(database, user=role, password=password))
    finally:
        with psycopg.connect(database, autocommit=True) as owner:
            owner.execute(pgsql.SQL("DROP OWNED BY {}").format(pgsql.Identifier(role)))
        with psycopg.connect(server, autocommit=True) as admin:
            admin.execute(pgsql.SQL("DROP ROLE IF EXISTS {}").format(pgsql.Identifier(role)))


def _password_of(dsn: str) -> str:
    from psycopg.conninfo import conninfo_to_dict

    return conninfo_to_dict(dsn)["password"]


def test_a_call_the_server_has_no_connection_left_for_is_answered_as_the_source_not_answering(postgres_server,
                                                                                              postgres_big):
    """A role the server lets hold two connections, over a pool of two: one held by a call let in, one by another
    client. A run let in then opens a connection of its own, which the server refuses: it is answered at once as the
    source not answering, carrying no connection string. With only the other client's connection held, a statement
    scanning the large table takes the pool's free one and asks for one more for its next task, which the server
    refuses too, and it is answered the same way. Once the server has room, the pool serves the next call."""
    import psycopg

    from mnemiq.adapters.duckdb import admitted_cursor
    from mnemiq.execute.runner import SourceUnavailableError, run

    with _limited_role(postgres_server, postgres_big, "GRANT SELECT ON claim, big TO {}") as (dsn, name):
        password = _password_of(dsn)
        adapter = _pooled(dsn, 2)
        connections = _connections_of(postgres_server, name)
        assert sum(_settles(connections, lambda seen: sum(seen.values()) == 1).values()) == 1
        with admitted_cursor(adapter._con, adapter._connection_state, adapter._admission) as holding:
            assert holding.execute("SELECT count(*) FROM claim").fetchall() == [(PARTS * ROWS_EACH,)]
            with psycopg.connect(dsn, autocommit=True):
                started = time.monotonic()
                with pytest.raises(SourceUnavailableError) as refused:
                    run(adapter, _reads(2), timeout_s=10)
                took = time.monotonic() - started
        assert took < 5, took
        chain, exc = [], refused.value
        while exc is not None:
            chain.append(exc)
            exc = exc.__cause__ or exc.__context__
        assert not [e for e in chain if password in str(e) or password in repr(e)], "a connection string got out"
        assert _settles(connections, lambda seen: seen == {"idle": 1}) == {"idle": 1}

        threads = int(adapter._con.execute("SELECT current_setting('threads')").fetchone()[0])
        with psycopg.connect(dsn, autocommit=True):
            try:
                scanned, detail = run(adapter, "SELECT count(*) FROM big", timeout_s=30), ""
            except SourceUnavailableError as refused_scan:
                scanned, detail = None, refused_scan.source_detail
        if threads >= 2:
            assert scanned is None, "a scan given no connection for its next task answered"
            # A read: the operator's account says the statement did not complete, nothing of a write.
            assert "did not complete" in detail and "applied" not in detail, detail
        else:  # one thread runs every task on the call's own connection, and asks for none more
            assert _arrow_rows(scanned.table) == [(BIG_ROWS,)]
        assert _arrow_rows(run(adapter, _reads(2), timeout_s=10).table) == _rows(2), "the pool serves the next call"
        adapter._con.close()
        _settles(connections, lambda seen: not seen)


def test_a_write_the_server_has_no_connection_left_for_is_not_sent_and_says_so(postgres_server, postgres_big, caplog):
    """A write whose check passes while the server has room, and which then runs once the role's two connections are
    held, one by a call let in and one by another: the connection it opens is refused before the write is sent, so
    the caller is told the source did not answer and the write was not sent, never that the source rejected it, and
    nothing logged carries the connection string. The row is as it was, and the write is sent once there is room."""
    import logging

    import psycopg

    from mnemiq.adapters.duckdb import admitted_cursor
    from mnemiq.authz.grants import GrantSet
    from mnemiq.contract import IdentityContext
    from mnemiq.enrichment.pipeline import enrich_structural
    from mnemiq.runtime import WRITE_NOT_SENT, Runtime

    with psycopg.connect(postgres_big, autocommit=True) as con:
        con.execute("DELETE FROM tally")
        con.execute("INSERT INTO tally VALUES (1, 0)")
    caplog.set_level(logging.DEBUG)
    with _limited_role(postgres_server, postgres_big, "GRANT SELECT, UPDATE ON tally, claim TO {}") as (dsn, name):
        writer = _pooled(dsn, 2, read_only=False)

        class _FullWhenTheWriteRuns:
            """The adapter, the write itself run while the role's two connections are held."""

            dialect, registry = writer.dialect, getattr(writer, "registry", None)

            def __getattr__(self, attribute):
                return getattr(writer, attribute)

            def execute(self, sql, timeout_s=None):
                if not sql.lstrip().upper().startswith("UPDATE"):
                    return writer.execute(sql, timeout_s)
                with admitted_cursor(writer._con, writer._connection_state, writer._admission) as holding:
                    holding.execute("SELECT count(*) FROM claim").fetchall()
                    with psycopg.connect(dsn, autocommit=True):
                        return writer.execute(sql, timeout_s)

        class _Writer:
            def grants_for(self, _identity):
                return GrantSet(frozenset({"tally"}), writable=frozenset({"tally"}))

        snapshot = enrich_structural(writer, "tally", harvest_values=False)
        who = IdentityContext(tenant_id="t", principal_id="writer", roles=["writer"])
        full = Runtime(con=None, snapshot=snapshot, adapter=_FullWhenTheWriteRuns(), agent=None, embedder=None,
                       authz=_Writer(), settings=_WritesEnabled())
        result = full.write("UPDATE tally SET n = n + 1 WHERE id = 1", who)
        assert (result.approved, result.refusal) == (False, WRITE_NOT_SENT), result.refusal
        assert "could be opened" in result.refusal and "was not sent" in result.refusal
        assert writer.execute("SELECT n FROM tally WHERE id = 1") == [(0,)], "the write was not sent"
        assert not [r for r in caplog.records if _password_of(dsn) in r.getMessage()], "a connection string got out"
        room = Runtime(con=None, snapshot=snapshot, adapter=writer, agent=None, embedder=None, authz=_Writer(),
                       settings=_WritesEnabled())
        assert room.write("UPDATE tally SET n = n + 1 WHERE id = 1", who).approved, "sent once there is room"
        assert writer.execute("SELECT n FROM tally WHERE id = 1") == [(1,)]
        writer._con.close()


def test_a_federated_write_the_server_has_no_connection_left_for_is_not_sent_and_says_so(tmp_path, postgres_server,
                                                                                         postgres_big):
    """A federation of the PostgreSQL source, as a role the server lets hold two connections, and a SQLite file. A
    write whose check passes while the server has room, and which then runs once the role's two connections are held,
    one by a call let in and one by another client: its setup takes the source's connection before the write is sent,
    the server refuses it, and the caller is told the source did not answer and the write was not sent, never that
    the source rejected it. So is a write into the SQLite file that reads the PostgreSQL source only through a row
    filter on the table it reads. A read at the limit is answered as the source not answering; with room, each write
    is sent once."""
    import psycopg

    from mnemiq.adapters.duckdb import admitted_cursor
    from mnemiq.authz.grants import GrantSet
    from mnemiq.contract import Column, IdentityContext, Snapshot
    from mnemiq.execute.runner import SourceUnavailableError, run
    from mnemiq.runtime import WRITE_NOT_SENT, Runtime

    with psycopg.connect(postgres_big, autocommit=True) as con:
        con.execute("DELETE FROM tally")
        con.execute("INSERT INTO tally VALUES (1, 0)")
    with _limited_role(postgres_server, postgres_big, "GRANT SELECT, UPDATE ON tally, claim TO {}") as (dsn, name):
        lite = _sqlite_file(tmp_path / "lite.sqlite")
        with sqlite3.connect(lite) as con:
            con.execute("CREATE TABLE note (id INTEGER, label TEXT)")
        specs = [SourceSpec(id="pg", kind="postgres", target=dsn, catalog="pg", schema="public"),
                 SourceSpec(id="lite", kind="sqlite", target=lite, catalog="lite", schema="main")]
        federation = FederatedAdapter(specs, read_only=False, statement_timeout_s=30, pg_pool_max=2)

        def at_the_limit(action):
            with admitted_cursor(federation._con, (), federation._admission) as holding:
                holding.execute("SELECT count(*) FROM pg.public.claim").fetchall()
                with psycopg.connect(dsn, autocommit=True):
                    return action()

        class _FullWhenTheWriteRuns:
            """The federation, the write itself run while the role's two connections are held."""

            dialect, registry, catalogs = federation.dialect, federation.registry, federation.catalogs

            def __getattr__(self, attribute):
                return getattr(federation, attribute)

            def execute(self, sql, timeout_s=None):
                if sql.lstrip().upper().startswith("EXPLAIN"):
                    return federation.execute(sql, timeout_s)
                return at_the_limit(lambda: federation.execute(sql, timeout_s))

            def execute_write(self, sql, tables, timeout_s=None):
                return at_the_limit(lambda: federation.execute_write(sql, tables, timeout_s))

        class _Writer:
            def grants_for(self, _identity):
                return GrantSet(frozenset({"pg.tally"}), writable=frozenset({"pg.tally"}))

        class _FilteredReader:
            """Writes notes from claims it may read only where the PostgreSQL source's claims say so."""

            def grants_for(self, _identity):
                return GrantSet(frozenset({"lite.claim", "lite.note"}), writable=frozenset({"lite.note"}),
                                row_filters={"lite.claim": "id IN (SELECT c.id FROM pg.claim c WHERE c.part = 'part1')"})

        columns = {"pg.tally": ("id", "n"), "pg.claim": ("id", "part", "label"), "lite.claim": ("id", "part", "label"),
                   "lite.note": ("id", "label")}
        snapshot = Snapshot(version="v1", source_id="federated", created_at="t", columns=[
            Column(id=f"{table}.{column}", object_id=table, name=column) for table, names in columns.items()
            for column in names])
        who = IdentityContext(tenant_id="t", principal_id="writer", roles=["writer"])
        full = Runtime(con=None, snapshot=snapshot, adapter=_FullWhenTheWriteRuns(), agent=None, embedder=None,
                       authz=_Writer(), settings=_WritesEnabled())
        result = full.write("UPDATE pg.tally SET n = n + 1 WHERE id = 1", who)
        assert (result.approved, result.refusal) == (False, WRITE_NOT_SENT), result.refusal
        assert federation.execute("SELECT n FROM pg.public.tally WHERE id = 1") == [(0,)], "the write was not sent"
        notes = "INSERT INTO lite.note SELECT id, label FROM lite.claim"
        filtered = Runtime(con=None, snapshot=snapshot, adapter=_FullWhenTheWriteRuns(), agent=None, embedder=None,
                           authz=_FilteredReader(), settings=_WritesEnabled()).write(notes, who)
        assert (filtered.approved, filtered.refusal) == (False, WRITE_NOT_SENT), filtered.refusal
        assert "was not sent" in filtered.refusal
        assert federation.execute("SELECT count(*) FROM lite.main.note") == [(0,)], "the write was not sent"
        with pytest.raises(SourceUnavailableError):
            at_the_limit(lambda: run(federation, "SELECT count(*) FROM pg.public.claim", timeout_s=10))
        room = Runtime(con=None, snapshot=snapshot, adapter=federation, agent=None, embedder=None, authz=_Writer(),
                       settings=_WritesEnabled())
        assert room.write("UPDATE pg.tally SET n = n + 1 WHERE id = 1", who).approved, "sent once there is room"
        assert federation.execute("SELECT n FROM pg.public.tally WHERE id = 1") == [(1,)], "and sent once"
        assert Runtime(con=None, snapshot=snapshot, adapter=federation, agent=None, embedder=None,
                       authz=_FilteredReader(), settings=_WritesEnabled()).write(notes, who).approved
        added = federation.execute("SELECT id, label FROM lite.main.note ORDER BY id")
        assert added == [(row[0], row[2]) for row in _rows(1)], "sent once, through the filter read on PostgreSQL"
        federation._con.close()


def test_a_federated_write_whose_scan_is_refused_a_connection_is_not_applied_and_says_so(tmp_path, postgres_server,
                                                                                         postgres_big):
    """A federation of the PostgreSQL source, as a role the server lets hold two connections, and a SQLite file. A write
    summing the large table into the SQLite file, while another client holds the role's second connection: its setup
    takes the pool's one, and its statement's scan asks for one more for a further task, which the server refuses. The
    statement fails whole and its transaction is rolled back, so the caller is told the source stopped answering while
    the write ran and it was not applied -- to check before sending it again, since it had been sent -- never that the
    source rejected it, and no row is in the file. With room, it is applied once."""
    import psycopg

    from mnemiq.authz.grants import GrantSet
    from mnemiq.contract import Column, IdentityContext, Snapshot
    from mnemiq.runtime import WRITE_NOT_APPLIED, Runtime

    lite = _sqlite_file(tmp_path / "lite.sqlite")
    with sqlite3.connect(lite) as con:
        con.execute("CREATE TABLE agg (k INTEGER, n INTEGER)")
    with _limited_role(postgres_server, postgres_big, "GRANT SELECT ON big TO {}") as (dsn, name):
        specs = [SourceSpec(id="pg", kind="postgres", target=dsn, catalog="pg", schema="public"),
                 SourceSpec(id="lite", kind="sqlite", target=lite, catalog="lite", schema="main")]
        federation = FederatedAdapter(specs, read_only=False, statement_timeout_s=30, pg_pool_max=2)
        if int(federation._con.execute("SELECT current_setting('threads')").fetchone()[0]) < 2:
            federation._con.execute("SET threads = 2")  # one thread runs every task of a scan on the call's connection
        connections = _connections_of(postgres_server, name)
        assert sum(_settles(connections, lambda seen: sum(seen.values()) == 1).values()) == 1

        class _Summing:
            def grants_for(self, _identity):
                return GrantSet(frozenset({"pg.big", "lite.agg"}), writable=frozenset({"lite.agg"}))

        snapshot = Snapshot(version="v1", source_id="federated", created_at="t", columns=[
            Column(id=f"{table}.{column}", object_id=table, name=column)
            for table, columns in {"pg.big": ("id", "k"), "lite.agg": ("k", "n")}.items() for column in columns])
        runtime = Runtime(con=None, snapshot=snapshot, adapter=federation, agent=None, embedder=None,
                          authz=_Summing(), settings=_WritesEnabled())
        who = IdentityContext(tenant_id="t", principal_id="writer", roles=["writer"])
        summing = "INSERT INTO lite.agg SELECT k, count(*) FROM pg.big GROUP BY k"
        with psycopg.connect(dsn, autocommit=True):
            result = runtime.write(summing, who)
        assert (result.approved, result.refusal) == (False, WRITE_NOT_APPLIED), result.refusal
        assert "check before sending it again" in result.refusal and "may be sent again" not in result.refusal
        assert federation.execute("SELECT count(*) FROM lite.main.agg") == [(0,)], "the write was not applied"
        assert runtime.write(summing, who).approved, "applied once there is room"
        assert federation.execute("SELECT count(*), sum(n) FROM lite.main.agg") == [(97, BIG_ROWS)]
        federation._con.close()


# A process of its own: what is tested is whether it lives. It reads what to do from its input, so no connection string
# stands among a process's arguments, and says how many connections it had the source end, so a test that ended none
# does not pass.
_CALL_WHOSE_CONNECTION_ENDS = """
import json, sys, threading, time
import duckdb, psycopg
from mnemiq.adapters.base import SourceNotReached
from mnemiq.adapters.duckdb import admitted_cursor
from mnemiq.adapters.federated import FederatedAdapter
from mnemiq.adapters.resolve import adapter_for
from mnemiq.config import Settings, SourceSpec

told = json.load(sys.stdin)
specs = [SourceSpec(id=c, kind="postgres", target=told["dsn"], catalog=c, schema="public") for c in ("src", "other")]
if told["federated"]:
    adapter = FederatedAdapter(specs, read_only=told["read_only"])
else:
    settings = Settings(llm_base_url=None, llm_api_key=None, llm_model=None, acme_data_dir=None)
    adapter = adapter_for(specs[0], settings, read_only=told["read_only"], statement_timeout_s=30)
FROM = "src.public.claim s, other.public.claim o WHERE s.id = o.id" if told["federated"] else "src.public.claim s"
READ = f"SELECT count(s.label) FROM {FROM}"
rows = adapter.execute(READ)
ended = []

def end(running=None):
    mine = "SELECT pid FROM pg_stat_activity WHERE application_name = %s"
    with psycopg.connect(told["server"], autocommit=True) as admin:
        while running and not admin.execute(mine + " AND state = 'active' AND wait_event = 'PgSleep' AND query LIKE %s",
                                            [told["name"], "%" + running + "%"]).fetchall():
            time.sleep(0.02)
        # Each by its pid, since a WHERE that ended them could end others first, and waited for until it is gone.
        for (pid,) in admin.execute(mine, [told["name"]]).fetchall():
            ended.extend([pid] if admin.execute("SELECT pg_terminate_backend(%s, 10000)", [pid]).fetchone()[0] else [])

class AsItIsChecked:
    def peek(self):
        if not ended:
            end()
        return False
    def __call__(self):
        pass

when = told["when"]
try:
    if when == "as it is checked":
        adapter.execute_arrow(READ, before_send=AsItIsChecked())
    elif when == "once checked":
        adapter.execute_arrow(READ, before_send=end)
    elif when == "as it runs":
        ending = threading.Thread(target=end, args=(told["sleeper"],))
        ending.start()
        try:
            both = ("src", "other") if told["federated"] else ("src",)
            adapter.execute_arrow(" UNION ALL ".join(f"SELECT n FROM {c}.public.{told['sleeper']}" for c in both))
        finally:
            ending.join()
    else:
        with admitted_cursor(adapter._con, getattr(adapter, "_connection_state", ()), adapter._admission) as cursor:
            cursor.execute(READ if told["read_only"] else
                           f"INSERT INTO src.public.tally SELECT {told['row']}, count(s.label) FROM {FROM}").fetchall()
            end()
    print("the call was answered")
except SourceNotReached:
    print("the call failed, its statement not sent")
except (duckdb.Error, ConnectionError):
    print("the call failed")
print("ended", len(ended))
for _ in range(4):  # a pooled connection the source ended may be the next call's too
    try:
        print("a later call answers", adapter.execute(READ) == rows)
        break
    except (duckdb.Error, ConnectionError):
        pass
"""


@pytest.mark.parametrize("when", ["as it is checked", "once checked", "as it runs", "at its commit"])
@pytest.mark.parametrize("read_only", [True, False], ids=["read-only", "writable"])
@pytest.mark.parametrize("federated", [False, True], ids=["single", "federated"])
def test_a_call_whose_connection_the_source_ends_fails_and_the_process_lives(postgres_server, postgres_claims,
                                                                             federated, read_only, when):
    """The source ends every connection it has with the adapter -- a federation's on two attachments -- while a call is
    checked, once it is, while its statement runs, or as its transaction is to be committed: the call fails, its caller
    told so, and told that its statement was not sent only where it was not, a write is not on the source, and the
    process goes on to answer the next. A federated call holds no connection yet as its check begins, so the ones ended
    were idle, and it is answered on others."""
    import psycopg

    (dsn, name), row = _named(postgres_claims), uuid.uuid4().int % 2_000_000_000
    told = {"dsn": dsn, "server": postgres_server, "name": name, "federated": federated, "read_only": read_only,
            "when": when, "row": row, "sleeper": _sleeper(postgres_claims, 30)}
    child = subprocess.run([sys.executable, "-c", _CALL_WHOSE_CONNECTION_ENDS], input=json.dumps(told), text=True,
                           capture_output=True, timeout=120)
    ended, said = child.returncode, child.stdout.splitlines()
    assert ended == 0, f"the process ended with {ended}, having said {said}"
    held = not (federated and when == "as it is checked")
    assert len(said) == 3, said
    failed = "the call failed" + (", its statement not sent" if when == "as it is checked" else "")
    assert said[0] == (failed if held else "the call was answered")
    assert said[1] == f"ended {2 if federated else 1}" and said[2] == "a later call answers True", said
    with psycopg.connect(postgres_claims, autocommit=True) as con:
        assert con.execute("SELECT n FROM tally WHERE id = %s", [row]).fetchall() == []


def test_the_ci_job_with_a_postgresql_server_runs_this_module():
    """The step that gives the declared-key tests a server, and sets the switch they read, runs this module too, so
    its PostgreSQL cases run in CI and cannot pass by skipping."""
    workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "postgres-keys.yml"
    runs = [line.split() for line in workflow.read_text().splitlines() if line.lstrip().startswith("- run:")]
    step = [words for words in runs if "pytest" in words and "tests/test_pg_declared_keys.py" in words]
    assert len(step) == 1, step
    assert f"tests/{Path(__file__).name}" in step[0], step[0]

"""Each call an adapter makes on a DuckDB source runs on a cursor of its own.

DuckDB documents a connection as used by one thread at a time, and a cursor -- a connection of its own on the same
database -- as the way for several threads to use one database. The server answers requests on worker threads through
one adapter over one DuckDB connection: a DuckDB file, a PostgreSQL or SQLite source attached through DuckDB, or
several sources attached at once (`FederatedAdapter`). Each call the adapter makes -- a statement, its EXPLAIN proof, a
catalogue or column listing, a value probe -- opens a cursor of that connection, set up as the connection is (its
`USE`), and closes it after the call: calls run side by side, a statement in flight holds up no other call, and a
timeout interrupts its own statement. On an attached PostgreSQL source each call is one transaction, so it takes one
pooled connection, and at most `pg_pool_max` calls run on the source at once: a call waits to be let in no longer than
its own time limit, and while a statement scanning a large table holds pooled connections a call let in can wait for
one up to the statement time limit. A call on a DuckDB file, SQLite or a federation of them opens no transaction; in a
federation with a PostgreSQL source every call waits its turn, calls to its other sources too.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path

import duckdb
import pytest

from mnemiq.adapters.duckdb import DuckDBAdapter
from mnemiq.adapters.federated import FederatedAdapter
from mnemiq.config import SourceSpec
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


def _source(kind: str, tmp_path: Path):
    """An adapter of `kind` over a source holding every part's rows, as a deployment builds it."""
    if kind == "duckdb":
        return DuckDBAdapter.duckdb(_duckdb_file(tmp_path / "claims.duckdb"))
    if kind == "sqlite":
        return DuckDBAdapter.sqlite(_sqlite_file(tmp_path / "claims.sqlite"))
    assert kind == "federated", kind
    specs = [SourceSpec(id=name, kind="sqlite", target=_sqlite_file(tmp_path / f"{name}.sqlite"), catalog=name,
                        schema="main") for name in ("a", "b")]
    return FederatedAdapter(specs)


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
    """The configuration lock holds on the cursor a statement runs on, as on the adapter's connection."""
    adapter = DuckDBAdapter.duckdb(_duckdb_file(tmp_path / "claims.duckdb"), local_only=True)
    for sql in ("SET autoload_known_extensions = true", "SET lock_configuration = false"):
        with pytest.raises(duckdb.InvalidInputException, match="Cannot change configuration option"):
            adapter.execute(sql)
        with pytest.raises(duckdb.InvalidInputException, match="Cannot change configuration option"):
            adapter.execute_arrow(sql, timeout_s=30)
    assert adapter.execute("SELECT current_setting('autoload_known_extensions'), "
                           "current_setting('lock_configuration'), count(*) FROM claim") == [
        (False, True, PARTS * ROWS_EACH)]


def _answers_while_its_connection_is_busy(adapter, kind: str, directory: Path) -> None:
    """With a statement held in flight on the adapter's own connection, every read and statement the adapter makes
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
    with Held(directory, lambda held: adapter._con.execute(held).fetchall()):
        answered_while_busy(calls, expected)


@needs_fifo
@pytest.mark.parametrize("kind", ["duckdb", "sqlite", "federated"])
def test_every_call_answers_while_the_adapters_own_connection_is_busy(tmp_path, kind):
    _answers_while_its_connection_is_busy(_source(kind, tmp_path), kind, tmp_path)


class _Opening:
    """A DuckDB connection that hands out its real cursors and keeps each one, so a test can ask whether it is closed."""

    def __init__(self, con) -> None:
        self._con, self.opened = con, []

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



class _Statements:
    """A DuckDB connection whose cursors are its own, each statement run on one recorded in `sent`."""

    def __init__(self, con) -> None:
        self._con, self.sent = con, []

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

    def execute_arrow(self, sql, timeout_s=None):
        from mnemiq.adapters.duckdb import execute_bounded

        return execute_bounded(self.con, sql, timeout_s, admission=self.admission)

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

@pytest.mark.parametrize("kind", ["duckdb", "sqlite", "federated"])
def test_a_call_on_a_source_with_no_pooled_connections_opens_no_transaction(tmp_path, kind):
    """Only a source attached with a pool of connections (PostgreSQL) needs each call to be a transaction, to hold one
    pooled connection for the whole call; a DuckDB file, SQLite and a federation of them run each statement alone."""
    sent = _calls_on(_source(kind, tmp_path), kind)
    assert not {"BEGIN", "COMMIT"} & set(sent), sent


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
                                                  card="TABLE claim: id INTEGER, part VARCHAR, label VARCHAR")])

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




@pytest.mark.parametrize("where", ["setup", "statement"])
def test_the_pools_own_timeout_is_no_connection_in_time_wherever_the_call_meets_it(where):
    """A connection that reached the scanner's pool outside any call holds it: a call waiting there meets the pool's
    own timeout, in its setup or its statement, and it is raised as `NoConnectionInTime`, as a call not let in is."""
    from mnemiq.adapters.base import NoConnectionInTime
    from mnemiq.adapters.duckdb import execute_rows_bounded

    class _PoolTimedOut:
        def cursor(self):  # each call runs on a cursor of the connection: this one stands in for both
            return self

        def close(self):
            pass

        def interrupt(self):
            pass

        def execute(self, sql):
            if sql in ("BEGIN", "ROLLBACK") or (where == "statement" and sql.startswith("USE")):
                return self
            raise duckdb.Error("Connection pool timeout: all 1 connections in use, waited 1000ms")

    with pytest.raises(NoConnectionInTime):
        execute_rows_bounded(_PoolTimedOut(), "SELECT 1", timeout_s=5, setup=("USE src.public",))

def test_a_write_that_finds_no_connection_in_time_is_not_sent_and_says_the_source_did_not_answer():
    """The run of an approved write that finds no connection free in time: the caller is told the source did not
    answer and the write was not sent, never that the source rejected it, and nothing tries it again."""
    from mnemiq.adapters.base import NoConnectionInTime
    from mnemiq.authz.grants import GrantSet
    from mnemiq.contract import Column, IdentityContext, Snapshot
    from mnemiq.runtime import WRITE_NOT_SENT, Runtime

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
            raise NoConnectionInTime("no connection to the source came free within 30s")

    adapter = _NoConnection()
    runtime = Runtime(con=None, snapshot=snapshot, adapter=adapter, agent=None, embedder=None, authz=_Writer(),
                      settings=_WritesEnabled())
    result = runtime.write("UPDATE tally SET n = n + 1 WHERE id = 1",
                           IdentityContext(tenant_id="t", principal_id="writer", roles=["writer"]))
    assert (result.approved, result.refusal, adapter.runs) == (False, WRITE_NOT_SENT, 1)
    assert "did not answer" in WRITE_NOT_SENT and "rejected" not in WRITE_NOT_SENT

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


@needs_fifo
def test_a_call_on_an_attached_postgres_answers_while_another_statement_is_in_flight(tmp_path, postgres_claims):
    adapter = DuckDBAdapter.postgres(postgres_claims, statement_timeout_s=30)
    execute = RUNS["execute_arrow"](adapter)
    with Held(tmp_path, execute) as held:
        other = Call(lambda: execute(_reads(5), timeout_s=30))
        answered_while_held = other.join(20)
        held.release()
        assert other.join(60)
    assert answered_while_held, "a call waited on another call's statement"
    assert other.raised is None and other.value == _rows(5)
    assert held.call.raised is None and held.call.value == [(HELD_ROW,)]


@needs_fifo
def test_every_call_on_an_attached_postgres_answers_while_the_adapters_own_connection_is_busy(tmp_path,
                                                                                            postgres_claims):
    adapter = DuckDBAdapter.postgres(postgres_claims, statement_timeout_s=30)
    _answers_while_its_connection_is_busy(adapter, "postgres", tmp_path)


def _pooled(dsn: str, pool_max: int):
    """A PostgreSQL source on `dsn` as the serving runtime builds it, under a deployment setting `pg_pool_max`."""
    from mnemiq.adapters.resolve import adapter_for
    from mnemiq.config import Settings

    settings = Settings(llm_base_url=None, llm_api_key=None, llm_model=None, acme_data_dir=None,
                        pg_pool_max=pool_max)
    spec = SourceSpec(id="claims", kind="postgres", target=dsn, catalog="src", schema="public")
    return adapter_for(spec, settings, statement_timeout_s=30)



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

def _server_connections(server: str, dsn: str) -> Callable[[], int]:
    """How many connections the server holds to `dsn`'s database, asked over a connection of the test's own."""
    import psycopg
    from psycopg.conninfo import conninfo_to_dict

    database = conninfo_to_dict(dsn)["dbname"]
    admin = psycopg.connect(server, autocommit=True)
    # Client connections only: the server's own workers (an autovacuum of the test's table) show the database too.
    return lambda: admin.execute("SELECT count(*) FROM pg_stat_activity WHERE datname = %s "
                                 "AND backend_type = 'client backend'", [database]).fetchone()[0]


def test_more_calls_at_once_than_the_postgres_pool_holds_all_answer_within_it(postgres_server, postgres_claims):
    """Sixteen threads over a pool of two: every call answers as alone, without an error, and the server never holds
    more than two connections to the source. Each call's PostgreSQL work holds its connection a while."""
    adapter = _pooled(postgres_claims, 2)
    count = _server_connections(postgres_server, postgres_claims)
    peak, done = [0], threading.Event()

    def watch() -> None:
        while not done.is_set():
            peak[0] = max(peak[0], count())
            time.sleep(0.002)

    def call(i: int, k: int) -> bool:
        part = (i + k) % PARTS
        held = ("SELECT c.id, c.part, c.label FROM claim c, postgres_query('src', 'SELECT pg_sleep(0.02)') s "
                f"WHERE c.part = 'part{part}' ORDER BY c.id")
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


def test_a_call_still_waiting_for_a_connection_at_the_statement_limit_is_answered_as_the_source_not_answering(
        postgres_claims):
    """A pool of one, its connection held outside any call by a transaction left open on a cursor of the adapter's
    connection: a call waiting for it in the pool ends at the statement limit, read as the source not answering, and
    the pool serves the next call once the connection is free."""
    from mnemiq.adapters.resolve import adapter_for
    from mnemiq.config import Settings
    from mnemiq.execute.runner import SourceUnavailableError, run

    settings = Settings(llm_base_url=None, llm_api_key=None, llm_model=None, acme_data_dir=None, pg_pool_max=1)
    spec = SourceSpec(id="claims", kind="postgres", target=postgres_claims, catalog="src", schema="public")
    adapter = adapter_for(spec, settings, statement_timeout_s=1)
    holder = adapter._con.cursor()
    holder.execute("BEGIN")
    assert holder.execute("SELECT count(*) FROM src.public.claim").fetchall() == [(PARTS * ROWS_EACH,)]
    try:
        started = time.monotonic()
        waiting = Call(lambda: run(adapter, _reads(2), timeout_s=30))
        assert waiting.join(20), "a call waited past the statement limit for a connection"
        took = time.monotonic() - started
    finally:
        holder.execute("COMMIT")
        holder.close()
    assert isinstance(waiting.raised, SourceUnavailableError), waiting.raised
    assert took < 10, took
    assert adapter.execute(_reads(2), timeout_s=30) == _rows(2), "the pool serves the next call"



def _pooled_one(dsn: str, statement_timeout_s: float, read_only: bool = True):
    """A PostgreSQL source on `dsn` built as the serving runtime builds it, over a pool of one."""
    from mnemiq.adapters.resolve import adapter_for
    from mnemiq.config import Settings

    settings = Settings(llm_base_url=None, llm_api_key=None, llm_model=None, acme_data_dir=None, pg_pool_max=1)
    spec = SourceSpec(id="claims", kind="postgres", target=dsn, catalog="src", schema="public")
    return adapter_for(spec, settings, read_only=read_only, statement_timeout_s=statement_timeout_s)


def _sleeping(adapter, server: str, dsn: str, seconds: float) -> Call:
    """A call holding the pool's one connection `seconds` in a statement on the server, returned once it is running
    there."""
    import psycopg
    from psycopg.conninfo import conninfo_to_dict

    call = Call(lambda: adapter.execute(f"SELECT * FROM postgres_query('src', 'SELECT pg_sleep({seconds}) AS s')",
                                        timeout_s=60))
    database = conninfo_to_dict(dsn)["dbname"]
    with psycopg.connect(server, autocommit=True) as admin:
        deadline = time.monotonic() + 20
        while not admin.execute("SELECT count(*) FROM pg_stat_activity WHERE datname = %s AND state = 'active' "
                                "AND query LIKE '%%pg_sleep%%'", [database]).fetchone()[0]:
            assert time.monotonic() < deadline and not call.join(0), f"the sleep never started: {call.raised!r}"
            time.sleep(0.01)
    return call



def test_each_call_on_an_attached_postgres_is_one_transaction(postgres_claims):
    sent = _calls_on(DuckDBAdapter.postgres(postgres_claims, statement_timeout_s=30), "postgres")
    assert sent.count("BEGIN") == sent.count("COMMIT") == 3, sent


def test_a_call_spends_one_time_limit_on_its_wait_and_its_run(postgres_server, postgres_claims):
    """A run with a 1 s limit that waits most of it to be let in has what is left of that second to run, not a second
    more: it ends within about its limit, where the statement limit is 30 s."""
    from mnemiq.execute.runner import ExecutionError, run

    adapter = _pooled_one(postgres_claims, 30)
    holder = _sleeping(adapter, postgres_server, postgres_claims, 0.9)
    started = time.monotonic()
    waiting = Call(lambda: run(adapter, LONG, timeout_s=1.0))
    assert waiting.join(20)
    took = time.monotonic() - started
    assert holder.join(30) and holder.raised is None
    assert isinstance(waiting.raised, ExecutionError), waiting.raised
    assert took < 1.45, f"a run with a 1 s limit ended after {took:.2f}s"



def test_a_call_with_no_time_left_once_it_has_a_connection_is_answered_as_the_source_not_answering(postgres_claims):
    """A pooled connection held outside any call for 1.5 s: a run given 1 s waits for it in the scanner's pool, in its
    setup, past its whole limit, and is answered as the source not answering -- never run with no time left and read
    as a query too slow to finish."""
    from mnemiq.execute.runner import SourceUnavailableError, run

    adapter = _pooled_one(postgres_claims, 3)
    holder = adapter._con.cursor()
    holder.execute("BEGIN")
    assert holder.execute("SELECT count(*) FROM src.public.claim").fetchall() == [(PARTS * ROWS_EACH,)]
    release = threading.Timer(1.5, lambda: (holder.execute("COMMIT"), holder.close()))
    release.start()
    try:
        with pytest.raises(SourceUnavailableError):
            run(adapter, _reads(2), timeout_s=1.0)
    finally:
        release.join(10)


def test_a_postgres_call_cut_off_after_waiting_most_of_its_limit_is_answered_as_the_source_not_answering(
        postgres_server, postgres_claims):
    from mnemiq.execute.runner import SourceUnavailableError, run

    adapter = _pooled_one(postgres_claims, 30)
    holder = _sleeping(adapter, postgres_server, postgres_claims, 0.8)
    waiting = Call(lambda: run(adapter, LONG, timeout_s=1.0))
    assert waiting.join(20)
    assert holder.join(30) and holder.raised is None
    assert isinstance(waiting.raised, SourceUnavailableError), waiting.raised

@pytest.mark.parametrize("read", ["view_definitions", "list_columns", "introspect", "user_functions"])
def test_a_catalogue_read_that_meets_the_pools_timeout_is_no_connection_in_time(postgres_claims, read):
    """A pooled connection held outside any call: a catalogue read let in waits for it in the scanner's pool up to the
    statement limit, and the pool's timeout is raised as `NoConnectionInTime`, read as the source not answering, for
    the view read as for the others."""
    from mnemiq.adapters.base import NoConnectionInTime

    adapter = _pooled_one(postgres_claims, 1.5)
    holder = adapter._con.cursor()
    holder.execute("BEGIN")
    assert holder.execute("SELECT count(*) FROM src.public.claim").fetchall() == [(PARTS * ROWS_EACH,)]
    try:
        with pytest.raises(NoConnectionInTime) as caught:
            getattr(adapter, read)()
    finally:
        holder.execute("COMMIT")
        holder.close()
    assert adapter.source_unavailable(caught.value)


def test_a_call_waits_for_a_postgres_connection_no_longer_than_its_own_time_limit(postgres_server, postgres_claims):
    """A pool of one, busy for seconds with another call's statement: a run with a 1 s time limit, its setup included,
    ends within about that second, read as the source not answering, where the statement limit is 30 s."""
    from mnemiq.execute.runner import SourceUnavailableError, run

    adapter = _pooled_one(postgres_claims, 30)
    holder = _sleeping(adapter, postgres_server, postgres_claims, 4)
    started = time.monotonic()
    waiting = Call(lambda: run(adapter, _reads(2), timeout_s=1.0))
    assert waiting.join(20)
    took = time.monotonic() - started
    assert holder.join(30) and holder.raised is None
    assert isinstance(waiting.raised, SourceUnavailableError), waiting.raised
    assert took < 2.5, f"a call with a 1 s limit waited {took:.2f}s for a connection"



def test_a_federated_call_waits_for_a_postgres_connection_no_longer_than_its_own_time_limit(
        tmp_path, postgres_server, postgres_claims):
    """A federation holding a PostgreSQL source over a pool of one, busy with another call: a run with a 1 s limit
    ends within about that second, read as the source not answering."""
    import psycopg
    from psycopg.conninfo import conninfo_to_dict

    from mnemiq.execute.runner import SourceUnavailableError, run

    specs = [SourceSpec(id="pg", kind="postgres", target=postgres_claims, catalog="pg", schema="public"),
             SourceSpec(id="lite", kind="sqlite", target=_sqlite_file(tmp_path / "lite.sqlite"), catalog="lite",
                        schema="main")]
    adapter = FederatedAdapter(specs, statement_timeout_s=30, pg_pool_max=1)
    holder = Call(lambda: adapter.execute("SELECT * FROM postgres_query('pg', 'SELECT pg_sleep(4) AS s')",
                                          timeout_s=60))
    database = conninfo_to_dict(postgres_claims)["dbname"]
    with psycopg.connect(postgres_server, autocommit=True) as admin:
        deadline = time.monotonic() + 20
        while not admin.execute("SELECT count(*) FROM pg_stat_activity WHERE datname = %s AND state = 'active' "
                                "AND query LIKE '%%pg_sleep%%'", [database]).fetchone()[0]:
            assert time.monotonic() < deadline and not holder.join(0), f"the sleep never started: {holder.raised!r}"
            time.sleep(0.01)
    started = time.monotonic()
    waiting = Call(lambda: run(adapter, "SELECT count(*) FROM pg.public.claim", timeout_s=1.0))
    assert waiting.join(20)
    took = time.monotonic() - started
    assert holder.join(30) and holder.raised is None
    assert isinstance(waiting.raised, SourceUnavailableError), waiting.raised
    assert took < 2.5, took


@needs_fifo
def test_every_call_on_a_federation_with_a_postgres_source_waits_its_turn(tmp_path, postgres_claims):
    """A federation holding a PostgreSQL source over a pool of one, its one turn taken by a call reading a file: a
    catalogue read waits its turn too, up to the statement limit, and is answered as the source not answering."""
    from mnemiq.adapters.base import NoConnectionInTime

    specs = [SourceSpec(id="pg", kind="postgres", target=postgres_claims, catalog="pg", schema="public"),
             SourceSpec(id="lite", kind="sqlite", target=_sqlite_file(tmp_path / "lite.sqlite"), catalog="lite",
                        schema="main")]
    adapter = FederatedAdapter(specs, statement_timeout_s=1.5, pg_pool_max=1)
    assert adapter.list_columns(), "alone, the read answers"
    with Held(tmp_path, lambda sql: adapter.execute(sql, timeout_s=60)):
        started = time.monotonic()
        with pytest.raises(NoConnectionInTime):
            adapter.list_columns()
        took = time.monotonic() - started
    assert 1.4 <= took < 5.0, took

@needs_fifo
def test_a_value_probe_with_the_pool_busy_answers_within_its_own_budget(tmp_path, postgres_claims):
    """A value probe given 1.5 s while another call holds the pool's one connection: it answers that it could not
    tell, within about its budget, where the statement limit is 30 s."""
    from mnemiq.sql.values_check import source_holds

    adapter = _pooled_one(postgres_claims, 30)
    holds = source_holds(adapter, "postgres", {}, timeout_s=1.5)
    holding = "SELECT h.v, (SELECT count(*) FROM claim) AS n FROM ({held}) h"
    with Held(tmp_path, lambda sql: adapter.execute(sql, timeout_s=60), around=holding) as held:
        started = time.monotonic()
        probe = Call(lambda: holds("claim", "part", "part3"))
        assert probe.join(20)
        took = time.monotonic() - started
    assert held.call.raised is None
    assert probe.raised is None and probe.value is None, (probe.raised, probe.value)
    assert took < 3.0, f"a probe given 1.5 s waited {took:.2f}s"
    assert holds("claim", "part", "part3") is True, "once the connection is free the probe answers"



@needs_fifo
@pytest.mark.parametrize("read", ["list_columns", "user_functions", "foreign_keys"])
def test_a_catalogue_read_with_the_pool_busy_waits_its_turn_as_every_call_does(tmp_path, postgres_claims, read):
    """A catalogue read while another call holds the pool's one connection waits to be let in, as every call does, no
    longer than the statement limit, and is answered as the source not answering."""
    from mnemiq.adapters.base import NoConnectionInTime

    adapter = _pooled_one(postgres_claims, 1.5)
    holding = "SELECT h.v, (SELECT count(*) FROM claim) AS n FROM ({held}) h"
    with Held(tmp_path, lambda sql: adapter.execute(sql, timeout_s=60), around=holding):
        started = time.monotonic()
        if read == "foreign_keys":  # a read that fails answers no keys, and says why in the log
            assert adapter.foreign_keys() == []
        else:
            with pytest.raises(NoConnectionInTime):
                getattr(adapter, read)()
        took = time.monotonic() - started
    assert 1.4 <= took < 5.0, took

@needs_fifo
def test_a_write_with_the_pool_busy_is_not_sent_and_says_the_source_did_not_answer(tmp_path, postgres_claims):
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
    holding = "SELECT h.v, (SELECT count(*) FROM claim) AS n FROM ({held}) h"
    with Held(tmp_path, lambda sql: adapter.execute(sql, timeout_s=60), around=holding):
        started = time.monotonic()
        result = runtime.write("UPDATE tally SET n = n + 1 WHERE id = 1", who)
        took = time.monotonic() - started
    assert not result.approved and "did not answer" in result.refusal, result.refusal
    assert took < 5.0, took
    assert adapter.execute("SELECT n FROM tally WHERE id = 1") == [(0,)], "the write was not sent"
    assert runtime.write("UPDATE tally SET n = n + 1 WHERE id = 1", who).approved, "sent once the pool is free"

def test_a_write_on_an_attached_postgres_from_many_threads_at_once_is_applied_once_or_refused(postgres_claims):
    import psycopg

    with psycopg.connect(postgres_claims, autocommit=True) as con:
        con.execute("DELETE FROM tally")
        con.execute("INSERT INTO tally VALUES (1, 0)")
    adapter = DuckDBAdapter.postgres(postgres_claims, read_only=False, statement_timeout_s=30)
    applied, refusals, value = _writes_at_once(adapter)
    assert applied >= 1 and value == applied
    assert refusals <= {"the source rejected the write"}, refusals


def test_the_ci_job_with_a_postgresql_server_runs_this_module():
    """The step that gives the declared-key tests a server, and sets the switch they read, runs this module too, so
    its PostgreSQL cases run in CI and cannot pass by skipping."""
    workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "postgres-keys.yml"
    runs = [line.split() for line in workflow.read_text().splitlines() if line.lstrip().startswith("- run:")]
    step = [words for words in runs if "pytest" in words and "tests/test_pg_declared_keys.py" in words]
    assert len(step) == 1, step
    assert f"tests/{Path(__file__).name}" in step[0], step[0]

"""A column of digits DuckDB cannot plan over is found by a first plan of the statement (`_unplannable_columns` in
`mnemiq.adapters.duckdb`) before the call holds a table on its source. So the first plan comes after the views of a SQLite
file are checked, what it finds has the call begin again or the statement refused, holding nothing while it waits, and
nothing else of the call is planned as that plan is, with DuckDB's optimiser off.

What such digits are, and which statements name such a column, is
`tests/test_a_numeric_duckdb_cannot_plan_over_is_refused_before_it_plans.py`'s to say. The cases run on the server
MNEMIQ_TEST_PG_KEYS_DSN names, as those do."""

from __future__ import annotations

import contextlib
import re
import threading
import time
from decimal import Decimal
from pathlib import Path

import duckdb
import psycopg
import pytest

from mnemiq.adapters import call_locks, pg_projection
from mnemiq.adapters import duckdb as duckdb_module
from mnemiq.adapters.base import QueryCancelled
from mnemiq.sql.prove import prove
from tests.test_a_postgresql_source_is_sent_no_filter import _CATALOGUE_BATCH, _attached, _sent, _statements
from tests.test_a_view_of_a_sqlite_file_is_checked_by_its_own_text import _beside, _file, _refused_for
from tests.test_what_is_checked_of_a_table_holds_until_the_statement_has_run import (
    _held, _locked, _outcome, _run, worlds)

__all__ = ["worlds"]  # the fixture

SHAPES = ["single writable", "federated writable"]
UNPLANNABLE, READABLE = "numeric(4, 18)", "numeric(12, 4)"
# What names the column, DuckDB planning it with its optimiser off, and what DuckDB fails to plan so too.
PLANNED, FAILS = "SELECT id FROM {t} WHERE c > '0.5'", "SELECT id FROM {t} WHERE c > 0.5"
NOT_READ = 'column "c" of "{}"."public"."t_case" is not read through DuckDB: DuckDB holds no decimal of its precision'


def _world(worlds, kind: str = UNPLANNABLE, more: str = ""):
    return worlds(f"CREATE TABLE public.t_case (id integer PRIMARY KEY, c {kind}, d numeric(10, 2));\n"
                  "INSERT INTO public.t_case VALUES (1, 0, 19.99); CREATE TABLE public.t_ids (id integer);\n"
                  f"INSERT INTO public.t_ids VALUES (1);\n{more}")


def _made(world, kind: str, column: str = "c", value: str = "19.99") -> None:
    _run(world.as_maker, f"SET lock_timeout = '10s'; ALTER TABLE public.t_case ALTER {column} TYPE {kind} USING {value}")


def _call(adapter, prefix: str, sql: str, before_send=None, timeout_s: float | None = 20):
    """What `sql`, `{t}` in it the table, comes to through the adapter's method for it: its rows, and what it raised."""
    sql = sql.replace("{t}", f"{prefix}t_case").replace("{o}", f"{prefix}t_ids")
    if prefix and not sql.startswith(("SELECT", "EXPLAIN")):
        return _outcome(lambda: adapter.execute_write(sql, ["fa"], timeout_s, before_send=before_send))
    return _outcome(lambda: [tuple(row.values()) for row in adapter.execute_arrow(
        sql, timeout_s, before_send=before_send).to_pylist()])


def _all_held(world) -> list[tuple]:
    """Every relation the reading role's sessions hold a lock on, PostgreSQL's own among them."""
    return _run(world.dsn, "SELECT l.relation::regclass::text, l.mode FROM pg_locks AS l JOIN pg_stat_activity AS a USING (pid) "
                           f"WHERE a.usename = '{world.reader}' AND l.locktype = 'relation'")


def _begun_again(monkeypatch) -> list[bool]:
    """Told of each time a call begins again: whether to have the catalogue read again."""
    begin_again, begun = call_locks._Locks.begin_again, []

    def begins(self, *more) -> None:
        begun.append(self._stale is not None)
        begin_again(self, *more)

    monkeypatch.setattr(call_locks._Locks, "begin_again", begins)
    return begun


def _unbound(monkeypatch, first=lambda: None) -> list[bool]:
    """Told of each time DuckDB fails to plan a statement by an error of its own: whether it is checked with no lock on a
    source, its new record just made. `first` runs as it fails for the first time."""
    unbound, failed = duckdb_module._unbound, []

    def told(cursor, *more):
        failed.append(cursor.locks is None)
        if len(failed) == 1:
            first()
        return unbound(cursor, *more)

    monkeypatch.setattr(duckdb_module, "_unbound", told)
    return failed


def test_the_ci_job_with_a_postgresql_server_runs_this_module():
    workflow = (Path(__file__).resolve().parents[1] / ".github/workflows/postgres-keys.yml").read_text()
    assert f"tests/{Path(__file__).name}" in workflow


# ---- after the views of a SQLite file --------------------------------------------------------------------------------

@pytest.mark.parametrize("changed", [False, True], ids=["checked once", "and once more with no lock held"])
def test_nothing_is_planned_before_the_views_of_a_sqlite_file_the_statement_names_are_checked(
        worlds, monkeypatch, tmp_path, changed):
    """The first plan opens such a view, so it comes after its check, each time the statement is checked; and a statement
    that reads such a column beside a view that is not taken is refused for the view."""
    world = _world(worlds, "numeric(10, 2)" if changed else UNPLANNABLE)
    adapter = _beside(world, _file(tmp_path / "s.sqlite", "CREATE VIEW v AS SELECT id FROM x; CREATE VIEW w AS SELECT "
                                   "current_setting('search_path') AS id FROM x"))
    beside = "SELECT count(t.id) FROM fa.public.t_case AS t CROSS JOIN lite.main.{v} AS v WHERE t.c > '0.5'"
    assert (adapter.execute(beside.replace("{v}", "v")) == [(0,)]) if changed else True
    if changed:
        _made(world, READABLE)
    steps, views, plan = [], call_locks._Locks.views, duckdb_module.projected_scans

    def checks(self, cursor, text: str) -> None:
        steps.append("asked of the views")
        views(self, cursor, text)
        steps.append("the views")

    monkeypatch.setattr(call_locks._Locks, "views", checks)
    monkeypatch.setattr(duckdb_module, "projected_scans", lambda *args: steps.append("a plan") or plan(*args))
    answer, error = _outcome(lambda: adapter.execute(beside.replace("{v}", "w")))
    assert _refused_for(error, "w") and steps == ["asked of the views"], (answer, error, steps)
    steps.clear()
    answer, error = _outcome(lambda: adapter.execute(beside.replace("{v}", "v")))
    once = ["asked of the views", "the views", "a plan"]
    if changed:  # planned as it would run, too: found changed, compared anew with no lock held, and under the locks
        assert (answer, error) == ([(2,)], None) and steps == [*once, "a plan"] * 3
    else:
        assert NOT_READ.format("fa") in str(error) and steps == once, (answer, error, steps)


# ---- what the first plan finds ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize(("sql", "answer"), [(PLANNED, [(1,)]), ("SELECT c FROM {t}", [(Decimal("19.9900"),)]),
                                             ("UPDATE {t} SET c = 1.2345", [(1,)]), ("DELETE FROM {t} WHERE c > '0.5'", [(1,)])],
                         ids=["a filter", "a read", "a write", "a delete"])
def test_a_column_recorded_so_still_has_the_call_begin_again_and_its_table_held_as_it_is_sent(
        worlds, monkeypatch, sql, answer, shape):
    """Once, to have the record read again; and the statement is then checked by the new record under the call's locks,
    nothing of the first plan's standing for them."""
    world = _world(worlds)
    adapter, prefix = _attached(shape, world.as_reader)
    assert adapter.execute(f"SELECT id FROM {prefix}t_case") == [(1,)]
    _made(world, READABLE)
    begun, held = _begun_again(monkeypatch), []
    assert _call(adapter, prefix, sql, lambda: held.append(set(_held(world)))) == (answer, None)
    assert begun == [True] and held == [{("t_case", "AccessShareLock")}], (begun, held)
    assert _held(world) == []
    if sql.startswith("UPDATE"):
        assert _run(world.dsn, "SELECT c::text FROM public.t_case") == [("1.2345",)]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("sql", [PLANNED, "UPDATE {t} SET c = 1.5"], ids=["a read", "a write"])
@pytest.mark.parametrize("again", ["numeric(14, 6)", "numeric(10, 19)"], ids=["readable", "not planned over"])
def test_a_column_made_another_once_its_new_record_is_read_is_found_again(worlds, monkeypatch, sql, again, shape):
    """Before the call has its locks: by the plan as the statement would run, or, of such digits once more, refused for them."""
    world = _world(worlds)
    adapter, prefix = _attached(shape, world.as_reader)
    adapter.execute(f"SELECT id FROM {prefix}t_case")
    _made(world, READABLE)
    begun, read_anew, changed = _begun_again(monkeypatch), duckdb_module._read_anew, []

    def and_changed(cursor, *more) -> None:
        read_anew(cursor, *more)
        if not changed:
            cursor.execute("ROLLBACK")  # the reading's own transaction, over by then: it holds nothing for the change to wait for
            cursor.execute("BEGIN")
            changed.append(_made(world, again, value="1" if "14" in again else "0"))

    monkeypatch.setattr(duckdb_module, "_read_anew", and_changed)
    sent: list = []
    answer, error = _call(adapter, prefix, sql, lambda: sent.append(None))
    assert changed
    if "14" in again:
        assert (answer, error) == ([(1,)], None) and begun == [True] * 2 and len(sent) == 1, (answer, error, begun)
        assert _run(world.dsn, "SELECT c::text FROM public.t_case") == [("1.500000" if sql.startswith("UPDATE") else "1.000000",)]
    else:
        assert "holds no decimal of its precision" in str(error) and not sent, (answer, error)
        assert _run(world.dsn, "SELECT c = 0 FROM public.t_case") == [(True,)]
    assert _held(world) == []


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("sql", [PLANNED, "UPDATE {t} SET c = 1.5", f"EXPLAIN {PLANNED}"], ids=["a read", "a write", "an EXPLAIN"])
def test_a_column_recorded_so_whatever_is_read_again_is_refused_and_nothing_sent(worlds, monkeypatch, sql, shape):
    """Never passed over: not where the call has begun again for it, nor in the check with no lock held."""
    world = _world(worlds)
    adapter, prefix = _attached(shape, world.as_reader)
    adapter.execute(f"SELECT id FROM {prefix}t_case")
    _made(world, READABLE)
    for module in (duckdb_module, call_locks):
        if hasattr(module, "_READ_CATALOGUE_AGAIN"):
            monkeypatch.setattr(module, "_READ_CATALOGUE_AGAIN", "SELECT 1")  # DuckDB keeps the record it has
    begun, sent = _begun_again(monkeypatch), []
    answer, error = _call(adapter, prefix, sql, lambda: sent.append(None))
    assert isinstance(error, duckdb.PermissionException) and "is not the source's even once" in str(error), (answer, error)
    assert begun == [True] and not sent and _held(world) == []
    assert _run(world.dsn, "SELECT c::text FROM public.t_case") == [("19.9900",)]


@pytest.mark.parametrize("shape", SHAPES)
def test_a_table_changed_between_the_first_plan_and_the_calls_locks_is_read_as_its_locks_find_it(
        worlds, monkeypatch, shape):
    """DuckDB reads the source's catalogue for that plan, which sets the transaction's snapshot: what the call reads by it is
    compared with the source once the table is held."""
    world = _world(worlds)
    adapter, prefix = _attached(shape, world.as_reader)
    sql = f"SELECT d FROM {prefix}t_case"
    assert adapter.execute(sql) == [(Decimal("19.99"),)]
    adapter.execute("CALL pg_clear_cache()")
    first, changed = duckdb_module._unplannable_columns, []

    def and_changed(*args):
        found = first(*args)
        if not changed:
            changed.append(_made(world, "numeric(12, 4)", "d", "1.2345"))
        return found

    monkeypatch.setattr(duckdb_module, "_unplannable_columns", and_changed)
    assert adapter.execute(sql, 20) == [(Decimal("1.2345"),)] and changed and _held(world) == []


# ---- what DuckDB fails to plan by an error of its own ------------------------------------------------------------------

LEFT_OUT = "SELECT d FROM (SELECT d, c > 0.5 AS x FROM {t}) y"  # DuckDB, planning it as it would run, leaves `c` out


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("mended", ["never", "as DuckDB fails", "before the locks"])
def test_an_error_of_duckdbs_own_while_its_new_record_is_compared_decides_nothing(worlds, monkeypatch, mended, shape):
    """The column is made such a one after DuckDB recorded it, beside another that has the catalogue read again: DuckDB fails to
    plan the statement by its new record, in the check with no lock held, and the check under the locks says what comes of
    it, by the source as they find it. The adapter answers on."""
    world = _world(worlds, "numeric(10, 2)")
    adapter, prefix = _attached(shape, world.as_reader)
    assert _call(adapter, prefix, LEFT_OUT) == ([(Decimal("19.99"),)], None)
    _made(world, UNPLANNABLE, value="0")
    _made(world, "numeric(12, 4)", "d", "19.99")
    begin_again, sent, begun = call_locks._Locks.begin_again, [], []

    def as_duckdb_fails() -> None:
        if mended == "as DuckDB fails":
            _made(world, READABLE)

    def and_mended(self, *more) -> None:
        begin_again(self, *more)
        begun.append(None)
        if mended == "before the locks" and len(begun) == 1:
            _made(world, READABLE)

    monkeypatch.setattr(call_locks._Locks, "begin_again", and_mended)
    failed = _unbound(monkeypatch, as_duckdb_fails)
    answer, error = _call(adapter, prefix, LEFT_OUT, lambda: sent.append(None))
    assert _all_held(world) == []
    if mended == "as DuckDB fails":  # its record is dropped once more, and made by the call itself, before its locks
        assert (answer, error, failed) == ([(Decimal("19.9900"),)], None, [True]) and len(sent) == 1 and len(begun) == 2
        return
    assert len(begun) == 1
    assert isinstance(error, duckdb.PermissionException) and not sent, (answer, error)
    assert failed == [True, False] and "Stack Trace" not in str(error)
    if mended == "before the locks":
        assert "Send the statement again" in str(error)
        assert _call(adapter, prefix, LEFT_OUT) == ([(Decimal("19.9900"),)], None)
    else:
        assert NOT_READ.format("fa" if prefix else "src") in str(error)
    assert adapter.execute(f"SELECT id FROM {prefix}t_case") == [(1,)]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("sql", ["{fails}", "UPDATE {o} SET id = 7; {fails}"], ids=["alone", "after a write in its string"])
@pytest.mark.parametrize("fails", [PLANNED, FAILS], ids=["found by the first plan", "by an error of DuckDB's own"])
def test_a_call_waits_to_have_the_record_read_again_with_nothing_held_for_the_first_plan(worlds, sql, fails, shape):
    """Another call of the adapter holds the catalogue lock. Of what the first plan asked the source, nothing is held while
    this one waits for that, not on PostgreSQL's own tables either. A later statement of a string does not wait, its call
    holding what it wrote, and is refused at once; but one whose transaction DuckDB's error has ended waits as any other."""
    world = _world(worlds)
    adapter, prefix = _attached(shape, world.as_reader)
    adapter.execute(f"SELECT id FROM {prefix}t_case")
    adapter.execute(f"SELECT id FROM {prefix}t_ids")
    _made(world, READABLE)
    lock, held, gives, outcomes = duckdb_module._catalogue_lock(adapter._con), threading.Event(), threading.Event(), []

    def holds() -> None:
        with duckdb_module._Hold(lock, duckdb_module._Waiting(None), exclusive=False):
            held.set()
            gives.wait(20)

    threading.Thread(target=holds, daemon=True).start()
    assert held.wait(5)
    call = threading.Thread(target=lambda: outcomes.append(_call(adapter, prefix, sql.replace("{fails}", fails))), daemon=True)
    call.start()
    if sql != "{fails}" and fails == PLANNED:
        call.join(20)
        gives.set()
        ((answer, error),) = outcomes
        assert "the string may be sent again" in str(error) and _all_held(world) == [], (answer, error)
        assert _run(world.dsn, "SELECT id FROM public.t_ids") == [(1,)]
        assert _call(adapter, prefix, sql.replace("{fails}", fails)) == ([(1,)], None)  # no other call holds it now
        assert _run(world.dsn, "SELECT id FROM public.t_ids") == [(7,)]
        return
    try:
        by = time.monotonic() + 10
        while not lock.waiting():
            assert time.monotonic() < by and not outcomes, outcomes
            time.sleep(0.005)
        assert _all_held(world) == []
    finally:
        gives.set()
    call.join(20)
    ((answer, error),) = outcomes
    if fails == PLANNED:
        assert (answer, error) == ([(1,)], None)
    else:
        assert "Send the statement again" in str(error), (answer, error)
        assert _run(world.dsn, "SELECT id FROM public.t_ids") == [(1,)]
        assert _call(adapter, prefix, fails) == ([(1,)], None)


# ---- how the first plan's own questions wait and end --------------------------------------------------------------------

@pytest.mark.parametrize("sql", [PLANNED, FAILS], ids=["the first plan's", "once DuckDB has failed"])
@pytest.mark.parametrize("where", ["single writable", "federated writable", "another source of the federation"])
def test_what_the_first_plan_asks_waits_as_long_as_its_source_has_it(worlds, sql, where):
    """Longer than the half second each connection DuckDB opens waits for a lock, whichever source is asked, one the statement
    does not name among them: a table of the name there is judged too."""
    worlds_of = [_world(worlds) for _ in range(2 if where.startswith("another") else 1)]
    asked = worlds_of[-1]
    adapter, prefix = _attached("federated writable" if len(worlds_of) == 2 else where, *(w.as_reader for w in worlds_of))
    adapter.execute(f"SELECT id FROM {prefix}t_case")
    if len(worlds_of) == 2:
        _made(worlds_of[0], READABLE)  # by the record of before, both are such a column; the first is asked about, and then this
    with contextlib.ExitStack() as stack:
        stack.enter_context(_locked(asked.dsn, "pg_catalog.pg_range"))
        timer = threading.Timer(1.5, stack.close)
        timer.start()
        started = time.monotonic()
        answer, error = _call(adapter, prefix, sql)
        took = time.monotonic() - started
        timer.join(5)
    if len(worlds_of) == 2 and sql == FAILS:  # DuckDB's error names the first alone: read again, and no other asked
        assert "Send the statement again" in str(error)
        return
    catalog = "src" if where.startswith("single") else "fb" if len(worlds_of) == 2 else "fa"
    assert NOT_READ.format(catalog) in str(error) and took > 1, (answer, error, took)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("sql", [PLANNED, "UPDATE {t} SET c = 1.5", FAILS],
                         ids=["the first plan's", "of a write", "once DuckDB has failed"])
def test_a_cancel_while_the_first_plan_asks_the_source_is_the_calls_cancel(worlds, monkeypatch, sql, shape):
    """And nothing is sent, nor asked again."""
    world = _world(worlds)
    adapter, prefix = _attached(shape, world.as_reader)
    adapter.execute(f"SELECT id FROM {prefix}t_case")
    _made(world, READABLE)
    asks, slowed, cancelled, sent = pg_projection.column_facts_statement, [], [], []

    def asked(tables) -> str:
        assert not slowed, "asked again"
        slowed.append(None)
        return f"SELECT * FROM ({asks(tables)}) AS f WHERE (SELECT pg_catalog.pg_sleep(20)) IS NOT NULL"

    def cancels() -> None:
        by = time.monotonic() + 20
        with psycopg.connect(world.dsn, autocommit=True) as con:
            while time.monotonic() < by and not cancelled:
                cancelled.extend(con.execute("SELECT pg_catalog.pg_cancel_backend(pid) FROM pg_catalog.pg_stat_activity "
                                             "WHERE usename = %s AND wait_event = 'PgSleep'", [world.reader]).fetchall())
                time.sleep(0.01)

    canceller = threading.Thread(target=cancels, daemon=True)
    with monkeypatch.context() as patched:
        patched.setattr(pg_projection, "column_facts_statement", asked)
        canceller.start()
        answer, error = _call(adapter, prefix, sql, lambda: sent.append(None))
    canceller.join(25)
    assert isinstance(error, QueryCancelled) and cancelled == [(True,)] and slowed and not sent, (answer, error, cancelled)
    assert _held(world) == [] and _run(world.dsn, "SELECT c::text FROM public.t_case") == [("19.9900",)]
    assert _call(adapter, prefix, PLANNED) == ([(1,)], None)


@pytest.mark.parametrize("local_only", [False, True], ids=["connected", "local-only"])
def test_a_source_the_statement_does_not_name_is_opened_for_no_name_the_first_plan_looks_up(worlds, local_only):
    """A column written with its table's name is spelled as a table no source has: DuckDB would look for one like it in every
    source, for its error's words, reading the catalogue of each. The first call of the adapter is a proof."""
    first, other = _world(worlds, "numeric(10, 2)"), _world(worlds, "numeric(10, 2)")
    adapter, prefix = _attached("federated writable", first.as_reader, other.as_reader, local_only=local_only)
    sent = _statements(_sent(adapter._con, lambda: prove(adapter, f"SELECT t_case.id FROM {prefix}t_case")))
    assert sum(_CATALOGUE_BATCH in statement for statement in sent) == 1, sent


@pytest.mark.parametrize("local_only", [False, True], ids=["connected", "local-only"])
@pytest.mark.parametrize(("sql", "changed"), [
    ("SELECT t_case.id FROM {t}", False), ("SELECT d FROM {t}", True), ("SELECT t_case.d FROM {t}", True),
    ("UPDATE {t} SET n = 5 WHERE t_case.d > 1", True)],
    ids=["the first call", "after a change", "after a change, by the table's name", "a write after a change"])
def test_a_source_whose_catalogue_is_locked_for_a_while_is_there_for_the_statement_after(worlds, monkeypatch, sql, changed,
                                                                                         local_only):
    """An index of it made anew, say. DuckDB reads that catalogue too for a statement on another source, as it makes its record
    of every one. It waits for it as the source has it: cut short, it would keep an empty record of the source, and find no
    table there from then on, nor list one. That source has no table of a name the statement reads, for which its catalogue
    would be asked, and waited for, before."""
    first = _world(worlds, "numeric(10, 2)", "ALTER TABLE public.t_case ADD n integer;\n")
    other = worlds("CREATE TABLE public.t_far (id integer); INSERT INTO public.t_far VALUES (7);\n")
    adapter, prefix = _attached("federated writable", first.as_reader, other.as_reader, local_only=local_only)
    if changed:
        assert len(adapter.execute(f"SELECT x.d, y.id FROM {prefix}t_case AS x CROSS JOIN fb.public.t_far AS y")) == 1
        _made(first, READABLE, "d", "19.99")
    done, read_anew, under_way = [], duckdb_module._read_anew, []
    monkeypatch.setattr(duckdb_module, "_read_anew", lambda *args: under_way.append(not done) or read_anew(*args))

    def ends(reindexing) -> None:
        done.append(None)
        reindexing.commit()

    with psycopg.connect(other.dsn) as reindexing:
        reindexing.execute("REINDEX TABLE pg_catalog.pg_attribute")
        timer = threading.Timer(1.5, ends, [reindexing])
        timer.start()
        started = time.monotonic()
        answer, error = _call(adapter, prefix, sql)
        took = time.monotonic() - started
        timer.join(5)
    assert under_way == [True] * changed, under_way  # the check with no lock held began while it was
    assert _outcome(lambda: adapter.execute("SELECT id FROM fb.public.t_far")) == ([(7,)], None)
    listed = {table for table, _, _ in adapter.list_columns()}
    assert {"fa.t_case", "fa.t_ids", "fb.t_far"} <= listed, listed
    assert error is None and len(answer) == 1 and took > 1, (answer, error, took)  # it did wait


@pytest.mark.parametrize("name", ["sales.csv", "a.json", "b.parquet", "http://x/y.csv", "h.db"])
@pytest.mark.parametrize("shape", SHAPES)
def test_a_table_named_as_a_file_is_read_and_written_with_a_column_written_with_its_name(worlds, name, shape):
    """DuckDB takes such a name, where no table has it alone, for a file's, which it may not look for."""
    world = worlds(f'CREATE TABLE public."{name}" (id integer, n integer); INSERT INTO public."{name}" VALUES (1, 2);\n')
    adapter, prefix = _attached(shape, world.as_reader)
    table = f'{prefix}"{name}"'
    assert _call(adapter, prefix, f'SELECT "{name}".id FROM {table}') == ([(1,)], None)
    assert prove(adapter, f'SELECT "{name}".id FROM {table}') is None
    assert _call(adapter, prefix, f'UPDATE {table} SET n = 3 WHERE "{name}".id = 1') == ([(1,)], None)
    assert _run(world.dsn, f'SELECT n FROM public."{name}"') == [(3,)]


def test_duckdbs_whole_record_is_read_once_each_source_waits_as_it_has_it(worlds):
    """A statement over a table with such a column has DuckDB list every source's record: where it holds none yet, it reads
    the catalogue of each, on a connection given the source's own wait for a lock first."""
    first, other = _world(worlds), _world(worlds, "numeric(10, 2)")
    adapter, prefix = _attached("federated writable", first.as_reader, other.as_reader)
    sent = _statements(_sent(adapter._con, lambda: _call(adapter, prefix, "SELECT id FROM {t}")))
    begun = [statement for statement in sent if statement.startswith("BEGIN")]
    assert sum(_CATALOGUE_BATCH in statement for statement in sent) == 2 and len(begun) >= 2, sent
    assert all("SET LOCAL lock_timeout" in statement for statement in begun), begun


# ---- DuckDB's optimiser ---------------------------------------------------------------------------------------------------

class _Logged:
    """A call's cursor, and every statement run on it."""

    def __init__(self, cursor, log: list[str]) -> None:
        self._cursor, self._log = cursor, log

    def execute(self, sql, *args):
        self._log.append(sql)
        return self._cursor.execute(sql, *args)

    def __getattr__(self, name: str):
        return getattr(self._cursor, name)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("ends", ["refused", "failed by DuckDB", "not planned by DuckDB"])
def test_nothing_but_a_first_plan_is_planned_with_duckdbs_optimiser_off(worlds, monkeypatch, ends, shape):
    """However the first plan ended in the check with no lock held, the call going on after it: the next transaction begins with
    the optimiser on."""
    world = _world(worlds, "numeric(10, 2)")
    adapter, prefix = _attached(shape, world.as_reader)
    sql = LEFT_OUT if ends == "failed by DuckDB" else LEFT_OUT.replace("0.5", "'0.5'")
    assert _call(adapter, prefix, sql) == ([(Decimal("19.99"),)], None)
    if ends != "not planned by DuckDB":
        _made(world, UNPLANNABLE, value="0")
    _made(world, "numeric(12, 4)", "d", "19.99")
    log, statement_cursor, plan, planned = [], duckdb_module.statement_cursor, duckdb_module.projected_scans, []

    @contextlib.contextmanager
    def logged(*args, **more):
        with statement_cursor(*args, **more) as cursor:
            yield _Logged(cursor, log)

    def plans(cursor, *more):
        planned.append(cursor.locks is None)
        if ends == "not planned by DuckDB" and planned[-1] and planned.count(True) == 1:
            raise duckdb.CatalogException("Catalog Error: of the source as it was for a moment")
        return plan(cursor, *more)

    monkeypatch.setattr(duckdb_module, "statement_cursor", logged)
    monkeypatch.setattr(duckdb_module, "projected_scans", plans)
    answer, error = _call(adapter, prefix, sql)
    if ends == "not planned by DuckDB":
        assert (answer, error) == ([(Decimal("19.9900"),)], None), error
    else:
        assert "holds no decimal of its precision" in str(error), (answer, error)
    assert True in planned  # the check with no lock held was made
    off, first, wrong = False, False, []
    for statement in log:
        if re.fullmatch(r"PRAGMA (dis|en)able_optimizer", statement):
            off = first = "disable" in statement
        elif off and first and statement.startswith("EXPLAIN (FORMAT JSON) "):
            first = False
        elif off and statement not in ("ROLLBACK", "BEGIN"):
            wrong.append(statement)
    assert not wrong, wrong


# ---- a statement DuckDB makes no first plan of -----------------------------------------------------------------------

# With its optimiser off DuckDB fails to plan a MERGE with a WHEN NOT MATCHED BY SOURCE, whatever it names.
BY_SOURCE = "MERGE INTO {t} AS w USING {o} AS s ON w.id = s.id + 1 WHEN NOT MATCHED BY SOURCE THEN UPDATE SET d = 1.2345"


@pytest.mark.parametrize("changed", [False, True], ids=["as recorded", "its digits changed since"])
@pytest.mark.parametrize("shape", SHAPES)
def test_a_merge_with_no_first_plan_is_sent_holding_what_it_reads_and_writes(worlds, monkeypatch, changed, shape):
    """The error ends the call's transaction, so the call begins again: it takes its locks, and compares the digits of what
    it writes, as for any other write."""
    world = _world(worlds, READABLE)
    adapter, prefix = _attached(shape, world.as_reader)
    assert _call(adapter, prefix, "SELECT d FROM {t}") == ([(Decimal("19.99"),)], None)
    if changed:
        _made(world, READABLE, "d")
    begun, failed, held = _begun_again(monkeypatch), _unbound(monkeypatch), []
    answer, error = _call(adapter, prefix, BY_SOURCE, lambda: held.append(_held(world)))
    assert error is None and answer in ([(1,)], [[1]]), (answer, error)
    assert [set(each) for each in held] == [{("t_case", "AccessShareLock"), ("t_ids", "AccessShareLock")}], held
    assert _run(world.dsn, "SELECT d FROM public.t_case") == [(Decimal("1.2345" if changed else "1.23"),)]
    assert begun == [False, *[True] * changed] and failed.count(False) == 2 + changed, (begun, failed)


@pytest.mark.parametrize(("then", "named"), [("AND w.c > 0.5 THEN UPDATE SET d = 1", 'column "c" of'), (
    "THEN UPDATE SET d = 1", "a column of")])
@pytest.mark.parametrize("read_again", [False, True], ids=["", "the record read again by another call meanwhile"])
@pytest.mark.parametrize("shape", SHAPES)
def test_a_merge_with_no_first_plan_is_refused_by_name_over_digits_made_such_since(
        worlds, monkeypatch, read_again, then, named, shape):
    """What its text names is asked at each check, so before DuckDB plans it as it runs over a record that has them."""
    world = _world(worlds, READABLE)
    adapter, prefix = _attached(shape, world.as_reader)
    assert _call(adapter, prefix, "SELECT d FROM {t}") == ([(Decimal("19.99"),)], None)
    give_back, planned, sent = call_locks._Locks.give_back, [], []

    def changes(self) -> None:
        give_back(self)
        _made(world, UNPLANNABLE, value="0")
        if read_again:
            adapter._con.execute("CALL pg_clear_cache()")

    monkeypatch.setattr(call_locks._Locks, "give_back", changes)
    scans = duckdb_module.projected_scans
    monkeypatch.setattr(duckdb_module, "projected_scans", lambda *of: planned.append(1) or scans(*of))
    merge = BY_SOURCE[:BY_SOURCE.index("THEN")] + then
    answer, error = _call(adapter, prefix, merge, lambda: sent.append(1))
    assert answer is None and isinstance(error, duckdb.PermissionException) and "t_case" in str(error), error
    assert "DuckDB holds no decimal of its precision" in str(error) and (named in str(error) or not read_again), error
    assert not sent and len(planned) == (1 if read_again else 2) and _held(world) == [], planned
    assert _run(world.dsn, "SELECT d FROM public.t_case") == [(Decimal("19.99"),)]


@pytest.mark.parametrize("shape", SHAPES)
def test_a_statement_after_a_merge_with_no_first_plan_has_its_own(worlds, shape):
    """It names a table that has a column of such digits, and not the column."""
    world = _world(worlds, READABLE, f"CREATE TABLE public.t_more (id integer, c {UNPLANNABLE}); INSERT INTO public.t_more VALUES (7, 0);")
    adapter, prefix = _attached(shape, world.as_reader)
    answer, error = _call(adapter, prefix, f"{BY_SOURCE}; SELECT id FROM {prefix}t_more")
    assert error is None and [tuple(row) for row in answer] == [(7,)], error
    assert _run(world.dsn, "SELECT d FROM public.t_case") == [(Decimal("1.23"),)]


@pytest.mark.parametrize("shape", SHAPES)
def test_a_merge_with_no_first_plan_after_another_statement_of_its_call_is_duckdbs_error_at_once(worlds, shape):
    """A call that has sent a statement does not begin again, and the error has undone that one."""
    world = _world(worlds, READABLE)
    adapter, prefix = _attached(shape, world.as_reader)
    answer, error = _call(adapter, prefix, f"UPDATE {{t}} SET d = 7; {BY_SOURCE}", timeout_s=10)
    assert answer is None and isinstance(error, duckdb.InternalException), error
    assert _run(world.dsn, "SELECT d FROM public.t_case") == [(Decimal("19.99"),)] and _held(world) == []


# ---- what a check that fails leaves to the call ----------------------------------------------------------------------

class _Failing(_Logged):
    """A call's cursor, and every statement run on it, the `nth` of those that are `sql` failing by `error`."""

    def __init__(self, cursor, log: list[str], sql: str, error: duckdb.Error, nth: int = 1) -> None:
        super().__init__(cursor, log)
        self._sql, self._error, self._left = sql, error, nth

    def execute(self, sql, *args):
        self._left -= sql == self._sql
        if sql == self._sql and not self._left:
            self._log.append("failed")
            raise self._error
        return super().execute(sql, *args)


def _fails(monkeypatch, *of) -> tuple[list[str], list]:
    """Every statement run on a call's cursor, and the cursor, in a list of its own."""
    log, cursors, statement_cursor = [], [], duckdb_module.statement_cursor

    @contextlib.contextmanager
    def failing(*args, **more):
        with statement_cursor(*args, **more) as cursor:
            cursors.append(cursor)
            yield _Failing(cursor, log, *of)

    monkeypatch.setattr(duckdb_module, "statement_cursor", failing)
    return log, cursors


@pytest.mark.parametrize(("sql", "answer", "optimiser", "shape"), [
    *(("SELECT d FROM {t}", [(Decimal("19.99"),)], "enable", shape) for shape in SHAPES),
    # A type's name goes with an ASOF JOIN's word, and what is left does not bind: the statement's text is asked instead.
    ("SELECT x.id FROM {o} x JOIN {o} y ON 'q' = 'q'::asof LEFT JOIN {o} z ON true", [(1,)], "disable", SHAPES[0])],
    ids=[*(f"planned first, {shape}" for shape in SHAPES), "with no first plan"])
def test_a_call_that_goes_on_after_its_record_was_not_read_begins_again_as_it_began(worlds, monkeypatch, sql, answer, optimiser, shape):
    """The record is read with the search path outside the source, and, where there is no first plan, with DuckDB's optimiser
    still off. Neither is set back where that fails."""
    adapter, prefix = _attached(shape, _world(worlds, more="CREATE TYPE public.asof AS ENUM ('q');").as_reader)
    log, cursors = _fails(monkeypatch, duckdb_module._RECORDED_DECIMALS, duckdb.IOException(
        "IO Error: Failed to execute query: ERROR:  canceling statement due to lock timeout"))
    path = "SELECT system.main.current_setting('search_path')"
    paths = []
    assert _call(adapter, prefix, sql, lambda: paths.extend(cursors[-1].execute(path).fetchall())) == (answer, None)
    i = log.index("failed")
    assert log[i - 1] == duckdb_module.OUTSIDE_THE_SOURCE and log[i + 1:i + 4] == ["ROLLBACK", "BEGIN", "PRAGMA enable_optimizer"]
    assert [each for each in log[:i] if each.endswith("_optimizer")][-1] == f"PRAGMA {optimiser}_optimizer"
    assert len(cursors) == 1 and paths == [("" if prefix else "src.public",)]


@pytest.mark.parametrize("nth", [2, 3], ids=["as the error is asked about", "as the call begins again"])
@pytest.mark.parametrize("shape", SHAPES)
def test_a_merge_is_not_sent_where_no_transaction_could_be_begun_for_it(worlds, monkeypatch, nth, shape):
    world = _world(worlds, READABLE)
    adapter, prefix = _attached(shape, world.as_reader)
    (log, _), sent = _fails(monkeypatch, "BEGIN", duckdb.TransactionException("TransactionContext Error: none is begun"), nth), []
    answer, error = _call(adapter, prefix, BY_SOURCE, lambda: sent.append(1))
    assert answer is None and isinstance(error, duckdb.TransactionException), (answer, error)
    assert log.count("BEGIN") == nth - 1 and log[-2:] == ["ROLLBACK", "failed"] and not sent, log
    assert _run(world.dsn, "SELECT d FROM public.t_case") == [(Decimal("19.99"),)] and _held(world) == []

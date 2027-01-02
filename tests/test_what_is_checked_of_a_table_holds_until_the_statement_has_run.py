"""What mnemiq checks of a PostgreSQL table, a view and their columns before it sends a statement through DuckDB holds
until the statement has run, and a read that waits for a migration reads the table the migration leaves.

A call takes ACCESS SHARE, the lock a read takes, on the relations its statement could read before its check reads the
source's catalogue, on its own connection, and holds it until it ends (`mnemiq.adapters.pg_locks`, `_Locks` in
`mnemiq.adapters.call_locks`). So a change to one of them waits for the call; or the call waits for the change, and gives
way to one that waits for it while it reads a table in parts, and checks and reads what the change left; or, where the
relation stays locked for as long as the call may wait, it is answered as the source not answering, nothing sent.

The cases run on the server MNEMIQ_TEST_PG_KEYS_DSN names, each on a database an ordinary role (`maker`) made, read by a
second role through the attach shapes of the other modules, on a table of one part and on one DuckDB reads in several.
Where a case changes what a table holds, what takes its place holds a column of the role's own type, whose cast raises,
so that a read of it through a cast fails the statement. Without the server they skip, or fail where
MNEMIQ_TEST_PG_KEYS_REQUIRED is 1 (`tests/pg_server.py`)."""

from __future__ import annotations

import contextlib
import re
import sqlite3
import threading
import time
import types
from decimal import Decimal
from pathlib import Path

import duckdb
import psycopg
import pytest

import mnemiq.adapters.duckdb as duckdb_module
from mnemiq.adapters import call_locks, pg_locks
from mnemiq.adapters.base import NoConnectionInTime, QueryTimedOut, SourceNotReached, SourceStoppedAnswering
from mnemiq.adapters.duckdb import DuckDBAdapter
from mnemiq.adapters.federated import FederatedAdapter, SourceSpec
from mnemiq.adapters.resolve import FEDERABLE
from mnemiq.execute.runner import StatementWithheld
from tests import duckdb_statement_forms as forms
from tests.pg_server import server_dsn
from tests.test_a_postgresql_source_is_sent_no_filter import SHAPES, _attached, _sent, _statements
from tests.test_a_postgresql_statement_is_decided_with_its_own_operators_and_casts import World

ONE_PART, IN_PARTS = 3, 60_000  # rows; the second some 3,300 pages, which DuckDB reads in four parts
RAN = "cast_fn ran"
TYPE = f"""
CREATE TYPE public.floatrange AS RANGE (subtype = float8);
CREATE FUNCTION public.cast_fn(v public.floatrange) RETURNS varchar LANGUAGE plpgsql AS $$ BEGIN
  RAISE EXCEPTION '{RAN}'; END $$;
CREATE CAST (public.floatrange AS varchar) WITH FUNCTION public.cast_fn(public.floatrange);
"""
READER = "GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO {reader};"


def _table(name: str, rows: int, columns: str = "id int, c inet, n int", values: str = "g, '10.0.0.1', g") -> str:
    fill = " WITH (fillfactor = 10)" if rows == IN_PARTS else ""
    return (f"CREATE TABLE public.{name} ({columns}){fill}; INSERT INTO public.{name} SELECT {values} "
            f"FROM generate_series(1, {rows}) g; ANALYZE public.{name};\n")


def _other(name: str, rows: int) -> str:
    return _table(name, rows, "id int, c public.floatrange, n int", "g, public.floatrange(g, g + 1), g")


@pytest.fixture
def worlds():
    made: list[World] = []

    def make(ddl: str = "", by_superuser: str = "") -> World:
        world = World(server_dsn(), TYPE + ddl)
        made.append(world)
        world.by_superuser = lambda sql: _run(world.dsn, sql.replace("{reader}", f'"{world.reader}"').replace(
            "{maker}", f'"{world.maker}"'))
        world.by_superuser(READER + by_superuser)
        return world

    yield make
    for world in made:
        world.drop()


def _run(dsn: str, sql: str):
    with psycopg.connect(dsn, autocommit=True) as con:
        cursor = con.execute(sql)
        return cursor.fetchall() if cursor.description else None


class _Change:
    """`sql` sent as `dsn`'s role on a thread of its own, once: when it was sent, and when it was done."""

    def __init__(self, dsn: str, sql: str) -> None:
        self.dsn, self.sql, self.error, self.sent, self.done = dsn, sql, None, None, None
        self.thread = threading.Thread(target=self._go, daemon=True)

    def _go(self) -> None:
        try:
            with psycopg.connect(self.dsn, autocommit=True) as con:
                self.sent = time.monotonic()
                con.execute(self.sql)
                self.done = time.monotonic()
        except psycopg.Error as exc:
            self.error = exc

    def start(self) -> None:
        if self.thread.ident is None:  # a statement sent again runs its `before_send` again
            self.thread.start()

    def ended_within(self, seconds: float) -> bool:
        self.thread.join(seconds)
        return not self.thread.is_alive()


def _waits_for_a_lock(world: World) -> bool:
    return bool(_run(world.dsn, "SELECT 1 FROM pg_locks AS l JOIN pg_stat_activity AS a USING (pid) WHERE NOT l.granted "
                                f"AND a.usename = '{world.maker}'"))


def _once_waiting(world: World, change: _Change) -> None:
    """Send `change` and go on once it waits for a lock, or is done."""
    change.start()
    until = time.monotonic() + 5
    while time.monotonic() < until and change.thread.is_alive() and not _waits_for_a_lock(world):
        time.sleep(0.002)


def _held(world: World) -> list[tuple]:
    """The locks the reading role's sessions hold on the world's own relations."""
    return _run(world.dsn, "SELECT c.relname, l.mode FROM pg_locks AS l JOIN pg_stat_activity AS a USING (pid) JOIN "
                           f"pg_class AS c ON c.oid = l.relation WHERE a.usename = '{world.reader}' AND c.oid >= 16384")


def _outcome(run) -> tuple[object, BaseException | None]:
    try:
        return run(), None
    except Exception as exc:  # noqa: BLE001 -- each outcome is asserted on by the case
        return None, exc


def _read(adapter, prefix: str, sql: str, before_send=None, timeout_s: float | None = 20):
    """The rows of `sql`, `{p}` in it what a table is named with, and what it raised."""
    return _outcome(lambda: [tuple(row.values()) for row in adapter.execute_arrow(
        sql.replace("{p}", prefix), timeout_s=timeout_s, before_send=before_send).to_pylist()])


def test_the_ci_job_with_a_postgresql_server_runs_this_module():
    workflow = (Path(__file__).resolve().parents[1] / ".github/workflows/postgres-keys.yml").read_text()
    assert f"tests/{Path(__file__).name}" in workflow


# ---- a change once the statement is checked --------------------------------------------------------------------------

ONE_SCAN = "SELECT count(id), count(c) FROM {p}t_case"
TWO_SCANS = "SELECT count(a.id), count(a.c) FROM {p}t_case AS a JOIN {p}t_case AS b ON a.id = b.id"
SWAP = "ALTER TABLE public.t_case RENAME TO was; ALTER TABLE public.t_other RENAME TO t_case"
# Each change, and whether what it changes is a view of the table.
CHANGES = {
    "renamed away, another renamed to it": SWAP,
    "its column renamed away, another renamed to it":
        "ALTER TABLE public.t_case RENAME COLUMN c TO e; ALTER TABLE public.t_case RENAME COLUMN d TO c",
    "its column given another type":
        "ALTER TABLE public.t_case ALTER COLUMN c TYPE public.floatrange USING public.floatrange(id, id + 1)",
    "dropped and made again": "DROP TABLE public.t_case; {made_again}",
    "dropped and a view made in its place": "DROP TABLE public.t_case; CREATE VIEW public.t_case AS SELECT * FROM public.t_other",
    "a view, dropped and made again": "DROP VIEW public.t_case; CREATE VIEW public.t_case AS SELECT * FROM public.t_other",
}


def _changed_world(worlds, change: str, rows: int) -> tuple[World, str]:
    columns, values = "id int, c inet, n int, d public.floatrange", "g, '10.0.0.1', g, public.floatrange(g, g + 1)"
    if change.startswith("a view"):
        made = _table("t_base", rows) + "CREATE VIEW public.t_case AS SELECT id, c FROM public.t_base;\n"
    else:
        made = _table("t_case", rows, columns, values)
    world = worlds(made + _other("t_other", rows))
    grant = f'GRANT SELECT ON public.t_case TO "{world.reader}"'
    sql = CHANGES[change].replace("{made_again}", _other("t_case", rows))
    return world, f"BEGIN; {sql}; {grant}; COMMIT"


def _is_read_as_checked_or_refused(answer, error, rows: int) -> None:
    """The rows as they were checked, all of them, or the check's refusal of what the change put in their place: never
    a read of that, and never a table without its rows."""
    assert RAN not in str(error), error
    if error is not None:
        assert isinstance(error, duckdb.PermissionException) and '"t_case"' in str(error), error
    else:
        assert answer == [(rows, rows)]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize(("rows", "sql"), [(ONE_PART, ONE_SCAN), (IN_PARTS, ONE_SCAN), (IN_PARTS, TWO_SCANS)],
                         ids=["one part", "several parts", "several parts, scanned twice"])
@pytest.mark.parametrize("change", list(CHANGES))
def test_a_table_changed_once_a_statement_is_checked_is_read_as_it_was_checked_or_the_statement_is_checked_again(
        worlds, change, rows, sql, shape):
    world, statement = _changed_world(worlds, change, rows)
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    changing = _Change(world.as_maker, statement)
    started = time.monotonic()
    answer, error = _read(adapter, prefix, sql, lambda: _once_waiting(world, changing))
    took = time.monotonic() - started
    _is_read_as_checked_or_refused(answer, error, rows)
    assert took < 8, f"the read took {took:.2f}s"
    assert changing.ended_within(5) and changing.error is None, changing.error  # the change went through, after or before
    assert _held(world) == []


@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
@pytest.mark.parametrize("change", ["renamed away, another renamed to it", "its column given another type",
                                    "dropped and made again"])
def test_a_table_changed_while_a_statement_reads_its_parts_is_read_whole_as_it_was_checked_or_checked_again(
        worlds, change, shape):
    """The change comes once the source shows a COPY of the table, among the parts of two scans of it: the read is made
    again, up to ten times, where it was over before one was seen."""
    world, statement = _changed_world(worlds, change, IN_PARTS)
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    changing, seen, over = _Change(world.as_maker, statement), [], threading.Event()
    reading = (f"SELECT 1 FROM pg_stat_activity WHERE usename = '{world.reader}' AND state = 'active' "
               "AND query LIKE 'COPY%\"t_case\" WHERE ctid BETWEEN%'")

    def watch(con) -> None:
        while not seen and not over.is_set():
            seen.extend(con.execute(reading).fetchall())
        if seen:
            changing.start()

    with psycopg.connect(world.dsn, autocommit=True) as con:
        watching = threading.Thread(target=watch, args=(con,), daemon=True)
        watching.start()
        for _ in range(10):
            answer, error = _read(adapter, prefix, TWO_SCANS)
            _is_read_as_checked_or_refused(answer, error, IN_PARTS)
            if seen:
                break
        over.set()
        watching.join(10)
    assert seen, "the change came once a part was being read"
    assert changing.ended_within(5) and changing.error is None, changing.error


# ---- the locks, and a change that waits for the call -----------------------------------------------------------------

DEFAULT = "ALTER TABLE public.{t} ALTER COLUMN n SET DEFAULT 1"  # ACCESS EXCLUSIVE, and nothing a read of it shows


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("sql", [
    ONE_SCAN, "SELECT count(*) FROM {p}t_case", TWO_SCANS,
    "SELECT count(a.c), count(b.c) FROM {p}t_small AS b JOIN {p}t_case AS a USING (id)",
    "SELECT id FROM {p}t_small UNION ALL SELECT id FROM {p}t_case WHERE id < 0"],
    ids=["one table", "no column", "one table twice", "two tables", "a filter that keeps nothing"])
def test_a_read_in_parts_ends_soon_and_holds_nothing_where_a_change_waits_for_it(worlds, sql, shape):
    """A change to the table asks for its lock once the statement is checked, and waits for the call, which holds one;
    DuckDB reads the table's parts on connections of its own, which would wait behind the change. The read answers,
    whole, well within its limit, and the change goes through."""
    world = worlds(_table("t_case", IN_PARTS) + _table("t_small", ONE_PART))
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    alone, _ = _read(adapter, prefix, sql)
    changing = _Change(world.as_maker, DEFAULT.format(t="t_case"))
    started = time.monotonic()
    answer, error = _read(adapter, prefix, sql, lambda: _once_waiting(world, changing))
    took = time.monotonic() - started
    assert error is None and sorted(answer) == sorted(alone), error
    assert took < 5, f"the read took {took:.2f}s"
    assert changing.ended_within(2) and changing.error is None
    assert _held(world) == []


@pytest.mark.parametrize("shape", ["single read-only", "federated read-only"])
def test_reads_answer_while_changes_to_the_table_never_stop(worlds, shape):
    world = worlds(_table("t_case", IN_PARTS))
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    stop, changes = threading.Event(), [0]

    def change() -> None:
        with psycopg.connect(world.as_maker, autocommit=True) as con:
            while not stop.is_set():
                con.execute(DEFAULT.format(t="t_case"))
                changes[0] += 1

    changing = threading.Thread(target=change, daemon=True)
    changing.start()
    try:
        for sql in (ONE_SCAN, TWO_SCANS) * 2:
            started = time.monotonic()
            answer, error = _read(adapter, prefix, sql)
            assert error is None and answer == [(IN_PARTS, IN_PARTS)], error
            assert time.monotonic() - started < 5
    finally:
        stop.set()
        changing.join(10)
    assert changes[0] > 4


def test_a_read_that_gave_way_reads_every_part_on_its_own_connection_and_the_next_in_parts_again(worlds):
    world = worlds(_table("t_case", IN_PARTS))
    adapter, prefix = _attached("single read-only", world.as_reader, statement_timeout_s=10)
    adapter._con.execute("SET GLOBAL threads = 4")
    changing = _Change(world.as_maker, DEFAULT.format(t="t_case"))
    sent = _statements(_sent(adapter._con, lambda: _read(adapter, prefix, ONE_SCAN,
                                                         lambda: _once_waiting(world, changing))))
    copies = [statement for statement in sent if statement.startswith("COPY") and '"public"."t_case"' in statement]
    assert "ctid BETWEEN" in copies[0] and "ctid" not in copies[-1], copies
    again = _statements(_sent(adapter._con, lambda: _read(adapter, prefix, ONE_SCAN)))
    parts = [statement for statement in again if "ctid BETWEEN" in statement]
    assert len(parts) >= 3, again


@pytest.mark.parametrize("sql", ["UPDATE {p}t_small SET n = (SELECT count(c) FROM {p}t_case)",
                                 "INSERT INTO {p}t_small SELECT id, c, n FROM {p}t_case WHERE id < 3",
                                 "DELETE FROM {p}t_small WHERE id IN (SELECT id FROM {p}t_case)"])
@pytest.mark.parametrize("changed", ["t_case", "t_small"])
@pytest.mark.parametrize("shape", ["single writable", "federated writable"])
def test_a_write_is_applied_whole_where_a_change_to_a_table_it_reads_or_writes_waits_for_it(worlds, sql, changed, shape):
    world = worlds(_table("t_case", IN_PARTS) + _table("t_small", ONE_PART))
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    write = adapter.execute if not prefix else lambda text, **kw: adapter.execute_write(text, ["fa"], **kw)
    changing = _Change(world.as_maker, DEFAULT.format(t=changed))
    started = time.monotonic()
    rows, error = _outcome(lambda: write(sql.replace("{p}", prefix), before_send=lambda: _once_waiting(world, changing)))
    assert error is None and rows[0][0] in (2, 3), error
    assert time.monotonic() - started < 5
    assert changing.ended_within(2) and changing.error is None and _held(world) == []


# Writes of `t_case` that read no column of it, or none that shows where: what each is, and the rows it writes.
WRITES_IT = {
    "an INSERT of values": ("INSERT INTO {p}t_case VALUES (9, 1.25)", 1),
    "an INSERT of what another table's columns give": ("INSERT INTO {p}t_case SELECT id + 10, 1.25 FROM {p}u", 3),
    "an INSERT of what another table's rows give": ("INSERT INTO {p}t_case SELECT 9, 1.25 FROM {p}u LIMIT 1", 1),
    "an upsert": ("INSERT INTO {p}t_case VALUES (1, 1.25) ON CONFLICT (id) DO UPDATE SET n = excluded.n", 1),
    "an UPDATE of every row": ("UPDATE {p}t_case SET n = 1.25", 3)}
OWN_DIGITS = _table("t_case", 3, "id int PRIMARY KEY, n numeric(10, 2)", "g, g") + _table("u", 3)


@pytest.mark.parametrize("granted", ["", "REVOKE ALL ON public.t_case FROM {reader}; GRANT INSERT ON public.t_case TO {reader};"],
                         ids=["may read it", "may insert alone"])
@pytest.mark.parametrize("shape", ["single writable", "federated writable"])
@pytest.mark.parametrize("write", list(WRITES_IT))
def test_a_table_a_write_writes_is_held_from_its_check_until_it_is_written(worlds, write, shape, granted):
    """A change of its column's type, sent once the write is checked, waits for the write to end: the values are of the type
    DuckDB made them by."""
    sql, rows = WRITES_IT[write]
    if granted and not write.startswith("an INSERT"):
        pytest.skip("a role that may insert alone makes no other")
    world = worlds(OWN_DIGITS, granted)
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    for known in (False, True):  # which relation it is, so that it is locked before the call's snapshot
        _run(world.as_maker, "ALTER TABLE public.t_case ALTER COLUMN n TYPE numeric(10, 2); DELETE FROM public.t_case WHERE id > 3")
        change, held = _Change(world.as_maker, "ALTER TABLE public.t_case ALTER COLUMN n TYPE numeric(12, 4)"), []

        def before_send(change=change, held=held) -> None:
            held.append(_held(world))
            _once_waiting(world, change)

        answers = []
        sent = _statements(_sent(adapter._con, lambda: answers.append(_write(adapter, prefix, sql.format(p=prefix), before_send))))
        assert answers == [([(rows,)], None)]
        if known and not granted:
            assert not any("held(oid, kind, file, now)" in statement for statement in sent), "nothing to be compared"
        assert [mode for name, mode in held[0] if name == "t_case"] == ["AccessShareLock"], held
        assert change.ended_within(5) and change.error is None
        assert _run(world.as_maker, "SELECT count(*) FROM public.t_case WHERE n = 1.25 AND n::text = '1.2500'") == [(rows,)]
        assert _held(world) == []


@pytest.mark.parametrize("shape", ["single writable", "federated writable"])
@pytest.mark.parametrize("write", ["an INSERT of values", "an INSERT of what another table's rows give"])
def test_a_written_tables_column_changed_between_the_check_and_its_lock_is_checked_again(worlds, monkeypatch, write, shape):
    """A write of a role that may insert alone reads what the table is before it locks it."""
    world = worlds(OWN_DIGITS, "REVOKE ALL ON public.t_case FROM {reader}; GRANT INSERT ON public.t_case TO {reader};")
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    assert _write(adapter, prefix, f"INSERT INTO {prefix}t_case VALUES (8, 1.25)") == ([(1,)], None)
    lock_later, changed = duckdb_module._Locks._lock_later, []

    def between(self, cursor, catalog, missing) -> None:
        if not changed and ("public", "t_case") in missing:
            changed.append(_run(world.as_maker, "ALTER TABLE public.t_case ALTER COLUMN n TYPE numeric(12, 4)"))
        lock_later(self, cursor, catalog, missing)

    monkeypatch.setattr(duckdb_module._Locks, "_lock_later", between)
    assert _write(adapter, prefix, WRITES_IT[write][0].format(p=prefix).replace("1.25", "1.2345")) == ([(1,)], None) and changed
    assert _run(world.as_maker, "SELECT n::text FROM public.t_case WHERE id = 9") == [("1.2345",)] and _held(world) == []


@pytest.mark.parametrize("shape", ["single writable", "federated writable"])
@pytest.mark.parametrize("refuses", ["the comparison, once", "every lock"])
def test_a_written_table_is_held_unless_the_source_keeps_refusing_what_that_takes(worlds, monkeypatch, caplog, refuses, shape):
    """The comparison fails where a column went since the facts were read, as it does for a role that may not ask it; the
    call begins again and holds the table. Where it cannot be locked, it is checked and written all the same."""
    world = worlds(_table("t_case", 3, "id int PRIMARY KEY, n numeric(10, 2), spare int", "g, g, g"),
                   "REVOKE ALL ON public.t_case FROM {reader}; GRANT INSERT ON public.t_case TO {reader};")
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    write, lock_later, asked, held = f"INSERT INTO {prefix}t_case (id, n) VALUES ({{}}, {{}})", duckdb_module._Locks._lock_later, [], []
    assert _write(adapter, prefix, write.format(8, 1.25)) == ([(1,)], None)

    def between(self, cursor, catalog, missing) -> None:
        asked.append(catalog)
        if refuses == "every lock":
            raise call_locks._not_read("the tables it reads could not be held on the source while it runs")
        if len(asked) == 1:
            _run(world.as_maker, "ALTER TABLE public.t_case DROP COLUMN spare")
        lock_later(self, cursor, catalog, missing)

    monkeypatch.setattr(duckdb_module._Locks, "_lock_later", between)
    if refuses == "every lock":
        _run(world.as_maker, "ALTER TABLE public.t_case ALTER COLUMN n TYPE numeric(12, 4)")
    assert _write(adapter, prefix, write.format(9, 1.2345 if refuses == "every lock" else 1.25),
                  lambda: held.extend(_held(world))) == ([(1,)], None) and asked
    assert (("t_case", "AccessShareLock") in held) is (refuses == "the comparison, once"), held
    assert [r.levelname for r in caplog.records if "did not let the table" in r.getMessage()] == (
        ["WARNING"] if refuses == "every lock" else [])
    assert _run(world.as_maker, "SELECT n::text FROM public.t_case WHERE id = 9") == [
        ("1.2345" if refuses == "every lock" else "1.25",)]


@pytest.mark.parametrize("shape", ["single writable", "federated writable"])
@pytest.mark.parametrize("read_before", [True, False])
def test_a_write_that_waits_for_a_migration_of_the_table_it_writes_is_stored_by_the_type_that_leaves(worlds, shape, read_before):
    world = worlds(OWN_DIGITS)
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=20)
    if read_before:
        assert _read(adapter, prefix, "SELECT count(n) FROM {p}t_case") == ([(3,)], None)
    with _migrating(world, "ALTER TABLE public.t_case ALTER COLUMN n TYPE numeric(12, 4)"):
        assert _write(adapter, prefix, f"INSERT INTO {prefix}t_case VALUES (9, 1.2345)") == ([(1,)], None)
    assert _run(world.as_maker, "SELECT n::text FROM public.t_case WHERE id = 9") == [("1.2345",)] and _held(world) == []


@pytest.mark.parametrize("read_before", [True, False])
def test_what_is_read_in_one_source_is_not_looked_for_in_another_that_is_only_written(worlds, read_before):
    """The source written has a second table of the name of the one read, in a schema the role may not use."""
    one, other = worlds(_table("t_case", 3, "id int, n int", "g, g")), worlds(
        OWN_DIGITS, "CREATE SCHEMA kept; CREATE TABLE kept.t_case (id int, n int);")
    adapter = FederatedAdapter([SourceSpec(id=catalog, kind="postgres", target=world.as_reader, catalog=catalog, schema="public")
                                for catalog, world in (("fa", one), ("fb", other))], read_only=False, statement_timeout_s=10)
    if read_before:
        assert _read(adapter, "", "SELECT count(n) FROM fb.public.t_case") == ([(3,)], None)
    sql = "INSERT INTO fb.public.t_case SELECT id + 10, n FROM fa.public.t_case"
    assert _write(adapter, "fb.public.", sql) == ([(3,)], None)
    assert _run(other.as_maker, "SELECT count(*) FROM public.t_case WHERE id > 10") == [(3,)]


@pytest.mark.parametrize("shape", ["single writable", "federated writable"])
@pytest.mark.parametrize("let_by", [
    "SELECT g.l FROM {p}g AS g", "SELECT g.held[1].no AS n FROM {p}g AS g", "INSERT INTO {p}k (id, l) SELECT g.id, NULL FROM {p}g AS g"],
    ids=["a type read", "a composite's field read", "a type written"])
def test_a_table_no_scan_shows_is_held_where_a_column_is_let_by_whose_record_duckdb_always_makes_otherwise(worlds, let_by, shape):
    """The first statement finds the record behind twice, and the second knows it for the one DuckDB makes of the type; by
    either road what the statement reads is accounted for before it is sent, `u` with it, which DuckDB leaves out of the
    plan."""
    world = worlds("CREATE TYPE public.v AS (no int, v int2vector); CREATE TABLE public.g (id int, l line, held public.v[]);"
                   "INSERT INTO public.g VALUES (1, '{1,2,3}', ARRAY[ROW(7, '1')::public.v]); CREATE TABLE public.k (id int, l line);"
                   + _table("u", 3))
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=20)
    sql = f"{let_by} LEFT JOIN (SELECT DISTINCT id FROM {{p}}u) AS u ON u.id = g.id".replace("{p}", prefix)
    lock = duckdb_module._catalogue_lock(adapter._con)
    for known in (0, 1):
        held, before = [], set(lock.as_new)
        answer, error = _run_form(adapter, prefix, sql, lambda held=held: held.extend(_held(world)))
        assert error is None and answer and lock.as_new and (lock.as_new == before) is bool(known), (answer, error)
        assert ("u", "AccessShareLock") in held, held


# ---- a read that waits for a migration -------------------------------------------------------------------------------

@contextlib.contextmanager
def _migrating(world: World, sql: str, seconds: float = 0.7):
    """`sql` run by the tables' owner in a transaction committed `seconds` from now."""
    with psycopg.connect(world.as_maker) as con:
        con.execute(sql)
        timer = threading.Timer(seconds, con.commit)
        timer.start()
        try:
            yield
        finally:
            timer.join()


COLUMNS_ALONE = ("REVOKE ALL ON public.{t} FROM {reader}; GRANT SELECT (id, c, ctid) ON public.{t} TO {reader};")
REWRITTEN = "ALTER TABLE public.{t} ALTER COLUMN n TYPE bigint"
PARTITIONED = ("CREATE TABLE public.t_case (id int, c inet, n int) PARTITION BY RANGE (id); CREATE SCHEMA closed; "
               "CREATE TABLE closed.p_one PARTITION OF public.t_case FOR VALUES FROM (0) TO (3); "
               "CREATE TABLE public.p_two PARTITION OF public.t_case FOR VALUES FROM (3) TO (100); "
               "INSERT INTO public.t_case SELECT g, '10.0.0.1', g FROM generate_series(1, 3) g; ")
INHERITED = ("CREATE TABLE public.t_case (id int, c inet, n int); INSERT INTO public.t_case VALUES (1, '10.0.0.1', 1); "
             "CREATE SCHEMA closed; CREATE TABLE closed.k_one () INHERITS (public.t_case); "
             "INSERT INTO closed.k_one VALUES (2, '10.0.0.1', 2); CREATE TABLE public.k_two () INHERITS (public.t_case); "
             "INSERT INTO public.k_two VALUES (3, '10.0.0.1', 3); ")
CLOSED = "REVOKE ALL ON SCHEMA closed FROM {reader}; REVOKE ALL ON ALL TABLES IN SCHEMA closed FROM {reader};"
# A TRUNCATE and the rows again: a rewrite one child can have on its own.
ONE_CHILD = "TRUNCATE closed.{k}; INSERT INTO closed.{k} VALUES (2, '10.0.0.1', 2){more}"
OVER = "CREATE VIEW public.t_case AS SELECT id, c FROM public.t_base; "
OVER_ALONE = "REVOKE ALL ON public.t_case FROM {reader}; GRANT SELECT (id, c) ON public.t_case TO {reader};"
# What is read as `t_case`, three rows each: what makes it, what a superuser grants of it, and the migration.
MIGRATED = {
    "a table": (_table("t_case", 3), "", REWRITTEN.format(t="t_case")),
    "a view of a table": (_table("t_base", 3) + "CREATE VIEW public.t_case AS SELECT id, c FROM public.t_base;", "",
                          REWRITTEN.format(t="t_base")),
    "a view of a table in a schema the role may not use": (
        "CREATE SCHEMA closed; CREATE TABLE closed.t_base (id int, c inet, n int); INSERT INTO closed.t_base SELECT g, "
        "'10.0.0.1', g FROM generate_series(1, 3) g; CREATE VIEW public.t_case AS SELECT id, c FROM closed.t_base;",
        CLOSED, "ALTER TABLE closed.t_base ALTER COLUMN n TYPE bigint"),
    "a partitioned table": (PARTITIONED, CLOSED, REWRITTEN.format(t="t_case")),
    "one partition of a table": (PARTITIONED, CLOSED, ONE_CHILD.format(k="p_one", more=", (1, '10.0.0.1', 1)")),
    "an inheritance parent": (INHERITED, CLOSED, REWRITTEN.format(t="t_case")),
    "one child of a table": (INHERITED, CLOSED, ONE_CHILD.format(k="k_one", more="")),
    "a table granted by columns": (_table("t_case", 3), COLUMNS_ALONE.format(t="t_case", reader="{reader}"),
                                   REWRITTEN.format(t="t_case")),
    "a materialized view": (_table("t_base", 3) + "CREATE MATERIALIZED VIEW public.t_case AS SELECT id, c FROM "
                            "public.t_base; GRANT SELECT ON public.t_case TO PUBLIC;", "",
                            "REFRESH MATERIALIZED VIEW public.t_case"),
    "a view whose owner was granted columns": (
        _table("t_base", 3) + "CREATE VIEW public.t_case AS SELECT id, c FROM public.t_base;",
        "CREATE ROLE {maker}_v; GRANT USAGE ON SCHEMA public TO {maker}_v; GRANT SELECT (id, c) ON public.t_base TO "
        "{maker}_v; ALTER VIEW public.t_case OWNER TO {maker}_v;", REWRITTEN.format(t="t_base")),
    "a partitioned table granted by columns": (PARTITIONED, CLOSED + COLUMNS_ALONE.format(t="t_case", reader="{reader}"),
                                               REWRITTEN.format(t="t_case")),
    "one partition of a table granted by columns": (
        PARTITIONED, CLOSED + COLUMNS_ALONE.format(t="t_case", reader="{reader}"),
        ONE_CHILD.format(k="p_one", more=", (1, '10.0.0.1', 1)")),
    "one child of a table granted by columns": (INHERITED, CLOSED + COLUMNS_ALONE.format(t="t_case", reader="{reader}"),
                                                ONE_CHILD.format(k="k_one", more="")),
    "a view of a partitioned table": (PARTITIONED.replace("t_case", "t_base") + OVER, CLOSED,
                                      ONE_CHILD.format(k="p_one", more=", (1, '10.0.0.1', 1)")),
    "a view of a parent": (INHERITED.replace("t_case", "t_base") + OVER, CLOSED, ONE_CHILD.format(k="k_one", more="")),
    "a view granted by columns of a partitioned table": (
        PARTITIONED.replace("t_case", "t_base") + OVER, CLOSED + OVER_ALONE,
        ONE_CHILD.format(k="p_one", more=", (1, '10.0.0.1', 1)")),
    "a view granted by columns of a parent": (
        INHERITED.replace("t_case", "t_base") + OVER, CLOSED + OVER_ALONE, ONE_CHILD.format(k="k_one", more="")),
    "a view granted by columns of a view of a partitioned table": (
        PARTITIONED.replace("t_case", "t_base") + OVER.replace("t_case", "v") + OVER.replace("t_base", "v"),
        CLOSED + OVER_ALONE, "ALTER TABLE public.t_base ALTER COLUMN n TYPE bigint"),
}


@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
@pytest.mark.parametrize("kind", list(MIGRATED))
def test_a_read_that_waits_for_a_migration_reads_the_table_it_leaves_with_every_row(worlds, kind, shape):
    """A migration rewriting the table, or what it is made of, is under way as the read comes, and commits: the read
    waits for it and answers every row, as the next read does; the first read of the adapter, one after others, and one
    DuckDB reads the source's catalogue again for."""
    made, granted, migration = MIGRATED[kind]
    world = worlds(made, "")
    owner = f'"{world.maker}_v"'
    try:
        world.by_superuser((READER + granted).replace("{maker}_v", owner))
        adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
        for read in ("first", "second", "after the catalogue is read again"):
            if read.startswith("after"):
                adapter.execute("CALL pg_clear_cache()")
            with _migrating(world, migration):
                started = time.monotonic()
                answer, error = _read(adapter, prefix, "SELECT id, c FROM {p}t_case ORDER BY id")
                took = time.monotonic() - started
            assert error is None and answer == [(i, "10.0.0.1/32") for i in (1, 2, 3)], (read, answer, error)
            assert 0.4 < took < 5, f"the {read} read took {took:.2f}s"
        assert _held(world) == []
    finally:
        if "{maker}_v" in granted:
            world.by_superuser(f"DROP OWNED BY {owner} CASCADE; DROP ROLE {owner}")


@contextlib.contextmanager
def _one_after_another(world: World, *steps: str):
    """A migration of `steps`, each a transaction of its own, the next sent while the read waits for the one before: so
    it goes first once the read, let in by that one's commit, gives its locks back. Yields the errors of the steps."""
    errors: list[BaseException] = []
    over = threading.Event()

    def until(true) -> None:
        ends = time.monotonic() + 10
        while not over.is_set() and time.monotonic() < ends and not true():
            time.sleep(0.005)

    def waits(whose: str) -> bool:
        return bool(_run(world.dsn, "SELECT 1 FROM pg_locks AS l JOIN pg_stat_activity AS a USING (pid) WHERE NOT "
                                    f"l.granted AND {whose}"))

    def migrate() -> None:
        sent: threading.Thread | None = None
        con = first
        for step in (*steps[1:], None):
            until(lambda: waits(f"a.usename = '{world.reader}'"))
            if step is not None:
                following = psycopg.connect(world.as_maker)
                sent = threading.Thread(target=lambda con=following, step=step: errors.extend(
                    error for _, error in [_outcome(lambda: con.execute(step))] if error is not None), daemon=True)
                sent.start()
                until(lambda pid=following.info.backend_pid: waits(f"pid = {pid}"))
            con.commit()
            con.close()
            if step is not None:
                sent.join(10)
                con = following

    first = psycopg.connect(world.as_maker)
    first.execute(steps[0])
    migration = threading.Thread(target=migrate, daemon=True)
    migration.start()
    try:
        yield errors
    finally:
        over.set()
        migration.join(20)
        assert not migration.is_alive()


# Migrations a script sends with no transaction around them, so each step is one.
STEPS = {
    "two of one column": ("n TYPE bigint", "n TYPE numeric(9, 2)"),
    "two of two columns": ("n TYPE bigint", "id TYPE bigint"),
    "three": ("n TYPE bigint", "n TYPE numeric(9, 2)", "n TYPE int"),
    "changed and changed back": ("n TYPE bigint", "n TYPE int", "n TYPE bigint", "n TYPE int"),
}


@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
@pytest.mark.parametrize("steps", list(STEPS))
def test_a_read_that_waits_for_each_step_of_a_migration_reads_the_table_the_last_leaves(worlds, steps, shape):
    """Each step commits before the next is let in, and the read between them: DuckDB's record is behind once more after
    it was read again, for as often as the source is changed, and the read waits on."""
    world = worlds(_table("t_case", 3))
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=20)
    sql = "SELECT count(id), count(c), count(n) FROM {p}t_case"
    assert _read(adapter, prefix, sql) == ([(3, 3, 3)], None)
    with _one_after_another(world, *(f"ALTER TABLE public.t_case ALTER COLUMN {step}" for step in STEPS[steps])) as errors:
        assert _read(adapter, prefix, sql) == ([(3, 3, 3)], None)
    assert not errors and _held(world) == []


@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
def test_a_read_that_waits_for_a_numerics_digits_to_change_gives_its_values_as_they_are_then(worlds, shape):
    """A numeric's bytes do not say where its point is, and DuckDB's record of the column is of the digits before."""
    world = worlds("CREATE TABLE public.t_case (m numeric(4,1), l numeric(4,1)[]); INSERT INTO public.t_case VALUES (1.5, '{1.5}');")
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    sql = "SELECT CAST(m AS VARCHAR), CAST(l AS VARCHAR) FROM {p}t_case"
    assert _read(adapter, prefix, sql) == ([("1.5", "[1.5]")], None)
    with _migrating(world, "ALTER TABLE public.t_case ALTER m TYPE numeric(12,6), ALTER l TYPE numeric(12,6)[]; "
                           "UPDATE public.t_case SET m = 2.123456, l = '{2.123456}'"):
        started = time.monotonic()
        assert _read(adapter, prefix, sql) == ([("2.123456", "[2.123456]")], None)
        assert time.monotonic() - started > 0.4, "it waited for the change"
    assert _held(world) == []


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize(("before", "after", "answer"), [
    ("numeric(10,2)", "numeric(10,4)", "1.2345"), ("numeric(10,4)", "numeric(10,2)", "1.23"),
    ("numeric(10,2)", "numeric", "1.2345")])
def test_a_read_of_a_foreign_table_waiting_for_a_numerics_digits_gives_its_values_as_they_are_then(
        worlds, before, after, answer, shape):
    """Its rows are not on the source, so what tells of the change is the column alone."""
    world = worlds("CREATE TABLE public.far (id int, c numeric, l numeric[]); INSERT INTO public.far VALUES (1, 1.2345, '{1.2345}');")
    world.by_superuser(
        "CREATE EXTENSION postgres_fdw; CREATE SERVER here FOREIGN DATA WRAPPER postgres_fdw OPTIONS (dbname '" + world.name
        + "'); CREATE USER MAPPING FOR PUBLIC SERVER here OPTIONS (user 'postgres', password_required 'false'); GRANT USAGE ON "
        "FOREIGN SERVER here TO {maker}; SET ROLE {maker}; " + f"CREATE FOREIGN TABLE public.t_case (id int, c {before}, l "
        f"{before}[]) SERVER here OPTIONS (table_name 'far'); " + "RESET ROLE; GRANT SELECT ON public.t_case TO {reader};")
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    first = "1.23" if before == "numeric(10,2)" else "1.2345"
    sql = "SELECT CAST(c AS DECIMAL(10,4)), CAST(l AS DECIMAL(10,4)[]) FROM {p}t_case"
    assert _read(adapter, prefix, sql) == ([(Decimal(first), [Decimal(first)])], None)
    with _migrating(world, f"ALTER FOREIGN TABLE public.t_case ALTER c TYPE {after}, ALTER l TYPE {after}[]", 0.25):
        assert _read(adapter, prefix, sql) == ([(Decimal(answer), [Decimal(answer)])], None)
    assert _held(world) == []


def test_the_digits_of_more_numerics_than_one_answer_of_the_source_has_columns_for_are_compared(worlds):
    """840 of them, a foreign table's, which it is read by alone, and an ordinary table's in a later statement of a string."""
    columns = ", ".join(f"c{i:03} numeric(10,2)" for i in range(840))
    world = worlds(f"CREATE TABLE public.far ({columns}); INSERT INTO public.far (c000, c839) VALUES (1, 1.5);"
                   "ALTER TABLE public.far ALTER c839 TYPE numeric; UPDATE public.far SET c839 = 1.2345;" + _table("t_case", 3))
    world.by_superuser(
        "CREATE EXTENSION postgres_fdw; CREATE SERVER here FOREIGN DATA WRAPPER postgres_fdw OPTIONS (dbname '" + world.name
        + "'); CREATE USER MAPPING FOR PUBLIC SERVER here OPTIONS (user 'postgres', password_required 'false'); GRANT USAGE ON "
        f"FOREIGN SERVER here TO {{maker}}; SET ROLE {{maker}}; CREATE FOREIGN TABLE public.wide ({columns}) SERVER here "
        "OPTIONS (table_name 'far'); RESET ROLE; GRANT SELECT ON public.wide, public.far TO {reader};")
    adapter, prefix = _attached("single writable", world.as_reader, statement_timeout_s=10)
    for sql in ("SELECT * FROM {p}wide", "SELECT count(id) FROM {p}t_case; SELECT * FROM {p}far"):
        rows, error = _read(adapter, prefix, sql)
        assert error is None and rows[0][0] == 1 and len(rows[0]) == 840, (sql, error)
    with _migrating(world, "ALTER FOREIGN TABLE public.wide ALTER c839 TYPE numeric(10,4)", 0.25):
        rows, error = _read(adapter, prefix, "SELECT * FROM {p}wide")
    assert error is None and rows[0][839] == Decimal("1.2345"), error


@pytest.mark.parametrize("other", ["bigint", "oid"])
@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
def test_a_column_changed_back_and_changed_again_between_two_checks_is_no_column_that_did_not_change(
        worlds, monkeypatch, shape, other):
    """DuckDB reads its record again between the two changes, so source and record each say what they said before, and only
    the versions of the source's catalogue rows show that the record is behind once more: the table's, where the change
    rewrites it, and else the column's alone, as between two types stored the same."""
    world = worlds(_table("t_case", 3))
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=20)
    sql = "SELECT count(id), count(n) FROM {p}t_case"
    assert _read(adapter, prefix, sql) == ([(3, 3)], None)
    change = "ALTER TABLE public.t_case ALTER COLUMN n TYPE "
    begin_again, begun = duckdb_module._Locks.begin_again, []

    def between(self, *more) -> None:
        begun.append(None)
        if len(begun) > 1:
            return begin_again(self, *more)
        _run(world.as_maker, change + "int")  # the call's locks given back, the column is as it was when DuckDB reads
        begin_again(self, *more)
        recorded = self._cursor.execute("SELECT DISTINCT data_type FROM duckdb_columns() WHERE table_name = 't_case' AND "
                                        "column_name = 'n'").fetchall()
        assert recorded == [("INTEGER",)], recorded
        _run(world.as_maker, change + other)

    monkeypatch.setattr(duckdb_module._Locks, "begin_again", between)
    _run(world.as_maker, change + other)
    assert _read(adapter, prefix, sql) == ([(3, 3)], None)
    assert len(begun) > 1 and _held(world) == []


@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
def test_a_column_no_read_may_have_while_the_record_is_read_again_is_judged_as_the_locks_find_it(worlds, monkeypatch, shape):
    """What the source is as DuckDB makes its new record is what a step of a migration left, and the next may mend it: the
    statement is refused, or let by, for what its table is once the call holds it."""
    world = worlds(_table("t_case", 3))
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=20)
    sql = "SELECT count(id), max(n) FROM {p}t_case"
    change = "SET lock_timeout = '10s'; ALTER TABLE public.t_case ALTER COLUMN n TYPE "  # the call holds nothing meanwhile
    assert _read(adapter, prefix, sql) == ([(3, 3)], None)
    begin_again, begun = duckdb_module._Locks.begin_again, []

    def between(self, *more) -> None:
        begun.append(None)
        if len(begun) == 1:
            _run(world.as_maker, change + "public.floatrange USING public.floatrange(n, n + 1)")
        begin_again(self, *more)
        if len(begun) == 1:
            _run(world.as_maker, change + "int USING pg_catalog.lower(n)::int")

    monkeypatch.setattr(duckdb_module._Locks, "begin_again", between)
    _run(world.as_maker, change + "bigint")
    assert _read(adapter, prefix, sql) == ([(3, 3)], None) and len(begun) > 1 and _held(world) == []


@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
def test_a_call_waits_to_have_the_record_read_again_with_nothing_held_on_its_source(worlds, shape):
    """Another call of the adapter holds the catalogue lock, as one does in its statement. A change to the table goes
    through meanwhile: were it to wait for this call, that one could be waiting for the change. And the table is read as
    that change leaves it."""
    world = worlds(_table("t_case", 3))
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=20)
    sql, lock = "SELECT count(id), max(n) FROM {p}t_case", duckdb_module._catalogue_lock(adapter._con)
    assert _read(adapter, prefix, sql) == ([(3, 3)], None)
    _run(world.as_maker, "ALTER TABLE public.t_case ALTER COLUMN n TYPE bigint")
    held, gives, answers = threading.Event(), threading.Event(), []

    def holds() -> None:
        with duckdb_module._Hold(lock, duckdb_module._Waiting(None), exclusive=False):
            held.set()
            gives.wait(20)

    threading.Thread(target=holds, daemon=True).start()
    assert held.wait(5)
    reader = threading.Thread(target=lambda: answers.append(_read(adapter, prefix, sql)), daemon=True)
    reader.start()
    try:
        by = time.monotonic() + 10
        while not lock.waiting():  # the call asks for it alone
            assert time.monotonic() < by and not answers, answers
            time.sleep(0.005)
        assert _held(world) == []
        change = _Change(world.as_maker, "ALTER TABLE public.t_case ALTER COLUMN n TYPE numeric(10,4) USING n + 0.25")
        change.start()
        assert change.ended_within(5) and change.error is None and not answers
    finally:
        gives.set()
    reader.join(20)
    assert answers == [([(3, Decimal("3.2500"))], None)] and _held(world) == []


@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
def test_a_source_that_does_not_say_whether_it_changed_is_asked_once_and_the_statement_refused(worlds, monkeypatch, shape):
    """One of which no column is read, and no table is written: there is nothing for the call to begin again without."""
    world, asked = worlds(_table("t_case", 3)), []
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=20)
    assert _read(adapter, prefix, "SELECT count(*) FROM {p}t_case") == ([(3,)], None)
    _run(world.as_maker, "ALTER TABLE public.t_case RENAME TO t_gone")
    monkeypatch.setattr(pg_locks, "versions_statement", lambda tables: asked.append(tables) or "SELECT no_such_column AS x")
    answer, error = _read(adapter, prefix, "SELECT count(*) FROM {p}t_case", timeout_s=5)
    assert isinstance(error, duckdb.PermissionException) and "could not be read" in str(error) and len(asked) == 1, (answer, error)


@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
def test_a_call_that_had_the_record_read_again_still_takes_its_locks_before_its_snapshot(worlds, shape):
    """DuckDB makes the new record in a transaction before the call's own, which has then read nothing: so nothing the call
    read has to be compared with the source once more under its locks."""
    world, answers = worlds(_table("t_case", 3)), []
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=20)
    sql, lock = "SELECT count(id), max(n) FROM {p}t_case", duckdb_module._catalogue_lock(adapter._con)
    assert _read(adapter, prefix, sql) == ([(3, 3)], None)
    _run(world.as_maker, "ALTER TABLE public.t_case ALTER COLUMN n TYPE bigint")
    before = lock.generation
    sent = _statements(_sent(adapter._con, lambda: answers.append(_read(adapter, prefix, sql))))
    assert answers == [([(3, 3)], None)] and lock.generation == before + 1
    assert sum(pg_locks.NO_SNAPSHOT_YET in statement for statement in sent) == 2, sent  # before the reading, and after
    assert not any("held(oid, kind, file, now)" in statement for statement in sent), sent


@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
def test_a_migration_whose_last_step_leaves_a_column_no_read_may_have_is_refused_as_such(worlds, shape):
    """However many steps the read waited for, the table is checked as the last one leaves it, before anything is sent."""
    world = worlds(_table("t_case", 3))
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=20)
    assert _read(adapter, prefix, ONE_SCAN) == ([(3, 3)], None)
    with _one_after_another(
            world, "ALTER TABLE public.t_case ALTER COLUMN id TYPE bigint",
            "ALTER TABLE public.t_case ALTER COLUMN id TYPE int",
            "ALTER TABLE public.t_case ALTER COLUMN c TYPE public.floatrange USING public.floatrange(id, id + 1)") as errors:
        answer, error = _read(adapter, prefix, ONE_SCAN)
    assert not errors and answer is None and isinstance(error, duckdb.PermissionException), (answer, error)
    assert "belongs to a role other than a trusted superuser" in str(error) and RAN not in str(error)
    assert _held(world) == []


@pytest.mark.parametrize("shape", ["single writable", "federated writable"])
def test_the_indexes_a_read_has_postgresql_lock_are_no_tables_a_call_does_not_hold(worlds, shape):
    """A partitioned table's index has one of each partition beneath it, and a read of some of the partitions locks those
    alone: what a later statement of the string, or a write that reads a child nothing locks, is compared by is tables."""
    world = worlds(
        "CREATE TABLE public.parts (id int PRIMARY KEY, c inet) PARTITION BY RANGE (id); CREATE TABLE public.p_one PARTITION "
        "OF public.parts FOR VALUES FROM (0) TO (3); CREATE TABLE public.p_two PARTITION OF public.parts FOR VALUES FROM (3) "
        "TO (100); INSERT INTO public.parts SELECT g, '10.0.0.1' FROM generate_series(1, 3) g; CREATE VIEW public.pruned AS "
        "SELECT * FROM public.parts WHERE id < 3; CREATE VIEW public.v_all AS SELECT * FROM public.parts; " + INHERITED + _table("t_small", 3),
        CLOSED + COLUMNS_ALONE.format(t="t_case", reader="{reader}"))
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    strings = [f"SELECT count(id) FROM {{p}}pruned; SELECT count(id), count(c) FROM {{p}}{then}"
               for then in ("t_case", "t_small", "v_all", "parts")]
    write = f"INSERT INTO {prefix}t_small SELECT a.id, a.c, 0 FROM {prefix}t_case AS a JOIN {prefix}pruned AS b USING (id)"
    for _ in range(2):
        assert _read(adapter, prefix, "SELECT count(id) FROM {p}pruned") == ([(2,)], None)
        for sql in strings:
            assert _read(adapter, prefix, sql) == ([(3, 3)], None), sql
        assert _outcome(lambda: adapter.execute_write(write, ["fa"]) if prefix else adapter.execute(write)) == ([(2,)], None)
        _run(world.as_maker, "DELETE FROM public.t_small WHERE n = 0")


@pytest.mark.parametrize("shape", ["single writable", "federated writable"])
@pytest.mark.parametrize("target", [
    "CREATE TABLE public.t_into (id int, c inet, n int) PARTITION BY RANGE (id); CREATE TABLE public.i_one PARTITION OF "
    "public.t_into FOR VALUES FROM (0) TO (50); CREATE TABLE public.i_two PARTITION OF public.t_into FOR VALUES FROM (50) TO (99);",
    "CREATE TABLE public.r (id int PRIMARY KEY) PARTITION BY RANGE (id); CREATE TABLE public.r_one PARTITION OF public.r FOR "
    "VALUES FROM (0) TO (50); CREATE TABLE public.r_two PARTITION OF public.r FOR VALUES FROM (50) TO (99); INSERT INTO public.r "
    "SELECT generate_series(1, 3); CREATE TABLE public.t_into (id int REFERENCES public.r, c inet, n int);",
    "CREATE TABLE public.r (id int PRIMARY KEY); CREATE TABLE public.r_kid () INHERITS (public.r); INSERT INTO public.r SELECT "
    "generate_series(1, 3); CREATE TABLE public.t_into (id int REFERENCES public.r, c inet, n int);"],
    ids=["a partition no row goes to", "a foreign key to a partitioned table", "a foreign key to a parent"])
def test_what_a_write_has_postgresql_lock_is_no_table_a_read_of_it_missed(worlds, target, shape):
    """The table written has a partition, or refers to a table with a child, that PostgreSQL leaves alone: the write reads a
    parent whose child nothing the role may do locks, and a later statement of its string is compared under its locks."""
    world = worlds(target + INHERITED + _table("t_small", 3),
                   CLOSED + COLUMNS_ALONE.format(t="t_case", reader="{reader}") + READER)
    world.by_superuser(COLUMNS_ALONE.format(t="t_case", reader="{reader}"))
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    run = (lambda sql: adapter.execute_write(sql, ["fa"])) if prefix else adapter.execute
    write = f"INSERT INTO {prefix}t_into SELECT id, c, 1 FROM {prefix}"
    assert _outcome(lambda: run(write + "t_case")) == ([(3,)], None)
    for table in ("t_small", "t_case"):
        assert _outcome(lambda t=table: run(f"{write}t_small; SELECT count(id), count(c) FROM {prefix}{t}")) == ([(3, 3)], None)
    assert _run(world.dsn, "SELECT count(*) FROM public.t_into") == [(9,)] and _held(world) == []


@pytest.mark.parametrize("shape", ["single writable", "federated writable"])
def test_a_write_that_reads_a_table_rewritten_while_it_ran_is_rolled_back_and_said_to_have_been_sent(worlds, shape):
    """What is rewritten is a child of the table read, in a schema the role may not use, once the write is checked: the
    write may have read it without its rows, so nothing of it is applied; and as it was sent, it is not said not to have
    been."""
    world = worlds(INHERITED + _table("t_small", ONE_PART),
                   CLOSED + COLUMNS_ALONE.format(t="t_case", reader="{reader}"))
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    sql, rewritten = f"INSERT INTO {prefix}t_small SELECT id, c, 0 FROM {prefix}t_case", ONE_CHILD.format(k="k_one", more="")

    def write(before_send):
        return _outcome(lambda: adapter.execute_write(sql, ["fa"], before_send=before_send) if prefix
                        else adapter.execute(sql, before_send=before_send))

    _, error = write(lambda: _run(world.as_maker, f"BEGIN; {rewritten}; COMMIT"))
    assert isinstance(error, SourceStoppedAnswering) and "rolled back" in str(error), error
    assert _run(world.dsn, "SELECT count(*) FROM public.t_small") == [(ONE_PART,)] and _held(world) == []
    rows, error = write(lambda: None)
    assert (rows, error) == ([(3,)], None)


@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
@pytest.mark.parametrize("kind", ["a table", "a view of a partitioned table", "a view of a parent",
                                  "a view granted by columns of a view of a partitioned table"])
def test_a_later_statement_of_a_string_that_waits_for_a_migration_reads_every_row_or_the_string_is_refused(worlds, kind,
                                                                                                          shape):
    """The string's transaction read its snapshot for the first statement, before the migration of the second's table, or
    of what stands beneath it, commits: nothing of it is answered as the table without its rows."""
    made, granted, migration = MIGRATED[kind]
    world = worlds(made + _table("t_small", 3))
    world.by_superuser(READER + granted)
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    sql = "SELECT count(c) FROM {p}t_small; SELECT id, c FROM {p}t_case ORDER BY id"
    assert _read(adapter, prefix, sql)[0] == [(i, "10.0.0.1/32") for i in (1, 2, 3)]
    with _migrating(world, migration):
        answer, error = _read(adapter, prefix, sql)
    if error is None:  # a read alone, made again from its first statement
        assert answer == [(i, "10.0.0.1/32") for i in (1, 2, 3)]
    else:
        assert isinstance(error, duckdb.PermissionException) and "was changed on the source" in str(error), (answer, error)
    assert _held(world) == []


# ---- what the facts rest on, where the call's snapshot came before its locks -----------------------------------------

BETWEEN = {
    "nothing": "SELECT 1",
    "the name": SWAP + "; GRANT SELECT (id, c, ctid) ON public.t_case TO {reader}",
    "the column's name": CHANGES["its column renamed away, another renamed to it"] + "; GRANT SELECT (c) ON public.t_case "
                         "TO {reader}",
    "the column's type": CHANGES["its column given another type"],
    "the file of its rows": REWRITTEN.format(t="t_case"),
    "the name, to a table of the same columns": SWAP.replace("t_other", "t_same") + "; GRANT SELECT (id, c, ctid) ON "
                                                "public.t_case TO {reader}",
    "the column dropped": "ALTER TABLE public.t_case DROP COLUMN c",
}


@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
@pytest.mark.parametrize("change", list(BETWEEN))
def test_what_the_check_read_before_a_lock_is_compared_with_the_source_once_it_is_held(worlds, monkeypatch, change,
                                                                                      shape):
    """A table the role is granted some columns of is locked by a parse, once the facts of it are read: a change to the
    table that commits between the two is seen, whichever one thing of it changed, and the statement is checked again, on
    the table as it now is."""
    columns, values = "id int, c inet, n int, d public.floatrange", "g, '10.0.0.1', g, public.floatrange(g, g + 1)"
    world = worlds(_table("t_case", 3, columns, values) + _table("t_same", 2, columns, values) + _other("t_other", 3),
                   COLUMNS_ALONE.format(t="t_case", reader="{reader}"))
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    assert _read(adapter, prefix, ONE_SCAN) == ([(3, 3)], None)  # DuckDB's record, and how the table is locked, known
    lock_later, changed = duckdb_module._Locks._lock_later, []

    def between(self, *args) -> None:
        if not changed:
            _run(world.as_maker, BETWEEN[change].replace("{reader}", f'"{world.reader}"'))
        changed.append(True)
        lock_later(self, *args)

    monkeypatch.setattr(duckdb_module._Locks, "_lock_later", between)
    answer, error = _read(adapter, prefix, ONE_SCAN)
    assert RAN not in str(error), error
    assert (len(changed) == 1) == (change == "nothing"), "locked, and checked, again where something changed"
    if change in ("nothing", "the file of its rows"):
        assert (answer, error) == ([(3, 3)], None)
    elif change == "the name, to a table of the same columns":
        assert (answer, error) == ([(2, 2)], None)
    elif change == "the column dropped":
        assert isinstance(error, duckdb.BinderException) and '"c"' in str(error), (answer, error)
    else:
        assert isinstance(error, duckdb.PermissionException) and 'column "c" of' in str(error), (answer, error)
    assert _held(world) == []


@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
def test_two_tables_a_statement_reads_that_take_each_others_names_before_they_are_locked_are_checked_again(worlds, monkeypatch, shape):
    """The call holds both, under either's name, no row of either was written, and their columns are of one type but for its
    digits: DuckDB reads as many of them as its record has."""
    world = worlds("".join(f"CREATE TABLE public.{name} (m {of}); INSERT INTO public.{name} VALUES ({value}); "
                           for name, of, value in (("t_case", "numeric(4,1)", 1.5), ("t_pair", "numeric(12,6)", 2.123456))),
                   "REVOKE ALL ON public.t_case, public.t_pair FROM {reader}; GRANT SELECT (m, ctid) ON public.t_case TO {reader}; "
                   "GRANT SELECT (m, ctid) ON public.t_pair TO {reader};")
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    sql = "SELECT CAST(max(a.m) AS VARCHAR), CAST(max(b.m) AS VARCHAR) FROM {p}t_case AS a, {p}t_pair AS b"
    assert _read(adapter, prefix, sql) == ([("1.5", "2.123456")], None)
    lock_later, changed = duckdb_module._Locks._lock_later, []

    def between(self, *args) -> None:
        if not changed:
            changed.append(_run(world.as_maker, "BEGIN; ALTER TABLE public.t_case RENAME TO was; ALTER TABLE public.t_pair RENAME TO "
                                                "t_case; ALTER TABLE public.was RENAME TO t_pair; COMMIT"))
        lock_later(self, *args)

    monkeypatch.setattr(duckdb_module._Locks, "_lock_later", between)
    assert _read(adapter, prefix, sql) == ([("2.123456", "1.5")], None) and changed


@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
def test_a_call_in_which_duckdb_reads_the_catalogue_first_reads_a_table_as_its_locks_find_it(worlds, monkeypatch, shape):
    """DuckDB, told to, reads the source's catalogue again in the call's transaction, which sets its snapshot; a swap of
    the table that commits before the call's first lock is seen all the same."""
    world = worlds(_table("t_case", 3) + _other("t_other", 3))
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    assert _read(adapter, prefix, ONE_SCAN) == ([(3, 3)], None)
    adapter.execute("CALL pg_clear_cache()")
    take, changed = duckdb_module._Locks._take, []

    def after_a_change(self, *args) -> bool:
        if not changed:
            changed.append(_run(world.as_maker, SWAP))
        return take(self, *args)

    monkeypatch.setattr(duckdb_module._Locks, "_take", after_a_change)
    answer, error = _read(adapter, prefix, ONE_SCAN)
    assert changed and isinstance(error, duckdb.PermissionException) and 'column "c" of' in str(error), (answer, error)


@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
def test_a_table_the_source_has_no_more_is_not_read_where_one_takes_its_name_once_the_statement_is_checked(worlds, shape):
    """DuckDB's record still holds the table, and the source one of the name in another schema alone: there is nothing to
    lock, so DuckDB reads the source's catalogue again, and the statement is not sent."""
    world = worlds(_table("t_case", 3) + "CREATE SCHEMA other; CREATE TABLE other.t_case (id int, c inet);",
                   "GRANT USAGE ON SCHEMA other TO {reader}; GRANT SELECT ON other.t_case TO {reader};")
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    assert _read(adapter, prefix, ONE_SCAN) == ([(3, 3)], None)
    _run(world.as_maker, "DROP TABLE public.t_case")
    sends: list = []
    made_again = f'BEGIN; {_other("t_case", 3)}; GRANT SELECT ON public.t_case TO "{world.reader}"; COMMIT'
    answer, error = _read(adapter, prefix, ONE_SCAN, lambda: sends.append(_run(world.as_maker, made_again)))
    assert isinstance(error, duckdb.CatalogException) and "t_case" in str(error) and sends == [], (answer, error)


@pytest.mark.parametrize("named", [
    "{t}", "public.{t}", "/* the */ {t}", "public /* . */ . {t}"],
    ids=["its catalog", "its catalog and schema", "its catalog and a comment", "its catalog, a comment and its schema"])
@pytest.mark.parametrize("gone", ["t_case", '"T_case"'])
def test_a_table_gone_from_a_federations_one_source_is_told_from_one_whose_name_differs_in_case_alone(worlds, gone, named):
    """Both are named in the statement, and the source has relations of both names in another schema too: whichever is
    gone from DuckDB's record of `public`, DuckDB reads the source's catalogue again before the statement is sent, and
    what takes the name after that is not read under it."""
    both = "".join(f'CREATE TABLE {schema}.{name} (id int, c inet); INSERT INTO {schema}.{name} SELECT g, \'10.0.0.1\' FROM '
                   "generate_series(1, 3) g; " for schema in ("public", "other") for name in ("t_case", '"T_case"'))
    world = worlds(f"CREATE SCHEMA other; {both}",
                   "GRANT USAGE ON SCHEMA other TO {reader}; GRANT SELECT ON ALL TABLES IN SCHEMA other TO {reader};")
    adapter = FederatedAdapter([SourceSpec(id="fa", kind="postgres", target=world.as_reader, catalog="fa", schema="public")],
                               read_only=True, statement_timeout_s=10)
    one, two = (f"fa.{named.replace('{t}', name)}" for name in ("t_case", '"T_case"'))
    sql = f"SELECT count(a.c), count(b.c) FROM {one} AS a FULL JOIN {two} AS b ON a.id = b.id"
    assert _read(adapter, "", sql) == ([(3, 3)], None)
    _run(world.as_maker, f"DROP TABLE public.{gone}")
    sends: list = []
    made_again = (f"BEGIN; CREATE TABLE public.{gone} AS SELECT 1 AS id, public.floatrange(1, 2) AS c; GRANT SELECT ON "
                  f'public.{gone} TO "{world.reader}"; COMMIT')
    answer, error = _read(adapter, "", sql, lambda: sends.append(_run(world.as_maker, made_again)))
    assert (answer, error) == ([(3, 3)], None) and len(sends) == 1  # DuckDB reads the one left under either name


@pytest.mark.parametrize("beneath", [PARTITIONED, INHERITED], ids=["a partitioned table", "a parent"])
def test_the_comparison_misses_what_stands_beneath_a_view_and_is_not_held(worlds, beneath):
    """The comparison alone, in a transaction that holds a view and the table it reads and not what inherits from that:
    it covers the last too, so it shows a change until each is held."""
    world = worlds(beneath.replace("t_case", "t_base") + OVER)
    world.by_superuser("GRANT USAGE ON SCHEMA closed TO {reader}")
    ((oid,),) = _run(world.dsn, "SELECT CAST('public.t_case'::regclass AS oid)")
    named = {("public", "t_case"): pg_locks.Relation(oid, "v", may_select=False, may_use=True, has_children=False)}

    def held(con) -> bool:
        return pg_locks.unchanged(con.execute(pg_locks.comparison_statement(named, {})).fetchall(), named)

    with psycopg.connect(world.as_reader) as con:
        con.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
        con.execute("PREPARE mnemiq_lock AS SELECT 1 FROM ONLY public.t_case")
        assert not held(con)
        children = con.execute(pg_locks.children_statement([oid], [], only_these=True)).fetchall()
        assert len(children) == 2 and all(may_use for *_, may_use in children)
        con.execute("DEALLOCATE mnemiq_lock")
        con.execute(pg_locks.children_lock_statement([(schema, table) for schema, table, *_ in children], None, 0))
        assert held(con)


def test_a_table_that_changes_each_time_it_is_locked_is_answered_as_the_source_not_answering(worlds, monkeypatch):
    world = worlds(_table("t_case", 3), COLUMNS_ALONE.format(t="t_case", reader="{reader}"))
    adapter, prefix = _attached("single read-only", world.as_reader, statement_timeout_s=1)
    lock_later, rewrites = duckdb_module._Locks._lock_later, []

    def between(self, *args) -> None:
        rewrites.append(True)
        _run(world.as_maker, f"ALTER TABLE public.t_case ALTER COLUMN n TYPE {'bigint' if len(rewrites) % 2 else 'int'}")
        lock_later(self, *args)

    monkeypatch.setattr(duckdb_module._Locks, "_lock_later", between)
    for timeout_s in (1.0, None):
        started, sends = time.monotonic(), []
        answer, error = _read(adapter, prefix, ONE_SCAN, lambda: sends.append(True), timeout_s=timeout_s)
        assert isinstance(error, NoConnectionInTime) and sends == [], (answer, error)
        assert time.monotonic() - started < 3
    assert len(rewrites) > 2 and _held(world) == []


@pytest.mark.parametrize("sql", ["INSERT INTO t_small VALUES (9, '10.0.0.9', 9)",
                                 "SELECT count(id) FROM t_case; SELECT count(id) FROM t_small", "SELECT count(id) FROM t_small"],
                         ids=["a write", "a later statement of a string", "a read"])
def test_a_read_duckdb_reads_the_catalogue_again_for_holds_up_no_migration_that_another_call_waits_for(worlds, sql):
    """A migration has changed `t_small` and goes on to `t_stale`. One call waits for it on `t_small`, DuckDB's record of
    the source in use by it; another reads `t_stale`, for which DuckDB has to read the catalogue again once the first is
    done: it holds nothing of the source while it waits, so the migration goes on, and all three end soon."""
    world = worlds(_table("t_case", 3) + _table("t_small", 3) + _table("t_stale", 3))
    adapter, _ = _attached("single writable", world.as_reader, statement_timeout_s=10)
    for table in ("t_case", "t_small", "t_stale"):
        assert _read(adapter, "", f"SELECT count(n) FROM {table}")[1] is None
    _run(world.as_maker, REWRITTEN.format(t="t_stale"))
    said: dict = {}

    def call(name: str, run) -> threading.Thread:
        def timed() -> None:
            started = time.monotonic()
            outcome = _outcome(run)
            said[name] = (*outcome, time.monotonic() - started)

        thread = threading.Thread(target=timed, daemon=True)
        thread.start()
        return thread

    with psycopg.connect(world.as_maker) as con:
        con.execute(DEFAULT.format(t="t_small"))
        threads = [call("waits", lambda: adapter.execute(sql))]
        time.sleep(0.25)
        threads.append(call("reads", lambda: adapter.execute("SELECT count(n) FROM t_stale")))
        time.sleep(0.15)
        started = time.monotonic()
        con.execute(DEFAULT.format(t="t_stale"))
        con.commit()
        took = time.monotonic() - started
    for thread in threads:
        thread.join(15)
    assert took < 2, f"the migration waited {took:.2f}s for the calls: {said}"
    assert said["reads"][:2] == ([(3,)], None) and said["waits"][1] is None, said
    assert max(said["reads"][2], said["waits"][2]) < 4 and _held(world) == [], said


# ---- a table locked for as long as the call may wait -----------------------------------------------------------------

@contextlib.contextmanager
def _locked(dsn: str, *tables: str, mode: str = "ACCESS EXCLUSIVE"):
    with psycopg.connect(dsn) as con:
        con.execute(f"LOCK TABLE {', '.join(tables)} IN {mode} MODE")
        yield
        con.rollback()


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("timeout_s", [1.0, None], ids=["a time limit of its own", "no time limit of its own"])
def test_a_table_locked_for_as_long_as_a_call_may_wait_is_the_source_not_answering_and_nothing_is_sent(
        worlds, timeout_s, shape):
    world = worlds(_table("t_case", 3))
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=1.5)
    writes = shape.endswith("writable")
    with _locked(world.as_maker, "public.t_case"):
        for sql in (ONE_SCAN, *(("UPDATE {p}t_case SET n = 0",) if writes and timeout_s is None else ())):
            started, sends = time.monotonic(), []
            if sql.startswith("UPDATE"):
                text = sql.replace("{p}", prefix)
                _, error = _outcome(lambda t=text: adapter.execute_write(t, ["fa"], before_send=lambda: sends.append(1))
                                    if prefix else adapter.execute(t, before_send=lambda: sends.append(1)))
            else:
                _, error = _read(adapter, prefix, sql, lambda: sends.append(1), timeout_s=timeout_s)
            took = time.monotonic() - started
            assert isinstance(error, NoConnectionInTime) and "not sent" in str(error), error
            assert sends == [] and took < (timeout_s or 1.5) + 1, took
            assert _held(world) == []
    assert _read(adapter, prefix, ONE_SCAN) == ([(3, 3)], None)


@pytest.mark.parametrize("sql", ["UPDATE {p}t_case SET n = 1", ONE_SCAN], ids=["a write", "a read"])
@pytest.mark.parametrize("shape", ["single writable", "federated writable"])
def test_a_call_whose_source_goes_while_it_waits_for_a_table_is_answered_as_not_sent(worlds, shape, sql):
    world = worlds(_table("t_case", 3), READER)
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    sends, text = [], sql.replace("{p}", prefix)

    def send(before_send=None):
        if sql == ONE_SCAN:
            return _read(adapter, "", text, before_send, timeout_s=None)
        return _outcome(lambda: adapter.execute_write(text, ["fa"], before_send=before_send) if prefix else
                        adapter.execute(text, before_send=before_send))

    def go() -> None:  # once the call waits for the table
        ended = f"SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE usename = '{world.reader}'"
        until = time.monotonic() + 5
        while time.monotonic() < until and not _run(world.dsn, ended + " AND wait_event_type = 'Lock'"):
            time.sleep(0.02)

    going = threading.Thread(target=go, daemon=True)
    with _locked(world.as_maker, "public.t_case"):
        going.start()
        answer, error = send(lambda: sends.append(1))
        going.join(10)
    assert isinstance(error, SourceNotReached) and "was not sent" in str(error) and sends == [], (answer, error)
    assert send()[1] is None  # and the next call finds the source


@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
def test_with_no_time_limit_of_any_kind_a_read_waits_for_a_table_until_it_is_given(worlds, monkeypatch, shape):
    """No limit for the call nor for a statement (a setting of 0), so the limit a call waits to be let in for, shortened
    here, ends no wait for a table. A statement timeout of the source's own does."""
    monkeypatch.setattr(duckdb_module, "_ADMISSION_WAIT_S", 1.0)
    world = worlds(_table("t_case", 3))
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=None)
    with _migrating(world, REWRITTEN.format(t="t_case"), 2.5):
        started = time.monotonic()
        assert _read(adapter, prefix, ONE_SCAN, timeout_s=None) == ([(3, 3)], None)
        assert time.monotonic() - started > 2
    world.by_superuser("ALTER ROLE {reader} SET statement_timeout = '1500ms'")
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=None)
    with _locked(world.as_maker, "public.t_case"):
        started = time.monotonic()
        answer, error = _read(adapter, prefix, ONE_SCAN, timeout_s=None)
        assert isinstance(error, NoConnectionInTime) and "1.5s" in str(error), (answer, error)
        assert 1 < time.monotonic() - started < 3


@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
@pytest.mark.parametrize(("of", "refused"), [("inet", False), ("public.floatrange", True)])
def test_a_later_statement_of_a_string_is_checked_again_once_duckdb_has_read_its_record_again(worlds, shape, of, refused):
    """It cannot begin again, so the record is read again there and then, and what only the new one shows is checked."""
    world = worlds(_table("t_case", 3) + _table("t_first", 3))
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=20)
    string = "SELECT count(id) FROM {p}t_first; " + ONE_SCAN
    assert _read(adapter, prefix, string) == ([(3, 3)], None)
    world.by_superuser(f"CREATE SCHEMA late; CREATE TABLE late.t_case (id int, c {of}); GRANT USAGE ON SCHEMA late TO "
                       "{reader}; GRANT SELECT ON late.t_case TO {reader}")
    answer, error = _read(adapter, prefix, string)
    if refused:
        assert answer is None and "belongs to a role other than a trusted superuser" in str(error), (answer, error)
    else:
        assert (answer, error) == ([(3, 3)], None)
    assert _held(world) == []


def test_a_later_statement_of_a_string_waits_for_a_table_its_own_text_does_not_place(worlds):
    """A statement before it has names looked up in two schemas, and the table is in the second: the text of the later
    one names neither."""
    world = worlds(_table("t_small", 3) + "CREATE SCHEMA other; CREATE TABLE other.t_case (id int, c inet); INSERT INTO "
                   "other.t_case VALUES (1, '10.0.0.1');",
                   "GRANT USAGE ON SCHEMA other TO {reader}; GRANT SELECT ON other.t_case TO {reader};")
    adapter, _ = _attached("single read-only", world.as_reader, statement_timeout_s=10)
    sql = "SET search_path = 'src.public,src.other'; SELECT count(id), count(c) FROM t_case"
    assert _read(adapter, "", sql) == ([(1, 1)], None)
    with _locked(world.as_maker, "other.t_case"):
        started = time.monotonic()
        assert _read(adapter, "", sql, timeout_s=1)[1] is not None and time.monotonic() - started > 0.8
    changing, waited = _Change(world.as_maker, "ALTER TABLE other.t_case ADD COLUMN d int"), []
    take = duckdb_module._Locks.sending

    def once_held(self, cursor, kind) -> None:
        take(self, cursor, kind)
        if self.later:
            _once_waiting(world, changing)
            waited.append(changing.thread.is_alive())

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(duckdb_module._Locks, "sending", once_held)
        assert _read(adapter, "", sql) == ([(1, 1)], None)
    assert waited == [True] and changing.ended_within(5) and changing.error is None


def _reads_beside(world: World, adapter, table: str, waits=lambda waiting: None) -> list:
    """Give the old table `public.old` the name and the schema of `table`, and read it on `adapter` by another call: what
    that one read, or None where it waits to be let in, as `waits` is told."""
    schema, name = table.split(".")
    _run(world.as_maker, (f'ALTER TABLE public.old SET SCHEMA "{schema}"; ' if schema != "public" else "")
         + f'ALTER TABLE "{schema}".old RENAME TO "{name}"')
    said, waiting = [], threading.Event()
    wait = duckdb_module._Waiting.wait

    def told(self, turn) -> None:
        if threading.current_thread() is reading:
            waiting.set()
        wait(self, turn)

    catalog = "src" if isinstance(adapter, DuckDBAdapter) else "fa"
    reading = threading.Thread(target=lambda: said.append(_read(adapter, "", f'SELECT max(id) FROM {catalog}."{schema}"."{name}"')), daemon=True)
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(duckdb_module._Waiting, "wait", told)
        reading.start()
        until = time.monotonic() + 20
        while reading.is_alive() and not waiting.is_set() and time.monotonic() < until:
            time.sleep(0.002)
    waits(reading if waiting.is_set() else None)
    return said


OLD = "CREATE TABLE public.old (id int); INSERT INTO public.old VALUES (99); CREATE SCHEMA other; CREATE SCHEMA main; CREATE SCHEMA fa; "
OF_OLD = "GRANT USAGE ON SCHEMA other, main, fa TO {reader}; GRANT SELECT ON ALL TABLES IN SCHEMA public, other, main TO {reader};"


@pytest.mark.parametrize("begins_again", [False, True])
def test_no_other_call_is_let_in_while_a_string_that_sets_the_search_path_is_sent(worlds, monkeypatch, begins_again):
    """The table is in the second schema, and nothing holds that the first has none: once the statement is checked it has,
    and a call that read it there would have DuckDB find it for this one too. It waits until the string is sent."""
    world = worlds(OLD + "CREATE TABLE other.t_case (id int); INSERT INTO other.t_case VALUES (1); CREATE TABLE beside (id int);", OF_OLD)
    adapter, _ = _attached("single read-only", world.as_reader, statement_timeout_s=20)
    sending, take, caller = duckdb_module._Locks.sending, duckdb_module._Locks._take, threading.current_thread()
    began, others, waiting = [], [], []

    def sent(self, cursor, kind) -> None:
        sending(self, cursor, kind)
        if self.later and threading.current_thread() is caller and "SELECT" in str(kind):
            others.append(_reads_beside(world, adapter, "public.t_case", waiting.append))

    def taken(self, *args) -> bool:
        if begins_again and not began:
            began.append(1)
            raise call_locks._BeginAgain()
        return take(self, *args)

    monkeypatch.setattr(duckdb_module._Locks, "sending", sent)
    monkeypatch.setattr(duckdb_module._Locks, "_take", taken)
    answer = _read(adapter, "", "SELECT id FROM beside; SET search_path = 'src.public,src.other'; SELECT max(id) FROM t_case")
    assert answer == ([(1,)], None) and len(began) == begins_again
    assert waiting[0] is not None
    waiting[0].join(20)
    assert others == [[([(99,)], None)]]


@pytest.mark.parametrize("sets", ["SET search_path = {}", "SET SESSION search_path = {}", "SET GLOBAL search_path = {}", "PRAGMA search_path = {}",
                                  "SET schema = {}"])
@pytest.mark.parametrize("shape", SHAPES)
def test_names_are_looked_up_in_one_schema_whatever_an_earlier_call_set(worlds, shape, sets):
    """More than one is of the string's own making: neither an adapter sets it, nor does a call leave it to the next."""
    adapter, _ = _attached(shape, worlds("CREATE SCHEMA other;", "GRANT USAGE ON SCHEMA other TO {reader};").as_reader)
    asked, catalog = "SELECT current_setting('search_path')", "src" if shape.startswith("single") else "fa"
    before = _read(adapter, "", asked)
    path = f"'{catalog}.other,{catalog}.public'" if "path" in sets else f"'{catalog}.other'"
    answer, error = _read(adapter, "", f"{sets.format(path)}; {asked}")
    assert (error is not None if "GLOBAL" in sets else answer[0][0].count(",") == ("path" in sets)), (answer, error)
    assert _read(adapter, "", asked) == before == ([("src.public" if shape.startswith("single") else "",)], None)


@pytest.mark.parametrize(("shape", "held", "named", "put"), [
    ("single read-only", "public.t_case", "t_case", "main.t_case"), ("single read-only", "main.t_case", "main.t_case", "public.t_case"),
    ("single read-only", "main.t_case", "src.main.t_case", "public.t_case"), ("single read-only", "public.t_case", "src.t_case", "main.t_case"),
    ("federated writable", "public.t_case", "fa.t_case", "fa.t_case"), ("federated writable", "public.t_case", "fa.t_case", "main.t_case")])
def test_a_name_is_of_the_table_held_though_another_call_reads_an_old_one_put_elsewhere_under_it(worlds, shape, held, named, put):
    """An older snapshot has the old table's rows, whenever it was put there."""
    world = worlds(OLD + f"CREATE TABLE {held} (id int); INSERT INTO {held} VALUES (1);", OF_OLD)
    adapter, _ = _attached(shape, world.as_reader, statement_timeout_s=20)
    others: list = []
    assert _read(adapter, "", f"SELECT max(id) FROM {named}", lambda: others.append(_reads_beside(world, adapter, put))) == ([(1,)], None)
    assert others == [[([(99,)], None)]]


@pytest.mark.parametrize("named", ["t_case", '"T_CASE"'])
def test_no_other_call_has_duckdb_find_a_table_whose_name_differs_from_the_one_held_in_case_alone(worlds, named):
    """DuckDB takes the one it has recorded for either's name, and does not ask the source for another."""
    world = worlds(OLD + "CREATE TABLE t_case (id int); INSERT INTO t_case VALUES (1);", OF_OLD)
    adapter, _ = _attached("single read-only", world.as_reader, statement_timeout_s=20)
    others: list = []
    assert _read(adapter, "", f"SELECT max(id) FROM {named}",
                 lambda: others.append(_reads_beside(world, adapter, "public.T_CASE"))) == ([(1,)], None)
    assert others == [[([(1,)], None)]]


@pytest.mark.parametrize("sql", ["SELECT max(id) FROM t_case", "SELECT max(a.id) FROM t_case AS a, src.main.t_case AS b",
                                 "SET search_path = 'src.public,src.other'; SELECT max(id) FROM t_case"])
def test_a_table_only_the_sources_schema_called_main_has_is_not_read_by_its_name_alone(worlds, sql):
    """A lock holds the table, and nothing that the schema a name is looked up in first has none: another call would have
    DuckDB find an old one put there."""
    world = worlds(OLD + "CREATE TABLE main.t_case (id int); INSERT INTO main.t_case VALUES (1);", OF_OLD)
    adapter, _ = _attached("single read-only", world.as_reader, statement_timeout_s=20)
    reads: list = []
    answer, error = _read(adapter, "", sql, None if ";" in sql else lambda: reads.append(_reads_beside(world, adapter, "public.t_case")))
    assert isinstance(error, duckdb.PermissionException) and "not where such a name is looked up first" in str(error), (answer, error)
    assert reads == [] and _read(adapter, "", sql.split("; ")[-1].replace("FROM t_case", "FROM main.t_case")) == ([(1,)], None)


@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
def test_a_relation_of_the_same_name_the_statement_does_not_name_is_not_waited_for(worlds, shape):
    """Another role's table of the name, in a schema the text does not name, and one in a schema the reading role may
    not use, both locked for longer than the call may wait: neither holds it up. A statement that names the first waits
    for it."""
    world = worlds(_table("t_case", 3) + "CREATE SCHEMA other; CREATE TABLE other.t_case (id int, c inet); CREATE SCHEMA "
                   "closed; CREATE TABLE closed.t_case (id int, c inet);",
                   "GRANT USAGE ON SCHEMA other TO {reader}; GRANT SELECT ON other.t_case TO {reader}; "
                   "REVOKE ALL ON SCHEMA closed FROM {reader};")
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    whole = prefix or "src.public."
    catalog = whole.split(".")[0]
    with _locked(world.as_maker, "other.t_case", "closed.t_case"):
        for sql in (ONE_SCAN, "SELECT count(id), count(c) FROM {p}t_case -- not closed. to it",
                    f"SELECT count(closed.id), count(closed.c) FROM {whole}t_case AS closed"):
            for _ in range(2):
                started = time.monotonic()
                answer, error = _read(adapter, prefix, sql, timeout_s=5)
                assert (answer, error) == ([(3, 3)], None), sql
                assert time.monotonic() - started < 2, sql
        _, error = _read(adapter, prefix, f"SELECT count(id) FROM {catalog}.other.t_case", timeout_s=1)
        assert isinstance(error, NoConnectionInTime), error


def _beside(worlds, schemas: tuple[str, ...], usable: bool) -> World:
    """`public.t_case`, and an empty table of the name in each of `schemas`, which the reading role may use, or not."""
    made = "".join(f'CREATE SCHEMA "{schema}"; CREATE TABLE "{schema}".t_case (id int, c inet); ' for schema in schemas)
    may = "GRANT USAGE ON SCHEMA {s} TO {reader}; GRANT SELECT ON {s}.t_case TO {reader};" if usable else "REVOKE ALL ON SCHEMA {s} FROM {reader};"
    return worlds(_table("t_case", 3) + made, "".join(may.replace("{s}", f'"{schema}"') for schema in schemas))


@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
@pytest.mark.parametrize("usable", [True, False], ids=["the role may use", "closed to the role"])
@pytest.mark.parametrize("schemas", [("main",), ("Main",), ("main", "Main")], ids=" and ".join)
def test_a_read_of_publics_table_is_answered_beside_a_schema_called_main_and_waits_for_nothing_of_it(worlds, schemas, usable, shape):
    world = _beside(worlds, schemas, usable)
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    with _locked(world.as_maker, *(f'"{schema}".t_case' for schema in schemas)):
        for sql in (ONE_SCAN, "SELECT count(a.id), count(b.c) FROM {p}t_case AS a JOIN {p}t_case AS b USING (id)"):
            started = time.monotonic()
            assert _read(adapter, prefix, sql, timeout_s=5) == ([(3, 3)], None), sql
            assert time.monotonic() - started < 2, sql
        _, error = _read(adapter, "", f"SELECT count(id) FROM {(prefix or 'src.').split('.')[0]}.main.t_case", timeout_s=1)
        assert isinstance(error, NoConnectionInTime if usable else duckdb.Error), error


@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
def test_a_read_of_publics_table_beside_a_closed_schema_whose_name_differs_in_case_alone_is_refused(worlds, shape):
    """DuckDB does not tell the two apart."""
    world, sends = _beside(worlds, ("PUBLIC",), usable=False), []
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    answer, error = _read(adapter, prefix, ONE_SCAN, lambda: sends.append(1))
    assert isinstance(error, duckdb.PermissionException) and "may not use" in str(error) and sends == [], (answer, error)


@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
def test_a_relation_of_the_same_name_no_lock_is_taken_on_is_checked_all_the_same(worlds, shape):
    """The plan names a scan's table alone, so each relation of that name the source holds is checked, whichever of them
    the call locks."""
    world = worlds(_table("t_case", 3) + "CREATE SCHEMA other; CREATE TABLE other.t_case (id int, c public.floatrange);",
                   "GRANT USAGE ON SCHEMA other TO {reader}; GRANT SELECT ON other.t_case TO {reader};")
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    answer, error = _read(adapter, prefix, ONE_SCAN)
    assert isinstance(error, duckdb.PermissionException) and '"other"."t_case"' in str(error), (answer, error)
    assert _read(adapter, prefix, "SELECT count(id) FROM {p}t_case") == ([(3,)], None)


def test_a_read_of_one_sources_table_does_not_wait_for_another_sources_table_of_the_name(worlds):
    one, two = worlds(_table("t_case", 3)), worlds(_table("t_case", 3))
    adapter, _ = _attached("federated read-only", one.as_reader, two.as_reader, statement_timeout_s=10)
    with _locked(two.as_maker, "public.t_case"):
        for _ in range(2):
            started = time.monotonic()
            answer, error = _read(adapter, "", "SELECT count(id), count(c) FROM fa.public.t_case", timeout_s=5)
            assert (answer, error) == ([(3, 3)], None)
            assert time.monotonic() - started < 2
        _, error = _read(adapter, "", "SELECT count(c) FROM fb.public.t_case", timeout_s=1)
        assert isinstance(error, NoConnectionInTime), error


def test_a_table_read_through_two_catalogs_of_a_federation_answers_where_a_change_comes_between_its_locks(
        worlds, monkeypatch):
    world = worlds(_table("t_case", 3))
    adapter, _ = _attached("federated read-only", world.as_reader, statement_timeout_s=10)
    sql = "SELECT count(a.id), count(b.c) FROM fa.public.t_case AS a JOIN fb.public.t_case AS b USING (id)"
    assert _read(adapter, "", sql) == ([(3, 3)], None)
    take, changing = duckdb_module._Locks._take, _Change(world.as_maker, DEFAULT.format(t="t_case"))

    def between(self, cursor, catalog, statement) -> bool:
        if catalog == "fb":
            _once_waiting(world, changing)
        return take(self, cursor, catalog, statement)

    monkeypatch.setattr(duckdb_module._Locks, "_take", between)
    started = time.monotonic()
    assert _read(adapter, "", sql) == ([(3, 3)], None)
    assert time.monotonic() - started < 5 and changing.ended_within(2)


# ---- every relation a statement reads is one of those locked ----------------------------------------------------------

NAMES = """
CREATE SCHEMA other; CREATE SCHEMA "Quoted ""s"; CREATE SCHEMA closed;
CREATE TABLE public.u (id int, c inet); INSERT INTO public.u VALUES (1, '10.0.0.1'), (9, NULL);
CREATE TABLE other.t_case (id int, c inet); INSERT INTO other.t_case VALUES (55, '10.0.0.5');
CREATE TABLE "Quoted ""s".t_case (id int, c inet); INSERT INTO "Quoted ""s".t_case VALUES (8, NULL);
CREATE TABLE closed.t_case (id int, c inet); CREATE TABLE other.only_there (id int); CREATE TABLE public."Mixed Case" (id int);
CREATE TABLE public.w (id int, n int); INSERT INTO public.w VALUES (1, 0), (2, 0);
CREATE VIEW public.v AS SELECT id, c FROM public.t_case; CREATE MATERIALIZED VIEW public.m AS SELECT id FROM public.t_case;
CREATE TABLE public."line
break" (id int); CREATE TABLE public.part (id int) PARTITION BY RANGE (id);
CREATE TABLE public.part_1 PARTITION OF public.part FOR VALUES FROM (0) TO (10);
"""
USED = """GRANT USAGE ON SCHEMA other, "Quoted ""s" TO {reader}; GRANT SELECT ON ALL TABLES IN SCHEMA other, "Quoted ""s"
TO {reader}; REVOKE ALL ON SCHEMA closed FROM {reader};"""
FORMS = [
    "SELECT * FROM {p}t_case", "SELECT * FROM {c}.t_case", "SELECT * FROM {c}.public.t_case", "SELECT * FROM {c}.other.t_case",
    "SELECT * FROM {C}.OTHER.T_CASE", 'SELECT * FROM "{c}"."other"."t_case"', 'SELECT * FROM {c}."Quoted ""s".t_case',
    'SELECT * FROM {c}."quoted ""S"."T_case"', "SELECT * FROM {p}T_Case", 'SELECT * FROM {p}"mixed case"',
    "SELECT * FROM {c}.other.only_there", "SELECT * FROM {p}v", "SELECT * FROM {p}m", "SELECT * FROM {p}part",
    "SELECT count(*) FROM {p}t_case", "SELECT count(*) FROM {c}.other.t_case", "SELECT 1 FROM {p}t_case WHERE false",
    'SELECT * FROM {p}"line\nbreak"', "WITH t_case AS (SELECT * FROM {c}.other.t_case) SELECT * FROM t_case",
    "SELECT a.id FROM {p}t_case AS a JOIN {c}.other.t_case AS b USING (id)", "SELECT * FROM {c} . other /* . */ . t_case",
    "SELECT id FROM {p}t_case WHERE id IN (SELECT id FROM {p}u)", "SELECT (SELECT max(id) FROM {p}u) FROM {p}t_case",
    "SELECT * FROM {p}t_case AS a, LATERAL (SELECT * FROM {p}u AS b WHERE b.id = a.id)", "FROM {p}t_case", "TABLE {p}t_case",
    "SELECT id FROM {p}t_case UNION ALL SELECT id FROM {c}.other.t_case", "SELECT count(relname) FROM {c}.pg_catalog.pg_class",
    "SELECT count(table_name) FROM {c}.information_schema.tables", "SELECT count(name) FROM {c}.pg_catalog.pg_settings",
    "SELECT * FROM query('SELECT * FROM {c}.oth' || 'er.t_case')", "SELECT * FROM query('SELECT * FROM {c1}' || '{c2}.other.t_case')",
    "SELECT * FROM query('SELECT * FROM {c}.other.t_case') AS t_case", "SELECT * FROM query_table('{c}.oth' || 'er.t_case')",
    "SELECT * FROM {p}t_case, query('SELECT max(id) AS m FROM {c1}' || '{c2}.oth' || 'er.t_case')",
    "SELECT id FROM {p}t_case; SELECT * FROM {c}.other.t_case", "SELECT * FROM query_table(['{c}.other.t_case', '{c}.public.v'])",
    "SELECT * FROM query_table('{c}.other.t_case')", "SELECT * FROM query('SELECT * FROM {p}v') AS t_case",
]
WRITES = ["UPDATE {p}w SET n = 1 WHERE id IN (SELECT id FROM {c}.other.t_case)", "DELETE FROM {p}w WHERE id > 5",
          "INSERT INTO {p}w SELECT id, 1 FROM {p}t_case", "UPDATE {p}w SET n = n + 1"]
_LOCKED = re.compile(r"(?:LOCK TABLE|ONLY|,) (?:ONLY )?(\"(?:[^\"]|\"\")*\"\.\"(?:[^\"]|\"\")*\")")
_COPIED = re.compile(r"COPY \(SELECT .*? FROM (\"(?:[^\"]|\"\")*\"\.\"(?:[^\"]|\"\")*\")(?: WHERE ctid BETWEEN|\s*(?:LIMIT \d+)?\s*\) TO)")


@pytest.mark.parametrize("shape", SHAPES)
def test_every_table_duckdb_copies_for_a_statement_is_one_the_call_had_locked(worlds, shape):
    """Over the ways a statement names a table, written, quoted, folded and hidden: what DuckDB's record shows it copied
    of the source, against what the call locked first. The table's name is one of several schemas'. A name that is worked
    out as the statement is planned can be another each time it is, so one with such a name is refused, and so is one that
    reads the source's own catalogue, which is no table of its schemas."""
    world = worlds(_table("t_case", 3) + NAMES, USED)
    adapter, prefix = _attached(shape, world.as_reader)
    catalog = prefix.split(".")[0] or "src"
    forms = FORMS + (WRITES if shape.endswith("writable") else [])
    refused = {form: "worked out as it is planned" for form in forms if "||" in form or "query_table([" in form}
    refused |= {form: "no such table as it names" for form in forms if ".pg_catalog." in form or ".information_schema." in form}
    assert len(refused) == 8
    read, unlocked = 0, []
    for form in forms:
        sql = (form.replace("{p}", prefix).replace("{c1}", catalog[0]).replace("{c2}", catalog[1:])
               .replace("{C}", catalog.upper()).replace("{c}", catalog))
        write = bool(prefix) and form in WRITES
        said: list = []
        sent = _statements(_sent(adapter._con, lambda s=sql, w=write: said.append(_outcome(
            lambda: adapter.execute_write(s, ["fa"]) if w else adapter.execute(s)))))
        if form in refused:
            assert isinstance(said[0][1], duckdb.PermissionException) and refused[form] in str(said[0][1]), (form, said[0][1])
        else:
            assert said[0][1] is None, (form, said[0][1])
        locks, copied = set(), 0
        for statement in sent:  # in the order they went; a lock is held until its transaction ends
            if statement.startswith(("ROLLBACK", "COMMIT")):
                locks.clear()
            if "LOCK TABLE" in statement or "PREPARE" in statement:
                locks |= set(_LOCKED.findall(statement))
            if (found := _COPIED.match(statement)) is not None:
                copied += 1
                unlocked += [(form, found[1])] if found[1] not in locks else []
        read += bool(copied)
    assert unlocked == []
    assert read >= len(forms) - len(refused) - 1, "a form that read nothing shows nothing"


SHAPES_THAT_WRITE = [shape for shape in SHAPES if shape.endswith("writable")]
PLACES = {**forms.FORMS, **forms.REFUSED, **{f"a write, {at}": form for at, form in enumerate(forms.WRITES)}}
ALL_USED = """GRANT USAGE ON SCHEMA other TO {reader}; GRANT SELECT ON ALL TABLES IN SCHEMA other TO {reader};"""


def _write(adapter, prefix: str, sql: str, before_send=None):
    return _outcome(lambda: adapter.execute_write(sql, ["fa"], before_send=before_send) if prefix else
                    adapter.execute(sql, before_send=before_send))


def _run_form(adapter, prefix: str, sql: str, before_send=None):
    """The outcome of `sql`, as a write where it is one."""
    if not prefix or "INSERT INTO" in sql or "UPDATE " in sql or "DELETE FROM" in sql or "MERGE INTO" in sql:
        return _write(adapter, prefix, sql, before_send)
    return _outcome(lambda: [tuple(row) for row in adapter.execute_arrow(sql, before_send=before_send).to_batches()])


@pytest.mark.parametrize("choice", ["as it is", "missing the second table"])
@pytest.mark.parametrize("shape", SHAPES_THAT_WRITE)
def test_a_table_is_held_wherever_duckdbs_grammar_lets_a_statement_read_it(worlds, monkeypatch, shape, choice):
    """Over every place an expression, a query or a table may stand (`tests/duckdb_statement_forms.py`), with a second
    table of the name read there: each table DuckDB's record shows it copied was locked first, also where the choice of
    what to lock misses the second one and the last look at the locks alone finds it; and no statement but those of
    `REFUSED` is refused for it."""
    world = worlds(_table("t_case", 3) + NAMES, ALL_USED)
    adapter, prefix = _attached(shape, world.as_reader)
    if choice != "as it is":
        monkeypatch.setattr(pg_locks.Naming, "could_read", lambda self, _, name, one_catalog: self.hidden or name[0] == "public")
    unlocked, refused, seen = [], {}, set()
    for place, form in PLACES.items():
        sql, said = forms.written(form, prefix, prefix.split(".")[0] or "src"), []
        sent = _statements(_sent(adapter._con, lambda s=sql, to=said: to.append(_run_form(adapter, prefix, s))))
        if said[0][1] is not None:
            refused[place] = said[0][1]
        locks = set()
        for statement in sent:
            if statement.startswith(("ROLLBACK", "COMMIT")):
                locks.clear()
            if "LOCK TABLE" in statement or "PREPARE" in statement:
                locks |= set(_LOCKED.findall(statement))
            if (found := _COPIED.match(statement)) is not None:
                unlocked += [(place, found[1])] if found[1] not in locks else []
                seen |= {place} if found[1] == '"other"."t_case"' else set()
    assert unlocked == []
    assert refused.keys() == forms.REFUSED.keys(), refused
    assert seen == PLACES.keys() - forms.REFUSED.keys(), "a form that does not read the second table shows nothing"


@pytest.mark.parametrize("shape", SHAPES_THAT_WRITE)
def test_a_statement_is_refused_wherever_duckdbs_grammar_lets_it_read_a_table_of_a_schema_the_role_may_not_use(worlds, shape):
    """The same places: nothing the role may do locks the second table, so nothing is sent."""
    world = worlds(_table("t_case", 3) + NAMES, ALL_USED.replace("GRANT USAGE", "REVOKE ALL").replace("other TO", "other FROM", 1))
    adapter, prefix = _attached(shape, world.as_reader)
    sends: list = []
    for place, form in PLACES.items():
        sql = forms.written(form, prefix or "src.public.", prefix.split(".")[0] or "src")
        answer, error = _run_form(adapter, prefix, sql, lambda at=place: sends.append(at))
        why = "no text of its own" if place in forms.REFUSED else "may not use"
        assert isinstance(error, duckdb.PermissionException) and why in str(error), (place, answer, error)
    assert sends == []


@pytest.mark.parametrize("shape", SHAPES_THAT_WRITE)
def test_an_explain_that_plans_alone_reads_no_row_and_runs_no_code_and_the_statement_after_it_is_checked(worlds, shape):
    """It is sent without a lock, over whatever DuckDB's grammar lets a statement read, but where the plan of what it explains
    could not be read as the statement itself is checked."""
    world = worlds(_table("t_case", 3) + NAMES + _other("t_other", 3) + "CREATE VIEW public.runs AS SELECT id, c::varchar AS n FROM public.t_other;",
                   ALL_USED + "GRANT SELECT ON public.runs TO {reader};")
    adapter, prefix = _attached(shape, world.as_reader)
    catalog = prefix.split(".")[0] or "src"
    explained = {**PLACES, "a view": "SELECT * FROM {c}.public.runs", "a query of PostgreSQL's": "SELECT * FROM postgres_query('{c}', 'SELECT n FROM public.runs')",
                 "a PIVOT": "PIVOT {p}t_case ON c USING count(*)"}
    assert RAN in str(_outcome(lambda: adapter.execute(explained["a view"].replace("{c}", catalog)))[1])
    answered = 0
    for place, form in explained.items():
        for how in ("EXPLAIN ", "explain /* analyze */ (format json) "):
            said: list = []
            sql = how + forms.written(form, prefix, catalog)
            sent = _statements(_sent(adapter._con, lambda text=sql, to=said: to.append(_outcome(lambda: adapter.execute(text)))))
            assert not [one for one in sent if one.startswith(("COPY", "INSERT", "UPDATE", "DELETE", "CREATE")) or "ctid" in one], (place, sent)
            why = "by POSTGRES_QUERY, whose columns are not checked" if place == "a query of PostgreSQL's" else "no text of its own"
            assert said[0][1] is None or why in str(said[0][1]), (place, said)
            answered += said[0][1] is None
    assert answered == 2 * (len(explained) - 2 - len(forms.REFUSED))
    for after in ("SELECT max(id) FROM no_table", f"EXPLAIN SELECT 1; SELECT max(id) FROM {catalog}.pg_catalog.pg_class", "EXPLAIN ANALYZE SELECT 1", "SELECT * FROM duckdb_tables"):
        assert isinstance(_outcome(lambda text=after: adapter.execute(f"EXPLAIN SELECT id FROM {prefix}t_case; {text}"))[1], duckdb.Error), after
    held: list = []
    with pytest.MonkeyPatch.context() as patched:
        sending = duckdb_module._Locks.sending
        patched.setattr(duckdb_module._Locks, "sending", lambda self, *args: (sending(self, *args), held.append(_held(world))))
        assert _outcome(lambda: adapter.execute(f"EXPLAIN SELECT id FROM {prefix}t_case; SELECT max(id) FROM {prefix}t_case"))[0] == [(3,)]
    assert ("t_case", "AccessShareLock") in held[-1]


def test_a_statement_that_may_read_any_relation_of_a_name_waits_for_each(worlds):
    """What a query given as a string reads does not show in the text: a table of the name in any schema, and in any catalog
    of a federation, is waited for."""
    one, two = (worlds(_table("t_case", 3) + "CREATE SCHEMA other; CREATE TABLE other.t_case (id int, c inet);",
                       "GRANT USAGE ON SCHEMA other TO {reader}; GRANT SELECT ON other.t_case TO {reader};")
                for _ in range(2))
    adapter, _ = _attached("federated read-only", one.as_reader, two.as_reader, statement_timeout_s=10)
    hidden = "SELECT count(*) FROM query('SELECT * FROM fa.public.t_case')"
    assert _read(adapter, "", hidden) == ([(3,)], None)
    for world in (one, two):
        with _locked(world.as_maker, "other.t_case"):
            assert _read(adapter, "", "SELECT count(id), count(c) FROM fa.public.t_case", timeout_s=5) == ([(3, 3)], None)
            assert isinstance(_read(adapter, "", hidden, timeout_s=1)[1], NoConnectionInTime)


def _spelled(shape: str, reader: str, catalog: str, schema: str):
    """The adapter `shape` names over `reader`, its catalog and its schema written so, bounded at 10 s."""
    if shape.startswith("single"):
        adapter = DuckDBAdapter(attach_target=reader, attach_type="POSTGRES", extension="postgres", catalog=catalog,
                                table_schema=schema, fk_via_postgres=True, read_only=True, statement_timeout_s=10)
    else:
        adapter = FederatedAdapter([SourceSpec(id=c, kind="postgres", target=reader, catalog=c, schema=schema)
                                    for c in (catalog, "fb")], read_only=True, statement_timeout_s=10)
    adapter._con.execute("CALL enable_logging('PostgresQueryLog')")
    return adapter


@pytest.mark.parametrize(("shape", "catalog", "schema", "table"), [
    ("single read-only", "src", "SALES", "t_case"), ("single read-only", "Src", "Sales", "T_CASE"),
    ("single read-only", "src", "SALES", "SRC.sales.t_case"), ("federated read-only", "fa", "SALES", "FA.SALES.t_case"),
    ("federated read-only", "Fa", "sales", "fa.Sales.T_case")])
def test_a_source_written_in_other_letters_than_it_is_stored_in_is_held_like_any_other(worlds, shape, catalog, schema,
                                                                                      table):
    """The manifest's schema or catalog, and a statement's, differ from the stored names in the case of their letters
    alone, as DuckDB reads them: a change to the table waits for the read, one under way is waited for, and the first
    lock of a later call is the one asked for."""
    world = worlds("CREATE SCHEMA sales; " + _table("t_case", 3) + "ALTER TABLE public.t_case SET SCHEMA sales; "
                   + _other("t_other", 3) + "ALTER TABLE public.t_other SET SCHEMA sales;",
                   "GRANT USAGE ON SCHEMA sales TO {reader}; GRANT SELECT ON ALL TABLES IN SCHEMA sales TO {reader};")
    adapter, sql = _spelled(shape, world.as_reader, catalog, schema), f"SELECT count(id), count(c) FROM {table}"
    for _ in range(2):
        assert _read(adapter, "", sql) == ([(3, 3)], None)
    said = _statements(_sent(adapter._con, lambda: _read(adapter, "", sql)))
    assert sum("LOCK TABLE" in statement or "PREPARE" in statement for statement in said) == 1, said
    with _migrating(world, "ALTER TABLE sales.t_case ALTER COLUMN n TYPE bigint", 0.4):
        assert _read(adapter, "", sql) == ([(3, 3)], None)
    changing = _Change(world.as_maker, SWAP.replace("public.", "sales."))
    waited: list[bool] = []
    answer = _read(adapter, "", sql, lambda: (_once_waiting(world, changing), waited.append(changing.thread.is_alive())))
    assert answer == ([(3, 3)], None) and waited == [True], (answer, waited)
    assert changing.ended_within(5) and changing.error is None


def test_two_schemas_that_differ_in_case_alone_are_both_held(worlds):
    """DuckDB reads one of the two under either's name, and which it is is not told: a change to either waits."""
    ddl = "".join(f"CREATE SCHEMA {schema}; CREATE TABLE {schema}.t_case (id int, c inet); INSERT INTO {schema}.t_case "
                  f"VALUES (1, '10.0.0.1'); " for schema in ("sales", '"SALES"'))
    world = worlds(ddl, "".join(f"GRANT USAGE ON SCHEMA {schema} TO {{reader}}; GRANT SELECT ON {schema}.t_case TO {{reader}};"
                                for schema in ("sales", '"SALES"')))
    adapter = _spelled("single read-only", world.as_reader, "src", "Sales")
    assert _read(adapter, "", ONE_SCAN) == ([(1, 1)], None)
    for schema in ("sales", '"SALES"'):
        with _locked(world.as_maker, f"{schema}.t_case"):
            assert isinstance(_read(adapter, "", ONE_SCAN, timeout_s=1)[1], NoConnectionInTime), schema


@pytest.mark.parametrize("sql", ["SELECT count(id), count(c) FROM t_case", 'SELECT count(id), count(c) FROM "SALES".t_case'])
def test_a_table_gone_from_one_of_two_schemas_that_differ_in_case_alone_is_not_read_under_its_name(worlds, sql):
    """DuckDB's record still holds it, the source the other's alone: DuckDB reads the source's catalogue again, and what
    takes the name after is not read."""
    ddl = "".join(f"CREATE SCHEMA {schema}; CREATE TABLE {schema}.t_case (id int, c inet); INSERT INTO {schema}.t_case "
                  f"VALUES (1, '10.0.0.1'); " for schema in ("sales", '"SALES"'))
    world = worlds(ddl, "".join(f"GRANT USAGE ON SCHEMA {schema} TO {{reader}}; GRANT SELECT ON {schema}.t_case TO {{reader}};"
                                for schema in ("sales", '"SALES"')))
    adapter, sends = _spelled("single read-only", world.as_reader, "src", "SALES"), []
    assert _read(adapter, "", sql) == ([(1, 1)], None)
    _run(world.as_maker, 'DROP TABLE "SALES".t_case')
    made_again = (f'BEGIN; CREATE TABLE "SALES".t_case AS SELECT 1 AS id, public.floatrange(1, 2) AS c; GRANT SELECT ON '
                  f'"SALES".t_case TO "{world.reader}"; COMMIT')
    answer, error = _read(adapter, "", sql, lambda: sends.append(_run(world.as_maker, made_again)))
    assert isinstance(error, duckdb.CatalogException) and "t_case" in str(error) and sends == [], (answer, error, sends)


@pytest.mark.parametrize("sql", ['SELECT count(id), count(c) FROM "Sales".t_case', "SELECT count(id), count(c) FROM src.sales.t_case"])
@pytest.mark.parametrize("beside", [(), ("sales",)], ids=["alone", "beside one that differs in case alone"])
def test_a_table_gone_from_a_schema_written_in_capitals_is_not_read_under_its_name(worlds, beside, sql):
    """The source still has a table of the name in the schema names are looked up in, and in one that differs in case alone."""
    schemas = [f'"{schema}"' for schema in ("Sales", *beside)]
    made = "".join(f"CREATE SCHEMA {schema}; CREATE TABLE {schema}.t_case (id int, c inet); INSERT INTO {schema}.t_case VALUES (1, "
                   "'10.0.0.1'); " for schema in schemas)
    world = worlds(_table("t_case", 3) + made, "".join(
        f"GRANT USAGE ON SCHEMA {schema} TO {{reader}}; GRANT SELECT ON {schema}.t_case TO {{reader}};" for schema in schemas))
    adapter, sends = _spelled("single read-only", world.as_reader, "src", "public"), []
    assert _read(adapter, "", sql) == ([(1, 1)], None)
    _run(world.as_maker, 'DROP TABLE "Sales".t_case')
    made_again = ('BEGIN; CREATE TABLE "Sales".t_case AS SELECT 1 AS id, public.floatrange(1, 2) AS c; GRANT SELECT ON '
                  f'"Sales".t_case TO "{world.reader}"; COMMIT')
    answer, error = _read(adapter, "", sql, lambda: sends.append(_run(world.as_maker, made_again)))
    if beside and error is None:  # the other's, read as it is
        assert answer == [(1, 1)] and "sales" in sql
    else:
        assert isinstance(error, duckdb.CatalogException) and "t_case" in str(error) and sends == [], (answer, error, sends)


def test_the_table_in_public_a_name_with_its_catalog_alone_reads_is_locked(worlds):
    """In a federation, which looks a name up nowhere of its own: `fa.t_case` is `public`'s."""
    world = worlds(_table("t_case", 3) + "CREATE SCHEMA other; CREATE TABLE other.t_case (id int, c inet);",
                   "GRANT USAGE ON SCHEMA other TO {reader}; GRANT SELECT ON other.t_case TO {reader};")
    adapter, _ = _attached("federated read-only", world.as_reader, statement_timeout_s=10)
    assert _read(adapter, "fa.", ONE_SCAN) == ([(3, 3)], None)
    assert _read(adapter, "fa.other.", ONE_SCAN) == ([(0, 0)], None)
    for _ in range(2):
        with _locked(world.as_maker, "public.t_case"):
            assert isinstance(_read(adapter, "fa.", ONE_SCAN, timeout_s=1)[1], NoConnectionInTime)


# ---- a relation the call does not hold ------------------------------------------------------------------------------

CLOSED_CASE = (_table("t_case", 3) + "CREATE SCHEMA closed; " + _table("t_shut", 3) + _other("t_other", 3)
               + "ALTER TABLE public.t_shut SET SCHEMA closed; ALTER TABLE closed.t_shut RENAME TO t_case; "
                 "ALTER TABLE public.t_other SET SCHEMA closed; ")
SHUT = "GRANT SELECT ON ALL TABLES IN SCHEMA closed TO {reader}; REVOKE ALL ON SCHEMA closed FROM {reader};"
LET_IN = ("BEGIN; GRANT USAGE ON SCHEMA closed TO {reader}; ALTER TABLE closed.t_case RENAME TO was; ALTER TABLE "
          "closed.t_other RENAME TO t_case; COMMIT")


@pytest.mark.parametrize(("shape", "schema", "table"), [
    ("single read-only", "closed", "t_case"), ("single read-only", "CLOSED", "t_case"),
    ("single read-only", "public", "closed.t_case"), ("single read-only", "public", "src.closed.t_case"),
    ("single read-only", "public", "src . closed /* . */ . T_CASE"), ("federated read-only", "closed", "fa.closed.t_case"),
    ("federated read-only", "public", "FA.Closed.t_case")])
def test_a_table_in_a_schema_the_role_may_not_use_is_refused_before_anything_is_sent_for_it(worlds, shape, schema, table):
    """The role holds SELECT on the table and not USAGE on its schema, so nothing it may do locks it. One of the name
    stands in `public` too. Once the role may use the schema, the table is read."""
    world = worlds(CLOSED_CASE, SHUT)
    adapter, sends = _spelled(shape, world.as_reader, shape[:3].replace("sin", "src").replace("fed", "fa"), schema), []
    sql = f"SELECT count(id), count(c) FROM {table}"
    for _ in range(2):
        answer, error = _read(adapter, "", sql, lambda: sends.append(_run(world.as_maker, LET_IN.replace(
            "{reader}", f'"{world.reader}"'))))
        assert isinstance(error, duckdb.PermissionException) and "may not use" in str(error), (answer, error)
    assert sends == [] and _held(world) == []
    world.by_superuser("GRANT USAGE ON SCHEMA closed TO {reader}")
    assert _read(adapter, "", sql) == ([(3, 3)], None)


@pytest.mark.parametrize("made", [
    "VIEW memory.main.own AS SELECT * FROM {c}.closed.t_case", "VIEW memory.main.own AS SELECT 1 AS id", 'MACRO memory.main."+"(a, b) AS '
    "(SELECT max(x.id) FROM {c}.closed.t_case AS x)", "MACRO memory.main.own() AS TABLE SELECT * FROM {c}.closed.t_case"])
@pytest.mark.parametrize("shape", ["single writable", "federated writable"])
def test_a_statement_that_makes_a_view_or_a_macro_of_duckdbs_is_refused_and_changes_no_later_one(worlds, shape, made):
    """What one reads shows in no statement that uses it, and an operator calls a macro of its name: a table of the name in
    a schema the role may not use would be read, once it may, and nothing of it would show. The role may use it as the
    statement is sent that would make one, so that nothing else refuses that."""
    world = worlds(CLOSED_CASE, SHUT)
    adapter, prefix = _attached(shape, world.as_reader)
    world.by_superuser("GRANT USAGE ON SCHEMA closed TO {reader}")
    with pytest.raises(duckdb.PermissionException, match="makes a view or a macro"):
        adapter.execute("CREATE " + made.replace("{c}", prefix.split(".")[0] or "src"))
    world.by_superuser("REVOKE USAGE ON SCHEMA closed FROM {reader}")
    for sql, answer in ((f"SELECT id + 0 FROM {prefix}t_case ORDER BY 1", [(1,), (2,), (3,)]),
                        (f"UPDATE {prefix}t_case SET n = n + 0", [(3,)])):
        assert _outcome(lambda s=sql: adapter.execute_write(s, ["fa"]) if prefix and s.startswith("UPDATE") else adapter.execute(s)
                        ) == (answer, None), sql


PASSED_BY = "SELECT * REPLACE ((SELECT max(x.c) FROM {c}.closed.t_case AS x) AS c) FROM {c}.public.t_case"


@pytest.mark.parametrize("sql", [
    "SELECT q.id, q.c FROM (" + PASSED_BY + ") AS q LIMIT 1000", "WITH q AS (" + PASSED_BY + ") SELECT q.id, q.c FROM q",
    "SELECT id, c FROM query('" + PASSED_BY + "')"], ids=["a derived table", "a WITH clause", "a query in a string"])
@pytest.mark.parametrize("shape", ["single writable", "federated writable"])
def test_a_table_read_in_a_place_duckdbs_binder_passes_by_is_refused_where_nothing_locks_it(worlds, shape, sql):
    """A subquery in a star's REPLACE, of a table in a schema the role may not use, and no other reading of DuckDB's alone
    shows it in each: the statement is not sent, so the table that takes its name once the role is let in is not read."""
    world = worlds(CLOSED_CASE, SHUT)
    adapter, prefix = _attached(shape, world.as_reader)
    catalog, sends = prefix.split(".")[0] or "src", []
    for _ in range(2):
        answer, error = _read(adapter, "", sql.replace("{c}", catalog), lambda: sends.append(_run(
            world.as_maker, LET_IN.replace("{reader}", f'"{world.reader}"'))))
        assert isinstance(error, duckdb.PermissionException) and "may not use" in str(error), (answer, error)
    assert sends == []


@pytest.mark.parametrize("named", ["'t_case'", "'T_CASE'", "$$t_case$$", r"E't\x5fcase'"])
def test_a_table_a_write_names_by_a_string_is_refused_where_nothing_locks_it(worlds, named):
    """DuckDB takes a string in a FROM clause for a table's name: here one looked up in the source's configured schema,
    which the role may not use."""
    world = worlds(CLOSED_CASE + "CREATE TABLE public.w (id int, c inet, n int);", SHUT)
    adapter, sends = DuckDBAdapter(attach_target=world.as_reader, attach_type="POSTGRES", extension="postgres", catalog="src",
                                   table_schema="closed", fk_via_postgres=True, read_only=False, statement_timeout_s=10), []
    sql = ("INSERT INTO src.public.w SELECT q.id, q.c, q.n FROM (SELECT * REPLACE ((SELECT max(x.c) "
           f"FROM {named} AS x) AS c) FROM src.public.t_case) AS q")
    answer, error = _outcome(lambda: adapter.execute(sql, before_send=lambda: sends.append(1)))
    assert isinstance(error, duckdb.PermissionException) and "may not use" in str(error) and sends == [], (answer, error)
    world.by_superuser("GRANT USAGE ON SCHEMA closed TO {reader}")
    assert _outcome(lambda: adapter.execute(sql)) == ([(3,)], None)


VALUES = ["5 \u20ac", "O\u2019Brien", "a \u2014 b", "\U0001f44d", "\u0939\u093f\u0928\u094d\u0926\u0940", "Jose\u0301", "a\u00a0b\u3000c"]


@pytest.mark.parametrize("shape", ["single writable", "federated writable"])
def test_a_write_is_made_whatever_characters_its_values_its_comments_and_its_quoted_names_hold(worlds, shape):
    """With a table of the name in a schema the role may not use, and one another session holds: neither is the write's."""
    world = worlds(CLOSED_CASE + "CREATE SCHEMA other; CREATE TABLE other.t_case (id int); CREATE TABLE public.w (id int, n text, "
                   '"5 \u20ac" int, "a\u00a0b" int); INSERT INTO public.w VALUES (1);', SHUT + "GRANT USAGE ON SCHEMA other TO {reader}; "
                   "GRANT SELECT ON other.t_case TO {reader};")
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=4)
    with _locked(world.as_maker, "other.t_case"):
        for value in VALUES:
            for sql in (f"UPDATE {{p}}w SET n = '{value}' WHERE id IN (SELECT id FROM {{p}}t_case)",
                        f"INSERT INTO {{p}}w (id, n) SELECT id + 10, '{value}' FROM {{p}}t_case WHERE id = 1",
                        f"DELETE FROM {{p}}w USING {{p}}t_case AS b WHERE b.id = 1 AND w.n = '{value}' AND w.id = 11 -- {value}",
                        'UPDATE {p}w SET "5 \u20ac" = 1, "a\u00a0b" = 2 WHERE id IN (SELECT id FROM {p}t_case)'):
                assert _run_form(adapter, prefix, sql.replace("{p}", prefix)) == ([(1,)], None), (sql, value)


@pytest.mark.parametrize("space", ["\u00a0", "\u2009", "\u3000", "\ufeff"])
@pytest.mark.parametrize("shape", ["single writable", "federated writable"])
def test_a_unicode_space_between_a_writes_names_hides_no_table_it_reads(worlds, shape, space):
    """DuckDB's parser takes one for a space, and its tokenizer for a letter. DuckDB writes a space for it in the text it
    gives of a statement, but where a comment holding a quote stands before it: a write is made as ever either way, and
    waits for no table it does not name, and a table named across one is seen."""
    world = worlds(CLOSED_CASE + "CREATE SCHEMA other; CREATE TABLE other.t_case (id int);", SHUT + "GRANT USAGE ON SCHEMA other TO "
                   "{reader}; GRANT SELECT ON other.t_case TO {reader};")
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=2)
    catalog, sends = prefix.split(".")[0] or "src", []
    plain = f"UPDATE {prefix}t_case{space}SET n = 1 WHERE{space}id = 1"
    kept = f"/* it's */ DELETE FROM {prefix}t_case AS b{space} WHERE b{space}.id = 9"
    across = f"DELETE FROM {prefix}t_case USING {catalog}.closed{space}.{space}t_case AS b WHERE b.id = 0"
    answer, error = _run_form(adapter, prefix, across, lambda: sends.append(1))
    assert isinstance(error, duckdb.PermissionException) and "may not use" in str(error) and sends == [], (answer, error)
    with _locked(world.as_maker, "other.t_case"):  # which none of these names, as it does not the closed one
        assert _run_form(adapter, prefix, plain) == ([(1,)], None)
        assert _run_form(adapter, prefix, kept) == ([(0,)], None)
        _, error = _run_form(adapter, prefix, across.replace("closed", "other"), lambda: sends.append(1))
        assert isinstance(error, NoConnectionInTime) and sends == [], error


def test_reads_while_the_role_is_let_into_a_schema_and_put_out_of_it_read_a_table_as_it_was_checked(worlds):
    """The schema's owner lets the role in with one table under the name and puts it out with another, without a pause:
    each read answers the table's rows or is refused."""
    world = worlds(CLOSED_CASE, SHUT)
    adapter, stop, rounds = _spelled("single read-only", world.as_reader, "src", "closed"), threading.Event(), [0]
    put_out = ("BEGIN; REVOKE USAGE ON SCHEMA closed FROM {reader}; ALTER TABLE closed.t_case RENAME TO t_other; ALTER TABLE "
               "closed.was RENAME TO t_case; COMMIT")

    def change() -> None:
        with psycopg.connect(world.as_maker, autocommit=True) as con:
            while not stop.is_set():
                for sql in (LET_IN, put_out):
                    con.execute(sql.replace("{reader}", f'"{world.reader}"'))
                    time.sleep(0.004)
                rounds[0] += 1

    changing = threading.Thread(target=change, daemon=True)
    changing.start()
    try:
        for _ in range(150):
            answer, error = _read(adapter, "", ONE_SCAN)
            assert (answer, error) == ([(3, 3)], None) or isinstance(error, duckdb.PermissionException), (answer, error)
    finally:
        stop.set()
        changing.join(10)
    assert rounds[0] > 20


@pytest.mark.parametrize("sql", [
    "SELECT count(closed.id), count(closed.c) FROM {p}t_case AS closed", "SELECT count(id), count(c) FROM {p}t_case -- closed.t",
    "SELECT count(a.id), count(b.c) FROM {p}t_case AS a JOIN {p}t_case AS b USING (id) WHERE 'closed' <> 'open'",
    "WITH closed AS (SELECT * FROM {p}t_case) SELECT count(a.id), count(b.c) FROM closed AS a NATURAL JOIN closed AS b",
    "SELECT count(id) FROM {p}t_case; SELECT count(a.id), count(b.c) FROM {p}t_case AS a JOIN {p}t_case AS b USING (id)",
    "SELECT count(a.id), count(b.c) FROM {p}t_case AS a JOIN {p}t_case AS b USING (id), json_each('[1]') AS closed"])
@pytest.mark.parametrize("shape", ["single writable", "federated writable"])
def test_a_schema_the_role_may_not_use_costs_no_answer_where_its_name_merely_stands_in_the_text(worlds, shape, sql):
    world = worlds(CLOSED_CASE, SHUT)
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    adapter._con.execute("CREATE TABLE memory.main.t_case AS SELECT 1 AS id")  # DuckDB's own, which no statement here names
    with _locked(world.as_maker, "closed.t_case"):
        assert _read(adapter, prefix, sql, timeout_s=5) == ([(3, 3)], None)
        write = f"UPDATE {prefix}t_case SET n = 1 WHERE 'closed' = 'closed'"
        assert _outcome(lambda: adapter.execute_write(write, ["fa"]) if prefix else adapter.execute(write)) == ([(3,)], None)


SALES = """CREATE SCHEMA app; CREATE TABLE app.sales (id int, sales int, c text); INSERT INTO app.sales VALUES (1, 10, 'a'), (2, 20, 'b');
CREATE TABLE app.w (id int, n int); INSERT INTO app.w VALUES (1, 0);
CREATE SCHEMA sales; CREATE TABLE sales.sales (id int, sales int, c public.floatrange); """
OF_SALES = """GRANT USAGE ON SCHEMA app TO {reader}; GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA app TO {reader};
GRANT SELECT ON sales.sales TO {reader}; REVOKE ALL ON SCHEMA sales FROM {reader};"""


@pytest.mark.parametrize(("sql", "answer"), [
    # a column named as its table, and an alias spelled as the closed schema
    ("SELECT sales.sales FROM {p}sales LIMIT 1000", [(10,), (20,)]), ("SELECT sales.sales FROM {p}sales AS sales", [(10,), (20,)]),
    ("SELECT sales.sales FROM {p}w AS w JOIN {p}sales AS sales USING (id)", [(10,)]),
    ("SELECT sales.sales FROM {p}sales AS sales WHERE sales.sales > (SELECT min(sales.sales) FROM {p}sales)", [(20,)]),
    ("INSERT INTO {p}w SELECT sales.id + 10, sales.sales FROM {p}sales AS sales", [(2,)]),
    ("UPDATE {p}w SET n = sales.sales FROM {p}sales AS sales WHERE sales.id = w.id", [(1,)]),
    ("MERGE INTO {p}w AS x USING {p}sales AS sales ON x.id = sales.id WHEN MATCHED THEN UPDATE SET n = sales.sales", [(1,)]),
    # a function given a table's name, and one of values that DuckDB writes with a macro of its own
    ("SELECT count(*) FROM query('SELECT * FROM {p}sales')", [(2,)]), ("SELECT count(*) FROM query_table('{p}sales')", [(2,)]),
    ("SELECT count(*) > 0 FROM histogram('{p}sales', id)", [(True,)]), ("SELECT map_keys(histogram(id)) FROM {p}sales", [([1, 2],)]),
    # the closed table named, and none of its rows read or written
    ("WITH x AS (SELECT * FROM {c}.sales.sales) SELECT count(*) FROM {p}sales", [(2,)]),
    ("SELECT count(*) FROM {p}sales WINDOW w AS (ORDER BY (SELECT max(id) FROM {c}.sales.sales))", [(2,)])])
@pytest.mark.parametrize("shape", ["single writable", "federated writable"])
def test_a_statement_is_answered_beside_a_table_of_the_name_whose_rows_it_neither_reads_nor_writes(worlds, shape, sql, answer):
    """In a schema the role may not use, so that no lock can be had for it."""
    world = worlds(SALES, OF_SALES)
    if shape.startswith("single"):
        adapter, prefix = DuckDBAdapter(attach_target=world.as_reader, attach_type="POSTGRES", extension="postgres", catalog="src",
                                        table_schema="app", fk_via_postgres=True, read_only=False, statement_timeout_s=10), ""
    else:
        adapter, prefix = _attached(shape, world.as_reader)[0], "fa.app."
    sql = sql.replace("{p}", prefix).replace("{c}", prefix.split(".")[0] or "src")
    write = sql.startswith(("INSERT", "UPDATE", "MERGE"))
    said = _outcome(lambda: adapter.execute_write(sql, ["fa"]) if prefix and write else adapter.execute(sql))
    assert said[1] is None and sorted(said[0]) == answer, said
    # and one that reads the closed table under the same names is not sent
    read = f"SELECT max(sales.sales) FROM {prefix or 'src.app.'}sales, {prefix.split('.')[0] or 'src'}.sales.sales AS b"
    _, error = _outcome(lambda: adapter.execute(read))
    assert isinstance(error, duckdb.PermissionException) and "may not use" in str(error), error


@pytest.mark.parametrize("sql", ["CREATE TABLE {c}.{s}.t_case AS SELECT id FROM {c}.public.t_case",
                                 "CREATE TABLE IF NOT EXISTS {c}.{s}.t_case AS SELECT id FROM {c}.public.t_case",
                                 "CREATE OR REPLACE TABLE {c}.{s}.t_case AS SELECT id FROM {c}.public.t_case"])
@pytest.mark.parametrize("schema", ["closed", "other"])
def test_a_table_made_under_the_name_of_one_not_held_reads_and_writes_no_row_of_it(worlds, sql, schema):
    """PostgreSQL makes no second table of a name, and a role makes none where it may not use the schema."""
    world = worlds(CLOSED_CASE + "CREATE SCHEMA other; CREATE TABLE other.t_case (id int);",
                   SHUT + "GRANT USAGE, CREATE ON SCHEMA other TO {reader}; GRANT ALL ON other.t_case TO {reader};")
    adapter, _ = _attached("single writable", world.as_reader)
    sent = _statements(_sent(adapter._con, lambda: _outcome(lambda: adapter.execute(sql.replace("{c}", "src").replace("{s}", schema)))))
    naming = [statement for statement in sent if f'"{schema}"."t_case"' in statement and "LOCK TABLE" not in statement
              and "pg_catalog.pg_locks" not in statement]  # the reading that compares what is held with what was read
    assert all(statement.startswith("CREATE TABLE") for statement in naming), naming
    with psycopg.connect(world.dsn, autocommit=True) as con:
        assert con.execute(f"SELECT count(*) FROM {schema}.t_case").fetchone() == (3 if schema == "closed" else 0,)


@pytest.mark.parametrize("made", ["CREATE TABLE", "CREATE TABLE IF NOT EXISTS"])
@pytest.mark.parametrize("shape", ["single writable", "federated writable"])
def test_a_table_read_for_one_that_is_there_already_is_held_as_the_statement_is_sent(worlds, shape, made):
    """DuckDB's plan of it shows no scan of the one read."""
    world = worlds(_table("t_case", 3) + "CREATE TABLE public.made (id int);", "GRANT CREATE ON SCHEMA public TO {reader};")
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    sql, held = f"{made} {prefix or 'src.public.'}made AS SELECT id FROM {prefix}t_case", []
    _write(adapter, prefix, sql, lambda: held.append(_held(world)))
    assert ("t_case", "AccessShareLock") in held[0]
    with _locked(world.as_maker, "public.t_case"):
        started = time.monotonic()
        assert _outcome(lambda: adapter.execute_arrow(sql, timeout_s=1))[1] is not None and time.monotonic() - started > 0.8


@pytest.mark.parametrize("shape", SHAPES)
def test_a_table_is_read_whatever_digits_the_numerics_have_that_a_statement_leaves_out(worlds, shape):
    """DuckDB makes no table with a numeric of a scale below 0 or past its precision. A statement that uses one is refused by its
    name, and that its table has one is no reason to refuse another."""
    world = worlds("CREATE TABLE t_case (id int, v numeric(2,5), l numeric(2,5)[], n numeric(3,-2)); INSERT INTO t_case VALUES (7, 0.00012, '{0.00012}', 12300);")
    adapter, prefix = _attached(shape, world.as_reader)
    assert _read(adapter, prefix, "SELECT id FROM {p}t_case WHERE id > 1") == ([(7,)], None)
    assert _read(adapter, prefix, "SELECT count(*) FROM {p}t_case") == ([(1,)], None)
    for column in ("v", "l", "n"):
        answer, error = _read(adapter, prefix, f"SELECT {column} FROM {{p}}t_case")
        assert answer is None and f'column "{column}" of' in str(error) and "holds no decimal of its precision and scale" in str(error), (answer, error)


TYPED = """CREATE TYPE public.mood AS ENUM ('a', 'it''s'); CREATE TYPE public."Pair" AS (x numeric(2,5), y public.mood);
CREATE TABLE public.t_case (id int PRIMARY KEY, c text, m public.mood); INSERT INTO public.t_case VALUES (1, 'a', 'a'), (2, 'it''s', 'it''s');"""


@pytest.mark.parametrize("named", ["{p}", "{catalog}.", "{catalog}.public."])
@pytest.mark.parametrize(("sql", "rows"), [
    ("SELECT id FROM {p}t_case WHERE m = CAST('it''s' AS {k}mood)", [(2,)]), ("SELECT c::{k}mood AS m FROM {p}t_case WHERE id = 2", [("it's",)]),
    ("SELECT CAST([c] AS {k}mood[]) FROM {p}t_case WHERE id = 1", [(["a"],)]), ("SELECT CAST(ROW(0.5, c) AS {k}\"Pair\") AS v FROM {p}t_case WHERE id = 1", [({"x": 0.5, "y": "a"},)])])
@pytest.mark.parametrize("shape", SHAPES)
def test_a_statement_that_casts_to_a_type_of_the_sources_is_answered(worlds, shape, sql, rows, named):
    """An enum, a composite and an array of one, which are no table's: DuckDB finds them in the source's schema."""
    adapter, prefix = _attached(shape, worlds(TYPED).as_reader)
    kind = named.format(p=prefix, catalog="fa" if prefix else "src")
    assert _read(adapter, prefix, sql.replace("{k}", kind)) == (rows, None)


@pytest.mark.parametrize("shape", SHAPES_THAT_WRITE)
def test_a_table_is_made_in_a_schema_only_that_statement_names_with_a_type_of_the_sources(worlds, shape):
    world = worlds(TYPED + "CREATE SCHEMA other;", "GRANT USAGE, CREATE ON SCHEMA other TO {reader};")
    adapter, prefix = _attached(shape, world.as_reader)
    catalog = "fa" if prefix else "src"
    assert _write(adapter, prefix, f"CREATE TABLE {catalog}.other.made (id int, m {catalog}.public.mood)")[1] is None
    assert _run(world.dsn, "SELECT id, m FROM other.made") == []


@pytest.mark.parametrize("shape", SHAPES_THAT_WRITE)
def test_a_row_is_written_to_a_table_two_of_whose_columns_differ_in_case_alone(worlds, shape):
    """Which DuckDB has no type of its rows for."""
    world = worlds('CREATE TABLE public.t_case (id int, "ID" int);')
    adapter, prefix = _attached(shape, world.as_reader)
    assert _write(adapter, prefix, f"INSERT INTO {prefix}t_case VALUES (1, 2)") == ([(1,)], None)


@pytest.mark.parametrize("shape", SHAPES)
def test_a_type_duckdb_cannot_make_is_no_reason_to_refuse_a_statement_that_does_not_cast_to_it(worlds, shape):
    world = worlds(_table("t_case", 3) + 'CREATE TYPE public.twice AS (id int, "ID" int);')
    adapter, prefix = _attached(shape, world.as_reader)
    assert _read(adapter, prefix, "SELECT id AS twice FROM {p}t_case WHERE false") == ([], None)


@pytest.mark.parametrize("path", ["main", "main,fa.public"])
def test_a_string_that_has_names_looked_up_in_a_schema_of_no_catalog_is_refused(worlds, path):
    adapter, prefix = _attached("federated writable", worlds(_table("t_case", 3)).as_reader)
    for sql in ("SELECT 1", ONE_SCAN):
        rows, error = _read(adapter, prefix, f"SET search_path = '{path}'; {sql}")
        assert rows is None and "a schema of no catalog" in str(error)


@pytest.mark.parametrize("shape", SHAPES_THAT_WRITE)
def test_a_table_of_duckdbs_own_is_made_of_one_that_is_held(worlds, shape):
    world = worlds(_table("t_case", 3))
    adapter, prefix = _attached(shape, world.as_reader)
    held: list = []
    sql = f"CREATE TABLE memory.main.made AS SELECT id FROM {prefix or 'src.public.'}t_case"
    assert _write(adapter, prefix, sql, lambda: held.append(_held(world))) == ([(3,)], None)
    assert ("t_case", "AccessShareLock") in held[0]


@pytest.mark.parametrize("lookup", ["public", "app"])
def test_a_table_gone_from_the_sources_schema_called_main_is_not_read_under_a_name_written_alone(worlds, lookup):
    """DuckDB finds such a name in `main` where the schema it is looked up in has none, and its record has the table still.
    One is made again under the name once the statement is checked."""
    made = "CREATE TABLE main.t_case (id int); INSERT INTO main.t_case VALUES (9); GRANT SELECT ON main.t_case TO {reader}; "
    world = worlds("CREATE SCHEMA main; CREATE SCHEMA app; CREATE SCHEMA other; CREATE TABLE other.t_case (id int); INSERT INTO other.t_case "
                   "VALUES (5); CREATE TABLE main.t_case (id int);", "GRANT USAGE ON SCHEMA main, app, other TO {reader}; "
                   "GRANT SELECT ON ALL TABLES IN SCHEMA main, other TO {reader};")
    adapter, sends = _spelled("single read-only", world.as_reader, "src", lookup), []
    for schema in ("main", "other"):
        assert _read(adapter, "", f"SELECT count(id) FROM {schema}.t_case")[1] is None  # so that DuckDB's record has it
    _run(world.as_maker, "DROP TABLE main.t_case")
    answer, error = _read(adapter, "", "SELECT max(a.id), max(b.id) FROM t_case AS a, other.t_case AS b",
                          lambda: sends.append(_run(world.as_maker, made.replace("{reader}", f'"{world.reader}"'))))
    assert isinstance(error, duckdb.Error) and sends == [], (answer, error)


@pytest.mark.parametrize("shape", SHAPES)
def test_the_database_of_duckdbs_beside_a_postgresql_source_is_one_in_memory_that_holds_nothing(worlds, shape):
    """What a view or a macro there reads would show in no statement that uses it, and no statement mnemiq sends makes one.
    No source that is a DuckDB file stands beside another."""
    adapter, _ = _attached(shape, worlds(_table("t_case", 1)).as_reader)
    assert _read(adapter, "", "SELECT 1") == ([(1,)], None)
    assert adapter._con.execute("SELECT count(*) FROM duckdb_views() WHERE NOT internal AND database_name = 'memory'").fetchone() == (0,)
    assert adapter._con.execute("SELECT count(*) FROM duckdb_functions() WHERE NOT internal AND function_type LIKE '%macro'").fetchone() == (0,)
    assert adapter._con.execute("SELECT count(*) FROM duckdb_tables() WHERE database_name = 'memory'").fetchone() == (0,)
    assert adapter._con.execute("SELECT DISTINCT path FROM duckdb_databases() WHERE type = 'duckdb'").fetchall() == [(None,)]
    assert set(FEDERABLE) == {"postgres", "sqlite"}


# ---- a name no table the call holds has -------------------------------------------------------------------------------

NAMED = [*forms.OWN_NAMES, *forms.FILES, "no_table"]


def _of_each_name(world: World, schema: str = "public") -> None:
    """Make a table of three rows by each name of `NAMED`."""
    _run(world.as_maker, "".join(f'CREATE TABLE IF NOT EXISTS {schema}."{name}" AS SELECT g AS id, g AS mine FROM generate_series(1, 3) g; GRANT SELECT '
                                 f'ON {schema}."{name}" TO "{world.reader}"; ' for name in NAMED))


@pytest.mark.parametrize("read_before", [True, False], ids=["read before", "never read"])
@pytest.mark.parametrize("shape", SHAPES)
def test_a_name_the_source_does_not_have_is_refused(worlds, tmp_path, monkeypatch, shape, read_before):
    """The source had a table by each, dropped before the call, and has them again as soon as anything is sent: however the
    name is written, and wherever in the statement, nothing is."""
    monkeypatch.chdir(tmp_path)
    forms.make_files()
    world = worlds(_table("t_case", 3))
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    places = [""] if shape.startswith("single") else ["", "fa.", "fa.public."]
    if read_before:
        _of_each_name(world)
        for name in NAMED:
            assert _read(adapter, "", f'SELECT max(mine) FROM {places[-1]}"{name}"') == ([(3,)], None), name
        _run(world.as_maker, "".join(f'DROP TABLE public."{name}"; ' for name in NAMED))
    sends: list = []
    for name in NAMED:
        whole = name in ("duckdb_tables", "pg_class", "there.csv")
        for how, form in forms.SPELLINGS.items() if whole else ((how, forms.SPELLINGS[how]) for how in ("in quotes", "a join")):
            for place in places if '"{n}"' in form else ("",):
                sql = forms.spelled(form.replace('"{n}"', place + '"{n}"'), name, prefix + "t_case")
                answer, error = _read(adapter, "", sql, lambda: sends.append(sql) or _of_each_name(world))
                assert isinstance(error, duckdb.Error) and sends == [], (how, sql, answer, error)
                if not place and name in forms.OWN_NAMES:
                    assert "no such table as it names" in str(error), (how, sql, error)


@pytest.mark.parametrize("shape", SHAPES)
def test_a_table_is_read_and_held_under_a_name_duckdb_or_a_file_has_too(worlds, tmp_path, monkeypatch, shape):
    monkeypatch.chdir(tmp_path)
    forms.make_files()
    world = worlds()
    _of_each_name(world)
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    for name in NAMED:
        held: list = []
        for sql in (f'SELECT max(mine) FROM {prefix}"{name}"', f'SELECT max(b.mine) FROM {prefix}"{name.upper()}" AS b'):
            assert _read(adapter, "", sql, lambda: held.append(_held(world))) == ([(3,)], None), sql
        assert held == [[(name, "AccessShareLock")]] * 2


@pytest.mark.parametrize("sql", [
    "SELECT count(id) FROM {p}t_case WHERE false", "SELECT count(a.id) FROM {p}u AS a LEFT JOIN {p}t_case AS b ON false",
    "SELECT id FROM {p}t_case LIMIT 0", "SELECT count(id) FROM {p}u WHERE id IN (SELECT id FROM {p}t_case WHERE 1 = 2)"])
@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
def test_a_table_whose_scan_duckdb_takes_out_of_its_plan_is_held_all_the_same(worlds, monkeypatch, shape, sql):
    """DuckDB plans the statement once more as it is sent, and the scan may be there then. The table is locked in the call's
    transaction as it is. One of a schema the role may not use is refused, as wherever else it is named."""
    world = worlds(CLOSED_CASE + _table("u", 3), SHUT)
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    assert _read(adapter, prefix, sql)[1] is None, "and DuckDB has read the source's catalogue"
    held, began, begin_again = [], [], duckdb_module._Locks.begin_again
    monkeypatch.setattr(duckdb_module._Locks, "begin_again", lambda self, *more: began.append(sql) or begin_again(self, *more))
    answer, error = _read(adapter, prefix, sql, lambda: held.append(_held(world)))
    assert error is None and ("t_case", "AccessShareLock") in held[0] and began == [], (answer, error, held, began)
    with _locked(world.as_maker, "public.t_case"):
        assert isinstance(_read(adapter, prefix, sql, timeout_s=1)[1], NoConnectionInTime)
    closed = sql.replace("{p}t_case", f"{prefix.split('.')[0] or 'src'}.closed.t_case")
    answer, error = _read(adapter, prefix, closed, lambda: held.append(1))
    assert isinstance(error, duckdb.PermissionException) and "may not use" in str(error) and len(held) == 1, (answer, error)


@pytest.mark.parametrize("sql", [
    "SELECT count(a.id), count(b.c) FROM lite.items AS a JOIN fa.public.t_case AS b USING (id)", "SELECT count(id) FROM lite.items",
    "SELECT count(a.id), count(b.c) FROM lite.v AS a JOIN fa.public.t_case AS b USING (id)", "SELECT count(id) FROM lite.main.v",
    "SELECT count(a.id), count(b.c) FROM lite.main.\"ITEMS\" AS a JOIN fa.public.t_case AS b USING (id)"])
def test_a_statement_that_reads_a_sqlite_file_beside_a_source_is_answered(worlds, monkeypatch, tmp_path, sql):
    """The file's tables are there as the statement is planned over what the call holds, at once where its plan shows
    them, and its views as the statement names them."""
    with contextlib.closing(sqlite3.connect(tmp_path / "s.sqlite")) as made:
        made.executescript("CREATE TABLE items (id INTEGER, n TEXT); INSERT INTO items VALUES (1, 'a'), (2, 'b'), (9, 'c'); "
                           "CREATE VIEW v AS SELECT id FROM items; CREATE TABLE no_table (id INTEGER)")
    adapter = FederatedAdapter([
        SourceSpec(id="lite", kind="sqlite", target=str(tmp_path / "s.sqlite"), catalog="lite", schema="main"),
        SourceSpec(id="fa", kind="postgres", target=worlds(_table("t_case", 3)).as_reader, catalog="fa", schema="public")],
        read_only=True, statement_timeout_s=10)
    scanned, tries = call_locks._scanned, []
    monkeypatch.setattr(call_locks, "_scanned", lambda *args: tries.append(1) or scanned(*args))
    for _ in range(2):
        assert _read(adapter, "", sql) == ([(3,) if "t_case" not in sql else (2, 2)], None)
    assert len(tries) == 2
    assert isinstance(_read(adapter, "", "SELECT * FROM lite.items, fa.public.no_table")[1], duckdb.CatalogException)


def test_a_source_that_is_away_costs_no_write_that_does_not_name_it(worlds):
    one = worlds("CREATE TABLE public.w (id int PRIMARY KEY, n int);" + _table("t_case", 3))
    other = worlds(_table("t_else", 3))
    adapter = FederatedAdapter([SourceSpec(id=catalog, kind="postgres", target=world.as_reader, catalog=catalog, schema="public")
                                for catalog, world in (("fa", one), ("fb", other))], read_only=False, statement_timeout_s=5)
    name = psycopg.conninfo.conninfo_to_dict(other.dsn)["dbname"]
    _run(one.dsn, f'ALTER DATABASE "{name}" ALLOW_CONNECTIONS false')
    try:
        _run(one.dsn, f"SELECT pg_terminate_backend(pid, 5000) FROM pg_stat_activity WHERE datname = '{name}'")
        assert _write(adapter, "fa.public.", "INSERT INTO fa.public.w VALUES (1, 2)") == ([(1,)], None)
        assert isinstance(_read(adapter, "", "SELECT count(id) FROM fb.public.t_else")[1], (duckdb.Error, ConnectionError))
    finally:
        _run(one.dsn, f'ALTER DATABASE "{name}" ALLOW_CONNECTIONS true')
    assert _run(one.as_maker, "SELECT * FROM public.w") == [(1, 2)]


def test_a_schema_that_holds_nothing_is_there_for_a_statement_that_names_it(worlds):
    world = worlds("", "CREATE SCHEMA bare AUTHORIZATION {reader};")
    adapter = FederatedAdapter([SourceSpec(id="fa", kind="postgres", target=world.as_reader, catalog="fa", schema="public")],
                               read_only=False, statement_timeout_s=10)
    assert _outcome(lambda: adapter.execute("DROP SCHEMA fa.bare")) == ([], None)
    assert _run(world.dsn, "SELECT nspname FROM pg_namespace WHERE nspname = 'bare'") == []


# What statements made in DuckDB's own database, and statements that name it as names are looked up there, by the path set
# before them: with its schema, or none, or the database alone; and with names in them that are DuckDB's own types'.
DUCKDBS_OWN = ["CREATE TABLE memory.main.own AS SELECT 1 AS id", "CREATE SCHEMA memory.s", "CREATE TABLE memory.s.z AS SELECT 2 AS id",
               "CREATE TYPE memory.main.mood AS ENUM ('a')", "CREATE TYPE memory.s.hue AS ENUM ('red')",
               "CREATE TABLE memory.main.keyed (id int PRIMARY KEY, n int)", "INSERT INTO memory.main.keyed VALUES (1, 0)",
               "CREATE TABLE memory.s.pairs (a int, b int, UNIQUE (a, b))"]
NAMES_DUCKDBS_OWN = [
    ("", "SELECT t.id FROM {t} AS t JOIN own USING (id)", [(1,)]), ("", "SELECT t.id FROM {t} AS t JOIN s.z USING (id)", [(2,)]),
    ("", "SELECT t.id FROM {t} AS t JOIN memory.own USING (id)", [(1,)]), ("", "SELECT fa.id FROM {t} AS fa JOIN main.own AS s USING (id)", [(1,)]),
    ("memory.s", "SELECT t.id FROM {t} AS t JOIN z USING (id)", [(2,)]),
    ("memory.s", "SELECT t.id FROM {t} AS t WHERE 'red'::hue = 'red' AND t.n = 1", [(1,)]),
    ("", "SELECT t.id FROM {t} AS t WHERE 'a'::mood = 'a' AND 'red'::s.hue = 'red' AND t.n = 1", [(1,)]),
    ("memory.main", "SELECT list(t.id) AS l FROM {t} AS t JOIN own USING (id)", [([1],)]),
    ("memory.main", "SELECT t.id FROM {t} AS t JOIN own USING (id) UNION SELECT id FROM own", [(1,)]),
    ("memory.main", "SELECT CAST('1' AS json) AS j, map([t.id], [1])[1] AS m FROM {t} AS t JOIN own USING (id)", [("1", 1)]),
    ("", "SELECT count(id) FROM {t} WHERE id IN (SELECT id FROM own WHERE false)", [(0,)]), ("", "INSERT INTO s.z SELECT id FROM {t}", [(3,)]),
    *(("", text + " SELECT id, n FROM {t}" + rest, [(count,)]) for text, rest, count in (
        ("INSERT INTO keyed", " ON CONFLICT (id) DO UPDATE SET n = excluded.n", 3), ("INSERT OR IGNORE INTO memory.keyed", "", 2),
        ("INSERT OR REPLACE INTO memory.main.keyed", "", 3), ("INSERT INTO s.pairs", " ON CONFLICT (a, b) DO NOTHING", 3))),
    ("", "INSERT INTO {t} (id, n) SELECT 9, id FROM own", [(1,)]), ("", "CREATE TABLE s.made AS SELECT fa.id FROM {t} AS fa", [(3,)])]


@pytest.mark.parametrize(("path", "sql", "answer"), NAMES_DUCKDBS_OWN)
def test_what_statements_made_in_duckdbs_own_database_is_found_beside_a_source_as_duckdb_finds_it(worlds, path, sql, answer):
    adapter, prefix = _attached("federated writable", worlds(_table("t_case", 3)).as_reader, statement_timeout_s=10)
    for made in DUCKDBS_OWN:
        adapter.execute(made)
    first = f"SET search_path = '{path}'; " if path else ""
    assert _outcome(lambda: list(map(tuple, adapter.execute(first + sql.replace("{t}", "fa.public.t_case"))))) == (answer, None)


@pytest.mark.parametrize("shape", SHAPES_THAT_WRITE)
def test_the_table_duckdb_suggests_for_a_missing_one_is_lost_in_the_look_alone(worlds, monkeypatch, shape):
    """It is in what a model is given to repair its statement by. The look asks for names that need not be there, and has
    DuckDB search no other database for ones like them: on the call's own connection, while it asks."""
    world = worlds("CREATE TYPE public.mood AS ENUM ('a');" + _table("t_case", 3),
                   "CREATE SCHEMA other; GRANT USAGE ON SCHEMA other TO {reader}; CREATE TABLE other.invoices (id int);")
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    missing, setting = "SELECT * FROM {p}invoices", "SELECT current_setting('catalog_error_max_schemas')"
    named = "SELECT count(id) FROM {p}t_case WHERE CAST('a' AS " + ("fa." if prefix else "") + "public.mood) = 'a'"
    found_first, during = duckdb_module._Locks._found_first, []

    def asked(self, cursor, *args):
        others = adapter._con.cursor()
        during.append((cursor.execute(setting).fetchone(), others.execute(setting).fetchone(),
                       "other.invoices" in str(_outcome(lambda: others.execute(missing.replace("{p}", prefix or "src.public.")))[1])))
        return found_first(self, cursor, *args)
    monkeypatch.setattr(duckdb_module._Locks, "_found_first", asked)
    assert _read(adapter, prefix, named) == ([(3,)], None) and during == [((0,), (100,), True)]
    for sql in (missing, f"{named}; {missing}"):
        error = _read(adapter, prefix, sql)[1]
        assert isinstance(error, duckdb.CatalogException) and "other.invoices" in str(error), (sql, error)


BESIDE = ["SELECT id FROM {p}t_case WHERE n = 1 AND CAST('a' AS {c}mood) = 'a'", "INSERT INTO {p}w VALUES (1, 2)",
          "INSERT INTO {p}w SELECT id, n FROM {p}t_case ON CONFLICT (id) DO UPDATE SET n = excluded.n"]


@pytest.mark.parametrize("sql", BESIDE)
def test_what_a_statement_names_beside_its_scans_is_asked_for_by_its_name(worlds, monkeypatch, sql):
    """Of the source, on the call's own connection; DuckDB is asked for no list of all it has a record of."""
    world = worlds("CREATE TYPE public.mood AS ENUM ('a'); CREATE TABLE public.w (id int PRIMARY KEY, n int);" + _table("t_case", 3))
    adapter, prefix = _attached("single writable", world.as_reader, statement_timeout_s=10)
    sent, execute = [], duckdb_module._Bounded.execute
    monkeypatch.setattr(duckdb_module._Bounded, "execute", lambda self, *args: sent.append(str(args[0])) or execute(self, *args))
    answer, error = _write(adapter, prefix, sql.replace("{c}", "").replace("{p}", prefix))
    assert error is None and answer in ([(1,)], [(3,)]), error
    listing = re.compile(r"duckdb_(columns|views|tables|types|constraints)\(\)")
    assert not [text for text in sent if listing.search(text)]
    assert [text for text in sent if "pg_catalog.pg_type" in text and "'w'" in text or "'mood'" in text]


CHANGED = {  # what the source goes through once DuckDB has read its catalogue, and the statement after it
    "made": ("CREATE TABLE public.late (id int, n int)", "late"), "dropped": ("DROP TABLE public.w", "w"),
    "renamed": ("ALTER TABLE public.w RENAME TO late", "late"), "renamed away": ("ALTER TABLE public.w RENAME TO late", "w"),
    "another in its place": ("ALTER TABLE public.w RENAME TO was; ALTER TABLE public.x RENAME TO w", "w"),
    "moved away": ("ALTER TABLE public.w SET SCHEMA far", "w"), "moved here": ("ALTER TABLE other.y SET SCHEMA public", "y"),
    "moved, another in its place": ("ALTER TABLE public.w SET SCHEMA far; ALTER TABLE other.w SET SCHEMA public", "w")}


@pytest.mark.parametrize("shape", SHAPES_THAT_WRITE)
@pytest.mark.parametrize("change", list(CHANGED))
def test_a_write_to_a_table_changed_since_duckdb_read_the_catalogue_goes_to_the_table_of_the_name_or_is_refused(
        worlds, change, shape):
    """The table an INSERT writes shows in no scan. The rows are in the one the source has under the name now, or nowhere."""
    world = worlds(_table("t_case", 3) + "CREATE SCHEMA other; CREATE SCHEMA far; CREATE TABLE public.w (id int, n int); "
                   "CREATE TABLE public.x (id int, n int); CREATE TABLE other.w (id int, n int); CREATE TABLE other.y (id int, n int);",
                   "GRANT USAGE ON SCHEMA other, far TO {reader}; GRANT ALL ON ALL TABLES IN SCHEMA other TO {reader};")
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    assert _write(adapter, prefix, "INSERT INTO {p}w SELECT id, n FROM {p}t_case WHERE id = 1".replace("{p}", prefix)) == ([(1,)], None)
    ddl, name = CHANGED[change]
    _run(world.as_maker, f'TRUNCATE public.w; {ddl}; GRANT ALL ON ALL TABLES IN SCHEMA public, far TO "{world.reader}"')
    for _ in range(2):
        answer, error = _write(adapter, prefix, f"INSERT INTO {prefix}{name} SELECT id, n FROM {prefix}t_case WHERE id = 1")
        assert isinstance(error, duckdb.Error) or answer == [(1,)], (answer, error)
        written = [(schema, table) for schema, table in _run(world.as_maker, "SELECT schemaname, tablename FROM pg_tables WHERE "
                   "schemaname IN ('public', 'other', 'far') AND tablename IN ('w', 'x', 'y', 'late', 'was')")
                   if _run(world.as_maker, f"SELECT 1 FROM {schema}.{table}")]
        assert written == ([("public", name)] if error is None or written else []), (written, error)


@pytest.mark.parametrize("shape", SHAPES_THAT_WRITE)
def test_a_type_or_a_key_changed_since_duckdb_read_the_catalogue_changes_what_is_answered_or_refuses(worlds, shape):
    """A type is as DuckDB's record has it, in the check and in the cast DuckDB makes: a cast reads nothing on the source."""
    world = worlds("CREATE TYPE public.mood AS ENUM ('a'); CREATE TABLE public.w (id int, n int, CONSTRAINT k PRIMARY KEY (id));"
                   + _table("t_case", 3))
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    mood = "mood" if not prefix else "fa.public.mood"
    cast = f"SELECT CAST('{{}}' AS {mood}) AS m, count(id) AS n FROM {prefix}t_case"
    upsert = f"INSERT INTO {prefix}w VALUES (1, 2) ON CONFLICT ({{}}) DO UPDATE SET n = 7"
    assert _read(adapter, "", cast.format("a")) == ([("a", 3)], None)
    assert [_write(adapter, prefix, upsert.format("id")) for _ in range(2)] == [([(1,)], None)] * 2
    _run(world.as_maker, "DROP TYPE public.mood; CREATE TYPE public.mood AS ENUM ('b'); ALTER TABLE public.w DROP CONSTRAINT k, "
                         "ADD PRIMARY KEY (n)")
    for sql, answers in ((cast.format("a"), [[("a", 3)]]), (cast.format("b"), [[("b", 3)]]), (upsert.format("id"), []),
                         (upsert.format("n"), [[(1,)]])):
        answer, error = _write(adapter, prefix, sql) if sql.startswith("INSERT") else _read(adapter, "", sql)
        assert isinstance(error, duckdb.Error) or answer in answers, (sql, answer, error)


@pytest.mark.parametrize("shape", SHAPES_THAT_WRITE)
def test_a_table_a_statement_names_beside_its_scans_is_found_whatever_its_name(worlds, shape):
    names = ["it's", 'two"quotes', "one\nof two lines", "back\\slash", "\\", "Capitals", "\u00dcber", "\u00fcber", "\u0130", "$$", "a.b", "select", "%s", "a b"]
    quoted = {name: '"' + name.replace('"', '""') + '"' for name in names}
    world = worlds(_table("t_case", 3) + "".join(f"CREATE TABLE public.{name} (id int, n int); " for name in quoted.values()))
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    for name, written in quoted.items():
        sql = f"INSERT INTO {prefix}{written} SELECT id, n FROM {prefix}t_case"
        assert _outcome(lambda: adapter.execute(sql)) == ([(3,)], None), name
        assert _run(world.as_maker, f"SELECT count(*) FROM public.{written}") == [(3,)], name


@pytest.mark.parametrize("shape", SHAPES_THAT_WRITE)
def test_an_insert_that_says_what_to_do_about_a_row_that_is_there_is_made_whatever_the_key(worlds, shape):
    """The rows it leaves, over the keys DuckDB's record of a source has, a column of a type a table of DuckDB's own has no
    key of among them; and a table it reads beside is held, and one that does not exist refused. One that updates a row of a
    partitioned table is refused, as it is decided (`mnemiq.sql.write_targets`)."""
    keys = {"one": ("id int PRIMARY KEY, a text, n int", "id"), "two": ("id int, a text, n int, PRIMARY KEY (a, id)", "id, a"),
            "uq": ("id int UNIQUE, a text, n int", "id"), "two_keys": ("id int PRIMARY KEY, a text UNIQUE, n int", "a"), "late": ("id int, a text, n int, UNIQUE (id, a)", "a, id"),
            "part": ("id int PRIMARY KEY, a text, n int) PARTITION BY RANGE (id", "id"), "span": ("id interval PRIMARY KEY, a text, n int", "id"),
            "list": ("id int[] PRIMARY KEY, a text, n int", "id")}
    first = {"span": "INTERVAL 1 DAY", "list": "[1, 2]"}
    world = worlds("".join(f"CREATE TABLE public.{t} ({columns}); " for t, (columns, _) in keys.items()) + _table("t_case", 3) +
                   "CREATE TABLE public.part_1 PARTITION OF public.part FOR VALUES FROM (0) TO (10); CREATE TABLE public.w (id int); "
                   "CREATE TABLE public.linked (id int PRIMARY KEY, one int REFERENCES public.one (id), n int CHECK (n > 0));")
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    for table, (_, target) in keys.items():
        value, name, held = first.get(table, "1"), prefix + table, []
        for sql, answer in ((f"INSERT INTO {name} VALUES ({value}, 'a', 1)", 1), (f"INSERT INTO {name} VALUES ({value}, 'a', 2) ON CONFLICT DO NOTHING", 0),
                            (f"INSERT INTO {name} VALUES ({value}, 'a', 3) ON CONFLICT ({target}) DO UPDATE SET n = {table}.n + excluded.n", 1),
                            (f"INSERT INTO {name} SELECT {value}, 'a', max(id) FROM {prefix}t_case ON CONFLICT ({target}) DO UPDATE SET n = {table}.n * excluded.n", 1),
                            (f"INSERT OR IGNORE INTO {name} VALUES ({value}, 'a', 5)", 0)):
            done = _write(adapter, prefix, sql, lambda: held.append({name for name, _ in _held(world)}))
            if table == "part" and "DO UPDATE" in sql:
                assert done[0] is None and "is a PostgreSQL table with partitions" in str(done[1]), (sql, done)
            else:
                assert done == ([(answer,)], None), sql
        assert _run(world.as_maker, f"SELECT a, n FROM public.{table}") == [("a", 1 if table == "part" else 12)], table
        assert table == "part" or {"t_case", table} <= held[3], held
    for n in (4, 5):  # with one key no target need be named, whatever else the table is held to
        sql = f"INSERT INTO {prefix}linked VALUES (1, 1, {n}) ON CONFLICT DO UPDATE SET n = excluded.n"
        assert _write(adapter, prefix, sql) == ([(1,)], None)
    assert _run(world.as_maker, "SELECT n FROM public.linked") == [(5,)]
    for sql in (f"INSERT INTO {prefix}one VALUES (1, 'a', 2) ON CONFLICT (n) DO NOTHING", f"INSERT INTO {prefix}w VALUES (1) ON CONFLICT DO NOTHING",
                f"INSERT INTO {prefix}one SELECT id, 'a', 1 FROM {prefix}no_table ON CONFLICT DO NOTHING"):
        answer, error = _write(adapter, prefix, sql)
        assert isinstance(error, (duckdb.BinderException, duckdb.CatalogException)), (sql, answer, error)


def _could_read_as_written(self, catalog: str, name: tuple[str, str], one_catalog: bool) -> bool:
    """`Naming.could_read` with the lookup's schema compared as it is written, and without `public`."""
    if self.hidden or name[1].casefold() not in self.words:
        return True
    if not (one_catalog or catalog == self.lookup[0] or self._stands(catalog)):
        return False
    return (catalog, name[0]) == self.lookup or name[0] != "sales" and name[0] != "public" and self._stands(name[0])


@pytest.mark.parametrize(("shape", "sql"), [
    ("single read-only", "SELECT count(id), count(c) FROM t_case"),
    ("single read-only", "SELECT count(id), count(c) FROM t_case -- other"),
    ("single read-only", "SELECT count(a.id), count(b.c) FROM t_case AS a JOIN SALES.t_case AS b USING (id) -- other"),
    ("federated read-only", "SELECT count(id), count(c) FROM fa.t_case -- other")])
def test_a_table_the_choice_of_locks_missed_is_held_all_the_same_or_the_statement_is_refused(worlds, monkeypatch, shape, sql):
    """The choice of what to lock (`Naming.could_read`) is put wrong: it misses the schema a bare name is looked up in,
    for the case of its letters, and `public`. The last look at the locks before the statement goes finds the table not
    held, the call takes every one of the name, and a change to it waits. Where the choice misses it even then, the
    statement is refused."""
    away = "".join(f"CREATE SCHEMA {schema}; CREATE TABLE {schema}.t_case (id int, c inet); INSERT INTO {schema}.t_case "
                   "SELECT g, '10.0.0.1' FROM generate_series(1, 3) g; " for schema in ("sales", "other"))
    world = worlds(_table("t_case", 3) + away + "CREATE TABLE sales.t_other (id int, c public.floatrange);"
                   "CREATE TABLE public.t_other (id int, c public.floatrange);",
                   "GRANT USAGE ON SCHEMA sales, other TO {reader}; GRANT SELECT ON ALL TABLES IN SCHEMA sales, other, public "
                   "TO {reader};")
    schema = "sales" if shape.startswith("single") else "public"
    adapter = _spelled(shape, world.as_reader, "src" if shape.startswith("single") else "fa", schema.upper())
    monkeypatch.setattr(pg_locks.Naming, "could_read", _could_read_as_written)
    for _ in range(2):
        assert _read(adapter, "", sql) == ([(3, 3)], None)
    changing, waited = _Change(world.as_maker, SWAP.replace("public.", f"{schema}.")), []
    answer = _read(adapter, "", sql, lambda: (_once_waiting(world, changing), waited.append(changing.thread.is_alive())))
    assert answer == ([(3, 3)], None) and waited == [True], (answer, waited)
    assert changing.ended_within(5) and changing.error is None
    _run(world.as_maker, f"ALTER TABLE {schema}.t_case RENAME TO t_other; ALTER TABLE {schema}.was RENAME TO t_case")
    monkeypatch.setattr(pg_locks.Naming, "could_read", lambda self, catalog, name, one_catalog: name[0] == "other")
    sends: list = []
    answer, error = _read(adapter, "", sql, lambda: sends.append(1))
    assert isinstance(error, duckdb.PermissionException) and "not held" in str(error) and sends == [], (answer, error)


@pytest.mark.parametrize("shape", ["single read-only", "federated read-only"])
@pytest.mark.parametrize("call", ["histogram({t}, id)", "histogram_values({t}, id, bin_count := 2)", "query_table({t})"])
@pytest.mark.parametrize(("listed", "given"), [
    (True, "'{c}.other.t_case'"), (False, "'{c}.other.t_case'"), (False, "'{c}.oth' || 'er.t_case'"), (True, "'{c}.oth' || 'er.t_case'")],
    ids=["listed", "not listed", "worked out, not listed", "worked out"])
def test_a_table_a_function_is_given_the_name_of_is_held_beside_one_of_the_name_the_text_shows(worlds, monkeypatch, shape,
                                                                                              call, listed, given):
    """And where the list of those functions misses it, the last look at the locks does not. A name worked out as the
    statement is planned is refused."""
    world = worlds(_table("t_case", 3) + "CREATE SCHEMA other; CREATE TABLE other.t_case (id int, c inet); INSERT INTO other.t_case "
                   "VALUES (1, '10.0.0.1');", "GRANT USAGE ON SCHEMA other TO {reader}; GRANT SELECT ON other.t_case TO {reader};")
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    if not listed:
        monkeypatch.setattr(pg_locks, "READS_BY_STRING", frozenset())
    sql = (f"SELECT (SELECT count(*) FROM {call.format(t=given)}) > 0, (SELECT count(id) FROM {{p}}t_case)"
           ).replace("{c}", prefix.split(".")[0] or "src")
    if listed and "||" in given:
        _, error = _read(adapter, prefix, sql)
        assert isinstance(error, duckdb.PermissionException) and "worked out as it is planned" in str(error), error
        return
    for _ in range(2):
        assert _read(adapter, prefix, sql) == ([(True, 3)], None)
    with _locked(world.as_maker, "other.t_case"):
        assert isinstance(_read(adapter, prefix, sql, timeout_s=1)[1], NoConnectionInTime)


def test_a_table_whose_name_another_has_in_other_letters_is_refused_saying_so(worlds):
    """DuckDB's record has the one of the schema the source is configured with for both, however often it is read again."""
    world = worlds(_table("zed", 3), 'CREATE SCHEMA app; CREATE TABLE app."Zed" (id int); GRANT USAGE ON SCHEMA app TO {reader}; '
                                     'GRANT SELECT ON app."Zed" TO {reader};')
    adapter, prefix = _attached("single read-only", world.as_reader, statement_timeout_s=10)
    refused = str(_read(adapter, prefix, 'SELECT id FROM app."Zed"')[1])
    assert '"Zed" is not read through DuckDB' in refused and "whose own differs from it in the case of its letters" in refused
    assert _read(adapter, prefix, "SELECT count(id) FROM zed") == ([(3,)], None)


@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
def test_the_function_that_drops_duckdbs_record_is_called_by_itself_alone(worlds, shape):
    world = worlds(_table("t_case", 3))
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    for sql in ("SELECT count(*) FROM pg_clear_cache()", "SELECT id FROM {p}t_case, pg_clear_cache()"):
        assert isinstance(_read(adapter, prefix, sql)[1], duckdb.PermissionException), sql
    adapter.execute("CALL pg_clear_cache()")
    assert _read(adapter, prefix, "SELECT count(id) FROM {p}t_case") == ([(3,)], None)


# ---- each kind of relation, and what a call leaves ----------------------------------------------------------------------

@pytest.mark.parametrize("granted", ["the table", "a column of it"])
@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
def test_a_partition_in_a_schema_the_role_may_not_use_is_held_with_the_table_it_is_of(worlds, shape, granted):
    """PostgreSQL asks no privilege on a partition of a read of its table, and reads it: a change to it waits for the call,
    where LOCK TABLE takes it with the table, and where the table is locked by a parse, which takes no partition."""
    world = worlds("CREATE SCHEMA closed; CREATE TABLE public.t_case (id int, c inet, n int) PARTITION BY RANGE (id); CREATE TABLE "
                   "closed.of_it PARTITION OF public.t_case FOR VALUES FROM (0) TO (10) PARTITION BY RANGE (id); CREATE TABLE closed.of_that "
                   "PARTITION OF closed.of_it FOR VALUES FROM (0) TO (10); INSERT INTO public.t_case VALUES (1, '10.0.0.1', 1);",
                   "REVOKE ALL ON SCHEMA closed FROM {reader}; "
                   + ("REVOKE ALL ON public.t_case FROM {reader}; GRANT SELECT (id, c) ON public.t_case TO {reader};" if granted != "the table" else ""))
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    for _ in range(2):
        held, changing = [], _Change(world.as_maker, DEFAULT.format(t="of_that").replace("public.", "closed."))
        assert _read(adapter, prefix, ONE_SCAN, lambda c=changing, to=held: (
            to.extend(_held(world)), _once_waiting(world, c), to.append(c.thread.is_alive()))) == ([(1, 1)], None)
        assert held[-1] is True and {name for name, _ in held[:-1]} == {"t_case", "of_it", "of_that"}, held
        assert changing.ended_within(5) and changing.error is None

@pytest.mark.parametrize("shape", SHAPES)
def test_every_kind_of_relation_is_read_and_held_until_the_read_has_run(worlds, shape):
    """A table, a view, a materialized view, a partitioned table and an inheritance parent, whole and granted by
    columns, and a foreign table: each answers, and a change to it asked for once it is checked waits for the read."""
    tables = "".join(_table(name, 3) for name in ("whole", "part_of")) + (
        "CREATE VIEW public.v AS SELECT id, c FROM public.whole; CREATE MATERIALIZED VIEW public.m AS SELECT id, c FROM "
        "public.whole; ") + "".join(
        f"CREATE TABLE public.{name} (id int, c inet, n int) PARTITION BY RANGE (id); CREATE TABLE public.{name}_1 PARTITION OF "
        f"public.{name} FOR VALUES FROM (0) TO (10); INSERT INTO public.{name} SELECT * FROM public.whole; "
        for name in ("parts", "some_parts")) + "".join(
        f"CREATE TABLE public.{name} (id int, c inet, n int); CREATE TABLE public.{name}_1 () INHERITS (public.{name}); "
        f"INSERT INTO public.{name}_1 SELECT * FROM public.whole; " for name in ("parent", "some_parent"))
    world = worlds(tables)
    world.by_superuser(
        READER + "".join(COLUMNS_ALONE.replace("{t}", name) for name in ("part_of", "some_parts", "some_parent"))
        + "CREATE EXTENSION postgres_fdw; CREATE SERVER here FOREIGN DATA WRAPPER postgres_fdw OPTIONS (dbname '"
        + world.name + "'); CREATE USER MAPPING FOR PUBLIC SERVER here OPTIONS (user 'postgres', password_required 'false'); "
        "GRANT USAGE ON FOREIGN SERVER here TO {maker}; SET ROLE {maker}; CREATE FOREIGN TABLE public.f (id int, c inet) SERVER "
        "here OPTIONS (table_name 'whole'); RESET ROLE; GRANT SELECT ON public.f, public.m TO {reader};")
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    for name in ("whole", "part_of", "v", "m", "parts", "some_parts", "parent", "some_parent", "f"):
        kind = {"v": "VIEW", "m": "MATERIALIZED VIEW", "f": "FOREIGN TABLE"}.get(name, "TABLE")
        for again in (False, True):
            changing = _Change(world.as_maker, f"ALTER {kind} public.{name} RENAME COLUMN id TO other_id")
            waited = []
            answer, error = _read(adapter, prefix, f"SELECT id, c FROM {{p}}{name} ORDER BY id", lambda c=changing: (
                _once_waiting(world, c), waited.append(c.thread.is_alive())))
            assert (answer, error) == ([(i, "10.0.0.1/32") for i in (1, 2, 3)], None), (name, again)
            assert waited == [True], name
            assert changing.ended_within(5) and changing.error is None, (name, changing.error)
            _run(world.as_maker, f"ALTER {kind} public.{name} RENAME COLUMN other_id TO id")


def _refused(adapter, prefix):
    return _read(adapter, prefix, "SELECT count(id), count(c) FROM {p}t_other")


def _failed(adapter, prefix):
    return _read(adapter, prefix, "SELECT count(c), CAST('x' AS INTEGER) FROM {p}t_case WHERE n > 0")


def _withheld(adapter, prefix):
    def spent() -> None:
        raise StatementWithheld()

    return _read(adapter, prefix, ONE_SCAN, spent)


def _slow(adapter, prefix):
    return _read(adapter, prefix, "SELECT count(a.id) FROM {p}t_case AS a, range(300000) AS b, range(300000) AS c", timeout_s=1)


def _lost(adapter, prefix):
    def lose() -> None:
        _run(adapter.superuser, f"SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE usename = '{adapter.reader}'")

    return _read(adapter, prefix, ONE_SCAN, lose)


ENDS = {"answered": (lambda a, p: _read(a, p, ONE_SCAN), type(None)), "refused": (_refused, duckdb.PermissionException),
        "failed": (_failed, duckdb.Error), "withheld by its turn": (_withheld, StatementWithheld),
        "out of time": (_slow, duckdb.InterruptException), "its connection lost": (_lost, duckdb.Error)}


@pytest.mark.parametrize("shape", ["single read-only", "single writable", "federated writable"])
@pytest.mark.parametrize("end", list(ENDS))
def test_nothing_is_left_held_however_a_call_ends(worlds, end, shape):
    world = worlds(_table("t_case", 3) + _other("t_other", 3))
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    adapter.superuser, adapter.reader = world.dsn, world.reader
    run, raised = ENDS[end]
    _, error = run(adapter, prefix)
    assert isinstance(error, raised), error
    assert _held(world) == []
    _run(world.as_maker, f"SET lock_timeout = '2s'; {DEFAULT.format(t='t_case')}")  # waits for no one
    assert _read(adapter, prefix, ONE_SCAN) == ([(3, 3)], None)


@pytest.mark.parametrize("at", ["lock", "execute"], ids=["waiting for its locks", "reading what it checks"])
@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
def test_an_interrupt_from_the_keyboard_ends_the_call_and_leaves_nothing(worlds, monkeypatch, shape, at):
    """DuckDB's client raises one as an error of its own that came of it, out of whatever it runs: neither a lock that is not
    to be had, for which a call begins again, nor a reading that failed."""
    world = worlds(_table("t_case", 3))
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    assert _read(adapter, prefix, ONE_SCAN) == ([(3, 3)], None)
    real, interrupted, threads = getattr(duckdb_module._Bounded, at), [], threading.active_count()

    def once_run(self, *args):
        result = real(self, *args)
        if at == "lock" or "postgres_query(" in args[0]:
            interrupted.append(_held(world))
            raise RuntimeError("Query interrupted") from KeyboardInterrupt()
        return result

    with monkeypatch.context() as patched:
        patched.setattr(duckdb_module._Bounded, at, once_run)
        with pytest.raises(KeyboardInterrupt):
            _read(adapter, prefix, ONE_SCAN)
    assert interrupted == [[("t_case", "AccessShareLock")]]
    assert _run(world.dsn, f"SELECT state FROM pg_stat_activity WHERE usename = '{world.reader}' AND state <> 'idle'") == []
    assert _held(world) == [] and threading.active_count() == threads
    _run(world.as_maker, f"SET lock_timeout = '2s'; {DEFAULT.format(t='t_case')}")  # waits for no one
    assert _read(adapter, prefix, ONE_SCAN) == ([(3, 3)], None)


# ---- the source's connections, and how long each waits for a lock ----------------------------------------------------

@pytest.mark.parametrize("pool", [1, 2])
def test_calls_locked_by_a_parse_hold_no_more_connections_than_the_pool_and_none_waits_for_another(worlds, pool):
    """Eight threads over a pool of one or two, on a table granted by columns, a materialized view and a whole table, a
    change to each coming now and then: every call answers, and the source never holds more than the pool's
    connections."""
    world = worlds(_table("t_case", 3) + _table("t_some", 3) + "CREATE MATERIALIZED VIEW public.m AS SELECT * FROM "
                   "public.t_case; GRANT SELECT ON public.m TO PUBLIC;", COLUMNS_ALONE.format(t="t_some", reader="{reader}"))
    adapter, prefix = _attached("single read-only", world.as_reader, statement_timeout_s=30, pg_pool_max=pool)
    most, done, errors, answered, changes = [0], threading.Event(), [], [], [0]
    mine = f"SELECT count(*) FROM pg_stat_activity WHERE usename = '{world.reader}'"

    def watch() -> None:
        with psycopg.connect(world.dsn, autocommit=True) as con:
            while not done.is_set():
                most[0] = max(most[0], con.execute(mine).fetchone()[0])

    def change() -> None:
        with psycopg.connect(world.as_maker, autocommit=True) as con:
            while not done.wait(0.02):
                for table in ("t_case", "t_some"):
                    con.execute(DEFAULT.format(t=table))
                    changes[0] += 1

    def call(i: int) -> None:
        for k in range(12):
            name = ("t_some", "m", "t_case")[(i + k) % 3]
            answer, error = _read(adapter, prefix, f"SELECT count(id), count(c) FROM {name}", timeout_s=30)
            (answered if (answer, error) == ([(3, 3)], None) else errors).append((name, answer, error))

    beside = [threading.Thread(target=run, daemon=True) for run in (watch, change)]
    calls = [threading.Thread(target=call, args=(i,), daemon=True) for i in range(8)]
    for thread in beside + calls:
        thread.start()
    for thread in calls:
        thread.join(120)
    done.set()
    for thread in beside:
        thread.join(10)
    assert errors == [] and len(answered) == 8 * 12, (errors[:2], len(answered))
    assert 1 <= most[0] <= pool and changes[0] > 4, (most, changes)


@pytest.mark.parametrize(("own", "held_s", "answers"), [("300ms", 3.0, False), ("3s", 1.0, True)],
                         ids=["tighter than the hold", "looser"])
def test_a_source_whose_own_lock_timeout_is_set_waits_for_a_table_no_longer_than_that(worlds, monkeypatch, own, held_s, answers):
    world = worlds(_table("t_case", 3), "ALTER ROLE {reader} SET lock_timeout = '" + own + "';")
    adapter, prefix = _attached("single read-only", world.as_reader, statement_timeout_s=10)
    sending, waits = duckdb_module._Locks.sending, []

    def asked(self, cursor, kind) -> None:  # on the call's own connection, right before its statement goes
        sending(self, cursor, kind)
        waits.extend(cursor.execute("SELECT s FROM postgres_query('src', 'SELECT pg_catalog.current_setting(''lock_timeout'') AS s')").fetchall())

    with monkeypatch.context() as patched:
        patched.setattr(duckdb_module._Locks, "sending", asked)
        assert _read(adapter, prefix, ONE_SCAN) == ([(3, 3)], None) and waits == [(own,)]
    with _migrating(world, "LOCK TABLE public.t_case IN ACCESS EXCLUSIVE MODE", held_s):
        started = time.monotonic()
        answer, error = _read(adapter, prefix, ONE_SCAN)
        took = time.monotonic() - started
    if answers:
        assert (answer, error) == ([(3, 3)], None) and took > 0.5
    else:
        assert isinstance(error, NoConnectionInTime) and took < 1.5, (error, took)


def test_duckdbs_reading_of_the_catalogue_waits_for_it_as_long_as_the_source_allows(worlds):
    """DuckDB reads the source's catalogue in a call's own transaction, again once told to, and one table of it once a
    statement names one made since: while another session holds a table of the catalogue for longer than a round, the
    call waits, and it and the next answer."""
    world = worlds(_table("t_case", 3))
    for shape, late in (("single read-only", "late_one"), ("federated read-only", "late_two")):
        adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
        assert _read(adapter, prefix, ONE_SCAN) == ([(3, 3)], None)
        adapter.execute("CALL pg_clear_cache()")
        with _locked_for(world.dsn, "pg_catalog.pg_class", 1.2):
            assert _read(adapter, prefix, ONE_SCAN) == ([(3, 3)], None), shape
        assert _read(adapter, prefix, ONE_SCAN) == ([(3, 3)], None), shape
        _run(world.as_maker, _table(late, 3))
        world.by_superuser(READER)
        with _locked_for(world.dsn, "pg_catalog.pg_class", 1.2):
            assert _read(adapter, prefix, f"SELECT count(id) FROM {{p}}{late}") == ([(3,)], None), shape


@contextlib.contextmanager
def _locked_for(dsn: str, table: str, seconds: float):
    with psycopg.connect(dsn) as con:
        con.execute(f"LOCK TABLE {table} IN ACCESS EXCLUSIVE MODE")
        timer = threading.Timer(seconds, con.rollback)
        timer.start()
        try:
            yield
        finally:
            timer.join()


def test_a_source_whose_attach_is_made_again_is_read_in_parts(worlds, monkeypatch):
    """The ATTACH here is taken for one that took a round, whatever it took: it is made once more, after a lock the role
    may take, and DuckDB then knows the source for one whose large tables it reads in parts."""
    world = worlds(_table("t_case", IN_PARTS))
    attach_again, taken = duckdb_module._attach_waiting_a_round, []

    def as_one_that_took_a_round(con, catalog, attach, own_ms) -> None:
        with monkeypatch.context() as patched:
            patched.setattr(duckdb_module, "_round_ms", lambda own_ms: 0)
            attach_again(types.SimpleNamespace(execute=lambda sql: (taken.append(sql.split()[0]), con.execute(sql))), catalog,
                         lambda: (taken.append("ATTACH"), attach()), own_ms)

    monkeypatch.setattr(duckdb_module, "_attach_waiting_a_round", as_one_that_took_a_round)
    adapter, prefix = _attached("single read-only", world.as_reader, statement_timeout_s=10)
    assert taken == ["DETACH", "ATTACH", "BEGIN", "CALL", "CALL", "COMMIT", "DETACH", "ATTACH"]
    sent = _statements(_sent(adapter._con, lambda: _read(adapter, prefix, ONE_SCAN)))
    assert sum("ctid BETWEEN" in statement for statement in sent) >= 3, sent


@pytest.mark.parametrize("sql", ["UPDATE t_case SET n = n + 1 WHERE id = 1", "INSERT INTO t_key VALUES (9)"])
def test_a_write_waits_for_a_row_another_session_holds_as_long_as_the_source_allows(worlds, sql):
    world = worlds(_table("t_case", 3) + "CREATE TABLE public.t_key (id int PRIMARY KEY);")
    adapter, _ = _attached("single writable", world.as_reader, statement_timeout_s=10)
    with psycopg.connect(world.as_maker) as con:
        con.execute("UPDATE public.t_case SET n = 5 WHERE id = 1; INSERT INTO public.t_key VALUES (9)")
        timer = threading.Timer(1.2, con.rollback)
        timer.start()
        started = time.monotonic()
        assert adapter.execute(sql) == [(1,)]
        assert time.monotonic() - started > 0.8
        timer.join()


@pytest.mark.parametrize("shape", ["single read-only", "federated read-only"])
def test_a_local_only_deployment_reads_a_table_on_one_connection_too(worlds, shape):
    """Its DuckDB configuration locked, a read that gives way to a change still reads the table on its own connection:
    the setting that takes is left open, with one more (below), and no other."""
    world = worlds(_table("t_case", IN_PARTS))
    _attached(shape, world.as_reader)  # installs the scanner where it is not yet, as a connected run does
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10, local_only=True)
    changing = _Change(world.as_maker, DEFAULT.format(t="t_case"))
    assert _read(adapter, prefix, TWO_SCANS, lambda: _once_waiting(world, changing)) == ([(IN_PARTS, IN_PARTS)], None)
    # Every other setting DuckDB lists is refused, its scanner's among them, but the two that name where names are looked up.
    cursor, taken = adapter._con.cursor(), set()
    settings = [name for name, in cursor.execute("SELECT name FROM duckdb_settings()").fetchall()]
    for name in settings:
        for scope in ("", "GLOBAL ", "SESSION "):
            try:
                adapter._con.cursor().execute(f"SET {scope}{name} = 1")
            except duckdb.Error as exc:
                if "the configuration has been locked" in str(exc):
                    continue
            taken.add(name)
    assert len(settings) > 150 and taken - {"schema", "search_path"} == {"pg_use_ctid_scan", "catalog_error_max_schemas"}


@pytest.mark.parametrize("shape", SHAPES_THAT_WRITE)
@pytest.mark.parametrize(("sql", "answer"), [
    ("SELECT t_case.n FROM {p}t_case WHERE t_case.id = 1", 1), ("SELECT n FROM {p}t_case WHERE id = 1 AND CAST('a' AS {c}mood) = 'a'", 1),
    ("INSERT INTO {p}t_key VALUES (1, 5) ON CONFLICT (id) DO UPDATE SET n = excluded.n", 1)],
    ids=["a column written with its table's name", "a type of the source's", "an upsert"])
def test_a_local_only_deployment_answers_what_has_duckdb_asked_for_a_name_it_may_not_have(worlds, shape, sql, answer):
    """How DuckDB looks for one is a setting its locked configuration takes: a SET that is refused would end the call's
    transaction, and every question after it."""
    world = worlds("CREATE TYPE public.mood AS ENUM ('a'); CREATE TABLE public.t_key (id int PRIMARY KEY, n int);\n" + _table("t_case", 3))
    _attached(shape, world.as_reader)  # installs the scanner where it is not yet, as a connected run does
    adapter, prefix = _attached(shape, world.as_reader, local_only=True)
    sql = sql.replace("{p}", prefix).replace("{c}", prefix)
    assert (_write(adapter, prefix, sql) if sql.startswith("INSERT") else _outcome(lambda: adapter.execute(sql))) == ([(answer,)], None)


def test_a_read_on_one_connection_ends_at_the_calls_time(worlds):
    """A read that gave way reads each table whole, which DuckDB reads to its end once interrupted: the source ends it
    at the call's own limit."""
    world = worlds(_table("t_case", IN_PARTS) + "CREATE FUNCTION public.slowly(int) RETURNS int LANGUAGE plpgsql AS $$ BEGIN "
                   "IF $1 % 600 = 0 THEN PERFORM pg_catalog.pg_sleep(0.05); END IF; RETURN $1; END $$; "
                   "CREATE VIEW public.slow AS SELECT public.slowly(id) AS id FROM public.t_case;")
    adapter, prefix = _attached("single read-only", world.as_reader, statement_timeout_s=30)
    waiting = duckdb_module._Waiting(time.monotonic() + 1.0)
    with duckdb_module.admitted_cursor(adapter._con, adapter._connection_state, adapter._admission) as cursor:
        locks = duckdb_module._Locks(adapter._con, cursor, adapter._connection_state,
                                     duckdb_module._catalogue_lock(adapter._con), waiting)
        locks.read_alone()
        started = time.monotonic()
        with pytest.raises(duckdb.Error, match="statement timeout"):
            duckdb_module._send(cursor, "SELECT count(id) FROM slow", True, None, waiting.deadline,
                                locks=locks).fetchall()
        assert time.monotonic() - started < 2


# ---- a table made another since DuckDB read the catalogue, or since its write was decided ------------------------------

PARENT = "CREATE TABLE public.t_child () INHERITS (public.t_case); INSERT INTO public.t_child VALUES (71, 71), (72, 72)"
RULE = "CREATE RULE also AS ON INSERT TO public.t_case DO ALSO NOTHING"
NO_PARENT = "CREATE TABLE public.t_child () INHERITS (public.t_case); DROP TABLE public.t_child"
CHANGES_A_ROW, DELETES, INSERTS = ("UPDATE {p}t_case SET n = 9 WHERE id = 1", "DELETE FROM {p}t_case WHERE id = 1",
                                   "INSERT INTO {p}t_case (id, n) VALUES (9, 9)")
UPSERTS = INSERTS.replace("9, 9", "1, 9") + " ON CONFLICT (id) DO UPDATE SET n = excluded.n"


@pytest.mark.parametrize("shape", ["single writable", "federated writable"])
@pytest.mark.parametrize(("change", "sql", "why"), [
    (PARENT, CHANGES_A_ROW, "other tables inherit from"), (PARENT, DELETES, "other tables inherit from"),
    (PARENT, UPSERTS, "other tables inherit from"), (PARENT, INSERTS, None), (RULE, INSERTS, "has an INSERT rule"),
    (RULE, UPSERTS, "has an INSERT rule"), (RULE, CHANGES_A_ROW, None), (NO_PARENT, CHANGES_A_ROW, None), (NO_PARENT, DELETES, None)],
    ids=["a parent, an UPDATE", "a parent, a DELETE", "a parent, an upsert", "a parent, an INSERT", "a rule, an INSERT",
         "a rule, an upsert", "a rule, an UPDATE", "a parent once, an UPDATE", "a parent once, a DELETE"])
def test_a_write_to_a_table_made_one_it_may_not_write_so_since_it_was_decided_is_refused(worlds, change, sql, why, shape):
    """Through DuckDB an UPDATE or a DELETE changes a row by its place, which a row of a child can have too. Refused by the
    rule `mnemiq.sql.write_targets` decides a write by, and no other write of such a table is."""
    world = worlds(OWN_DIGITS)
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    assert _write(adapter, prefix, CHANGES_A_ROW.format(p=prefix)) == ([(1,)], None)
    _run(world.as_maker, change)
    before, sent = _run(world.dsn, "SELECT tableoid::regclass::text, id, n FROM public.t_case ORDER BY id"), []
    answer, error = _write(adapter, prefix, sql.format(p=prefix), lambda: sent.append(1))
    if why is None:
        assert (answer, error, sent) == ([(1,)], None, [1])
    else:
        assert answer is None and isinstance(error, duckdb.PermissionException) and why in str(error) and not sent, (answer, error)
        assert _run(world.dsn, "SELECT tableoid::regclass::text, id, n FROM public.t_case ORDER BY id") == before


@pytest.mark.parametrize("shape", ["single writable", "federated writable"])
def test_a_write_whose_table_is_not_told_in_time_runs_out_of_it_and_is_no_refusal(worlds, monkeypatch, shape):
    """The question is ended on the source, by what is left of the call's time."""
    world = worlds(OWN_DIGITS + PARENT + ";")
    adapter, prefix = _attached(shape, world.as_reader)
    monkeypatch.setattr(duckdb_module, "postgres_target_facts", lambda cursor, catalog, *of: cursor.execute(
        f"SELECT * FROM postgres_query('{catalog}', 'SELECT 1 AS n FROM pg_catalog.pg_sleep(20)')").fetchall())
    started, sql = time.monotonic(), CHANGES_A_ROW.format(p=prefix)
    answer, error = _outcome(lambda: adapter.execute_write(sql, ["fa"], 2) if prefix else adapter.execute(sql, 2))
    assert answer is None and isinstance(error, QueryTimedOut), error
    assert time.monotonic() - started < 6 and _held(world) == []
    assert _run(world.dsn, "SELECT n FROM public.t_case ORDER BY id") == [(1,), (2,), (3,), (71,), (72,)]


@pytest.mark.parametrize("shape", ["single writable", "federated writable"])
def test_a_write_that_reads_another_table_of_the_name_is_refused_for_the_one_it_writes_alone(worlds, shape):
    """In another schema: a partitioned one is read whole, and an UPDATE of it refused."""
    other = ("CREATE SCHEMA old; GRANT USAGE ON SCHEMA old TO {reader}; CREATE TABLE old.t_case (id int, n int) PARTITION BY LIST (id); "
             "CREATE TABLE old.t_part PARTITION OF old.t_case DEFAULT; INSERT INTO old.t_case VALUES (2, 2), (3, 3); "
             "GRANT SELECT, UPDATE ON old.t_case TO {reader};")
    world = worlds(OWN_DIGITS, other)
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    old = prefix.replace("public", "old") or "old."
    assert _write(adapter, prefix, f"UPDATE {prefix}t_case SET n = 8 WHERE id IN (SELECT id FROM {old}t_case)") == ([(2,)], None)
    answer, error = _write(adapter, prefix, f"UPDATE {old}t_case SET n = 8 WHERE id IN (SELECT id FROM {prefix or 'public.'}t_case)")
    assert answer is None and "with partitions" in str(error), (answer, error)
    assert _run(world.dsn, "SELECT n FROM public.t_case ORDER BY id") == [(1,), (8,), (8,)]
    assert _run(world.dsn, "SELECT n FROM old.t_case ORDER BY id") == [(2,), (3,)]


@pytest.mark.parametrize("sql", ["UPDATE {t} SET n = 9 WHERE id = 1", "DELETE FROM {t} WHERE id = 1"])
@pytest.mark.parametrize("named", ["t_old", "src.t_old"], ids=["alone", "with its catalog"])
@pytest.mark.parametrize("path", ["src.public,src.old", "memory.main,src.old", "src.old"])
def test_a_write_to_a_table_found_anywhere_on_the_path_a_string_sets_is_refused_as_it_is_there(worlds, path, named, sql):
    other = ("CREATE SCHEMA old; GRANT USAGE ON SCHEMA old TO {reader}; CREATE TABLE old.t_old (id int, n int); INSERT INTO old.t_old "
             "VALUES (1, 1); CREATE TABLE old.t_child () INHERITS (old.t_old); INSERT INTO old.t_child VALUES (71, 71); "
             "GRANT SELECT, UPDATE, DELETE ON old.t_old TO {reader};")
    world = worlds(OWN_DIGITS, other)
    adapter, prefix = _attached("single writable", world.as_reader, statement_timeout_s=10)
    answer, error = _write(adapter, prefix, f"SET search_path = '{path}'; {sql.format(t=named)}")
    assert answer is None and "other tables inherit from" in str(error), (answer, error)
    assert _run(world.dsn, "SELECT id, n FROM old.t_old ORDER BY id") == [(1, 1), (71, 71)]


@pytest.mark.parametrize("shape", ["single writable", "federated writable"])
def test_a_truncate_is_refused_as_a_delete_of_its_table_is(worlds, shape):
    """DuckDB has one for the other. A table that was a parent once is emptied."""
    world = worlds(OWN_DIGITS, "GRANT TRUNCATE ON public.t_case TO {reader};")
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    _run(world.as_maker, PARENT)
    answer, error = _write(adapter, prefix, f"TRUNCATE {prefix}t_case")
    assert answer is None and "other tables inherit from" in str(error), (answer, error)
    assert _run(world.dsn, "SELECT count(*) FROM public.t_case") == [(5,)]
    _run(world.as_maker, "DROP TABLE public.t_child")
    assert _write(adapter, prefix, f"TRUNCATE {prefix}t_case")[1] is None
    assert _run(world.dsn, "SELECT count(*) FROM public.t_case") == [(0,)]


@pytest.mark.parametrize("shape", ["single writable", "federated writable"])
@pytest.mark.parametrize("change", ["ADD COLUMN z int DEFAULT {}", "DROP COLUMN {0}, ADD COLUMN z int DEFAULT {1}", "RENAME COLUMN {0} TO z"],
                         ids=["added", "added as another is dropped", "renamed"])
def test_a_column_added_since_duckdb_read_the_catalogue_is_joined_by(worlds, change, shape):
    """By a NATURAL JOIN, whose text names none: two tables that have one of the name by now, and not in DuckDB's record."""
    world = worlds(_table("t_case", 2, "id int, o int", "g, 5") + _table("t_small", 2, "id int, p int", "g, 6"))
    adapter, prefix = _attached(shape, world.as_reader)
    both = f"SELECT count(*) FROM {prefix}t_case NATURAL JOIN {prefix}t_small"
    assert adapter.execute(both) == [(2,)]
    for table, column, value in (("t_case", "o", 5), ("t_small", "p", 6)):
        _run(world.as_maker, f"ALTER TABLE public.{table} " + change.format(*([value] if "{0}" not in change else [column, value])))
    assert adapter.execute(both) == [(0,)] == _run(world.dsn, "SELECT count(*) FROM public.t_case NATURAL JOIN public.t_small")


@pytest.mark.parametrize("shape", ["single writable", "federated writable"])
def test_a_column_added_since_duckdb_read_the_catalogue_is_read(worlds, shape):
    """By a `*`."""
    world = worlds(_table("t_case", 2, "id int, n int", "g, g"))
    adapter, prefix = _attached(shape, world.as_reader)
    assert adapter.execute(f"SELECT * FROM {prefix}t_case ORDER BY id") == [(1, 1), (2, 2)]
    _run(world.as_maker, "ALTER TABLE public.t_case ADD COLUMN y text DEFAULT 'new'")
    assert adapter.execute(f"SELECT * FROM {prefix}t_case ORDER BY id") == [(1, 1, "new"), (2, 2, "new")]


def test_a_table_with_two_columns_whose_names_differ_in_case_alone_is_read_as_it_was(worlds, monkeypatch):
    """DuckDB records the second by another name: that is no column added, and nothing is read again for it."""
    world = worlds('CREATE TABLE public.t_case (id int, a int, "A" int); INSERT INTO public.t_case VALUES (1, 2, 3);')
    adapter, _ = _attached("single read-only", world.as_reader)
    assert adapter.execute("SELECT id, a FROM t_case") == [(1, 2)]
    with monkeypatch.context() as patched:
        patched.setattr(call_locks._Locks, "reads_record_again", lambda *of: pytest.fail("read again"))
        assert adapter.execute("SELECT id, a FROM t_case") == [(1, 2)]


def test_a_column_added_whose_name_differs_from_anothers_in_case_alone_is_not_left_out(worlds):
    """A star that would read it is refused, as it is where both were there before; and the others are read."""
    world = worlds("CREATE TABLE public.t_case (id int, a int); INSERT INTO public.t_case VALUES (1, 2);")
    adapter, _ = _attached("single read-only", world.as_reader)
    assert adapter.execute("SELECT * FROM t_case") == [(1, 2)]
    _run(world.as_maker, 'ALTER TABLE public.t_case ADD COLUMN "A" int DEFAULT 9')
    with pytest.raises(duckdb.PermissionException, match='"A_1"'):
        adapter.execute("SELECT * FROM t_case")
    assert adapter.execute("SELECT id, a FROM t_case") == [(1, 2)]


@pytest.mark.parametrize("shape", ["single writable", "federated writable"])
@pytest.mark.parametrize("says", ["COMMIT", "ROLLBACK", "BEGIN", "END", "START TRANSACTION", "ABORT"])
def test_a_string_that_begins_or_ends_a_transaction_is_refused_and_nothing_of_it_sent(worlds, says, shape):
    """It would give back what the call holds, and keep what was written before an error."""
    world = worlds(OWN_DIGITS)
    adapter, prefix = _attached(shape, world.as_reader)
    for sql in (f"UPDATE {prefix}t_case SET n = 7; {says}; SELECT count(*) FROM {prefix}t_case", says):
        sent: list = []
        answer, error = _write(adapter, prefix, sql, lambda sent=sent: sent.append(1))
        assert answer is None and "it begins or ends a transaction" in str(error) and not sent, (answer, error)
    assert _run(world.dsn, "SELECT n FROM public.t_case ORDER BY id") == [(1,), (2,), (3,)] and _held(world) == []


@pytest.mark.parametrize("shape", ["single writable", "federated writable"])
def test_a_merge_is_refused_where_an_upsert_is(worlds, shape):
    """It can insert: into a table with an INSERT rule, which DuckDB's scanner does not apply."""
    world = worlds(OWN_DIGITS)
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=10)
    merge = (f"MERGE INTO {prefix}t_case USING (SELECT 9 AS id, 9 AS n) s ON t_case.id = s.id WHEN NOT MATCHED THEN INSERT (id, n) "
             "VALUES (s.id, s.n)")
    assert _write(adapter, prefix, merge)[1] is None
    _run(world.as_maker, RULE + "; DELETE FROM public.t_case WHERE id = 9")
    answer, error = _write(adapter, prefix, merge)
    assert answer is None and "has an INSERT rule" in str(error) and "a MERGE" in str(error), (answer, error)
    assert _run(world.dsn, "SELECT count(*) FROM public.t_case") == [(3,)]


# ---- what a write leaves to the end of its transaction -----------------------------------------------------------------

LINKED = ("CREATE TABLE public.t_up (id int PRIMARY KEY); INSERT INTO public.t_up VALUES (1); CREATE TABLE public.t_low (up int REFERENCES "
          "public.t_up DEFERRABLE INITIALLY DEFERRED, n int);")


@pytest.mark.parametrize("limit", ["the call's", "the statement limit"])
@pytest.mark.parametrize("shape", ["single writable", "federated writable"])
def test_a_write_waits_for_a_deferred_key_no_longer_than_its_limit(worlds, shape, limit):
    """PostgreSQL would check it as the transaction commits, where no statement timeout ends the wait for another session."""
    world = worlds(LINKED)
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=30 if limit == "the call's" else 2)
    insert, timeout_s = f"INSERT INTO {prefix}t_low VALUES (1, 1)", 2 if limit == "the call's" else None
    with psycopg.connect(world.dsn) as other:
        other.execute("DELETE FROM public.t_up")
        lets_go = threading.Timer(12, other.rollback)  # so that one that waits for it fails here, and does not stand still
        lets_go.start()
        started = time.monotonic()
        answer, error = _outcome(lambda: adapter.execute_write(insert, ["fa"], timeout_s) if prefix else adapter.execute(insert, timeout_s))
        took = time.monotonic() - started
        lets_go.cancel()
        assert answer is None and error is not None and took < 8, (answer, error, took)
        assert _held(world) == []
        other.rollback()
    assert _run(world.dsn, "SELECT count(*) FROM public.t_low") == [(0,)]
    assert _write(adapter, prefix, insert) == ([(1,)], None)


@pytest.mark.parametrize("shape", ["single writable", "federated writable"])
def test_a_string_that_writes_and_ends_with_a_read_waits_for_a_deferred_key_no_longer_either(worlds, shape):
    world = worlds(LINKED)
    adapter, prefix = _attached(shape, world.as_reader)
    string = f"INSERT INTO {prefix}t_low VALUES ({{}}, 1); SELECT count(*) FROM {prefix}t_low"
    answer, error = _write(adapter, prefix, string.format(2))
    assert answer is None and "violates foreign key constraint" in str(error), (answer, error)
    with psycopg.connect(world.dsn) as other:
        other.execute("DELETE FROM public.t_up")
        lets_go = threading.Timer(12, other.rollback)
        lets_go.start()
        started = time.monotonic()
        answer, error = _outcome(lambda: adapter.execute_write(string.format(1), ["fa"], 2) if prefix else adapter.execute(string.format(1), 2))
        took = time.monotonic() - started
        lets_go.cancel()
        assert answer is None and error is not None and took < 8 and _held(world) == [], (answer, error, took)
        other.rollback()
    assert _write(adapter, prefix, string.format(1)) == ([(1,)], None) and _run(world.dsn, "SELECT count(*) FROM public.t_low") == [(1,)]


@pytest.mark.parametrize("shape", ["single writable", "federated writable"])
def test_a_deferred_trigger_runs_once_for_each_row_a_write_writes(worlds, shape):
    """Before the commit, and not as it commits once more; in a federation, where the write reads another source as well."""
    world = worlds(LINKED + "CREATE TABLE public.t_log (n int); CREATE FUNCTION public.logs() RETURNS trigger LANGUAGE plpgsql AS "
                   "'BEGIN INSERT INTO public.t_log VALUES (new.n); RETURN NULL; END'; CREATE CONSTRAINT TRIGGER logs AFTER INSERT ON "
                   "public.t_low DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION public.logs();")
    adapter, prefix = _attached(shape, world.as_reader)
    of = "fb.public." if prefix else ""
    assert _write(adapter, prefix, f"INSERT INTO {prefix}t_low SELECT id, id + 1 FROM {of}t_up UNION ALL SELECT id, id + 2 FROM {of}t_up"
                  ) == ([(2,)], None)
    assert _run(world.dsn, "SELECT n FROM public.t_log ORDER BY n") == [(2,), (3,)]


@pytest.mark.parametrize("shape", ["single writable", "federated writable"])
def test_a_write_that_breaks_a_deferred_key_is_refused_by_the_source_and_not_written(worlds, shape):
    """Before the commit. And one that mends it in the same string is not: the keys are checked after the last statement."""
    world = worlds(LINKED)
    adapter, prefix = _attached(shape, world.as_reader)
    answer, error = _write(adapter, prefix, f"INSERT INTO {prefix}t_low VALUES (2, 1)")
    assert answer is None and "violates foreign key constraint" in str(error) and "SET CONSTRAINTS" in str(error), (answer, error)
    assert _run(world.dsn, "SELECT count(*) FROM public.t_low") == [(0,)] and _held(world) == []
    assert _write(adapter, prefix, f"INSERT INTO {prefix}t_low VALUES (2, 1); INSERT INTO {prefix}t_up VALUES (2)") == ([(1,)], None)
    assert _run(world.dsn, "SELECT up FROM public.t_low") == [(2,)]


@pytest.mark.parametrize("shape", ["single writable", "federated writable"])
def test_only_a_write_asks_for_its_deferred_keys(worlds, shape):
    world = worlds(LINKED)
    adapter, prefix = _attached(shape, world.as_reader)
    for sql, asked in ((f"SELECT count(*) FROM {prefix}t_low", 0), (f"EXPLAIN INSERT INTO {prefix}t_low VALUES (1, 1)", 0),
                       (f"INSERT INTO {prefix}t_low VALUES (1, 1)", 1)):
        sent = _statements(_sent(adapter._con, lambda sql=sql: _write(adapter, prefix, sql)))
        assert sum("SET CONSTRAINTS ALL IMMEDIATE" in statement for statement in sent) == asked, sql

"""A numeric's digits, an enum's labels and a composite's fields changed on a PostgreSQL source are compared with
DuckDB's record of them before each statement that reads a column of the type, or writes values to its table, is sent.

DuckDB records each column's type when it reads the source's catalogue, and reads what PostgreSQL sends by that record.
A migration can change these and leave the type's oid as it was. DuckDB then read a numeric by its old digits, 19.99 as
1999.00 with no error, gave a composite's fields under each other's names, and refused an enum's new label; and it made
a value to write of the type of before, storing 1.2345 as 1.2300. So the check each statement passes before it is sent
(`mnemiq.adapters.duckdb.check_projections`) compares the record with the source in these too, for the table a statement
writes as for those it reads, and where they differ has DuckDB read the catalogue again first; a column read that DuckDB
could not read right even then is refused, before anything of the statement is sent, and so is a write that gives a value
to a numeric of digits DuckDB holds no decimal of. DuckDB records some types otherwise
than the source has them however often it reads the catalogue; two readings alike show it, and no statement after has it
read again for such a type.

The same holds of a column made one of a type DuckDB does not know and has PostgreSQL cast to text, a domain say: it read
the domain by the digits the column had before.

The cases run on the server MNEMIQ_TEST_PG_KEYS_DSN names, each through mnemiq's own adapters on a database of its own,
and each asserts on the source that the type was changed under one oid. Without the server they skip, or fail where
MNEMIQ_TEST_PG_KEYS_REQUIRED is 1 (`tests/pg_server.py`).
"""

from __future__ import annotations

import contextlib
import socket
import sqlite3
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path

import duckdb
import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from mnemiq.adapters import call_locks, pg_locks, pg_projection
from mnemiq.adapters import duckdb as duckdb_module
from mnemiq.adapters.base import QueryCancelled, QueryTimedOut, SourceNotReached
from mnemiq.adapters.duckdb import NoConnectionInTime
from mnemiq.adapters.federated import FederatedAdapter, SourceSpec
from tests.pg_server import server_dsn
from tests.test_a_postgresql_source_is_sent_no_filter import (_CATALOGUE_BATCH, _CHECK_COPY, _FACTS, _LEFT, _MADE_OF, SHAPES,
                                                              _attached, _checks_own, _sent, _statements)
from tests.test_a_postgresql_statement_is_decided_with_its_own_operators_and_casts import World

MOOD = "CREATE TYPE public.mood AS ENUM ('low', 'high');\n"
PAIR = "CREATE TYPE public.pair AS (a text, b text);\n"
HOLDER = MOOD + "CREATE TYPE public.inner_pair AS (a text, b text);\n" \
    "CREATE TYPE public.holder AS (m public.mood, p public.inner_pair, ps public.inner_pair[]);\n"


@dataclass(frozen=True)
class Changed:
    """A column `c` of `kind`, holding `values` (one a row, by `id` from 1), whose type the statements `then` change;
    and what it then holds, in the order PostgreSQL sorts its values. `made` makes the types it needs."""

    kind: str
    values: tuple[str, ...]
    then: tuple[str, ...]
    holds: tuple
    made: str = ""


def _exchange(kind: str, one: str = "a", other: str = "b") -> tuple[str, ...]:
    return tuple(f"ALTER TYPE public.{kind} RENAME ATTRIBUTE {was} TO {now}"
                 for was, now in ((one, "z"), (other, one), ("z", other)))


def _last(kind: str, value: str) -> tuple[str, ...]:
    """`public.pair`'s field b made one of `kind`, each row's of `value`."""
    return ("ALTER TYPE public.pair DROP ATTRIBUTE b", f"ALTER TYPE public.pair ADD ATTRIBUTE b {kind}",
            f"UPDATE public.t_case SET c = ('is a', {value})")


DIGITS = Changed("numeric(10, 2)", ("19.99",), ("ALTER TABLE public.t_case ALTER c TYPE numeric(12, 4)",),
                 (Decimal("19.9900"),))
TWO_PRICES = Changed("numeric(10, 2)", ("5000", "20000"), DIGITS.then, (Decimal("5000"), Decimal("20000")))
LABEL = Changed("public.mood", ("'high'",), ("ALTER TYPE public.mood ADD VALUE 'mid' BEFORE 'high'",
                                             "UPDATE public.t_case SET c = 'mid'"), ("mid",), MOOD)
FIELDS = Changed("public.pair", ("('is a', 'is b')",), _exchange("pair"), ({"b": "is a", "a": "is b"},), PAIR)
CHANGED = {
    "a numeric's digits": DIGITS,
    "a numeric's digits before the point": Changed(
        "numeric(4, 2)", ("19.99",), ("ALTER TABLE public.t_case ALTER c TYPE numeric(30, 2)",
                                      "UPDATE public.t_case SET c = 1234567890123456789012345678.25"),
        (Decimal("1234567890123456789012345678.25"),)),
    "a numeric given digits": Changed(
        "numeric", ("19.99",), ("ALTER TABLE public.t_case ALTER c TYPE numeric(10, 2)",), (Decimal("19.99"),)),
    "a numeric's digits taken away": Changed(
        "numeric(10, 2)", ("19.99",), ("ALTER TABLE public.t_case ALTER c TYPE numeric",
                                       "UPDATE public.t_case SET c = 19.98765"), (19.98765,)),
    "a numeric given more digits than DuckDB's own holds": Changed(
        "numeric(10, 2)", ("19.99",), ("ALTER TABLE public.t_case ALTER c TYPE numeric(50, 4)",), (19.99,)),
    "an array of numerics' digits": Changed(
        "numeric(10, 2)[]", ("'{19.99}'",), ("ALTER TABLE public.t_case ALTER c TYPE numeric(12, 4)[]",),
        ([Decimal("19.9900")],)),
    "an enum's label added": LABEL,
    "an enum's label renamed": Changed(
        "public.mood", ("'high'",), ("ALTER TYPE public.mood RENAME VALUE 'high' TO 'top'",), ("top",), MOOD),
    "an enum's two labels exchanged": Changed(
        "public.mood", ("'high'", "'low'"), ("ALTER TYPE public.mood RENAME VALUE 'high' TO 'x'",
                                             "ALTER TYPE public.mood RENAME VALUE 'low' TO 'high'",
                                             "ALTER TYPE public.mood RENAME VALUE 'x' TO 'low'"), ("high", "low"), MOOD),
    "an array's enum's label renamed": Changed(
        "public.mood[]", ("'{low,high}'",), ("ALTER TYPE public.mood RENAME VALUE 'high' TO 'top'",),
        (["low", "top"],), MOOD),
    "a composite's two fields exchanging names": FIELDS,
    "a composite's field added": Changed(
        "public.pair", ("('is a', 'is b')",), ("ALTER TYPE public.pair ADD ATTRIBUTE c integer",),
        ({"a": "is a", "b": "is b", "c": None},), PAIR),
    "a composite's field dropped": Changed(
        "public.pair", ("('is a', 'is b')",), ("ALTER TYPE public.pair DROP ATTRIBUTE a",), ({"b": "is b"},), PAIR),
    "a composite's last field made another type": Changed(
        "public.pair", ("('is a', 'is b')",), _last("integer", "7"), ({"a": "is a", "b": 7},), PAIR),
    "a composite given a field of an enum made since": Changed(
        "public.pair", ("('is a', 'is b')",), (
            "CREATE TYPE public.since AS ENUM ('s')", "ALTER TYPE public.pair ADD ATTRIBUTE c public.since",
            "UPDATE public.t_case SET c = ('is a', 'is b', 's')"), ({"a": "is a", "b": "is b", "c": "s"},), PAIR),
    "a composite given a field of a composite made before it": Changed(
        "public.pair", ("('is a', 'is b')",), _last("public.before", "ROW(1, 2)"),
        ({"a": "is a", "b": {"x": 1, "y": 2}},), "CREATE TYPE public.before AS (x integer, y integer);\n" + PAIR),
    "a composite given a field of another schema's composite made since": Changed(
        "public.pair", ("('is a', 'is b')",), (
            "CREATE SCHEMA since", "CREATE TYPE since.pt AS (x integer)", *_last("since.pt", "ROW(1)")),
        ({"a": "is a", "b": {"x": 1}},), PAIR),
    "a composite's last field made an array of its type": Changed(
        "public.pair", ("('is a', 'is b')",), _last("text[]", "'{is b}'"), ({"a": "is a", "b": ["is b"]},), PAIR),
    "an array's composite's fields exchanging names": Changed(
        "public.pair[]", ("ARRAY[('is a', 'is b')::public.pair]",), FIELDS.then, ([{"b": "is a", "a": "is b"}],), PAIR),
    "a label of an enum a composite holds": Changed(
        "public.holder", ("('high', ('is a', 'is b'), '{}')",), LABEL.then[:1] + (
            "UPDATE public.t_case SET c.m = 'mid'",), ({"m": "mid", "p": {"a": "is a", "b": "is b"}, "ps": []},), HOLDER),
    "the fields of a composite an array in a composite holds": Changed(
        "public.holder", ("('high', ARRAY[('is a', 'is b')::public.inner_pair])",), _exchange("inner_pair"),
        ({"m": "high", "ps": [{"b": "is a", "a": "is b"}]},), HOLDER.replace("p public.inner_pair, ", "")),
    "a column added to the table whose row type it is": Changed(
        "public.other", ("(1, 'is b')",), ("ALTER TABLE public.other ADD COLUMN c integer",),
        ({"a": 1, "b": "is b", "c": None},), "CREATE TABLE public.other (a integer, b text);\n"),
}


# A composite two of whose fields differ in case alone, of which DuckDB makes no table: no statement on a table with a
# column of it is sent, as no lock can be shown to be held for it.
APART_IN_CASE = {
    "two fields whose names differ in case alone exchanging them": Changed(
        "public.pair", ("('is a', 'is A')",), _exchange("pair", "a", '"A"'), ({"A": "is a", "a": "is A"},),
        'CREATE TYPE public.pair AS (a text, "A" text);\n'),
    "a field added to two whose names differ in case alone": Changed(
        "public.pair", ("('is a', 'is A')",), ("ALTER TYPE public.pair ADD ATTRIBUTE c integer",),
        ({"a": "is a", "A": "is A", "c": None},), 'CREATE TYPE public.pair AS (a text, "A" text);\n'),
    "a field added to a composite that holds such a one": Changed(
        "public.holder", ("(1, ('is a', 'is A'))",), ("ALTER TYPE public.holder ADD ATTRIBUTE c integer",),
        ({"n": 1, "p": {"a": "is a", "A": "is A"}, "c": None},),
        'CREATE TYPE public.pair AS (a text, "A" text); CREATE TYPE public.holder AS (n integer, p public.pair);\n'),
}


@pytest.fixture
def worlds():
    made: list[World] = []
    yield lambda ddl="", **more: made.append(World(server_dsn(), ddl, **more)) or made[-1]
    for world in made:
        world.drop()


def _world(worlds, case: Changed, more: str = "") -> World:
    rows = ", ".join(f"({i}, {value})" for i, value in enumerate(case.values, 1))
    return worlds(f"{case.made}CREATE TABLE public.t_case (id integer, c {case.kind});\n"
                  f"INSERT INTO public.t_case VALUES {rows};\n"
                  f"CREATE TABLE public.t_other (n integer); INSERT INTO public.t_other VALUES (7);\n{more}"
                  "GRANT DELETE ON public.t_case TO PUBLIC;")


# The type of `t_case.c`, by its oid and by all PostgreSQL holds of it: as written, digits and all, and the labels and
# fields of every enum and composite there.
_TYPE = """SELECT CAST(a.atttypid AS bigint), pg_catalog.format_type(a.atttypid, a.atttypmod),
 (SELECT pg_catalog.array_agg((e.enumtypid, e.enumlabel) ORDER BY e.enumtypid, e.enumsortorder)::text FROM pg_enum e),
 (SELECT pg_catalog.array_agg((f.attrelid, f.attname, f.atttypid) ORDER BY f.attrelid, f.attnum)::text
  FROM pg_attribute f JOIN pg_class r ON r.oid = f.attrelid AND r.relname IN ('pair', 'inner_pair', 'holder', 'other')
  WHERE f.attnum > 0 AND NOT f.attisdropped)
 FROM pg_attribute a WHERE a.attrelid = 'public.t_case'::regclass AND a.attname = 'c'"""


def _change(world: World, then: tuple[str, ...], same_oid: bool = True) -> None:
    """Change the type of `t_case.c` by `then`, and see on the source that it changed and that its oid did not, but
    where it is made another type (`same_oid` False)."""
    with psycopg.connect(world.as_maker, autocommit=True) as con:
        (oid, *before), = con.execute(_TYPE).fetchall()
        for sql in then:
            con.execute(sql)
        (still, *after), = con.execute(_TYPE).fetchall()
    assert (still == oid) is same_oid and before != after, (before, after)


def _read(adapter, sql: str) -> tuple[list[tuple], int, int]:
    """The rows `sql` answers, how many times DuckDB read the source's catalogue for it, and how many catalogue
    statements the check sent. A federation is given the source a write writes to, as mnemiq gives it."""
    answer: list = []
    sent = _statements(_sent(adapter._con, lambda: answer.append(
        adapter.execute_write(sql, ["fa"]) if hasattr(adapter, "execute_write") and not sql.startswith("SELECT")
        else adapter.execute(sql))))
    return (answer[0], sum(_CATALOGUE_BATCH in statement for statement in sent),
            sum(_asks_of_columns(statement) for statement in sent))


def _asks_of_columns(statement: str) -> bool:
    """Whether `statement` is one of the check's questions about columns and their types, and none of its locks'."""
    return (found := _CHECK_COPY.fullmatch(statement)) is not None and found["columns"] in (
        _FACTS, _MADE_OF, '"function_oid"')


TWO_SHAPES = ["single read-only", "federated writable"]


@pytest.mark.parametrize(("name", "shape"), [(name, shape) for name, case in CHANGED.items()
                                             for shape in (SHAPES if case in (DIGITS, LABEL, FIELDS) else TWO_SHAPES)])
def test_a_type_changed_under_its_oid_is_read_as_it_now_is(worlds, name, shape):
    """Read once before the change, so DuckDB records the type of before; read after it, DuckDB has read the catalogue
    again once and the answer is the column's, as an adapter attached since gives it; read once more, the record is the
    source's and is not read again; and the adapter reads its other tables."""
    case = CHANGED[name]
    world = _world(worlds, case)
    adapter, prefix = _attached(shape, world.as_reader)
    sql = f"SELECT c FROM {prefix}t_case ORDER BY c"
    assert len(adapter.execute(sql)) == len(case.values)
    _change(world, case.then)
    holds = [(value,) for value in case.holds]
    assert _attached(shape, world.as_reader)[0].execute(sql) == holds
    rows, read_again, _ = _read(adapter, sql)
    assert rows == holds and [type(value) for value, in rows] == [type(value) for value in case.holds]
    assert read_again == (1 if shape.startswith("single") else 2)  # each source attached, once
    assert _read(adapter, sql)[:2] == (holds, 0)
    assert adapter.execute(f"SELECT n FROM {prefix}t_other") == [(7,)]


@pytest.mark.parametrize("shape", TWO_SHAPES)
@pytest.mark.parametrize("name", list(APART_IN_CASE))
def test_a_table_with_a_composite_whose_fields_differ_in_case_alone_is_refused_whatever_is_read_of_it(worlds, name, shape):
    case = APART_IN_CASE[name]
    world = _world(worlds, case)
    adapter, prefix = _attached(shape, world.as_reader)
    for then in ((), case.then):
        if then:
            _change(world, then)
        for column in ("c", "id"):
            with pytest.raises(duckdb.PermissionException, match="two of whose fields differ in case alone"):
                adapter.execute(f"SELECT {column} FROM {prefix}t_case")
        assert adapter.execute(f"SELECT n FROM {prefix}t_other") == [(7,)]


def _run(adapter, prefix: str, sql: str) -> None:
    adapter.execute_write(sql, ["fa"]) if prefix else adapter.execute(sql)


# A write that reads the column, by what it does to the rows of `t_case` (`t_copy`, made as the column is after the
# change, starts empty): the statement, the table to look at after it, and what that table then holds, as text.
WRITES = {
    "an UPDATE by a numeric": (DIGITS, "UPDATE {t} SET id = 9 WHERE c = 19.99", "t_case", [(9, "19.9900")]),
    "a DELETE by a numeric": (DIGITS, "DELETE FROM {t} WHERE c > 1000", "t_case", [(1, "19.9900")]),
    "a DELETE by a numeric of one row of two": (TWO_PRICES, "DELETE FROM {t} WHERE c > 10000", "t_case",
                                                [(1, "5000.0000")]),
    "an INSERT of a numeric read": (DIGITS, "INSERT INTO {copy} SELECT id, c FROM {t}", "t_copy", [(1, "19.9900")]),
    "an UPDATE by an enum": (LABEL, "UPDATE {t} SET id = 9 WHERE c = 'mid'", "t_case", [(9, "mid")]),
    "an UPDATE by a composite's field": (FIELDS, "UPDATE {t} SET id = 9 WHERE c.b = 'is a'", "t_case",
                                         [(9, '("is a","is b")')]),
}


@pytest.mark.parametrize("shape", [shape for shape in SHAPES if shape.endswith("writable")])
@pytest.mark.parametrize("name", list(WRITES))
def test_a_write_that_reads_a_column_whose_type_changed_reads_it_as_it_now_is(worlds, name, shape):
    case, sql, table, holds = WRITES[name]
    world = _world(worlds, case, "CREATE TABLE public.t_copy (id integer, c numeric(12, 4));\n")
    adapter, prefix = _attached(shape, world.as_reader)
    assert len(adapter.execute(f"SELECT id, c FROM {prefix}t_case")) == len(case.values)
    _change(world, case.then)
    _run(adapter, prefix, sql.format(t=f"{prefix}t_case", copy=f"{prefix}t_copy"))
    assert world.run(f"SELECT id, c::text FROM public.{table}") == holds


# ---- the table a statement writes -----------------------------------------------------------------------------------

WRITABLE = [shape for shape in SHAPES if shape.endswith("writable")]
MONEY = Changed("numeric(10, 2)", ("19",), DIGITS.then, ())


def _made(kind: str, value: str, now: str) -> Changed:
    return Changed(kind, (value,), (f"ALTER TABLE public.t_case ALTER c TYPE {now}",), ())


# A write that reads no column whose type changed: the change, whether the type keeps its oid, the statement, and the
# row it stores, as text.
STORES = {
    "an INSERT of values": (MONEY, True, "INSERT INTO {t} VALUES (2, 1.2345)", (2, "1.2345")),
    "an INSERT of rows read": (MONEY, True, "INSERT INTO {t} SELECT n, 1.2345 FROM {other}", (7, "1.2345")),
    "an UPDATE of every row": (MONEY, True, "UPDATE {t} SET c = 5.4321", (1, "5.4321")),
    "an UPDATE by another column": (MONEY, True, "UPDATE {t} SET c = 5.4321 WHERE id = 1", (1, "5.4321")),
    "an INSERT that updates on a conflict": (
        MONEY, True, "INSERT INTO {t} VALUES (1, 5.4321) ON CONFLICT (id) DO UPDATE SET c = excluded.c", (1, "5.4321")),
    "an INSERT that does nothing on a conflict": (
        MONEY, True, "INSERT INTO {t} VALUES (2, 1.2345) ON CONFLICT DO NOTHING", (2, "1.2345")),
    "a MERGE": (MONEY, True, "MERGE INTO {t} t USING (SELECT 2 AS id, 1.2345 AS c) s ON t.id = s.id "
                             "WHEN NOT MATCHED THEN INSERT VALUES (s.id, s.c)", (2, "1.2345")),
    "digits taken away": (_made("numeric(10, 2)", "19", "numeric"), True, "INSERT INTO {t} VALUES (2, 1.2345)",
                          (2, "1.2345")),
    "a precision past DuckDB's decimal": (_made("numeric(10, 2)", "19", "numeric(40, 4)"), True,
                                          "INSERT INTO {t} VALUES (2, 1.2345)", (2, "1.2345")),
    "an array's digits": (_made("numeric(10, 2)[]", "'{19}'", "numeric(12, 4)[]"), True,
                          "INSERT INTO {t} VALUES (2, [1.2345])", (2, "{1.2345}")),
    "an integer made a numeric": (_made("integer", "19", "numeric(12, 4)"), False,
                                  "INSERT INTO {t} VALUES (2, 1.2345)", (2, "1.2345")),
    "a real made a double": (_made("real", "19", "double precision"), False,
                             "UPDATE {t} SET c = 1.23456789012", (1, "1.23456789012")),
    "a numeric made a domain of other digits": (
        Changed("numeric(10, 2)", ("19",), ("ALTER TABLE public.t_case ALTER c TYPE public.price",), (),
                "CREATE DOMAIN public.price AS numeric(12, 4);\n"), False,
        "INSERT INTO {t} VALUES (2, 1.2345)", (2, "1.2345")),
    "an array of numerics made one of a domain": (
        Changed("numeric(10, 2)[]", ("'{19}'",), ("ALTER TABLE public.t_case ALTER c TYPE public.price[]",), (),
                "CREATE DOMAIN public.price AS numeric(12, 4);\n"), False,
        "INSERT INTO {t} VALUES (2, [1.2345])", (2, "{1.2345}")),
    "a double made money": (_made("double precision", "19", "money USING c::numeric::money"), False,
                            "INSERT INTO {t} VALUES (2, '2.50')", (2, "$2.50")),
    "an enum's label": (Changed(LABEL.kind, LABEL.values, LABEL.then[:1], (), MOOD), True,
                        "INSERT INTO {t} SELECT n, w FROM {words}", (8, "mid")),
    "a composite's fields": (Changed("public.pair", ("(1, 2)",), FIELDS.then, (),
                                     "CREATE TYPE public.pair AS (a integer, b integer);\n"), True,
                             "INSERT INTO {t} SELECT n, {{'a': n, 'b': n + 1}} FROM {other}", (7, "(8,7)")),
}


def _assert_read_again_once(counts: list[int], shape: str, times: int = 1) -> None:
    """Of statements sent one after another, by how often DuckDB read a source's catalogue for each: `times` for the
    first, each source once; a federation's other source, if at all, as it is first asked of a table read."""
    if shape.startswith("single"):
        assert counts == [times] + [0] * (len(counts) - 1)
    else:
        assert counts[0] >= times and sum(counts) <= 2 * times, counts


@pytest.mark.parametrize("shape", WRITABLE)
@pytest.mark.parametrize("name", list(STORES))
def test_a_value_is_written_as_the_type_the_column_now_is(worlds, name, shape):
    """The table read before the change, so DuckDB records the type of before; the write has DuckDB read the catalogue
    again, once, and stores the value; the next writes have it read again no more."""
    case, same_oid, sql, stored = STORES[name]
    world = _world(worlds, case, "ALTER TABLE public.t_case ADD PRIMARY KEY (id);\nCREATE TABLE public.t_words "
                                 "(n integer, w text); INSERT INTO public.t_words VALUES (8, 'mid');\n")
    adapter, prefix = _attached(shape, world.as_reader)
    named = {"t": f"{prefix}t_case", "other": f"{prefix}t_other", "words": f"{prefix}t_words"}
    adapter.execute("SELECT id FROM {t}".format(**named))
    _change(world, case.then, same_oid)
    read_again = [_read(adapter, sql.format(**named))[1]]
    assert world.run(f"SELECT id, c::text FROM public.t_case WHERE id = {stored[0]}") == [stored]
    for after in ("UPDATE {t} SET id = id + 100", "INSERT INTO {t} (id) VALUES (50)", "INSERT INTO {t} (id) VALUES (51)"):
        read_again.append(_read(adapter, after.format(**named))[1])
    _assert_read_again_once(read_again, shape)


# Columns a table may hold beside the one written: some no read is let have, and some DuckDB records otherwise than the
# source has them however often it reads the catalogue.
BESIDE = """CREATE TYPE public.host AS (n text, i inet); CREATE DOMAIN public.whole AS integer;
CREATE TYPE public.vectors AS (v int2vector, no integer); CREATE TYPE public."text" AS ENUM ('own');
CREATE TYPE public."numeric" AS (x integer); CREATE TYPE public.xy AS (x int, y int);
CREATE TYPE public.holds AS (a integer); CREATE TYPE public."XY" AS (y int, x int);
ALTER TYPE public.holds ADD ATTRIBUTE p public."XY";
CREATE TABLE public.t_beside (id integer PRIMARY KEY, c numeric(10, 2), n numeric(3, -2), m numeric(10, 19), i inet,
 w public.whole, h public.host, hs public.host[], "same" integer, "SAME" text, v public.vectors, t public."text",
 ts public."text"[], u public."numeric", o public.holds);
INSERT INTO public.t_beside (id, c) VALUES (1, 19);
"""


@pytest.mark.parametrize("shape", WRITABLE)
def test_a_write_beside_columns_no_read_is_let_have_is_sent(worlds, shape):
    """Each is made as DuckDB makes it, the digits of the column written noticed among them; the catalogue is read again
    twice at the first, for the types whose record stays another than the source's, and at none after. An INSERT with an ON
    CONFLICT, whose plan names no table it writes, has each table it scans compared, and is not refused for a column it
    does not read of one."""
    world = _world(worlds, MONEY, BESIDE + "ALTER TABLE public.t_case ADD PRIMARY KEY (id);\n")
    adapter, prefix = _attached(shape, world.as_reader)
    target = f"{prefix}t_beside"
    adapter.execute(f"SELECT id FROM {target}")
    with psycopg.connect(world.as_maker, autocommit=True) as con:
        con.execute("ALTER TABLE public.t_beside ALTER c TYPE numeric(12, 4)")
    _assert_read_again_once([_read(adapter, sql)[1] for sql in (
        f"INSERT INTO {target} (id, c) VALUES (2, 1.2345)", f"INSERT INTO {target} (id, c) VALUES (3, 1.2345)",
        f"UPDATE {target} SET c = 5.4321 WHERE id = 3")], shape, times=2)
    assert world.run("SELECT id, c::text FROM public.t_beside ORDER BY id") == [
        (1, "19.0000"), (2, "1.2345"), (3, "5.4321")]
    upsert = (f"INSERT INTO {prefix}t_case SELECT id, 1.5 FROM {target} WHERE id < 3 "
              "ON CONFLICT (id) DO UPDATE SET c = excluded.c")
    assert [_read(adapter, upsert)[1] for _ in range(2)] == [0, 0]
    assert world.run("SELECT id, c::text FROM public.t_case ORDER BY id") == [(1, "1.50"), (2, "1.50")]


@pytest.mark.parametrize("shape", WRITABLE)
@pytest.mark.parametrize("kind", ["numeric(3, -2)", "public.host", "public.whole[]", "public.span"])
def test_a_write_is_not_refused_for_a_table_of_its_name_in_another_schema(worlds, kind, shape):
    """Whose column of the name written is one no read is let have; and it is stored as the type its own column now is.
    A write that reads the column is refused, as a read of it is: the plan does not say which table is read."""
    world = _world(worlds, MONEY, "CREATE TYPE public.host AS (n text, i inet); CREATE DOMAIN public.whole AS integer;\n"
                   "CREATE TYPE public.span AS RANGE (subtype = float8); ALTER TABLE public.t_case ADD PRIMARY KEY (id);\n"
                   f"CREATE SCHEMA other; CREATE TABLE other.t_case (id integer, c {kind});\n")
    adapter, prefix = _attached(shape, world.as_reader)
    adapter.execute(f"SELECT id FROM {prefix}t_case")
    _change(world, MONEY.then)
    for sql in ("INSERT INTO {t} VALUES (2, 1.2345)", "UPDATE {t} SET c = 5.4321 WHERE id = 1",
                "INSERT INTO {t} VALUES (2, 6.5432) ON CONFLICT (id) DO UPDATE SET c = excluded.c",
                "INSERT INTO {t} VALUES (3, 7.6543) ON CONFLICT DO NOTHING", "DELETE FROM {t} WHERE id = 9"):
        _run(adapter, prefix, sql.format(t=f"{prefix}t_case"))
    holds = [(1, "5.4321"), (2, "6.5432"), (3, "7.6543")]
    assert world.run("SELECT id, c::text FROM public.t_case ORDER BY id") == holds
    if kind == "numeric(3, -2)":
        with pytest.raises(duckdb.PermissionException, match="\"other\".\"t_case\" is not read through DuckDB"):
            _run(adapter, prefix, f"DELETE FROM {prefix}t_case WHERE c > 0")
        assert world.run("SELECT id, c::text FROM public.t_case ORDER BY id") == holds


def test_a_table_of_the_written_ones_name_that_duckdb_has_no_record_of_has_nothing_read_again(worlds):
    """One in a schema made since DuckDB read the catalogue, another session's temporary one, one in a schema the role
    may not use, one of no column: the plan names the table written alone, so each could be it."""
    world = _world(worlds, MONEY, "CREATE SCHEMA hidden; CREATE TABLE hidden.t_case (id integer, c text);\n"
                                  "CREATE SCHEMA bare; CREATE TABLE bare.t_case ();\n")
    with psycopg.connect(world.dsn, autocommit=True) as con:
        con.execute(f"REVOKE ALL ON SCHEMA hidden FROM {world.reader}")
        adapter, _ = _attached("single writable", world.as_reader)
        adapter.execute("SELECT id FROM t_case")
        con.execute("CREATE SCHEMA since; CREATE TABLE since.t_case (id integer, z text); "
                    "CREATE TEMPORARY TABLE t_case (z text)")
        for i in (2, 3):
            assert _read(adapter, f"INSERT INTO t_case VALUES ({i}, 1.25)")[1] == 0
        _change(world, MONEY.then)
        assert _read(adapter, "INSERT INTO t_case VALUES (4, 1.2345)")[1] == 1
        _change(world, ("ALTER TABLE public.t_case ALTER c TYPE numeric(12, 5)",))
        adapter.execute_arrow("UPDATE t_case SET c = 1.23456 WHERE id = 4")  # by the adapter's other door too
    assert world.run("SELECT c::text FROM public.t_case ORDER BY id")[1:] == [("1.25000",), ("1.25000",), ("1.23456",)]


@pytest.mark.parametrize("name", ["it's", 'a "quote"', "a.dot", "a\nbreak", "ends\n", "é" * 31 + "x", "T_Case", " "])
def test_a_table_named_oddly_is_written_as_the_type_its_column_now_is(worlds, name):
    """And where another schema holds a table of the name too."""
    table = '"' + name.replace('"', '""') + '"'
    schemas = ("public", "other")
    world = _world(worlds, MONEY, "CREATE SCHEMA other;\n" + "".join(
        f"CREATE TABLE {schema}.{table} (id integer, c numeric(10, 2));\n" for schema in schemas)
        + "GRANT ALL ON ALL TABLES IN SCHEMA other TO PUBLIC;\n")
    adapter, _ = _attached("single writable", world.as_reader)
    adapter.execute(f"SELECT id FROM {table}")
    with psycopg.connect(world.as_maker, autocommit=True) as con:
        for schema in schemas:
            con.execute(f"ALTER TABLE {schema}.{table} ALTER c TYPE numeric(12, 4)")
        assert con.execute("SELECT count(*) FROM pg_catalog.pg_class WHERE relname = %s", (name,)).fetchone() == (2,)
    assert [_read(adapter, f"INSERT INTO {schema}.{table} VALUES (1, 1.2345)")[1] for schema in reversed(schemas)
            ] == [1, 0]
    for schema in schemas:
        assert world.run(f"SELECT c::text FROM {schema}.{table}") == [("1.2345",)]


def _send(adapter, prefix: str, sql: str, timeout_s: float | None, before_send) -> None:
    if prefix:
        adapter.execute_write(sql, ["fa"], timeout_s, before_send=before_send)
    else:
        adapter.execute(sql, timeout_s, before_send=before_send)


# What the log says of a source a call goes on without.
NOT_COMPARED = ("the source of catalog '{}' did not say what its columns' types are ({}): a write that reads none of them "
                "goes on without the check of those it writes there")


@pytest.mark.parametrize("timeout_s", [None, 30])
@pytest.mark.parametrize("shape", WRITABLE)
def test_a_write_is_sent_where_the_source_does_not_say_what_its_table_is(worlds, caplog, shape, timeout_s):
    """To a role that may not read all the check asks of the catalogue, and of a name the check cannot ask: a write that
    reads no column is sent as DuckDB makes it, once, its `before_send` run once; a statement that reads one is
    refused. The log says so of each write to a table the check asks about."""
    world = _world(worlds, MONEY, 'CREATE TABLE public."a\\b" (id integer);\n')
    with psycopg.connect(world.dsn, autocommit=True) as con:
        con.execute("REVOKE SELECT ON pg_catalog.pg_auth_members FROM PUBLIC")
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        world.run("SELECT 1 FROM pg_auth_members")
    adapter, prefix = _attached(shape, world.as_reader)
    turns: list[str] = []
    for sql in (f"INSERT INTO {prefix}t_case VALUES (2, 1.25)", f"UPDATE {prefix}t_case SET c = 5",
                f'INSERT INTO {prefix}"a\\b" VALUES (1)'):
        _send(adapter, prefix, sql, timeout_s, lambda sql=sql: turns.append(sql))
        assert turns.pop() == sql and not turns
    assert [r.getMessage() for r in caplog.records if r.levelname == "WARNING"] == 2 * [
        NOT_COMPARED.format("fa" if prefix else "src", "it refused, or its answer was not read")]
    assert world.run("SELECT id, c::text FROM public.t_case ORDER BY id") == [(1, "5.00"), (2, "5.00")]
    assert world.run('SELECT id FROM public."a\\b"') == [(1,)]
    for sql in (f"SELECT c FROM {prefix}t_case", f"INSERT INTO {prefix}t_case SELECT id + 9, c FROM {prefix}t_case"):
        with pytest.raises(duckdb.PermissionException, match="could not be read from the source"):
            adapter.execute(sql, timeout_s)
    assert world.run("SELECT count(*) FROM public.t_case") == [(2,)]


NOT_HELD = ("the source of catalog '{}' did not let the table a write writes be held until it has run, or did not say that it "
            "is: the write is checked, and a change of the table can still come before it is sent")


@pytest.mark.parametrize(("granted", "timeout_s"), [("INSERT", None), ("INSERT", 20), ("INSERT (id, c)", 20)])
@pytest.mark.parametrize("refused", ["SELECT ON pg_catalog.pg_locks", "EXECUTE ON FUNCTION pg_catalog.pg_relation_filenode(regclass)",
                                     "EXECUTE ON FUNCTION pg_catalog.pg_table_is_visible(oid)"],
                         ids=["which locks it holds", "where a table's rows are", "something it does not ask"])
@pytest.mark.parametrize("shape", WRITABLE)
def test_a_write_is_checked_and_sent_where_the_source_does_not_say_that_its_table_is_held(worlds, caplog, shape, refused,
                                                                                          granted, timeout_s):
    """By a role that may insert alone, whose lock on the table comes after what the check read of it, to be compared under
    that lock with what only some roles may be told. The check without the lock still notices what the table is made of."""
    world = _world(worlds, MONEY)
    with psycopg.connect(world.dsn, autocommit=True) as con:
        con.execute(f'REVOKE ALL ON public.t_case FROM PUBLIC, "{world.reader}"; GRANT {granted} ON public.t_case TO "{world.reader}"')
        con.execute(f"REVOKE {refused} FROM PUBLIC")
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=20)
    writes, sent, started = ("INSERT INTO {t} SELECT n, 1.25 FROM {o}", "INSERT INTO {t} SELECT 9, 1.25 FROM {o} LIMIT 1",
                             "INSERT INTO {t} VALUES (2, 1.25)", "INSERT INTO {t} VALUES (2, 1.2345)"), [], time.monotonic()
    for sql in writes:
        if "1.2345" in sql:
            _change(world, MONEY.then)
        _send(adapter, prefix, sql.format(t=f"{prefix}t_case", o=f"{prefix}t_other"), timeout_s, lambda: sent.append(None))
    assert len(sent) == len(writes) and time.monotonic() - started < 15
    with psycopg.connect(world.as_maker) as con:
        stored = con.execute("SELECT id, c::text FROM public.t_case ORDER BY id, c").fetchall()
    assert stored == [
        (1, "19.0000"), (2, "1.2345"), (2, "1.2500"), (7, "1.2500"), (9, "1.2500")]
    said = {r.getMessage() for r in caplog.records if r.levelname == "WARNING"}
    assert said == (set() if "visible" in refused else {NOT_HELD.format("fa" if prefix else "src")})


@pytest.mark.parametrize("timeout_s", [None, 20])
@pytest.mark.parametrize("asks", ["comparison_statement", "children_statement"], ids=["the comparison", "what stands beneath it"])
@pytest.mark.parametrize("shape", WRITABLE)
def test_a_write_is_checked_and_sent_where_the_source_takes_too_long_to_say_that_its_table_is_held(worlds, monkeypatch, caplog,
                                                                                                   shape, asks, timeout_s):
    """Its own statement timeout ends the question: that is asked once a call, and the write is checked without it."""
    world, ask, asked = _world(worlds, MONEY, "CREATE TABLE public.t_below () INHERITS (public.t_case);"), getattr(pg_locks, asks), []
    with psycopg.connect(world.dsn, autocommit=True) as con:
        con.execute(f'REVOKE ALL ON public.t_case FROM PUBLIC, "{world.reader}"; GRANT INSERT ON public.t_case TO "{world.reader}"')
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=1)
    _send(adapter, prefix, f"INSERT INTO {prefix}t_case VALUES (2, 1.25)", timeout_s, None)
    _change(world, MONEY.then)

    def slow(*args, **more) -> str:
        asked.append(None)
        return f"SELECT * FROM ({ask(*args, **more)}) AS f WHERE (SELECT pg_catalog.pg_sleep(20)) IS NOT NULL"

    monkeypatch.setattr(pg_locks, asks, slow)
    for each in (3, 4):
        _send(adapter, prefix, f"INSERT INTO {prefix}t_case VALUES ({each}, 1.2345)", timeout_s, None)
    assert len(asked) == 2
    assert [r.getMessage() for r in caplog.records if r.levelname == "WARNING"] == [NOT_HELD.format("fa" if prefix else "src")] * 2
    with psycopg.connect(world.as_maker) as con:
        assert con.execute("SELECT c::text FROM public.t_case WHERE id > 2").fetchall() == [("1.2345",)] * 2


@pytest.mark.parametrize("read_before", [True, False])
@pytest.mark.parametrize("sql", ["INSERT INTO {t} VALUES (2, 1.25)", "UPDATE {t} SET c = 1.25"])
def test_a_write_is_sent_where_another_source_holding_a_table_of_its_name_is_not_reached(worlds, sql, read_before):
    """The plan names the table alone; the write goes to one, and the check asks that one. An UPDATE scans the table too,
    and which source's that is DuckDB tells by its record of them all, for which it opens each: it is not sent."""
    world, other = _world(worlds, MONEY), _world(worlds, MONEY)
    adapter, prefix = _attached("federated writable", world.as_reader, other.as_reader)
    if read_before:
        adapter.execute("SELECT id FROM fb.public.t_case")
    with psycopg.connect(other.dsn, autocommit=True) as con:
        con.execute(f"ALTER ROLE {other.reader} NOLOGIN")
        con.execute("SELECT pg_catalog.pg_terminate_backend(pid) FROM pg_catalog.pg_stat_activity WHERE usename = %s",
                    (other.reader,))
    with pytest.raises(psycopg.OperationalError, match="not permitted to log in"):
        psycopg.connect(other.as_reader)
    if sql.startswith("UPDATE"):
        with pytest.raises(SourceNotReached, match="was not sent"):
            adapter.execute_write(sql.format(t=f"{prefix}t_case"), ["fa"], 20)
        assert world.run("SELECT c::text FROM public.t_case") == [("19.00",)]
        return
    adapter.execute_write(sql.format(t=f"{prefix}t_case"), ["fa"], 20)
    assert world.run("SELECT c::text FROM public.t_case ORDER BY id DESC LIMIT 1") == [("1.25",)]


def test_a_read_the_source_does_not_answer_the_check_about_is_refused_and_asked_once(worlds):
    """A statement that writes nothing is not started again."""
    world = _world(worlds, MONEY)
    with psycopg.connect(world.dsn, autocommit=True) as con:
        con.execute("REVOKE SELECT ON pg_catalog.pg_auth_members FROM PUBLIC")
    adapter, _ = _attached("single writable", world.as_reader)

    def read() -> None:
        with pytest.raises(duckdb.PermissionException, match="could not be read from the source"):
            adapter.execute("SELECT c FROM t_case", 5)

    assert sum("pg_auth_members" in statement for statement in _statements(_sent(adapter._con, read))) == 1


def test_a_write_to_a_table_dropped_on_the_source_is_not_sent(worlds):
    """And nothing is read again for it: DuckDB's record of a table alone is not what the check is about."""
    world = _world(worlds, MONEY)
    adapter, _ = _attached("single writable", world.as_reader)
    adapter.execute("SELECT n FROM t_other")
    with psycopg.connect(world.dsn, autocommit=True) as con:
        con.execute("DROP TABLE public.t_other")

    def write() -> None:
        with pytest.raises(duckdb.PermissionException, match="the source has no such table as it names"):
            adapter.execute("INSERT INTO t_other VALUES (1)")

    assert not any(_CATALOGUE_BATCH in statement for statement in _statements(_sent(adapter._con, write)))


def _send_all(adapter, statements: tuple[str, ...]) -> int:
    """The `statements` sent as one string, each in a transaction of its own; how often its `before_send` was run."""
    turns: list[None] = []
    sql, before_send = "; COMMIT; BEGIN; ".join(statements), lambda: turns.append(None)
    if hasattr(adapter, "execute_write"):
        adapter.execute_write(sql, ["fa", "fb"], before_send=before_send)
    else:
        adapter.execute(sql, before_send=before_send)
    return len(turns)


@pytest.mark.parametrize("shape", WRITABLE)
def test_no_statement_of_a_call_is_sent_twice_where_the_source_does_not_say_what_a_later_ones_table_is(worlds, shape):
    """The first is committed before the second's table could be asked about, to a role that may not read all the check
    asks. Of the first's table, by its name, the check asks nothing."""
    world, single = _world(worlds, MONEY, 'CREATE TABLE public."a\\b" (id integer);\n'), shape.startswith("single")
    last = world if single else _world(worlds, MONEY)
    with psycopg.connect(last.dsn, autocommit=True) as con:
        con.execute("REVOKE SELECT ON pg_catalog.pg_auth_members FROM PUBLIC")
    adapter, prefix = _attached(shape, world.as_reader, *([] if single else [last.as_reader]))
    assert _send_all(adapter, (f'INSERT INTO {prefix}"a\\b" VALUES (1)',
                               f"INSERT INTO {'' if single else 'fb.public.'}t_case VALUES (2, 1.25)")) == 1
    assert world.run('SELECT id FROM public."a\\b"') == [(1,)]
    assert last.run("SELECT id FROM public.t_case WHERE id > 1") == [(2,)]


@pytest.mark.parametrize("shape", WRITABLE)
def test_no_statement_of_a_call_is_sent_twice_where_a_later_one_has_the_catalogue_read_again(worlds, shape):
    """For a numeric's digits, and for a type recorded otherwise than the source has it."""
    world = _world(worlds, DIGITS, "CREATE TABLE public.t_log (id integer);\n"
                   "CREATE TYPE public.v AS (no integer, v int2vector); CREATE TABLE public.t_v (vs public.v[]);\n"
                   "INSERT INTO public.t_v VALUES (ARRAY[ROW(7, '1')::public.v]);\n")
    adapter, prefix = _attached(shape, world.as_reader)
    adapter.execute(f"SELECT c FROM {prefix}t_case")
    _change(world, DIGITS.then)
    log, lock = f"INSERT INTO {prefix}t_log", duckdb_module._catalogue_lock(adapter._con)
    assert _send_all(adapter, (
        f"{log} VALUES (1)", f"{log} SELECT 2 FROM {prefix}t_case WHERE c = 19.99",
        f"{log} SELECT 3 FROM {prefix}t_v WHERE vs[1].no = 7")) == 1
    assert lock.generation == 3 and len(lock.as_new) == (2 if prefix else 1)  # as each source has it
    assert world.run("SELECT id FROM public.t_log ORDER BY id") == [(1,), (2,), (3,)]


class _Silent:
    """In front of a server, what a source that stops answering is to its clients: from `stop` on, each connection stays
    open and a new one is accepted, and nothing comes back on any; until `go_on`."""

    def __init__(self, dsn: str) -> None:
        self._to = conninfo_to_dict(dsn)
        self._listener, self._answers = socket.create_server(("127.0.0.1", 0)), threading.Event()
        self.dsn = make_conninfo(dsn, host="127.0.0.1", hostaddr=None, port=self._listener.getsockname()[1])
        self.go_on()
        threading.Thread(target=self._accept, daemon=True).start()

    def stop(self) -> None:
        self._answers.clear()

    def go_on(self) -> None:
        self._answers.set()

    def _accept(self) -> None:
        with contextlib.suppress(OSError):  # closed
            while True:
                client, _ = self._listener.accept()
                server = socket.create_connection((self._to["host"], int(self._to["port"])))
                for one, other in ((client, server), (server, client)):
                    threading.Thread(target=self._pass, args=(one, other), daemon=True).start()

    def _pass(self, one: socket.socket, other: socket.socket) -> None:
        with contextlib.suppress(OSError):
            while data := one.recv(65536):
                self._answers.wait()
                other.sendall(data)
            other.shutdown(socket.SHUT_WR)

    def close(self) -> None:
        self.go_on()
        self._listener.close()


def test_a_write_to_a_source_that_is_no_postgresql_one_is_asked_about_nowhere(worlds, monkeypatch, tmp_path):
    world, path, ask, asked = _world(worlds, MONEY), tmp_path / "other.sqlite", duckdb_module._column_facts, []
    monkeypatch.setattr(duckdb_module, "_column_facts",
                        lambda cursor, catalog, tables: asked.append(catalog) or ask(cursor, catalog, tables))
    with contextlib.closing(sqlite3.connect(path)) as con:
        con.execute("CREATE TABLE t_case (id integer, c text)")
    adapter = FederatedAdapter([SourceSpec(id="fa", kind="postgres", target=world.as_reader, catalog="fa", schema="public"),
                                SourceSpec(id="lite", kind="sqlite", target=str(path), catalog="lite", schema="main")],
                               read_only=False, statement_timeout_s=30)
    assert adapter.execute_write("INSERT INTO lite.main.t_case VALUES (2, 'x')", ["lite"]) == [(1,)]
    assert adapter.execute("SELECT id, c FROM lite.main.t_case") == [(2, "x")]
    # nor is it for one that reads from it, and the source written is
    assert adapter.execute("SELECT id FROM fa.public.t_case") == [(1,)]
    _change(world, MONEY.then)
    assert adapter.execute_write("INSERT INTO fa.public.t_case SELECT id, 1.2345 FROM lite.main.t_case",
                                 ["fa", "lite"]) == [(1,)]
    assert world.run("SELECT c::text FROM public.t_case WHERE id = 2") == [("1.2345",)] and set(asked) == {"fa"}


@pytest.mark.parametrize("read_before", [True, False])
@pytest.mark.parametrize("sql", ["INSERT INTO {t} VALUES (2, 1.2345)"])
def test_a_write_waits_for_no_other_source_on_account_of_the_table_it_writes(worlds, sql, read_before):
    """One that holds a table of the written one's name, and has stopped answering: the plan names the table alone. The
    write's own source is asked, so the column's digits, changed since, are noticed."""
    world, other = _world(worlds, MONEY), _world(worlds, MONEY)
    silent = _Silent(other.as_reader)
    try:
        adapter, prefix = _attached("federated writable", world.as_reader, silent.dsn)
        adapter.execute(f"SELECT a.id FROM {prefix}t_case a, fb.public.t_case b" if read_before
                        else f"SELECT 1 FROM {prefix}t_case")
        _change(world, MONEY.then)
        silent.stop()
        done: list[list[tuple]] = []
        write = threading.Thread(daemon=True, target=lambda: done.append(
            adapter.execute_write(sql.format(t=f"{prefix}t_case"), ["fa"], 20)))
        write.start()
        write.join(10)
        assert done == [[(1,)]]
        assert world.run("SELECT c::text FROM public.t_case ORDER BY id DESC LIMIT 1") == [("1.2345",)]
        read = threading.Thread(daemon=True, target=lambda: done.append(adapter.execute("SELECT id FROM fb.public.t_case")))
        read.start()
        read.join(1)
        assert read.is_alive() and len(done) == 1  # it did stop answering
        silent.go_on()
        read.join(20)
        assert done[1:] == [[(1,)]]
    finally:
        silent.close()


def test_a_write_is_sent_where_the_sources_own_limit_ends_what_the_check_asks_of_its_table(worlds):
    """And where the call's own time runs out first, the call is timed out, and nothing is written."""
    world = _world(worlds, MONEY)
    adapter, _ = _attached("single writable", world.as_reader, statement_timeout_s=1)
    adapter.execute("SELECT id FROM t_case")
    with psycopg.connect(world.dsn) as holder:
        holder.execute("LOCK TABLE pg_catalog.pg_range IN ACCESS EXCLUSIVE MODE")
        started = time.monotonic()
        adapter.execute("INSERT INTO t_case VALUES (2, 1.25)", timeout_s=20)
        assert time.monotonic() - started > 0.9  # the check waited for the lock until the source ended it
        with pytest.raises((QueryTimedOut, NoConnectionInTime)):
            adapter.execute("INSERT INTO t_case VALUES (3, 1.25)", timeout_s=0.5)
    assert world.run("SELECT id FROM public.t_case ORDER BY id") == [(1,), (2,)]


def _unanswered_once(monkeypatch, asks: str, catalog: str) -> list:
    """Have the check's question `asks` to `catalog` take the source longer than its own statement timeout, which ends
    it, once; the list given is empty from then on."""
    ask, due = getattr(duckdb_module, asks), ["SELECT 1 AS one FROM pg_catalog.pg_sleep(30)"]

    def asked(cursor, of, *more):
        if of == catalog and due:
            duckdb_module._source_read(cursor, of, due.pop(), "nothing")
        return ask(cursor, of, *more)

    monkeypatch.setattr(duckdb_module, asks, asked)
    return due


NUMBERS = Changed("public.pair", ("(1, 2)",), FIELDS.then, (), "CREATE TYPE public.pair AS (a integer, b integer);\n")
# A write whose table changed, what the check asks of a source that does not answer it once, and the row it stores.
READS_IT = {
    "of a source it reads": (MONEY, "INSERT INTO {t} SELECT id + 1, 1.2345 FROM fb.public.t_case", "_column_facts", "fb",
                             (2, "1.2345")),
    "of the source it writes, whose rows it reads": (MONEY, "INSERT INTO {t} SELECT id + 1, 1.2345 FROM {t}",
                                                     "_column_facts", "fa", (2, "1.2345")),
    "of the source it writes, whose rows it finds": (MONEY, "UPDATE {t} SET c = 5.4321 WHERE id = 1", "_column_facts",
                                                     "fa", (1, "5.4321")),
    "of what the composite it writes is made of": (NUMBERS, "INSERT INTO {t} SELECT n, {{'a': n, 'b': n + 1}} FROM {other}",
                                                   "_made_of", "fa", (7, "(8,7)")),
    "of what the enum it writes is made of": (Changed(LABEL.kind, LABEL.values, LABEL.then[:1], (), MOOD),
                                              "INSERT INTO {t} SELECT id + 1, 'low' FROM {t}", "_made_of", "fa", (2, "low")),
}


@pytest.mark.parametrize(("name", "shape"), [(name, shape) for name, case in READS_IT.items() for shape in WRITABLE
                                             if case[3] == "fa" or not shape.startswith("single")])
def test_a_write_is_not_sent_where_a_source_it_reads_does_not_answer_the_check(worlds, monkeypatch, name, shape):
    """One it reads a column of: the write is not begun again without the comparison of the table it writes; sent again, it
    is stored by the types of now."""
    case, sql, asks, silent, stored = READS_IT[name]
    sources, single = {"fa": _world(worlds, case), "fb": _world(worlds, MONEY)}, shape.startswith("single")
    adapter, prefix = _attached(shape, sources["fa"].as_reader, *([] if single else [sources["fb"].as_reader]),
                                statement_timeout_s=1)
    adapter.execute(f"SELECT a.id FROM {prefix}t_case a" + ("" if single else ", fb.public.t_case b"))
    _change(sources["fa"], case.then)
    held = sources["fa"].run("SELECT id, c::text FROM public.t_case")
    sql, sent = sql.format(t=f"{prefix}t_case", other=f"{prefix}t_other"), []

    def write() -> list[tuple]:
        def before_send() -> None:
            sent.append("sent")

        return (adapter.execute(sql, before_send=before_send) if single
                else adapter.execute_write(sql, ["fa", "fb"], before_send=before_send))

    due = _unanswered_once(monkeypatch, asks, "src" if single else silent)
    with pytest.raises(duckdb.Error, match="statement timeout"):
        write()
    assert not due and not sent and sources["fa"].run("SELECT id, c::text FROM public.t_case") == held
    assert write() == [(1,)] and sent == ["sent"]
    assert sources["fa"].run(f"SELECT id, c::text FROM public.t_case WHERE id = {stored[0]}") == [stored]


@pytest.mark.parametrize(("case", "value", "asks", "stored"), [
    (MONEY, "1.25", "_column_facts", "1.25"), (NUMBERS, "{'a': n, 'b': n + 1}", "_made_of", "(8,9)")],
    ids=["what its table is", "what a composite is made of"])
def test_a_write_is_sent_where_a_source_it_reads_nothing_from_does_not_answer_the_check(worlds, monkeypatch, caplog,
                                                                                         case, value, asks, stored):
    """No column of it: the source it writes to does not say `asks` once; the one its rows are read from answers. The log
    says so, and holds no connection string."""
    world, other, sent = _world(worlds, case), _world(worlds, MONEY, "CREATE TABLE public.t_rows (n integer);\n"
                                                      "INSERT INTO public.t_rows VALUES (8);\n"), []
    adapter, prefix = _attached("federated writable", world.as_reader, other.as_reader, statement_timeout_s=1)
    due = _unanswered_once(monkeypatch, asks, "fa")
    sql = f"INSERT INTO {prefix}t_case SELECT n, {value} FROM fb.public.t_rows"
    assert adapter.execute_write(sql, ["fa", "fb"], before_send=lambda: sent.append("sent")) == [(1,)]
    assert not due and sent == ["sent"]
    assert world.run("SELECT c::text FROM public.t_case WHERE id = 8") == [(stored,)]
    assert [r.getMessage() for r in caplog.records if r.levelname == "WARNING"] == [NOT_COMPARED.format("fa", "its statement timeout ended it")]


def _three(worlds) -> tuple[World, FederatedAdapter]:
    """A source whose column was made of other digits once its record was made, and a writable federation of it, `fa`, and
    two others, `fb` and `fc`, each bounded at a second."""
    world, others = _world(worlds, MONEY), [_world(worlds, MONEY), _world(worlds, MONEY)]
    adapter = FederatedAdapter([SourceSpec(id=c, kind="postgres", target=t.as_reader, catalog=c, schema="public")
                                for c, t in zip(("fa", "fb", "fc"), (world, *others), strict=True)],
                               read_only=False, statement_timeout_s=1)
    adapter.execute("SELECT a.id FROM fa.public.t_case a, fb.public.t_case b, fc.public.t_case c")
    _change(world, MONEY.then)
    return world, adapter


@pytest.mark.parametrize("timeout_s", [20, None], ids=["", "no limit of its own"])
@pytest.mark.parametrize("always", [False, True], ids=["once", "each time"])
@pytest.mark.parametrize("silent", [["fb"], ["fb", "fc"]], ids=["one", "two"])
def test_a_source_that_does_not_answer_the_check_loses_its_own_comparison_and_no_other(worlds, monkeypatch, caplog,
                                                                                        silent, always, timeout_s):
    """The write takes rows, and no column, from two sources beside the one it writes, whose column's digits changed: it is
    begun again without each that does not answer, one fewer each time, and stored as the column now is, sent once."""
    world, adapter = _three(worlds)
    ask, asked, sent = duckdb_module._column_facts, [], []

    def asks(cursor, catalog, *more):
        first = catalog not in asked
        asked.append(catalog)
        if catalog in silent and (first or always):
            duckdb_module._source_read(cursor, catalog, "SELECT 1 AS one FROM pg_catalog.pg_sleep(30)", "nothing")
        return ask(cursor, catalog, *more)

    monkeypatch.setattr(duckdb_module, "_column_facts", asks)
    write = "INSERT INTO fa.public.t_case SELECT 2, 1.2345 FROM fb.public.t_other, fc.public.t_other"
    assert adapter.execute_write(write, ["fa", "fb", "fc"], timeout_s, before_send=lambda: sent.append("sent")) == [(1,)]
    assert sent == ["sent"] and world.run("SELECT c::text FROM public.t_case WHERE id = 2") == [("1.2345",)]
    # the last time each that is left is asked three times: before DuckDB read the catalogue again, after, and under the
    # locks the call then takes
    rounds = [["fa", "fb"], ["fa", "fc"] * 3] if silent == ["fb"] else [["fa", "fb"], ["fa", "fc"], ["fa"] * 3]
    assert asked == [catalog for each in rounds for catalog in each]
    assert [r.getMessage() for r in caplog.records if r.levelname == "WARNING"] == [
        NOT_COMPARED.format(c, "its statement timeout ended it") for c in silent]


def test_a_call_begun_again_without_a_source_has_the_time_that_is_left_of_its_limit(worlds, monkeypatch):
    """Two sources each take the check longer than half of it: the call ends at its limit, as one whose time ran out and
    not as one that waited for a table or for the record, and nothing of it is sent."""
    world, adapter = _three(worlds)
    due = [_unanswered_once(monkeypatch, "_column_facts", catalog) for catalog in ("fb", "fc")]
    sent, started = [], time.monotonic()
    with pytest.raises((QueryTimedOut, NoConnectionInTime)) as ended:
        adapter.execute_write("INSERT INTO fa.public.t_case SELECT 2, 1.2345 FROM fb.public.t_other, fc.public.t_other",
                              ["fa", "fb", "fc"], 1.6, before_send=lambda: sent.append("sent"))
    assert time.monotonic() - started < 5 and due == [[], []] and not sent
    assert "was being changed on the source" not in str(ended.value)
    assert world.run("SELECT id FROM public.t_case") == [(1,)]


@pytest.mark.parametrize("shape", WRITABLE)
@pytest.mark.parametrize("name", ["a\\b", "a$q$b"])
def test_a_table_of_a_name_the_check_cannot_ask_of_is_written_from_another_it_can(worlds, name, shape):
    """No statement of the check can hold the name; the statement that reads from such a table is refused."""
    world = _world(worlds, MONEY, f'CREATE TABLE public."{name}" (id integer);\n')
    adapter, prefix = _attached(shape, world.as_reader)
    for sql in (f'INSERT INTO {prefix}"{name}" SELECT n FROM {prefix}t_other', f'INSERT INTO {prefix}"{name}" VALUES (8)'):
        assert (adapter.execute_write(sql, ["fa"]) if prefix else adapter.execute(sql)) == [(1,)], sql
    with pytest.raises(duckdb.PermissionException, match="could not be read from the source"):
        adapter.execute(f'SELECT id FROM {prefix}"{name}"')
    assert world.run(f'SELECT id FROM public."{name}" ORDER BY id') == [(7,), (8,)]


@pytest.mark.parametrize("shape", WRITABLE)
def test_what_a_write_asks_of_its_table(worlds, shape):
    """An INSERT of values asks the source it writes to one thing, and a second of a table holding an enum or a composite;
    an UPDATE by a column, whose scan is asked of already, nothing more; a DELETE by no column, which writes no value,
    nothing."""
    world = _world(worlds, MONEY, MOOD + "CREATE TABLE public.t_kinds (id integer, m public.mood);\n"
                                         "GRANT DELETE ON public.t_kinds TO PUBLIC;\n")
    with psycopg.connect(world.dsn, autocommit=True) as con:  # a type read through a cast that runs a function
        con.execute("""CREATE TYPE public.span AS RANGE (subtype = integer);
                    CREATE FUNCTION public.said(public.span) RETURNS varchar LANGUAGE sql IMMUTABLE RETURN 'x';
                    CREATE CAST (public.span AS varchar) WITH FUNCTION public.said(public.span);
                    CREATE TABLE public.t_spans (id integer, s public.span); GRANT ALL ON public.t_spans TO PUBLIC""")
    adapter, prefix = _attached(shape, world.as_reader)
    sources = 1 if shape.startswith("single") else 2  # a federation's plan names no catalog, so each is asked of a read
    adapter.execute(f"SELECT m FROM {prefix}t_kinds")
    for sql, asked in ((f"INSERT INTO {prefix}t_case VALUES (2, 1.25)", 1),
                       (f"UPDATE {prefix}t_case SET c = 5 WHERE id = 2", sources),
                       (f"INSERT INTO {prefix}t_kinds VALUES (1, 'low')", 2),
                       (f"INSERT INTO {prefix}t_spans (id) VALUES (1)", 1),
                       (f"DELETE FROM {prefix}t_kinds", 0)):
        assert _read(adapter, sql)[1:] == (0, asked), sql


def test_a_delete_asks_nothing_of_a_source_it_names_and_reads_no_column_of(worlds, monkeypatch):
    """It writes no value, so no table is compared for it."""
    world, other = _world(worlds, MONEY, "CREATE TABLE public.t_one (id integer);\n"
                          "INSERT INTO public.t_one VALUES (1); GRANT DELETE ON public.t_one TO PUBLIC;\n"), _world(worlds, MONEY)
    adapter, prefix = _attached("federated writable", world.as_reader, other.as_reader)
    ask, asked = duckdb_module._column_facts, []
    monkeypatch.setattr(duckdb_module, "_column_facts",
                        lambda cursor, catalog, tables: asked.append(catalog) or ask(cursor, catalog, tables))
    assert adapter.execute_write(f"DELETE FROM {prefix}t_one WHERE id = 1 AND EXISTS (SELECT 1 FROM fb.public.t_other)",
                                 ["fa", "fb"]) == [(1,)]
    assert asked == ["fa"] and world.run("SELECT id FROM public.t_one") == []


# ---- what a call sees of a source once it is set up ------------------------------------------------------------------

# A type changed on `t_case`, a write of the table, and the row it stores, as text: digits, and another type.
SET_UP = {
    "an INSERT, digits": (DIGITS, True, "INSERT INTO {t} VALUES (2, 1.2345)", (2, "1.2345")),
    "an UPDATE, digits": (DIGITS, True, "UPDATE {t} SET c = 5.4321 WHERE id = 1", (1, "5.4321")),
    "an INSERT, another type": (_made("integer", "19", "numeric(12, 4)"), False, "INSERT INTO {t} VALUES (2, 1.2345)",
                                (2, "1.2345")),
    "an UPDATE, another type": (_made("integer", "19", "numeric(12, 4)"), False,
                                "UPDATE {t} SET c = 5.4321 WHERE id = 1", (1, "5.4321")),
}


def _next_call(monkeypatch, then) -> list:
    """Run `then` once the next call is set up and before anything of its statement is checked or sent; the list given
    is empty from then on."""
    send, due = duckdb_module._send, [then]

    def between(*args, **more):
        if due:
            due.pop()()
        return send(*args, **more)

    monkeypatch.setattr(duckdb_module, "_send", between)
    return due


def _before(monkeypatch, sql: str, then, *, after: bool = False) -> list:
    """Run `then` once, right before a call sends a statement that begins with `sql` on its cursor, or right `after`;
    the list given is empty from then on."""
    statement_cursor, due = duckdb_module.statement_cursor, [then]

    class Cursor:
        def __init__(self, cursor) -> None:
            self._cursor = cursor

        def __getattr__(self, name: str):
            return getattr(self._cursor, name)

        def execute(self, statement, *more):
            now = due.pop() if due and statement.startswith(sql) else None
            if now is not None and not after:
                now()
            result = self._cursor.execute(statement, *more)
            if now is not None and after:
                now()
            return result

    @contextlib.contextmanager
    def called(*args, **more):
        with statement_cursor(*args, **more) as cursor:
            yield Cursor(cursor)

    monkeypatch.setattr(duckdb_module, "statement_cursor", called)
    return due


def _no_record_made(adapter, world: World, other: World, before: str) -> None:
    """Leave DuckDB with no record of `world`, the first source of a federation, for the next call's setup to make."""
    if before == "its first call":
        return
    assert adapter.execute("SELECT id FROM fa.public.t_case") == adapter.execute("SELECT id FROM fb.public.t_case") == [(1,)]
    if before == "a write to the other source":  # that notices a change, so the records are dropped, and one is made
        assert adapter.execute_write("UPDATE fa.public.t_case SET id = 1 WHERE id = 1", ["fa"]) == [(1,)]
        _change(other, MONEY.then)
        assert adapter.execute_write("INSERT INTO fb.public.t_case VALUES (2, 1.2345)", ["fb"]) == [(1,)]
        assert other.run("SELECT c::text FROM public.t_case WHERE id = 2") == [("1.2345",)]


@pytest.mark.parametrize("name", list(SET_UP))
@pytest.mark.parametrize("before", ["its first call", "a write to the other source", "a read of both"])
def test_a_write_set_up_before_a_change_is_stored_by_the_types_of_after_it(worlds, monkeypatch, before, name):
    """Its setup has DuckDB make the record of the source it writes where there is none, and a migration comes before its
    statement is checked. After a read of both sources there is one, and the setup reads nothing."""
    case, same_oid, sql, stored = SET_UP[name]
    world, other = _world(worlds, case), _world(worlds, MONEY)
    adapter, prefix = _attached("federated writable", world.as_reader, other.as_reader)
    _no_record_made(adapter, world, other, before)
    due = _next_call(monkeypatch, lambda: _change(world, case.then, same_oid))
    assert adapter.execute_write(sql.format(t=f"{prefix}t_case"), ["fa"]) == [(1,)] and not due
    assert world.run(f"SELECT id, c::text FROM public.t_case WHERE id = {stored[0]}") == [stored]


def _ended_before_a_record_was_made(adapter, world: World, monkeypatch) -> None:
    """Send a single source's adapter a call that has the record dropped, and whose time runs out there."""
    assert adapter.execute("SELECT n FROM t_other") == [(7,)]
    with psycopg.connect(world.as_maker, autocommit=True) as con:
        con.execute("ALTER TABLE public.t_other ALTER n TYPE text")

    def ended(hold, cursor) -> bool:
        read_again(hold, cursor)
        raise duckdb.InterruptException("its time ran out")  # as it begins again, so what held it up is said

    read_again = duckdb_module._Hold.read_again
    with monkeypatch.context() as patched:
        patched.setattr(duckdb_module._Hold, "read_again", ended)
        with pytest.raises(NoConnectionInTime, match="its time ran out"):
            adapter.execute("SELECT n FROM t_other")


@pytest.mark.parametrize("name", list(SET_UP))
def test_a_call_after_one_that_ended_before_the_record_was_made_is_stored_by_the_types_of_now(worlds, monkeypatch, name):
    case, same_oid, sql, stored = SET_UP[name]
    world = _world(worlds, case)
    adapter, _ = _attached("single writable", world.as_reader)
    _ended_before_a_record_was_made(adapter, world, monkeypatch)
    due = _next_call(monkeypatch, lambda: _change(world, case.then, same_oid))
    assert adapter.execute(sql.format(t="t_case")) == [(1,)] and not due
    assert world.run(f"SELECT id, c::text FROM public.t_case WHERE id = {stored[0]}") == [stored]


@pytest.mark.parametrize("name", list(SET_UP))
@pytest.mark.parametrize("before", ["its first call", "a write to the other source", "a call that ended"])
def test_a_write_set_up_while_another_is_the_same_way_is_stored_by_the_types_of_now(worlds, monkeypatch, before, name):
    """Its setup's first statement has DuckDB make the record of the source, which its transaction sees as it is then;
    another call is set up alike, sent and ended before the next; and the migration comes before its own check. The last
    arrangement is of a single source."""
    case, same_oid, sql, stored = SET_UP[name]
    world, other, single = _world(worlds, case), _world(worlds, MONEY), before == "a call that ended"
    if single:
        adapter, prefix = _attached("single writable", world.as_reader)
        _ended_before_a_record_was_made(adapter, world, monkeypatch)
    else:
        adapter, prefix = _attached("federated writable", world.as_reader, other.as_reader)
        _no_record_made(adapter, world, other, before)
    answers, changed = [], []

    def write(statement: str) -> list[tuple]:
        return adapter.execute(statement) if single else adapter.execute_write(statement, ["fa"])

    def beside() -> None:
        another = threading.Thread(daemon=True, target=lambda: answers.append(
            write(f"UPDATE {prefix}t_case SET id = 1 WHERE id = 1")))
        another.start()
        another.join(20)
        assert answers == [[(1,)]]
        changed.append(_next_call(monkeypatch, lambda: _change(world, case.then, same_oid)))

    due = _before(monkeypatch, "USE ", beside, after=True)
    assert write(sql.format(t=f"{prefix}t_case")) == [(1,)] and not due and changed == [[]]
    assert world.run(f"SELECT id, c::text FROM public.t_case WHERE id = {stored[0]}") == [stored]


@pytest.mark.parametrize("case", [DIGITS, _made("real", "7", "integer")], ids=["digits", "another type"])
@pytest.mark.parametrize("before", ["its first call", "a write to the other source"])
def test_what_a_failing_write_sees_of_before_a_change_is_not_what_another_call_reads_by(worlds, monkeypatch, before,
                                                                                         case):
    """It names a column the table does not have, for which DuckDB reads the catalogue once more, from what that call's
    transaction sees: between the check of another call, which found the change, and its statement."""
    world, other = _world(worlds, case), _world(worlds, MONEY)
    adapter, prefix = _attached("federated writable", world.as_reader, other.as_reader)
    _no_record_made(adapter, world, other, before)
    send, set_up, checked, failed = duckdb_module._send, threading.Event(), threading.Event(), []

    def held(*args, **more):
        if threading.current_thread() is failing:
            set_up.set()
            assert checked.wait(10)
        return send(*args, **more)

    def fails() -> None:
        with pytest.raises(duckdb.BinderException, match="no_column") as raised:
            adapter.execute_write(f"UPDATE {prefix}t_case SET id = 1 WHERE no_column = 1", ["fa"])
        failed.append(raised)

    def before_send() -> None:
        checked.set()
        failing.join(10)
        assert failed

    failing = threading.Thread(target=fails, daemon=True)
    monkeypatch.setattr(duckdb_module, "_send", held)
    failing.start()
    assert set_up.wait(10)
    _change(world, case.then, same_oid=case is DIGITS)
    rows = adapter.execute_arrow(f"SELECT c FROM {prefix}t_case", before_send=before_send)
    assert rows.column("c").to_pylist() == [Decimal("19.9900") if case is DIGITS else 7]


@pytest.mark.parametrize("timeout_s", [None, 20])
def test_the_sources_time_limit_holds_for_a_call_that_began_its_transaction_again(worlds, timeout_s):
    """Its first call is a write that waits for a lock another session keeps, one the check's own of the table passes."""
    world, sent = _world(worlds, MONEY), []
    adapter, prefix = _attached("federated writable", world.as_reader, statement_timeout_s=1)
    with psycopg.connect(world.dsn) as holding:
        holding.execute("LOCK TABLE public.t_case IN SHARE MODE")
        started = time.monotonic()
        with pytest.raises((duckdb.Error, QueryTimedOut), match="statement timeout|timed out"):
            adapter.execute_write(f"INSERT INTO {prefix}t_case VALUES (2, 1.25)", ["fa"], timeout_s,
                                  before_send=lambda: sent.append(time.monotonic()))
        assert sent and time.monotonic() - started < 10
    assert world.run("SELECT id FROM public.t_case") == [(1,)]


@pytest.mark.parametrize("away", [True, False])
@pytest.mark.parametrize("ends_at", ["ROLLBACK", "BEGIN"])
def test_a_call_whose_connection_ends_as_it_begins_its_transaction_again_is_stored_once_or_not_sent(
        worlds, monkeypatch, ends_at, away):
    """Where the source takes a new connection the call goes on with one; where it takes none, the call fails as one
    whose setup does not reach the source, and the next, once it takes them again, is stored."""
    world, sent, ended = _world(worlds, MONEY), [], []
    adapter, prefix = _attached("federated writable", world.as_reader)
    write = f"INSERT INTO {prefix}t_case VALUES (2, 1.25)"

    def ends() -> None:
        if away:
            server.execute(f"ALTER ROLE {world.reader} NOLOGIN")
        ended.extend(server.execute("SELECT pg_terminate_backend(pid, 5000) FROM pg_stat_activity WHERE usename = "
                                    f"'{world.reader}'").fetchall())

    with monkeypatch.context() as patched, psycopg.connect(world.dsn, autocommit=True) as server:
        _before(patched, ends_at, ends)
        if away:
            with pytest.raises(SourceNotReached, match="none of its statements was sent"):
                adapter.execute_write(write, ["fa"], before_send=lambda: sent.append("sent"))
        else:
            assert adapter.execute_write(write, ["fa"], before_send=lambda: sent.append("sent")) == [(1,)]
    assert ended and set(ended) == {(True,)} and sent == ([] if away else ["sent"])
    with psycopg.connect(world.dsn, autocommit=True) as server:
        server.execute(f"ALTER ROLE {world.reader} LOGIN")
    assert world.run("SELECT id FROM public.t_case ORDER BY id") == ([(1,)] if away else [(1,), (2,)])
    assert adapter.execute_write(write, ["fa"]) == [(1,)]


@pytest.mark.parametrize("shape", WRITABLE)
def test_the_records_are_dropped_by_no_other_call_while_one_begins_its_transaction_again(worlds, monkeypatch, shape):
    """A call that asks for the lock alone as another rolls back waits until that one is set up. Let in before, it would
    have the second setup make the record, and the value stored by the type the column had then."""
    world, dropped = _world(worlds, MONEY), threading.Event()
    adapter, prefix = _attached(shape, world.as_reader)
    lock = duckdb_module._catalogue_lock(adapter._con)

    def drop() -> None:
        with (duckdb_module._Hold(lock, duckdb_module._Waiting(None), exclusive=True),
              contextlib.closing(adapter._con.cursor()) as cursor):
            cursor.execute("CALL pg_clear_cache()")
        dropped.set()

    def asks() -> None:
        threading.Thread(target=drop, daemon=True).start()
        by = time.monotonic() + 10
        while not lock.waiting() and not dropped.is_set():
            assert time.monotonic() < by
            time.sleep(0.005)

    def changes() -> None:
        assert dropped.wait(10)
        _change(world, MONEY.then)

    asked, changed = _before(monkeypatch, "ROLLBACK", asks), _next_call(monkeypatch, changes)
    sql = f"INSERT INTO {prefix}t_case VALUES (2, 1.2345)"
    assert (adapter.execute_write(sql, ["fa"]) if prefix else adapter.execute(sql)) == [(1,)]
    assert not asked and not changed
    assert world.run("SELECT c::text FROM public.t_case WHERE id = 2") == [("1.2345",)]


# ---- a type DuckDB has PostgreSQL cast to text -----------------------------------------------------------------------

DOMAINS = "CREATE DOMAIN public.price AS numeric(12, 4); CREATE DOMAIN public.word AS text;\n"
# A column made one of such a type, a superuser's domain or a type of PostgreSQL's own: what it was, its value, what it is
# made, and the text it then reads as.
CAST_NOW = {
    "a numeric a domain of other digits": ("numeric(10, 2)", "19.99", "public.price", "19.9900"),
    "a numeric of no digits a domain": ("numeric", "19.99", "public.price", "19.9900"),
    "an integer a domain over text": ("integer", "5", "public.word USING c::text", "5"),
    "a double money": ("double precision", "1.5", "money USING c::numeric::money", "$1.50"),
    "a boolean three bits": ("boolean", "true", "bit(3) USING '101'::bit(3)", "101"),
    "an integer a range": ("bigint", "5", "int4range USING int4range(1, c::integer)", "[1,5)"),
}


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("name", list(CAST_NOW))
def test_a_column_made_one_of_a_type_duckdb_has_cast_is_read_as_it_now_is(worlds, name, shape):
    """DuckDB's record of such a type says text. One that says another is of what the column was, and the catalogue is
    read again, once; DuckDB read the domain by the numeric's digits of before, and money and bits as a number."""
    kind, value, now, reads = CAST_NOW[name]
    world = worlds(f"CREATE TABLE public.t_case (id integer, c {kind}); INSERT INTO public.t_case VALUES (1, {value});\n",
                   by_superuser=DOMAINS)
    adapter, prefix = _attached(shape, world.as_reader)
    sql = f"SELECT c FROM {prefix}t_case"
    assert len(adapter.execute(sql)) == 1
    _change(world, (f"ALTER TABLE public.t_case ALTER c TYPE {now}",), same_oid=False)
    assert _attached(shape, world.as_reader)[0].execute(sql) == [(reads,)]
    assert _read(adapter, sql)[:2] == ([(reads,)], 1 if shape.startswith("single") else 2)  # each source attached, once
    assert _read(adapter, sql)[:2] == ([(reads,)], 0)


# DuckDB knows each of these by its name, whatever made it, and records it as something else than text: a type, its value
# and what a column of it reads as.
GEOMETRY = "CREATE TYPE public.geometry;\n" + "".join(
    f"CREATE FUNCTION public.g_{name}({takes}) RETURNS {gives} LANGUAGE internal IMMUTABLE STRICT AS '{runs}';\n"
    for name, takes, gives, runs in (("in", "cstring", "public.geometry", "byteain"),
                                     ("out", "public.geometry", "cstring", "byteaout"),
                                     ("receive", "internal", "public.geometry", "bytearecv"),
                                     ("send", "public.geometry", "bytea", "byteasend"))) + (
    "CREATE TYPE public.geometry (INPUT = public.g_in, OUTPUT = public.g_out, RECEIVE = public.g_receive, "
    "SEND = public.g_send, STORAGE = extended);\n")
KNOWN_BY_NAME = {
    "line": ("{1,2,3}", [1.0, 2.0, 3.0]), "lseg": ("[(1,2),(3,4)]", [1.0, 2.0, 3.0, 4.0]),
    "path": ("[(1,2),(3,4)]", [1.0, 2.0, 3.0, 4.0]), "box": ("(3,4),(1,2)", [3.0, 4.0, 1.0, 2.0]),
    "polygon": ("((1,2),(3,4))", [1.0, 2.0, 3.0, 4.0]), "circle": ("<(1,2),3>", [1.0, 2.0, 3.0]),
    "public.int4": ("5", 5), "public.int4[]": ("{5,6}", [5, 6]), "public._int8": ("{5,6}", [5, 6]),
    "public.date": ("2026-01-02", date(2026, 1, 2)), "public.bool": ("t", True),
    "public.geometry": ("\\x0101000000000000000000f03f0000000000000040", "POINT (1 2)"),
}
OF_A_KNOWN_NAME = ("CREATE DOMAIN public.int4 AS pg_catalog.int4; CREATE DOMAIN public._int8 AS pg_catalog.int8[];\n"
                   "CREATE DOMAIN public.date AS pg_catalog.date; CREATE DOMAIN public.bool AS pg_catalog.bool;\n" + GEOMETRY)


@pytest.mark.parametrize("shape", WRITABLE)
def test_a_type_duckdb_records_as_one_it_knows_by_name_is_read_as_before_and_read_again_for_once(worlds, shape):
    """Two readings of the catalogue tell such a record from that of a type the column was before; they are made once for
    a type, whichever column of it is met first and in whichever table, by a read or by a write. PostgreSQL's own arrays
    of points and oids, which DuckDB reads with no cast, have none made."""
    kinds = list(KNOWN_BY_NAME)
    columns = ", ".join(f"c{i} {kind}" for i, kind in enumerate(kinds))
    values = ", ".join(f"'{value}'" for value, _ in KNOWN_BY_NAME.values())
    world = worlds("CREATE TABLE public.t_other (n integer);\n", by_superuser=OF_A_KNOWN_NAME + "".join(
        f"CREATE TABLE public.{table} (id integer, {columns}, ps point[], os oid[]);\n"
        f"INSERT INTO public.{table} VALUES (1, {values}, '{{\"(1,2)\"}}', '{{5,6}}');\n"
        f"GRANT ALL ON public.{table} TO PUBLIC;\n" for table in ("t_one", "t_two")))
    adapter, prefix = _attached(shape, world.as_reader)
    adapter.execute(f"SELECT n FROM {prefix}t_other")
    lock = duckdb_module._catalogue_lock(adapter._con)
    assert _read(adapter, f"SELECT ps, os FROM {prefix}t_one")[:2] == ([([{"x": 1.0, "y": 2.0}], [5, 6])], 0)
    sources = 1 if shape.startswith("single") else 2
    for i, kind in enumerate(kinds):
        reads = KNOWN_BY_NAME[kind][1]
        for table, times in (("t_one", 2), ("t_one", 0), ("t_two", 0)):
            sql = f"SELECT {f'CAST(c{i} AS VARCHAR)' if kind == 'public.geometry' else f'c{i}'} FROM {prefix}{table}"
            assert _read(adapter, sql)[:2] == ([(reads,)], times * sources), (kind, table)
        assert len(lock.as_new) == (i + 1) * sources, kind
    # and for a write, by an adapter that has read none of them
    adapter, prefix = _attached(shape, world.as_reader)
    adapter.execute(f"SELECT n FROM {prefix}t_other")
    assert [_read(adapter, f"INSERT INTO {prefix}{table} (id) VALUES (2)")[1] for table in ("t_one", "t_one", "t_two")
            ] == [2, 0, 0]
    assert world.run("SELECT count(*) FROM public.t_one") == [(3,)]


@pytest.mark.parametrize("shape", WRITABLE)
def test_a_roles_own_type_duckdb_knows_by_name_is_decided_by_its_owner_however_well_its_record_is_known(worlds, shape):
    """A range the role named date: DuckDB records a date, and PostgreSQL casts none of its values for a read of it, which
    is refused with nothing read again; a write that writes no value of it has its record known, and a read is refused
    after as before."""
    world = worlds("CREATE SEQUENCE public.ran_cast;\nCREATE TYPE public.date AS RANGE (subtype = integer);\n"
                   + _raising("cast", "a public.date", "varchar") +
                   "CREATE CAST (public.date AS varchar) WITH FUNCTION public.cast(public.date) AS IMPLICIT;\n"
                   "CREATE TABLE public.t_case (id integer, c public.date);\n"
                   "INSERT INTO public.t_case VALUES (1, '[1,3)'); GRANT ALL ON SEQUENCE public.ran_cast TO PUBLIC;\n")
    adapter, prefix = _attached(shape, world.as_reader)
    lock, whose = duckdb_module._catalogue_lock(adapter._con), "belongs to a role other than a trusted superuser"
    adapter.execute(f"SELECT id FROM {prefix}t_case")
    assert _failing(adapter, f"SELECT c FROM {prefix}t_case", duckdb.PermissionException, whose) == 0 and not lock.as_new
    assert [_read(adapter, f"INSERT INTO {prefix}t_case (id) VALUES (2)")[1] for _ in range(2)] == [2, 0]
    adapter.execute(f"SELECT id FROM {prefix}t_case")  # a federation's other source asked again too
    assert len(lock.as_new) == 1
    assert _failing(adapter, f"SELECT c FROM {prefix}t_case", duckdb.PermissionException, whose) == 0
    assert world.run("SELECT is_called FROM public.ran_cast") == [(False,)]
    with pytest.raises(psycopg.errors.RaiseException, match="ran"):  # as the cast would have shown
        world.run("SELECT c::varchar FROM public.t_case")
    assert world.run("SELECT is_called FROM public.ran_cast") == [(True,)]


# ---- what DuckDB could not read right once it had read the catalogue again ------------------------------------------

# Digits DuckDB's decimal holds, a scale of 0 to 18 where the precision is no more than 18 and to 38 where it is no more
# than 38; those of a precision past 38, which it reads as a DOUBLE, whatever the scale; and those it does not hold, or
# holds and gives as others: the type, and a value of it.
HELD = {"numeric(38, 0)": "12", "numeric(38, 38)": "0.5", "numeric(18, 18)": "0.5", "numeric(19, 19)": "0.5",
        "numeric(19, 38)": "0.00000000000000000001", "numeric(2, 5)": "0.00012", "numeric(39, -1)": "120",
        "numeric(39, 39)": "0.5", "numeric(50, 10)": "1.5", "numeric": "1.5", "numeric(3, 12)": "0.000000000999",
        "numeric(4, 13)": "0.0000000009999", "numeric(8, 14)": "0.00000099999999", "numeric(9, 13)": "0.0000999999999"}
UNHELD = {"numeric(38, -1)": "120", "numeric(18, -1)": "120", "numeric(3, -2)": "12300", "numeric(38, 39)": "0.05",
          "numeric(18, 19)": "0.05", "numeric(10, 38)": "0", "numeric(4, 12)": "0.000000004096",
          "numeric(9, 14)": "0.00000276475115", "numeric(3, 16)": "0.0000000000000999",
          "numeric(4, 18)": "0.000000000000000012", "numeric(10, 19)": "0.0000000001"}
NO_DECIMAL = "DuckDB holds no decimal of its precision"


def _refused(adapter, sql: str, why: str) -> None:
    """`sql` is refused naming the column and saying `why`, DuckDB not having read the catalogue again, and nothing of
    the table sent."""
    def run() -> None:
        with pytest.raises(duckdb.PermissionException,
                           match=f'column "c" of .*"t_case" is not read through DuckDB: {why}'):
            adapter.execute(sql)
    sent = _statements(_sent(adapter._con, run))
    assert not any(_CATALOGUE_BATCH in statement or '"t_case"' in statement and not _checks_own(statement)
                   for statement in sent), sent


def _failing(adapter, sql: str, error: type[duckdb.Error], why: str) -> int:
    """`sql` fails by `error`, saying `why`; how many times DuckDB read the source's catalogue for it."""
    def run() -> None:
        with pytest.raises(error, match=why):
            adapter.execute(sql)
    return sum(_CATALOGUE_BATCH in statement for statement in _statements(_sent(adapter._con, run)))


def _others_read(adapter, table: str) -> None:
    """What reads `table`'s one row, and not its column `c`, is answered."""
    for sql, rows in ((f"SELECT id FROM {table}", [(1,)]), (f"SELECT count(*) FROM {table}", [(1,)]),
                      (f"SELECT count(*) FROM {table} WHERE id = 1", [(1,)])):
        assert adapter.execute(sql) == rows, sql


@pytest.mark.parametrize("array", [False, True], ids=["a column", "an array"])
@pytest.mark.parametrize("kind", [*HELD, *UNHELD])
def test_a_numeric_is_read_only_where_duckdb_holds_its_digits(worlds, kind, array):
    """Whatever was recorded of it, changed or not: DuckDB read a numeric of digits it has no decimal for as another
    number, or failed. A statement that does not read the column is answered, and so is one on another table."""
    value, many = (HELD | UNHELD)[kind], "[]" if array else ""
    world = _world(worlds, Changed(kind + many, (f"'{{{value}}}'" if array else value,), (), ()))
    adapter, _ = _attached("single read-only", world.as_reader)
    if kind in UNHELD:
        _refused(adapter, "SELECT c FROM t_case", NO_DECIMAL)
        _refused(adapter, "SELECT id FROM t_case WHERE c IS NOT NULL", NO_DECIMAL)
        _others_read(adapter, "t_case")
    else:
        for _ in range(2):
            ((got,),), read_again, _ = _read(adapter, "SELECT c FROM t_case")
            assert read_again == 0 and Decimal(str(got[0] if array else got)) == Decimal(value), got
    assert adapter.execute("SELECT n FROM t_other") == [(7,)]


# Digits DuckDB holds no decimal of, and a value of them: of the third and fourth, DuckDB cannot plan every write.
WRITTEN = {"numeric(4, 12)": "0.000000000001", "numeric(9, 14)": "0.00000000000012",
           "numeric(4, 18)": "0.0000000001", "numeric(10, 19)": "0.0000000001",
           "numeric(18, 20)": "0.00000000012345678901", "numeric(38, 39)": "0.05",
           "numeric(38, -2)": "12345.67", "numeric(5, -2)": "'45600'", "numeric(4, 12)[]": "[0.000000000001]"}
# Writes that give `c` a value, a DEFAULT among them, since DuckDB makes that value too; and those that do not.
GIVES_ONE = (
    "INSERT INTO {t} (id, c) VALUES (2, {v})", "INSERT INTO {t} VALUES (2, {v}, 5)", "INSERT INTO {t} SELECT 2, {v}, 5",
    "INSERT INTO {t} BY NAME SELECT 2 AS id, {v} AS c", 'INSERT INTO {t} (id, "C") VALUES (2, {v})',
    "INSERT INTO {t} (id, c) VALUES (2, DEFAULT)", "INSERT INTO {t} DEFAULT VALUES", "UPDATE {t} SET c = {v}",
    "UPDATE {t} AS x SET (n, c) = (5, {v}) WHERE x.id = 1",
    "INSERT INTO {t} (id, n) VALUES (1, 5) ON CONFLICT (id) DO UPDATE SET c = {v}",
    "INSERT INTO {t} (id, c) VALUES (1, {v}) ON CONFLICT (id) DO UPDATE SET c = excluded.c",
    "INSERT INTO {t} (id, c) VALUES (2, {v}) ON CONFLICT DO NOTHING",
    "MERGE INTO {t} t USING (SELECT 2 AS id, {v} AS c) s ON t.id = s.id WHEN NOT MATCHED THEN INSERT VALUES (s.id, s.c, 5)")
GIVES_NONE = (
    "INSERT INTO {t} (id, n) VALUES (2, 5)", "INSERT INTO {t} (id, /* not c */ n) SELECT c, 6 FROM {rows}",
    "UPDATE {t} AS x SET n = 4 WHERE x.id = 1", "INSERT INTO {t} (id) VALUES (5)", "DELETE FROM {t} WHERE id = 5",
    "INSERT INTO {t} (id, n) VALUES (2, 7) ON CONFLICT (id) DO UPDATE SET n = excluded.n",
    "INSERT INTO {t} (id, n) VALUES (6, 8) ON CONFLICT DO NOTHING")


@pytest.mark.parametrize("shape", WRITABLE)
@pytest.mark.parametrize("attached", ["before it was made so", "after"])
@pytest.mark.parametrize("kind", list(WRITTEN))
def test_a_write_that_gives_a_numeric_of_digits_duckdb_does_not_hold_a_value_is_refused_and_one_beside_it_is_sent(
        worlds, kind, attached, shape):
    """By the column's name, before anything of it is sent, whatever DuckDB recorded of the column, and told to leave the
    column out; and the table's other columns are written, the column left to its default, and the source's other tables
    read."""
    many = "[]" if kind.endswith("[]") else ""
    world = _world(worlds, Changed(f"numeric(10, 2){many}", ("'{0}'" if many else "0",), (), ()),
                   "ALTER TABLE public.t_case ADD PRIMARY KEY (id), ADD COLUMN n integer DEFAULT 3;\n"
                   "CREATE TABLE public.t_rows (c integer); INSERT INTO public.t_rows VALUES (3);\n")
    adapter, prefix = _attached(shape, world.as_reader)
    adapter.execute(f"SELECT c FROM {prefix}t_case")
    _change(world, (f"ALTER TABLE public.t_case ALTER c TYPE {kind}",))
    if attached == "after":
        adapter, prefix = _attached(shape, world.as_reader)
    held, sent = world.run("SELECT id, c::text, n FROM public.t_case"), []
    for sql in GIVES_ONE:
        with pytest.raises(duckdb.PermissionException, match=f'column "c" of .*"t_case" is not written through DuckDB: '
                           f"{NO_DECIMAL} and scale, and would write its numbers as others or fail. Leave it out"):
            _send(adapter, prefix, sql.format(t=f"{prefix}t_case", v=WRITTEN[kind]), None, lambda: sent.append("sent"))
        assert not sent and adapter.execute(f"SELECT n FROM {prefix}t_other") == [(7,)], sql
    assert world.run("SELECT id, c::text, n FROM public.t_case") == held
    for sql in GIVES_NONE:
        _send(adapter, prefix, sql.format(t=f"{prefix}t_case", rows=f"{prefix}t_rows"), None, lambda: sent.append("sent"))
    assert len(sent) == len(GIVES_NONE) and adapter.execute(f"SELECT n FROM {prefix}t_other") == [(7,)]
    assert world.run("SELECT id, c::text, n FROM public.t_case ORDER BY id") == [
        (1, held[0][1], 4), (2, None, 7), (3, None, 6), (6, None, 8)]


@pytest.mark.parametrize("shape", WRITABLE)
def test_a_writes_text_is_read_once_and_only_for_a_table_with_a_column_that_asks_it(worlds, monkeypatch, shape):
    """However many such columns the table has, and however often the check starts again: here twice more, for the digits of
    the column written, without the call's locks and under them."""
    world = _world(worlds, MONEY, "CREATE TABLE public.t_four (id integer, c numeric(10, 2), d numeric(4, 12), "
                                  "e numeric(9, 14), f numeric(38, 39), g numeric(5, -2));\n")
    adapter, prefix = _attached(shape, world.as_reader)
    adapter.execute(f"SELECT id FROM {prefix}t_four")
    with psycopg.connect(world.as_maker, autocommit=True) as con:
        con.execute("ALTER TABLE public.t_four ALTER c TYPE numeric(12, 4)")
    parse, read, checks, check = duckdb_module.parse_one, [], [], duckdb_module._unreadable_columns
    monkeypatch.setattr(duckdb_module, "parse_one", lambda *args, **more: read.append(args) or parse(*args, **more))
    monkeypatch.setattr(duckdb_module, "_unreadable_columns", lambda *args: checks.append(args) or check(*args))
    _send(adapter, prefix, f"INSERT INTO {prefix}t_four (id, c) VALUES (1, 1.2345), (2, 5.4321)", None, None)
    assert len(checks) == 3 and len(read) == 1
    assert world.run("SELECT id, c::text FROM public.t_four ORDER BY id") == [(1, "1.2345"), (2, "5.4321")]
    _send(adapter, prefix, f"INSERT INTO {prefix}t_case VALUES (2, 1.25)", None, None)
    assert len(checks) == 4 and len(read) == 1


@pytest.mark.parametrize("shape", WRITABLE)
@pytest.mark.parametrize("unheld", ["public", "other"])
def test_a_write_is_refused_for_the_digits_of_the_table_it_names_and_of_no_other_of_the_name(worlds, unheld, shape):
    """One in another schema, or in another source the write reads from: DuckDB's plan names the table alone."""
    kinds = {schema: "numeric(4, 12)" if schema == unheld else "numeric(10, 2)" for schema in ("public", "other")}
    tables = "CREATE SCHEMA other; CREATE TABLE other.t_case (id integer, c {});\n"
    grants = "GRANT ALL ON ALL TABLES IN SCHEMA other TO PUBLIC;\n"
    world = _world(worlds, Changed(kinds["public"], ("0",), (), ()), tables.format(kinds["other"]) + grants)
    second = _world(worlds, Changed("numeric(4, 12)", ("0",), (), ()), tables.format("numeric(4, 12)") + grants)
    single = shape.startswith("single")
    adapter, _ = _attached(shape, world.as_reader, *([] if single else [second.as_reader]))
    for schema, kind in kinds.items():
        names = [f"src.{schema}.t_case", f'SRC."{schema.upper()}".T_CASE', f"{schema}.t_case"]
        names = names + ["t_case"] * (schema == "public") if single else [
            f"fa.{schema}.t_case", f'FA."{schema.upper()}"."T_Case"']
        for i, name in enumerate(names, 2):
            sql = f"INSERT INTO {name} SELECT {i}, 8.75 / n FROM " + ("t_other" if single else "fb.public.t_other")
            if kind == "numeric(4, 12)":
                with pytest.raises(duckdb.PermissionException, match=f'"{schema}"."t_case" is not written through DuckDB'):
                    adapter.execute(sql) if single else adapter.execute_write(sql, ["fa", "fb"])
            else:
                assert (adapter.execute(sql) if single else adapter.execute_write(sql, ["fa", "fb"])) == [(1,)], sql
        assert world.run(f"SELECT c::text FROM {schema}.t_case WHERE id > 1") == (
            [] if kind == "numeric(4, 12)" else [("1.25",)] * len(names))


@pytest.mark.parametrize("shape", WRITABLE)
def test_a_column_refused_for_who_owns_its_type_is_refused_to_a_read_alone(worlds, shape):
    """A role's domain over its enum, given a value: DuckDB sends it as the text the source takes."""
    world = _world(worlds, Changed("public.whose", ("'low'",), (), (), MOOD + "CREATE DOMAIN public.whose AS public.mood;\n"))
    adapter, prefix = _attached(shape, world.as_reader)
    _send(adapter, prefix, f"INSERT INTO {prefix}t_case VALUES (2, 'high')", None, None)
    with pytest.raises(duckdb.PermissionException, match="belongs to a role other than a trusted superuser"):
        adapter.execute(f"SELECT c FROM {prefix}t_case")
    assert world.run("SELECT c::text FROM public.t_case ORDER BY id") == [("low",), ("high",)]


@pytest.mark.parametrize("kind", ["numeric", "numeric(40, 2)"])
def test_a_numeric_duckdb_records_as_a_double_is_written_by_an_adapter_attached_after(worlds, kind):
    world = _world(worlds, Changed(kind, ("1",), (), ()))
    adapter, _ = _attached("single writable", world.as_reader)
    for sql in ("INSERT INTO t_case VALUES (2, 1.25)", "UPDATE t_case SET c = 1.25 WHERE id = 1"):
        assert adapter.execute(sql) == [(1,)]
    assert world.run("SELECT c::text FROM public.t_case") == [("1.25",), ("1.25",)]


@pytest.mark.parametrize("shape", TWO_SHAPES)
@pytest.mark.parametrize("kind", ["numeric(3, -2)", "numeric(38, 39)", "numeric(18, 19)"])
def test_a_numeric_made_one_of_digits_duckdb_does_not_hold_is_refused_and_read_once_made_one_it_holds(worlds, kind,
                                                                                                      shape):
    world = _world(worlds, DIGITS)
    adapter, prefix = _attached(shape, world.as_reader)
    assert adapter.execute(f"SELECT c FROM {prefix}t_case") == [(Decimal("19.99"),)]
    _change(world, (f"ALTER TABLE public.t_case ALTER c TYPE {kind} USING {UNHELD[kind]}",))
    _refused(adapter, f"SELECT c FROM {prefix}t_case", NO_DECIMAL)
    _others_read(adapter, f"{prefix}t_case")
    if shape.endswith("writable"):
        with pytest.raises(duckdb.PermissionException, match='column "c"'):
            _run(adapter, prefix, f"DELETE FROM {prefix}t_case WHERE c > 0")
        assert world.run("SELECT count(*) FROM public.t_case") == [(1,)]
    assert adapter.execute(f"SELECT n FROM {prefix}t_other") == [(7,)]
    _change(world, ("ALTER TABLE public.t_case ALTER c TYPE numeric(12, 4) USING 19.99",))
    assert adapter.execute(f"SELECT c FROM {prefix}t_case") == [(Decimal("19.9900"),)]


def test_a_numeric_of_a_scale_past_its_precision_is_read_as_the_source_has_it_or_refused(worlds):
    """DuckDB cuts the power of ten it writes such a decimal out by: each value about a power of ten, about that power
    cut to 16 and to 32 bits, and about each multiple of it."""
    kinds = [(p, s) for p in range(1, 38) if p != 18 for s in range(p + 1, (18 if p < 18 else 38) + 1)]
    about = [10 ** k for k in range(38)] + [m * (10 ** s % 2 ** bits) for bits in (16, 32) for s in (12, 14, 15, 18)
                                            for m in (1, 2, 3)]
    values = sorted({sign * (each + by) for each in about for by in (-1, 0, 1) for sign in (1, -1)})
    world = worlds("".join(f"CREATE TABLE public.t_{p} (v numeric, {', '.join(f'c{s} numeric({p}, {s})' for q, s in kinds if q == p)});\n"
                           for p in dict(kinds)))
    with psycopg.connect(world.as_maker, autocommit=True) as con:
        for p in dict(kinds):
            scales = [s for q, s in kinds if q == p]
            with con.cursor().copy(f"COPY public.t_{p} FROM STDIN") as copy:
                for value in values:
                    if abs(value) < 10 ** p:
                        copy.write_row([value, *(f"{value}e-{s}" for s in scales)])
    adapter, _ = _attached("single read-only", world.as_reader)
    refused = []
    for p, s in kinds:
        try:
            rows = adapter.execute(f"SELECT CAST(c{s} AS varchar) FROM t_{p}")
        except duckdb.PermissionException as exc:
            assert NO_DECIMAL in str(exc)
            refused.append((p, s))
            continue
        assert [Decimal(text) for text, in rows] == [value for value, in world.run(f"SELECT c{s} FROM t_{p}")], (p, s)
    assert refused == [(p, s) for p in (1, 2, 3) for s in (16, 17, 18)] + [(4, 12), (4, 16), (4, 17), (4, 18), (9, 14)]


def test_two_numerics_duckdb_records_alike_have_no_catalogue_read_again(worlds):
    world = _world(worlds, Changed("numeric(39, -2)", ("12300",), (), ()))
    adapter, _ = _attached("single read-only", world.as_reader)
    assert adapter.execute("SELECT c FROM t_case") == [(12300.0,)]
    _change(world, ("ALTER TABLE public.t_case ALTER c TYPE numeric(50, 4)",))
    assert _read(adapter, "SELECT c FROM t_case")[:2] == ([(12300.0,)], 0)


NUMBERED = ("CREATE TYPE public.pair AS (a text, b {});\nCREATE DOMAIN public.whole AS integer;\n"
            "CREATE TYPE public.after AS (x integer);\n")


@pytest.mark.parametrize("shape", TWO_SHAPES)
@pytest.mark.parametrize(("was", "value", "then", "now"), [
    ("bigint", "7", "money", "'1.25'"), ("text", "'is b'", "inet", "'10.0.0.1'"),
    ("text", "'is b'", "int4range", "'[1,2)'"), ("text", "'is b'", "public.after", "ROW(1)"),
    ("text", "'is b'", "public.after[]", "ARRAY[ROW(1)::public.after]")])
def test_a_composite_given_a_field_duckdb_casts_fails_as_duckdb_fails_it(worlds, was, value, then, now, shape):
    """DuckDB reads no composite holding a type it has PostgreSQL cast to text, which its error says; by its record of
    the type before, it gave such a field as another value. Its record read again names the field and says no more of it
    than that it is text: that is known from two readings, and costs the next statement none."""
    world = _world(worlds, Changed("public.pair", (f"('is a', {value})",), (), (), NUMBERED.format(was)))
    adapter, prefix = _attached(shape, world.as_reader)
    sql, sources = f"SELECT c FROM {prefix}t_case", 1 if shape.startswith("single") else 2
    assert len(adapter.execute(sql)) == 1
    _change(world, _last(then, now))
    for times in (2, 0):
        assert _failing(adapter, sql, duckdb.NotImplementedException, "Error reading table") == times * sources
    _others_read(adapter, f"{prefix}t_case")
    assert adapter.execute(f"SELECT n FROM {prefix}t_other") == [(7,)]


@pytest.mark.parametrize(("was", "value", "then", "now", "holds"), [
    ("integer", "7", "public.whole", "8", {"a": "is a", "b": 8}),
    *(("text", "'is b'", kind, "'is now'", {"a": "is a", "b": "is now"}) for kind in ("name", "xml", "refcursor"))])
def test_a_field_sent_as_the_type_recorded_is_read_by_the_record(worlds, was, value, then, now, holds):
    """A domain's value is sent as its base type's, and a name, an xml and a refcursor as text: the record reads the
    field right, and the catalogue is not read again."""
    world = _world(worlds, Changed("public.pair", (f"('is a', {value})",), (), (), NUMBERED.format(was)))
    adapter, _ = _attached("single read-only", world.as_reader)
    assert len(adapter.execute("SELECT c FROM t_case")) == 1
    _change(world, _last(then, now))
    assert _read(adapter, "SELECT c FROM t_case")[:2] == ([(holds,)], 0)


@pytest.mark.parametrize("shape", TWO_SHAPES)
@pytest.mark.parametrize("then", ["inet", "public.whole"])
def test_an_array_of_composites_given_a_field_duckdb_casts_gives_its_other_fields_as_they_are(worlds, then, shape):
    """The composite's fields were (a, b, d) and are (a, d, b), b now of a type DuckDB records as text: a and d are
    read as themselves, by a record read again twice, which shows it says no more of b, and not at the next read."""
    made = "CREATE TYPE public.pair AS (a text, b integer, d text);\nCREATE DOMAIN public.whole AS integer;\n"
    world = _world(worlds, Changed("public.pair[]", ("ARRAY[('is a', 7, 'is d')::public.pair]",), (), (), made))
    adapter, prefix = _attached(shape, world.as_reader)
    sql = f"SELECT c[1].a, c[1].d FROM {prefix}t_case"
    assert adapter.execute(sql) == [("is a", "is d")]
    _change(world, ("ALTER TYPE public.pair DROP ATTRIBUTE b", f"ALTER TYPE public.pair ADD ATTRIBUTE b {then}"))
    rows, read_again, _ = _read(adapter, sql)
    assert rows == [("is a", "is d")] and read_again == (2 if shape.startswith("single") else 4)
    assert _read(adapter, sql)[:2] == ([("is a", "is d")], 0)


# ---- what did not change --------------------------------------------------------------------------------------------

# The types the columns below need, the superuser's, in three schemas made one after another, one the reader may not use.
KINDS = r"""
CREATE SCHEMA early; CREATE SCHEMA unseen; GRANT USAGE ON SCHEMA early TO PUBLIC;
CREATE TYPE early.mood AS ENUM ('x', 'y'); CREATE TYPE early.pt AS (q integer, m early.mood);
CREATE TYPE public.mood AS ENUM ('low', 'high');
CREATE TYPE public.odd AS ENUM ('it''s', 'a, b', '', '"q"', ' ', '{}', 'NULL', E'a\nb', 'é');
CREATE TYPE public.none_yet AS ENUM ();
CREATE TYPE public.pt AS (q integer, m public.mood, o public.odd, n numeric(3, -2), ns numeric(2, 5)[]);
CREATE TYPE public.after AS (z integer); CREATE TYPE public.holds_after AS (a integer);
CREATE TYPE public.made_after AS (z integer, m public.mood);
ALTER TYPE public.holds_after ADD ATTRIBUTE s public.made_after;
CREATE TYPE public.outer_pt AS (p public.pt, ps public.pt[], t text, "U" text, "a b" integer, "it's" integer);
CREATE TYPE public.across AS (p early.pt, m early.mood, ps early.pt[]);
CREATE TYPE unseen.mood AS ENUM ('u'); CREATE TYPE unseen.pt AS (m unseen.mood, p public.pt, e early.pt);
CREATE TYPE public.of_unseen AS (p unseen.pt, m unseen.mood);
CREATE DOMAIN public.d_int AS integer; CREATE DOMAIN public.d_mood AS public.mood; CREATE DOMAIN public.d_pt AS public.pt;
CREATE DOMAIN public.d_ints AS integer[]; CREATE DOMAIN public.d_num AS numeric(10, 2);
CREATE TYPE public.doms AS (di public.d_int, dm public.d_mood, dp public.d_pt, da public.d_ints);
CREATE TYPE public.casts AS (a integer, i inet, m money, r int4range, x xml, n name, e public.none_yet);
CREATE TYPE public.bare_after AS (a integer, p public.after);
CREATE TABLE public.row_kind (a integer, b text, gone integer, c numeric(4, 1));
ALTER TABLE public.row_kind DROP COLUMN gone;
CREATE VIEW public.row_view AS SELECT a, b FROM public.row_kind;
CREATE MATERIALIZED VIEW public.row_kept AS SELECT a, b FROM public.row_kind;
CREATE TABLE public.row_parted (a integer, b text) PARTITION BY LIST (a);
CREATE TYPE public.of_rows AS (t public.row_kind, ts public.row_kind[], v public.row_view, k public.row_kept,
 p public.row_parted);
CREATE TYPE public.arrays AS (b boolean[], s smallint[], i integer[][], l bigint[], r real[], d double precision[],
 n numeric(10, 2)[][], t text[], v varchar[], c char(3)[], q "char"[], y bytea[], e date[], h time[], z timetz[],
 p timestamp[], w timestamptz[], k interval[], u uuid[], o oid[], j json[], g jsonb[], pt point[], ls lseg[], pa path[],
 bx box[], po polygon[], li line[], ci circle[], m public.mood[][], ps public.pt[][]);
CREATE TYPE public.scalars AS (b boolean, s smallint, i integer, l bigint, r real, d double precision, n numeric(10, 2),
 t text, v varchar(5), c char(3), q "char", y bytea, e date, h time, z timetz, p timestamp(3), w timestamptz, k interval,
 u uuid, o oid, j json, g jsonb, pt point, ls lseg, pa path, bx box, po polygon, li line, ci circle, ts text[],
 ns numeric[]);
"""
_PT = "(1,high,\"a, b\",100,{0.00012})"
VALUES = {
    "boolean": "true", "smallint": "1", "integer": "1", "bigint": "1", "real": "1.5", "double precision": "1.5",
    "numeric": "1.5", "numeric(10, 2)": "1.5", "numeric(2, 5)": "0.00012", "numeric(38, 10)": "1.5",
    "numeric(50, 10)": "1.5", "text": "it''s", "varchar(5)": "ab", "char(3)": "ab", '"char"': "a", "bytea": r"\x00ff",
    "date": "2026-01-02", "time": "03:04:05.6", "timetz": "03:04:05+02", "timestamp(3)": "2026-01-02 03:04:05.678",
    "timestamptz": "2026-01-02 03:04:05+00", "interval": "1 mon 2 days", "uuid": "0" * 32, "oid": "7", "name": "n",
    "json": '{"a": 1}', "jsonb": '{"a": 1}', "point": "(1,2)", "box": "(1,2),(3,4)", "inet": "10.0.0.1",
    "money": "1.25", "xml": "<a/>", "bit(3)": "101", "int4range": "[1,2)", "tsvector": "a b",
    "public.mood": "high", "public.odd": "a, b", "early.mood": "y", "unseen.mood": "u", "early.pt": "(1,y)",
    "public.pt": _PT, "public.outer_pt": '("{}",,t,T,1,2)'.format(_PT.replace('"', '""')),
    "public.across": '("(1,y)",x,)', "unseen.pt": "(u,,)", "public.of_unseen": '("(u,,)",u)',
    "public.holds_after": '(1,"(2,low)")', "public.bare_after": '(1,"(2)")', "public.row_kind": "(1,b,2.5)",
    "public.d_int": "1", "public.d_mood": "high", "public.d_pt": _PT, "public.d_ints": "{1,2}", "public.d_num": "1.5",
    "public.doms": "(1,high,,)", "public.casts": "(1,10.0.0.1,1.25,,<a/>,n,)", "public.none_yet": None,
    "public.of_rows": '("(1,b,2.5)",,,,)', "public.arrays": "(" + "," * 30 + ")",
    "public.scalars": "(t,1,2,3,1.5,2.5,1.5,t,v,c,q,,2026-01-02,,,,,,,7,,,,,,,,,,{a},{1.5})"}


# Those with a field, their own or a field's, that DuckDB records as text and no more: of a type it has PostgreSQL cast, a
# domain, an enum that holds no label, and a composite made after the one that holds it.
SAID_TO_BE_TEXT = {"public.casts", "public.doms", "public.holds_after"}


def _literal(kind: str, array: str) -> str:
    value = f"CAST('{VALUES[kind]}' AS {kind})"
    return value if not array else f"ARRAY[{value}]" if array == "[]" else f"ARRAY[ARRAY[{value}]]"


def _outcome(run, sql: str) -> str:
    """What `sql` answers, or that it fails: by which error, a statement refused by the check and one DuckDB does not
    read being alike here."""
    try:
        return repr(run(sql))
    except duckdb.Error:
        return "fails"


@pytest.mark.parametrize("array", ["", "[]", "[][]"], ids=["a column", "an array", "an array of two levels"])
def test_every_type_that_did_not_change_is_read_as_duckdb_reads_it_alone(worlds, array):
    """Beside a connection of DuckDB's own to the source, whose record is as new: each type a column can be of, its
    value and a NULL, answers through the adapter what it answers there, or fails in both; and the catalogue is read
    again for none, but twice at the first read of a composite with a field DuckDB records as text and no more, and of a
    box, which it has as a list of numbers."""
    kinds = [kind for kind in VALUES if not (array and kind in ("public.d_ints",))]
    tables = "".join(
        f"CREATE TABLE public.t_{i} (id integer, c {kind}{array});\nINSERT INTO public.t_{i} VALUES (1, NULL);\n"
        + ("" if VALUES[kind] is None else f"INSERT INTO public.t_{i} VALUES (2, {_literal(kind, array)});\n")
        for i, kind in enumerate(kinds))
    world = worlds("CREATE TABLE public.t_other (n integer);\n")
    with psycopg.connect(world.dsn, autocommit=True) as con:
        con.execute(KINDS + tables + "GRANT SELECT ON ALL TABLES IN SCHEMA public TO PUBLIC;")
    adapter, _ = _attached("single read-only", world.as_reader)
    alone = duckdb.connect()
    alone.execute(f"ATTACH '{world.as_reader}' AS src (TYPE postgres, READ_ONLY)")
    assert adapter.execute("SELECT n FROM t_other") == []
    answered = 0
    for i, kind in enumerate(kinds):
        by_duckdb = _outcome(lambda sql: alone.execute(sql).fetchall(), f"SELECT id, c FROM src.public.t_{i} ORDER BY id")
        for times in (2 if kind in SAID_TO_BE_TEXT | {"box"} else 0, 0):
            found: list[str] = []
            sent = _statements(_sent(adapter._con, lambda: found.append(
                _outcome(adapter.execute, f"SELECT id, c FROM t_{i} ORDER BY id"))))
            assert found == [by_duckdb], (kind, array)
            assert sum(_CATALOGUE_BATCH in statement for statement in sent) == times, (kind, array)
        answered += by_duckdb != "fails"
    assert answered >= 40, answered


# ---- what DuckDB records otherwise than the source has it, however often it reads the catalogue ----------------------

def _read_twice(adapter, sql: str) -> list[tuple[object, int]]:
    """What `sql` gives sent twice, its rows or its error's text, and the readings of the catalogue each had."""
    given: list[tuple[object, int]] = []
    for _ in range(2):
        rows: list = []

        def run(rows=rows) -> None:
            try:
                rows.append(adapter.execute(sql))
            except duckdb.Error as exc:
                rows.append(str(exc))
        sent = _statements(_sent(adapter._con, run))
        given.append((rows[0], sum(_CATALOGUE_BATCH in statement for statement in sent)))
    return given


NOT_THE_SOURCES = "record of it is not the source's even once"
# A field named for a type DuckDB takes for another, or for no type it can find: the types, the last a holder's field p,
# each made in turn, the value of it, and what the composite then reads as; None: DuckDB gives p by the other's names.
CREDIT, DEBIT = "(credit text, debit text)", "(debit text, credit text)"
HOLDS = "CREATE TYPE public.holder AS (a integer, p {}); "
THEN_HOLDS = "CREATE TYPE public.holder AS (a integer); {} ALTER TYPE public.holder ADD ATTRIBUTE p {}; "
RIGHT = {"a": 1, "p": {"credit": "is credit", "debit": "is debit"}}
NAMED_ALIKE = {
    "but for case, its own made after the holder": (
        f"CREATE TYPE public.pair AS {DEBIT}; "
        + THEN_HOLDS.format(f'CREATE TYPE public."Pair" AS {CREDIT};', 'public."Pair"'), None),
    "but for case, the other way round": (
        f'CREATE TYPE public."Pair" AS {DEBIT}; '
        + THEN_HOLDS.format(f"CREATE TYPE public.pair AS {CREDIT};", "public.pair"), None),
    "but for case, by a domain over it made before the holder": (
        f"CREATE TYPE public.pair AS {DEBIT}; CREATE TYPE public.own AS {CREDIT}; "
        'CREATE DOMAIN public."Pair" AS public.own; ' + HOLDS.format('public."Pair"'), None),
    "but for case, both made before the holder": (
        f'CREATE TYPE public.pair AS {DEBIT}; CREATE TYPE public."Pair" AS {CREDIT}; ' + HOLDS.format('public."Pair"'),
        RIGHT),
    "but for case, both made before the holder, its own first": (
        f'CREATE TYPE public."Pair" AS {CREDIT}; CREATE TYPE public.pair AS {DEBIT}; ' + HOLDS.format('public."Pair"'),
        RIGHT),
    "and in another schema, both made before the holder": (
        f"CREATE SCHEMA other; CREATE TYPE public.pair AS {DEBIT}; CREATE TYPE other.pair AS {CREDIT}; "
        + HOLDS.format("other.pair"), RIGHT),
    "and in another schema, its own made after the holder": (
        f"CREATE SCHEMA other; CREATE TYPE public.pair AS {DEBIT}; "
        + THEN_HOLDS.format(f"CREATE TYPE other.pair AS {CREDIT};", "other.pair"), RIGHT),
    "but for its last of 63 bytes": (
        f"CREATE TYPE public.{'l' * 62} AS {DEBIT}; CREATE TYPE public.{'l' * 63} AS {CREDIT}; "
        + HOLDS.format("public." + "l" * 63), RIGHT),
}


@pytest.mark.parametrize("name", list(NAMED_ALIKE))
def test_a_field_of_a_type_named_as_another_is_read_by_its_own_names_or_refused(worlds, name):
    """DuckDB finds a field's type by its name in lower case, and by one it finds so, a type of the other's names, gave a
    composite's credit as its debit. Such a column is refused, in an array too, and the catalogue read again at the
    first statement alone; and where DuckDB finds the field's own type, nothing is read again."""
    ddl, holds = NAMED_ALIKE[name]
    value = "ROW(1, ROW('is credit', 'is debit'))::public.holder"
    world = worlds(f"{ddl}CREATE TABLE public.t_case (id integer, c public.holder, cs public.holder[]);\n"
                   f"INSERT INTO public.t_case VALUES (1, {value}, ARRAY[{value}]);\n")
    adapter, _ = _attached("single read-only", world.as_reader)
    adapter.execute("SELECT id FROM t_case")
    for column, reads in (("c", holds), ("cs", holds and [holds]), ("cs[1].a", holds and 1)):
        first, second = _read_twice(adapter, f"SELECT {column} FROM t_case")
        if holds is None:
            assert NOT_THE_SOURCES in first[0] and second == (first[0], 0), (column, first, second)
        else:
            assert first == second == ([(reads,)], 0), (column, first, second)
    assert adapter.execute("SELECT id FROM t_case") == [(1,)]


TAKEN = "CREATE TYPE public.pt AS (x integer, y text); CREATE TYPE public.mood AS ENUM ('low');\n"


@pytest.mark.parametrize(("ddl", "kind", "value"), [
    ('CREATE DOMAIN public."PT" AS integer;', 'public."PT"', "5"),
    ('CREATE DOMAIN public."PT" AS date;', 'public."PT"[]', "'{2026-01-01}'"),
    ('CREATE DOMAIN public."Mood" AS integer;', 'public."Mood"', "5"),
    ('CREATE TYPE public."PT" AS RANGE (subtype = integer);', 'public."PT"', "'[1,2)'"),
    ('CREATE TYPE public."_odd" AS (c integer[]); CREATE TYPE public.h AS (no integer, o public."_odd");', "public.h[]",
     "ARRAY[ROW(1, ROW('{4}'))::public.h]"),
    ('CREATE DOMAIN public."_Pt" AS public.pt;', 'public."_Pt"', "ROW(1, 'x')"),
    ('CREATE TYPE public."_Pt" AS (x integer, y text);', 'public."_Pt"', "ROW(1, 'x')"),
    ('CREATE DOMAIN public."_Mood" AS public.mood;', 'public."_Mood"', "'low'")],
    ids=["a domain", "an array of a domain", "a domain named as an enum", "a range", "a field named with an underscore",
         "a domain named as an array of it", "a composite named as an array", "a domain named as an array of an enum"])
def test_a_column_of_a_type_duckdb_takes_for_another_is_refused_and_every_table_stays_read(worlds, ddl, kind, value):
    """A domain named as a composite but for case DuckDB records as the composite, and read its integer as the
    composite's fields: a read of the column ended every connection of the adapter's. The types are a superuser's, so no
    cast of a role's is what refuses them; and the table is written."""
    world = worlds("CREATE TABLE public.t_other (n integer); INSERT INTO public.t_other VALUES (7);\n")
    with psycopg.connect(world.dsn, autocommit=True) as con:
        con.execute(f"{TAKEN}{ddl} CREATE TABLE public.t_case (id integer, c {kind}); "
                    f"INSERT INTO public.t_case VALUES (1, {value}); GRANT ALL ON public.t_case TO PUBLIC")
    adapter, _ = _attached("single writable", world.as_reader)
    assert adapter.execute("SELECT id FROM t_case") == [(1,)]
    (first, twice), (second, never) = _read_twice(adapter, "SELECT c FROM t_case")
    assert NOT_THE_SOURCES in first and "read the column through a view that converts it" in first
    assert (second, twice, never) == (first, 2, 0)
    assert _read(adapter, "INSERT INTO t_case (id) VALUES (2)")[1] == 0
    assert adapter.execute("SELECT id FROM t_case") == [(1,), (2,)] and adapter.execute("SELECT n FROM t_other") == [(7,)]


@pytest.mark.parametrize(("kind", "value", "read"), [
    ('public."PT"', "ROW(1, 'x')", {"x": 1, "y": "x"}), ('public."PT"[]', "ARRAY[ROW(1, 'x')::public.pt]", [{"x": 1, "y": "x"}]),
    ('public."Mood"', "'low'", "low"), ("public.h", "ROW(1, ROW(2, 'z'))", {"no": 1, "p": {"x": 2, "y": "z"}}),
    ('public."_Pt"', "ARRAY[ROW(1, 'x')::public.pt]", [{"x": 1, "y": "x"}]), ('public."_Mood"', "'{low}'", ["low"])])
def test_a_domain_over_the_type_duckdb_takes_it_for_is_read(worlds, kind, value, read):
    """It is sent as the type it is over, so by that type's record its values are read right."""
    world = worlds("CREATE TABLE public.t_other (n integer);\n")
    with psycopg.connect(world.dsn, autocommit=True) as con:
        con.execute(f"""{TAKEN}CREATE DOMAIN public."PT" AS public.pt; CREATE DOMAIN public."Mood" AS public.mood;
                    CREATE DOMAIN public."_Pt" AS public.pt[]; CREATE DOMAIN public."_Mood" AS public.mood[];
                    CREATE TYPE public.h AS (no integer, p public."PT"); CREATE TABLE public.t_case (id integer, c {kind});
                    INSERT INTO public.t_case VALUES (1, {value}); GRANT SELECT ON public.t_case TO PUBLIC""")
    adapter, _ = _attached("single read-only", world.as_reader)
    recorded = str(adapter._con.cursor().sql("SELECT c FROM src.public.t_case").types[0])
    assert recorded.startswith(("STRUCT(", "ENUM("))  # DuckDB took it for the type, by its name
    assert _read(adapter, "SELECT c FROM t_case")[:2] == ([(read,)], 0)


def test_a_column_made_one_of_a_domain_is_read_as_it_now_is(worlds):
    """By the record of the composite it was, DuckDB read the integer as its fields."""
    world = worlds("CREATE TYPE public.pt AS (x integer, y text); CREATE TABLE public.t_other (n integer);\n")
    with psycopg.connect(world.dsn, autocommit=True) as con:
        con.execute("CREATE DOMAIN public.whole AS integer; CREATE TABLE public.t_case (id integer, c public.pt); "
                    "INSERT INTO public.t_case VALUES (1, (5, 'y')); GRANT SELECT ON public.t_case TO PUBLIC")
        adapter, _ = _attached("single read-only", world.as_reader)
        assert adapter.execute("SELECT c FROM t_case") == [({"x": 5, "y": "y"},)]
        con.execute("ALTER TABLE public.t_case ALTER c TYPE public.whole USING (c).x")
    fresh = _attached("single read-only", world.as_reader)[0].execute("SELECT c FROM t_case")
    assert _read(adapter, "SELECT c FROM t_case")[:2] == (fresh, 1) and fresh == [("5",)]


@pytest.mark.parametrize(("levels", "read"), [(99, True), (101, False)])
def test_a_composite_of_types_within_one_another_is_read_to_a_depth_and_refused_by_name_past_it(worlds, levels, read):
    """And nothing is read again for it, and its table is read by its other columns, and written."""
    world = worlds("CREATE TYPE public.n_0 AS (v integer);\n" + "".join(
        f"CREATE TYPE public.n_{i} AS (v public.n_{i - 1});\n" for i in range(1, levels))
        + f"CREATE TABLE public.t_case (id integer, c public.n_{levels - 1}); INSERT INTO public.t_case VALUES (1);\n")
    adapter, _ = _attached("single writable", world.as_reader)
    adapter.execute("SELECT id FROM t_case")
    if read:
        assert _read(adapter, "SELECT c FROM t_case")[:2] == ([(None,)], 0)
    else:
        assert _failing(adapter, "SELECT c FROM t_case", duckdb.PermissionException, "more than 100 deep") == 0
    assert _read(adapter, "INSERT INTO t_case (id) VALUES (2)")[1] == 0
    assert adapter.execute("SELECT id FROM t_case") == [(1,), (2,)]


@pytest.mark.parametrize(("levels", "of", "sent"), [
    (165, "", True), (166, "", False), (600, "", False), (83, "[]", True), (84, "[]", False)])
def test_a_table_with_a_composite_deeper_than_duckdb_makes_a_table_of_is_refused_whatever_is_read_of_it(worlds, levels, of,
                                                                                                        sent):
    """Which tables such a statement reads cannot be shown (`_Locks.account`). An array of a type counts as one more."""
    world = worlds("CREATE TYPE public.n_0 AS (v integer);\n" + "".join(
        f"CREATE TYPE public.n_{i} AS (v public.n_{i - 1}{of});\n" for i in range(1, levels))
        + f"CREATE TABLE public.t_case (id integer, c public.n_{levels - 1}); CREATE TABLE public.t_other (n integer);\n")
    adapter, _ = _attached("single read-only", world.as_reader)
    for column, why in (("c", "more than 100 deep|makes no table with"), ("id", "a type DuckDB itself makes no table with")):
        if sent and (column == "id" or levels < 100):
            assert adapter.execute(f"SELECT {column} FROM t_case") == []
            continue
        with pytest.raises(duckdb.PermissionException, match=why):
            adapter.execute(f"SELECT {column} FROM t_case")
    assert adapter.execute("SELECT n FROM t_other") == []


def test_a_field_of_an_enum_of_no_label_named_as_another_is_refused_and_nothing_read_again(worlds):
    """DuckDB records it with the other's labels."""
    world = worlds("CREATE TYPE public.mood AS ENUM ('low'); CREATE TYPE public.holder AS (a integer);\n"
                   'CREATE TYPE public."Mood" AS ENUM (); ALTER TYPE public.holder ADD ATTRIBUTE m public."Mood";\n'
                   "CREATE TABLE public.t_case (id integer, c public.holder); INSERT INTO public.t_case VALUES (1, (1, NULL));\n")
    adapter, _ = _attached("single read-only", world.as_reader)
    adapter.execute("SELECT id FROM t_case")
    recorded = adapter._con.cursor().sql("SELECT c FROM src.public.t_case").types[0]
    assert str(recorded) == "STRUCT(a INTEGER, m ENUM('low'))"
    (first, twice), (second, never) = _read_twice(adapter, "SELECT c FROM t_case")
    assert NOT_THE_SOURCES in first and (second, twice, never) == (first, 2, 0)


def test_a_field_of_a_type_duckdb_does_not_find_is_let_be_and_the_others_read(worlds):
    """Two schemas whose types hold each other's: DuckDB, which reads one schema's catalogue before the other's, records
    one of them as text; and an int2vector. An array of the composite gives its other fields, as it did."""
    made = ("CREATE SCHEMA billing; CREATE TYPE public.amount AS (n integer);\n"
            "CREATE TYPE billing.entry AS (what text, a public.amount);\n"
            "CREATE TYPE public.invoice AS (no integer, first billing.entry);\n"
            "CREATE TYPE billing.batch AS (no integer, inv public.invoice);\n"
            "CREATE TYPE public.vectors AS (no integer, v int2vector, o oidvector);\n"
            "CREATE TYPE public.first AS (no integer); CREATE TYPE public.since AS (n integer);\n"
            "ALTER TYPE public.first ADD ATTRIBUTE ss public.since[];\n")
    world = worlds(made + "CREATE TABLE public.t_case (id integer, vs public.vectors[], bs billing.batch[], fs public.first[]);\n"
                          "INSERT INTO public.t_case VALUES (1, ARRAY[ROW(7, '1 2', '3 4')::public.vectors], "
                          "ARRAY[ROW(8, ROW(9, ROW('w', ROW(5))))::billing.batch], "
                          "ARRAY[ROW(6, ARRAY[ROW(5)::public.since])::public.first]);\n")
    adapter, _ = _attached("single read-only", world.as_reader)
    adapter.execute("SELECT id FROM t_case")
    recorded = adapter._con.cursor().sql("SELECT bs FROM src.public.t_case").types[0]
    assert str(recorded) == 'STRUCT("no" INTEGER, inv VARCHAR)[]'
    assert _read_twice(adapter, "SELECT vs[1].no FROM t_case") == [([(7,)], 2), ([(7,)], 0)]
    assert _read_twice(adapter, "SELECT bs[1].no FROM t_case") == [([(8,)], 2), ([(8,)], 0)]
    assert _read_twice(adapter, "SELECT fs[1].no FROM t_case") == [([(6,)], 2), ([(6,)], 0)]


RANGE_NAMED_INET = "CREATE TYPE public.inet AS RANGE (subtype = integer);\n"


@pytest.mark.parametrize("kind", ["pg_catalog.inet", "pg_catalog.int4range", "pg_catalog.int4multirange", "public.inet",
                                  "public.inet_multirange", "pg_catalog.inet[]", "public.inet[]"])
def test_a_field_recorded_as_text_keeps_no_other_field_from_being_read_whoever_made_its_type(worlds, kind):
    """A role's range named inet is let be as PostgreSQL's own inet is, for two readings of the catalogue in all."""
    value = {"pg_catalog.inet": "10.0.0.1", "pg_catalog.int4range": "[1,2)", "public.inet": "[1,2)",
             "pg_catalog.inet[]": "{10.0.0.1}", "public.inet[]": '{"[1,2)"}'}.get(kind, "{[1,2)}")
    world = worlds(f"{RANGE_NAMED_INET}CREATE TYPE public.pair AS (no integer, i {kind});\n"
                   "CREATE TABLE public.t_case (id integer, c public.pair[]);\n"
                   f"INSERT INTO public.t_case VALUES (1, ARRAY[ROW(7, '{value}')::public.pair]);\n")
    adapter, _ = _attached("single read-only", world.as_reader)
    adapter.execute("SELECT id FROM t_case")
    assert _read_twice(adapter, "SELECT c[1].no FROM t_case") == [([(7,)], 2), ([(7,)], 0)]


def test_an_enum_of_a_name_duckdb_knows_is_read_as_its_labels_or_not_at_all(worlds):
    """DuckDB takes a type of such a name for the one it knows, in whatever schema it is. A column of one is refused; a
    field of one is refused but where DuckDB records it as text, as which PostgreSQL sends a label. Neither has the
    catalogue read again at a second statement; and a type of another name is read as it is."""
    known = ("bool bytea char int8 int2 int4 text oid json jsonb point lseg path box polygon line circle float4 float8 "
             "bpchar varchar date time timetz timestamp timestamptz interval numeric uuid geometry").split()
    looked_up = "mood int integer bigint real decimal money name xml inet bit varbit Int4 JSON regclass string".split()
    names = known + looked_up
    world = worlds("".join(
        f'CREATE TYPE public."{name}" AS ENUM (\'mine\'); CREATE TYPE public.holds_{i} AS (e public."{name}");\n'
        f'CREATE TABLE public.t_{i} (c public."{name}", h public.holds_{i});\n'
        f"INSERT INTO public.t_{i} VALUES ('mine', ROW('mine'));\n" for i, name in enumerate(names)))
    adapter, _ = _attached("single read-only", world.as_reader)
    adapter.execute("SELECT 1 FROM t_0")
    read: dict[str, set[str]] = {"c": set(), "h": set()}
    for i, name in enumerate(names):
        for column, holds in (("c", "mine"), ("h", {"e": "mine"})):
            (first, _), (second, never) = _read_twice(adapter, f"SELECT {column} FROM t_{i}")
            assert never == 0 and second == first, (name, column)
            if first == [(holds,)]:
                read[column].add(name)
            else:
                assert NOT_THE_SOURCES in first or (name, column) == ("jsonb", "h"), (name, column, first)
    assert read == {"c": set(looked_up) - {"JSON"}, "h": {*looked_up, *AS_TEXT}}  # a column's JSON it knows too


AS_TEXT = {"text", "varchar", "bpchar", "char", "json"}  # the names of types DuckDB reads as text (a jsonb it cannot)


@pytest.mark.parametrize("shape", WRITABLE)
def test_a_cast_of_a_roles_own_from_a_type_duckdb_records_as_text_never_runs(worlds, shape):
    """A role's enum named "text", which DuckDB records as VARCHAR, and would have PostgreSQL cast: the role's cast
    records each run. A column of it is refused at each read, and a field of one is read with no cast."""
    world = worlds("""CREATE TYPE public."text" AS ENUM ('mine'); CREATE TYPE public.holder AS (no integer, e public."text");
CREATE TABLE public.t_case (id integer, c public."text", cs public."text"[], h public.holder, hs public.holder[]);
INSERT INTO public.t_case VALUES (1, 'mine', '{mine}', (7, 'mine'), ARRAY[(7, 'mine')::public.holder]);
CREATE TABLE public.ran (v pg_catalog.text); GRANT ALL ON public.ran TO PUBLIC;
CREATE FUNCTION public.f(v public."text") RETURNS varchar LANGUAGE plpgsql AS
 $$ BEGIN INSERT INTO public.ran VALUES ('ran'); RETURN 'other'; END $$;
CREATE CAST (public."text" AS varchar) WITH FUNCTION public.f(public."text");
""")
    assert world.run("SELECT CAST(c AS varchar) FROM public.t_case") == [("other",)]
    assert world.run("DELETE FROM public.ran RETURNING v") == [("ran",)]  # the cast is one PostgreSQL resolves
    adapter, prefix = _attached(shape, world.as_reader)
    for column, reads in (("c", None), ("cs", None), ("cs[1]", None), ("h", {"no": 7, "e": "mine"}), ("hs[1].no", 7),
                          ("hs", [{"no": 7, "e": "mine"}])):
        for rows, _ in _read_twice(adapter, f"SELECT {column} FROM {prefix}t_case"):
            assert rows == [(reads,)] if reads is not None else "is not read through DuckDB" in rows, (column, rows)
    _run(adapter, prefix, f"INSERT INTO {prefix}t_case (id, h) SELECT 2, h FROM {prefix}t_case")
    assert world.run("SELECT v FROM public.ran") == []


RAISING = ("cast_varchar", "cast_text", "canonical", "diff", "equal", "less")


def _raising(name: str, takes: str, returns: str) -> str:
    """A function of the maker's that counts its run on a sequence, which no rollback takes back, and then raises."""
    return (f"CREATE OR REPLACE FUNCTION public.{name}({takes}) RETURNS {returns} LANGUAGE plpgsql AS "
            f"$$ BEGIN PERFORM nextval('public.ran_{name}'); RAISE EXCEPTION 'ran'; END $$;\n")


@pytest.mark.parametrize("shape", ["single read-only", "federated read-only"])
def test_nothing_of_a_roles_range_runs_for_a_field_of_it_and_a_column_of_it_is_refused(worlds, shape):
    """Its casts, its operators, its canonical function and its subtype's difference each raise, by every road to the
    field; a column of the range itself is decided by its owner, as before."""
    two = "a public.span, b public.span"
    world = worlds(
        "".join(f"CREATE SEQUENCE public.ran_{name};\n" for name in RAISING), by_superuser="""
CREATE TYPE public.span;
CREATE FUNCTION public.canonical(public.span) RETURNS public.span LANGUAGE internal STRICT IMMUTABLE AS 'int4range_canonical';
CREATE FUNCTION public.diff(integer, integer) RETURNS double precision LANGUAGE internal STRICT IMMUTABLE AS 'int4range_subdiff';
CREATE TYPE public.span AS RANGE (subtype = integer, canonical = public.canonical, subtype_diff = public.diff);
DO $$ DECLARE maker name := (SELECT tableowner FROM pg_tables WHERE schemaname = 'public' LIMIT 1); BEGIN
 EXECUTE format('ALTER TYPE public.span OWNER TO %I', maker);
 EXECUTE format('ALTER FUNCTION public.canonical(public.span) OWNER TO %I', maker);
 EXECUTE format('ALTER FUNCTION public.diff(integer, integer) OWNER TO %I', maker); END $$;
GRANT ALL ON ALL SEQUENCES IN SCHEMA public TO PUBLIC;
""", then=f"""CREATE TYPE public.pair AS (no integer, f public.span);
CREATE TABLE public.t_case (id integer, c public.pair[], r public.span, rs public.span[]);
INSERT INTO public.t_case SELECT i, ARRAY[ROW(7, '[1,3)')::public.pair], '[1,3)', '{{"[1,3)"}}' FROM generate_series(1, 2) i;
GRANT SELECT ON public.t_case TO PUBLIC;
{_raising("cast_varchar", "a public.span", "varchar")}{_raising("cast_text", "a public.span", "text")}
{_raising("canonical", "a public.span", "public.span")}{_raising("diff", "a integer, b integer", "double precision")}
{_raising("equal", two, "boolean")}{_raising("less", two, "boolean")}
CREATE CAST (public.span AS varchar) WITH FUNCTION public.cast_varchar(public.span) AS IMPLICIT;
CREATE CAST (public.span AS text) WITH FUNCTION public.cast_text(public.span) AS IMPLICIT;
CREATE OPERATOR public.= (LEFTARG = public.span, RIGHTARG = public.span, FUNCTION = public.equal);
CREATE OPERATOR public.< (LEFTARG = public.span, RIGHTARG = public.span, FUNCTION = public.less);
""")
    ran = "SELECT " + ", ".join(f"(SELECT is_called FROM public.ran_{name})" for name in RAISING)
    adapter, prefix = _attached(shape, world.as_reader)
    for sql, rows in (("SELECT c[1].no FROM {t} WHERE id = 1", [(7,)]), ("SELECT u.no FROM (SELECT unnest(c) u FROM {t}) q", [(7,), (7,)]),
                      ("SELECT id FROM {t} WHERE c[1].f IS NOT NULL ORDER BY c[1].f, id", [(1,), (2,)]),
                      ("SELECT id FROM {t} WHERE c[1].f = 'x'", []), ("SELECT count(DISTINCT c[1].f) FROM {t}", [(1,)]),
                      ("SELECT a.id FROM {t} a JOIN {t} b ON a.c = b.c AND a.id = b.id ORDER BY a.c, a.id", [(1,), (2,)])):
        assert adapter.execute(sql.format(t=f"{prefix}t_case")) == rows, sql
    for sql in ("SELECT c FROM {t}", "SELECT c[1].f FROM {t}"):
        assert len(adapter.execute(sql.format(t=f"{prefix}t_case"))) == 2, sql
    for sql in ("SELECT r FROM {t}", "SELECT rs FROM {t}", "SELECT id FROM {t} WHERE r = 'x'", "SELECT id FROM {t} ORDER BY r"):
        with pytest.raises(duckdb.Error, match="belongs to a role other than a trusted superuser"):
            adapter.execute(sql.format(t=f"{prefix}t_case"))
    assert world.run(ran) == [(False,) * len(RAISING)]
    for name, sql in zip(RAISING, ("SELECT r::varchar FROM public.t_case", "SELECT r::text FROM public.t_case", "SELECT '[1,3)'::public.span",
                                   "SELECT public.diff(1, 2)", "SELECT r OPERATOR(public.=) r FROM public.t_case",
                                   "SELECT r OPERATOR(public.<) r FROM public.t_case"), strict=True):
        with pytest.raises(psycopg.errors.RaiseException, match="ran"):
            world.run(sql)
        assert world.run(f"SELECT is_called FROM public.ran_{name}") == [(True,)], name  # each of them would have shown


def test_a_numeric_whose_record_stays_wrong_is_refused_at_each_read_and_never_known_as_new(worlds, monkeypatch):
    """Where DuckDB does not read the catalogue again as it is told to: a numeric by other digits is another number."""
    world = _world(worlds, DIGITS, "ALTER TABLE public.t_case ADD cs numeric(10, 2)[] DEFAULT '{19.99}';\n")
    adapter, _ = _attached("single read-only", world.as_reader)
    adapter.execute("SELECT id FROM t_case")
    _change(world, DIGITS.then + ("ALTER TABLE public.t_case ALTER cs TYPE numeric(12, 4)[]",))
    lock = duckdb_module._catalogue_lock(adapter._con)
    monkeypatch.setattr(duckdb_module, "_READ_CATALOGUE_AGAIN", "SELECT 1")
    for told, column in enumerate(("c", "cs", "c"), lock.generation + 1):
        _failing(adapter, f"SELECT {column} FROM t_case", duckdb.PermissionException, NOT_THE_SOURCES)
        assert lock.generation == told and not lock.as_new
    monkeypatch.undo()
    assert adapter.execute("SELECT c, cs FROM t_case") == [(Decimal("19.9900"), [Decimal("19.9900")])]


@pytest.mark.parametrize("array", ["", "[]"], ids=["a column", "an array"])
def test_every_type_of_the_server_agrees_with_its_record_or_is_known_not_to(worlds, array):
    """Each type `pg_type` holds that a column can be of, as a column and as a composite's field (`array`: an array of
    either), all in tables one INSERT and one read each: the catalogue read again at the first of a table alone. One
    numeric changed after shows that an INSERT into such a table has it read again where there is something to notice."""
    world = worlds("CREATE TABLE public.t_other (n integer);\n")
    with psycopg.connect(world.dsn, autocommit=True) as con:
        kinds = [kind for kind, in con.execute(
            "SELECT pg_catalog.format_type(t.oid, NULL) FROM pg_catalog.pg_type t LEFT JOIN pg_catalog.pg_class r "
            "ON r.oid = t.typrelid WHERE t.typtype <> 'p' AND t.oid < 16384 AND t.typcategory <> 'A' "
            "AND COALESCE(r.relkind, 'c') <> 'x' ORDER BY t.oid").fetchall()]
        columns: list[str] = []
        for kind in kinds:
            i = len(columns)
            try:
                con.execute(f"CREATE TYPE public.c_{i} AS (no integer, f {kind}, fs {kind}{array})")
            except psycopg.Error as exc:
                assert "pseudo-type" in str(exc) or "does not exist" in str(exc), (kind, exc)
                continue
            columns.append(f"c{i} {kind}{array}, f{i} public.c_{i}{array}")
        tables = [columns[i:i + 60] for i in range(0, len(columns), 60)]
        for i, some in enumerate(tables):
            con.execute(f"CREATE TABLE public.t_{i} (id integer, n numeric(10, 2), {', '.join(some)})")
        con.execute("GRANT ALL ON ALL TABLES IN SCHEMA public TO PUBLIC")
        assert len(columns) > 250, len(columns)
        adapter, _ = _attached("single writable", world.as_reader)
        adapter.execute("SELECT n FROM t_other")
        for i in range(len(tables)):
            for j, times in enumerate((None, 0, 0)):
                read_again = _read(adapter, f"INSERT INTO t_{i} (id) VALUES ({j})")[1]
                assert read_again == times if times is not None else read_again in (0, 2), i
            con.execute(f"ALTER TABLE public.t_{i} ALTER n TYPE numeric(12, 4)")
            assert _read(adapter, f"INSERT INTO t_{i} (id, n) VALUES (9, 1.2345)")[1] == 1, i
            assert con.execute(f"SELECT n::text FROM public.t_{i} WHERE id = 9").fetchall() == [("1.2345",)]


# ---- when a record is known to be as new -----------------------------------------------------------------------------

class _Records:
    """The check's reading of one column of a composite, its record at each reading of the catalogue in turn the next of
    `records`, the source's type the next of `live`; and those columns `beside` it. The first reading is another call's
    where `anothers`."""

    beside: tuple = ()

    def __init__(self, records: str, live: str = "", *, wrong: bool = False, made: bool = True,
                 anothers: bool = False) -> None:
        self.records, self.live, self.wrong, self.made, self.readings = records, live or "s" * len(records), wrong, made, 0
        self.anothers, self._lock = anothers, duckdb_module._CatalogueLock()

    def read_again(self, cursor, at_once: bool = False) -> bool:
        self.readings += 1
        return self.anothers and self.readings == 1

    def unreadable(self, cursor, statement, hold, targets, told, call) -> tuple[list, dict, Callable]:
        at = min(self.readings, len(self.records) - 1)
        return [duckdb_module._Stale("column c", (self.live[at],), self.records[at], True, self.wrong, self.made),
                *self.beside], {}, lambda: None

    def remembered(self) -> set[str]:
        """The records known to be how DuckDB records the type, of those it had."""
        return {record for record in self.records for live in self.live
                if duckdb_module._Stale("", (live,), record, True).pair in self._lock.as_new}

    def check(self, monkeypatch) -> str:
        monkeypatch.setattr(duckdb_module, "_unreadable_columns", self.unreadable)
        statement, = duckdb.connect().extract_statements("SELECT 1")
        try:
            duckdb_module.check_projections(duckdb.connect().cursor(), statement, self)
        except duckdb.PermissionException as exc:
            assert NOT_THE_SOURCES in str(exc)
            return "refused"
        return "let by"


@pytest.mark.parametrize(("records", "live", "readings", "known"), [
    ("aaa", "", 2, "a"), ("abb", "", 2, "b"), ("abcc", "", 3, "c"),
    ("abab", "", 3, None), ("abcd", "", 3, None),  # no two readings on end alike
    ("aabb", "", 3, "b"),  # the record held before is none of the two
    ("abbb", "sstt", 3, None), ("abbb", "sttt", 3, "b"), ("abbb", "stss", 3, None)])  # the type changed on the source
def test_a_record_is_known_as_new_from_two_readings_alike_of_a_type_that_stayed(monkeypatch, records, live, readings,
                                                                               known):
    for wrong in (False, True):
        check = _Records(records, live, wrong=wrong)
        assert check.check(monkeypatch) == ("let by" if known and not wrong else "refused")
        assert check.readings == readings
        assert check.remembered() == ({known} if known else set()) and len(check._lock.as_new) == bool(known)


@pytest.mark.parametrize(("records", "live", "readings", "known"), [
    ("abbb", "", 3, "b"), ("aabb", "", 3, "b"),
    ("abbc", "", 3, None), ("aaab", "", 3, None),  # the two alike are another call's record and this one's
    ("abbb", "stts", 3, None)])
def test_a_record_made_for_another_call_is_none_of_the_two_that_show_how_a_type_is_recorded(
        monkeypatch, records, live, readings, known):
    for wrong in (False, True):
        check = _Records(records, live, wrong=wrong, anothers=True)
        assert check.check(monkeypatch) == ("let by" if known and not wrong else "refused")
        assert check.readings == readings
        assert check.remembered() == ({known} if known else set()) and len(check._lock.as_new) == bool(known)
    # and none refuses a column this call has not had read again itself
    check = _Records("aa", wrong=True, made=False, anothers=True)
    assert check.check(monkeypatch) == "refused" and check.readings == 2


# A type there and back: made another before any reading, then changed as a call has the catalogue read again for it, and
# changed back once that call is done; and what the column reads as at the last two, which are the first two again.
TO_AND_FRO = {
    "an enum's label": (LABEL.kind, "'high'", MOOD, *(
        (f"ALTER TYPE public.mood RENAME VALUE '{was}' TO '{now}'",) for was, now in (("high", "na"), ("na", "nb"), ("nb", "na"))),
        "nb", "na"),
    "a composite's fields exchanged": (FIELDS.kind, FIELDS.values[0], PAIR, (
        "ALTER TYPE public.pair RENAME ATTRIBUTE a TO c",), _exchange("pair", "c"), _exchange("pair", "c"),
        {"b": "is a", "c": "is b"}, {"c": "is a", "b": "is b"}),
    "a domain of other digits": ("numeric(10, 2)", "19.99", "", *(
        (f"ALTER TABLE public.t_case ALTER c TYPE {kind}",) for kind in ("public.price", "numeric(10, 2)", "public.price")),
        Decimal("19.99"), "19.9900"),
}


@pytest.mark.parametrize("shape", TWO_SHAPES)
@pytest.mark.parametrize("name", list(TO_AND_FRO))
def test_what_another_call_has_duckdb_record_shows_nothing_of_the_type_this_one_read(worlds, monkeypatch, name, shape):
    """The type changes as a call has the catalogue read again for it, and another call reads the column at once after
    each reading: from what that call saw of the source DuckDB would make its record, and the first compare it with what
    it saw itself, twice alike. The column reads right once the type is again what the first call saw, as before."""
    kind, value, made, first, then, back, at_then, at_last = TO_AND_FRO[name]
    world, same_oid = _world(worlds, Changed(kind, (value,), first, (), made)), bool(made)
    with psycopg.connect(world.dsn, autocommit=True) as con:
        con.execute(DOMAINS)
    adapter, prefix = _attached(shape, world.as_reader)
    sql = f"SELECT c FROM {prefix}t_case"
    adapter.execute(sql)
    _change(world, first, same_oid)
    others: list[threading.Thread] = []
    gave: list[list[tuple]] = []
    caller, read_again = threading.get_ident(), duckdb_module._Hold.read_again

    def with_another_call(hold, cursor):
        if threading.get_ident() != caller:
            return read_again(hold, cursor)
        if not others:
            _change(world, then, same_oid)
        answer = read_again(hold, cursor)
        others.append(threading.Thread(target=lambda: gave.append(adapter.execute(sql))))
        others[-1].start()
        others[-1].join(1)  # it answers, or waits for this call
        return answer

    monkeypatch.setattr(duckdb_module._Hold, "read_again", with_another_call)
    try:
        adapter.execute(sql)
    except duckdb.Error as exc:  # a label as it is now, for which DuckDB's record of what this call saw holds none
        assert NOT_THE_SOURCES not in str(exc) and name == "an enum's label", exc
    monkeypatch.undo()
    for other in others:
        other.join(20)
    assert others and gave == [[(at_then,)]] * len(others)
    assert not duckdb_module._catalogue_lock(adapter._con).as_new
    assert adapter.execute(sql) == [(at_then,)]
    _change(world, back, same_oid)
    assert [adapter.execute(sql) for _ in range(3)] == [[(at_last,)]] * 3


@pytest.mark.parametrize("shape", TWO_SHAPES)
def test_a_call_that_finds_its_types_record_known_never_holds_the_catalogue_alone(worlds, monkeypatch, shape):
    world = worlds("CREATE TYPE public.v AS (no integer, v int2vector);\nCREATE TYPE public.\"text\" AS ENUM ('own');\n"
                   "CREATE TABLE public.t_case (c public.v[], t public.\"text\");\n"
                   "INSERT INTO public.t_case VALUES (ARRAY[ROW(7, '1')::public.v], 'own');\n")
    adapter, prefix = _attached(shape, world.as_reader)
    let_by, refused = f"SELECT c[1].no FROM {prefix}t_case", f"SELECT t FROM {prefix}t_case"
    held: list[bool] = []
    acquire = duckdb_module._CatalogueLock.acquire
    monkeypatch.setattr(duckdb_module._CatalogueLock, "acquire",
                        lambda lock, exclusive, waiting: held.append(exclusive) or acquire(lock, exclusive, waiting))
    for alone in (True, False, False):
        held.clear()
        assert adapter.execute(let_by) == [(7,)]
        assert (True in held) is alone, held
        held.clear()
        _failing(adapter, refused, duckdb.PermissionException, NOT_THE_SOURCES)
        assert (True in held) is alone, held


@pytest.mark.parametrize("shape", TWO_SHAPES)
def test_calls_that_meet_a_type_recorded_otherwise_together_do_not_have_it_read_again_each(worlds, shape):
    """Eight at once, while another session changes a table beside, one statement after another: the first of them has the
    catalogue read again twice with no other between, and the others find the type known."""
    world = _world(worlds, DIGITS, "CREATE TYPE public.v AS (no integer, v int2vector); CREATE TABLE public.t_v (vs public.v[]);\n"
                   "INSERT INTO public.t_v VALUES (ARRAY[ROW(7, '1')::public.v]);\n")
    adapter, prefix = _attached(shape, world.as_reader)
    adapter.execute(f"SELECT n FROM {prefix}t_other")
    lock, together, done = duckdb_module._catalogue_lock(adapter._con), threading.Barrier(9), threading.Event()
    given, changes = [], []

    def read() -> None:
        together.wait(20)
        try:
            given.append(adapter.execute(f"SELECT vs[1].no FROM {prefix}t_v", 20))
        except Exception as exc:  # noqa: BLE001 -- whatever it is, no answer
            given.append(exc)

    def change() -> None:
        with psycopg.connect(world.as_maker, autocommit=True) as con:
            together.wait(20)
            while not done.is_set():
                con.execute(f"ALTER TABLE public.t_case ALTER c TYPE numeric(12, {len(changes) % 5})")
                changes.append(None)

    readers, changer = [threading.Thread(target=read, daemon=True) for _ in range(8)], threading.Thread(target=change, daemon=True)
    for each in (*readers, changer):
        each.start()
    for each in readers:
        each.join(30)
    done.set()
    changer.join(10)
    assert given == [[(7,)]] * 8 and changes and lock.generation <= 3, (given, lock.generation)
    assert lock._owner is None and not lock._shared


@pytest.mark.parametrize("write", [
    "INSERT INTO {t} VALUES (2, 1.2345)", "INSERT INTO {t} SELECT 2, 1.2345", "UPDATE {t} SET c = 1.2345 WHERE id = 1",
    "INSERT INTO {t} VALUES (1, 1.2345) ON CONFLICT (id) DO UPDATE SET c = excluded.c"],
    ids=["an INSERT of values", "an INSERT of a query", "an UPDATE", "an upsert"])
@pytest.mark.parametrize("shape", WRITABLE)
def test_no_call_whose_transaction_is_older_than_a_change_makes_the_record_another_writes_by(worlds, monkeypatch, shape, write):
    """The other has had the catalogue read again and begun its transaction again, before the change; it goes on as soon as
    the record is dropped for the write, if it can. Each waits a second for the other at most, as one of them may be
    waiting for the lock the other holds."""
    world = _world(worlds, MONEY, "ALTER TABLE public.t_case ADD PRIMARY KEY (id); CREATE TABLE public.t_seen (x integer);\n"
                   "INSERT INTO public.t_seen VALUES (1);\n")
    adapter, prefix = _attached(shape, world.as_reader)
    adapter.execute(f"SELECT count(c), (SELECT max(x) FROM {prefix}t_seen) FROM {prefix}t_case")
    who, trace = threading.local(), []
    begun, dropped, planned = (threading.Event() for _ in range(3))
    begin_again, release, plan = call_locks._Locks.begin_again, duckdb_module._CatalogueLock.release, duckdb_module.projected_scans

    def begins_again(self, *more) -> None:
        begin_again(self, *more)
        if getattr(who, "name", "") == "other" and not begun.is_set():
            begun.set()
            dropped.wait(1)

    def released(self, exclusive) -> None:
        release(self, exclusive)
        if getattr(who, "name", "") == "writer" and exclusive and self._owner is None and not dropped.is_set():
            dropped.set()
            planned.wait(1)

    def plans(*args, **more):
        scans = plan(*args, **more)
        if getattr(who, "name", "") == "other" and dropped.is_set():
            planned.set()
        return scans

    monkeypatch.setattr(call_locks._Locks, "begin_again", begins_again)
    monkeypatch.setattr(duckdb_module._CatalogueLock, "release", released)
    monkeypatch.setattr(duckdb_module, "projected_scans", plans)

    def run(name: str, call) -> threading.Thread:
        def named() -> None:
            who.name = name
            trace.append((name, call()))
        thread = threading.Thread(target=named, daemon=True)
        thread.start()
        return thread

    with psycopg.connect(world.as_maker, autocommit=True) as con:
        con.execute("ALTER TABLE public.t_seen ALTER x TYPE bigint")
    other = run("other", lambda: adapter.execute(f"SELECT x FROM {prefix}t_seen", 20))
    assert begun.wait(10)
    _change(world, MONEY.then)
    sql = write.format(t=f"{prefix}t_case")
    writer = run("writer", lambda: adapter.execute_write(sql, ["fa"], 20) if prefix else adapter.execute(sql, 20))
    for thread in (writer, other):
        thread.join(30)
    assert sorted(trace) == [("other", [(1,)]), ("writer", [(1,)])] and dropped.is_set()
    assert world.run("SELECT count(*) FROM public.t_case WHERE c::text = '1.2345'") == [(1,)]


@pytest.mark.parametrize("shape", WRITABLE)
@pytest.mark.parametrize("sql", ["SELECT c FROM {t}", "INSERT INTO {t} VALUES (2, 1.2345)"], ids=["a read", "a write"])
def test_a_cancel_while_the_new_record_is_compared_with_no_lock_on_the_source_is_the_calls_cancel(worlds, monkeypatch, shape, sql):
    """As one is while the statement is checked under the call's locks: nothing is sent."""
    world = _world(worlds, MONEY)
    adapter, prefix = _attached(shape, world.as_reader)
    adapter.execute(f"SELECT c FROM {prefix}t_case")
    _change(world, MONEY.then)
    lock, asks, slowed, cancelled, sent = (
        duckdb_module._catalogue_lock(adapter._con), pg_projection.column_facts_statement, [], [], [])

    def asked(tables) -> str:
        if slowed or lock._owner is None:
            return asks(tables)
        slowed.append(None)
        return f"SELECT * FROM ({asks(tables)}) AS f WHERE (SELECT pg_catalog.pg_sleep(20)) IS NOT NULL"

    def cancels() -> None:
        by = time.monotonic() + 20
        with psycopg.connect(world.dsn, autocommit=True) as con:
            while time.monotonic() < by and not cancelled:
                cancelled.extend(con.execute("SELECT pg_catalog.pg_cancel_backend(pid) FROM pg_catalog.pg_stat_activity "
                                             "WHERE usename = %s AND wait_event = 'PgSleep'", [world.reader]).fetchall())
                time.sleep(0.01)

    monkeypatch.setattr(pg_projection, "column_facts_statement", asked)
    canceller = threading.Thread(target=cancels, daemon=True)
    canceller.start()
    with pytest.raises(QueryCancelled):
        if prefix and sql.startswith("INSERT"):
            adapter.execute_write(sql.format(t=f"{prefix}t_case"), ["fa"], 25, before_send=lambda: sent.append(None))
        else:
            adapter.execute_arrow(sql.format(t=f"{prefix}t_case"), 25, before_send=lambda: sent.append(None))
    canceller.join(25)
    assert slowed and cancelled == [(True,)] and not sent and lock._owner is None and not lock._shared
    assert world.run("SELECT id, c::text FROM public.t_case") == [(1, "19.0000")]
    assert adapter.execute(f"SELECT c FROM {prefix}t_case") == [(Decimal(19),)]


@pytest.mark.parametrize("shape", ["single read-only", "federated read-only", "federated writable"])
def test_a_source_that_refuses_a_connection_while_the_new_record_is_compared_is_not_reached(worlds, monkeypatch, shape):
    """The statement was not sent, and may be sent again."""
    world = _world(worlds, MONEY)
    adapter, prefix = _attached(shape, world.as_reader)
    adapter.execute(f"SELECT c FROM {prefix}t_case")
    _change(world, MONEY.then)
    read_anew, sent, refused = duckdb_module._read_anew, [], []

    def refuses(*args) -> None:
        with psycopg.connect(world.dsn, autocommit=True) as con:
            con.execute(f"ALTER ROLE {world.reader} NOLOGIN")
            con.execute("SELECT pg_catalog.pg_terminate_backend(pid) FROM pg_catalog.pg_stat_activity WHERE usename = %s",
                        (world.reader,))
        refused.append(None)
        read_anew(*args)

    with monkeypatch.context() as patched:
        patched.setattr(duckdb_module, "_read_anew", refuses)
        with pytest.raises(SourceNotReached, match="was not sent"):
            adapter.execute_arrow(f"SELECT c FROM {prefix}t_case", 20, before_send=lambda: sent.append(None))
    assert refused and not sent
    with psycopg.connect(world.dsn, autocommit=True) as con:
        con.execute(f"ALTER ROLE {world.reader} LOGIN")
    assert adapter.execute(f"SELECT c FROM {prefix}t_case") == [(Decimal(19),)]


@pytest.mark.parametrize("shape", TWO_SHAPES)
def test_the_sources_statement_timeout_while_the_new_record_is_compared_ends_the_call_there(worlds, monkeypatch, shape):
    """As one does that had begun again, with nothing sent; and it is not waited for once more under the call's locks."""
    world = _world(worlds, MONEY)
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=1)
    adapter.execute(f"SELECT c FROM {prefix}t_case")
    _change(world, MONEY.then)
    lock, asks, slowed, sent = duckdb_module._catalogue_lock(adapter._con), pg_projection.column_facts_statement, [], []

    def asked(tables) -> str:
        assert not slowed, "asked again"
        if lock._owner is None:
            return asks(tables)
        slowed.append(None)
        return f"SELECT * FROM ({asks(tables)}) AS f WHERE (SELECT pg_catalog.pg_sleep(20)) IS NOT NULL"

    with monkeypatch.context() as patched:
        patched.setattr(pg_projection, "column_facts_statement", asked)
        with pytest.raises(NoConnectionInTime, match="was not sent; it may be sent again"):
            adapter.execute_arrow(f"SELECT c FROM {prefix}t_case", 25, before_send=lambda: sent.append(None))
    assert slowed and not sent and lock._owner is None and not lock._shared
    assert adapter.execute(f"SELECT c FROM {prefix}t_case") == [(Decimal(19),)]


# A type changed time and again: what it is made at the `i`th change, and what the column then holds.
AGAIN = {
    "an enum's label": (LABEL.kind, "'high'", MOOD, lambda i: (
        f"ALTER TYPE public.mood RENAME VALUE '{f'n_{i - 1}' if i else 'high'}' TO 'n_{i}'",), lambda i: f"n_{i}"),
    "a composite's field": (FIELDS.kind, FIELDS.values[0], PAIR, lambda i: (
        f"ALTER TYPE public.pair RENAME ATTRIBUTE {f'n_{i - 1}' if i else 'a'} TO n_{i}",), lambda i: {f"n_{i}": "is a", "b": "is b"}),
    "a numeric's digits": ("numeric(10, 2)", "19.99", "", lambda i: (
        f"ALTER TABLE public.t_case ALTER c TYPE numeric({12 + i % 7}, {3 + i % 5})",), lambda i: Decimal("19.99")),
}


@pytest.mark.parametrize("shape", TWO_SHAPES)
@pytest.mark.parametrize("name", list(AGAIN))
@pytest.mark.parametrize("times", [1, 2, None], ids=["once", "twice", "without end"])
def test_a_type_changed_again_once_its_record_is_read_and_before_the_call_has_its_locks_is_noticed(worlds, monkeypatch, times,
                                                                                                   name, shape):
    """The check under the locks finds DuckDB's record behind once more and the call goes round again: it answers by the last
    change, or, where they do not end, is answered at its limit as the source not answering, with nothing sent."""
    kind, value, made, then, holds = AGAIN[name]
    world = _world(worlds, Changed(kind, (value,), (), (), made))
    adapter, prefix = _attached(shape, world.as_reader)
    sql, changes, sent = f"SELECT c FROM {prefix}t_case", [], []
    adapter.execute(sql)
    lock, begin_again = duckdb_module._catalogue_lock(adapter._con), call_locks._Locks.begin_again

    def change() -> None:
        _change(world, then(len(changes)))
        changes.append(None)

    def and_changed(self, *more) -> None:
        before = lock.generation
        begin_again(self, *more)
        if lock.generation > before and (times is None or len(changes) <= times):
            change()

    monkeypatch.setattr(call_locks._Locks, "begin_again", and_changed)
    change()
    before, started = lock.generation, time.monotonic()
    if times is None:
        with pytest.raises(NoConnectionInTime, match="was not sent; it may be sent again"):
            adapter.execute_arrow(sql, 3, before_send=lambda: sent.append(None))
        assert not sent and len(changes) > 2 and time.monotonic() - started < 6
    else:
        rows = adapter.execute(sql, 20)
        assert rows == [(holds(times),)] and lock.generation - before == times + 1 == len(changes)
    assert lock._owner is None and not lock._shared


def test_an_enum_duckdb_takes_for_a_type_it_knows_is_known_by_its_type_whichever_column_is_read_first(worlds):
    world = worlds("CREATE TYPE public.date AS ENUM ('mine');\n" + "".join(
        f"CREATE TABLE public.t_{i} (c public.date, d public.date);\n" for i in range(2)))
    adapter, _ = _attached("single read-only", world.as_reader)
    adapter.execute("SELECT 1 FROM t_0")
    assert [_failing(adapter, f"SELECT {column} FROM t_{i}", duckdb.PermissionException, NOT_THE_SOURCES)
            for i in range(2) for column in "cd"] == [2, 0, 0, 0]
    assert len(duckdb_module._catalogue_lock(adapter._con).as_new) == 1


def test_a_record_of_no_enum_or_composite_is_refused_after_one_reading_and_never_known_as_new(monkeypatch):
    check = _Records("aaa", wrong=True, made=False)
    assert check.check(monkeypatch) == "refused" and check.readings == 1 and not check._lock.as_new
    check = _Records("abb")
    check.beside = (duckdb_module._Stale("column n", ("s",), "x", False),)  # only written, and refused all the same
    assert check.check(monkeypatch) == "refused" and check.readings == 1 and not check._lock.as_new


@pytest.mark.parametrize("shape", TWO_SHAPES)
def test_a_field_made_another_type_under_its_name_is_noticed_where_its_record_was_known(worlds, shape):
    """DuckDB records text for an inet field, and the column's own type, its fields' names and that record stay what they
    were as the field is made a composite's: only what the type is made of says that it changed."""
    world = worlds("CREATE TYPE public.amount AS (net integer, vat integer);\nCREATE TYPE public.other AS (no integer, f "
                   "inet);\nCREATE TABLE public.t_case (id integer, c public.other[]);\n"
                   "INSERT INTO public.t_case VALUES (1, ARRAY[ROW(7, '10.0.0.1')::public.other]);\n")
    adapter, prefix = _attached(shape, world.as_reader)
    sources = 1 if shape.startswith("single") else 2
    adapter.execute(f"SELECT id FROM {prefix}t_case")
    assert [_read(adapter, f"SELECT c[1].no FROM {prefix}t_case")[:2] for _ in range(2)
            ] == [([(7,)], 2 * sources), ([(7,)], 0)]
    _change(world, ("ALTER TYPE public.other DROP ATTRIBUTE f", "ALTER TYPE public.other ADD ATTRIBUTE f public.amount",
                    "UPDATE public.t_case SET c = ARRAY[ROW(7, ROW(100, 19))::public.other]"))
    now = [([{"no": 7, "f": {"net": 100, "vat": 19}}],)]
    assert [_read(adapter, f"SELECT c FROM {prefix}t_case")[:2] for _ in range(2)] == [(now, sources), (now, 0)]


# Types of two schemas that hold one another's: DuckDB reads the types of one schema after another's, so it records an
# invoice's field as text, its type not yet found, as long as a batch of the other schema holds an invoice.
INVOICES = (
    "CREATE SCHEMA billing;\nCREATE TYPE public.amount AS (net integer, vat integer);\n"
    "CREATE TYPE billing.entry AS (what text, amt public.amount);\n"
    "CREATE TYPE public.invoice AS (no integer, entry billing.entry);\n"
    "CREATE TYPE billing.batch AS (label text, inv public.invoice);\n"
    "CREATE TABLE public.t_case (id integer, c public.invoice[]);\n"
    "INSERT INTO public.t_case VALUES (1, ARRAY[ROW(7, ROW('is what', ROW(100, 19)))::public.invoice]);\n"
    "CREATE TABLE public.t_batches (id integer, c billing.batch[]);\n")
ENTRY = [({"what": "is what", "amt": {"net": 100, "vat": 19}},)]


@pytest.mark.parametrize("shape", TWO_SHAPES)
@pytest.mark.parametrize(("moved", "to"), [("billing.entry", "public"), ("public.invoice", "billing"),
                                           ("public.amount", "billing")])
def test_a_type_moved_to_another_schema_is_noticed_where_its_record_was_known(worlds, moved, to, shape):
    """A field's type, the column's own, and one a field's type holds: DuckDB finds the field's type once they are moved,
    which changes nothing else of them."""
    world = worlds(INVOICES)
    adapter, prefix = _attached(shape, world.as_reader)
    sources = 1 if shape.startswith("single") else 2
    adapter.execute(f"SELECT id FROM {prefix}t_case")
    assert [_read(adapter, f"SELECT c[1].no FROM {prefix}t_case")[:2] for _ in range(2)
            ] == [([(7,)], 2 * sources), ([(7,)], 0)]
    with psycopg.connect(world.as_maker, autocommit=True) as con:
        con.execute(f"ALTER TYPE {moved} SET SCHEMA {to}")
    assert world.run(f"SELECT to_regtype('{moved}'), to_regtype('{to}.{moved.partition('.')[2]}') IS NULL"
                     ) == [(None, False)]
    assert [_read(adapter, f"SELECT c[1].entry FROM {prefix}t_case")[:2] for _ in range(2)
            ] == [(ENTRY, sources), (ENTRY, 0)]


def test_what_is_known_of_one_sources_record_is_not_known_of_anothers(worlds):
    """A copy of a source holds its types under the same oids. The copy's record is the one of before it changed, and is
    the one known to be the first source's."""
    world = worlds(INVOICES)
    copy = f"{world.name}_copy"
    with psycopg.connect(world.server, autocommit=True) as admin:
        admin.execute(f"CREATE DATABASE {copy} TEMPLATE {world.name}")
    try:
        copied, copied_by_maker = (make_conninfo(dsn, dbname=copy) for dsn in (world.as_reader, world.as_maker))
        with psycopg.connect(copied_by_maker, autocommit=True) as con:
            con.execute("ALTER TABLE public.t_case RENAME TO t_copy")  # a read of either table asks its source alone
        adapter, _ = _attached("federated read-only", world.as_reader, copied)
        adapter.execute("SELECT id FROM fa.public.t_case")
        assert _read(adapter, "SELECT c[1].no FROM fa.public.t_case")[:2] == ([(7,)], 4)
        adapter.execute("SELECT id FROM fb.public.t_copy")  # DuckDB's record of the copy, made before the change
        assert len(duckdb_module._catalogue_lock(adapter._con).as_new) == 1
        with psycopg.connect(copied_by_maker, autocommit=True) as con:
            con.execute("DROP TABLE public.t_batches")
        assert _read(adapter, "SELECT c[1].entry FROM fb.public.t_copy")[:2] == (ENTRY, 2)  # once, each source
    finally:
        with psycopg.connect(world.server, autocommit=True) as admin:
            admin.execute(f"DROP DATABASE IF EXISTS {copy} WITH (FORCE)")


def test_what_is_known_of_a_type_takes_no_more_room_for_a_larger_one(worlds):
    world = worlds("".join(
        f"CREATE TYPE public.k_{n} AS ENUM ({', '.join(repr(f'label {i}') for i in range(n))});\nCREATE TYPE public.h_{n} "
        f"AS (e public.k_{n}, i inet);\nCREATE TABLE public.t_{n} (c public.h_{n}[]);\n" for n in (1, 3000)))
    adapter, _ = _attached("single read-only", world.as_reader)
    assert [_read(adapter, f"SELECT c FROM t_{n}")[1] for n in (1, 1, 3000, 3000)][1::2] == [0, 0]
    assert [len(pair) for pair in duckdb_module._catalogue_lock(adapter._con).as_new] == [32, 32]


def test_what_is_known_as_new_is_forgotten_whole_at_its_bound_and_then_costs_its_readings_again(worlds, monkeypatch):
    monkeypatch.setattr(duckdb_module, "_MOST_REMEMBERED", 2)
    world = worlds("".join(f"CREATE TYPE public.v_{i} AS (no integer, v int2vector);\nCREATE TABLE public.t_{i} "
                           f"(c public.v_{i}[]); INSERT INTO public.t_{i} VALUES (ARRAY[ROW({i}, '1')::public.v_{i}]);\n"
                           for i in range(3)))
    adapter, _ = _attached("single read-only", world.as_reader)
    adapter.execute("SELECT 1 FROM t_0")
    counts = []
    for i in (0, 1, 0, 1, 2, 2, 0):  # the third type forgets the first two
        rows, read_again, _ = _read(adapter, f"SELECT c[1].no FROM t_{i}")
        assert rows == [(i,)]
        counts.append(read_again)
    assert counts == [2, 2, 0, 0, 2, 0, 2]


@pytest.mark.parametrize("shape", SHAPES)
def test_what_a_type_is_made_of_is_asked_only_for_a_read_of_an_enum_or_a_composite(worlds, shape):
    """The check asks a source one thing of a read, and a second where it reads a column of an enum or a composite: of
    all of them at once, and of none a statement names and does not read."""
    world = _world(worlds, DIGITS, MOOD + PAIR + "CREATE TABLE public.t_kinds (id integer, m public.mood, ms "
                   "public.mood[], p public.pair, n numeric(10, 2), t text, j jsonb);\n")
    adapter, prefix = _attached(shape, world.as_reader)
    kinds = f"{prefix}t_kinds"
    adapter.execute(f"SELECT * FROM {kinds}")
    for sql, asked in ((f"SELECT c FROM {prefix}t_case", 1), (f"SELECT id, n, t, j FROM {kinds}", 1),
                       (f"SELECT count(*) FROM {kinds}", 0), (f"SELECT m FROM {kinds}", 2),
                       (f"SELECT * FROM {kinds}", 2),
                       (f"SELECT a.m, b.p, c FROM {kinds} a, {kinds} b, {prefix}t_case", 2)):
        sources = 1 if shape.startswith("single") else 2  # a federation's plan names no catalog, so each is asked
        assert _read(adapter, sql)[1:] == (0, asked * sources), sql
    # each under a bound of its own, what is left of the call's time, lifted right after it
    sent = _statements(_sent(adapter._con, lambda: adapter.execute(f"SELECT m FROM {kinds}", timeout_s=20)))
    own = [statement for statement in sent if _checks_own(statement)]
    asks = [i for i, statement in enumerate(own) if _asks_of_columns(statement)]
    # and before them the source's own wait for a lock, given back, and the call's locks, with the first one's bound
    assert len(asks) == 2 * sources and len(own) == 3 * len(asks) + sources, sent
    assert sum(_LEFT.search(statement) is not None for statement in own) == len(asks), sent
    for i in asks:
        assert own[i + 1] == pg_projection.TIME_LIMIT_RESTORED, sent


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("case", [LABEL, FIELDS], ids=["an enum", "a composite"])
def test_what_a_type_is_made_of_is_asked_once_the_table_is_locked_and_on_that_connection(worlds, monkeypatch, case, shape):
    """Asked where the connection that asks holds no lock on the table, it would answer nothing here, and the record would be
    taken for another than the source's."""
    world, made_of = _world(worlds, case), pg_projection.made_of_statement
    adapter, prefix = _attached(shape, world.as_reader)
    # Of a federation, both: a source the statement does not name is asked of its table of the name, and not locked.
    sql = "SELECT a.c, b.c FROM fa.public.t_case a, fb.public.t_case b" if prefix else "SELECT c FROM t_case"
    rows = adapter.execute(sql)
    monkeypatch.setattr(pg_projection, "made_of_statement", lambda types: (
        f"SELECT * FROM ({made_of(types)}) AS m WHERE EXISTS (SELECT 1 FROM pg_catalog.pg_locks AS l WHERE l.granted AND "
        "l.pid = pg_catalog.pg_backend_pid() AND l.relation = CAST('public.t_case' AS pg_catalog.regclass))"))
    assert len(rows) == 1 and _read(adapter, sql)[:2] == (rows, 0)


def test_a_column_the_reader_may_not_read_is_refused_by_the_source_and_the_others_are_read(worlds):
    world = _world(worlds, LABEL, "CREATE TABLE public.t_part (id integer, m public.mood, n numeric(10, 2));\n"
                   "INSERT INTO public.t_part VALUES (1, 'high', 1.5);\n")
    with psycopg.connect(world.as_maker, autocommit=True) as con:
        con.execute(f"REVOKE ALL ON public.t_part FROM {world.reader}; "
                    f"GRANT SELECT (id, n) ON public.t_part TO {world.reader}")
    adapter, _ = _attached("single read-only", world.as_reader)
    for _ in range(2):
        with pytest.raises(duckdb.Error, match="permission denied"):
            adapter.execute("SELECT m FROM t_part")
        assert _read(adapter, "SELECT id, n FROM t_part") == ([(1, Decimal("1.50"))], 0, 1)


def test_the_ci_job_with_a_postgresql_server_runs_this_module():
    workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "postgres-keys.yml"
    runs = [line.split() for line in workflow.read_text().splitlines() if line.lstrip().startswith("- run:")]
    assert any(f"tests/{Path(__file__).name}" in run for run in runs), runs


def test_a_column_a_table_and_a_type_named_oddly_are_compared_as_any_other(worlds):
    kind, table, column = '"a ""type"""', '"a ""table"""', '"a ""column"""'
    world = worlds(f"CREATE TYPE public.{kind} AS ENUM ('it''s');\n"
                   f"CREATE TABLE public.{table} (id integer, {column} public.{kind});\n"
                   f"INSERT INTO public.{table} VALUES (1, 'it''s');\n")
    adapter, _ = _attached("single read-only", world.as_reader)
    sql = f"SELECT {column} FROM {table}"
    assert adapter.execute(sql) == [("it's",)]
    with psycopg.connect(world.as_maker, autocommit=True) as con:
        con.execute(f"ALTER TYPE public.{kind} RENAME VALUE 'it''s' TO 'its, \"own\"'")
    assert _read(adapter, sql)[:2] == ([('its, "own"',)], 1)

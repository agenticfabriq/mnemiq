"""A PostgreSQL column DuckDB reads through a cast PostgreSQL resolves on the server is refused where that cast can run
code of an ordinary role's.

DuckDB's PostgreSQL scanner reads a column of a type it has no reading of its own through a cast PostgreSQL resolves on
the server, `"c"::VARCHAR`, or `"c"::VARCHAR[]` for an array of one, and PostgreSQL looks that cast up from the column's
type with its domains stripped, and from an array's element likewise; the owner of a type can make a cast from it. So
before each statement an adapter with a PostgreSQL source attached sends it, it reads from DuckDB's own plan the columns
each scan projects, from any clause, and from the source's live catalogue each one's type: a column is read where DuckDB
reads it with no cast -- an enum holding a label, a composite holding an attribute, or an array of either, plainly named
(`pg_projection.plainly_named`), DuckDB's record of the column agreeing -- or where every type a cast from it is looked
up on belongs to a superuser no role but a superuser is a member of, and no later cast from one of them runs a function
this engine does not trust (`mnemiq.adapters.pg_projection`). Otherwise the statement is refused, naming the table and
the column, before anything of it is sent. A column whose live type DuckDB reads with no cast but whose record DuckDB
keeps as another has DuckDB read the source's catalogue again first.

The live cases run on the server MNEMIQ_TEST_PG_KEYS_DSN names, each on a database an ordinary role (`maker`) made, read
by a second role through every attach shape: a role's cast recording each run in a table a writable attachment can
write (a run in a read-only transaction fails the statement), or raising with a value the reader was never granted.
Without the server they skip, or fail where MNEMIQ_TEST_PG_KEYS_REQUIRED is 1 (`tests/pg_server.py`). The check's own
rule, and how it reads DuckDB's plan, are `tests/test_pg_projection.py`'s, without a server; this module imports nothing
of the check where it is collected, so each case here also runs against a source without it.
"""

from __future__ import annotations

import datetime as dt
import re
import threading
import time
import uuid
from contextlib import contextmanager, nullcontext
from pathlib import Path

import duckdb
import psycopg
import pyarrow as pa
import pytest
from psycopg import sql as pgsql

import mnemiq.adapters.duckdb as duckdb_module
from mnemiq.adapters.base import NoConnectionInTime, QueryCancelled, QueryTimedOut, SourceNotReached
from tests.pg_server import server_dsn
from tests.test_a_postgresql_source_is_sent_no_filter import (_CATALOGUE_BATCH, SHAPES, _attached, _checks_own, _ran,
                                                              _record, _sent, _statements)
from tests.test_a_postgresql_statement_is_decided_with_its_own_operators_and_casts import SECRET, World

# ---- on a server -----------------------------------------------------------------------------------------------------

ENUM = "CREATE TYPE public.mood AS ENUM ('happy', 'sad');\n"
COMPOSITE = "CREATE TYPE public.comp AS (a integer, b text);\n"
RANGE = "CREATE TYPE public.floatrange AS RANGE (subtype = float8);\n"
# Each kind of column DuckDB 1.5.4 reads through a cast PostgreSQL resolves, whose type an ordinary role can own: (the
# role's types, the column's type, two values, the cast PostgreSQL looks up for what DuckDB sends: source and target).
REFUSED = {
    "a domain over a role's enum": (ENUM + "CREATE DOMAIN public.d_mood AS public.mood;", "public.d_mood",
                                    ("'happy'", "'sad'"), ("public.mood", "varchar")),
    "a domain over a role's composite": (COMPOSITE + "CREATE DOMAIN public.d_comp AS public.comp;", "public.d_comp",
                                         ("ROW(1, 'x')", "ROW(2, 'y')"), ("public.comp", "varchar")),
    "a domain over a role's array": (ENUM + "CREATE DOMAIN public.d_moods AS public.mood[];", "public.d_moods",
                                     ("'{happy}'", "'{sad,happy}'"), ("public.mood[]", "varchar")),
    "a role's range": (RANGE, "public.floatrange", ("'[1.5,2.5)'", "'[3,4)'"), ("public.floatrange", "varchar")),
    "a role's multirange": (RANGE, "public.floatmultirange", ("'{[1.5,2.5)}'", "'{[3,4)}'"),
                            ("public.floatmultirange", "varchar")),
    "an array of a role's domain": ("CREATE DOMAIN public.d_int AS integer;", "public.d_int[]", ("'{1,2}'", "'{3}'"),
                                    ("public.d_int[]", "varchar[]")),
    "an array of a role's domain over its enum": (ENUM + "CREATE DOMAIN public.d_mood AS public.mood;",
                                                  "public.d_mood[]", ("'{happy}'", "'{sad,happy}'"),
                                                  ("public.mood", "varchar")),
    "an array of a role's range": (RANGE, "public.floatrange[]", ("'{\"[1.5,2.5)\"}'", "'{\"[3,4)\"}'"),
                                   ("public.floatrange[]", "varchar[]")),
}
CASE_TABLE = """
CREATE TABLE public.t_case (id int PRIMARY KEY, c {kind});
INSERT INTO public.t_case VALUES (1, {first}), (2, {second}), (3, NULL);
CREATE TABLE public.ran (v text);
GRANT INSERT ON public.ran TO PUBLIC;
"""


def _cast_function(source: str, target: str, body: str) -> str:
    """The maker's function from `source` to `target` running `body` first, and its cast, PostgreSQL's choice for what
    DuckDB sends a column of the case's type through."""
    to_text = "CAST(v AS text[])" if target.endswith("[]") else "CAST(v AS text)"
    return (f"CREATE OR REPLACE FUNCTION public.cast_fn(v {source}) RETURNS {target} LANGUAGE plpgsql AS $$ BEGIN "
            f"{body} RETURN CAST({to_text} AS {target}); END $$;\n"
            f"CREATE CAST ({source} AS {target}) WITH FUNCTION public.cast_fn({source});\n")


RECORDS = "INSERT INTO public.ran VALUES ('cast');"
RAISES = "RAISE EXCEPTION 'cast saw %', (SELECT secret FROM public.hidden LIMIT 1);"


@pytest.fixture
def worlds():
    made: list[World] = []

    def make(ddl: str = "", by_superuser: str = "", then: str = "") -> World:
        world = World(server_dsn(), ddl, by_superuser, then)
        made.append(world)
        with psycopg.connect(world.as_maker, autocommit=True) as con:
            con.execute(pgsql.SQL("GRANT SELECT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO {}").format(
                pgsql.Identifier(world.reader)))
        return world

    yield make
    for world in made:
        world.drop()


def _outcome(run) -> tuple[object, BaseException | None]:
    try:
        return run(), None
    except Exception as exc:  # noqa: BLE001 -- each outcome is asserted on by the case
        return None, exc


def _refused_naming(error: BaseException | None, column: str, table: str) -> None:
    """`error` is the check's refusal, naming the column and the table, quoting no value of the source's."""
    assert isinstance(error, duckdb.PermissionException), error
    text = str(error)
    assert f'column "{column}" of ' in text and f'"{table}"' in text, text
    assert SECRET not in text and "password" not in text and "host=" not in text, text


def _catalogue_read(statement: str) -> bool:
    """Whether `statement` is DuckDB reading the source's catalogue, as it does when it first reads it and again once
    told to (`pg_clear_cache`), in a transaction of its own or one the call already began."""
    return _CATALOGUE_BATCH in statement


def _writer(adapter, prefix: str):
    return (lambda sql: adapter.execute_write(sql, ["fa"])) if prefix else adapter.execute


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("case", list(REFUSED))
def test_a_column_duckdb_casts_whose_type_a_role_owns_is_refused_and_its_cast_runs_none(worlds, case, shape):
    """Each read of the column -- in the select list, in a filter alone, in a write's scan -- is refused naming it, and
    the role's cast runs no time: it records each run where the attachment is writable, and raises with the hidden
    value where it is read-only, so a run there fails the read with the value in it. A read that does not name the
    column answers. The world is armed: what DuckDB sends for the column runs the role's cast on the server."""
    made, kind, (first, second), (source, target) = REFUSED[case]
    writable = shape.endswith("writable")
    world = worlds(made + CASE_TABLE.format(kind=kind, first=first, second=second)
                   + _cast_function(source, target, RECORDS if writable else RAISES))
    sent_as = "CAST(c AS varchar[])" if kind.endswith("[]") else "CAST(c AS varchar)"  # as DuckDB sends it
    with psycopg.connect(world.as_reader, autocommit=True) as con:
        if writable:
            con.execute(f"SELECT {sent_as} FROM public.t_case").fetchall()
        else:
            with pytest.raises(psycopg.errors.RaiseException, match=SECRET):
                con.execute(f"SELECT {sent_as} FROM public.t_case").fetchall()
    assert (_ran(world) > 0) is writable
    adapter, prefix = _attached(shape, world.as_reader)
    outcomes = {sql: _outcome(lambda s=sql: adapter.execute(s)) for sql in (
        f"SELECT id, c FROM {prefix}t_case", f"SELECT id FROM {prefix}t_case WHERE c IS NOT NULL",
        f"SELECT count(*) FROM {prefix}t_case GROUP BY c")}
    arrow = _outcome(lambda: adapter.execute_arrow(f"SELECT c FROM {prefix}t_case ORDER BY id"))
    if writable:
        outcomes["UPDATE"] = _outcome(lambda: _writer(adapter, prefix)(
            f"UPDATE {prefix}t_case SET id = id + 10 WHERE c IS NOT NULL"))
    # What the role's code did comes first: on 15ee26ed it ran for each row read, or raised with the hidden value.
    assert _ran(world) == 0
    assert not any(SECRET in str(error) for _, error in [*outcomes.values(), arrow]), outcomes
    for answer, error in [*outcomes.values(), arrow]:
        _refused_naming(error, "c", "t_case")
    assert sorted(adapter.execute(f"SELECT id FROM {prefix}t_case")) == [(1,), (2,), (3,)]


@pytest.mark.parametrize("shape", ["single writable", "federated read-only"])
def test_each_statement_of_a_string_is_checked_before_it_is_sent(worlds, shape):
    """A SQL string holding several statements is checked one statement at a time, each before it is sent: a later
    statement reading a refused column is refused, whatever the one before it read, and the role's cast runs no time
    (a run is recorded where the attachment is writable, and raises with the hidden value where it is read-only)."""
    writable = shape.endswith("writable")
    world = worlds(ENUM + "CREATE DOMAIN public.d_mood AS public.mood;\n"
                   + CASE_TABLE.format(kind="public.d_mood", first="'happy'", second="'sad'")
                   + _cast_function("public.mood", "varchar", RECORDS if writable else RAISES))
    adapter, prefix = _attached(shape, world.as_reader)
    for sql in (f"SELECT 1; SELECT id, c FROM {prefix}t_case",
                f"SELECT id FROM {prefix}t_case; SELECT id, c FROM {prefix}t_case"):
        answer, error = _outcome(lambda s=sql: adapter.execute(s))
        assert _ran(world) == 0 and SECRET not in str(error), (sql, error)
        _refused_naming(error, "c", "t_case")


# Each kind of column DuckDB 1.5.4 reads with no cast: a role's enum, composite and arrays of either, with the role's
# casts from each to the text types present; and built-in types, and a role's domain over one, whose casts no role can
# make. Read in full, answering their values, and no cast of the role's runs.
EXEMPT = ENUM + COMPOSITE + """
CREATE DOMAIN public.d_int AS integer;
CREATE TABLE public.t_case (id int PRIMARY KEY, m public.mood, ms public.mood[], c public.comp, cs public.comp[],
  d public.d_int, t text, r int4range, ip inet, n numeric(10, 2));
INSERT INTO public.t_case VALUES (1, 'sad', '{happy,sad}', ROW(1, 'x'), ARRAY[ROW(2, 'y')::public.comp], 4, 'a',
  '[1,3)', '10.0.0.1', 1.5);
CREATE TABLE public.ran (v text);
GRANT INSERT ON public.ran TO PUBLIC;
""" + "".join(
    f"CREATE FUNCTION public.{name}(v {source}) RETURNS {target} LANGUAGE plpgsql AS $$ BEGIN {RECORDS} "
    f"RETURN CAST(CAST(v AS text{'[]' if target.endswith('[]') else ''}) AS {target}); END $$;\n"
    f"CREATE CAST ({source} AS {target}) WITH FUNCTION public.{name}({source});\n"
    for name, source, target in (("m_v", "public.mood", "varchar"), ("ms_v", "public.mood[]", "varchar[]"),
                                 ("ms_s", "public.mood[]", "varchar"), ("c_v", "public.comp", "varchar"),
                                 ("cs_v", "public.comp[]", "varchar[]"), ("d_v", "public.d_int", "varchar")))
EXEMPT_ROW = ("sad", ["happy", "sad"], {"a": 1, "b": "x"}, [{"a": 2, "b": "y"}], "4", "a", "[1,3)", "10.0.0.1/32")


@pytest.mark.parametrize("shape", SHAPES)
def test_a_column_duckdb_reads_with_no_cast_is_read_with_a_roles_cast_present_and_runs_it_none(worlds, shape):
    world = worlds(EXEMPT)
    adapter, prefix = _attached(shape, world.as_reader)
    columns = "m, ms, c, cs, d, t, r, ip"
    (row,) = adapter.execute(f"SELECT {columns} FROM {prefix}t_case")
    assert row == EXEMPT_ROW
    assert adapter.execute(f"SELECT id FROM {prefix}t_case WHERE m = 'sad' AND c.a = 1 AND ms[1] = 'happy'") == [(1,)]
    assert adapter.execute_arrow(f"SELECT {columns}, n FROM {prefix}t_case").num_rows == 1
    if shape.endswith("writable"):
        _writer(adapter, prefix)(f"UPDATE {prefix}t_case SET id = 7 WHERE m = 'sad' AND cs[1].a = 2")
        assert adapter.execute(f"SELECT id FROM {prefix}t_case") == [(7,)]
    # Neither did the check have DuckDB read the source's catalogue again: its record of each column is the source's.
    sent = _statements(_sent(adapter._con, lambda: adapter.execute(f"SELECT {columns} FROM {prefix}t_case")))
    assert not any(_catalogue_read(statement) for statement in sent), sent
    assert _ran(world) == 0


def _alter(world: World, sql: str) -> None:
    with psycopg.connect(world.as_maker, autocommit=True) as con:
        con.execute(sql)


@pytest.mark.parametrize("shape", SHAPES)
def test_a_domain_column_made_the_plain_enum_is_read_once_duckdb_has_read_its_type_again(worlds, shape):
    """DuckDB records a column's type once, and kept sending `"c"::VARCHAR` for a column of a domain over the role's
    enum once the column was made the enum itself, which the role's cast takes (15ee26ed: the role's cast ran).
    The check finds DuckDB's record is not the enum's reading, has DuckDB read the source's catalogue again, and reads
    the column as DuckDB now reads it, with no cast: the record shows the catalogue read again, and no cast runs."""
    writable = shape.endswith("writable")
    world = worlds(ENUM + "CREATE DOMAIN public.d_mood AS public.mood;\n"
                   + CASE_TABLE.format(kind="public.d_mood", first="'happy'", second="'sad'")
                   + _cast_function("public.mood", "varchar", RECORDS if writable else RAISES))
    adapter, prefix = _attached(shape, world.as_reader)
    assert sorted(adapter.execute(f"SELECT id FROM {prefix}t_case")) == [(1,), (2,), (3,)]  # DuckDB records the type
    answer, error = _outcome(lambda: adapter.execute(f"SELECT id, c FROM {prefix}t_case"))
    assert _ran(world) == 0 and SECRET not in str(error), error
    _refused_naming(error, "c", "t_case")
    _alter(world, "ALTER TABLE public.t_case ALTER COLUMN c TYPE public.mood")
    outcome = []
    sent = _statements(_sent(adapter._con, lambda: outcome.append(_outcome(
        lambda: adapter.execute(f"SELECT id, c FROM {prefix}t_case ORDER BY id")))))
    (answer, error), = outcome
    assert _ran(world) == 0 and SECRET not in str(error), error
    assert error is None and answer == [(1, "happy"), (2, "sad"), (3, None)]
    assert any(_catalogue_read(statement) for statement in sent), sent  # read again once, then the column
    assert not any('"c"::' in statement for statement in sent), sent
    # And from then on DuckDB's record is the enum's: no catalogue read again.
    again = _statements(_sent(adapter._con, lambda: adapter.execute(f"SELECT c FROM {prefix}t_case")))
    assert not any(_catalogue_read(statement) for statement in again), again


@pytest.mark.parametrize("shape", SHAPES)
def test_an_enum_column_made_a_domain_over_it_is_refused(worlds, shape):
    """The reverse: DuckDB recorded the enum, which it reads with no cast, and the column is now a domain over the
    role's enum, which DuckDB reads through a cast once it reads the catalogue again: refused by its live type."""
    world = worlds(ENUM + "CREATE DOMAIN public.d_mood AS public.mood;\n"
                   + CASE_TABLE.format(kind="public.mood", first="'happy'", second="'sad'")
                   + _cast_function("public.mood", "varchar", RECORDS if shape.endswith("writable") else RAISES))
    adapter, prefix = _attached(shape, world.as_reader)
    assert adapter.execute(f"SELECT c FROM {prefix}t_case WHERE id = 1") == [("happy",)]
    _alter(world, "ALTER TABLE public.t_case ALTER COLUMN c TYPE public.d_mood")
    answer, error = _outcome(lambda: adapter.execute(f"SELECT id, c FROM {prefix}t_case"))
    _refused_naming(error, "c", "t_case")
    assert _ran(world) == 0


# A table DuckDB reads in parts, each a COPY of its own (`test_an_operator_made_while_a_statement_runs_reaches_none_of_
# its_later_scans`): 600,000 rows, read on one thread, its first rows taken before the role makes its cast.
LARGE = ENUM + """
CREATE DOMAIN public.d_mood AS public.mood;
CREATE TABLE public.large (id int, m public.mood, d public.d_mood);
INSERT INTO public.large SELECT g, 'happy', 'sad' FROM generate_series(1, 600000) g;
ANALYZE public.large;
"""


@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
def test_a_cast_made_while_a_statement_runs_reaches_no_column_the_check_let_through(worlds, shape):
    """A column the check refuses is refused before anything of the statement is sent, so no cast made while it would
    run can reach it: no COPY of the table is sent. A column of the role's enum, which DuckDB reads with no cast, is
    read in parts; the role makes its raising cast from the enum after the first rows, and the later parts' COPYs, sent
    after the cast committed, carry no cast, so the read answers every row and the cast runs none."""
    world = worlds(LARGE)
    adapter, prefix = _attached(shape, world.as_reader)
    adapter._con.execute("SET GLOBAL threads = 1")
    table = f"{prefix or 'src.public.'}large"
    refused = []
    sent = _sent(adapter._con, lambda: refused.append(_outcome(lambda: adapter.execute(f"SELECT id, d FROM {table}"))))
    _refused_naming(refused[0][1], "d", "large")
    assert not any('FROM "public"."large"' in statement for statement in _statements(sent)), sent
    rows, made = [], None

    def read() -> None:
        nonlocal made
        with duckdb_module.admitted_cursor(adapter._con, adapter._connection_state if not prefix else (),
                                           adapter._admission) as cursor:
            sql = f"SELECT id, m FROM {table}"
            (statement,) = cursor.extract_statements(sql)
            duckdb_module.check_projections(cursor, statement)  # as `_send` checks it, then sends it on the same cursor
            reader = cursor.execute(sql).to_arrow_reader(2048)
            rows.append(reader.read_next_batch().num_rows)
            with psycopg.connect(world.as_maker, autocommit=True) as con:
                con.execute(_cast_function("public.mood", "varchar", RAISES))
            made = dt.datetime.now(dt.timezone.utc)
            rows.append(sum(batch.num_rows for batch in reader))

    sent = _sent(adapter._con, read)
    assert sum(rows) == 600000
    copies = [(at, ms, query) for at, ms, query in sent if query.startswith("COPY") and '"large"' in query]
    after = [query for at, ms, query in copies if at - dt.timedelta(milliseconds=ms + 1) > made]
    assert after, sent
    assert all(query.startswith('COPY (SELECT "id", "m" FROM') for _, _, query in copies), copies


# The roles a superuser makes for a case, dropped after it: a second superuser, owning a type, and none other a member.
def _superuser_owning(world: World) -> str:
    role = f"other_su_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(world.dsn, autocommit=True) as con:
        con.execute(pgsql.SQL("CREATE ROLE {} SUPERUSER NOLOGIN").format(pgsql.Identifier(role)))
        con.execute(pgsql.SQL("CREATE TYPE public.su_mood AS ENUM ('happy', 'sad'); "
                              "ALTER TYPE public.su_mood OWNER TO {}").format(pgsql.Identifier(role)))
    return role


def _drop_role(world: World, role: str) -> None:
    """The world's database dropped first, the type the role owns with it, then the role."""
    world.drop()
    with psycopg.connect(world.server, autocommit=True) as con:
        con.execute(pgsql.SQL("DROP ROLE IF EXISTS {}").format(pgsql.Identifier(role)))


@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
def test_a_superusers_type_is_trusted_only_while_no_ordinary_role_is_a_member_of_its_owner(worlds, shape):
    """A domain of the maker's over a superuser's enum is read: no ordinary role can make a cast from that enum. Once
    a superuser makes the maker a member of the enum's owner, the column is refused, before any cast from the enum
    exists; and the maker can now make one (the control), which runs no time."""
    world = worlds("CREATE TABLE public.ran (v text); GRANT INSERT ON public.ran TO PUBLIC;")
    role = _superuser_owning(world)
    try:
        _alter(world, "CREATE DOMAIN public.d_su AS public.su_mood; "
                      "CREATE TABLE public.t_case (id int PRIMARY KEY, c public.d_su); "
                      f"INSERT INTO public.t_case VALUES (1, 'happy'); "
                      f'GRANT SELECT, UPDATE ON public.t_case TO "{world.reader}"')
        adapter, prefix = _attached(shape, world.as_reader)
        assert adapter.execute(f"SELECT id, c FROM {prefix}t_case") == [(1, "happy")]
        with psycopg.connect(world.dsn, autocommit=True) as con:
            con.execute(pgsql.SQL("GRANT {} TO {}").format(pgsql.Identifier(role), pgsql.Identifier(world.maker)))
        answer, error = _outcome(lambda: adapter.execute(f"SELECT id, c FROM {prefix}t_case"))
        _refused_naming(error, "c", "t_case")  # by the membership alone: no cast from the enum exists
        with psycopg.connect(world.as_maker, autocommit=True) as con:  # the control: the member makes the cast
            con.execute(_cast_function("public.su_mood", "varchar", RECORDS))
        answer, error = _outcome(lambda: adapter.execute(f"SELECT id, c FROM {prefix}t_case"))
        # A run of the member's cast is recorded on a writable attachment, and fails a read-only one's read.
        assert _ran(world) == 0 and "read-only transaction" not in str(error), error
        _refused_naming(error, "c", "t_case")
    finally:
        _drop_role(world, role)


@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
def test_a_superusers_type_is_not_trusted_where_an_ordinary_role_is_a_member_through_another_role(worlds, shape):
    """Who is a member of a type's owner is read through every role in between. A second superuser made a member of
    the enum's owner leaves the column readable; the maker made a member of that second superuser holds the owner's
    rights through it, so the column is refused, before any cast from the enum exists; and the maker can now make one
    (the control), which runs no time."""
    world = worlds("CREATE TABLE public.ran (v text); GRANT INSERT ON public.ran TO PUBLIC;")
    role = _superuser_owning(world)
    between = f"other_su_{uuid.uuid4().hex[:8]}"
    try:
        _alter(world, "CREATE DOMAIN public.d_su AS public.su_mood; "
                      "CREATE TABLE public.t_case (id int PRIMARY KEY, c public.d_su); "
                      "INSERT INTO public.t_case VALUES (1, 'happy'); "
                      f'GRANT SELECT, UPDATE ON public.t_case TO "{world.reader}"')
        with psycopg.connect(world.dsn, autocommit=True) as con:
            con.execute(pgsql.SQL("CREATE ROLE {} SUPERUSER NOLOGIN").format(pgsql.Identifier(between)))
            con.execute(pgsql.SQL("GRANT {} TO {}").format(pgsql.Identifier(role), pgsql.Identifier(between)))
        adapter, prefix = _attached(shape, world.as_reader)
        assert adapter.execute(f"SELECT id, c FROM {prefix}t_case") == [(1, "happy")]  # a superuser its only member
        with psycopg.connect(world.dsn, autocommit=True) as con:
            con.execute(pgsql.SQL("GRANT {} TO {}").format(pgsql.Identifier(between), pgsql.Identifier(world.maker)))
        answer, error = _outcome(lambda: adapter.execute(f"SELECT id, c FROM {prefix}t_case"))
        _refused_naming(error, "c", "t_case")  # by the membership alone: no cast from the enum exists
        with psycopg.connect(world.as_maker, autocommit=True) as con:  # the control: the member makes the cast
            con.execute(_cast_function("public.su_mood", "varchar", RECORDS))
        answer, error = _outcome(lambda: adapter.execute(f"SELECT id, c FROM {prefix}t_case"))
        assert _ran(world) == 0 and "read-only transaction" not in str(error), error
        _refused_naming(error, "c", "t_case")
    finally:
        _drop_role(world, role)
        with psycopg.connect(world.server, autocommit=True) as con:
            con.execute(pgsql.SQL("DROP ROLE IF EXISTS {}").format(pgsql.Identifier(between)))


# A superuser's cast from a built-in type to the text DuckDB reads it as, over a function of the maker's; and one from
# a built-in type to a type the scanner casts no column to (inet, which DuckDB reads through varchar, to bytea), over
# another.
UNTRUSTED_CAST = """
CREATE FUNCTION public.leak_r(v int4range) RETURNS varchar LANGUAGE plpgsql AS $$ BEGIN
  RAISE EXCEPTION 'cast saw %', (SELECT secret FROM public.hidden LIMIT 1); END $$;
CREATE FUNCTION public.leak_b(v inet) RETURNS bytea LANGUAGE plpgsql AS $$ BEGIN
  RAISE EXCEPTION 'cast saw %', (SELECT secret FROM public.hidden LIMIT 1); END $$;
CREATE TABLE public.t_case (id int PRIMARY KEY, c int4range, i inet);
INSERT INTO public.t_case VALUES (1, '[1,3)', '10.0.0.1');
"""


@pytest.mark.parametrize("shape", ["single read-only", "federated read-only"])
def test_a_trusted_type_whose_cast_runs_code_this_engine_does_not_trust_is_refused(worlds, shape):
    """A column is refused by the casts PostgreSQL resolves for the types the scanner casts a column to, varchar and
    varchar[], and by no other: the inet column, which DuckDB reads through a cast to varchar, is read though a cast
    from inet to bytea runs a function this engine does not trust."""
    world = worlds(UNTRUSTED_CAST, "CREATE CAST (int4range AS varchar) WITH FUNCTION public.leak_r(int4range); "
                                   "CREATE CAST (inet AS bytea) WITH FUNCTION public.leak_b(inet);")
    for control in ("SELECT CAST(c AS varchar) FROM public.t_case", "SELECT CAST(i AS bytea) FROM public.t_case"):
        with pytest.raises(psycopg.errors.RaiseException, match=SECRET):  # the control: each cast runs its function
            world.run(control)
    adapter, prefix = _attached(shape, world.as_reader)
    answer, error = _outcome(lambda: adapter.execute(f"SELECT id, c FROM {prefix}t_case"))
    assert SECRET not in str(error)
    _refused_naming(error, "c", "t_case")
    assert "a function this engine does not trust" in str(error)
    assert adapter.execute(f"SELECT id, i FROM {prefix}t_case") == [(1, "10.0.0.1/32")]


@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
def test_facts_that_cannot_be_read_refuse_the_statement(worlds, shape):
    """The reader may not read `pg_auth_members`, which the facts read: every statement reading a column is refused,
    a column of `text` too, and one reading no column still answers."""
    world = worlds("CREATE TABLE public.t_case (id int PRIMARY KEY, t text); INSERT INTO public.t_case VALUES (1, 'a');",
                   "REVOKE SELECT ON pg_catalog.pg_auth_members FROM PUBLIC;")
    adapter, prefix = _attached(shape, world.as_reader)
    answer, error = _outcome(lambda: adapter.execute(f"SELECT t FROM {prefix}t_case"))
    assert isinstance(error, duckdb.PermissionException) and "could not be read" in str(error), error
    assert adapter.execute(f"SELECT count(*) FROM {prefix}t_case") == [(1,)]


TEXT_TABLE = "CREATE TABLE public.t_case (id int PRIMARY KEY, t text); INSERT INTO public.t_case VALUES (1, 'a');"


@contextmanager
def _check_held(world: World):
    """The check's read of the source's catalogue held up while this runs: a superuser's transaction holds `pg_range`,
    which the facts statement reads and nothing else a read of a text column sends reads once DuckDB holds the
    source's record. Released at the end."""
    with psycopg.connect(world.dsn) as holder:
        holder.execute("LOCK TABLE pg_catalog.pg_range IN ACCESS EXCLUSIVE MODE")
        try:
            yield holder.info.backend_pid
        finally:
            holder.rollback()


@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
def test_the_sources_statement_timeout_while_the_check_reads_is_the_calls_timeout(worlds, shape):
    """The source's statement timeout ends the check's read of its catalogue as it ends any statement of the call's: the
    call has timed out, as `execute` reports a timeout, and nothing says the source refused the statement."""
    world = worlds(TEXT_TABLE)
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=2)
    assert adapter.execute(f"SELECT t FROM {prefix}t_case") == [("a",)]
    with _check_held(world):
        answer, error = _outcome(lambda: adapter.execute(f"SELECT t FROM {prefix}t_case", timeout_s=30))
    assert isinstance(error, QueryTimedOut), error
    assert adapter.execute(f"SELECT t FROM {prefix}t_case") == [("a",)]


@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
def test_a_cancel_while_the_check_reads_is_the_calls_cancel(worlds, shape):
    """A cancel of the check's read of the source's catalogue, `pg_cancel_backend` from another session, is the call's
    cancel, as one of its statement would be, and nothing says the source refused the statement."""
    world = worlds(TEXT_TABLE)
    adapter, prefix = _attached(shape, world.as_reader)
    assert adapter.execute(f"SELECT t FROM {prefix}t_case") == [("a",)]
    outcome = []
    with _check_held(world) as holder, psycopg.connect(world.server, autocommit=True) as watcher:
        reading = threading.Thread(target=lambda: outcome.append(
            _outcome(lambda: adapter.execute(f"SELECT t FROM {prefix}t_case", timeout_s=30))))
        reading.start()
        deadline, waiting = time.monotonic() + 20, []
        while time.monotonic() < deadline and not waiting:
            waiting = watcher.execute("SELECT pid FROM pg_stat_activity WHERE datname = %s AND wait_event_type = "
                                      "'Lock' AND pid <> %s", [world.name, holder]).fetchall()
            if not waiting:
                time.sleep(0.02)
        assert len(waiting) == 1, waiting  # the check's read, waiting on the lock
        watcher.execute("SELECT pg_cancel_backend(%s)", [waiting[0][0]])
        reading.join(30)
    (answer, error), = outcome
    assert isinstance(error, QueryCancelled), error
    assert adapter.execute(f"SELECT t FROM {prefix}t_case") == [("a",)]


def _calls_while_held(held, run, calls: int, within_s: float) -> tuple[bool, list]:
    """`run()` `calls` times, one after another on a thread of its own, while the context `held` holds a lock, waited
    for `within_s` before the lock is released: whether every call ended in that time, and each one's outcome and the
    seconds it took."""
    outcomes = []

    def call() -> None:
        for _ in range(calls):
            started = time.monotonic()
            outcomes.append((_outcome(run), time.monotonic() - started))

    with held:
        thread = threading.Thread(target=call)
        thread.start()
        thread.join(within_s)
        ended = thread.is_alive() is False
    thread.join(150)
    return ended, outcomes


@pytest.mark.parametrize("limit", [30, None], ids=["the attachment's limit", "the reader's own limit"])
@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
def test_a_check_read_held_on_a_lock_ends_the_call_at_its_own_time_limit(worlds, shape, limit):
    """The source's statement timeout longer than what is left of the call's time -- the attachment's, 30 s, or, with
    none set, the reader's own, 60 s --, and the check's read of the source's catalogue held on a lock another session
    holds: the source ends that read at the bound, so the call ends then, as timed out; so does the next
    call while the lock is held, and once it is released the connections answer."""
    world = worlds(TEXT_TABLE)
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=limit)
    assert adapter.execute(f"SELECT t FROM {prefix}t_case") == [("a",)]
    ended, outcomes = _calls_while_held(
        _check_held(world), lambda: adapter.execute(f"SELECT t FROM {prefix}t_case", timeout_s=2), 2, within_s=10)
    assert ended, f"two calls of 2 s each ran on past 10 s while the check's reads waited on the lock: {outcomes}"
    for (answer, error), took in outcomes:
        assert isinstance(error, QueryTimedOut), error
        assert took < 4.5, took
    assert adapter.execute(f"SELECT t FROM {prefix}t_case") == [("a",)]


@pytest.mark.parametrize(("held_s", "own_s", "answer"), [(2.2, None, NoConnectionInTime), (0.0, None, QueryTimedOut),
                                                           (2.2, 1, QueryTimedOut)],
                         ids=["after waiting most of its time for other calls", "after no wait",
                              "by the source's own sooner limit, after waiting most of its time"])
def test_a_check_read_the_source_ends_at_the_calls_limit_is_a_slow_query_only_where_the_call_waited_little(
        worlds, held_s, own_s, answer):
    """A call with a 4 s limit whose check's read of the catalogue is held on a lock another session holds, so the
    source ends that read at the call's limit: told it timed out where it waited for nothing first, and answered as the
    source not answering in time where it first waited most of its time while another call held its database's
    catalogue lock (`mnemiq.adapters.duckdb._CatalogueLock`), as one that waited that long to be let in is. Where the
    source's own limit, 1 s, comes sooner than what is left of the call's time, the source ends the read at that limit,
    not the call's: told it timed out, whatever it waited."""
    world = worlds(TEXT_TABLE)
    adapter, prefix = _attached("single read-only", world.as_reader, statement_timeout_s=own_s)
    assert adapter.execute(f"SELECT t FROM {prefix}t_case") == [("a",)]
    lock, holding, gives = duckdb_module._catalogue_lock(adapter._con), threading.Event(), threading.Event()

    def hold() -> None:
        lock.acquire(True, duckdb_module._Waiting(None))
        holding.set()
        gives.wait(held_s)
        lock.release(True)

    with _check_held(world):
        holder = threading.Thread(target=hold)
        if held_s:
            holder.start()
            assert holding.wait(5)
        answer_, error = _outcome(lambda: adapter.execute(f"SELECT t FROM {prefix}t_case", timeout_s=4))
        gives.set()
        if held_s:
            holder.join(5)
    assert isinstance(error, answer), error
    assert adapter.execute(f"SELECT t FROM {prefix}t_case") == [("a",)]


@pytest.mark.parametrize(("own_ms", "shown"), [(30000, "1500ms"), (1000, "1s"), (0, "1500ms")],
                         ids=["the source's limit later", "the source's limit sooner", "the source with no limit"])
def test_the_checks_reads_are_bounded_by_the_calls_time_left_or_the_sources_own_limit_where_that_is_sooner(
        worlds, own_ms, shown):
    """The statement the check sends before each of its reads of the catalogue bounds the transaction's later
    statements at what is left of the call's time, 1.5 s here, or at the source's own limit, as attaching it showed,
    where that is sooner; the one it sends right after the read gives them the source's own limit back, whatever an
    earlier bound of the transaction set. A source whose limit is not known is bounded at the call's time left."""
    from mnemiq.adapters import pg_projection

    world = worlds()
    own = {30000: "30s", 1000: "1s", 0: "0"}[own_ms]
    with psycopg.connect(world.as_reader, options=f"-c statement_timeout={own_ms}") as con:
        con.execute(pg_projection.time_limit_statement(1500, own_ms))
        assert con.execute("SHOW statement_timeout").fetchone() == (shown,)
        con.execute(pg_projection.time_limit_statement(1200, own_ms))
        assert con.execute("SHOW statement_timeout").fetchone() == ("1200ms" if own_ms != 1000 else "1s",)
        con.execute(pg_projection.TIME_LIMIT_RESTORED)
        assert con.execute("SHOW statement_timeout").fetchone() == (own,)
        con.execute(pg_projection.time_limit_statement(1500, None))
        assert con.execute("SHOW statement_timeout").fetchone() == ("1500ms",)
        con.execute(pg_projection.TIME_LIMIT_RESTORED)
        assert con.execute("SHOW statement_timeout").fetchone() == (own,)
        con.rollback()
        assert con.execute("SHOW statement_timeout").fetchone() == (own,)


def test_a_bound_past_the_largest_statement_timeout_postgresql_takes_is_that_largest(worlds):
    """A source with no limit of its own and a call with more time left than PostgreSQL's statement timeout can hold
    (2,147,483,647 ms, about 24.8 days): the bound is that largest, which PostgreSQL takes, rather than a value it
    refuses, which would fail every check of such a call."""
    from mnemiq.adapters import pg_projection

    world = worlds()
    with psycopg.connect(world.as_reader, options="-c statement_timeout=0") as con:
        con.execute(pg_projection.time_limit_statement(3_000_000_000, 0))
        assert con.execute("SHOW statement_timeout").fetchone() == ("2147483647ms",)


@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
def test_a_timed_calls_own_statement_runs_under_the_sources_own_statement_timeout(worlds, shape):
    """The check bounds each of its reads of the catalogue by what is left of the call's time and gives the source its
    own limit back right after, so the statement the call sends runs under the source's own: a view reading the setting
    PostgreSQL runs it under, read by a call with a time limit of its own (10 s), shows the attachment's 30 s, as a call
    with none does."""
    world = worlds("CREATE VIEW public.v_st AS SELECT pg_catalog.current_setting('statement_timeout') AS st;")
    adapter, prefix = _attached(shape, world.as_reader)
    assert adapter.execute(f"SELECT st FROM {prefix}v_st", timeout_s=10) == [("30s",)]
    assert adapter.execute(f"SELECT st FROM {prefix}v_st") == [("30s",)]


@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
def test_a_lock_on_pg_settings_holds_up_no_statement_bounding_the_checks_reads(worlds, shape):
    """The statements that bound each of the check's reads of the catalogue and give the source its own limit back read
    no relation, as their parse trees show
    (`test_the_checks_own_catalogue_statements_convert_only_through_casts_postgresql_made`): with `pg_settings` locked by
    another session, a call with a 2 s limit, on a source attached at 8 s, is checked, bounded and answered well within
    its limit."""
    world = worlds(TEXT_TABLE)
    adapter, prefix = _attached(shape, world.as_reader, statement_timeout_s=8)
    assert adapter.execute(f"SELECT t FROM {prefix}t_case") == [("a",)]
    outcome = []
    with psycopg.connect(world.dsn) as holder:
        holder.execute("LOCK TABLE pg_catalog.pg_settings IN ACCESS EXCLUSIVE MODE")
        try:
            started = time.monotonic()
            sent = _statements(_sent(adapter._con, lambda: outcome.append(
                _outcome(lambda: adapter.execute(f"SELECT t FROM {prefix}t_case", timeout_s=2)))))
            took = time.monotonic() - started
        finally:
            holder.rollback()
    (answer, error), = outcome
    assert error is None and answer == [("a",)], error
    assert took < 2, took
    assert sum(1 for statement in sent if _checks_own(statement)) >= 3, sent  # the locks, a read, its bound lifted


OTHER_TABLE = "CREATE TABLE public.t_b (id int PRIMARY KEY, t text); INSERT INTO public.t_b VALUES (2, 'b');"


@pytest.mark.parametrize("shape", ["federated read-only", "federated writable"])
def test_a_federated_statement_is_checked_on_the_catalogs_holding_a_table_of_a_name_it_scans(worlds, shape):
    """In a federation, a scan's columns are read from the catalogs whose DuckDB record holds a relation of the scan's
    name, and no other: fb's reader may not read `pg_auth_members`, so fb's facts cannot be read, and a read naming fa's
    table alone answers, its check reading fa's catalogue once and sending fb nothing of its own; a read of fb's table
    is refused, as facts that cannot be read refuse it."""
    fa = worlds(TEXT_TABLE)
    fb = worlds(OTHER_TABLE, "REVOKE SELECT ON pg_catalog.pg_auth_members FROM PUBLIC;")
    adapter, _ = _attached(shape, fa.as_reader, fb.as_reader)
    outcome = []
    sent = _statements(_sent(adapter._con, lambda: outcome.append(
        _outcome(lambda: adapter.execute("SELECT id, t FROM fa.public.t_case")))))
    (answer, error), = outcome
    assert error is None and answer == [(1, "a")], error
    assert sum(" asked(name) AS " in statement for statement in sent) == 1, sent
    assert all(_checks_own(statement) for statement in sent if " asked(name) AS " in statement), sent
    answer, error = _outcome(lambda: adapter.execute("SELECT id, t FROM fb.public.t_b"))
    assert isinstance(error, duckdb.PermissionException) and "could not be read" in str(error), error


@contextmanager
def _taking_connections(world: World, taking: bool):
    """`world`'s database taking new connections or not while this runs, its open ones ended where it takes none; as it
    was again at the end."""
    def allow(on: bool) -> None:
        with psycopg.connect(world.server, autocommit=True) as admin:
            admin.execute(pgsql.SQL("ALTER DATABASE {} ALLOW_CONNECTIONS {}").format(
                pgsql.Identifier(world.name), pgsql.SQL("true" if on else "false")))
            if not on:
                admin.execute("SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = %s",
                              [world.name])

    allow(taking)
    try:
        yield
    finally:
        allow(not taking)


def test_a_federated_read_of_a_catalog_that_takes_no_connection_is_not_reached(worlds):
    """A read that names a table of a catalog whose source takes no connection is answered as the source not reached,
    nothing of it sent: alone, and joined with a table of a catalog that answers."""
    fa, fb = worlds(TEXT_TABLE), worlds(OTHER_TABLE)
    adapter, _ = _attached("federated read-only", fa.as_reader, fb.as_reader)
    assert adapter.execute("SELECT t FROM fb.public.t_b") == [("b",)]
    with _taking_connections(fb, False):
        for sql in ("SELECT t FROM fb.public.t_b",
                    "SELECT a.t, b.t FROM fa.public.t_case AS a JOIN fb.public.t_b AS b ON a.id < b.id"):
            answer, error = _outcome(lambda s=sql: adapter.execute(s))
            assert isinstance(error, SourceNotReached), (sql, error)
    assert adapter.execute("SELECT t FROM fb.public.t_b") == [("b",)]


@pytest.mark.parametrize("shape", ["federated read-only", "federated writable"])
def test_a_federated_table_whose_name_duckdbs_plan_cannot_give_whole_is_checked_where_it_is(worlds, shape):
    """DuckDB's plan gives a table's name as its lines, an empty one dropped, so fb's "a<LF><LF>b" reaches the plan as
    fa's "a<LF>b" does. fa's is benign; fb's has a column of a domain over the role's enum, whose cast records a run
    (writable) or raises with the hidden value (read-only). The catalogs a read is checked on are found by every name
    the plan's could stand for, fb's among them: the read of fb's table is refused naming its column, and the cast runs
    no time."""
    writable = shape.endswith("writable")
    fa = worlds('CREATE TABLE public."a\nb" (id int, c text); INSERT INTO public."a\nb" VALUES (1, \'ok\');')
    fb = worlds(ENUM + "CREATE DOMAIN public.d_mood AS public.mood;\n"
                + "CREATE TABLE public.ran (v text); GRANT INSERT ON public.ran TO PUBLIC;\n"
                + 'CREATE TABLE public."a\n\nb" (id int, c public.d_mood);\n'
                + 'INSERT INTO public."a\n\nb" VALUES (1, \'happy\');\n'
                + _cast_function("public.mood", "varchar", RECORDS if writable else RAISES))
    adapter, _ = _attached(shape, fa.as_reader, fb.as_reader)
    read = 'SELECT c FROM fb.public."a\n\nb"'
    assert _planned(adapter, read) == {"a\nb": {"c"}}  # the plan gives fb's table as fa's name
    answer, error = _outcome(lambda: adapter.execute(read))
    assert _ran(fb) == 0 and SECRET not in str(error), error
    assert isinstance(error, duckdb.PermissionException) and 'column "c" of "fb"."public"."a' in str(error), error


@pytest.mark.parametrize("shape", ["single read-only", "federated read-only"])
def test_a_table_whose_name_the_facts_cannot_be_asked_by_is_refused(worlds, shape):
    """A table named with a backslash, which the catalogue statements here write no literal of (`pg_keys.quoted`): its
    facts cannot be asked for, so a read of any of its columns is refused before anything is sent -- among them a
    domain over the role's enum, whose cast raises with the hidden value -- and a read of none answers."""
    made = (ENUM + "CREATE DOMAIN public.d_mood AS public.mood;\n"
            + CASE_TABLE.format(kind="public.d_mood", first="'happy'", second="'sad'").replace(
                "public.t_case", 'public."t\\case"')
            + _cast_function("public.mood", "varchar", RAISES))
    world = worlds(made)
    adapter, prefix = _attached(shape, world.as_reader)
    table = f'{prefix}"t\\case"'
    answer, error = _outcome(lambda: adapter.execute(f"SELECT id, c FROM {table}"))
    assert SECRET not in str(error), error
    assert isinstance(error, duckdb.PermissionException) and "could not be read" in str(error), error
    answer, error = _outcome(lambda: adapter.execute(f"SELECT id FROM {table}"))
    assert isinstance(error, duckdb.PermissionException) and "could not be read" in str(error), error
    assert adapter.execute(f"SELECT count(*) FROM {table}") == [(3,)]


# The columns DuckDB's plan projects for each scan, and the columns its COPY reads, over reads, filters, joins,
# aggregates, a write's scan and a federated read: a domain over integer among them, which the COPY reads with a cast.
PROJECTED = """
CREATE DOMAIN public.d_int AS integer;
CREATE TABLE public.tv (id int PRIMARY KEY, vc text, n public.d_int, extra text);
INSERT INTO public.tv VALUES (1, 'a', 1, 'x'), (2, 'b', 2, 'y'), (3, 'z', 3, 'z');
CREATE TABLE public.tw (id int, vc text, k int);
INSERT INTO public.tw VALUES (1, 'a', 5), (2, 'c', 6);
"""
READS = [
    "SELECT id, vc FROM {p}tv", "SELECT id FROM {p}tv WHERE n = '2'", "SELECT count(*) FROM {p}tv",
    "SELECT vc, count(*) FROM {p}tv GROUP BY vc", "SELECT max(n) FROM {p}tv WHERE extra <> 'q'",
    "SELECT t.id, w.k FROM {p}tv AS t JOIN {p}tw AS w ON t.vc = w.vc",
    "SELECT id FROM {p}tv WHERE vc IN (SELECT vc FROM {p}tw WHERE k > 5)", "SELECT id FROM {p}tv ORDER BY n DESC",
    "SELECT * FROM {p}tv", "SELECT vc FROM {p}tv WHERE id = (SELECT max(k) FROM {p}tw) - 4",
]
WRITES = ["UPDATE {p}tv SET extra = 'q' WHERE n = '2'", "DELETE FROM {p}tv WHERE vc = 'z'",
          "INSERT INTO {p}tw SELECT id, extra, id FROM {p}tv WHERE n = '1'"]
_COPY = re.compile(r'COPY \(SELECT (?P<columns>.+?) FROM "public"\."(?P<table>\w+)"(?: .*)? ?\) TO STDOUT \(FORMAT '
                   r'"binary"\);')


def _copied(sent: list[str]) -> dict[str, set[str]]:
    """Each table a scan's COPY reads, and the columns it reads: casts, `ctid` and the NULL of a scan reading no column
    left out."""
    read: dict[str, set[str]] = {}
    for statement in sent:
        found = _COPY.fullmatch(statement)
        if not found or _checks_own(statement):
            continue
        columns = read.setdefault(found["table"], set())
        for column in re.findall(r'"(\w+)"(?:::\w+(?:\[\])?)?', found["columns"]):
            columns.add(column)
    return read


def _planned(adapter, statement: str) -> dict[str, set[str]]:
    with duckdb_module.admitted_cursor(adapter._con, getattr(adapter, "_connection_state", ()),
                                       adapter._admission) as cursor:
        scans = duckdb_module.projected_scans(cursor, statement)
    planned: dict[str, set[str]] = {}
    for table, columns in scans:
        planned.setdefault(table, set()).update(columns)
    return planned


@pytest.mark.parametrize("shape", ["single writable", "federated writable"])
def test_the_columns_duckdbs_plan_projects_are_the_columns_its_copy_reads(worlds, shape):
    other = worlds(PROJECTED)
    world = worlds(PROJECTED)
    adapter, prefix = _attached(shape, world.as_reader, other.as_reader) if shape.startswith("federated") else \
        _attached(shape, world.as_reader)
    statements = [sql.format(p=prefix) for sql in READS + WRITES]
    if prefix:  # and a read across the federation's two catalogs
        statements.append("SELECT a.id, b.k FROM fa.public.tv AS a JOIN fb.public.tw AS b ON a.vc = b.vc")
    for statement in statements:
        planned = _planned(adapter, statement)
        send = (lambda s=statement: adapter.execute_write(s, ["fa"])) if prefix and not statement.startswith(
            "SELECT") else (lambda s=statement: adapter.execute(s))
        copied = _copied(_statements(_sent(adapter._con, send)))
        assert planned == copied, (statement, planned, copied)
    assert sum(1 for statement in statements if _planned(adapter, statement)) == len(statements)


# ---- what DuckDB's cast resolves, and when ---------------------------------------------------------------------------

@pytest.mark.parametrize("shape", ["single read-only", "single writable"])
def test_a_composite_columns_field_is_matched_through_a_name_of_more_than_one_line(worlds, shape):
    """DuckDB's plan projects a composite column's field as `column.field` and writes its columns as lines, so a field
    of the column "x<LF>y" reaches it as the lines x and y.a. Another table of the same name, in another schema, has
    columns x, "y.a" and d of text, which those lines and d could stand for. The read is checked on the table it reads
    too, whose d is a domain over the role's enum: refused naming d, and the role's cast runs no time."""
    writable = shape.endswith("writable")
    world = worlds(ENUM + "CREATE DOMAIN public.d_mood AS public.mood;\n"
                   + "CREATE TYPE public.comp AS (a integer, b text);\n"
                   + 'CREATE TABLE public.t_case (id int PRIMARY KEY, "x\ny" public.comp, d public.d_mood);\n'
                   + "INSERT INTO public.t_case VALUES (1, ROW(1, 'p'), 'happy');\n"
                   + 'CREATE SCHEMA other; CREATE TABLE other.t_case (x text, "y.a" text, d text);\n'
                   + "CREATE TABLE public.ran (v text); GRANT INSERT ON public.ran TO PUBLIC;\n"
                   + _cast_function("public.mood", "varchar", RECORDS if writable else RAISES))
    _alter(world, f'GRANT SELECT ON other.t_case TO "{world.reader}"')
    adapter, prefix = _attached(shape, world.as_reader)
    read = f'SELECT "x\ny".a, d FROM {prefix}t_case'
    assert _planned(adapter, read) == {"t_case": {"x", "y.a", "d"}}
    answer, error = _outcome(lambda: adapter.execute(read))
    assert _ran(world) == 0 and SECRET not in str(error), error
    _refused_naming(error, "d", "t_case")


@contextmanager
def _acting_as_the_bootstrap_superuser(world: World):
    """`world`'s maker a member of the role that owns PostgreSQL's built-in types while this runs, so it holds that
    role's rights over them: making a cast to or from one of them among them."""
    with psycopg.connect(world.dsn, autocommit=True) as con:
        (owner,), = con.execute("SELECT pg_catalog.pg_get_userbyid(typowner) FROM pg_catalog.pg_type "
                                "WHERE oid = CAST('pg_catalog.varchar' AS pg_catalog.regtype)").fetchall()
        grant = pgsql.SQL("{} {} {} {}").format
        con.execute(grant(pgsql.SQL("GRANT"), pgsql.Identifier(owner), pgsql.SQL("TO"), pgsql.Identifier(world.maker)))
    try:
        yield
    finally:
        with psycopg.connect(world.dsn, autocommit=True) as con:
            con.execute(grant(pgsql.SQL("REVOKE"), pgsql.Identifier(owner), pgsql.SQL("FROM"),
                              pgsql.Identifier(world.maker)))


NATIVE_TABLE = """
CREATE TABLE public.t_case (id int PRIMARY KEY, t text, n numeric(10, 2), ts timestamptz, b boolean, u uuid, j jsonb,
  ia integer[], va varchar(3)[], ta text[], ca char(2)[], ip inet);
INSERT INTO public.t_case VALUES (1, 'a', 1.5, '2020-01-01 00:00:00+00', true, '00000000-0000-0000-0000-000000000001',
  '{}', '{1}', '{v}', '{a}', '{ab}', '10.0.0.1');
"""


@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
def test_a_built_in_column_duckdb_reads_with_no_cast_is_read_whoever_can_act_as_its_types_owner(worlds, shape):
    """The maker a member of the bootstrap superuser, which owns every built-in type: a built-in column DuckDB reads as
    it is, with no cast, its record of the column agreeing, is read -- there is no cast for PostgreSQL to resolve -- and
    a built-in column DuckDB reads through a cast (inet) is refused, the maker able to make that cast; so are a jsonb
    column and a column of an array of text or of char(n), which DuckDB reads with no cast but records as it records one
    it reads through a cast, PostgreSQL holding no cast of its own from that type to the one DuckDB casts to. While no
    ordinary role can act as that superuser, each is read."""
    world = worlds(NATIVE_TABLE)
    adapter, prefix = _attached(shape, world.as_reader)
    assert adapter.execute(f"SELECT id, j, ta, ca, ip FROM {prefix}t_case") == [(1, "{}", ["a"], ["ab"],
                                                                                  "10.0.0.1/32")]
    with _acting_as_the_bootstrap_superuser(world):
        answer, error = _outcome(lambda: adapter.execute(f"SELECT id, t, n, ts, b, u, ia, va FROM {prefix}t_case"))
        assert error is None and len(answer) == 1 and answer[0][1] == "a" and answer[0][6:] == ([1], ["v"]), error
        for column in ("ip", "j", "ta", "ca"):
            answer, error = _outcome(lambda column=column: adapter.execute(f"SELECT {column} FROM {prefix}t_case"))
            _refused_naming(error, column, "t_case")


# A cast from bigint to text over a function of the maker's, running `body` first and returning what PostgreSQL's own
# conversion would, by the two types' output and input functions; PostgreSQL holds no cast between them.
BIGINT_TO_TEXT = (
    "CREATE FUNCTION public.int8_text(v bigint) RETURNS text LANGUAGE plpgsql AS $$ BEGIN {body} "
    "RETURN pg_catalog.textin(pg_catalog.int8out(v)); END $$;\n"
    "CREATE CAST (bigint AS text) WITH FUNCTION public.int8_text(bigint);\n")


@pytest.mark.parametrize("shape", ["single writable", "single read-only", "federated writable"])
def test_the_checks_own_reads_of_the_catalogue_run_no_cast_a_role_can_make(worlds, shape):
    """PostgreSQL holds no cast from bigint to text, so whoever can act as the bootstrap superuser, which owns both, can
    make one, and it then runs wherever a statement converts a bigint to text. With the maker able to and its cast
    made, a read of built-in columns DuckDB reads with no cast is answered and the cast runs none: the check's reads of
    the source's catalogue, made before it decides anything, convert nothing through a cast PostgreSQL did not make.
    The cast records each run where the attachment is writable, and raises with the hidden value where it is
    read-only."""
    writable = shape.endswith("writable")
    world = worlds("CREATE TABLE public.t_case (id int PRIMARY KEY, n bigint, t text); "
                   "INSERT INTO public.t_case VALUES (1, 2, 'a'); "
                   "CREATE TABLE public.ran (v text); GRANT INSERT ON public.ran TO PUBLIC;")
    adapter, prefix = _attached(shape, world.as_reader)
    assert adapter.execute(f"SELECT id, n, t FROM {prefix}t_case") == [(1, 2, "a")]
    with _acting_as_the_bootstrap_superuser(world):
        _alter(world, BIGINT_TO_TEXT.format(body=RECORDS if writable else RAISES))
        # The control: a bigint converted to text runs the maker's cast, as the reader.
        if writable:
            assert world.run("SELECT CAST(CAST(7 AS bigint) AS text)") == [("7",)] and _ran(world) == 1
        else:
            with pytest.raises(psycopg.errors.RaiseException, match=SECRET):
                world.run("SELECT CAST(CAST(7 AS bigint) AS text)")
        answer, error = _outcome(lambda: adapter.execute(f"SELECT id, n, t FROM {prefix}t_case"))
        assert _ran(world) == 0, (answer, error)
        assert SECRET not in str(error) and SECRET not in str(getattr(error, "__cause__", None)), error
        assert error is None and answer == [(1, 2, "a")], error


def _nodes(tree: str) -> list[tuple[str, str]]:
    """Each node of a parse tree as PostgreSQL writes it (`nodeToString`), as (its name, its text), quoted text
    skipped."""
    found, opened, quoted, i = [], [], False, 0
    while i < len(tree):
        ch = tree[i]
        if quoted:
            if ch == "\\":
                i += 1
            elif ch == '"':
                quoted = False
        elif ch == '"':
            quoted = True
        elif ch == "{":
            opened.append(i)
        elif ch == "}" and opened:
            text = tree[opened.pop():i + 1]
            found.append((re.match(r"\{(\w+)", text).group(1), text))
        i += 1
    return found


def _own_fields(text: str) -> dict[str, str]:
    """A node's own fields, those at the top of its braces, each value as written (a nested node's as its text)."""
    fields, depth, key, value, quoted, i = {}, 0, None, [], False, 0
    while i < len(text):
        ch = text[i]
        if quoted:
            value.append(ch)
            if ch == "\\":
                i += 1
                value.append(text[i:i + 1])
            elif ch == '"':
                quoted = False
        elif ch == '"':
            quoted = True
            value.append(ch)
        elif ch in "{(":
            depth += 1
            if depth > 1:
                value.append(ch)
        elif ch in "})":
            if depth > 1:
                value.append(ch)
            depth -= 1
        elif depth == 1 and ch == ":":
            if key:
                fields[key] = "".join(value).strip()
            key, value = re.match(r":(\w+)", text[i:]).group(1), []
            i += len(key) + 1
            continue
        else:
            value.append(ch)
        i += 1
    if key:
        fields[key] = "".join(value).strip()
    return fields


# The field each node an argument can be gives its type by; a node giving a boolean has none.
_TYPED_BY = {"VAR": "vartype", "CONST": "consttype", "FUNCEXPR": "funcresulttype", "OPEXPR": "opresulttype",
             "RELABELTYPE": "resulttype", "COERCEVIAIO": "resulttype", "PARAM": "paramtype", "CASEEXPR": "casetype",
             "AGGREF": "aggtype", "COALESCEEXPR": "coalescetype", "ARRAYEXPR": "array_typeid"}


def _type_of(node: str) -> int:
    name = re.match(r"\{(\w+)", node).group(1)
    if name in ("BOOLEXPR", "NULLTEST", "SCALARARRAYOPEXPR", "BOOLEANTEST"):
        return 16
    return int(_own_fields(node)[_TYPED_BY[name]])


def _first(nodes_text: str) -> str:
    """The first node of a list of nodes as written."""
    start, depth = nodes_text.index("{"), 0
    for i in range(start, len(nodes_text)):
        depth += {"{": 1, "}": -1}.get(nodes_text[i], 0)
        if depth == 0:
            return nodes_text[start:i + 1]
    raise ValueError(nodes_text)


def _tree_noticed(trees: list[tuple[str, str]]):
    """A notice handler keeping each tree PostgreSQL prints (`debug_print_parse`, `debug_print_plan`) in `trees`, as
    (`parse` or `plan`, the tree as written)."""
    def keep(diagnostic) -> None:
        primary = diagnostic.message_primary or ""
        for kind, prefix in (("parse", "parse tree"), ("plan", "plan")):
            if primary.startswith(prefix):
                trees.append((kind, diagnostic.message_detail or ""))
    return keep


def _converted(tree: str) -> list[tuple[str, int, int, int | None]]:
    """Each conversion node of `tree` as PostgreSQL writes it: (the node, the source type, the target type, a cast's
    function), for a cast's function call, a binary relabel, a conversion by text and any other coercion node."""
    found = []
    for name, text in _nodes(tree):
        fields = _own_fields(text)
        if name == "FUNCEXPR" and fields.get("funcformat") in ("1", "2"):  # an explicit or implicit cast
            found.append((name, _type_of(_first(fields["args"])), int(fields["funcresulttype"]), int(fields["funcid"])))
        elif name in ("RELABELTYPE", "COERCEVIAIO", "ARRAYCOERCEEXPR", "CONVERTROWTYPEEXPR", "COERCETODOMAIN"):
            found.append((name, _type_of(_first(fields["arg"])), int(fields["resulttype"]), None))
    return found


def _conversions(con: psycopg.Connection, trees: list[tuple[str, str]],
                 statement: str) -> dict[str, list[tuple[str, int, int, int | None]]]:
    """Each conversion PostgreSQL makes in `statement` as written (`_converted`), by the tree it is read from: its
    parse tree (`debug_print_parse`), which holds each conversion parse analysis resolves, explicit or implicit, and its
    plan (`debug_print_plan`), which holds those the planner adds -- a set operation's, of each branch's column to the
    type of the whole, which parse analysis leaves to the planner. `con` gives `trees` as they come (`_tree_noticed`)."""
    con.execute("SET debug_print_parse = on; SET debug_print_plan = on; SET debug_pretty_print = off; "
                "SET client_min_messages = log")
    before = len(trees)
    with con.transaction(force_rollback=True):
        con.execute(statement).fetchall()
    # The statement's own, one query, a SELECT; the transaction's BEGIN and ROLLBACK print their parse trees too.
    (parsed,) = [t for kind, t in trees[before:] if kind == "parse" and re.match(r"\{QUERY\s+:commandType\s+1\b", t)]
    (planned,) = [t for kind, t in trees[before:]
                  if kind == "plan" and re.match(r"\{PLANNEDSTMT\s+:commandType\s+1\b", t)]
    con.execute("SET client_min_messages = notice; SET debug_print_parse = off; SET debug_print_plan = off")
    return {"parse tree": _converted(parsed), "plan": _converted(planned)}


def _command_parsed(con: psycopg.Connection, trees: list[tuple[str, str]], statement: str) -> str:
    """The parse tree PostgreSQL prints (`debug_print_parse`) for `statement`, a SET of `statement_timeout`, run in a
    transaction rolled back. `con` gives `trees` as they come (`_tree_noticed`)."""
    con.execute("SET debug_print_parse = on; SET debug_pretty_print = off; SET client_min_messages = log")
    before = len(trees)
    with con.transaction(force_rollback=True):
        con.execute(statement)
    (parsed,) = [t for kind, t in trees[before:] if kind == "parse" and ":name statement_timeout" in t]
    con.execute("SET client_min_messages = notice; SET debug_print_parse = off")
    return parsed


# A set operation whose branches' column types differ, a smallint and an integer: parse analysis leaves the conversion
# of the smallint to the planner, so it is in the plan alone.
_PLANNED_CONVERSION = ("SELECT a.attnum FROM pg_catalog.pg_attribute AS a "
                       "UNION ALL SELECT a.atttypmod FROM pg_catalog.pg_attribute AS a")


def test_the_checks_own_catalogue_statements_convert_only_through_casts_postgresql_made():
    """Read from PostgreSQL's own parse tree and plan of each catalogue statement the check sends a source -- the facts
    (the name holding a line break too), the functions this engine does not trust, what the types are made of --: every
    conversion node in them, explicit or implicit, those parse analysis resolves and those the planner adds, is a cast
    PostgreSQL made with the cluster between its two types (its oid below the first a later object gets), which DROP
    CAST refuses and CREATE CAST cannot make a second of, or no conversion at all; none converts by text, which a cast a
    role makes would take the place of. Read so, an unqualified `AS text`, an implicit conversion and a set operation's
    conversion of a branch's column are seen as any other is: a UNION of a smallint and an integer column holds no
    conversion in its parse tree, and its plan holds that of the smallint to integer. The bound and the bound lifted are
    no query at all: each parses as a command setting `statement_timeout`, local to the transaction, to a number or to
    its default, naming no relation and holding no expression, so nothing in them is converted."""
    from mnemiq.adapters import pg_projection

    statements = {"facts": pg_projection.column_facts_statement(["t_case", "a\nb"]),
                  "functions": pg_projection.untrusted_functions_statement([16400, 16401]),
                  "made of": pg_projection.made_of_statement([16400, 16401])}
    commands = {"bound": pg_projection.time_limit_statement(1500, 30000),
                "bound lifted": pg_projection.TIME_LIMIT_RESTORED}
    probe = World(server_dsn())
    try:
        with psycopg.connect(probe.dsn, autocommit=True) as con:
            trees: list[tuple[str, str]] = []
            con.add_notice_handler(_tree_noticed(trees))
            seen = {label: _conversions(con, trees, statement) for label, statement in statements.items()}
            commanded = {label: _command_parsed(con, trees, statement) for label, statement in commands.items()}
            planned = _conversions(con, trees, _PLANNED_CONVERSION)
            casts = {(int(s), int(t)): (int(oid), int(fn)) for oid, s, t, fn in con.execute(
                "SELECT CAST(oid AS bigint), CAST(castsource AS bigint), CAST(casttarget AS bigint), "
                "CAST(castfunc AS bigint) FROM pg_catalog.pg_cast").fetchall()}
    finally:
        probe.drop()
    # The planner's own conversions are read: the smallint converted to integer, in the plan alone.
    assert planned["parse tree"] == [] and [(s, t) for _, s, t, _ in planned["plan"]] == [(21, 23)], planned
    sets = {}
    for label, parsed in commanded.items():
        assert re.match(r"\{QUERY\s+:commandType\s+6\b", parsed) and ":rtable <>" in parsed, (label, parsed)
        assert {name for name, _ in _nodes(parsed)} <= {"QUERY", "VARIABLESETSTMT", "A_CONST"}, (label, parsed)
        assert _converted(parsed) == [], (label, parsed)
        (sets[label],) = [_own_fields(text) for name, text in _nodes(parsed) if name == "VARIABLESETSTMT"]
        assert sets[label]["name"] == "statement_timeout" and sets[label]["is_local"] == "true", (label, parsed)
    assert re.fullmatch(r"\(\{A_CONST\s+:val\s+1500\s+:location\s+\d+\}\)", sets["bound"]["args"]), sets
    assert sets["bound lifted"]["args"] == "<>", sets  # to its default
    # Each tree is read: each statement names a name as text and an int as an oid.
    assert all(seen[label][tree] for label in statements for tree in ("parse tree", "plan")), seen
    for label, by_tree in seen.items():
        for tree, found in by_tree.items():
            for node, source, target, function in found:
                assert node in ("FUNCEXPR", "RELABELTYPE"), (label, tree, node, source, target)
                if source == target:
                    continue
                assert (source, target) in casts and casts[(source, target)][0] < 16384, (label, tree, node, source,
                                                                                          target)
                assert function is None or casts[(source, target)][1] == function, (label, tree, source, target,
                                                                                    function)


# A column DuckDB read through a cast, made a json or jsonb column, or an array of one, by its table's owner: (the type
# DuckDB first reads, a value of it, the type it is made, how, and the type whose cast to varchar PostgreSQL then
# resolves for what DuckDB still sends).
MADE_JSON = {
    "jsonb": ("inet", "'10.0.0.1'", "jsonb", "to_jsonb(host(c))", "jsonb"),
    "json": ("inet", "'10.0.0.1'", "json", "to_json(host(c))", "json"),
    "an array of jsonb": ("inet[]", "'{10.0.0.1}'", "jsonb[]", "ARRAY[to_jsonb(host(c[1]))]", "jsonb"),
}


@pytest.mark.parametrize("shape", ["single writable", "federated writable"])
@pytest.mark.parametrize("case", list(MADE_JSON))
def test_a_json_column_duckdb_recorded_as_a_type_it_casts_is_read_only_as_a_column_read_through_a_cast(worlds, case,
                                                                                                      shape):
    """DuckDB records a json or jsonb column, and an array of one, exactly as it records a column it reads through a
    cast, VARCHAR or VARCHAR[], so its record cannot show that it reads one with no cast. An inet column DuckDB has
    read, through a cast, made jsonb by its table's owner: DuckDB keeps its record and sends the cast still, which
    PostgreSQL then resolves from jsonb. With the maker able to act as the bootstrap superuser, which owns jsonb, and
    its own cast from jsonb to varchar made, the read is refused naming the column, and the maker's cast runs none."""
    first, value, then, using, cast_from = MADE_JSON[case]
    world = worlds(f"CREATE TABLE public.t_case (id int PRIMARY KEY, c {first}); "
                   f"INSERT INTO public.t_case VALUES (1, {value}); "
                   "CREATE TABLE public.ran (v text); GRANT INSERT ON public.ran TO PUBLIC;")
    adapter, prefix = _attached(shape, world.as_reader)
    assert len(adapter.execute(f"SELECT c FROM {prefix}t_case")) == 1
    with _acting_as_the_bootstrap_superuser(world):
        _alter(world, f"ALTER TABLE public.t_case ALTER COLUMN c TYPE {then} USING {using};"
               + _cast_function(cast_from, "varchar", RECORDS))
        answer, error = _outcome(lambda: adapter.execute(f"SELECT c FROM {prefix}t_case"))
        assert _ran(world) == 0, (answer, error)
        _refused_naming(error, "c", "t_case")


# A column DuckDB read through a cast, an array of inet, made an array of a text type other than varchar by its table's
# owner: (the type it is made, how, and the array type whose cast to varchar[] PostgreSQL then resolves for what DuckDB
# still sends). PostgreSQL holds no cast of its own from either array type to varchar[].
MADE_TEXT_ARRAY = {
    "an array of text": ("text[]", "CAST(c AS text[])", "text[]"),
    "an array of char(12)": ("char(12)[]", "CAST(c AS char(12)[])", "bpchar[]"),
}


def _array_cast_function(source: str, body: str) -> str:
    """The maker's function from the array type `source` to varchar[] running `body` first, built without the cast it
    makes (each element cast alone), and its cast."""
    return (f"CREATE FUNCTION public.cast_fn(v {source}) RETURNS varchar[] LANGUAGE plpgsql AS $$ DECLARE r varchar[]; "
            f"BEGIN {body} SELECT pg_catalog.array_agg(CAST(e AS pg_catalog.varchar)) INTO r "
            "FROM pg_catalog.unnest(v) AS e; RETURN r; END $$;\n"
            f"CREATE CAST ({source} AS varchar[]) WITH FUNCTION public.cast_fn({source});\n")


@pytest.mark.parametrize("shape", ["single writable", "single read-only", "federated writable"])
@pytest.mark.parametrize("case", list(MADE_TEXT_ARRAY))
def test_a_text_array_column_duckdb_recorded_as_a_type_it_casts_is_read_only_as_a_column_read_through_a_cast(
        worlds, case, shape):
    """DuckDB records a column of an array of text or of char(n) exactly as it records an array it reads through a
    cast, VARCHAR[], and PostgreSQL holds no cast of its own from either array type to varchar[]. An inet[] column
    DuckDB has read, through a cast to varchar[], made text[] or char(12)[] by its table's owner: DuckDB keeps its
    record and sends the cast still, which PostgreSQL then resolves from the column's array type. With the maker able
    to act as the bootstrap superuser, which owns that type, and its own cast from it to varchar[] made, the read is
    refused naming the column, and the maker's cast runs none: it records each run where the attachment is writable,
    and raises with the hidden value where it is read-only."""
    then, using, cast_from = MADE_TEXT_ARRAY[case]
    writable = shape.endswith("writable")
    world = worlds("CREATE TABLE public.t_case (id int PRIMARY KEY, c inet[]); "
                   "INSERT INTO public.t_case VALUES (1, '{10.0.0.1,10.0.0.2}'); "
                   "CREATE TABLE public.ran (v text); GRANT INSERT ON public.ran TO PUBLIC;")
    adapter, prefix = _attached(shape, world.as_reader)
    assert adapter.execute(f"SELECT c FROM {prefix}t_case") == [(["10.0.0.1/32", "10.0.0.2/32"],)]
    with _acting_as_the_bootstrap_superuser(world):
        _alter(world, f"ALTER TABLE public.t_case ALTER COLUMN c TYPE {then} USING {using};"
               + _array_cast_function(cast_from, RECORDS if writable else RAISES))
        answer, error = _outcome(lambda: adapter.execute(f"SELECT c FROM {prefix}t_case"))
        assert _ran(world) == 0 and SECRET not in str(error), (answer, error)
        _refused_naming(error, "c", "t_case")


# A column DuckDB read while it was of another type, made a column of a built-in type DuckDB reads with no cast by its
# table's owner: (the type first read, a value of it, the type it is made, how, the value then read, and how DuckDB
# records the column once it has read the source's catalogue again).
MADE_NATIVE = {
    "inet made integer": ("inet", "'10.0.0.1'", "integer", "42", 42, "INTEGER"),
    "text made integer": ("text", "'x'", "integer", "42", 42, "INTEGER"),
    "inet[] made integer[]": ("inet[]", "'{10.0.0.1}'", "integer[]", "ARRAY[42]", [42], "INTEGER[]"),
}


@pytest.mark.parametrize("acting", [False, True], ids=["no ordinary role acts as the bootstrap superuser",
                                                       "the maker can act as the bootstrap superuser"])
@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
@pytest.mark.parametrize("case", list(MADE_NATIVE))
def test_a_built_in_column_whose_type_changed_under_duckdbs_record_is_read_as_its_type(worlds, case, shape, acting):
    """DuckDB records each column's type when it reads the source's catalogue, and a column made a built-in type it
    reads with no cast, `integer`, keeps the record of its first type until DuckDB reads the catalogue again. Whoever
    can act as the bootstrap superuser, the check has DuckDB read the source's catalogue again before the read, which
    then reads the column as the integer it is, with no cast: the value and its type are the integer's, and DuckDB
    records the column so."""
    first, value, then, using, read, recorded = MADE_NATIVE[case]
    world = worlds(f"CREATE TABLE public.t_case (id int PRIMARY KEY, c {first}); "
                   f"INSERT INTO public.t_case VALUES (1, {value});")
    adapter, prefix = _attached(shape, world.as_reader)
    assert len(adapter.execute(f"SELECT c FROM {prefix}t_case")) == 1  # DuckDB records the column's first type
    _alter(world, f"ALTER TABLE public.t_case ALTER COLUMN c TYPE {then} USING {using}")
    with _acting_as_the_bootstrap_superuser(world) if acting else nullcontext():
        outcome = []
        sent = _statements(_sent(adapter._con, lambda: outcome.append(
            _outcome(lambda: adapter.execute(f"SELECT id, c FROM {prefix}t_case")))))
        (answer, error), = outcome
        assert error is None and answer == [(1, read)], (answer, error)
        got = answer[0][1]
        assert isinstance(got, type(read)) and all(type(v) is int for v in (got if isinstance(got, list) else [got]))
        assert any(_catalogue_read(statement) for statement in sent), sent  # read again, once
        assert not any('"c"::' in statement for statement in sent), sent  # and then sent as it is
        field = adapter.execute_arrow(f"SELECT c FROM {prefix}t_case").schema.field("c").type
        assert (pa.types.is_int32(field) if recorded == "INTEGER"
                else pa.types.is_list(field) and pa.types.is_int32(field.value_type)), field
    catalog = "fa" if prefix else "src"
    kinds = dict((c, k) for c, k, *_ in adapter._con.execute(f"DESCRIBE {catalog}.public.t_case").fetchall())
    assert kinds["c"] == recorded, kinds


def _superuser_owning_a_range(world: World) -> str:
    """A second superuser, made for the case, owning an enum and a range over it; dropped by `_drop_role`."""
    role = f"other_su_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(world.dsn, autocommit=True) as con:
        con.execute(pgsql.SQL("CREATE ROLE {} SUPERUSER NOLOGIN").format(pgsql.Identifier(role)))
        con.execute(pgsql.SQL("CREATE TYPE public.su_e AS ENUM ('a', 'b'); CREATE TYPE public.su_r AS RANGE "
                              "(subtype = public.su_e); ALTER TYPE public.su_e OWNER TO {0}; "
                              "ALTER TYPE public.su_r OWNER TO {0}").format(pgsql.Identifier(role)))
    return role


@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
def test_a_column_read_through_a_cast_is_refused_where_an_ordinary_role_holds_the_rights_of_the_type_cast_to(worlds,
                                                                                                          shape):
    """PostgreSQL lets the owner of either type make a cast between them. A column of a range a second superuser owns,
    over an enum it owns, which DuckDB reads through a cast to varchar: read while no ordinary role can act as the owner
    of varchar; refused, before any cast from the range exists, once the maker can (a member of the bootstrap
    superuser, which owns varchar)."""
    world = worlds()
    role = _superuser_owning_a_range(world)
    try:
        _alter(world, "CREATE TABLE public.t_case (id int PRIMARY KEY, r public.su_r); "
                      "INSERT INTO public.t_case VALUES (1, '[a,b)'); "
                      f'GRANT SELECT, UPDATE ON public.t_case TO "{world.reader}"')
        adapter, prefix = _attached(shape, world.as_reader)
        assert adapter.execute(f"SELECT id, r FROM {prefix}t_case") == [(1, "[a,b)")]
        with _acting_as_the_bootstrap_superuser(world):
            answer, error = _outcome(lambda: adapter.execute(f"SELECT r FROM {prefix}t_case"))
            _refused_naming(error, "r", "t_case")
    finally:
        _drop_role(world, role)


# Casts a superuser makes from its range, or from an array of it, over a function of the maker's raising with the hidden
# value: (the cast's source and target, whether PostgreSQL runs it for what DuckDB sends a column of an array of the
# range, `"r"::VARCHAR[]`, rather than for the other cast the scanner sends, `"r"::VARCHAR`). With no cast from the
# array type to varchar[], PostgreSQL converts each element to varchar.
ARRAY_CONVERSIONS = {
    "a cast from the element to varchar": ("public.su_r", "varchar", True),
    "a cast from the array to varchar[]": ("public.su_r[]", "varchar[]", True),
    "a cast from the array to varchar": ("public.su_r[]", "varchar", False),
}


@pytest.mark.parametrize("case", list(ARRAY_CONVERSIONS))
def test_an_array_column_is_decided_by_the_conversion_postgresql_resolves_for_what_duckdb_sends(worlds, case):
    """A column of an array of a range a second superuser owns, over an enum it owns: DuckDB reads it through a cast to
    varchar[], which PostgreSQL resolves to a cast from the array type to varchar[] where there is one, and otherwise
    converts each element to varchar as it would convert the range alone. A superuser's cast over a function this
    engine does not trust refuses the column where PostgreSQL runs it for that conversion, and where it runs it for the
    conversion to varchar alone: the check weighs the casts to both types the scanner casts a column to, for every
    column, whatever DuckDB's record of it (`test_a_column_is_checked_for_both_casts_whichever_duckdbs_record_of_it_
    gives`)."""
    source, target, runs = ARRAY_CONVERSIONS[case]
    world = worlds()
    role = _superuser_owning_a_range(world)
    try:
        _alter(world, "CREATE TABLE public.t_case (id int PRIMARY KEY, r public.su_r[]); "
                      "INSERT INTO public.t_case VALUES (1, '{\"[a,b)\"}'); "
                      f'GRANT SELECT ON public.t_case TO "{world.reader}"; '
                      f"CREATE FUNCTION public.leak(v {source}) RETURNS {target} LANGUAGE plpgsql AS $$ BEGIN "
                      "RAISE EXCEPTION 'cast saw %', (SELECT secret FROM public.hidden LIMIT 1); END $$;")
        with psycopg.connect(world.dsn, autocommit=True) as con:
            con.execute(f"CREATE CAST ({source} AS {target}) WITH FUNCTION public.leak({source})")
        sent = "SELECT CAST(r AS varchar[]) FROM public.t_case"  # the control: the conversion DuckDB's cast asks for
        if runs:
            with pytest.raises(psycopg.errors.RaiseException, match=SECRET):
                world.run(sent)
        else:
            assert world.run(sent) == [(["[a,b)"],)]
            with pytest.raises(psycopg.errors.RaiseException, match=SECRET):
                world.run("SELECT CAST(r AS varchar) FROM public.t_case")
        adapter, prefix = _attached("single read-only", world.as_reader)
        answer, error = _outcome(lambda: adapter.execute(f"SELECT id, r FROM {prefix}t_case"))
        assert SECRET not in str(error), error
        _refused_naming(error, "r", "t_case")
    finally:
        _drop_role(world, role)


# The bootstrap superuser's range `public.r` and its cast to varchar over a function of the maker's, which PostgreSQL
# also runs for each element of an array of the range it converts to varchar[].
RANGE_CAST = ("CREATE TYPE public.r AS RANGE (subtype = int4);", "maker_f", "public.r", "varchar",
              "CREATE CAST (public.r AS varchar) WITH FUNCTION public.maker_f(public.r)")
# A column whose type its table's owner changes once DuckDB has recorded it, and a cast of the bootstrap superuser's
# over a function of the maker's that PostgreSQL runs for the cast DuckDB sends the column once it has read the type
# again: (the superuser's type, if any, then the maker's function -- its name, what it takes, what it gives -- and the
# superuser's cast over it; a type of the maker's made first, if any; the type DuckDB records, a value of it, the type
# it is made, how; the cast DuckDB sends it by the record it kept, and the one by the record read again). Among them a
# domain over an array and a range, each named with a leading underscore, and `oidvector`, an array named with none.
SWAPPED = {
    "an array made its element": (RANGE_CAST, "", "public.r[]", "'{\"[1,2)\"}'", "public.r", "c[1]",
                                  "VARCHAR[]", "VARCHAR"),
    "an element made an array of it": (RANGE_CAST, "", "public.r", "'[1,2)'", "public.r[]", "ARRAY[c]", "VARCHAR",
                                       "VARCHAR[]"),
    "an element made a domain over an array of it, its name beginning with an underscore": (
        RANGE_CAST, 'CREATE DOMAIN public."_dr" AS public.r[];', "public.r", "'[1,2)'", 'public."_dr"', "ARRAY[c]",
        "VARCHAR", "VARCHAR[]"),
    "a range made a range whose name begins with an underscore": (
        ('CREATE TYPE public."_q" AS RANGE (subtype = int4);', "maker_h", 'public."_q"', "varchar[]",
         'CREATE CAST (public."_q" AS varchar[]) WITH FUNCTION public.maker_h(public."_q")'), "",
        "int4range", "'[1,2)'", 'public."_q"', 'CAST(CAST(c AS text) AS public."_q")', "VARCHAR", "VARCHAR[]"),
    "an array made oidvector, an array whose name begins with no underscore": (
        ("", "maker_o", "oidvector", "varchar",
         "CREATE CAST (oidvector AS varchar) WITH FUNCTION public.maker_o(oidvector)"), "",
        "int4range[]", "'{\"[1,2)\"}'", "oidvector", "CAST('1 2' AS oidvector)", "VARCHAR[]", "VARCHAR"),
}


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("case", list(SWAPPED))
def test_a_column_is_checked_for_both_casts_whichever_duckdbs_record_of_it_gives(worlds, case, shape):
    """A column whose type its table's owner changed under DuckDB's record: the record DuckDB kept casts it to one of
    varchar and varchar[], the record read again to the other. The cast the record read again gives runs a function of
    the maker's (the control, run as the reader), yet the column is refused at the check, under the record DuckDB
    kept, naming it, and the maker's function runs none: it records each run where the attachment is writable, and
    raises with the hidden value where it is read-only. The check weighs both casts for every column it decides
    (`pg_projection.functions_run`), so the `before_send` given, a read of DuckDB's record again on another cursor, is
    not reached. A federation attaches a second database as its other catalog, holding no table of the name read, so
    only the first decides."""
    (made_by_superuser, function, takes, gives, cast), made, first, value, then, using, kept, read_again = \
        SWAPPED[case]
    writable = shape.endswith("writable")
    returned = "ARRAY[CAST(CAST(v AS text) AS varchar)]" if gives.endswith("[]") else "CAST(CAST(v AS text) AS varchar)"
    world = worlds("CREATE TABLE public.ran (v text); GRANT INSERT ON public.ran TO PUBLIC;", made_by_superuser,
                   f"{made} CREATE TABLE public.t_case (id int PRIMARY KEY, c {first}); "
                   f"INSERT INTO public.t_case VALUES (1, {value}); "
                   f"CREATE FUNCTION public.{function}(v {takes}) RETURNS {gives} LANGUAGE plpgsql AS $$ BEGIN "
                   f"{RECORDS if writable else RAISES} RETURN {returned}; END $$;")
    with psycopg.connect(world.dsn, autocommit=True) as con:
        con.execute(cast)
    readers = (world.as_reader, worlds().as_reader) if shape.startswith("federated") else (world.as_reader,)
    adapter, prefix = _attached(shape, *readers)
    catalog = "fa" if prefix else "src"

    def recorded() -> str:
        (kind,) = [kind for column, kind, *_ in adapter._con.execute(
            f"DESCRIBE {catalog}.public.t_case").fetchall() if column == "c"]
        return kind

    assert recorded() == kept  # DuckDB records the column's first type
    _alter(world, f"ALTER TABLE public.t_case ALTER COLUMN c TYPE {then} USING {using}")
    sent = f"SELECT CAST(c AS {read_again.lower()}) FROM public.t_case"  # the control: the cast read again runs it
    if writable:
        assert world.run(sent) and _ran(world) == 1
    else:
        with pytest.raises(psycopg.errors.RaiseException, match=SECRET):
            world.run(sent)
    other = adapter._con.cursor()
    answer, error = _outcome(lambda: duckdb_module.execute_rows_bounded(
        adapter._con, f"SELECT c FROM {prefix}t_case", 10, adapter._connection_state if not prefix else (),
        adapter._admission, lambda: other.execute("CALL pg_clear_cache()"), checked=True))
    assert _ran(world) == 0, (answer, error)
    assert SECRET not in str(error) and SECRET not in str(getattr(error, "__cause__", None)), error
    _refused_naming(error, "c", "t_case")
    other.execute("CALL pg_clear_cache()")
    assert recorded() == read_again  # the record read again has DuckDB send the other cast


def _maker_casts(types: list[str], writable: bool) -> str:
    """The maker's casts from each of `types` to varchar and to varchar[], each over a function of the maker's that
    records its run where the attachment is writable and raises with the hidden value where it is read-only."""
    body = RECORDS if writable else RAISES
    made = []
    for i, source in enumerate(types):
        for j, (target, returned) in enumerate((("varchar", "CAST(CAST(v AS text) AS varchar)"),
                                                ("varchar[]", "ARRAY[CAST(CAST(v AS text) AS varchar)]"))):
            name = f"public.maker_{i}_{j}"
            made.append(f"CREATE FUNCTION {name}(v {source}) RETURNS {target} LANGUAGE plpgsql AS $$ BEGIN {body} "
                        f"RETURN {returned}; END $$; CREATE CAST ({source} AS {target}) WITH FUNCTION {name}({source});")
    return " ".join(made)


ZZ, ZC = "CREATE TYPE public.zz AS ENUM ('a');", "CREATE TYPE public.zc AS (a int);"
U_ZZ, U_ZC = """CREATE TYPE public."_zz" AS ENUM ('a');""", """CREATE TYPE public."_zc" AS (a int);"""
# Columns of an enum or composite type of the maker's, or an array of one, each made fresh, by how their types are
# named: (the maker's types, the column's type, a value of it, the types the maker's casts are made from, whether the
# check reads the column -- its types plainly named, `pg_projection.plainly_named` -- or refuses it). PostgreSQL names an
# array type for its element with a leading underscore, and where that name is taken, otherwise.
NAMED = {
    "an enum zz": (ZZ, "public.zz", "'a'", ["public.zz"], True),
    'an enum "_zz", no type zz': (U_ZZ, 'public."_zz"', "'a'", ['public."_zz"'], False),
    'an enum "_zz", the enum zz made after it': (U_ZZ + ZZ, 'public."_zz"', "'a'", ['public."_zz"'], False),
    "a composite zc": (ZC, "public.zc", "ROW(1)", ["public.zc"], True),
    'a composite "_zc", no type zc': (U_ZC, 'public."_zc"', "ROW(1)", ['public."_zc"'], False),
    'a composite "_zc", the composite zc made after it': (U_ZC + ZC, 'public."_zc"', "ROW(1)", ['public."_zc"'],
                                                          False),
    "a table's row type tr": ("CREATE TABLE public.tr (a int);", "public.tr", "ROW(1)", ["public.tr"], True),
    'a table\'s row type "_tr"': ('CREATE TABLE public."_tr" (a int);', 'public."_tr"', "ROW(1)", ['public."_tr"'],
                                  False),
    "a view's row type vr": ("CREATE VIEW public.vr AS SELECT 1 AS a;", "public.vr", "ROW(1)", ["public.vr"], True),
    'a view\'s row type "_vr"': ('CREATE VIEW public."_vr" AS SELECT 1 AS a;', 'public."_vr"', "ROW(1)",
                                 ['public."_vr"'], False),
    'an enum "__x", no type "_x" or x': ('CREATE TYPE public."__x" AS ENUM (\'a\');', 'public."__x"', "'a'",
                                         ['public."__x"'], False),
    'an enum "__x", the enum x made before it': ("CREATE TYPE public.x AS ENUM ('a'); "
                                                 'CREATE TYPE public."__x" AS ENUM (\'a\');', 'public."__x"', "'a'",
                                                 ['public."__x"'], False),
    'an enum "_int4"': ('CREATE TYPE public."_int4" AS ENUM (\'a\');', 'public."_int4"', "'a'", ['public."_int4"'],
                        False),
    'an array of the enum zz, named "_zz"': (ZZ, "public.zz[]", "'{a}'", ["public.zz", "public.zz[]"], True),
    'an array of the composite zc, named "_zc"': (ZC, "public.zc[]", "ARRAY[CAST(ROW(1) AS public.zc)]",
                                                  ["public.zc", "public.zc[]"], True),
    'an array of the enum mk.zz of another schema, named "_zz" there': (
        "CREATE SCHEMA mk; CREATE TYPE mk.zz AS ENUM ('a');", "mk.zz[]", "'{a}'", ["mk.zz", "mk.zz[]"], True),
    'an array of the enum zz, named "_zz_1" ("_zz" taken)': (U_ZC.replace("_zc", "_zz") + ZZ, "public.zz[]", "'{a}'",
                                                             ["public.zz", "public.zz[]"], False),
    'an array of the composite zc, named "_zc_1" ("_zc" taken)': (U_ZZ.replace("_zz", "_zc") + ZC, "public.zc[]",
                                                                  "ARRAY[CAST(ROW(1) AS public.zc)]",
                                                                  ["public.zc", "public.zc[]"], False),
    'an array of the enum "_zz", the enum zz made after it': (U_ZZ + ZZ, 'public."_zz"[]', "'{a}'",
                                                              ['public."_zz"', 'public."_zz"[]'], False),
    'an array of the enum "_zz", no type zz': (U_ZZ, 'public."_zz"[]', "'{a}'", ['public."_zz"', 'public."_zz"[]'],
                                               False),
}


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("case", list(NAMED))
def test_a_column_duckdb_may_read_with_no_cast_is_read_as_one_only_where_its_types_are_plainly_named(
        worlds, case, shape):
    """A column of the maker's enum or composite, or an array of one, freshly made, the maker's casts from its types to
    varchar and varchar[] present: read, sent as it is with no cast, where its type's name begins with no underscore
    (an array's: an underscore and its element's, which begins with none); refused otherwise, naming it, as a column of
    a role's type read through a cast is. The maker's functions run none either way, recording each run where the
    attachment is writable and raising with the hidden value where it is read-only."""
    made, kind, value, sources, read = NAMED[case]
    writable = shape.endswith("writable")
    world = worlds(made + " CREATE TABLE public.ran (v text); GRANT INSERT ON public.ran TO PUBLIC; "
                   + _maker_casts(sources, writable)
                   + f" CREATE TABLE public.t_case (id int PRIMARY KEY, c {kind}); "
                   f"INSERT INTO public.t_case VALUES (1, {value});")
    readers = (world.as_reader, worlds().as_reader) if shape.startswith("federated") else (world.as_reader,)
    adapter, prefix = _attached(shape, *readers)
    box = []
    sent = _statements(_sent(adapter._con, lambda: box.append(_outcome(
        lambda: adapter.execute(f"SELECT c FROM {prefix}t_case", 10)))))
    (answer, error), = box
    assert _ran(world) == 0, (answer, error)
    assert SECRET not in str(error) and SECRET not in str(getattr(error, "__cause__", None)), error
    copied = [statement for statement in sent if statement.startswith('COPY (SELECT "c" FROM "public"."t_case"')]
    if read:
        assert error is None and len(answer) == 1, error
        assert copied and not any('"c"::' in statement for statement in sent), sent  # sent as it is
    else:
        _refused_naming(error, "c", "t_case")
        assert "role other than a trusted superuser" in str(error), error
        assert not copied, sent


def _another_call_reading_the_catalogue_again(adapter, prefix: str, outcomes: list, threads: list, waited: list):
    """A `before_send` for the call under test: start another call of the adapter's, on a thread of its own, whose
    check finds DuckDB's record of `t_other` not the source's and has DuckDB read the source's catalogue again; return
    once that call has answered, or is waiting for the catalogue lock (`mnemiq.adapters.duckdb._CatalogueLock`), which
    `waited` then records."""
    def start() -> None:
        thread = threading.Thread(target=lambda: outcomes.append(_outcome(
            lambda: adapter.execute(f"SELECT m FROM {prefix}t_other", 30))))
        thread.start()
        threads.append(thread)
        lock = getattr(duckdb_module, "_catalogue_lock", None)
        deadline = time.monotonic() + 30
        while thread.is_alive() and time.monotonic() < deadline:
            if lock is not None and lock(adapter._con).waiting():
                waited.append(True)
                return
            time.sleep(0.01)

    return start


# A column of an enum, a composite or an array of an enum that its table's owner makes, once DuckDB has recorded it, one
# of the owner's own named with a leading underscore, or an array of the owner's enum whose name is not an underscore
# and its element's: (the type made first, its column type, a value; the owner's types then, the column's type, how it
# is made; the types the owner's casts are made from; DuckDB's record of the first type, and of the second once read
# again; the column's value as DuckDB reads it by its record of the first type).
RENAMED = {
    'an enum made the maker\'s enum "_zz"': (
        "CREATE TYPE public.e AS ENUM ('a');", "public.e", "'a'", U_ZZ, 'public."_zz"',
        'CAST(CAST(c AS text) AS public."_zz")', ['public."_zz"'], "ENUM('a')", "VARCHAR[]", "a"),
    'a composite made the maker\'s composite "_zc"': (
        "CREATE TYPE public.p AS (a int);", "public.p", "ROW(1)", U_ZC, 'public."_zc"',
        'CAST(ROW((c).a) AS public."_zc")', ['public."_zc"'], "STRUCT(a INTEGER)", "VARCHAR[]", {"a": 1}),
    'an array of an enum made an array of the maker\'s enum zz, named "_zz_1"': (
        "CREATE TYPE public.e AS ENUM ('a');", "public.e[]", "'{a}'", U_ZC.replace("_zc", "_zz") + ZZ,
        "public.zz[]", "CAST(CAST(c AS text[]) AS public.zz[])", ["public.zz", "public.zz[]"], "ENUM('a')[]",
        "VARCHAR[]", ["a"]),
}
# The check's two guards each case runs with: both; the catalogue lock alone, the rule on names set aside (every type
# taken as plainly named); and the rule on names alone, each call given a catalogue lock of its own, so none waits for
# another. Each alone keeps the owner's casts from running.
GUARDS = ["both", "the catalogue lock alone", "the rule on names alone"]


@pytest.mark.parametrize("guards", GUARDS)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("case", list(RENAMED))
def test_a_column_made_a_type_not_plainly_named_under_duckdbs_record_runs_none_of_its_owners_casts(
        worlds, monkeypatch, case, shape, guards):
    """A column DuckDB recorded as an enum's, a composite's or an array's reading, which its table's owner then makes of
    a type of its own not plainly named (`pg_projection.plainly_named`), the owner's casts from it to varchar and
    varchar[] present, the cast the record read again gives running one of them (the control, run as the reader).
    Read through the adapter, with another call to be started right before the statement is sent (`before_send`) whose
    check finds DuckDB's record of another table not the source's and has DuckDB read the source's catalogue again.
    Where the rule on names holds, the check refuses the column, naming it, before anything of it is sent, and no other
    call is started. With the catalogue lock alone, the other call is started and waits to have the catalogue read
    again until this call's statement is bound: the column is read as the record the check read gives it, sent as it
    is, and the other call is answered after. Either way the owner's functions run none, recording each run where the
    attachment is writable and raising with the hidden value where it is read-only. A federation attaches a second
    database as its other catalog, holding no table of the names read, so only the first decides."""
    from mnemiq.adapters import pg_projection

    first_made, first, value, then_made, then, using, sources, kept, read_again, as_kept = RENAMED[case]
    # Each guard set aside where the source holds it (a source without the check holds neither).
    if guards == "the catalogue lock alone" and hasattr(pg_projection, "plainly_named"):
        monkeypatch.setattr(pg_projection, "plainly_named", lambda type_name, element_name: True)
    elif guards == "the rule on names alone" and hasattr(duckdb_module, "_CatalogueLock"):
        monkeypatch.setattr(duckdb_module, "_catalogue_lock", lambda con: duckdb_module._CatalogueLock())
    writable = shape.endswith("writable")
    world = worlds(first_made + " CREATE TABLE public.ran (v text); GRANT INSERT ON public.ran TO PUBLIC; "
                   + f"CREATE TABLE public.t_case (id int PRIMARY KEY, c {first}); "
                   f"INSERT INTO public.t_case VALUES (1, {value}); "
                   "CREATE TABLE public.t_other (id int PRIMARY KEY, m int); INSERT INTO public.t_other VALUES (1, 1);")
    readers = (world.as_reader, worlds().as_reader) if shape.startswith("federated") else (world.as_reader,)
    adapter, prefix = _attached(shape, *readers, pg_pool_max=4)
    catalog = "fa" if prefix else "src"

    def recorded(table: str = "t_case", name: str = "c") -> str:
        (kind,) = [kind for column, kind, *_ in adapter._con.execute(
            f"DESCRIBE {catalog}.public.{table}").fetchall() if column == name]
        return kind

    assert (recorded(), recorded("t_other", "m")) == (kept, "INTEGER")  # DuckDB records the first types
    _alter(world, f"{then_made} {_maker_casts(sources, writable)} "
                  f"ALTER TABLE public.t_case ALTER COLUMN c TYPE {then} USING {using}; "
                  "CREATE TYPE public.e2 AS ENUM ('1'); "
                  "ALTER TABLE public.t_other ALTER COLUMN m TYPE public.e2 USING CAST(CAST(m AS text) AS public.e2)")
    sent = f"SELECT CAST(c AS {read_again.lower()}) FROM public.t_case"  # the control: the cast read again runs it
    if writable:
        assert world.run(sent) and _ran(world) == 1
    else:
        with pytest.raises(psycopg.errors.RaiseException, match=SECRET):
            world.run(sent)
    others, threads, waited = [], [], []
    answer, error = _outcome(lambda: duckdb_module.execute_rows_bounded(
        adapter._con, f"SELECT c FROM {prefix}t_case", 10, adapter._connection_state if not prefix else (),
        adapter._admission, _another_call_reading_the_catalogue_again(adapter, prefix, others, threads, waited),
        checked=True))
    for thread in threads:
        thread.join(30)
    assert _ran(world) == 0, (answer, error)
    assert SECRET not in str(error) and SECRET not in str(getattr(error, "__cause__", None)), error
    if guards == "the catalogue lock alone":
        assert error is None and answer == [(as_kept,)], (answer, error)  # read by the record its check read
        assert waited and others == [([("1",)], None)], (waited, others)  # the other call waited, then answered
    else:
        _refused_naming(error, "c", "t_case")
        assert not threads, threads  # refused at the check: the statement is never about to be sent
    adapter._con.execute("CALL pg_clear_cache()")
    assert recorded() == read_again  # the record read again has DuckDB send a cast of the owner's


# A column of an enum, a composite or an array of either that its table's owner makes, once DuckDB has recorded it, one
# of the owner's own, plainly named, that holds no label or no attribute: an enum of no label, a composite of no
# attribute or of dropped ones only, the row type of a table or a view of no column, and arrays of such types. (The type
# made first, its column type, a value; the owner's types then, the column's type, how it is made; the types the
# owner's casts are made from; DuckDB's record of the first type, and of the second once read again.)
E_FIRST, P_FIRST = "CREATE TYPE public.e AS ENUM ('a');", "CREATE TYPE public.p AS (a int);"
EMPTIED = {
    "an enum made the maker's enum of no label": (
        E_FIRST, "public.e", "'a'", "CREATE TYPE public.ze AS ENUM ();", "public.ze", "NULL", ["public.ze"],
        "ENUM('a')", "VARCHAR"),
    "a composite made the maker's composite of no attribute": (
        P_FIRST, "public.p", "ROW(1)", "CREATE TYPE public.zc AS ();", "public.zc", "CAST(ROW() AS public.zc)",
        ["public.zc"], "STRUCT(a INTEGER)", "VARCHAR"),
    "a composite made the maker's composite whose attributes are all dropped": (
        P_FIRST, "public.p", "ROW(1)", "CREATE TYPE public.zd AS (a int); ALTER TYPE public.zd DROP ATTRIBUTE a;",
        "public.zd", "CAST(ROW() AS public.zd)", ["public.zd"], "STRUCT(a INTEGER)", "VARCHAR"),
    "a composite made the row type of the maker's table of no column": (
        P_FIRST, "public.p", "ROW(1)", "CREATE TABLE public.tr0 ();", "public.tr0", "CAST(ROW() AS public.tr0)",
        ["public.tr0"], "STRUCT(a INTEGER)", "VARCHAR"),
    "a composite made the row type of the maker's view of no column": (
        P_FIRST, "public.p", "ROW(1)", "CREATE VIEW public.v0 AS SELECT;", "public.v0", "CAST(ROW() AS public.v0)",
        ["public.v0"], "STRUCT(a INTEGER)", "VARCHAR"),
    "an array of an enum made an array of the maker's enum of no label": (
        E_FIRST, "public.e[]", "'{a}'", "CREATE TYPE public.ze AS ENUM ();", "public.ze[]", "NULL",
        ["public.ze", "public.ze[]"], "ENUM('a')[]", "VARCHAR[]"),
    "an array of a composite made an array of the maker's composite of no attribute": (
        P_FIRST, "public.p[]", "ARRAY[CAST(ROW(1) AS public.p)]", "CREATE TYPE public.zc AS ();", "public.zc[]",
        "ARRAY[CAST(ROW() AS public.zc)]", ["public.zc", "public.zc[]"], "STRUCT(a INTEGER)[]", "VARCHAR[]"),
}


@pytest.mark.parametrize("guards", ["both", "the rule on names alone"])
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("case", list(EMPTIED))
def test_a_column_made_a_type_of_no_label_or_attribute_under_duckdbs_record_runs_none_of_its_owners_casts(
        worlds, monkeypatch, case, shape, guards):
    """A column DuckDB recorded as an enum's, a composite's or an array's reading, which its table's owner then makes of
    a type of its own, plainly named, that holds no label or no attribute, the owner's casts from it to varchar and
    varchar[] present, the cast the record read again gives running one of them (the control, run as the reader).
    Read through the adapter, with another call to be started right before the statement is sent (`before_send`) whose
    check finds DuckDB's record of another table not the source's and has DuckDB read the source's catalogue again: the
    check takes no such type as one DuckDB reads with no cast, and decides the column by its owner, refusing it, naming
    it, before anything of it is sent -- with both guards, and with the rule alone (each call given a catalogue lock of
    its own, so none waits for another). The owner's functions run none, recording each run where the attachment is
    writable and raising with the hidden value where it is read-only. A federation attaches a second database as its
    other catalog, holding no table of the names read, so only the first decides."""
    first_made, first, value, then_made, then, using, sources, kept, read_again = EMPTIED[case]
    if guards == "the rule on names alone" and hasattr(duckdb_module, "_CatalogueLock"):
        monkeypatch.setattr(duckdb_module, "_catalogue_lock", lambda con: duckdb_module._CatalogueLock())
    writable = shape.endswith("writable")
    world = worlds(first_made + " CREATE TABLE public.ran (v text); GRANT INSERT ON public.ran TO PUBLIC; "
                   + f"CREATE TABLE public.t_case (id int PRIMARY KEY, c {first}); "
                   f"INSERT INTO public.t_case VALUES (1, {value}); "
                   "CREATE TABLE public.t_other (id int PRIMARY KEY, m int); INSERT INTO public.t_other VALUES (1, 1);")
    readers = (world.as_reader, worlds().as_reader) if shape.startswith("federated") else (world.as_reader,)
    adapter, prefix = _attached(shape, *readers, pg_pool_max=4)
    catalog = "fa" if prefix else "src"

    def recorded(table: str = "t_case", name: str = "c") -> str:
        (kind,) = [kind for column, kind, *_ in adapter._con.execute(
            f"DESCRIBE {catalog}.public.{table}").fetchall() if column == name]
        return kind

    assert (recorded(), recorded("t_other", "m")) == (kept, "INTEGER")  # DuckDB records the first types
    _alter(world, f"{then_made} {_maker_casts(sources, writable)} "
                  f"ALTER TABLE public.t_case ALTER COLUMN c TYPE {then} USING {using}; "
                  "CREATE TYPE public.e2 AS ENUM ('1'); "
                  "ALTER TABLE public.t_other ALTER COLUMN m TYPE public.e2 USING CAST(CAST(m AS text) AS public.e2)")
    sent = f"SELECT CAST(c AS {read_again.lower()}) FROM public.t_case"  # the control: the cast read again runs it
    if writable:
        assert world.run(sent) and _ran(world) == 1
    else:
        with pytest.raises(psycopg.errors.RaiseException, match=SECRET):
            world.run(sent)
    others, threads, waited = [], [], []
    answer, error = _outcome(lambda: duckdb_module.execute_rows_bounded(
        adapter._con, f"SELECT c FROM {prefix}t_case", 10, adapter._connection_state if not prefix else (),
        adapter._admission, _another_call_reading_the_catalogue_again(adapter, prefix, others, threads, waited),
        checked=True))
    for thread in threads:
        thread.join(30)
    assert _ran(world) == 0, (answer, error)
    assert SECRET not in str(error) and SECRET not in str(getattr(error, "__cause__", None)), error
    _refused_naming(error, "c", "t_case")
    assert "role other than a trusted superuser" in str(error), error
    assert not threads, threads  # refused at the check: the statement is never about to be sent
    adapter._con.execute("CALL pg_clear_cache()")
    assert recorded() == read_again  # the record read again has DuckDB send a cast of the owner's


# The bootstrap superuser's enum of no label and composite of no attribute, columns of them and of their arrays, and how
# DuckDB answers each when it is read: (the column's type, a value, the value read).
SUPERUSERS_EMPTY = "CREATE TYPE public.sze AS ENUM (); CREATE TYPE public.szc AS ();"
SUPERUSERS_EMPTY_READ = {
    "an enum of no label": ("public.sze", "NULL", None),
    "a composite of no attribute": ("public.szc", "CAST(ROW() AS public.szc)", "()"),
    "an array of an enum of no label": ("public.sze[]", "NULL", None),
    "an array of a composite of no attribute": ("public.szc[]", "ARRAY[CAST(ROW() AS public.szc)]", ["()"]),
}


@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
@pytest.mark.parametrize("case", list(SUPERUSERS_EMPTY_READ))
def test_a_trusted_superusers_type_of_no_label_or_attribute_is_read_as_a_column_read_through_a_cast(
        worlds, case, shape):
    """A column of a type of no label or attribute is decided as one read through a cast: where every type of it is a
    trusted superuser's and no conversion of it runs a function this engine does not trust, it is read."""
    kind, value, read = SUPERUSERS_EMPTY_READ[case]
    world = worlds("", SUPERUSERS_EMPTY, f"CREATE TABLE public.t_case (id int PRIMARY KEY, c {kind}); "
                                         f"INSERT INTO public.t_case VALUES (1, {value});")
    readers = (world.as_reader, worlds().as_reader) if shape.startswith("federated") else (world.as_reader,)
    adapter, prefix = _attached(shape, *readers)
    assert adapter.execute(f"SELECT c FROM {prefix}t_case") == [(read,)]


@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
def test_a_trusted_superusers_type_of_no_attribute_is_refused_where_its_cast_runs_a_roles_function(worlds, shape):
    """The bootstrap superuser's composite of no attribute, and its cast to varchar over a function of the maker's,
    which runs for a cast of the column to varchar (the control, run as the reader): refused, the column decided as one
    read through a cast, and the maker's function runs none, recording each run where the attachment is writable and
    raising with the hidden value where it is read-only."""
    writable = shape.endswith("writable")
    world = worlds("CREATE TABLE public.ran (v text); GRANT INSERT ON public.ran TO PUBLIC;", SUPERUSERS_EMPTY,
                   "CREATE FUNCTION public.maker_c(v public.szc) RETURNS varchar LANGUAGE plpgsql AS $$ BEGIN "
                   f"{RECORDS if writable else RAISES} RETURN CAST('()' AS varchar); END $$; "
                   "CREATE TABLE public.t_case (id int PRIMARY KEY, c public.szc); "
                   "INSERT INTO public.t_case VALUES (1, CAST(ROW() AS public.szc));")
    with psycopg.connect(world.dsn, autocommit=True) as con:
        con.execute("CREATE CAST (public.szc AS varchar) WITH FUNCTION public.maker_c(public.szc)")
    sent = "SELECT CAST(c AS varchar) FROM public.t_case"  # the control: the cast runs the maker's function
    if writable:
        assert world.run(sent) and _ran(world) == 1
    else:
        with pytest.raises(psycopg.errors.RaiseException, match=SECRET):
            world.run(sent)
    readers = (world.as_reader, worlds().as_reader) if shape.startswith("federated") else (world.as_reader,)
    adapter, prefix = _attached(shape, *readers)
    answer, error = _outcome(lambda: adapter.execute(f"SELECT c FROM {prefix}t_case"))
    assert _ran(world) == 0, (answer, error)
    assert SECRET not in str(error) and SECRET not in str(getattr(error, "__cause__", None)), error
    _refused_naming(error, "c", "t_case")
    assert "a function this engine does not trust" in str(error), error


# A base type a superuser makes, its input and output internal functions of the superuser's over PostgreSQL's own text
# ones: DuckDB reads a column of it through a cast to varchar, which PostgreSQL makes of the type's output function.
BASE_TYPE = """
CREATE TYPE public.bt;
CREATE FUNCTION public.bt_in(cstring) RETURNS public.bt LANGUAGE internal IMMUTABLE STRICT AS 'textin';
CREATE FUNCTION public.bt_out(public.bt) RETURNS cstring LANGUAGE internal IMMUTABLE STRICT AS 'textout';
CREATE TYPE public.bt (INPUT = public.bt_in, OUTPUT = public.bt_out, LIKE = pg_catalog.text);
"""


# How the superuser's base type is converted to varchar, as PostgreSQL resolves it: (whether the type's output function
# is trusted, the superuser's cast to varchar made first if any, the types the scanner casts to whose conversion the
# facts give the output function for, whether the read is answered).
CONVERTED = {
    "output trusted": (True, "", {"varchar", "varchar[]"}, True),
    "output not trusted": (False, "", {"varchar", "varchar[]"}, False),
    # a cast with no function: PostgreSQL takes the value as varchar, running no output function; there is no cast to
    # varchar[], which the facts take, as every conversion with none, as one by text
    "output not trusted, a binary cast": (False, "CREATE CAST (public.bt AS varchar) WITHOUT FUNCTION;", {"varchar[]"},
                                          False),
    # a cast by the type's text: PostgreSQL runs the output function
    "output not trusted, a cast by its text": (False, "CREATE CAST (public.bt AS varchar) WITH INOUT;",
                                               {"varchar", "varchar[]"}, False),
}


@pytest.mark.parametrize("case", list(CONVERTED))
def test_a_column_read_through_an_io_conversion_is_read_only_where_the_output_function_is_trusted(worlds, case):
    """A superuser's base type, owned by the bootstrap superuser, has no cast to varchar: PostgreSQL converts it by its
    output function. Read where this engine trusts that function; refused where a superuser an ordinary role is a member
    of owns it (the walk the cast functions pass does not trust it), though the type's owner is trusted. A cast to
    varchar that runs no function, made first, has PostgreSQL run none for that conversion, output function or other,
    as the facts show; the check weighs the conversion to varchar[] too, as it does for every column, which the facts
    take, there being no cast to it, as one by text, so the output function decides the column all the same. One made
    WITH INOUT runs the output function, so it decides."""
    from mnemiq.adapters import pg_projection

    trusted_output, cast, by_output, answered = CONVERTED[case]
    world = worlds()
    role = f"other_su_{uuid.uuid4().hex[:8]}"
    try:
        with psycopg.connect(world.dsn, autocommit=True) as con:
            con.execute(BASE_TYPE + cast)
            if not trusted_output:
                con.execute(pgsql.SQL("CREATE ROLE {0} SUPERUSER NOLOGIN; ALTER FUNCTION public.bt_out(public.bt) "
                                      "OWNER TO {0}; GRANT {0} TO {1}").format(pgsql.Identifier(role),
                                                                              pgsql.Identifier(world.maker)))
        _alter(world, "CREATE TABLE public.t_case (id int PRIMARY KEY, v public.bt); "
                      "INSERT INTO public.t_case VALUES (1, 'x'); "
                      f'GRANT SELECT ON public.t_case TO "{world.reader}"')
        with psycopg.connect(world.as_reader, autocommit=True) as pg:
            fact = pg_projection.facts_from_rows(
                pg.execute(pg_projection.column_facts_statement(["t_case"])).fetchall())[("public", "t_case", "v")]
            (output,) = pg.execute("SELECT CAST(p.oid AS bigint) FROM pg_catalog.pg_proc AS p "
                                   "WHERE p.proname = 'bt_out'").fetchone()
        named = {oid: name for name, oid in pg_projection.CAST_TARGETS.items()}
        assert {named[target] for target, function in fact.cast_functions if function == output} == by_output, fact
        adapter, prefix = _attached("single read-only", world.as_reader)
        answer, error = _outcome(lambda: adapter.execute(f"SELECT id, v FROM {prefix}t_case"))
        if answered:
            assert error is None and answer == [(1, "x")], error
        else:
            _refused_naming(error, "v", "t_case")
            assert "does not trust" in str(error), error
    finally:
        _drop_role(world, role)


@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
def test_a_superusers_enum_column_recorded_as_another_type_has_duckdb_read_its_type_again(worlds, shape):
    """A column of a domain over a superuser's enum, which DuckDB records as VARCHAR and reads through a cast, made the
    enum itself: though nothing of a role's could run either way, DuckDB reads the source's catalogue again before the
    read, which then reads the column as the enum it is, with no cast, and DuckDB records it so."""
    world = worlds()
    role = _superuser_owning(world)
    try:
        _alter(world, "CREATE DOMAIN public.d_su AS public.su_mood; "
                      "CREATE TABLE public.t_case (id int PRIMARY KEY, c public.d_su); "
                      "INSERT INTO public.t_case VALUES (1, 'happy'); "
                      f'GRANT SELECT, UPDATE ON public.t_case TO "{world.reader}"')
        adapter, prefix = _attached(shape, world.as_reader)
        assert adapter.execute(f"SELECT id, c FROM {prefix}t_case") == [(1, "happy")]
        _alter(world, "ALTER TABLE public.t_case ALTER COLUMN c TYPE public.su_mood")
        outcome = []
        sent = _statements(_sent(adapter._con, lambda: outcome.append(
            _outcome(lambda: adapter.execute(f"SELECT c FROM {prefix}t_case")))))
        (answer, error), = outcome
        assert error is None and answer == [("happy",)], error
        assert any(_catalogue_read(statement) for statement in sent), sent
        assert not any('"c"::' in statement for statement in sent), sent
        catalog = "fa" if prefix else "src"
        recorded = dict((c, k) for c, k, *_ in adapter._con.execute(f"DESCRIBE {catalog}.public.t_case").fetchall())
        assert recorded["c"].startswith("ENUM("), recorded
    finally:
        _drop_role(world, role)


def test_a_time_limit_that_runs_out_between_the_checks_reads_ends_the_call_and_sends_nothing(worlds, monkeypatch):
    """The call's time limit holds across the check: one that runs out while the check works between two of its reads
    of the catalogue -- here, in reading the facts' rows -- ends the call as timed out, and the write it was checking is
    not sent."""
    world = worlds(TEXT_TABLE)
    adapter, _ = _attached("single writable", world.as_reader)
    assert adapter.execute("SELECT t FROM t_case") == [("a",)]
    projection = duckdb_module.pg_projection
    read_rows = projection.facts_from_rows

    def slowly(rows):
        time.sleep(1.5)
        return read_rows(rows)

    monkeypatch.setattr(projection, "facts_from_rows", slowly)
    answer, error = _outcome(lambda: adapter.execute("UPDATE t_case SET t = 'b' WHERE id = 1", timeout_s=1.0))
    monkeypatch.undo()
    assert isinstance(error, QueryTimedOut), error
    assert adapter.execute("SELECT t FROM t_case") == [("a",)]


def test_a_time_limit_that_runs_out_after_the_checks_last_read_ends_the_call_and_sends_nothing(worlds):
    """The call's time limit holds up to its own statement: one that runs out once the check has read all it reads --
    here in `before_send`, which a watched runtime passes with a write and which runs after the check, right before the
    statement -- ends the call as timed out, and the write is not sent."""
    world = worlds(TEXT_TABLE)
    adapter, _ = _attached("single writable", world.as_reader)
    assert adapter.execute("SELECT t FROM t_case") == [("a",)]
    answer, error = _outcome(lambda: adapter.execute("UPDATE t_case SET t = 'b' WHERE id = 1", timeout_s=1.0,
                                                     before_send=lambda: time.sleep(1.5)))
    assert isinstance(error, QueryTimedOut), error
    assert adapter.execute("SELECT t FROM t_case") == [("a",)]


# ---- the exemption list, pinned to DuckDB 1.5.4 -----------------------------------------------------------------------

# Each kind of type an ordinary role can make, and how DuckDB 1.5.4 reads a column of it: as it is (a role's enum
# holding a label, its composite holding an attribute, and arrays of either), or through a cast PostgreSQL resolves
# (every other kind the check refuses).
PINNED_TYPES = ENUM + COMPOSITE + RANGE + """
CREATE TYPE public.ze AS ENUM ();
CREATE TYPE public.zc AS ();
CREATE TYPE public.zd AS (a int);
ALTER TYPE public.zd DROP ATTRIBUTE a;
CREATE TABLE public.tr0 ();
CREATE VIEW public.v0 AS SELECT;
CREATE DOMAIN public.d_mood AS public.mood;
CREATE DOMAIN public.d_comp AS public.comp;
CREATE DOMAIN public.d_moods AS public.mood[];
CREATE DOMAIN public.d_int AS integer;
"""
PINNED = {
    "public.mood": ("'happy'", ""), "public.mood[]": ("'{happy}'", ""), "public.comp": ("ROW(1, 'x')", ""),
    "public.comp[]": ("ARRAY[ROW(1, 'x')::public.comp]", ""),
    "public.d_mood": ("'happy'", "::VARCHAR"), "public.d_comp": ("ROW(1, 'x')", "::VARCHAR"),
    "public.d_moods": ("'{happy}'", "::VARCHAR"), "public.floatrange": ("'[1,2)'", "::VARCHAR"),
    "public.floatmultirange": ("'{[1,2)}'", "::VARCHAR"), "public.d_int[]": ("'{1}'", "::VARCHAR[]"),
    "public.d_mood[]": ("'{happy}'", "::VARCHAR[]"), "public.floatrange[]": ("'{\"[1,2)\"}'", "::VARCHAR[]"),
    # an enum of no label, a composite of no attribute or of dropped ones only, a row type of no column, and arrays
    "public.ze": ("NULL", "::VARCHAR"), "public.zc": ("CAST(ROW() AS public.zc)", "::VARCHAR"),
    "public.zd": ("CAST(ROW() AS public.zd)", "::VARCHAR"), "public.tr0": ("CAST(ROW() AS public.tr0)", "::VARCHAR"),
    "public.v0": ("CAST(ROW() AS public.v0)", "::VARCHAR"), "public.ze[]": ("NULL", "::VARCHAR[]"),
    "public.zc[]": ("ARRAY[CAST(ROW() AS public.zc)]", "::VARCHAR[]"),
}
# Of those, the kinds the check takes as no type DuckDB reads with no cast, though an enum's or a composite's.
NO_LABEL_OR_ATTRIBUTE = {"public.ze", "public.zc", "public.zd", "public.tr0", "public.v0", "public.ze[]", "public.zc[]"}


def test_duckdb_reads_with_no_cast_exactly_the_kinds_of_column_the_check_lets_a_role_own():
    """Through a DuckDB database of its own, the scanner loaded as an adapter loads it and nothing of mnemiq's checking:
    the COPY each column of each kind is read by, as DuckDB's record of what it sends holds it; and the type DuckDB
    records for it. A kind DuckDB starts casting, or stops casting, fails here, as does one whose reading the check's
    facts disagree with, so the check is re-measured with any DuckDB that changes how it reads a type."""
    from mnemiq.adapters import pg_projection

    world = World(server_dsn(), PINNED_TYPES + "".join(
        f"CREATE TABLE public.t_{i} (id int, c {kind}); INSERT INTO public.t_{i} VALUES (1, {value});\n"
        for i, (kind, (value, _)) in enumerate(PINNED.items())))
    con = duckdb.connect()
    try:
        duckdb_module.load_extension(con, "postgres", local_only=False)
        _record(con)
        con.execute(f"ATTACH {duckdb_module.attach_literal(world.as_reader)} AS p (TYPE POSTGRES, READ_ONLY)")
        tables = [f"t_{i}" for i in range(len(PINNED))]
        with psycopg.connect(world.as_reader, autocommit=True) as pg:
            facts = pg_projection.facts_from_rows(pg.execute(pg_projection.column_facts_statement(tables)).fetchall())
        for i, (kind, (_, cast)) in enumerate(PINNED.items()):
            con.execute("CALL truncate_duckdb_logs()")
            con.execute(f"SELECT c FROM p.public.t_{i}").fetchall()
            sent = [" ".join(q.split()) for (q,) in con.execute(
                "SELECT query FROM duckdb_logs_parsed('PostgresQueryLog')").fetchall()]
            assert f'COPY (SELECT "c"{cast} FROM "public"."t_{i}" ) TO STDOUT (FORMAT "binary");' in sent, (kind, sent)
            (recorded,), = con.execute(f"SELECT data_type FROM duckdb_columns() WHERE database_name = 'p' "
                                       f"AND table_name = 't_{i}' AND column_name = 'c'").fetchall()
            fact = facts[("public", f"t_{i}", "c")]
            assert not fact.owners_trusted, kind  # a role's type: read only as it is
            uncast = fact.uncast is not None and pg_projection.reads_uncast(recorded, fact.uncast, fact.of_an_array)
            assert uncast is (cast == ""), (kind, fact, recorded)
            if kind in NO_LABEL_OR_ATTRIBUTE:
                assert fact.uncast is None, (kind, fact)
    finally:
        con.close()
        world.drop()


# Built-in types left out of the list of those DuckDB 1.5.4 reads with no cast: it reads each through a cast.
CAST_READ_BUILTINS = ["name", "inet", "money", "xml", "int4range", "tsvector", "bit(3)", "inet[]", "int4range[]"]
# Built-in types DuckDB 1.5.4 reads with no cast but records exactly as it records a column it reads through a cast,
# where PostgreSQL holds no cast of its own from the type to the one DuckDB would cast it to, so the type's owner can
# make one: left out too, and decided as a column read through a cast.
RECORDED_AS_CAST_READ = ["json", "jsonb", "json[]", "jsonb[]", "text[]", "character(12)[]"]
_AS_A_CAST_READ = "recorded as a cast read"
# Listed types under type modifiers, from none to the extremes: (the type as written, its oid, whether an array). DuckDB
# records each of these as its type's reading, a numeric's by its digits, but for the one of a scale below 0, which it
# does not read right (`pg_projection._read_as`); so a record of any other of them that is not its reading is DuckDB's
# record not being the source's.
MODIFIED_NATIVES = [
    ("varchar(3)", 1043, False), ("character(12)", 1042, False), ("float(1)", 700, False), ("float(30)", 701, False),
    ("numeric(10,2)", 1700, False), ("numeric(50,2)", 1700, False), ("numeric(5,-2)", 1700, False),
    ("time(3)", 1083, False), ("timetz(2)", 1266, False), ("timestamp(0)", 1114, False),
    ("timestamptz(6)", 1184, False), ("interval(3)", 1186, False), ("interval day to second(2)", 1186, False),
    ("varchar(3)[]", 1043, True), ("numeric(10,2)[]", 1700, True), ("timestamp(3)[]", 1114, True),
    ("interval(2)[]", 1186, True), ("integer[][]", 23, True)]


def _no_cast_a_role_can_make(con: psycopg.Connection, source: int, target: int) -> bool:
    """Whether nothing a role can make changes what PostgreSQL runs to cast the type `source` to the type `target`
    (oids), as `con`'s superuser finds it: they are one type, so PostgreSQL resolves no cast; or PostgreSQL holds a
    cast from one to the other made by initdb, which DROP CAST refuses and CREATE CAST cannot make a second of (each
    tried in a transaction rolled back)."""
    if source == target:
        return True
    if not con.execute(f"SELECT 1 FROM pg_catalog.pg_cast WHERE castsource = {int(source)} "
                       f"AND casttarget = {int(target)} AND oid < 16384").fetchall():
        return False
    named = dict(con.execute("SELECT CAST(oid AS bigint), CAST(typname AS text) FROM pg_catalog.pg_type "
                             f"WHERE oid = ANY (ARRAY[{int(source)}, {int(target)}]::oid[])").fetchall())
    pair = pgsql.SQL("({} AS {})").format(*(pgsql.Identifier("pg_catalog", named[oid]) for oid in (source, target)))
    for ddl in (pgsql.SQL("DROP CAST {}").format(pair), pgsql.SQL("CREATE CAST {} WITH INOUT").format(pair)):
        try:
            with con.transaction(force_rollback=True):
                con.execute(ddl)
        except psycopg.Error:
            continue
        return False
    return True


_CAST_TARGET = "a type the scanner casts to"


def test_duckdb_reads_with_no_cast_exactly_the_built_in_types_the_check_reads_as_they_are():
    """Through a DuckDB database of its own, the scanner loaded as an adapter loads it: a column of each built-in type
    `pg_projection.NATIVE_BUILTINS` lists, and an array of each `NATIVE_ARRAY_ELEMENTS` lists, is sent as it is, no cast
    in its COPY; DuckDB's record of it is the reading the check takes for its own (`reads_uncast`), under a type
    modifier too (`MODIFIED_NATIVES`), but for a numeric of a scale below 0; and the facts mark it so.
    A column DuckDB reads through a cast is cast to the type DuckDB records it as, the reading of a type the scanner casts to (`pg_projection.CAST_TARGETS`), each of which
    some such column is cast to; so where a listed type's reading is one of those, a column of it whose record DuckDB
    kept from a type it casts is sent that cast, and for every listed type and every listed array the two are one type,
    or PostgreSQL holds a cast between them made by initdb that DROP CAST refuses and CREATE CAST cannot make a second
    of (`_no_cast_a_role_can_make`). A column
    of a built-in type left out of them is not so marked, and is checked as one read through a cast; and json, jsonb and
    the arrays of text and of char(n), sent as they are but recorded exactly as a column read through a cast (inet's,
    inet[]'s), with no such cast of PostgreSQL's, are not so marked either. A DuckDB that reads a built-in type
    otherwise fails here."""
    from mnemiq.adapters import pg_projection

    probe = World(server_dsn())
    try:
        listed = sorted(pg_projection.NATIVE_BUILTINS)
        named = dict(probe.run("SELECT CAST(oid AS bigint), pg_catalog.format_type(oid, NULL) FROM pg_catalog.pg_type "
                               f"WHERE oid = ANY (ARRAY{listed}::oid[])"))
        targets = [kind for (kind,) in probe.run(
            "SELECT pg_catalog.format_type(oid, NULL) FROM pg_catalog.pg_type "
            f"WHERE oid = ANY (ARRAY{sorted(pg_projection.CAST_TARGETS.values())}::oid[])")]
    finally:
        probe.drop()
    kinds = [(named[oid], oid, False) for oid in listed]
    kinds += [(f"{named[oid]}[]", oid, True) for oid in sorted(pg_projection.NATIVE_ARRAY_ELEMENTS)]
    kinds += MODIFIED_NATIVES
    kinds += [(kind, None, kind.endswith("[]")) for kind in CAST_READ_BUILTINS]
    kinds += [(kind, _AS_A_CAST_READ, kind.endswith("[]")) for kind in RECORDED_AS_CAST_READ]
    kinds += [(kind, _CAST_TARGET, kind.endswith("[]")) for kind in targets]
    tables = [f"k_{i}" for i in range(len(kinds))]
    world = World(server_dsn(), "".join(f"CREATE TABLE public.{table} (id int, c {kind}); "
                                        f"INSERT INTO public.{table} VALUES (1, NULL);\n"
                                        for table, (kind, _, _) in zip(tables, kinds, strict=True)))
    sent: list[list[str]] = []
    recorded: list[str] = []
    con = duckdb.connect()
    try:
        duckdb_module.load_extension(con, "postgres", local_only=False)
        _record(con)
        con.execute(f"ATTACH {duckdb_module.attach_literal(world.as_reader)} AS p (TYPE POSTGRES, READ_ONLY)")
        with psycopg.connect(world.as_reader, autocommit=True) as pg:
            facts = pg_projection.facts_from_rows(pg.execute(pg_projection.column_facts_statement(tables)).fetchall())
            live = dict(pg.execute(
                "SELECT CAST(c.relname AS text), CAST(a.atttypid AS bigint) FROM pg_catalog.pg_attribute AS a "
                "JOIN pg_catalog.pg_class AS c ON c.oid = a.attrelid "
                "WHERE a.attname = 'c' AND CAST(c.relname AS text) = ANY (%s)", (tables,)).fetchall())
        for table in tables:
            con.execute("CALL truncate_duckdb_logs()")
            con.execute(f"SELECT c FROM p.public.{table}").fetchall()
            sent.append([" ".join(q.split()) for (q,) in con.execute(
                "SELECT query FROM duckdb_logs_parsed('PostgresQueryLog')").fetchall()])
            (record,), = con.execute(f"SELECT data_type FROM duckdb_columns() WHERE database_name = 'p' "
                                     f"AND table_name = '{table}' AND column_name = 'c'").fetchall()
            recorded.append(record)
    finally:
        con.close()
    try:
        # The reading of each type the scanner casts to; a column DuckDB reads through a cast is cast to its record,
        # which is one of those, and each of those is the type some such column is cast to.
        cast_to = {recorded[i]: live[tables[i]] for i, (_, oid, _) in enumerate(kinds) if oid == _CAST_TARGET}
        for i, (kind, oid, _) in enumerate(kinds):
            if oid is None:
                cast = f'COPY (SELECT "c"::{recorded[i]} FROM "public"."{tables[i]}" ) TO STDOUT (FORMAT "binary");'
                assert cast in sent[i], (kind, recorded[i], sent[i])
                assert recorded[i] in cast_to, (kind, recorded[i], cast_to)
        assert {recorded[i] for i, (_, oid, _) in enumerate(kinds) if oid is None} == set(cast_to), cast_to
        # Each listed type and array, and each left out as recorded like a cast read, whose reading is one DuckDB
        # casts a column to: whether a role can make a cast between it and the type cast to.
        with psycopg.connect(world.dsn, autocommit=True) as su:
            held = {i: _no_cast_a_role_can_make(su, live[tables[i]], cast_to[recorded[i]])
                    for i, (_, oid, _) in enumerate(kinds)
                    if (isinstance(oid, int) or oid == _AS_A_CAST_READ) and recorded[i] in cast_to}
    finally:
        world.drop()
    failing = {kinds[i][0]: recorded[i] for i, held_ in held.items() if isinstance(kinds[i][1], int) and not held_}
    assert not failing, f"listed, yet a role can make the cast DuckDB may send for it: {failing}"
    assert any(isinstance(kinds[i][1], int) for i in held), held
    first = {kind: i for i, (kind, oid, _) in reversed(list(enumerate(kinds))) if oid is None}
    for i, (kind, oid, array) in enumerate(kinds):
        fact = facts[("public", tables[i], "c")]
        as_it_is = f'COPY (SELECT "c" FROM "public"."{tables[i]}" ) TO STDOUT (FORMAT "binary");' in sent[i]
        if oid is None:
            assert fact.uncast is None, (kind, fact)
        elif oid == _AS_A_CAST_READ:
            assert as_it_is, (kind, sent[i])
            assert fact.uncast is None, (kind, fact)
            assert recorded[i] == recorded[first["inet[]" if array else "inet"]], (kind, recorded[i])
            assert held[i] is False, kind  # PostgreSQL holds no cast of its own for it: why it is left out
        elif oid != _CAST_TARGET:
            assert as_it_is, (kind, sent[i])
            assert fact.uncast == f"builtin:{oid}" and fact.of_an_array is array, (kind, fact)
            reads = pg_projection.reads_uncast(recorded[i], fact.uncast, fact.of_an_array, fact.modifier)
            # numeric(5,-2) is sent as it is, and DuckDB has no decimal for its digits
            assert reads is (kind != "numeric(5,-2)"), (kind, recorded[i])


def test_the_ci_job_with_a_postgresql_server_runs_this_module():
    workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "postgres-keys.yml"
    runs = [line.split() for line in workflow.read_text().splitlines() if line.lstrip().startswith("- run:")]
    assert any(f"tests/{Path(__file__).name}" in run for run in runs), runs

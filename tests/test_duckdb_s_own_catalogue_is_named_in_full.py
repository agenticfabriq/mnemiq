"""mnemiq names DuckDB's catalogue functions in full and reads them outside the source's schema, so a relation or macro
of the source's with one of those names does not take their place.

A source's tables, columns, views and functions are read from DuckDB's own catalogue, on the connection the source is
attached to: each function there is named with its catalog and schema, `system.main.duckdb_columns()`, no view of
DuckDB's is read, and the cursor's search path is reset first. The sources here use every name DuckDB gives its own
catalogue for tables, views and functions of their own, and each reading answers what the source holds, those among it
like any other.

The last tests hold every reading to that rule, the ones made by a method added later too: they read what each public
call of an adapter sends from DuckDB's own log of it, and each statement as DuckDB's parser reads it.

The PostgreSQL cases run on the server MNEMIQ_TEST_PG_KEYS_DSN names; without it they skip, or fail where
MNEMIQ_TEST_PG_KEYS_REQUIRED is 1 (`tests/pg_server.py`).
"""

from __future__ import annotations

import inspect
import json
import re
import sqlite3
import uuid
from pathlib import Path
from types import SimpleNamespace

import duckdb
import psycopg
import pytest

from mnemiq.adapters import duckdb as duckdb_module
from mnemiq.adapters import federated as federated_module
from mnemiq.adapters.duckdb import DuckDBAdapter
from mnemiq.adapters.federated import FederatedAdapter
from mnemiq.adapters.resolve import adapter_for
from mnemiq.config import SourceSpec
from mnemiq.duckdb_extensions import ExtensionNotInstalled
from tests.pg_server import server_dsn
from tests.test_a_postgresql_column_duckdb_casts_runs_no_role_code import RAISES, RECORDS, _cast_function
from tests.test_a_postgresql_source_is_sent_no_filter import SHAPES, _attached, _ran
from tests.test_a_postgresql_statement_is_decided_with_its_own_operators_and_casts import World

CATALOGUE = duckdb.connect()  # DuckDB's own catalogue, on a connection nothing is attached to


def _catalogue_relations() -> dict[str, list[tuple[str, str]]]:
    """Each name DuckDB gives a relation of its own catalogue saying what a database holds, one with a column for the
    database's name: a function of no argument or a view, with its columns and their types."""
    named = {}
    for schema, name, call in CATALOGUE.execute(
            "SELECT schema_name, view_name, '' FROM system.main.duckdb_views() WHERE internal UNION ALL "
            "SELECT DISTINCT schema_name, function_name, '()' FROM system.main.duckdb_functions() WHERE internal "
            "AND function_type = 'table' AND starts_with(function_name, 'duckdb_') ORDER BY ALL").fetchall():
        try:
            described = CATALOGUE.execute(f'DESCRIBE FROM system."{schema}"."{name}"{call}').fetchall()
        except duckdb.Error:  # a function that takes an argument
            continue
        columns = [(column, kind) for column, kind, *_ in described]
        if {"database_name", "table_catalog", "constraint_catalog", "catalog_name"} & {column for column, _ in columns}:
            named[name] = columns
    return named


RELATIONS = _catalogue_relations()
WORDS = {"postgres": "text", "sqlite": "TEXT", "duckdb": "VARCHAR"}
COUNTS = {"postgres": "bigint", "sqlite": "INTEGER", "duckdb": "BIGINT"}
FLAGS = {"postgres": "boolean", "sqlite": "INTEGER", "duckdb": "BOOLEAN"}


def _cells(name: str, engine: str, catalog: str, schema: str) -> list[tuple[str, str, str]]:
    """The columns of the source's own relation `name` in `engine`, those DuckDB's has: each with its type and one
    value, the catalog and schema the source is read in where the column names one, else a word, a one or a false."""
    cells = []
    for column, kind in RELATIONS[name]:
        if kind == "BOOLEAN":
            cells.append((column, FLAGS[engine], "0" if engine == "sqlite" else "false"))
        elif kind in ("BIGINT", "INTEGER", "UBIGINT"):
            cells.append((column, COUNTS[engine], "1"))
        else:
            word = {"database_name": catalog, "schema_name": schema}.get(column, "other")
            cells.append((column, WORDS[engine], f"'{word}'"))
    return cells


def _made(name: str, form: str, engine: str, catalog: str, schema: str, where: str = "", word: str | None = None) -> str:
    """The statements making `name` a table, or a view, of the source's own, holding one row; its columns of words of
    the type `word` where one is given."""
    cells = [(column, word if word and kind == WORDS[engine] else kind, value)
             for column, kind, value in _cells(name, engine, catalog, schema)]
    if form == "view":
        body = ", ".join(f'CAST({value} AS {kind}) AS "{column}"' for column, kind, value in cells)
        return f'CREATE VIEW {where}"{name}" AS SELECT {body};\n'
    columns = ", ".join(f'"{column}" {kind}' for column, kind, _ in cells)
    values = ", ".join(value for *_, value in cells)
    return f'CREATE TABLE {where}"{name}" ({columns});\nINSERT INTO {where}"{name}" VALUES ({values});\n'


BASE = "CREATE TABLE t (id integer, c text, n decimal(10, 2));\nCREATE VIEW v AS SELECT id FROM t;\n"


def _file(engine: str, tmp_path: Path, ddl: str, name: str = "source") -> str:
    path = str(tmp_path / f"{name}.{engine}")
    if engine == "sqlite":
        con = sqlite3.connect(path)
        con.executescript(ddl)
    else:
        con = duckdb.connect(path)
        con.execute(ddl)
    con.close()
    return path


def _of_file(engine: str, path: str) -> DuckDBAdapter:
    """A DuckDB file is trusted here: its views and macros are listed and its functions called, which is what is asked."""
    return DuckDBAdapter.sqlite(path) if engine == "sqlite" else DuckDBAdapter.duckdb(path, trust_views=True)


def _holds(adapter, before: dict, names: dict[str, list[str]]) -> None:
    """`adapter` lists what the source listed `before`, and each of `names` with its own columns in their order; and
    reads each table's columns alone as the whole listing holds them."""
    listed = adapter.list_columns()
    assert [row for row in listed if row[0] not in names] == before["list_columns"]
    for name, columns in names.items():
        assert [column for table, column, _ in listed if table == name] == columns, name
    for table in ("t", *names):
        assert adapter.table_columns(table) == [row for row in listed if row[0] == table]
    tables = adapter.introspect()
    assert len(tables) == len(set(tables)) and set(tables) == set(before["introspect"]) | set(names)


def _before(adapter) -> dict:
    answers = {"list_columns": adapter.list_columns(), "introspect": adapter.introspect()}
    assert ("t", "id") in [row[:2] for row in answers["list_columns"]] and {"t", "v"} <= set(answers["introspect"])
    return answers


# ---- the names of a source's tables and views ------------------------------------------------------------------------

@pytest.mark.parametrize("form", ["table", "view"])
@pytest.mark.parametrize("engine", ["sqlite", "duckdb"])
def test_a_file_s_listing_is_its_own_tables_and_columns_whatever_their_names(engine, form, tmp_path):
    """DuckDB lists a SQLite view among a source's tables, and none of its columns."""
    no_columns = engine == "sqlite" and form == "view"
    catalog = {"sqlite": "s", "duckdb": "d"}[engine]
    before = _before(_of_file(engine, _file(engine, tmp_path, BASE, "plain")))
    made = "".join(_made(name, form, engine, catalog, "main") for name in RELATIONS)
    adapter = _of_file(engine, _file(engine, tmp_path, BASE + made))
    _holds(adapter, before, {name: [] if no_columns else [column for column, _ in columns]
                             for name, columns in RELATIONS.items()})


POSTGRES_BASE = "CREATE TABLE {0}.t (id integer, c text, n numeric(10, 2));\nCREATE VIEW {0}.v AS SELECT id FROM {0}.t;\n"
ALL_READ = "GRANT USAGE ON SCHEMA {0} TO PUBLIC;\nGRANT SELECT ON ALL TABLES IN SCHEMA {0} TO PUBLIC;\n"


@pytest.fixture
def worlds():
    made: list[World] = []

    def make(ddl: str) -> World:
        made.append(World(server_dsn(), ddl))
        return made[-1]

    yield make
    for world in made:
        world.drop()


def _run(world: World, ddl: str) -> None:
    with psycopg.connect(world.as_maker, autocommit=True) as con:
        con.execute(ddl)


@pytest.mark.parametrize("form", ["table", "view"])
@pytest.mark.parametrize("held_in", ["the schema read", "a schema main"])
@pytest.mark.parametrize("schema", ["public", "sales"])
def test_a_postgresql_source_s_listing_is_its_own_tables_and_columns_whatever_their_names(worlds, schema, held_in, form):
    """The source as a deployment names it, in the schema it is configured with; the relations made there, listed like
    any other, or in a schema `main` beside it, which the listing does not read."""
    world = worlds(("" if schema == "public" else f"CREATE SCHEMA {schema};\n") + "CREATE SCHEMA main;\n"
                   + ("DROP TABLE IF EXISTS public.t, public.v;\n" if schema == "public" else "")
                   + POSTGRES_BASE.format(schema) + ALL_READ.format(schema))
    spec = SourceSpec(id="names", kind="postgres", target=world.as_reader, catalog="src", schema=schema)
    before = _before(adapter_for(spec, statement_timeout_s=30))
    where = schema if held_in == "the schema read" else "main"
    _run(world, "".join(_made(name, form, "postgres", "src", schema, f"{where}.") for name in RELATIONS)
         + ALL_READ.format(where))
    held = {name for name, in world.run("SELECT relname FROM pg_catalog.pg_class AS c JOIN pg_catalog.pg_namespace AS n "
                                        f"ON n.oid = c.relnamespace WHERE n.nspname = '{where}'")}
    assert held >= set(RELATIONS)
    adapter = adapter_for(spec, statement_timeout_s=30)
    _holds(adapter, before, {} if where == "main" else
           {name: [column for column, _ in columns] for name, columns in RELATIONS.items()})


@pytest.mark.parametrize("shape", SHAPES)
def test_a_listing_reads_no_row_of_a_postgresql_source(worlds, shape):
    """A listing is read from DuckDB's catalogue alone: whatever the source's tables are named, and whatever the types
    of their columns, DuckDB sends the source no read of one while the listing is made."""
    writable = shape.endswith("writable")
    labels = ", ".join(f"'{word}'" for word in ("src", "fa", "public", "other"))
    world = worlds(f"CREATE TYPE public.word AS ENUM ({labels});\nCREATE DOMAIN public.d_word AS public.word;\n"
                   "CREATE TABLE public.ran (v text);\nGRANT INSERT ON public.ran TO PUBLIC;\n"
                   + "".join(_made(name, "table", "postgres", "fa" if shape.startswith("fed") else "src", "public",
                                   "public.", "public.d_word") for name in RELATIONS)
                   + _cast_function("public.word", "varchar", RECORDS if writable else RAISES))
    word_as_text = "SELECT CAST(CAST('other' AS public.word) AS varchar)"
    if writable:
        assert world.run(word_as_text) == [("other",)] and _ran(world) == 1
    else:
        with pytest.raises(psycopg.errors.RaiseException):
            world.run(word_as_text)
    adapter, _prefix = _attached(shape, world.as_reader)
    answers: list[list] = []
    sent = _sent_to_the_source(adapter, lambda: answers.extend([
        adapter.list_columns(), adapter.table_columns("t"),
        *([adapter.introspect()] if shape.startswith("single") else [])]))
    assert _ran(world) == 0
    assert not [statement for statement in sent if "COPY" in statement], sent
    assert all(answers), answers


@pytest.mark.parametrize("shape", [shape for shape in SHAPES if shape.startswith("single")])
def test_a_listing_of_columns_sends_a_postgresql_source_no_query_of_its_catalogue(worlds, shape):
    """DuckDB holds the source's tables from the adapter's making, and a listing of their columns runs outside the
    source's schema, where DuckDB asks the source for no name of its own; nor do the lists of functions. DuckDB's log of
    what it asks a source then holds nothing but how long the call's connection waits for a lock, in a transaction begun
    and ended: what its pool sends to check and to clear a connection is not in it."""
    alone = re.compile(r"\{'query': '?(?:BEGIN[^;]*;\nSET LOCAL lock_timeout = 0|COMMIT|ROLLBACK)'?, 'duration_ms': \d+\}")
    adapter, _prefix = _attached(shape, worlds("CREATE TABLE public.own (id integer);\n").as_reader)
    answers: list[list] = []
    for call in (adapter.list_columns, lambda: adapter.table_columns("own"), adapter.user_functions,
                 adapter.builtin_functions, adapter.reachable_user_functions):
        sent = _sent_to_the_source(adapter, lambda call=call: answers.append(call()))
        assert [statement for statement in sent if not alone.fullmatch(statement)] == [], sent
    assert ("own", "id", "INTEGER") in answers[0] and answers[1] == [("own", "id", "INTEGER")]


def _sent_to_the_source(adapter, call) -> list[str]:
    """What DuckDB's PostgreSQL scanner sent while `call` ran, from DuckDB's log of it (`_attached` turns it on)."""
    con = adapter._con.cursor()  # no source's schema in use on it
    con.execute("CALL system.main.truncate_duckdb_logs()")
    call()
    return [query for query, in con.execute(
        "SELECT message FROM system.main.duckdb_logs() WHERE type = 'PostgresQueryLog'").fetchall()]


def test_the_record_of_what_a_postgresql_source_is_sent_holds_a_read_of_a_table(worlds):
    """`_sent_to_the_source` holds the scanner's read of a table: finding none in it is not a record that is empty."""
    world = worlds("CREATE TABLE public.seen (id integer);\nINSERT INTO public.seen VALUES (1);\n")
    adapter, _prefix = _attached("single read-only", world.as_reader)
    assert any("COPY" in s and "seen" in s for s in _sent_to_the_source(
        adapter, lambda: adapter.execute("SELECT id FROM seen")))


# ---- the names of a DuckDB file's functions --------------------------------------------------------------------------

DOCUMENTED = BASE + """
CREATE TABLE t2 (id integer);
CREATE MACRO doubled(x) AS x * 2;
COMMENT ON TABLE t IS 'the table t'; COMMENT ON TABLE t2 IS 'the table t2';
COMMENT ON COLUMN t.c IS 'the column c'; COMMENT ON COLUMN t2.id IS 'the column id';
CREATE SCHEMA apart; CREATE VIEW apart.w AS SELECT 1 AS one;
CREATE SCHEMA mnemiq;
CREATE TABLE mnemiq.copy_state AS SELECT 'complete' AS state;
CREATE TABLE mnemiq.copy_source AS SELECT 'db/SHOP' AS target, 'APP' AS owner, 'PDB1' AS con_name;
CREATE TABLE mnemiq.declared_keys AS SELECT 't' AS from_table, 'id' AS from_column, 't2' AS to_table, 'id' AS to_column,
  'k' AS constraint_name, 1 AS position;
"""
READINGS = {
    "introspect": lambda a: a.introspect(), "list_columns": lambda a: a.list_columns(),
    "table_columns": lambda a: a.table_columns("t"), "comments": lambda a: a.comments(["t"]),
    "foreign_keys": lambda a: a.foreign_keys(), "copy_state": lambda a: a.copy_state(),
    "copied_from": lambda a: a.copied_from(), "database_name": lambda a: a.database_name(),
    "view_definitions": lambda a: a.view_definitions(), "builtin_functions": lambda a: sorted(a.builtin_functions()),
}


def test_the_rows_a_duckdb_file_holds_are_read_with_it_in_use(tmp_path):
    """A file's record of its copy and its declared keys are rows of its own, found in DuckDB's catalogue and then read
    as a statement reads a table: here each is a view, whose rows depend on the catalog in use."""
    path = _file("duckdb", tmp_path, BASE + """
CREATE SCHEMA mnemiq;
CREATE VIEW mnemiq.copy_state AS SELECT 'copying' AS state WHERE current_database() = 'src';
CREATE VIEW mnemiq.copy_source AS SELECT 'db/SHOP' AS target, 'APP' AS owner WHERE current_database() = 'src';
CREATE VIEW mnemiq.declared_keys AS SELECT 't' AS from_table, 'id' AS from_column, 't2' AS to_table, 'id' AS to_column,
  'k' AS constraint_name, 1 AS position WHERE current_database() = 'src';
""")
    con = duckdb.connect(path)  # its catalog has the file's name there
    assert con.execute("FROM mnemiq.copy_state").fetchall() == con.execute("FROM mnemiq.declared_keys").fetchall() == []
    con.close()
    adapter = adapter_for(SourceSpec(id="rows", kind="duckdb", target=path, catalog="src", schema="main", trust_views=True))
    assert adapter.copy_state() == "copying" and adapter.copied_from() == ("db/SHOP", "APP", None)
    assert adapter.foreign_keys() == [("t", "id", "t2", "id", "k")]


def test_a_function_of_a_duckdb_file_takes_the_place_of_none_a_reading_calls(tmp_path):
    """The file defines a function of its own under each name DuckDB gives one of its functions, those written as
    operators included: each reading answers as it does without them, and the file's own functions are those."""
    names = CATALOGUE.execute(
        "SELECT function_name, bool_or(function_type LIKE 'table%') FROM system.main.duckdb_functions() WHERE internal "
        "AND function_type <> 'pragma' GROUP BY 1 ORDER BY 1").fetchall()
    path = _file("duckdb", tmp_path, DOCUMENTED, "plain")
    plain = _of_file("duckdb", path)
    before = {name: read(plain) for name, read in READINGS.items()}
    assert before["comments"] == ({"t": "the table t"}, {("t", "c"): "the column c"})
    assert before["foreign_keys"] == [("t", "id", "t2", "id", "k")] and before["copy_state"] == "complete"
    assert before["copied_from"] == ("db/SHOP", "APP", "PDB1") and before["database_name"] is None
    assert before["view_definitions"] == [("v", "CREATE VIEW v AS SELECT id FROM t;", "duckdb")]
    assert plain.user_functions() == plain.reachable_user_functions() == ["doubled"]
    plain.close()

    con = duckdb.connect(path)
    for name, of_rows in names:
        quoted = '"' + name.replace('"', '""') + '"'
        con.execute(f"CREATE MACRO main.{quoted}() AS TABLE SELECT 'other' AS other" if of_rows else
                    f"CREATE MACRO main.{quoted}(a) AS 'other', (a, b) AS 'other'")
    con.close()
    adapter = _of_file("duckdb", path)
    for name, read in READINGS.items():
        assert read(adapter) == before[name], name
    own = {name.lower() for name, _ in names} | {"doubled"}
    assert set(adapter.user_functions()) == set(adapter.reachable_user_functions()) == own


# ---- the rows the readings answer --------------------------------------------------------------------------------------

def test_the_relations_read_hold_the_rows_of_information_schema_s_in_their_order(tmp_path):
    """The two relations mnemiq reads its tables and columns from hold, on a connection no source's schema is in use on,
    what `information_schema.columns` and `information_schema.tables` do, in the same order: over every catalog attached,
    DuckDB's own included, with tables, views, temporary ones and generated columns in each."""
    con = duckdb.connect()
    con.execute("INSTALL sqlite; LOAD sqlite;")
    ddl = ('CREATE TABLE "Mixed Case" (b integer, "A" text, a2 decimal(18, 3)); CREATE TABLE a (id integer);\n'
           "CREATE TABLE g (id integer, twice integer GENERATED ALWAYS AS (id * 2)); CREATE VIEW z AS SELECT * FROM a;\n"
           "CREATE VIEW b AS SELECT * FROM g;\n")
    con.execute(f"ATTACH '{_file('sqlite', tmp_path, ddl)}' AS lite (TYPE sqlite)")
    con.execute(f"ATTACH '{_file('duckdb', tmp_path, ddl + 'CREATE SCHEMA other; CREATE TABLE other.a (id integer);')}' "
                "AS duck")
    con.execute("CREATE TEMP TABLE kept (id integer); CREATE TEMP VIEW seen AS SELECT 1 AS one; CREATE TABLE here (l "
                "integer[], s STRUCT(a integer, b varchar), m MAP(varchar, integer), e ENUM('x', 'y'))")
    columns = con.execute("SELECT database_name, schema_name, table_name, column_name, column_index, data_type "
                          f"FROM {duckdb_module.COLUMNS}").fetchall()
    assert columns == con.execute("SELECT table_catalog, table_schema, table_name, column_name, ordinal_position, "
                                  "data_type FROM information_schema.columns").fetchall()
    relations = con.execute(f"SELECT database_name, schema_name, table_name FROM {duckdb_module.RELATIONS}").fetchall()
    assert relations == con.execute("SELECT table_catalog, table_schema, table_name FROM information_schema.tables"
                                    ).fetchall()
    assert {("temp", "main", "kept"), ("temp", "main", "seen"), ("duck", "main", "g"), ("lite", "main", "z"),
            ("duck", "other", "a"), ("memory", "main", "here")} <= set(relations)


# ---- what every reading sends ------------------------------------------------------------------------------------------

# How each public call of an adapter that reads or runs a statement is made here, `close` last. One the adapters gain is
# not among them, and fails `test_every_public_call_is_made_here` until it is: so its statements are held to the rule too.
CALLS = {
    "introspect": (), "list_columns": (), "table_columns": ("t",), "comments": (["t"],), "foreign_keys": (),
    "copy_state": (), "copied_from": (), "database_name": ("fa",), "user_functions": (), "reachable_user_functions": (), "builtin_functions": (),
    "view_definitions": (), "target_facts": (["t", "fa.t"],), "execute": ("SELECT id FROM {t}",),
    "execute_arrow": ("SELECT id FROM {t}",), "execute_write": ("SELECT id FROM {t}", ["fa"]),
    "source_unavailable": (ValueError("no"),), "close": (),
}
OTHERWISE = {"postgres", "duckdb", "sqlite", "functions_cover_view_bodies", "dialect", "why_not_reported"}
# What a statement that is no query may begin with: none of them reads DuckDB's catalogue.
NO_QUERY = ("ATTACH", "DETACH", "USE", "SET", "RESET", "BEGIN", "COMMIT", "ROLLBACK", "INSTALL", "LOAD",
            "CALL PG_CLEAR_CACHE()", "CALL POSTGRES_EXECUTE('", "CREATE TEMPORARY SECRET", "DROP SECRET",
            "PRAGMA DISABLE_OPTIMIZER", "PRAGMA ENABLE_OPTIMIZER")
VIEWS = {name for name, in CATALOGUE.execute(
    "SELECT view_name FROM system.main.duckdb_views() WHERE internal").fetchall()}
OF_ROWS = {name for name, in CATALOGUE.execute(
    "SELECT function_name FROM system.main.duckdb_functions() WHERE internal AND function_type LIKE 'table%'").fetchall()}
OWN = {name for name in VIEWS | OF_ROWS if name.startswith(("duckdb_", "pragma_"))} | {"information_schema"}


@pytest.mark.parametrize("adapter", [DuckDBAdapter, FederatedAdapter])
def test_every_public_call_is_made_here(adapter):
    public = {name for name, _ in inspect.getmembers(adapter) if not name.startswith("_")}
    assert public <= CALLS.keys() | OTHERWISE, f"say in CALLS how each is made: {public - CALLS.keys() - OTHERWISE}"


def _parts(statement: str) -> list[dict] | None:
    """Each part of `statement` as DuckDB's parser reads it, or None for one it gives no tree of: a PRAGMA, a SET."""
    statement = statement.removeprefix("EXPLAIN (FORMAT JSON) ")  # the check's plan of a statement: that statement
    tree = json.loads(CATALOGUE.execute("SELECT json_serialize_sql(?)", [statement]).fetchone()[0])
    if tree["error"]:
        return None
    parts, left = [], [tree]
    while left:
        node = left.pop()
        if isinstance(node, dict):
            parts.append(node)
        left.extend(node.values() if isinstance(node, dict) else node if isinstance(node, list) else ())
    return parts


def not_in_full(statement: str, every_function: bool) -> list[str]:
    """What `statement` reads of DuckDB's own by less than its full name: a view of its catalogue's, whatever it is
    named by, a function answering rows not named `system.main.`, a SHOW; and, where it reads the catalogue or with
    `every_function`, any function at all not named so, one an operator, a list or `IN` is read as included. A statement
    DuckDB's parser gives no tree of is one of `NO_QUERY` holding no name of the catalogue's, or is named whole."""
    parts = _parts(statement)
    if parts is None:
        words = set(re.findall(r"\w+", statement.lower()))
        return [] if statement.strip().upper().startswith(NO_QUERY) and not words & OWN else [statement]
    called = [(part["catalog"], part["schema"], part["function_name"]) for part in parts if "function_name" in part]
    of_rows = [name for *_, name in called if name.lower() in OF_ROWS]
    return ([name for catalog, schema, name in called if (catalog, schema) != ("system", "main")
             and (every_function or of_rows)]
            + [part["table_name"] for part in parts
               if part.get("type") == "BASE_TABLE" and part["table_name"].lower() in VIEWS]
            + [part["show_type"] for part in parts
               if part.get("type") == "SHOW_REF" and part["show_type"] != "DESCRIBE"])


def reads_the_catalogue(statement: str) -> set[str]:
    """The functions of DuckDB's catalogue `statement` reads, whatever their names are written with, but for its lists of
    the databases attached and of their schemas, which a call's own check reads on the cursor the call runs on: they look
    no name up."""
    return {part["function_name"].lower() for part in _parts(statement) or () if "function_name" in part
            and part["function_name"].lower() in OWN - {"duckdb_databases", "duckdb_schemas"}}


@pytest.mark.parametrize("statement", [
    "SELECT table_name FROM information_schema.tables", "SELECT * FROM system.information_schema.columns",
    "SELECT * FROM duckdb_columns", "SELECT * FROM duckdb_columns()", "SELECT * FROM main.duckdb_views()",
    "SELECT * FROM (SELECT 1) WHERE EXISTS (SELECT 1 FROM duckdb_functions())", "SHOW TABLES", "PRAGMA table_info('t')",
    "SELECT * FROM pragma_table_info('t')", "SELECT 1 FROM sqlite_master", "SELECT 1 FROM pg_catalog.pg_class",
    "SELECT lower(table_name) FROM system.main.duckdb_columns()",
    "SELECT table_name FROM system.main.duckdb_columns() WHERE contains(table_name, 'a')",
    "SET VARIABLE n = (SELECT count(*) FROM duckdb_columns())"])
def test_a_catalogue_reading_not_named_in_full_is_found(statement):
    assert not_in_full(statement, every_function=False)


@pytest.mark.parametrize("written", ["lower('a')", "'a' || 'b'", "'a' LIKE 'b'", "'a' IN ?", "[1, 2]", "main.lower('a')"])
def test_a_function_not_named_in_full_is_found(written):
    assert not_in_full(f"SELECT {written}", every_function=True)
    assert not not_in_full(f"SELECT {written}", every_function=False)


@pytest.fixture
def recorded(monkeypatch):
    """The statements an adapter made while this is in use sends on its DuckDB connection, from its making to its close,
    each with whether a source's schema is in use on the cursor it runs on: the connection writes to DuckDB's own log of
    the statements it runs, on every cursor of it, from before the adapter is given it. The answer reads that log through
    a second connection to the same database, and fails where DuckDB keeps none under this name or in this form."""
    opened = []
    real = duckdb_module.connect_duckdb

    def connect(*, local_only):
        name = f":memory:{uuid.uuid4().hex}"  # one database, which each connection naming it opens
        con = real(name, local_only=local_only)
        con.execute("CALL enable_logging('QueryLog')")
        opened.append(real(name, local_only=local_only))
        return con

    for module in (duckdb_module, federated_module):
        monkeypatch.setattr(module, "connect_duckdb", connect)

    def sent() -> list[tuple[str, bool]]:
        (witness,) = opened
        statements, in_a_source = [], set()
        for connection, statement in witness.execute(
                "SELECT c.connection_id, l.message FROM system.main.duckdb_logs() AS l JOIN "
                "system.main.duckdb_log_contexts() AS c ON c.context_id = l.context_id WHERE l.type = 'QueryLog' "
                "ORDER BY c.query_id").fetchall():
            if "duckdb_log_contexts()" in statement:
                continue
            statements.append((statement, connection in in_a_source))
            if statement.startswith("USE "):
                in_a_source.add(connection)
            elif statement == "RESET search_path":
                in_a_source.discard(connection)
        return statements

    return sent


def _held_to_the_rule(record: list[tuple[str, bool]], every_function: bool) -> None:
    assert {statement: found for statement, _ in record if (found := not_in_full(statement, every_function))} == {}
    assert {statement: read for statement, in_a_source in record
            if in_a_source and (read := reads_the_catalogue(statement))} == {}, "read with a source's schema in use"


def _names_all_in_full(adapter, recorded, table: str, every_function: bool = False) -> None:
    called = set()
    for name, args in CALLS.items():
        if name == "close":
            with pytest.raises(duckdb.Error):  # an error leaving a call reads DuckDB's catalogue too
                adapter.execute(f"SELECT no_such_column FROM {table}")
        if hasattr(adapter, name):
            getattr(adapter, name)(*(arg.format(t=table) if isinstance(arg, str) else arg for arg in args))
            called.add(name)
    record = recorded()
    sent = [statement for statement, _ in record]
    assert any(statement.startswith("ATTACH ") for statement in sent), sent  # the adapter's making is in the record
    # A source's schema in use is seen on the statements after it, by the connection the log says each ran on.
    assert any(in_a_source for _, in_a_source in record) == any(statement.startswith("USE ") for statement in sent)
    assert sum("system.main." in statement for statement in sent) >= len(called & {
        "introspect", "list_columns", "table_columns", "user_functions", "reachable_user_functions", "builtin_functions"
    }) and any("duckdb_databases()" in statement for statement in sent), sent
    _held_to_the_rule(record, every_function)


@pytest.mark.parametrize("local_only", [False, True])
@pytest.mark.parametrize("engine", ["sqlite", "duckdb"])
def test_what_an_adapter_of_a_file_sends_names_duckdb_s_catalogue_in_full(engine, local_only, tmp_path, recorded):
    """A DuckDB file can define functions, so each function any statement on one calls is named in full."""
    path = _file(engine, tmp_path, BASE if engine == "sqlite" else DOCUMENTED)
    if engine == "sqlite":  # local-only loads the extension and never downloads it
        CATALOGUE.execute("INSTALL sqlite")
    adapter = adapter_for(SourceSpec(id="names", kind=engine, target=path, catalog="src", schema="main"),
                          SimpleNamespace(local_only=local_only, superset_mode=False, pg_pool_max=None))
    if engine == "sqlite" and local_only:
        assert any("duckdb_extensions()" in statement for statement, _ in recorded())
    _names_all_in_full(adapter, recorded, "t", every_function=engine == "duckdb")


def test_what_is_read_where_an_extension_is_missing_names_duckdb_s_catalogue_in_full(tmp_path, monkeypatch, recorded):
    """An adapter that cannot load its extension says where DuckDB looks for one, read from DuckDB too."""
    real, empty = duckdb.connect, tmp_path / "extensions"
    empty.mkdir()
    monkeypatch.setattr(duckdb, "connect", lambda database=":memory:", *, config=None, **kwargs: real(
        database, config={**(config or {}), "extension_directory": str(empty)}, **kwargs))
    with pytest.raises(ExtensionNotInstalled, match=re.escape(str(empty))):
        DuckDBAdapter.sqlite(_file("sqlite", tmp_path, BASE), local_only=True)
    record = recorded()
    assert any("extension_directory" in statement for statement, _ in record), record
    _held_to_the_rule(record, every_function=True)


def test_what_a_federation_of_files_sends_names_duckdb_s_catalogue_in_full(tmp_path, recorded):
    adapter = FederatedAdapter([SourceSpec(id=c, kind="sqlite", target=_file("sqlite", tmp_path, BASE, c), catalog=c,
                                           schema="main") for c in ("fa", "fb")])
    _names_all_in_full(adapter, recorded, "fa.main.t")


@pytest.mark.parametrize("shape", ["a source alone", "a federation"])
def test_what_an_adapter_of_a_postgresql_source_sends_names_duckdb_s_catalogue_in_full(worlds, shape, recorded):
    world = worlds("CREATE TABLE public.own (id integer);\n")
    specs = [SourceSpec(id=catalog, kind="postgres", target=world.as_reader, catalog=catalog, schema="public")
             for catalog in ("fa", "fb")]
    alone = shape == "a source alone"
    adapter = adapter_for(specs[0], statement_timeout_s=30) if alone else FederatedAdapter(specs, statement_timeout_s=30)
    _names_all_in_full(adapter, recorded, "own" if alone else "fa.public.own")


def test_the_ci_job_with_a_postgresql_server_runs_this_module():
    workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "postgres-keys.yml"
    runs = [line.split() for line in workflow.read_text().splitlines() if line.lstrip().startswith("- run:")]
    assert any(f"tests/{Path(__file__).name}" in run for run in runs), runs

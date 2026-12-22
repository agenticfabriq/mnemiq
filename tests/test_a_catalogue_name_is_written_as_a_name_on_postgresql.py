"""A table or column name read from a PostgreSQL source's catalogue reaches PostgreSQL as that one name, in every
statement enrichment and value harvesting build from it, through DuckDB's attachment and on PostgreSQL directly.

The cases of `test_a_catalogue_name_is_written_as_a_name.py`, on a database this module makes on the server
MNEMIQ_TEST_PG_KEYS_DSN names and drops when done (`tests/pg_server.py`: skipped without it, failed without it where
MNEMIQ_TEST_PG_KEYS_REQUIRED is `1`, as in the CI job that runs this module). The source is made twice, in schema
`plain` and schema `hostile` (`tests/catalogue_names.py`), with the item table's foreign key declared, and each is
enriched by mnemiq's own entry points:

- through DuckDB's attachment, as `adapter_for` builds a PostgreSQL source;
- on PostgreSQL directly, by `PostgresAdapter` given a catalogue (`_Direct`), so each statement is sent in
  PostgreSQL's dialect as written, as Superset mode sends it.

The second reports what the first does, name for name. A table whose name holds a statement is read as that one name,
and nothing it holds runs: the table it names is made neither in the in-memory catalogue of the DuckDB that reads the
source nor in PostgreSQL. (Each crafted name fits PostgreSQL's 63 bytes.)
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

from mnemiq.adapters.pg import PostgresAdapter
from mnemiq.adapters.pg_keys import DECLARED_KEYS
from mnemiq.adapters.resolve import adapter_for
from mnemiq.config import SourceSpec
from tests import catalogue_names as cn
from tests.pg_server import server_dsn

CANARY = "name_canary_ran"
# The canary schema's crafted tables, each name holding a statement: read as that one name, neither runs -- no table
# named `CANARY` is made in the in-memory catalogue of the DuckDB mnemiq reads the source through, nor in PostgreSQL.
CRAFTED = (f'x";CREATE TABLE memory.{CANARY} (n integer);--', f'x";CREATE TABLE {CANARY} (n integer);--')


@pytest.fixture(scope="module")
def database() -> Iterator[str]:
    """A DSN for a database holding the source in schemas `plain` and `hostile`, and schema `canary` holding a plain
    table `x` beside the crafted tables."""
    server = server_dsn()
    name = f"mnemiq_names_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(server, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    dsn = make_conninfo(server, dbname=name)
    try:
        with psycopg.connect(dsn, autocommit=True) as con:
            for schema, tables, columns in (("plain", cn.PLAIN_TABLES, cn.PLAIN_COLUMNS),
                                            ("hostile", cn.HOSTILE_TABLES, cn.HOSTILE_COLUMNS)):
                con.execute(f"CREATE SCHEMA {cn.quoted(schema)}")
                cn.made(lambda s, r, c=con: c.cursor().executemany(s, r) if r is not None else c.execute(s),
                        "postgres", tables, columns, keys=True, marker="%s", schema=schema)
            con.execute("CREATE SCHEMA canary")
            for table in ("x", *CRAFTED):
                con.execute(f"CREATE TABLE canary.{cn.quoted(table)} (code text)")
                con.cursor().executemany(f"INSERT INTO canary.{cn.quoted(table)} VALUES (%s)",
                                         [("c0",), ("c1",), ("c2",), ("c0",)])
        yield dsn
    finally:
        with psycopg.connect(server, autocommit=True) as admin:
            admin.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name)))


@pytest.fixture
def no_superset_mode(monkeypatch) -> None:
    """`adapter_for` refuses a direct source when the environment sets MNEMIQ_SUPERSET_MCP_URL, in any case."""
    import os

    for key in list(os.environ):
        if key.upper() == "MNEMIQ_SUPERSET_MCP_URL":
            monkeypatch.delenv(key)


class _Direct(PostgresAdapter):
    """`PostgresAdapter` on one schema, with the catalogue enrichment reads: its tables and columns, and the keys
    declared in it, each read with the schema as a parameter or as `DECLARED_KEYS` writes it. Its connection searches
    that schema, so the statements enrichment sends, which name a table alone, read the schema's tables."""

    def __init__(self, dsn: str, schema: str) -> None:
        super().__init__(make_conninfo(dsn, options=f"-c search_path={schema}"))
        self._schema = schema

    def list_columns(self) -> list[tuple[str, str, str]]:
        return [tuple(row) for row in self._con.execute(
            "SELECT table_name, column_name, data_type FROM information_schema.columns WHERE table_schema = %s "
            "ORDER BY table_name, ordinal_position", [self._schema]).fetchall()]

    def introspect(self) -> list[str]:
        return list(dict.fromkeys(table for table, _, _ in self.list_columns()))

    def foreign_keys(self) -> list[tuple[str, str, str, str, str]]:
        return [tuple(row[:5]) for row in self.execute(DECLARED_KEYS.whole(self._schema))]

    def view_definitions(self) -> list[tuple[str, str, str]]:
        return []


def _made_in_duckdb(adapter) -> bool:
    """Whether the canary table is in the in-memory catalogue of the DuckDB `adapter` reads its source through."""
    return adapter.execute("SELECT count(*) FROM duckdb_tables() "
                           f"WHERE database_name = 'memory' AND table_name = '{CANARY}'")[0][0] > 0


def _attached(dsn: str, schema: str):
    return adapter_for(SourceSpec(id="names", kind="postgres", target=dsn, catalog="src", schema=schema),
                       statement_timeout_s=30)


ROUTES = {"through-duckdb": _attached, "direct": _Direct}


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_a_source_named_to_be_misread_is_read_as_its_plain_twin(route, database, no_superset_mode):
    dsn = database
    read = ROUTES[route]
    plain = cn.facts(*cn.enrich(read(dsn, "plain"), cn.PLAIN_COLUMNS), cn.PLAIN_TABLES, cn.PLAIN_COLUMNS)
    hostile = cn.facts(*cn.enrich(read(dsn, "hostile"), cn.HOSTILE_COLUMNS), cn.HOSTILE_TABLES, cn.HOSTILE_COLUMNS)

    by = {(t, c): row for t, c, *row in plain["columns"]}
    assert plain["relationships"] == [("item", "colour", "many_to_one", (("colour_id", "colour_id"),))]
    assert all(status == "done" and detail is None for _, _, status, detail in plain["jobs"]), plain["jobs"]
    assert sorted(meaning for _, meaning, _ in by[("item", "status")][4]) == sorted(cn.STATUS.values())
    assert sorted(meaning for _, meaning, _ in by[("item", "colour_id")][4]) == sorted(cn.COLOURS)
    assert by[("item", "country")][6] == "country"
    assert dict(by[("item", "is_current")][5])["=1"] == ("account", "country")
    assert dict(by[("item", "valid_to")][5])["IS NULL"] == ("account", "country")
    assert by[("fallback", "qty")][1:4] == [10, 3, 0]
    assert by[("doc", "body")][1:4] == [3, None, None]
    for part in plain:
        assert hostile[part] == plain[part], part


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_a_table_named_to_carry_a_statement_runs_none(route, database, no_superset_mode):
    dsn = database
    from mnemiq.enrichment.pipeline import enrich_structural
    from mnemiq.semantic.values import harvest_values

    adapter = ROUTES[route](dsn, "canary")
    snapshot = enrich_structural(adapter, "crafted")
    harvested = harvest_values(adapter, snapshot)

    if route == "through-duckdb":
        assert not _made_in_duckdb(adapter), "a statement a table's name holds ran in DuckDB"
    with psycopg.connect(dsn) as con:
        made = con.execute("SELECT count(*) FROM pg_catalog.pg_class WHERE relname = %s", [CANARY]).fetchone()[0]
    assert made == 0, "a statement a table's name holds ran in PostgreSQL"
    jobs = {j.id: j.status for j in snapshot.jobs}
    for name in CRAFTED:
        assert jobs[f"profile:{name}"] == "done", jobs
        (column,) = [c for c in snapshot.columns if c.object_id == name]
        assert (column.row_count, column.distinct_count) == (4, 3)
        assert sorted(cv.code for cv in column.coded_values) == ["c0", "c1", "c2"]
        assert sorted(v for o, _, v in harvested if o == name) == ["c0", "c1", "c2"]


def test_the_duckdb_canary_is_seen_where_a_statement_would_make_it(database, no_superset_mode):
    """`_made_in_duckdb` reads what a statement sent through the adapter makes, each statement on a cursor of its own:
    its absence after enrichment is not a check that cannot see it."""
    adapter = _attached(database, "canary")
    assert not _made_in_duckdb(adapter)
    adapter.execute(f"CREATE TABLE memory.{CANARY} (n integer)")
    assert _made_in_duckdb(adapter)


def test_the_ci_job_with_a_postgresql_server_runs_this_module():
    workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "postgres-keys.yml"
    runs = [line.split() for line in workflow.read_text().splitlines() if line.lstrip().startswith("- run:")]
    assert any(f"tests/{Path(__file__).name}" in run for run in runs), runs

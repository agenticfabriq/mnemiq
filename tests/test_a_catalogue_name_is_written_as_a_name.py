"""A table or column name read from a source's catalogue reaches the source as that one name, in every statement
enrichment and value harvesting build from it, whatever it holds.

Each source here is made twice (`tests/catalogue_names.py`): under plain names and under names holding double quotes,
semicolons, comment markers, line breaks and characters past ASCII. Enriched by mnemiq's own entry points -- the
structural pass, code grounding with the binder, the value harvest -- the second reports exactly what the first does,
name for name: counts, top values, partitions, joins, groundings, the scheme bound, the values harvested. A table or
column whose name holds a statement is read as that one name, and nothing it holds runs: the canary table that
statement names is never made. The PostgreSQL cases are in
`test_a_catalogue_name_is_written_as_a_name_on_postgresql.py`.

No server: a DuckDB file, a SQLite file read by DuckDB's scanner, and the same SQLite file read directly.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import duckdb
import pytest

from mnemiq.adapters.duckdb import DuckDBAdapter
from mnemiq.adapters.sqlite import SQLiteAdapter
from tests import catalogue_names as cn

SOURCES = ("duckdb-file", "sqlite-through-duckdb", "sqlite")
CANARY = "name_canary_ran"
# The statement the crafted names below hold: it makes a table in the in-memory catalogue of the DuckDB mnemiq reads a
# source through, which `_canary_made` then looks for.
MAKES_CANARY = f"CREATE TABLE memory.{CANARY} (n INTEGER)"


def _make(kind: str, path: Path, tables: dict[str, str], columns: dict[str, str]) -> None:
    """The source under `tables` and `columns` in a new file at `path`: a DuckDB file, or a SQLite one, which declares
    its foreign key (DuckDB's scanner reports none, so the same file read through it infers the join instead)."""
    if kind == "duckdb-file":
        con = duckdb.connect(str(path))
        cn.made(lambda s, r: con.executemany(s, r) if r is not None else con.execute(s), "duckdb", tables, columns)
        con.close()
        return
    con = sqlite3.connect(str(path))
    cn.made(lambda s, r: con.executemany(s, r) if r is not None else con.execute(s), "sqlite", tables, columns,
            keys=True)
    con.commit()
    con.close()


def _adapter(kind: str, path: Path):
    if kind == "duckdb-file":
        return DuckDBAdapter.duckdb(str(path))
    if kind == "sqlite-through-duckdb":
        return DuckDBAdapter.sqlite(str(path))
    return SQLiteAdapter(str(path))


def _facts(kind: str, path: Path, tables: dict[str, str], columns: dict[str, str]) -> dict[str, list]:
    _make("duckdb-file" if kind == "duckdb-file" else "sqlite", path, tables, columns)
    snapshot, harvested = cn.enrich(_adapter(kind, path), columns)
    return cn.facts(snapshot, harvested, tables, columns)


def _canary_made(kind: str, adapter) -> bool:
    """Whether a statement a name holds ran while mnemiq read the source: the canary table is in DuckDB's catalogue.
    Read directly, SQLite's driver runs one statement per call, so no second one can run; there what holds is that the
    table or column is read as itself."""
    if kind == "sqlite":
        return False
    return adapter.execute("SELECT count(*) FROM duckdb_tables() "
                           f"WHERE database_name = 'memory' AND table_name = '{CANARY}'")[0][0] > 0


def _holds_what_it_should(facts: dict[str, list]) -> None:
    """The plain source's reading is not empty: each statement the comparison stands on found what it reads, so a
    hostile source matching it found it too."""
    by = {(t, c): row for t, c, *row in facts["columns"]}
    assert facts["relationships"] == [("item", "colour", "many_to_one", (("colour_id", "colour_id"),))]
    assert all(status == "done" and detail is None for _, _, status, detail in facts["jobs"]), facts["jobs"]
    assert {job for job, *_ in facts["jobs"]} >= {f"profile:{t}" for t in cn.SCHEMA}
    assert sorted(meaning for _, meaning, _ in by[("item", "status")][4]) == sorted(cn.STATUS.values())
    assert sorted(meaning for _, meaning, _ in by[("item", "colour_id")][4]) == sorted(cn.COLOURS)
    assert by[("item", "country")][6] == "country"  # bound by the binder's probe of its values
    assert dict(by[("item", "is_current")][5])["=1"] == ("account", "country")  # the flag's partition
    assert dict(by[("item", "valid_to")][5])["IS NULL"] == ("account", "country")  # the end date's
    assert by[("fallback", "qty")][1:4] == [10, 3, 0]  # counted column by column
    assert by[("doc", "body")][1:4] == [3, None, None]  # a table no column of which is counted
    assert {(c, v) for t, c, v in facts["values"] if t == "item" and c == "country"} == {
        ("country", code) for code in cn.COUNTRIES}


@pytest.mark.parametrize("kind", SOURCES)
def test_a_source_named_to_be_misread_is_read_as_its_plain_twin(kind, tmp_path):
    plain = _facts(kind, tmp_path / "plain.db", cn.PLAIN_TABLES, cn.PLAIN_COLUMNS)
    _holds_what_it_should(plain)
    hostile = _facts(kind, tmp_path / "hostile.db", cn.HOSTILE_TABLES, cn.HOSTILE_COLUMNS)
    for part in plain:
        assert hostile[part] == plain[part], part


def test_a_sqlite_sources_declared_key_is_read_whatever_its_tables_are_named(tmp_path):
    path = tmp_path / "keys.db"
    _make("sqlite", path, cn.HOSTILE_TABLES, cn.HOSTILE_COLUMNS)
    keys = SQLiteAdapter(str(path)).foreign_keys()
    assert [k[:4] for k in keys] == [(cn.HOSTILE_TABLES["item"], cn.HOSTILE_COLUMNS["colour_id"],
                                      cn.HOSTILE_TABLES["colour"], cn.HOSTILE_COLUMNS["colour_id"])], keys


@pytest.mark.parametrize("kind", SOURCES)
def test_a_table_named_to_carry_a_statement_runs_none(kind, tmp_path):
    """A table whose name holds a statement, beside a table named as the name's first word: the name is read as that
    one name, so nothing it holds runs, and the table is profiled as the table it is."""
    crafted = f'x";{MAKES_CANARY};--'
    path = tmp_path / "source.db"
    if kind == "duckdb-file":
        con = duckdb.connect(str(path))
    else:
        con = sqlite3.connect(str(path))
    for name, n in (("x", 2), (crafted, 3)):
        con.execute(f"CREATE TABLE {cn.quoted(name)} (code VARCHAR)")
        con.executemany(f"INSERT INTO {cn.quoted(name)} VALUES (?)", [(f"c{i}",) for i in range(n)] + [("c0",)])
    if kind != "duckdb-file":
        con.commit()
    con.close()

    from mnemiq.enrichment.pipeline import enrich_structural
    from mnemiq.semantic.values import harvest_values

    adapter = _adapter(kind, path)
    snapshot = enrich_structural(adapter, "crafted")
    harvested = harvest_values(adapter, snapshot)

    assert not _canary_made(kind, adapter), "a statement a table's name holds ran"
    jobs = {j.id: j.status for j in snapshot.jobs}
    assert jobs[f"profile:{crafted}"] == "done", jobs
    (column,) = [c for c in snapshot.columns if c.object_id == crafted]
    assert (column.row_count, column.distinct_count) == (4, 3)
    assert sorted(cv.code for cv in column.coded_values) == ["c0", "c1", "c2"]
    assert sorted(v for o, _, v in harvested if o == crafted) == ["c0", "c1", "c2"]


@pytest.mark.parametrize("kind", SOURCES)
def test_a_column_named_to_carry_a_statement_runs_none(kind, tmp_path):
    """A column whose name holds a statement, and no double quote, is read as that one name wherever profiling writes
    it: nothing it holds runs, and the column is counted as the column it is. Profiling counts a table's columns in
    one statement, and column by column where that one fails, so the counts alone can come from the second: the canary
    is what holds the first to reading the name as one."""
    crafted = f"n) FROM x; {MAKES_CANARY}; --"
    path = tmp_path / "source.db"
    con = duckdb.connect(str(path)) if kind == "duckdb-file" else sqlite3.connect(str(path))
    con.execute("CREATE TABLE x (code VARCHAR, n INTEGER)")  # the table the name's own words name
    con.execute(f"CREATE TABLE t (code VARCHAR, {cn.quoted(crafted)} INTEGER)")
    con.executemany("INSERT INTO t VALUES (?, ?)", [("a", 1), ("b", 2), ("a", 2), ("c", 3)])
    if kind != "duckdb-file":
        con.commit()
    con.close()

    from mnemiq.enrichment.pipeline import enrich_structural

    adapter = _adapter(kind, path)
    snapshot = enrich_structural(adapter, "crafted")
    assert not _canary_made(kind, adapter), "a statement a column's name holds ran"
    (column,) = [c for c in snapshot.columns if c.object_id == "t" and c.name == crafted]
    assert (column.row_count, column.distinct_count, column.null_count) == (4, 3, 0)
    assert sorted(cv.code for cv in column.coded_values) == ["1", "2", "3"]


@pytest.mark.parametrize("kind", ["duckdb-file", "sqlite-through-duckdb"])
def test_the_canary_is_seen_where_a_statement_would_make_it(kind, tmp_path):
    """`_canary_made` reads what a statement sent through the adapter makes, each statement on a cursor of its own:
    its absence after enrichment is not a check that cannot see it."""
    path = tmp_path / "source.db"
    _make("duckdb-file" if kind == "duckdb-file" else "sqlite", path, cn.PLAIN_TABLES, cn.PLAIN_COLUMNS)
    adapter = _adapter(kind, path)
    assert not _canary_made(kind, adapter)
    adapter.execute(MAKES_CANARY)
    assert _canary_made(kind, adapter)


def test_a_sqlite_table_named_like_the_key_reading_function_costs_no_key(tmp_path):
    """A SQLite table may be named `pragma_foreign_key_list`, which shadows that table-valued function wherever a
    statement calls it: the keys are read by the PRAGMA itself, which no table shadows."""
    path = tmp_path / "shadow.db"
    _make("sqlite", path, cn.HOSTILE_TABLES, cn.HOSTILE_COLUMNS)
    con = sqlite3.connect(str(path))
    con.execute("CREATE TABLE pragma_foreign_key_list (x INTEGER)")
    con.commit()
    con.close()
    keys = SQLiteAdapter(str(path)).foreign_keys()
    assert [k[:4] for k in keys] == [(cn.HOSTILE_TABLES["item"], cn.HOSTILE_COLUMNS["colour_id"],
                                      cn.HOSTILE_TABLES["colour"], cn.HOSTILE_COLUMNS["colour_id"])], keys


class _AsOracle:
    """A DuckDB file read as an Oracle source: `dialect` is Oracle's, so enrichment writes each statement for Oracle,
    and each is read by sqlglot's Oracle reader -- held to be one statement -- then run on the file in DuckDB's words.
    No Oracle server is reached; what this holds is that each statement Oracle would be sent reads, in Oracle's
    grammar, as the one statement over the names it was built from."""

    dialect = "oracle"

    def __init__(self, inner) -> None:
        self._inner = inner

    def __getattr__(self, name: str):
        return getattr(self._inner, name)

    def execute(self, sql: str, timeout_s: float | None = None) -> list[tuple]:
        import sqlglot

        statements = sqlglot.parse(sql, read="oracle")
        assert len(statements) == 1, sql
        return self._inner.execute(statements[0].sql(dialect="duckdb"))


def test_oracle_statements_read_the_names_oracle_can_hold_as_one_name(tmp_path):
    """Oracle holds no double quote in a name, so the names here hold none, and everything else the hostile ones do:
    semicolons, comment markers, line breaks, characters past ASCII. Read as Oracle reads them, enrichment's
    statements give what the plain names give."""
    plain = _facts_of(_AsOracle, tmp_path / "plain.duckdb", cn.PLAIN_TABLES, cn.PLAIN_COLUMNS)
    _holds_what_it_should(plain)
    named = _facts_of(_AsOracle, tmp_path / "oracle.duckdb", cn.ORACLE_TABLES, cn.ORACLE_COLUMNS)
    for part in plain:
        assert named[part] == plain[part], part


def test_a_column_whose_name_is_refused_costs_only_itself(tmp_path):
    """A column whose name the dialect cannot hold (a double quote, on Oracle) is refused and recorded failed, and
    costs nothing else: its table keeps its row count and the column beside it the source cannot aggregate, though the
    refused column was the only one to count."""
    path = tmp_path / "refused.duckdb"
    con = duckdb.connect(str(path))
    con.execute('CREATE TABLE t ("a""b" INTEGER, doc BLOB)')
    con.executemany("INSERT INTO t VALUES (?, ?)", [(1, b"x"), (2, b"y"), (2, b"z")])
    con.close()

    from mnemiq.enrichment.pipeline import enrich_structural

    source = cn.Source(_AsOracle(DuckDBAdapter.duckdb(str(path))), fragile="\0")
    snapshot = enrich_structural(source, "refused")
    jobs = {j.id: j.status for j in snapshot.jobs}
    assert jobs["profile:t"] == "done", jobs
    assert jobs['profile:t.a"b'] == "failed", jobs
    rows = {c.name: c.row_count for c in snapshot.columns if c.object_id == "t"}
    assert rows == {'a"b': 3, "doc": 3}
    assert source.refused == []


def _facts_of(wrap, path: Path, tables: dict[str, str], columns: dict[str, str]) -> dict[str, list]:
    _make("duckdb-file", path, tables, columns)
    snapshot, harvested = cn.enrich(wrap(DuckDBAdapter.duckdb(str(path))), columns)
    return cn.facts(snapshot, harvested, tables, columns)


class _Connection:
    """A connection's cursor that keeps what it is given."""

    def __init__(self):
        self.sent: list[str] = []

    def cursor(self):
        return self

    def execute(self, sql):
        self.sent.append(sql)

    def close(self):
        pass


def test_an_oracle_session_schema_is_written_as_a_name_or_refused():
    """The schema an Oracle session is pointed at is written as before where Oracle can hold it; one holding a double
    quote, which Oracle cannot, is refused and nothing is sent."""
    from mnemiq.adapters.oracle import OracleAdapter

    adapter = OracleAdapter.__new__(OracleAdapter)
    adapter._session_schema = "APP_OWNER"
    connection = _Connection()
    adapter._configure_session(connection, None)
    assert connection.sent == ['ALTER SESSION SET CURRENT_SCHEMA = "APP_OWNER"']

    adapter._session_schema = 'APP" NLS_DATE_FORMAT = "YYYY'
    connection = _Connection()
    with pytest.raises(ValueError):
        adapter._configure_session(connection, None)
    assert connection.sent == []

"""Once the sources of an adapter with a PostgreSQL source, or of SQLite files alone, are attached, DuckDB's external access
is off on its connection, which stops a statement that reads or writes a file and one that installs or loads an extension.

The adapter reads and writes its sources as before: two PostgreSQL ones, and a SQLite file as it is now.
"""

from __future__ import annotations

import re
import shutil
import sqlite3
import uuid
from collections.abc import Iterator
from pathlib import Path

import duckdb
import pyarrow as pa
import pytest

from mnemiq.adapters.duckdb import DuckDBAdapter
from mnemiq.adapters.federated import FederatedAdapter
from mnemiq.config import SourceSpec
from mnemiq.sql.prove import prove
from mnemiq.sql.verdict import RefusalCode


@pytest.fixture(scope="module")
def databases() -> Iterator[list[str]]:
    """Two databases of the server, each with a table `claim` whose rows name it."""
    import psycopg
    from psycopg import sql
    from psycopg.conninfo import make_conninfo

    from tests.pg_server import server_dsn

    server, names = server_dsn(), [f"mnemiq_reach_{uuid.uuid4().hex[:12]}" for _ in range(2)]
    with psycopg.connect(server, autocommit=True) as admin:
        for name in names:
            admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        try:
            dsns = [make_conninfo(server, dbname=name) for name in names]
            for i, dsn in enumerate(dsns):
                with psycopg.connect(dsn, autocommit=True) as con:
                    con.execute("CREATE TABLE claim (id int PRIMARY KEY, label text, host inet)")
                    con.execute("INSERT INTO claim VALUES (1, %s, '10.0.0.1')", [f"source {i}"])
            yield dsns
        finally:
            for name in names:
                admin.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name)))


@pytest.fixture
def lite(tmp_path):
    path = tmp_path / "lite.db"
    with sqlite3.connect(path) as con:
        con.execute("CREATE TABLE note (id INTEGER, text TEXT)")
        con.execute("INSERT INTO note VALUES (1, 'first')")
    return path


def _federated(databases, lite, **kwargs) -> FederatedAdapter:
    return FederatedAdapter([SourceSpec(id="a", kind="postgres", target=databases[0], catalog="a", schema="public"),
                             SourceSpec(id="b", kind="postgres", target=databases[1], catalog="b", schema="public"),
                             SourceSpec(id="lite", kind="sqlite", target=str(lite), catalog="lite", schema="main")],
                            statement_timeout_s=30, **kwargs)


def _adapter(kind: str, databases, lite, **kwargs):
    if kind == "federated":
        return _federated(databases, lite, **kwargs)
    return DuckDBAdapter.postgres(databases[0], statement_timeout_s=30, **kwargs)


@pytest.mark.parametrize("local_only", [False, True], ids=["", "local only"])
def test_a_federation_reads_and_writes_two_postgresql_sources_and_a_file_as_before(databases, lite, local_only):
    adapter = _federated(databases, lite, read_only=False, local_only=local_only)
    joined = "SELECT a.label, b.label, n.text FROM a.public.claim a JOIN b.public.claim b USING (id) JOIN lite.main.note n USING (id)"
    assert adapter.execute(joined) == [("source 0", "source 1", "first")]
    adapter.execute_write("UPDATE lite.main.note SET text = 'second' WHERE id = 1", ["lite"])
    adapter.execute_write("UPDATE b.public.claim SET label = label WHERE id = 1", ["b"])
    assert adapter.execute(joined) == [("source 0", "source 1", "second")]


def test_a_file_that_changed_since_it_was_read_is_read_as_it_is(databases, lite):
    adapter = _federated(databases, lite)
    assert adapter.execute("SELECT text FROM lite.main.note") == [("first",)]
    with sqlite3.connect(lite) as con:
        con.execute("INSERT INTO note VALUES (2, 'since')")
        con.execute("CREATE TABLE later (id INTEGER)")
        con.execute("INSERT INTO later VALUES (7)")
    assert adapter.execute("SELECT text FROM lite.main.note ORDER BY id") == [("first",), ("since",)]


def test_a_source_that_ended_every_connection_is_connected_to_again(databases, lite):
    import psycopg

    adapter = _adapter("single", databases, lite)
    assert adapter.execute("SELECT label FROM claim") == [("source 0",)]
    with psycopg.connect(databases[0], autocommit=True) as con:
        assert con.execute("SELECT count(pg_terminate_backend(pid, 10000)) FROM pg_stat_activity WHERE datname = "
                           "current_database() AND pid <> pg_backend_pid() AND backend_type = 'client backend'"
                           ).fetchone()[0] > 0
    for _ in range(5):
        try:
            assert adapter.execute("SELECT label FROM claim") == [("source 0",)]
            return
        except (duckdb.Error, ConnectionError):
            continue
    pytest.fail("the source was never connected to again")


@pytest.mark.parametrize("local_only", [False, True], ids=["", "local only"])
@pytest.mark.parametrize("kind", ["single", "federated"])
def test_external_access_is_off_where_a_statement_runs_and_duckdb_itself_reads_no_file(databases, lite, monkeypatch, kind,
                                                                                      local_only):
    """Asked on the cursor a caller's statement is sent on, right before it is, of DuckDB, and not of the check."""
    from mnemiq.adapters import duckdb as module

    adapter = _adapter(kind, databases, lite, local_only=local_only)
    (there := lite.with_name("there.txt")).write_text("1")
    read, asked, checked = f"SELECT content FROM read_text('{there}')", [], module._checked
    assert duckdb.connect().execute(read).fetchall() == [("1",)], "a DuckDB as it opens reads it"

    def then_ask(cursor, *args) -> None:
        checked(cursor, *args)
        asked.append(cursor.execute("SELECT " + ", ".join(f"current_setting('{name}')" for name in (
            "enable_external_access", "python_enable_replacements", "autoload_known_extensions",
            "autoinstall_known_extensions"))).fetchall())
        with pytest.raises(duckdb.PermissionException, match="file system operations are disabled by configuration"):
            cursor.execute(read)

    monkeypatch.setattr(module, "_checked", then_ask)
    assert adapter.execute(f"SELECT label FROM {'claim' if kind == 'single' else 'a.public.claim'}") == [("source 0",)]
    assert asked == [[(False,) * 4]]


@pytest.mark.parametrize("kind", ["single", "federated"])
@pytest.mark.parametrize("sql", ["ATTACH '{path}.new' AS more", "ATTACH '{dsn}' AS more (TYPE POSTGRES)",
                                 "INSTALL httpfs", "LOAD httpfs", "COPY (SELECT 1) TO '{path}.csv'", "SET enable_external_access = true"])
def test_duckdb_itself_refuses_each_of_these(databases, lite, kind, sql):
    """On the connection itself, which no statement of a caller's is sent on, so this rests on no check of one. Of every
    other statement it says nothing: which are sent is for the check of each, and for the deciders."""
    adapter = _adapter(kind, databases, lite)
    with pytest.raises((duckdb.PermissionException, duckdb.InvalidInputException), match="disabled|Cannot enable external"):
        adapter._con.cursor().execute(sql.format(path=lite, dsn=databases[1].replace("'", "''")))
    assert adapter._con.cursor().execute("SELECT count(*) FROM duckdb_databases() WHERE database_name = 'more'").fetchone() == (0,)
    assert not lite.with_name("lite.db.csv").exists() and not lite.with_name("lite.db.new").exists()


@pytest.mark.parametrize("kind", ["single", "federated"])
@pytest.mark.parametrize("sql", ["host(CAST(host AS INET))", "CAST(host AS INET)", "TRY_CAST(host AS INET)"])
def test_a_function_or_a_type_of_an_extension_is_refused_in_words_that_say_what_to_do_instead(databases, lite, kind, sql):
    adapter, table = _adapter(kind, databases, lite), "claim" if kind == "single" else "a.public.claim"
    says = r"extension inet, .* with its netmask \('10\.0\.0\.1/32'\): compare it with that text"
    with pytest.raises(duckdb.PermissionException, match=says):
        adapter.execute(f"SELECT {sql} FROM {table}")
    refused = prove(adapter, f"SELECT {sql} FROM {table}")
    assert refused.code == RefusalCode.EXPLAIN_FAILED and re.search(says, refused.source_detail), "what a model repairs by"
    assert adapter.execute(f"SELECT host FROM {table} WHERE host = '10.0.0.1/32'") == [("10.0.0.1/32",)]


# What a statement may ask of DuckDB that is not in its core, each with what it gives for the one row of `claim`.
OF_DUCKDBS_OWN = {
    "label = 'SOURCE 0' COLLATE NOCASE": True, "upper(label) COLLATE DE = 'SOURCE 0'": True, "label = 'Source 0' COLLATE NOACCENT": False,
    "CAST(TIMESTAMPTZ '2026-01-02 03:04:05+00' AT TIME ZONE 'Asia/Tokyo' AS VARCHAR)": "2026-01-02 12:04:05",
    "strftime(date_trunc('month', TIMESTAMPTZ '2026-01-15 03:04:05+00'), '%d')": "01",
    "json_extract_string('{\"a\": [1]}', '$.a[0]')": "1", "CAST('{\"a\": 1}' AS JSON) ->> 'a'": "1",
}


@pytest.mark.parametrize("kind", ["single", "federated"])
def test_collations_time_zones_and_json_need_no_extension_that_is_not_there(databases, lite, kind):
    adapter = _adapter(kind, databases, lite)
    asked = ", ".join(f"{sql} AS v{i}" for i, sql in enumerate(OF_DUCKDBS_OWN))
    assert adapter.execute(f"SELECT {asked} FROM {'claim' if kind == 'single' else 'a.public.claim'}") == [tuple(OF_DUCKDBS_OWN.values())]


@pytest.mark.parametrize("kind", ["single", "federated"])
def test_a_name_the_sources_do_not_have_is_refused_on_the_connection_itself(databases, lite, kind):
    adapter, rows = _adapter(kind, databases, lite), pa.table({"id": [7]})
    with pytest.raises(duckdb.CatalogException):
        adapter._con.cursor().execute("SELECT id FROM rows")
    assert rows.num_rows == 1


@pytest.mark.parametrize("local_only", [False, True], ids=["", "local only"])
@pytest.mark.parametrize("kind", ["one file", "two files"])
def test_an_adapter_of_sqlite_files_alone_reads_and_writes_them_and_no_other_file(lite, tmp_path, kind, local_only):
    (tmp_path / "f.csv").write_text("n\n5\n")
    if kind == "one file":
        adapter = DuckDBAdapter.sqlite(str(lite), schema="lite", read_only=False, local_only=local_only)
    else:
        shutil.copy(lite, tmp_path / "more.db")
        adapter = FederatedAdapter([SourceSpec(id=catalog, kind="sqlite", target=str(path), catalog=catalog, schema="main")
                                    for catalog, path in (("lite", lite), ("more", tmp_path / "more.db"))], read_only=False, local_only=local_only)
    for sql in ("SELECT n FROM read_csv('{f}')", "SELECT n FROM '{f}'", "SELECT content FROM read_text('{f}')", "COPY (SELECT 1 AS n) TO '{f}.new'",
                "COPY lite.main.note TO '{f}.new'", "INSTALL httpfs", "LOAD httpfs", "SELECT CAST('10.0.0.1' AS INET)"):
        with pytest.raises(duckdb.Error, match="disabled (by|through) configuration|is not in the catalog"):
            adapter.execute(sql.format(f=tmp_path / "f.csv"))
    assert not (tmp_path / "f.csv.new").exists()
    assert adapter.execute("INSERT INTO lite.main.note VALUES (2, 'second')") == [(1,)]
    with sqlite3.connect(lite) as con:
        con.execute("INSERT INTO note VALUES (3, 'since')")
    assert adapter.execute("SELECT text FROM lite.main.note ORDER BY id") == [("first",), ("second",), ("since",)]


def test_the_ci_job_with_a_postgresql_server_runs_this_module():
    workflow = (Path(__file__).resolve().parents[1] / ".github/workflows/postgres-keys.yml").read_text()
    assert f"tests/{Path(__file__).name}" in workflow

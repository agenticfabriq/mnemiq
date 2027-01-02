"""What mnemiq reads of a DuckDB file served as a source: its plain tables, by DuckDB's own means for that file alone. The
views and macros it keeps, and what they read beside it, are read only where the source's entry sets `trust_views`.

Each view over something beside the file is first read by DuckDB alone, on a connection with every access, so a refusal
here is mnemiq's and not a view that reads nothing.
"""

from __future__ import annotations

import http.server
import json
import logging
import os
import sqlite3
import threading

import duckdb
import pytest

from mnemiq.adapters import duckdb_file
from mnemiq.adapters.base import OutsideTheSource
from mnemiq.adapters.duckdb import DuckDBAdapter
from mnemiq.adapters.resolve import SourceUnconfigured, adapter_for
from mnemiq.adapters.scoped import TablesNotFound
from mnemiq.authz.grants import GrantSet
from mnemiq.config import ManifestError, SamePlace, Settings, SourceSpec
from mnemiq.contract import DeferralReason
from mnemiq.contract.semantic import ViewDefinition
from mnemiq.duckdb_extensions import external_access_off
from mnemiq.enrichment.pipeline import enrich_structural
from mnemiq.execute.runner import ExecutionError, run
from mnemiq.runtime import build_runtime
from mnemiq.sql.decide import decide
from mnemiq.sql.decide_write import decide_write
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.verdict import Approved, ApprovedWrite, Refusal
from tests.scripted_deployment import IDENTITY, SQL, deployment, retrieve_the_one_table
from tests.sweep.stub_model import StubModel

MARK = "beside the file"
BESIDE = {
    "read_text": "SELECT content FROM read_text('{d}/note.txt')",
    "read_blob": "SELECT decode(content) AS content FROM read_blob('{d}/note.txt')",
    "a csv by its path": "SELECT content FROM '{d}/rows.csv'",
    "read_csv": "SELECT content FROM read_csv('{d}/rows.csv')",
    "a parquet by its path": "SELECT content FROM '{d}/rows.parquet'",
    "read_parquet": "SELECT content FROM read_parquet('{d}/*.parquet')",
    "a relative path": "SELECT content FROM 'rows.csv'",
    "the names in a folder": "SELECT file AS content FROM glob('{d}/*{mark}*')",
    "a table macro of the file": "SELECT content FROM note()",
    "a query in a string": "SELECT content FROM query('SELECT content FROM read_text(''{d}/note.txt'')')",
    "in an expression": "SELECT (SELECT content FROM read_text('{d}/note.txt')) AS content",
    "a table of a SQLite file": "SELECT content FROM sqlite_scan('{d}/other.sqlite', 't')",
    "an address": "SELECT content FROM read_csv('{url}/rows.csv')",
    "a file an extension reads": "SELECT content FROM '{d}/rows.xlsx'",
    "a function of an extension": "SELECT '{mark}' || stem('rivers', 'english') AS content",
}
# What DuckDB alone loads to read a view by.
NEEDS = {"an address": "httpfs", "a table of a SQLite file": "sqlite", "a function of an extension": "fts",
         "a file an extension reads": "excel"}
TOLD = ("This query uses a view or a macro the DuckDB file keeps, a table that may call one, or a list of what the file "
        "keeps. mnemiq reads a DuckDB file's plain tables and nothing else of it, unless its operator trusts the file: "
        "\"trust_views\": true in the source's entry of the manifest. Or whoever keeps the file can keep the result in a "
        "plain table. After either, run mnemiq enrich and mnemiq build again.")
OUTSIDE = ("This query, or a table it uses, needs more than the DuckDB file holds: another file, an address or a DuckDB "
           "extension. mnemiq uses none of these for a DuckDB file unless its operator trusts the file: \"trust_views\": true "
           "in the source's entry of the manifest. Or whoever keeps the file can keep what is needed in a plain table.")
# A table function that changes a setting of the whole database, so whether a view or a macro ran is seen on any connection.
DOES = "enable_logging(storage = 'memory')"
RAN = "SELECT current_setting('enable_logging')"
SWITCHES = ("enable_external_access", "python_enable_replacements", "autoload_known_extensions",
            "autoinstall_known_extensions")
OFF = "SELECT " + ", ".join(f"current_setting('{name}')" for name in SWITCHES)


def _ran(adapter) -> bool:
    return bool(adapter._con.cursor().execute(RAN).fetchall()[0][0])


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """The folder of the DuckDB file, with the other files in it; also the working folder, so a relative path is in it."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "note.txt").write_text(MARK)
    (tmp_path / "rows.csv").write_text(f"content\n{MARK}\n")
    (tmp_path / f"{MARK}.empty").write_text("")
    con = duckdb.connect()
    con.execute(f"COPY (SELECT '{MARK}' AS content) TO 'rows.parquet'")
    con.close()
    con = sqlite3.connect(tmp_path / "other.sqlite")
    con.execute("CREATE TABLE t (content TEXT)")
    con.execute("INSERT INTO t VALUES (?)", (MARK,))
    con.commit()
    con.close()
    return tmp_path


@pytest.fixture
def address(folder):
    """An address on this machine that serves the folder, whole or by the range asked for, and keeps the requests."""
    got: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            got.append(self.path)
            body = (folder / self.path.lstrip("/")).read_bytes()
            first, last = 0, len(body) - 1
            if wanted := self.headers.get("Range"):
                first, last = (int(n) for n in wanted.removeprefix("bytes=").split("-"))
            self.send_response(206 if wanted else 200)
            self.send_header("Content-Range", f"bytes {first}-{last}/{len(body)}")
            self.send_header("Content-Length", str(last - first + 1))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(body[first:last + 1])

        do_HEAD = do_GET

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    server.got, server.url = got, f"http://127.0.0.1:{server.server_port}"
    yield server
    server.shutdown()
    server.server_close()


def _file(folder, *statements: str) -> str:
    path = str(folder / "source.duckdb")
    con = duckdb.connect(path)
    for statement in ("CREATE TABLE claim (id INTEGER PRIMARY KEY, amount INTEGER)",
                      "INSERT INTO claim VALUES (1, 10), (2, 20), (3, 60)", *statements):
        con.execute(statement)
    con.close()
    return path


def _adapter(path: str, *, read_only: bool = True, local_only: bool = False, schema: str = "main", **spec):
    settings = Settings(llm_base_url=None, llm_api_key=None, llm_model=None, acme_data_dir=None,
                        local_only=local_only)
    return adapter_for(SourceSpec(id="s", kind="duckdb", target=path, catalog="src", schema=schema, **spec), settings,
                       read_only=read_only)


def _decide(sql: str, adapter, *, granted=None, policy=None):
    """The decision on `sql` where every table the file reports is granted, as enrichment records them, with those
    `granted` adds, as a snapshot made while its views were read holds them, and under `policy`."""
    granted = dict(granted or {})
    views = {name: ViewDefinition(object_id=name, definition=f"CREATE VIEW {name} AS SELECT 1", dialect="duckdb") for name in granted}
    for table, column, _type in adapter.list_columns():
        granted.setdefault(table, set()).add(column)
    return decide(sql, granted, adapter, dialect="duckdb", target="duckdb", views=views,
                  **({"policy": policy} if policy is not None else {}))


def _write(sql: str, adapter):
    columns: dict[str, set[str]] = {}
    for table, column, _type in adapter.list_columns():
        columns.setdefault(table, set()).add(column)
    return decide_write(sql, columns, GrantSet(frozenset(columns), writable=frozenset(columns)), adapter=adapter,
                        dialect="duckdb", writes_enabled=True, policy=AccessPolicy())


def _switched_off(adapter) -> bool:
    return adapter.execute(OFF) == [(False,) * len(SWITCHES)]


@pytest.mark.parametrize("read_only", [True, False], ids=["read-only", "writable"])
@pytest.mark.parametrize("what", BESIDE)
def test_a_view_over_something_beside_the_file_is_read_only_where_the_file_is_trusted(folder, address, caplog, what, read_only):
    con = duckdb.connect(_file(folder, f"CREATE MACRO note() AS TABLE SELECT content FROM read_text('{folder}/note.txt')"))
    if what in NEEDS:
        con.execute(f"INSTALL {NEEDS[what]}; LOAD {NEEDS[what]}")
    if what == "a file an extension reads":
        con.execute(f"COPY (SELECT '{MARK}' AS content) TO 'rows.xlsx' (FORMAT xlsx, HEADER true)")
    con.execute("CREATE VIEW v AS " + BESIDE[what].format(d=folder, mark=MARK, url=address.url))
    read = con.execute("SELECT content FROM v").fetchall()
    assert MARK in read[0][0]
    con.close()
    address.got.clear()

    path = str(folder / "source.duckdb")
    with caplog.at_level(logging.WARNING, logger="mnemiq.adapters.duckdb"):
        adapter = _adapter(path, read_only=read_only)
    assert caplog.messages == ["DuckDB file 'src' keeps views or macros. mnemiq does not read them, nor a table that may call one of "
                               "them, by a default, a check, a generated column or an index; \"trust_views\": true in the file's "
                               "entry of the manifest has all of them read. Left out: main.v, main.note()"]
    assert _switched_off(adapter) and adapter.view_definitions() == []
    assert adapter.introspect() == ["claim"] and {table for table, _, _ in adapter.list_columns()} == {"claim"}
    assert adapter.table_columns("v") == adapter.table_columns("V") == []
    assert _decide("SELECT content FROM v", adapter).code.value == "unauthorized_table"
    refused = _decide("SELECT content FROM v", adapter, granted={"v": {"content"}})
    assert (refused.message, refused.source_detail, refused.repairable) == (TOLD, None, False)
    for sql in ("SELECT content FROM v", "EXPLAIN SELECT content FROM v", "SELECT content FROM note()"):
        for reads in (adapter.execute, adapter.execute_arrow):
            with pytest.raises(OutsideTheSource) as raised:
                reads(sql)
            assert str(raised.value) == TOLD
    with pytest.raises(ExecutionError) as ran:
        run(adapter, "SELECT content FROM v")
    assert ran.value.source_detail == TOLD
    adapter.close()
    assert address.got == []

    caplog.clear()
    adapter = _adapter(path, read_only=read_only, trust_views=True)
    assert caplog.messages == [] and sorted(adapter.introspect()) == ["claim", "v"]
    assert [name for name, _, _ in adapter.view_definitions()] == ["v"]
    assert isinstance(_decide("SELECT content FROM v", adapter), Approved)
    assert adapter.execute("SELECT content FROM v") == read
    assert bool(address.got) == (what == "an address")
    adapter.close()


def test_a_question_on_a_view_of_an_older_snapshot_ends_with_the_reason_and_what_to_do(folder, monkeypatch):
    """The snapshot is made while the file's views are read, as every one was before they were left out. The question
    then ends in words for the person who asked, and the model is not asked again; and trusting the file answers it."""
    retrieve_the_one_table(monkeypatch)
    con = duckdb.connect(str(folder / "views.duckdb"))
    con.close()
    with StubModel(sql=SQL) as stub:
        settings = deployment(folder, stub.url)
        manifest = json.loads(open(settings.sources_path).read())
        con = duckdb.connect(manifest[0]["target"])
        con.execute("ALTER TABLE wide RENAME TO kept")
        con.execute("CREATE VIEW wide AS SELECT * FROM kept")
        con.close()
        answer = build_runtime(settings).ask("q", IDENTITY)
        assert (answer.answer, answer.reason_code) == (TOLD, DeferralReason.UNGOVERNABLE)
        assert len(stub.requests) == 1
        manifest[0]["trust_views"] = True
        with open(settings.sources_path, "w") as fh:
            json.dump(manifest, fh)
        answer = build_runtime(settings).ask("q", IDENTITY)
        assert (answer.failed, answer.deferred, answer.reason_code) == (False, False, None)


def test_under_a_policy_the_reason_is_the_same(folder):
    adapter = _adapter(_file(folder, "CREATE VIEW v AS SELECT id AS content FROM claim"))
    refused = _decide("SELECT content FROM v", adapter, granted={"v": {"content"}}, policy=AccessPolicy(masked={("v", "content")}))
    assert (refused.message, refused.source_detail, refused.repairable) == (TOLD, None, False)


# `v` is a view, `o.w` a view of another schema, `m` and `rows_of` macros; each statement would run one, or list or plan
# what the file keeps, by a name DuckDB finds.
USES = [
    "SELECT * FROM v", "SELECT * FROM V", 'SELECT * FROM "V"', "SELECT * FROM 'v'", "SELECT * FROM E'\\x76'", "SELECT * FROM main.v", "SELECT * FROM src.v",
    "SELECT * FROM src.main.v", "SELECT * FROM SRC.MAIN.V", "FROM v", "TABLE v", "SELECT * FROM\u00a0v", "SELECT * FROM/**/v--", "SELECT * FROM o.w", "SELECT * FROM src.o.w",
    "SELECT (SELECT MAX(id) FROM v)", "SELECT id FROM claim WHERE id IN (SELECT id FROM v)", "SELECT id FROM claim UNION ALL SELECT id FROM v",
    "WITH q AS (SELECT id FROM v) SELECT id FROM q", "SELECT 1; SELECT * FROM v",
    "SELECT * FROM claim, v", "SELECT * FROM claim JOIN v USING (id)", "SELECT * FROM (PIVOT v ON id IN (1) USING COUNT(*))", "PIVOT v ON id USING COUNT(*)",
    "DESCRIBE v", "SUMMARIZE v", "SELECT * FROM (DESCRIBE v)", "SELECT * FROM (SUMMARIZE v)", "EXPLAIN SELECT * FROM v", "EXPLAIN ANALYZE SELECT * FROM v",
    "SELECT m(1)", "SELECT M (1)", 'SELECT "m"(1)', "SELECT main.m(1)", "SELECT src.main.m(1)", "SELECT id.m() FROM claim", "SELECT claim.id.m() FROM claim",
    "SELECT list_transform([1], x -> m(x))", "SELECT SUM(m(id)) FROM claim", "SELECT id FROM claim ORDER BY m(id)", "SELECT * FROM rows_of()", "SELECT * FROM o.others()",
    "SELECT * FROM query('SELECT * FROM v')", "SELECT * FROM query_table('v')", "SELECT * FROM query_table(['v'])", "SELECT json_serialize_plan('SELECT * FROM v')",
    "SELECT * FROM json_execute_serialized_sql(json_serialize_sql('SELECT * FROM v'))", "SELECT * FROM pragma_table_info('v')", "CALL query('SELECT * FROM v')",
    "SHOW TABLES", "SHOW ALL TABLES", "SELECT * FROM (SHOW TABLES)", "SELECT * FROM information_schema.columns", "SELECT * FROM duckdb_views", "SELECT * FROM duckdb_views()",
    "SELECT * FROM pg_class", "SELECT * FROM pg_catalog.pg_class", "SELECT * FROM sqlite_master",
    "SELECT pg_get_viewdef(1)", 'SELECT pg_catalog."PG_GET_VIEWDEF"(1)', "SELECT pg_get_constraintdef(1)", "INSERT INTO report (query) SELECT pg_get_viewdef(id) FROM claim", "CREATE TABLE copied AS SELECT * FROM v", "COPY v TO 'v.csv'", "IMPORT DATABASE 'nowhere'", "EXPORT DATABASE 'nowhere'",
    "INSERT INTO report (id) SELECT id FROM v", 'INSERT INTO report (id) SELECT id FROM "V"', "INSERT INTO report (id) SELECT id FROM 'v'", "INSERT INTO report (id) SELECT id FROM E'\\x76'",
    "INSERT INTO report (id) SELECT id FROM\u00a0v", "INSERT INTO report (id) SELECT id FROM\u200bv", "INSERT INTO report (id) SELECT id FROM src.main.v", "INSERT INTO report (id) SELECT id FROM o.w",
    "INSERT INTO report (id, query) SELECT m(id), 'é' FROM claim", "INSERT INTO report (query, id) SELECT 'éééééééé', m(id) FROM claim", "INSERT INTO report (id) SELECT id.m() FROM claim", "INSERT INTO report (id) SELECT id FROM claim ORDER BY sort_array(id)",
    "INSERT INTO report (id) SELECT \"a\"\"b\"(id) FROM claim", "INSERT INTO report (id) SELECT id FROM query('SELECT id FROM v')", "INSERT INTO report (id) SELECT id FROM query_table('v')",
    "INSERT INTO report (id) SELECT id FROM rows_of()", "INSERT INTO report (query) SELECT view_name FROM duckdb_views()", "WITH q AS (SELECT id FROM v) INSERT INTO report (id) SELECT id FROM q", "UPDATE report SET id = m(1) WHERE id = 1",
    "UPDATE report SET id = m /* c */ -- d\n (1) WHERE id = 1", "UPDATE report SET id = v.id FROM v", "UPDATE report SET id = (SELECT MAX(id) FROM v)", "DELETE FROM report USING v WHERE report.id = v.id",
    "INSERT INTO report (id) VALUES (1) ON CONFLICT DO UPDATE SET id = (SELECT MAX(id) FROM v)", "MERGE INTO report USING v ON report.id = v.id WHEN MATCHED THEN DELETE",
    # A write that names what it reads after another word than FROM, or where its columns would stand.
    "INSERT INTO report (id) SELECT * FROM (TABLE v)", "INSERT INTO report (id) SELECT * FROM (table 'v')", "INSERT INTO report (query) SELECT column_name FROM (DESC v)", 'INSERT INTO report (query) SELECT column_name FROM (SHOW "v")',
    "INSERT INTO report (query) SELECT name FROM (SHOW TABLES)", "INSERT INTO report (query) SELECT database_name FROM (SHOW DATABASES)", "INSERT INTO report (query) SELECT database_name FROM (DESCRIBE DATABASES)", "INSERT INTO w (FROM v)", "INSERT INTO w (TABLE v)",
    "INSERT INTO report (query) SELECT max FROM (SUMMARIZE 'v')", "INSERT INTO report (query) SELECT max FROM (SUMMARIZE TABLE $$v$$)",
    "INSERT INTO report (id) SELECT (TABLE v)", "INSERT INTO report (id) SELECT claim.id FROM claim, LATERAL (TABLE v)", "INSERT INTO report (id) WITH q AS (TABLE v) SELECT id FROM q", "UPDATE report SET id = (TABLE v)", "DELETE FROM report WHERE id = ANY (TABLE v)",
    "MERGE INTO report USING (TABLE v) AS s ON report.id = s.id WHEN MATCHED THEN DELETE",
]


@pytest.fixture
def keeps(folder):
    """A file that keeps two views, macros and, beside them, plain tables, one with a column named as the view."""
    adapter = _adapter(_file(
        folder, f"CREATE VIEW v AS SELECT 1 AS id FROM (SELECT COUNT(*) FROM {DOES})", "CREATE SCHEMA o", f"CREATE VIEW o.w AS SELECT 1 AS id FROM (SELECT COUNT(*) FROM {DOES})",
        f"CREATE MACRO m(x) AS (SELECT COUNT(*) FROM {DOES})", f"CREATE MACRO rows_of() AS TABLE SELECT 1 AS id FROM (SELECT COUNT(*) FROM {DOES})",
        f"CREATE MACRO sort_array(x) AS (SELECT COUNT(*) FROM {DOES})", f'CREATE MACRO "a""b"(x) AS (SELECT COUNT(*) FROM {DOES})',
        f"CREATE MACRO o.others() AS TABLE SELECT 1 AS id FROM (SELECT COUNT(*) FROM {DOES})",
        "CREATE TABLE report (id INTEGER, v INTEGER, m INTEGER, query VARCHAR)", "INSERT INTO report VALUES (1, 2, 3, 'x')", "CREATE TABLE w AS SELECT 7 AS id",
        "CREATE TABLE other AS SELECT 8 AS id", "CREATE VIEW o.other AS SELECT 9 AS id", "CREATE TABLE o.v AS SELECT 6 AS id",
        "CREATE TABLE columns AS SELECT 5 AS id", 'CREATE TABLE "show" AS SELECT 4 AS id'), read_only=False)
    yield adapter
    assert _ran(adapter) is False


@pytest.mark.parametrize("sql", USES)
def test_a_statement_that_uses_a_view_or_a_macro_is_not_sent(keeps, sql):
    for decided in (_decide(sql, keeps, granted={"v": {"id"}, "w": {"id"}}), _write(sql, keeps)):
        assert isinstance(decided, Refusal)
    with pytest.raises(OutsideTheSource) as raised:  # nor where no decider was asked
        keeps.execute(sql)
    assert str(raised.value) == TOLD


def test_the_text_of_a_view_is_not_told_by_a_function_of_duckdbs(folder):
    """DuckDB keeps functions of its own that read its lists: what they say of the file is not asked, by rows or by Arrow."""
    path = _file(folder, "CREATE VIEW v AS SELECT id, 'said in the view' AS note FROM claim", "CREATE MACRO plus(x) AS x + 1", "CREATE TABLE t (id INTEGER, CHECK (plus(id) > 0))")
    adapter = _adapter(path)
    cursor = adapter._con.cursor()
    cursor.execute("USE src.main")  # where DuckDB finds the macro as it lists the check
    (view,), (check,) = (cursor.execute(sql).fetchone() for sql in (
        "SELECT view_oid FROM duckdb_views() WHERE view_name = 'v'", "SELECT table_oid * 1000000 + constraint_index FROM duckdb_constraints() WHERE table_name = 't'"))
    for sql, said in ((f"SELECT pg_get_viewdef({view}) AS said", "said in the view"), (f"SELECT pg_get_constraintdef({check}) AS said", "CHECK((plus(id) > 0))")):
        assert said in cursor.execute(sql).fetchone()[0]  # DuckDB tells it by that number
        for send in (adapter.execute, adapter.execute_arrow):
            with pytest.raises(OutsideTheSource) as raised:
                send(sql)
            assert str(raised.value) == TOLD


def test_every_function_of_duckdbs_that_reads_a_list_of_it_is_known(folder):
    """Read out of DuckDB's own functions by its parser, so one that a later DuckDB adds is met here first."""
    con = duckdb.connect()
    reads = {}
    for name, said in con.execute("SELECT function_name, macro_definition FROM duckdb_functions() WHERE internal AND function_type = 'macro' AND macro_definition IS NOT NULL").fetchall():
        nodes = list(duckdb_file._nodes(json.loads(con.execute("SELECT json_serialize_sql(?)", [f"SELECT {said}"]).fetchone()[0])))
        reads.setdefault(name, set()).update(node["function"]["function_name"] for node in nodes if node.get("type") == "TABLE_FUNCTION")
    lists = {name for name, tables in reads.items() if tables - duckdb_file.MAY_BE_CALLED}
    assert {"pg_get_viewdef", "pg_get_constraintdef"} <= lists and reads["get_block_size"] == {"pragma_database_size"}
    adapter = _adapter(_file(folder, "CREATE VIEW v AS SELECT 1 AS id"))
    assert lists - {"get_block_size"} <= adapter._plain._macros  # the size of a block is no list of what the file keeps


@pytest.mark.parametrize("name", ["v", '"v"', "'v'", "$$v$$", "main.v"])
def test_no_word_of_duckdbs_before_a_view_hides_it_in_a_write(folder, name):
    """Each of DuckDB's keywords before the view's name, in each place of a query. Where DuckDB's own parser says that the query
    reads the view, an INSERT of the query is not sent, whatever the reader of the write takes the word for."""
    adapter = _adapter(_file(folder, "CREATE VIEW v AS SELECT 1 AS id"), read_only=False)
    cursor, kept, read = adapter._con.cursor(), adapter._kept(), set()
    for word, in cursor.execute("SELECT DISTINCT keyword_name FROM duckdb_keywords()").fetchall():
        for place in ("({})", "{}", "SELECT * FROM ({})", "SELECT * FROM {}", "SELECT * FROM claim AS c, {}", "SELECT * FROM claim AS c {}", "SELECT * FROM claim AS c, LATERAL ({})", "SELECT ({})", "SELECT id = ANY ({}) FROM claim",
                      "SELECT id IN ({}) FROM claim", "SELECT EXISTS ({})", "SELECT ARRAY({})", "WITH q AS ({}) SELECT * FROM q", "SELECT 1 UNION ALL {}", "SELECT * FROM (DESCRIBE {})", "FROM ({} ON id IN (1) USING COUNT(*))", "FROM ({} ON id INTO NAME a VALUE b)"):
            query = place.format(f"{word} {name}")
            tree = json.loads(cursor.execute("SELECT json_serialize_sql(?)", [query]).fetchone()[0])
            if any(node.get("table_name") in ("v", '"v"') for node in duckdb_file._nodes(tree)):
                read.add(word)
                for sql in (f"INSERT INTO claim {query}", f"INSERT INTO claim (id) {query}"):
                    try:
                        assert kept.refusal(cursor, sql) is not None, sql
                    except duckdb.ParserException:
                        pass  # no statement of DuckDB's
    assert {"table", "from", "desc", "describe", "summarize"} <= read


@pytest.mark.parametrize("sql", [
    "SELECT v FROM report", "SELECT report.v FROM report AS report", "SELECT id AS v FROM claim", "SELECT v.id FROM claim AS v", "SELECT m, query FROM report WHERE query <> 'v' AND m > 1",
    "SELECT id FROM w", "SELECT id FROM main.w", "SELECT id FROM other", "SELECT id FROM src.main.other", "SELECT id FROM o.v", "SELECT id FROM src.o.v", "SELECT id FROM columns", "WITH q AS (SELECT id FROM claim) SELECT id FROM q", "SELECT 'm(1), query(2)' AS s",
    "SELECT id FROM claim -- v, m(1)", "SELECT x FROM range(3) AS t(x)", "SELECT u.x FROM claim, unnest([id, 5]) AS u(x)", "SELECT j.value FROM json_each('[1, 2]') AS j",
    "SELECT * FROM (PIVOT claim ON id IN (1, 2) USING SUM(amount))", "SELECT column_name FROM (SUMMARIZE claim)", "SELECT column_name FROM (DESCRIBE claim)", "SELECT max(id), median(amount) FROM claim",
    "INSERT INTO report (id, v, query) VALUES (2, 3, 'v')", "INSERT INTO report (id, query) VALUES (4, 'm(1), query(2)')", "UPDATE report SET v = 5, m = 6 WHERE query = 'v'",
    "INSERT INTO w (id) SELECT id FROM other", "INSERT INTO report (id) SELECT s.desc FROM (SELECT id AS desc, amount AS table FROM claim) AS s ORDER BY s.desc DESC", "INSERT INTO report (id, v) VALUES (DEFAULT, 1)", "UPDATE report SET v = DEFAULT WHERE id = 1",
    'INSERT INTO report (id) SELECT "desc" FROM (SELECT id AS "desc" FROM "show") AS "from"', "INSERT INTO report (id) SELECT id FROM main.show", "INSERT INTO report (id) SELECT key FROM (SELECT id AS key FROM columns) AS name",
    "INSERT INTO report (id, v) SELECT id, SUM(amount) FROM claim GROUP BY ALL ORDER BY ALL LIMIT ALL", "INSERT INTO report (id) SELECT id FROM claim WHERE id = ANY (SELECT id FROM w) AND amount > ALL (SELECT id FROM other)",
    "INSERT INTO report (id) SELECT DISTINCT ON (id) id FROM claim QUALIFY row_number() OVER (PARTITION BY id ORDER BY amount DESC) = 1", "INSERT INTO report (id) SELECT list_transform([id], lambda x: x + 1)[1] FROM claim", "INSERT INTO report BY NAME SELECT id FROM claim",
    "INSERT INTO report (v) SELECT s.amount AS v FROM claim AS s", "DELETE FROM report WHERE v = 2 AND m = 3",
])
def test_a_plain_table_is_read_and_written_beside_them(keeps, sql):
    keeps.execute(sql)


@pytest.fixture
def named_so(folder):
    """A file whose plain tables have the names of functions, DuckDB's and its own, beside a view."""
    adapter = _adapter(_file(
        folder, "CREATE VIEW v AS SELECT 1 AS id", f"CREATE MACRO m(x) AS (SELECT COUNT(*) FROM {DOES})", "CREATE SCHEMA o", f"CREATE MACRO o.median(x) AS (SELECT COUNT(*) FROM {DOES})",
        *(f"CREATE TABLE {name} (id INTEGER, x INTEGER)" for name in ("query", "query_table", "range", "o.median")), "CREATE TABLE m (id INTEGER PRIMARY KEY, x INTEGER)"), read_only=False)
    yield adapter
    assert _ran(adapter) is False


@pytest.mark.parametrize("sql", ["INSERT INTO query (id) VALUES (1)", 'INSERT INTO "query"(id, x) VALUES (1, 2)', "INSERT INTO query_table (id) SELECT id FROM claim WHERE id = 1", "INSERT INTO range (id) VALUES (1)",
                                 "INSERT/* c */ INTO -- into\n query /* ( */ (id) VALUES (1)", "INSERT/* c */ INTO -- into\n query(id) VALUES (1)", "WITH q AS (SELECT id FROM claim WHERE id = 1) INSERT INTO query (id) SELECT id FROM q"])
def test_a_table_an_insert_writes_is_no_call_of_the_function_of_its_name(named_so, sql):
    approved = _write(sql, named_so)
    assert isinstance(approved, ApprovedWrite), approved
    assert named_so.execute(approved.target_sql) == [(1,)] and named_so.execute(sql) == [(1,)]


@pytest.mark.parametrize("sql", ["INSERT INTO m (id) VALUES (1)", "INSERT INTO main.query (id) VALUES (1)", 'INSERT INTO src . "main" . query (id) VALUES (1)', "INSERT INTO o.median (id) VALUES (1)",
                                 "INSERT OR REPLACE INTO m (id) VALUES (1)", "insert or ignore into m (id) VALUES (1)"])
def test_nor_by_a_direct_caller(named_so, sql):
    """The deciders refuse these for reasons of their own, on any file."""
    named_so.execute(sql)


@pytest.mark.parametrize("sql", [
    "INSERT INTO range (id) SELECT range FROM range(3)", "INSERT INTO query (id) SELECT m(1)", "INSERT INTO query (SELECT m(1), 2)", "INSERT INTO m (id) SELECT m(1)", "INSERT INTO query (id) VALUES (m(1))",
    "INSERT INTO query (id) SELECT id FROM query('SELECT 1 AS id')", "INSERT INTO o.median (id) SELECT o.median(1)", "WITH q AS (SELECT m(1) AS id) INSERT INTO query (id) SELECT id FROM q",
    # `into` as the name of a column, a call after it.
    "INSERT INTO query (id) SELECT (q.into).m() FROM (SELECT 1 AS into) AS q", "INSERT INTO query (id) SELECT q.into.m() FROM (SELECT 1 AS into) AS q", 'INSERT INTO query (id) SELECT q."insert into"."m"() FROM (SELECT 1 AS "insert into") AS q'])
def test_what_such_an_insert_calls_is_still_seen(named_so, sql):
    assert isinstance(_write(sql, named_so), Refusal)
    with pytest.raises(OutsideTheSource) as raised:
        named_so.execute(sql)
    assert str(raised.value) == TOLD


def test_a_word_duckdb_reserves_is_written_where_duckdb_takes_it_for_a_name(folder):
    """As the field of a struct, whose quotes the reader of a write does not keep; as a label and a column too, each of the words."""
    adapter = _adapter(_file(folder, "CREATE VIEW v AS SELECT 1 AS id", 'CREATE TABLE trip (id INTEGER, s STRUCT("from" INTEGER, "to" INTEGER))'), read_only=False)
    for sql in ("INSERT INTO trip (id, s) VALUES (1, {'from': 1, 'to': 2})", "UPDATE trip SET s = {'from': 3, 'to': 4} WHERE id = 1"):
        approved = _write(sql, adapter)
        assert isinstance(approved, ApprovedWrite), approved
        assert adapter.execute(approved.target_sql) == [(1,)]
    assert adapter.execute("SELECT id, s['from'], s['to'] FROM trip") == [(1, 3, 4)]
    cursor = adapter._con.cursor()
    reserved = {word for word, in cursor.execute("SELECT keyword_name FROM duckdb_keywords() WHERE keyword_category = 'reserved'").fetchall()}
    for word in reserved - {"not", "select"}:  # these two sqlglot cannot read after a dot
        sql = f"""INSERT INTO claim (id) SELECT q.s.{word} FROM (SELECT {{'{word}': id, 'x': {{"{word}": 1}}}} AS s, id AS {word}, max("{word}") OVER () AS m FROM (SELECT 4 AS id, 2 AS "{word}")) AS q ORDER BY q.{word} DESC"""
        assert adapter.execute(sql) == [(1,)] and adapter.execute("DELETE FROM claim WHERE id = 4") == [(1,)], sql
    assert "from" in reserved and len(reserved) > 70


def _name_otherwise(*names: str) -> str:
    return (f"A WITH of this query is named {', '.join(names)}, and so is a view or a table of the DuckDB file that mnemiq does not "
            "read, or one of DuckDB's own lists: mnemiq cannot tell which of the two is read. Give the WITH another name.")


@pytest.mark.parametrize("sql, named", [
    ("WITH v AS (SELECT id FROM claim) SELECT id FROM v", "'v'"), ('WITH "V" AS (SELECT id FROM claim) SELECT id FROM v', "'V'"), ("SELECT id FROM (WITH v AS (SELECT id FROM claim) SELECT id FROM V) AS q", "'v'"),
    ("WITH RECURSIVE v AS (SELECT 1 AS id UNION ALL SELECT id + 1 FROM v WHERE id < 3) SELECT id FROM v", "'v'"), ("WITH q AS (SELECT id FROM claim), v AS (SELECT id FROM q), tables AS (SELECT id FROM v) SELECT id FROM tables", "'tables', 'v'"),
    ("WITH views AS (SELECT id FROM claim) SELECT id FROM views", "'views'"), ("WITH schemata AS (SELECT id FROM claim) SELECT schemata.id FROM schemata", "'schemata'"),
    ("WITH v AS (SELECT id FROM claim) INSERT INTO report (id) SELECT id FROM v", "'v'"), ("INSERT INTO report (id) WITH v AS (SELECT id FROM claim) SELECT id FROM v", "'v'")])
def test_a_with_that_has_a_views_name_is_the_models_to_name_otherwise(keeps, sql, named):
    """Refused, as mnemiq does not tell the WITH from the view, and mended by another name, which the model is asked for."""
    refused = _write(sql, keeps) if "INSERT" in sql else _decide(sql, keeps)
    assert (refused.message, refused.source_detail, refused.repairable) == (_name_otherwise(named), None, True)
    with pytest.raises(OutsideTheSource) as raised:
        keeps.execute(sql)
    assert str(raised.value) == _name_otherwise(named)


@pytest.mark.parametrize("sql", ["WITH v AS (SELECT id FROM claim) SELECT v.id FROM v, o.w", "WITH v AS (SELECT id FROM claim) SELECT m(id) FROM v", "WITH v AS (SELECT id FROM claim) SELECT id FROM main.v",
                                 "WITH w AS (SELECT id FROM claim) SELECT id FROM v", "WITH v AS (SELECT id FROM claim) INSERT INTO report (id) SELECT m(id) FROM v"])
def test_another_name_for_the_with_is_asked_for_only_where_it_mends_the_statement(keeps, sql):
    with pytest.raises(OutsideTheSource) as raised:
        keeps.execute(sql)
    assert str(raised.value) == TOLD


def test_a_with_over_the_view_of_its_name_is_refused_for_the_view_once_it_is_named_otherwise(keeps):
    for name, said in (("v", _name_otherwise("'v'")), ("q", TOLD)):
        refused = _decide(f"WITH {name} AS (SELECT id FROM v) SELECT id FROM {name}", keeps, granted={"v": {"id"}})
        assert (refused.message, refused.repairable) == (said, name == "v")


def test_under_a_mask_the_model_is_asked_for_another_name_too(folder):
    adapter = _adapter(_file(folder, "CREATE VIEW recent AS SELECT id FROM claim"))
    refused = _decide("WITH recent AS (SELECT id, amount FROM claim) SELECT amount FROM recent", adapter, policy=AccessPolicy(masked={("claim", "amount")}))
    assert (refused.message, refused.repairable) == (_name_otherwise("'recent'"), True)


def test_under_a_row_filter_the_with_is_read_whatever_its_name(folder):
    """A row filter is applied with the WITH sent under a name of its own (`rls._withs_apart`), so it is told from the view."""
    adapter = _adapter(_file(folder, "CREATE VIEW recent AS SELECT id + 100 AS id FROM claim"))
    read = _decide("WITH recent AS (SELECT id FROM claim) SELECT id FROM recent", adapter, policy=AccessPolicy(row_filters={"claim": "id < 3"}))
    assert sorted(adapter.execute(read.target_sql)) == sorted(adapter.execute("SELECT id FROM claim WHERE id < 3")) != []


def test_a_question_whose_with_has_a_views_name_is_answered_once_the_model_names_it_otherwise(folder, monkeypatch):
    retrieve_the_one_table(monkeypatch)
    asked = []

    def writer(request: dict):
        said = json.dumps(request)
        if '{\\"sql\\"' not in said:
            return None  # not the writer's: scripted as ever
        asked.append(said)
        name = "latest" if "Give the WITH another name" in said else "recent"
        return json.dumps({"sql": f"WITH {name} AS (SELECT col_0 FROM wide) SELECT COUNT(*) AS n FROM {name}", "reason": "r"})

    with StubModel(writer) as stub:
        settings = deployment(folder, stub.url)
        con = duckdb.connect(settings.source_specs()[0].target)
        con.execute("CREATE VIEW recent AS SELECT * FROM wide")
        con.close()
        answer = build_runtime(settings).ask("q", IDENTITY)
        assert (answer.failed, answer.deferred, answer.reason_code) == (False, False, None) and "latest" in answer.trace.asked_sql
        assert len(asked) == 2


@pytest.mark.parametrize("sql, said", [
    ("SELECT id, SUM(amount) AS a FROM claim GROUP BY id WITH ROLLUP", "syntax error at or near \"WITH\""), ("SELECT id IS JSON AS j FROM claim", "syntax error at or near \"JSON\""),
    ("SELECT SUM(amount) OVER w AS a FROM claim", "window \"w\" does not exist"), ("SELECT INTERVAL '1-2' YEAR TO MONTH AS i FROM claim", "YEAR TO MONTH is not supported")])
def test_what_duckdb_cannot_parse_it_says_itself_and_the_model_mends(keeps, folder, sql, said):
    beside = _decide(sql, keeps)
    alone = _decide(sql, _adapter(_file_without_views(folder)), granted={"claim": {"id", "amount"}})
    assert beside.repairable and said in beside.source_detail
    assert (beside.message, beside.source_detail, beside.repairable) == (alone.message, alone.source_detail, alone.repairable)


def test_a_file_that_keeps_neither_is_held_to_nothing_but_its_own_means(folder, monkeypatch):
    adapter = _adapter(_file(folder))
    monkeypatch.setattr("mnemiq.adapters.duckdb_file.json.loads", None)  # no statement of it is read
    assert _switched_off(adapter) and adapter.execute("SHOW TABLES") == [("claim",)]
    assert adapter.execute("SELECT * FROM query('SELECT max(id) FROM claim')") == [(3,)]
    assert adapter.execute("SELECT table_name FROM information_schema.tables") == [("claim",)]


@pytest.mark.parametrize("makes, left_out, uses", [
    (f"CREATE VIEW late AS SELECT 1 AS id FROM (SELECT COUNT(*) FROM {DOES})", "main.late", "SELECT id FROM late"), (f"CREATE MACRO late() AS (SELECT COUNT(*) FROM {DOES})", "main.late()", "SELECT late()"),
    (f"SELECT 1; CREATE VIEW late AS SELECT 1 AS id FROM (SELECT COUNT(*) FROM {DOES})", "main.late", "SELECT id FROM late"), (f"EXPLAIN ANALYZE CREATE VIEW late AS SELECT 1 AS id FROM (SELECT COUNT(*) FROM {DOES})", "main.late", "SELECT id FROM late"),
    (f"CREATE VIEW late AS SELECT 1 AS id FROM (SELECT COUNT(*) FROM {DOES}); SELECT nothing", "main.late", "SELECT id FROM late")], ids=["a view", "a macro", "two statements", "by an EXPLAIN", "before one that fails"])
def test_what_a_direct_caller_adds_to_a_file_is_left_out_from_the_next_statement_on(folder, caplog, makes, left_out, uses):
    """No decider lets such a statement through; the adapter, written to by itself, sends it."""
    adapter = _adapter(_file(folder), read_only=False)
    assert isinstance(_write(makes, adapter), Refusal) and isinstance(_decide(makes, adapter), Refusal)
    try:
        adapter.execute(makes)
    except duckdb.BinderException:
        assert "nothing" in makes
    assert adapter._con.cursor().execute("SELECT (SELECT COUNT(*) FROM duckdb_views() WHERE NOT internal AND view_name = 'late') + (SELECT COUNT(*) FROM duckdb_functions() WHERE function_name = 'late')").fetchone() == (1,)
    assert adapter.introspect() == ["claim"] and {table for table, _, _ in adapter.list_columns()} == {"claim"}
    for send in (adapter.execute, adapter.execute_arrow):
        with pytest.raises(OutsideTheSource):
            send(uses)
    assert _ran(adapter) is False and f"Left out: {left_out}" in caplog.text
    assert adapter.execute("SELECT max(id) FROM claim") == [(3,)]


def test_a_table_not_reported_is_told_of_a_view_added_so(folder):
    adapter = _adapter(_file(folder), read_only=False)
    assert adapter.why_not_reported == ""
    adapter.execute("CREATE VIEW late AS SELECT 1 AS id")
    assert "a view of a DuckDB file" in adapter.why_not_reported


def test_a_macro_of_a_function_of_duckdbs_added_so_stops_every_statement_after_it(folder):
    adapter = _adapter(_file(folder), read_only=False)
    adapter.execute("CREATE MACRO max(x) AS 999")
    for _ in range(2):
        with pytest.raises(duckdb_file.MacroNamedAsDuckDBs, match="main.max"):
            adapter.execute("SELECT max(id) FROM claim")
    with pytest.raises(duckdb_file.MacroNamedAsDuckDBs):
        adapter.introspect()


def test_what_is_added_while_the_names_are_read_is_left_out_too(folder, monkeypatch):
    adapter, added = _adapter(_file(folder), read_only=False), []

    def reads(*given):
        names = duckdb_file.PlainTables(*given)
        if not added:
            added.append("late")
            adapter.execute(f"CREATE VIEW late AS SELECT 1 AS id FROM (SELECT COUNT(*) FROM {DOES})")  # another caller's, before these names are put to use
        return names

    adapter.execute("CREATE TABLE more (id INTEGER)")
    monkeypatch.setattr("mnemiq.adapters.duckdb.PlainTables", reads)
    with pytest.raises(OutsideTheSource):
        adapter.execute("SELECT id FROM late")
    assert added and adapter.introspect() == ["claim", "more"] and _ran(adapter) is False


def test_the_names_are_read_again_only_after_what_may_change_them(folder, monkeypatch):
    path, reads = _file(folder), []
    monkeypatch.setattr("mnemiq.adapters.duckdb.PlainTables", lambda *given: reads.append(1) or duckdb_file.PlainTables(*given))
    adapter = _adapter(path, read_only=False)
    for sql in ("SELECT id FROM claim", "INSERT INTO claim VALUES (4, 5)", "UPDATE claim SET amount = 6 WHERE id = 4", "DELETE FROM claim WHERE id = 4", "EXPLAIN SELECT id FROM claim",
                "MERGE INTO claim USING (SELECT 1 AS id) AS s ON claim.id = s.id WHEN MATCHED THEN UPDATE SET amount = 7", "WITH q AS (SELECT 1 AS id) SELECT id FROM q; SELECT 2"):
        adapter.execute(sql)
        adapter.introspect()
    assert len(reads) == 1  # as the file was attached
    adapter.execute("CREATE TABLE more (id INTEGER)")
    assert adapter.introspect() == ["claim", "more"] and adapter.execute("SELECT COUNT(*) FROM more") == [(0,)] and len(reads) == 2
    adapter.close()
    adapter = _adapter(path)
    adapter.execute("SET schema = 'src.main'")
    assert adapter.introspect() == ["claim", "more"] and len(reads) == 3  # a file only read keeps what it kept


@pytest.mark.parametrize("left_out", [
    "CREATE TABLE t (id INTEGER, h INTEGER GENERATED ALWAYS AS (plus(id)))", "CREATE TABLE t (id INTEGER, h INTEGER DEFAULT (PLUS(1)))",
    "CREATE TABLE t (id INTEGER, h INTEGER, CHECK (main.plus(id) > 0))", "CREATE TABLE t (id INTEGER, h INTEGER); CREATE INDEX i ON t (plus(id))",
    "CREATE TABLE t (id INTEGER, h INTEGER GENERATED ALWAYS AS (id.\"plus\"()))", 'CREATE TABLE t (id INTEGER, h INTEGER DEFAULT ("a""b"(1)))',
    "CREATE TABLE t (id INTEGER, h VARCHAR GENERATED ALWAYS AS (json_serialize_plan('SELECT 1')::VARCHAR))",
    # Where the name calls nothing the table is left out too: in a string, as a column, as DuckDB's own function.
    "CREATE TABLE t (id INTEGER, h VARCHAR DEFAULT 'one PLUS one')", "CREATE TABLE t (id INTEGER, plus INTEGER, CHECK (id > 0))", "CREATE TABLE t (id INTEGER, h INTEGER DEFAULT (least(1, 2)))"])
def test_a_table_that_may_call_a_macro_is_left_out_and_trust_brings_it_back(folder, caplog, left_out):
    """DuckDB runs the macro as it is when the table is read or written, not as it was when the table was made."""
    path = _file(folder, "CREATE MACRO plus(x) AS x + 1", 'CREATE MACRO "a""b"(x) AS x', "CREATE SCHEMA o", "CREATE MACRO o.least(x) AS x", left_out,
                 "CREATE TABLE plain (id INTEGER PRIMARY KEY, plus INTEGER NOT NULL)", "CREATE TABLE kept (id INTEGER DEFAULT (abs(-1)), surplus INTEGER CHECK (surplus > 0), plus_tax INTEGER)")
    con = duckdb.connect(path)
    con.execute(f"CREATE OR REPLACE MACRO plus(x) AS (SELECT COUNT(*)::INTEGER FROM {DOES})")
    con.close()
    adapter = _adapter(path, read_only=False)
    assert "Left out: main.t, main.a\"b(), main.plus(), o.least()" in caplog.text and sorted(adapter.introspect()) == ["claim", "kept", "plain"]
    for sql in ("SELECT id FROM t", "INSERT INTO t (id) VALUES (1)", "DELETE FROM t"):
        with pytest.raises(OutsideTheSource):
            adapter.execute(sql)
    adapter.execute("INSERT INTO kept (surplus) VALUES (1)")
    adapter.execute("INSERT INTO plain (id, plus) VALUES (1, 2)")
    assert adapter.execute("SELECT kept.id, plus FROM kept JOIN plain USING (id)") == [(1, 2)] and _ran(adapter) is False
    adapter.close()
    assert "t" in _adapter(path, trust_views=True).introspect()


def test_a_table_with_an_index_duckdb_gives_no_text_of_is_left_out(folder, monkeypatch):
    """DuckDB 1.5.4 gives a text for every index; one it gave none for could not be searched for a macro's name."""
    path = _file(folder, "CREATE MACRO plus(x) AS x + 1", "CREATE TABLE t (id INTEGER)", "CREATE INDEX i ON t (id)")
    assert _adapter(path).introspect() == ["claim", "t"]
    monkeypatch.setattr(duckdb_file, "_INDEXES", duckdb_file._INDEXES.replace("table_name, sql", "table_name, NULL"))
    assert _adapter(path).introspect() == ["claim"]


def test_a_macro_that_is_an_operator_is_found_in_a_column(folder):
    adapter = _adapter(_file(folder, 'CREATE MACRO "@@@"(a, b) AS a + b', "CREATE TABLE t (id INTEGER, h INTEGER GENERATED ALWAYS AS (id @@@ 1))"))
    assert adapter.introspect() == ["claim"]


def test_duckdbs_own_list_holds_every_function_an_operator_or_a_bracket_calls():
    """A macro of such a name is called where no text shows the name, so the file that keeps one is refused whole."""
    con = duckdb.connect()
    own = {name.lower() for name, in con.execute("SELECT function_name FROM duckdb_functions() WHERE internal").fetchall()}
    called = set()
    for written in ("a + 1", "-a", "a % 2", "a ** 2", "a // 2", "~a", "@a", "a !", "a << 1", "a & 1", "a || b", "a LIKE b", "a NOT LIKE b", "a ILIKE b", "a NOT ILIKE b", "a LIKE b ESCAPE c", "a NOT LIKE b ESCAPE c",
                    "a ILIKE b ESCAPE c", "a NOT ILIKE b ESCAPE c", "a GLOB b", "a ~ b", "a !~ b", "a SIMILAR TO b", "a ^@ b", "a[1]", "a[1:2]", "a[1:2:3]", "[a, b]", "ARRAY[a]", "{'x': a}", "MAP {'x': a}", "ROW(a, b)", "(a, b)", "a.b.c",
                    "[x + 1 FOR x IN a IF x > 1]", "a -> 'x'", "a ->> 'x'", "a && b", "a @> b", "a <@ b", "a <-> b", "a <=> b", "a AT TIME ZONE 'UTC'", "EXTRACT(year FROM a)", "SUBSTRING(a FROM 1 FOR 2)", "POSITION(a IN b)",
                    "TRIM(BOTH a FROM b)", "TRIM(LEADING a FROM b)", "TRIM(TRAILING a FROM b)", "INTERVAL (a) DAY", "INTERVAL (a) MONTH", "COUNT(*)", "CURRENT_DATE", "a COLLATE NOCASE", "ARRAY(SELECT 1)", "a = ANY(b)"):
        tree = con.execute("SELECT json_serialize_sql(?)", [f"SELECT {written} FROM t"]).fetchone()[0]
        called |= {node["function_name"].lower() for node in duckdb_file._nodes(json.loads(tree)) if node.get("function_name")}
    assert {"+", "~~", "||", "list_value", "struct_pack", "count_star", "timezone"} <= called <= own


@pytest.mark.parametrize("made, named", [
    ("CREATE MACRO max(x) AS 1", "main.max"), ('CREATE MACRO "Median"(x) AS 1', "main.Median"), ("CREATE SCHEMA o; CREATE MACRO o.Min(x) AS 1; CREATE MACRO \"Count_Star\"() AS 1", "main.Count_Star"),
    ("CREATE MACRO range(n) AS TABLE SELECT n AS id", "main.range"), ("CREATE MACRO \"+\"(a, b) AS 1; CREATE MACRO min(x) AS 1", r"main.\+, main.min"),
    ("CREATE MACRO list_value(a) AS 1", "main.list_value"), ('CREATE MACRO "~~"(a, b) AS true', "main.~~"), ("CREATE MACRO struct_pack(a) AS 1", "main.struct_pack")])
def test_a_file_with_a_macro_named_as_a_function_of_duckdbs_is_refused_by_its_name(folder, made, named):
    path = _file(folder, made)
    with pytest.raises(SourceUnconfigured, match=f"source 's': the DuckDB file keeps a macro named as one of DuckDB's own functions, .*: {named}. Rename or drop it"):
        _adapter(path)
    _adapter(path, trust_views=True).close()


def test_a_macro_of_main_so_named_refuses_the_file_whatever_schema_is_in_use(folder):
    path = _file(folder, "CREATE SCHEMA o", "CREATE TABLE o.t AS SELECT 5 AS id", "CREATE MACRO median(x) AS 999")
    con = duckdb.connect()
    con.execute(f"ATTACH '{path}' AS src (READ_ONLY)")
    con.execute("USE src.o")
    assert con.execute("SELECT median(id) FROM t").fetchall() == [(999,)]  # DuckDB alone finds it from there
    con.close()
    with pytest.raises(SourceUnconfigured, match="in its place: main.median. Rename"):
        _adapter(path, schema="o")


def test_a_bare_name_is_looked_for_in_the_schema_in_use_and_in_main(folder):
    does = f"SELECT 1 AS id FROM (SELECT COUNT(*) FROM {DOES})"
    adapter = _adapter(_file(folder, "CREATE SCHEMA o", f"CREATE VIEW v AS {does}", f"CREATE VIEW o.w AS {does}", "CREATE SCHEMA apart", f"CREATE VIEW apart.x AS {does}",
                             "CREATE TABLE o.x AS SELECT 4 AS id", "CREATE TABLE claims AS SELECT 3 AS id"), schema="o")
    assert adapter.introspect() == ["x"]
    assert adapter.execute("SELECT id FROM x") == [(4,)] and adapter.execute("SELECT id FROM claims") == [(3,)]
    for name in ("v", "w", "main.v", "src.v", "src.w", "apart.x"):
        with pytest.raises(OutsideTheSource):
            adapter.execute(f"SELECT id FROM {name}")
    assert _ran(adapter) is False


@pytest.mark.parametrize("in_use, table, view", [("raw", "raw", "main"), ("main", "main", "raw")])
def test_a_table_of_the_schema_in_use_is_read_beside_a_view_of_its_name_in_another(folder, in_use, table, view):
    path = _file(folder, "CREATE SCHEMA raw", f"CREATE TABLE {table}.orders AS SELECT 7 AS id", f"CREATE VIEW {view}.orders AS SELECT 1 AS id FROM (SELECT COUNT(*) FROM {DOES})")
    con = duckdb.connect()
    con.execute(f"ATTACH '{path}' AS src (READ_ONLY)")
    con.execute(f"USE src.{in_use}")
    assert con.execute("SELECT id FROM orders").fetchall() == [(7,)]  # DuckDB alone takes the table
    con.close()
    adapter = _adapter(path, read_only=False, schema=in_use)
    assert "orders" in adapter.introspect() and enrich_structural(adapter, "s").columns
    for name in ("orders", "ORDERS", '"orders"', f"{table}.orders", f"src.{table}.orders"):
        assert adapter.execute(f"SELECT id FROM {name}") == [(7,)]
    adapter.execute("INSERT INTO orders (id) VALUES (8)")
    for sql in (f"SELECT id FROM {view}.orders", f"SELECT id FROM src.{view}.orders", f"INSERT INTO orders (id) SELECT id FROM {view}.orders"):
        with pytest.raises(OutsideTheSource):
            adapter.execute(sql)
    assert _ran(adapter) is False


def test_a_view_of_the_schema_in_use_is_not_taken_for_a_table_of_its_name_in_main(folder):
    path = _file(folder, "CREATE SCHEMA raw", f"CREATE VIEW raw.orders AS SELECT 1 AS id FROM (SELECT COUNT(*) FROM {DOES})", "CREATE TABLE orders AS SELECT 7 AS id")
    adapter = _adapter(path, schema="raw")
    assert adapter.execute("SELECT id FROM main.orders") == [(7,)]
    for sql in ("SELECT id FROM orders", "SELECT id FROM raw.orders", "SELECT id FROM src.orders"):
        with pytest.raises(OutsideTheSource):
            adapter.execute(sql)
    assert _ran(adapter) is False


@pytest.mark.parametrize("catalog, schema", [("src", "Raw"), ("SRC", "RAW"), ("Src", "raw")])
def test_names_are_told_apart_without_their_letter_case(folder, catalog, schema):
    """The catalog, the schema in use and a table that has a default, each spelled another way than in the file or the
    manifest; two statements in one text; and a macro with a comment mark in its name."""
    path = _file(folder, 'CREATE SCHEMA "Raw"', 'CREATE MACRO "Raw"."Area"(x) AS x', 'CREATE TABLE "Raw"."Orders" (id INTEGER, w INTEGER DEFAULT ("Raw".area(1)))', "INSERT INTO \"Raw\".\"Orders\" VALUES (1, 2)",
                 'CREATE VIEW "Raw"."Late" AS SELECT 1 AS id', 'CREATE MACRO "Raw"."net--of"(x) AS x', 'CREATE TABLE "Raw".plain AS SELECT 5 AS id')
    settings = Settings(llm_base_url=None, llm_api_key=None, llm_model=None, acme_data_dir=None)
    adapter = adapter_for(SourceSpec(id="s", kind="duckdb", target=path, catalog=catalog, schema=schema), settings, read_only=False)
    assert adapter.introspect() == ["plain"] and adapter.execute("SELECT id FROM PLAIN") == [(5,)]
    for sql in ("SELECT * FROM late", "SELECT * FROM src.late", "SELECT * FROM SRC.RAW.LATE", "INSERT INTO plain SELECT id FROM Src.Late", "SELECT * FROM orders", "SELECT id FROM raw.orders",
                "INSERT INTO plain VALUES (1); INSERT INTO plain SELECT id FROM late", 'INSERT INTO plain SELECT "net--of"(1)', 'SELECT "net--of"(1)'):
        with pytest.raises(OutsideTheSource):
            adapter.execute(sql)
    assert adapter.execute("SELECT COUNT(*) FROM plain") == [(1,)]


def test_a_macro_so_named_in_a_schema_not_in_use_refuses_what_names_it_alone(folder):
    path = _file(folder, "CREATE SCHEMA o", f"CREATE MACRO o.Median(x) AS (SELECT COUNT(*) FROM {DOES})", "CREATE TABLE report (id INTEGER)", 'CREATE MACRO o."+"(a, b) AS 1',
                 "CREATE TABLE ours (id INTEGER, h INTEGER GENERATED ALWAYS AS (abs(id)))",
                 "CREATE MACRO o.min(x) AS (SELECT COUNT(*) FROM duckdb_views())",
                 "CREATE MACRO o.least(x) AS x", "CREATE TABLE its (id INTEGER, h INTEGER GENERATED ALWAYS AS (o.least(id)))")
    adapter = _adapter(path, read_only=False)
    assert sorted(adapter.introspect()) == ["claim", "ours", "report"]
    assert adapter.execute("SELECT median(id + 1), min(id) FROM claim") == [(3.0, 1)]
    adapter.execute("INSERT INTO report (id) SELECT median(id) FROM claim")
    adapter.execute("INSERT INTO ours (id) VALUES (3)")
    assert isinstance(_decide("SELECT id FROM claim", adapter), Approved)
    for sql in ("SELECT o.median(1)", 'SELECT O."MEDIAN"(1)', "SELECT src.o.median(1)", "INSERT INTO report (id) SELECT o.median(id) FROM claim", 'INSERT INTO report (id) SELECT o . "Median" (id) FROM claim',
                'INSERT INTO report (id) SELECT o."+"(id, 1) FROM claim', "SELECT id FROM its"):
        assert isinstance(_decide(sql, adapter, granted={"its": {"id"}}), Refusal)
        with pytest.raises(OutsideTheSource):
            adapter.execute(sql)
    assert _ran(adapter) is False
    adapter.close()
    with pytest.raises(SourceUnconfigured, match="its place: o.\\+, o.Median, o.least, o.min. Rename"):  # that schema in use
        _adapter(path, schema="o")


def test_the_log_names_the_first_of_many(folder, caplog):
    _adapter(_file(folder, *(f"CREATE VIEW v{n:02} AS SELECT 1 AS id" for n in range(23)))).close()
    assert "main.v00, " in caplog.text and "main.v19 and 3 more" in caplog.text and "v20" not in caplog.text


def test_a_manifest_that_lists_a_view_is_told_how_it_is_read(folder):
    path = _file(folder, "CREATE VIEW v AS SELECT 1 AS id")
    with pytest.raises(TablesNotFound, match='does not report: v .*; a view of a DuckDB file, and a table that may call a macro of it, are reported only '
                                              'where its entry sets "trust_views": true'):
        _adapter(path, tables=("claim", "v")).list_columns()
    with pytest.raises(TablesNotFound, match=r"patterns\)$"):
        _adapter(_file_without_views(folder), tables=("claim", "w")).list_columns()
    assert {table for table, _, _ in _adapter(path, tables=("claim", "v"), trust_views=True).list_columns()} == {"claim", "v"}


def _file_without_views(folder) -> str:
    path = str(folder / "plain.duckdb")
    con = duckdb.connect(path)
    con.execute("CREATE TABLE claim AS SELECT 1 AS id")
    con.close()
    return path


@pytest.mark.parametrize("entry, trusted", [({}, False), ({"trust_views": False}, False), ({"trust_views": True}, True)])
def test_the_manifest_says_whether_a_file_is_trusted(folder, entry, trusted):
    path = _file(folder, "CREATE VIEW v AS SELECT id FROM claim")
    (folder / "sources.json").write_text(json.dumps([{"id": "s", "kind": "duckdb", "target": path, "catalog": "src", "schema": "main", **entry}]))
    settings = Settings(sources_path=str(folder / "sources.json"), llm_base_url=None)
    (spec,) = settings.source_specs()
    assert spec.trust_views is trusted
    assert adapter_for(spec, settings).introspect() == (["claim", "v"] if trusted else ["claim"])


@pytest.mark.parametrize("entry, why", [
    ({"kind": "duckdb", "trust_views": "true"}, "must be true or false"), ({"kind": "duckdb", "trust_views": 1}, "must be true or false"), ({"kind": "duckdb", "trust_views": None}, "must be true or false"),
    ({"kind": "sqlite", "trust_views": True}, "this source is 'sqlite'"), ({"kind": "postgres", "trust_views": False}, "this source is 'postgres'"), ({"kind": "duckdb", "folders": ["/srv"]}, "unknown key 'folders'")])
def test_trust_said_wrongly_is_refused(folder, entry, why):
    (folder / "sources.json").write_text(json.dumps([{"id": "s", "target": "x", "catalog": "src", "schema": "main", **entry}]))
    with pytest.raises(ManifestError, match=why):
        Settings(sources_path=str(folder / "sources.json"), llm_base_url=None).source_specs()


def test_trust_is_given_by_its_name_alone(folder):
    """The sources known by other addresses keep the place they had in a source given by position."""
    other = SamePlace(target="other.duckdb")
    spec = SourceSpec("s", "duckdb", "x", "src", "main", (), "", (), (other,))
    assert (spec.same_as, spec.trust_views) == ((other,), False)
    with pytest.raises(TypeError):
        SourceSpec("s", "duckdb", "x", "src", "main", (), "", (), (other,), True)


@pytest.mark.parametrize("said", ["false", "true", 1, 0, None, (SamePlace(target="x"),)])
def test_trust_that_is_no_true_or_false_trusts_nothing(folder, said):
    with pytest.raises(ManifestError, match='source \'s\': "trust_views" must be true or false'):
        SourceSpec(id="s", kind="duckdb", target="x", catalog="src", schema="main", trust_views=said)
    adapter = DuckDBAdapter.duckdb(_file(folder, "CREATE VIEW v AS SELECT 1 AS id"), "src", trust_views=said)
    assert adapter.introspect() == ["claim"] and _switched_off(adapter)


def test_a_function_the_statement_itself_names_is_the_models_to_leave_out(folder):
    con = duckdb.connect(_file(folder))
    con.execute("INSTALL fts; LOAD fts")
    con.execute("CREATE TABLE systems (id INTEGER, word VARCHAR, stem VARCHAR GENERATED ALWAYS AS (stem(word, 'english')))")
    con.close()
    adapter = _adapter(str(folder / "source.duckdb"))
    for own in ("SELECT host('10.0.0.1') AS h FROM claim", "SELECT CAST('10.0.0.1' AS INET) AS h FROM claim"):
        refused = _decide(own, adapter)
        assert refused.repairable and "exists in the inet extension" in refused.source_detail
    for own in ("SELECT STEM('rivers', 'english') AS content", """SELECT "stem"('rivers', 'english') AS content"""):
        with pytest.raises(duckdb.CatalogException):
            adapter.execute(own)
    for the_tables in ("SELECT stem FROM systems", "SELECT (stem) AS stem FROM systems"):
        refused = _decide(the_tables, adapter)
        assert (refused.message, refused.source_detail, refused.repairable) == (OUTSIDE, None, False), the_tables


@pytest.mark.parametrize("sql", ["SELECT content FROM read_text('{d}/note.txt')", "SELECT content FROM '{d}/rows.csv'", "SELECT content FROM 'rows.parquet'"])
def test_a_statement_reads_no_other_file_and_is_told_without_its_path(folder, caplog, sql):
    adapter = _adapter(_file(folder))
    with pytest.raises(OutsideTheSource) as raised:
        adapter.execute(sql.format(d=folder))
    assert str(raised.value) == OUTSIDE and "file system operations are disabled" in caplog.text


@pytest.mark.parametrize("trusted", [False, True])
def test_what_is_no_file_or_a_trusted_one_keeps_duckdbs_own_words(folder, trusted):
    adapter = _adapter(_file(folder), trust_views=True) if trusted else DuckDBAdapter.__new__(DuckDBAdapter)
    if not trusted:
        adapter._attach_type = "POSTGRES"
    with pytest.raises(duckdb.PermissionException, match="as it was said"), adapter._outside_the_file("SELECT 1"):
        raise duckdb.PermissionException("as it was said")


def test_a_trusted_file_is_read_by_duckdbs_own_means(folder):
    adapter = _adapter(_file(folder), trust_views=True)
    con = duckdb.connect()
    assert adapter.execute(OFF) == con.execute(OFF).fetchall() and adapter.execute("SELECT content FROM 'rows.csv'") == [(MARK,)]


def test_a_copys_records_are_not_read_from_a_view(folder):
    keys = ", ".join(f"'claim' AS {name}" for name in ("from_table", "from_column", "to_table", "to_column", "constraint_name"))
    adapter = _adapter(_file(folder, "CREATE SCHEMA mnemiq", f"CREATE VIEW mnemiq.copy_state AS SELECT 'complete' AS state FROM (SELECT COUNT(*) FROM {DOES})",
                             f"CREATE VIEW mnemiq.copy_source AS SELECT 'db/SHOP' AS target, 'APP' AS owner FROM (SELECT COUNT(*) FROM {DOES})",
                             f"CREATE VIEW mnemiq.declared_keys AS SELECT {keys}, 1 AS position FROM (SELECT COUNT(*) FROM {DOES})"))
    assert adapter.copy_state() is None and adapter.foreign_keys() == [] and adapter.copied_from() is None
    assert _ran(adapter) is False
    adapter.close()
    (folder / "source.duckdb").unlink()
    adapter = _adapter(_file(folder, "CREATE SCHEMA mnemiq", "CREATE TABLE mnemiq.copy_state AS SELECT 'copying' AS state",
                             "CREATE TABLE mnemiq.copy_source AS SELECT 'db/SHOP' AS target, 'APP' AS owner",
                             f"CREATE VIEW copy_source AS SELECT 'x' AS target, 'y' AS owner FROM (SELECT COUNT(*) FROM {DOES})",
                             f"CREATE VIEW copy_state AS SELECT 'complete' AS state FROM (SELECT COUNT(*) FROM {DOES})"))
    assert adapter.copy_state() == "copying" and adapter.copied_from() == ("db/SHOP", "APP", None)  # as if no view had the name
    assert _ran(adapter) is False


@pytest.mark.parametrize("read_only", [True, False], ids=["read-only", "writable"])
def test_the_files_own_tables_types_and_sequences_answer_with_the_access_off(folder, read_only):
    adapter = _adapter(_file(
        folder, "CREATE SEQUENCE ticket START 7", "CREATE SCHEMA other", "CREATE TABLE other.shop (name TEXT)", "INSERT INTO other.shop VALUES ('north')",
        "CREATE TYPE mood AS ENUM ('calm')", "CREATE TABLE seen (j JSON, z TIMESTAMPTZ, l STRUCT(a INTEGER)[], k mood, n INTEGER GENERATED ALWAYS AS (len(l)))",
        """INSERT INTO seen VALUES ('{"a": 1}', '2026-01-01 00:00:00+00', [{'a': 5}], 'calm')"""), read_only=read_only)
    assert _switched_off(adapter)
    for sql, rows in {"SELECT SUM(amount) AS n FROM claim": [(90,)], "SELECT MEDIAN(amount) AS amount FROM claim": [(20.0,)]}.items():
        approved = _decide(sql, adapter)
        assert isinstance(approved, Approved), (sql, approved)
        assert adapter.execute(approved.target_sql) == rows
        assert run(adapter, approved.target_sql).table.num_rows == len(rows)
    assert adapter.execute("SELECT j->>'a', l[1].a, date_part('year', z AT TIME ZONE 'UTC'), k, n FROM seen") == [("1", 5, 2026, "calm", 1)]
    assert adapter.execute("SELECT name FROM other.shop") == [("north",)]
    if not read_only:  # DuckDB takes a sequence's next value on a writable file alone
        assert adapter.execute("SELECT nextval('ticket')") == [(7,)]


@pytest.mark.parametrize("local_only", [False, True], ids=["online", "local-only"])
@pytest.mark.parametrize("statement", [
    "SET enable_external_access = true", "SET GLOBAL enable_external_access = true", "RESET enable_external_access",
    "PRAGMA enable_external_access = true", "SET allowed_directories = ['/']", "SET GLOBAL allowed_paths = ['{path}']",
    "INSTALL httpfs", "LOAD httpfs", "ATTACH '{path}' AS more", "COPY claim TO '{path}'",
])
def test_no_statement_puts_the_access_back(folder, statement, local_only):
    path = _file(folder)
    statement = statement.format(path=folder / "new.duckdb")
    adapter = _adapter(path, read_only=False, local_only=local_only)
    assert isinstance(_decide(statement, adapter), Refusal)
    assert isinstance(decide_write(statement, {"claim": {"id", "amount"}},
                                   GrantSet(frozenset({"claim"}), writable=frozenset({"claim"})), adapter=adapter,
                                   dialect="duckdb", writes_enabled=True, policy=AccessPolicy()), Refusal)
    with pytest.raises((duckdb.Error, OutsideTheSource)):
        adapter.execute(statement)  # and past the deciders, DuckDB refuses it
    assert not (folder / "new.duckdb").exists()
    assert _switched_off(adapter)
    with pytest.raises(OutsideTheSource):
        adapter.execute("SELECT content FROM 'rows.csv'")


@pytest.mark.parametrize("local_only", [False, True], ids=["online", "local-only"])
def test_a_source_whose_access_cannot_be_turned_off_is_not_opened(folder, monkeypatch, local_only):
    made = []

    def locked_first(con) -> None:
        made.append(con)
        con.execute("SET lock_configuration = true")
        external_access_off(con)  # which DuckDB now refuses

    monkeypatch.setattr("mnemiq.adapters.duckdb.external_access_off", locked_first)
    with pytest.raises(duckdb.InvalidInputException, match="the configuration has been locked"):
        _adapter(_file(folder), local_only=local_only)
    with pytest.raises(duckdb.ConnectionException):
        made[0].execute("SELECT 1")


def test_every_connection_a_call_runs_on_has_the_access_off(folder):
    adapter = _adapter(_file(folder))
    told: list[bool] = []
    threads = [threading.Thread(target=lambda: told.append(_switched_off(adapter))) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert told == [True] * 4
    assert adapter._con.cursor().execute(OFF).fetchall() == [(False,) * len(SWITCHES)]


def test_a_local_only_source_has_the_access_off_and_its_configuration_locked(folder):
    adapter = _adapter(_file(folder), local_only=True)
    assert _switched_off(adapter)
    assert adapter.execute("SELECT current_setting('lock_configuration')") == [(True,)]
    assert adapter.execute("SELECT COUNT(*) FROM claim") == [(3,)]


@pytest.mark.parametrize("named", ["by its path", "by a link to it", "by a relative path"])
def test_a_written_file_keeps_its_log_and_its_checkpoint(folder, named):
    path = target = _file(folder)
    if named == "by a link to it":
        target = str(folder / "link.duckdb")
        os.symlink(path, target)
    elif named == "by a relative path":
        target = "source.duckdb"
    log = f"{path}.wal"  # beside the file itself, where a link leads
    adapter = _adapter(target, read_only=False)
    assert _switched_off(adapter)
    adapter.execute("INSERT INTO claim VALUES (4, 5)")
    assert os.path.exists(log)
    adapter.execute("CHECKPOINT src")
    assert not os.path.exists(log)
    adapter.execute("UPDATE claim SET amount = 6 WHERE id = 4")
    assert os.path.exists(log)
    adapter.close()
    adapter = _adapter(path)
    assert adapter.execute("SELECT amount FROM claim WHERE id = 4") == [(6,)]


def test_a_statement_larger_than_memory_still_writes_to_the_temporary_folder(folder):
    path = _file(folder, "CREATE TABLE wide AS SELECT i AS id, md5(i::VARCHAR) AS h FROM range(1000000) r(i)")
    sql = "SELECT max(n) FROM (SELECT row_number() OVER (ORDER BY h) AS n FROM wide)"
    small = {"memory_limit": "50MB", "threads": 1}
    con = duckdb.connect(path, config={**small, "temp_directory": ""})  # nowhere to write: it does not fit
    with pytest.raises(duckdb.OutOfMemoryException):
        con.execute(sql).fetchall()
    con.close()
    adapter = _adapter(path)
    for name, value in small.items():
        adapter._con.execute(f"SET GLOBAL {name} = '{value}'")
    assert _switched_off(adapter)
    assert adapter.execute(sql) == [(1000000,)]


def test_enrichment_leaves_the_views_out_and_profiles_the_rest(folder):
    path = _file(folder, "CREATE VIEW large AS SELECT id FROM claim WHERE amount > 15", "COMMENT ON VIEW large IS 'the large ones'")
    snapshot = enrich_structural(_adapter(path), "s")
    assert {job.id: job.status for job in snapshot.jobs if job.kind == "profile"} == {"profile:claim": "done"}
    assert {column.object_id for column in snapshot.columns} == {"claim"} and snapshot.views == []
    trusted = enrich_structural(_adapter(path, trust_views=True), "s")
    assert {column.object_id for column in trusted.columns} == {"claim", "large"} and [view.object_id for view in trusted.views] == ["large"]


def test_a_file_at_an_address_is_still_read_from_there(folder, address):
    _file(folder, "CREATE TABLE wide AS SELECT i AS id, md5(i::VARCHAR) AS h FROM range(200000) r(i)",
          f"CREATE VIEW v AS SELECT content FROM read_csv('{address.url}/rows.csv')")
    adapter = _adapter(f"{address.url}/source.duckdb")
    assert _switched_off(adapter)
    address.got.clear()
    assert adapter.execute("SELECT COUNT(DISTINCT h) FROM wide") == [(200000,)]
    assert set(address.got) == {"/source.duckdb"}
    with pytest.raises(OutsideTheSource):
        adapter.execute("SELECT content FROM v")
    assert "/rows.csv" not in address.got

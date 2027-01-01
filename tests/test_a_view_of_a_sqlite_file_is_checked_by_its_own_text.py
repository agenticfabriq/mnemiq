"""A statement that reads a view of a SQLite file, sent beside a PostgreSQL source, is checked by the view's text as by its
own (`_Locks.views` in `mnemiq.adapters.call_locks`): answered where the view reads tables and views of its file alone, and
refused before anything is sent otherwise, in words that name the view and nothing its text does.

The cases run on the server MNEMIQ_TEST_PG_KEYS_DSN names, as those of
`tests/test_what_is_checked_of_a_table_holds_until_the_statement_has_run.py` do."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import sqlite3
import subprocess
import sys
import tracemalloc
from pathlib import Path

import duckdb
import psycopg
import pytest

import mnemiq
from mnemiq.adapters import call_locks, federated
from mnemiq.adapters.duckdb import DuckDBAdapter
from mnemiq.adapters.federated import FederatedAdapter, SourceSpec
from tests.test_what_is_checked_of_a_table_holds_until_the_statement_has_run import (  # noqa: F401 -- a fixture
    _held, _outcome, _read, _run, _table, worlds)

TABLES = """CREATE TABLE x (id INTEGER, who TEXT, amount REAL, made TEXT);
INSERT INTO x VALUES (1, 'lite', 1.5, '2024-05-06'), (2, 'more', 2.5, '2025-05-06');
CREATE TABLE y (id INTEGER, note TEXT); INSERT INTO y VALUES (1, 'n');"""
# A table the call does not hold, of the name of one it does, in another schema of the source.
OTHERS = """CREATE SCHEMA other; GRANT USAGE ON SCHEMA other TO {reader}; CREATE TABLE other.claim (id int, who text);
INSERT INTO other.claim VALUES (1, 'other'); GRANT SELECT ON other.claim TO {reader};"""


def _file(path: Path, views: str) -> str:
    with contextlib.closing(sqlite3.connect(path)) as made:
        made.executescript(TABLES + views)
    return str(path)


def _beside(world, file: str, **more) -> FederatedAdapter:
    return FederatedAdapter([
        SourceSpec(id="lite", kind="sqlite", target=file, catalog="lite", schema="main"),
        SourceSpec(id="fa", kind="postgres", target=world.as_reader, catalog="fa", schema="public")],
        statement_timeout_s=10, **more)


def _claims(worlds):  # noqa: F811
    return worlds(_table("claim", 3, "id int, who text", "g, 'public'") + "CREATE TABLE public.sink (id int, who text);", OTHERS)


def _refused_for(error, view: str = "v") -> bool:
    return (isinstance(error, duckdb.PermissionException) and f'the view "lite"."main"."{view}" of a SQLite file' in str(error)
            and not any(word in str(error) for word in ("claim", "other", "getvariable", "duckdb_")))


def test_the_ci_job_with_a_postgresql_server_runs_this_module():
    workflow = (Path(__file__).resolve().parents[1] / ".github/workflows/postgres-keys.yml").read_text()
    assert f"tests/{Path(__file__).name}" in workflow


# Views and what a read of each answers, SQLite's own functions among them, which DuckDB has SQLite run.
ORDINARY = {
    "SELECT id, who FROM x": [(1, "lite"), (2, "more")], "SELECT x.id, y.note FROM x LEFT JOIN y USING (id)": [(1, "n"), (2, None)],
    "SELECT id FROM main.x UNION SELECT id FROM y": [(1,), (2,)], "WITH c AS (SELECT id FROM x) SELECT * FROM c WHERE id > 1": [(2,)],
    "SELECT id FROM x WHERE id IN (SELECT id FROM y)": [(1,)], "SELECT sum(amount) AS total FROM x": [(4.0,)],
    "SELECT value FROM json_each('[7]')": [("7",)], "SELECT 1 AS one": [(1,)], 'SELECT "ID" FROM X WHERE who = \'lite\'': [(1,)],
    "SELECT id FROM beneath": [(1,), (2,)], "SELECT b.id FROM beneath AS b JOIN by_year AS y ON b.id = y.id": [(1,), (2,)],
    "SELECT strftime('%Y', made) AS year FROM x": [("2024",), ("2025",)], "SELECT datetime(made, '-1 day') AS day FROM x WHERE id = 1": [("2024-05-05 00:00:00",)],
    "SELECT max(year) FROM by_year": [("2025",)], "SELECT printf('%d', id) AS said FROM beneath": [("1",), ("2",)],
    "SELECT count(*) FILTER (WHERE id IN (1, 2)) AS n FROM x": [(2,)], "SELECT id, 'week (ISO)' AS said FROM x WHERE who <> 'left (it)'": [
        (1, "week (ISO)"), (2, "week (ISO)")], "SELECT 'year (' || strftime('%Y', made) || ')' AS said FROM x": [("year (2024)",), ("year (2025)",)],
    "WITH v AS (SELECT strftime('%m', made) AS m FROM x) SELECT m FROM v": [("05",), ("05",)],
    "SELECT 'v, beneath' AS said, strftime('%m', made) AS v FROM x WHERE id = 1": [("v, beneath", "05")],
    "SELECT id FROM x WHERE false": [], "SELECT id FROM pg_class": [(8,)], "SELECT id AS v FROM x": [(1,), (2,)]}
BENEATH = ("CREATE VIEW beneath AS SELECT id, who FROM x; CREATE VIEW by_year AS SELECT id, strftime('%Y', made) AS year FROM x; "
           "CREATE TABLE pg_class (id INTEGER); INSERT INTO pg_class VALUES (8); ")


@pytest.mark.parametrize("body", list(ORDINARY))
def test_a_view_that_reads_its_own_file_is_answered(worlds, tmp_path, body):  # noqa: F811
    world = _claims(worlds)
    adapter, held = _beside(world, _file(tmp_path / "s.sqlite", BENEATH + f"CREATE VIEW v AS {body}")), []
    answer, error = _read(adapter, "", "SELECT * FROM lite.main.v")
    assert error is None and sorted(answer) == ORDINARY[body], error
    joined = "SELECT count(*) FROM {t} AS v CROSS JOIN fa.public.claim AS c"
    for named in ("lite.v", 'LITE.main."V"', "query('SELECT * FROM lite.main.v')"):
        answer, error = _read(adapter, "", joined.replace("{t}", named), lambda: held.append(set(_held(world))))
        assert error is None and answer == [(3 * len(ORDINARY[body]),)], (named, error)
    assert held == [{("claim", "AccessShareLock")}] * 3


# Views whose text names anything but a table or a view of its file, or calls a function SQLite does not have.
OTHERWISE = [
    "SELECT who FROM query('SELECT who FROM fa.other.claim')", "SELECT who FROM query_table('fa.other.claim')",
    "SELECT who FROM query('SELECT who FROM fa.other.' || 'claim')", "SELECT who FROM query('FROM query(''FROM fa.other.claim'')')",
    "SELECT who FROM query(CASE WHEN current_database() = 'memory' THEN 'SELECT who FROM fa.other.claim' ELSE 'SELECT who FROM x' END)",
    "SELECT CAST(who AS CLOB) AS who FROM query('SELECT who FROM fa.other.claim')", "SELECT who FROM claim", "SELECT who FROM main.claim",
    "SELECT who FROM x WHERE id IN (SELECT id FROM claim)", "SELECT id FROM duckdb_columns", "SELECT path FROM duckdb_databases",
    "SELECT path FROM duckdb_databases()", "SELECT name FROM sqlite_master", "SELECT table_name FROM duckdb_tables", "SELECT amname AS who FROM pg_am",
    "SELECT * FROM (WITH pg_am AS (SELECT 1 AS a) SELECT * FROM pg_am), pg_am",
    "SELECT * FROM 'there.csv'", "SELECT * FROM read_csv('there.csv')", "SELECT content AS who FROM read_text('there.csv')", "SELECT name FROM pragma_table_info('x')",
    "SELECT x.id FROM x LEFT JOIN (SELECT DISTINCT table_name FROM duckdb_columns) AS d ON false",
    "SELECT id FROM x WHERE false AND id IN (SELECT column_index FROM duckdb_columns)",
    "SELECT postgres_hstore_to_json(who) AS who FROM x", "SELECT postgres_hstore_to_json(year) AS who FROM by_year",
    "SELECT postgres_hstore_to_json(year) AS who FROM by_year UNION ALL SELECT who FROM query('FROM fa.other.claim') WHERE false",
    "SELECT getvariable('v') AS v FROM x", "SELECT current_setting('search_path') AS v FROM x", "SELECT current_query() AS v FROM x",
    "SELECT json_serialize_plan('SELECT nothing FROM fa.other.' || 'claim') AS who FROM x", "SELECT reverse(who) AS who FROM x",
    "SELECT CAST(who AS CLOB) AS who FROM x", "SELECT who FROM x WHERE who = 'lite ' COLLATE RTRIM"]


@pytest.mark.parametrize("body", OTHERWISE)
def test_a_view_that_reads_anything_else_is_refused_before_anything_is_sent(worlds, tmp_path, monkeypatch, body):  # noqa: F811
    """However the statement names it: with its catalog, in a string, through another view, beside a table held of the name it
    reads, in a write."""
    monkeypatch.chdir(tmp_path)
    Path("there.csv").write_text("who\nthe file\n")
    adapter = _beside(_claims(worlds), _file(tmp_path / "s.sqlite", BENEATH + f"CREATE VIEW v AS {body}; CREATE VIEW w AS SELECT * "
                                             "FROM v; CREATE VIEW fine AS SELECT id FROM x"), read_only=False)
    sent: list = []
    for sql, view in (("SELECT * FROM lite.main.v", "v"), ("SELECT * FROM lite.v AS v, fa.public.claim AS c", "v"),
                      ("SELECT * FROM lite.main.w", "w"), ("SELECT * FROM query('SELECT * FROM lite.main.v')", "v"),
                      ("SELECT id FROM fa.public.claim WHERE id IN (SELECT 1 FROM lite.v)", "v")):
        answer, error = _read(adapter, "", sql, lambda: sent.append(sql))
        assert _refused_for(error, view), (sql, answer, error)
    answer, error = _outcome(lambda: adapter.execute_write("INSERT INTO fa.public.sink (id) SELECT 1 FROM lite.main.v",
                                                           ["fa", "lite"], before_send=lambda: sent.append("a write")))
    assert _refused_for(error) and sent == [], (answer, error, sent)
    assert _read(adapter, "", "SELECT count(id) FROM lite.main.fine") == ([(2,)], None)


def test_a_function_only_a_calls_connection_has_is_called_by_no_view(worlds, tmp_path):  # noqa: F811
    """The database a view is made in tells nothing of what one that calls it reads."""
    adapter = _beside(_claims(worlds), _file(tmp_path / "s.sqlite", ""))
    every = "SELECT DISTINCT function_name FROM duckdb_functions() WHERE function_type NOT IN ('table', 'pragma')"
    with contextlib.closing(call_locks._opened(frozenset())) as closed:
        alone = {name for name, in adapter._con.execute(every).fetchall()} - {name for name, in closed.execute(every).fetchall()}
    assert alone and alone.isdisjoint(call_locks._A_VIEW_CALLS)


def test_the_functions_a_view_is_held_to_are_all_its_own_connection_has(worlds, tmp_path, monkeypatch):  # noqa: F811
    """Asked once the extensions of its sources are loaded and before the first is attached, and there still once views were
    read: of a federation with no file, fewer."""
    world, loaded, asked = _claims(worlds), [], []
    load, attach = federated.load_extension, federated.attach_postgres
    monkeypatch.setattr(federated, "load_extension", lambda con, name, **how: (loaded.append(name), load(con, name, **how)))
    monkeypatch.setattr(federated, "attach_postgres", lambda con, *how: (
        asked.append(call_locks._sources(con).functions is not None), attach(con, *how)))
    beside = _beside(world, _file(tmp_path / "s.sqlite", BENEATH))
    without = FederatedAdapter([SourceSpec(id=catalog, kind="postgres", target=world.as_reader, catalog=catalog, schema="public")
                                for catalog in ("fa", "fb")])
    assert loaded == ["sqlite", "postgres", "postgres"] and asked == [True] * 3
    for view in ("beneath", "by_year"):
        assert _read(beside, "", f"SELECT count(id) FROM lite.main.{view}") == ([(2,)], None)
    kept, there = ([of(adapter) for adapter in (beside, without)] for of in (
        lambda adapter: call_locks._sources(adapter._con).functions, lambda adapter: {name for name, in adapter._con.execute(
            "SELECT DISTINCT lower(function_name) FROM duckdb_functions()").fetchall()}))
    assert kept == there and "sqlite_scan" in kept[0] - kept[1]


def test_a_view_is_read_while_a_source_the_statement_does_not_name_is_away(worlds, tmp_path):  # noqa: F811
    world, other = _claims(worlds), worlds()
    file = _file(tmp_path / "s.sqlite", BENEATH)
    adapter = FederatedAdapter([SourceSpec(id="lite", kind="sqlite", target=file, catalog="lite", schema="main"), *(
        SourceSpec(id=catalog, kind="postgres", target=of.as_reader, catalog=catalog, schema="public")
        for catalog, of in (("fa", world), ("fb", other)))], statement_timeout_s=5)
    name = psycopg.conninfo.conninfo_to_dict(other.dsn)["dbname"]
    _run(world.dsn, f'ALTER DATABASE "{name}" ALLOW_CONNECTIONS false')
    try:
        _run(world.dsn, f"SELECT pg_terminate_backend(pid, 5000) FROM pg_stat_activity WHERE datname = '{name}'")
        assert _read(adapter, "", "SELECT id, year FROM lite.main.by_year") == ([("1", "2024"), ("2", "2025")], None)
    finally:
        _run(world.dsn, f'ALTER DATABASE "{name}" ALLOW_CONNECTIONS true')


@pytest.mark.parametrize("body", ["SELECT id FROM [x]", "SELECT id FROM x INDEXED BY i"])
def test_a_view_duckdb_does_not_read_is_refused_as_that_and_its_words_logged(worlds, tmp_path, caplog, body):  # noqa: F811
    adapter = _beside(_claims(worlds), _file(tmp_path / "s.sqlite", f"CREATE INDEX i ON x (id); CREATE VIEW v AS {body}"))
    caplog.set_level(logging.INFO, logger="mnemiq.adapters.call_locks")
    error = _read(adapter, "", "SELECT * FROM lite.main.v")[1]
    assert _refused_for(error) and "written as DuckDB does not read it" in str(error)
    assert "syntax error" in caplog.text


def test_the_function_a_view_is_refused_for_is_named_in_the_log(worlds, tmp_path, caplog):  # noqa: F811
    adapter = _beside(_claims(worlds), _file(tmp_path / "s.sqlite", "CREATE VIEW year(v) AS SELECT median(id) FROM x"))
    caplog.set_level(logging.INFO, logger="mnemiq.adapters.call_locks")
    assert _refused_for(_read(adapter, "", "SELECT * FROM lite.main.year")[1], "year")
    assert "{'year': 'it calls median'}" in caplog.text


CIRCULAR = {
    "reads itself": "CREATE VIEW v AS SELECT * FROM v", "read each other": "CREATE VIEW v AS SELECT * FROM w; CREATE VIEW w AS SELECT * FROM v",
    "itself in its columns": "CREATE VIEW v AS SELECT id, (SELECT max(id) FROM v) AS most FROM x",
    "itself, and SQLite's function": "CREATE VIEW v AS SELECT strftime('%Y', made) AS y FROM x UNION ALL SELECT y FROM v",
    "itself, and a function of the scanner's": "CREATE VIEW v AS SELECT postgres_hstore_to_json(made) AS y FROM x UNION ALL SELECT y FROM v",
    "itself, planned from a string": "CREATE VIEW v AS SELECT json_serialize_plan('SELECT * FROM lite.main.' || substr('qw', 2)) AS y FROM x; "
                                     "CREATE VIEW w AS SELECT * FROM w",
    "itself, by a string DuckDB reads as a name": "CREATE VIEW v AS SELECT (SELECT max(y) FROM E'\\x77') AS y ORDER BY 'y'; "
                                                  "CREATE VIEW w AS SELECT 1 AS y UNION ALL SELECT y FROM w",
    "itself, described from a string": "CREATE VIEW v AS SELECT (SELECT max(name) FROM pragma_table_info('lite.main.' || substr('qv', 2))) AS y ORDER BY 'y'",
    "a long chain": "CREATE VIEW v0 AS SELECT made AS y FROM x; " + "; ".join(
        f"CREATE VIEW v{i or ''} AS SELECT y FROM v{i - 1 if i else 1500}" for i in (*range(1, 1501), 0)),
    "a long chain of SQLite's function": "CREATE VIEW v0 AS SELECT made AS y FROM x; " + "; ".join(
        f"CREATE VIEW v{i or ''} AS SELECT strftime('%Y', y) AS y FROM v{i - 1 if i else 1500}" for i in (*range(1, 1501), 0))}
CHILD = """
import json, sys
from mnemiq.adapters.federated import FederatedAdapter, SourceSpec
dsn, file, texts = json.loads(sys.stdin.read())
adapter = FederatedAdapter([SourceSpec(id="lite", kind="sqlite", target=file, catalog="lite", schema="main"),
                            SourceSpec(id="fa", kind="postgres", target=dsn, catalog="fa", schema="public")],
                           read_only=False, statement_timeout_s=30)
for sql in texts:
    try:
        print(json.dumps(["answered", str(adapter.execute(sql))]), flush=True)
    except Exception as exc:
        print(json.dumps([type(exc).__name__, str(exc)]), flush=True)
"""


def _each_in_a_process_of_its_own(world, file: str, texts: list[str]) -> list[tuple[str, str]]:
    """The outcome of each of `texts` there, one after another."""
    run = subprocess.run([sys.executable, "-c", CHILD], input=json.dumps([world.as_reader, file, texts]), capture_output=True,
                         text=True, timeout=120, env={**os.environ, "PYTHONPATH": str(Path(mnemiq.__file__).parents[1])})
    said = [tuple(json.loads(line)) for line in run.stdout.splitlines()]
    return said if run.returncode == 0 else [*said, ("exit", str(run.returncode))]


def _in_a_process_of_its_own(world, file: str, sql: str) -> tuple[str, str]:
    (said,) = _each_in_a_process_of_its_own(world, file, [sql])
    return said


@pytest.mark.parametrize("views", list(CIRCULAR))
def test_a_view_that_reads_itself_or_a_long_chain_of_others_is_refused(worlds, tmp_path, views):  # noqa: F811
    file = _file(tmp_path / "s.sqlite", CIRCULAR[views])
    outcomes = _each_in_a_process_of_its_own(
        _claims(worlds), file, ["SELECT * FROM lite.main.v", "SET search_path = 'lite'; SELECT * FROM v",
                               "SET order_by_non_integer_literal = true; SELECT * FROM lite.main.v"])
    for how, said in outcomes:
        assert how == "StatementNotSent" and 'the view "lite"."main"."v" of a SQLite file' in said, (how, said[:200])
    assert len(outcomes) == 3


# A view that reads itself, by its name and as another view names it. Over a column DuckDB finds a type for only where the
# file is, what stands behind it is come to there alone.
WRITTEN = [("odd name", "'odd name'"), ("a-b", "'a-b'"), ("2024", "'2024'"), ("it's", "'it''s'"), ('q"q', "'q\"q'"), ("-- x", "'-- x'"),
           ("Upper Case", "'upper case'"), ("\u00e9 t", "'\u00e9 t'"), ("'", "''''"), ("w1", "E'\\x77\\x31'"), ("w2", "'w'\n'2'"),
           ("w3\u00a0", "w3\u00a0"), ("w4", "w4"), ("main.w5", "'main.w5'"), ("w6", "(WITH w6 AS (SELECT 1 AS y) SELECT y FROM w6), w6")]
OF_ANOTHER_TYPE = "CREATE VIEW untyped AS SELECT NULL AS n FROM x; "


def names_file(path: Path) -> str:
    return _file(path, OF_ANOTHER_TYPE + "".join(
        "CREATE VIEW {0} AS SELECT 1 AS y UNION ALL SELECT y FROM {0}; CREATE VIEW v{1} AS SELECT upper(n) AS u FROM untyped "
        "UNION ALL SELECT y FROM {2};".format('"' + name.replace('"', '""') + '"', i, written) for i, (name, written) in enumerate(WRITTEN)))


def test_a_view_is_known_by_its_name_however_another_writes_it(worlds, tmp_path):  # noqa: F811
    file = names_file(tmp_path / "s.sqlite")
    said = _each_in_a_process_of_its_own(_claims(worlds), file, [f"SELECT * FROM lite.main.v{i}" for i in range(len(WRITTEN))])
    assert [(how, f'the view "lite"."main"."v{i}" of' in error) for i, (how, error) in enumerate(said)] == [
        ("StatementNotSent", True)] * len(WRITTEN), said[-1]


# What can stand before a view's query: its name `{}`, or one that says so, its columns' names, and comments.
HEADS = ["{}", "{}(a, \"as\")", "{}(\"AS SELECT 1 AS a, 2 AS b --\", b)", "{}(as_of, \u00e9as)", "{}(as\u00e9, b)", "{}/* AS SELECT 1, 2 */", "{}(a, /* AS SELECT 1, 2 */ b)",
         "{}(a -- AS SELECT 1, 2\n, b)", "{} -- it's AS SELECT 1, 2\n", "{} -- the claims\r\n(a, -- AS SELECT 1, 2\r\n b)\r\n", "\"{} AS SELECT 1 AS a, 2 AS b --\"", "'{}'", "\"{} as\"(a, b)", "{}\u092c\u093f\u0915\u094d\u0930\u0940(\u092c\u093f, b)", "{}\U0001f4c8"]


BEHIND = pytest.mark.parametrize("behind", ["", " -- AS SELECT 1, 2", "\0 AS SELECT 1, 2"], ids=["nothing", "a comment", "a NUL"])


def heads_file(path: Path, behind: str) -> tuple[str, list[str], list[str]]:
    """The file, the texts of its views, and a statement that reads each."""
    texts, names = [], []
    for i, head in enumerate(HEADS):
        for query in (f"SELECT id, who FROM x WHERE id > {i % 2}", "SELECT upper(n), 1 FROM untyped UNION ALL SELECT y, y FROM 'odd name'"):
            texts.append(f"CREATE VIEW {head.format(f'v{len(texts)}')} {('AS', 'as')[i % 2]} {query}")
            names.append(head.format(f"v{len(names)}").split("(")[0].split("/*")[0].split(" -- ")[0].strip("\"'"))
    file = _file(path, OF_ANOTHER_TYPE + "CREATE VIEW \"odd name\" AS SELECT 1 AS y UNION ALL SELECT y FROM \"odd name\"; " + "; ".join(texts))
    with contextlib.closing(sqlite3.connect(file)) as made:
        made.execute("PRAGMA writable_schema = 1")
        made.execute("UPDATE sqlite_master SET sql = sql || ? WHERE type = 'view'", [behind])
        made.commit()
    return file, texts, [f'SELECT * FROM lite.main."{name}"' for name in names]


def heads_are_read(texts: list[str], said: list[tuple[str, str]]) -> None:
    """One is read by its own, and one that reads itself refused, whatever its head says."""
    for i, (how, answer) in enumerate(said):
        assert how == "StatementNotSent" if i % 2 else (how, answer) == ("answered", str([(1, "lite"), (2, "more")][i // 2 % 2:])), (texts[i], how, answer[:200])
    assert len(said) == len(texts)


@BEHIND
def test_a_views_query_is_what_stands_behind_its_head(worlds, tmp_path, behind):  # noqa: F811
    file, texts, reads = heads_file(tmp_path / "s.sqlite", behind)
    heads_are_read(texts, _each_in_a_process_of_its_own(_claims(worlds), file, reads))


@pytest.mark.parametrize(("query", "answer"), [
    (f"SELECT id FROM x WHERE id IN ({', '.join(map(str, range(2, 20000)))})", [(2,)]),
    (f"SELECT CASE {' '.join(f'WHEN id = {i} THEN {i} + 1' for i in range(4000))} END AS n FROM x", [(2,), (3,)]),
    (" UNION ALL ".join(["SELECT id FROM x WHERE id = 1"] * 400), [(1,)] * 400)], ids=["a list", "a case", "a union"])
def test_a_long_view_is_answered(worlds, tmp_path, query, answer):  # noqa: F811
    adapter = _beside(_claims(worlds), _file(tmp_path / "s.sqlite", f"CREATE VIEW v AS {query}"))
    assert _read(adapter, "", "SELECT * FROM lite.main.v") == (answer, None)


def test_a_relation_is_the_files_by_its_whole_name_and_its_place():
    with contextlib.closing(call_locks._opened(())) as con:
        def reads(query: str, head: str = "CREATE VIEW v AS ") -> set[str] | None:
            return call_locks._reads(con, head + query, {"claim", "x"}, frozenset())[0]

        assert reads("SELECT who FROM Claim") == reads("SELECT who FROM main.claim") == reads("FROM \"MAIN\".\"claim\"") == {"claim"}
        assert reads("WITH c AS (SELECT * FROM x) SELECT * FROM c, claim") == {"claim", "x"} and reads("SELECT 1") == set()
        assert call_locks._reads(con, "CREATE VIEW v AS SELECT * FROM x, elsewhere", {"x"}, frozenset()) == (None, "it reads elsewhere")
        for query in ("SELECT who FROM other.claim", "SELECT who FROM fa.other.claim", "SELECT who FROM main.main.claim", "FROM 'main.claim'",
                      "SELECT * FROM x, elsewhere", "SELECT", "SELECT who FROM [claim]", "", "SELECT 1; SELECT 2"):
            assert reads(query) is None, query
        for head in ("CREATE VIEW v ", "CREATE VIEW v /* /* */ AS ", "CREATE VIEW [v] AS ", "CREATE VIEW v -- a\rAS SELECT 1\n AS ", "CREATE TABLE v AS ", " CREATE VIEW v AS "):
            assert reads("SELECT who FROM claim", head) is None, head
        assert reads("", "CREATE VIEW v -- to SQLite a line goes on\rAS SELECT 1 /*\nAS SELECT who FROM claim -- */") is None


@pytest.mark.parametrize("join", ["JOIN y USING (id)", "INNER JOIN y USING (id)", "LEFT JOIN y USING (id)", "RIGHT JOIN y USING (id)",
                                  "FULL OUTER JOIN y USING (id)", "NATURAL JOIN y", "NATURAL LEFT JOIN y", "CROSS JOIN y", ", y"])
def test_a_join_sqlite_has_is_read_as_one(join):
    """Asked of the text alone: the SQLite within DuckDB 1.5.4 opens no file that has a view with a RIGHT or a FULL JOIN."""
    with contextlib.closing(duckdb.connect()) as con:
        assert call_locks._reads(con, f"CREATE VIEW v AS SELECT x.id FROM x {join}", {"x", "y"}, frozenset()) == ({"x", "y"}, "")


def test_a_relation_that_gives_no_name_is_no_statement_that_reads_none():
    with pytest.raises(KeyError):
        list(call_locks._relations([{"node": {"from_table": {"type": "BASE_TABLE"}}}]))


def test_a_with_gives_its_name_to_what_stands_behind_it_alone():
    with contextlib.closing(call_locks._opened(())) as con:
        def reads(query: str) -> set[str] | None:
            return call_locks._reads(con, f"CREATE VIEW v AS {query}", {"x"}, frozenset())[0]

        for query in ("WITH a AS (SELECT * FROM x) SELECT * FROM a", "WITH a AS (SELECT * FROM x), b AS (SELECT * FROM A) SELECT * FROM b, a",
                      "WITH a AS (SELECT * FROM x) SELECT (SELECT max(id) FROM a) UNION SELECT id FROM (SELECT * FROM a)",
                      "WITH RECURSIVE a AS (SELECT id FROM x UNION ALL SELECT id + 1 FROM a WHERE id < 3) SELECT * FROM a",
                      # and to a WITH within what stands behind it, to an entry's own, and to one that repeats
                      "WITH a AS (SELECT * FROM x) SELECT (WITH b AS (SELECT 1 AS n) SELECT max(id) FROM a) AS m",
                      "WITH a AS (SELECT * FROM x), b AS (WITH c AS (SELECT * FROM a) SELECT * FROM c) SELECT * FROM b",
                      "WITH RECURSIVE a AS (SELECT * FROM x), b AS (SELECT 1 AS id UNION ALL SELECT b.id + 1 FROM b, a WHERE b.id < 3) SELECT * FROM b"):
            assert reads(query) == {"x"}, query
        assert reads("WITH x AS (SELECT 1 AS id) SELECT * FROM x") == set() and reads("WITH x AS (SELECT * FROM x) SELECT * FROM x") == {"x"}
        for query in ("SELECT * FROM (WITH a AS (SELECT * FROM x) SELECT * FROM a), a", "WITH a AS (SELECT * FROM a) SELECT * FROM a, x",
                      "WITH a AS (SELECT * FROM b), b AS (SELECT * FROM x) SELECT * FROM a", "WITH RECURSIVE a AS (SELECT * FROM a) SELECT * FROM a",
                      "WITH RECURSIVE a AS (SELECT id FROM a UNION ALL SELECT id FROM x) SELECT * FROM a", "WITH a AS (SELECT * FROM x) SELECT * FROM main.a",
                      "SELECT id FROM x UNION (WITH a AS (SELECT * FROM x) SELECT id FROM a) UNION SELECT id FROM a"):
            assert reads(query) is None, query


@pytest.mark.parametrize("within", [False, True], ids=["side by side", "one within another"])
def test_many_withs_take_no_memory_for_one_another(within):
    """Each is kept once, however many stand behind it: four times as many take some four times the memory, not sixteen."""
    def most(many: int) -> int:
        query = "SELECT * FROM x" if within else "WITH " + ", ".join(f"a{i} AS (SELECT * FROM {f'a{i - 1}' if i else 'x'})" for i in range(many)) + f" SELECT * FROM a{many - 1}"
        for i in range(many if within else 0):
            query = f"WITH a{i} AS (SELECT * FROM x) SELECT * FROM a{i}, ({query}) AS q"
        with contextlib.closing(duckdb.connect()) as con:
            tracemalloc.start()
            try:
                assert call_locks._reads(con, f"CREATE VIEW v AS {query}", {"x"}, frozenset()) == ({"x"}, "")
                return tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()

    few = 100 if within else 1000
    assert most(4 * few) < 8 * most(few)


def test_a_query_too_long_for_its_tree_is_refused_as_one_not_read():
    """What ends the call, or the process, leaves as it came."""
    def reads(fault: type[BaseException]):
        class Cursor:
            def execute(self, *_):
                raise fault("said so")

        return call_locks._reads(Cursor(), "CREATE VIEW v AS SELECT id FROM x", {"x"}, frozenset())

    for fault in (duckdb.OutOfMemoryException, RecursionError):
        assert reads(fault) == (None, "it is too long: said so")
    for fault in (duckdb.InterruptException, MemoryError):
        with pytest.raises(fault):
            reads(fault)


def spaces_file(path: Path) -> tuple[str, list[str], list[str]]:
    """DuckDB takes a space of Unicode's behind what it takes for an open quote as a letter: of the name of another view.
    The file, a statement that reads each of its views, and how each is to end."""
    heads = ['{} /* " */', "{} /* it's */", "{} /* -- */", "{} /* $$ */", "{}(u, z$a$b)", "{}", "{} -- it's\n"]
    file = _file(path, OF_ANOTHER_TYPE + "CREATE VIEW \"x\u00a0z\" AS SELECT 1 AS y UNION ALL SELECT y FROM \"x\u00a0z\"; " + "; ".join(
        f"CREATE VIEW {head.format(f'v{i}')} AS SELECT upper(n) AS u, (SELECT max(id) FROM x\u00a0z) AS z FROM untyped; "
        f"CREATE VIEW {head.format(f'w{i}')} AS SELECT id, 'a\u00a0b' AS said FROM x WHERE id = 1" for i, head in enumerate(heads)))
    return file, [f"SELECT * FROM lite.main.{name}{i}" for name in "vw" for i in range(len(heads))], [
        *["StatementNotSent"] * (len(heads) + 5), *["answered"] * 2]


def test_a_view_whose_head_changes_what_its_query_names_is_refused(worlds, tmp_path):  # noqa: F811
    file, reads, ends = spaces_file(tmp_path / "s.sqlite")
    said = _each_in_a_process_of_its_own(_claims(worlds), file, reads)
    assert [how for how, _ in said] == ends, said[-1]


# How a file's own list can say that an entry is a view, and SQLite, which reads the entry's text, still take it for one.
SAID = pytest.mark.parametrize("said", ["CAST('view' AS BLOB)", "CAST(x'7669657700' AS TEXT)"], ids=["as a blob", "with a NUL behind it"])


def listed_as(path: Path, said: str, more: str = "") -> str:
    """A file whose list says so of `v`, which reads what is not of its file, of `w`, which reads itself, and of `o`; and
    has `more` as SQLite writes it."""
    file = _file(path, "CREATE VIEW v AS SELECT who FROM query('SELECT ''elsewhere'' AS who'); CREATE VIEW w AS SELECT who FROM w; "
                       f"CREATE VIEW o AS SELECT id FROM x; {more}")
    with contextlib.closing(sqlite3.connect(file)) as made:
        made.execute("PRAGMA writable_schema = 1")
        assert made.execute(f"UPDATE sqlite_master SET type = {said} WHERE name IN ('v', 'w', 'o')").rowcount == 3
        made.commit()
    with contextlib.closing(sqlite3.connect(file)) as made:
        assert made.execute("SELECT id FROM o").fetchall() == [(1,), (2,)] and made.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert made.execute("SELECT count(*) FROM sqlite_master WHERE name IN ('v', 'w', 'o') AND type = 'view'").fetchall() == [(0,)]
    return file


@SAID
def test_what_a_file_does_not_say_is_a_table_is_checked_as_a_view(worlds, tmp_path, said):  # noqa: F811
    file = listed_as(tmp_path / "s.sqlite", said)
    outcomes = _each_in_a_process_of_its_own(_claims(worlds), file, [f"SELECT * FROM lite.main.{view}" for view in "ovw"])
    assert outcomes[0] == ("answered", str([(1,), (2,)])) and len(outcomes) == 3, outcomes
    for view, (how, why) in zip("vw", outcomes[1:], strict=True):
        assert how == "StatementNotSent" and f'the view "lite"."main"."{view}" of a SQLite file' in why, (how, why)


READS_ITSELF = ('CREATE VIEW vv AS SELECT who FROM ww; CREATE VIEW ww AS SELECT who FROM vv; CREATE VIEW fine AS SELECT id FROM x; '
                'CREATE VIEW "odd ""name" AS SELECT id FROM "odd ""name"; ')


def named_within_a_name_in_quotes(said) -> None:
    """DuckDB reads one as a string where a function takes a query or a table's name: what `said` gives for such reads."""
    refused = {'query("SELECT who FROM lite.main.vv")': "vv", 'query_table("lite.main.vv")': "vv", 'histogram("lite.main.vv", who)': "vv", '"QUERY" ( "FROM lite.vv" )': "vv",
               'query("SELECT who FROM lite.main"."vv")': "vv", 'query_table("lite.main".vv)': "vv", 'query_table("lite"."main.vv")': "vv", 'query_table(lite."main.vv")': "vv", 'histogram("lite"."main"."vv", who)': "vv",
               'query("SELECT id FROM lite.main.""odd """"name""")': 'odd ""name'}
    answered = ['query("SELECT id FROM lite.main.fine ORDER BY id")', 'query_table("lite.main.fine") ORDER BY id']
    outcomes = said([f"SELECT * FROM {of}" for of in (*refused, *answered)])
    assert len(outcomes) == len(refused) + len(answered), (outcomes[-1], len(outcomes))
    for (of, view), (how, why) in zip(refused.items(), outcomes, strict=False):
        assert how == "StatementNotSent" and f'the view "lite"."main"."{view}" of a SQLite file' in why, (of, how, why)
    assert outcomes[len(refused):] == [("answered", str([(1,), (2,)]))] * len(answered), outcomes


def test_a_view_named_in_a_name_in_quotes_that_a_function_reads_as_a_string_is_checked(worlds, tmp_path):  # noqa: F811
    world, file = _claims(worlds), _file(tmp_path / "s.sqlite", READS_ITSELF)
    named_within_a_name_in_quotes(lambda texts: _each_in_a_process_of_its_own(world, file, texts))


def test_a_write_that_says_default_is_refused_where_it_names_a_sqlite_file(worlds, tmp_path):  # noqa: F811
    """Or looks names up in one, whose text DuckDB would work out; one of a table of the source alone is sent as it was."""
    world = _claims(worlds)
    file = _file(tmp_path / "s.sqlite", READS_ITSELF + "CREATE TABLE d (id INTEGER, note TEXT DEFAULT (json_serialize_plan('SELECT who FROM lite.main.vv')))")
    said = "INSERT INTO lite.main.d (id, note) VALUES (7, DEFAULT)"
    outcomes = _each_in_a_process_of_its_own(world, file, [
        "INSERT INTO fa.public.sink (id, who) VALUES (2, DEFAULT), (1, 'default')", "SELECT id, who FROM fa.public.sink ORDER BY id", said, f"EXPLAIN {said}",
        "SET search_path = 'lite'; INSERT INTO d (id, note) VALUES (7, DEFAULT)", "INSERT INTO fa.public.sink (id, who) VALUES (DEFAULT, (SELECT max(note) FROM lite.main.y))",
        "INSERT INTO lite.main.d (id, note) VALUES (1, 'DEFAULT')"])
    assert outcomes[:2] == [("answered", "[(2,)]"), ("answered", "[(1, 'default'), (2, None)]")], outcomes
    assert len(outcomes) == 7 and outcomes[-1] == ("answered", "[(1,)]"), outcomes
    for how, why in outcomes[2:-1]:
        assert how == "StatementNotSent" and "it says DEFAULT" in why, (how, why)


def test_a_function_that_plans_a_query_it_is_given_as_text_is_refused_beside_a_source(worlds, tmp_path):  # noqa: F811
    """Whatever it is given and wherever it stands, as an EXPLAIN works it out too. With no file there as well."""
    world, plans = _claims(worlds), "json_serialize_plan('SELECT who FROM lite.main.v' || 'v')"
    outcomes = _each_in_a_process_of_its_own(world, _file(tmp_path / "s.sqlite", READS_ITSELF), [
        f"SELECT {plans} AS p FROM fa.public.claim", "SELECT json_serialize_plan('SELECT 1') AS p", f"EXPLAIN SELECT {plans} AS p", f"INSERT INTO fa.public.sink (who) SELECT {plans}",
        "SELECT * FROM query('SELECT json_serialize_plan(''SELECT 1'')')", f"CREATE TABLE memory.main.own (id INTEGER, w VARCHAR DEFAULT ({plans}))"])
    alone = DuckDBAdapter.postgres(world.as_reader, schema="fa")
    for sql in ("SELECT json_serialize_plan('SELECT 1') AS p", "EXPLAIN SELECT json_serialize_plan('SELECT id FROM claim') AS p"):
        error = _outcome(lambda sql=sql: alone.execute(sql))[1]
        outcomes.append((type(error).__name__, str(error)))
    assert len(outcomes) == 8, outcomes[-1]
    for how, why in outcomes:
        assert how == "StatementNotSent" and "it calls json_serialize_plan, which runs or plans a query it is given as text" in why, (how, why)
    for given in ("'SELECT json_serialize_plan(''SELECT id FROM claim'')' || ''", "$$SELECT json_serialize_plan('SELECT id FROM claim')$$", "E'SELECT json_serialize_plan(\\'SELECT id FROM claim\\')'",
                  "'SELECT * FROM json_execute_serialized_sql(json_serialize_sql(''SELECT id FROM claim''))' || ''", '"SELECT json_serialize_plan(\'SELECT 1\')"'):
        for sql in (f"SELECT * FROM query({given})", f"EXPLAIN SELECT * FROM query({given})"):
            error = _outcome(lambda sql=sql: alone.execute(sql))[1]
            assert isinstance(error, duckdb.PermissionException) and ("given as text" in str(error)), (sql, error)
    # A plain EXPLAIN is not asked what `histogram` is given, but where one of the two is named.
    assert _outcome(lambda: alone.execute("EXPLAIN SELECT histogram(id + 1) FROM claim"))[1] is None
    # A text that speaks of one is no call of it.
    adapter, spoken = _beside(world, _file(tmp_path / "t.sqlite", "")), "'see json_serialize_plan (or json_execute_serialized_sql(x))'"
    for sql, answer in ((f"SELECT id FROM fa.public.claim WHERE who = {spoken}", []), (f"SELECT {spoken} AS s, count(*) AS n FROM lite.main.x", [("see json_serialize_plan (or json_execute_serialized_sql(x))", 2)])):
        assert _read(adapter, "", sql) == (answer, None), sql


def test_a_view_with_one_query_to_sqlite_and_another_to_duckdb_is_refused(worlds, tmp_path):  # noqa: F811
    """A comment within a comment ends the first to SQLite, and not to DuckDB."""
    file = _file(tmp_path / "s.sqlite", OF_ANOTHER_TYPE + "CREATE VIEW \"odd name\" AS SELECT 1 AS y UNION ALL SELECT y FROM \"odd name\"; "
                 "CREATE VIEW v /* /* */ AS SELECT 'one' AS u FROM untyped -- */ AS SELECT upper(n) AS u FROM untyped UNION ALL SELECT y FROM 'odd name'"
                 "\n; CREATE VIEW o /* /* */ AS SELECT 'one' AS u -- */ AS SELECT (SELECT max(y) FROM 'odd name') AS u ORDER BY 'u'")
    with contextlib.closing(sqlite3.connect(file)) as made:
        assert made.execute("SELECT * FROM v").fetchall() == [("one",)] * 2
    outcomes = _each_in_a_process_of_its_own(_claims(worlds), file, [
        "SELECT * FROM lite.main.v", "SET order_by_non_integer_literal = true; SELECT * FROM lite.main.o"])
    assert len(outcomes) == 2
    for how, said in outcomes:
        assert how == "StatementNotSent" and "of a SQLite file could not be checked" in said, (how, said[:200])


# A table under the name `asof`, `positional`, `semi` or `anti` to SQLite, which joins it to another, and a join of its own to
# DuckDB; and what it reads as SQLite does.
JOINED = {"v": ("note", "(SELECT * FROM x) asof JOIN y ON amount >= y.id", [("n",), ("n",)]), "p": ("note", "x positional JOIN y", [("n",), ("n",)]),
          "s": ("x2", "(SELECT id, 1 AS x2 FROM y) semi JOIN x ON amount > 0", [(1,), (1,)]),
          "a": ("x2", "(SELECT id, 1 AS x2 FROM y) anti JOIN x ON amount > 0", [(1,), (1,)])}
WITH_JOINED = ("".join(f"CREATE VIEW {view} AS SELECT {column} FROM {joined}; " for view, (column, joined, _) in JOINED.items()) +
        "CREATE VIEW w AS SELECT note FROM v; CREATE VIEW fine AS SELECT note FROM x \"asof\" JOIN y USING (id) WHERE "
        "who <> '\"ref_type\":\"ASOF\"'; ")


def test_a_view_with_a_join_to_duckdb_that_sqlite_does_not_have_is_refused(worlds, tmp_path):  # noqa: F811
    world, file = _claims(worlds), _file(tmp_path / "s.sqlite", WITH_JOINED)
    with contextlib.closing(sqlite3.connect(file)) as made:
        for view, (_, _, rows) in JOINED.items():
            assert made.execute(f"SELECT * FROM {view}").fetchall() == rows
    for sql, view in (*((f"SELECT * FROM lite.main.{view}", view) for view in JOINED), ("SELECT * FROM lite.main.w", "w"),
                      ("SELECT 'a view' FROM query_table('lite.main.v')", "v"),
                      ("SELECT c.id FROM lite.main.v v JOIN fa.public.claim c ON v.note = c.who", "v"),
                      ("INSERT INTO fa.public.sink SELECT 1, note FROM lite.main.v", "v")):
        how, said = _in_a_process_of_its_own(world, file, sql)
        assert how == "StatementNotSent" and f'the view "lite"."main"."{view}" of a SQLite file could not be checked' in said, (sql, how, said)
    assert _in_a_process_of_its_own(world, file, "SELECT * FROM lite.main.fine") == ("answered", "[('n',)]")


def test_a_view_is_answered_as_far_as_views_are_made_of_one_another_and_refused_past_it(worlds, tmp_path):  # noqa: F811
    """By how deep, and by how many, a view named twice counting twice."""
    chain = "CREATE VIEW c1 AS SELECT id FROM x; " + "; ".join(f"CREATE VIEW c{i} AS SELECT id FROM c{i - 1}" for i in range(2, 102))
    wide = "; ".join([*(f"CREATE VIEW a{i} AS SELECT id FROM x" for i in range(5)), *(
        f"CREATE VIEW {name} AS SELECT {of}0.id FROM " + " JOIN ".join([f"{of}0", *(f"{of}{i} USING (id)" for i in range(1, 5))])
        for name, of in (*((f"b{i}", "a") for i in range(5)), ("report", "b")))])
    twice = "CREATE VIEW d0 AS SELECT id FROM x; " + "; ".join(
        f"CREATE VIEW d{i} AS SELECT a.id FROM d{i - 1} AS a JOIN d{i - 1} AS b USING (id)" for i in range(1, 11))
    adapter = _beside(_claims(worlds), _file(tmp_path / "s.sqlite", "; ".join((chain, wide, twice))))
    for view in ("c100", "report", "d8"):
        assert _read(adapter, "", f"SELECT count(id) FROM lite.main.{view}") == ([(2,)], None), view
    for view in ("c101", "d10"):
        assert _refused_for(_read(adapter, "", f"SELECT count(id) FROM lite.main.{view}")[1], view), view


def _made_anew(file: str) -> str:
    """What another process says that makes the view `v` of `file` another one."""
    edit = "import sqlite3, sys; sqlite3.connect(sys.argv[1], timeout=0.2).executescript(sys.argv[2])"
    another = "BEGIN; DROP VIEW v; CREATE VIEW v AS SELECT id, who FROM query('SELECT id, who FROM fa.other.claim'); COMMIT"
    return subprocess.run([sys.executable, "-c", edit, file, another], capture_output=True, text=True, timeout=30).stderr


@pytest.mark.parametrize("moment", ["once its text is read", "as the statement is sent"])
@pytest.mark.parametrize("journal", ["delete", "wal"])
def test_a_view_another_process_edits_while_a_statement_is_checked_is_read_as_it_was_checked(
        worlds, tmp_path, monkeypatch, journal, moment):  # noqa: F811
    """A file that keeps its journal beside it is not written while the call has it; one with a write-ahead log is, and the
    call goes on with the file as it was. The next call reads the file as it is then."""
    file = _file(tmp_path / "s.sqlite", f"PRAGMA journal_mode = {journal}; CREATE VIEW v AS SELECT id, who FROM x WHERE id = 1")
    adapter, edits = _beside(_claims(worlds), file), []

    def edited() -> None:
        if not edits:
            edits.append(_made_anew(file))

    if moment == "once its text is read":
        views = call_locks._Locks.views
        monkeypatch.setattr(call_locks._Locks, "views", lambda self, *args: (views(self, *args), edited())[0])
    answer, error = _read(adapter, "", "SELECT v.who AS v, c.who AS c FROM lite.main.v AS v JOIN fa.public.claim AS c USING (id)",
                          edited if moment == "as the statement is sent" else None)
    assert error is None and answer == [("lite", "public")], (answer, error)
    assert (edits[0] == "") if journal == "wal" else ("database is locked" in edits[0]), edits[0]
    if journal == "wal":
        assert _refused_for(_read(adapter, "", "SELECT who FROM lite.main.v")[1])


def test_a_view_is_checked_again_where_the_call_begins_again(worlds, tmp_path, monkeypatch):  # noqa: F811
    """It then reads the file as it is by then: here as another process left it while the call waited for a table."""
    world, begin_again, edits, sent = _claims(worlds), call_locks._Locks.begin_again, [], []
    file = _file(tmp_path / "s.sqlite", "PRAGMA journal_mode = wal; CREATE VIEW v AS SELECT id, who FROM x")
    adapter = _beside(world, file)
    with psycopg.connect(world.as_maker) as holding:
        holding.execute("LOCK TABLE public.claim IN ACCESS EXCLUSIVE MODE")

        def begun_again(self, *more) -> None:
            if not edits:
                edits.append(_made_anew(file))
                holding.commit()
            begin_again(self, *more)

        monkeypatch.setattr(call_locks._Locks, "begin_again", begun_again)
        answer, error = _read(adapter, "", "SELECT v.who FROM lite.main.v AS v JOIN fa.public.claim AS c USING (id)",
                              lambda: sent.append(True))
    assert edits == [""] and _refused_for(error) and not sent, (edits, answer, error)


def test_the_database_a_view_is_made_in_is_closed_to_everything_and_is_that_calls_alone(worlds, tmp_path, monkeypatch):  # noqa: F811
    file = _file(tmp_path / "s.sqlite", "CREATE VIEW v AS SELECT id FROM x")
    adapter, opened, made = _beside(_claims(worlds), file), call_locks._opened, []

    def recorded(*args):
        con = opened(*args)
        told = {name: con.execute(f"SELECT current_setting('{name}')").fetchone()[0] for name in (
            "enable_external_access", "autoload_known_extensions", "autoinstall_known_extensions", "lock_configuration")}
        made.append((con, told, con.execute("SELECT count(*) FROM duckdb_tables()").fetchone()[0]))
        return con

    monkeypatch.setattr(call_locks, "_opened", recorded)
    monkeypatch.setattr(call_locks, "_LOOKS", call_locks._Looks())
    looks = []
    for _ in range(2):
        before = len(made)
        assert _read(adapter, "", "SELECT count(id) FROM lite.main.v") == ([(2,)], None)
        looks.append(made[before][0])
    assert looks[0] is not looks[1] and all(tables == 0 for *_, tables in made)
    assert all(told == {"enable_external_access": False, "autoload_known_extensions": False,
                        "autoinstall_known_extensions": False, "lock_configuration": True} for _, told, _ in made), made
    for con in looks:
        with pytest.raises(duckdb.ConnectionException):
            con.execute("SELECT 1")


@pytest.mark.parametrize(("setting", "body", "kind", "first"), [
    ("", "SELECT id / 2 AS v FROM x", "DOUBLE", 0.5), ("integer_division", "SELECT id / 2 AS v FROM x", "DOUBLE", 0.5),
    ("old_implicit_casting", "SELECT substring(id + 10, 2, 1) AS v FROM x", "VARCHAR", "1")])
def test_a_views_text_is_read_by_the_settings_duckdb_reads_it_by_as_the_statement_is_sent(
        worlds, tmp_path, monkeypatch, setting, body, kind, first):  # noqa: F811
    adapter = _beside(_claims(worlds), _file(tmp_path / "s.sqlite", f"CREATE VIEW v AS {body}"))
    seen, views = [], call_locks._Locks.views
    monkeypatch.setattr(call_locks._Locks, "views", lambda self, *args: (views(self, *args), seen.append(dict(self._views)))[0])
    answer, error = _read(adapter, "", (setting and f"SET {setting} = true; ") + "SELECT min(v) FROM lite.main.v")
    assert (answer, error) == ([(first,)], None)
    assert seen[-1] == {("lite", "main", "v"): {"v": kind}}


def test_a_statement_whose_own_string_is_worked_out_is_refused_beside_a_file(worlds, tmp_path):  # noqa: F811
    """What it reads shows in no text, a view of the file as little as a table of the source."""
    file = _file(tmp_path / "s.sqlite", "CREATE VIEW v AS SELECT * FROM v")
    how, said = _in_a_process_of_its_own(_claims(worlds), file, "SELECT * FROM query('SELECT * FROM lite.main.' || 'v')")
    assert how == "StatementNotSent" and "worked out" in said, (how, said[:200])


# ---- a view, or a file, the statement does not name ------------------------------------------------------------------

UNNAMED = {
    "none": "", "one DuckDB does not parse": "CREATE INDEX i ON x (id); CREATE VIEW odd AS SELECT id FROM x INDEXED BY i",
    "one SQLite does not read back": 'CREATE VIEW odd AS SELECT id FROM x WHERE who = "lite"',
    "one of a table that is gone": "CREATE TABLE gone (id INTEGER); CREATE VIEW odd AS SELECT id FROM gone; DROP TABLE gone",
    "one that reads itself": "CREATE VIEW odd AS SELECT id FROM odd", "two": "CREATE VIEW odd AS SELECT id FROM w; CREATE VIEW w AS SELECT id FROM odd"}
MOOD = ("CREATE TYPE public.mood AS ENUM ('a', 'b'); CREATE TABLE public.m (id int PRIMARY KEY, m public.mood, "
        "n int); INSERT INTO public.m VALUES (1, 'a', 1), (2, 'b', 2);")
# Statements that name something beside what DuckDB's plan of them shows.
BESIDE = {
    "SELECT id FROM fa.public.m WHERE m = CAST('a' AS fa.public.mood)": "[(1,)]",
    "SELECT m.id, f.who FROM fa.public.m AS m JOIN lite.main.fine AS f USING (id)": "[(1, 'lite')]",
    "INSERT INTO fa.public.m VALUES (3, 'a', 3)": "[(1,)]",
    "INSERT INTO fa.public.m (id, n) VALUES (1, 4) ON CONFLICT (id) DO UPDATE SET n = excluded.n": "[(1,)]",
    "INSERT INTO fa.public.m (id) SELECT f.id FROM lite.main.fine AS f ON CONFLICT DO NOTHING": "[(0,)]",
    "CREATE TABLE memory.main.own AS SELECT x.id FROM lite.main.x AS x JOIN fa.public.m AS m USING (id)": "[(2,)]",
    # and one that makes a table in the file, of the rows there are by then
    "CREATE TABLE lite.main.made AS SELECT id FROM fa.public.m": "[(3,)]", "CREATE TABLE lite.other AS SELECT id FROM fa.public.m": "[(3,)]"}


@pytest.mark.parametrize("views", list(UNNAMED))
def test_a_view_a_statement_does_not_name_costs_it_nothing(worlds, tmp_path, views):  # noqa: F811
    file = _file(tmp_path / "s.sqlite", "CREATE VIEW fine AS SELECT id, who FROM x WHERE id = 1; " + UNNAMED[views])
    said = _each_in_a_process_of_its_own(worlds(MOOD), file, list(BESIDE))
    assert said == [("answered", answer) for answer in BESIDE.values()]


HOLDS = ("import sqlite3, sys; c = sqlite3.connect(sys.argv[1], isolation_level=None); c.execute('BEGIN EXCLUSIVE'); "
         "print('held', flush=True); sys.stdin.read()")


@pytest.mark.parametrize("how", ["held by another process", "malformed", "gone"])
def test_a_file_a_statement_does_not_name_costs_it_nothing(worlds, tmp_path, how):  # noqa: F811
    """And one that names it says so of the file. Nor does it cost one that reads what a statement made in DuckDB's own
    database, though DuckDB is asked there for names that are none of its tables'."""
    file = _file(tmp_path / "s.sqlite", "CREATE VIEW fine AS SELECT id, who FROM x")
    adapter, holding = _beside(worlds(MOOD), file, read_only=False), None
    adapter.execute("CREATE TABLE memory.main.own AS SELECT 1 AS id")
    if how == "malformed":
        with contextlib.closing(sqlite3.connect(file, isolation_level=None)) as made:
            made.execute("PRAGMA writable_schema = 1")
            made.execute("INSERT INTO sqlite_master (type, name, tbl_name, rootpage, sql) VALUES ('view', 'bad', 'bad', 0, "
                         "'CREATE VIEW bad AS SELECT id FROM fa.claim')")
    elif how == "gone":
        os.unlink(file)
    else:
        holding = subprocess.Popen([sys.executable, "-c", HOLDS, file], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        assert holding.stdout.readline() == b"held\n"
    try:
        for sql, answer in BESIDE.items():
            if "lite." not in sql:
                assert _outcome(lambda: str(adapter.execute(sql))) == (answer, None), sql
        assert _read(adapter, "", "SELECT m.n FROM fa.public.m AS m JOIN own USING (id)") == ([(4,)], None)
        assert isinstance(_read(adapter, "", "SELECT who FROM lite.main.fine")[1], duckdb.Error)
    finally:
        if holding is not None:
            holding.communicate(b"")


# What a name alone is to DuckDB where no column has it: one of its functions, as SQLite's own three are, which DuckDB gives by
# the machine's own time. A view DuckDB does not make itself is SQLite's to answer.
SAID_ALONE = {
    "SELECT current_user AS z FROM y": None, 'SELECT "current_user" AS z FROM y': None, "SELECT id FROM y WHERE note <> session_user": None,
    "SELECT current_schema AS z FROM y": None, "SELECT max(localtime) AS z FROM y": None, "SELECT user AS z FROM y": None,
    "SELECT CURRENT_DATE AS z FROM y": None, "SELECT CURRENT_TIME AS z": None, "SELECT CURRENT_TIMESTAMP || '' AS z FROM y": None,
    "SELECT user AS z FROM (SELECT who AS user FROM x)": [("lite",), ("more",)], "SELECT who AS user FROM x ORDER BY user": [("lite",), ("more",)],
    "WITH c(user) AS (SELECT who FROM x) SELECT max(user) AS z FROM c": [("more",)], "SELECT id + 1 AS z FROM x": [(2,), (3,)],
    "SELECT who AS z FROM x WHERE made < CURRENT_DATE AND made < CURRENT_TIMESTAMP": [("lite",), ("more",)]}


@pytest.mark.parametrize("body", list(SAID_ALONE))
def test_a_view_that_says_a_function_of_duckdbs_with_no_parenthesis_is_refused(worlds, tmp_path, caplog, body):  # noqa: F811
    adapter = _beside(_claims(worlds), _file(tmp_path / "s.sqlite", f"CREATE VIEW v AS {body}"))
    with caplog.at_level(logging.INFO):
        answer, error = _read(adapter, "", "SELECT * FROM lite.main.v")
    if SAID_ALONE[body] is None:
        assert _refused_for(error) and "it says a function of DuckDB's with no parenthesis" in caplog.text, (answer, error)
    else:
        assert error is None and sorted(answer) == SAID_ALONE[body], error


def test_a_column_called_as_such_a_function_is_read(worlds, tmp_path):  # noqa: F811
    file = _file(tmp_path / "s.sqlite", 'CREATE TABLE z (id INTEGER, "user" TEXT, localtime TEXT); INSERT INTO z VALUES (1, \'ann\', \'noon\'); '
                 "CREATE VIEW v AS SELECT z.user, localtime, (SELECT max(user) FROM z) AS m FROM z JOIN x ON user <> who WHERE x.id = 1")
    assert _read(_beside(_claims(worlds), file), "", "SELECT * FROM lite.main.v") == ([("ann", "noon", "ann")], None)


# A table with columns called as SQLite's clock: with quotes, or with its table, each is meant, and alone it is the time.
CLOCKED = ('CREATE TABLE z (id INTEGER, "current_date" TEXT, "current_timestamp" TEXT); INSERT INTO z VALUES (1, \'stored\', \'kept\'); ')


@pytest.mark.parametrize(("body", "answer"), [
    ("SELECT CURRENT_DATE AS d FROM z", None), ("SELECT id FROM z WHERE Current_Timestamp = 'kept'", None),
    ("SELECT id, /* now */ current_date FROM z", None), ("SELECT max(CURRENT_TIMESTAMP) AS d FROM z", None),
    ('SELECT "current_date" AS d FROM z', [("stored",)]), ("SELECT z.current_date AS d FROM z", [("stored",)]),
    ("SELECT id AS current_time FROM z", [(1,)]), ("SELECT 'CURRENT_DATE' AS d FROM z -- CURRENT_DATE", [("CURRENT_DATE",)])])
def test_a_view_that_asks_for_the_time_is_given_no_column_called_so(worlds, tmp_path, body, answer):  # noqa: F811
    file = _file(tmp_path / "s.sqlite", CLOCKED + f"CREATE VIEW v AS {body}")
    said, error = _read(_beside(_claims(worlds), file), "", "SELECT * FROM lite.main.v")
    if answer is None:
        assert _refused_for(error), (said, error)
    else:
        with contextlib.closing(sqlite3.connect(file)) as made:
            assert error is None and said == made.execute("SELECT * FROM v").fetchall() == answer, (said, error)

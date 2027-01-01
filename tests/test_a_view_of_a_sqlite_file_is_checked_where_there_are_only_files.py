"""Where SQLite files are all an adapter has, one alone or several in a federation, a statement that reads a view of one is
checked by the view's text, as it is beside a PostgreSQL source, and one that reads no view is sent as it is
(`_Locks.files_alone` in `mnemiq.adapters.call_locks`).

The views are those of `tests/test_a_view_of_a_sqlite_file_is_checked_by_its_own_text.py`, and no server is needed."""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import duckdb
import pytest

import mnemiq
from mnemiq.adapters import call_locks
from mnemiq.adapters import duckdb as duckdb_module
from mnemiq.adapters.duckdb import DuckDBAdapter
from mnemiq.adapters.federated import FederatedAdapter
from mnemiq.adapters.pg_scanner import _quoted
from mnemiq.config import SourceSpec
from mnemiq.sql.decide import decide
from tests.test_a_view_of_a_sqlite_file_is_checked_by_its_own_text import (
    BEHIND, BENEATH, CIRCULAR, HOLDS, JOINED, ORDINARY, OTHERWISE, READS_ITSELF, SAID, WITH_JOINED, WRITTEN, _file, heads_are_read,
    heads_file, listed_as, named_within_a_name_in_quotes, names_file, spaces_file)
from tests.test_what_is_checked_of_a_table_holds_until_the_statement_has_run import _outcome

KINDS = pytest.mark.parametrize("kind", ["one", "several"])
CLOSED = "CREATE TABLE closed (id INTEGER, who TEXT); INSERT INTO closed VALUES (1, 'closed'); "


def _alone(kind: str, file: str, **more):
    """An adapter of `file`, called `lite`, alone or beside another, `two`, which has the table `closed` and no view."""
    if kind == "one":
        return DuckDBAdapter.sqlite(file, schema="lite", **more)
    other = Path(file).with_name("two.sqlite")
    if not other.exists():
        with contextlib.closing(sqlite3.connect(other)) as made:
            made.executescript(CLOSED)
    return FederatedAdapter([SourceSpec(id=catalog, kind="sqlite", target=str(path), catalog=catalog, schema="main")
                             for catalog, path in (("lite", file), ("two", other))], statement_timeout_s=10, **more)


def _reads(adapter, sql: str, sent: list | None = None):
    return _outcome(lambda: [tuple(row.values()) for row in adapter.execute_arrow(
        sql, 20, before_send=lambda: None if sent is None else sent.append(sql)).to_pylist()])


def _decided(adapter, kind: str, view: str, columns: list[str]):
    """What a user's read of `columns` of `view`, all that is granted, comes to."""
    at = view if kind == "one" else f"lite.{view}"
    return decide(f"SELECT {', '.join(map(_quoted, columns))} FROM {at}", {at: set(columns)}, adapter, dialect="duckdb", target="duckdb",
                  registry=getattr(adapter, "registry", None))


def _refused_for(error, view: str = "v") -> bool:
    return (isinstance(error, duckdb.PermissionException) and "PostgreSQL" not in str(error)
            and str(error).startswith(f'mnemiq does not send this statement: the view "lite"."main"."{view}" of a SQLite file'))


@KINDS
@pytest.mark.parametrize("body", list(ORDINARY))
def test_a_view_that_reads_its_own_file_is_answered(tmp_path, kind, body):
    adapter = _alone(kind, _file(tmp_path / "s.sqlite", BENEATH + f"CREATE VIEW v AS {body}"))
    for named in ("lite.v", 'LITE.main."V"', "query('SELECT * FROM lite.main.v')", "(WITH c AS (SELECT * FROM lite.v) FROM c)"):
        answer, error = _reads(adapter, f"SELECT * FROM {named}")
        assert error is None and sorted(answer) == ORDINARY[body], (named, error)
    decided = _decided(adapter, kind, "v", adapter.execute_arrow("SELECT * FROM lite.v").column_names)
    assert sorted(adapter.execute(decided.target_sql)) == ORDINARY[body]


@KINDS
@pytest.mark.parametrize("body", OTHERWISE)
def test_a_view_that_reads_anything_else_is_refused_before_anything_is_sent(tmp_path, monkeypatch, kind, body):
    """By the adapter, however the statement names it, and by the decider, with the view alone granted."""
    monkeypatch.chdir(tmp_path)
    Path("there.csv").write_text("who\nthe file\n")
    body = body.replace("fa.other.", "lite.main." if kind == "one" else "two.main.").replace("'claim'", "'closed'").replace(
        "main.claim", "main.closed" if "fa." in body else "main.claim")
    adapter, sent = _alone(kind, _file(tmp_path / "s.sqlite", BENEATH + (CLOSED if kind == "one" else "") + (
        f"CREATE VIEW v AS {body}; CREATE VIEW w AS SELECT * FROM v; CREATE VIEW fine AS SELECT id FROM x")), read_only=False), []
    for sql, view in (("SELECT * FROM lite.main.v", "v"), ("SELECT f.id FROM lite.main.fine AS f, lite.v AS v", "v"),
                      ("SELECT * FROM lite.main.w", "w"), ("SELECT * FROM query('SELECT * FROM lite.main.v')", "v"),
                      ("SELECT id FROM lite.main.x WHERE id IN (SELECT 1 FROM lite.v)", "v"),
                      ("INSERT INTO lite.main.x (id) SELECT 1 FROM lite.main.v", "v")):
        answer, error = _reads(adapter, sql, sent)
        assert _refused_for(error, view), (sql, answer, error)
    assert sent == [] and not hasattr(_decided(adapter, kind, "v", ["who"]), "target_sql")
    assert _reads(adapter, "SELECT count(id) FROM lite.main.fine") == ([(2,)], None)


CHILD = """
import json, sys
from mnemiq.adapters.duckdb import DuckDBAdapter
from mnemiq.adapters.federated import FederatedAdapter, SourceSpec
from mnemiq.sql.decide import decide
kind, file, two, texts = json.loads(sys.stdin.read())
adapter = DuckDBAdapter.sqlite(file, schema="lite", read_only=False) if kind == "one" else FederatedAdapter(
    [SourceSpec(id=catalog, kind="sqlite", target=path, catalog=catalog, schema="main") for catalog, path in (("lite", file), ("two", two))],
    read_only=False, statement_timeout_s=30)
for sql in texts:
    try:
        if isinstance(sql, list):
            of, columns = sql
            decided = decide(f"SELECT {', '.join(columns)} FROM {of}", {of: set(columns)}, adapter, dialect="duckdb", target="duckdb",
                             registry=getattr(adapter, "registry", None))
            sql = getattr(decided, "target_sql", None)
        print(json.dumps(["not approved", ""] if sql is None else ["answered", str(adapter.execute(sql))]), flush=True)
    except Exception as exc:
        print(json.dumps([type(exc).__name__, str(exc)]), flush=True)
"""


def _each_in_a_process_of_its_own(kind: str, file: str, texts: list) -> list[tuple[str, str]]:
    """The outcome of each of `texts` there, one after another: a statement for the adapter, or a view and its columns, for
    the decider."""
    _alone(kind, file).close()  # which makes the other file
    run = subprocess.run([sys.executable, "-c", CHILD], input=json.dumps([kind, file, str(Path(file).with_name("two.sqlite")), texts]),
                         capture_output=True, text=True, timeout=180, env={**os.environ, "PYTHONPATH": str(Path(mnemiq.__file__).parents[1])})
    said = [tuple(json.loads(line)) for line in run.stdout.splitlines()]
    return said if run.returncode == 0 else [*said, ("exit", str(run.returncode))]


@KINDS
@pytest.mark.parametrize("views", list(CIRCULAR))
def test_a_view_that_reads_itself_or_a_long_chain_of_others_is_refused(tmp_path, kind, views):
    texts = ["SELECT * FROM lite.main.v", "SET search_path = 'lite'; SELECT * FROM v",
             "SET order_by_non_integer_literal = true; SELECT * FROM lite.main.v", "INSERT INTO lite.main.y (id) SELECT 1 FROM lite.main.v",
             ["v" if kind == "one" else "lite.v", ["y"]]]
    *outcomes, decided = _each_in_a_process_of_its_own(kind, _file(tmp_path / "s.sqlite", CIRCULAR[views]), texts)
    for how, said in outcomes:
        assert how == "StatementNotSent" and 'the view "lite"."main"."v" of a SQLite file' in said, (how, said[:200])
    assert decided[0] == "not approved" and len(outcomes) == len(texts) - 1, decided


@KINDS
def test_a_view_is_known_by_its_name_however_another_writes_it(tmp_path, kind):
    said = _each_in_a_process_of_its_own(kind, names_file(tmp_path / "s.sqlite"), [f"SELECT * FROM lite.main.v{i}" for i in range(len(WRITTEN))])
    assert [(how, f'the view "lite"."main"."v{i}" of' in error) for i, (how, error) in enumerate(said)] == [
        ("StatementNotSent", True)] * len(WRITTEN), said[-1]


@KINDS
@BEHIND
def test_a_views_query_is_what_stands_behind_its_head(tmp_path, kind, behind):
    file, texts, reads = heads_file(tmp_path / "s.sqlite", behind)
    heads_are_read(texts, _each_in_a_process_of_its_own(kind, file, reads))


@KINDS
def test_a_view_whose_head_changes_what_its_query_names_is_refused(tmp_path, kind):
    file, reads, ends = spaces_file(tmp_path / "s.sqlite")
    said = _each_in_a_process_of_its_own(kind, file, reads)
    assert [how for how, _ in said] == ends, said[-1]


@KINDS
@SAID
@pytest.mark.parametrize("more", ["", "CREATE VIEW fine AS SELECT id FROM x"], ids=["all its views", "beside another"])
def test_what_a_file_does_not_say_is_a_table_is_checked_as_a_view(tmp_path, kind, said, more):
    """Counted as one too, where the file has no other."""
    file, at = listed_as(tmp_path / "s.sqlite", said, more), "" if kind == "one" else "lite."
    outcomes = _each_in_a_process_of_its_own(kind, file, [text for view, column in (("o", "id"), ("v", "who"), ("w", "who"))
                                                          for text in (f"SELECT * FROM lite.main.{view}", [at + view, [column]])])
    assert outcomes[:2] == [("answered", str([(1,), (2,)]))] * 2 and len(outcomes) == 6, outcomes
    for view, sent, decided in (("v", *outcomes[2:4]), ("w", *outcomes[4:])):
        assert sent[0] == "StatementNotSent" and f'the view "lite"."main"."{view}" of a SQLite file' in sent[1] and decided[0] == "not approved", (sent, decided)


# Reads of a view, `{}`, that a statement itself makes, wherever DuckDB takes a relation.
WITHIN = ["SELECT * FROM {}", "TABLE {}", "DESCRIBE {}", "SUMMARIZE {}", "SELECT 1; SELECT * FROM {}", "SELECT * FROM lite.main.x, {}", "SELECT * FROM {}, lite.main.nowhere",
          "SELECT * FROM lite.main.nowhere, {}", "SELECT (SELECT max(who) FROM {}) AS who", "WITH c AS (SELECT * FROM {}) SELECT 1 AS n",
          "WITH v AS (SELECT * FROM {}) SELECT * FROM v", "SELECT * FROM (WITH v AS (SELECT 1 AS n) SELECT * FROM v), {}", "SELECT 1 AS n UNION ALL SELECT 1 FROM {}",
          "SELECT 1 AS n ORDER BY (SELECT 1 FROM {})", "PIVOT {} ON who IN ('a') USING count(*)", "SELECT * FROM lite.main.x, LATERAL (SELECT * FROM {})"]
# And ways to write its name, where the file is the one names are looked up in.
SPELLED = ["v", '"V"', "main.v", "lite.v", "lite.main.v", "E'\\x76'", "'v'", "'' 'v'".replace(" ", "\n"), "v\u00a0", "/* x */ v -- c\n", "$$v$$"]


@KINDS
@pytest.mark.parametrize("reads", ["itself", "elsewhere"])
def test_no_statement_reads_a_view_that_is_not_taken_however_it_names_it(tmp_path, kind, reads):
    """Not one is answered; some DuckDB does not parse."""
    body = "SELECT who FROM w" if reads == "itself" else "SELECT who FROM query('SELECT ''elsewhere'' AS who')"
    file = _file(tmp_path / "s.sqlite", f"CREATE VIEW v AS {body}; CREATE VIEW w AS SELECT who FROM v")
    texts = [text.format("lite.main.v") for text in WITHIN] + [text.format(name) for name in (SPELLED if kind == "one" else SPELLED[3:5])
                                                              for text in ("SELECT * FROM {}", "SELECT * FROM lite.main.x, {}")]
    texts += ["SET search_path = E'\\x6cite'; SELECT who FROM v, two.main.closed", "INSERT INTO two.main.closed (id) SELECT 1 FROM query('SELECT * FROM li' || 'te.main.v')"
              ] if kind == "several" else []
    said = _each_in_a_process_of_its_own(kind, file, texts)
    assert len(said) == len(texts), (texts[len(said) - 1], said[-1])
    assert {how for how, _ in said} <= {"StatementNotSent", "ParserException"}, [(sql, one) for sql, one in zip(texts, said, strict=True)
                                                                               if one[0] not in ("StatementNotSent", "ParserException")]
    assert [how for how, _ in said].count("ParserException") <= 2


# What stands beside a view, `{}`, and is found in no file, or can read what no name in the statement shows.
BESIDE = ["SELECT 1 AS n FROM {}, nowhere", "SELECT 1 AS n FROM nowhere, {}", "SELECT 1 AS n FROM {}, duckdb_settings", "SELECT 1 AS n FROM duckdb_types WHERE EXISTS (FROM {})",
          "SELECT 1 AS n FROM {}, duckdb_settings()", "SELECT 1 AS n FROM {}, query('SELECT 1')", "DESCRIBE {}", "SUMMARIZE {}", "SHOW {}", "SELECT * FROM (DESCRIBE {}), nowhere"]


@KINDS
def test_the_views_a_statement_names_are_checked_whatever_stands_beside_them(tmp_path, kind):
    """Before it is planned, by which one that reads itself would end the process. In a federation a string is no name behind a
    dot."""
    file = _file(tmp_path / "s.sqlite", "CREATE VIEW vv AS SELECT who FROM ww; CREATE VIEW ww AS SELECT who FROM vv")
    texts = [text.format(name) for text in BESIDE for name in (("E'\\x76\\x76'", "'v'\n'v'", "vv") if kind == "one" else ("lite.vv", 'lite.main."VV"'))]
    said = _each_in_a_process_of_its_own(kind, file, texts)
    assert len(said) == len(texts), (texts[len(said) - 1], said[-1])
    for sql, (how, why) in zip(texts, said, strict=True):
        assert how == "StatementNotSent" and 'the view "lite"."main"."vv" of a SQLite file' in why, (sql, how, why)


@KINDS
def test_a_view_named_in_a_name_in_quotes_that_a_function_reads_as_a_string_is_checked(tmp_path, kind):
    named_within_a_name_in_quotes(lambda texts: _each_in_a_process_of_its_own(kind, _file(tmp_path / "s.sqlite", READS_ITSELF), texts))


# ---- what reads no view ----------------------------------------------------------------------------------------------

# Statements over a file with no view, and what each answers: none is planned ahead, as none was before.
AS_THEY_ARE = {
    "SELECT id FROM lite.main.x ORDER BY id": [(1,), (2,)], "SELECT 1 AS n; SELECT id FROM lite.main.y": [(1,)],
    "SELECT table_name FROM information_schema.tables WHERE table_name = 'y'": [("y",)], "SELECT * FROM query('SELECT id FROM lite.main.y')": [(1,)], "SELECT * FROM query('SELECT * FROM query(''SELECT id FROM lite.main.y'')')": [(1,)],
    "SELECT name FROM (SHOW ALL TABLES) WHERE name = 'y'": [("y",)], "PIVOT (SELECT id, note FROM lite.main.y) ON note USING count(*)": [(1, 1)],
    "CREATE TEMP TABLE t AS SELECT id FROM lite.main.y; SELECT id FROM t": [(1,)], "PREPARE p AS SELECT id FROM lite.main.y; EXECUTE p": [(1,)],
    "CREATE OR REPLACE TEMP TABLE t AS SELECT 'CREATE VIEW' AS create; SELECT * FROM t": [("CREATE VIEW",)], "CREATE /* VIEW */ SCHEMA memory.own; CREATE TYPE memory.own.kind AS ENUM ('a'); SELECT 1": [(1,)],
    "SELECT histogram(id + 1), repeat(max(note) || 'a', 2) FROM lite.main.y": [({2: 1}, "nana")], "SELECT count(*) > 0 FROM duckdb_settings()": [(True,)], "SELECT 'sqlite_attach' AS query": [("sqlite_attach",)], "SELECT 'see json_serialize_plan (or query(a || b))' AS s": [("see json_serialize_plan (or query(a || b))",)],
    "INSERT INTO lite.main.y (id) SELECT 7 FROM (PIVOT lite.main.y ON note USING count(*)); SELECT count(*) FROM lite.main.y": [(2,)],
    "INSERT INTO lite.main.y VALUES (2, 'm')": [(1,)], "UPDATE lite.main.y SET note = 'k' WHERE id = 1": [(1,)], "DELETE FROM lite.main.y WHERE id = 7": [(0,)]}


@pytest.fixture
def planned(monkeypatch) -> list[str]:
    """The statements that are checked by a plan, as each is beside a PostgreSQL source."""
    asked, check = [], duckdb_module.check_projections
    monkeypatch.setattr(duckdb_module, "check_projections", lambda cursor, statement, *more: (asked.append(statement.query), check(cursor, statement, *more)))
    return asked


@KINDS
@pytest.mark.parametrize("sql", list(AS_THEY_ARE))
def test_a_statement_over_files_with_no_view_is_sent_as_it_is(tmp_path, planned, monkeypatch, kind, sql):
    """Nor are their tables listed, or, of one alone, the statement read."""
    listed, read = [], []
    monkeypatch.setattr(call_locks._Locks, "_listed", staticmethod(lambda *args: listed.append(args)))
    monkeypatch.setattr(call_locks, "_names_with_strings", lambda text, names=call_locks._names_with_strings: (read.append(text), names(text))[1])
    adapter = _alone(kind, _file(tmp_path / "s.sqlite", "CREATE INDEX i ON x (id); CREATE TRIGGER g AFTER INSERT ON x BEGIN SELECT 1; END"), read_only=False)
    assert adapter.execute(sql) == AS_THEY_ARE[sql] and planned == listed == [] and read[:1] == ([] if kind == "one" else [sql])


@KINDS
@pytest.mark.parametrize("explain", ["EXPLAIN", "EXPLAIN ANALYZE", "explain (analyze, FORMAT JSON)", "/* a */ EXPLAIN (ANALYZE) (", "EXPLAIN ANALYZE WITH c AS (SELECT 1 AS analyze) "])
def test_an_explain_of_a_read_over_files_with_no_view_is_sent_as_it_is(tmp_path, planned, kind, explain):
    """And one that only plans, of anything."""
    adapter = _alone(kind, _file(tmp_path / "s.sqlite", ""), read_only=False)
    assert adapter.execute(f"{explain} SELECT id FROM lite.main.x{')' if explain.endswith('(') else ''}") and planned == []
    for named in ("made", "analytics", '"analysis of"'):
        assert adapter.execute(f"EXPLAIN CREATE TABLE lite.main.{named} (id INTEGER)") and planned == []
    assert "made" in str(_outcome(lambda: adapter.execute("SELECT id FROM lite.main.made"))[1])


@KINDS
def test_what_is_made_that_keeps_no_query_is_made_over_files_with_no_view(tmp_path, planned, kind):
    """A secret DuckDB does not make without its folder, and it says so itself."""
    adapter = _alone(kind, _file(tmp_path / "s.sqlite", ""), read_only=False)
    for sql in ("CREATE LOCAL TEMP TABLE t (id INTEGER)", "CREATE TEMPORARY TABLE t (id INTEGER)", "create unlogged table memory.main.t (id integer)", "CREATE INDEX i ON memory.main.t (id)", "CREATE UNIQUE INDEX j ON memory.main.t (id)",
                "CREATE SEQUENCE memory.main.s", "CREATE OR REPLACE SCHEMA memory.own", "CREATE TYPE memory.main.k AS ENUM ('a')", "CREATE TABLE lite.main.made (id INTEGER)"):
        assert _outcome(lambda: adapter.execute(sql))[1] is None, sql
    for sql in ("CREATE PERSISTENT SECRET s (TYPE http)", "CREATE SECRET s (TYPE http)"):
        error = _outcome(lambda: adapter.execute(sql))[1]
        assert "secret" in str(error).lower() and "does not send" not in str(error), (sql, error)
    assert planned == []


@KINDS
def test_beside_a_view_a_read_of_tables_is_sent_as_it_is_and_what_does_not_say_what_it_reads_is_planned(tmp_path, planned, kind):
    adapter = _alone(kind, _file(tmp_path / "s.sqlite", BENEATH), read_only=False)
    for sql, answer in {"SELECT id FROM lite.main.x ORDER BY id": [(1,), (2,)], "SELECT count(*) FROM lite.main.beneath": [(2,)], "SELECT 1 AS n": [(1,)],
                        "WITH beneath AS (SELECT 7 AS id) SELECT id FROM beneath": [(7,)], "SELECT sum(id) FROM range(4) AS r(id)": [(6,)],
                        "SELECT count(*) FROM LITE.X": [(2,)], **({"SELECT count(*) FROM x, main.y": [(2,)]} if kind == "one" else {})}.items():
        assert adapter.execute(sql) == answer and planned == [], sql
    for sql, answer in {"INSERT INTO lite.main.x (id) SELECT id + 2 FROM lite.main.beneath": [(2,)], "SELECT median(id) FROM lite.main.x; DELETE FROM lite.main.x WHERE id > 2": [(2,)],
                        "SELECT * FROM query('SELECT count(*) FROM lite.main.x')": [(2,)]}.items():
        planned.clear()
        assert adapter.execute(sql) == answer and planned, sql
    assert "mnemiq does not send" in str(_reads(adapter, "SHOW ALL TABLES")[1])
    assert adapter.execute("EXPLAIN SELECT median(id) FROM lite.main.x") and not call_locks._sources(adapter._con).made  # none of them makes a table


@KINDS
def test_a_name_in_a_schema_of_duckdbs_own_is_no_table_of_a_file(tmp_path, planned, kind):
    adapter = _alone(kind, _file(tmp_path / "s.sqlite", BENEATH + "CREATE TABLE tables (id INTEGER); CREATE TABLE views (id INTEGER)"))
    for sql in ("SELECT table_name FROM information_schema.tables", "SELECT table_name FROM information_schema.views", "SELECT 1 AS n FROM information_schema.tables, lite.main.x", "SELECT 1 AS n FROM lite.main.x, information_schema.tables"):
        planned.clear()
        _reads(adapter, sql)
        assert planned == [sql]


def test_only_what_names_the_file_with_a_view_is_planned(tmp_path, planned):
    adapter = _alone("several", _file(tmp_path / "s.sqlite", BENEATH), read_only=False)
    for sql in ("INSERT INTO two.main.closed VALUES (2, 'two')", "UPDATE two.main.closed SET who = 'b' WHERE id = 2", "SELECT who FROM two.main.closed"):
        adapter.execute(sql)
    assert isinstance(_reads(adapter, "SELECT who FROM two.main.nowhere")[1], duckdb.CatalogException) and planned == []
    for sql in ("INSERT INTO two.main.closed SELECT id, who FROM lite.main.beneath", "DELETE FROM lite.main.x WHERE id = 7"):
        planned.clear()
        assert adapter.execute(sql) and planned == [sql]
    planned.clear()  # nor is a read beside one that has no tree known by the files it names: DuckDB's list reads every view
    _reads(adapter, "EXPLAIN SELECT who FROM two.main.closed; SELECT count(*) AS n FROM duckdb_views")
    assert planned


def test_a_catalog_called_with_capitals_is_the_one_a_statement_names_in_any(tmp_path, planned):
    """What reads tables, and views that are taken, is sent as it is there too, and what names another file alone."""
    file = _file(tmp_path / "s.sqlite", BENEATH + "CREATE VIEW v AS SELECT who FROM query('SELECT ''elsewhere'' AS who')")
    _alone("several", file).close()  # which makes the other file
    several = FederatedAdapter([SourceSpec(id=catalog, kind="sqlite", target=str(path), catalog=catalog, schema="main")
                                for catalog, path in (("Lite", file), ("TWO", tmp_path / "two.sqlite"))], read_only=False)
    for adapter in (DuckDBAdapter.sqlite(file, schema="Lite", read_only=False), several):
        for at in ("Lite.main", "lite.main", "LITE"):
            assert adapter.execute(f"SELECT x.id, b.id FROM {at}.x AS x JOIN {at}.Beneath AS b USING (id) ORDER BY 1") == [(1, 1), (2, 2)] and planned == [], at
            assert 'the view "Lite"."main"."v" of a SQLite file' in str(_reads(adapter, f"SELECT who FROM {at}.V")[1]) and planned == [], at
        assert adapter.execute("INSERT INTO lite.main.y (id) SELECT id FROM LITE.main.beneath") == [(2,)] and planned
        planned.clear()
    for sql in ("INSERT INTO two.main.closed VALUES (2, 'two')", "DELETE FROM Two.main.closed WHERE id = 2", "SELECT who FROM TWO.main.closed"):
        assert several.execute(sql) and planned == [], sql


@pytest.mark.parametrize("views", ["", BENEATH], ids=["no view", "views"])
def test_a_file_a_statement_does_not_name_costs_it_nothing(tmp_path, views):
    """Held by another process, it answers nobody."""
    adapter = _alone("several", _file(tmp_path / "s.sqlite", views), read_only=False)
    holding = subprocess.Popen([sys.executable, "-c", HOLDS, str(tmp_path / "two.sqlite")], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    assert holding.stdout.readline() == b"held\n"
    try:
        for sql in ("SELECT count(*) FROM lite.main.x", "INSERT INTO lite.main.y VALUES (2, 'm')", "SELECT 1 AS n"):
            assert _outcome(lambda: len(adapter.execute(sql))) == (1, None), sql
        for of, column in (("x", "id"), *((("beneath", "id"),) if views else ())):  # its proof by an EXPLAIN among them
            assert adapter.execute(_decided(adapter, "several", of, [column]).target_sql)
        assert "locked" in str(_outcome(lambda: adapter.execute("SELECT who FROM two.main.closed"))[1])
    finally:
        holding.communicate(b"")


@KINDS
@pytest.mark.parametrize("journal", ["delete", "wal"])
def test_a_table_is_to_the_statement_what_it_was_to_the_look(tmp_path, monkeypatch, kind, journal):
    """Another process makes it a view in between, in a file that keeps a write-ahead log: DuckDB still plans a table, and
    SQLite, which reads the rows, finds nothing outside its file. One with its journal beside it is not written while the
    call has it."""
    file, edits, look = _file(tmp_path / "s.sqlite", f"PRAGMA journal_mode = {journal}"), [], call_locks._Locks.files_alone
    edit = ("import sqlite3, sys; sqlite3.connect(sys.argv[1], timeout=0.2).executescript(\"BEGIN; DROP TABLE x; CREATE VIEW x AS "
            "SELECT 7 AS id, who FROM query('SELECT ''elsewhere'' AS who'); COMMIT\")")

    def looked(self, *args) -> bool:
        found = look(self, *args)
        if not edits:
            edits.append(subprocess.run([sys.executable, "-c", edit, file], capture_output=True, text=True, timeout=30).stderr)
        return found

    adapter = _alone(kind, file)
    monkeypatch.setattr(call_locks._Locks, "files_alone", looked)
    answer, error = _reads(adapter, "SELECT id, who FROM lite.main.x ORDER BY id")
    assert (answer, error) == ([(1, "lite"), (2, "more")], None) or journal == "wal" and "no such table: main.query" in str(error), (answer, error)
    assert (edits[0] == "") if journal == "wal" else ("database is locked" in edits[0]), edits[0]
    if journal == "wal":
        assert _refused_for(_reads(adapter, "SELECT id, who FROM lite.main.x")[1], "x")


# ---- where nothing says that there is no view ------------------------------------------------------------------------


@KINDS
def test_a_file_that_is_not_found_among_those_attached_is_not_one_without_a_view(tmp_path, monkeypatch, kind):
    adapter, sent = _alone(kind, _file(tmp_path / "s.sqlite", "CREATE VIEW v AS SELECT who FROM query('SELECT ''elsewhere'' AS who')")), []
    monkeypatch.setattr(call_locks, "_SQLITE_FILES", call_locks._SQLITE_FILES + " AND false")
    answer, error = _reads(adapter, "SELECT who FROM lite.main.v", sent)
    assert isinstance(error, duckdb.PermissionException) and not sent, (answer, error)


@KINDS
def test_without_a_list_of_the_functions_that_read_by_a_string_nothing_is_sent(tmp_path, kind):
    adapter, sent = _alone(kind, _file(tmp_path / "s.sqlite", BENEATH)), []
    call_locks._sources(adapter._con).readers = None
    assert _reads(adapter, "SELECT id FROM lite.main.x", sent)[1] is not None and not sent


def test_the_functions_that_read_a_table_no_name_shows_are_told_from_the_others(tmp_path):
    readers = call_locks._sources(_alone("one", _file(tmp_path / "s.sqlite", ""))._con).readers
    assert {"query", "query_table", "histogram", "histogram_values", "json_serialize_plan", "json_execute_serialized_sql", "duckdb_views", "duckdb_table_sample",
            "pragma_table_info", "pragma_storage_info", "pragma_show", "table_info", "pg_get_viewdef", "sqlite_query"} <= readers
    assert readers.isdisjoint({"range", "generate_series", "unnest", "json_each", "json_tree", "sum", "median", "strftime", "date_trunc", "upper", "list_transform"})


@pytest.fixture
def looks(monkeypatch) -> list[bool]:
    """Whether each string of statements was found to be one to send as it is."""
    found, look = [], call_locks._Locks.files_alone
    monkeypatch.setattr(call_locks._Locks, "files_alone", lambda self, *args: found.append(look(self, *args)) or found[-1])
    return found


@KINDS
def test_a_text_of_no_statement_is_not_one_that_reads_no_view(tmp_path, looks, kind):
    """It is answered as DuckDB answers it, either way."""
    adapter = _alone(kind, _file(tmp_path / "s.sqlite", BENEATH))
    for sql in ("", ";", "-- nothing"):
        assert str(_outcome(lambda: adapter.execute(sql))) == str(_outcome(lambda: duckdb.connect().execute(sql).fetchall())), sql
    assert looks == [False] * 3


def test_a_statement_with_no_tree_that_names_no_file_is_not_one_whose_files_have_no_view(tmp_path, looks):
    adapter = _alone("several", _file(tmp_path / "s.sqlite", ""))
    assert adapter.execute("EXPLAIN SELECT 1 AS n") and adapter.execute("EXPLAIN SELECT id FROM lite.main.x") and looks == [False, True]


def _edited(file: str, sql: str) -> None:
    with contextlib.closing(sqlite3.connect(file)) as made:
        made.executescript(sql)


@KINDS
@pytest.mark.parametrize("views", ["", BENEATH], ids=["made before the file has a view", "made beside one"])
def test_what_a_statement_made_in_duckdbs_own_database_is_read_beside_a_view(tmp_path, kind, views):
    file = _file(tmp_path / "s.sqlite", views)
    adapter = _alone(kind, file)
    adapter.execute("CREATE TABLE memory.main.own AS SELECT 7 AS id")
    if not views:
        _edited(file, BENEATH)
    assert adapter.execute("SELECT own.id, b.id FROM memory.main.own AS own, lite.main.beneath AS b ORDER BY 2") == [(7, 1), (7, 2)]


MAKES, RUNS, HANDS = "it makes a view or a macro, and", "EXPLAIN ANALYZE runs the statement it explains", "which may read or run what it is given"
A_TEXT, PLANS = "which runs or plans a query it is given as text", "json_serialize_plan('SELECT who FROM lite.main.' || 'x')"
A_VIEW, ATTACHES = "memory.main.m AS SELECT who FROM lite.main.x", "FROM sqlite_attach('{o}')"
# The JSON of a query, as DuckDB writes it: a function's name has no parenthesis behind it there.
SERIALIZED = duckdb.connect().execute("SELECT json_serialize_sql('SELECT * FROM sqlite_attach(''{o}'')')").fetchone()[0].replace("'", "''")
# What would leave a view or a macro of DuckDB's own on the connection, or can, and why each is refused.
STAYS = {
    f"CREATE VIEW {A_VIEW}": MAKES, f"create /* TABLE */ or -- TABLE\n replace VIEW {A_VIEW}": MAKES, f"CREATE\u00a0VIEW {A_VIEW}": MAKES, "CREATE TEMP VIEW m AS SELECT 1": MAKES,
    "CREATE RECURSIVE VIEW memory.main.m (n) AS SELECT 1": MAKES, "CREATE MACRO memory.main.lower(a) AS (SELECT max(who) FROM lite.main.x)": MAKES, "CREATE OR REPLACE FUNCTION memory.main.m(a) AS a": MAKES,
    "CREATE MACRO memory.main.m() AS TABLE SELECT 1": MAKES, f"SELECT 1; CREATE VIEW {A_VIEW}": MAKES, "CREATE VIEW memory.main.m AS SELECT ' CREATE TABLE ' AS n": MAKES, "EXPLAIN ANALYZE CREATE VIEW memory.main.m AS SELECT ' EXPLAIN SELECT ' AS n": RUNS, f"USE memory; CREATE VIEW {A_VIEW}": MAKES, f"CREATE TABLE memory.main.t (id INTEGER); CREATE VIEW {A_VIEW}": MAKES, f"EXPLAIN SELECT 1; EXPLAIN ANALYZE CREATE VIEW {A_VIEW}": RUNS, "CREATE VIEW lite.main.m AS SELECT 1 AS id": MAKES,
    f"EXPLAIN ANALYZE CREATE VIEW {A_VIEW}": RUNS, f"EXPLAIN (ANALYZE) CREATE VIEW {A_VIEW}": RUNS, f'EXPLAIN ("analyze") CREATE VIEW {A_VIEW}': RUNS, f"EXPLAIN (ANALYZE insert) CREATE VIEW {A_VIEW}": RUNS,
    f'EXPLAIN (ANALYZE ") SELECT") CREATE VIEW {A_VIEW}': RUNS, f"EXPLAIN (ANALYZE /* ) SELECT */) CREATE VIEW {A_VIEW}": RUNS, "EXPLAIN ANALYZE CREATE MACRO memory.main.m(a) AS a": RUNS, "EXPLAIN ANALYZE CREATE TABLE memory.main.t (id INTEGER)": RUNS,
    f"SELECT * {ATTACHES}": MAKES, "CALL sqlite_attach('{o}')": MAKES, "SELECT * FROM system.main.\"SQLITE_ATTACH\" /* a */ ('{o}')": MAKES, f"INSERT INTO lite.main.y (id) SELECT 1 {ATTACHES}": MAKES, f"EXPLAIN ANALYZE SELECT * {ATTACHES}": MAKES,
    f"CREATE TABLE memory.main.t AS SELECT * {ATTACHES}": MAKES, "SELECT * FROM query('FROM sqlite_attach(''{o}'')')": MAKES, "SELECT * FROM query('FROM query(''FROM sqlite_attach({o})'')')": MAKES,
    "SELECT * FROM query(\"FROM sqlite_attach('{o}')\")": MAKES, "SELECT * FROM query('FROM query(\"FROM query(FROM sqlite_ || attach())\")')": HANDS,
    """SELECT * FROM query("FROM ""query""('FROM sqlite_' || 'attach()')")""": HANDS,
    """SELECT * FROM query("FROM sqlite_attach('{o}') LIMIT 1"."0")""": MAKES, "SELECT * FROM query('FROM sqlite_' || 'attach(''{o}'')')": HANDS, "SELECT * FROM query($a$FROM sqlite_attach('{o}')$a$)": HANDS, "SELECT * FROM query(E'FROM sqlite\\x5fattach(\\'{o}\\')')": HANDS,
    "SELECT * FROM query('FROM query(''FROM sqlite_'' || ''attach({o})'')')": HANDS, "SET VARIABLE q = 'FROM sqlite' || '_attach(''{o}'')'; SELECT * FROM query(getvariable('q'))": HANDS,
    "SELECT * FROM json_execute_serialized_sql(json_serialize_sql('FROM sqlite_attach(''{o}'')'))": A_TEXT, "PRAGMA json_execute_serialized_sql(json_serialize_sql('FROM sqlite_attach(''{o}'')'))": A_TEXT,
    f"SELECT * FROM json_execute_serialized_sql('{SERIALIZED}')": A_TEXT, f"PRAGMA json_execute_serialized_sql('{SERIALIZED}')": A_TEXT, "SELECT json_serialize_plan('SELECT 1')": A_TEXT, f"SELECT {PLANS} FROM lite.main.x": A_TEXT,
    "SELECT json_serialize_plan(who) FROM lite.main.x": A_TEXT, f"INSERT INTO lite.main.y (note) SELECT {PLANS}": A_TEXT, f"EXPLAIN SELECT {PLANS}": A_TEXT, "SELECT * FROM query('SELECT \"JSON_SERIALIZE_PLAN\" (''SELECT 1'')')": A_TEXT,
    f"CREATE TABLE memory.main.own (id INTEGER, w VARCHAR DEFAULT ({PLANS}))": A_TEXT, f"CREATE TABLE memory.main.own (id INTEGER, w VARCHAR AS ({PLANS}))": A_TEXT, f"CREATE TABLE memory.main.own (id INTEGER, CHECK ({PLANS} IS NOT NULL))": A_TEXT,
    "SELECT * FROM pragma_table_info('lite.main.' || 'x')": HANDS,
    "SELECT * FROM query('SELECT id FROM ' || 'lite.main.y')": HANDS}


@KINDS
@pytest.mark.parametrize("views", ["", BENEATH], ids=["no view", "views"])
def test_nothing_is_left_behind_that_reads_what_a_later_statement_does_not_show(tmp_path, kind, views):
    """Refused in the same words whether the file has a view yet or not."""
    other = _file(tmp_path / "other.sqlite", "CREATE VIEW q AS SELECT id FROM x")
    adapter, sent = _alone(kind, _file(tmp_path / "s.sqlite", views), read_only=False), []
    for sql, why in STAYS.items():
        answer, error = _reads(adapter, sql.replace("{o}", other), sent)
        assert isinstance(error, duckdb.PermissionException) and why in str(error) and not sent, (sql, answer, error)
    with contextlib.closing(adapter._con.cursor()) as asking:
        assert asking.execute("SELECT view_name FROM duckdb_views() WHERE NOT internal AND database_name NOT IN ('lite', 'two')").fetchall() == []
        assert asking.execute("SELECT function_name FROM duckdb_functions() WHERE NOT internal").fetchall() == []


WRITES = "INSERT INTO lite.main.y (id) VALUES (9)"


@KINDS
@pytest.mark.parametrize("views", ["", BENEATH], ids=["no view", "views"])
@pytest.mark.parametrize("sql", ["BEGIN", "COMMIT", f"COMMIT; {WRITES}", f"ROLLBACK; {WRITES}", f"abort; {WRITES}", f"{WRITES}; /* a */ END", f"{WRITES}; COMMIT; BEGIN", f"{WRITES}; ROLLBACK; START TRANSACTION",
                                 f"PIVOT lite.main.y ON note USING count(*); COMMIT; {WRITES}", f"EXPLAIN ANALYZE COMMIT; {WRITES}"])
def test_a_statement_that_begins_or_ends_a_transaction_is_refused_and_writes_nothing(tmp_path, kind, views, sql):
    """The call is one: past its end a statement would be written that the call says failed."""
    file, sent = _file(tmp_path / "s.sqlite", views), []
    answer, error = _reads(_alone(kind, file, read_only=False), sql, sent)
    assert isinstance(error, duckdb.PermissionException) and ("begins or ends a transaction" in str(error) or RUNS in str(error)) and not sent, (answer, error)
    with contextlib.closing(sqlite3.connect(file)) as made:
        assert made.execute("SELECT id FROM y").fetchall() == [(1,)]


@KINDS
@pytest.mark.parametrize("how", ["ANALYZE", "ANALYSE", "(ANALYZE)", "(analyse)", "(ANALYZE true)", "(ANALYSE false)", "(FORMAT JSON, ANALYZE)", "(ANALYSE, FORMAT JSON)", '("analyze")', '("Analyze" true)', '(FORMAT JSON, "ANALYZE")'])
def test_an_explain_that_runs_what_it_explains_is_told_wherever_it_says_so(tmp_path, kind, how):
    """Each runs it to DuckDB, which makes the view."""
    with contextlib.closing(duckdb.connect()) as con:
        con.execute(f"EXPLAIN {how} CREATE VIEW m AS SELECT 1 AS n")
        assert con.execute("SELECT n FROM m").fetchall() == [(1,)]
    adapter = _alone(kind, _file(tmp_path / "s.sqlite", ""), read_only=False)
    for made in ("CREATE VIEW memory.main.m AS SELECT 1 AS n", "CREATE TABLE lite.main.analytics (id INTEGER)"):
        assert RUNS in str(_reads(adapter, f"EXPLAIN {how} {made}")[1])


@KINDS
@pytest.mark.parametrize("views", ["", BENEATH], ids=["no view", "views"])
def test_a_write_that_says_default_of_a_files_column_is_refused(tmp_path, kind, views):
    """DuckDB would work out the file's own text for it, which here plans a view that reads itself. Left out, SQLite does."""
    at, reads = ("lite.main.d", "lite.main.vv") if kind == "one" else ("two.main.d", "lite.main.vv")
    file = _file(tmp_path / "s.sqlite", views + (READS_ITSELF if views else ""))
    _alone(kind, file).close()  # which makes the other file
    _edited(file if kind == "one" else str(tmp_path / "two.sqlite"), "CREATE TABLE d (id INTEGER DEFAULT 5, note TEXT DEFAULT ("
            f"json_serialize_plan('SELECT who FROM {reads}')), \"default\" TEXT DEFAULT 'c')")
    said = "(id, note) VALUES (7, DEFAULT)"
    refused = [f"INSERT INTO {at} {said}", f"insert into {at} (id, note) values (7, /* a */ default\u00a0)", f"INSERT INTO {at} (note, id) VALUES ((DEFAULT), 7)", f"EXPLAIN INSERT INTO {at} {said}", f"EXPLAIN ANALYZE INSERT INTO {at} {said}",
               f"PREPARE p AS INSERT INTO {at} {said}", f"INSERT INTO {at} {said} ON CONFLICT DO NOTHING", f"WITH c AS (SELECT 1 AS n) INSERT INTO {at} {said}", f"SELECT 1 AS n; INSERT INTO {at} {said}",
               f"MERGE INTO {at} AS t USING (SELECT 7 AS id) AS s ON t.id = s.id WHEN NOT MATCHED THEN INSERT {said}"] + ([
                   f"USE lite; INSERT INTO d {said}", f"INSERT INTO E'\\x64' {said}"] if kind == "one" else [f"SET search_path = 'two'; INSERT INTO 'd' {said}"])
    answered = [f"""INSERT INTO {at} (id, note, "default") VALUES (1, 'default', 'DEFAULT')""", f'SELECT note, "default" FROM {at}', f'SELECT note AS default FROM {at}', f'EXPLAIN SELECT "default" AS default FROM {at}']
    outcomes = _each_in_a_process_of_its_own(kind, file, [*refused, *answered])
    assert len(outcomes) == len(refused) + len(answered), (len(outcomes), outcomes[-1])
    for sql, (how, why) in zip(refused, outcomes, strict=False):
        assert how == "StatementNotSent" and "it says DEFAULT" in why, (sql, how, why)
    assert [answer for how, answer in outcomes[len(refused):-1] if how == "answered"] == ["[(1,)]", "[('default', 'DEFAULT')]", "[('default',)]"] and outcomes[-1][0] == "answered", outcomes


# Conditions with a word before a parenthesis that is no call: the operators, `GLOB` among them, which DuckDB has a function of that name as well.
CONDITIONS = ["who GLOB ('l' || '*')", "who GLOB (lower('L') || '*')", "who GLOB (SELECT max(who) || '*' FROM {x} WHERE id = 1)", "NOT (who GLOB ('m' || '*'))", "who LIKE ('l' || '%')", "who ILIKE ('L' || '%')", "who SIMILAR TO ('l' || '.*')",
              "who IN ('li' || 'te')", "who BETWEEN ('l' || '') AND ('l' || 'z')", "who = ANY (SELECT 'li' || 'te')", "EXISTS (SELECT 1 FROM {x} WHERE id + 1 = 2) AND (id + 1 = 2)"]


@KINDS
@pytest.mark.parametrize("views", ["", BENEATH], ids=["no view", "views"])
def test_an_operator_before_a_parenthesis_is_no_call_of_a_function(tmp_path, kind, views):
    adapter, x = _alone(kind, _file(tmp_path / "s.sqlite", views)), "x" if kind == "one" else "lite.x"
    for condition in CONDITIONS:
        sql = f"SELECT id FROM {x} WHERE {condition.replace('{x}', x)}"
        decided = decide(sql, {x: {"id", "who"}}, adapter, dialect="duckdb", target="duckdb", registry=getattr(adapter, "registry", None))
        assert hasattr(decided, "target_sql"), (sql, decided)
        assert adapter.execute(decided.target_sql) == adapter.execute(sql.replace("lite.x", "lite.main.x")) == [(1,)], sql


def test_a_function_that_may_run_what_it_is_given_is_told_by_duckdbs_list(tmp_path):
    """One that gives a value too, by the same name, is given any; and so is `glob`, which is an operator too. A word of the
    grammar among them can stand before a parenthesis and be no call: of these three none does in a query a user may send."""
    adapter = _alone("one", _file(tmp_path / "s.sqlite", ""))
    sources = call_locks._sources(adapter._con)
    assert {"query", "query_table", "json_execute_serialized_sql", "json_serialize_plan", "sqlite_attach", "sqlite_query", "sqlite_scan"} <= sources.runners < sources.readers
    assert sources.runners.isdisjoint({"histogram", "repeat", "version", "glob", "range"})
    assert sources.runners & {word for word, in adapter._con.execute("SELECT keyword_name FROM duckdb_keywords()").fetchall()} == {"checkpoint", "functions", "show"}
    sources.runners = None
    assert isinstance(_reads(adapter, "SELECT 1 AS n")[1], TypeError)


@pytest.mark.parametrize("fault", [duckdb.OutOfMemoryException, RecursionError])
@pytest.mark.parametrize("views", ["", BENEATH], ids=["no view", "views"])
def test_a_statement_too_long_for_its_tree_is_sent_as_it_is_where_no_file_has_a_view(tmp_path, monkeypatch, looks, views, fault):
    adapter = _alone("several", _file(tmp_path / "s.sqlite", views))

    class Json:
        @staticmethod
        def loads(text: str, loads=json.loads):
            if '"statements"' in text:
                raise fault("said so")
            return loads(text)

    monkeypatch.setattr(call_locks, "json", Json)
    assert adapter.execute("SELECT count(*) FROM lite.main.x") == [(2,)] and looks == [not views]


@pytest.mark.parametrize("body", ["SELECT id FROM x", "SELECT strftime('%Y', made) AS y FROM x"], ids=["DuckDB plans it", "SQLite reads it whole"])
def test_a_plan_that_names_nothing_it_reads_is_no_view_that_reads_nothing_else(tmp_path, monkeypatch, body):
    adapter = _alone("one", _file(tmp_path / "s.sqlite", f"CREATE VIEW v AS {body}"))
    assert _reads(adapter, "SELECT count(*) FROM v") == ([(2,)], None)
    monkeypatch.setattr(call_locks, "_nodes", lambda plan: iter(()))
    assert _refused_for(_reads(adapter, "SELECT count(*) FROM v")[1])


# Over `a` (1 at 10, 2 at 20), `v`, which is `a`, and `b` (1 at 5, 2 at 25).
TIMED = ("CREATE TABLE a (id INTEGER, t INTEGER); INSERT INTO a VALUES (1, 10), (2, 20); CREATE TABLE b (id INTEGER, t INTEGER); "
         "INSERT INTO b VALUES (1, 5), (2, 25); CREATE VIEW v AS SELECT id, t FROM a; ")


@KINDS
@pytest.mark.parametrize(("sql", "answer"), [
    ("SELECT x.id, b.t FROM lite.main.v x ASOF JOIN lite.main.b b ON x.id = b.id AND x.t >= b.t", "[(1, 5)]"),
    ("SELECT x.id, b.t FROM (SELECT * FROM lite.main.v) x ASOF JOIN lite.main.b b ON x.id = b.id AND x.t >= b.t", "[(1, 5)]"),
    ("SELECT x.id FROM lite.main.v x ASOF JOIN lite.main.b b ON x.id <> b.id AND x.t >= b.t", "[(2,)]"),
    ("INSERT INTO lite.main.b SELECT x.id, x.t FROM (SELECT * FROM lite.main.a) x ASOF JOIN lite.main.b b ON x.id = b.id AND x.t >= b.t",
     "[(1,)]"),
    ("UPDATE lite.main.b SET t = 0 WHERE id IN (SELECT x.id FROM (SELECT * FROM lite.main.v) x ASOF JOIN lite.main.b b USING (id, t))",
     "[(1,)]")], ids=["a view", "a view, in a subquery", "a condition of inequality", "an INSERT", "an UPDATE"])
def test_an_asof_join_is_answered_where_a_file_has_a_view(tmp_path, kind, sql, answer):
    """As DuckDB answers it, though DuckDB 1.5.4 cannot plan every one with its optimiser off: each in a process of its own."""
    said, = _each_in_a_process_of_its_own(kind, _file(tmp_path / "s.sqlite", TIMED), [sql])
    assert said == ("answered", answer)


@KINDS
def test_a_view_with_a_join_to_duckdb_that_sqlite_does_not_have_is_refused(tmp_path, kind):
    file = _file(tmp_path / "s.sqlite", WITH_JOINED)
    for sql, view in (*((f"SELECT * FROM lite.main.{view}", view) for view in JOINED), ("SELECT note FROM lite.main.w", "w"),
                      ("INSERT INTO lite.main.y SELECT 3, note FROM lite.main.v", "v")):
        said, = _each_in_a_process_of_its_own(kind, file, [sql])
        assert said[0] != "answered" and f'"{view}" of a SQLite file could not be checked' in said[1], (sql, said)
    decided, = _each_in_a_process_of_its_own(kind, file, [["lite.v" if kind == "several" else "v", ["note"]]])
    assert decided == ("not approved", "")
    assert _each_in_a_process_of_its_own(kind, file, ["SELECT note FROM lite.main.fine"]) == [("answered", "[('n',)]")]


@KINDS
@pytest.mark.parametrize("sql", ["INSERT INTO lite.main.x (id) VALUES (9)", "SELECT count(*) FROM lite.main.x"])
def test_a_statement_over_files_is_not_sent_once_its_time_has_run_out(tmp_path, kind, sql):
    """In `before_send`, while nothing of DuckDB's runs that the limit could end."""
    file = _file(tmp_path / "s.sqlite", "")
    answer, error = _outcome(lambda: _alone(kind, file, read_only=False).execute_arrow(sql, 1, before_send=lambda: time.sleep(1.2)))
    assert answer is None and isinstance(error, duckdb.InterruptException) and "before its statement was sent" in str(error), (answer, error)
    with contextlib.closing(sqlite3.connect(file)) as made:
        assert made.execute("SELECT count(*) FROM x").fetchone() == (2,)


def test_a_view_is_read_of_a_file_whatever_it_is_called(tmp_path):
    """By a name mnemiq has for a schema of its own too, where such a view is made."""
    file = _file(tmp_path / "s.sqlite", "CREATE VIEW v AS SELECT id FROM x; CREATE VIEW w AS SELECT current_user AS z FROM x; ")
    adapter = FederatedAdapter([SourceSpec(id="it", kind="sqlite", target=file, catalog="not_called", schema="main")])
    assert adapter.execute("SELECT count(*) FROM not_called.main.v") == [(2,)]
    with pytest.raises(duckdb.PermissionException, match="could not be checked.*with no parenthesis"):
        adapter.execute("SELECT z FROM not_called.main.w")

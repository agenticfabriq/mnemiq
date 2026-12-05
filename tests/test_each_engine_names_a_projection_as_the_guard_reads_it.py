"""Each engine's own name for a projection with no alias, held to the name the guard reads it by.

`scope._engine_name` claims a name only for shapes measured on the engine: a name, which must be the engine's; None, a
name no reference without quotes spells, which the engine's must not be; or `_UNTOLD`, no claim, and the guard reads
no name past such a projection. Every shape below is run on DuckDB, SQLite, PostgreSQL (with a server) and Oracle
(live), as the guard sends it, and the engine's name read from the cursor's description: a claim the engine does not
bear out fails. The shapes cover each rule `_engine_name` has and the ones it declines: columns bare, qualified, quoted
and in parentheses; casts of columns and of expressions; CASE; calls of each kind, TRIM, COALESCE, aggregates, windows
and FILTER among them; literals of each type, booleans and NULL among them; field reads in each spelling; scalar
subqueries; arithmetic and comparisons. A rule covers what its shape holds too (`_inner_variants`): a CASE is run with
an ELSE of each kind and with none, a cast over each kind of operand, and each call over a column, a literal and a
call, so a name an engine takes from inside a shape (PostgreSQL names `CASE ... ELSE label END` `label`) is held as
well.
"""
from __future__ import annotations

import os
import sqlite3

import duckdb
import pytest
import sqlglot
from sqlglot import exp

from mnemiq.sql.identifiers import resolve_identifier
from mnemiq.sql.scope import _ARITHMETIC, _NAMED_CALLS, _PLAIN_NAME, _UNTOLD, _engine_name, fields_as_members
from tests.pg_server import server_dsn

ORACLE_DSN = os.environ.get("MNEMIQ_ORACLE_TEST_DSN")

COMMON = [
    "id", "t.id", '"Mixed"', "(id)", "((id))", "(t.id)", "((t.id))",
    "CAST(id AS VARCHAR(10))", "CAST((id) AS INTEGER)", "CAST(id + 1 AS INTEGER)", "CAST('1' AS INTEGER)",
    "CAST(CASE WHEN qty > 1 THEN 1 ELSE 0 END AS VARCHAR(10))", "CAST(max(qty) AS VARCHAR(10))",
    "CAST(lower(label) AS VARCHAR(10))", "CAST(NULL AS INTEGER)", "CAST(TRUE AS VARCHAR(10))",
    "CASE WHEN qty > 1 THEN 1 ELSE 0 END", "CASE qty WHEN 1 THEN 'a' END", "(CASE WHEN qty > 1 THEN 1 END)",
    "count(*)", "count(id)", "count(DISTINCT id)", "max(qty)", "min(qty)", "sum(qty)", "avg(qty)", "max(DISTINCT qty)",
    "coalesce(qty, 0)", "coalesce(label, 'x', 'y')", "nullif(qty, 0)", "lower(label)", "upper(label)", "(max(qty))",
    "trim(label)", "ltrim(label)", "rtrim(label)", "length(label)", "replace(label, 'a', 'b')", "abs(qty)",
    "round(qty)", "concat(label, 'x')", "label || 'x'", "greatest(qty, 1)",
    "row_number() OVER (ORDER BY id)", "sum(qty) OVER ()", "max(qty) OVER (PARTITION BY id)", "count(*) OVER ()",
    "current_date", "current_timestamp",
    "1", "1.5", "-1", "'x'", "'max'", "TRUE", "FALSE", "NULL", "(1)", "-qty",
    "qty + 1", "qty - 1", "id * 2", "qty / 2", "(qty + 1)", "qty > 1", "id IS NULL", "NOT (qty > 1)",
    "(SELECT max(qty) FROM t)", "(SELECT qty FROM t WHERE id = 1)",
]
EXTRA = {
    "duckdb": ["s.f", "t.s.f", "s.g.h", "(s.f)", "(s).f", "((s)).f", "(s.g).h", "(t.s).f", "{'a': 1}.a", "s['f']",
               "struct_extract(s, 'f')", "(SELECT s FROM t LIMIT 1).f", "max(qty) FILTER (WHERE qty > 1)",
               "id::VARCHAR", "TRY_CAST(id AS VARCHAR)", "substring(label, 1, 2)", "now()", "[1, 2]",
               "trim(LEADING 'x' FROM label)", "extract(year FROM current_date)", "unnest([1])", "DATE '2020-01-01'"],
    "sqlite": ["max(qty) FILTER (WHERE qty > 1)", "substr(label, 1, 2)", "ifnull(qty, 0)", "group_concat(label)",
               "total(qty)", "typeof(id)", "trim(label, 'x')", "(SELECT 1)"],
    "postgres": ['"id"', "id::text", "(id)::text", "id::int", "max(qty)::text", "count(*)::text", "lower(label)::text",
                 "CASE WHEN qty > 1 THEN 1 END::text", "1::text", "(t).id", "(t).label", "TRY_CAST(id AS TEXT)",
                 "trim(LEADING 'x' FROM label)", "max(qty) FILTER (WHERE qty > 1)", "least(qty, 1)",
                 "substring(label, 1, 2)", "position('a' IN label)", "date_trunc('day', current_date)", "now()",
                 "array[1]", "ROW(id, qty)", "(SELECT 1)", "string_agg(label, ',')", "left(label, 1)", "md5(label)",
                 "to_char(qty, '999')", "extract(year FROM current_date)", "DATE '2020-01-01'",
                 "INTERVAL '1 day'", "id::text::int"],
    "oracle": ['"ID"', "SYSDATE", "USER", "ROWNUM", "nvl(qty, 0)", "substr(label, 1, 2)", "(SELECT 1 FROM dual)",
               "trim(LEADING 'x' FROM label)", "listagg(label, ',') WITHIN GROUP (ORDER BY id)", "to_char(qty)",
               "decode(qty, 1, 'a')", "extract(year FROM current_date)", "DATE '2020-01-01'"],
}
TABLE = {
    "duckdb": ("CREATE TABLE t (id INTEGER, label VARCHAR, qty INTEGER, \"Mixed\" INTEGER, "
               "s STRUCT(f INTEGER, g STRUCT(h INTEGER)))", "INSERT INTO t VALUES (1, 'ab', 2, 3, {'f': 1, 'g': {'h': 2}})"),
    "sqlite": ("CREATE TABLE t (id INTEGER, label TEXT, qty INTEGER, \"Mixed\" INTEGER)",
               "INSERT INTO t VALUES (1, 'ab', 2, 3)"),
    "postgres": ("CREATE TEMPORARY TABLE t (id INTEGER, label TEXT, qty INTEGER, \"Mixed\" INTEGER)",
                 "INSERT INTO t VALUES (1, 'ab', 2, 3)"),
    "oracle": ("CREATE TABLE t (id INTEGER, label VARCHAR2(20), qty INTEGER, \"Mixed\" INTEGER)",
               "INSERT INTO t VALUES (1, 'ab', 2, 3)"),
}
# What a shape may hold, each with its type (a CASE's THEN must agree with its ELSE on PostgreSQL): a column bare,
# qualified and in parentheses; each measured call over a column, a literal and a call; casts over a column, a literal,
# an expression and a call; literals, NULL and arithmetic.
_HELD = [
    ("label", "text"), ("(label)", "text"), ("t.label", "text"), ("((t.label))", "text"),
    ("count(id)", "num"), ("count(*)", "num"), ("count(1)", "num"), ("count(lower(label))", "num"),
    ("max(qty)", "num"), ("max(1)", "num"), ("max(abs(qty))", "num"), ("max(label)", "text"),
    ("min(qty)", "num"), ("min(1)", "num"), ("min(abs(qty))", "num"),
    ("sum(qty)", "num"), ("sum(1)", "num"), ("sum(abs(qty))", "num"),
    ("avg(qty)", "num"), ("avg(1)", "num"), ("avg(abs(qty))", "num"),
    ("coalesce(label, 'x')", "text"), ("coalesce(NULL, 'x')", "text"), ("coalesce(lower(label), 'x')", "text"),
    ("lower(label)", "text"), ("lower('X')", "text"), ("lower(upper(label))", "text"),
    ("upper(label)", "text"), ("upper('x')", "text"), ("upper(lower(label))", "text"),
    ("CAST(label AS VARCHAR(10))", "text"), ("CAST((label) AS VARCHAR(10))", "text"),
    ("CAST('x' AS VARCHAR(10))", "text"), ("CAST(qty + 1 AS INTEGER)", "num"), ("CAST(lower(label) AS VARCHAR(10))", "text"),
    ("CAST(NULL AS VARCHAR(10))", "text"),
    ("'no'", "text"), ("1", "num"), ("(1)", "num"), ("NULL", "text"), ("qty + 1", "num"), ("-qty", "num"),
    ("trim(label)", "text"), ("(SELECT max(label) FROM t)", "text"),
]


def _inner_variants() -> list[str]:
    """Each shape over each thing it may hold: a CASE with each ELSE (one CASE deep and two), and with none; a cast over
    each operand; each measured call over a column, a literal and a call (`_HELD`)."""
    def case(held: str, kind: str, when: str = "1 = 1") -> str:
        return f"CASE WHEN {when} THEN {'0' if kind == 'num' else chr(39) + 'safe' + chr(39)} ELSE {held} END"

    shapes = []
    for held, kind in _HELD:
        shapes.append(case(held, kind))
        shapes.append(case(case(held, kind, "2 = 2"), kind))
        shapes.append(f"CAST({held} AS VARCHAR(10))")
    shapes += ["CASE WHEN 1 = 1 THEN 'safe' END", "CASE WHEN 1 = 1 THEN 'safe' ELSE CASE WHEN 2 = 2 THEN 'x' END END",
               "CASE qty WHEN 1 THEN label END", "CASE qty WHEN 1 THEN 'a' ELSE label END",
               "CAST(CASE WHEN 1 = 1 THEN 'safe' ELSE label END AS VARCHAR(10))", "(CASE WHEN 1 = 1 THEN 'a' ELSE label END)"]
    return list(dict.fromkeys(shapes))


# What each engine has `_engine_name` claim a name or None for, at least once in the shapes above: every rule held.
CLAIMED = {
    "duckdb": {exp.Column, exp.Dot, exp.Case, exp.Cast, exp.TryCast, *_NAMED_CALLS, *_ARITHMETIC},
    "sqlite": {exp.Column, exp.Case, exp.Cast, *_NAMED_CALLS, *_ARITHMETIC},
    "postgres": {exp.Column, exp.Case, exp.Cast, exp.TryCast, exp.Boolean, exp.Null, *_NAMED_CALLS, *_ARITHMETIC},
    "oracle": {exp.Column, exp.Cast, *_NAMED_CALLS, *_ARITHMETIC},
}


def _reachable(name: str, engine: str) -> bool:
    """Whether a reference without quotes spells the engine's name: a word that resolves to it as written."""
    return bool(_PLAIN_NAME.fullmatch(name)) and resolve_identifier(exp.to_identifier(name), engine) == \
        resolve_identifier(exp.to_identifier(name, quoted=True), engine)


def _check(engine: str, run) -> None:
    wrong, claimed = [], set()
    for text in COMMON + EXTRA.get(engine, []) + _inner_variants():
        tree = sqlglot.parse_one(f"SELECT {text} FROM t", read=engine)
        fields_as_members(tree, engine)  # a field read off a column, as the guard reads it
        projection = tree.expressions[0]
        claim = _engine_name(projection, engine)
        sent = tree.sql(dialect=engine)
        try:
            name = run(sent)
        except Exception as error:  # noqa: BLE001 - a shape this engine does not run is no claim it can bear out
            if claim is not _UNTOLD:
                wrong.append(f"{engine} | {text!r}: claims {claim!r}, and {sent!r} fails: {error}")
            continue
        if claim is _UNTOLD:
            continue
        node = projection
        while isinstance(node, exp.Paren):
            node = node.this
        claimed.add(type(node))
        if claim is None:
            if _reachable(name, engine):
                wrong.append(f"{engine} | {text!r}: claims a name no reference spells, and the engine names it {name!r}")
        elif resolve_identifier(exp.to_identifier(name, quoted=True), engine) != claim:
            wrong.append(f"{engine} | {text!r}: claims {claim!r}, and the engine names it {name!r}")
    missing = CLAIMED[engine] - claimed
    assert not missing, f"{engine}: no shape held for {sorted(cls.__name__ for cls in missing)}"
    assert not wrong, "\n".join(wrong)


def test_duckdb_names_each_projection_as_the_guard_reads_it():
    con = duckdb.connect()
    for statement in TABLE["duckdb"]:
        con.execute(statement)
    _check("duckdb", lambda sql: con.execute(sql).description[0][0])


def test_sqlite_names_each_projection_as_the_guard_reads_it():
    con = sqlite3.connect(":memory:")
    for statement in TABLE["sqlite"]:
        con.execute(statement)
    _check("sqlite", lambda sql: con.execute(sql).description[0][0])


def test_postgresql_names_each_projection_as_the_guard_reads_it():
    psycopg = pytest.importorskip("psycopg")
    con = psycopg.connect(server_dsn(), autocommit=True)
    try:
        con.execute("SET search_path TO pg_temp")
        for statement in TABLE["postgres"]:
            con.execute(statement)
        _check("postgres", lambda sql: con.execute(sql).description[0].name)
    finally:
        con.close()


@pytest.mark.integration
@pytest.mark.skipif(not ORACLE_DSN, reason="set MNEMIQ_ORACLE_TEST_DSN to run against Oracle")
def test_oracle_names_each_projection_as_the_guard_reads_it():
    oracledb = pytest.importorskip("oracledb")
    con = oracledb.connect(user=os.environ.get("MNEMIQ_ORACLE_TEST_USER", "appuser"),
                           password=os.environ.get("MNEMIQ_ORACLE_TEST_PASSWORD", "apppw"), dsn=ORACLE_DSN)
    cursor = con.cursor()
    try:
        cursor.execute("BEGIN EXECUTE IMMEDIATE 'DROP TABLE t'; EXCEPTION WHEN OTHERS THEN NULL; END;")
        for statement in TABLE["oracle"]:
            cursor.execute(statement)

        def run(sql):
            cursor.execute(sql)
            return cursor.description[0][0]

        _check("oracle", run)
    finally:
        cursor.execute("BEGIN EXECUTE IMMEDIATE 'DROP TABLE t'; EXCEPTION WHEN OTHERS THEN NULL; END;")
        con.close()


def test_the_ci_job_with_a_postgresql_server_runs_this_module():
    from pathlib import Path

    workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "postgres-keys.yml"
    runs = [line.split() for line in workflow.read_text().splitlines() if line.lstrip().startswith("- run:")]
    step = [words for words in runs if "pytest" in words and "tests/test_pg_declared_keys.py" in words]
    assert len(step) == 1 and f"tests/{Path(__file__).name}" in step[0], step

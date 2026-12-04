"""A checked request compiles to one SQL per dialect. Each case in `compile_cases.json` is held to its SQL in each
dialect, and, where it reads no clock, its rows on SQLite and DuckDB (and on PostgreSQL in the `postgres-keys` job) are
the rows of a reference query written by hand. The cases marked `verity` are the ones Verity's compiler takes too."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import duckdb
import pytest
import sqlglot

from mnemiq.contract import Column
from mnemiq.metrics.compile import UnsupportedDialect, compile_request
from mnemiq.metrics.offer import build_offer
from mnemiq.metrics.request import CheckedRequest, MetricRequest, check_request
from tests.metrics.conftest import EVERYONE, Values, metric, packet, snapshot

CASES = json.loads((Path(__file__).parent / "compile_cases.json").read_text())
DIALECTS = ("duckdb", "sqlite", "postgres", "oracle")

BATCHES = [(1, "B1"), (2, "B2")]
LOTS = [(10, 1, "L-10", 100, "2026-10-01"), (11, 1, "L-11", 50, "2026-10-03"), (12, 2, "L-12", 70, "2026-10-08")]
STATIONS = [(1, "S1"), (2, "S2"), (3, "검사대3")]
INSPECTIONS = [  # inspection_id, lot_id, station_id, grade_code, inspected_on, inspector
    (1, 10, 1, "G0", "2026-10-01", "a"), (2, 10, 1, "G1", "2026-10-01", "a"), (3, 10, 2, "G0", "2026-10-02", "b"),
    (4, 11, 2, "G2", "2026-10-05", "b"), (5, 11, 3, "G0", "2026-10-05", "c"), (6, 12, 3, "G1", "2026-10-08", "c"),
    (7, 12, None, "G1", "2026-10-09", "d"), (8, 12, 1, "G0", "2026-10-11", "a"),
]
DDL = {  # (columns, date-typed where the engine has dates)
    "batch": "batch_id INTEGER, batch_code VARCHAR",
    "lot": "lot_id INTEGER, batch_id INTEGER, lot_code VARCHAR, qty INTEGER, made_on {date}",
    "station": "station_id INTEGER, station_name VARCHAR",
    "inspection": "inspection_id INTEGER, lot_id INTEGER, station_id INTEGER, grade_code VARCHAR, "
                  "inspected_on {date}, inspector VARCHAR",
}
ROWS = {"batch": BATCHES, "lot": LOTS, "station": STATIONS, "inspection": INSPECTIONS}


def _load(con, date_type: str, placeholder: str = "?") -> None:
    for table, columns in DDL.items():
        con.execute(f"CREATE TABLE {table} ({columns.format(date=date_type)})")
        for row in ROWS[table]:
            con.execute(f"INSERT INTO {table} VALUES ({', '.join([placeholder] * len(row))})", row)


def _duckdb():
    con = duckdb.connect()
    _load(con, "DATE")
    return con


def _sqlite():
    con = sqlite3.connect(":memory:")
    _load(con, "TEXT")
    return con


def _checked(request: dict, **snap) -> CheckedRequest:
    s = snapshot(**snap)
    checked = check_request(MetricRequest(**request), build_offer(packet(s), s, EVERYONE, Values()))
    assert isinstance(checked, CheckedRequest), checked
    return checked


def _compiled(case: dict, dialect: str) -> str:
    return compile_request(_checked(case["request"]), snapshot().columns, dialect)


def _same(sql: str, dialect: str) -> str:
    return sqlglot.transpile(sql, read=dialect, write=dialect)[0]


def _rows(cursor_rows) -> list[tuple]:
    def cell(value):
        if isinstance(value, (float, Decimal)):
            return round(float(value), 6)
        if isinstance(value, date):
            return value.isoformat()[:10]
        if isinstance(value, str) and len(value) >= 10 and value[4] == "-" and value[7] == "-":
            return value[:10]
        return value
    return sorted((tuple(cell(v) for v in row) for row in cursor_rows), key=repr)


@pytest.mark.parametrize("dialect", DIALECTS)
@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_each_case_compiles_to_its_sql_in_each_dialect(case, dialect):
    assert _same(_compiled(case, dialect), dialect) == _same(case["sql"][dialect], dialect)


@pytest.mark.parametrize("case", [c for c in CASES if not c.get("relative")], ids=lambda c: c["name"])
def test_each_case_runs_on_sqlite_and_duckdb(case):
    expected = _rows(_duckdb().execute(case["reference"]).fetchall())
    assert expected, "setup: the reference returns rows"
    assert _rows(_duckdb().execute(_compiled(case, "duckdb")).fetchall()) == expected
    assert _rows(_sqlite().execute(_compiled(case, "sqlite")).fetchall()) == expected


@pytest.mark.parametrize("case", [c for c in CASES if not c.get("relative")], ids=lambda c: c["name"])
def test_postgres_runs_each_case(case):
    import psycopg

    from tests.pg_server import server_dsn

    dsn = server_dsn()
    schema = f"metrics_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(dsn, autocommit=True) as con:
        con.execute(f"CREATE SCHEMA {schema}")
        try:
            con.execute(f"SET search_path TO {schema}")
            _load(con, "DATE", placeholder="%s")
            got = _rows(con.execute(_compiled(case, "postgres")).fetchall())
        finally:
            con.execute(f"DROP SCHEMA {schema} CASCADE")
    assert got == _rows(_duckdb().execute(case["reference"]).fetchall())


def test_the_same_request_gives_the_same_sql_twice():
    case = CASES[0]
    assert all(_compiled(case, d) == _compiled(case, d) for d in DIALECTS)


def test_an_unsupported_dialect_is_refused():
    with pytest.raises(UnsupportedDialect):
        compile_request(_checked(CASES[0]["request"]), snapshot().columns, "mysql")


def test_a_null_key_drops_its_row_as_verity_does():
    # Inspection 7 has no station. A plain (inner) join, as Verity's renderer writes it, drops it once the station is
    # asked for: the counts by station sum to 7 of 8. Whether both products move to LEFT JOIN is raised in Verity's
    # plan, so a change is made in both at once.
    sql = compile_request(_checked({"metrics": ["inspection_count"], "by": [{"dimension": "station"}]}),
                          snapshot().columns, "duckdb")
    assert sum(n for _, n in _duckdb().execute(sql).fetchall()) == 7
    assert _duckdb().execute("SELECT COUNT(*) FROM inspection").fetchone()[0] == 8


# --- Review Focus ------------------------------------------------------------------------------------------------


def test_a_quoted_value_is_one_literal():
    hostile = ["O'Brien", "x'; DROP TABLE lot; --"]
    sql = compile_request(_checked({"metrics": ["inspection_count"],
                                    "filters": [{"dimension": "lot_code", "op": "in", "values": hostile}]}),
                          snapshot().columns, "duckdb")
    literals = [lit.this for lit in sqlglot.parse_one(sql, read="duckdb").find_all(sqlglot.exp.Literal) if lit.is_string]
    assert sorted(literals) == sorted(hostile)
    con = _duckdb()
    assert con.execute(sql).fetchone()[0] == 0 and con.execute("SELECT COUNT(*) FROM lot").fetchone()[0] == 3


def test_a_korean_value_reaches_the_sql():
    request = {"metrics": ["inspection_count"], "filters": [{"dimension": "station", "op": "=", "values": ["검사대3"]}]}
    for dialect, con in (("duckdb", _duckdb()), ("sqlite", _sqlite())):
        sql = compile_request(_checked(request), snapshot().columns, dialect)
        assert "검사대3" in sql and con.execute(sql).fetchone()[0] == 2


@pytest.mark.parametrize("grain, expected", [
    ("day", "2026-10-11"), ("week", "2026-10-05"), ("month", "2026-10-01"), ("quarter", "2026-10-01"),
    ("year", "2026-01-01"),
])
def test_each_grain_in_each_dialect(grain, expected):
    # Inspection 8 is on Sunday 2026-10-11: its week starts on Monday 2026-10-05, as Oracle's IW and ISO weeks do.
    request = {"metrics": ["inspection_count"], "by": [{"dimension": "inspected_on", "grain": grain}],
               "filters": [{"dimension": "lot_code", "op": "=", "values": ["L-12"]}],
               "window": {"start": "2026-10-11", "end": "2026-10-11"}}
    for dialect, con in (("duckdb", _duckdb()), ("sqlite", _sqlite())):
        rows = _rows(con.execute(compile_request(_checked(request), snapshot().columns, dialect)).fetchall())
        assert rows == [(expected, 1)], (dialect, rows)
    oracle = compile_request(_checked(request), snapshot().columns, "oracle")
    assert {"day": "'DD'", "week": "'IW'", "month": "'MM'", "quarter": "'Q'", "year": "'YYYY'"}[grain] in oracle
    assert f"DATE_TRUNC('{grain.upper()}'" in compile_request(_checked(request), snapshot().columns, "postgres")


@pytest.mark.parametrize("window, expected", [("this_week", 1), ("last_week", 1), ("today", 1), ("yesterday", 0)])
def test_a_relative_window_reads_current_date(window, expected):
    request = {"metrics": ["inspection_count"], "window": {"relative": window}}
    sqls = {d: compile_request(_checked(request), snapshot().columns, d) for d in DIALECTS}
    assert "CURRENT_DATE" in sqls["duckdb"] and "CURRENT_DATE" in sqls["postgres"] and "CURRENT_DATE" in sqls["oracle"]
    assert "'now'" in sqls["sqlite"]
    for dialect, con, today in (("duckdb", duckdb.connect(), "SELECT CURRENT_DATE"),
                                ("sqlite", sqlite3.connect(":memory:"), "SELECT date('now')")):
        day = date.fromisoformat(str(con.execute(today).fetchone()[0])[:10])
        # One row today, one a week ago, one long ago: each window holds exactly the rows its period does.
        con.execute(f"CREATE TABLE inspection (inspection_id INTEGER, station_id INTEGER, grade_code VARCHAR, "
                    f"inspected_on {'DATE' if dialect == 'duckdb' else 'TEXT'})")
        for i, when in enumerate((day, day - timedelta(days=7), day - timedelta(days=400))):
            con.execute("INSERT INTO inspection VALUES (?, 1, 'G0', ?)", (i, when.isoformat()))
        assert con.execute(sqls[dialect]).fetchone()[0] == expected, (dialect, window)


def test_a_window_on_a_date_a_timestamp_and_iso_text_column():
    # Two rows on the day, one just after: a one-day window holds two, whatever the time column's type.
    con = duckdb.connect()
    con.execute("CREATE TABLE reading (d DATE, ts TIMESTAMP, txt VARCHAR)")
    for d, ts, txt in (("2026-10-05", "2026-10-05 00:00:00", "2026-10-05"),
                       ("2026-10-05", "2026-10-05 23:30:00", "2026-10-05 23:30:00"),
                       ("2026-10-06", "2026-10-06 00:00:00", "2026-10-06")):
        con.execute("INSERT INTO reading VALUES (?, ?, ?)", (d, ts, txt))
    columns = [Column(id="reading.d", object_id="reading", name="d", data_type="DATE"),
               Column(id="reading.ts", object_id="reading", name="ts", data_type="TIMESTAMP"),
               Column(id="reading.txt", object_id="reading", name="txt", data_type="VARCHAR")]
    for time_column in ("d", "ts", "txt"):
        snap = snapshot(metrics=[metric("readings", source="reading", time_dimension=time_column,
                                        compatible_dimensions=[])], certified=(), columns=columns, dimensions=[])
        checked = check_request(MetricRequest(metrics=["readings"], window={"start": "2026-10-05", "end": "2026-10-05"},
                                              by=[{"dimension": time_column, "grain": "day"}]),
                                build_offer(packet(snap), snap, EVERYONE, Values()))
        rows = _rows(con.execute(compile_request(checked, columns, "duckdb")).fetchall())
        assert rows == [("2026-10-05", 2)], (time_column, rows)


def test_oracle_reads_a_date_by_an_explicit_format():
    # A bare CAST('2026-10-05' AS DATE) reads by the session's NLS_DATE_FORMAT, which by default is not ISO.
    sql = compile_request(_checked({"metrics": ["inspection_count"], "window": {"end": "2026-10-05"}}),
                          snapshot().columns, "oracle")
    assert "TO_DATE('2026-10-06', 'YYYY-MM-DD')" in sql and "CAST('2026" not in sql


# --- final review (Codex): an expression with a subquery is declined, never requalified ----------------------------


def test_an_expression_with_a_subquery_is_declined():
    from mnemiq.metrics.compile import UnsupportedExpression

    first_only = metric("first_only", filter="inspection_id = (SELECT inspection_id FROM inspection "
                                             "ORDER BY inspection_id LIMIT 1)", compatible_dimensions=[])
    checked = _checked({"metrics": ["first_only"]}, metrics=[first_only], certified=())
    with pytest.raises(UnsupportedExpression):
        compile_request(checked, snapshot().columns, "duckdb")


def test_a_numeric_value_that_is_not_a_plain_number_stays_a_string():
    from mnemiq.contract.semantic import Dimension

    snap_dims = [Dimension(id="station_no", label="Station", source="inspection", expr="station_id")]
    request = {"metrics": ["inspection_count"],
               "filters": [{"dimension": "station_no", "op": "in", "values": ["nan", "inf", "1_000", "3"]}]}
    checked = _checked(request, metrics=[metric("inspection_count", compatible_dimensions=["station_no"])],
                       dimensions=snap_dims, certified=())
    sql = compile_request(checked, snapshot().columns, "duckdb")
    literals = {(lit.this, lit.is_string) for lit in sqlglot.parse_one(sql, read="duckdb").find_all(sqlglot.exp.Literal)}
    assert {("nan", True), ("inf", True), ("1_000", True), ("3", False)} <= literals


def test_ties_under_a_limit_are_broken_by_the_breakdown():
    sql = _compiled({"request": {"metrics": ["inspection_count"], "by": [{"dimension": "station"}],
                                 "order": {"metric": "inspection_count", "direction": "desc"}, "limit": 2}}, "duckdb")
    assert sql.endswith("ORDER BY inspection_count DESC, t1.station_name LIMIT 2") or "ORDER BY inspection_count DESC, station" in sql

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


# --- on PostgreSQL a name past ASCII is written as a server folding ASCII alone reads it ------------------------------

# The plant's compiled SQL on the other engines, as main compiles it: unchanged, byte for byte.
_UMLAUT_SQL = {
    "duckdb": "SELECT t1.label AS station, t0.Geprüft_am AS Geprüft_am, COUNT(*) AS checks FROM prüfung AS t0 JOIN "
              "stätte AS t1 ON t0.Stätte_id = t1.stätte_id WHERE t0.Geprüft_am >= CAST('2026-10-01' AS DATE) AND "
              "t0.Geprüft_am < CAST('2026-11-01' AS DATE) GROUP BY t1.label, t0.Geprüft_am",
    "sqlite": "SELECT t1.label AS station, t0.Geprüft_am AS Geprüft_am, COUNT(*) AS checks FROM prüfung AS t0 JOIN "
              "stätte AS t1 ON t0.Stätte_id = t1.stätte_id WHERE t0.Geprüft_am >= '2026-10-01' AND "
              "t0.Geprüft_am < '2026-11-01' GROUP BY t1.label, t0.Geprüft_am",
    "oracle": "SELECT t1.label AS station, t0.Geprüft_am AS Geprüft_am, COUNT(*) AS checks FROM prüfung t0 JOIN "
              "stätte t1 ON t0.Stätte_id = t1.stätte_id WHERE t0.Geprüft_am >= TO_DATE('2026-10-01', 'YYYY-MM-DD') "
              "AND t0.Geprüft_am < TO_DATE('2026-11-01', 'YYYY-MM-DD') GROUP BY t1.label, t0.Geprüft_am",
}


def _umlaut_plant(base="prüfung", other="stätte", time="geprüft_am", key="stätte_id", label="label", *,
                  spelled=("Geprüft_am", "Stätte_id"), twin=None):
    """Checks at stations, every stored name holding a character past ASCII, and the metric spelling its time column
    and join key with an ASCII capital, which the offer matches to the stored names in any case; `twin`, a table more,
    granted, like the base table but for its spelling."""
    from mnemiq.authz.grants import GrantSet
    from mnemiq.contract.semantic import Dimension, Relationship

    tables = [base, other] + ([twin] if twin else [])
    columns = [Column(id=f"{t}.{c}", object_id=t, name=c, data_type=kind) for t, c, kind in (
        *[(t, n, k) for t in [base] + ([twin] if twin else []) for n, k in ((time, "date"), (key, "integer"))],
        (other, key, "integer"), (other, label, "text"))]
    snap = snapshot(metrics=[metric("checks", source=base, time_dimension=spelled[0],
                                    compatible_dimensions=["station"])], certified=(), columns=columns,
                    dimensions=[Dimension(id="station", label="Station", source=other, expr=label)],
                    relationships=[Relationship(id="check_station", from_=base, to=other, cardinality="many_to_one",
                                                join_keys=[{"left": spelled[1], "right": key}])])
    grants = GrantSet(frozenset(tables))
    request = MetricRequest(metrics=["checks"], window={"start": "2026-10-01", "end": "2026-10-31"},
                            by=[{"dimension": "station"}, {"dimension": spelled[0]}])
    checked = check_request(request, build_offer(packet(snap), snap, grants, Values()))
    assert isinstance(checked, CheckedRequest), checked
    return snap, grants, checked


def _decided_for_postgresql(sql, snap, grants, *, ascii_only: bool):
    """`sql` decided for PostgreSQL as a server folding ASCII alone reads it (UTF8), or one whose fold is not known."""
    from mnemiq.generate.plan_query import decide_with_snapshot
    from mnemiq.sql.identifiers import postgres_folds_ascii_only

    with postgres_folds_ascii_only(ascii_only):
        return decide_with_snapshot(sql, snapshot=snap, grants=grants, dialect="postgres", target="postgres")


@pytest.mark.parametrize("dialect", ["duckdb", "sqlite", "oracle"])
def test_another_engine_compiles_a_name_past_ascii_as_before(dialect):
    snap, _, checked = _umlaut_plant()
    assert compile_request(checked, snap.columns, dialect) == _UMLAUT_SQL[dialect]


def test_postgresql_writes_a_name_past_ascii_quoted_as_a_server_folding_ascii_alone_reads_it():
    """Each name holding a character past ASCII quoted as UTF8 reads it bare (the metric's `Geprüft_am` as geprüft_am),
    the label, of ASCII alone, as before: so it binds as the bare name did on UTF8, and a server whose fold is not known
    decides the metric rather than refusing the bare names."""
    from mnemiq.sql.verdict import Approved

    snap, grants, checked = _umlaut_plant()
    sql = compile_request(checked, snap.columns, "postgres")
    names = {(i.name, bool(i.quoted)) for i in sqlglot.parse_one(sql, read="postgres").find_all(sqlglot.exp.Identifier)}
    assert {("prüfung", True), ("stätte", True), ("stätte_id", True), ("geprüft_am", True), ("label", False)} <= names
    assert not {name for name, quoted in names if not quoted and any(c > "\x7f" for c in name)}, sql
    for ascii_only in (True, False):
        verdict = _decided_for_postgresql(sql, snap, grants, ascii_only=ascii_only)
        assert isinstance(verdict, Approved), (ascii_only, verdict)


@pytest.mark.parametrize("ascii_only", [True, False])
def test_postgresql_keeps_a_table_part_with_an_ascii_capital_as_main_writes_it(ascii_only):
    """A stored table `Prüfung` is held to the name it is written as: its quoted fold `"prüfung"` would name a twin the
    metric's source is not, read where main refuses. Written bare, as main writes it, and refused, a twin granted or
    not, as main refuses it on UTF8; refused as not known where the server's fold is not known."""
    from mnemiq.sql.verdict import Refusal, RefusalCode

    for twin in (None, "prüfung"):
        snap, grants, checked = _umlaut_plant(base="Prüfung", twin=twin)
        sql = compile_request(checked, snap.columns, "postgres")
        assert " FROM Prüfung AS t0 " in sql, sql
        verdict = _decided_for_postgresql(sql, snap, grants, ascii_only=ascii_only)
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_TABLE, (twin, verdict)


def test_oracle_decides_a_metric_spelling_its_columns_in_lower_case_as_main():
    """Oracle stores PRÜFUNG and GEPRÜFT_AM; the metric spells the time column and the key in lower case, which Oracle
    folds to the stored names: approved, as on main."""
    from mnemiq.generate.plan_query import decide_with_snapshot
    from mnemiq.sql.verdict import Approved

    snap, grants, checked = _umlaut_plant(base="PRÜFUNG", other="STÄTTE", time="GEPRÜFT_AM", key="STÄTTE_ID",
                                          label="LABEL", spelled=("geprüft_am", "stätte_id"))
    sql = compile_request(checked, snap.columns, "oracle")
    assert '"' not in sql, sql
    verdict = decide_with_snapshot(sql, snapshot=snap, grants=grants, dialect="oracle", target="oracle")
    assert isinstance(verdict, Approved), verdict


@pytest.mark.parametrize("engine", ["duckdb", "sqlite"])
def test_a_metric_over_names_past_ascii_reads_the_rows_it_names(engine):
    snap, _, checked = _umlaut_plant()
    con = duckdb.connect() if engine == "duckdb" else sqlite3.connect(":memory:")
    date_type = "DATE" if engine == "duckdb" else "TEXT"
    con.execute(f"CREATE TABLE prüfung (stätte_id INTEGER, geprüft_am {date_type})")
    con.execute("CREATE TABLE stätte (stätte_id INTEGER, label VARCHAR)")
    for row in ((1, "2026-10-02"), (1, "2026-10-02"), (2, "2026-10-05"), (2, "2026-11-01")):
        con.execute("INSERT INTO prüfung VALUES (?, ?)", row)
    for row in ((1, "A"), (2, "B")):
        con.execute("INSERT INTO stätte VALUES (?, ?)", row)
    rows = _rows(con.execute(compile_request(checked, snap.columns, engine)).fetchall())
    assert rows == [("A", "2026-10-02", 2), ("B", "2026-10-05", 1)], rows


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_stored_name_of_ascii_alone_is_written_as_before(dialect):
    """`Sales$History`, a name PostgreSQL reads unquoted as one word and folds to sales$history: only a part holding a
    character past ASCII is quoted, so it stays the node sqlglot reads it as, and is decided as it was. On PostgreSQL
    that is a refusal (the stored mixed-case table is written another way than listed), never an approval."""
    from mnemiq.authz.grants import GrantSet
    from mnemiq.generate.plan_query import decide_with_snapshot
    from mnemiq.sql.verdict import Refusal, RefusalCode

    columns = [Column(id="Sales$History.id", object_id="Sales$History", name="id", data_type="integer"),
               Column(id="Sales$History.sold_on", object_id="Sales$History", name="sold_on", data_type="date")]
    snap = snapshot(metrics=[metric("sales", source="Sales$History", time_dimension="sold_on",
                                    compatible_dimensions=[])], certified=(), columns=columns, dimensions=[],
                    relationships=[])
    grants = GrantSet(frozenset({"Sales$History"}))
    checked = check_request(MetricRequest(metrics=["sales"]), build_offer(packet(snap), snap, grants, Values()))
    sql = compile_request(checked, columns, dialect)
    [table] = sqlglot.parse_one(sql, read=dialect).find_all(sqlglot.exp.Table)
    assert (table.name, bool(table.this.quoted)) == ("Sales$History", False), sql
    if dialect == "postgres":
        verdict = decide_with_snapshot(sql, snapshot=snap, grants=grants, dialect="postgres", target="postgres")
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_TABLE, verdict




# --- a name sqlglot already quotes is written as main writes it; an expression's names as a UTF8 server reads them --

def _named_plant(*, time="geprüft_am", stored_time=None, key="stätte_id", dimension="station", expression="label",
                 by_expression=None, metric_id="checks", measure="COUNT(*)", metric_filter=None, base=(), other=(),
                 filters=(), order=False):
    """A metric over `prüfung` by a dimension of `stätte` (`expression`), joined on `key`, by its time column as the
    metric spells it (`time`; stored as `stored_time`), in October 2026: `base` and `other` each table's columns more,
    as (name, type); `by_expression`, where given, a second dimension of `stätte` with no expression of its own, so its
    id is the column it reads (`Dimension.expression`); `filters`, values of the first dimension the request keeps."""
    from mnemiq.authz.grants import GrantSet
    from mnemiq.contract.semantic import Dimension, Relationship

    tables = {"prüfung": [(stored_time or time, "date"), (key, "integer"), *base],
              "stätte": [(key, "integer"), ("label", "text"), *other]}
    columns = [Column(id=f"{t}.{n}", object_id=t, name=n, data_type=k) for t, cols in tables.items() for n, k in cols]
    dimensions = [Dimension(id=dimension, label="D", source="stätte", expr=expression)]
    if by_expression is not None:
        dimensions.append(Dimension(id=by_expression, label="E", source="stätte"))
    snap = snapshot(metrics=[metric(metric_id, source="prüfung", expr=measure, time_dimension=time,
                                    compatible_dimensions=[d.id for d in dimensions],
                                    **({"filter": metric_filter} if metric_filter else {}))],
                    certified=(), columns=columns, dimensions=dimensions,
                    relationships=[Relationship(id="r", from_="prüfung", to="stätte", cardinality="many_to_one",
                                                join_keys=[{"left": key, "right": key}])])
    grants = GrantSet(frozenset(tables))
    request = MetricRequest(
        metrics=[metric_id], window={"start": "2026-10-01", "end": "2026-10-31"},
        by=[{"dimension": d.id} for d in dimensions] + [{"dimension": time}],
        filters=[{"dimension": dimension, "op": "in", "values": list(filters)}] if filters else [],
        order={"metric": metric_id, "direction": "desc"} if order else None)
    checked = check_request(request, build_offer(packet(snap), snap, grants, Values()))
    assert isinstance(checked, CheckedRequest), checked
    return snap, grants, checked


NAMED_PLANTS = {
    # Names sqlglot's builders quote as spelled, since each starts past ASCII: written as main writes them.
    "time column Übersicht_ID": dict(time="Übersicht_ID"),
    "time column Übersicht_ID beside a granted twin Übersicht_id": dict(time="Übersicht_ID",
                                                                       base=(("Übersicht_id", "date"),)),
    "join key Ärea_ID": dict(key="Ärea_ID"),
    "output names Énergie_Art and Ümsatz_N": dict(dimension="Énergie_Art", metric_id="Ümsatz_N", order=True),
    "stored ärea_datum spelled ärea_Datum": dict(time="ärea_Datum", stored_time="ärea_datum"),
    # Names in the dimension's, the measure's and the metric filter's expressions, which sqlglot writes as parsed.
    "expressions past ASCII": dict(expression="stätte_name", by_expression="région", measure="SUM(beträge)",
                                   metric_filter="größe > 0", filters=("A", "B"),
                                   base=(("beträge", "numeric"), ("größe", "integer")),
                                   other=(("stätte_name", "text"), ("région", "text"))),
    "expressions with an ASCII capital": dict(expression="Stätte_name", measure="SUM(Beträge)",
                                              metric_filter="Größe > 0", filters=("A",),
                                              base=(("beträge", "numeric"), ("größe", "integer")),
                                              other=(("stätte_name", "text"),)),
    "an expression with a capital past ASCII": dict(expression="ÄREA", other=(("Ärea", "text"),)),
    "expressions quoted": dict(expression='"Stätte_Name"', measure='SUM("Beträge")', filters=("A",),
                               base=(("Beträge", "numeric"),), other=(("Stätte_Name", "text"),)),
    # A collation's name in an expression, which the server folds as any name: bare past ASCII, and quoted.
    "a collation past ASCII in a dimension and a metric filter": dict(
        expression="stätte_name COLLATE Äc", metric_filter="région COLLATE ÄC < 'b'", filters=("A",),
        base=(("région", "text"),), other=(("stätte_name", "text"),)),
    "collations quoted": dict(expression='stätte_name COLLATE "Äc"', metric_filter='région COLLATE "C" < \'b\'',
                              base=(("région", "text"),), other=(("stätte_name", "text"),)),
    # A collation named with its schema, as a column of the base table is named: qualified with the table's alias as
    # main qualifies it, its part past ASCII quoted as UTF8 reads it.
    "a qualified collation named as a column, ASCII": dict(metric_filter="région COLLATE public.label < 'b'",
                                                          base=(("région", "text"), ("label", "text"))),
    "a qualified collation named as a column, past ASCII": dict(metric_filter="région COLLATE public.région < 'b'",
                                                               base=(("région", "text"),)),
}
# The plants whose text PostgreSQL cannot run as main writes it: a collation qualified with a table's alias, which
# PostgreSQL reads as a schema.
_NOT_RUN = {"a qualified collation named as a column, ASCII", "a qualified collation named as a column, past ASCII"}
# Each plant as main compiles it in each dialect, and main's decision of its PostgreSQL text (read as UTF8 reads it),
# from main's own output.
NAMED_MAIN = json.loads((Path(__file__).parent / "compile_names_main.json").read_text(encoding="utf-8"))


def _as_utf8_reads(sql: str) -> str:
    """`sql`, as main compiled it for PostgreSQL, with each name it writes bare that holds a character past ASCII quoted
    as a server folding ASCII alone (UTF8) reads the bare name: its ASCII letters folded; a collation's name too, which
    sqlglot holds as a word where it is bare. A name main quoted, and one of ASCII alone, as main wrote it."""
    from mnemiq.sql.identifiers import ascii_lower

    tree = sqlglot.parse_one(sql, read="postgres")
    bare = [node for node in tree.find_all(sqlglot.exp.Identifier, sqlglot.exp.Var)
            if (not node.args.get("quoted") if isinstance(node, sqlglot.exp.Identifier)
                else isinstance(node.parent, sqlglot.exp.Collate) and node.arg_key == "expression")]
    for name in bare:
        if any(c > "\x7f" for c in name.name):
            name.replace(sqlglot.exp.to_identifier(ascii_lower(name.name), quoted=True))
    return tree.sql(dialect="postgres")


@pytest.mark.parametrize("dialect", ["duckdb", "sqlite", "oracle"])
@pytest.mark.parametrize("case", NAMED_PLANTS)
def test_another_engine_compiles_each_name_as_main(case, dialect):
    snap, _, checked = _named_plant(**NAMED_PLANTS[case])
    assert compile_request(checked, snap.columns, dialect) == NAMED_MAIN[case][dialect]


@pytest.mark.parametrize("case", NAMED_PLANTS)
def test_postgresql_quotes_only_a_name_main_wrote_bare_past_ascii_as_utf8_reads_it(case):
    """A name sqlglot's builders already quote (`"Übersicht_ID"`, `"Ärea_ID"`, `"Énergie_Art"`, `"ärea_Datum"`), and one
    quoted in an expression, is written as main writes it; a name main writes bare holding a character past ASCII, an
    expression's (`t1.stätte_name`, `SUM(t0.Beträge)`, `ÄREA`) as well as a stored one, is quoted as UTF8 reads it
    bare; every other character of the statement is main's."""
    snap, _, checked = _named_plant(**NAMED_PLANTS[case])
    assert compile_request(checked, snap.columns, "postgres") == _as_utf8_reads(NAMED_MAIN[case]["postgres"])


@pytest.mark.parametrize("ascii_only", [True, False])
@pytest.mark.parametrize("case", NAMED_PLANTS)
def test_postgresql_decides_each_metric_as_main_decided_it_on_utf8(case, ascii_only):
    """As main decided it on UTF8, whether the server folds ASCII alone or its fold is not known: every name past ASCII
    the compiler writes is quoted, so none waits on the server's fold."""
    snap, grants, checked = _named_plant(**NAMED_PLANTS[case])
    verdict = _decided_for_postgresql(compile_request(checked, snap.columns, "postgres"), snap, grants,
                                      ascii_only=ascii_only)
    assert [type(verdict).__name__, getattr(verdict, "code", None)] == NAMED_MAIN[case]["decided"], verdict


# Every name the plants store, and a twin of several differing in the case of one letter, each with values of its own:
# a statement that reads the twin reads other rows.
_NAMED_TABLES = {
    "prüfung": ('"Übersicht_ID" date, "Übersicht_id" date, geprüft_am date, stätte_id int, "Ärea_ID" int, '
                'beträge numeric, "Beträge" numeric, größe int, "Größe" int, région text',
                ["('2026-10-02', '2026-10-20', '2026-10-03', 1, 1, 10, 1000, 1, -1, 'B')",
                 "('2026-10-05', '2026-10-21', '2026-10-06', 2, 2, 20, 2000, 1, -1, 'a')"]),
    "stätte": ('stätte_id int, "Ärea_ID" int, label text, stätte_name text, "Stätte_name" text, "Stätte_Name" text, '
               'région text, "Ärea" text, ärea text',
               ["(1, 1, 'L1', 'A', 'X1', 'A', 'R1', 'Ä1', 'ä1')", "(2, 2, 'L2', 'B', 'X2', 'C', 'R2', 'Ä2', 'ä2')"]),
}
# LATIN1 locales under which PostgreSQL folds a letter past ASCII; C, which folds none, where the server has none.
_LATIN1_LOCALES = ("de_DE.iso88591", "de_DE.ISO-8859-1", "en_US.iso88591", "en_US.ISO-8859-1", "C")
# Two collations differing in the case of a letter past ASCII: "Äc" sorts by C ('B' < 'b'), "äc" by the first of these
# locales the database takes ('b' < 'B' under each but C), so a bare Äc read as äc keeps other rows.
_COLLATION_LOCALES = {"UTF8": ("en_US.utf8", "C.utf8", "C"), "LATIN1": _LATIN1_LOCALES}


@pytest.fixture(scope="module")
def named_databases():
    """A UTF8 and a LATIN1 database on the server MNEMIQ_TEST_PG_KEYS_DSN names, each holding `_NAMED_TABLES` and the
    collations `"Äc"` and `"äc"` (`_COLLATION_LOCALES`)."""
    import psycopg

    from tests.pg_server import server_dsn

    dsn = server_dsn()
    made = {}
    with psycopg.connect(dsn, autocommit=True) as con:
        try:
            for encoding, locales in (("UTF8", ("C",)), ("LATIN1", _LATIN1_LOCALES)):
                name = f"metrics_{encoding.lower()}_{uuid.uuid4().hex[:10]}"
                for locale in locales:
                    try:
                        con.execute(f"CREATE DATABASE {name} ENCODING '{encoding}' LC_COLLATE '{locale}' "
                                    f"LC_CTYPE '{locale}' TEMPLATE template0")
                        break
                    except psycopg.Error:
                        continue
                made[encoding] = name
                with psycopg.connect(dsn, dbname=name, autocommit=True, client_encoding="UTF8") as db:
                    for table, (columns, rows) in _NAMED_TABLES.items():
                        db.execute(f'CREATE TABLE "{table}" ({columns})')
                        db.execute(f'INSERT INTO "{table}" VALUES {", ".join(rows)}')
                    db.execute('CREATE COLLATION "Äc" (locale = \'C\')')
                    for collation_locale in _COLLATION_LOCALES[encoding]:
                        try:
                            db.execute(f'CREATE COLLATION "äc" (locale = \'{collation_locale}\')')
                            break
                        except psycopg.Error:
                            continue
            yield dsn, made
        finally:
            for name in made.values():
                con.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")


@pytest.mark.parametrize("encoding", ["UTF8", "LATIN1"])
@pytest.mark.parametrize("case", [case for case in NAMED_PLANTS
                                  if NAMED_MAIN[case]["decided"][0] == "Approved" and case not in _NOT_RUN])
def test_postgresql_reads_the_rows_main_read_on_utf8(named_databases, case, encoding):
    """Each metric main approved on UTF8 reads, on UTF8 and on LATIN1, the rows main's text read on UTF8: a quoted name
    reads as written on every server, so neither a twin nor the server's fold decides what it reads."""
    import psycopg

    dsn, made = named_databases

    def rows(database, sql):
        with psycopg.connect(dsn, dbname=database, client_encoding="UTF8") as con:
            return _rows(con.execute(sql).fetchall())

    expected = rows(made["UTF8"], NAMED_MAIN[case]["postgres"])
    assert expected, "setup: main's text reads rows"
    snap, _, checked = _named_plant(**NAMED_PLANTS[case])
    assert rows(made[encoding], compile_request(checked, snap.columns, "postgres")) == expected


def test_postgresql_qualifies_a_qualified_collation_as_main_and_quotes_its_part_past_ascii():
    """A collation named with its schema is qualified with the table's alias, as main qualifies it (`t0.dé`), so it is
    decided as main decides it; on PostgreSQL its part past ASCII is quoted as UTF8 reads it (`t0."dé"`), so where the
    server's fold is not known it is decided too: refused, with the code main gives it on UTF8 (no such column).
    Every other engine's text is main's."""
    from mnemiq.sql.verdict import Refusal, RefusalCode

    snap, grants, checked = _named_plant(metric_filter="région COLLATE public.dé < 'b'", base=(("région", "text"),))
    sql = compile_request(checked, snap.columns, "postgres")
    assert "WHERE (t0.\"région\" COLLATE t0.\"dé\" < 'b')" in sql, sql
    for ascii_only in (True, False):
        verdict = _decided_for_postgresql(sql, snap, grants, ascii_only=ascii_only)
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict
    for dialect in ("duckdb", "sqlite", "oracle"):
        assert "COLLATE t0.dé" in compile_request(checked, snap.columns, dialect)

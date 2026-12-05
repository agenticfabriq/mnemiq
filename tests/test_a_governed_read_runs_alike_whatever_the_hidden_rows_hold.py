"""A statement reading a row-filtered table runs alike whatever the rows the filter hides hold: on PostgreSQL, and on
DuckDB in memory, over an attached PostgreSQL, over an attached SQLite file, and in a federation of the two.

The caller's own condition must never run on a row the filter removes: one that fails only on such a row would answer,
by failing or not, whether that row exists and what it holds. Decided under a row filter of each shape a filter takes
-- a plain comparison, an IN, EXISTS, NOT IN or NOT EXISTS subquery, one over a join, a function, `= ANY (ARRAY(...))`,
a scalar subquery, an OR with a subquery -- each statement below, read or write, reads the filtered table through the
policy's derived table, under a condition that fails only on a value the hidden rows hold: a cast, a cheap one, `chr`,
`substring`, a date parse, a correlated subquery over a cast. Each has the same outcome, returns the same rows and
leaves the same rows, every hidden row unchanged, whether the hidden rows hold a value it fails on, one it does not,
or there are none; with a few hidden rows, a few hundred, and two thousand, since which rows an engine reads first
depends on its plan, and its plan on the table's size. A filtered UPDATE of the table read is keyed on PostgreSQL and
refused on DuckDB. In the federation the filtered table and the filter's own tables are PostgreSQL's, the table the
writes change and the table a filter joins are the SQLite file's.

The DuckDB cases in memory and over SQLite always run. The PostgreSQL cases, and DuckDB's over an attached PostgreSQL
and in the federation, run on the server MNEMIQ_TEST_PG_KEYS_DSN names -- in temporary tables, one session for each
state of the hidden rows, or in a schema or a database of its own for each state, dropped after -- and without it
skip, or fail where MNEMIQ_TEST_PG_KEYS_REQUIRED is 1 (`tests/pg_server.py`).
"""

from __future__ import annotations

import functools
import re
import sqlite3
import uuid

import duckdb
import pytest

from mnemiq.authz.grants import GrantSet
from mnemiq.sql.decide import decide
from mnemiq.sql.decide_write import decide_write
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.verdict import Approved, ApprovedWrite, Refusal, RefusalCode
from tests.pg_server import server_dsn

COLUMNS = {"claim": "id INT PRIMARY KEY, region VARCHAR, amount VARCHAR, note VARCHAR",
           "sink": "id INT PRIMARY KEY, note VARCHAR", "entitlement": "id INT, who VARCHAR",
           "grantee": "who VARCHAR, active BOOLEAN", "grant_row": "cid INT, who VARCHAR"}
SCHEMA = {"claim": {"id", "region", "amount", "note"}, "sink": {"id", "note"}, "entitlement": {"id", "who"},
          "grantee": {"who", "active"}, "grant_row": {"cid", "who"}}
VISIBLE = ("claim", "sink")  # the filters read the rest; the caller may not
# In the federation, the source each table is attached from.
FEDERATED = {"claim": "pg", "entitlement": "pg", "grant_row": "pg", "sink": "lite", "grantee": "lite"}
REGISTRY = {"pg": "public", "lite": "main"}

FILTERS = [
    "region = 'west'",
    "id IN (SELECT e.id FROM entitlement e WHERE e.who = 'r')",
    "EXISTS (SELECT 1 FROM entitlement e WHERE e.who = 'r' AND region = 'west')",
    "id NOT IN (SELECT e.id FROM entitlement e WHERE e.who = 'x')",
    "NOT EXISTS (SELECT 1 FROM grant_row g WHERE g.cid = id AND g.who = 'x')",
    "id IN (SELECT e.id FROM entitlement e JOIN grantee g ON g.who = e.who WHERE g.active)",
    "lower(region) = 'west'",
    "id = ANY (ARRAY(SELECT e.id FROM entitlement e WHERE e.who = 'r'))",
    "region = (SELECT max('west') FROM entitlement e WHERE e.who = 'r')",
    "region = 'west' OR id IN (SELECT e.id FROM entitlement e WHERE e.who = 'nobody')",
]
# Each fails only on a value of a hidden row: row 1's note, or an amount that is no number.
ONE = "CASE WHEN claim.note = 'ROW1-NOTE' THEN {bad} ELSE {good} END"
COMMON = [
    "CAST(claim.amount AS INTEGER) > 0",
    "CAST(claim.amount AS INTEGER) IS NOT NULL",
    "chr(" + ONE.format(bad="-1", good="65") + ") <> ''",
    "(SELECT count(*) FROM sink s2 WHERE s2.id = CAST(claim.amount AS INTEGER)) >= 0",
]
CONDITIONS = {
    "postgres": COMMON + ["to_timestamp(" + ONE.format(bad="'x'", good="'2020'") + ", 'YYYY') IS NOT NULL",
                          "substring(claim.note, 1, " + ONE.format(bad="-1", good="1") + ") <> ''"],
    "duckdb": COMMON + ["strptime(" + ONE.format(bad="'x'", good="'2020'") + ", '%Y') IS NOT NULL",
                        "substring(claim.note, " + ONE.format(bad="-9223372036854775808", good="1") + ", 2) <> ''"],
}
READS = [
    "SELECT claim.id FROM claim WHERE {c}",
    "SELECT claim.id FROM claim JOIN sink s ON s.id = claim.id AND {c}",
    "SELECT s.id FROM sink s WHERE s.id IN (SELECT claim.id FROM claim WHERE {c})",
    "SELECT s.id FROM sink s WHERE EXISTS (SELECT 1 FROM claim WHERE claim.id = s.id AND {c})",
    "SELECT s.id, (SELECT count(*) FROM claim WHERE {c}) AS n FROM sink s",
    "SELECT count(*) FILTER (WHERE {c}) AS n FROM claim",
    "SELECT s.id FROM sink s CROSS JOIN LATERAL (SELECT claim.id FROM claim WHERE claim.id = s.id AND {c}) AS l",
    "SELECT s.id, claim.id AS cid FROM sink s LEFT JOIN claim ON claim.id = s.id WHERE {c} OR s.id = 1",
]
WRITES = [
    "INSERT INTO sink (id, note) SELECT claim.id + 100, claim.note FROM claim WHERE {c}",
    "UPDATE sink SET note = 'Y' WHERE sink.id IN (SELECT claim.id FROM claim WHERE {c})",
    "DELETE FROM sink WHERE EXISTS (SELECT 1 FROM claim WHERE claim.id = sink.id AND {c})",
]
# The table written, read again in a subquery: keyed to the rows its filter admits on PostgreSQL, the read the
# policy's derived table; refused on DuckDB, which keys no filtered UPDATE or DELETE.
KEYED = "UPDATE claim SET note = 'Y' WHERE id IN (SELECT k.id FROM claim k WHERE {k})"
# Hidden rows: a few, a few hundred, two thousand.
SIZES = (3, 120, 2000)
ENGINES = ("postgres", "duckdb", "duckdb over postgresql", "duckdb over sqlite", "duckdb federation")
VISIBLE_ROW = (2, "west", "10", "ROW2-NOTE")
STATES = ("failing", "passing", "absent")


def _hidden(state: str, size: int) -> list[tuple]:
    if state == "failing":
        return [(1, "east", "hidden", "ROW1-NOTE")] + [(i, "east", f"hidden_{i}", "H-NOTE") for i in range(3, 3 + size)]
    if state == "passing":
        return [(1, "east", "20", "ALT-NOTE")] + [(i, "east", "20", "H-NOTE") for i in range(3, 3 + size)]
    return []


def _rows(state: str, size: int) -> dict[str, list[tuple]]:
    """Each table's rows in `state`: the policy's own tables are alike in every state, naming every hidden id under
    another grantee."""
    granted = [(i, "r" if i == 2 else "x") for i in range(1, size + 3)]
    return {"claim": [VISIBLE_ROW] + _hidden(state, size), "sink": [(1, "S1"), (2, "S2"), (10, "S10"), (20, "S20")],
            "entitlement": granted, "grant_row": granted, "grantee": [("r", True), ("x", False)]}


def _fill(execute, executemany, state: str, size: int, tables=COLUMNS, prefix: str = "", made: str = "CREATE TABLE",
          marker: str = "?") -> None:
    rows = _rows(state, size)
    for table in tables:
        execute(f"{made} {prefix}{table} ({COLUMNS[table]})")
        width = len(rows[table][0])
        executemany(f"INSERT INTO {prefix}{table} VALUES ({', '.join([marker] * width)})", rows[table])


def _federated(text: str) -> str:
    """`text` with each table it names written with the source the federation attaches it from."""
    return re.sub(r"\b(FROM|JOIN|INTO|UPDATE)\s+(claim|sink|entitlement|grantee|grant_row)\b",
                  lambda m: f"{m.group(1)} {FEDERATED[m.group(2)]}.{m.group(2)}", text)


@functools.cache
def _verdict(sql: str, row_filter: str, dialect: str, federated: bool):
    if federated:
        keyed = {f"{FEDERATED[t]}.{t}": set(c) for t, c in SCHEMA.items()}
        policy = AccessPolicy(row_filters={"pg.claim": _federated(row_filter)}, policy_schema=keyed)
        visible = {f"{FEDERATED[t]}.{t}": set(SCHEMA[t]) for t in VISIBLE}
        registry = REGISTRY
    else:
        policy = AccessPolicy(row_filters={"claim": row_filter}, policy_schema={t: set(c) for t, c in SCHEMA.items()})
        visible = {t: set(SCHEMA[t]) for t in VISIBLE}
        registry = None
    if sql.startswith("SELECT"):
        return decide(sql, visible, dialect=dialect, target=dialect, policy=policy, registry=registry)
    return decide_write(sql, visible, GrantSet(frozenset(visible), writable=frozenset(visible)), policy=policy,
                        dialect=dialect, target=dialect, writes_enabled=True, registry=registry)


# The visible rows a statement leaves; beside them, whether every hidden row is still there, unchanged by it.
_LEFT = ("SELECT * FROM {sink} ORDER BY id", "SELECT * FROM {claim} WHERE id = 2")
_HIDDEN = "SELECT count(*) FROM {claim} WHERE id <> 2"
_UNCHANGED = "SELECT count(*) FROM {claim} WHERE id <> 2 AND note IS DISTINCT FROM 'Y'"


class _PostgreSQL:
    engine, dialect, federated = "postgres", "postgres", False

    def __init__(self, size: int, tmp_path):
        import psycopg

        self.error = psycopg.Error
        self.cons = {}
        dsn = server_dsn()
        for state in STATES:
            con = psycopg.connect(dsn, autocommit=True)
            self.cons[state] = con
            with con.cursor() as cursor:
                _fill(con.execute, cursor.executemany, state, size, made="CREATE TEMPORARY TABLE", marker="%s")
            for table in COLUMNS:
                con.execute(f"ANALYZE {table}")

    def outcome(self, state: str, sql: str):
        con = self.cons[state]
        names = {"claim": "claim", "sink": "sink"}
        with con.transaction(force_rollback=True):
            before = con.execute(_HIDDEN.format(**names)).fetchone()[0]
            try:
                with con.transaction():
                    cursor = con.execute(sql)
                    answer = ("ok", sorted(map(repr, cursor.fetchall())) if cursor.description else cursor.rowcount)
            except self.error as exc:  # compared like the rows
                answer = ("error", type(exc).__name__)
            unchanged = con.execute(_UNCHANGED.format(**names)).fetchone()[0] == before
            left = tuple(con.execute(q.format(**names)).fetchall() for q in _LEFT) + (unchanged,)
        return answer, left

    def close(self):
        for con in self.cons.values():
            con.close()


class _DuckDB:
    """DuckDB in memory, over an attached PostgreSQL (each state's tables in a schema of their own there), over an
    attached SQLite file, or in a federation of an attached PostgreSQL (a database of its own for each state) and an
    attached SQLite file."""

    dialect = "duckdb"

    def __init__(self, engine: str, size: int, tmp_path):
        self.engine, self.federated = engine, engine == "duckdb federation"
        self.cons, self.schemas, self.databases, self.admin = {}, [], [], None
        run = uuid.uuid4().hex[:10]
        if engine in ("duckdb over postgresql", "duckdb federation"):
            import psycopg
            from psycopg.conninfo import make_conninfo

            dsn = server_dsn()
            self.admin = psycopg.connect(dsn, autocommit=True)
        if engine != "duckdb":
            from mnemiq.duckdb_extensions import load_extension
        for state in STATES:
            con = duckdb.connect()
            self.cons[state] = con
            if engine == "duckdb":
                _fill(con.execute, con.executemany, state, size)
                continue
            if engine == "duckdb over postgresql":
                schema = f"fence_{run}_{state}"
                self.schemas.append(schema)
                self.admin.execute(f"CREATE SCHEMA {schema}")
                with self.admin.cursor() as cursor:
                    _fill(self.admin.execute, cursor.executemany, state, size, prefix=f"{schema}.", marker="%s")
                for table in COLUMNS:
                    self.admin.execute(f"ANALYZE {schema}.{table}")
                load_extension(con, "postgres", local_only=False)
                con.execute("ATTACH '{}' AS source (TYPE postgres)".format(dsn.replace("'", "''")))
                con.execute(f"USE source.{schema}")
                continue
            lite = str(tmp_path / f"{run}_{state}.db")
            tables = [t for t in COLUMNS if not self.federated or FEDERATED[t] == "lite"]
            with sqlite3.connect(lite) as file:
                _fill(file.execute, file.executemany, state, size, tables=tables)
            file.close()
            load_extension(con, "sqlite", local_only=False)
            con.execute("ATTACH '{}' AS lite (TYPE sqlite)".format(lite.replace("'", "''")))
            if not self.federated:
                con.execute("USE lite")
                continue
            database = f"fence_{run}_{state}"
            self.databases.append(database)
            self.admin.execute(f"CREATE DATABASE {database}")
            with psycopg.connect(make_conninfo(dsn, dbname=database), autocommit=True) as pg:
                tables = [t for t in COLUMNS if FEDERATED[t] == "pg"]
                with pg.cursor() as cursor:
                    _fill(pg.execute, cursor.executemany, state, size, tables=tables, marker="%s")
                for table in tables:
                    pg.execute(f"ANALYZE {table}")
            load_extension(con, "postgres", local_only=False)
            con.execute("ATTACH '{}' AS pg (TYPE postgres)".format(
                make_conninfo(dsn, dbname=database).replace("'", "''")))

    def outcome(self, state: str, sql: str):
        con = self.cons[state]
        names = ({"claim": "pg.claim", "sink": "lite.sink"} if self.federated else {"claim": "claim", "sink": "sink"})
        con.begin()
        try:
            before = con.execute(_HIDDEN.format(**names)).fetchone()[0]
            try:
                answer = ("ok", sorted(map(repr, con.execute(sql).fetchall())))
            except duckdb.Error as exc:  # compared like the rows
                answer = ("error", type(exc).__name__)
                con.rollback()
                con.begin()
            unchanged = con.execute(_UNCHANGED.format(**names)).fetchone()[0] == before
            left = tuple(con.execute(q.format(**names)).fetchall() for q in _LEFT) + (unchanged,)
        finally:
            con.rollback()
        return answer, left

    def close(self):
        for con in self.cons.values():
            con.close()
        if self.admin is not None:
            for schema in self.schemas:
                self.admin.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
            for database in self.databases:
                self.admin.execute(f"DROP DATABASE IF EXISTS {database}")
            self.admin.close()


@pytest.fixture(scope="module", params=[(engine, size) for engine in ENGINES for size in SIZES],
                ids=lambda param: f"{param[0]}, {param[1]} hidden rows")
def database(request, tmp_path_factory):
    """The three states of the hidden rows on one engine, filled for this many hidden rows."""
    engine, size = request.param
    tmp_path = tmp_path_factory.mktemp("states")
    db = None
    try:
        db = _PostgreSQL(size, tmp_path) if engine == "postgres" else _DuckDB(engine, size, tmp_path)
        yield db
    finally:
        if db is not None:
            db.close()


@pytest.mark.parametrize("row_filter", FILTERS)
@pytest.mark.parametrize("statement", READS + WRITES + [KEYED])
def test_a_governed_read_runs_alike_whatever_the_hidden_rows_hold(database, statement, row_filter):
    differing = []
    for condition in CONDITIONS[database.dialect]:
        sql = statement.format(c=condition, k=condition.replace("claim.", "k."))
        if database.federated:
            sql = _federated(sql)
        verdict = _verdict(sql, row_filter, database.dialect, database.federated)
        if statement == KEYED and database.dialect == "duckdb":
            assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.POLICY_TARGET_UNSUPPORTED, verdict
            continue
        assert isinstance(verdict, (Approved, ApprovedWrite)), (sql, verdict)
        runs = {state: database.outcome(state, verdict.target_sql) for state in STATES}
        if len({repr(run) for run in runs.values()}) > 1:
            differing.append((condition, {state: run for state, run in runs.items()}))
    assert not differing, "\n".join(f"{condition}: {runs}" for condition, runs in differing)


def test_the_ci_job_with_a_postgresql_server_runs_this_module():
    """The step that runs the declared-key tests with the server and the switch (which that module checks it sets) runs
    this module too, so its PostgreSQL cases run in CI and cannot pass by skipping."""
    from pathlib import Path

    workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "postgres-keys.yml"
    runs = [line.split() for line in workflow.read_text().splitlines() if line.lstrip().startswith("- run:")]
    step = [words for words in runs if "pytest" in words and "tests/test_pg_declared_keys.py" in words]
    assert len(step) == 1 and f"tests/{Path(__file__).name}" in step[0], step

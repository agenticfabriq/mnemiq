"""The guard's tables of where each engine reads a bare name, held to what each engine reads.

A name no FROM nearer than a SELECT has may be that SELECT's output alias, or on DuckDB a derived source's row, and a
column of a query further out: which one the engine reads depends on the engine, on the clause the name sits in and
on how deep below that SELECT it sits (`tests/name_readings.py` builds one statement for each). Each statement is run
on each engine three ways, as written, with the alias renamed and with the name written `o.k`, and the guard's reading
of it (`scope._alias_read`) must not contradict the engine's: where the engine reads the alias the guard reads it or
cannot tell, and where the engine reads the enclosing column the guard does not read the alias.

Each statement is decided, too, and what is sent must hold on the engine:
- on a current snapshot it returns what the statement as written returns;
- with `o.k` left out of the grant it is approved only where the engine does not read `o.k`;
- where a table nearer than `o` has come to have a column `k` the snapshot does not list, it does not read that column
  (the cells `_apart_where_t_gains` names excepted, for `t`);
- where the snapshot does not list `o.k` and `o` has one, it returns the same whatever `o.k` holds (the cells
  `_apart_where_o_k_is_unlisted` names excepted);
- where the snapshot lists `k` on a nearer table that does not have it, and the guard reads the name from that table,
  it is the engine's error.

DuckDB and SQLite run in process; PostgreSQL on the server MNEMIQ_TEST_PG_KEYS_DSN names (`tests/pg_server.py`);
Oracle where MNEMIQ_ORACLE_TEST_DSN is set (integration).
"""
from __future__ import annotations

import os
import sqlite3

import duckdb
import pytest
import sqlglot
from sqlglot import exp

from mnemiq.sql.decide import decide
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.scope import KnownColumns, _alias_read, column_tables
from mnemiq.sql.verdict import Approved
from tests.name_readings import SCHEMA, cells, reading, render, setup, supported
from tests.pg_server import server_dsn

ORACLE_DSN = os.environ.get("MNEMIQ_ORACLE_TEST_DSN")


class _Engine:
    """Tables `o`, `t` and `u` (`name_readings.setup`), made anew for each state, and a runner returning sorted rows
    or the error."""

    def __init__(self, name: str):
        self.name = name
        if name == "duckdb":
            self.con = duckdb.connect()
        elif name == "sqlite":
            self.con = sqlite3.connect(":memory:")
        elif name == "postgres":
            psycopg = pytest.importorskip("psycopg")
            self.con = psycopg.connect(server_dsn(), autocommit=True)
            self.con.execute("SET search_path TO pg_temp")
        else:
            self._connect_oracle()
        self.state = "none"

    def _connect_oracle(self):
        oracledb = pytest.importorskip("oracledb")
        self.con = oracledb.connect(user=os.environ.get("MNEMIQ_ORACLE_TEST_USER", "appuser"),
                                    password=os.environ.get("MNEMIQ_ORACLE_TEST_PASSWORD", "apppw"), dsn=ORACLE_DSN)

    def execute(self, sql: str):
        if self.name == "oracle":
            cursor = self.con.cursor()
            cursor.execute(sql)
            return cursor
        return self.con.execute(sql)

    def fill(self, gain: str | None, outer: int | None = 100):
        if self.state == (gain, outer):
            return
        for table in ("o", "t", "u"):
            try:
                self.execute(f"DROP TABLE {table}" + (" PURGE" if self.name == "oracle" else ""))
            except Exception:  # noqa: BLE001 -- not there yet
                if self.name == "postgres":
                    pass
        for statement in setup(self.name, gain, outer):
            self.execute(statement.replace("CREATE TABLE", "CREATE TEMPORARY TABLE")
                         if self.name == "postgres" else statement)
        self.state = (gain, outer)

    def run(self, sql: str):
        try:
            return sorted(map(str, self.execute(sql).fetchall()))
        except Exception as exc:  # noqa: BLE001 -- the engine's error is an answer
            if self.name == "oracle" and ("DPY-4011" in str(exc) or "DPY-1001" in str(exc)):
                # Oracle ends the session on some statements it cannot run; its tables outlive it.
                self._connect_oracle()
            return exc

    def close(self):
        try:
            for table in ("o", "t", "u"):
                try:
                    self.execute(f"DROP TABLE {table}" + (" PURGE" if self.name == "oracle" else ""))
                except Exception:  # noqa: BLE001
                    pass
        finally:
            self.con.close()


def _keyed(engine: str, schema: dict[str, set[str]]) -> dict[str, set[str]]:
    up = engine == "oracle"
    return {(t.upper() if up else t): {(c.upper() if up else c) for c in cols} for t, cols in schema.items()}


def _decide(engine: str, sql: str, schema: dict[str, set[str]], visible: dict[str, set[str]] | None = None):
    stored = _keyed(engine, schema)
    return decide(sql.upper() if engine == "oracle" else sql, _keyed(engine, visible or schema), dialect=engine,
                  target=engine, policy=AccessPolicy(policy_schema=stored))


def _reference(tree: exp.Expression) -> exp.Column:
    found = [column for column in tree.find_all(exp.Column) if column.name.lower() == "k" and not column.table]
    assert len(found) == 1, tree.sql()
    return found[0]


def _the_alias_reading(cell, engine: str) -> bool | None:
    """The guard's reading of the cell's name as the output alias of the SELECT that has it."""
    tree = sqlglot.parse_one(render(cell, engine), read=engine)
    column = _reference(tree)
    select = next(s for s in tree.find_all(exp.Select)
                  if any(isinstance(p, exp.Alias) and p.alias.lower() == "k" for p in s.selects))
    node, probe = column, column.parent
    while probe is not None and probe is not select:
        if isinstance(probe, exp.Query):
            node = probe
        probe = probe.parent
    return _alias_read(node, select, column, engine)


def _binding(engine: str, sql: str, schema: dict[str, set[str]]):
    tree = sqlglot.parse_one(sql.upper() if engine == "oracle" else sql, read=engine)
    columns = KnownColumns(_keyed(engine, schema))
    columns.complete = frozenset(columns)
    bound = column_tables(tree, engine, columns) or {}
    found = [column for column in tree.find_all(exp.Column) if column.name.lower() == "k" and not column.table]
    return bound.get(id(found[0])) if len(found) == 1 else None


def _apart_where_t_gains(cell) -> bool:
    """The cells the check of a column `t` has gained leaves out: each at level 0 that is no derived row."""
    return cell.level == 0 and not cell.row


def _apart_where_o_k_is_unlisted(cell, seen: str) -> bool:
    """The cells the check of an `o.k` the snapshot does not list leaves out: each at level 0 that is no derived row
    and whose reading (`name_readings.reading`) is `outer`."""
    return cell.level == 0 and not cell.row and seen == "outer"


def _check(engine_name: str):
    engine = _Engine(engine_name)
    wrong: list[str] = []
    try:
        for cell in cells():
            if not supported(cell, engine_name):
                continue
            label = f"{engine_name} | {cell.clause} | {cell.shape} | over {cell.over}"
            engine.fill(None)
            seen = reading(engine.run, cell, engine_name)
            sql = render(cell, engine_name)
            written = engine.run(sql)
            if not cell.row:
                guard = _the_alias_reading(cell, engine_name)
                if (seen == "alias" and guard is False) or (seen == "outer" and guard is True):
                    wrong.append(f"{label}: the engine reads {seen}, the guard's table says {guard}")
                if guard is None and not cell.shape.startswith("an aggregate"):
                    wrong.append(f"{label}: the guard cannot tell where nothing should keep it from telling")
            # A current snapshot: what is sent returns what the statement as written does.
            fresh = _decide(engine_name, sql, SCHEMA)
            if isinstance(fresh, Approved):
                sent = engine.run(fresh.target_sql)
                if not (sent == written or (isinstance(sent, Exception) and isinstance(written, Exception))):
                    wrong.append(f"{label}: sent {fresh.target_sql!r} returns {sent}, as written {written}")
            # o.k left out of the grant: never approved where the engine reads it.
            hidden = _decide(engine_name, sql, SCHEMA, {**SCHEMA, "o": {"id"}})
            if isinstance(hidden, Approved) and seen == "outer":
                wrong.append(f"{label}: approved without o.k, which the engine reads")
            # A nearer table that has gained `k`: what is sent does not read it.
            for gain in ("t", "u"):
                if not isinstance(fresh, Approved):
                    break
                engine.fill(None)
                before = engine.run(fresh.target_sql)
                engine.fill(gain)
                after = engine.run(fresh.target_sql)
                apart = gain == "t" and _apart_where_t_gains(cell)
                if after != before and not isinstance(after, Exception) and not apart:
                    wrong.append(f"{label}: {gain} gained k and {fresh.target_sql!r} reads it ({before} -> {after})")
            # A snapshot that does not list `o.k`, which `o` has: what is sent does not read it.
            unlisted = _decide(engine_name, sql, {**SCHEMA, "o": {"id"}})
            if isinstance(unlisted, Approved) and not _apart_where_o_k_is_unlisted(cell, seen):
                held = []
                for outer in (100, -100, None):  # o.k holding one value, another, or no o.k at all
                    engine.fill(None, outer)
                    got = engine.run(unlisted.target_sql)
                    held.append("error" if isinstance(got, Exception) else got)
                if len({repr(value) for value in held}) > 1:
                    wrong.append(f"{label}: {unlisted.target_sql!r} reads o.k, which the snapshot does not list "
                                 f"({held})")
            # A snapshot listing `k` on a nearer table that has none: read from it, the engine's error.
            engine.fill(None)
            for stale in ("t", "u"):
                schema = {**SCHEMA, stale: SCHEMA[stale] | {"k"}}
                if str(_binding(engine_name, sql, schema) or "").lower() != stale:
                    continue
                verdict = _decide(engine_name, sql, schema)
                if isinstance(verdict, Approved) and not isinstance(engine.run(verdict.target_sql), Exception):
                    wrong.append(f"{label}: k read from {stale}, which lacks it, and {verdict.target_sql!r} runs")
    finally:
        engine.close()
    assert not wrong, "\n".join(wrong)


@pytest.mark.parametrize("engine", ["duckdb", "sqlite"])
def test_the_guard_reads_a_name_where_the_engine_does_in_process(engine):
    _check(engine)


def test_the_guard_reads_a_name_where_postgresql_does():
    pytest.importorskip("psycopg")
    server_dsn()  # skips, or fails where the switch requires the server
    _check("postgres")


@pytest.mark.integration
@pytest.mark.skipif(not ORACLE_DSN, reason="set MNEMIQ_ORACLE_TEST_DSN to run against Oracle")
def test_the_guard_reads_a_name_where_oracle_does():
    _check("oracle")


def test_the_ci_job_with_a_postgresql_server_runs_this_module():
    from pathlib import Path

    workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "postgres-keys.yml"
    runs = [line.split() for line in workflow.read_text().splitlines() if line.lstrip().startswith("- run:")]
    step = [words for words in runs if "pytest" in words and "tests/test_pg_declared_keys.py" in words]
    assert len(step) == 1 and f"tests/{Path(__file__).name}" in step[0], step

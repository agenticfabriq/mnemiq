"""A qualified star is bound to the source its qualifier names wherever its own query reads it, not only as a
projection: `COUNT(c.*)` counts the rows of `c` (measured on DuckDB 1.5 and PostgreSQL 16: no column's value
changes the count, a row whose every column is NULL included). The star rules still decide what any other
star reads: a whole row read as a value (`row_to_json(c.*)`, `CAST(c.* AS TEXT)`, `count(DISTINCT c.*)`) is
refused whatever the policy.

`claim.secret` is the protected column; `other` is granted.
"""
from __future__ import annotations

import duckdb
import pytest

from mnemiq.sql.decide import decide
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.verdict import Approved, Refusal, RefusalCode
from tests.stored_names import as_stored, keyed

FULL = {"claim": {"id", "secret"}, "other": {"id", "note", "secret"}}
TABLES = tuple(FULL)
VARIANTS = ["none", "hidden", "denied", "masked"]
COUNTED = [
    "SELECT o.id, COUNT(c.*) FROM other o LEFT JOIN claim c ON c.id = o.id GROUP BY o.id",
    "SELECT COUNT(c.*) FROM claim c",
    "SELECT o.id FROM other o LEFT JOIN claim c ON c.id = o.id GROUP BY o.id HAVING COUNT(c.*) > 0",
]
WHOLE_ROWS = [
    "SELECT row_to_json(c.*) FROM claim c",
    "SELECT o.id FROM other o JOIN claim c ON c.id = o.id WHERE CAST(c.* AS TEXT) LIKE '%S1%'",
    "SELECT count(DISTINCT c.*) FROM claim c",
]


def _decide(sql, engine, variant):
    visible = {name: set(columns) for name, columns in FULL.items()}
    kinds = {}
    if variant == "hidden":
        visible["claim"].discard("secret")
    elif variant in ("denied", "masked"):
        kinds[variant] = {("CLAIM" if engine == "oracle" else "claim", "secret")}
    return decide(as_stored(sql, engine, *TABLES), keyed(visible, engine, *TABLES), dialect=engine, target=engine,
                  policy=AccessPolicy(**kinds, policy_schema=keyed(FULL, engine, *TABLES)))


@pytest.fixture
def con():
    con = duckdb.connect()
    con.execute("CREATE TABLE claim (id INT, secret VARCHAR); INSERT INTO claim VALUES (1, 'S1'), (NULL, NULL)")
    con.execute("CREATE TABLE other (id INT, note VARCHAR, secret VARCHAR); "
                "INSERT INTO other VALUES (1, 'N', 'O'), (2, 'N', 'O')")
    return con


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
@pytest.mark.parametrize("sql", COUNTED)
def test_a_counted_qualified_star_is_bound_to_its_table_and_approved(con, sql, engine, variant):
    verdict = _decide(sql, engine, variant)
    assert isinstance(verdict, Approved), verdict
    if engine == "duckdb":
        answers = []
        for value in ("S1", "S2", None):
            con.execute("UPDATE claim SET secret = ? WHERE id = 1", [value])
            answers.append(con.execute(verdict.target_sql).fetchall())
        assert answers[0] == answers[1] == answers[2], answers


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
@pytest.mark.parametrize("sql", WHOLE_ROWS)
def test_a_whole_row_read_as_a_value_is_still_refused(sql, engine, variant):
    verdict = _decide(sql, engine, variant)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.SELECT_STAR, verdict


@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
def test_a_counted_star_qualified_by_no_source_is_refused(engine):
    verdict = _decide("SELECT COUNT(x.*) FROM claim c", engine, "none")
    assert isinstance(verdict, Refusal), verdict

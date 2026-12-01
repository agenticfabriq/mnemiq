"""A name inside a query of an UPDATE's or a DELETE's own clauses (an EXISTS in its WHERE, a subquery in SET) that
the query's own FROM does not hold is bound where the engine reads it: among the write's target and the tables
of its FROM or USING, by the rules the write's own clauses are bound by. A name the target holds binds to the
target, and is checked there as the target's column.

`sink` is the target, with a `secret` of its own; `other` has a `secret` too; `wide` has none.
"""
from __future__ import annotations

import duckdb
import pytest

from mnemiq.authz.grants import GrantSet
from mnemiq.sql.decide_write import decide_write
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.verdict import ApprovedWrite, Refusal, RefusalCode

FULL = {"other": {"id", "note", "secret"}, "wide": {"id", "note"}, "sink": {"id", "note", "secret"}}
WITHHELD = ["hidden", "denied", "masked"]
TARGET_HOLDS = [
    "UPDATE sink SET note = 'x' WHERE EXISTS (SELECT 1 FROM wide w WHERE w.note = secret)",
    "DELETE FROM sink WHERE EXISTS (SELECT 1 FROM wide w WHERE w.note = secret)",
    "UPDATE sink SET note = (SELECT max(w.note) FROM wide w WHERE w.note = secret) WHERE id = 1",
]
# What `sink` holds afterwards, with its secret equal to wide's note and with it not.
AFTER = {TARGET_HOLDS[0]: ([(1, "x")], [(1, "N")]), TARGET_HOLDS[1]: ([], [(1, "N")]),
         TARGET_HOLDS[2]: ([(1, "W-NOTE")], [(1, None)])}


def _write(sql, engine, variant, table="sink"):
    visible = {name: set(columns) for name, columns in FULL.items()}
    kinds = {}
    if variant == "hidden":
        visible[table].discard("secret")
    elif variant in ("denied", "masked"):
        kinds[variant] = {(table, "secret")}
    return decide_write(sql, visible, GrantSet(frozenset(visible), writable=frozenset({"sink"})),
                        policy=AccessPolicy(**kinds, policy_schema=FULL), dialect=engine, target=engine,
                        writes_enabled=True)


@pytest.fixture
def con():
    con = duckdb.connect()
    con.execute("CREATE TABLE other (id INT, note VARCHAR, secret VARCHAR); INSERT INTO other VALUES (1, 'O', 'S')")
    con.execute("CREATE TABLE wide (id INT, note VARCHAR); INSERT INTO wide VALUES (1, 'W-NOTE')")
    con.execute("CREATE TABLE sink (id INT, note VARCHAR, secret VARCHAR); INSERT INTO sink VALUES (1, 'N', 'W-NOTE')")
    return con


@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
@pytest.mark.parametrize("sql", TARGET_HOLDS)
def test_a_name_the_target_holds_binds_to_the_target_and_is_approved(con, sql, engine):
    verdict = _write(sql, engine, "none")
    assert isinstance(verdict, ApprovedWrite), verdict
    if engine == "duckdb":
        # The engine reads sink's own secret there: the write changes sink only where it equals wide's note.
        for value, expected in zip(("W-NOTE", "Z"), AFTER[sql]):
            con.execute("DELETE FROM sink")
            con.execute(f"INSERT INTO sink VALUES (1, 'N', '{value}')")
            con.execute(verdict.target_sql)
            assert con.execute("SELECT id, note FROM sink").fetchall() == expected, (value, verdict.target_sql)


@pytest.mark.parametrize("variant", WITHHELD)
@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
@pytest.mark.parametrize("sql", TARGET_HOLDS)
def test_a_name_the_target_holds_is_checked_as_the_target_s_column(sql, engine, variant):
    verdict = _write(sql, engine, variant)
    assert isinstance(verdict, Refusal), verdict
    assert "No table in this query has a column" not in verdict.message, verdict.message


@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
def test_a_write_with_a_from_and_a_query_is_refused_naming_that_shape(engine):
    sql = "DELETE FROM sink USING other o WHERE o.id = sink.id AND EXISTS (SELECT 1 FROM wide w WHERE w.note = secret)"
    verdict = _write(sql, engine, "none")
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNMODELLED_SOURCE, verdict
    assert "FROM or a DELETE" in verdict.message and "VALUES" not in verdict.message, verdict.message


@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
def test_a_name_no_source_of_the_write_holds_is_refused_as_unknown(engine):
    verdict = _write("UPDATE sink SET note = 'x' WHERE EXISTS (SELECT 1 FROM wide w WHERE w.note = nope)", engine,
                     "none")
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict

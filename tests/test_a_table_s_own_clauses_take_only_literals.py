"""A clause written on a table reference -- TABLESAMPLE or SAMPLE and its seed, a time-travel AS OF or AT,
a PARTITION -- takes only literal values: anything else in it is refused, whatever it names. Inside such a
clause no source of the FROM is seen (measured on PostgreSQL 16: a name there is read from the enclosing
query, past every FROM item; DuckDB 1.5 and Oracle Free 23 take only a constant), so the guard binds
nothing there either.

`claim.secret` is the protected column throughout; `other` has a `secret` of its own, granted, and
`wide` has none.
"""
from __future__ import annotations

import pytest
import sqlglot

from mnemiq.sql.decide import decide
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.scope import INVISIBLE_SOURCE, column_tables
from mnemiq.sql.verdict import Approved, Refusal, RefusalCode
from tests.stored_names import as_stored, keyed

FULL = {"claim": {"id", "secret"}, "other": {"id", "note", "secret"}, "wide": {"id", "note"}}
TABLES = tuple(FULL)
VARIANTS = ["none", "hidden", "denied", "masked"]
CASE = "(SELECT CASE WHEN {} LIKE 'S1%' THEN 100 ELSE 0 END)"


def _decide(sql, engine, variant):
    visible = {name: set(columns) for name, columns in FULL.items()}
    kinds = {}
    if variant == "hidden":
        visible["claim"].discard("secret")
    elif variant in ("denied", "masked"):
        kinds[variant] = {("CLAIM" if engine == "oracle" else "claim", "secret")}
    return decide(as_stored(sql, engine, *TABLES), keyed(visible, engine, *TABLES), dialect=engine, target=engine,
                  policy=AccessPolicy(**kinds, policy_schema=keyed(FULL, engine, *TABLES)))


NOT_LITERAL = [
    ("postgres", "SELECT (SELECT count(*) FROM other c, wide w TABLESAMPLE BERNOULLI ({})) AS m FROM claim c"
     .format(CASE.format("c.secret"))),
    ("postgres", "SELECT (SELECT count(*) FROM other c CROSS JOIN wide w TABLESAMPLE BERNOULLI ({})) AS m FROM claim c"
     .format(CASE.format("c.secret"))),
    ("postgres", "SELECT (SELECT count(*) FROM other c JOIN wide w TABLESAMPLE BERNOULLI ({}) ON true) AS m FROM claim c"
     .format(CASE.format("c.secret"))),
    ("postgres", "SELECT (SELECT count(*) FROM other o, wide w TABLESAMPLE BERNOULLI ({})) AS m FROM claim c"
     .format(CASE.format("secret"))),
    ("postgres", "SELECT count(*) FROM wide w TABLESAMPLE SYSTEM ((SELECT 50))"),
    ("duckdb", "SELECT (SELECT count(*) FROM other c, wide w TABLESAMPLE ({})) AS m FROM claim c"
     .format(CASE.format("c.secret"))),
    ("duckdb", "SELECT (SELECT count(*) FROM other c, wide w USING SAMPLE ({})) AS m FROM claim c"
     .format(CASE.format("c.secret"))),
    ("oracle", "SELECT (SELECT count(*) FROM other c, wide SAMPLE ({}) w) AS m FROM claim c"
     .format(CASE.format("c.secret"))),
    ("oracle", "SELECT count(*) FROM wide AS OF TIMESTAMP SYSTIMESTAMP w"),
]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("engine,sql", NOT_LITERAL)
def test_a_table_clause_that_is_not_a_literal_is_refused(engine, sql, variant):
    verdict = _decide(sql, engine, variant)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNMODELLED_SOURCE, verdict
    assert "only literal" in verdict.message, verdict.message


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("sql", ["SELECT count(*) FROM wide PARTITION (P1) w",
                                 "SELECT count(*) FROM wide w, other SUBPARTITION (P1) o"])
def test_a_partition_clause_is_refused_as_one(sql, variant):
    verdict = _decide(sql, "oracle", variant)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNMODELLED_SOURCE, verdict
    assert "PARTITION" in verdict.message and "cannot be seen" not in verdict.message, verdict.message


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("engine,sql", [
    ("postgres", "SELECT count(*) FROM wide w TABLESAMPLE BERNOULLI (100)"),
    ("postgres", "SELECT count(*) FROM wide w TABLESAMPLE SYSTEM (50) REPEATABLE (3)"),
    ("duckdb", "SELECT count(*) FROM wide w TABLESAMPLE 10%"),
    ("duckdb", "SELECT count(*) FROM wide w USING SAMPLE 10% (bernoulli, 377)"),
    ("oracle", "SELECT count(*) FROM wide SAMPLE BLOCK (10) SEED (3) w"),
    ("oracle", "SELECT count(*) FROM wide SAMPLE (.5) w"),
    ("oracle", "SELECT count(*) FROM wide AS OF SCN 1 w"),
])
def test_a_table_clause_of_literals_is_approved(engine, sql, variant):
    assert isinstance(_decide(sql, engine, variant), Approved)


def test_a_name_inside_a_plain_table_s_clause_sees_no_source_of_the_from():
    # On its own, as the shape check refuses first: the earlier `other c` is not what `c` names there.
    sql = "SELECT (SELECT count(*) FROM other c, wide w TABLESAMPLE BERNOULLI ({})) AS m FROM claim c".format(
        CASE.format("c.secret"))
    tree = sqlglot.parse_one(sql, read="postgres")
    bound = column_tables(tree, "postgres", FULL)
    inner = next(column for column in tree.find_all(sqlglot.exp.Column) if column.table == "c"
                 and column.name == "secret")
    assert bound.get(id(inner)) == INVISIBLE_SOURCE, bound.get(id(inner))


def test_the_refusal_quotes_the_clause_as_the_statement_writes_it():
    sql = "SELECT count(*) FROM wide AS OF TIMESTAMP TO_TIMESTAMP('2026-01-01', 'YYYY-MM-DD') w"
    verdict = _decide(sql, "oracle", "none")
    assert isinstance(verdict, Refusal), verdict
    assert verdict.message.startswith("An AS OF clause") and "TO_TIMESTAMP('2026-01-01', 'YYYY-MM-DD')" in verdict.message, \
        verdict.message

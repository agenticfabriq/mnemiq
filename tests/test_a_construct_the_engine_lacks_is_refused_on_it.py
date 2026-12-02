"""A construct the executing engine does not have is refused on that engine, with how to write it there:
a SEMI or ANTI join on PostgreSQL and Oracle (and one with a side on DuckDB), QUALIFY on PostgreSQL and
Oracle, DISTINCT ON on Oracle, CONNECT BY on DuckDB. The statement mnemiq checks is the statement the
engine runs, and each of these would run in another shape, with its FROM in a subquery or a CTE. Where
the engine has the construct it is checked as written.
"""
from __future__ import annotations

import pytest

from mnemiq.authz.grants import GrantSet
from mnemiq.sql.decide import decide
from mnemiq.sql.decide_write import decide_write
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.verdict import Approved, Refusal, RefusalCode
from tests.stored_names import as_stored, columns_stored, keyed

FULL = {"claim": {"id", "secret", "parent"}, "other": {"id", "note", "secret"}, "sink": {"id", "note"}}
TABLES = tuple(FULL)
NAMES = {"postgres": "PostgreSQL", "oracle": "Oracle", "duckdb": "DuckDB"}


def _decide(sql, engine):
    # On Oracle every name as Oracle stores it unquoted, so the statement's lowercase names read them.
    schema = columns_stored(keyed(FULL, engine, *TABLES), engine)
    return decide(as_stored(sql, engine, *TABLES), schema, dialect=engine, target=engine,
                  policy=AccessPolicy(policy_schema=schema))


LACKED = [
    ("postgres", "QUALIFY", "SELECT c.id FROM claim c QUALIFY row_number() OVER (PARTITION BY c.id ORDER BY c.id) = 1"),
    ("oracle", "QUALIFY", "SELECT c.id FROM claim c QUALIFY row_number() OVER (PARTITION BY c.id ORDER BY c.id) = 1"),
    ("postgres", "QUALIFY", "SELECT c.id, (SELECT x.id FROM other x QUALIFY x.secret LIKE 'S1%' LIMIT 1) AS s FROM claim c"),
    ("oracle", "QUALIFY", "SELECT c.id, (SELECT x.id FROM other x QUALIFY x.secret LIKE 'S1%' LIMIT 1) AS s FROM claim c"),
    ("oracle", "DISTINCT ON", "SELECT DISTINCT ON (c.id) c.id, c.secret FROM claim c ORDER BY c.id"),
    ("oracle", "DISTINCT ON", "SELECT DISTINCT ON (c.id) c.id AS secret FROM claim c ORDER BY secret"),
    ("duckdb", "CONNECT BY", "SELECT id FROM claim START WITH id = 1 CONNECT BY PRIOR id = parent"),
    ("postgres", "SEMI or ANTI join", "SELECT c.id FROM claim c SEMI JOIN other o ON o.id = c.id"),
    ("oracle", "SEMI or ANTI join", "SELECT c.id FROM claim c ANTI JOIN other o ON o.id = c.id"),
]


@pytest.mark.parametrize("engine,construct,sql", LACKED)
def test_a_construct_the_engine_lacks_is_refused_with_how_to_write_it(engine, construct, sql):
    verdict = _decide(sql, engine)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNMODELLED_SOURCE, verdict
    assert f"{construct} is not supported on {NAMES[engine]}" in verdict.message, verdict.message


@pytest.mark.parametrize("engine,sql", [
    ("duckdb", "SELECT c.id FROM claim c QUALIFY row_number() OVER (PARTITION BY c.id ORDER BY c.id) = 1"),
    ("duckdb", "SELECT DISTINCT ON (c.id) c.id, c.secret FROM claim c ORDER BY c.id"),
    ("postgres", "SELECT DISTINCT ON (c.id) c.id, c.secret FROM claim c ORDER BY c.id"),
    ("oracle", "SELECT id FROM claim START WITH id = 1 CONNECT BY PRIOR id = parent"),
    ("duckdb", "SELECT c.id FROM claim c SEMI JOIN other o ON o.id = c.id"),
])
def test_where_the_engine_has_the_construct_it_is_checked_as_written(engine, sql):
    verdict = _decide(sql, engine)
    assert isinstance(verdict, Approved), verdict


@pytest.mark.parametrize("engine", ["postgres", "oracle"])
def test_a_write_s_query_is_held_to_the_same_rule(engine):
    sql = "UPDATE sink SET note = (SELECT x.note FROM other x QUALIFY x.secret = 'K1' LIMIT 1) WHERE id = 1"
    visible = keyed(FULL, engine, *TABLES)
    sink = "SINK" if engine == "oracle" else "sink"
    verdict = decide_write(as_stored(sql, engine, *TABLES), visible,
                           GrantSet(frozenset(visible), writable=frozenset({sink})),
                           policy=AccessPolicy(policy_schema=visible), dialect=engine, target=engine,
                           writes_enabled=True)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNMODELLED_SOURCE, verdict
    assert f"QUALIFY is not supported on {NAMES[engine]}" in verdict.message, verdict.message

"""A statement read in one dialect and run on another engine runs as it was decided: the decided tree is
rendered once, straight for the engine that runs it. A dialect's printer writes a construct that dialect lacks
(QUALIFY, DISTINCT ON, a SEMI or ANTI join) in another shape, so a statement read in that dialect is refused when
it uses one, whichever engine runs it.

`claim.secret` is the protected column; `other` has a `secret` of its own, granted; a write's target `sink`
has its own.
"""
from __future__ import annotations

import duckdb
import pytest
import sqlglot

from mnemiq.authz.grants import GrantSet
from mnemiq.sql.decide import decide
from mnemiq.sql.decide_write import decide_write
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.verdict import Approved, ApprovedWrite, Refusal, RefusalCode
from tests.stored_names import as_stored, columns_stored, keyed, policy_columns_stored

FULL = {"claim": {"id", "secret"}, "other": {"id", "note", "secret"}, "wide": {"id", "note"},
        "sink": {"id", "note", "secret"}}
TABLES = tuple(FULL)
VARIANTS = ["none", "hidden", "denied", "masked"]
NAMES = {"postgres": "PostgreSQL", "oracle": "Oracle", "duckdb": "DuckDB"}
QUALIFIED = ("SELECT c.id, (SELECT c.id FROM other c QUALIFY row_number() OVER (ORDER BY c.id) = 1 "
             "AND c.secret LIKE 'S1%' LIMIT 1) AS m FROM claim c")
WRITES = [
    ("UPDATE sink SET note = (SELECT sink.note FROM other sink QUALIFY row_number() OVER (ORDER BY sink.id) = 1 "
     "AND sink.secret LIKE 'K1%' LIMIT 1) WHERE id = 1", "sink"),
    ("INSERT INTO sink (id, note) SELECT c.id + 10, (SELECT c.note FROM other c QUALIFY row_number() OVER "
     "(ORDER BY c.id) = 1 AND c.secret LIKE 'S1%' LIMIT 1) FROM claim c", "claim"),
]
DISTINCT_ON = "SELECT DISTINCT ON (c.id * 0) c.id AS secret FROM claim c ORDER BY secret"
SEMI = "SELECT w.id FROM wide w SEMI JOIN other o ON o.id = w.id"


def _policy(variant, target, table="claim"):
    visible = {name: set(columns) for name, columns in FULL.items()}
    kinds = {}
    if variant == "hidden":
        visible[table].discard("secret")
    elif variant in ("denied", "masked"):
        kinds[variant] = {(table.upper() if target == "oracle" else table, "secret")}
    # On Oracle every name as Oracle stores it unquoted, so the statement's lowercase names read them.
    return (columns_stored(keyed(visible, target, *TABLES), target),
            policy_columns_stored(AccessPolicy(**kinds, policy_schema=keyed(FULL, target, *TABLES)), target))


def _decide(sql, read, target, variant):
    visible, policy = _policy(variant, target)
    return decide(as_stored(sql, target, *TABLES), visible, dialect=read, target=target, policy=policy)


def _write(sql, read, target, variant, table):
    visible, policy = _policy(variant, target, table)
    sink = "SINK" if target == "oracle" else "sink"
    return decide_write(as_stored(sql, target, *TABLES), visible, GrantSet(frozenset(visible), writable=frozenset({sink})),
                        policy=policy, dialect=read, target=target, writes_enabled=True)


@pytest.fixture
def con():
    con = duckdb.connect()
    con.execute("CREATE TABLE claim (id INT, secret VARCHAR); INSERT INTO claim VALUES (1, 'S1'), (2, 'S0')")
    con.execute("CREATE TABLE other (id INT, note VARCHAR, secret VARCHAR); "
                "INSERT INTO other VALUES (1, 'OTHER-NOTE', 'OTHER-SECRET')")
    con.execute("CREATE TABLE wide (id INT, note VARCHAR); INSERT INTO wide VALUES (1, 'WIDE-NOTE')")
    con.execute("CREATE TABLE sink (id INT, note VARCHAR, secret VARCHAR); INSERT INTO sink VALUES (1, 'SINK-NOTE', 'K1')")
    return con


def _printed_through(sql, read, target):
    """The statement printed in `read`, read back and printed for `target`: what the read dialect's printer
    would make of it before the target's."""
    return sqlglot.transpile(sqlglot.parse_one(sql, read=read).sql(dialect=read), read=read, write=target)[0]


def _refused_as_lacked(verdict, construct, engine):
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNMODELLED_SOURCE, verdict
    assert f"{construct} is not supported on {NAMES[engine]}" in verdict.message, verdict.message


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("read", ["postgres", "oracle"])
def test_qualify_read_where_it_is_lacked_is_refused_though_the_engine_has_it(con, read, variant):
    # The premise: the reading dialect's printer writes QUALIFY in another shape, which DuckDB answers otherwise.
    through = _printed_through(QUALIFIED, read, "duckdb")
    assert con.execute(through).fetchall() != con.execute(QUALIFIED).fetchall()
    _refused_as_lacked(_decide(QUALIFIED, read, "duckdb", variant), "QUALIFY", read)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("read", ["postgres", "oracle"])
@pytest.mark.parametrize("sql,table", WRITES)
def test_a_write_s_qualify_read_where_it_is_lacked_is_refused(sql, table, read, variant):
    _refused_as_lacked(_write(sql, read, "duckdb", variant, table), "QUALIFY", read)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("target", ["duckdb", "postgres"])
def test_distinct_on_read_as_oracle_is_refused_on_any_engine(con, target, variant):
    if target == "duckdb":
        # The premise: Oracle's printer writes DISTINCT ON in another shape, which DuckDB answers otherwise.
        through = _printed_through(DISTINCT_ON, "oracle", "duckdb")
        assert "ROW_NUMBER" in through and con.execute(through).fetchall() != con.execute(DISTINCT_ON).fetchall()
    _refused_as_lacked(_decide(DISTINCT_ON, "oracle", target, variant), "DISTINCT ON", "oracle")


@pytest.mark.parametrize("variant", VARIANTS)
def test_a_semi_join_read_as_postgres_is_refused_on_duckdb(variant):
    _refused_as_lacked(_decide(SEMI, "postgres", "duckdb", variant), "SEMI or ANTI join", "postgres")


# --- controls: where both dialects have the construct, it is decided and run as written ----------------

@pytest.mark.parametrize("read,target,sql", [
    ("duckdb", "duckdb", QUALIFIED),
    ("duckdb", "duckdb", SEMI),
    ("duckdb", "duckdb", DISTINCT_ON),
    ("postgres", "postgres", DISTINCT_ON),
    ("postgres", "duckdb", DISTINCT_ON),
    ("duckdb", "postgres", DISTINCT_ON),
])
def test_a_construct_both_dialects_have_is_decided_as_written(con, read, target, sql):
    verdict = _decide(sql, read, target, "none")
    assert isinstance(verdict, Approved), verdict
    written = sqlglot.parse_one(sql, read=read)
    ran = sqlglot.parse_one(verdict.target_sql, read=target)
    for kind in (sqlglot.exp.Qualify, sqlglot.exp.Join, sqlglot.exp.Subquery):
        assert len(list(written.find_all(kind))) == len(list(ran.find_all(kind))), verdict.target_sql
    if target == "duckdb":
        assert con.execute(verdict.target_sql).fetchall() == con.execute(sql).fetchall()


@pytest.mark.parametrize("engine,sql,expected", [
    ("duckdb", "SELECT c.id FROM claim c WHERE c.id > 0", "SELECT c.id FROM claim AS c WHERE c.id > 0 LIMIT 1000"),
    ("postgres", "SELECT c.id FROM claim c WHERE c.id > 0", "SELECT c.id FROM claim AS c WHERE c.id > 0 LIMIT 1000"),
    ("oracle", "SELECT c.id FROM claim c WHERE c.id > 0",
     "SELECT c.id FROM CLAIM c WHERE c.id > 0 FETCH FIRST 1000 ROWS ONLY"),
    # `c` names a source in each query, so the subquery's is renamed apart, every name read from it with it.
    ("duckdb", QUALIFIED, "SELECT c.id, (SELECT mnemiq_alias.id FROM other AS mnemiq_alias QUALIFY ROW_NUMBER() OVER "
                          "(ORDER BY mnemiq_alias.id) = 1 AND mnemiq_alias.secret LIKE 'S1%' LIMIT 1) AS m "
                          "FROM claim AS c LIMIT 1000"),
])
def test_a_statement_decided_for_its_own_dialect_is_rendered_as_before(engine, sql, expected):
    verdict = _decide(sql, engine, engine, "none")
    assert isinstance(verdict, Approved) and verdict.target_sql == expected, verdict


def test_a_write_read_and_run_alike_is_approved(con):
    sql = "UPDATE sink SET note = (SELECT o.note FROM other o WHERE o.id = 1) WHERE id = 1"
    verdict = _write(sql, "duckdb", "duckdb", "hidden", "claim")
    assert isinstance(verdict, ApprovedWrite), verdict
    con.execute(verdict.target_sql)
    assert con.execute("SELECT note FROM sink").fetchall() == [("OTHER-NOTE",)]


def test_a_statement_read_in_one_dialect_is_written_by_the_engine_s_printer_alone():
    # Rendered once, from the decided tree: DuckDB's printer, which writes FETCH FIRST as LIMIT, never writes it
    # before PostgreSQL's does.
    verdict = _decide("SELECT c.id FROM claim c ORDER BY c.id FETCH FIRST 5 ROWS ONLY", "duckdb", "postgres", "none")
    assert isinstance(verdict, Approved), verdict
    assert verdict.target_sql == "SELECT c.id FROM claim AS c ORDER BY c.id FETCH FIRST 5 ROWS ONLY", verdict.target_sql

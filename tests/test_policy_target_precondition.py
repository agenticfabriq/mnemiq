"""M150: a governed CTE is decided only for an engine whose binding of a CTE name the rule models.

The scope rule models DuckDB: a WITH's earlier siblings are in scope, the CTE itself only under
RECURSIVE, a later sibling never. Postgres binds a later sibling under RECURSIVE and SQLite always,
so there the row-policy rewrite would wrap a CTE's literal rows as if they were the table --
measured on Postgres 16, `[40]` for `[1, 40]`. Production always decides as the adapter's dialect
(duckdb, or oracle, where the two shapes measured to differ -- a forward reference and a
self-reference -- are refused), so this was latent; the
owner's decision (2026-10-14) was to make the precondition a check rather than leave it to stay so.
"""

from __future__ import annotations

import os

import pytest

from mnemiq.authz.grants import GrantSet
from mnemiq.sql.decide import decide
from mnemiq.sql.decide_write import decide_write
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.verdict import Refusal, RefusalCode
from tests.stored_names import as_stored, columns_stored, keyed, policy_columns_stored

SCHEMA = {"claim": {"amount"}, "scratch": {"amount"}}
FILTERED = AccessPolicy(row_filters={"claim": "amount > 10"}, policy_schema=SCHEMA)
FORWARD = ("WITH RECURSIVE foo AS (SELECT amount FROM claim), claim(amount) AS "
           "(SELECT 1 UNION ALL SELECT 40) SELECT amount FROM foo")


def _read(sql, target, policy=FILTERED):
    # Decided as the engine that runs it, as production decides: a row filter decided in another
    # dialect is refused on its own account (M218).
    return decide(sql, SCHEMA, dialect=target, target=target, policy=policy)


@pytest.mark.parametrize("target", ["postgres", "sqlite"])
def test_a_governed_cte_decided_for_an_unmodelled_engine_is_refused(target):
    verdict = _read(FORWARD, target)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.POLICY_TARGET_UNSUPPORTED
    assert not verdict.repairable  # a deployment setting: the model cannot write its way past it


@pytest.mark.parametrize("target,sql", [
    ("duckdb", FORWARD), ("oracle", "WITH foo AS (SELECT amount FROM claim) SELECT amount FROM foo")])
def test_the_engines_the_rule_holds_for_are_decided_as_before(target, sql):
    """Decided, not only spared POLICY_TARGET_UNSUPPORTED: spelled as the engine stores the tables (M223),
    since on oracle a lowercase claim names another table, and the UNKNOWN_TABLE that came back passed a
    check for any code but that one (Codex, reviewing M285)."""
    schema = columns_stored(keyed(SCHEMA, target, "claim", "scratch"), target)  # and columns, as Oracle reads them
    policy = policy_columns_stored(AccessPolicy(row_filters=keyed({"claim": "amount > 10"}, target, "claim"),
                                                policy_schema=schema), target, "amount")
    verdict = decide(as_stored(sql, target, "claim"), schema, dialect=target, target=target, policy=policy)
    assert not isinstance(verdict, Refusal), verdict


def test_a_statement_naming_no_cte_binds_the_same_everywhere_and_is_decided():
    verdict = _read("SELECT amount FROM claim", "postgres")
    assert not isinstance(verdict, Refusal), verdict
    assert "amount > 10" in verdict.target_sql  # the control: the policy applied


def test_with_no_policy_a_cte_is_decided_on_any_engine():
    """The eval runners decide as sqlite with no policy, and are unaffected."""
    verdict = _read(FORWARD, "sqlite", policy=AccessPolicy(policy_schema=SCHEMA))
    assert getattr(verdict, "code", None) is not RefusalCode.POLICY_TARGET_UNSUPPORTED


def test_the_write_decider_refuses_it_too():
    grants = GrantSet(frozenset(SCHEMA), writable=frozenset({"scratch"}),
                      row_filters={"claim": "amount > 10"})
    verdict = decide_write("INSERT INTO scratch (amount) WITH c AS (SELECT amount FROM claim) "
                           "SELECT amount FROM c", SCHEMA, grants, policy=FILTERED,
                           dialect="duckdb", target="postgres", writes_enabled=True)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.POLICY_TARGET_UNSUPPORTED


# The shapes where Oracle's binding of a CTE name is known to differ from the rule's, by the error Oracle gives once a
# policy's derived table is in them, and the control. Written with the table as Oracle stores it unquoted: the deciders
# decide a reference only where it is spelled as the table is listed (M223), so a lowercase key and spelling refused every statement, the control
# included, and the live test below failed for a month unseen (M285).
M150_CASES = {
    "ORA-32031": "WITH foo AS (SELECT amount FROM m150_claim), m150_claim (amount) AS "
                 "(SELECT 1 UNION ALL SELECT 40) SELECT amount FROM foo",
    "ORA-32042": "WITH m150_claim (amount) AS (SELECT 1 UNION ALL SELECT amount + 1 "
                 "FROM m150_claim WHERE amount < 3) SELECT amount FROM m150_claim",
}
M150_CONTROL = "WITH foo AS (SELECT amount FROM m150_claim) SELECT amount FROM foo"


def _decide_on_oracle(sql: str):
    schema = columns_stored(keyed({"m150_claim": {"amount"}}, "oracle", "m150_claim"), "oracle")
    policy = policy_columns_stored(AccessPolicy(row_filters=keyed({"m150_claim": "amount > 10"}, "oracle", "m150_claim"),
                                                policy_schema=schema), "oracle", "amount")
    return decide(as_stored(sql, "oracle", "m150_claim"), schema, dialect="oracle", target="oracle", policy=policy)


def test_both_oracle_shapes_are_refused_under_the_row_filter_and_the_control_is_not():
    """A row filter names a statement's CTEs apart from its tables (`rls._withs_apart`), so Oracle would no longer
    reject the two shapes: the decider refuses them, with the name to change."""
    for sql in M150_CASES.values():
        verdict = _decide_on_oracle(sql)
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNMODELLED_SOURCE, (sql, verdict)
        assert verdict.subject == "M150_CLAIM" and verdict.repairable, verdict
    verdict = _decide_on_oracle(M150_CONTROL)
    assert not isinstance(verdict, Refusal), verdict
    assert "AMOUNT > 10" in verdict.target_sql, "the row filter applied"


# Under a mask alone no CTE is named apart, and both shapes reach Oracle, which rejects them: the self-reference with the
# masked column projected bare, which the mask allows.
MASKED_CASES = {
    "ORA-32031": "WITH FOO AS (SELECT AMOUNT FROM M150_CLAIM), M150_CLAIM (AMOUNT) AS "
                 "(SELECT 1 UNION ALL SELECT 40) SELECT AMOUNT FROM FOO",
    "ORA-32042": "WITH M150_CLAIM (AMOUNT, LVL) AS (SELECT 1, 1 UNION ALL SELECT AMOUNT, LVL + 1 FROM M150_CLAIM "
                 "WHERE LVL < 3) SELECT AMOUNT FROM M150_CLAIM",
}


def _masked_on_oracle(sql: str):
    schema = {"M150_CLAIM": {"AMOUNT", "LVL"}}
    return decide(sql, schema, dialect="oracle", target="oracle",
                  policy=AccessPolicy(masked={("M150_CLAIM", "AMOUNT")}, policy_schema=schema))


def test_both_oracle_shapes_reach_oracle_under_a_mask_alone():
    """The decider's half of the live test below, which CI cannot run."""
    for sql in MASKED_CASES.values():
        verdict = _masked_on_oracle(sql)
        assert not isinstance(verdict, Refusal), (sql, verdict)
        assert "NULL AS AMOUNT" in verdict.target_sql and "MNEMIQ_WITH" not in verdict.target_sql, verdict.target_sql


ORACLE_DSN = os.environ.get("MNEMIQ_ORACLE_TEST_DSN")


@pytest.mark.integration
@pytest.mark.skipif(not ORACLE_DSN, reason="set MNEMIQ_ORACLE_TEST_DSN to run against Oracle")
def test_oracle_takes_a_forward_reference_and_a_self_reference_for_the_cte():
    """Why the two shapes are refused under a row filter, and may reach Oracle under a mask alone. As written, Oracle
    takes the name for the CTE, a forward reference to its error and a self-reference to its recursion, where the rule
    reads the table; with a mask's derived table in them, it rejects both (23ai, which takes SELECT without FROM dual).
    Other shapes are not enumerated here."""
    oracledb = pytest.importorskip("oracledb")
    con = oracledb.connect(user=os.environ.get("MNEMIQ_ORACLE_TEST_USER", "appuser"),
                           password=os.environ.get("MNEMIQ_ORACLE_TEST_PASSWORD", "apppw"),
                           dsn=ORACLE_DSN)
    with con:  # closed on every path, a failed CREATE or DROP included
        cur = con.cursor()
        try:  # a run killed before its own cleanup left the table behind
            cur.execute("DROP TABLE m150_claim PURGE")
        except oracledb.DatabaseError:
            pass
        cur.execute("CREATE TABLE m150_claim (amount NUMBER, lvl NUMBER)")
        try:
            cur.execute("INSERT INTO m150_claim VALUES (5, 1)")
            cur.execute("INSERT INTO m150_claim VALUES (20, 1)")
            with pytest.raises(oracledb.DatabaseError, match="ORA-32031"):
                cur.execute(M150_CASES["ORA-32031"])
            cur.execute(M150_CASES["ORA-32042"])
            assert sorted(r[0] for r in cur.fetchall()) == [1, 2, 3]  # the table holds 5 and 20
            # Its own name with no UNION and no column list: the error is reported of Oracle, and not yet run here.
            with pytest.raises(oracledb.DatabaseError, match="ORA-32039"):
                cur.execute("WITH m150_claim AS (SELECT amount FROM m150_claim) SELECT amount FROM m150_claim")
            for error, sql in MASKED_CASES.items():
                with pytest.raises(oracledb.DatabaseError, match=error):
                    cur.execute(_masked_on_oracle(sql).target_sql)
            # The control: with no CTE named like the table, the policy applies and rows come back.
            verdict = _decide_on_oracle(M150_CONTROL)
            assert not isinstance(verdict, Refusal), verdict
            cur.execute(verdict.target_sql)
            assert [r[0] for r in cur.fetchall()] == [20]
        finally:
            cur.execute("DROP TABLE m150_claim PURGE")

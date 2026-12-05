"""M160: on Oracle a row filter is applied before the statement's own predicates.

Oracle may merge a filtered derived table into the outer query, or push the outer predicates into
it, and then evaluate the caller's conditions on rows the filter removes -- measured on Oracle Free
23 (register M160). The owner's decision (2026-10-15): fence the reads, refuse the writes that
cannot be fenced. These pin the rewrite's shape on each engine; the live suite runs it on Oracle.
"""

from __future__ import annotations

import pytest

from mnemiq.authz.grants import GrantSet
from mnemiq.sql.decide import decide
from mnemiq.sql.decide_write import decide_write
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.verdict import Approved, ApprovedWrite, Refusal, RefusalCode
from tests.stored_names import as_stored, columns_stored
from tests.pins import unpinned

# Columns as Oracle stores the unquoted names; DuckDB reads them alike.
SCHEMA = {"CLAIM": {"ID", "AMOUNT"}, "entitlement": {"ID", "WHO"}, "SCRATCH": {"ID", "AMOUNT"}}
FILTER = "ID IN (SELECT ID FROM entitlement WHERE WHO = 'r')"
POLICY = AccessPolicy(row_filters={"CLAIM": FILTER}, policy_schema=SCHEMA)
VISIBLE = {"CLAIM": SCHEMA["CLAIM"], "SCRATCH": SCHEMA["SCRATCH"]}
GRANTS = GrantSet(frozenset({"CLAIM", "SCRATCH"}), writable=frozenset({"CLAIM", "SCRATCH"}),
                  row_filters={"CLAIM": FILTER})


def _read(sql, engine, policy=POLICY):
    return decide(sql, VISIBLE, dialect=engine, target=engine, policy=policy)


def _write(sql, engine):
    sql = as_stored(sql, engine, "id", "amount")  # a write's columns as the engine stores them
    return decide_write(sql, VISIBLE, GRANTS, policy=POLICY, dialect=engine, target=engine,
                        writes_enabled=True)


def test_an_oracle_read_fences_the_filtered_table_inside_its_derived_table():
    verdict = _read("SELECT id FROM CLAIM WHERE amount > 5", "oracle")
    assert isinstance(verdict, Approved), verdict
    # Inside the derived table, beside the policy: outside it, the fence would fence nothing.
    assert "WHERE (ID IN (SELECT ID FROM entitlement WHERE WHO = 'r')\n) AND ROWNUM > 0) CLAIM" in unpinned(
        verdict.target_sql), verdict.target_sql
    assert "ROWNUM" not in verdict.asked_sql  # what the caller is shown is what they asked


def test_every_filtered_reference_is_fenced():
    verdict = _read("SELECT a.id FROM CLAIM a JOIN CLAIM b ON a.id = b.id "
                    "WHERE a.amount IN (SELECT amount FROM CLAIM)", "oracle")
    assert isinstance(verdict, Approved), verdict
    assert verdict.target_sql.count("ROWNUM > 0") == 3, verdict.target_sql


def test_a_duckdb_read_is_fenced_by_offset_not_rownum():
    """ROWNUM is not DuckDB's: its fence is OFFSET 0 (`test_a_filtered_table_is_read_through_a_fenced_derived_table`)."""
    verdict = _read("SELECT id FROM CLAIM WHERE amount > 5", "duckdb")
    assert isinstance(verdict, Approved) and "ROWNUM" not in verdict.target_sql.upper()
    assert "\n) OFFSET 0) AS CLAIM" in verdict.target_sql, verdict.target_sql


def test_a_mask_alone_is_not_fenced():
    """A mask removes no row, and a merged mask still reads NULL."""
    masked = AccessPolicy(masked={("CLAIM", "amount")}, policy_schema=SCHEMA)
    verdict = _read("SELECT id, amount FROM CLAIM", "oracle", masked)
    assert isinstance(verdict, Approved) and "ROWNUM" not in verdict.target_sql


@pytest.mark.parametrize("sql", ["UPDATE CLAIM SET amount = 1 WHERE id = 2",
                                 "DELETE FROM CLAIM WHERE id = 2"])
def test_an_oracle_write_to_a_filtered_target_is_refused(sql):
    """The target is not read through a derived table, so no fence reaches it: the write is refused."""
    verdict = _write(sql, "oracle")
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.POLICY_TARGET_UNSUPPORTED
    assert not verdict.repairable  # the deployment's limit: no rewrite of the statement passes it
    assert "not of your grants" in verdict.message


@pytest.mark.parametrize("sql", ["INSERT INTO SCRATCH (id, amount) SELECT id, amount FROM CLAIM",
                                 "UPDATE SCRATCH SET amount = 1 WHERE id IN (SELECT id FROM CLAIM)"])
def test_an_oracle_write_that_only_reads_a_filtered_table_is_fenced_not_refused(sql):
    verdict = _write(sql, "oracle")
    assert isinstance(verdict, ApprovedWrite), verdict
    assert "AND ROWNUM > 0" in verdict.target_sql, verdict.target_sql


@pytest.mark.parametrize("sql", ["UPDATE CLAIM SET amount = 1 WHERE id = 2",
                                 "DELETE FROM CLAIM WHERE id = 2"])
def test_the_same_writes_are_keyed_on_postgresql_and_refused_on_duckdb(sql):
    # PostgreSQL reads the unquoted names lowercase, and decides each table and column only as it stores it.
    stored = columns_stored(SCHEMA, "postgres")
    lower = {"claim": stored["CLAIM"], "entitlement": stored["entitlement"]}
    verdict = decide_write(sql.replace("CLAIM", "claim"), {"claim": stored["CLAIM"]},
                           GrantSet(frozenset({"claim"}), writable=frozenset({"claim"})),
                           policy=AccessPolicy(row_filters={"claim": as_stored(FILTER, "postgres", "ID", "WHO")},
                                               policy_schema=lower),
                           dialect="postgres", writes_enabled=True)
    assert isinstance(verdict, ApprovedWrite), verdict
    assert "ROWNUM" not in verdict.target_sql.upper()
    assert "mnemiq_fence AS MATERIALIZED" in verdict.target_sql, verdict.target_sql
    duckdb = _write(sql, "duckdb")
    assert isinstance(duckdb, Refusal) and duckdb.code is RefusalCode.POLICY_TARGET_UNSUPPORTED, duckdb

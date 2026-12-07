"""On PostgreSQL and DuckDB a row filter is applied before the statement's own conditions.

PostgreSQL pulls a derived table up into the query around it and pushes that query's conditions into it; DuckDB pushes
them into it and below the joins its filter's subqueries become. Either way the caller's condition can run on a row the
policy's derived table removes, and one that fails only on such a row answers whether that row exists. Neither engine
does so into a query with an OFFSET, and OFFSET 0 skips no row, so on both the derived table of a filtered table ends in
OFFSET 0, inside it, beside the filter: DuckDB's own tables, attached ones and a federation's alike. Oracle's fence is
`ROWNUM > 0` (`test_oracle_row_filter_fence.py`). These pin the rewrite's shape, and hold the check of the text that
runs (`as_sent.outside_the_rewrite`) to it: on PostgreSQL and DuckDB a filtered table read through a derived table
without that fence is not the policy's read. `test_a_governed_read_runs_alike_whatever_the_hidden_rows_hold` runs it.
"""

from __future__ import annotations

import pytest

from mnemiq.authz.grants import GrantSet
from mnemiq.sql.as_sent import outside_the_rewrite
from mnemiq.sql.decide import decide
from mnemiq.sql.decide_write import decide_write
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.rls import Narrowing
from mnemiq.sql.verdict import Approved, ApprovedWrite, Refusal, RefusalCode
from tests.pins import unpinned

ENGINES = ("postgres", "duckdb")
SCHEMA = {"claim": {"id", "amount"}, "entitlement": {"id", "who"}, "scratch": {"id", "amount"}}
FILTER = "id IN (SELECT e.id FROM entitlement e WHERE e.who = 'r')"
POLICY = AccessPolicy(row_filters={"claim": FILTER}, policy_schema=SCHEMA)
VISIBLE = {"claim": SCHEMA["claim"], "scratch": SCHEMA["scratch"]}
GRANTS = GrantSet(frozenset(VISIBLE), writable=frozenset(VISIBLE))
FENCED = "WHERE (id IN (SELECT id FROM entitlement WHERE who = 'r')\n) OFFSET 0) AS"


def _read(sql, engine, policy=POLICY):
    return decide(sql, VISIBLE, dialect=engine, target=engine, policy=policy)


def _write(sql, engine):
    return decide_write(sql, VISIBLE, GRANTS, policy=POLICY, dialect=engine, target=engine, writes_enabled=True)


@pytest.mark.parametrize("engine", ENGINES)
def test_a_read_fences_the_filtered_table_inside_its_derived_table(engine):
    verdict = _read("SELECT id FROM claim WHERE CAST(amount AS INTEGER) > 5", engine)
    assert isinstance(verdict, Approved), verdict
    # Inside the derived table, after the filter: outside it, the fence would fence nothing.
    assert f"{FENCED} claim WHERE" in unpinned(verdict.target_sql), verdict.target_sql
    assert "OFFSET" not in verdict.asked_sql  # what the caller is shown is what they asked


@pytest.mark.parametrize("engine", ENGINES)
def test_every_filtered_reference_is_fenced(engine):
    verdict = _read("SELECT a.id FROM claim a JOIN claim b ON a.id = b.id WHERE a.amount IN (SELECT amount FROM claim)",
                    engine)
    assert isinstance(verdict, Approved), verdict
    assert unpinned(verdict.target_sql).count(FENCED) == 3, verdict.target_sql


@pytest.mark.parametrize("engine", ENGINES)
def test_a_mask_alone_is_not_fenced(engine):
    """A mask removes no row, and a merged mask still reads NULL."""
    masked = AccessPolicy(masked={("claim", "amount")}, policy_schema=SCHEMA)
    verdict = _read("SELECT id, amount FROM claim", engine, policy=masked)
    assert isinstance(verdict, Approved) and "OFFSET" not in verdict.target_sql, verdict


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("sql", ["INSERT INTO scratch (id, amount) SELECT id, amount FROM claim WHERE amount > '5'",
                                 "UPDATE scratch SET amount = '1' WHERE id IN (SELECT id FROM claim)",
                                 "DELETE FROM scratch WHERE EXISTS (SELECT 1 FROM claim WHERE claim.id = scratch.id)"])
def test_a_write_that_reads_a_filtered_table_reads_it_fenced(sql, engine):
    verdict = _write(sql, engine)
    assert isinstance(verdict, ApprovedWrite), verdict
    assert unpinned(verdict.target_sql).count(FENCED) == 1, verdict.target_sql


def test_a_keyed_write_reads_its_target_again_fenced_and_its_copy_stays_a_materialized_with():
    """On PostgreSQL, where a filtered UPDATE or DELETE is keyed to the rows its filter admits."""
    verdict = _write("UPDATE claim SET amount = '1' WHERE id IN (SELECT k.id FROM claim k WHERE k.amount > '5')",
                     "postgres")
    assert isinstance(verdict, ApprovedWrite), verdict
    text = unpinned(verdict.target_sql)
    assert text.count(FENCED) == 1 and f"{FENCED} k WHERE" in text, text  # the target read again, in a subquery
    copy = text[text.index("mnemiq_fence AS MATERIALIZED"):text.index("mnemiq_keys AS MATERIALIZED")]
    assert "OFFSET" not in copy, copy  # computed apart from the statement already


def test_a_federated_read_fences_each_filtered_table_of_each_source():
    """A federation runs on DuckDB, whichever source each table is attached from."""
    visible = {"pg.person": {"id", "name"}, "lite.note": {"id", "person_id"}}
    policy = AccessPolicy(row_filters={"pg.person": "id > 0", "lite.note": "person_id IN (SELECT p.id FROM pg.person p)"},
                          policy_schema=visible)
    verdict = decide("SELECT n.id FROM lite.note n JOIN pg.person pe ON pe.id = n.person_id WHERE pe.name > 'a'",
                     visible, dialect="duckdb", target="duckdb", policy=policy,
                     registry={"pg": "public", "lite": "main"})
    assert isinstance(verdict, Approved), verdict
    text = unpinned(verdict.target_sql)
    assert "FROM lite.main.note WHERE (person_id IN (SELECT id FROM pg.public.person)\n) OFFSET 0) AS n" in text, text
    assert "FROM pg.public.person WHERE (id > 0\n) OFFSET 0) AS pe" in text, text


# The text that runs, each row filter held as its placeholder, as `outside_the_rewrite` reads it.
PLACEHOLDER = "mnemiq_row_filter_0123456789abcdef"
NARROWED = [Narrowing("claim", rows=True, columns=False)]
ORACLE_NARROWED = [Narrowing("CLAIM", rows=True, columns=False)]  # the bare word claim as Oracle stores it


def _outside(text, engine, policy=POLICY):
    return outside_the_rewrite(text, engine, policy, ORACLE_NARROWED if engine == "oracle" else NARROWED)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("text", [
    f"SELECT c.id FROM (SELECT mnemiq_source.amount, mnemiq_source.id FROM claim AS mnemiq_source WHERE {PLACEHOLDER} "
    "OFFSET 0) AS c",
    f"SELECT c.id FROM (SELECT amount, id FROM claim WHERE {PLACEHOLDER} OFFSET 0) AS c",
])
def test_the_fenced_derived_table_is_the_policy_s_read(text, engine):
    assert _outside(text, engine) is None


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("text", [
    # the fence missing, another offset, a string, a LIMIT beside it or in its place
    f"SELECT c.id FROM (SELECT mnemiq_source.amount, mnemiq_source.id FROM claim AS mnemiq_source WHERE {PLACEHOLDER}) "
    "AS c",
    f"SELECT c.id FROM (SELECT amount, id FROM claim WHERE {PLACEHOLDER} OFFSET 1) AS c",
    f"SELECT c.id FROM (SELECT amount, id FROM claim WHERE {PLACEHOLDER} OFFSET '0') AS c",
    f"SELECT c.id FROM (SELECT amount, id FROM claim WHERE {PLACEHOLDER} LIMIT 5 OFFSET 0) AS c",
    f"SELECT c.id FROM (SELECT amount, id FROM claim WHERE {PLACEHOLDER} LIMIT ALL) AS c",
    # the fence outside the derived table, which fences nothing
    f"SELECT c.id FROM (SELECT amount, id FROM claim WHERE {PLACEHOLDER}) AS c OFFSET 0",
])
def test_a_filtered_derived_table_without_the_fence_is_refused(text, engine):
    refused = _outside(text, engine)
    assert isinstance(refused, Refusal) and "`claim`" in refused.message, refused


@pytest.mark.parametrize("engine", ENGINES)
def test_the_fence_is_the_rewrite_s_on_a_filtered_table_alone(engine):
    """A mask alone is not fenced, so a derived table over a masked table ending in OFFSET 0 is not the policy's."""
    masked = AccessPolicy(masked={("claim", "amount")}, policy_schema=SCHEMA)
    narrowed = [Narrowing("claim", rows=False, columns=True)]
    unfenced = "SELECT c.id FROM (SELECT NULL AS amount, id FROM claim) AS c"
    assert outside_the_rewrite(unfenced, engine, masked, narrowed) is None
    refused = outside_the_rewrite(unfenced.replace(") AS c", " OFFSET 0) AS c"), engine, masked, narrowed)
    assert isinstance(refused, Refusal), refused


def test_oracle_s_rewrite_never_ends_in_offset():
    fenced = f"SELECT c.id FROM (SELECT amount, id FROM claim WHERE {PLACEHOLDER} OFFSET 0) AS c"
    refused = _outside(fenced, "oracle")
    assert isinstance(refused, Refusal) and "`CLAIM`" in refused.message, refused


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("suffix", [" ROWS", " ROW"])
def test_only_the_exact_offset_is_the_fence(engine, suffix):
    """The parse reads `OFFSET 0 ROWS` as `OFFSET 0`; the text that runs is held to the rewrite's own spelling."""
    text = f"SELECT c.id FROM (SELECT amount, id FROM claim WHERE {PLACEHOLDER} OFFSET 0{suffix}) AS c"
    refused = _outside(text, engine)
    assert isinstance(refused, Refusal) and "`claim`" in refused.message, refused


@pytest.mark.parametrize("engine", ENGINES)
def test_oracle_s_fence_is_no_fence_elsewhere(engine):
    rownum = f"SELECT c.id FROM (SELECT amount, id FROM claim WHERE {PLACEHOLDER} AND ROWNUM > 0 OFFSET 0) AS c"
    refused = _outside(rownum, engine)
    assert isinstance(refused, Refusal) and "`claim`" in refused.message, refused
    assert _outside(rownum.replace(" OFFSET 0", ""), "oracle") is None


# A row filter is applied only where the engine that runs the statement fences its derived table.
UNFENCED_ENGINES = ("sqlite", "mysql", "snowflake")


@pytest.mark.parametrize("engine", UNFENCED_ENGINES)
def test_a_row_filter_is_refused_on_an_engine_with_no_fence(engine):
    verdict = _read("SELECT id FROM claim WHERE amount > '5'", engine)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.POLICY_TARGET_UNSUPPORTED, verdict
    assert "not of your grants" in verdict.message and "entitlement" not in verdict.message, verdict.message
    masked = AccessPolicy(masked={("claim", "amount")}, policy_schema=SCHEMA)
    assert isinstance(_read("SELECT id, amount FROM claim", engine, policy=masked), Approved)  # a mask needs none


@pytest.mark.parametrize("engine", UNFENCED_ENGINES)
def test_a_write_reading_a_filtered_table_is_refused_on_an_engine_with_no_fence(engine):
    verdict = _write("INSERT INTO scratch (id, amount) SELECT id, amount FROM claim", engine)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.POLICY_TARGET_UNSUPPORTED, verdict


def test_this_duckdb_keeps_the_fence():
    from mnemiq.sql import rls

    rls._forget_the_fence_check()
    assert rls._duckdb_keeps_the_fence() is True


def test_a_duckdb_that_does_not_keep_the_fence_is_refused_every_filtered_read(monkeypatch):
    """The check runs the derived table as the rewrite builds it: built with another fence, the check fails, and
    every statement reading a filtered table on DuckDB is refused, a mask alone still read."""
    from mnemiq.sql import rls

    monkeypatch.setattr(rls, "OFFSET_FENCED", frozenset({"postgres"}))
    rls._forget_the_fence_check()
    try:
        assert rls._duckdb_keeps_the_fence() is False
        verdict = _read("SELECT id FROM claim WHERE amount > '5'", "duckdb")
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.POLICY_TARGET_UNSUPPORTED, verdict
        masked = AccessPolicy(masked={("claim", "amount")}, policy_schema=SCHEMA)
        assert isinstance(_read("SELECT id, amount FROM claim", "duckdb", policy=masked), Approved)
        assert isinstance(_read("SELECT id FROM claim WHERE amount > '5'", "postgres"), Approved)
    finally:
        rls._forget_the_fence_check()


@pytest.mark.parametrize(("plan", "answer", "held"), [
    ("PROJECTION\nLIMIT\nFILTER\nSEQ_SCAN", [(2,)], True),
    ("PROJECTION\nFILTER\nSEQ_SCAN", [(2,)], False),  # the answer right, the OFFSET planned away
    ("PROJECTION\nLIMIT\nFILTER\nSEQ_SCAN", [(1,), (2,)], False),  # a LIMIT kept, the hidden row answered
])
def test_the_duckdb_check_holds_the_answer_and_the_plan_both(monkeypatch, plan, answer, held):
    import duckdb

    from mnemiq.sql import rls

    class _Answers:
        def __init__(self, rows):
            self.rows = rows

        def fetchall(self):
            return self.rows

    class _Connection:
        def execute(self, sql):
            if sql.startswith("EXPLAIN"):
                return _Answers([("physical_plan", plan)])
            return _Answers(answer if sql.lstrip().upper().startswith("SELECT") else [])

        def close(self):
            pass

    monkeypatch.setattr(duckdb, "connect", lambda *args, **kwargs: _Connection())
    rls._forget_the_fence_check()
    try:
        assert rls._duckdb_keeps_the_fence() is held
    finally:
        rls._forget_the_fence_check()


def test_a_duckdb_check_that_could_not_run_refuses_that_read_and_runs_again(monkeypatch):
    """A check that could not be run is no answer: the read that asked is refused, and the next read checks again."""
    import mnemiq.duckdb_extensions as extensions
    from mnemiq.sql import rls

    real = extensions.connect_duckdb
    calls = []

    def failing_once(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("could not open a connection")
        return real(*args, **kwargs)

    monkeypatch.setattr(extensions, "connect_duckdb", failing_once)
    rls._forget_the_fence_check()
    try:
        refused = _read("SELECT id FROM claim WHERE amount > '5'", "duckdb")
        assert isinstance(refused, Refusal) and refused.code is RefusalCode.POLICY_TARGET_UNSUPPORTED, refused
        assert isinstance(_read("SELECT id FROM claim WHERE amount > '5'", "duckdb"), Approved)
        assert isinstance(_read("SELECT id FROM claim WHERE amount > '5'", "duckdb"), Approved)
        assert len(calls) == 2  # checked again once, then kept
    finally:
        rls._forget_the_fence_check()


def test_a_definite_answer_of_the_duckdb_check_is_kept(monkeypatch):
    """A check DuckDB answered, a failure included, is kept: the process does not ask again."""
    from mnemiq.sql import rls

    monkeypatch.setattr(rls, "OFFSET_FENCED", frozenset({"postgres"}))  # the probe built with another fence
    rls._forget_the_fence_check()
    try:
        assert rls._duckdb_keeps_the_fence() is False
        monkeypatch.setattr(rls, "OFFSET_FENCED", frozenset({"postgres", "duckdb"}))
        assert rls._duckdb_keeps_the_fence() is False  # kept, not asked again
    finally:
        rls._forget_the_fence_check()

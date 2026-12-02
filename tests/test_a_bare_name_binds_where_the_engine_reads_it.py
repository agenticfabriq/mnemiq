"""A bare name binds as a qualified one does: to the one source of its own scope that holds it, and,
where none does, outward only where the engine looks -- from a subquery in an expression, from a
LATERAL (or Oracle's APPLY), and on DuckDB from any derived table, which DuckDB reads as a LATERAL
(PostgreSQL and Oracle reject a name a derived table reads from the FROM beside it: measured on
PostgreSQL 16, DuckDB 1.5 and Oracle Free 23). A name bound nowhere, or held by two sources, is
refused; the column it binds to is checked, refused or masked like any other.

`claim.secret` is the withheld column throughout; `other` has a `secret` of its own, granted, and
`wide` has none.
"""
from __future__ import annotations

import duckdb
import pytest

from mnemiq.sql.decide import decide
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.verdict import Approved, Refusal, RefusalCode
from tests.stored_names import as_stored, columns_stored, keyed, policy_columns_stored

FULL = {"claim": {"id", "secret"}, "other": {"id", "note", "secret"}, "wide": {"id", "note"}}
ENGINES = ["duckdb", "postgres", "oracle"]
VARIANTS = ["hidden", "denied", "masked"]
M = "(SELECT max(o.secret) FROM other o) AS m"


def _decide(sql, engine, variant):
    visible = {table: set(names) for table, names in FULL.items()}
    claim = "CLAIM" if engine == "oracle" else "claim"
    kinds = {}
    if variant == "hidden":
        visible["claim"].discard("secret")
    elif variant in ("denied", "masked"):
        kinds[variant] = {(claim, "secret")}
    # On Oracle every name as Oracle stores it unquoted, so the statement's lowercase names read them.
    return decide(as_stored(sql, engine, *FULL), columns_stored(keyed(visible, engine, *FULL), engine), dialect=engine,
                  target=engine, policy=policy_columns_stored(AccessPolicy(**kinds, policy_schema=keyed(FULL, engine, *FULL)),
                                                              engine))


@pytest.fixture
def con():
    con = duckdb.connect()
    con.execute("CREATE TABLE claim (id INT, secret VARCHAR); INSERT INTO claim VALUES (1, 'CLAIM-SECRET')")
    con.execute("CREATE TABLE other (id INT, note VARCHAR, secret VARCHAR); "
                "INSERT INTO other VALUES (1, 'OTHER-NOTE', 'OTHER-SECRET')")
    con.execute("CREATE TABLE wide (id INT, note VARCHAR); INSERT INTO wide VALUES (1, 'WIDE-NOTE')")
    return con


def _withheld(con, verdict, variant, engine):
    if variant == "hidden":
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict
    elif variant == "denied":
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNAUTHORIZED_COLUMN, verdict
    elif isinstance(verdict, Approved):
        assert "NULL AS secret" in verdict.target_sql.replace("SECRET", "secret"), verdict.target_sql
        if engine == "duckdb":
            assert "CLAIM-SECRET" not in str(con.execute(verdict.target_sql).fetchall())
    else:
        assert verdict.code is RefusalCode.MASKED_COLUMN_IN_PREDICATE, verdict


# The bare `secret` names no column of `wide`; the engine reads the enclosing claim's.
LATERAL_READS = [
    f"SELECT l.s, {M} FROM claim c CROSS JOIN LATERAL (SELECT secret AS s FROM wide w) l",
    f"SELECT l.s, {M} FROM claim c CROSS JOIN LATERAL (SELECT w.id AS s FROM wide w WHERE secret LIKE 'CLAIM-S%') l",
    f"SELECT l.secret, {M} FROM claim c CROSS JOIN LATERAL (SELECT secret FROM wide w) l",
    f"SELECT l.s, {M} FROM claim c CROSS JOIN LATERAL (SELECT (SELECT max(secret) FROM wide x) AS s FROM wide w) l",
]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("sql", LATERAL_READS)
def test_a_bare_name_in_a_lateral_reads_the_enclosing_table(con, sql, engine, variant):
    _withheld(con, _decide(sql, engine, variant), variant, engine)


@pytest.mark.parametrize("variant", ["none", *VARIANTS])
@pytest.mark.parametrize("engine", ENGINES)
def test_a_lateral_s_own_output_does_not_answer_for_a_name_in_it(engine, variant):
    # No table the LATERAL reads, and none before it, has `secret`; the LATERAL's own output names it,
    # which the query inside it cannot read. Bound to nothing: refused, as the engine refuses it.
    sql = "SELECT l.secret FROM (SELECT id FROM claim) c CROSS JOIN LATERAL (SELECT secret FROM wide w) l"
    verdict = _decide(sql, engine, variant)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict


@pytest.mark.parametrize("variant", VARIANTS)
def test_a_bare_name_in_an_apply_reads_the_enclosing_table_on_oracle(con, variant):
    sql = f"SELECT l.s, {M} FROM claim c CROSS APPLY (SELECT secret AS s FROM wide w) l"
    _withheld(con, _decide(sql, "oracle", variant), variant, "oracle")


DERIVED_READS = [
    f"SELECT l.s, {M} FROM claim c, (SELECT secret AS s FROM wide w) l",
    f"SELECT l.s, {M} FROM claim c JOIN (SELECT secret AS s FROM wide w) l ON 1 = 1",
]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("sql", DERIVED_READS)
def test_on_duckdb_a_bare_name_in_a_derived_table_reads_the_enclosing_table(con, sql, variant):
    assert "CLAIM-SECRET" in str(con.execute(sql).fetchall())  # the premise: DuckDB reads it laterally
    _withheld(con, _decide(sql, "duckdb", variant), variant, "duckdb")


@pytest.mark.parametrize("variant", ["none", *VARIANTS])
@pytest.mark.parametrize("engine", ["postgres", "oracle"])
@pytest.mark.parametrize("sql", DERIVED_READS)
def test_elsewhere_a_derived_table_s_outer_name_is_bound_to_nothing_and_refused(sql, engine, variant):
    verdict = _decide(sql, engine, variant)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict


@pytest.mark.parametrize("variant", ["none", *VARIANTS])
@pytest.mark.parametrize("engine", ENGINES)
def test_a_bare_name_bound_to_no_source_is_refused_whatever_another_table_grants(engine, variant):
    # claim has no `note` and the outer query reads no enclosing one: the name is bound to nothing,
    # and refused, as the engine refuses it.
    verdict = _decide(f"SELECT c.id, {M} FROM claim c WHERE note = 'x'", engine, variant)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict


DISTINCT_ON = "SELECT DISTINCT ON (secret || '') id AS secret FROM claim ORDER BY id"


@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
def test_a_distinct_on_expression_reads_the_column_beside_an_alias_of_its_name(con, engine):
    # Inside an expression a DISTINCT ON item reads the source column, not the select alias of its
    # name: two claims with one secret deduplicate to one row. Granted, approved; withheld, refused
    # or masked like any other read.
    con.execute("INSERT INTO claim VALUES (2, 'CLAIM-SECRET')")
    assert con.execute(DISTINCT_ON).fetchall() == [(1,)]
    verdict = _decide(DISTINCT_ON, engine, "none")
    assert isinstance(verdict, Approved), verdict
    if engine == "duckdb":
        assert con.execute(verdict.target_sql).fetchall() == [(1,)]
    for variant in VARIANTS:
        _withheld(con, _decide(DISTINCT_ON, engine, variant), variant, engine)


# --- controls ---------------------------------------------------------------------------------

@pytest.mark.parametrize("variant", ["none", *VARIANTS])
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("sql,rows", [
    ("SELECT l.n FROM claim c CROSS JOIN LATERAL (SELECT note AS n FROM wide w WHERE w.id = c.id) l", [("WIDE-NOTE",)]),
    ("SELECT l.s FROM other c CROSS JOIN LATERAL (SELECT secret AS s FROM wide w) l", [("OTHER-SECRET",)]),
    ("SELECT l.n FROM claim c, (SELECT note AS n FROM wide w) l", [("WIDE-NOTE",)]),
    ("SELECT c.id, l.n FROM claim c CROSS JOIN LATERAL (SELECT note AS n FROM wide w WHERE id = 1) l",
     [(1, "WIDE-NOTE")]),
])
def test_a_bare_name_its_own_or_a_granted_enclosing_source_holds_is_approved(con, sql, rows, engine, variant):
    verdict = _decide(sql, engine, variant)
    assert isinstance(verdict, Approved), verdict
    if engine == "duckdb":
        assert con.execute(verdict.target_sql).fetchall() == rows


# --- a key a join merges ---------------------------------------------------------------------------

@pytest.mark.parametrize("variant", ["none", *VARIANTS])
@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
@pytest.mark.parametrize("sql", [
    "SELECT secret FROM other o NATURAL JOIN wide w, claim c",
    "SELECT secret FROM other o JOIN claim c USING (id) NATURAL JOIN wide w",
    "SELECT secret FROM other o JOIN claim c ON true JOIN other p USING (secret)",
    "SELECT secret FROM other o JOIN other p USING (secret), claim c JOIN claim d USING (secret)",
])
def test_a_name_no_join_merges_into_one_column_is_ambiguous(con, sql, engine, variant):
    if engine == "duckdb":
        with pytest.raises(duckdb.BinderException):
            con.execute(sql)  # the premise: the engine refuses the name as ambiguous
    verdict = _decide(sql, engine, variant)
    assert isinstance(verdict, Refusal) and verdict.code in (
        RefusalCode.UNKNOWN_COLUMN, RefusalCode.UNAUTHORIZED_COLUMN, RefusalCode.MASKED_COLUMN_IN_PREDICATE), verdict


MERGED_BESIDE_A_HOLDER = [
    "SELECT secret FROM other o JOIN other p USING (secret), claim c",
    "SELECT secret FROM claim c, other o JOIN other p USING (secret)",
    "SELECT secret FROM claim c, other o NATURAL JOIN (SELECT id, secret FROM other) d",
]


def test_a_merged_column_beside_another_holder_is_read_as_each_engine_reads_it(con):
    # DuckDB reads the one merged column before a holder outside its join; PostgreSQL refuses the name as ambiguous.
    for sql in MERGED_BESIDE_A_HOLDER:
        assert con.execute(sql).fetchall() == [("OTHER-SECRET",)]
        verdict = _decide(sql, "duckdb", "none")
        assert isinstance(verdict, Approved), verdict
        assert con.execute(verdict.target_sql).fetchall() == [("OTHER-SECRET",)]
        assert isinstance(_decide(sql, "postgres", "none"), Refusal)


def test_a_merged_column_beside_a_holder_whose_column_is_hidden(con):
    # With claim's secret hidden, the first is approved: DuckDB reads the merged column, other's, whatever claim's
    # secret is. The join-key rules refuse the second, where claim comes before the USING join, and the NATURAL
    # rule the third, whose FROM holds a table with a column this identity may not read.
    first, second, third = MERGED_BESIDE_A_HOLDER
    verdict = _decide(first, "duckdb", "hidden")
    assert isinstance(verdict, Approved), verdict
    for value in ("CLAIM-SECRET", "ALTERED"):
        con.execute(f"UPDATE claim SET secret = '{value}'")
        assert con.execute(verdict.target_sql).fetchall() == [("OTHER-SECRET",)]
    for sql in (second, third):
        assert isinstance(_decide(sql, "duckdb", "hidden"), Refusal), sql


@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
@pytest.mark.parametrize("sql", [
    "SELECT secret FROM other o JOIN other p USING (secret)",
    "SELECT note FROM other o NATURAL JOIN other p",
    "SELECT secret FROM wide w, other o JOIN other p USING (secret)",
])
def test_a_name_only_a_join_s_merged_inputs_hold_is_read_as_one_column(con, sql, engine):
    verdict = _decide(sql, engine, "none")
    assert isinstance(verdict, Approved), verdict
    if engine == "duckdb":
        assert con.execute(verdict.target_sql).fetchall() == con.execute(sql).fetchall()

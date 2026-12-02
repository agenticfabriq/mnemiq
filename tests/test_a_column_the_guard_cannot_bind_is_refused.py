"""A column is approved only where the guard binds it to the source the engine reads it from.

A qualified column binds in its own scope by the name the engine reads its qualifier as, and outward
by the engine's correlation rules where its own scope has no source of that name; a column bound to no
source, a star whose qualifier names no source of its scope, and a statement whose scopes cannot be
read are refused. A whole row of a derived table is read through that table's own projection wherever
it is used. A name whose unquoted reading on the engine is not known is refused. A bare name two
tables hold, granted or not, is refused as the engine refuses it.

Measured on PostgreSQL 16, DuckDB 1.5 and Oracle Free 23. `claim.secret` is the withheld column
throughout; `other` has a `secret` and a `note` of its own, granted.
"""
from __future__ import annotations

import duckdb
import pytest

from mnemiq.sql.decide import decide
from mnemiq.sql.guard import check_shape
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.verdict import Approved, Refusal, RefusalCode
from tests.stored_names import as_stored, columns_stored, keyed, policy_columns_stored

FULL = {"claim": {"id", "secret"}, "other": {"id", "note", "secret"}}
VARIANTS = ["hidden", "denied", "masked"]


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
    return con


def _withheld(verdict, variant):
    """Refused, or, masked, approved with claim read through its mask."""
    if variant == "hidden":
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict
    elif variant == "denied":
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNAUTHORIZED_COLUMN, verdict
    elif isinstance(verdict, Approved):
        assert "NULL AS secret FROM claim" in verdict.target_sql.replace("CLAIM", "claim").replace("SECRET", "secret"), (
            verdict.target_sql)
    else:
        assert verdict.code is RefusalCode.MASKED_COLUMN_IN_PREDICATE, verdict


# --- a qualifier its own scope has no source of reads the enclosing scope's ----------------------

BOUND_OUTWARD = [
    # (sql, engine): the qualifier names no source of its own scope on the engine, which reads it
    # from the enclosing query's claim
    ('SELECT (SELECT O.secret FROM other "O" LIMIT 1) AS s FROM claim o', "postgres"),
    ("SELECT o.id FROM claim o WHERE EXISTS (SELECT 1 FROM other \"O\" WHERE O.secret = 'x')", "postgres"),
    ('SELECT (SELECT C.secret FROM (SELECT id FROM other) "C" LIMIT 1) AS s FROM claim c', "postgres"),
    ('SELECT (SELECT o.secret FROM other "o" FETCH FIRST 1 ROWS ONLY) AS s FROM claim o', "oracle"),
    ('SELECT (SELECT c.secret FROM (SELECT id FROM other) "c" FETCH FIRST 1 ROWS ONLY) AS s FROM claim c', "oracle"),
]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("sql,engine", BOUND_OUTWARD)
def test_a_qualifier_no_source_of_its_scope_goes_by_reads_the_enclosing_source(sql, engine, variant):
    _withheld(_decide(sql, engine, variant), variant)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("sql,engine", [
    # The same qualifiers read the inner `other` where the engine folds them onto its alias.
    ('SELECT (SELECT O.secret FROM other "O" LIMIT 1) AS s FROM claim o', "duckdb"),
    ('SELECT (SELECT O.secret FROM other "O" FETCH FIRST 1 ROWS ONLY) AS s FROM claim o', "oracle"),
    ('SELECT (SELECT o.secret FROM other "o" LIMIT 1) AS s FROM claim o', "postgres"),
    ("SELECT (SELECT x.note FROM other x WHERE x.id = c.id LIMIT 1) AS n FROM claim c", "postgres"),
    ("SELECT (SELECT x.note FROM other x WHERE x.id = c.id LIMIT 1) AS n FROM claim c", "duckdb"),
])
def test_a_qualifier_that_reads_a_granted_source_is_approved(con, sql, engine, variant):
    verdict = _decide(sql, engine, variant)
    assert isinstance(verdict, Approved), verdict
    if engine == "duckdb":
        assert "CLAIM-SECRET" not in str(con.execute(verdict.target_sql).fetchall())


@pytest.mark.parametrize("variant", ["none", *VARIANTS])
@pytest.mark.parametrize("sql", [
    "SELECT l.secret FROM claim o CROSS JOIN LATERAL (SELECT o.*) l",
    "SELECT l.secret FROM claim o CROSS JOIN LATERAL (SELECT o.* FROM other d) l",
])
def test_a_star_whose_qualifier_names_no_source_of_its_scope_is_refused(sql, variant):
    verdict = _decide(sql, "postgres", variant)
    assert isinstance(verdict, Refusal) and "`*`" in verdict.message, verdict


@pytest.mark.parametrize("engine", ["duckdb", "postgres", "oracle"])
def test_an_inner_star_whose_qualifier_names_no_source_is_refused_though_nothing_reads_through_it(engine):
    verdict = _decide("SELECT count(*) AS n FROM (SELECT q.* FROM other o) d", engine, "none")
    assert isinstance(verdict, Refusal), verdict
    if engine == "oracle":  # elsewhere `q` names no source and is read as a column's fields, unknown
        assert verdict.code is RefusalCode.SELECT_STAR, verdict


def test_the_shape_check_refuses_a_projected_star_whose_qualifier_names_no_source():
    shaped = check_shape("SELECT q.* FROM (SELECT id FROM other) d", dialect="duckdb", executes_as="duckdb",
                         columns=FULL)
    assert isinstance(shaped, Refusal) and shaped.code is RefusalCode.SELECT_STAR, shaped


@pytest.mark.parametrize("engine", ["duckdb", "postgres", "oracle"])
def test_a_projected_star_whose_qualifier_names_no_source_is_refused(engine):
    verdict = _decide("SELECT q.* FROM (SELECT id FROM other) d", engine, "none")
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.SELECT_STAR, verdict


@pytest.mark.parametrize("variant", ["none", *VARIANTS])
@pytest.mark.parametrize("engine", ["duckdb", "postgres", "oracle"])
def test_a_qualified_column_bound_to_no_source_is_refused(engine, variant):
    verdict = _decide("SELECT (SELECT q.note FROM other x LIMIT 1) AS n FROM claim c", engine, variant)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict


# --- a name whose unquoted reading is not known ----------------------------------------------

@pytest.mark.parametrize("sql", [
    'SELECT x.secret FROM (SELECT "ᾼ".* FROM claim ᾳ) x',
    'SELECT "ᾼ".secret FROM claim ᾳ',
    "SELECT ᾳ.id FROM claim ᾳ",
])
def test_an_alias_whose_unquoted_reading_is_not_known_is_refused(sql):
    verdict = _decide(sql, "oracle", "hidden")
    assert isinstance(verdict, Refusal) and "not known" in verdict.message, verdict


def test_a_quoted_alias_of_any_letter_is_read_as_written():
    verdict = _decide('SELECT "ᾳ".id FROM claim "ᾳ"', "oracle", "hidden")
    assert isinstance(verdict, Approved), verdict


# --- a statement whose scopes cannot be read ---------------------------------------------------

@pytest.mark.parametrize("engine", ["duckdb", "postgres", "oracle"])
@pytest.mark.parametrize("sql", [
    "SELECT c.secret FROM claim c WHERE EXISTS (SELECT 1 UNION ALL VALUES ((SELECT max(id) FROM other)))",
    "SELECT c.secret FROM claim c UNION ALL VALUES ((SELECT max(note) FROM other))",
    "SELECT c.id FROM claim c UNION ALL VALUES ((SELECT max(note) FROM other))",
])
def test_a_statement_whose_scopes_cannot_be_read_is_refused(con, sql, engine):
    if engine == "duckdb" and "secret" in sql:
        assert "CLAIM-SECRET" in str(con.execute(sql).fetchall())  # the premise
    for variant in ["none", *VARIANTS]:
        verdict = _decide(sql, engine, variant)
        assert isinstance(verdict, Refusal), (variant, verdict)


# --- a derived table's whole row, wherever it is used -----------------------------------------

ROWS_OF_A_DERIVED_STAR = [
    "SELECT d.x FROM (SELECT id AS x FROM other) d JOIN (SELECT * FROM claim) note ON 1 = 1 "
    "WHERE CAST(note AS VARCHAR) LIKE '%CLAIM-S%'",
    "SELECT d.x FROM ((SELECT id AS x FROM other) d JOIN (SELECT * FROM claim) note ON 1 = 1) "
    "WHERE CAST(note AS VARCHAR) LIKE '%CLAIM-S%'",
    "SELECT d.x FROM (SELECT id AS x FROM other) d JOIN (SELECT * FROM claim) note ON 1 = 1 ORDER BY note",
    "SELECT d.x FROM (SELECT id AS x FROM other) d JOIN (SELECT * FROM claim) note "
    "ON CAST(note AS VARCHAR) LIKE '%CLAIM-S%'",
    "WITH note AS (SELECT * FROM claim) SELECT d.x FROM (SELECT id AS x FROM other) d JOIN note ON 1 = 1 "
    "WHERE CAST(note AS VARCHAR) LIKE '%CLAIM-S%'",
]


@pytest.mark.parametrize("variant", ["none", *VARIANTS])
@pytest.mark.parametrize("engine", ["duckdb", "postgres"])  # the engines that read a source's name as its row
@pytest.mark.parametrize("sql", ROWS_OF_A_DERIVED_STAR)
def test_a_derived_table_s_row_used_outside_the_select_list_is_read_through_its_projection(sql, engine, variant):
    verdict = _decide(sql, engine, variant)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.SELECT_STAR, verdict


def test_a_derived_table_s_name_used_as_a_value_reads_its_whole_row(con):
    sql = ROWS_OF_A_DERIVED_STAR[0]
    assert con.execute(sql).fetchall() == [(1,)]
    assert con.execute(sql.replace("CLAIM-S", "NOPE")).fetchall() == []


# --- a bare name two tables hold, granted or not ---------------------------------------------

@pytest.mark.parametrize("variant", ["none", *VARIANTS])
@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
def test_a_bare_name_two_tables_hold_is_refused_whatever_this_person_may_read(engine, variant):
    verdict = _decide('SELECT secret FROM other "SECRET" JOIN claim secret ON 1 = 1', engine, variant)
    assert isinstance(verdict, Refusal), verdict


def test_the_shape_check_counts_every_column_a_table_holds():
    # claim's secret is hidden from this person; it is still claim's, and the name two tables hold.
    shaped = check_shape('SELECT secret FROM other "SECRET" JOIN claim secret ON 1 = 1', dialect="postgres",
                         executes_as="postgres", columns=FULL)
    assert isinstance(shaped, Refusal), shaped.sql(dialect="postgres")


@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
def test_a_bare_name_two_tables_of_a_from_hold_is_refused_as_ambiguous(engine):
    for variant in ["none", *VARIANTS]:
        verdict = _decide("SELECT secret FROM other o JOIN claim c ON o.id = c.id", engine, variant)
        assert isinstance(verdict, Refusal) and "more than one table" in verdict.message, verdict
    # a USING key is one merged column, and read as such
    verdict = _decide("SELECT id FROM other o JOIN claim c USING (id)", engine, "hidden")
    assert isinstance(verdict, Approved), verdict


def test_a_write_reading_a_bare_name_two_tables_hold_is_refused():
    from mnemiq.authz.grants import GrantSet
    from mnemiq.sql.decide_write import decide_write

    schema = {**FULL, "sink": {"id", "secret"}}
    visible = {**{t: set(c) for t, c in schema.items()}, "claim": {"id"}}
    verdict = decide_write('INSERT INTO sink (id, secret) SELECT 1, secret FROM other "SECRET" JOIN claim secret '
                           "ON 1 = 1", visible, GrantSet(frozenset(visible), writable=frozenset({"sink"})),
                           policy=AccessPolicy(policy_schema=schema), dialect="postgres", target="postgres",
                           writes_enabled=True)
    assert isinstance(verdict, Refusal), verdict


@pytest.mark.parametrize("sql", [
    "SELECT q.secret FROM claim c",
    'SELECT "D".secret FROM claim d JOIN (SELECT 1 AS x) "D" ON 1 = 1',
])
def test_the_column_check_on_its_own_reads_a_column_bound_to_no_source_as_every_table_s(sql):
    import sqlglot

    from mnemiq.sql.cls import check_cls

    refused = check_cls(sqlglot.parse_one(sql, read="postgres"), AccessPolicy(denied={("claim", "secret")}),
                        "postgres")
    assert refused is not None and refused.code is RefusalCode.UNAUTHORIZED_COLUMN, refused


def test_a_bare_name_no_table_of_its_subquery_has_reads_the_enclosing_table(con):
    # `wide` has no `secret`, so the engine reads the enclosing claim's, and the column checked is
    # claim's.
    con.execute("CREATE TABLE wide (id INT, note VARCHAR); INSERT INTO wide VALUES (1, 'W')")
    sql = ("SELECT (SELECT secret FROM wide w LIMIT 1) AS s, (SELECT max(o.id) FROM other o) AS m "
           "FROM claim c")
    assert con.execute(sql).fetchall() == [("CLAIM-SECRET", 1)]  # the premise
    schema = {**FULL, "wide": {"id", "note"}}
    for engine in ("duckdb", "postgres"):
        visible = {**{t: set(c) for t, c in schema.items()}, "claim": {"id"}}
        verdict = decide(sql, visible, dialect=engine, target=engine, policy=AccessPolicy(policy_schema=schema))
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, (engine, verdict)
        granted = decide(sql, schema, dialect=engine, target=engine, policy=AccessPolicy(policy_schema=schema))
        assert isinstance(granted, Approved), (engine, granted)

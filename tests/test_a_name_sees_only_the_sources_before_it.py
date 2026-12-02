"""A name sees only the sources of its FROM that the engine lets it see there, as measured on
PostgreSQL 16, DuckDB 1.5 and Oracle Free 23: inside a LATERAL (Oracle's APPLY, a DuckDB derived
table) the sources before it, across commas too; in a join's ON the tables joined up to it since the
last comma (DuckDB alone sees across the comma, so the narrower reading holds); everywhere else the
whole FROM. Each engine binds a name a source it cannot see holds to the enclosing query instead. A
source it cannot see that holds the bare name, or goes by the qualifier, makes the reference refused:
it is bound to nothing, and the guard does not walk past that source either.

`claim.secret` is the protected column throughout; `other` has a `secret` of its own, granted, and
`wide` has none. A write's target `sink` has a `secret` of its own.
"""
from __future__ import annotations

import duckdb
import pytest

from mnemiq.authz.grants import GrantSet
from mnemiq.sql.decide import decide
from mnemiq.sql.decide_write import decide_write
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.verdict import Approved, ApprovedWrite, Refusal, RefusalCode
from tests.stored_names import as_stored, columns_stored, keyed, policy_columns_stored

FULL = {"claim": {"id", "secret"}, "other": {"id", "note", "secret"}, "wide": {"id", "note"},
        "sink": {"id", "note", "secret"}}
TABLES = tuple(FULL)
ENGINES = ["duckdb", "postgres", "oracle"]
VARIANTS = ["none", "hidden", "denied", "masked"]
W = "SELECT (SELECT {} FROM {}) AS m FROM claim c"


def _policy(variant, engine, table="claim"):
    visible = {name: set(columns) for name, columns in FULL.items()}
    kinds = {}
    stored = table.upper() if engine == "oracle" else table
    if variant == "hidden":
        visible[table].discard("secret")
    elif variant in ("denied", "masked"):
        kinds[variant] = {(stored, "secret")}
    # On Oracle every name as Oracle stores it unquoted, so the statement's lowercase names read them.
    return (columns_stored(keyed(visible, engine, *TABLES), engine),
            policy_columns_stored(AccessPolicy(**kinds, policy_schema=keyed(FULL, engine, *TABLES)), engine))


def _decide(sql, engine, variant):
    visible, policy = _policy(variant, engine)
    return decide(as_stored(sql, engine, *TABLES), visible, dialect=engine, target=engine, policy=policy)


def _write(sql, engine, variant, table):
    visible, policy = _policy(variant, engine, table)
    sink = "SINK" if engine == "oracle" else "sink"
    return decide_write(as_stored(sql, engine, *TABLES), visible, GrantSet(frozenset(visible), writable=frozenset({sink})),
                        policy=policy, dialect=engine, target=engine, writes_enabled=True)


@pytest.fixture
def con():
    con = duckdb.connect()
    con.execute("CREATE TABLE claim (id INT, secret VARCHAR); INSERT INTO claim VALUES (1, 'S1')")
    con.execute("CREATE TABLE other (id INT, note VARCHAR, secret VARCHAR); "
                "INSERT INTO other VALUES (1, 'OTHER-NOTE', 'OTHER-SECRET')")
    con.execute("CREATE TABLE wide (id INT, note VARCHAR); INSERT INTO wide VALUES (1, 'WIDE-NOTE')")
    con.execute("CREATE TABLE sink (id INT, note VARCHAR, secret VARCHAR); INSERT INTO sink VALUES (1, 'SINK-NOTE', 'K1')")
    return con


def _reads_the_protected_value(con, sql, table="claim"):
    """Whether DuckDB's answer to `sql` changes with the protected value alone."""
    answers = []
    for value in ("S1", "S2"):
        con.execute(f"UPDATE {table} SET secret = '{value}'")
        answers.append(con.execute(sql).fetchall())
    con.execute(f"UPDATE {table} SET secret = 'S1'")
    return answers[0] != answers[1]


def _refused(verdict, con=None, engine=None):
    """Refused; a masked variant may instead be approved with claim's secret masked at the source."""
    if isinstance(verdict, (Approved, ApprovedWrite)) and con is not None and "NULL AS secret" in verdict.target_sql:
        if engine == "duckdb" and isinstance(verdict, Approved):
            assert not _reads_the_protected_value(con, verdict.target_sql), verdict.target_sql
        return
    assert isinstance(verdict, Refusal), verdict


# --- a LATERAL, an APPLY, a DuckDB derived table: a holder to its right ------------------------

LATERAL_RIGHT = [
    W.format("max(l.s)", "wide w CROSS JOIN LATERAL (SELECT secret AS s FROM wide x) l CROSS JOIN other o"),
    W.format("max(l.s)", "wide w CROSS JOIN LATERAL (SELECT c.secret AS s FROM wide x) l CROSS JOIN other c"),
    W.format("max(l.s)", "wide w LEFT JOIN LATERAL (SELECT secret AS s FROM wide x) l ON 1 = 1 CROSS JOIN other o"),
    W.format("max(l.s)", "wide w CROSS JOIN LATERAL (SELECT (SELECT max(secret) FROM wide y) AS s FROM wide x) l "
                         "CROSS JOIN other o"),
]
DERIVED_RIGHT = [
    W.format("max(l.s)", "wide w, (SELECT secret AS s FROM wide x) l, other o"),
    W.format("max(l.s)", "wide w JOIN (SELECT secret AS s FROM wide x) l ON 1 = 1 JOIN other o ON 1 = 1"),
    W.format("max(l.s)", "wide w, (SELECT c.secret AS s FROM wide x) l, other c"),
]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("sql", LATERAL_RIGHT)
def test_a_holder_to_a_lateral_s_right_is_unseen_and_the_name_refused(con, sql, engine, variant):
    if engine == "duckdb":
        assert _reads_the_protected_value(con, sql)  # the premise: the engine reads claim's, past other
    _refused(_decide(sql, engine, variant), con, engine)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("sql", DERIVED_RIGHT)
def test_on_duckdb_a_holder_to_a_derived_table_s_right_is_unseen_and_the_name_refused(con, sql, variant):
    assert _reads_the_protected_value(con, sql)
    _refused(_decide(sql, "duckdb", variant), con, "duckdb")


@pytest.mark.parametrize("variant", VARIANTS)
def test_a_holder_to_an_apply_s_right_is_unseen_on_oracle(variant):
    sql = W.format("max(l.s)", "wide w CROSS APPLY (SELECT secret AS s FROM wide x) l CROSS JOIN other o")
    _refused(_decide(sql, "oracle", variant))


# --- a join's ON: a table joined after it, or before the last comma -----------------------------

ON_UNSEEN = [
    W.format("count(*)", "wide w JOIN wide x ON c.secret LIKE 'S1%' JOIN other c ON 1 = 1"),
    W.format("count(*)", "wide w JOIN wide x ON secret LIKE 'S1%' JOIN other o ON 1 = 1"),
    W.format("count(*)", "wide w JOIN wide x ON EXISTS (SELECT 1 FROM wide y WHERE secret LIKE 'S1%') "
                         "JOIN other o ON 1 = 1"),
    W.format("count(*)", "wide w JOIN wide x ON EXISTS (SELECT 1 FROM wide y WHERE c.secret LIKE 'S1%') "
                         "JOIN other c ON 1 = 1"),
    W.format("count(*)", "other c, wide w JOIN wide x ON c.secret LIKE 'S1%'"),
    W.format("count(*)", "other o, wide w JOIN wide x ON secret LIKE 'S1%'"),
]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("sql", ON_UNSEEN)
def test_a_name_an_on_cannot_see_the_holder_of_is_refused(con, sql, engine, variant):
    if engine == "duckdb" and ", wide w" not in sql:
        assert _reads_the_protected_value(con, sql)  # the premise (DuckDB's ON sees past a comma)
    _refused(_decide(sql, engine, variant), con, engine)


# --- writes --------------------------------------------------------------------------------------

LATERAL_SUBQUERY = "SELECT max(l.s) FROM wide w CROSS JOIN LATERAL (SELECT secret AS s FROM wide x) l CROSS JOIN other o"
WRITES_UNSEEN = [
    (f"INSERT INTO sink (id, note) SELECT 2, ({LATERAL_SUBQUERY}) FROM claim c", "claim"),
    (f"UPDATE sink SET note = ({LATERAL_SUBQUERY}) WHERE id = 1", "sink"),
]
WRITE_ON_THE_TARGET = [
    "UPDATE sink SET note = 'x' FROM wide w JOIN wide x ON sink.secret = 'K1' WHERE sink.id = 1",
    "UPDATE sink SET note = 'x' FROM wide w JOIN wide x ON secret = 'K1' WHERE sink.id = 1",
    "DELETE FROM sink USING wide w JOIN wide x ON sink.secret = 'K1' WHERE sink.id = 1",
]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("sql,table", WRITES_UNSEEN)
def test_a_write_s_subquery_sees_only_what_the_engine_lets_it(con, sql, table, engine, variant):
    if engine == "duckdb":
        # the premise: the write copies the protected value, read past other
        con.execute(sql)
        assert ("S1" if table == "claim" else "K1",) in con.execute("SELECT note FROM sink").fetchall()
    _refused(_write(sql, engine, variant, table))


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
@pytest.mark.parametrize("sql", WRITE_ON_THE_TARGET)
def test_an_on_in_a_write_s_from_does_not_see_the_target(sql, engine, variant):
    _refused(_write(sql, engine, variant, "sink"))


# --- controls: what each position sees is read, and checked ----------------------------------------

SEEN = [
    (W.format("max(l.s)", "other o CROSS JOIN LATERAL (SELECT secret AS s FROM wide x) l"), [("OTHER-SECRET",)]),
    (W.format("max(l.s)", "other o, LATERAL (SELECT secret AS s FROM wide x) l"), [("OTHER-SECRET",)]),
    (W.format("max(l.s)", "other o, wide w CROSS JOIN LATERAL (SELECT secret AS s FROM wide x) l"), [("OTHER-SECRET",)]),
    (W.format("count(*)", "other o JOIN wide w ON 1 = 1 JOIN wide x ON o.secret = 'OTHER-SECRET'"), [(1,)]),
    (W.format("count(*)", "other o JOIN wide w ON 1 = 1 JOIN wide x ON secret = 'OTHER-SECRET'"), [(1,)]),
    (W.format("count(*)", "wide w JOIN other o ON o.secret = 'OTHER-SECRET'"), [(1,)]),
    (W.format("count(*)", "wide w JOIN wide x ON 1 = 1 JOIN other o ON 1 = 1 WHERE secret = 'OTHER-SECRET'"), [(1,)]),
    ("SELECT w.id FROM wide w JOIN other o ON secret = 'OTHER-SECRET'", [(1,)]),
]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("sql,rows", SEEN)
def test_a_name_a_seen_source_holds_is_bound_there_and_approved(con, sql, rows, engine, variant):
    verdict = _decide(sql, engine, variant)
    if variant in ("denied", "masked") and " secret" in sql.replace(".secret", ""):
        # A bare name a denied or masked column of any table of the statement carries is refused by
        # the column rules, whichever table it binds to.
        if isinstance(verdict, Refusal):
            assert verdict.code in (RefusalCode.UNAUTHORIZED_COLUMN, RefusalCode.MASKED_COLUMN_IN_PREDICATE), verdict
            return
    assert isinstance(verdict, Approved), verdict
    if engine == "duckdb":
        assert con.execute(verdict.target_sql).fetchall() == rows
        assert not _reads_the_protected_value(con, verdict.target_sql)


@pytest.mark.parametrize("variant", ["hidden", "denied"])
@pytest.mark.parametrize("engine", ENGINES)
def test_a_seen_holder_s_own_withheld_column_is_still_refused(engine, variant):
    # The holder an ON sees is claim itself: bound there, and checked.
    sql = "SELECT w.id FROM wide w JOIN claim c ON c.secret = 'S1'"
    verdict = _decide(sql, engine, variant)
    assert isinstance(verdict, Refusal), verdict


@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
def test_a_write_s_from_join_is_bound_by_its_own_tables(con, engine):
    sql = "UPDATE sink SET note = o.note FROM wide w JOIN other o ON w.id = o.id WHERE sink.id = w.id"
    verdict = _write(sql, engine, "none", "other")
    assert isinstance(verdict, ApprovedWrite), verdict
    if engine == "duckdb":
        con.execute(verdict.target_sql)
        assert con.execute("SELECT note FROM sink").fetchall() == [("OTHER-NOTE",)]
    withheld = _write(sql.replace("w.id = o.id", "w.id = o.id AND o.secret = 'x'"), engine, "hidden", "other")
    assert isinstance(withheld, Refusal) and withheld.code is RefusalCode.UNKNOWN_COLUMN, withheld
    assert "secret" in withheld.message and "'w'" not in withheld.message, withheld.message


@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
def test_a_write_s_lateral_reading_a_holder_to_its_left_is_approved(con, engine):
    sql = ("UPDATE sink SET note = (SELECT max(l.s) FROM other o CROSS JOIN LATERAL (SELECT secret AS s FROM wide x) l) "
           "WHERE id = 1")
    verdict = _write(sql, engine, "hidden", "sink")
    assert isinstance(verdict, ApprovedWrite), verdict
    if engine == "duckdb":
        con.execute(verdict.target_sql)
        assert con.execute("SELECT note FROM sink").fetchall() == [("OTHER-SECRET",)]


# --- the mask --------------------------------------------------------------------------------------

def test_the_mask_keeps_a_table_a_name_bound_outward_could_reach():
    # The binder reads `secret` in the LATERAL as other's, the table before it, which is what the
    # engine reads; the rewrite masks claim's secret all the same, since a name bound outside its own
    # scope could reach it.
    import sqlglot

    from mnemiq.sql.rls import apply_row_and_mask

    sql = W.format("max(l.s)", "other o CROSS JOIN LATERAL (SELECT secret AS s FROM wide x) l")
    out, _ = apply_row_and_mask(sqlglot.parse_one(sql, read="duckdb"),
                                AccessPolicy(masked={("claim", "secret")}, policy_schema=FULL), FULL, dialect="duckdb")
    assert "NULL AS secret FROM claim" in out.sql(dialect="duckdb"), out.sql(dialect="duckdb")


@pytest.mark.parametrize("sql", [ON_UNSEEN[0], LATERAL_RIGHT[1]])
def test_the_column_rules_read_an_unseen_reference_as_any_table_s(sql):
    # On their own, as `check_access` refuses first: a reference no seen source answers for may read
    # any table of the statement, claim's denied secret among them.
    import sqlglot

    from mnemiq.sql.cls import check_cls

    refused = check_cls(sqlglot.parse_one(sql, read="duckdb"),
                        AccessPolicy(denied={("claim", "secret")}, policy_schema=FULL), "duckdb")
    assert refused is not None and refused.code is RefusalCode.UNAUTHORIZED_COLUMN, refused


def test_the_mask_trusts_a_name_bound_in_its_own_scope():
    import sqlglot

    from mnemiq.sql.rls import apply_row_and_mask

    sql = "SELECT o.secret FROM other o JOIN claim c ON c.id = o.id"
    out, _ = apply_row_and_mask(sqlglot.parse_one(sql, read="duckdb"),
                                AccessPolicy(masked={("claim", "secret")}, policy_schema=FULL), FULL, dialect="duckdb")
    assert "NULL AS secret" not in out.sql(dialect="duckdb"), out.sql(dialect="duckdb")


# --- the refusal's words ---------------------------------------------------------------------------

@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
@pytest.mark.parametrize("sql,place", [
    ("INSERT INTO sink (id, note) VALUES (1, (SELECT max(note) FROM wide))", "VALUES"),
    ("INSERT INTO sink (id, note) VALUES (1, 'a') ON CONFLICT (id) DO UPDATE SET note = (SELECT max(note) FROM wide)",
     "ON CONFLICT"),
])
def test_a_query_inside_an_insert_s_values_or_on_conflict_is_refused_in_its_own_words(sql, place, engine):
    verdict = _write(sql, engine, "none", "sink")
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNMODELLED_SOURCE, verdict
    assert place in verdict.message and "UNION" not in verdict.message, verdict.message


# --- a derived table with the holder to its left: PostgreSQL and Oracle see none of its FROM ------

DERIVED_LEFT = [
    W.format("max(l.s)", "other o, (SELECT secret AS s FROM wide x) l"),
    W.format("max(l.s)", "other c, (SELECT c.secret AS s FROM wide x) l"),
    W.format("max(l.s)", "other o JOIN (SELECT secret AS s FROM wide x) l ON 1 = 1"),
]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("engine", ["postgres", "oracle"])
@pytest.mark.parametrize("sql", DERIVED_LEFT)
def test_off_duckdb_a_derived_table_sees_no_source_beside_it_and_the_name_is_refused(sql, engine, variant):
    # PostgreSQL and Oracle read the name from the enclosing query, claim's (measured); never bound to `other`.
    verdict = _decide(sql, engine, variant)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict


@pytest.mark.parametrize("variant", VARIANTS)
def test_on_duckdb_a_derived_table_reads_the_holder_to_its_left(con, variant):
    verdict = _decide(DERIVED_LEFT[0], "duckdb", variant)
    if variant == "denied":
        # A bare name a denied column of any table of the statement carries is refused by the column rules.
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNAUTHORIZED_COLUMN, verdict
        return
    assert isinstance(verdict, Approved), verdict
    assert con.execute(verdict.target_sql).fetchall() == [("OTHER-SECRET",)]
    assert not _reads_the_protected_value(con, verdict.target_sql)


# --- the refusal says what each place sees, on the engine that runs it --------------------------------

@pytest.mark.parametrize("engine,says,not_says", [
    ("duckdb", "Checked for DuckDB, a join's ON is read as seeing only", "that is not LATERAL"),
    ("duckdb", "a SEMI or ANTI join's right side only in that join's own ON", "that is not LATERAL"),
    ("postgres", "a subquery in a FROM that is not LATERAL none of them", "SEMI"),
    ("oracle", "a LATERAL or an APPLY only the tables before it", "SEMI"),
])
def test_the_refusal_says_what_each_place_sees_on_the_engine(engine, says, not_says):
    verdict = _decide(ON_UNSEEN[0], engine, "none")
    assert isinstance(verdict, Refusal) and "cannot be seen" in verdict.message, verdict
    assert says in verdict.message and not_says not in verdict.message, verdict.message


# --- a derived table reached through a subquery sees that subquery's enclosing FROM ---------------------

DERIVED_REACHED = [
    W.format("count(*)", "other c JOIN wide w ON EXISTS (SELECT 1 FROM (SELECT c.secret AS s FROM wide x) d "
                         "WHERE d.s LIKE 'S1%')"),
    W.format("count(*)", "other c, wide w WHERE EXISTS (SELECT 1 FROM (SELECT c.secret AS s FROM wide x) d "
                         "WHERE d.s LIKE 'S1%')"),
    W.format("max(l.s)", "other c CROSS JOIN LATERAL (SELECT d.s FROM (SELECT c.secret AS s FROM wide x) d) l"),
]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("sql", DERIVED_REACHED)
def test_a_derived_table_inside_a_subquery_binds_the_subquery_s_enclosing_from(con, sql, engine, variant):
    # A derived table in an EXISTS, or inside a LATERAL, reads the query around that subquery, whose `other c` is
    # the nearest `c` (measured on PostgreSQL 16, Oracle Free 23 and DuckDB: other's secret, never claim's).
    if engine == "duckdb":
        assert not _reads_the_protected_value(con, sql)
    verdict = _decide(sql, engine, variant)
    assert isinstance(verdict, Approved), verdict
    if engine == "duckdb":
        assert not _reads_the_protected_value(con, verdict.target_sql)


@pytest.mark.parametrize("engine,named", [("postgres", "PostgreSQL"), ("oracle", "Oracle")])
def test_a_bare_name_a_derived_table_cannot_reach_is_refused_saying_why(engine, named):
    verdict = _decide(DERIVED_LEFT[0], engine, "none")
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict
    assert f"on {named} a subquery in a FROM that is not LATERAL" in verdict.message, verdict.message
    # A name no granted table has keeps the plain words.
    unknown = _decide("SELECT max(l.s) FROM (SELECT nope AS s FROM wide x) l", engine, "none")
    assert isinstance(unknown, Refusal) and "No table in this query has a column" in unknown.message, unknown


@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
def test_a_lateral_in_a_write_s_from_is_refused_naming_it(engine):
    sql = "UPDATE sink SET note = l.n FROM wide w CROSS JOIN LATERAL (SELECT w.note AS n) l WHERE w.id = sink.id"
    verdict = _write(sql, engine, "none", "sink")
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNMODELLED_SOURCE, verdict
    assert "UPDATE ... FROM or a DELETE ... USING that also holds a query" in verdict.message, verdict.message


def test_the_mask_keeps_a_table_masked_for_a_name_bound_two_scopes_out():
    # `c.secret` in the derived table is bound to `other c` a scope out of its own on every engine: the mask keeps
    # claim masked all the same, as for a name bound by the outward walk.
    import sqlglot

    from mnemiq.sql.rls import apply_row_and_mask

    sql = "SELECT (SELECT d.s FROM (SELECT c.secret AS s) d) AS m FROM other c CROSS JOIN claim k"
    for engine in ("postgres", "duckdb"):
        out, _ = apply_row_and_mask(sqlglot.parse_one(sql, read=engine),
                                    AccessPolicy(masked={("claim", "secret")}, policy_schema=FULL), FULL,
                                    dialect=engine)
        assert "NULL AS secret FROM claim" in out.sql(dialect=engine), (engine, out.sql(dialect=engine))


@pytest.mark.parametrize("sql", ["SELECT v.label FROM claim c JOIN (VALUES (1, 'a')) v(id, label) ON v.id = c.id",
                                 "SELECT label FROM claim c JOIN (VALUES (1, 'a')) v(id, label) ON v.id = c.id"])
def test_a_name_read_through_a_values_list_is_refused_naming_the_values_list(sql):
    verdict = _decide(sql, "duckdb", "none")
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNMODELLED_SOURCE, verdict
    assert "values" in verdict.message.lower(), verdict.message


def test_the_refusal_of_a_bare_name_says_to_qualify_it_and_names_the_engine():
    verdict = _decide(ON_UNSEEN[1], "duckdb", "none")
    assert isinstance(verdict, Refusal) and "Qualify it with the alias of a table that place can see" in verdict.message
    visible, policy = _policy("none", "mysql")
    mysql = decide(ON_UNSEEN[1], visible, dialect="mysql", target="mysql", policy=policy)
    assert isinstance(mysql, Refusal) and "Checked for MySQL" in mysql.message, mysql

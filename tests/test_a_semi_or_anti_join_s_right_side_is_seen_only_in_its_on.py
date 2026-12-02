"""A SEMI or ANTI join's right side is seen only in that join's own ON or USING, as measured on DuckDB
1.5: the select list, WHERE, GROUP BY, HAVING, ORDER BY, a window, a later join's ON, a later LATERAL or
derived table and a subquery anywhere in them each look past it, to the enclosing query. A qualifier
naming the right side there, or a bare name it may hold, is refused: bound to nothing, and the guard
does not walk past it either. A parenthesised join or a subquery as the right side is unseen whole.

PostgreSQL and Oracle have no SEMI or ANTI join, and DuckDB none with a side: each is refused there,
with how to write it as EXISTS or NOT EXISTS.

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
from mnemiq.sql.verdict import Approved, Refusal, RefusalCode
from tests.stored_names import as_stored, columns_stored, keyed, policy_columns_stored

FULL = {"claim": {"id", "secret"}, "other": {"id", "note", "secret"}, "wide": {"id", "note"},
        "sink": {"id", "note", "secret"}}
TABLES = tuple(FULL)
VARIANTS = ["none", "hidden", "denied", "masked"]
OUTER = "SELECT c.id, ({}) AS s FROM claim c"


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


def _decide(sql, engine, variant, table="claim"):
    visible, policy = _policy(variant, engine, table)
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


def _invisible(verdict):
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict
    assert "cannot be seen" in verdict.message, verdict.message


# --- DuckDB: the right side outside its own ON ------------------------------------------------------

# Each read on DuckDB returns claim's secret: the name is read past the right side, from the enclosing query.
READ_PAST = [
    OUTER.format("SELECT c.secret FROM wide w SEMI JOIN other c ON true"),
    OUTER.format("SELECT count(*) FROM wide w SEMI JOIN other c ON true WHERE c.secret LIKE 'S1%'"),
    OUTER.format("SELECT max(d.s) FROM wide w SEMI JOIN other c ON true, (SELECT c.secret AS s) d"),
    OUTER.format("SELECT c.secret FROM wide w SEMI JOIN other c USING (id)"),
    OUTER.format("SELECT c.secret FROM wide w ANTI JOIN other c ON false"),
    OUTER.format("SELECT count(*) FROM wide w SEMI JOIN other c ON true JOIN wide x ON c.secret LIKE 'S1%'"),
    OUTER.format("SELECT max(l.s) FROM wide w SEMI JOIN other c ON true CROSS JOIN LATERAL (SELECT c.secret AS s) l"),
    OUTER.format("SELECT count(*) FROM wide w SEMI JOIN other c ON true WHERE EXISTS (SELECT 1 WHERE c.secret LIKE 'S1%')"),
    "SELECT c.id FROM claim c WHERE EXISTS (SELECT 1 FROM wide w SEMI JOIN other c ON true WHERE c.secret LIKE 'S1%')",
    OUTER.format("SELECT (SELECT secret) FROM wide w SEMI JOIN other o ON true"),
    OUTER.format("SELECT secret FROM wide w SEMI JOIN other o ON true"),
    OUTER.format("SELECT c.secret FROM wide w SEMI JOIN ((SELECT id FROM wide) o JOIN other c ON true) ON true"),
    OUTER.format("SELECT c.secret FROM wide w SEMI JOIN (SELECT secret FROM other) c ON true"),
]
# The same places, which DuckDB answers without the protected value or refuses: refused all the same.
UNSEEN_ELSEWHERE = [
    OUTER.format("SELECT count(*) FROM wide w SEMI JOIN other c ON true GROUP BY c.secret"),
    OUTER.format("SELECT w.id FROM wide w SEMI JOIN other c ON true ORDER BY c.secret LIMIT 1"),
    "SELECT (SELECT count(*) FROM wide w SEMI JOIN other c ON true HAVING max(c.secret) LIKE 'S1%') AS s FROM claim c",
    OUTER.format("SELECT count(*) FROM wide w SEMI JOIN other c ON true SEMI JOIN wide x ON c.secret LIKE 'S1%'"),
    OUTER.format("SELECT max(w.id) OVER (PARTITION BY c.secret) FROM wide w SEMI JOIN other c ON true LIMIT 1"),
    "SELECT max(o.secret) FROM wide w SEMI JOIN other o ON true",
    "SELECT count(*) FROM wide w SEMI JOIN other o ON true WHERE secret = 'OTHER-SECRET'",
]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("sql", READ_PAST)
def test_on_duckdb_a_name_read_past_a_semi_join_s_right_side_is_refused(con, sql, variant):
    assert _reads_the_protected_value(con, sql)  # the premise: DuckDB reads claim's, past the right side
    _invisible(_decide(sql, "duckdb", variant))


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("sql", UNSEEN_ELSEWHERE)
def test_on_duckdb_the_right_side_is_unseen_everywhere_but_its_on(sql, variant):
    _invisible(_decide(sql, "duckdb", variant))


def test_on_duckdb_a_star_does_not_list_the_right_side_and_its_qualifier_is_refused(con):
    # The premises: `*` lists the left side alone, and the right side's own qualifier is no source there.
    assert con.execute("SELECT * FROM wide w SEMI JOIN other o ON true").fetchall() == [(1, "WIDE-NOTE")]
    with pytest.raises(duckdb.BinderException):
        con.execute("SELECT o.* FROM wide w SEMI JOIN other o ON true")
    for sql in ("SELECT o.* FROM wide w SEMI JOIN other o ON true",
                "SELECT d.id FROM (SELECT o.* FROM wide w SEMI JOIN other o ON true) d"):
        assert isinstance(_decide(sql, "duckdb", "none"), Refusal), sql
    # A parenthesised join as the right side is no source of the star either: `d.secret` is claim's, outward.
    sql = ("SELECT (SELECT max(d.secret) FROM (SELECT * FROM wide w SEMI JOIN ((SELECT id FROM wide) o "
           "JOIN other c ON true) ON true) d) AS m FROM claim d")
    assert _reads_the_protected_value(con, sql)
    for variant in ("hidden", "denied"):
        assert isinstance(_decide(sql, "duckdb", variant), Refusal), variant


# --- writes --------------------------------------------------------------------------------------

WRITES = [
    ("INSERT INTO sink (id, note) SELECT c.id + 10, (SELECT c.secret FROM wide w SEMI JOIN other c ON true) "
     "FROM claim c", "claim", ("S1",)),
    ("UPDATE sink SET note = (SELECT sink.secret FROM wide w SEMI JOIN other sink ON true) WHERE id = 1", "sink", ("K1",)),
]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("sql,table,copied", WRITES)
def test_on_duckdb_a_write_s_query_reading_past_the_right_side_is_refused(con, sql, table, copied, variant):
    con.execute(sql)
    assert copied in con.execute("SELECT note FROM sink").fetchall()  # the premise: the value is copied
    _invisible(_write(sql, "duckdb", variant, table))


@pytest.mark.parametrize("variant", VARIANTS)
def test_on_duckdb_a_write_s_own_clause_does_not_see_the_right_side(con, variant):
    sql = "UPDATE sink SET note = o.note FROM wide w SEMI JOIN other o ON o.id = w.id WHERE w.id = sink.id"
    with pytest.raises(duckdb.BinderException):
        con.execute(sql)  # the premise: the SET cannot see `o`
    _invisible(_write(sql, "duckdb", variant, "other"))


@pytest.mark.parametrize("variant", VARIANTS)
def test_on_duckdb_a_write_s_own_qualifier_naming_the_right_side_is_refused(con, variant):
    # DuckDB reads the target past the right side of its name; the qualifier names an unseen source all the same.
    sql = "UPDATE sink SET note = sink.secret FROM wide w SEMI JOIN other sink ON true WHERE w.id = 1"
    con.execute(sql)
    assert con.execute("SELECT note FROM sink").fetchall() == [("K1",)]  # the premise: the target's secret
    _invisible(_write(sql, "duckdb", variant, "sink"))


# --- controls: the right side in its own ON is bound there, and checked ---------------------------

SEEN = [
    ("SELECT w.id FROM wide w SEMI JOIN other o ON w.id = o.id", [(1,)]),
    ("SELECT w.id FROM wide w SEMI JOIN other o ON o.secret = 'OTHER-SECRET'", [(1,)]),
    ("SELECT w.id FROM wide w ANTI JOIN other o ON o.id = w.id", []),
    ("SELECT w.id FROM wide w SEMI JOIN other o USING (id)", [(1,)]),
    ("SELECT w.id FROM wide w SEMI JOIN (SELECT id, secret FROM other) o ON o.secret = 'OTHER-SECRET'", [(1,)]),
    (OUTER.format("SELECT count(*) FROM wide w SEMI JOIN other c ON c.secret = 'OTHER-SECRET'"), [(1, 1)]),
    (OUTER.format("SELECT count(*) FROM wide w SEMI JOIN other o ON secret = 'OTHER-SECRET'"), [(1, 1)]),
    ("SELECT w.id FROM other p JOIN wide w ON true SEMI JOIN wide o ON p.secret = 'OTHER-SECRET'", [(1,)]),
]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("sql,rows", SEEN)
def test_on_duckdb_a_name_the_right_side_holds_in_its_own_on_is_bound_there(con, sql, rows, variant):
    verdict = _decide(sql, "duckdb", variant)
    if variant in ("denied", "masked") and isinstance(verdict, Refusal) and " secret" in sql.replace(".secret", ""):
        # A bare name a denied or masked column of any table of the statement carries may be refused by the
        # column rules, whichever table it binds to.
        assert verdict.code in (RefusalCode.UNAUTHORIZED_COLUMN, RefusalCode.MASKED_COLUMN_IN_PREDICATE), verdict
        return
    assert isinstance(verdict, Approved), verdict
    assert con.execute(verdict.target_sql).fetchall() == rows
    assert not _reads_the_protected_value(con, verdict.target_sql)


@pytest.mark.parametrize("variant", ["hidden", "denied", "masked"])
def test_on_duckdb_the_right_side_s_own_withheld_column_is_still_refused_in_its_on(variant):
    verdict = _decide("SELECT w.id FROM wide w SEMI JOIN claim c ON c.secret = 'S1'", "duckdb", variant)
    assert isinstance(verdict, Refusal) and "cannot be seen" not in verdict.message, verdict


@pytest.mark.parametrize("engine", ["duckdb", "postgres", "oracle"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_the_same_read_as_exists_is_approved(engine, variant):
    for sql in ("SELECT w.id FROM wide w WHERE EXISTS (SELECT 1 FROM other o WHERE o.id = w.id)",
                "SELECT w.id FROM wide w WHERE NOT EXISTS (SELECT 1 FROM other o WHERE o.id = w.id)"):
        assert isinstance(_decide(sql, engine, variant), Approved), sql


# --- engines with no SEMI or ANTI join ------------------------------------------------------------

NOT_THEIR_SYNTAX = [
    "SELECT w.id FROM wide w SEMI JOIN other o ON w.id = o.id",
    "SELECT w.id FROM wide w ANTI JOIN other o ON w.id = o.id",
    "SELECT w.id FROM wide w SEMI JOIN other o USING (id)",
    "SELECT w.id FROM wide w LEFT SEMI JOIN other o ON w.id = o.id",
    "SELECT o.id FROM wide w RIGHT ANTI JOIN other o ON w.id = o.id",
    OUTER.format("SELECT c.secret FROM wide w SEMI JOIN other c ON true"),
]


@pytest.mark.parametrize("engine,named", [("postgres", "PostgreSQL"), ("oracle", "Oracle")])
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("sql", NOT_THEIR_SYNTAX)
def test_a_semi_or_anti_join_is_refused_where_the_engine_has_none(sql, engine, named, variant):
    verdict = _decide(sql, engine, variant)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNMODELLED_SOURCE, verdict
    assert f"not supported on {named}" in verdict.message and "EXISTS" in verdict.message, verdict.message


@pytest.mark.parametrize("engine", ["postgres", "oracle"])
def test_a_write_s_semi_join_is_refused_where_the_engine_has_none(engine):
    sql = ("INSERT INTO sink (id, note) SELECT w.id, w.note FROM wide w SEMI JOIN other o ON o.id = w.id")
    verdict = _write(sql, engine, "none", "claim")
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNMODELLED_SOURCE, verdict


@pytest.mark.parametrize("sql", [
    "SELECT w.id FROM wide w LEFT SEMI JOIN other o ON w.id = o.id",
    "SELECT o.id FROM wide w RIGHT SEMI JOIN other o ON w.id = o.id",
    "SELECT o.id FROM wide w RIGHT ANTI JOIN other o ON w.id = o.id",
])
def test_on_duckdb_a_semi_or_anti_join_with_a_side_is_refused(con, sql):
    with pytest.raises(duckdb.ParserException):
        con.execute(sql)  # the premise: not DuckDB's syntax
    verdict = _decide(sql, "duckdb", "none")
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNMODELLED_SOURCE, verdict
    assert "EXISTS" in verdict.message, verdict.message


# --- the column rules and the mask, on their own ----------------------------------------------------

def test_the_column_rules_read_a_reference_past_the_right_side_as_any_table_s():
    import sqlglot

    from mnemiq.sql.cls import check_cls

    refused = check_cls(sqlglot.parse_one(READ_PAST[0], read="duckdb"),
                        AccessPolicy(denied={("claim", "secret")}, policy_schema=FULL), "duckdb")
    assert refused is not None and refused.code is RefusalCode.UNAUTHORIZED_COLUMN, refused


def test_the_mask_keeps_claim_masked_for_a_reference_past_the_right_side():
    import sqlglot

    from mnemiq.sql.rls import apply_row_and_mask

    out, _ = apply_row_and_mask(sqlglot.parse_one(READ_PAST[0], read="duckdb"),
                                AccessPolicy(masked={("claim", "secret")}, policy_schema=FULL), FULL, dialect="duckdb")
    assert "NULL AS secret FROM claim" in out.sql(dialect="duckdb"), out.sql(dialect="duckdb")


def test_a_star_qualified_by_the_right_side_is_bound_to_nothing():
    # On its own, as the star rules refuse the statement first: the qualifier names no source of the star.
    import sqlglot

    from mnemiq.sql.scope import INVISIBLE_SOURCE, column_tables

    tree = sqlglot.parse_one("SELECT w.id FROM wide w WHERE EXISTS (SELECT o.* FROM wide x SEMI JOIN other o ON true)",
                             read="duckdb")
    star = next(column for column in tree.find_all(sqlglot.exp.Column) if isinstance(column.this, sqlglot.exp.Star))
    assert column_tables(tree, "duckdb", FULL).get(id(star)) == INVISIBLE_SOURCE

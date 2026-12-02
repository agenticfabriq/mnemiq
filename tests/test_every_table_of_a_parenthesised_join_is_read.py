"""Every table of a parenthesised join is read, at any depth, by the star rule and the row rules.

sqlglot reads `((SELECT id FROM other) o JOIN claim r ON ...)` as a subquery with no alias around
`o`, and `o` carries the group's joins; a group nested in a group nests the same way, and an alias
on the group (`(...) g`, which Oracle does not accept) wraps it once more. PostgreSQL 16, DuckDB
1.5 and Oracle Free 23 all accept a parenthesised join and expand a `*` over it to every table of
the group (measured), so a star over one reads each table's columns, and is refused where any of
them is a base table, as a star over the same join unparenthesised is.

`claim.secret` is the withheld column throughout.
"""
from __future__ import annotations

import duckdb
import pytest

from mnemiq.sql.decide import decide
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.verdict import Approved, Refusal, RefusalCode
from tests.stored_names import as_stored, columns_stored, keyed, policy_columns_stored

FULL = {"claim": {"id", "secret"}, "other": {"id", "note"}}
ENGINES = ["duckdb", "postgres", "oracle"]
VARIANTS = ["none", "hidden", "denied", "masked"]


def _decide(sql, engine, variant, **policy):
    visible = {table: set(names) for table, names in FULL.items()}
    if variant == "hidden":
        visible["claim"].discard("secret")
    claim = "CLAIM" if engine == "oracle" else "claim"
    if variant in ("denied", "masked"):
        policy[variant] = {(claim, "secret")}
    if "row_filters" in policy:
        policy["row_filters"] = {claim: text for text in policy["row_filters"].values()}
    # On Oracle every name as Oracle stores it unquoted, so the statement's lowercase names read them.
    return decide(as_stored(sql, engine, *FULL), columns_stored(keyed(visible, engine, *FULL), engine), dialect=engine,
                  target=engine, policy=policy_columns_stored(AccessPolicy(**policy, policy_schema=keyed(FULL, engine, *FULL)),
                                                              engine, "id", "note", "secret"))


@pytest.fixture
def con():
    con = duckdb.connect()
    con.execute("CREATE TABLE claim (id INT, secret VARCHAR); INSERT INTO claim VALUES (1, 'CLAIM-SECRET'), (9, 'NINE')")
    con.execute("CREATE TABLE other (id INT, note VARCHAR); INSERT INTO other VALUES (1, 'OTHER-NOTE')")
    return con


STARS_OVER_A_GROUP = [
    "SELECT * FROM ((SELECT id FROM other) o JOIN claim r ON 1 = 1)",
    "SELECT r.* FROM ((SELECT id FROM other) o JOIN claim r ON 1 = 1)",
    "SELECT * FROM ((SELECT id AS oid FROM other) JOIN claim r ON 1 = 1)",
    "SELECT * FROM (((SELECT id FROM other) o JOIN claim r ON 1 = 1) JOIN other p ON 1 = 1)",
    "SELECT * FROM ((SELECT id FROM other) o JOIN ((SELECT note FROM other) p JOIN claim r ON 1 = 1) ON 1 = 1)",
    "SELECT r.* FROM ((SELECT id FROM other) o JOIN ((SELECT note FROM other) p JOIN claim r ON 1 = 1) ON 1 = 1)",
    "SELECT x.* FROM (SELECT * FROM ((SELECT id AS oid FROM other) o JOIN claim r ON 1 = 1)) x",
]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("sql", STARS_OVER_A_GROUP)
def test_a_star_over_a_parenthesised_join_reads_every_table_of_it(sql, engine, variant):
    verdict = _decide(sql, engine, variant)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.SELECT_STAR, verdict


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("engine", ["duckdb", "postgres"])  # Oracle accepts no alias on a join
@pytest.mark.parametrize("sql", [
    "SELECT g.* FROM ((SELECT id AS oid FROM other) o JOIN claim r ON 1 = 1) g",
    "SELECT * FROM ((SELECT id AS oid FROM other) o JOIN claim r ON 1 = 1) g",
])
def test_a_star_over_an_aliased_parenthesised_join_reads_every_table_of_it(sql, engine, variant):
    verdict = _decide(sql, engine, variant)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.SELECT_STAR, verdict


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("engine", ["duckdb", "postgres"])  # the engines that read a source's name as its row
@pytest.mark.parametrize("sql", [
    "SELECT r FROM ((SELECT id FROM other) o JOIN claim r ON 1 = 1)",
    "SELECT o.id FROM ((SELECT id FROM other) o JOIN claim r ON 1 = 1) ORDER BY r",
])
def test_a_table_of_a_parenthesised_join_named_as_a_row_is_refused(sql, engine, variant):
    verdict = _decide(sql, engine, variant)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.SELECT_STAR, verdict


def test_a_row_named_after_a_table_of_a_parenthesised_join_is_not_read_as_another_table_s_column(con):
    # A granted column elsewhere spelled like the group's alias does not make the name a column
    # here: the engine reads `r` as claim's row, as it does for the same join unparenthesised.
    con.execute("CREATE TABLE wide (id INT, r INT); INSERT INTO wide VALUES (1, 7)")
    schema = {"claim": {"id", "secret"}, "wide": {"id", "r"}}
    sql = "SELECT r FROM ((SELECT id FROM wide) o JOIN claim r ON 1 = 1)"
    assert "CLAIM-SECRET" in str(con.execute(sql).fetchall())
    for visible in ({"claim": {"id"}, "wide": {"id", "r"}}, schema):
        verdict = decide(sql, visible, dialect="duckdb", target="duckdb",
                         policy=AccessPolicy(policy_schema=schema))
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.SELECT_STAR, verdict


# A parenthesised join with an alias of its own is one source holding every table's columns on
# PostgreSQL and DuckDB (Oracle refuses the alias): refused, since a name read through the alias is
# not read table by table. Without the alias the same join is read (the controls below).
ALIASED_JOINS = [
    "SELECT g.secret FROM ((SELECT id AS oid FROM other) o JOIN claim r ON 1 = 1) g",
    "SELECT secret FROM ((SELECT id AS oid FROM other) o JOIN claim r ON 1 = 1) g",
    "SELECT g.oid FROM ((SELECT id AS oid FROM other) o JOIN claim r ON 1 = 1) g",
    "SELECT w.id FROM other w JOIN ((SELECT id AS oid FROM other) o JOIN claim r ON 1 = 1) g ON 1 = 1",
    "SELECT g.secret FROM (((SELECT id AS oid FROM other) o JOIN claim r ON 1 = 1)) g",
]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
@pytest.mark.parametrize("sql", ALIASED_JOINS)
def test_a_parenthesised_join_with_an_alias_of_its_own_is_refused(sql, engine, variant):
    verdict = _decide(sql, engine, variant)
    assert isinstance(verdict, Refusal), verdict


def test_a_name_read_through_an_aliased_parenthesised_join_is_refused_beside_a_granted_twin(con):
    # `other` grants a `secret` of its own; claim's is hidden. The engine reads claim's.
    con.execute("CREATE TABLE twin (id INT, secret VARCHAR); INSERT INTO twin VALUES (1, 'TWIN')")
    schema = {"claim": {"id", "secret"}, "twin": {"id", "secret"}}
    for sql in ("SELECT g.secret FROM ((SELECT id AS tid FROM twin) o JOIN claim r ON 1 = 1) g",
                "SELECT secret FROM ((SELECT id AS tid FROM twin) o JOIN claim r ON 1 = 1) g"):
        assert "CLAIM-SECRET" in str(con.execute(sql).fetchall())
        for engine in ("duckdb", "postgres"):
            verdict = decide(sql, {"claim": {"id"}, "twin": {"id", "secret"}}, dialect=engine,
                             target=engine, policy=AccessPolicy(policy_schema=schema))
            assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNMODELLED_SOURCE, verdict


def test_the_premise_each_engine_expands_a_star_over_a_parenthesised_join(con):
    rows = con.execute("SELECT * FROM ((SELECT id FROM other) o JOIN claim r ON o.id = r.id)").fetchall()
    assert rows == [(1, 1, "CLAIM-SECRET")]


# --- controls ---------------------------------------------------------------------------------

@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("sql,rows", [
    ("SELECT o.id, r.id FROM ((SELECT id FROM other) o JOIN claim r ON o.id = r.id)", [(1, 1)]),
    ("SELECT o.* FROM ((SELECT id FROM other) o JOIN claim r ON o.id = r.id)", [(1,)]),
    ("SELECT o.* FROM (SELECT id FROM other) w JOIN ((SELECT id FROM other) o JOIN claim r ON o.id = r.id) "
     "ON w.id = o.id", [(1,)]),
    ("SELECT count(*) FROM ((SELECT id FROM other) o JOIN claim r ON o.id = r.id)", [(1,)]),
    ("SELECT x.oid FROM (SELECT * FROM ((SELECT id AS oid FROM other) o JOIN claim r ON o.oid = r.id)) x",
     [(1,)]),
])
def test_a_parenthesised_join_read_through_granted_columns_is_approved(con, sql, rows, engine, variant):
    verdict = _decide(sql, engine, variant)
    assert isinstance(verdict, Approved), verdict
    if engine == "duckdb":
        assert con.execute(verdict.target_sql).fetchall() == rows


@pytest.mark.parametrize("engine", ENGINES)
def test_a_withheld_column_of_a_parenthesised_join_is_refused_or_masked(con, engine):
    sql = "SELECT r.secret FROM ((SELECT id FROM other) o JOIN claim r ON o.id = r.id)"
    assert _decide(sql, engine, "hidden").code is RefusalCode.UNKNOWN_COLUMN
    assert _decide(sql, engine, "denied").code is RefusalCode.UNAUTHORIZED_COLUMN
    masked = _decide(sql, engine, "masked")
    assert isinstance(masked, Approved), masked
    if engine == "duckdb":
        assert con.execute(masked.target_sql).fetchall() == [(None,)]


@pytest.mark.parametrize("engine", ENGINES)
def test_a_row_filter_reaches_a_table_inside_a_parenthesised_join(con, engine):
    sql = "SELECT r.id FROM ((SELECT id FROM other) o JOIN claim r ON 1 = 1)"
    verdict = _decide(sql, engine, "none", row_filters={"claim": "id > 5"})
    assert isinstance(verdict, Approved), verdict
    assert "id > 5" in verdict.target_sql.replace("ID", "id")
    if engine == "duckdb":
        assert con.execute(verdict.target_sql).fetchall() == [(9,)]


@pytest.mark.parametrize("engine", ENGINES)
def test_a_star_qualified_by_a_derived_table_of_a_parenthesised_join_reads_that_table(con, engine):
    # The derived table first in the join goes by its own alias, `o`, and `o.*` expands claim.
    sql = ("SELECT x.secret FROM (SELECT o.* FROM ((SELECT * FROM claim) o JOIN (SELECT id AS wid FROM other) w "
           "ON 1 = 1)) x")
    assert "CLAIM-SECRET" in str(con.execute(sql).fetchall())
    assert _decide(sql, engine, "hidden").code is RefusalCode.UNKNOWN_COLUMN
    assert _decide(sql, engine, "denied").code is RefusalCode.UNAUTHORIZED_COLUMN
    masked = _decide(sql, engine, "masked")
    assert isinstance(masked, Approved), masked
    if engine == "duckdb":
        assert con.execute(masked.target_sql).fetchall() == [(None,), (None,)]


# A parenthesised join that starts with a table, in parentheses of any depth: PostgreSQL, DuckDB
# and Oracle accept it (measured), and it is refused, saying so, never rewritten without its joins.
STARTS_WITH_A_TABLE = [
    "SELECT r.id FROM ((claim r JOIN other o ON r.id = o.id))",
    "SELECT r.secret, o.note FROM ((claim r JOIN other o ON r.id = o.id))",
    "SELECT r.id FROM (claim r JOIN other o ON r.id = o.id)",
    "SELECT r.id FROM (((claim r JOIN other o ON r.id = o.id)))",
    "SELECT x.oid FROM (SELECT id AS oid FROM other) x JOIN ((claim r JOIN other o ON r.id = o.id)) ON 1 = 1",
]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("sql", STARTS_WITH_A_TABLE)
def test_a_parenthesised_join_that_starts_with_a_table_is_refused_as_unsupported(sql, engine, variant):
    for policy in ({}, {"row_filters": {"claim": "id > 0"}}):
        verdict = _decide(sql, engine, variant, **policy)
        assert isinstance(verdict, Refusal), verdict
        if variant == "hidden" and "secret" in sql:
            # the column check, which runs first, refuses the hidden column by name
            assert verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict
            continue
        assert verdict.code is RefusalCode.UNMODELLED_SOURCE, verdict
        assert "not supported" in verdict.message and "without the parentheses" in verdict.message, verdict


def test_the_premise_a_parenthesised_join_that_starts_with_a_table_runs(con):
    assert con.execute(STARTS_WITH_A_TABLE[1]).fetchall() == [("CLAIM-SECRET", "OTHER-NOTE")]

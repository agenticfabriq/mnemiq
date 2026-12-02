"""A qualifier, a star's qualifier and an alias bind to a source by the name the ENGINE reads each by.

An unquoted alias is folded as the engine folds it and a quoted one is kept as written where quoting
keeps case: on PostgreSQL `"O"` and `o` are two aliases, on Oracle `"o"` and `O` are two, and on
DuckDB, which folds quoted names too, each pair is one alias written twice (`identifiers.py` holds
the rules). Measured on PostgreSQL 16, DuckDB 1.5 and Oracle Free 23: where the two are two names,
each qualifier reads its own source; where they are one, a qualifier naming it is ambiguous and the
engine refuses the reference (DuckDB, Oracle) or the statement (PostgreSQL). So a qualifier binds
only the source the engine reads it as, and one naming two sources is refused.

`claim.secret` is the withheld column throughout; `other` has a `secret` of its own, granted.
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
ENGINES = ["duckdb", "postgres", "oracle"]
VARIANTS = ["hidden", "denied", "masked"]


def _visible(variant):
    visible = {table: set(names) for table, names in FULL.items()}
    if variant == "hidden":
        visible["claim"].discard("secret")
    return visible


def _policy(variant, engine):
    kinds = {"denied": {"denied": {("claim", "secret")}}, "masked": {"masked": {("claim", "secret")}}}
    policy = AccessPolicy(**kinds.get(variant, {}), policy_schema=keyed(FULL, engine, *FULL))
    if engine == "oracle":
        stored = "CLAIM"
        policy.denied = {(stored, c) for _, c in policy.denied}
        policy.masked = {(stored, c) for _, c in policy.masked}
    return policy_columns_stored(policy, engine)


def _decide(sql, engine, variant):
    # On Oracle every name as Oracle stores it unquoted, so the statement's lowercase names read them.
    return decide(as_stored(sql, engine, *FULL), columns_stored(keyed(_visible(variant), engine, *FULL), engine),
                  dialect=engine, target=engine, policy=_policy(variant, engine))


@pytest.fixture
def con():
    con = duckdb.connect()
    con.execute("CREATE TABLE claim (id INT, secret VARCHAR); INSERT INTO claim VALUES (1, 'CLAIM-SECRET')")
    con.execute("CREATE TABLE other (id INT, note VARCHAR, secret VARCHAR); "
                "INSERT INTO other VALUES (1, 'OTHER-NOTE', 'OTHER-SECRET')")
    return con


def _withheld(verdict, variant, alias_as_written):
    """The withheld column is refused, or, masked, approved with claim read through its mask under
    the alias as written."""
    if variant == "hidden":
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict
    elif variant == "denied":
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNAUTHORIZED_COLUMN, verdict
    elif isinstance(verdict, Approved):
        sql = verdict.target_sql
        assert "NULL AS secret" in sql.replace("SECRET", "secret"), sql
        assert f") AS {alias_as_written} " in sql or f") {alias_as_written} " in sql, sql
    else:
        assert verdict.code is RefusalCode.MASKED_COLUMN_IN_PREDICATE, verdict


def _ambiguous(verdict):
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict
    assert "more than one source" in verdict.message, verdict.message


# A star's qualifier inside a derived table: written alike, two names on one engine and one name
# (written twice) on the others. (sql, the engines reading two names, the alias claim goes by)
THROUGH_A_QUALIFIED_STAR = [
    ('SELECT x.secret FROM (SELECT o.* FROM other "O" JOIN claim o ON "O".id = o.id) x', {"postgres"}, "o"),
    ('SELECT x.secret FROM (SELECT "O".* FROM claim "O" JOIN other o ON "O".id = o.id) x', {"postgres"}, '"O"'),
    ('SELECT x.secret FROM (SELECT O.* FROM other "o" JOIN claim O ON "o".id = O.id) x', {"oracle"}, "O"),
    ('SELECT x.secret FROM (SELECT "o".* FROM claim "o" JOIN other O ON "o".id = O.id) x', {"oracle"}, '"o"'),
]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("sql,two_names,alias", THROUGH_A_QUALIFIED_STAR)
def test_a_star_s_qualifier_reads_only_the_source_the_engine_names(sql, two_names, alias, engine, variant):
    verdict = _decide(sql, engine, variant)
    if engine in two_names:
        _withheld(verdict, variant, alias)
    else:
        _ambiguous(verdict)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("sql,two_names,alias", THROUGH_A_QUALIFIED_STAR)
def test_a_star_s_qualifier_naming_one_alias_written_twice_is_refused_ungoverned_too(sql, two_names, alias, engine):
    if engine in two_names:
        pytest.skip("two names on this engine")
    _ambiguous(decide(as_stored(sql, engine, *FULL), keyed(FULL, engine, *FULL), dialect=engine, target=engine))


# A star in the statement's own projection whose qualifier names a base table on the engine.
TOP_LEVEL_STARS = [
    'SELECT O.* FROM (SELECT id FROM other) "O" JOIN claim o ON 1 = 1',
    'SELECT o.* FROM (SELECT id FROM other) "o" JOIN claim O ON 1 = 1',
]


@pytest.mark.parametrize("variant", ["none", *VARIANTS])
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("sql", TOP_LEVEL_STARS)
def test_a_projected_star_is_read_through_the_source_its_qualifier_names(sql, engine, variant):
    verdict = _decide(sql, engine, variant)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.SELECT_STAR, verdict


@pytest.mark.parametrize("sql,engine", [
    ('SELECT "O".* FROM (SELECT id FROM other) "O" JOIN claim o ON 1 = 1', "postgres"),
    ('SELECT "o".* FROM (SELECT id FROM other) "o" JOIN claim O ON 1 = 1', "oracle"),
])
@pytest.mark.parametrize("variant", VARIANTS)
def test_a_projected_star_over_the_derived_source_it_names_is_approved(sql, engine, variant):
    verdict = _decide(sql, engine, variant)
    assert isinstance(verdict, Approved), verdict


# A qualified column whose qualifier is one alias written twice: ambiguous, as the engine reads it.
@pytest.mark.parametrize("variant", ["none", *VARIANTS])
@pytest.mark.parametrize("sql,engines", [
    ('SELECT o.secret FROM other "O" JOIN claim o ON 1 = 1', ["duckdb", "oracle"]),
    ('SELECT o.id FROM other "O" JOIN claim o ON 1 = 1', ["duckdb", "oracle"]),
    ('SELECT O.secret FROM other "o" JOIN claim O ON 1 = 1', ["duckdb", "postgres"]),
])
def test_a_qualified_column_naming_one_alias_written_twice_is_refused(sql, engines, variant):
    for engine in engines:
        _ambiguous(_decide(sql, engine, variant))


# A bare column the shape check qualifies with a source of its name: never with a qualifier the
# engine reads otherwise, and never past a second source that holds the column.
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("sql", [
    'SELECT id FROM other "id" JOIN claim ID ON 1 = 1',
    'SELECT id FROM other "ID" JOIN claim id ON 1 = 1',
])
def test_a_bare_column_two_sources_hold_is_never_qualified_with_one_of_them(sql, engine):
    verdict = _decide(sql, engine, "none")
    assert isinstance(verdict, Refusal), verdict
    shaped = check_shape(as_stored(sql, engine, *FULL), dialect=engine, executes_as=engine,
                         columns=keyed(FULL, engine, *FULL))
    assert isinstance(shaped, Refusal), shaped.sql(dialect=engine)


# --- controls: one alias, and two aliases the engine tells apart ------------------------------

@pytest.mark.parametrize("variant", ["none", *VARIANTS])
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("sql", [
    "SELECT x.note FROM (SELECT o.* FROM other o) x",
    "SELECT x.note FROM (SELECT l.* FROM other l JOIN claim o ON l.id = o.id) x",
    "SELECT x.id FROM (SELECT o.* FROM other l JOIN claim o ON l.id = o.id) x",
])
def test_one_alias_or_two_distinct_aliases_are_approved(con, sql, engine, variant):
    verdict = _decide(sql, engine, variant)
    assert isinstance(verdict, Approved), verdict
    if engine == "duckdb":
        assert "CLAIM-SECRET" not in str(con.execute(verdict.target_sql).fetchall())


@pytest.mark.parametrize("variant", ["none", *VARIANTS])
@pytest.mark.parametrize("sql,engine", [
    ('SELECT x.note FROM (SELECT "O".* FROM other "O" JOIN claim o ON "O".id = o.id) x', "postgres"),
    ('SELECT x.id FROM (SELECT o.* FROM other "O" JOIN claim o ON "O".id = o.id) x', "postgres"),
    ('SELECT "O".secret FROM other "O" JOIN claim o ON "O".id = o.id', "postgres"),
    ('SELECT x.note FROM (SELECT "o".* FROM other "o" JOIN claim O ON "o".id = O.id) x', "oracle"),
    ('SELECT x.id FROM (SELECT O.* FROM other "o" JOIN claim O ON "o".id = O.id) x', "oracle"),
    ('SELECT "o".secret FROM other "o" JOIN claim O ON "o".id = O.id', "oracle"),
])
def test_two_aliases_written_alike_are_two_sources_where_the_engine_reads_two(sql, engine, variant):
    verdict = _decide(sql, engine, variant)
    assert isinstance(verdict, Approved), verdict


def test_the_premise_duckdb_reads_a_quoted_and_an_unquoted_alias_as_one(con):
    with pytest.raises(duckdb.BinderException, match="Ambiguous reference"):
        con.execute('SELECT o.* FROM other "O" JOIN claim o ON "O".id = o.id').fetchall()
    # an unambiguous bare column is still read
    assert con.execute('SELECT note FROM other "O" JOIN claim o ON 1 = 1').fetchall() == [("OTHER-NOTE",)]


# --- each check, called on its own, reads a qualifier two sources go by as either source --------

AMBIGUOUS_ON_DUCKDB = 'SELECT o.secret FROM claim "O" JOIN other o ON 1 = 1'


def test_the_column_check_on_its_own_reads_an_ambiguous_qualifier_as_either_source():
    import sqlglot

    from mnemiq.sql.cls import check_cls

    tree = sqlglot.parse_one(AMBIGUOUS_ON_DUCKDB, read="duckdb")
    refused = check_cls(tree, AccessPolicy(denied={("claim", "secret")}), "duckdb")
    assert refused is not None and refused.code is RefusalCode.UNAUTHORIZED_COLUMN, refused


def test_the_mask_on_its_own_reads_an_ambiguous_qualifier_as_either_source():
    import sqlglot

    from mnemiq.sql.rls import apply_row_and_mask

    tree = sqlglot.parse_one(AMBIGUOUS_ON_DUCKDB, read="duckdb")
    out, _ = apply_row_and_mask(tree, AccessPolicy(masked={("claim", "secret")}, policy_schema=FULL),
                                FULL, dialect="duckdb")
    assert "NULL AS secret FROM claim" in out.sql(dialect="duckdb"), out.sql(dialect="duckdb")


@pytest.mark.parametrize("variant", ["none", *VARIANTS])
def test_a_qualifier_bound_outward_to_one_alias_written_twice_is_refused(variant):
    # The inner `o` exposes no `secret`, so the engine looks for `o` a scope out, where two
    # sources go by it.
    sql = 'SELECT (SELECT o.secret FROM (SELECT 1 AS x) o) AS s FROM other "O" JOIN claim o ON 1 = 1'
    _ambiguous(_decide(sql, "duckdb", variant))


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("sql,engine,alias", [
    ('SELECT secret FROM claim "C" CROSS JOIN (SELECT id AS x FROM other) d', "postgres", '"C"'),
    ('SELECT secret FROM claim "c" CROSS JOIN (SELECT id AS x FROM other) d', "oracle", '"c"'),
    ('SELECT secret FROM claim "C" CROSS JOIN (SELECT id AS x FROM other) d', "duckdb", '"C"'),
])
def test_a_bare_column_reads_the_table_under_a_quoted_alias_beside_a_derived_table(sql, engine, alias, variant):
    _withheld(_decide(sql, engine, variant), variant, alias)


@pytest.mark.parametrize("variant", ["none", *VARIANTS])
@pytest.mark.parametrize("sql,engines", [
    ('SELECT o.* FROM (SELECT id FROM other) "O" JOIN (SELECT id FROM claim) o ON 1 = 1', ["duckdb", "oracle"]),
    ('SELECT O.* FROM (SELECT id FROM other) "o" JOIN (SELECT id FROM claim) O ON 1 = 1', ["duckdb", "postgres"]),
])
def test_a_projected_star_naming_one_alias_written_twice_is_refused(sql, engines, variant):
    for engine in engines:
        verdict = _decide(sql, engine, variant)
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.SELECT_STAR, (engine, verdict)


@pytest.mark.parametrize("sql,engine,qualified", [
    ('SELECT secret FROM (SELECT id FROM other) "SECRET" JOIN claim secret ON 1 = 1', "duckdb", None),
    ('SELECT secret FROM (SELECT id FROM other) "SECRET" JOIN claim SECRET ON 1 = 1', "oracle", None),
    ('SELECT secret FROM (SELECT id FROM other) "SECRET" JOIN claim secret ON 1 = 1', "postgres", "secret.secret"),
])
def test_a_bare_column_is_qualified_only_with_a_name_its_holder_alone_goes_by(sql, engine, qualified):
    shaped = check_shape(as_stored(sql, engine, *FULL), dialect=engine, executes_as=engine,
                         columns=keyed(FULL, engine, *FULL))
    if qualified is None:
        assert isinstance(shaped, Refusal) and shaped.code is RefusalCode.SELECT_STAR, shaped
    else:
        assert not isinstance(shaped, Refusal), shaped
        assert shaped.sql(dialect=engine).startswith(f"SELECT {qualified} "), shaped.sql(dialect=engine)


def test_a_bare_name_two_sources_fold_to_is_read_as_the_table_s_row():
    # On PostgreSQL an unquoted `C` is `c`, claim's row, and not the derived table `"C"`: a
    # predicate on it reads claim's values (measured). `other` has a column `c`, so the name is
    # one a granted table holds, and only the row rule can refuse it.
    schema = {"claim": {"id", "secret"}, "other": {"id", "c"}}
    for sql in ('SELECT c.id FROM claim c JOIN (SELECT id AS x FROM other) "C" ON 1 = 1 WHERE C IS NOT NULL',
                'SELECT c.id FROM (SELECT id AS x FROM other) "C" JOIN claim c ON 1 = 1 WHERE C IS NOT NULL'):
        shaped = check_shape(sql, dialect="postgres", executes_as="postgres", columns=schema)
        assert isinstance(shaped, Refusal) and shaped.code is RefusalCode.SELECT_STAR, (sql, shaped)

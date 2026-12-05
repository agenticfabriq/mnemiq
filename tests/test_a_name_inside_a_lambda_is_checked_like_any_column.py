"""A name inside a lambda is checked like any column, and a lambda is accepted only where its names are its own.

- A lambda whose parameter has the name of a table, an alias or a CTE of the statement, or of a FROM item the
  engine names itself, is refused with the advice to rename the parameter; so is a lambda beside a FROM item
  written without an alias.
- A field of the parameter read with a dot is approved only where no source of the statement has, or may have, a
  column of the parameter's name and no part of the path names a source; read with brackets (`x['f']`) or in
  parentheses (`(x).f`) it is the parameter's, as is the parameter alone.
- Every other name inside a lambda is a column, checked as any column is (grant, deny, mask); so is every name on
  either side of a JSON arrow.
- A name standing for a value that is neither a column nor a lambda's parameter is refused, and so is reduce(...).

Lambdas run on DuckDB. On PostgreSQL only a one-parameter list_filter is accepted, with each reference to its
parameter spelled as declared and a field read as `(x).f`; on Oracle no lambda is. A lambda whose body holds a
query is refused on every engine. The statement as rendered for its engine meets the same rules.

`claim.secret` is the protected column, `sx.x` (a struct) or `sx.y` where a statement names `sx`, `sink.secret`
in the writes; `wide.c` is a JSON column.
"""
from __future__ import annotations

import duckdb
import pytest

from mnemiq.authz.grants import GrantSet
from mnemiq.sql.decide import decide
from mnemiq.sql.decide_write import decide_write
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.verdict import Approved, Refusal, RefusalCode

FULL = {"claim": {"id", "secret", "tags"}, "wide": {"id", "note", "c"}, "sx": {"id", "x", "y"},
        "sink": {"id", "note", "secret"}, "lowx": {"id", "x"}, "acct": {"id", "opened"}}
VARIANTS = ["none", "hidden", "denied", "masked"]
WITHHELD = ["hidden", "denied", "masked"]
E = "[{'secret': 'ELEM', 'f': 'ELEM-F'}]"

NAMED_LIKE_A_SOURCE = [
    "SELECT c.id, list_transform([1], c -> c.secret)[1] AS v FROM claim c WHERE c.id = 1",
    "SELECT list_filter(x.tags, x -> x.secret = 'S1') AS f FROM claim x",
    f"SELECT list_transform({E}, claim -> claim.secret) AS v FROM claim",
    f"SELECT list_transform({E}, C -> c.secret) AS v FROM claim c",
    f"SELECT list_transform({E}, \"c\" -> c.secret) AS v FROM claim c",
    f"SELECT list_transform({E}, c -> c) AS v FROM claim c",
    f"SELECT (SELECT list_transform({E}, c -> c.secret) FROM wide w) AS v FROM claim c",
    f"SELECT list_transform([{E}], y -> list_transform(y, c -> c.secret)) AS v FROM claim c",
    f"SELECT list_transform({E}, c -> list_transform([1], z -> c.secret)) AS v FROM claim c",
    f"SELECT count(*) FROM claim c WHERE list_filter({E}, c -> c.secret LIKE 'S%') <> []",
    f"SELECT count(*) FROM wide w JOIN claim c ON len(list_filter({E}, c -> c.secret LIKE 'S%')) > 0",
    f"SELECT c.id FROM claim c ORDER BY list_transform({E}, c -> c.secret)",
    f"SELECT row_number() OVER (ORDER BY list_transform({E}, c -> c.secret)) AS r FROM claim c",
    f"SELECT count(*) FROM claim c GROUP BY list_transform({E}, c -> c.secret)",
    f"SELECT count(*) FROM claim c HAVING max(list_transform({E}, c -> c.secret)[1]) = 'S1'",
    "SELECT list_reduce(['a', 'b'], (c, y) -> c.secret || y) AS v FROM claim c",
    f"SELECT list_transform({E}, (x, c) -> c.secret) AS v FROM claim c",
    f"SELECT list_transform({E}, LAMBDA c: c.secret) AS v FROM claim c",
    f"SELECT list_transform({E}, d -> d.secret) AS v FROM (SELECT secret FROM claim) d",
    f"WITH d AS (SELECT secret FROM claim) SELECT list_transform({E}, d -> d.secret) AS v FROM d",
]
FIELD_OF_A_COLUMN_S_NAME = [  # sx.x protected
    f"SELECT list_transform({E}, x -> x.f) AS v FROM sx",
    f"SELECT count(*) FROM sx WHERE list_transform({E}, x -> x.f)[1] = 'SX-F'",
    f"SELECT list_transform({E}, x -> x.f) AS v FROM sx s",
    f"SELECT list_transform({E}, x -> x.f) AS v FROM (SELECT x FROM sx) d",
    f"SELECT list_transform({E}, q -> q.f) AS v FROM (SELECT x AS q FROM sx) d",
    f"SELECT list_transform({E}, x -> x.f) AS v FROM (SELECT * FROM sx) d",
    f"SELECT list_transform({E}, q -> q.f) AS v FROM (SELECT x FROM sx) d(q)",
    f"WITH d(q) AS (SELECT x FROM sx) SELECT list_transform({E}, q -> q.f) AS v FROM d",
]
SOURCE_COLUMNS_UNLISTED = [  # a source whose columns are not listed: any of them may have the parameter's name
    f"SELECT list_transform({E}, x -> x.f) AS v FROM read_csv('sx.csv') AS t",
    f"SELECT list_transform({E}, col0 -> col0.f) AS v FROM (VALUES ({{'f': 'V'}})) v",
]
PATH_NAMING_A_SOURCE = [  # claim.secret protected
    "SELECT list_transform([{'claim': {'secret': 'E'}}], main -> main.claim.secret) AS v FROM claim",
    "SELECT list_transform([{'claim': 'E'}], main -> main.claim) AS v FROM claim",
    "SELECT list_transform([{'main': {'claim': {'secret': 'E'}}}], memory -> memory.main.claim.secret) AS v "
    "FROM claim",
]
CHECKED_AS_COLUMNS = [  # claim.secret protected: approved with none, refused withheld
    "SELECT list_transform([1], x -> secret) AS v FROM claim c",
    "SELECT list_transform([1], x -> c.secret) AS v FROM claim c",
    "SELECT list_filter(c.tags, x -> x = secret) AS v FROM claim c",
    f"SELECT [c.secret FOR c IN {E}] AS v FROM claim c",
]
WRITES = [  # (sql, protected table)
    ("UPDATE sink SET note = list_transform([1], c -> c.secret)[1] FROM claim c WHERE c.id = sink.id", "claim"),
    ("INSERT INTO sink (id, note) SELECT 2, list_transform([1], c -> c.secret)[1] FROM claim c", "claim"),
    (f"UPDATE sink SET note = list_transform({E}, sink -> sink.secret)[1] WHERE id = 1", "sink"),
    (f"INSERT INTO sink VALUES (1, 'N', 'X') ON CONFLICT (id) DO UPDATE SET note = "
     f"list_transform({E}, excluded -> excluded.secret)[1]", "sink"),
]
CONTROLS = [  # (sql, protected table, protected column): approved under every variant, answer unchanged
    ("SELECT list_transform([1, 2], x -> x + 1) AS v FROM claim c", "claim", "secret"),
    (f"SELECT list_transform({E}, x -> x.secret) AS v FROM claim c", "claim", "secret"),
    ("SELECT list_filter(c.tags, x -> x = 'T1') AS f FROM claim c", "claim", "secret"),
    ("SELECT c.id, list_transform(c.tags, t -> t || 'x') AS v FROM claim c", "claim", "secret"),
    ("SELECT list_transform([[1]], y -> list_transform(y, z -> z + 1)) AS v FROM claim c", "claim", "secret"),
    ("SELECT list_filter(c.tags, x -> array_length(list_filter(c.tags, y -> y = x)) > 0) AS v FROM claim c",
     "claim", "secret"),
    ("SELECT list_transform(['ELEM-Y'], y -> y) AS v FROM sx", "sx", "y"),
    ("SELECT count(*) FROM sx WHERE list_transform(['ELEM-Y'], y -> y)[1] = 'ELEM-Y'", "sx", "y"),
    (f"SELECT list_transform({E}, x -> (x).f) AS v FROM sx", "sx", "x"),
    (f"SELECT list_transform({E}, x -> x['f']) AS v FROM sx", "sx", "x"),
]
NOT_ON_POSTGRES = [
    "SELECT list_transform(c.tags, x -> x) AS v FROM claim c",
    "SELECT array_apply(c.tags, x -> x) AS v FROM claim c",
    "SELECT list_reduce(c.tags, (a, b) -> a || b) AS v FROM claim c",
    "SELECT list_filter(c.tags, (x, i) -> i > 1) AS v FROM claim c",
]
HOLDS_A_QUERY = [  # sx.x protected
    "SELECT list_filter(c.tags, x -> EXISTS (SELECT 1 FROM sx s WHERE x = 'SX')) AS v FROM claim c",
    "SELECT list_filter(c.tags, t -> t IN (SELECT y FROM sx)) AS v FROM claim c",
]
POSTGRES_READS_ANOTHER_NAME = [
    "SELECT list_filter(c.tags, x -> x.f = 'a') AS v FROM claim c",
    "SELECT list_filter(c.tags, \"X\" -> X = 'T1') AS v FROM claim c",
    "SELECT list_filter(c.tags, x -> \"X\" = 'T1') AS v FROM claim c",
]


def _policy(variant, table, column):
    visible = {name: set(columns) for name, columns in FULL.items()}
    kinds = {}
    if variant == "hidden":
        visible[table].discard(column)
    elif variant in ("denied", "masked"):
        kinds[variant] = {(table, column)}
    return visible, AccessPolicy(**kinds, policy_schema={name: set(columns) for name, columns in FULL.items()})


def _decide(sql, engine, variant, table="claim", column="secret", dialect="duckdb"):
    visible, policy = _policy(variant, table, column)
    return decide(sql, visible, dialect=dialect, target=engine, policy=policy)


def _write(sql, engine, variant, table):
    visible, policy = _policy(variant, table, "secret")
    return decide_write(sql, visible, GrantSet(frozenset(visible), writable=frozenset({"sink"})), policy=policy,
                        dialect="duckdb", target=engine, writes_enabled=True)


@pytest.fixture
def con():
    con = duckdb.connect()
    con.execute("CREATE TABLE claim (id INT, secret VARCHAR, tags VARCHAR[]); "
                "INSERT INTO claim VALUES (1, 'S1', ['T1', 'T2'])")
    con.execute("CREATE TABLE wide (id INT, note VARCHAR, c JSON); "
                "INSERT INTO wide VALUES (1, 'W', '{\"S1\": \"yes\", \"S2\": \"no\"}')")
    con.execute("CREATE TABLE acct (id INT, opened TIMESTAMP); INSERT INTO acct VALUES (1, '2020-01-01 05:00:00')")
    con.execute("CREATE TABLE sx (id INT, x STRUCT(f VARCHAR), y VARCHAR); "
                "INSERT INTO sx VALUES (1, {'f': 'SX-F'}, 'SX-Y')")
    return con


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("sql", NAMED_LIKE_A_SOURCE)
def test_a_lambda_s_parameter_named_like_a_source_is_refused(sql, variant):
    verdict = _decide(sql, "duckdb", variant)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict
    assert "Rename the lambda's parameter" in verdict.message, verdict.message


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("sql", NAMED_LIKE_A_SOURCE)
def test_a_lambda_s_parameter_named_like_a_source_is_refused_on_postgres(sql, variant):
    assert isinstance(_decide(sql, "postgres", variant), Refusal)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("sql", FIELD_OF_A_COLUMN_S_NAME)
def test_a_dotted_field_of_a_parameter_named_like_a_column_is_refused(sql, variant):
    verdict = _decide(sql, "duckdb", variant, table="sx", column="x")
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict
    assert "Rename the lambda's parameter" in verdict.message, verdict.message


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("sql", SOURCE_COLUMNS_UNLISTED)
def test_a_dotted_field_beside_a_source_whose_columns_are_not_listed_is_refused(sql, variant):
    verdict = _decide(sql, "duckdb", variant, table="sx", column="x")
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict
    assert "cannot be listed" in verdict.message and "brackets" in verdict.message, verdict.message


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("sql", PATH_NAMING_A_SOURCE)
def test_a_dotted_path_through_a_parameter_naming_a_source_is_refused(sql, variant):
    verdict = _decide(sql, "duckdb", variant)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict


@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
@pytest.mark.parametrize("sql", CHECKED_AS_COLUMNS)
def test_every_other_name_inside_a_lambda_is_approved_where_granted(sql, engine):
    if engine == "postgres" and "list_filter" not in sql:
        pytest.skip("not a lambda PostgreSQL runs")
    assert isinstance(_decide(sql, engine, "none"), Approved)


@pytest.mark.parametrize("variant", WITHHELD)
@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
@pytest.mark.parametrize("sql", CHECKED_AS_COLUMNS)
def test_every_other_name_inside_a_lambda_is_checked_like_any_column(sql, engine, variant):
    verdict = _decide(sql, engine, variant)
    assert isinstance(verdict, Refusal), verdict
    assert verdict.code in (RefusalCode.UNKNOWN_COLUMN, RefusalCode.UNAUTHORIZED_COLUMN,
                            RefusalCode.MASKED_COLUMN_IN_PREDICATE, RefusalCode.UNMODELLED_CALL), verdict


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
@pytest.mark.parametrize("sql,table", WRITES)
def test_a_write_s_lambda_named_like_a_source_is_refused(sql, table, engine, variant):
    verdict = _write(sql, engine, variant, table)
    assert isinstance(verdict, Refusal), verdict
    if engine == "duckdb":  # refused as written, before its rendering is read back
        assert verdict.message.startswith("The lambda's parameter"), verdict.message


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("sql,table,column", CONTROLS)
def test_a_lambda_over_its_own_parameter_is_approved_and_reads_no_column(con, sql, table, column, variant):
    verdict = _decide(sql, "duckdb", variant, table=table, column=column)
    assert isinstance(verdict, Approved), verdict
    answers = []
    for value in ("S1", "S2"):
        if (table, column) == ("sx", "x"):
            con.execute("UPDATE sx SET x = {'f': ?}", [value])
        else:
            con.execute(f"UPDATE {table} SET {column} = ?", [value])
        answers.append(con.execute(verdict.target_sql).fetchall())
    assert answers[0] == answers[1], answers


@pytest.mark.parametrize("variant", VARIANTS)
def test_list_filter_runs_on_postgres_as_a_subquery_over_its_list(variant):
    verdict = _decide("SELECT list_filter(c.tags, x -> x = 'T1') AS f FROM claim c", "postgres", variant)
    assert isinstance(verdict, Approved), verdict
    assert "UNNEST(c.tags) AS _t0(x) WHERE x = 'T1'" in verdict.target_sql, verdict.target_sql
    nested = "SELECT list_filter(c.tags, x -> array_length(list_filter(c.tags, y -> y = x)) > 0) AS v FROM claim c"
    verdict = _decide(nested, "postgres", variant)
    assert isinstance(verdict, Approved) and "AS _t1(y) WHERE y = x" in verdict.target_sql, verdict


@pytest.mark.parametrize("sql", NOT_ON_POSTGRES)
def test_a_lambda_postgres_does_not_run_as_one_is_refused_there(sql):
    verdict = _decide(sql, "postgres", "none")
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNMODELLED_CALL, verdict
    assert "PostgreSQL" in verdict.message, verdict.message


@pytest.mark.parametrize("sql", [NOT_ON_POSTGRES[0], NOT_ON_POSTGRES[3]])
def test_those_lambdas_are_approved_on_duckdb(sql):
    assert isinstance(_decide(sql, "duckdb", "none"), Approved)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
@pytest.mark.parametrize("sql", HOLDS_A_QUERY)
def test_a_lambda_whose_body_holds_a_query_is_refused(sql, engine, variant):
    verdict = _decide(sql, engine, variant, table="sx", column="x")
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNMODELLED_CALL, verdict


@pytest.mark.parametrize("sql", POSTGRES_READS_ANOTHER_NAME)
def test_a_parameter_postgres_reads_as_another_name_is_refused_there(sql):
    verdict = _decide(sql, "postgres", "none")
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict


def test_a_field_of_the_parameter_on_postgres_is_refused_naming_the_spelling_it_takes():
    verdict = _decide(POSTGRES_READS_ANOTHER_NAME[0], "postgres", "none")
    assert "(x).field" in verdict.message, verdict.message
    verdict = _decide("SELECT list_filter(c.tags, x -> (x).f = 'a') AS v FROM claim c", "postgres", "none")
    assert isinstance(verdict, Approved) and "WHERE (x).f = 'a'" in verdict.target_sql, verdict


@pytest.mark.parametrize("dialect", ["duckdb", "oracle"])
@pytest.mark.parametrize("sql", ["SELECT list_filter(c.tags, x -> x = 'T1') AS f FROM claim c",
                                 "SELECT list_transform([1, 2], x -> x + 1) AS v FROM claim c"])
def test_a_lambda_is_refused_on_oracle(sql, dialect):
    visible = {"CLAIM": {"ID", "SECRET", "TAGS"}}
    verdict = decide(sql.replace("claim", "CLAIM"), visible, dialect=dialect, target="oracle",
                     policy=AccessPolicy(policy_schema=visible))
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNMODELLED_CALL, verdict
    assert "Oracle" in verdict.message, verdict.message


def test_a_value_inside_a_lambda_that_is_neither_its_parameter_nor_a_column_is_refused():
    # The parser makes an Identifier of a reference to a lambda's parameter and a Column of every other name, so a
    # bare Identifier no enclosing lambda declares is a name none of the checks binds: refused, never passed.
    import sqlglot
    from sqlglot import exp

    from mnemiq.sql.lambdas import check_lambdas
    from mnemiq.sql.scope import known_columns

    tree = sqlglot.parse_one("SELECT list_transform(c.tags, x -> x) AS v FROM claim c", read="duckdb")
    tree.find(exp.Lambda).set("this", exp.to_identifier("secret"))
    verdict = check_lambdas(tree, "duckdb", known_columns(FULL, AccessPolicy(policy_schema=FULL)))
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict


OTHER_READS_THROUGH_A_NAME = [  # outside a lambda: a field, a bracket, an arrow or a call over a source's name
    "SELECT (c).secret AS v FROM claim c",
    "SELECT c['secret'] AS v FROM claim c",
    "SELECT struct_extract(c, 'secret') AS v FROM claim c",
    "SELECT concat(c -> 'secret') AS v FROM claim c",
    "SELECT c.secret.lower() AS v FROM claim c",
    "SELECT c.secret.f AS v FROM claim c",
    "SELECT (c.secret).f AS v FROM claim c",
    "SELECT {'a': c.secret}.a AS v FROM claim c",
]


@pytest.mark.parametrize("variant", WITHHELD)
@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
@pytest.mark.parametrize("sql", OTHER_READS_THROUGH_A_NAME)
def test_a_read_through_a_source_s_name_outside_a_lambda_is_checked_too(sql, engine, variant):
    assert isinstance(_decide(sql, engine, variant), Refusal)


# Every name on either side of a JSON arrow is a column (claim.secret protected; wide.c is JSON).
ARROW_READS = [
    "SELECT concat(c -> c.secret) AS v FROM claim c, wide w",
    "SELECT count(*) AS n FROM claim c, wide w WHERE concat(c -> c.secret) = '\"yes\"'",
    "SELECT coalesce(c -> c.secret, 'z') AS v FROM claim c, wide w",
    "SELECT list_value(c -> c.secret) AS v FROM claim c, wide w",
    "SELECT upper(c -> c.secret) AS v FROM claim c, wide w",
    "SELECT to_json(c -> c.secret) AS v FROM claim c, wide w",
    "SELECT struct_pack(a := c -> c.secret) AS v FROM claim c, wide w",
    "SELECT concat(LAMBDA c: c.secret) AS v FROM claim c, wide w",
]
ARROW_WRITES = [
    "UPDATE sink SET note = concat(c -> c.secret) FROM claim c, wide w WHERE c.id = sink.id",
    "INSERT INTO sink (id, note) SELECT 2, concat(c -> c.secret) FROM claim c, wide w",
]
ARROW_CONTROLS = [  # approved under every variant of claim.secret, the answer unchanged by it
    "SELECT w.c -> 'S1' AS v FROM wide w",
    "SELECT w.c ->> '$.S1' AS v FROM wide w",
    "SELECT concat(w.c -> 'S1') AS v FROM claim c, wide w",
    "SELECT concat(c -> 'S1') AS v FROM claim k, wide w",
]
# A FROM item the engine names itself (claim.secret protected).
ENGINE_NAMED = [
    f"SELECT list_transform({E}, unnamed_subquery -> unnamed_subquery.secret) AS v FROM (SELECT * FROM claim)",
    f"SELECT list_transform({E}, unnamed_subquery -> unnamed_subquery.secret) AS v FROM (FROM claim)",
    f"SELECT list_transform({E}, unnamed_subquery -> unnamed_subquery.secret) AS v "
    "FROM (SELECT COLUMNS('sec.*') FROM claim)",
    f"SELECT list_transform({E}, unnamed_subquery -> unnamed_subquery.secret) AS v "
    "FROM wide w JOIN (SELECT * FROM claim) ON true",
    f"WITH q AS (SELECT list_transform({E}, unnamed_subquery -> unnamed_subquery.secret) AS v "
    "FROM (SELECT * FROM claim)) SELECT v FROM q",
    "SELECT list_filter([1, 2], unnamed_subquery -> unnamed_subquery.secret = 'S1') AS v FROM (SELECT * FROM claim)",
    "SELECT count(*) AS n FROM (SELECT * FROM claim) "
    "WHERE len(list_filter([1], unnamed_subquery -> unnamed_subquery.secret = 'S1')) > 0",
    f"SELECT list_transform({E}, unnamed_subquery2 -> unnamed_subquery2.secret) AS v "
    "FROM (SELECT note FROM wide), (SELECT * FROM claim)",
    f"SELECT list_transform({E}, unnamed_subquery -> unnamed_subquery.secret) AS v FROM (SELECT * FROM claim) d",
]
BESIDE_AN_UNALIASED_ITEM = [
    "SELECT list_transform([1, 2], x -> x + 1) AS v FROM (SELECT * FROM claim)",
    "SELECT list_transform([1, 2], x -> x + 1) AS v FROM (VALUES (1))",
    "SELECT list_transform([1, 2], x -> x + 1) AS v FROM range(2)",
    "SELECT list_transform([1, 2], x -> x + 1) AS v FROM wide w JOIN (SELECT * FROM claim) ON true",
    "UPDATE sink SET note = 'x' FROM (SELECT id FROM claim) WHERE list_transform([1], x -> x + 1)[1] = 2",
    "DELETE FROM sink USING (SELECT id FROM claim) WHERE list_transform([1], x -> x + 1)[1] = 2 AND sink.id = 1",
]
REDUCE = [
    "SELECT reduce(c.tags, x -> x, (a, b) -> a) AS v FROM claim c",
    "SELECT reduce(c.tags, c -> c.secret, (a, b) -> a) AS v FROM claim c",
]


@pytest.mark.parametrize("variant", WITHHELD)
@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
@pytest.mark.parametrize("sql", ARROW_READS)
def test_every_name_on_either_side_of_a_json_arrow_is_checked_as_a_column(sql, engine, variant):
    verdict = _decide(sql, engine, variant)
    assert isinstance(verdict, Refusal), verdict
    assert verdict.code in (RefusalCode.UNKNOWN_COLUMN, RefusalCode.UNAUTHORIZED_COLUMN,
                            RefusalCode.MASKED_COLUMN_IN_PREDICATE), verdict


@pytest.mark.parametrize("dialect", ["postgres", "oracle"])
@pytest.mark.parametrize("variant", WITHHELD)
@pytest.mark.parametrize("sql", ARROW_READS[:3])
def test_a_json_arrow_read_in_another_dialect_is_checked_too(sql, variant, dialect):
    assert isinstance(_decide(sql, "postgres", variant, dialect=dialect), Refusal)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
@pytest.mark.parametrize("sql", ARROW_WRITES)
def test_a_write_s_json_arrow_is_checked_as_columns(sql, engine, variant):
    verdict = _write(sql, engine, variant, "claim")
    if variant == "none":
        return  # granted: the write may be approved
    assert isinstance(verdict, Refusal), verdict


def test_a_json_arrow_over_a_granted_column_reads_as_the_engine_reads_it(con):
    # `c` names claim and is wide's JSON column too, so DuckDB may read `c.secret` as that column's field: claim is
    # renamed apart, and `secret` read from it by its new name.
    verdict = _decide(ARROW_READS[0], "duckdb", "none")
    assert isinstance(verdict, Approved) and "w.c -> mnemiq_alias.secret" in verdict.target_sql, verdict
    assert con.execute(verdict.target_sql).fetchall() == [('"yes"',)]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("sql", ARROW_CONTROLS)
def test_an_ordinary_json_arrow_is_approved(con, sql, variant):
    verdict = _decide(sql, "duckdb", variant)
    assert isinstance(verdict, Approved), verdict
    answers = []
    for value in ("S1", "S2"):
        con.execute("UPDATE claim SET secret = ?", [value])
        answers.append(con.execute(verdict.target_sql).fetchall())
    assert answers[0] == answers[1], answers
    assert isinstance(_decide(sql, "postgres", variant), Approved)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("sql", ENGINE_NAMED)
def test_a_parameter_named_like_a_from_item_the_engine_names_is_refused(sql, variant):
    verdict = _decide(sql, "duckdb", variant)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict
    assert "Rename the lambda's parameter" in verdict.message, verdict.message


@pytest.mark.parametrize("sql", BESIDE_AN_UNALIASED_ITEM)
def test_a_lambda_beside_a_from_item_without_an_alias_is_refused(sql):
    verdict = (_write(sql, "duckdb", "none", "claim") if sql.startswith(("UPDATE", "DELETE"))
               else _decide(sql, "duckdb", "none"))
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict
    assert "an alias" in verdict.message, verdict.message


def test_the_same_lambda_beside_aliased_items_is_approved():
    for sql in ("SELECT list_transform([1, 2], x -> x + 1) AS v FROM (SELECT * FROM claim) d",
                "SELECT list_transform([1, 2], x -> x + 1) AS v FROM claim"):
        assert isinstance(_decide(sql, "duckdb", "none"), Approved), sql


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("sql", REDUCE)
def test_reduce_is_refused(sql, variant):
    verdict = _decide(sql, "duckdb", variant)
    assert isinstance(verdict, Refusal), verdict
    if sql == REDUCE[0]:  # the second reads a table's whole row through its arrow, refused as such first
        assert verdict.code is RefusalCode.UNMODELLED_CALL and verdict.message.startswith("reduce(...)"), verdict


def test_a_lambda_the_printer_writes_for_the_target_meets_the_rules():
    # DuckDB's printer writes array_construct_compact as a list_filter over a lambda of its own.
    verdict = _decide("SELECT array_construct_compact(_u.id, _u.secret) AS v FROM claim _u", "duckdb", "none")
    assert isinstance(verdict, Refusal) and verdict.message.startswith("The statement as rendered for DuckDB"), verdict
    verdict = _decide("SELECT array_construct_compact(c.id, c.id) AS v FROM claim c", "duckdb", "none")
    assert isinstance(verdict, Approved) and "LAMBDA" in verdict.target_sql, verdict


def test_a_dotted_name_outside_a_lambda_that_is_no_column_is_refused():
    import sqlglot
    from sqlglot import exp

    from mnemiq.sql.lambdas import check_lambdas
    from mnemiq.sql.scope import known_columns

    tree = sqlglot.parse_one("SELECT c.id AS v FROM claim c", read="duckdb")
    tree.find(exp.Column).replace(exp.Dot(this=exp.to_identifier("c"), expression=exp.to_identifier("secret")))
    verdict = check_lambdas(tree, "duckdb", known_columns(FULL, AccessPolicy(policy_schema=FULL)))
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict


def test_a_name_a_lambda_inside_an_arrow_declares_again_stays_that_lambda_s():
    # `c.k` inside the inner lambda is its parameter's field, not wide's column `c`: a dotted field of a parameter
    # named like a column, refused as such.
    verdict = _decide("SELECT coalesce(c -> to_json(list_transform([{'k': 1}], c -> c.k)), 'z') AS v FROM wide w",
                      "duckdb", "none")
    assert isinstance(verdict, Refusal) and "Rename the lambda's parameter" in verdict.message, verdict


@pytest.mark.parametrize("variant", VARIANTS)
def test_a_lambda_the_printer_writes_under_a_policy_meets_the_rules_too(variant):
    verdict = _decide("SELECT array_construct_compact(_u.id, _u.id) AS v FROM claim _u", "duckdb", variant)
    assert isinstance(verdict, Refusal) and verdict.message.startswith("The statement as rendered for DuckDB"), verdict


def test_a_lambda_the_printer_writes_for_a_write_meets_the_rules():
    verdict = _write("UPDATE sink SET note = to_json(array_construct_compact(_u.id, _u.id)) FROM claim _u "
                     "WHERE _u.id = sink.id", "duckdb", "none", "claim")
    assert isinstance(verdict, Refusal) and verdict.message.startswith("The statement as rendered for DuckDB"), verdict
    verdict = _write("UPDATE sink SET note = to_json(array_construct_compact(c.id, c.id)) FROM claim c "
                     "WHERE c.id = sink.id", "duckdb", "none", "claim")
    assert not isinstance(verdict, Refusal) and "LAMBDA _u" in verdict.target_sql, verdict



# A name in a named argument's value or under an alias is a value too; a query on an arrow's right side is refused.
_BY_KWARG = "(SELECT CASE WHEN contains(concat(a => c), ': S1}') THEN 'S1' ELSE 'S2' END FROM claim c)"
_BY_ALIAS = "(SELECT CASE WHEN contains(concat(z), ': S1}') THEN 'S1' ELSE 'S2' END FROM (SELECT c AS z FROM claim c) q)"
ARROW_QUERY_READS = [form.format(r=right) for right in (_BY_KWARG, _BY_ALIAS) for form in (
    "SELECT concat(c -> {r}) AS v FROM wide w",
    "SELECT count(*) AS n FROM wide w WHERE concat(c -> {r}) = '\"yes\"'",
    "SELECT coalesce(c -> {r}, 'z') AS v FROM wide w",
)]
ARROW_QUERY_WRITES = [form.format(r=right) for right in (_BY_KWARG, _BY_ALIAS) for form in (
    "INSERT INTO sink (id, note) SELECT 2, concat(c -> {r}) FROM wide w",
    "UPDATE sink SET note = concat(c -> {r}) FROM wide w WHERE w.id = sink.id",
)]
KWARG_AND_ALIAS_CONTROLS = [  # approved under every variant of claim.secret
    "SELECT concat(a => c.id) AS v FROM claim c",
    "SELECT c.id AS z FROM claim c",
    "SELECT struct_pack(a := c.id) AS v FROM claim c",
    "SELECT list_transform(c.tags, t -> concat(a => t)) AS v FROM claim c",
]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
@pytest.mark.parametrize("sql", ARROW_QUERY_READS)
def test_a_query_on_the_right_of_a_json_arrow_is_refused(sql, engine, variant):
    verdict = _decide(sql, engine, variant)
    assert isinstance(verdict, Refusal), verdict


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
@pytest.mark.parametrize("sql", ARROW_QUERY_WRITES)
def test_a_write_s_query_on_the_right_of_a_json_arrow_is_refused(sql, engine, variant):
    assert isinstance(_write(sql, engine, variant, "claim"), Refusal)


def test_a_query_on_the_right_of_an_arrow_is_refused_whatever_it_reads():
    verdict = _decide("SELECT concat(w.c -> (SELECT 'S1')) AS v FROM wide w", "duckdb", "none")
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNMODELLED_CALL, verdict
    assert "right side of a JSON arrow" in verdict.message, verdict.message


@pytest.mark.parametrize("variant", VARIANTS)
def test_a_parameter_spelled_otherwise_in_a_named_argument_is_refused_on_postgres(variant):
    sql = ("SELECT list_filter(c.tags, \"X\" -> make_interval(secs => X) > INTERVAL '1 second') AS v "
           "FROM claim c CROSS JOIN lowx l")
    verdict = _decide(sql, "postgres", variant, table="lowx", column="x")
    assert isinstance(verdict, Refusal) and "declared as" in verdict.message, verdict


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("sql", KWARG_AND_ALIAS_CONTROLS)
def test_a_named_argument_and_an_alias_outside_an_arrow_are_approved(con, sql, variant):
    verdict = _decide(sql, "duckdb", variant)
    assert isinstance(verdict, Approved), verdict
    answers = []
    for value in ("S1", "S2"):
        con.execute("UPDATE claim SET secret = ?", [value])
        answers.append(con.execute(verdict.target_sql).fetchall())
    assert answers[0] == answers[1], answers


# Where an Identifier is a name, by the slot it fills; every other slot holds a value.
NAME_SLOTS = [  # (statement read as DuckDB, the Identifier's name, its parent's type, its slot)
    ("SELECT c.id FROM claim c", "id", "Column", "this"),
    ("SELECT c.id FROM claim c", "c", "Column", "table"),
    ("SELECT s.claim.id FROM s.claim", "s", "Column", "db"),
    ("SELECT d.s.claim.id FROM d.s.claim", "d", "Column", "catalog"),
    ("SELECT 1 FROM s.claim", "claim", "Table", "this"),
    ("SELECT 1 FROM s.claim", "s", "Table", "db"),
    ("SELECT 1 FROM d.s.claim", "d", "Table", "catalog"),
    ("SELECT 1 FROM claim c", "c", "TableAlias", "this"),
    ("SELECT 1 FROM claim c(a, b)", "a", "TableAlias", "columns"),
    ("SELECT 1 AS y", "y", "Alias", "alias"),
    ("SELECT list_transform([1], x -> x) FROM claim", "x", "Lambda", "expressions"),
    ("SELECT {'a': 1}.a", "a", "Dot", "expression"),
    ("SELECT \"f\"() FROM claim", "f", "Anonymous", "this"),
    ("SELECT struct_pack(a := 1)", "a", "PropertyEQ", "this"),
    ("SELECT CAST(x AS STRUCT(a INT)) FROM claim", "a", "ColumnDef", "this"),
    ("INSERT INTO sink (id, note) VALUES (1, 'n')", "id", "Schema", "expressions"),
    ("SELECT 1 FROM claim JOIN wide USING (id)", "id", "Join", "using"),
    ("SELECT sum(id) OVER w FROM claim WINDOW w AS (ORDER BY id)", "w", "Window", "alias"),
    ("SELECT sum(id) OVER w FROM claim WINDOW w AS (ORDER BY id)", "w", "Window", "this"),
    ("SELECT k.n FROM c CROSS JOIN LATERAL unnest(c.a, c.b) WITH ORDINALITY AS k(a, b, n)", "n", "Unnest", "offset"),
    ("SELECT [x FOR x IN [1]]", "x", "Comprehension", "expression"),
    ("SELECT id COLLATE \"C\" FROM claim", "C", "Collate", "expression"),
]
VALUE_SLOTS = [  # an Identifier the parse leaves in a value slot (a lambda's parameter, an arrow's left side)
    ("SELECT list_transform(l, x -> concat(a => x)) FROM claim", "x", "Kwarg", "expression"),
    ("SELECT list_transform(l, x -> struct_pack(a := x)) FROM claim", "x", "PropertyEQ", "expression"),
    ("SELECT list_transform(l, x -> x) FROM claim", "x", "Lambda", "this"),
    ("SELECT list_transform(l, x -> x.f) FROM claim", "x", "Dot", "this"),
    ("SELECT list_transform(l, x -> x[1]) FROM claim", "x", "Bracket", "this"),
    ("SELECT list_transform(l, x -> (x)) FROM claim", "x", "Paren", "this"),
    ("SELECT list_transform(l, x -> x = 1) FROM claim", "x", "EQ", "this"),
    ("SELECT concat(c -> (SELECT c AS z)) FROM claim", "c", "Alias", "this"),
]


def _slot(sql, name, parent, key):
    import sqlglot
    from sqlglot import exp

    for ident in sqlglot.parse_one(sql, read="duckdb").find_all(exp.Identifier):
        if ident.name == name and type(ident.parent).__name__ == parent and ident.arg_key == key:
            return ident
    raise AssertionError(f"no {name} in {parent}.{key}")


@pytest.mark.parametrize("sql,name,parent,key", NAME_SLOTS)
def test_an_identifier_in_a_name_slot_names_something(sql, name, parent, key):
    from mnemiq.sql.reading import names_a_value

    assert not names_a_value(_slot(sql, name, parent, key))


@pytest.mark.parametrize("sql,name,parent,key", VALUE_SLOTS)
def test_an_identifier_in_any_other_slot_stands_for_a_value(sql, name, parent, key):
    from mnemiq.sql.reading import names_a_value

    assert names_a_value(_slot(sql, name, parent, key))



# A bare word the engine may read as a column where it is no keyword the engine reads there; a name the printer
# writes from a string.
WORD_READ_AS_A_COLUMN = [  # (sql, protected table, protected column)
    ("SELECT time_bucket(INTERVAL 1 DAY, TIMESTAMPTZ '2020-01-01 05:00:00+00', secret) AS v FROM claim", "claim",
     "secret"),
    ("SELECT time_bucket(INTERVAL 1 DAY, TIMESTAMPTZ '2020-01-01 05:00:00+00', \"secret\") AS v FROM claim", "claim",
     "secret"),
    ("SELECT count(*) AS n FROM claim WHERE time_bucket(INTERVAL 1 DAY, TIMESTAMPTZ '2020-01-01 05:00:00+00', secret) "
     "IS NOT NULL", "claim", "secret"),
    ("SELECT list_transform([1], x -> time_bucket(INTERVAL 1 DAY, TIMESTAMPTZ '2020-01-01 05:00:00+00', secret)) AS v "
     "FROM claim", "claim", "secret"),
    ("SELECT time_bucket(INTERVAL 1 DAY, TIMESTAMP '2030-01-01 00:00:00', opened) AS v FROM acct", "acct", "opened"),
    ("SELECT date_bin(INTERVAL '1 day', TIMESTAMP '2030-01-01 00:00:00', opened) AS v FROM acct", "acct", "opened"),
    ("SELECT count(*) AS n FROM acct WHERE time_bucket(INTERVAL 1 DAY, TIMESTAMP '2030-01-01 00:00:00', opened) "
     "< TIMESTAMP '2029-12-31 10:00:00'", "acct", "opened"),
    ("SELECT dynamic_identifier('secret') AS v FROM claim", "claim", "secret"),
]
WORD_WRITES = [
    ("INSERT INTO sink (id, note) SELECT 2, CAST(time_bucket(INTERVAL 1 DAY, TIMESTAMPTZ '2020-01-01 05:00:00+00', "
     "secret) AS VARCHAR) FROM claim", "claim"),
]
KEYWORD_CONTROLS = [  # (sql, protected table, protected column): approved under every variant, answer unchanged
    ("SELECT time_bucket(INTERVAL 1 DAY, a.opened, TIMESTAMP '2020-01-01 03:00:00') AS v FROM acct a", "claim",
     "secret"),
    ("SELECT time_bucket(INTERVAL 1 DAY, a.opened, INTERVAL 3 HOUR) AS v FROM acct a", "claim", "secret"),
    ("SELECT date_trunc('day', a.opened) AS v FROM acct a", "claim", "secret"),
    ("SELECT date_trunc(day, a.opened) AS v FROM acct a", "claim", "secret"),
    ("SELECT EXTRACT(year FROM a.opened) AS v FROM acct a", "claim", "secret"),
    ("SELECT a.opened + INTERVAL 1 DAY AS v FROM acct a", "claim", "secret"),
    ("SELECT date_diff('day', a.opened, a.opened) AS v FROM acct a", "claim", "secret"),
    ("SELECT count(*) AS n FROM acct a TABLESAMPLE 100%", "claim", "secret"),
    ("SELECT c.id FROM claim c ORDER BY ALL", "claim", "secret"),
    ("SELECT w.note FROM wide w ORDER BY w.note COLLATE nocase", "claim", "secret"),
]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
@pytest.mark.parametrize("sql,table,column", WORD_READ_AS_A_COLUMN)
def test_a_word_the_engine_reads_as_a_column_is_refused(sql, table, column, engine, variant):
    if engine == "postgres" and "list_transform" in sql:
        pytest.skip("no lambda but list_filter runs on PostgreSQL")
    verdict = _decide(sql, engine, variant, table=table, column=column)
    assert isinstance(verdict, Refusal), verdict


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("sql", ["SELECT date_bin(INTERVAL '1 day', opened, secret) AS v FROM claim, acct"])
def test_a_word_read_as_a_column_is_refused_read_as_postgres(sql, variant):
    assert isinstance(_decide(sql, "postgres", variant, dialect="postgres"), Refusal)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
@pytest.mark.parametrize("sql,table", WORD_WRITES)
def test_a_write_s_word_the_engine_reads_as_a_column_is_refused(sql, table, engine, variant):
    assert isinstance(_write(sql, engine, variant, table), Refusal)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("sql,table,column", KEYWORD_CONTROLS)
def test_a_keyword_the_engine_reads_as_one_is_approved(con, sql, table, column, variant):
    verdict = _decide(sql, "duckdb", variant, table=table, column=column)
    assert isinstance(verdict, Approved), verdict
    answers = []
    for value in ("S1", "S2"):
        con.execute("UPDATE claim SET secret = ?", [value])
        answers.append(con.execute(verdict.target_sql).fetchall())
    assert answers[0] == answers[1], answers


def test_a_name_the_printer_writes_from_a_string_is_refused_for_postgres():
    verdict = _decide("SELECT struct_extract(x, 'secret') AS v FROM sx, claim x", "postgres", "none",
                      table="claim", column="secret")
    assert isinstance(verdict, Refusal) and verdict.message.startswith("The statement as rendered for PostgreSQL"), verdict


# Where a bare word is a keyword, by the slot it fills and the engine that runs it.
KEYWORD_WORDS = [  # (statement read as DuckDB, the word, its parent's type, its slot, the engine)
    ("SELECT x + INTERVAL 1 DAY FROM t", "DAY", "Interval", "unit", "duckdb"),
    ("SELECT CAST(x AS INTERVAL DAY TO SECOND) FROM t", "DAY", "IntervalSpan", "this", "duckdb"),
    ("SELECT CAST(x AS INTERVAL DAY TO SECOND) FROM t", "SECOND", "IntervalSpan", "expression", "duckdb"),
    ("SELECT EXTRACT(year FROM x) FROM t", "YEAR", "Extract", "this", "oracle"),
    ("SELECT * FROM t TABLESAMPLE BERNOULLI (10)", "BERNOULLI", "TableSample", "method", "postgres"),
    ("SELECT x COLLATE nocase FROM t", "nocase", "Collate", "expression", "duckdb"),
    ("SELECT concat(a => x) FROM t", "a", "Kwarg", "this", "duckdb"),
    ("INSERT INTO t (id) VALUES (1) ON CONFLICT (id) DO NOTHING", "DO NOTHING", "OnConflict", "action", "duckdb"),
    ("SELECT x FROM t ORDER BY ALL", "ALL", "Ordered", "this", "duckdb"),
    ("SELECT date_trunc(day, x) FROM t", "DAY", "TimestampTrunc", "unit", "duckdb"),
    ("SELECT date_trunc(day, x) FROM t", "DAY", "TimestampTrunc", "unit", "postgres"),
    ("SELECT date_diff(day, x, y) FROM t", "DAY", "DateDiff", "unit", "duckdb"),
    ("SELECT date_add(x, x, day) FROM t", "DAY", "DateAdd", "unit", "postgres"),
]
COLUMN_WORDS = [  # a bare word the engine may read as a column there
    ("SELECT time_bucket(x, x, secret) FROM t", "SECRET", "DateBin", "unit", "duckdb"),
    ("SELECT time_bucket(x, x, secret) FROM t", "SECRET", "DateBin", "unit", "postgres"),
    ("SELECT last_day(x, secret) FROM t", "SECRET", "LastDay", "unit", "duckdb"),
    ("SELECT time_trunc(x, secret) FROM t", "SECRET", "TimeTrunc", "unit", "duckdb"),
    ("SELECT timestamp_diff(x, x, secret) FROM t", "SECRET", "TimestampDiff", "unit", "postgres"),
    ("SELECT normalize(x, secret) FROM t", "secret", "Normalize", "form", "duckdb"),
    ("SELECT date_trunc(day, x) FROM t", "DAY", "TimestampTrunc", "unit", "oracle"),
    ("SELECT x FROM t ORDER BY secret_word", None, None, None, "duckdb"),
]


def _word(sql, name, parent, key):
    import sqlglot
    from sqlglot import exp

    for var in sqlglot.parse_one(sql, read="duckdb").find_all(exp.Var):
        if var.name == name and type(var.parent).__name__ == parent and var.arg_key == key:
            return var
    raise AssertionError(f"no {name} in {parent}.{key}")


@pytest.mark.parametrize("sql,name,parent,key,engine", KEYWORD_WORDS)
def test_a_word_in_a_keyword_slot_is_a_keyword(sql, name, parent, key, engine):
    from mnemiq.sql.reading import var_is_a_keyword

    assert var_is_a_keyword(_word(sql, name, parent, key), engine)


@pytest.mark.parametrize("sql,name,parent,key,engine", COLUMN_WORDS[:-1])
def test_a_word_in_any_other_slot_may_be_read_as_a_column(sql, name, parent, key, engine):
    from mnemiq.sql.reading import var_is_a_keyword

    assert not var_is_a_keyword(_word(sql, name, parent, key), engine)


@pytest.mark.parametrize("engine,call,written", [
    ("duckdb", "date_trunc(day, x)", "DATE_TRUNC('DAY', x)"), ("postgres", "date_trunc(day, x)", "DATE_TRUNC('DAY', x)"),
    ("duckdb", "date_diff(day, x, y)", "DATE_DIFF('DAY', x, y)"), ("duckdb", "date_add(x, 1, day)", "INTERVAL 1 DAY"),
    ("postgres", "date_add(x, 1, day)", "INTERVAL '1 DAY'"), ("duckdb", "time_slice(x, 1, day)", "INTERVAL 1 DAY"),
])
def test_a_unit_the_engine_reads_as_a_keyword_is_printed_as_one(engine, call, written):
    # The premise of the unit slots: the engine's printer writes the unit quoted or as an INTERVAL's unit.
    import sqlglot

    assert written in sqlglot.parse_one(f"SELECT {call} FROM t", read="duckdb").sql(dialect=engine)


# The name slots no test above reaches.
MORE_NAME_SLOTS = [
    ("SELECT 1 AS (a, b)", "a", "Aliases", "expressions"),
    ("SELECT * FROM json_table('[]', '$' COLUMNS (a INT PATH '$.a')) j", "a", "JSONColumnDef", "this"),
    ("INSERT INTO sink (id) VALUES (1) ON CONFLICT ON CONSTRAINT pk DO NOTHING", "pk", "OnConflict", "constraint"),
    ("SELECT [x FOR x, i IN [1]]", "i", "Comprehension", "position"),
    ("SELECT * FROM t PIVOT (sum(v) FOR k IN ('a' AS a))", "a", "PivotAlias", "alias"),
    ("SELECT sec.lower(x) FROM t", "sec", "Dot", "this"),
    ("SELECT 1 FROM shop.orders.x.y", "x", "Dot", "this"),
]


@pytest.mark.parametrize("sql,name,parent,key", MORE_NAME_SLOTS)
def test_an_identifier_in_a_further_name_slot_names_something(sql, name, parent, key):
    from mnemiq.sql.reading import names_a_value

    assert not names_a_value(_slot(sql, name, parent, key))


def test_a_name_slot_built_by_hand_names_something():
    # Slots the parse does not reach from this suite's text: a CTE's alias, a kwarg's, a type's, an INSERT's table,
    # a database link, a WINDOW clause's own name, and a node with no parent.
    from sqlglot import exp

    from mnemiq.sql.reading import names_a_value

    def held(parent_cls, key, **args):
        ident = exp.to_identifier("n")
        parent_cls(**{key: ident}, **args)
        return ident

    assert not names_a_value(held(exp.CTE, "alias"))
    assert not names_a_value(held(exp.Kwarg, "this", expression=exp.Literal.number(1)))
    assert not names_a_value(held(exp.DataType, "kind", this=exp.DataType.Type.USERDEFINED))
    assert not names_a_value(held(exp.DataTypeParam, "this"))
    assert not names_a_value(held(exp.Schema, "this"))
    link = exp.to_identifier("lnk")
    exp.Table(this=exp.to_identifier("orders"), db=exp.Parameter(this=link))
    assert not names_a_value(link)
    window = exp.to_identifier("w")
    exp.Select(windows=[exp.Window(this=window)])
    assert not names_a_value(window)
    assert not names_a_value(exp.to_identifier("free"))
    loose = exp.to_identifier("p")
    exp.Parameter(this=loose)
    assert names_a_value(loose)


@pytest.mark.parametrize("kind", ["read", "write"])
def test_a_unit_on_an_engine_whose_printing_of_it_is_unmeasured_is_refused(kind):
    # The unit slots are listed per engine as measured; on any other engine a bare unit is refused before rendering.
    if kind == "read":
        verdict = _decide("SELECT date_diff('day', a.opened, a.opened) AS v FROM acct a", "sqlite", "none")
    else:
        verdict = _write("INSERT INTO sink (id, note) SELECT 2, CAST(date_diff('day', a.opened, a.opened) AS VARCHAR) "
                         "FROM acct a", "sqlite", "none", "claim")
    assert isinstance(verdict, Refusal) and verdict.message.startswith("'DAY' is not accepted"), verdict


def test_a_name_written_as_a_string_beside_a_field_so_named_is_refused():
    verdict = _decide("SELECT s.x.f, dynamic_identifier('f') AS v FROM sx s, claim c", "duckdb", "none")
    assert isinstance(verdict, Refusal) and "written as a string" in verdict.message, verdict


def test_a_write_s_name_written_as_a_string_is_refused():
    verdict = _write("INSERT INTO sink (id, note) SELECT 2, dynamic_identifier('secret') FROM claim", "duckdb",
                     "none", "claim")
    assert isinstance(verdict, Refusal) and "written as a string" in verdict.message, verdict

"""The statement as rendered for the engine that runs it is decided again before it is approved.

- A name written as a string (`dynamic_identifier('...')`, Snowflake's `IDENTIFIER('...')`) is refused on every
  engine: none of them has the call.
- The statement as rendered for its engine is read back in that engine's dialect and decided again with the same
  grant, policy and schema. It is approved only where that decision approves it, where it reads no table and no
  column the statement as written does not read, and where every protected table and column it reads is one the
  policy's rewrite of the statement as written covers. A rendering that does not read back is refused.
- PostgreSQL's rendering of a one-parameter list_filter, a subquery over the list, is read back as that
  list_filter and held to the same lambda rules.

`claim.secret` is the protected column: hidden from the grant, denied, or masked.
"""
from __future__ import annotations

import duckdb
import pytest
import sqlglot
from sqlglot import exp

from mnemiq.authz.grants import GrantSet
from mnemiq.sql import guard
from mnemiq.sql.decide import decide
from mnemiq.sql.decide_write import decide_write
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.verdict import Approved, Refusal, RefusalCode

FULL = {"claim": {"id", "secret", "tags"}, "other": {"id", "secret"}, "wide": {"id", "note"},
        "sink": {"id", "note"}, "acct": {"id", "opened"}}
VARIANTS = ["none", "hidden", "denied", "masked"]
WITHHELD = ["hidden", "denied", "masked"]
ENGINES = ["duckdb", "postgres", "oracle"]


def _grant(variant, table="claim", column="secret", upper=False):
    full = {t.upper(): {c.upper() for c in cs} for t, cs in FULL.items()} if upper else FULL
    if upper:
        table, column = table.upper(), column.upper()
    visible = {name: set(columns) for name, columns in full.items()}
    kinds = {}
    if variant == "hidden":
        visible[table].discard(column)
    elif variant in ("denied", "masked"):
        kinds[variant] = {(table, column)}
    return visible, AccessPolicy(**kinds, policy_schema={name: set(columns) for name, columns in full.items()})


def _decide(sql, engine, variant, dialect="duckdb"):
    upper = engine == "oracle"
    visible, policy = _grant(variant, upper=upper)
    return decide(sql.upper() if upper else sql, visible, dialect=dialect, target=engine, policy=policy)


def _write(sql, engine, variant):
    visible, policy = _grant(variant)
    return decide_write(sql, visible, GrantSet(frozenset(visible), writable=frozenset({"sink"})), policy=policy,
                        dialect="duckdb", target=engine, writes_enabled=True)


@pytest.fixture
def con():
    con = duckdb.connect()
    con.execute("CREATE TABLE claim (id INT, secret VARCHAR, tags VARCHAR[]); "
                "INSERT INTO claim VALUES (1, 'S1', ['T1', 'T2'])")
    con.execute("CREATE TABLE other (id INT, secret VARCHAR); INSERT INTO other VALUES (1, 'O1')")
    con.execute("CREATE TABLE wide (id INT, note VARCHAR); INSERT INTO wide VALUES (1, 'W')")
    con.execute("CREATE TABLE sink (id INT, note VARCHAR); INSERT INTO sink VALUES (1, 'N')")
    return con


def _same_answer(con, sql):
    answers = []
    for value in ("S1", "S2"):
        con.execute("UPDATE claim SET secret = ?", [value])
        answers.append(con.execute(sql).fetchall())
    return answers[0] == answers[1]


# A name written as a string.
NAMED_BY_A_STRING = [
    "SELECT dynamic_identifier('secret') AS v FROM claim",
    "SELECT c.id FROM claim c WHERE dynamic_identifier('c.secret') = 'S1'",
    "SELECT dynamic_identifier('id') AS v FROM claim",
    "SELECT c.id FROM claim c ORDER BY dynamic_identifier('c.id')",
    "SELECT dynamic_identifier('(SELECT max(o.secret) FROM other o)') AS v FROM wide",
    "SELECT list_transform([1], secret -> secret + 1) AS a, dynamic_identifier('secret') AS v FROM claim",
]
NAMED_BY_A_STRING_WRITES = [
    "INSERT INTO sink (id, note) SELECT 2, dynamic_identifier('secret') FROM claim",
    "UPDATE sink SET note = dynamic_identifier('c.secret') FROM claim c WHERE c.id = sink.id",
    "UPDATE sink SET note = 'x' WHERE dynamic_identifier('id') = 1",
]


def _named_by_a_string(verdict):
    return (isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNMODELLED_CALL
            and verdict.subject == "dynamic_identifier" and "written as a string" in verdict.message)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("sql", NAMED_BY_A_STRING)
def test_a_name_written_as_a_string_is_refused_on_every_engine(sql, engine, variant):
    verdict = _decide(sql, engine, variant)
    assert _named_by_a_string(verdict), verdict


@pytest.mark.parametrize("dialect,sql", [
    ("duckdb", "SELECT dynamic_identifier('secret') AS v FROM claim"),
    ("postgres", "SELECT dynamic_identifier('secret') AS v FROM claim"),
    ("oracle", "SELECT dynamic_identifier('secret') AS v FROM claim"),
    ("snowflake", "SELECT IDENTIFIER('secret') AS v FROM claim"),
    ("snowflake", "SELECT c.id FROM claim c WHERE IDENTIFIER('c.secret') = 'S1'"),
])
@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
def test_a_name_written_as_a_string_is_refused_read_in_any_dialect(dialect, sql, engine):
    visible, policy = _grant("none")
    verdict = decide(sql, visible, dialect=dialect, target=engine, policy=policy)
    assert _named_by_a_string(verdict), verdict


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
@pytest.mark.parametrize("sql", NAMED_BY_A_STRING_WRITES)
def test_a_write_s_name_written_as_a_string_is_refused(sql, engine, variant):
    assert _named_by_a_string(_write(sql, engine, variant))


# The statement as rendered, decided again: the refusal of a name written as a string set aside, so that a call the
# printer writes over a string reaches the rendering.
@pytest.fixture
def strings_set_aside(monkeypatch):
    monkeypatch.setattr(guard, "named_by_a_string", lambda ast: None)


A_LAMBDA_PARAMETER = [  # a lambda's parameter named like the column the rendering names
    "SELECT list_transform([1], secret -> secret + 1) AS a, dynamic_identifier('secret') AS v FROM claim",
    "SELECT c.id FROM claim c WHERE dynamic_identifier('secret') = 'S1' AND list_transform([1], secret -> secret) = [1]",
    "SELECT c.id FROM claim c WHERE c.id IN (SELECT list_transform([1], secret -> secret)[1] FROM other) "
    "AND dynamic_identifier('secret') LIKE 'S1%'",
]
A_ON_POSTGRES = [  # the same, the parameter a list_filter's
    "SELECT list_filter(c.tags, secret -> secret = 'T1') AS f, dynamic_identifier('secret') AS v FROM claim c",
    "SELECT c.id FROM claim c WHERE dynamic_identifier('secret') = 'S1' "
    "AND array_length(list_filter(c.tags, secret -> secret = 'T1')) > 0",
]
B_ANOTHER_SCOPE = [  # the same path read in another scope, or a CTE reading the name
    "SELECT c.id, (SELECT max(c.secret) FROM other c) AS m, dynamic_identifier('c.secret') AS v FROM claim c",
    "SELECT k.id FROM claim k WHERE k.id IN (SELECT c.id FROM claim c WHERE dynamic_identifier('c.secret') LIKE 'S1%') "
    "AND k.id IN (SELECT c.id FROM other c WHERE c.secret IS NOT NULL)",
    "WITH q AS (SELECT secret FROM other) SELECT c.id, dynamic_identifier('secret') AS v FROM claim c "
    "WHERE c.id IN (SELECT 1 FROM q)",
]
REDECIDED_WRITES = [
    "INSERT INTO sink (id, note) SELECT 2, dynamic_identifier('secret') FROM claim "
    "WHERE list_transform([1], secret -> secret) = [1]",
    "UPDATE sink SET note = dynamic_identifier('secret') FROM claim c WHERE c.id = sink.id "
    "AND list_transform([1], secret -> secret) = [1]",
    "INSERT INTO sink (id, note) SELECT 2, dynamic_identifier('c.secret') FROM claim c "
    "WHERE c.id IN (SELECT c.id FROM other c WHERE c.secret IS NOT NULL)",
    "INSERT INTO sink (id, note) WITH q AS (SELECT secret FROM other) SELECT c.id, dynamic_identifier('secret') "
    "FROM claim c WHERE c.id IN (SELECT 1 FROM q)",
]


def _as_rendered(verdict, engine):
    shown = {"duckdb": "DuckDB", "postgres": "PostgreSQL", "oracle": "Oracle"}[engine]
    return isinstance(verdict, Refusal) and verdict.message.startswith(f"The statement as rendered for {shown}")


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("sql", A_LAMBDA_PARAMETER)
def test_a_rendering_reading_a_name_a_lambda_declares_elsewhere_is_refused(strings_set_aside, sql, variant):
    assert _as_rendered(_decide(sql, "duckdb", variant), "duckdb")


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("sql", A_ON_POSTGRES)
def test_a_rendering_reading_a_name_a_list_filter_declares_is_refused_on_postgres(strings_set_aside, sql, variant):
    assert _as_rendered(_decide(sql, "postgres", variant), "postgres")


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("sql", B_ANOTHER_SCOPE)
def test_a_rendering_reading_a_path_another_scope_reads_is_refused(strings_set_aside, sql, engine, variant):
    verdict = _decide(sql, engine, variant)
    assert isinstance(verdict, Refusal), verdict
    # Refused before rendering: the CTE's bare `secret` may be claim's as written, so denied refuses it; and on
    # PostgreSQL a statement with a WITH under a policy is refused (POLICY_TARGET_UNSUPPORTED).
    if not sql.startswith("WITH") or not (variant == "denied" or (engine == "postgres" and variant == "masked")):
        assert _as_rendered(verdict, engine), verdict


@pytest.mark.parametrize("dialect", ["postgres", "oracle"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_a_rendering_read_in_its_own_dialect_is_decided_again(strings_set_aside, dialect, variant):
    sql = B_ANOTHER_SCOPE[0]
    assert _as_rendered(_decide(sql, dialect, variant, dialect=dialect), dialect)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
@pytest.mark.parametrize("sql", REDECIDED_WRITES)
def test_a_write_s_rendering_is_decided_again(strings_set_aside, sql, engine, variant):
    verdict = _write(sql, engine, variant)
    assert isinstance(verdict, Refusal), verdict
    # PostgreSQL runs no list_transform; the CTE's bare `secret` may be claim's as written, denied or masked (a write
    # reads neither; refused before rendering).
    if (engine == "duckdb" or "list_transform" not in sql) and not ("WITH" in sql and variant in ("denied", "masked")):
        assert _as_rendered(verdict, engine), verdict


@pytest.mark.parametrize("variant", VARIANTS)
def test_a_rendering_reading_a_column_the_statement_does_not_read_is_refused(strings_set_aside, variant):
    # `tags` is granted under every variant: the rendering reads a column the statement as written does not.
    verdict = _decide("SELECT c.id, dynamic_identifier('c.tags') AS v FROM claim c", "duckdb", variant)
    assert _as_rendered(verdict, "duckdb") and "`claim.tags`" in verdict.message, verdict


@pytest.mark.parametrize("variant", VARIANTS)
def test_a_rendering_reading_a_table_the_statement_does_not_read_is_refused(strings_set_aside, variant):
    verdict = _decide("SELECT c.id, dynamic_identifier('(SELECT max(w.note) FROM wide w)') AS v FROM claim c",
                      "duckdb", variant)
    assert _as_rendered(verdict, "duckdb") and "`wide`" in verdict.message, verdict


@pytest.mark.parametrize("variant", VARIANTS)
def test_a_rendering_reading_only_what_the_statement_reads_is_approved(strings_set_aside, con, variant):
    verdict = _decide("SELECT c.id, dynamic_identifier('c.id') AS v FROM claim c", "duckdb", variant)
    assert isinstance(verdict, Approved), verdict
    assert _same_answer(con, verdict.target_sql)


@pytest.mark.parametrize("variant", VARIANTS)
def test_a_write_s_rendering_writing_another_table_is_refused(monkeypatch, variant):
    # The write as rendered is decided again, and what it writes is compared too: a rendering writing another table
    # the grant lets this identity write is refused all the same. It writes only a column both tables are granted, so
    # the column it writes is no reason to refuse it.
    import mnemiq.sql.decide_write as module

    real = module.read_back
    monkeypatch.setattr(module, "read_back", lambda tree, dialect, engine: real(tree, dialect, engine).replace(
        "INTO sink", "INTO other"))
    visible, policy = _grant(variant)
    verdict = decide_write("INSERT INTO sink (id) SELECT c.id FROM claim c", visible,
                           GrantSet(frozenset(visible), writable=frozenset({"sink", "other"})), policy=policy,
                           dialect="duckdb", target="duckdb", writes_enabled=True)
    assert _as_rendered(verdict, "duckdb") and "writes `other`" in verdict.message, verdict


def test_a_rendering_that_does_not_read_back_is_refused():
    from mnemiq.sql.decide import decide_as_rendered

    tree = sqlglot.parse_one("SELECT c.id FROM claim c", read="duckdb")
    tree.set("where", exp.Where(this=exp.Var(this="WHERE")))  # printed as a second WHERE: no statement
    visible, policy = _grant("none")
    verdict = decide_as_rendered(tree, "duckdb", "postgres", visible, policy)
    assert _as_rendered(verdict, "postgres") and "cannot be read back" in verdict.message, verdict


def test_the_re_decision_holds_a_bare_word_the_rendering_writes():
    # A tree whose rendering reads back with a bare word outside the keyword slots, though the tree holds none.
    from mnemiq.sql.decide import decide_as_rendered

    tree = sqlglot.parse_one("SELECT time_bucket(INTERVAL 1 DAY, a.opened) AS v FROM acct a", read="duckdb")
    tree.find(exp.DateBin).set("unit", exp.Literal.string("secret"))
    assert not list(tree.find_all(exp.Var))[1:]  # the INTERVAL's unit alone
    visible, policy = _grant("none")
    verdict = decide_as_rendered(tree, "duckdb", "duckdb", visible, policy)
    assert _as_rendered(verdict, "duckdb") and "'SECRET' is not accepted" in verdict.message, verdict


# What the rendering reads, against what the policy's rewrite of the statement as written covers.
def test_a_masked_column_the_rewrite_does_not_cover_is_refused():
    from mnemiq.sql.as_sent import sent_as_decided
    from mnemiq.sql.rls import Narrowing

    reads = frozenset({("claim", None), ("claim", "secret")})
    policy = AccessPolicy(masked={("claim", "secret")})
    refused = sent_as_decided(reads, reads, "duckdb", policy, [])
    assert isinstance(refused, Refusal) and "`claim.secret`" in refused.message, refused
    assert sent_as_decided(reads, reads, "duckdb", policy, [Narrowing("claim", rows=False, columns=True)]) is None


def test_a_row_filtered_table_the_rewrite_does_not_cover_is_refused():
    from mnemiq.sql.as_sent import sent_as_decided
    from mnemiq.sql.rls import Narrowing

    reads = frozenset({("claim", None), ("claim", "id")})
    policy = AccessPolicy(row_filters={"claim": "id = 1"})
    refused = sent_as_decided(reads, reads, "duckdb", policy, [])
    assert isinstance(refused, Refusal) and "`claim`" in refused.message, refused
    assert sent_as_decided(reads, reads, "duckdb", policy, [Narrowing("claim", rows=True, columns=False)]) is None


def test_a_rendering_reading_more_than_the_statement_is_refused_by_the_comparison():
    from mnemiq.sql.as_sent import sent_as_decided

    decided = frozenset({("claim", None), ("claim", "id")})
    assert sent_as_decided(decided, decided, "duckdb", AccessPolicy(), []) is None
    assert sent_as_decided(decided, frozenset({("claim", None)}), "duckdb", AccessPolicy(), []) is None
    refused = sent_as_decided(decided, decided | {("claim", "tags")}, "duckdb", AccessPolicy(), [])
    assert isinstance(refused, Refusal) and "`claim.tags`" in refused.message, refused


# PostgreSQL's rendering of a list_filter, read back as that list_filter.
PG_LIST_FILTERS = [
    "SELECT list_filter(c.tags, x -> x = 'T1') AS f FROM claim c",
    "SELECT c.id FROM claim c WHERE array_length(list_filter(c.tags, x -> x = 'T1')) > 0",
    "SELECT list_filter(c.tags, x -> array_length(list_filter(c.tags, y -> y = x)) > 0) AS v FROM claim c",
    "SELECT list_filter(c.tags, X -> x = 'T1') AS f FROM claim c",
]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("sql", PG_LIST_FILTERS[:3])
def test_a_list_filter_is_approved_on_postgres_as_rendered(sql, variant):
    assert isinstance(_decide(sql, "postgres", variant), Approved)


@pytest.mark.parametrize("variant", WITHHELD)
def test_a_list_filter_s_body_is_checked_as_rendered_on_postgres(variant):
    verdict = _decide("SELECT list_filter(c.tags, x -> x <> c.secret) AS v FROM claim c", "postgres", variant)
    assert isinstance(verdict, Refusal), verdict


def test_a_subquery_over_unnest_written_as_such_is_refused_on_postgres():
    # Only the printer's rendering of a list_filter is read back as one: the same text written in the statement is a
    # read through an UNNEST, refused as before.
    visible, policy = _grant("none")
    verdict = decide("SELECT ARRAY(SELECT x FROM UNNEST(c.tags) AS _t0(x) WHERE x = 'T1') AS f FROM claim AS c",
                     visible, dialect="postgres", target="postgres", policy=policy)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNMODELLED_SOURCE, verdict


@pytest.mark.parametrize("text", [
    "SELECT ARRAY(SELECT x FROM UNNEST(c.tags) AS _t0(x) WHERE x = 'T1') AS f FROM claim AS c",
    "SELECT ARRAY(SELECT x FROM UNNEST(c.tags) AS _t0(x) WHERE x = (SELECT 'T1')) AS f FROM claim AS c",
])
def test_the_rendering_of_a_list_filter_reads_back_as_one(text):
    from mnemiq.sql.as_sent import list_filters_read_back

    tree = list_filters_read_back(sqlglot.parse_one(text, read="postgres"))
    assert tree.find(exp.Unnest) is None and isinstance(tree.find(exp.ArrayFilter).expression, exp.Lambda)


@pytest.mark.parametrize("text", [
    "SELECT ARRAY(SELECT x FROM UNNEST(c.tags) AS _t0(x) WHERE x = 'T1' ORDER BY x) AS f FROM claim AS c",
    "SELECT ARRAY(SELECT x, x FROM UNNEST(c.tags) AS _t0(x) WHERE x = 'T1') AS f FROM claim AS c",
    "SELECT ARRAY(SELECT x FROM UNNEST(c.tags) AS t(x) WHERE x = 'T1') AS f FROM claim AS c",
    "SELECT ARRAY(SELECT x FROM UNNEST(c.tags) AS _t0(y) WHERE x = 'T1') AS f FROM claim AS c",
    "SELECT ARRAY(SELECT x FROM UNNEST(c.tags) AS _t0(x), other WHERE x = 'T1') AS f FROM claim AS c",
    "SELECT ARRAY(SELECT x FROM UNNEST(c.tags) AS _t0(x) WHERE _t0.x = 'T1') AS f FROM claim AS c",
    "SELECT ARRAY(SELECT x FROM UNNEST(c.tags, c.tags) AS _t0(x) WHERE x = 'T1') AS f FROM claim AS c",
    "SELECT ARRAY(SELECT x FROM UNNEST(c.tags) WITH ORDINALITY AS _t0(x) WHERE x = 'T1') AS f FROM claim AS c",
])
def test_any_other_subquery_over_unnest_stays_one(text):
    from mnemiq.sql.as_sent import list_filters_read_back

    tree = list_filters_read_back(sqlglot.parse_one(text, read="postgres"))
    assert tree.find(exp.Unnest) is not None and tree.find(exp.ArrayFilter) is None


# The bare words and the constructs an engine lacks, refused for the reason that holds.
@pytest.mark.parametrize("engine", ["postgres", "oracle"])
def test_order_by_all_is_refused_where_the_engine_lacks_it(engine):
    verdict = _decide("SELECT c.id FROM claim c ORDER BY ALL", engine, "none")
    assert isinstance(verdict, Refusal) and verdict.subject == "ORDER BY ALL", verdict
    assert "ORDER BY ALL is not supported on" in verdict.message, verdict


def test_order_by_all_is_approved_on_duckdb():
    assert isinstance(_decide("SELECT c.id FROM claim c ORDER BY ALL", "duckdb", "none"), Approved)


@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
def test_a_string_the_printer_writes_as_a_bare_word_is_refused_as_written(engine):
    visible, policy = _grant("none")
    verdict = decide("SELECT time_bucket(INTERVAL '1 day', a.opened, 'UTC') AS b FROM acct a", visible,
                     dialect="duckdb", target=engine, policy=policy)
    assert isinstance(verdict, Refusal) and "'UTC' is written as a string" in verdict.message, verdict
    verdict = decide("SELECT time_bucket(INTERVAL '1 day', a.opened, UTC) AS b FROM acct a", visible,
                     dialect="duckdb", target=engine, policy=policy)
    assert isinstance(verdict, Refusal) and verdict.message.startswith("'UTC' is not accepted"), verdict


def test_a_word_holding_a_name_is_a_keyword_only_as_a_map_key():
    from mnemiq.sql.reading import as_duckdb_reads, var_is_a_keyword

    tree = as_duckdb_reads(sqlglot.parse_one("SELECT list_transform([7], x -> MAP {x: 1}[7]) FROM claim",
                                             read="duckdb"))
    key = tree.find(exp.Var)
    assert isinstance(key.this, exp.Identifier) and var_is_a_keyword(key, "duckdb")
    tree = sqlglot.parse_one("SELECT time_bucket(INTERVAL 1 DAY, a.opened, x) FROM acct a", read="duckdb")
    tree.find(exp.DateBin).set("unit", exp.Var(this=exp.to_identifier("opened")))
    assert not var_is_a_keyword(tree.find(exp.DateBin).args["unit"], "duckdb")
    tree = sqlglot.parse_one("SELECT x + INTERVAL 1 DAY FROM t", read="duckdb")
    tree.find(exp.Interval).set("unit", exp.Var(this=exp.to_identifier("DAY")))
    assert not var_is_a_keyword(tree.find(exp.Interval).args["unit"], "duckdb")


@pytest.mark.parametrize("engine,keyword", [("duckdb", True), ("postgres", False), ("oracle", False)])
def test_all_in_order_by_is_a_keyword_on_duckdb_alone(engine, keyword):
    from mnemiq.sql.reading import var_is_a_keyword

    word = sqlglot.parse_one("SELECT x FROM t ORDER BY ALL", read="duckdb").find(exp.Var)
    assert isinstance(word.parent, exp.Ordered) and var_is_a_keyword(word, engine) is keyword


class _AnswersByName:
    """A source that answers for the function names it is asked about, and records them."""

    binder_prefers_builtins = True

    def __init__(self):
        self.asked = []

    def resolve_called_functions(self, names):
        self.asked.append(frozenset(names))
        return frozenset(), frozenset()


def test_the_calls_of_the_statement_as_rendered_are_read_off_it():
    # Rendered for PostgreSQL, `now()` is written NOW(), a call the source is asked about, though the statement read
    # back holds a node that prints as no call.
    from mnemiq.sql.decide import decide_as_rendered

    source = _AnswersByName()
    tree = sqlglot.parse_one("SELECT now() AS t FROM kw", read="duckdb")
    assert decide_as_rendered(tree, "duckdb", "postgres", {"kw": {"id"}}, AccessPolicy(policy_schema={"kw": {"id"}}),
                              adapter=source) is None
    assert source.asked == [frozenset({"now"})], source.asked


# The text that runs: each read of a table the policy narrowed is the policy's own derived table over it.
GOVERNED = {"masked": {"masked": {("claim", "secret")}}, "rowfilter": {"row_filters": {"claim": "id <> 1"}},
            "masked+rf": {"masked": {("claim", "secret")}, "row_filters": {"claim": "id > 0"}}}
SCHEMA = {"claim": {"id", "secret", "tags", "note"}, "other": {"id", "secret", "note"}, "sink": {"id", "note"}}


def _governed(variant):
    return AccessPolicy(**GOVERNED[variant], policy_schema={t: set(c) for t, c in SCHEMA.items()})


PRINTED_INSTANCES = [  # (statement, the variants under which claim is narrowed)
    ("SELECT o.id, dynamic_identifier('(SELECT k.secret FROM claim k LIMIT 1)') AS v, c.secret AS d "
     "FROM other o, claim c", ["masked", "rowfilter", "masked+rf"]),
    ("SELECT o.id, dynamic_identifier('(SELECT max(k.note) FROM claim k)') AS v, (SELECT max(k.note) FROM claim k) AS d "
     "FROM other o", ["rowfilter", "masked+rf"]),
]
PRINTED_INSTANCE_WRITE = ("UPDATE claim SET note = dynamic_identifier('(SELECT max(k.note) FROM claim k WHERE k.id = 1)') "
                          "WHERE id = 2")


@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
@pytest.mark.parametrize("sql,variant", [(sql, v) for sql, variants in PRINTED_INSTANCES for v in variants])
def test_a_read_the_rendering_adds_of_a_governed_table_is_refused(strings_set_aside, sql, variant, engine):
    verdict = decide(sql, {t: set(c) for t, c in SCHEMA.items()}, dialect=engine, target=engine,
                     policy=_governed(variant))
    assert _as_rendered(verdict, engine) and "other than through the access policy's rewrite" in verdict.message, verdict


@pytest.mark.parametrize("engine", ["postgres"])  # on DuckDB an UPDATE of a filtered table is refused first
@pytest.mark.parametrize("variant", ["rowfilter", "masked+rf"])
def test_a_read_the_rendering_adds_of_the_written_table_is_refused(strings_set_aside, variant, engine):
    visible = {t: set(c) for t, c in SCHEMA.items()}
    verdict = decide_write(PRINTED_INSTANCE_WRITE, visible, GrantSet(frozenset(visible), writable=frozenset({"claim"})),
                           policy=_governed(variant), dialect=engine, target=engine, writes_enabled=True)
    assert _as_rendered(verdict, engine) and "other than through the access policy's rewrite" in verdict.message, verdict


GOVERNED_CONTROLS = [  # every read of claim is the statement's own, so the policy's rewrite covers each
    ("SELECT o.id, c.secret AS d FROM other o, claim c", ["masked", "rowfilter", "masked+rf"]),
    ("SELECT o.id, (SELECT max(k.note) FROM claim k) AS d, (SELECT min(j.note) FROM claim j) AS e FROM other o",
     ["masked", "rowfilter", "masked+rf"]),
    ("SELECT c.id FROM claim c JOIN claim d ON c.id = d.id WHERE c.id IN (SELECT k.id FROM claim k)",
     ["masked", "rowfilter", "masked+rf"]),
]


@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
@pytest.mark.parametrize("sql,variant", [(sql, v) for sql, variants in GOVERNED_CONTROLS for v in variants])
def test_every_read_the_statement_writes_is_governed_and_approved(sql, variant, engine):
    verdict = decide(sql, {t: set(c) for t, c in SCHEMA.items()}, dialect=engine, target=engine,
                     policy=_governed(variant))
    assert isinstance(verdict, Approved), verdict


@pytest.mark.parametrize("engine", ["postgres"])  # on DuckDB an UPDATE of a filtered table is refused
def test_a_write_s_own_target_and_its_governed_reads_are_approved(engine):
    visible = {t: set(c) for t, c in SCHEMA.items()}
    verdict = decide_write("UPDATE claim SET note = (SELECT max(k.note) FROM claim k WHERE k.id = 1) WHERE id = 2",
                           visible, GrantSet(frozenset(visible), writable=frozenset({"claim"})),
                           policy=_governed("rowfilter"), dialect=engine, target=engine, writes_enabled=True)
    assert not isinstance(verdict, Refusal), verdict


def _rewrite(text, variant, engine="duckdb", objects=None, registry=None):
    from mnemiq.sql.as_sent import outside_the_rewrite
    from mnemiq.sql.rls import Narrowing

    if objects is None:  # claim as each engine stores the bare word: Oracle as CLAIM
        objects = ("CLAIM",) if engine == "oracle" else ("claim",)
    narrowed = [Narrowing(name, rows=True, columns=True) for name in objects]
    return outside_the_rewrite(text, engine, _governed(variant), narrowed, registry)


PLACEHOLDER = "mnemiq_row_filter_0123456789abcdef"


@pytest.mark.parametrize("text,variant", [
    ("SELECT c.id FROM (SELECT id, NULL AS secret, note, tags FROM claim) AS c", "masked"),
    (f"SELECT c.id FROM (SELECT id, secret, note, tags FROM claim WHERE {PLACEHOLDER} OFFSET 0) AS c", "rowfilter"),
    (f"SELECT c.id FROM (SELECT id, NULL AS secret, note, tags FROM claim WHERE {PLACEHOLDER} OFFSET 0) AS c",
     "masked+rf"),
    (f"SELECT c.id FROM (SELECT id, note FROM claim WHERE {PLACEHOLDER} AND ROWNUM > 0) c", "rowfilter"),
    (f"UPDATE claim SET note = 'x' WHERE id = 2 AND {PLACEHOLDER}", "rowfilter"),
    ("SELECT c.id FROM other AS c", "masked+rf"),
])
def test_the_policy_s_own_derived_table_is_its_read(text, variant):
    assert _rewrite(text, variant, engine="oracle" if "ROWNUM" in text else "duckdb") is None


@pytest.mark.parametrize("text,variant", [
    ("SELECT c.id FROM (SELECT id, secret, note, tags FROM claim) AS c", "masked"),
    ("SELECT c.id FROM (SELECT id, note, tags FROM claim) AS c", "rowfilter"),
    (f"SELECT c.id FROM (SELECT id, note FROM claim WHERE {PLACEHOLDER} OR id = 1) AS c", "rowfilter"),
    (f"SELECT c.id FROM (SELECT id, note FROM claim WHERE {PLACEHOLDER} AND id = 1) AS c", "rowfilter"),
    (f"SELECT c.id FROM (SELECT c2.id FROM claim c2 WHERE {PLACEHOLDER}) AS c", "rowfilter"),
    (f"SELECT c.id FROM (SELECT max(id) AS id FROM claim WHERE {PLACEHOLDER}) AS c", "rowfilter"),
    (f"SELECT c.id FROM (SELECT id FROM claim WHERE {PLACEHOLDER} LIMIT 1) AS c", "rowfilter"),
    (f"SELECT c.id FROM (SELECT id FROM claim TABLESAMPLE 10 WHERE {PLACEHOLDER}) AS c", "rowfilter"),
    (f"SELECT (SELECT max(id) FROM claim) AS v FROM (SELECT id FROM claim WHERE {PLACEHOLDER}) AS c", "rowfilter"),
    (f"UPDATE claim SET note = (SELECT max(k.note) FROM claim k) WHERE id = 2 AND {PLACEHOLDER}", "rowfilter"),
    ("SELECT id FROM claim WHERE id IN (SELECT id FROM (SELECT id, NULL AS secret FROM claim) AS c)", "masked"),
    (f"SELECT c.id FROM (SELECT claim.id FROM claim WHERE {PLACEHOLDER}) AS c", "rowfilter"),
    (f"SELECT id, note FROM claim WHERE {PLACEHOLDER}", "rowfilter"),
])
def test_any_other_read_of_a_narrowed_table_is_refused(text, variant):
    refused = _rewrite(text, variant)
    assert isinstance(refused, Refusal) and "`claim`" in refused.message, refused


def test_a_narrowed_table_is_found_under_its_federated_name():
    refused = _rewrite("SELECT c.id FROM pg.public.claim AS c", "rowfilter", objects=("pg.claim",),
                       registry={"pg": "public"})
    assert isinstance(refused, Refusal) and "`pg.claim`" in refused.message, refused


# On Oracle the policy's derived table reads the table exactly as the statement wrote it, its AS OF or SAMPLE clause
# included, and projects only the columns the statement reads; a table read for its rows alone projects the constant
# `1 AS MNEMIQ_ROW` (or `MNEMIQ_ROW_<n>`). Those shapes, and only those, are the rewrite's own read on Oracle.
ORACLE_OWN = [
    ("SELECT c.id FROM (SELECT id, NULL AS secret FROM claim AS OF SCN 1) c", "masked"),
    (f"SELECT c.id FROM (SELECT id FROM claim AS OF SCN 1 WHERE {PLACEHOLDER} AND ROWNUM > 0) c", "rowfilter"),
    (f"SELECT c.id FROM (SELECT id, NULL AS secret FROM claim SAMPLE (10) WHERE {PLACEHOLDER} AND ROWNUM > 0) c",
     "masked+rf"),
    (f"SELECT o.id FROM other o WHERE EXISTS (SELECT 1 FROM (SELECT 1 AS MNEMIQ_ROW FROM claim WHERE {PLACEHOLDER} "
     "AND ROWNUM > 0) k)", "rowfilter"),
    (f"SELECT o.id FROM other o WHERE EXISTS (SELECT 1 FROM (SELECT 1 AS MNEMIQ_ROW_2 FROM claim AS OF SCN 1 "
     f"WHERE {PLACEHOLDER} AND ROWNUM > 0) k)", "rowfilter"),
]


@pytest.mark.parametrize("text,variant", ORACLE_OWN)
def test_the_oracle_policy_s_own_derived_table_is_its_read(text, variant):
    assert _rewrite(text, variant, engine="oracle") is None


@pytest.mark.parametrize("text,variant", [
    # a copy that keeps a masked column, or reads the table under an alias of its own
    ("SELECT c.id FROM (SELECT id, secret FROM claim AS OF SCN 1) c", "masked"),
    (f"SELECT c.id FROM (SELECT id FROM claim AS OF SCN 1 k WHERE {PLACEHOLDER}) c", "rowfilter"),
    # a table clause holding anything but literals
    (f"SELECT c.id FROM (SELECT id FROM claim AS OF SCN TO_NUMBER('1') WHERE {PLACEHOLDER}) c", "rowfilter"),
    # a constant other than the policy's: another value, a string, a quoted or another name, beside a column
    (f"SELECT o.id FROM other o WHERE EXISTS (SELECT 1 FROM (SELECT 2 AS MNEMIQ_ROW FROM claim WHERE {PLACEHOLDER}) k)",
     "rowfilter"),
    (f"SELECT o.id FROM other o WHERE EXISTS (SELECT 1 FROM (SELECT '1' AS MNEMIQ_ROW FROM claim "
     f"WHERE {PLACEHOLDER}) k)", "rowfilter"),
    (f"SELECT o.id FROM other o WHERE EXISTS (SELECT 1 FROM (SELECT 1 AS \"MNEMIQ_ROW\" FROM claim "
     f"WHERE {PLACEHOLDER}) k)", "rowfilter"),
    (f"SELECT o.id FROM other o WHERE EXISTS (SELECT 1 FROM (SELECT 1 AS MNEMIQ_ROW_0 FROM claim "
     f"WHERE {PLACEHOLDER}) k)", "rowfilter"),
    (f"SELECT o.id FROM other o WHERE EXISTS (SELECT 1 FROM (SELECT 1 AS SECRET FROM claim WHERE {PLACEHOLDER}) k)",
     "rowfilter"),
    (f"SELECT c.id FROM (SELECT 1 AS MNEMIQ_ROW, secret FROM claim WHERE {PLACEHOLDER}) c", "rowfilter"),
    # the policy's wrapper without the row filter it must hold
    ("SELECT c.id FROM (SELECT id FROM claim AS OF SCN 1) c", "rowfilter"),
])
def test_any_other_read_of_a_narrowed_table_is_refused_on_oracle(text, variant):
    refused = _rewrite(text, variant, engine="oracle")
    assert isinstance(refused, Refusal) and "`CLAIM`" in refused.message, refused


@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
def test_the_rows_only_constant_is_the_rewrite_s_on_oracle_alone(engine):
    text = (f"SELECT o.id FROM other o WHERE EXISTS (SELECT 1 FROM (SELECT 1 AS MNEMIQ_ROW FROM claim WHERE {PLACEHOLDER} "
            "AND ROWNUM > 0) k)")
    assert _rewrite(text, "rowfilter", engine="oracle") is None
    refused = _rewrite(text, "rowfilter", engine=engine)
    assert isinstance(refused, Refusal) and "`claim`" in refused.message, refused


ORACLE_SCHEMA = {"CLAIM": {"ID", "SECRET", "NOTE"}, "OTHER": {"ID", "MNEMIQ_ROW"}}
ORACLE_POLICIES = {
    "masked": dict(masked={("CLAIM", "SECRET")}),
    "rowfilter": dict(row_filters={"CLAIM": "ID <> 1"}),
    "masked+rf": dict(masked={("CLAIM", "SECRET")}, row_filters={"CLAIM": "ID <> 1"}),
    "denied+rf": dict(denied={("CLAIM", "ID"), ("CLAIM", "SECRET"), ("CLAIM", "NOTE")}, row_filters={"CLAIM": "1 = 1"}),
}


@pytest.mark.parametrize("sql,clause,variants", [
    ("SELECT C.ID, C.SECRET FROM CLAIM AS OF SCN 1 C", "AS OF SCN 1", ["masked", "rowfilter", "masked+rf"]),
    ("SELECT C.ID, C.SECRET FROM CLAIM SAMPLE (10) C", "SAMPLE (10)", ["masked", "rowfilter", "masked+rf"]),
    ("SELECT O.ID FROM OTHER O WHERE EXISTS (SELECT 1 FROM CLAIM AS OF SCN 1 K WHERE MNEMIQ_ROW = 7)", "AS OF SCN 1",
     ["denied+rf"]),
])
def test_a_statement_reading_a_table_with_its_own_clause_is_approved_on_oracle_through_the_policy(sql, clause,
                                                                                                variants):
    """The statement as rendered is decided again with its policy's rewrite: on Oracle that rewrite reads the table as
    written, its clause kept, and projects only what is read, and it is approved as the rewrite's own read."""
    for variant in variants:
        visible = {t: set(c) for t, c in ORACLE_SCHEMA.items()}
        policy = AccessPolicy(**ORACLE_POLICIES[variant], policy_schema={t: set(c) for t, c in ORACLE_SCHEMA.items()})
        verdict = decide(sql, visible, dialect="oracle", target="oracle", policy=policy)
        assert isinstance(verdict, Approved), (variant, verdict)
        wrapped = [select for select in sqlglot.parse_one(verdict.target_sql, read="oracle").find_all(exp.Select)
                   if isinstance(select.parent, exp.Subquery) and isinstance(select.args["from_"].this, exp.Table)
                   and select.args["from_"].this.name == "CLAIM"]
        assert wrapped and all(clause in select.sql("oracle") for select in wrapped), (variant, verdict.target_sql)


@pytest.mark.parametrize("dialect,sql", [
    ("duckdb", "SELECT date_diff('month', a.opened, a.opened) AS d FROM acct a"),
    ("duckdb", "SELECT date_diff('year', a.opened, a.opened) AS d FROM acct a"),
    ("postgres", "SELECT age(a.opened, a.opened) AS d FROM acct a"),
])
def test_a_date_difference_rendered_with_age_is_approved_for_postgres(dialect, sql):
    # The PostgreSQL printer writes date_diff by month or year with AGE, a builtin over its arguments alone.
    visible, policy = _grant("none")
    verdict = decide(sql, visible, dialect=dialect, target="postgres", policy=policy)
    assert isinstance(verdict, Approved), verdict


@pytest.mark.parametrize("dialect,sql", [
    ("oracle", "SELECT id FROM claim WHERE secret = :id"),
    ("duckdb", "SELECT id FROM claim WHERE secret = $1"),
])
def test_a_bind_placeholder_the_rendering_names_is_refused_as_one(dialect, sql):
    visible, policy = _grant("none")
    verdict = decide(sql, visible, dialect=dialect, target="postgres", policy=policy)
    assert _as_rendered(verdict, "postgres") and "A bind placeholder" in verdict.message, verdict


@pytest.mark.parametrize("dialect,sql", [
    # A date_trunc is sent to Oracle as its TRUNC by the unit's format (`test_a_daily_grouping_on_oracle_stays_daily`).
    ("duckdb", "SELECT date_diff('day', o.PLACED, o.SHIPPED) AS d FROM ORDERS o"),
    ("duckdb", "SELECT datediff('day', o.PLACED, o.SHIPPED) AS d FROM ORDERS o"),
    ("duckdb", "SELECT date_add(o.PLACED, INTERVAL 1 MONTH) AS d FROM ORDERS o"),
    ("postgres", "SELECT date_add(o.PLACED, INTERVAL 1 MONTH) AS d FROM ORDERS o"),
])
def test_a_unit_oracle_is_not_handed_as_one_is_refused_naming_the_call(dialect, sql):
    # Refused for the call as it is written for Oracle, never for a word the statement did not write.
    visible = {"ORDERS": {"ID", "PLACED", "SHIPPED"}}
    verdict = decide(sql, visible, dialect=dialect, target="oracle", policy=AccessPolicy(policy_schema=visible))
    assert isinstance(verdict, Refusal), verdict
    assert "written as a string" not in verdict.message and "that call is not written for Oracle" in verdict.message, \
        verdict.message

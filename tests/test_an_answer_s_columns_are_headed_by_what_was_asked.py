"""An output column its caller gave no name is headed by what the caller wrote, whatever the statement that runs is
written as. Each case is decided, run, and its headings and rows read back."""
from __future__ import annotations

import sqlite3

import duckdb
import pytest
from sqlglot import exp, parse_one

from mnemiq.adapters.duckdb import DuckDBAdapter
from mnemiq.execute.render import render_result
from mnemiq.execute.runner import run
from mnemiq.sql.decide import decide
from mnemiq.sql.headings import _taken_by, keep_words, name_by_words
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.verdict import Approved, Refusal, RefusalCode

SCHEMA = {"orders": {"id", "amount", "region", "margin"}, "plain": {"id"}}
TABLES = ["CREATE TABLE orders (id INTEGER, amount INTEGER, region VARCHAR, margin INTEGER)",
          "INSERT INTO orders VALUES (1, 10, 'west', 3), (2, 20, 'east', 4)",
          "CREATE TABLE plain (id INTEGER)", "INSERT INTO plain VALUES (1)"]
FILTER = {"orders": "region = 'west' AND margin > 2"}
NEWEST = "(SELECT max(amount) FROM orders)"

# A statement, its headings, and its rows, with a row filter on `orders`.
HEADED = {
    "a subquery": (f"SELECT {NEWEST}", [NEWEST], [(10,)]),
    "a name given stays": (f"SELECT {NEWEST} AS top", ["top"], [(10,)]),
    "an EXISTS": ("SELECT EXISTS (SELECT 1 FROM orders WHERE amount > 5)",
                  ["EXISTS(SELECT 1 FROM orders WHERE amount > 5)"], [(True,)]),
    "an IN beside a column": ("SELECT id IN (SELECT id FROM orders), id FROM plain",
                              ["id IN (SELECT id FROM orders)", "id"], [(True, 1)]),
    "inside a sum": (f"SELECT 1 + {NEWEST}, {NEWEST}", [f"1 + {NEWEST}", NEWEST], [(11, 10)]),
    "inside a call": (f"SELECT coalesce({NEWEST}, 0) FROM plain", [f"coalesce({NEWEST}, 0)"], [(10,)]),
    "beside a quoted text": (f"SELECT 'a \"b\" ' || {NEWEST}", [f"'a \"b\" ' || {NEWEST}"], [('a "b" 10',)]),
    "a comment is no part of it": (f"SELECT {NEWEST} /* the newest */", [NEWEST], [(10,)]),
    "the first arm of a union": (f"SELECT {NEWEST} UNION ALL SELECT 1", [NEWEST], [(10,), (1,)]),
    "the second arm of a union": (f"SELECT 1 UNION ALL SELECT {NEWEST}", ["1"], [(1,), (10,)]),
    "arms matched by name": (f"SELECT {NEWEST} UNION ALL BY NAME SELECT {NEWEST}", [NEWEST], [(10,), (10,)]),
    "a derived table's, by a star": (f"SELECT * FROM (SELECT id, {NEWEST} FROM plain) q", ["id", NEWEST], [(1, 10)]),
    "twice in a derived table": (f"SELECT * FROM (SELECT {NEWEST}, {NEWEST}) q", [NEWEST, f"{NEWEST}_1"], [(10, 10)]),
    "a joined one's, by a star": (f"SELECT q.* FROM plain JOIN (SELECT id, {NEWEST} FROM plain) q ON q.id = plain.id",
                                  ["id", NEWEST], [(1, 10)]),
    "a WITH query's, by a star": (f"WITH q AS (SELECT {NEWEST}) SELECT * FROM q", [NEWEST], [(10,)]),
    "a subquery over a WITH query": ("WITH w AS (SELECT amount AS a FROM orders) SELECT (SELECT max(a) FROM w), 1 FROM w",
                                     ["(SELECT max(a) FROM w)", "1"], [(10, 1)]),
    "over two of them, one in the other": (
        "WITH w AS (SELECT amount AS a FROM orders), v AS (SELECT a + 1 AS a FROM w) SELECT EXISTS (SELECT 1 FROM v JOIN w ON true)",
        ["EXISTS(SELECT 1 FROM v JOIN w ON TRUE)"], [(True,)]),
    "a derived table's, by a pattern": (f"SELECT COLUMNS('max') FROM (SELECT id, {NEWEST} FROM plain) q", [NEWEST], [(10,)]),
    "ordered by its words": (f"SELECT DISTINCT {NEWEST} + id FROM plain ORDER BY {NEWEST} + id", [f"{NEWEST} + id"], [(11,)]),
    "ordered by its place": (f"SELECT {NEWEST} FROM plain ORDER BY 1", [NEWEST], [(10,)]),
    "grouped by all": (f"SELECT {NEWEST} + id, count(*) FROM plain GROUP BY ALL", [f"{NEWEST} + id", "count_star()"], [(11, 1)]),
    "what the engine heads otherwise stays": ("SELECT amount, (amount), amount + 1, max(margin) OVER () FROM orders",
                                              ["amount", "amount", "(amount + 1)", "max(margin) OVER ()"], [(10, 10, 11, 3)]),
}


def _decided(sql, policy, dialect="duckdb", schema=SCHEMA, **more) -> Approved:
    verdict = decide(sql, schema, None, policy=policy, dialect=dialect, target=dialect, **more)
    assert isinstance(verdict, Approved), verdict
    return verdict


@pytest.fixture
def con():
    with duckdb.connect() as made:
        for statement in TABLES:
            made.execute(statement)
        yield made


@pytest.mark.parametrize("sql, headings, rows", HEADED.values(), ids=HEADED)
def test_a_column_is_headed_by_its_caller_s_words(con, sql, headings, rows):
    verdict = _decided(sql, AccessPolicy(row_filters=FILTER, policy_schema=SCHEMA))
    got = con.execute(verdict.target_sql)
    assert ([column[0] for column in got.description], got.fetchall()) == (headings, rows)
    assert verdict.asked_plan == _decided(sql, AccessPolicy(policy_schema=SCHEMA)).asked_plan


def test_the_words_are_printed_from_the_expression_as_it_was_read(con):
    verdict = _decided("SELECT  (select MAX( amount )  from orders), DATE '2024-01-02' + (SELECT max(id) FROM orders)::INTEGER",
                       AccessPolicy(row_filters=FILTER, policy_schema=SCHEMA))
    assert [column[0] for column in con.execute(verdict.target_sql).description] == [
        NEWEST, "CAST('2024-01-02' AS DATE) + CAST((SELECT max(id) FROM orders) AS INT)"]


def test_a_pattern_matches_the_words_and_nothing_else(con):
    policy = AccessPolicy(row_filters=FILTER, policy_schema=SCHEMA)
    verdict = _decided(f"SELECT COLUMNS('mnemiq') FROM (SELECT id, {NEWEST} FROM plain) q", policy)
    with pytest.raises(duckdb.BinderException, match="No matching columns"):
        con.execute(verdict.target_sql)


def test_the_answer_shown_is_headed_so(tmp_path):
    with duckdb.connect(str(tmp_path / "o.duckdb")) as made:
        for statement in TABLES:
            made.execute(statement)
    adapter = DuckDBAdapter.duckdb(str(tmp_path / "o.duckdb"))
    verdict = decide(f"SELECT {NEWEST}", SCHEMA, adapter, dialect="duckdb", target="duckdb",
                     policy=AccessPolicy(row_filters=FILTER, policy_schema=SCHEMA))
    assert isinstance(verdict, Approved), verdict
    shown = render_result(run(adapter, verdict.target_sql).table)
    assert NEWEST in shown and "mnemiq" not in shown, shown


@pytest.mark.parametrize("dialect", ["duckdb", "sqlite"])
def test_a_masked_column_s_reading_is_headed_so(con, dialect):
    lite = sqlite3.connect(":memory:")
    for statement in TABLES:
        lite.execute(statement)
    sql = "SELECT (SELECT margin FROM orders LIMIT 1) FROM plain"
    verdict = _decided(sql, AccessPolicy(masked={("orders", "margin")}, policy_schema=SCHEMA), dialect)
    got = (lite if dialect == "sqlite" else con).execute(verdict.target_sql)
    assert ([column[0] for column in got.description], got.fetchall()) == (["(SELECT margin FROM orders LIMIT 1)"], [(None,)])


def test_the_words_are_in_the_caller_s_dialect():
    sql = "SELECT CAST((SELECT margin FROM orders LIMIT 1) AS DOUBLE) FROM plain"
    policy = AccessPolicy(masked={("orders", "margin")}, policy_schema=SCHEMA)
    verdict = decide(sql, SCHEMA, None, policy=policy, dialect="duckdb", target="sqlite")
    assert isinstance(verdict, Approved), verdict
    column, = parse_one(verdict.target_sql, read="sqlite").expressions
    assert column.alias == "CAST((SELECT margin FROM orders LIMIT 1) AS DOUBLE)" and "AS REAL)" in column.this.sql("sqlite")


@pytest.mark.parametrize("item", [f"coalesce(*COLUMNS('a'), {NEWEST})", f"COLUMNS(* REPLACE ({NEWEST} AS id)) + 1",
                                  f"COLUMNS('id') + {NEWEST}", "max(COLUMNS('id'))"])
def test_a_pattern_inside_an_expression_is_no_output(item):
    """DuckDB heads some of these by their text and some by the column matched, and `headings` names none of them."""
    verdict = decide(f"SELECT {item} FROM plain", SCHEMA, None, policy=AccessPolicy(row_filters=FILTER, policy_schema=SCHEMA),
                     dialect="duckdb", target="duckdb")
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.SELECT_STAR, verdict


def test_an_alias_the_decider_gives_is_in_no_heading():
    """Two sources hold a table of one name, and the decider gives the nearer an alias to tell them apart."""
    both = {"fa.o": {"id", "n"}, "fb.o": {"id", "n"}}
    sql = "SELECT id, (SELECT concat(fb.o.n) FROM fa.o) FROM fb.o"
    verdict = _decided(sql, AccessPolicy(policy_schema=both), schema=both, registry={"fa": "main", "fb": "main"})
    con = duckdb.connect()
    con.execute("ATTACH ':memory:' AS fa; ATTACH ':memory:' AS fb")
    for catalog in ("fa", "fb"):
        con.execute(f"CREATE TABLE {catalog}.main.o (id INTEGER, n VARCHAR); INSERT INTO {catalog}.main.o VALUES (1, '{catalog}')")
    got = con.execute(verdict.target_sql)
    assert "mnemiq_alias" in verdict.target_sql
    assert ([column[0] for column in got.description], got.fetchall()) == (["id", "(SELECT concat(fb.o.n) FROM fa.o)"], [(1, "fb")])
    con.close()


FIELDS = {
    "its last part": ("SELECT o.holder.n, o.holder.deep.m, holder.n, {found} FROM fb.o", ["n", "m", "n"], (7, 8, 7)),
    "in parentheses": ("SELECT (o.holder.n), {found} FROM fb.o", ["n"], (7,)),
    "parentheses in it": ("SELECT (o.holder).n, (o.holder).deep.m + 1, {found} FROM fb.o", ["(o.holder).n", "(o.holder).deep.m + 1"],
                          (7, 9)),
    "read by it from a derived table": ("SELECT d.n, {found} FROM (SELECT o.id, o.holder.n FROM fa.o WHERE EXISTS "
                                        "(SELECT 1 FROM fb.o WHERE fb.o.id = fa.o.id)) d, fb.o", ["n"], (7,)),
    "read by it from a WITH query": ("WITH d AS (SELECT o.holder.n, {found} FROM fb.o) SELECT d.n, true FROM d", ["n"], (7,)),
}


@pytest.mark.parametrize("rules", [{}, {"row_filters": {"fa.o": "id > 0"}}, {"row_filters": {"fb.o": "id > 0"}}],
                         ids=["no rule", "a filter on one", "a filter on the other"])
@pytest.mark.parametrize("sql, headings, row", FIELDS.values(), ids=FIELDS)
def test_a_field_of_a_column_is_headed_by(sql, headings, row, rules):
    """Where two sources hold a table of one name, and the decider gives one of them an alias."""
    kind = "STRUCT(n INTEGER, deep STRUCT(m INTEGER))"
    both = {"fa.o": {"id", "holder"}, "fb.o": {"id", "holder"}}
    types = {table: {"id": "INTEGER", "holder": kind} for table in both}
    found = "EXISTS (SELECT 1 FROM fa.o WHERE fa.o.id = fb.o.id) AS found"
    verdict = _decided(sql.format(found=found), AccessPolicy(policy_schema=both, policy_types=types, **rules), schema=both,
                       registry={"fa": "main", "fb": "main"}, types=types)
    con = duckdb.connect()
    con.execute("ATTACH ':memory:' AS fa; ATTACH ':memory:' AS fb")
    for catalog in ("fa", "fb"):
        con.execute(f"CREATE TABLE {catalog}.main.o (id INTEGER, holder {kind})")
        con.execute(f"INSERT INTO {catalog}.main.o VALUES (1, {{'n': 7, 'deep': {{'m': 8}}}})")
    got = con.execute(verdict.target_sql)
    assert "mnemiq_alias" in verdict.target_sql
    assert [column[0] for column in got.description][:-1] == headings and got.fetchall() == [(*row, True)], verdict.target_sql
    con.close()


@pytest.mark.parametrize("sql", [f"SELECT {NEWEST}", "SELECT amount + 1, max(amount) OVER () FROM orders",
                                 f"SELECT * FROM (SELECT {NEWEST}) q"])
def test_a_statement_no_rule_changes_is_sent_as_before(sql):
    sent = _decided(sql, AccessPolicy(policy_schema=SCHEMA)).target_sql
    assert all(not isinstance(item, exp.Alias) for select in parse_one(sent, read="duckdb").find_all(exp.Select)
               for item in select.expressions), sent


def test_a_list_nothing_can_read_the_names_of_is_sent_as_before():
    sent = _decided(f"SELECT id FROM plain WHERE id IN (SELECT {NEWEST} - 9)", AccessPolicy(row_filters=FILTER, policy_schema=SCHEMA))
    tree = parse_one(sent.target_sql, read="duckdb")
    assert all(not isinstance(item, exp.Alias) for item in tree.find(exp.In).args["query"].this.expressions), sent


def test_postgresql_names_such_a_column_itself():
    sent = _decided(f"SELECT {NEWEST}, EXISTS (SELECT 1 FROM orders)", AccessPolicy(row_filters=FILTER, policy_schema=SCHEMA),
                    "postgres").target_sql
    assert all(not isinstance(item, exp.Alias) for item in parse_one(sent, read="postgres").expressions), sent


def test_on_oracle_a_name_is_one_oracle_takes():
    """At most 128 bytes, with no double quote in it, and two cut alike are told apart by a number."""
    schema = {"ORDERS": {"ID", "AMOUNT", "MARGIN"}, "PLAIN": {"ID"}}
    policy = AccessPolicy(row_filters={"ORDERS": "MARGIN > 2"}, policy_schema=schema)
    many = " AND ".join(f"AMOUNT <> {n}00000000" for n in range(1, 10))
    sql = (f"SELECT (SELECT MAX(\"AMOUNT\") FROM ORDERS), (SELECT MAX(AMOUNT) FROM ORDERS WHERE {many}), "
           f"(SELECT MIN(ID) FROM ORDERS WHERE {many}), (SELECT MAX(AMOUNT) FROM ORDERS WHERE {many} AND ID = 1), ID FROM PLAIN")
    sent = parse_one(_decided(sql, policy, "oracle", schema).target_sql, read="oracle")
    names = [item.alias for item in sent.expressions]
    assert names[0] == "(SELECT max('AMOUNT') FROM ORDERS)" and names[4] == ""
    assert names[1].startswith("(SELECT max(AMOUNT) FROM ORDERS WHERE") and names[3] == names[1][:123] + "... 2" and names[1].endswith("...")
    assert len(set(names)) == 5 and all(len(name.encode()) <= 128 and '"' not in name for name in names)
    words = "(SELECT max(AMOUNT) FROM ORDERS)"  # a name its caller gives another column is not given again
    beside = parse_one(_decided(f'SELECT ID AS "{words}", (SELECT MAX(AMOUNT) FROM ORDERS) FROM PLAIN', policy, "oracle",
                                schema).target_sql, read="oracle").expressions
    assert [item.alias for item in beside] == [words, f"{words} 2"]
    wide = parse_one(_decided(f"SELECT (SELECT MAX(AMOUNT) FROM ORDERS WHERE '{'é' * 90}' <> 'x') FROM PLAIN", policy, "oracle",
                              schema).target_sql, read="oracle").expressions[0].alias
    assert 126 <= len(wide.encode()) <= 128


def test_names_cut_alike_are_numbered_past_every_name_there():
    words, cut = "a" * 200, "a" * 125 + "..."
    assert _taken_by("oracle", words, set()) == cut
    assert _taken_by("oracle", words, {cut}) == "a" * 123 + "... 2"
    assert _taken_by("oracle", words, {cut, "a" * 123 + "... 2"}) == "a" * 123 + "... 3"
    assert _taken_by("oracle", "é" * 90, set()) == "é" * 62 + "..."
    assert _taken_by("oracle", "é" * 90, {"é" * 62 + "..."}) == "é" * 61 + "... 2"
    assert _taken_by("oracle", "a" * 128, set()) == "a" * 128 and _taken_by("oracle", "a", {"a"}) == "a 2"
    assert _taken_by("oracle", "a" * 127, {"a" * 127}) == "a" * 123 + "... 2"
    assert _taken_by("duckdb", words, {words}) == words
    assert _taken_by("mysql", words, set()) == words and _taken_by("mysql", "é" * 256, set()) == "é" * 256
    assert _taken_by("mysql", "é" * 257, set()) == "é" * 253 + "..."


def test_an_expression_whose_words_were_not_kept_is_headed_by_its_place():
    tree = parse_one("SELECT id, (SELECT max(mnemiq_source.n) FROM o AS mnemiq_source), (SELECT 1) FROM p", read="duckdb")
    name_by_words(tree, "duckdb")
    assert [item.alias for item in tree.expressions] == ["", "column 2", ""]


@pytest.mark.parametrize("engine", ["postgres", "postgresql", "PostgreSQL"])
def test_postgresql_by_each_of_its_names_gets_none(engine):
    tree = parse_one("SELECT (SELECT max(mnemiq_source.n) FROM o AS mnemiq_source) FROM p", read="postgres")
    name_by_words(tree, engine)
    assert tree.expressions[0].alias == ""


def test_a_name_of_the_caller_s_own_is_none_of_the_decider_s():
    tree = parse_one("SELECT (SELECT max(mnemiq_source.n) FROM o AS mnemiq_source) FROM p", read="duckdb")
    keep_words(tree, "duckdb")
    name_by_words(tree, "duckdb")
    assert tree.expressions[0].alias == ""


def test_a_lateral_query_s_list_is_named_too():
    tree = parse_one("SELECT q.a FROM p, LATERAL (SELECT (SELECT 1 FROM o AS mnemiq_source), 2 AS a) q", read="duckdb")
    name_by_words(tree, "duckdb")
    assert [item.alias for item in tree.find(exp.Lateral).this.this.expressions] == ["column 1", "a"]


def test_a_pattern_further_in_is_part_of_the_words():
    tree = parse_one("SELECT (SELECT COLUMNS('a') FROM o AS mnemiq_source) FROM q", read="duckdb")
    name_by_words(tree, "duckdb")
    assert tree.expressions[0].alias == "column 1"


@pytest.mark.parametrize("item", ["COLUMNS('a')", "COLUMNS('a') + (SELECT 1 FROM o AS mnemiq_source)", "q.*", "mnemiq_source.n",
                                  "(mnemiq_source.n)", "mnemiq_source.holder.n", "(mnemiq_source.holder.deep.m)",
                                  "mnemiq_source.holder.*"])
def test_a_column_or_a_pattern_keeps_its_heading(item):
    tree = parse_one(f"SELECT {item} FROM q", read="duckdb")
    name_by_words(tree, "duckdb")
    assert not isinstance(tree.expressions[0], exp.Alias), tree

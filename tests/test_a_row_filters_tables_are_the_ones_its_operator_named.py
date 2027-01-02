"""A row filter's tables are the ones its operator named, whatever the statement's own WITH queries are called.

A statement's answer does not depend on the names it gives its WITH queries. Each statement below is decided under row
filters that admit the same rows, each reading another table or calling a function of the source, with its WITH queries
named like the table one of them reads, or otherwise; and each answer is held to the one a plain DuckDB gives the same
statement, no policy and no mnemiq in between, over a copy of the source that holds the admitted rows alone. The same
for the rows a write leaves. Where a row filter is applied, the statement is sent with its WITH queries under names
nothing else has (`rls._withs_apart`), each read by the name the statement knows it by; with no policy, or a mask
alone, they are sent as written. Oracle's cases read the text that is sent.

The cases over a PostgreSQL source run on the server MNEMIQ_TEST_PG_KEYS_DSN names, in a database of their own; without
it they skip, or fail where MNEMIQ_TEST_PG_KEYS_REQUIRED is 1 (`tests/pg_server.py`).
"""

from __future__ import annotations

import random
import sqlite3
import uuid
from pathlib import Path

import duckdb
import pytest
import sqlglot
from sqlglot import exp

from mnemiq.adapters.duckdb import DuckDBAdapter
from mnemiq.authz.grants import GrantSet
from mnemiq.sql.decide import decide
from mnemiq.sql.decide_write import decide_write
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.scope import cte_bindings
from mnemiq.sql.verdict import Approved, ApprovedWrite, Refusal, RefusalCode
from tests.pg_server import server_dsn

MADE = ["CREATE TABLE orders (id INTEGER, amount INTEGER)", "CREATE TABLE plain (id INTEGER, a INTEGER)",
        "CREATE TABLE ent (oid INTEGER)", "CREATE TABLE perm (pid INTEGER, ok INTEGER)",
        "INSERT INTO plain VALUES (1, 5), (2, 6), (3, 7), (4, 8)", "INSERT INTO ent VALUES (1), (4)",
        "INSERT INTO perm VALUES (1, 1), (2, 0), (4, 1)"]
EVERY = "INSERT INTO orders VALUES (1, 10), (2, 20), (3, 30), (4, 40)"
ADMITTED = "INSERT INTO orders VALUES (1, 10), (4, 40)"
SCHEMA = {"orders": {"id", "amount"}, "plain": {"id", "a"}, "ent": {"oid"}, "perm": {"pid", "ok"}}
VISIBLE = {table: SCHEMA[table] for table in ("orders", "plain")}
# Each admits rows 1 and 4.
FILTERS = {
    "ent": "EXISTS (SELECT 1 FROM ent WHERE ent.oid = id)",
    "perm": "id IN (SELECT p.pid FROM perm AS p WHERE p.ok = 1)",
    "both": "id IN (SELECT oid FROM ent) AND NOT EXISTS (SELECT 1 FROM perm WHERE pid = id AND ok = 0)",
    "a WITH of its own": "id IN (WITH mine AS (SELECT oid FROM ent) SELECT oid FROM mine)",
    "a WITH named as its table": "id IN (WITH ent AS (SELECT oid FROM ent) SELECT oid FROM ent)",
    "values of the row": "amount IN (10, 40)",
}
# {n}: what the statement calls its WITH query.
STATEMENTS = {
    "not read": "WITH {n} AS (SELECT 2 AS oid, 2 AS pid, 1 AS ok) SELECT id, amount FROM orders",
    "read beside it": "WITH {n} AS (SELECT 2 AS oid, 2 AS pid, 1 AS ok) SELECT o.id, {n}.oid FROM orders AS o, {n}",
    "read aliased": "WITH {n} AS (SELECT 2 AS oid, 2 AS pid, 1 AS ok) SELECT o.id, x.oid FROM orders AS o, {n} AS x",
    "read twice": "WITH {n} AS (SELECT 2 AS oid, 2 AS pid, 1 AS ok) "
                  "SELECT o.id, x.oid, {n}.pid FROM orders AS o JOIN {n} AS x ON x.ok = 1 JOIN {n} ON {n}.ok = x.ok",
    "a column list": "WITH {n}(oid, pid, ok) AS (SELECT 2, 2, 1) SELECT o.id, {n}.pid FROM orders AS o, {n}",
    "a star": "WITH {n} AS (SELECT 2 AS oid, 2 AS pid, 1 AS ok) SELECT * FROM {n}, (SELECT id FROM orders) AS o",
    "its own star": "WITH {n} AS (SELECT 2 AS oid, 2 AS pid, 1 AS ok) SELECT orders.id, {n}.* FROM orders, {n}",
    "over the filtered table": "WITH {n} AS (SELECT id AS oid, 3 AS pid, 1 AS ok FROM orders) SELECT oid, pid FROM {n}",
    "two, the second over the first": "WITH {n} AS (SELECT 2 AS oid, 2 AS pid, 1 AS ok), b AS (SELECT o.id FROM orders "
                                      "AS o JOIN {n} ON {n}.ok = 1) SELECT id FROM b",
    "in a derived table": "SELECT x.id FROM (WITH {n} AS (SELECT 3 AS oid, 3 AS pid, 1 AS ok) SELECT id FROM orders) AS x",
    "in an IN": "SELECT a FROM plain WHERE id IN (WITH {n} AS (SELECT 2 AS oid, 2 AS pid, 1 AS ok) SELECT id FROM orders)",
    "in a scalar subquery": "SELECT p.id, (WITH {n} AS (SELECT 2 AS oid, 2 AS pid, 1 AS ok) SELECT max(o.amount) FROM "
                            "orders AS o WHERE o.id <= p.id) AS top FROM plain AS p",
    "around a set operation": "WITH {n} AS (SELECT 2 AS oid, 2 AS pid, 1 AS ok) SELECT id FROM plain WHERE a > 7 UNION ALL "
                              "SELECT id FROM orders UNION ALL SELECT oid FROM {n}",
    "in one arm of a set operation": "SELECT id FROM plain WHERE a > 7 UNION ALL (WITH {n} AS (SELECT 2 AS oid, 2 AS pid, "
                                     "1 AS ok) SELECT id FROM orders)",
    "inside another WITH": "WITH a AS (WITH {n} AS (SELECT 2 AS oid, 2 AS pid, 1 AS ok) SELECT id FROM orders) SELECT id FROM a",
    "one name at two depths": "WITH {n} AS (SELECT 2 AS oid, 2 AS pid, 1 AS ok) SELECT d.id, {n}.oid FROM {n}, (WITH {n} AS "
                              "(SELECT 3 AS oid, 3 AS pid, 1 AS ok) SELECT orders.id + {n}.oid AS id FROM orders, {n}) AS d",
    "RECURSIVE": "WITH RECURSIVE {n}(oid, pid, ok) AS (SELECT 2, 2, 1 UNION ALL SELECT oid + 1, pid + 1, 1 FROM {n} WHERE "
                 "oid < 3) SELECT o.id, {n}.oid FROM orders AS o, {n}",
    "RECURSIVE over the filtered table": "WITH RECURSIVE {n}(oid, pid, ok) AS (SELECT 2, 2, 1 UNION ALL SELECT o.id + 2, "
                                         "o.id + 2, 1 FROM {n} JOIN orders AS o ON o.id > {n}.oid) SELECT oid FROM {n}",
}
# What a statement calls its WITH query, and the filter it is decided under; named `zz` it is its own control.
NAMED = [("ent", "ent"), ("zz", "ent"), ("perm", "perm"), ('"Ent"', "both"), ("PERM", "both"),
         ("ent", "a WITH of its own"), ("ent", "a WITH named as its table"), ("mine", "a WITH of its own"),
         ("ent", "values of the row")]


def _policy(row_filter, schema=SCHEMA, **rules):
    filters = {"orders": row_filter} if row_filter else {}
    return AccessPolicy(row_filters=filters, policy_schema={t: set(c) for t, c in schema.items()}, **rules)


def _read(sql, row_filter, adapter=None, **rules):
    return decide(sql, VISIBLE, adapter, dialect="duckdb", target="duckdb", policy=_policy(row_filter, **rules))


def _plain(orders):
    con = duckdb.connect()
    for statement in [*MADE, orders]:
        con.execute(statement)
    return con


def _answer(con, sql):
    got = con.execute(sql)
    return [column[0] for column in got.description], sorted(got.fetchall())


@pytest.fixture(scope="module")
def admitted():
    """A DuckDB of the admitted rows alone, asked each statement as written."""
    with _plain(ADMITTED) as con:
        yield con


@pytest.fixture(scope="module", params=["a DuckDB file", "a SQLite file", "PostgreSQL"])
def source(request, tmp_path_factory):
    """The source with every row, through the adapter mnemiq reads it by."""
    path = str(tmp_path_factory.mktemp("source") / "source.db")
    if request.param == "a DuckDB file":
        with duckdb.connect(path) as con:
            for statement in [*MADE, EVERY]:
                con.execute(statement)
        adapter = DuckDBAdapter.duckdb(path)
    elif request.param == "a SQLite file":
        with sqlite3.connect(path) as con:
            for statement in [*MADE, EVERY]:
                con.execute(statement)
        con.close()
        adapter = DuckDBAdapter.sqlite(path)
    else:
        import psycopg
        from psycopg.conninfo import make_conninfo

        dsn, database = server_dsn(), f"named_{uuid.uuid4().hex[:10]}"
        with psycopg.connect(dsn, autocommit=True) as admin:
            admin.execute(f"CREATE DATABASE {database}")
            try:
                with psycopg.connect(make_conninfo(dsn, dbname=database), autocommit=True) as con:
                    for statement in [*MADE, EVERY]:
                        con.execute(statement)
                adapter = DuckDBAdapter.postgres(make_conninfo(dsn, dbname=database))
                yield adapter
                adapter.close()
            finally:
                admin.execute(f"DROP DATABASE {database} WITH (FORCE)")
        return
    yield adapter
    adapter.close()


@pytest.mark.parametrize("statement", STATEMENTS.values(), ids=STATEMENTS)
def test_an_answer_does_not_depend_on_what_a_statement_calls_its_with_queries(source, admitted, statement):
    for name, what in NAMED:
        sql = statement.replace("{n}", name)
        verdict = _read(sql, FILTERS[what], source)
        assert isinstance(verdict, Approved), (sql, what, verdict)
        assert _answer(source._con, verdict.target_sql) == _answer(admitted, sql), (what, verdict.target_sql)


def test_a_with_query_over_the_table_it_is_named_as_reads_that_table(source, admitted):
    for sql in ("WITH orders AS (SELECT id, amount FROM orders WHERE amount > 10) SELECT id FROM orders",
                "WITH RECURSIVE orders AS (SELECT id, amount FROM orders WHERE amount > 10) SELECT id FROM orders",
                "WITH RECURSIVE orders AS (SELECT id FROM orders UNION ALL SELECT id + 10 FROM orders WHERE id < 10) "
                "SELECT id FROM orders",
                "SELECT o.id, d.id AS other FROM orders AS o, (WITH orders AS (SELECT id FROM orders WHERE id > 1) "
                "SELECT id FROM orders) AS d"):
        for row_filter in FILTERS.values():
            verdict = _read(sql, row_filter, source)
            assert isinstance(verdict, Approved), (sql, verdict)
            assert _answer(source._con, verdict.target_sql) == _answer(admitted, sql), verdict.target_sql


@pytest.mark.parametrize("made,row_filter", [
    ("may_see(x)", "may_see(id)"),
    ("is_nan(x)", "is_nan(id)"),
    ("is_ascii(x)", "main.is_ascii(id)"),
    ('"or"(x, y)', '"or"(id, 1)'),
    ('"and"(x, y)', 'amount > 0 AND "and" /* both */ (id, 1)'),
    ('"!"(x)', "!id"),
])
def test_a_function_a_row_filter_calls_reads_the_source_s_own_tables(tmp_path, admitted, made, row_filter):
    """A macro of the file, which its operator trusts, reads a table that the filter's own text does not name."""
    path = str(tmp_path / "source.db")
    with duckdb.connect(path) as con:
        for statement in [*MADE, EVERY, f"CREATE MACRO {made} AS EXISTS (SELECT 1 FROM ent WHERE ent.oid = x)"]:
            con.execute(statement)
    adapter = DuckDBAdapter.duckdb(path, trust_views=True)
    try:
        for what in ("not read", "read beside it", "in a derived table", "inside another WITH", "RECURSIVE"):
            for name in ("ent", "zz"):
                sql = STATEMENTS[what].replace("{n}", name)
                verdict = _read(sql, row_filter, adapter)
                assert isinstance(verdict, Approved), (sql, verdict)
                assert _answer(adapter._con, verdict.target_sql) == _answer(admitted, sql), verdict.target_sql
    finally:
        adapter.close()


WRITES = {
    "INSERT, the WITH before it": "WITH {n} AS (SELECT 2 AS oid, 2 AS pid, 1 AS ok) INSERT INTO plain (id, a) SELECT o.id, "
                                  "{n}.oid FROM orders AS o, {n}",
    "INSERT, the WITH in its query": "INSERT INTO plain (id, a) WITH {n} AS (SELECT 2 AS oid, 2 AS pid, 1 AS ok) SELECT id, "
                                     "amount FROM orders",
    "INSERT into the filtered table": "INSERT INTO orders (id, amount) WITH {n} AS (SELECT 2 AS oid, 2 AS pid, 1 AS ok) "
                                      "SELECT id + 4, amount FROM orders",
    "UPDATE, in its SET": "UPDATE plain SET a = (WITH {n} AS (SELECT 2 AS oid, 2 AS pid, 1 AS ok) SELECT max(amount) FROM "
                          "orders WHERE orders.id < 4) WHERE id = 1",
    "UPDATE, in its WHERE": "UPDATE plain SET a = 0 WHERE id IN (WITH {n} AS (SELECT 2 AS oid, 2 AS pid, 1 AS ok) SELECT id "
                            "FROM orders)",
    "INSERT, a WITH named as the table written": "INSERT INTO plain (id, a) WITH plain AS (SELECT 2 AS oid) SELECT "
                                                "orders.id, plain.oid FROM orders, plain",
    "UPDATE, a WITH named as the table written": "UPDATE plain SET a = (WITH plain AS (SELECT 2 AS oid) SELECT "
                                                "max(amount) + max(plain.oid) FROM orders, plain) WHERE id = 1",
    "DELETE": "DELETE FROM plain WHERE id IN (WITH {n} AS (SELECT 2 AS oid, 2 AS pid, 1 AS ok) SELECT id FROM orders)",
}


@pytest.mark.parametrize("statement", WRITES.values(), ids=WRITES)
def test_a_write_does_not_depend_on_what_it_calls_its_with_queries(statement):
    grants = GrantSet(frozenset(VISIBLE), writable=frozenset(VISIBLE))
    for name in ("ent", "perm", "zz"):
        sql = statement.replace("{n}", name)
        added = "SELECT id, a FROM plain UNION ALL SELECT id, amount FROM orders WHERE id > 4"
        with _plain(ADMITTED) as right:
            right.execute(sql)
            left = _answer(right, added)
        for what, row_filter in FILTERS.items():
            verdict = decide_write(sql, VISIBLE, grants, policy=_policy(row_filter), dialect="duckdb", writes_enabled=True)
            assert isinstance(verdict, ApprovedWrite), (sql, what, verdict)
            with _plain(EVERY) as con:
                con.execute(verdict.target_sql)
                assert _answer(con, added) == left, (what, verdict.target_sql)


def _generated(chance: random.Random, deep: int = 2) -> str:
    """A statement of nested queries, each with the columns id, oid and pid, whose WITH queries and aliases are named
    from a few names, the schema's and the decider's own among them."""

    def name() -> str:
        word = chance.choice(["ent", "ent", "perm", "orders", "plain", "w", "mnemiq_with", "mnemiq_with_1", "mnemiq_source"])
        return chance.choice([word, word, word.upper(), f'"{word.title()}"'])

    def source(known: list[str]) -> tuple[str, bool]:
        word = chance.choice([*known, *known, "orders", "orders", "plain"])
        return word, word.strip('"').lower() in {k.strip('"').lower() for k in known}

    def query(depth: int, known: list[str]) -> str:
        known, clause = list(known), ""
        if depth and chance.random() < 0.7:
            clauses, recursive, own = [], chance.random() < 0.3, set()
            for _ in range(chance.randint(1, 2)):
                new = name()
                fold = new.strip('"').lower()
                if fold in own:
                    continue
                own.add(fold)
                if recursive:  # of one shape, which ends: another that reads its own name might not
                    beside, more = (" JOIN orders AS o ON o.id > r.id", "o.id") if fold not in VISIBLE else ("", "1")
                    body = (f"SELECT 2 AS id, 2 AS oid, 2 AS pid UNION ALL SELECT r.id + {more}, r.oid + {more}, r.pid + "
                            f"{more} FROM {new} AS r{beside} WHERE r.id < 4")
                else:
                    body = query(depth - 1, known)
                clauses.append(f"{new} AS ({body})")
                known.append(new)
            clause = f"WITH {'RECURSIVE ' * recursive}{', '.join(clauses)} "
        words, a_query = source(known)
        alias = chance.choice([" AS s", " AS ent", " AS mnemiq_source", " AS mnemiq_with"] + ["", ""] * a_query)
        read = alias[4:] or words
        keys = ("id", "oid", "pid") if a_query else ("id", "id", "id")
        where = ""
        if depth and chance.random() < 0.5:
            where = f" WHERE {read}.id IN (SELECT q.id FROM ({query(depth - 1, known)}) AS q)"
        body = f"SELECT {read}.{keys[0]} AS id, {read}.{keys[1]} AS oid, {read}.{keys[2]} AS pid FROM {words}{alias}{where}"
        if depth and chance.random() < 0.3:
            body += f" UNION ALL SELECT u.id, u.oid, u.pid FROM ({query(depth - 1, known)}) AS u"
        return clause + body

    return query(deep, [])


def test_generated_statements_answer_as_over_the_admitted_rows_alone():
    """The source has tables with the names the decider gives a WITH query and a source, too, and filters that read them."""
    named_so = {"mnemiq_with": {"oid"}, "mnemiq_source": {"pid", "ok"}}
    made = ["CREATE TABLE mnemiq_with AS SELECT * FROM ent", "CREATE TABLE mnemiq_source AS SELECT * FROM perm"]
    filters = [*FILTERS.values(), "id IN (SELECT oid FROM mnemiq_with)",
               "EXISTS (SELECT 1 FROM mnemiq_source WHERE mnemiq_source.pid = id AND ok = 1)"]
    approved = 0
    with _plain(EVERY) as con, _plain(ADMITTED) as admitted:
        for statement in made:
            con.execute(statement)
            admitted.execute(statement)
        for seed in range(110):
            sql = _generated(random.Random(seed))
            try:
                right = _answer(admitted, sql)
            except duckdb.Error:
                continue  # no statement DuckDB runs
            policy = _policy(filters[seed % len(filters)], {**SCHEMA, **named_so})
            verdict = decide(sql + " LIMIT 1000", VISIBLE, dialect="duckdb", target="duckdb", policy=policy)
            if isinstance(verdict, Refusal):
                continue
            approved += 1
            assert _answer(con, verdict.target_sql) == right, (seed, sql, verdict.target_sql)
    assert approved > 60


def _with_names(sql, dialect="duckdb"):
    tree = sqlglot.parse_one(sql, read=dialect)
    bound = cte_bindings(tree, dialect)
    return [cte.alias for cte in tree.find_all(exp.CTE)], [t.name for t in tree.find_all(exp.Table) if id(t) in bound]


def test_a_statement_no_row_filter_is_laid_into_keeps_the_names_of_its_with_queries():
    sql = "WITH w AS (SELECT id FROM orders), ent AS (SELECT id FROM w) SELECT w.id FROM w JOIN ent ON ent.id = w.id"
    written = ["w", "ent"], ["w", "ent", "w"]
    assert _with_names(sql) == written
    for rules in ({}, {"masked": {("orders", "id")}}, {"denied": {("orders", "amount")}}):
        verdict = _read(sql, None, **rules)
        assert isinstance(verdict, Approved), verdict
        assert _with_names(verdict.target_sql) == written, verdict.target_sql
    for row_filter in FILTERS.values():
        names, reads = _with_names(_read(sql, row_filter).target_sql)
        assert {"mnemiq_with", "mnemiq_with_1"} <= set(names) and "w" not in names, names
        assert {"mnemiq_with", "mnemiq_with_1"} <= set(reads) and "w" not in reads, reads
    # A filter on a table the statement does not read is not applied.
    other = "WITH ent AS (SELECT id FROM plain) SELECT id FROM ent"
    assert _with_names(_read(other, FILTERS["ent"]).target_sql) == (["ent"], ["ent"])


def test_a_with_query_is_read_by_the_name_the_statement_knows_it_by():
    sent = _read('WITH "Ent" AS (SELECT id FROM plain) SELECT ent.id, x.id AS other, (SELECT count(*) FROM orders) AS n '
                 'FROM ent JOIN "Ent" AS x ON x.id = ent.id', FILTERS["ent"]).target_sql
    assert "FROM mnemiq_with AS ent JOIN mnemiq_with AS x ON" in sent, sent
    # As the statement writes the name there, quotes kept.
    sent = _read('WITH ent AS (SELECT id FROM plain) SELECT "Ent".id, (SELECT count(*) FROM orders) AS n FROM "Ent"',
                 FILTERS["ent"]).target_sql
    assert 'FROM mnemiq_with AS "Ent"' in sent, sent
    sent = _read('WITH "order" AS (SELECT id FROM plain) SELECT "order".id, (SELECT count(*) FROM orders) AS n FROM "order"',
                 FILTERS["ent"]).target_sql
    assert 'FROM mnemiq_with AS "order"' in sent, sent


def test_each_query_is_read_by_the_name_of_the_one_the_statement_names():
    """Two queries of one name at two depths are two names, each read where the statement reads that query."""
    sent = _read("WITH w AS (SELECT 7 AS n) SELECT w.n, d.n AS other, d.id FROM w, (WITH w AS (SELECT 8 AS n) SELECT w.n, "
                 "orders.id FROM w, orders) AS d", FILTERS["ent"]).target_sql
    assert sorted(_with_names(sent)[0]) == ["mnemiq_with", "mnemiq_with_1"], sent
    assert "WITH mnemiq_with AS (SELECT 7 AS n)" in sent and "(WITH mnemiq_with_1 AS (SELECT 8 AS n)" in sent, sent
    assert "FROM mnemiq_with AS w CROSS JOIN (WITH" in sent or "FROM mnemiq_with AS w, (WITH" in sent, sent


def test_one_row_filter_is_enough_wherever_its_table_stands(admitted):
    """Two tables, one with a row filter and the other with a mask."""
    sql = ("WITH ent AS (SELECT 2 AS oid) SELECT {} AS id, plain.a FROM {} WHERE plain.id = orders.id AND "
           "plain.id IN (1, 2, 4)")
    for first, second in (("orders", "plain"), ("plain", "orders")):
        asked = sql.format(f"{first}.id", f"{first}, {second}")
        verdict = _read(asked, FILTERS["ent"], masked={("plain", "a")})
        assert sorted((one.object, one.rows, one.columns) for one in verdict.narrowed) == [
            ("orders", True, False), ("plain", False, True)]
        with _plain(EVERY) as con:
            right = [(id_, None) for id_, _ in _answer(admitted, asked)[1]]
            assert _answer(con, verdict.target_sql)[1] == right, verdict.target_sql


def test_the_name_given_is_one_nothing_else_has(admitted):
    named = "WITH mnemiq_with AS (SELECT id FROM orders), MNEMIQ_WITH_2 AS (SELECT 1 AS mnemiq_with_1) SELECT " \
            "mnemiq_with.id, mnemiq_with_1 FROM mnemiq_with, mnemiq_with_2"
    verdict = _read(named, FILTERS["ent"])
    assert sorted(_with_names(verdict.target_sql)[0]) == ["mnemiq_with_3", "mnemiq_with_4"], verdict.target_sql
    with _plain(EVERY) as con:
        assert _answer(con, verdict.target_sql) == _answer(admitted, named)
    schema = {**SCHEMA, "mnemiq_with": {"oid", "mnemiq_with_1"}}
    policy = _policy("id IN (SELECT oid FROM mnemiq_with)", schema)
    verdict = decide("WITH w AS (SELECT 2 AS oid) SELECT id FROM orders", VISIBLE, dialect="duckdb", target="duckdb",
                     policy=policy)
    assert _with_names(verdict.target_sql) == (["mnemiq_with_2"], []), verdict.target_sql


def test_what_a_caller_is_shown_keeps_its_names_and_is_decided_alike():
    for statement in STATEMENTS.values():
        sql = statement.replace("{n}", "ent")
        for row_filter in (FILTERS["ent"], FILTERS["a WITH of its own"]):
            verdict = _read(sql, row_filter)
            assert "mnemiq_" not in verdict.asked_sql + verdict.model_sql(), verdict.asked_sql
            again = _read(verdict.asked_sql, row_filter)
            assert (again.target_sql, again.asked_sql) == (verdict.target_sql, verdict.asked_sql)


def test_two_queries_one_with_gives_one_name_are_refused_by_the_source_as_before(tmp_path):
    path = str(tmp_path / "source.db")
    with duckdb.connect(path) as con:
        for statement in [*MADE, EVERY]:
            con.execute(statement)
    adapter = DuckDBAdapter.duckdb(path)
    try:
        for row_filter in (None, *FILTERS.values()):
            verdict = _read("WITH w AS (SELECT 1 AS n), W AS (SELECT 2 AS n) SELECT o.id, w.n FROM orders AS o, w",
                            row_filter, adapter)
            assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.EXPLAIN_FAILED, verdict
    finally:
        adapter.close()


ORACLE = {"ORDERS": {"ID", "AMOUNT"}, "PLAIN": {"ID", "A"}, "ENT": {"OID"}}
ORACLE_FILTERS = ["EXISTS (SELECT 1 FROM ENT WHERE ENT.OID = ID)", "ID IN (SELECT e.OID FROM ENT e)"]


@pytest.mark.parametrize("sql", [
    "WITH ENT AS (SELECT A AS OID FROM PLAIN) SELECT ID, AMOUNT FROM ORDERS",
    "WITH ENT AS (SELECT A AS OID FROM PLAIN) SELECT o.ID, ENT.OID FROM ORDERS o JOIN ENT ON ENT.OID = o.ID",
    'WITH "ENT" AS (SELECT A AS OID FROM PLAIN) SELECT o.ID, x.OID FROM ORDERS o JOIN "ENT" x ON x.OID = o.ID',
    "SELECT x.ID FROM (WITH ENT AS (SELECT A AS OID FROM PLAIN) SELECT ID FROM ORDERS) x",
    "WITH a AS (SELECT ID FROM ORDERS), ENT AS (SELECT ID AS OID FROM a) SELECT ENT.OID FROM ENT JOIN ORDERS o ON o.ID = ENT.OID",
    "SELECT ID FROM PLAIN UNION ALL (WITH ENT AS (SELECT A AS OID FROM PLAIN) SELECT ID FROM ORDERS)",
    # Named by words that begin a clause where Oracle takes an alias bare.
    "WITH full AS (SELECT A AS OID FROM PLAIN) SELECT full.OID, o.ID FROM ORDERS o JOIN full ON full.OID = o.ID",
    "WITH left AS (SELECT A AS OID FROM PLAIN) SELECT OID, o.ID FROM left, ORDERS o",
])
def test_on_oracle_a_row_filter_s_tables_are_none_of_the_statement_s_with_queries(sql):
    for row_filter in ORACLE_FILTERS:
        verdict = decide(sql, {t: ORACLE[t] for t in ("ORDERS", "PLAIN")}, dialect="oracle", target="oracle",
                         policy=AccessPolicy(row_filters={"ORDERS": row_filter}, policy_schema=ORACLE))
        assert isinstance(verdict, Approved), verdict
        tree = sqlglot.parse_one(verdict.target_sql, read="oracle")
        bound = cte_bindings(tree, "oracle")
        entitled = [table for table in tree.find_all(exp.Table) if table.name == "ENT"]
        assert entitled and not any(id(table) in bound for table in entitled), verdict.target_sql
        names, reads = _with_names(verdict.target_sql, "oracle")
        assert names and all(name.startswith("MNEMIQ_WITH") for name in names + reads), verdict.target_sql


@pytest.mark.parametrize("sql,name", [
    ("WITH PLAIN (ID, A) AS (SELECT ID, AMOUNT FROM ORDERS UNION ALL SELECT ID + 1, A FROM PLAIN WHERE ID < 9) "
     "SELECT ID, A FROM PLAIN", "PLAIN"),
    ("WITH B AS (SELECT ID FROM ORDERS), plain AS (SELECT p.ID FROM PLAIN p JOIN B ON B.ID = p.ID) SELECT ID FROM plain",
     "PLAIN"),
    ("WITH ORDERS AS (SELECT ID FROM ORDERS WHERE AMOUNT > 1) SELECT ID FROM ORDERS", "ORDERS"),
    ("WITH W AS (SELECT ID FROM PLAIN) SELECT o.ID FROM ORDERS o JOIN (WITH W AS (SELECT ID FROM W) SELECT ID FROM W) x "
     "ON x.ID = o.ID", "W"),
    ("WITH B AS (SELECT ID FROM ORDERS), ORDERS AS (SELECT A AS ID FROM PLAIN) SELECT B.ID FROM B", "ORDERS"),
    ("WITH RECURSIVE PLAIN (ID, A) AS (SELECT p.ID, p.A FROM PLAIN p UNION ALL SELECT ID + 1, A FROM PLAIN WHERE ID < 9) "
     "SELECT o.ID, PLAIN.A FROM ORDERS o JOIN PLAIN ON PLAIN.ID = o.ID", "PLAIN"),
    ("WITH RECURSIVE B AS (SELECT ID FROM ORDERS), ORDERS AS (SELECT A AS ID FROM PLAIN) SELECT B.ID FROM B", "ORDERS"),
])
def test_on_oracle_a_name_it_takes_for_a_with_query_is_refused_under_a_row_filter(sql, name):
    """A WITH query's own name inside it, or a later one's, whether RECURSIVE is written or not."""
    visible = {t: ORACLE[t] for t in ("ORDERS", "PLAIN")}
    verdict = decide(sql, visible, dialect="oracle", target="oracle",
                     policy=AccessPolicy(row_filters={"ORDERS": "AMOUNT > 0"}, policy_schema=ORACLE))
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNMODELLED_SOURCE, verdict
    assert repr(name) in verdict.message and verdict.repairable, verdict
    plain = decide(sql, visible, dialect="oracle", target="oracle", policy=AccessPolicy(policy_schema=ORACLE))
    assert isinstance(plain, Approved) and "MNEMIQ" not in plain.target_sql, plain  # with no row filter, as before


def test_on_oracle_a_recursion_written_recursive_is_decided_as_before():
    sql = "WITH RECURSIVE T (ID) AS (SELECT ID FROM ORDERS UNION ALL SELECT ID + 1 FROM T WHERE ID < 9) SELECT ID FROM T"
    verdict = decide(sql, {"ORDERS": ORACLE["ORDERS"]}, dialect="oracle", target="oracle",
                     policy=AccessPolicy(row_filters={"ORDERS": "AMOUNT > 0"}, policy_schema=ORACLE))
    assert isinstance(verdict, Approved), verdict


def test_on_oracle_a_with_query_holding_another_of_its_name_is_read_as_written():
    sql = "WITH W AS (WITH W AS (SELECT ID FROM ORDERS) SELECT ID FROM W) SELECT W.ID FROM W"
    verdict = decide(sql, {"ORDERS": ORACLE["ORDERS"]}, dialect="oracle", target="oracle",
                     policy=AccessPolicy(row_filters={"ORDERS": "AMOUNT > 0"}, policy_schema=ORACLE))
    assert isinstance(verdict, Approved), verdict
    assert sorted(_with_names(verdict.target_sql, "oracle")[0]) == ["MNEMIQ_WITH", "MNEMIQ_WITH_1"], verdict.target_sql


def test_the_ci_job_with_a_postgresql_server_runs_this_module():
    """As the other modules with PostgreSQL cases are: so they run in CI and cannot pass by skipping."""
    workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "postgres-keys.yml"
    runs = [line.split() for line in workflow.read_text().splitlines() if line.lstrip().startswith("- run:")]
    step = [words for words in runs if "pytest" in words and "tests/test_pg_declared_keys.py" in words]
    assert len(step) == 1 and f"tests/{Path(__file__).name}" in step[0], step

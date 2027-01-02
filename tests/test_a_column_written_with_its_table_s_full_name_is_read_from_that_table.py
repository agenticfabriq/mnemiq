"""A column written with a catalog or a schema before its table's name is read from the table so named.

`crm.customers.id`, `main.claim.ssn`: every engine measured (DuckDB 1.5, PostgreSQL 16, SQLite 3.50) reads such a name
from a table read under that name, never from a derived table, a WITH query, a table function or an aliased table that
goes by its last part, and passes over each of these to the table in a query further out (SQLite alone reads `main.t.x`
from a table aliased `t`). The deciders bind it so, and the grant, the column rules and the row filters are those of
that table. It is refused where no table of the name is in reach, where the engine could read it in two ways (on DuckDB
as a field of a column called as its first part), and where the policy reads the table through a derived one, which has
no such name.

Each case runs over pairs of databases and is compared with the engine's own reading of the same words: the rows, in
the order they come, the error and the table written.
"""
from __future__ import annotations

import copy
import itertools
import re
import sqlite3
import uuid
from pathlib import Path

import duckdb
import pytest
from sqlglot import exp, parse_one

from mnemiq.adapters.duckdb import DuckDBAdapter
from mnemiq.adapters.federated import FederatedAdapter
from mnemiq.authz.grants import GrantSet
from mnemiq.config import SourceSpec
from mnemiq.sql.authz_guard import check_opaque_columns
from mnemiq.sql.decide import decide
from mnemiq.sql.decide_write import decide_write
from mnemiq.sql.dotted import settle
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.qualify import object_key
from mnemiq.sql.scope import KnownColumns, _from_items, column_tables, fields_as_members, from_entry, known_columns
from mnemiq.sql.verdict import Approved, ApprovedWrite, Refusal, RefusalCode
from tests.pg_server import server_dsn
from tests.test_examples import _Adapter as _ExamplesAdapter

SCHEMA = {"claim": {"id", "ssn", "note"}, "memo": {"id", "text"}}
# The databases, by their ssns: `there` has others than `here` in every row, `beyond` in each row past id 1.
STATES = {"here": ("a-1", "b-2", "c-3"), "there": ("c-3", "c-1", "c-2"), "beyond": ("a-1", "c-1", "a-2")}
SOURCES = ("a DuckDB file", "a SQLite file", "PostgreSQL", "PostgreSQL through DuckDB")
NEAR = "(SELECT 'none' AS ssn) claim"
READS = {
    "a value": f"SELECT id, (SELECT {{s}}.claim.ssn FROM {NEAR}) AS v FROM claim",
    "a condition": f"SELECT id FROM claim WHERE EXISTS (SELECT 1 FROM {NEAR} WHERE {{s}}.claim.ssn LIKE '%-1')",
    "an order": f"SELECT id FROM claim ORDER BY (SELECT {{s}}.claim.ssn FROM {NEAR})",
    "a case": f"SELECT id, CASE WHEN (SELECT {{s}}.claim.ssn FROM {NEAR}) > 'b' THEN 1 ELSE 0 END AS v FROM claim",
    "a count": f"SELECT count(*) AS n FROM claim WHERE (SELECT {{s}}.claim.ssn FROM {NEAR}) > 'b'",
    "a with query, a value": "SELECT id, (WITH claim AS (SELECT 'none' AS ssn) SELECT {s}.claim.ssn FROM claim) AS v "
                             "FROM claim",
    "a with query, a condition": "SELECT id FROM claim WHERE EXISTS (WITH claim AS (SELECT 'none' AS ssn) "
                                 "SELECT 1 FROM claim WHERE {s}.claim.ssn LIKE '%-1')",
    "two queries in": f"SELECT id, (SELECT (SELECT {{s}}.claim.ssn FROM {NEAR}) FROM {NEAR}) AS v FROM claim",
    "inside a with query": f"SELECT id, (WITH w AS (SELECT {{s}}.claim.ssn AS x FROM {NEAR}) SELECT x FROM w) AS v FROM claim",
    "inside a derived table": f"SELECT id, (SELECT x.v FROM (SELECT {{s}}.claim.ssn AS v FROM {NEAR}) x) AS v FROM claim",
    "a join's condition": "SELECT id FROM claim WHERE EXISTS (SELECT 1 FROM memo JOIN (SELECT 'none' AS ssn) claim "
                          "ON {s}.claim.ssn LIKE '%-1')",
    "a union's branch": f"SELECT id FROM claim WHERE 'c-3' IN (SELECT 'none' UNION SELECT {{s}}.claim.ssn FROM {NEAR})",
    "a group's condition": f"SELECT id FROM claim GROUP BY id, ssn HAVING EXISTS (SELECT 1 FROM {NEAR} "
                           "WHERE {s}.claim.ssn LIKE '%-1') ORDER BY id",
    "a union": "SELECT id, (SELECT {s}.claim.ssn FROM (SELECT 'none' AS ssn UNION SELECT 'none') claim) AS v FROM claim",
    "a lateral query": f"SELECT x.v FROM claim, LATERAL (SELECT {{s}}.claim.ssn AS v FROM {NEAR}) x ORDER BY claim.id",
}
STAR = ("SELECT x.ssn FROM claim, LATERAL (SELECT {s}.claim.* FROM (SELECT 1 AS id, 'none' AS ssn, 'none' AS note) claim) x "
        "ORDER BY claim.id")
WRITES = {
    "a set": f"UPDATE claim SET note = (SELECT {{s}}.claim.ssn FROM {NEAR}) WHERE id > 0",
    "a where": f"DELETE FROM claim WHERE EXISTS (SELECT 1 FROM {NEAR} WHERE {{s}}.claim.ssn LIKE '%-1')",
    "a returning": f"UPDATE claim SET note = 'seen' WHERE id > 0 RETURNING (SELECT {{s}}.claim.ssn FROM {NEAR})",
    "an insert from a select": f"INSERT INTO memo (id, text) SELECT id, (SELECT {{s}}.claim.ssn FROM {NEAR}) FROM claim",
}


# The written table read again in a query of the write, by its full name.
AGAIN = {
    "a set": "UPDATE claim SET note = (SELECT {s}.claim.ssn FROM claim ORDER BY 1 LIMIT 1) WHERE id > 0",
    "a where": "DELETE FROM claim WHERE 'c-3' IN (SELECT {s}.claim.ssn FROM claim WHERE {s}.claim.id = 3)",
    "a returning": "UPDATE claim SET note = 'seen' WHERE id > 0 RETURNING (SELECT {s}.claim.ssn FROM claim ORDER BY 1 LIMIT 1)",
    "an insert from a select": "INSERT INTO claim (id, note) SELECT id, (SELECT {s}.claim.ssn FROM claim ORDER BY 1 LIMIT 1) "
                               "FROM claim",
}


def _fill(execute, ssns):
    execute("CREATE TABLE claim (id INTEGER, ssn TEXT, note TEXT)")
    execute("CREATE TABLE memo (id INTEGER, text TEXT)")
    execute("INSERT INTO memo VALUES (1, 'm')")
    for number, ssn in enumerate(ssns, 1):
        execute(f"INSERT INTO claim VALUES ({number}, '{ssn}', 'n{number}')")


class _Source:
    """One source in each of its `STATES`: `dialect`, `schema` (what its tables' schema is called) and `outcome`."""

    def __init__(self, kind, tmp_path):
        self.kind, self.runs, self.adapter, self._close = kind, {}, None, []
        self.dialect = {"a SQLite file": "sqlite", "PostgreSQL": "postgres"}.get(kind, "duckdb")
        self.schema = "public" if kind.startswith("PostgreSQL") else "main"
        for state, ssns in STATES.items():
            if kind == "a DuckDB file":
                con = duckdb.connect(str(tmp_path / f"{state}.duckdb"))
                _fill(con.execute, ssns)
            elif kind == "a SQLite file":
                con = sqlite3.connect(tmp_path / f"{state}.db", isolation_level=None)
                _fill(con.execute, ssns)
            else:
                con = self._postgres(state, ssns)
            self.runs[state] = con

    def _postgres(self, state, ssns):
        psycopg = pytest.importorskip("psycopg")
        from psycopg.conninfo import make_conninfo

        server, name = server_dsn(), f"mnemiq_full_names_{uuid.uuid4().hex[:12]}"
        admin = psycopg.connect(server, autocommit=True)
        admin.execute(f"CREATE DATABASE {name}")
        self._close.append(lambda: (admin.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)"), admin.close()))
        dsn = make_conninfo(server, dbname=name)
        con = psycopg.connect(dsn, autocommit=True)
        _fill(con.execute, ssns)
        if self.kind == "PostgreSQL":
            return con
        con.close()
        adapter = DuckDBAdapter.postgres(dsn)
        self.adapter = self.adapter or adapter
        return adapter

    def outcome(self, state, sql, write=False):
        """The rows `sql` returns, in the order they come, or the class of its error; for a write, what it leaves of
        the two tables beside ssn too, and nothing of it is kept."""
        con = self.runs[state]
        if isinstance(con, DuckDBAdapter):
            try:
                return [tuple(row) for row in con.execute(sql)]
            except Exception as exc:  # noqa: BLE001 -- compared like the rows
                return type(exc).__name__
        con.execute("BEGIN")
        try:
            result = con.execute(sql)
            rows = result.fetchall() if result is not None and (not write or "RETURNING" in sql) else None
            left = [con.execute(f"SELECT * FROM {t} ORDER BY 1, 2").fetchall()
                    for t in ("(SELECT id, note FROM claim) c", "memo")] if write else None
            return rows, left
        except Exception as exc:  # noqa: BLE001 -- compared like the rows
            return type(exc).__name__
        finally:
            con.execute("ROLLBACK")

    def close(self):
        for con in self.runs.values():
            con.close()
        for close in self._close:
            close()


@pytest.fixture(scope="module", params=SOURCES)
def source(request, tmp_path_factory):
    made = _Source(request.param, tmp_path_factory.mktemp("full_names"))
    try:
        yield made
    finally:
        made.close()


def _asked(variant, schema=SCHEMA, column=("claim", "ssn")):
    """The grant and the policy of each variant: a rule on `column`, or for `filtered` a row filter on its table."""
    table, name = column
    visible = {t: names - ({name} if variant == "hidden" and t == table else set()) for t, names in schema.items()}
    policy = AccessPolicy(policy_schema=schema, denied={column} if variant == "denied" else set(),
                          masked={column} if variant == "masked" else set(),
                          row_filters={table: "id = 1"} if variant == "filtered" else {})
    return visible, policy


def _told_apart(source, words, other, **kind):
    here, there = source.outcome("here", words, **kind), source.outcome(other, words, **kind)
    assert not isinstance(here, str), (words, here)
    assert here != there, f"the case proves nothing: {words!r} reads the same of both"


@pytest.mark.parametrize("variant", ["hidden", "denied", "masked", "filtered"])
@pytest.mark.parametrize("form", READS)
def test_a_read_is_decided_by_the_table_its_full_name_names(source, form, variant):
    if form == "a lateral query" and source.dialect == "sqlite":
        pytest.skip("SQLite has no LATERAL")
    words, other = READS[form].format(s=source.schema), "beyond" if variant == "filtered" else "there"
    _told_apart(source, words, other)
    visible, policy = _asked(variant)
    verdict = decide(words, visible, source.adapter, policy=policy, dialect=source.dialect, target=source.dialect)
    if isinstance(verdict, Approved):
        assert source.outcome("here", verdict.target_sql) == source.outcome(other, verdict.target_sql), verdict.target_sql
    else:
        assert isinstance(verdict, Refusal)


@pytest.mark.parametrize("form", READS)
def test_a_read_of_what_is_granted_answers_as_the_engine_reads_its_words(source, form):
    if form == "a lateral query" and source.dialect == "sqlite":
        pytest.skip("SQLite has no LATERAL")
    words = READS[form].format(s=source.schema)
    verdict = decide(words, SCHEMA, source.adapter, policy=AccessPolicy(policy_schema=SCHEMA), dialect=source.dialect,
                     target=source.dialect)
    if form.startswith("inside") and isinstance(verdict, Refusal):
        # The deciders read no name there from a query around it (on DuckDB, in a derived table, they do).
        assert verdict.code is RefusalCode.UNKNOWN_COLUMN and (form, source.dialect) != ("inside a derived table", "duckdb")
        return
    assert isinstance(verdict, Approved), verdict
    assert source.outcome("here", verdict.target_sql) == source.outcome("here", words)


@pytest.mark.parametrize("variant", ["hidden", "denied", "masked"])
def test_a_star_is_decided_by_the_table_its_full_name_names(source, variant):
    if source.kind != "PostgreSQL":
        pytest.skip("PostgreSQL alone reads a star over a name of two parts")
    words = STAR.format(s=source.schema)
    _told_apart(source, words, "there")
    visible, policy = _asked(variant)
    verdict = decide(words, visible, policy=policy, dialect="postgres", target="postgres")
    assert isinstance(verdict, Refusal), verdict


def _written(source, words, visible=SCHEMA, policy=None):
    return decide_write(words, visible, GrantSet(frozenset(SCHEMA), writable=frozenset(SCHEMA)),
                        policy=policy or AccessPolicy(policy_schema=SCHEMA), dialect=source.dialect,
                        target=source.dialect, writes_enabled=True)


@pytest.mark.parametrize("variant", ["hidden", "denied", "masked", "filtered"])
@pytest.mark.parametrize("again", [False, True], ids=["", "its table read again"])
@pytest.mark.parametrize("form", WRITES)
def test_a_write_is_decided_by_the_table_its_full_name_names(source, form, again, variant):
    if source.kind == "PostgreSQL through DuckDB" or (form == "a returning" and source.kind in (
            ("a DuckDB file",) if again else ("a DuckDB file", "a SQLite file"))):
        pytest.skip("run on the source itself, where it reads such a name in a query of a RETURNING")
    words = (AGAIN if again else WRITES)[form].format(s=source.schema)
    other = "beyond" if variant == "filtered" else "there"
    if (again, form, variant) not in ((True, "a set", "filtered"), (True, "a returning", "filtered"),
                                      (True, "an insert from a select", "filtered")):  # each reads the first row alone
        _told_apart(source, words, other, write=True)
    verdict = _written(source, words, *_asked(variant))
    if isinstance(verdict, ApprovedWrite):
        assert source.outcome("here", verdict.target_sql, write=True) \
            == source.outcome(other, verdict.target_sql, write=True), verdict.target_sql
    else:
        assert isinstance(verdict, Refusal)


@pytest.mark.parametrize("form", AGAIN)
def test_a_write_reads_its_table_again_as_the_engine_reads_its_words(source, form):
    if source.kind == "PostgreSQL through DuckDB" or (form == "a returning" and source.kind == "a DuckDB file"):
        pytest.skip("run on the source itself, where it reads a query in a RETURNING")
    words = AGAIN[form].format(s=source.schema)
    verdict = _written(source, words)
    assert isinstance(verdict, ApprovedWrite), verdict
    assert source.outcome("here", verdict.target_sql, write=True) == source.outcome("here", words, write=True)


@pytest.mark.parametrize("variant", ["hidden", "denied"])
@pytest.mark.parametrize("near", ["(SELECT 'none' AS SSN FROM DUAL) CLAIM", "MEMO CLAIM"])
def test_oracle_s_text_is_refused(near, variant):
    """Decided alone: Oracle reads such a name from a table written with its schema, and none is held under one."""
    schema = {table.upper(): {name.upper() for name in names} for table, names in SCHEMA.items()}
    visible, policy = _asked(variant, schema, ("CLAIM", "SSN"))
    sql = f"SELECT ID, (SELECT APP.CLAIM.SSN FROM {near}) AS V FROM CLAIM"
    assert isinstance(decide(sql, visible, policy=policy, dialect="oracle", target="oracle"), Refusal)


# Two sources of a federation that each hold `o`; `fb.s`, `fb.m` and `fb.p` have a column of fields, called as a catalog,
# as a schema and as a table, with a field called as the table or as the column. `RULED` are the columns a rule is on.
REGISTRY = {"fa": "main", "fb": "main"}
BOTH = {"fa.o": {"id", "q", "n", "ssn"}, "fb.o": {"id", "q", "n", "ssn"}, "fa.t": {"id", "ssn"}, "fb.s": {"id", "fa"},
        "fb.m": {"id", "main"}, "fb.p": {"id", "o"}}
LEAF = "STRUCT(id INTEGER, ssn VARCHAR)"
TYPES = {"fb.s": {"id": "INTEGER", "fa": f"STRUCT(o {LEAF}, other STRUCT(o {LEAF}))"},
         "fb.m": {"id": "INTEGER", "main": f"STRUCT(o {LEAF})"}, "fb.p": {"id": "INTEGER", "o": LEAF},
         **{t: {"id": "INTEGER", "q": "INTEGER", "n": "VARCHAR", "ssn": "VARCHAR"} for t in ("fa.o", "fb.o")},
         "fa.t": {"id": "INTEGER", "ssn": "VARCHAR"}}
RULED = (("fa.o", "ssn"), ("fb.s", "fa"), ("fb.m", "main"), ("fb.p", "o"))


def _federation(ssns, field):
    """Both catalogs in memory: `ssns`, fa.o's, and `field`, what the columns of fields hold."""
    con = duckdb.connect()
    con.execute("ATTACH ':memory:' AS fa; ATTACH ':memory:' AS fb")
    for catalog, rows in (("fa", [(1, 9, "a"), (2, 100, "b"), (3, 20, "c"), (4, 7, "d"), (5, 8, "e")]),
                          ("fb", [(1, 900, "x"), (2, 1000, "y")])):
        con.execute(f"CREATE TABLE {catalog}.o (id INTEGER, q INTEGER, n VARCHAR, ssn VARCHAR)")
        for (number, q, n), ssn in zip(rows, ssns if catalog == "fa" else ("f-1", "f-2"), strict=True):
            con.execute(f"INSERT INTO {catalog}.o VALUES (?, ?, ?, ?)", [number, q, n, ssn])
    con.execute("CREATE TABLE fa.t (id INTEGER, ssn VARCHAR); INSERT INTO fa.t VALUES (1, 't-1'), (2, 't-2')")
    leaf = f"{{'id': {field}, 'ssn': 'z-{field}'}}"
    for table, column, kind, value in (("s", "fa", TYPES["fb.s"]["fa"], f"{{'o': {leaf}, 'other': {{'o': {leaf}}}}}"),
                                       ("m", "main", TYPES["fb.m"]["main"], f"{{'o': {leaf}}}"),
                                       ("p", "o", TYPES["fb.p"]["o"], leaf)):
        con.execute(f'CREATE TABLE fb.{table} (id INTEGER, "{column}" {kind}); INSERT INTO fb.{table} VALUES (1, {value})')
    return con


@pytest.fixture(scope="module")
def federations():
    made = (_federation(("a-1", "b-2", "c-3", "d-4", "e-5"), 1), _federation(("c-3", "c-1", "a-2", "b-1", "d-4"), 2))
    yield made
    for con in made:
        con.close()


def _rows(con, sql, state="SELECT 1"):
    """The rows in the order they come, or the class of the error; nothing a write does is kept (`state` is read)."""
    con.execute("BEGIN")
    try:
        rows = con.execute(sql).fetchall()
        return rows if state == "SELECT 1" else con.execute(state).fetchall()
    except duckdb.Error as exc:
        return type(exc).__name__
    finally:
        con.execute("ROLLBACK")


def _federated(sql, visible=BOTH, policy=None, **kwargs):
    return decide(sql, visible, policy=policy or AccessPolicy(policy_schema=BOTH), dialect="duckdb", target="duckdb",
                  registry=REGISTRY, types=TYPES, **kwargs)


# As a writer shown the tables' full names writes each, and the same with aliases.
CORRELATED = {
    "exists": ("SELECT id FROM fa.o WHERE EXISTS (SELECT 1 FROM fb.o WHERE fb.o.id = fa.o.id)",
               "SELECT a.id FROM fa.o a WHERE EXISTS (SELECT 1 FROM fb.o b WHERE b.id = a.id)"),
    "not exists": ("SELECT id FROM fa.o WHERE NOT EXISTS (SELECT 1 FROM fb.o WHERE fb.o.id = fa.o.id)",
                   "SELECT a.id FROM fa.o a WHERE NOT EXISTS (SELECT 1 FROM fb.o b WHERE b.id = a.id)"),
    "exists, a full name selected": ("SELECT fa.o.id FROM fa.o WHERE EXISTS (SELECT 1 FROM fb.o WHERE fb.o.id = fa.o.id)",
                                     "SELECT a.id FROM fa.o a WHERE EXISTS (SELECT 1 FROM fb.o b WHERE b.id = a.id)"),
    "a maximum": ("SELECT id, (SELECT max(fb.o.q) FROM fb.o WHERE fb.o.id = fa.o.id) FROM fa.o",
                  "SELECT a.id, (SELECT max(b.q) FROM fb.o b WHERE b.id = a.id) FROM fa.o a"),
    "a count": ("SELECT id, (SELECT count(*) FROM fb.o WHERE fb.o.id = fa.o.id) FROM fa.o",
                "SELECT a.id, (SELECT count(*) FROM fb.o b WHERE b.id = a.id) FROM fa.o a"),
    "two conditions": ("SELECT count(*) FROM fa.o WHERE EXISTS (SELECT 1 FROM fb.o WHERE fb.o.id = fa.o.id "
                       "AND fb.o.q > fa.o.q)",
                       "SELECT count(*) FROM fa.o a WHERE EXISTS (SELECT 1 FROM fb.o b WHERE b.id = a.id AND b.q > a.q)"),
    "in, correlated": ("SELECT id FROM fa.o WHERE id IN (SELECT fb.o.id FROM fb.o WHERE fb.o.q > fa.o.q)",
                       "SELECT a.id FROM fa.o a WHERE a.id IN (SELECT b.id FROM fb.o b WHERE b.q > a.q)"),
    "in": ("SELECT id FROM fa.o WHERE id IN (SELECT fb.o.id FROM fb.o)",
           "SELECT a.id FROM fa.o a WHERE a.id IN (SELECT b.id FROM fb.o b)"),
}
CHANGED = {
    "delete, exists": ("DELETE FROM fa.o WHERE EXISTS (SELECT 1 FROM fb.o WHERE fb.o.id = fa.o.id)",
                       "DELETE FROM fa.o WHERE EXISTS (SELECT 1 FROM fb.o b WHERE b.id = o.id)"),
    "delete, in": ("DELETE FROM fa.o WHERE id IN (SELECT fb.o.id FROM fb.o WHERE fb.o.q > fa.o.q)",
                   "DELETE FROM fa.o WHERE id IN (SELECT b.id FROM fb.o b WHERE b.q > o.q)"),
    "update": ("UPDATE fa.o SET n = 'seen' WHERE EXISTS (SELECT 1 FROM fb.o WHERE fb.o.id = fa.o.id)",
               "UPDATE fa.o SET n = 'seen' WHERE EXISTS (SELECT 1 FROM fb.o b WHERE b.id = o.id)"),
}


@pytest.fixture(scope="module")
def two_files(tmp_path_factory):
    """The federation as mnemiq reaches one: two SQLite files that each hold `o`."""
    folder = tmp_path_factory.mktemp("two_files")
    for catalog, rows in (("fa", [(1, 9, "a"), (2, 100, "b"), (3, 20, "c"), (4, 7, "d"), (5, 8, "e")]),
                          ("fb", [(1, 900, "x"), (2, 1000, "y")])):
        with sqlite3.connect(folder / f"{catalog}.db") as con:
            con.execute("CREATE TABLE o (id INTEGER, q INTEGER, n TEXT)")
            con.executemany("INSERT INTO o VALUES (?, ?, ?)", rows)
        con.close()
    return FederatedAdapter([SourceSpec(id=c, kind="sqlite", target=str(folder / f"{c}.db"), catalog=c, schema="main")
                             for c in ("fa", "fb")])


@pytest.mark.parametrize("form", CORRELATED)
def test_two_tables_of_one_name_are_each_read_by_their_full_names(two_files, form):
    words, aliased = CORRELATED[form]
    visible = {"fa.o": {"id", "q", "n"}, "fb.o": {"id", "q", "n"}}
    answers = []
    for sql in (words, aliased):
        verdict = decide(sql, visible, two_files, dialect="duckdb", target="duckdb", registry=REGISTRY,
                         policy=AccessPolicy(policy_schema=visible))
        assert isinstance(verdict, Approved), verdict
        answers.append(sorted(map(tuple, two_files.execute(verdict.target_sql))))
    assert answers[0] == answers[1] == sorted(map(tuple, two_files.execute(words)))


@pytest.mark.parametrize("form", CHANGED)
def test_a_write_reaches_the_rows_its_full_names_name(federations, form):
    left, state = [], "SELECT id, n FROM fa.o ORDER BY id"
    for sql in CHANGED[form]:
        verdict = decide_write(sql, BOTH, GrantSet(frozenset(BOTH), writable=frozenset(BOTH)),
                               policy=AccessPolicy(policy_schema=BOTH), dialect="duckdb", target="duckdb",
                               writes_enabled=True, registry=REGISTRY, types=TYPES)
        assert isinstance(verdict, ApprovedWrite), verdict
        left.append(_rows(federations[0], verdict.target_sql, state))
    assert left[0] == left[1] == _rows(federations[0], CHANGED[form][0], state)
    assert left[0] != _rows(federations[0], "SELECT 1", state)


@pytest.mark.parametrize("sql", [
    "SELECT fa.o.id, fb.o.q FROM fa.o JOIN fb.o ON fa.o.id = fb.o.id",  # two in one FROM: an alias tells them apart
    "SELECT fb.o.id FROM fa.o", "SELECT id FROM fa.o WHERE EXISTS (SELECT 1 FROM fa.o WHERE fb.o.id = 1)",
    "SELECT fa.o.id FROM fa.o AS o", "WITH o AS (SELECT id FROM fa.o) SELECT fa.o.id FROM o"])
def test_a_full_name_no_one_table_in_reach_has_is_refused(sql):
    verdict = _federated(sql)
    assert isinstance(verdict, Refusal), verdict
    assert verdict.code in (RefusalCode.UNKNOWN_COLUMN, RefusalCode.UNMODELLED_SOURCE)


FIELDS = {"a catalog's name": "SELECT id, (SELECT fa.o.ssn FROM fb.s) AS v FROM fa.o",
          "a schema's name": "SELECT id, (SELECT main.o.ssn FROM fb.m) AS v FROM fa.o",
          "a condition": "SELECT id FROM fa.o WHERE EXISTS (SELECT 1 FROM fb.s WHERE fa.o.id = 1)",
          "a schema that is not the table's, beside it": "SELECT fa.other.o.ssn FROM fa.o, fb.s",
          "a lateral query between": "SELECT id, (SELECT x.v FROM fb.s, LATERAL (SELECT fa.o.ssn AS v) x) AS v FROM fa.o"}
FIELD_WRITES = {"a set": "UPDATE fa.o SET n = (SELECT fa.o.ssn FROM fb.s) WHERE id > 0",
                "a where": "DELETE FROM fa.o WHERE EXISTS (SELECT 1 FROM fb.s WHERE fa.o.id = 1)",
                "an insert": "INSERT INTO fa.t (id, ssn) SELECT 9, (SELECT fa.o.ssn FROM fb.s) FROM fa.o"}


@pytest.mark.parametrize("variant", ["hidden", "denied", "masked"])
@pytest.mark.parametrize("form", [*FIELDS, *FIELD_WRITES])
def test_a_name_a_nearer_column_of_fields_could_be_read_by_is_refused(federations, form, variant):
    sql, column = {**FIELDS, **FIELD_WRITES}[form], ("fb.m", "main") if form == "a schema's name" else ("fb.s", "fa")
    state = "SELECT id, n FROM fa.o UNION ALL SELECT id, ssn FROM fa.t ORDER BY ALL" if form in FIELD_WRITES else "SELECT 1"
    same = _federation(("a-1", "b-2", "c-3", "d-4", "e-5"), 2)  # the field alone is another
    try:
        assert _rows(federations[0], sql, state) != _rows(same, sql, state)
    finally:
        same.close()
    visible, policy = _asked(variant, BOTH, column)
    verdict = (_federated(sql, visible, policy) if form in FIELDS else
               decide_write(sql, visible, GrantSet(frozenset(BOTH), writable=frozenset(BOTH)), policy=policy,
                            dialect="duckdb", target="duckdb", writes_enabled=True, registry=REGISTRY, types=TYPES))
    assert isinstance(verdict, Refusal), verdict


@pytest.mark.parametrize("sql", ["DELETE FROM fa.o WHERE fb.o.id = 1",
                                 "DELETE FROM fa.o WHERE EXISTS (SELECT 1 FROM fa.t WHERE fb.o.id = 1)",
                                 "UPDATE fa.o SET n = d.ssn FROM (SELECT ssn FROM fa.t) d WHERE fa.d.ssn = 't-1'"])
def test_a_write_reads_no_column_by_another_table_s_full_name(sql):
    verdict = decide_write(sql, BOTH, GrantSet(frozenset(BOTH), writable=frozenset(BOTH)),
                           policy=AccessPolicy(policy_schema=BOTH), dialect="duckdb", target="duckdb",
                           writes_enabled=True, registry=REGISTRY, types=TYPES)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict


@pytest.mark.parametrize("sql", [
    "SELECT (SELECT (SELECT fa.o.ssn FROM fa.t LIMIT 1) FROM fa.o ORDER BY fa.o.id LIMIT 1) AS v FROM fb.s",
    "SELECT (SELECT max(fa.o.ssn) FROM fa.o) AS v FROM fb.s"])
def test_a_column_of_fields_beyond_the_table_changes_nothing(federations, sql):
    """DuckDB reads the table there; and where the table has lost the column, what is sent is the engine's error."""
    verdict = _federated(sql)
    assert isinstance(verdict, Approved), verdict
    assert _rows(federations[0], verdict.target_sql) == _rows(federations[0], sql)
    lost = _federation(("a-1", "b-2", "c-3", "d-4", "e-5"), 1)
    try:
        lost.execute("ALTER TABLE fa.o DROP COLUMN ssn; ALTER TABLE fa.t DROP COLUMN ssn")
        assert _rows(lost, verdict.target_sql) == "BinderException"
    finally:
        lost.close()


# One DuckDB file: `s` has columns of fields called as no schema (`zz`) and as its schema, `claim` one of its own.
ONE = {"claim": {"id", "n", "own", "holder"}, "s": {"id", "zz", "main", "w"}}
PART = "STRUCT(claim STRUCT(id INTEGER, n VARCHAR))"
HOLDER = "STRUCT(id INTEGER, n VARCHAR)"
ONE_TYPES = {"claim": {"id": "INTEGER", "n": "VARCHAR", "own": PART, "holder": HOLDER},
             "s": {"id": "INTEGER", "zz": PART, "main": PART, "w": "VARCHAR"}}
ONE_RULED = {("s", "zz"), ("s", "main"), ("claim", "own"), ("claim", "holder")}
OWN_CLAUSES = {
    "a set": "UPDATE claim SET n = zz.claim.n FROM s WHERE claim.id = s.id",
    "a where": "DELETE FROM claim USING s WHERE zz.claim.id = 7",
    "a set and a where": "UPDATE claim SET n = 'x' FROM s WHERE zz.claim.id = 7 AND claim.id = 1",
    "a set, the table's own": "UPDATE claim SET n = own.claim.n WHERE id > 0",
    "a where, the table's own": "DELETE FROM claim WHERE own.claim.id = 7",
    "a returning, the table's own": "UPDATE claim SET n = 'x' WHERE id > 0 RETURNING own.claim.n",
    "a field by two parts, a where": "DELETE FROM claim WHERE EXISTS (SELECT 1 FROM (SELECT 'x' AS holder) k WHERE holder.n = 'z-7')",
    "a cast, the table's own": "UPDATE claim SET n = CAST(own.claim.n AS VARCHAR) WHERE id > 0",
    "a column's field, a set": "UPDATE claim SET n = main.claim.holder.n FROM (SELECT 'x' AS main) k WHERE claim.id > 0",
    "an insert from a select": "INSERT INTO claim (id, n) SELECT own.claim.id + id, 'x' FROM claim",
    "an insert, two sources": "INSERT INTO claim (id, n) SELECT zz.claim.id + 10, 'x' FROM claim, s WHERE claim.id = 1",
}
OWN_QUERY = {
    "a projection": "SELECT own.claim.n FROM claim", "two sources": "SELECT zz.claim.n FROM claim, s",
    "a column's field by four parts": "SELECT main.claim.holder.n AS v FROM claim, (SELECT 'x' AS main) k",
    "the same, by the catalog": "SELECT memory.claim.holder.n AS v FROM claim, (SELECT 'x' AS memory) k",
    "the same, a with query": "WITH k AS (SELECT 'x' AS main) SELECT main.claim.holder.n AS v FROM claim, k",
    "the same, a condition": "SELECT claim.id FROM claim, (SELECT 'x' AS main) k WHERE main.claim.holder.n = 'z-7'",
    "a field by two parts": "SELECT id FROM claim WHERE EXISTS (SELECT 1 FROM (SELECT 'x' AS holder) k WHERE holder.n = 'z-7')",
    "the same, past an output alias": "SELECT id FROM claim WHERE EXISTS (SELECT 'x' AS holder FROM s WHERE holder.n = 'z-7')",
    "a whole row by its full name": "SELECT memory.main.claim AS v FROM claim, (SELECT 'x' AS claim) main",
    "a query's condition": "SELECT id FROM claim WHERE EXISTS (SELECT 1 FROM s WHERE zz.claim.id = 7)",
}


def _one_file(field):
    con = duckdb.connect()
    con.execute(f"CREATE TABLE claim (id INTEGER PRIMARY KEY, n VARCHAR, own {PART}, holder {HOLDER})")
    con.execute(f"CREATE TABLE s (id INTEGER, zz {PART}, main {PART}, w VARCHAR)")
    value = f"{{'claim': {{'id': {field}, 'n': 'z-{field}'}}}}"
    holder = f"{{'id': {field}, 'n': 'z-{field}'}}"
    con.execute(f"INSERT INTO claim VALUES (1, 'a', {value}, {holder}), (2, 'b', {value}, {holder})")
    con.execute(f"INSERT INTO s VALUES (1, {value}, {value}, 'w')")
    return con


def _one(sql, visible=ONE, policy=None):
    policy = policy or AccessPolicy(policy_schema=ONE, policy_types=ONE_TYPES)
    if sql.startswith(("SELECT", "WITH")):
        return decide(sql, visible, policy=policy, dialect="duckdb", target="duckdb", types=ONE_TYPES)
    return decide_write(sql, visible, GrantSet(frozenset(ONE), writable=frozenset(ONE)), policy=policy, dialect="duckdb",
                        target="duckdb", writes_enabled=True, types=ONE_TYPES)


@pytest.mark.parametrize("variant", ["ungranted", "denied", "masked"])
@pytest.mark.parametrize("form", [*OWN_CLAUSES, *OWN_QUERY])
def test_a_name_a_column_of_fields_in_the_same_clause_could_be_read_by_is_refused(form, variant):
    sql = {**OWN_CLAUSES, **OWN_QUERY}[form]
    state = "SELECT 1" if form in OWN_QUERY or "RETURNING" in sql else "SELECT id, n FROM claim ORDER BY ALL"
    pair = _one_file(7), _one_file(8)
    try:
        assert _rows(pair[0], sql, state) != _rows(pair[1], sql, state), "the case proves nothing"
    finally:
        for con in pair:
            con.close()
    visible = {t: n - {c for h, c in ONE_RULED if h == t} for t, n in ONE.items()} if variant == "ungranted" else ONE
    policy = AccessPolicy(policy_schema=ONE, policy_types=ONE_TYPES, **({} if variant == "ungranted" else {variant: ONE_RULED}))
    verdict = _one(sql, visible, policy)
    assert isinstance(verdict, Refusal), verdict


@pytest.mark.parametrize("variant", ["ungranted", "denied", "masked"])
@pytest.mark.parametrize("sql", [
    "SELECT id, (SELECT part.main.h FROM (SELECT 1 AS h) part) AS v FROM part",
    "SELECT id FROM part WHERE EXISTS (SELECT 1 FROM (SELECT 1 AS h) part WHERE part.main.h = 'z-7')",
    "DELETE FROM part WHERE EXISTS (SELECT 1 FROM (SELECT 1 AS h) part WHERE part.main.h = 'z-7')"])
def test_a_table_s_column_called_as_the_table_is_not_a_nearer_source_s_row(sql, variant):
    """A nearer source of the name has no such field, so DuckDB reads the field of the table's own column further out."""
    schema, kind = {"part": {"id", "part"}}, "STRUCT(main STRUCT(h VARCHAR))"
    state, pair = "SELECT 1" if sql.startswith("SELECT") else "SELECT id FROM part", []
    for field in (7, 8):
        pair.append(duckdb.connect())
        pair[-1].execute(f"CREATE TABLE part (id INTEGER, part {kind}); INSERT INTO part VALUES (1, {{'main': {{'h': 'z-{field}'}}}})")
    try:
        assert _rows(pair[0], sql, state) != _rows(pair[1], sql, state), "the case proves nothing"
    finally:
        for con in pair:
            con.close()
    visible = {"part": {"id"}} if variant == "ungranted" else schema
    policy = AccessPolicy(policy_schema=schema, policy_types={"part": {"id": "INTEGER", "part": kind}},
                          **({} if variant == "ungranted" else {variant: {("part", "part")}}))
    verdict = (decide(sql, visible, policy=policy, dialect="duckdb", target="duckdb") if state == "SELECT 1" else
               decide_write(sql, visible, GrantSet(frozenset(schema), writable=frozenset(schema)), policy=policy,
                            dialect="duckdb", target="duckdb", writes_enabled=True))
    assert isinstance(verdict, Refusal), verdict


ORDINARY = [
    "SELECT main.claim.id FROM claim", "SELECT memory.main.claim.id FROM claim", "SELECT c.holder.n FROM claim c",
    "SELECT claim.holder.n FROM claim", "SELECT memory.main.claim.holder.n FROM claim",
    "SELECT id FROM claim WHERE EXISTS (SELECT 1 FROM claim WHERE main.claim.id = 2)",
    "SELECT id FROM claim WHERE EXISTS (SELECT 1 FROM claim c WHERE c.holder.n = 'z-7' AND c.id = main.claim.id)",
    "SELECT id FROM claim WHERE EXISTS (SELECT 1 FROM memo WHERE memo.id = main.claim.id)",
    "SELECT c.holder.n, m.id FROM claim c JOIN memo m ON m.id = c.id", "SELECT lower(c.holder.n) AS v FROM claim c ORDER BY c.holder.n",
    "WITH w AS (SELECT main.claim.holder FROM claim) SELECT w.holder.n FROM w", "SELECT c.own.claim.n FROM claim c",
    "SELECT d.holder.n FROM (SELECT id, holder FROM claim) d", "SELECT holder.n FROM claim",
    "SELECT c.id, holder.n FROM claim c WHERE holder.id = 7", "SELECT claim.id, memo.id AS m FROM claim JOIN memo ON memo.id = claim.id",
    "SELECT id FROM claim WHERE EXISTS (SELECT 1 FROM memo WHERE holder.n = 'z-7' AND memo.id = claim.id)",
    "UPDATE claim SET n = claim.holder.n WHERE main.claim.id = 1", "DELETE FROM claim WHERE claim.holder.id = 7",
    "SELECT holder.n AS holder FROM claim", "SELECT lower(holder.n) AS holder FROM claim",
    "SELECT main.id FROM (SELECT main.claim.id FROM claim) main",
]


@pytest.mark.parametrize("types", [ONE_TYPES, {}], ids=["types known", "types not known"])
@pytest.mark.parametrize("full", [True, False], ids=["a policy's schema", "the grant alone"])
@pytest.mark.parametrize("sql", ORDINARY)
def test_ordinary_dotted_names_answer_as_the_engine_reads_them(sql, full, types):
    schema = {"claim": ONE["claim"], "memo": {"id"}}
    if not full and (not types or "main.claim" in sql or "memo WHERE holder" in sql):
        pytest.skip("a table the grant alone lists may have any other column, so the name is not told (the next test)")
    policy = AccessPolicy(policy_schema=schema if full else {}, policy_types=types)
    state = "SELECT 1" if sql.startswith(("SELECT", "WITH")) else "SELECT id, n FROM claim ORDER BY ALL"
    verdict = (decide(sql, schema, policy=policy, dialect="duckdb", target="duckdb", types=types) if state == "SELECT 1" else
               decide_write(sql, schema, GrantSet(frozenset(schema), writable=frozenset(schema)), policy=policy,
                            dialect="duckdb", target="duckdb", writes_enabled=True, types=types))
    assert isinstance(verdict, (Approved, ApprovedWrite)), verdict
    con = _one_file(7)
    try:
        con.execute("CREATE TABLE memo (id INTEGER); INSERT INTO memo VALUES (1)")
        words = _rows(con, sql, state)
        assert not isinstance(words, str) and _rows(con, verdict.target_sql, state) == words
    finally:
        con.close()


def test_the_policy_s_types_are_read_where_the_caller_gives_none():
    sql = "SELECT id, (SELECT holder.n FROM claim c LIMIT 1) AS holder FROM claim"
    for types, answers in ((ONE_TYPES, True), ({}, False)):
        verdict = decide(sql, ONE, policy=AccessPolicy(policy_schema=ONE, policy_types=types), dialect="duckdb", target="duckdb")
        assert isinstance(verdict, Approved) is answers, verdict


def test_an_insert_s_own_query_does_not_see_the_table_it_writes():
    """The table written has a column `main` with fields, and the name is read from the query's own table."""
    verdict = _one("INSERT INTO s (id) SELECT main.claim.id FROM claim WHERE main.claim.id = 2")
    assert isinstance(verdict, ApprovedWrite), verdict
    con = _one_file(7)
    con.execute(verdict.target_sql)
    assert con.execute("SELECT id FROM s ORDER BY id").fetchall() == [(1,), (2,)]
    con.close()


@pytest.mark.parametrize("sql", ["SELECT own.main.claim AS v FROM claim", "DELETE FROM claim WHERE own.main.claim IS NULL",
                                 "SELECT n.holder.id AS n FROM claim"])
def test_a_field_that_may_be_a_whole_row_or_an_output_s_name_is_refused(sql):
    assert isinstance(_one(sql), Refusal)


def test_a_source_s_registered_schema_settles_a_name_beside_an_output_of_it():
    """`main` is the schema of the table, and the name of the output too."""
    for sql in ("SELECT main.o.id AS main FROM fa.o", "SELECT concat(main.o.n, '') AS main FROM fa.o"):
        assert isinstance(_federated(sql), Approved), sql


@pytest.mark.parametrize("variant", ["ungranted", "denied", "masked"])
@pytest.mark.parametrize("sql", [
    "SELECT id FROM claim WHERE EXISTS (SELECT 1 FROM note WHERE holder.n = 'z-7')",
    "SELECT id FROM claim WHERE EXISTS (SELECT 1 FROM note k WHERE k.id = 1 AND holder.n = 'z-7')",
    "DELETE FROM claim WHERE EXISTS (SELECT 1 FROM note WHERE holder.n = 'z-7')"])
def test_a_column_known_to_hold_no_fields_is_one_reading_of_a_nearer_name(sql, variant):
    """A table's own column of the name, of a type that has no fields, in the query the name stands in."""
    schema = {**ONE, "note": {"id", "holder"}}
    types = {**ONE_TYPES, "note": {"id": "INTEGER", "holder": "VARCHAR"}}
    state, pair = "SELECT 1" if sql.startswith("SELECT") else "SELECT id FROM claim ORDER BY id", (_one_file(7), _one_file(8))
    try:
        for con in pair:
            con.execute("CREATE TABLE note (id INTEGER, holder VARCHAR); INSERT INTO note VALUES (1, 'x')")
        assert _rows(pair[0], sql, state) != _rows(pair[1], sql, state), "the case proves nothing"
    finally:
        for con in pair:
            con.close()
    visible = {**schema, "claim": ONE["claim"] - {"holder"}} if variant == "ungranted" else schema
    policy = AccessPolicy(policy_schema=schema, policy_types=types, **({} if variant == "ungranted" else {variant: ONE_RULED}))
    verdict = (decide(sql, visible, policy=policy, dialect="duckdb", target="duckdb", types=types) if state == "SELECT 1" else
               decide_write(sql, visible, GrantSet(frozenset(schema), writable=frozenset(schema)), policy=policy,
                            dialect="duckdb", target="duckdb", writes_enabled=True, types=types))
    assert isinstance(verdict, Refusal), verdict


@pytest.mark.parametrize("sql", [
    "SELECT main.claim.holder.n FROM claim", "SELECT count(main.claim.holder.*) AS c FROM claim",
    "SELECT id FROM claim WHERE EXISTS (SELECT 1 FROM claim WHERE main.claim.holder.n = 'z-7')",
    "UPDATE claim SET n = main.claim.holder.n WHERE claim.id = 1"])
def test_a_field_by_its_table_s_name_with_one_part_before_it_is_refused_with_how_to_write_it(sql):
    verdict = _one(sql)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN and verdict.repairable, verdict
    assert "Give the table an alias" in verdict.message and verdict.subject == "holder"
    assert isinstance(_one("SELECT c.holder.n FROM claim c"), Approved)


@pytest.mark.parametrize("sql", [
    "SELECT id, (SELECT main.claim.n FROM (SELECT 'x' AS n) claim) AS v FROM claim",
    "SELECT id FROM claim WHERE EXISTS (SELECT 1 FROM (SELECT 'x' AS n) claim WHERE main.claim.n = 'a')",
    "SELECT main.claim.holder.n AS v FROM claim, (SELECT 'x' AS main) k",
    "SELECT id FROM claim WHERE EXISTS (SELECT 1 FROM (SELECT 'x' AS holder) k WHERE holder.n = 'z-7')",
    "SELECT own.claim.n AS v FROM claim", "SELECT main.claim AS v FROM claim, (SELECT 1 AS main) k"])
def test_a_name_over_a_table_the_grant_alone_lists_is_not_told(sql):
    """With no policy's schema the decider knows of the columns it was given alone: any other may be there."""
    for schema in ({"claim": {"id"}}, {"claim": {"id", "note"}}):
        assert isinstance(decide(sql, schema, dialect="duckdb", target="duckdb"), Refusal)


def test_a_table_the_grant_does_not_hold_is_the_refusal_given():
    """Whatever a name could be read as over it: the words say nothing of its columns."""
    policy, visible = AccessPolicy(policy_schema=ONE, policy_types=ONE_TYPES), {"claim": ONE["claim"]}
    for sql in ("SELECT zz.claim.n FROM claim, s", "SELECT main.claim.id FROM claim WHERE EXISTS (SELECT 1 FROM s WHERE zz.id = 1)"):
        assert decide(sql, visible, policy=policy, dialect="duckdb", target="duckdb").code is RefusalCode.UNAUTHORIZED_TABLE
    write = "UPDATE claim SET n = zz.claim.n FROM s WHERE claim.id = 1"
    assert decide_write(write, visible, GrantSet(frozenset(visible), writable=frozenset(visible)), policy=policy, dialect="duckdb",
                        target="duckdb", writes_enabled=True).code is RefusalCode.UNAUTHORIZED_TABLE


@pytest.mark.parametrize("sql", ["SELECT public.claim.id FROM claim", "SELECT pg.public.claim.id FROM claim",
                                 "SELECT id FROM claim WHERE EXISTS (SELECT 1 FROM memo WHERE memo.id = public.claim.id)"])
def test_a_postgresql_source_s_schema_is_read_before_its_table(sql):
    policy = AccessPolicy(policy_schema=SCHEMA)
    verdict = decide(sql, SCHEMA, policy=policy, dialect="duckdb", target="duckdb")
    assert isinstance(verdict, Approved) and verdict.target_sql == f"{sql.replace('EXISTS (', 'EXISTS(')} LIMIT 1000", verdict


@pytest.mark.parametrize("sql", [
    "INSERT INTO claim (id, n) VALUES (1, 'x') ON CONFLICT (id) DO UPDATE SET n = own.claim.n",
    "INSERT INTO claim (id, n) VALUES (1, 'x') ON CONFLICT (id) DO UPDATE SET n = own.excluded.n",
    "MERGE INTO claim USING s ON claim.id = s.id WHEN MATCHED THEN UPDATE SET n = zz.claim.n"])
def test_a_conflict_s_update_and_a_merge_read_no_such_name(sql):
    """DuckDB reads the first two as ambiguous between the row there and the row inserted; a MERGE is not decided."""
    assert isinstance(_one(sql), Refusal)


@pytest.mark.parametrize("sql", ["SELECT fa.other.o.id FROM fa.o", "SELECT other.o.id FROM fa.o",
                                 "SELECT id FROM fa.o WHERE id IN (SELECT zz.o.id FROM fb.o)"])
def test_a_schema_the_table_is_not_in_names_no_table(sql):
    """A federation's registry says the schema of each catalog, so every part of the name is compared."""
    verdict = _federated(sql)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict


@pytest.mark.parametrize("sql", ["UPDATE fa.o SET n = fa.other.o.ssn FROM fb.s WHERE o.id = fb.s.id",
                                 "DELETE FROM fa.o USING fb.s WHERE fa.other.o.id = 1",
                                 "SELECT fa.other.o.ssn FROM fa.o, fb.s"])
def test_a_name_that_names_a_source_further_along_is_refused_whatever_is_granted(sql):
    """`fa.other.o.ssn` beside `fa.o`, which is in no schema `other`: a field of fb.s's column `fa` to DuckDB. Asked for
    another alias, as every name with a source's name after its column is."""
    verdict = _federated(sql) if sql.startswith("SELECT") else decide_write(
        sql, BOTH, GrantSet(frozenset(BOTH), writable=frozenset(BOTH)), policy=AccessPolicy(policy_schema=BOTH),
        dialect="duckdb", target="duckdb", writes_enabled=True, registry=REGISTRY, types=TYPES)
    assert isinstance(verdict, Refusal) and verdict.repairable and verdict.subject == "o", verdict


# Each in a statement where a source in reach is called as the name's first part: beside, further out, further in, a WITH
# query, a derived table, and a write's own.
LED = ["SELECT {name}.id FROM fa.o, fb.s AS {first}", "SELECT {name}.id FROM fa.o JOIN fb.s AS {first} ON {name}.id = {first}.id",
       "SELECT (SELECT max({name}.id) FROM fa.o) FROM fb.s AS {first}", "SELECT (SELECT {name}.id FROM fb.s AS {first} LIMIT 1) FROM fa.o",
       "WITH {first} AS (SELECT 1 AS id) SELECT {name}.id FROM fa.o, {first}", "SELECT {name}.id FROM fa.o, (SELECT 1 AS id) {first}",
       "UPDATE fa.o SET n = 'x' FROM fb.s AS {first} WHERE {name}.id = {first}.id", "DELETE FROM fa.o USING fb.s AS {first} WHERE {name}.id = 1",
       "DELETE FROM fa.o WHERE EXISTS (SELECT 1 FROM fb.s AS {first} WHERE {name}.id = {first}.id)",
       "INSERT INTO fb.s (id) SELECT {name}.id FROM fa.o, fb.s AS {first}"]


def _decided_by_all(sql):
    if sql.startswith(("SELECT", "WITH")):
        return _federated(sql)
    return decide_write(sql, BOTH, GrantSet(frozenset(BOTH), writable=frozenset(BOTH)), policy=AccessPolicy(policy_schema=BOTH),
                        dialect="duckdb", target="duckdb", writes_enabled=True, registry=REGISTRY, types=TYPES)


@pytest.mark.parametrize("name", ["fa.o", "fa.main.o", "main.o"])
@pytest.mark.parametrize("form", LED)
def test_a_name_that_begins_with_another_source_s_is_refused(form, name):
    """Its schema or its catalog is also the name of a source, so a reader of the statement can take it for either."""
    verdict = _decided_by_all(form.format(name=name, first=name.split(".")[0]))
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict
    assert verdict.subject == name.split(".")[0] and "Give its source an alias" in verdict.message


@pytest.mark.parametrize("name", ["claim.claim", "claim.main.claim"])
def test_a_name_that_begins_with_its_own_table_s_is_refused_too(name):
    """A table called as its catalog: by an alias, or by its own name alone, its columns are read."""
    verdict = _one(f"SELECT {name}.id FROM claim")
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN and verdict.subject == "claim", verdict
    for sql in ("SELECT claim.id FROM claim", "SELECT c.id FROM claim c"):
        assert isinstance(_one(sql), Approved), sql


@pytest.mark.parametrize("sql", [
    "SELECT fa.main.o.id, main.id FROM fa.o, fa.t AS main WHERE main.id = fa.main.o.id",
    "SELECT fa.o.id, (SELECT max(fa.id) FROM fb.s AS fa) FROM fa.o",
    "SELECT a.id, fa.id FROM fa.o a, fb.s AS fa WHERE fa.id = a.id"])
def test_a_source_called_as_another_part_or_out_of_reach_changes_nothing(federations, sql):
    verdict = _federated(sql)
    assert isinstance(verdict, Approved), verdict
    words = re.sub(r"\b(FROM|,) (fa|fb)\.(o|s|t)\b", r"\1 \2.main.\3", sql)
    for con in federations:
        assert _rows(con, verdict.target_sql) == _rows(con, words) != [], verdict.target_sql


@pytest.mark.parametrize("sql", ["UPDATE fa.t SET ssn = fa.other.o.ssn FROM fb.s WHERE t.id = fb.s.id",
                                 "SELECT fa.other.o.ssn FROM fa.t, fb.s", "SELECT s.fa.o.ssn FROM fb.s",
                                 "SELECT x.fa.o.ssn FROM fb.s AS x"])
def test_a_name_with_one_reading_is_that_one_s_column_and_its_fields(federations, sql):
    """`fa.other.o.ssn` with no source `o` in reach: a field of fb.s's column `fa`, and decided as that."""
    state = "SELECT 1" if sql.startswith("SELECT") else "SELECT id, ssn FROM fa.t ORDER BY id"

    def verdict(visible=BOTH, policy=None):
        if state == "SELECT 1":
            return _federated(sql, visible, policy)
        return decide_write(sql, visible, GrantSet(frozenset(BOTH), writable=frozenset(BOTH)),
                            policy=policy or AccessPolicy(policy_schema=BOTH), dialect="duckdb", target="duckdb",
                            writes_enabled=True, registry=REGISTRY, types=TYPES)

    granted = verdict()
    assert isinstance(granted, (Approved, ApprovedWrite)), granted
    assert _rows(federations[0], granted.target_sql, state) == _rows(federations[0], sql, state)
    for variant in ("hidden", "denied", "masked"):
        ruled = verdict(*_asked(variant, BOTH, ("fb.s", "fa")))
        assert isinstance(ruled, Refusal) and ruled.code in (
            RefusalCode.UNKNOWN_COLUMN, RefusalCode.UNAUTHORIZED_COLUMN, RefusalCode.MASKED_COLUMN_IN_PREDICATE), ruled


def test_a_full_name_beside_columns_of_known_types_answers():
    """A column called as the schema that holds no fields takes no name, and a derived source's own names are read."""
    schema = {"claim": {"id", "n"}, "s": {"id", "main"}}
    types = {"claim": {"id": "INTEGER", "n": "VARCHAR"}, "s": {"id": "INTEGER", "main": "VARCHAR"}}
    policy, held = AccessPolicy(policy_schema=schema), GrantSet(frozenset(schema), writable=frozenset(schema))
    for sql in ("SELECT main.claim.id FROM claim, s WHERE main.claim.id = s.id",
                "SELECT id FROM claim WHERE EXISTS (SELECT 1 FROM s WHERE s.id = main.claim.id)"):
        verdict = decide(sql, schema, policy=policy, dialect="duckdb", target="duckdb", types=types)
        assert isinstance(verdict, Approved), verdict
    for sql in ("UPDATE claim SET n = s.main FROM s WHERE main.claim.id = s.id", "DELETE FROM claim WHERE main.claim.id = 1",
                "UPDATE claim SET n = b.v FROM (SELECT id, main AS v FROM s) AS b WHERE main.claim.id = b.id"):
        verdict = decide_write(sql, schema, held, policy=policy, dialect="duckdb", target="duckdb", writes_enabled=True,
                               types=types)
        assert isinstance(verdict, ApprovedWrite), verdict
    for near in ("(SELECT id, zz AS main FROM s) AS b", "(SELECT id, zz FROM s) AS b(id, main)"):
        verdict = _one(f"UPDATE claim SET n = 'x' FROM {near} WHERE main.claim.id = b.id")
        assert isinstance(verdict, Refusal), verdict


def test_postgresql_reads_no_field_by_a_dotted_name():
    """`public.claim.ssn` is no field of a nearer column `public` there (a field is read from `(public)`), so it answers."""
    schema = {"claim": {"id", "ssn"}, "shelf": {"id", "public"}}
    words = "SELECT id, (SELECT public.claim.ssn FROM shelf LIMIT 1) AS v FROM claim"
    verdict = decide(words, schema, policy=AccessPolicy(policy_schema=schema), dialect="postgres", target="postgres")
    assert isinstance(verdict, Approved) and verdict.target_sql == f"{words} LIMIT 1000", verdict


def test_a_name_of_four_parts_is_no_column_of_a_table_called_as_its_third():
    """`fa.o.meta.id` is the field `id` of o's column `meta`; a source called `meta` beside o is another thing."""
    schema = {"fa.o": {"id"}, "fa.meta": {"id"}}
    for sql in ("SELECT fa.o.meta.id FROM fa.o, fa.meta", "SELECT fa.o.meta.id FROM fa.o, fa.meta AS meta"):
        verdict = decide(sql, schema, policy=AccessPolicy(policy_schema={"fa.o": {"id", "meta"}, "fa.meta": {"id"}}),
                         dialect="duckdb", target="duckdb", registry=REGISTRY)
        assert isinstance(verdict, Refusal), verdict


@pytest.mark.parametrize("rule", [{"row_filters": {"fa.o": "id <= 2"}}, {"masked": {("fa.o", "ssn")}}])
@pytest.mark.parametrize("sql", [
    "SELECT fa.o.id, ssn FROM fa.o", "SELECT main.o.id, ssn FROM fa.o", "SELECT fa.main.o.id, ssn FROM fa.o",
    "SELECT id, ssn, (SELECT fa.o.n FROM fa.t LIMIT 1) AS v FROM fa.o",
    "SELECT id, ssn FROM fa.o WHERE EXISTS (SELECT 1 FROM fa.t WHERE fa.t.id = fa.o.id)"])
def test_a_full_name_of_a_table_the_policy_reads_through_a_derived_one_is_refused(rule, sql):
    """The derived table goes by the table's last name alone, so an alias is asked for; with one the statement answers."""
    policy = AccessPolicy(policy_schema=BOTH, **rule)
    verdict = _federated(sql, policy=policy)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict
    assert verdict.repairable and "Give the table an alias" in verdict.message
    aliased = sql.replace("fa.main.o.", "a.").replace("fa.o.", "a.").replace("main.o.", "a.").replace("fa.o", "fa.o AS a")
    assert isinstance(_federated(aliased, policy=policy), Approved)


def test_a_full_name_of_a_table_no_rule_is_on_answers_beside_one_that_has_a_rule(federations):
    sql = "SELECT fa.t.id, a.ssn FROM fa.t JOIN fa.o AS a ON fa.t.id = a.id ORDER BY fa.t.id"
    verdict = _federated(sql, policy=AccessPolicy(policy_schema=BOTH, row_filters={"fa.o": "id <= 1"}))
    assert isinstance(verdict, Approved), verdict
    assert _rows(federations[0], verdict.target_sql) == _rows(federations[0], sql)[:1]


@pytest.mark.parametrize("sql, sent", [
    ("SELECT fa.o.id FROM fa.o", "SELECT fa.o.id FROM fa.main.o"),
    ("SELECT fa.o.id FROM fa.o WHERE EXISTS (SELECT 1 FROM fa.t WHERE fa.t.id = fa.o.id)",
     "SELECT fa.o.id FROM fa.main.o WHERE EXISTS(SELECT 1 FROM fa.main.t WHERE fa.t.id = fa.o.id)"),
    ("SELECT main.o.id FROM fa.o", "SELECT main.o.id FROM fa.main.o"),
    ("SELECT fa.main.o.id FROM fa.o", "SELECT fa.main.o.id FROM fa.main.o")])
def test_a_full_name_nothing_else_could_take_is_sent_as_written(sql, sent):
    verdict = _federated(sql)
    assert isinstance(verdict, Approved), verdict
    assert verdict.target_sql == f"{sent} LIMIT 1000"


# Two sources whose tables are in schemas of other names, one of them called as the other catalog.
OTHER_SCHEMAS = [
    ({"fa": "main", "fb": "public"}, "SELECT id, (SELECT (SELECT concat(public.o.ssn, '') FROM fa.o LIMIT 1) FROM fa.t LIMIT 1) "
                                     "AS v FROM fb.o ORDER BY id"),
    ({"fa": "main", "fb": "fa"}, "UPDATE fa.o SET n = (SELECT concat(fa.o.ssn, '') FROM fa.t, fb.o LIMIT 1) WHERE id > 0"),
    ({"fa": "fb", "fb": "fa"}, "SELECT id, (SELECT (SELECT concat(fa.fb.o.ssn, '') FROM fa.t, fb.o LIMIT 1) FROM fa.t LIMIT 1) "
                               "AS v FROM fa.o ORDER BY id"),
    ({"fa": "fb", "fb": "fa"}, "SELECT id, (SELECT concat(fb.fa.o.ssn) FROM fa.o LIMIT 1) AS v FROM fb.o ORDER BY id"),
    ({"fa": "fb", "fb": "fa"}, "SELECT id, (SELECT (SELECT concat(fb.fa.o.ssn, '') FROM fa.o LIMIT 1) FROM fa.t LIMIT 1) AS v "
                               "FROM fb.o ORDER BY id"),
    ({"fa": "fb", "fb": "fa"}, "SELECT id, (SELECT (SELECT concat(fb.fa.o.ssn, '') FROM fb.t, fa.o LIMIT 1) FROM fa.t LIMIT 1) "
                               "AS v FROM fb.o ORDER BY id"),
]


@pytest.mark.parametrize("schemas, sql", OTHER_SCHEMAS)
def test_a_federation_s_schemas_tell_one_table_from_another(schemas, sql):
    """Each part of a name by the schema its source is registered with, in every step of a decision."""
    schema = {f"{c}.{t}": {"id", "n", "ssn"} for c in schemas for t in ("o", "t")}
    con = duckdb.connect()
    con.execute("ATTACH ':memory:' AS fa; ATTACH ':memory:' AS fb")
    for catalog, name in schemas.items():
        con.execute(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{name}")
        for table in ("o", "t"):
            con.execute(f"CREATE TABLE {catalog}.{name}.{table} (id INTEGER, n VARCHAR, ssn VARCHAR)")
            con.execute(f"INSERT INTO {catalog}.{name}.{table} VALUES (1, 'n1', '{catalog}-{table}-1'), (2, 'n2', '{catalog}-{table}-2')")
    policy, held = AccessPolicy(policy_schema=schema), GrantSet(frozenset(schema), writable=frozenset(schema))
    verdict = (decide(sql, schema, policy=policy, dialect="duckdb", target="duckdb", registry=schemas)
               if sql.startswith("SELECT") else
               decide_write(sql, schema, held, policy=policy, dialect="duckdb", target="duckdb", writes_enabled=True,
                            registry=schemas))
    assert isinstance(verdict, (Approved, ApprovedWrite)), verdict
    # The words as DuckDB reads them alone, each table written with its schema where a FROM names it.
    words = re.sub(r"\b(FROM|,|UPDATE) (fa|fb)\.(o|t)\b", lambda m: f"{m[1]} {m[2]}.{schemas[m[2]]}.{m[3]}", sql)
    state = "SELECT 1" if sql.startswith("SELECT") else f"SELECT id, n FROM fa.{schemas['fa']}.o ORDER BY id"
    read = _rows(con, words, state)
    assert not isinstance(read, str) and _rows(con, verdict.target_sql, state) == read, verdict.target_sql
    con.close()


def test_a_decision_makes_its_map_of_columns_once(monkeypatch):
    """Every check and the policy's rewrite read the one map, which alone holds the schemas and the types."""
    import mnemiq.sql.cls as cls
    import mnemiq.sql.rls as rls

    def another(*_, **__):
        raise AssertionError("a second map was made")

    monkeypatch.setattr(cls, "known_columns", another)
    monkeypatch.setattr(rls, "known_columns", another)
    policy = AccessPolicy(policy_schema=BOTH, row_filters={"fa.o": "id < 100"}, denied={("fb.o", "ssn")}, masked={("fa.t", "ssn")})
    assert isinstance(_federated("SELECT a.id, t.ssn FROM fa.o a JOIN fa.t t ON t.id = a.id", policy=policy), Approved)
    verdict = decide_write("DELETE FROM fb.o WHERE id IN (SELECT a.id FROM fa.o a)", BOTH,
                           GrantSet(frozenset(BOTH), writable=frozenset(BOTH)), policy=policy, dialect="duckdb",
                           target="duckdb", writes_enabled=True, registry=REGISTRY, types=TYPES)
    assert isinstance(verdict, ApprovedWrite), verdict
    filtered = AccessPolicy(policy_schema=SCHEMA, row_filters={"claim": "id = 1"})
    verdict = decide_write("DELETE FROM claim WHERE note = 'n1'", SCHEMA, GrantSet(frozenset(SCHEMA), writable=frozenset(SCHEMA)),
                           policy=filtered, dialect="postgres", target="postgres", writes_enabled=True)
    assert isinstance(verdict, ApprovedWrite), verdict


def test_no_check_writes_into_the_map_of_a_decision(monkeypatch):
    """One map is read by every step of a decision, so each must leave it as it was: over every form of this module, with
    no rule and with a rule of each kind in turn."""
    import mnemiq.sql.decide as reading
    import mnemiq.sql.decide_write as writing

    made = []

    def shown(known):
        return dict(known), known.complete, known.stored, known.schemas, known.types

    def watched(*args):
        made.append((known := known_columns(*args), copy.deepcopy(shown(known))))
        return known

    monkeypatch.setattr(reading, "known_columns", watched)
    monkeypatch.setattr(writing, "known_columns", watched)
    one = [form.format(s=schema) for schema in ("main", "public") for forms in (READS, WRITES, AGAIN) for form in forms.values()]
    federated = [sql for forms in (CORRELATED, CHANGED) for pair in forms.values() for sql in pair]
    federated += [*FIELDS.values(), *FIELD_WRITES.values(), *(sql for _, sql in OTHER_SCHEMAS)]
    verdicts = set()
    for schema, column, types, registry, dialects, sqls in (
            (SCHEMA, ("claim", "ssn"), None, None, ("duckdb", "sqlite", "postgres", "oracle"), one),
            (ONE, ("claim", "holder"), ONE_TYPES, None, ("duckdb",), [*ORDINARY, *OWN_CLAUSES.values(), *OWN_QUERY.values()]),
            (BOTH, ("fa.o", "ssn"), TYPES, REGISTRY, ("duckdb",), federated)):
        schema = {**schema, "memo": {"id", "text"}} if registry is None else schema
        held = GrantSet(frozenset(schema), writable=frozenset(schema))
        rules = itertools.cycle(({}, {"denied": {column}}, {"masked": {column}}, {"row_filters": {column[0]: "id < 100"}}, {}))
        for (sql, dialect), rule in zip(itertools.product(sqls, dialects), rules, strict=False):
            policy = AccessPolicy(policy_schema=schema, policy_types=types or {}, **rule)
            asked = {"policy": policy, "dialect": dialect, "target": dialect, "registry": registry, "types": types}
            verdict = (decide(sql, schema, **asked) if sql.startswith(("SELECT", "WITH")) else
                       decide_write(sql, schema, held, writes_enabled=True, **asked))
            verdicts.add((type(verdict).__name__, dialect))
            for known, before in made:
                assert shown(known) == before, (sql, rule)
            made.clear()
    assert len(verdicts) >= 10, verdicts  # approved and refused, reads and writes, in each dialect


def test_a_computed_column_is_known_by_its_table_s_schema():
    """The check of columns a source computes on read adds them to a map of its own, with the schemas of the decision's."""
    schema = {"fa.o": {"id", "ssn"}, "fb.o": {"id", "ssn"}}
    known = known_columns(schema, AccessPolicy(policy_schema=schema), {"fa": "main", "fb": "public"})
    sql = "SELECT id, (SELECT public.o.ssn FROM fa.o LIMIT 1) AS v FROM fb.o"
    for computed, refused in ((("fb.o", "ssn"), True), (("fa.o", "ssn"), False)):
        found = check_opaque_columns(parse_one(sql, read="duckdb"), frozenset({computed}), "duckdb", columns=known)
        assert isinstance(found, Refusal) is refused, (computed, found)


def test_an_example_made_at_enrichment_keeps_its_full_names():
    """Its tables are listed whole, and the decider is told so, with no rule on any."""
    from mnemiq.contract import Column, Relationship, Snapshot
    from mnemiq.enrichment.examples import FakeExampleGenerator, enrich_examples

    snapshot = Snapshot(version="v1", source_id="s", created_at="t", columns=[
        Column(id=f"{table}.{name}", object_id=table, name=name, data_type="INTEGER")
        for table, name in (("claim", "id"), ("claim", "amount"), ("memo", "id"))], relationships=[Relationship(id="r", from_="claim", to="memo", cardinality="many-to-one")])
    sql = "SELECT amount FROM claim WHERE EXISTS (SELECT 1 FROM memo WHERE memo.id = main.claim.id)"
    made = enrich_examples(snapshot, FakeExampleGenerator({"claim": [{"question": "q", "sql": sql}]}), _ExamplesAdapter(),
                           dialect="duckdb")
    assert [example.question for example in made.examples] == ["q"]


def test_a_derived_table_in_a_write_s_from_has_no_schema_on_sqlite():
    schema = {"claim": {"id", "ssn"}, "memo": {"id", "ssn"}}
    for near in ("(SELECT ssn FROM memo) AS d", "memo AS d"):
        verdict = decide_write(f"UPDATE claim SET ssn = d.ssn FROM {near} WHERE main.d.ssn = 'x'", schema,
                               GrantSet(frozenset(schema), writable=frozenset(schema)), policy=AccessPolicy(policy_schema=schema),
                               dialect="sqlite", target="sqlite", writes_enabled=True)
        assert isinstance(verdict, ApprovedWrite if near == "memo AS d" else Refusal), verdict


def test_sqlite_reads_a_schema_before_an_alias():
    schema = {"claim": {"id", "ssn"}, "memo": {"id", "ssn"}}
    con = sqlite3.connect(":memory:")
    for table, ssn in (("claim", "c"), ("memo", "m")):
        con.execute(f"CREATE TABLE {table} (id INTEGER, ssn TEXT)")
        con.executemany(f"INSERT INTO {table} VALUES (?, ?)", [(1, f"{ssn}-1"), (2, f"{ssn}-2")])
    for words in ("SELECT main.claim.ssn FROM claim AS claim", "SELECT main.c.ssn FROM claim AS c",
                  "SELECT id, (SELECT main.claim.ssn FROM memo AS claim WHERE claim.id = 2) FROM claim"):
        verdict = decide(words, schema, policy=AccessPolicy(policy_schema=schema), dialect="sqlite", target="sqlite")
        assert isinstance(verdict, Approved), verdict
        assert con.execute(verdict.target_sql).fetchall() == con.execute(words).fetchall()


NEARER = ["fb.o", "fb.o AS b", "fb.o AS o", "(SELECT id, ssn FROM fb.o) o", "(SELECT 1 AS id, 'none' AS ssn) o",
          "(VALUES (1, 'none')) o(id, ssn)", "fa.t", "fa.t AS o", "fb.s", "fb.m", "fb.p", "fa.o", "fb.s, fb.o", "fb.s x JOIN fb.o ON true"]
SPELLED = ["", "o.", "fa.o.", "fb.o.", "fa.main.o.", "main.o.", "FA.O.", '"fa"."o".', "b.", "t.", "fa.t."]
PLACES = ["SELECT id FROM fa.o WHERE EXISTS (SELECT 1 FROM {near} WHERE {name}ssn LIKE '%-1')",
          "SELECT id FROM fa.o WHERE 'c-3' IN (SELECT {name}ssn FROM {near})",
          "SELECT id, (SELECT {name}ssn FROM {near} ORDER BY 1 LIMIT 1) AS v FROM fa.o",
          "SELECT id FROM fa.o ORDER BY (SELECT {name}ssn FROM {near} ORDER BY 1 LIMIT 1), id",
          "SELECT x.v FROM fa.o, LATERAL (SELECT {name}ssn AS v FROM {near}) x ORDER BY ALL",
          "SELECT id FROM fa.o WHERE EXISTS (SELECT 1 FROM fb.o WHERE EXISTS (SELECT 1 FROM {near} WHERE {name}ssn LIKE '%-1'))",
          "WITH o AS (SELECT id, ssn FROM fb.o) SELECT id FROM fa.o WHERE EXISTS (SELECT 1 FROM {near} WHERE {name}ssn LIKE '%-1')",
          "SELECT id FROM fa.o WHERE EXISTS (SELECT 1 FROM {near} WHERE {name}id = fa.o.id)"]


def _bound(sql):
    """Each column of `sql`, in its order, with the table the shared binding reads it from: a table read through the
    policy's derived one (`mnemiq_source`) is that table, a derived table or a WITH query of the statement `a query`, and a
    bare name read through either is None."""
    tree, items, placed = parse_one(sql, read="duckdb"), {}, {}
    known = KnownColumns({name: set(names) for table, names in BOTH.items()
                          for name in (table, table.replace(".", ".main.", 1))})
    known.complete, known.schemas = frozenset(known), REGISTRY
    known.types = {name: kinds for table, kinds in TYPES.items() for name in (table, table.replace(".", ".main.", 1))}
    settled = settle(tree, "duckdb", known)
    assert isinstance(settled, set), (sql, settled)
    fields_as_members(tree, "duckdb", known, settled)
    column_tables(tree, "duckdb", known, placed=placed, items=items)
    read = []
    for column in tree.find_all(exp.Column, bfs=False):
        if column.table.startswith("mnemiq_source"):
            continue
        level, key, _ = (items.get(id(column)) or placed.get(id(column)) or (None, None, None))
        entry = from_entry(_from_items(level)[key][0]) if level is not None and key in _from_items(level) else key
        if isinstance(entry, exp.Subquery) and isinstance(entry.this, exp.Select):
            inner = entry.this.args["from_"].this if entry.this.args.get("from_") else entry
            entry = inner if inner.alias.startswith("mnemiq_source") else entry
        read.append((column.name.lower(), None if entry is None else "a query" if not isinstance(entry, exp.Table)
                     or not entry.db else object_key(entry).lower().replace(".main.", ".")))
    return read


def _binds_alike(sent, sql):
    """Whether what is sent reads each column from the table the words were decided by, where both say which."""
    one, other = _bound(sent), _bound(sql)
    return [name for name, _ in one] == [name for name, _ in other] and all(
        mine == theirs or None in (mine, theirs) for (_, mine), (_, theirs) in zip(one, other, strict=True))


# The rules of the sweep: a grant without `RULED`, a rule on them, and each beside a row filter or a mask on a table.
RULES = [("ungranted", {}), ("denied", {"denied": set(RULED)}), ("ungranted", {"row_filters": {"fa.o": "id < 100"}}),
         ("ungranted", {"row_filters": {"fb.o": "id < 100"}}), ("denied", {"denied": set(RULED[1:]), "masked": {RULED[0]}})]


@pytest.mark.parametrize("place", PLACES)
def test_every_way_to_write_a_name_reads_what_was_checked_as_the_engine_reads_it(federations, place):
    """Each name by each source nearer it: under each of `RULES` what is sent is compared over the pair, and binds each
    column to the table it was decided by; with none, it answers as the engine reads the words, or is refused."""
    here, there = federations
    visible = {table: names - {name for held, name in RULED if held == table} for table, names in BOTH.items()}
    told = answered = governed = 0
    for near, name in itertools.product(NEARER, SPELLED):
        sql = place.format(near=near, name=name)
        words = _rows(here, sql)
        told += words != _rows(there, sql)
        for seen, rule in RULES:
            verdict = _federated(sql, visible if seen == "ungranted" else BOTH, AccessPolicy(policy_schema=BOTH, **rule))
            if isinstance(verdict, Approved):
                assert _rows(here, verdict.target_sql) == _rows(there, verdict.target_sql), (sql, verdict.target_sql)
                assert _binds_alike(verdict.target_sql, sql), (sql, verdict.target_sql)
                governed += bool(verdict.narrowed)
        verdict = _federated(sql)
        if isinstance(verdict, Approved):
            assert _binds_alike(verdict.target_sql, sql), (sql, verdict.target_sql)
            if not isinstance(_rows(here, verdict.target_sql), str):
                assert _rows(here, verdict.target_sql) == words, (sql, verdict.target_sql)
                answered += 1
    assert told >= 5 and answered > 20 and governed > 20, (told, answered, governed)  # no comparison is empty


def test_the_ci_job_with_a_postgresql_server_runs_these():
    workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "postgres-keys.yml"
    assert f"tests/{Path(__file__).name}" in workflow.read_text()

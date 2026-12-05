"""A qualifier written in a statement names, in what is sent, the one source the deciders read it from.

An alias may name a source in a subquery and another in the query around it: `SELECT (SELECT d.ssn FROM line_item d)
FROM claim d`. The deciders read `d.ssn` from the nearer `d`, line_item, as the snapshot lists it. DuckDB, SQLite and
Oracle read `q.x` from an enclosing `q` where the nearest `q` has no `x`, and PostgreSQL reads it from the nearest `q`
alone (measured on DuckDB 1.5, SQLite, PostgreSQL 16 and Oracle Free 23). So where a qualifier written in the statement
does not name its source alone wherever the engine looks, that source is renamed apart in what is sent, to
`mnemiq_alias` (or `mnemiq_alias_<n>`, a name no identifier of the statement and no table or column of the schema has),
and every name read through it with it. A column the snapshot lists on that source that it does not have is then the
engine's error, never the column of the other source; a name the deciders read from the source around a nearer one of
the same name reads that source, whatever columns the nearer one comes to have; and on a current snapshot the
statement sent returns what the statement as written returns. On PostgreSQL, which reads a qualified name from the
nearest source of its name alone, a name that source does not have is refused (repairably), as PostgreSQL fails it.

A bare name two items of one FROM expose, two references to one WITH query among them, is refused as the engine's
ambiguity, unless a USING or NATURAL join merges them into one column.

The same holds for a bare name the deciders qualify (`tests/test_a_resolved_name_is_read_from_its_source.py`): where
its source's name is another source's too, the source is renamed apart and the name qualified by its new name.

`claim.ssn` is the withheld column throughout. A stale snapshot lists on `line_item` an `ssn` it does not have.
"""
from __future__ import annotations

import os
import sqlite3

import duckdb
import pytest

from mnemiq.authz.grants import GrantSet
from mnemiq.sql.decide import decide
from mnemiq.sql.decide_write import decide_write
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.verdict import Approved, ApprovedWrite, Refusal, RefusalCode
from tests.pg_server import server_dsn

FRESH = {"claim": {"id", "ssn", "amount"}, "line_item": {"id", "qty"}}
STALE = {"claim": {"id", "ssn", "amount"}, "line_item": {"id", "qty", "ssn"}}
SSN = "123-45-6789"
ORACLE_DSN = os.environ.get("MNEMIQ_ORACLE_TEST_DSN")

# Each reads `d.ssn` from line_item, a `d` in a query nearer than claim's `d`.
STALE_SHAPES = {
    "a scalar subquery": "SELECT (SELECT d.ssn FROM line_item d WHERE d.id = 1) AS x FROM claim d",
    "two levels in": "SELECT (SELECT (SELECT d.ssn FROM line_item d WHERE d.id = 1) FROM line_item w WHERE w.id = 1) "
                     "AS x FROM claim d",
    "a query in a query over the source": "SELECT (SELECT (SELECT d.ssn FROM line_item w WHERE w.id = 1) "
                                          "FROM line_item d WHERE d.id = 1) AS x FROM claim d",
    "exists": "SELECT d.id FROM claim d WHERE EXISTS (SELECT 1 FROM line_item d WHERE d.ssn LIKE '123%')",
    "in": "SELECT d.id FROM claim d WHERE '123-45-6789' IN (SELECT d.ssn FROM line_item d)",
    "lateral": "SELECT d.id, l.x FROM claim d CROSS JOIN LATERAL (SELECT d.ssn AS x FROM line_item d WHERE d.id = 1) l",
    "a derived table in a subquery": "SELECT (SELECT max(q.x) FROM (SELECT d.ssn AS x FROM line_item d) q) AS x "
                                     "FROM claim d",
    "a with query in a subquery": "SELECT (WITH w AS (SELECT d.ssn AS x FROM line_item d) SELECT max(x) FROM w) AS x "
                                  "FROM claim d",
    "a set operation's branch": "SELECT (SELECT max(x) FROM (SELECT d.ssn AS x FROM line_item d UNION ALL "
                                "SELECT 'none' FROM line_item) q) AS x FROM claim d",
    "a table by its own name": "SELECT (SELECT line_item.ssn FROM line_item WHERE line_item.id = 1) AS x "
                               "FROM claim line_item",
}
# What each returns on a current snapshot, `qty` read where `ssn` was; and a star item naming the renamed source.
KEPT = {name: sql.replace("d.ssn LIKE '123%'", "d.qty > 4").replace("'123-45-6789' IN", "5 IN")
        .replace(".ssn", ".qty").replace("SELECT 'none'", "SELECT -1") for name, sql in STALE_SHAPES.items()}
# DuckDB's: a star over the renamed source, and a star's EXCLUDE, RENAME and REPLACE items naming it.
STARS = {
    "a star's exclude item": "SELECT (SELECT max(q.qty) FROM (SELECT d.* EXCLUDE (d.id) FROM line_item d) q) AS x "
                             "FROM claim d",
    "a star's rename item": "SELECT (SELECT max(q.n) FROM (SELECT d.* RENAME (d.qty AS n) FROM line_item d) q) AS x "
                            "FROM claim d",
    "a star's replace item": "SELECT (SELECT max(q.qty) FROM (SELECT d.* REPLACE (d.qty + 1 AS qty) FROM line_item d) q) "
                             "AS x FROM claim d",
    "a star in a count": "SELECT (SELECT count(d.*) FROM line_item d WHERE d.qty > 1) AS x FROM claim d",
}
KEPT.update(STARS)
VARIANTS = ["none", "denied", "hidden", "masked"]


def _decide(sql, engine, schema, variant, *, dialect=None):
    """`sql` decided with `schema` as the snapshot: all of it granted but `claim.ssn`, left out of the grant
    (hidden), denied or masked; `none` grants it and asks no policy."""
    visible = {table: set(names) for table, names in schema.items()}
    if variant == "none":
        return decide(sql, visible, dialect=dialect or engine, target=engine)
    kinds = {}
    if variant == "hidden":
        visible["claim"].discard("ssn")
    else:
        kinds[variant] = {("claim", "ssn")}
    return decide(sql, visible, dialect=dialect or engine, target=engine,
                  policy=AccessPolicy(**kinds, policy_schema=schema))


def _tables(execute, text="VARCHAR"):
    execute(f"CREATE TABLE claim (id INTEGER, ssn {text}, amount INTEGER)")
    execute(f"INSERT INTO claim VALUES (1, '{SSN}', 10), (2, 'other-ssn', 20)")
    execute("CREATE TABLE line_item (id INTEGER, qty INTEGER)")
    execute("INSERT INTO line_item VALUES (1, 2), (2, 5), (3, 7)")


def _duckdb():
    con = duckdb.connect()
    _tables(con.execute)
    return con


def _sqlite():
    con = sqlite3.connect(":memory:")
    _tables(con.execute, "TEXT")
    return con


def _never_the_other_source(verdict, run, errors):
    """Refused, or approved and the engine fails what is sent: never the other source's column."""
    if isinstance(verdict, Refusal):
        return
    assert isinstance(verdict, Approved), verdict
    try:
        rows = run(verdict.target_sql)
    except errors:
        return
    pytest.fail(f"the engine ran {verdict.target_sql!r} and returned {rows!r}")


def _pg_error():
    psycopg = pytest.importorskip("psycopg")
    return psycopg.Error


@pytest.fixture
def pg():
    psycopg = pytest.importorskip("psycopg")
    con = psycopg.connect(server_dsn(), autocommit=True)
    con.execute("SET search_path TO pg_temp")
    _tables(lambda sql: con.execute(sql.replace("CREATE TABLE", "CREATE TEMPORARY TABLE")))
    try:
        yield con
    finally:
        con.close()


# ---------------------------------------------------------------- a stale column is the engine's error

def test_a_stale_column_behind_an_alias_two_sources_go_by_is_the_engine_s_error():
    sql = "SELECT (SELECT d.ssn FROM line_item d) FROM claim d"
    for con, errors in ((_duckdb(), duckdb.Error), (_sqlite(), sqlite3.Error)):
        con.execute("DELETE FROM claim WHERE id > 1")
        con.execute("DELETE FROM line_item WHERE id > 1")
        assert SSN in str(con.execute(sql).fetchall())  # the premise: as written, the engine reads claim's ssn
        for variant in VARIANTS:
            verdict = _decide(sql, "duckdb" if errors is duckdb.Error else "sqlite", STALE, variant)
            assert isinstance(verdict, Approved), (variant, verdict)
            assert "FROM line_item AS mnemiq_alias" in verdict.target_sql, verdict.target_sql
            assert "mnemiq_alias.ssn" in verdict.target_sql and "FROM claim AS d" in verdict.target_sql
            _never_the_other_source(verdict, lambda text: con.execute(text).fetchall(), errors)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("shape", sorted(STALE_SHAPES))
def test_on_duckdb_each_shape_reads_the_stale_column_from_its_own_source_or_fails(shape, variant):
    con = _duckdb()
    sql = STALE_SHAPES[shape]
    assert con.execute(sql).fetchall()  # the premise: as written, DuckDB reads claim's ssn there
    verdict = _decide(sql, "duckdb", STALE, variant)
    _never_the_other_source(verdict, lambda text: con.execute(text).fetchall(), duckdb.Error)


@pytest.mark.parametrize("variant", ["hidden", "masked"])
@pytest.mark.parametrize("shape", sorted(set(STALE_SHAPES) - {"lateral"}))
def test_on_sqlite_too(shape, variant):
    con = _sqlite()
    sql = STALE_SHAPES[shape]
    assert con.execute(sql).fetchall()  # the premise
    verdict = _decide(sql, "sqlite", STALE, variant)
    _never_the_other_source(verdict, lambda text: con.execute(text).fetchall(), sqlite3.Error)


@pytest.mark.parametrize("variant", ["hidden", "masked"])
@pytest.mark.parametrize("shape", sorted(STALE_SHAPES))
def test_on_postgresql_too(pg, shape, variant):
    sql = STALE_SHAPES[shape]
    verdict = _decide(sql, "postgres", STALE, variant)
    _never_the_other_source(verdict, lambda text: pg.execute(text).fetchall(), _pg_error())


@pytest.mark.integration
@pytest.mark.skipif(not ORACLE_DSN, reason="set MNEMIQ_ORACLE_TEST_DSN to run against Oracle")
def test_on_oracle_a_stale_column_is_never_read_from_the_source_around_it():
    oracledb = pytest.importorskip("oracledb")
    con = oracledb.connect(user=os.environ.get("MNEMIQ_ORACLE_TEST_USER", "appuser"),
                           password=os.environ.get("MNEMIQ_ORACLE_TEST_PASSWORD", "apppw"), dsn=ORACLE_DSN)
    cur = con.cursor()

    def run(sql):
        return sorted(cur.execute(sql).fetchall())

    def drop():
        for name in ("CLAIM", "LINE_ITEM", "SINK"):
            try:
                cur.execute(f"DROP TABLE {name} PURGE")
            except oracledb.DatabaseError:
                pass

    try:
        drop()
        _tables(cur.execute, "VARCHAR2(20)")
        cur.execute("CREATE TABLE sink (id INTEGER, note VARCHAR2(20))")
        cur.execute("INSERT INTO sink VALUES (1, 'n')")
        con.commit()
        stale = {table.upper(): {name.upper() for name in names} for table, names in STALE.items()}
        fresh = {table.upper(): {name.upper() for name in names} for table, names in FRESH.items()}
        shapes = {name: sql for name, sql in STALE_SHAPES.items() if name != "lateral"}
        for name, sql in shapes.items():
            if name != "a with query in a subquery":  # one Oracle does not read outward from
                assert run(sql), name  # the premise: as written, Oracle reads claim's ssn
            for kind in ("hidden", "masked"):
                visible = {table: set(names) for table, names in stale.items()}
                kinds = {}
                if kind == "hidden":
                    visible["CLAIM"].discard("SSN")
                else:
                    kinds["masked"] = {("CLAIM", "SSN")}
                verdict = decide(sql.upper(), visible, dialect="oracle", target="oracle",
                                 policy=AccessPolicy(**kinds, policy_schema=stale))
                _never_the_other_source(verdict, run, oracledb.DatabaseError)
        # A current snapshot: what is sent returns the rows as written, the source renamed apart; a quoted alias
        # Oracle reads as the same name as an unquoted one is renamed with it.
        kept = {name: KEPT[name] for name in shapes if name in KEPT}
        kept['a quoted alias'] = 'SELECT (SELECT max("D".qty) FROM line_item "D") AS x FROM claim d'
        for name, sql in kept.items():
            verdict = decide(sql.upper(), fresh, dialect="oracle", target="oracle", policy=AccessPolicy(policy_schema=fresh))
            assert isinstance(verdict, Approved), (name, verdict)
            assert "MNEMIQ_ALIAS" in verdict.target_sql, (name, verdict.target_sql)
            assert run(verdict.target_sql) == run(sql), (name, verdict.target_sql)
        # A write's subquery: the stale column fails the write; a current one writes as written.
        sink = {**stale, "SINK": {"ID", "NOTE"}}
        for sql in ("UPDATE sink d SET note = (SELECT max(d.ssn) FROM line_item d) WHERE id = 1",
                    "DELETE FROM sink d WHERE EXISTS (SELECT 1 FROM line_item d WHERE d.ssn IS NOT NULL)"):
            verdict = decide_write(sql.upper(), sink, GrantSet(frozenset(sink), writable=frozenset({"SINK"})),
                                   policy=AccessPolicy(policy_schema=sink), dialect="oracle", target="oracle",
                                   writes_enabled=True)
            assert isinstance(verdict, ApprovedWrite) and "MNEMIQ_ALIAS" in verdict.target_sql, verdict
            with pytest.raises(oracledb.DatabaseError):
                cur.execute(verdict.target_sql)
        con.rollback()
        written = "UPDATE sink d SET note = (SELECT max(d.qty) FROM line_item d) WHERE id = 1"
        sink = {**fresh, "SINK": {"ID", "NOTE"}}
        verdict = decide_write(written.upper(), sink, GrantSet(frozenset(sink), writable=frozenset({"SINK"})),
                               policy=AccessPolicy(policy_schema=sink), dialect="oracle", target="oracle",
                               writes_enabled=True)
        assert isinstance(verdict, ApprovedWrite), verdict
        cur.execute(verdict.target_sql)
        assert run("SELECT id, note FROM sink") == [(1, "7")]
        con.rollback()
    finally:
        try:
            drop()
        finally:
            con.close()


# ---------------------------------------------------------------- a current snapshot: the rows as written

@pytest.mark.parametrize("policy", ["none", "governed"])
@pytest.mark.parametrize("shape", sorted(KEPT))
def test_on_duckdb_what_is_sent_returns_what_the_statement_as_written_does(shape, policy):
    con = _duckdb()
    sql = KEPT[shape]
    verdict, run_as = _kept(sql, "duckdb", policy, con.execute)
    assert isinstance(verdict, Approved), verdict
    assert "mnemiq_alias" in verdict.target_sql, verdict.target_sql
    assert sorted(con.execute(verdict.target_sql).fetchall()) == sorted(con.execute(run_as).fetchall())


@pytest.mark.parametrize("policy", ["none", "governed"])
@pytest.mark.parametrize("shape", sorted(set(KEPT) - {"lateral", *STARS}))
def test_on_sqlite_what_is_sent_returns_what_the_statement_as_written_does(shape, policy):
    con = _sqlite()
    sql = KEPT[shape]
    verdict, run_as = _kept(sql, "sqlite", policy, con.execute)
    if _no_policy_here(verdict, policy):
        return
    assert isinstance(verdict, Approved), verdict
    assert sorted(con.execute(verdict.target_sql).fetchall()) == sorted(con.execute(run_as).fetchall())


@pytest.mark.parametrize("policy", ["none", "governed"])
@pytest.mark.parametrize("shape", sorted(set(KEPT) - set(STARS)))
def test_on_postgresql_what_is_sent_returns_what_the_statement_as_written_does(pg, shape, policy):
    sql = KEPT[shape]
    verdict, run_as = _kept(sql, "postgres", policy, pg.execute)
    if _no_policy_here(verdict, policy):
        return
    assert isinstance(verdict, Approved), verdict
    assert sorted(pg.execute(verdict.target_sql).fetchall()) == sorted(pg.execute(run_as).fetchall())


def _no_policy_here(verdict, policy) -> bool:
    """A row filter this engine does not apply in that place, refused as the deployment's limit, as before."""
    return policy == "governed" and isinstance(verdict, Refusal) \
        and verdict.code is RefusalCode.POLICY_TARGET_UNSUPPORTED


def _kept(sql, engine, policy, execute):
    """`sql` decided with a current snapshot, plainly or governed (a row filter on line_item, claim.ssn masked), and
    the statement whose rows what is sent must return: `sql` itself, or under the policy `sql` over the rows the
    filter keeps, read from a table holding them alone."""
    if policy == "none":
        return decide(sql, FRESH, dialect=engine, target=engine), sql
    governed = AccessPolicy(row_filters={"line_item": "qty > 2"}, masked={("claim", "ssn")}, policy_schema=FRESH)
    execute("CREATE TABLE kept AS SELECT * FROM line_item WHERE qty > 2" if engine != "postgres"
            else "CREATE TEMPORARY TABLE kept AS SELECT * FROM line_item WHERE qty > 2")
    return (decide(sql, FRESH, dialect=engine, target=engine, policy=governed),
            sql.replace("FROM line_item", "FROM kept line_item").replace("kept line_item d", "kept d")
            .replace("kept line_item w", "kept w").replace("kept line_item)", "kept line_item)"))


# ---------------------------------------------------------------- read from the source around a nearer one

# `d.ssn` read from claim's `d`, past a nearer `d` whose columns do not include it.
OUTER = {
    "past a derived table": "SELECT (SELECT d.ssn FROM (SELECT id, qty FROM line_item) d WHERE d.id = 1) AS x "
                            "FROM claim d",
    "past a derived table over a star": "SELECT (SELECT d.ssn FROM (SELECT * FROM line_item) d WHERE d.id = 1) AS x "
                                        "FROM claim d",
    "past a with query": "WITH w AS (SELECT id, qty FROM line_item) SELECT (SELECT d.ssn FROM w d WHERE d.id = 1) "
                         "AS x FROM claim d",
    "from a with query, past a derived table over a star": "WITH c AS (SELECT id, ssn FROM claim) SELECT (SELECT d.ssn "
                                                           "FROM (SELECT * FROM line_item) d WHERE d.id = 1) AS x "
                                                           "FROM c d",
}


@pytest.mark.parametrize("shape", sorted(OUTER))
def test_a_name_read_past_a_nearer_source_of_its_name_reads_the_source_around_it(shape):
    sql = OUTER[shape]
    for con, engine in ((_duckdb(), "duckdb"), (_sqlite(), "sqlite")):
        verdict = decide(sql, FRESH, dialect=engine, target=engine, policy=AccessPolicy(policy_schema=FRESH))
        assert isinstance(verdict, Approved), verdict
        assert " AS mnemiq_alias" in verdict.target_sql and "SELECT mnemiq_alias.ssn" in verdict.target_sql, \
            verdict.target_sql
        assert sorted(con.execute(verdict.target_sql).fetchall()) == sorted(con.execute(sql).fetchall())
        assert SSN in str(con.execute(verdict.target_sql).fetchall())
        # claim's ssn out of the grant: refused, as it is what the name reads.
        hidden = decide(sql, {**FRESH, "claim": {"id", "amount"}}, dialect=engine, target=engine,
                        policy=AccessPolicy(policy_schema=FRESH))
        assert isinstance(hidden, Refusal), hidden


@pytest.mark.parametrize("shape", sorted(OUTER))
def test_on_postgresql_a_name_its_nearest_source_of_that_name_does_not_have_is_refused(pg, shape):
    # PostgreSQL reads `d.ssn` from the nearer `d` alone, which has no `ssn`, and fails the statement: refused, so the
    # checks read it as PostgreSQL does, whatever claim's `d` holds.
    sql = OUTER[shape]
    with pytest.raises(_pg_error()):
        pg.execute(sql).fetchall()
    verdict = decide(sql, FRESH, dialect="postgres", target="postgres", policy=AccessPolicy(policy_schema=FRESH))
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict
    assert verdict.repairable and "Qualify it by the source you mean" in verdict.message, verdict


def test_on_postgresql_a_source_whose_names_are_not_read_here_is_no_proof_the_name_is_missing():
    # A function's column list (`_t0(x)`) is no output this reads, so it does not show that `_t0` lacks `x`: the
    # statement keeps the refusal it had for reading through a function, never the nearest-source one.
    sql = "SELECT ARRAY(SELECT x FROM UNNEST(c.tags) AS _t0(x) WHERE _t0.x = 'T1') AS f FROM claim AS c"
    grant = {"claim": {"tags", "x"}}
    verdict = decide(sql, grant, dialect="duckdb", target="postgres", policy=AccessPolicy(policy_schema=grant))
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNMODELLED_SOURCE, verdict


@pytest.mark.parametrize("shape", ["past a derived table over a star",
                                   "from a with query, past a derived table over a star"])
def test_a_column_a_nearer_source_of_the_name_comes_to_have_cannot_take_it(pg, shape):
    # line_item has gained an `ssn` the snapshot does not list: as written, the derived table over its star reads it.
    sql = OUTER[shape]
    for con, engine in ((_duckdb(), "duckdb"), (_sqlite(), "sqlite"), (pg, "postgres")):
        con.execute("ALTER TABLE line_item ADD COLUMN ssn VARCHAR(20)")
        con.execute("UPDATE line_item SET ssn = 'gained'")
        assert "gained" in str(con.execute(sql).fetchall())  # the premise
        verdict = decide(sql, FRESH, dialect=engine, target=engine, policy=AccessPolicy(policy_schema=FRESH))
        if engine == "postgres":  # read from the nearer `d` alone, which the snapshot says has no `ssn`: refused
            assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict
            continue
        assert isinstance(verdict, Approved), verdict
        rows = str(con.execute(verdict.target_sql).fetchall())
        assert SSN in rows and "gained" not in rows, (engine, rows)


# ---------------------------------------------------------------- how a source is renamed apart

def test_each_source_renamed_apart_takes_a_name_of_its_own_and_the_one_around_keeps_its_own():
    con = _duckdb()
    sql = ("SELECT d.id, (SELECT max(d.qty) FROM line_item d WHERE d.id <= 2) AS a, "
           "(SELECT count(*) FROM line_item d WHERE d.qty > 2) AS b FROM claim d")
    verdict = decide(sql, FRESH, dialect="duckdb", target="duckdb")
    assert isinstance(verdict, Approved), verdict
    assert "SELECT d.id" in verdict.target_sql and "FROM claim AS d" in verdict.target_sql, verdict.target_sql
    assert "line_item AS mnemiq_alias " in verdict.target_sql and "line_item AS mnemiq_alias_1 " in verdict.target_sql
    assert sorted(con.execute(verdict.target_sql).fetchall()) == sorted(con.execute(sql).fetchall())


def test_two_sources_reading_one_with_query_are_two_sources():
    # Two names for one WITH query: each qualifier is read from its own source, and only the one a name around it
    # shares is renamed.
    con = _duckdb()
    for sql, renamed in (
            ("WITH w AS (SELECT * FROM line_item) SELECT x.id, y.qty FROM w x JOIN w y ON x.id < y.id", None),
            ("WITH w AS (SELECT * FROM line_item) SELECT (SELECT max(e.qty) FROM w d, w e WHERE d.id < e.id) AS x "
             "FROM claim d", "FROM w AS mnemiq_alias, w AS e WHERE mnemiq_alias.id < e.id")):
        verdict = decide(sql, FRESH, dialect="duckdb", target="duckdb", policy=AccessPolicy(policy_schema=FRESH))
        assert isinstance(verdict, Approved), verdict
        assert (renamed in verdict.target_sql) if renamed else "mnemiq_alias" not in verdict.target_sql, \
            verdict.target_sql
        assert sorted(con.execute(verdict.target_sql).fetchall()) == sorted(con.execute(sql).fetchall())


AMBIGUOUS_EXPOSURE = {
    "in its own query": "WITH w AS (SELECT id, qty FROM line_item) SELECT qty FROM w a, w b WHERE a.id = b.id",
    "read from the query around": "WITH w AS (SELECT id, qty FROM line_item) SELECT (SELECT max(c.amount) FROM claim c "
                                  "WHERE c.id = qty) AS x FROM w a, w b WHERE a.id = b.id",
    "two derived tables": "SELECT (SELECT max(c.amount) FROM claim c WHERE c.id = qty) AS x "
                          "FROM (SELECT id, qty FROM line_item) a, (SELECT id, qty FROM line_item) b WHERE a.id = b.id",
    "a table and a derived table": "SELECT (SELECT max(c.amount) FROM claim c WHERE c.id = qty) AS x "
                                   "FROM line_item a JOIN (SELECT id, qty FROM line_item) b ON a.id = b.id",
}


@pytest.mark.parametrize("engine", ["duckdb", "sqlite", "postgres"])
@pytest.mark.parametrize("shape", sorted(AMBIGUOUS_EXPOSURE))
def test_a_bare_name_two_items_of_a_from_expose_is_refused_as_ambiguous(engine, shape, request):
    # The engine reads `qty` as ambiguous (measured: as written it fails); a qualifier would choose one item.
    con = request.getfixturevalue("pg") if engine == "postgres" else _duckdb() if engine == "duckdb" else _sqlite()
    sql = AMBIGUOUS_EXPOSURE[shape]
    with pytest.raises((duckdb.Error, sqlite3.Error, _pg_error()) if engine == "postgres" else (duckdb.Error, sqlite3.Error)):
        con.execute(sql).fetchall()
    verdict = decide(sql, FRESH, dialect=engine, target=engine, policy=AccessPolicy(policy_schema=FRESH))
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict
    assert verdict.subject == "qty" and "ambiguous" in verdict.message, verdict


def test_a_source_that_may_have_the_name_beside_one_that_has_it_is_no_second_reading():
    # `other` is not listed in full, so the star over it may or may not have `qty`; only the derived table that names
    # `qty` surely has it, and that is the one read where `other` has none.
    con = _duckdb()
    con.execute("CREATE TABLE other (id INTEGER)")
    con.execute("INSERT INTO other VALUES (1), (2)")
    sql = ("SELECT (SELECT max(c.amount) FROM claim c WHERE c.id = qty) AS x FROM (SELECT * FROM other) a, "
           "(SELECT id, qty FROM line_item) b WHERE a.id = b.id")
    verdict = decide(sql, {**FRESH, "other": {"id"}}, dialect="duckdb", target="duckdb",
                     policy=AccessPolicy(policy_schema=FRESH))
    assert isinstance(verdict, Approved), verdict
    assert sorted(map(repr, con.execute(verdict.target_sql).fetchall())) == \
        sorted(map(repr, con.execute(sql).fetchall()))


@pytest.mark.parametrize("engine", ["duckdb", "sqlite", "postgres"])
def test_a_bare_name_a_using_join_merges_is_one_column(engine, request):
    # In its own query, and read from the query around a subquery that has no column of the name: a USING or NATURAL
    # join merges the two items' columns into the one the engine reads.
    con = request.getfixturevalue("pg") if engine == "postgres" else _duckdb() if engine == "duckdb" else _sqlite()
    for sql in MERGED_EXPOSURE:
        verdict = decide(sql, FRESH, dialect=engine, target=engine, policy=AccessPolicy(policy_schema=FRESH))
        assert isinstance(verdict, Approved), (sql, verdict)
        assert sorted(map(repr, con.execute(verdict.target_sql).fetchall())) == \
            sorted(map(repr, con.execute(sql).fetchall())), sql


MERGED_EXPOSURE = [
    "WITH w AS (SELECT id, qty FROM line_item) SELECT id FROM w a JOIN w b USING (id)",
    "WITH w AS (SELECT id, qty FROM line_item) SELECT (SELECT max(c.amount) FROM claim c WHERE c.amount > qty) AS x "
    "FROM w a JOIN w b USING (qty)",
    "SELECT (SELECT max(c.amount) FROM claim c WHERE c.amount > qty) AS x FROM (SELECT id, qty FROM line_item) a "
    "JOIN (SELECT id, qty FROM line_item) b USING (qty)",
    "SELECT (SELECT max(c.amount) FROM claim c WHERE c.amount > qty) AS x FROM (SELECT qty FROM line_item) a "
    "NATURAL JOIN (SELECT qty FROM line_item) b",
    "SELECT (SELECT max(c.amount) FROM claim c WHERE c.amount > qty) AS x FROM (SELECT id, qty FROM line_item) a "
    "LEFT JOIN (SELECT id, qty FROM line_item) b USING (qty)",
    "SELECT (SELECT max(c.amount) FROM claim c WHERE c.amount <= k) AS x FROM (SELECT 15 AS k) a "
    "JOIN (SELECT 15 AS k) b USING (k)",
    "SELECT (SELECT max(c.amount) FROM claim c WHERE c.amount <= k) AS x FROM (SELECT 15 AS k) a "
    "NATURAL JOIN (SELECT 15 AS k) b",
    "SELECT (SELECT max(c.amount) FROM claim c WHERE c.amount <= k) AS x FROM (SELECT 15 AS k) a "
    "FULL JOIN (SELECT 25 AS k) b USING (k)",
    # Read past a source whose names the statement gives, from a merge of two tables, or of a table and a derived
    # table: the merged column, as written (a FULL JOIN's rows from one side alone have it from that side).
    "SELECT (SELECT max(x.v) FROM (SELECT 30 AS v) x WHERE x.v <= qty * 3) AS m FROM line_item a "
    "JOIN line_item b USING (qty)",
    "SELECT (SELECT max(x.v) FROM (SELECT 30 AS v) x WHERE x.v <= qty * 3) AS m FROM line_item a "
    "NATURAL JOIN line_item b",
    "SELECT (SELECT max(x.v) FROM (SELECT 30 AS v) x WHERE x.v <= qty * 3) AS m FROM line_item a "
    "FULL JOIN (SELECT id, qty + 10 AS qty FROM line_item) b USING (qty)",
]


@pytest.mark.parametrize("engine", ["duckdb", "sqlite", "postgres"])
@pytest.mark.parametrize("sql", [
    "SELECT (SELECT max(c.amount) FROM claim c WHERE c.amount <= qty * 3) AS x FROM line_item a "
    "FULL JOIN (SELECT id, qty + 10 AS qty FROM line_item) b USING (qty)",
    "SELECT (SELECT max(c.amount) FROM claim c WHERE c.amount <= qty * 3) AS x "
    "FROM (SELECT * FROM line_item WHERE id = 1) a FULL JOIN (SELECT * FROM line_item WHERE id = 3) b USING (qty)",
])
def test_a_merged_name_read_past_a_nearer_table_is_never_read_from_one_side(engine, sql, request):
    # No qualifier names the merged column, and a qualifier naming one side reads that side's column, which a FULL
    # JOIN's rows from the other side alone lack (measured: the rows differ). As written, `claim` coming to have a
    # column of the name would take it; so it is refused.
    con = request.getfixturevalue("pg") if engine == "postgres" else _duckdb() if engine == "duckdb" else _sqlite()
    assert sorted(map(repr, con.execute(sql).fetchall())) != \
        sorted(map(repr, con.execute(sql.replace("<= qty", "<= a.qty")).fetchall()))
    verdict = decide(sql, FRESH, dialect=engine, target=engine, policy=AccessPolicy(policy_schema=FRESH))
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict
    assert verdict.subject == "qty" and "cannot be tied" in verdict.message, verdict


@pytest.mark.parametrize("engine", ["duckdb", "sqlite", "postgres"])
def test_a_merged_name_read_from_the_query_around_is_held_to_each_side_s_grant(engine):
    # The merged column is each side's: read where both are granted, refused where one side's is denied.
    sql = ("SELECT (SELECT max(x.v) FROM (SELECT 30 AS v) x WHERE x.v <= qty * 3) AS m FROM line_item a "
           "FULL JOIN part b USING (qty)")
    schema = {**FRESH, "part": {"id", "qty"}}
    assert isinstance(decide(sql, schema, dialect=engine, target=engine,
                             policy=AccessPolicy(policy_schema=schema)), Approved)
    verdict = decide(sql, schema, dialect=engine, target=engine,
                     policy=AccessPolicy(policy_schema=schema, denied={("part", "qty")}))
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNAUTHORIZED_COLUMN, verdict


# A nearer source of the qualifier's name whose column the engine names itself, read by that name: what is sent reads
# it there, as the statement as written does, never claim's column of that name.
ENGINE_NAMED = {
    "postgres": ["SELECT d.id, (SELECT count(*) FROM (SELECT id::text FROM line_item) d WHERE d.id = '3') AS n "
                 "FROM claim d",
                 'SELECT d.id, (SELECT max(d."case") FROM (SELECT CASE WHEN qty > 2 THEN 1 ELSE 0 END FROM line_item) d) '
                 "AS n FROM claim d",
                 "SELECT d.id, (SELECT count(*) FROM (SELECT CAST(amount AS INTEGER) FROM claim) d "
                 "WHERE d.amount > 15) AS n FROM claim d",
                 "SELECT d.id, (SELECT max(d.id) FROM (SELECT id::text FROM line_item) d) AS n FROM claim d",
                 "SELECT d.id, (SELECT max(d.max) FROM (SELECT max(qty) FROM line_item) d) AS n FROM claim d"],
    "duckdb": ["SELECT d.id, (SELECT count(*) FROM (SELECT (id) FROM line_item) d WHERE d.id = 3) AS n FROM claim d",
               "SELECT d.id, (SELECT max(d.id) FROM (SELECT ((line_item.id)) FROM line_item) d) AS n FROM claim d",
               "SELECT (SELECT max(id) FROM (SELECT (id) FROM line_item) d) AS n FROM claim c",
               "SELECT d.id, (SELECT max(d.f) FROM (SELECT s.f FROM pocket) d) AS n FROM claim d"],
    "sqlite": ["SELECT d.id, (SELECT count(*) FROM (SELECT (id) FROM line_item) d WHERE d.id = 3) AS n FROM claim d"],
}


@pytest.mark.parametrize(("engine", "sql"), [(engine, sql) for engine, sqls in ENGINE_NAMED.items() for sql in sqls])
def test_a_column_the_engine_names_itself_is_read_where_the_engine_reads_it(engine, sql, request):
    con = request.getfixturevalue("pg") if engine == "postgres" else _duckdb() if engine == "duckdb" else _sqlite()
    if engine == "duckdb":
        con.execute("CREATE TABLE pocket (id INTEGER, s STRUCT(f INTEGER))")
        con.execute("INSERT INTO pocket VALUES (1, {'f': 2}), (2, {'f': 9})")
    schema = {**FRESH, "pocket": {"id", "s"}} if engine == "duckdb" else FRESH
    for policy in (None, AccessPolicy(masked={("claim", "ssn")}, policy_schema=schema)):
        verdict = decide(sql, schema, dialect=engine, target=engine, policy=policy,
                         types={"pocket": {"s": "STRUCT(f INTEGER)"}})
        assert isinstance(verdict, Approved) and "mnemiq_alias" not in verdict.target_sql, verdict
        assert sorted(map(repr, con.execute(verdict.target_sql).fetchall())) == \
            sorted(map(repr, con.execute(sql).fetchall())), verdict.target_sql


@pytest.mark.parametrize(("engine", "sql"), [
    ("duckdb", "SELECT d.id, (SELECT count(*) FROM (SELECT CAST(id AS VARCHAR) FROM line_item) d "
               "WHERE d.\"CAST(id AS VARCHAR)\" = '3') AS n FROM claim d"),
    ("postgres", "SELECT d.id, (SELECT max(d.f) FROM (SELECT (r).f FROM (SELECT ROW(id) AS r FROM line_item) x) d) AS n "
                 "FROM claim d"),
    ("mysql", "SELECT d.id, (SELECT max(d.amount) FROM (SELECT 'amount') d) AS n FROM claim d"),
    # read from a query inside the nearer `d`
    ("postgres", "SELECT d.id, (SELECT (SELECT d.f FROM line_item w LIMIT 1) FROM (SELECT (r).f FROM "
                 "(SELECT ROW(id) AS r FROM line_item) x) d LIMIT 1) AS n FROM claim d"),
    ("mysql", "SELECT d.id, (SELECT (SELECT d.amount FROM line_item w LIMIT 1) FROM (SELECT 'amount') d) AS n "
              "FROM claim d"),
    # a niladic word, whose name is not measured
    ("duckdb", "SELECT d.id, (SELECT max(d.current_date) FROM (SELECT current_date FROM line_item) d) AS n FROM claim d"),
    ("sqlite", "SELECT d.id, (SELECT max(d.current_date) FROM (SELECT current_date FROM line_item) d) AS n FROM claim d"),
])
def test_a_name_a_nearer_source_may_give_a_column_of_its_own_is_refused_not_read_past_it(engine, sql):
    # The engine names the nearer `d`'s column itself, by a name this does not tell: it may be the name read, so the
    # name is read past `d` nowhere, and refused. (On an engine whose names are not measured, any such column may be.)
    verdict = decide(sql, FRESH, dialect=engine, target=engine, policy=AccessPolicy(policy_schema=FRESH))
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict
    assert verdict.repairable and "named by the engine itself" in verdict.message, verdict.message


# A projection whose name the engine gives is not measured: the name is read past it nowhere. Each is approved, as
# written, by a guard that reads the name the projection's text suggests, and returns the column the grant leaves
# out, which the engine reads a query out (`(meta).ssn` is DuckDB's name, TRUE is `CAST('t' AS BOOLEAN)`).
UNMEASURED_DUCKDB = [
    "SELECT (SELECT max(ssn) FROM (SELECT (meta).ssn FROM wide) d) AS x FROM claim",
    "SELECT (SELECT max(ssn) FROM (SELECT {'ssn': 'LIT'}.ssn FROM wide) d) AS x FROM claim",
    "SELECT id FROM claim WHERE EXISTS (SELECT 1 FROM (SELECT (meta).ssn FROM wide) d WHERE ssn LIKE '123%')",
    "SELECT (SELECT max(d.ssn) FROM (SELECT (meta).ssn FROM wide) d) AS x FROM claim d",
]


@pytest.mark.parametrize("sql", UNMEASURED_DUCKDB)
def test_a_name_past_a_field_duckdb_names_by_its_text_is_refused(sql):
    con = _duckdb()
    con.execute("CREATE TABLE wide (id INTEGER, meta STRUCT(ssn VARCHAR))")
    con.execute("INSERT INTO wide VALUES (1, {'ssn': 'W1'})")
    rows = con.execute(sql).fetchall()
    assert "other-ssn" in str(rows) or rows == [(1,)], rows  # claim's ssn, as written
    schema = {**FRESH, "wide": {"id", "meta"}}
    for variant in VARIANTS[1:]:
        verdict = _decide(sql, "duckdb", schema, variant)
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, (variant, verdict)


def test_a_name_past_a_boolean_duckdb_names_by_a_cast_is_refused():
    con = _duckdb()
    con.execute('ALTER TABLE claim ADD COLUMN "true" VARCHAR')
    con.execute("UPDATE claim SET \"true\" = 'WITHHELD'")
    sql = 'SELECT (SELECT "true" FROM (SELECT TRUE) d) AS x FROM claim'
    assert ("WITHHELD",) in con.execute(sql).fetchall()
    verdict = decide(sql, {"claim": {"id"}}, dialect="duckdb", target="duckdb",
                     policy=AccessPolicy(policy_schema={"claim": {"id", "ssn", "amount", "true"}}))
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict


@pytest.mark.parametrize("sql", [
    "SELECT (SELECT trim FROM (SELECT trim(label) FROM tag) d LIMIT 1) AS x FROM note",
    "SELECT (SELECT max(trim) FROM (SELECT trim(label) FROM tag) d) AS x FROM note",
    "SELECT id FROM note WHERE EXISTS (SELECT 1 FROM (SELECT trim(label) FROM tag) d WHERE trim LIKE 'WITH%')",
    'SELECT (SELECT max("case") FROM (SELECT CAST(CASE WHEN id > 0 THEN 1 END AS TEXT) FROM tag) d) AS x FROM note',
    'SELECT (SELECT "case" FROM (SELECT CASE WHEN id > 0 THEN \'safe\' ELSE label END FROM tag) d LIMIT 1) AS x FROM note',
    'SELECT (SELECT "case" FROM (SELECT CASE WHEN id > 0 THEN \'safe\' ELSE upper(label) END FROM tag) d LIMIT 1) AS x '
    'FROM note',
])
def test_on_postgresql_a_name_past_a_call_it_names_otherwise_is_refused(pg, sql):
    # PostgreSQL names TRIM `btrim`, a cast of a CASE by its type and a CASE by an ELSE that has a name of its own
    # (`label`, `upper`), so each name reads note's hidden column.
    pg.execute('CREATE TEMPORARY TABLE note (id INTEGER, "trim" TEXT, "case" TEXT)')
    pg.execute("INSERT INTO note VALUES (1, 'WITHHELD', 'WITHHELD')")
    pg.execute("CREATE TEMPORARY TABLE tag (id INTEGER, label TEXT)")
    pg.execute("INSERT INTO tag VALUES (1, ' a ')")
    assert "WITHHELD" in str(pg.execute(sql).fetchall()) or pg.execute(sql).fetchall() == [(1,)]
    schema = {"note": {"id", "trim", "case"}, "tag": {"id", "label"}}
    verdict = decide(sql, {**schema, "note": {"id"}}, dialect="postgres", target="postgres",
                     policy=AccessPolicy(policy_schema=schema))
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict


@pytest.mark.parametrize(("engine", "sql"), [
    ("postgres", "SELECT (SELECT count(*) FROM line_item x WHERE x.qty < max) AS y FROM (SELECT max(qty) FROM line_item) d"),
    ("postgres", "SELECT (SELECT count(*) FROM claim x WHERE x.amount < qty) AS y FROM (SELECT (l.qty) FROM line_item l) d"),
    ("duckdb", "SELECT (SELECT count(*) FROM claim x WHERE x.amount < qty) AS y FROM (SELECT (l.qty) FROM line_item l) d"),
    ("sqlite", "SELECT (SELECT count(*) FROM claim x WHERE x.amount < qty) AS y FROM (SELECT (l.qty) FROM line_item l) d"),
    ("duckdb", "SELECT (SELECT count(*) FROM claim x WHERE x.amount < qty) AS y "
               "FROM (SELECT * FROM (SELECT (l.qty) FROM line_item l) e) d"),
])
def test_a_column_the_engine_names_read_past_a_table_that_may_gain_the_name_is_refused(engine, sql, request):
    # Read from a query around, past a table: should that table come to have a column of the name, the engine reads
    # it there, unchecked. As for an output alias read there, refused.
    con = request.getfixturevalue("pg") if engine == "postgres" else _duckdb() if engine == "duckdb" else _sqlite()
    con.execute(sql).fetchall()
    verdict = decide(sql, FRESH, dialect=engine, target=engine, policy=AccessPolicy(policy_schema=FRESH))
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict
    assert "may be read two ways" in verdict.message, verdict.message


def test_a_bare_name_is_read_past_no_column_the_engine_names_by_a_rule_not_known_here():
    # MySQL's names are not measured: `max(qty)` may be named `amount` for all this tells.
    sql = "SELECT (SELECT count(*) FROM (SELECT max(qty) FROM line_item) x WHERE amount > 1) AS y FROM claim"
    verdict = decide(sql, FRESH, dialect="mysql", target="mysql", policy=AccessPolicy(policy_schema=FRESH))
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict
    assert verdict.repairable and "named by the engine itself" in verdict.message, verdict.message
    assert isinstance(decide(sql, FRESH, dialect="duckdb", target="duckdb", policy=AccessPolicy(policy_schema=FRESH)),
                      Approved)
    # nor past one of a query the walk passes on its way out
    sql = ("SELECT (SELECT (SELECT count(*) FROM line_item w WHERE w.qty < amount) FROM (SELECT max(qty) FROM line_item) x"
           ") AS y FROM claim")
    verdict = decide(sql, FRESH, dialect="mysql", target="mysql", policy=AccessPolicy(policy_schema=FRESH))
    assert isinstance(verdict, Refusal) and "named by the engine itself" in verdict.message, verdict


# An output list the guard cannot enumerate (a COLUMNS pattern over a query, nested, or as a lambda; a `*` with an
# EXCLUDE over a query whose columns cannot be listed): the outer `d` has a column named as DuckDB names TRUE, and the
# nearer `d` may have it, as it does here. As written each reads the nearer `d`'s TRUE.
_TRUE = '"CAST(\'t\' AS BOOLEAN)"'
UNLISTED = [
    f"SELECT (SELECT d.{_TRUE} FROM (SELECT COLUMNS('.*') FROM (SELECT TRUE) x) d) AS y "
    f"FROM (SELECT FALSE AS {_TRUE} FROM t) d",
    f"SELECT (SELECT {_TRUE} FROM (SELECT COLUMNS('.*') FROM (SELECT TRUE) x) d) AS y FROM (SELECT FALSE AS {_TRUE} FROM t) o",
    f"SELECT (SELECT d.{_TRUE} FROM (SELECT COLUMNS('.*') FROM (SELECT COLUMNS('.*') FROM (SELECT TRUE) w) x) d) AS y "
    f"FROM (SELECT FALSE AS {_TRUE} FROM t) d",
    f"SELECT (SELECT d.{_TRUE} FROM (SELECT COLUMNS(c -> c LIKE '%') FROM (SELECT TRUE) x) d) AS y "
    f"FROM (SELECT FALSE AS {_TRUE} FROM t) d",
    f"SELECT (SELECT d.{_TRUE} FROM (SELECT * EXCLUDE (z) FROM (SELECT COLUMNS('.*'), 1 AS z FROM (SELECT TRUE) w) x) d) "
    f"AS y FROM (SELECT FALSE AS {_TRUE} FROM t) d",
    f"SELECT (SELECT {_TRUE} FROM (SELECT * EXCLUDE (z) FROM (SELECT COLUMNS('.*'), 1 AS z FROM (SELECT TRUE) w) x) d) "
    f"AS y FROM (SELECT FALSE AS {_TRUE} FROM t) o",
]


@pytest.mark.parametrize("sql", UNLISTED)
def test_a_name_is_read_past_no_output_list_that_cannot_be_enumerated(sql):
    con = duckdb.connect()
    con.execute("CREATE TABLE t (id INTEGER)")
    con.execute("INSERT INTO t VALUES (1)")
    written = con.execute(sql).fetchall()
    assert written == [(True,)]
    verdict = decide(sql, {"t": {"id"}}, dialect="duckdb", target="duckdb",
                     policy=AccessPolicy(policy_schema={"t": {"id"}}))
    if isinstance(verdict, Approved):
        assert con.execute(verdict.target_sql).fetchall() == written, verdict.target_sql
    else:
        assert verdict.code is RefusalCode.UNKNOWN_COLUMN and verdict.repairable, verdict
        assert "cannot be listed" in verdict.message, verdict.message


# A set operation BY NAME carries every branch's names, `z` from its second branch here, which DuckDB reads in `d`;
# read as the first branch's alone, `d.z` went to the outer `o d`'s column. Each as written reads the union's `z`.
BY_NAME = [
    "SELECT d.id FROM o d WHERE EXISTS (SELECT 1 FROM (SELECT id AS a FROM t UNION ALL BY NAME SELECT w AS z FROM t) d "
    "WHERE d.z = 5)",
    "SELECT d.id FROM o d WHERE EXISTS (WITH d AS (SELECT id AS a FROM t UNION ALL BY NAME SELECT w AS z FROM t) "
    "SELECT 1 FROM d WHERE d.z = 5)",
    "SELECT d.id, (SELECT max(d.z) FROM (SELECT id AS a FROM t UNION ALL BY NAME SELECT w AS z FROM t) d) AS m FROM o d",
    "SELECT d.id FROM o d WHERE EXISTS (SELECT 1 FROM (SELECT id AS a FROM t UNION ALL BY NAME SELECT w AS z FROM t) d "
    "WHERE z = 5)",
    "SELECT d.id FROM o d WHERE EXISTS (SELECT 1 FROM (SELECT id AS a FROM t UNION BY NAME (SELECT id AS a FROM t "
    "UNION ALL BY NAME SELECT w AS z FROM t)) d WHERE d.z = 5)",
]


@pytest.mark.parametrize("sql", BY_NAME)
def test_a_name_is_read_past_no_set_operation_by_name(sql):
    con = duckdb.connect()
    con.execute("CREATE TABLE o (id INTEGER, z INTEGER)")
    con.execute("INSERT INTO o VALUES (1, 5), (2, 6)")
    con.execute("CREATE TABLE t (id INTEGER, w INTEGER)")
    con.execute("INSERT INTO t VALUES (1, 5)")
    schema = {"o": {"id", "z"}, "t": {"id", "w"}}
    written = sorted(con.execute(sql).fetchall())
    verdict = decide(sql, schema, dialect="duckdb", target="duckdb", policy=AccessPolicy(policy_schema=schema))
    if isinstance(verdict, Approved):
        assert sorted(con.execute(verdict.target_sql).fetchall()) == written, verdict.target_sql
    else:
        assert verdict.code is RefusalCode.UNKNOWN_COLUMN and verdict.repairable, verdict
        assert "cannot be listed" in verdict.message, verdict.message


def test_a_set_operation_with_a_branch_by_name_anywhere_is_not_listed():
    # Fail-closed: a BY NAME branch at any depth, its first branch or a later one, leaves the set operation's names
    # unlisted, and no name is read past it (here `d.id`, which `d` lacks and DuckDB reads in `o d`).
    con = duckdb.connect()
    con.execute("CREATE TABLE o (id INTEGER, z INTEGER)")
    con.execute("INSERT INTO o VALUES (1, 5), (2, 6)")
    con.execute("CREATE TABLE t (id INTEGER, w INTEGER)")
    con.execute("INSERT INTO t VALUES (1, 5)")
    schema = {"o": {"id", "z"}, "t": {"id", "w"}}
    for sql in ("SELECT d.id FROM o d WHERE EXISTS (SELECT 1 FROM (SELECT id AS a, w AS z FROM t UNION ALL (SELECT id "
                "AS a FROM t UNION BY NAME SELECT w AS z FROM t)) d WHERE d.id = 1)",
                "SELECT d.id FROM o d WHERE EXISTS (SELECT 1 FROM ((SELECT id AS a FROM t UNION ALL BY NAME SELECT w AS z "
                "FROM t) UNION ALL SELECT 1, 5) d WHERE d.id = 1)"):
        assert con.execute(sql).fetchall() == [(1,)]
        verdict = decide(sql, schema, dialect="duckdb", target="duckdb", policy=AccessPolicy(policy_schema=schema))
        assert isinstance(verdict, Refusal) and "cannot be listed" in verdict.message, (sql, verdict)


def test_a_name_a_set_operation_by_name_shows_in_its_first_branch_is_read_there():
    con = duckdb.connect()
    con.execute("CREATE TABLE o (id INTEGER, z INTEGER)")
    con.execute("INSERT INTO o VALUES (1, 5), (2, 6)")
    con.execute("CREATE TABLE t (id INTEGER, w INTEGER)")
    con.execute("INSERT INTO t VALUES (1, 5)")
    schema = {"o": {"id", "z"}, "t": {"id", "w"}}
    sql = ("SELECT d.id FROM o d WHERE EXISTS (SELECT 1 FROM (SELECT id AS a FROM t UNION ALL BY NAME SELECT w AS z "
           "FROM t) d WHERE d.a = 1)")
    verdict = decide(sql, schema, dialect="duckdb", target="duckdb", policy=AccessPolicy(policy_schema=schema))
    assert isinstance(verdict, Approved), verdict
    assert sorted(con.execute(verdict.target_sql).fetchall()) == sorted(con.execute(sql).fetchall())


def test_the_new_name_is_one_no_identifier_and_no_column_of_the_schema_has():
    # The statement says `mnemiq_alias`, and a table has a column `mnemiq_alias_1`: neither is taken.
    con = _duckdb()
    con.execute("CREATE TABLE other (id INTEGER, mnemiq_alias_1 STRUCT(qty INTEGER))")
    con.execute("INSERT INTO other VALUES (1, {'qty': 99})")
    schema = {**FRESH, "other": {"id", "mnemiq_alias_1"}}
    sql = ("SELECT (SELECT max(d.qty) FROM line_item d) AS mnemiq_alias FROM claim d "
           "WHERE d.id IN (SELECT id FROM other)")
    verdict = decide(sql, schema, dialect="duckdb", target="duckdb")
    assert isinstance(verdict, Approved), verdict
    assert "line_item AS mnemiq_alias_2" in verdict.target_sql, verdict.target_sql
    assert sorted(con.execute(verdict.target_sql).fetchall()) == sorted(con.execute(sql).fetchall())


@pytest.mark.parametrize(("engine", "sql", "renamed"), [
    ("duckdb", 'SELECT (SELECT max("D".qty) FROM line_item "D") AS x FROM claim d', True),
    ("sqlite", 'SELECT (SELECT max("D".qty) FROM line_item "D") AS x FROM claim d', True),
    ("postgres", 'SELECT (SELECT max("D".qty) FROM line_item "D") AS x FROM claim d', False),
    ("oracle", 'SELECT (SELECT MAX("D".QTY) FROM LINE_ITEM "D") AS X FROM CLAIM d', True),
    ("oracle", 'SELECT (SELECT MAX("d".QTY) FROM LINE_ITEM "d") AS X FROM CLAIM d', False),
])
def test_names_are_compared_as_the_engine_resolves_them(engine, sql, renamed):
    # `"D"` and `d` are one name on DuckDB, SQLite and Oracle (which reads an unquoted `d` as `D`), two on PostgreSQL;
    # `"d"` and `d` are two on Oracle.
    schema = ({table.upper(): {name.upper() for name in names} for table, names in FRESH.items()}
              if engine == "oracle" else FRESH)
    verdict = decide(sql, schema, dialect=engine, target=engine, policy=AccessPolicy(policy_schema=schema))
    assert isinstance(verdict, Approved), verdict
    assert ("mnemiq_alias" in verdict.target_sql.lower()) is renamed, verdict.target_sql


def test_a_source_named_by_its_table_s_own_name_takes_an_alias():
    con = _duckdb()
    sql = "SELECT (SELECT max(line_item.qty) FROM line_item WHERE line_item.id > 1) AS x FROM claim line_item"
    verdict = decide(sql, FRESH, dialect="duckdb", target="duckdb")
    assert isinstance(verdict, Approved), verdict
    assert "FROM line_item AS mnemiq_alias WHERE mnemiq_alias.id > 1" in verdict.target_sql, verdict.target_sql
    assert "MAX(mnemiq_alias.qty)" in verdict.target_sql and "FROM claim AS line_item" in verdict.target_sql
    assert sorted(con.execute(verdict.target_sql).fetchall()) == sorted(con.execute(sql).fetchall())


def test_a_source_whose_qualifier_names_it_alone_keeps_its_name():
    # The nearer `d` has names the statement gives, so no column it comes to have takes `d.qty`; and one name in each
    # query alone reads one way.
    for sql in ("SELECT (SELECT max(d.qty) FROM (SELECT id, qty FROM line_item) d) AS x FROM claim d",
                "SELECT (SELECT max(l.qty) FROM line_item l) AS x FROM claim d",
                "SELECT (SELECT max(d.qty) FROM line_item d) AS x FROM claim c"):
        verdict = decide(sql, FRESH, dialect="duckdb", target="duckdb")
        assert isinstance(verdict, Approved) and "mnemiq_alias" not in verdict.target_sql, verdict


def test_a_policy_s_derived_table_over_a_renamed_source_goes_by_its_new_name():
    # A row filter on line_item: its derived table takes the new name, and reads line_item by its pin.
    con = _duckdb()
    policy = AccessPolicy(row_filters={"line_item": "qty > 2"}, denied={("claim", "ssn")}, policy_schema=STALE)
    sql = "SELECT (SELECT max(d.ssn) FROM line_item d) AS x FROM claim d"
    verdict = decide(sql, STALE, dialect="duckdb", target="duckdb", policy=policy)
    assert isinstance(verdict, Approved) and ") AS mnemiq_alias" in verdict.target_sql, verdict
    _never_the_other_source(verdict, lambda text: con.execute(text).fetchall(), duckdb.Error)
    kept = sql.replace("ssn", "qty")
    verdict = decide(kept, FRESH, dialect="duckdb", target="duckdb",
                     policy=AccessPolicy(row_filters={"line_item": "qty > 2"}, policy_schema=FRESH))
    assert isinstance(verdict, Approved), verdict
    assert con.execute(verdict.target_sql).fetchall() == [(7,), (7,)]


def test_in_a_federation_too():
    # Two sources attached to one DuckDB: a name written with its table's catalog and table names is read through the
    # renamed source by its new name alone.
    con = duckdb.connect()
    for catalog in ("pg", "ops"):
        con.execute(f"ATTACH ':memory:' AS {catalog}")
    con.execute("CREATE TABLE ops.claim (id INTEGER, ssn VARCHAR, amount INTEGER)")
    con.execute(f"INSERT INTO ops.claim VALUES (1, '{SSN}', 10)")
    con.execute("CREATE TABLE pg.line_item (id INTEGER, qty INTEGER)")
    con.execute("INSERT INTO pg.line_item VALUES (1, 2)")
    registry = {"pg": "main", "ops": "main"}
    stale = {"ops.claim": {"id", "ssn", "amount"}, "pg.line_item": {"id", "qty", "ssn"}}
    fresh = {"ops.claim": {"id", "ssn", "amount"}, "pg.line_item": {"id", "qty"}}
    for sql in ("SELECT (SELECT d.ssn FROM pg.line_item d WHERE d.id = 1) AS x FROM ops.claim d",
                "SELECT (SELECT line_item.ssn FROM pg.line_item WHERE line_item.id = 1) AS x FROM ops.claim line_item"):
        assert SSN in str(con.execute(sql).fetchall())  # the premise
        verdict = decide(sql, {**stale, "ops.claim": {"id", "amount"}}, dialect="duckdb", target="duckdb",
                         registry=registry, policy=AccessPolicy(policy_schema=stale))
        assert isinstance(verdict, Approved) and "line_item AS mnemiq_alias" in verdict.target_sql, verdict
        _never_the_other_source(verdict, lambda text: con.execute(text).fetchall(), duckdb.Error)
    kept = "SELECT (SELECT pg.line_item.qty FROM pg.line_item WHERE pg.line_item.id = 1) AS x FROM ops.claim line_item"
    verdict = decide(kept, fresh, dialect="duckdb", target="duckdb", registry=registry,
                     policy=AccessPolicy(policy_schema=fresh))
    assert isinstance(verdict, Approved) and "SELECT mnemiq_alias.qty FROM" in verdict.target_sql, verdict
    assert con.execute(verdict.target_sql).fetchall() == con.execute(kept).fetchall()


@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
def test_a_write_s_subquery_reads_its_own_source_or_fails(engine, request):
    con = request.getfixturevalue("pg") if engine == "postgres" else _duckdb()
    temporary = "TEMPORARY " if engine == "postgres" else ""
    con.execute(f"CREATE {temporary}TABLE sink (id INTEGER, note VARCHAR(20))")
    con.execute("INSERT INTO sink VALUES (1, 'n'), (2, 'm')")
    stale = {**STALE, "sink": {"id", "note"}}
    fresh = {**FRESH, "sink": {"id", "note"}}

    def write(sql, schema):
        return decide_write(sql, schema, GrantSet(frozenset(schema), writable=frozenset({"sink"})),
                            policy=AccessPolicy(policy_schema=schema), dialect=engine, target=engine,
                            writes_enabled=True)

    for sql in ("UPDATE sink d SET note = (SELECT max(d.ssn) FROM line_item d) WHERE d.id = 1",
                "DELETE FROM sink d WHERE EXISTS (SELECT 1 FROM line_item d WHERE d.ssn IS NOT NULL)"):
        verdict = write(sql, stale)
        # Renamed apart on DuckDB; PostgreSQL reads `d.ssn` from the nearest `d` alone, and it stays as written.
        assert isinstance(verdict, ApprovedWrite), verdict
        assert ("mnemiq_alias" in verdict.target_sql) == (engine == "duckdb"), verdict.target_sql
        with pytest.raises((duckdb.Error,) if engine == "duckdb" else _pg_error()):
            con.execute(verdict.target_sql)
    sql = "UPDATE sink d SET note = (SELECT CAST(max(d.qty) AS VARCHAR) FROM line_item d) WHERE d.id = 1"
    verdict = write(sql, fresh)
    assert isinstance(verdict, ApprovedWrite), verdict
    con.execute(verdict.target_sql)
    assert sorted(con.execute("SELECT id, note FROM sink").fetchall()) == [(1, "7"), (2, "m")]


@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
def test_a_write_s_own_table_read_past_a_nearer_source_of_its_name_keeps_its_name(engine, request):
    # `d.note` is the written table's, past a nearer `d` with no `note`: the nearer one is renamed apart, so the
    # written table, which its own SET and WHERE read by `d`, is the one `d` names.
    con = request.getfixturevalue("pg") if engine == "postgres" else _duckdb()
    temporary = "TEMPORARY " if engine == "postgres" else ""
    con.execute(f"CREATE {temporary}TABLE sink (id INTEGER, note VARCHAR(20))")
    con.execute("INSERT INTO sink VALUES (1, 'n'), (2, 'm')")
    schema = {**FRESH, "sink": {"id", "note"}}
    sql = ("UPDATE sink d SET note = (SELECT d.note || '!' FROM (SELECT id, qty FROM line_item) d WHERE d.id = 1) "
           "WHERE d.id = 1")
    verdict = decide_write(sql, schema, GrantSet(frozenset(schema), writable=frozenset({"sink"})),
                           policy=AccessPolicy(policy_schema=schema), dialect=engine, target=engine,
                           writes_enabled=True)
    if engine == "postgres":
        # PostgreSQL reads `d.note` from the nearer `d` alone, which has no `note`, and fails the write: refused.
        with pytest.raises(_pg_error()):
            con.execute(sql)
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict
        return
    assert isinstance(verdict, ApprovedWrite), verdict
    assert "UPDATE sink AS d" in verdict.target_sql and ") AS mnemiq_alias WHERE mnemiq_alias.id = 1" \
        in verdict.target_sql, verdict.target_sql
    con.execute(verdict.target_sql)
    assert sorted(con.execute("SELECT id, note FROM sink").fetchall()) == [(1, "n!"), (2, "m")]


def test_a_statement_renamed_apart_that_would_bind_otherwise_is_not_sent(monkeypatch):
    # Were the new name one a source beside the renamed one goes by, a name would bind otherwise: not sent.
    from sqlglot import exp

    import mnemiq.sql.guard as guard

    monkeypatch.setattr(guard, "_fresh_alias", lambda taken, dialect: exp.to_identifier("c"))
    sql = "SELECT (SELECT max(d.qty) FROM line_item d, claim c WHERE c.id = 1) AS x FROM claim d"
    verdict = decide(sql, FRESH, dialect="duckdb", target="duckdb")
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNPRINTABLE_FOR_TARGET, verdict
    assert "renamed apart" in verdict.message, verdict.message


def _bound(sql):
    import sqlglot

    from mnemiq.sql.scope import KnownColumns, column_tables

    schema = KnownColumns(FRESH)
    schema.complete = frozenset(schema)
    tree = sqlglot.parse_one(sql, read="duckdb")
    named, items = set(), {}
    resolved = column_tables(tree, "duckdb", schema, named=named, items=items)
    return tree, schema, resolved, named, items


def test_a_source_is_not_renamed_where_its_query_reads_its_name_otherwise_than_the_binding_placed():
    from sqlglot import exp

    from mnemiq.sql.guard import _renamed_apart

    # DuckDB reads the bare `d` as the derived source's row, which no qualifier carries: refused, nothing renamed.
    sql = "SELECT (SELECT max(d.qty) FROM (SELECT * FROM line_item) d WHERE d IS NOT NULL) AS x FROM claim d"
    tree, schema, resolved, named, items = _bound(sql)
    refusal = _renamed_apart(tree, "duckdb", schema, None, resolved, named, items, [])
    assert isinstance(refusal, Refusal) and refusal.code is RefusalCode.UNKNOWN_COLUMN, refusal
    assert "mnemiq_alias" not in tree.sql(dialect="duckdb")
    # A qualifier of the source's name that the binding placed on no source: refused, nothing renamed.
    sql = "SELECT (SELECT max(d.qty) FROM line_item d WHERE d.id > 0) AS x FROM claim d"
    tree, schema, resolved, named, items = _bound(sql)
    unplaced = next(column for column in tree.find_all(exp.Column) if column.sql() == "d.id")
    del items[id(unplaced)]
    refusal = _renamed_apart(tree, "duckdb", schema, None, resolved, named, items, [])
    assert isinstance(refusal, Refusal) and refusal.code is RefusalCode.UNKNOWN_COLUMN, refusal
    assert "mnemiq_alias" not in tree.sql(dialect="duckdb")
    # A qualifier read from an item this cannot name: refused.
    sql = "SELECT (SELECT max(d.qty) FROM line_item d) AS x FROM claim d"
    tree, schema, resolved, named, items = _bound(sql)
    read = next(column for column in tree.find_all(exp.Column) if column.sql() == "d.qty")
    items[id(read)] = (items[id(read)][0], "no such item", items[id(read)][2])
    refusal = _renamed_apart(tree, "duckdb", schema, None, resolved, named, items, [])
    assert isinstance(refusal, Refusal) and refusal.code is RefusalCode.UNKNOWN_COLUMN, refusal


def test_the_ci_job_with_a_postgresql_server_runs_this_module():
    from pathlib import Path

    workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "postgres-keys.yml"
    runs = [line.split() for line in workflow.read_text().splitlines() if line.lstrip().startswith("- run:")]
    step = [words for words in runs if "pytest" in words and "tests/test_pg_declared_keys.py" in words]
    assert len(step) == 1 and f"tests/{Path(__file__).name}" in step[0], step

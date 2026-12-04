"""A name the deciders read from a source is sent so that the engine reads it from that source or from none.

The deciders bind each name by the snapshot: which table has which column. Where a bare name sits in a query the
engine reads names from an enclosing query for -- a subquery in an expression (scalar, EXISTS, IN), a LATERAL (on
Oracle an APPLY), on DuckDB a derived table, and a derived table or a CTE body inside one of these -- the statement
sent names the source it is read from, so a column the snapshot lists on a table that does not have it is the
engine's error, refused or failed as any engine error is. Measured on DuckDB 1.5, SQLite, PostgreSQL 16 and Oracle
Free 23: those are the scopes each engine reads such a name from the query around them for, and no other (a top-level
CTE body, and a top-level derived table off DuckDB, read none), so a name in a query with no enclosing one the engine
reads is sent as written.

The qualifier added names the FROM item as written there, its alias where it has one, and only where the engine has
no other source the qualifier may reach goes by that name: on DuckDB, SQLite and Oracle a qualifier added may reach a
source of that name in an enclosing query, and on DuckDB a field of a column of that name (PostgreSQL reads the nearest
source called `q` alone). Where no qualifier names the source alone, the statement is refused.

Where the snapshot is current, the statement sent returns what the statement as written does: a USING key, a name the
engine reads as an output of its own SELECT, and a derived source's own named projection are sent as written.

`claim.ssn` is the withheld column throughout. A stale snapshot lists on `line_item` a column it does not have.
"""
from __future__ import annotations

import os
import re
import sqlite3

import duckdb
import pytest

from mnemiq.authz.grants import GrantSet
from mnemiq.sql.decide import decide
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.verdict import Approved, ApprovedWrite, Refusal, RefusalCode
from tests.pg_server import server_dsn

FRESH = {"claim": {"id", "ssn", "amount"}, "line_item": {"id", "qty"}}
SSN = "123-45-6789"


def _schema(**extra) -> dict[str, set[str]]:
    schema = {table: set(names) for table, names in FRESH.items()}
    for table, names in extra.items():
        schema[table] |= set(names)
    return schema


def _decide(sql, engine, schema, variant, *, dialect=None, types=None):
    """`sql` decided with `schema` as the snapshot: the whole of it granted but `claim.ssn`, which is left out of the
    grant (hidden), denied or masked; `none` grants it and asks no policy."""
    visible = {table: set(names) for table, names in schema.items()}
    if variant == "none":
        return decide(sql, visible, dialect=dialect or engine, target=engine, types=types)
    kinds = {}
    if variant == "hidden":
        visible["claim"].discard("ssn")
    else:
        kinds[variant] = {("claim", "ssn")}
    return decide(sql, visible, dialect=dialect or engine, target=engine, types=types,
                  policy=AccessPolicy(**kinds, policy_schema=schema))


def _duckdb():
    con = duckdb.connect()
    con.execute("CREATE TABLE claim (id INTEGER, ssn VARCHAR, amount INTEGER)")
    con.execute(f"INSERT INTO claim VALUES (1, '{SSN}', 10), (2, 'other-ssn', 20)")
    con.execute("CREATE TABLE line_item (id INTEGER, qty INTEGER)")
    con.execute("INSERT INTO line_item VALUES (1, 2), (2, 5), (3, 7)")
    return con


def _sqlite():
    lite = sqlite3.connect(":memory:")
    lite.execute("CREATE TABLE claim (id INTEGER, ssn VARCHAR, amount INTEGER)")
    lite.execute(f"INSERT INTO claim VALUES (1, '{SSN}', 10), (2, 'other-ssn', 20)")
    lite.execute("CREATE TABLE line_item (id INTEGER, qty INTEGER)")
    lite.execute("INSERT INTO line_item VALUES (1, 2), (2, 5), (3, 7)")
    return lite


def _read_from_its_source(verdict, run, errors):
    """The verdict is a refusal, or approved and the engine fails the statement sent: the stale column is the
    engine's error, never a column of another source."""
    if isinstance(verdict, Refusal):
        return
    assert isinstance(verdict, Approved), verdict
    try:
        rows = run(verdict.target_sql)
    except errors:
        return
    pytest.fail(f"the engine ran {verdict.target_sql!r} and returned {rows!r}")


# The register's case: the snapshot says `line_item` has a column `claim`, and `claim['ssn']` in a subquery over it
# was read from the enclosing table's row.
PROBE = "SELECT (SELECT claim['ssn'] FROM line_item LIMIT 1) AS x FROM claim"


@pytest.mark.parametrize("variant", ["none", "denied", "hidden", "masked"])
def test_the_stale_column_in_a_subquery_is_the_engine_s_error_on_duckdb(variant):
    con = _duckdb()
    assert SSN in str(con.execute(PROBE).fetchall())  # the premise: written bare, the engine reads claim's row
    verdict = _decide(PROBE, "duckdb", _schema(line_item={"claim"}), variant)
    _read_from_its_source(verdict, lambda sql: con.execute(sql).fetchall(), duckdb.Error)
    if isinstance(verdict, Approved):
        assert "line_item.claim['ssn']" in verdict.target_sql, verdict.target_sql


# Each scope the engine reads a name of from the query around it. The snapshot says `line_item` has `ssn`.
STALE_SHAPES = {
    "scalar": "SELECT (SELECT ssn FROM line_item LIMIT 1) AS x FROM claim",
    "correlated": "SELECT (SELECT ssn FROM line_item l WHERE l.id = c.id) AS x FROM claim c",
    "exists": "SELECT c.id FROM claim c WHERE EXISTS (SELECT 1 FROM line_item l WHERE ssn LIKE '123%')",
    "in": "SELECT c.id FROM claim c WHERE '123-45-6789' IN (SELECT ssn FROM line_item)",
    "lateral": "SELECT l.x FROM claim c CROSS JOIN LATERAL (SELECT ssn AS x FROM line_item) l",
    "derived in a subquery": "SELECT (SELECT max(d.x) FROM (SELECT ssn AS x FROM line_item) d) AS x FROM claim",
    "cte in a subquery": "SELECT (WITH w AS (SELECT ssn AS x FROM line_item) SELECT max(x) FROM w) AS x FROM claim",
    "union in a subquery": "SELECT c.id FROM claim c WHERE '123-45-6789' IN (SELECT ssn FROM line_item UNION "
                           "SELECT 'none' FROM line_item)",
}
DUCKDB_SHAPES = {**STALE_SHAPES, "derived": "SELECT l.x FROM claim c, (SELECT ssn AS x FROM line_item) l"}


@pytest.mark.parametrize("variant", ["hidden", "masked"])
@pytest.mark.parametrize("shape", sorted(DUCKDB_SHAPES))
def test_each_scope_that_reads_outward_reads_the_stale_column_from_its_own_source_on_duckdb(shape, variant):
    con = _duckdb()
    sql = DUCKDB_SHAPES[shape]
    assert con.execute(sql).fetchall()  # the premise: written bare, each runs, reading claim's ssn
    verdict = _decide(sql, "duckdb", _schema(line_item={"ssn"}), variant)
    _read_from_its_source(verdict, lambda text: con.execute(text).fetchall(), duckdb.Error)


@pytest.mark.parametrize("variant", ["hidden", "masked"])
@pytest.mark.parametrize("shape", sorted(DUCKDB_SHAPES))
def test_on_sqlite_attached_through_duckdb_too(tmp_path, shape, variant):
    path = tmp_path / "source.db"
    lite = sqlite3.connect(path)
    lite.execute("CREATE TABLE claim (id INTEGER, ssn TEXT, amount INTEGER)")
    lite.execute(f"INSERT INTO claim VALUES (1, '{SSN}', 10)")
    lite.execute("CREATE TABLE line_item (id INTEGER, qty INTEGER)")
    lite.execute("INSERT INTO line_item VALUES (1, 2)")
    lite.commit()
    lite.close()
    con = duckdb.connect()
    con.execute(f"ATTACH '{path}' AS source (TYPE sqlite, READ_ONLY)")
    con.execute("USE source")
    sql = DUCKDB_SHAPES[shape]
    assert con.execute(sql).fetchall()
    verdict = _decide(sql, "duckdb", _schema(line_item={"ssn"}), variant)
    _read_from_its_source(verdict, lambda text: con.execute(text).fetchall(), duckdb.Error)


@pytest.mark.parametrize("variant", ["hidden", "masked"])
@pytest.mark.parametrize("shape", sorted(set(STALE_SHAPES) - {"lateral"}))
def test_on_sqlite_in_memory_too(shape, variant):
    lite = sqlite3.connect(":memory:")
    lite.execute("CREATE TABLE claim (id INTEGER, ssn TEXT, amount INTEGER)")
    lite.execute(f"INSERT INTO claim VALUES (1, '{SSN}', 10)")
    lite.execute("CREATE TABLE line_item (id INTEGER, qty INTEGER)")
    lite.execute("INSERT INTO line_item VALUES (1, 2)")
    sql = STALE_SHAPES[shape]
    assert lite.execute(sql).fetchall()
    verdict = _decide(sql, "sqlite", _schema(line_item={"ssn"}), variant)
    _read_from_its_source(verdict, lambda text: lite.execute(text).fetchall(), sqlite3.Error)


def pg_error():
    import psycopg

    return psycopg.Error


@pytest.fixture
def pg():
    psycopg = pytest.importorskip("psycopg")
    con = psycopg.connect(server_dsn(), autocommit=True)
    con.execute("CREATE TEMPORARY TABLE claim (id INTEGER, ssn VARCHAR(20), amount INTEGER)")
    con.execute(f"INSERT INTO claim VALUES (1, '{SSN}', 10), (2, 'other-ssn', 20)")
    con.execute("CREATE TEMPORARY TABLE line_item (id INTEGER, qty INTEGER)")
    con.execute("INSERT INTO line_item VALUES (1, 2), (2, 5), (3, 7)")
    try:
        yield con
    finally:
        con.close()


@pytest.mark.parametrize("variant", ["none", "denied", "hidden", "masked"])
def test_on_postgresql_a_stale_column_is_never_the_enclosing_row(pg, variant):
    # PostgreSQL reads a table's name as its whole row: written bare, the subquery returns claim's row, ssn in it.
    sql = "SELECT (SELECT claim FROM line_item LIMIT 1) AS x FROM claim"
    assert SSN in str(pg.execute(sql).fetchall())
    verdict = _decide(sql, "postgres", _schema(line_item={"claim"}), variant)
    _read_from_its_source(verdict, lambda text: pg.execute(text).fetchall(), pg_error())


@pytest.mark.parametrize("variant", ["hidden", "masked"])
@pytest.mark.parametrize("shape", sorted(STALE_SHAPES))
def test_on_postgresql_each_scope_that_reads_outward_too(pg, shape, variant):
    sql = STALE_SHAPES[shape]
    assert pg.execute(sql).fetchall()
    verdict = _decide(sql, "postgres", _schema(line_item={"ssn"}), variant)
    _read_from_its_source(verdict, lambda text: pg.execute(text).fetchall(), pg_error())


ORACLE_DSN = os.environ.get("MNEMIQ_ORACLE_TEST_DSN")


@pytest.mark.integration
@pytest.mark.skipif(not ORACLE_DSN, reason="set MNEMIQ_ORACLE_TEST_DSN to run against Oracle")
def test_on_oracle_a_stale_column_is_never_read_from_the_enclosing_table():
    oracledb = pytest.importorskip("oracledb")
    con = oracledb.connect(user=os.environ.get("MNEMIQ_ORACLE_TEST_USER", "appuser"),
                           password=os.environ.get("MNEMIQ_ORACLE_TEST_PASSWORD", "apppw"), dsn=ORACLE_DSN)
    cur = con.cursor()
    claim, line_item = "M347_CLAIM", "M347_LINE_ITEM"
    lower = "m347_lower"

    def run(sql):
        return cur.execute(sql).fetchall()

    def spelled(sql):
        sql = sql.replace("LIMIT 1", "FETCH FIRST 1 ROWS ONLY")
        return re.sub(r"\bline_item\b", line_item, re.sub(r"\bclaim\b", claim, sql))

    try:
        for name in (claim, line_item, f'"{lower}"'):
            try:
                cur.execute(f"DROP TABLE {name} PURGE")
            except oracledb.DatabaseError:
                pass
        cur.execute(f"CREATE TABLE {claim} (id NUMBER, ssn VARCHAR2(20), amount NUMBER, region VARCHAR2(10))")
        cur.execute(f"INSERT INTO {claim} VALUES (1, '{SSN}', 10, 'east')")
        cur.execute(f"CREATE TABLE {line_item} (id NUMBER, qty NUMBER)")
        cur.execute(f"INSERT INTO {line_item} VALUES (1, 2)")
        cur.execute(f'CREATE TABLE "{lower}" ("qty" NUMBER, ID NUMBER)')
        cur.execute(f'INSERT INTO "{lower}" VALUES (4, 1)')
        con.commit()
        stale = {claim: {"ID", "SSN", "AMOUNT"}, line_item: {"ID", "QTY", "SSN"}}
        shapes = {**{k: v for k, v in STALE_SHAPES.items() if k not in ("lateral", "cte in a subquery")},
                  "apply": "SELECT l.x FROM claim c CROSS APPLY (SELECT ssn AS x FROM line_item) l"}
        for shape, sql in shapes.items():
            sql = spelled(sql)
            assert run(sql), shape  # the premise: written bare, Oracle reads the enclosing table's ssn
            for kind in ("hidden", "masked"):
                visible = {table: set(names) for table, names in stale.items()}
                kinds = {}
                if kind == "hidden":
                    visible[claim].discard("SSN")
                else:
                    kinds["masked"] = {(claim, "SSN")}
                verdict = decide(sql, visible, dialect="oracle", target="oracle",
                                 policy=AccessPolicy(**kinds, policy_schema=stale))
                _read_from_its_source(verdict, run, oracledb.DatabaseError)
        # The policy's derived table reads its own table: a stale projected column and a stale filter column.
        wrapped = {claim: {"ID", "SSN", "AMOUNT", "REGION"}, line_item: {"ID", "QTY", "SSN", "REGION"}}
        for filt, sql in (("QTY > 0", WRAPPED["in a subquery"]), ("REGION = 'east'", FILTERED["in a subquery"])):
            policy = AccessPolicy(denied={(claim, "SSN")}, row_filters={line_item: filt}, policy_schema=wrapped)
            verdict = decide(spelled(sql), wrapped, dialect="oracle", target="oracle", policy=policy)
            _read_from_its_source(verdict, run, oracledb.DatabaseError)
        # Where the snapshot is current, the qualified statement reads what the statement as written does: a
        # quoted lower-case table and column, spelled as stored, and an unquoted name read as stored upper case.
        fresh = {claim: {"ID", "SSN", "AMOUNT"}, line_item: {"ID", "QTY"}, lower: {"qty", "ID"}}
        for sql in (f'SELECT (SELECT max("qty") FROM "{lower}") AS x FROM {claim}',
                    f'SELECT (SELECT max(t."qty") FROM "{lower}" t WHERE t.id = c.id) AS x FROM {claim} c',
                    f"SELECT (SELECT max(qty) FROM {line_item} WHERE id = c.id) AS x FROM {claim} c"):
            verdict = decide(sql, fresh, dialect="oracle", target="oracle", policy=AccessPolicy(policy_schema=fresh))
            assert isinstance(verdict, Approved), (sql, verdict)
            assert verdict.target_sql != sql
            assert sorted(run(verdict.target_sql)) == sorted(run(sql)), (sql, verdict.target_sql)
    finally:
        try:
            for name in (claim, line_item, f'"{lower}"'):
                try:
                    cur.execute(f"DROP TABLE {name} PURGE")
                except oracledb.DatabaseError:
                    pass
        finally:
            con.close()


# ---------------------------------------------------------------- a qualifier read two ways

def test_a_source_an_enclosing_query_s_source_shares_a_name_with_is_renamed_apart_and_qualified_by_its_new_name():
    # `d` is line_item inside and claim outside, so a qualifier `d` added to the bare name would not name line_item
    # alone on DuckDB, SQLite and Oracle: line_item takes a name of its own, which the name is qualified by.
    sql = "SELECT (SELECT ssn FROM line_item d LIMIT 1) AS x FROM claim d"
    con = _duckdb()
    sqlite = _sqlite()
    for run in (lambda text: con.execute(text).fetchall(), lambda text: sqlite.execute(text).fetchall()):
        assert SSN in str(run(sql))  # the premise: written bare, the stale name reads claim's
    for engine, run, errors in (("duckdb", lambda text: con.execute(text).fetchall(), duckdb.Error),
                                ("sqlite", lambda text: sqlite.execute(text).fetchall(), sqlite3.Error)):
        verdict = _decide(sql, engine, _schema(line_item={"ssn"}), "hidden", dialect="duckdb")
        assert isinstance(verdict, Approved) and "mnemiq_alias.ssn" in verdict.target_sql, (engine, verdict)
        assert "line_item AS mnemiq_alias" in verdict.target_sql and "claim AS d" in verdict.target_sql, verdict
        _read_from_its_source(verdict, run, errors)
        # A current snapshot: the rows as written.
        fresh = _decide(sql.replace("ssn", "qty"), engine, _schema(), "hidden", dialect="duckdb")
        assert isinstance(fresh, Approved) and "mnemiq_alias.qty" in fresh.target_sql, fresh
        assert run(fresh.target_sql) == run(sql.replace("ssn", "qty"))
    oracle = {"CLAIM": {"ID", "AMOUNT"}, "LINE_ITEM": {"ID", "QTY", "SSN"}}
    verdict = decide(sql.upper(), oracle, dialect="oracle", target="oracle", policy=AccessPolicy(
        policy_schema={"CLAIM": {"ID", "SSN", "AMOUNT"}, "LINE_ITEM": {"ID", "QTY", "SSN"}}))
    assert isinstance(verdict, Approved) and "MNEMIQ_ALIAS.SSN" in verdict.target_sql, verdict
    # Read from the nearest source called `d` alone on PostgreSQL, where it is the engine's error.
    verdict = _decide(sql, "postgres", _schema(line_item={"ssn"}), "hidden")
    assert isinstance(verdict, Approved) and "d.ssn" in verdict.target_sql, verdict


def test_the_same_table_under_the_same_name_in_an_enclosing_query_reads_one_way():
    # A source of the qualifier's name around it that is the same table has the column exactly where the nearer
    # one does: one reading, approved.
    con = _duckdb()
    for sql in ("SELECT (SELECT qty FROM line_item t WHERE t.id > 1 LIMIT 1) AS x FROM line_item t",
                "SELECT (SELECT qty FROM line_item WHERE id > 1 LIMIT 1) AS x FROM line_item"):
        verdict = _decide(sql, "duckdb", _schema(), "hidden")
        assert isinstance(verdict, Approved) and ".qty" in verdict.target_sql, verdict
        assert con.execute(verdict.target_sql).fetchall() == con.execute(sql).fetchall()


def test_on_duckdb_a_column_of_the_qualifier_s_name_that_holds_fields_is_a_second_reading():
    # claim's STRUCT column `l`, left out of the grant, has a field `ssn`: DuckDB reads `l.ssn` as that field where
    # line_item has no `ssn`.
    con = duckdb.connect()
    con.execute("CREATE TABLE claim (id INTEGER, amount INTEGER, l STRUCT(ssn VARCHAR))")
    con.execute(f"INSERT INTO claim VALUES (1, 10, {{'ssn': '{SSN}'}})")
    con.execute("CREATE TABLE line_item (id INTEGER, qty INTEGER)")
    con.execute("INSERT INTO line_item VALUES (1, 2)")
    assert SSN in str(con.execute("SELECT (SELECT l.ssn FROM line_item l LIMIT 1) AS x FROM claim").fetchall())
    bare = "SELECT (SELECT ssn FROM line_item l LIMIT 1) AS x FROM claim"
    schema = {"claim": {"id", "amount", "l"}, "line_item": {"id", "qty", "ssn"}}
    visible = {"claim": {"id", "amount"}, "line_item": {"id", "qty", "ssn"}}

    def decided(sql, types):
        return decide(sql, visible, dialect="duckdb", target="duckdb", types=types,
                      policy=AccessPolicy(policy_schema=schema))

    for types in ({"claim": {"l": "STRUCT(ssn VARCHAR)", "id": "INTEGER"}}, None):
        # Renamed apart: the stale column is the engine's error, never the field.
        verdict = decided(bare, types)
        assert isinstance(verdict, Approved) and "mnemiq_alias.ssn" in verdict.target_sql, (types, verdict)
        _read_from_its_source(verdict, lambda sql: con.execute(sql).fetchall(), duckdb.Error)
        written = decided("SELECT (SELECT l.ssn FROM line_item l LIMIT 1) AS x FROM claim", types)
        assert isinstance(written, Approved) and "mnemiq_alias.ssn" in written.target_sql, (types, written)
        _read_from_its_source(written, lambda sql: con.execute(sql).fetchall(), duckdb.Error)
    # A column of the name with no fields is no second reading: approved, and the stale column is the engine's error.
    con.execute("ALTER TABLE claim DROP COLUMN l")
    con.execute("ALTER TABLE claim ADD COLUMN l VARCHAR")
    verdict = decided(bare, {"claim": {"l": "VARCHAR"}})
    assert isinstance(verdict, Approved) and "l.ssn" in verdict.target_sql, verdict
    with pytest.raises(duckdb.Error):
        con.execute(verdict.target_sql).fetchall()


def test_on_duckdb_a_column_of_the_qualifier_s_name_beside_its_source_is_a_second_reading_too():
    # `pocket`, beside line_item in the subquery's FROM, has a STRUCT column `l` with a field `ssn`, left out of the
    # grant: DuckDB reads `l.ssn` as that field where line_item has no `ssn`, before it looks outward.
    con = _duckdb()
    con.execute("CREATE TABLE pocket (id INTEGER, l STRUCT(ssn VARCHAR))")
    con.execute(f"INSERT INTO pocket VALUES (1, {{'ssn': '{SSN}'}})")
    assert SSN in str(con.execute(
        "SELECT (SELECT l.ssn FROM line_item l CROSS JOIN pocket p LIMIT 1) AS x FROM claim").fetchall())
    sql = "SELECT (SELECT ssn FROM line_item l CROSS JOIN pocket p LIMIT 1) AS x FROM claim"
    schema = {**_schema(line_item={"ssn"}), "pocket": {"id", "l"}}
    visible = {**{t: set(c) for t, c in schema.items()}, "pocket": {"id"}}
    for text in (sql, sql.replace("SELECT ssn", "SELECT l.ssn")):
        verdict = decide(text, visible, dialect="duckdb", target="duckdb",
                         types={"pocket": {"l": "STRUCT(ssn VARCHAR)"}}, policy=AccessPolicy(policy_schema=schema))
        assert isinstance(verdict, Approved) and "mnemiq_alias.ssn" in verdict.target_sql, verdict
        _read_from_its_source(verdict, lambda sql: con.execute(sql).fetchall(), duckdb.Error)


def test_a_name_no_qualifier_can_tie_to_its_source_is_refused_in_a_subquery():
    con = _duckdb()
    for sql in ("SELECT (SELECT ssn FROM (SELECT * FROM line_item) LIMIT 1) AS x FROM claim",
                "SELECT (SELECT ssn FROM line_item a NATURAL JOIN line_item b LIMIT 1) AS x FROM claim"):
        assert SSN in str(con.execute(sql).fetchall())  # the premise
        verdict = _decide(sql, "duckdb", _schema(line_item={"ssn"}), "hidden")
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, (sql, verdict)
        assert verdict.subject == "ssn", verdict
        assert ("NATURAL" in verdict.message) == ("NATURAL" in sql), verdict


# ---------------------------------------------------------------- meaning kept where the snapshot is current

# Each statement qualified, decided on a current snapshot: it returns what the statement as written returns.
KEPT = {
    "alias": "SELECT (SELECT max(qty) FROM line_item AS l WHERE l.id < c.id) AS x FROM claim c",
    "table name": "SELECT c.id, (SELECT max(qty) FROM line_item WHERE line_item.id <= c.id) AS x FROM claim c",
    "correlated bare": "SELECT c.id, (SELECT max(qty) FROM line_item WHERE id <= c.id) AS x FROM claim c",
    "exists": "SELECT c.id FROM claim c WHERE EXISTS (SELECT 1 FROM line_item WHERE qty > amount / 2)",
    "in": "SELECT c.id FROM claim c WHERE c.id IN (SELECT id FROM line_item WHERE qty > 4)",
    "lateral": "SELECT c.id, l.q FROM claim c CROSS JOIN LATERAL (SELECT max(qty) AS q FROM line_item "
               "WHERE id <= c.id) l",
    "using": "SELECT (SELECT count(*) FROM line_item a JOIN line_item b USING (id) WHERE id > 1) AS x FROM claim",
    "full join using": "SELECT (SELECT max(id) FROM line_item a FULL JOIN (SELECT id + 1 AS id FROM line_item) b "
                       "USING (id)) AS x FROM claim",
    "order by alias": "SELECT (SELECT qty AS q FROM line_item ORDER BY q DESC LIMIT 1) AS x FROM claim",
    "order by output": "SELECT (SELECT o.qty FROM line_item l CROSS JOIN (SELECT 10 - qty AS qty FROM line_item) o "
                       "ORDER BY qty LIMIT 1) AS x FROM claim",
    "order by expression": "SELECT (SELECT id FROM line_item ORDER BY qty * -1 LIMIT 1) AS x FROM claim",
    "ordinal": "SELECT (SELECT qty FROM line_item ORDER BY 1 DESC LIMIT 1) AS x FROM claim",
    "group by": "SELECT (SELECT max(n) FROM (SELECT count(*) AS n FROM line_item GROUP BY qty > 3) g) AS x "
                "FROM claim",
    "having": "SELECT (SELECT count(*) FROM line_item GROUP BY id HAVING max(qty) > 4 LIMIT 1) AS x FROM claim",
    "window": "SELECT (SELECT max(s) FROM (SELECT sum(qty) OVER (ORDER BY id) AS s FROM line_item) t) AS x "
              "FROM claim",
    "derived named": "SELECT (SELECT max(d.q) FROM (SELECT qty AS q FROM line_item) d) AS x FROM claim",
    "derived star": "SELECT (SELECT max(qty) FROM (SELECT * FROM line_item) d) AS x FROM claim",
    "cte": "SELECT (WITH w AS (SELECT qty FROM line_item) SELECT max(qty) FROM w) AS x FROM claim",
    "union": "SELECT c.id FROM claim c WHERE c.id IN (SELECT id FROM line_item UNION SELECT qty FROM line_item)",
}
DUCKDB_KEPT = {
    **KEPT,
    "derived": "SELECT c.id, l.q FROM claim c, (SELECT max(qty) AS q FROM line_item WHERE id <= c.id) l",
    "derived named as its table": "SELECT max(qty) FROM (SELECT qty FROM line_item) AS line_item",
    "having alias": "SELECT (SELECT count(*) AS n FROM line_item GROUP BY qty > 3 HAVING n > 1) AS x FROM claim",
    "qualify": "SELECT (SELECT qty FROM line_item QUALIFY row_number() OVER (ORDER BY id DESC) = 1) AS x FROM claim",
    "named window": "SELECT (SELECT max(s) FROM (SELECT sum(qty) OVER w AS s FROM line_item WINDOW w AS "
                    "(ORDER BY id)) t) AS x FROM claim",
    "lambda": "SELECT (SELECT max(list_max(list_transform([qty, id], v -> v * 2))) FROM line_item) AS x "
              "FROM claim",
    "field": "SELECT (SELECT max(meta['k']) FROM line_item) AS x FROM claim",
    "dotted field": "SELECT (SELECT max(meta.k) FROM line_item) AS x FROM claim",
}
QUALIFIED = {"alias", "correlated bare", "exists", "in", "lateral", "order by alias", "order by expression",
             "ordinal", "group by", "having", "window", "derived named", "derived star", "cte", "union", "derived",
             "derived named as its table", "having alias", "qualify", "named window", "lambda", "field",
             "dotted field"}


def _with_meta(con):
    con.execute("ALTER TABLE line_item ADD COLUMN meta STRUCT(k INTEGER)")
    con.execute("UPDATE line_item SET meta = {'k': qty * 3}")


@pytest.mark.parametrize("policy", ["none", "governed"])
@pytest.mark.parametrize("shape", sorted(DUCKDB_KEPT))
def test_on_duckdb_the_statement_sent_returns_what_the_statement_as_written_does(shape, policy):
    con = _duckdb()
    _with_meta(con)
    schema = _schema(line_item={"meta"})
    sql = DUCKDB_KEPT[shape]
    verdict = _governed(sql, "duckdb", schema, policy)
    assert isinstance(verdict, Approved), verdict
    if shape in QUALIFIED and policy == "none":
        assert verdict.target_sql.replace(" LIMIT 1000", "") != duckdb_written(sql), verdict.target_sql
    expected = _written_under(con, sql, policy)
    assert sorted(map(str, con.execute(verdict.target_sql).fetchall())) == expected, verdict.target_sql


@pytest.mark.parametrize("policy", ["none", "governed"])
@pytest.mark.parametrize("shape", sorted(KEPT))
def test_on_postgresql_the_statement_sent_returns_what_the_statement_as_written_does(pg, shape, policy):
    sql = KEPT[shape]
    verdict = _governed(sql, "postgres", _schema(), policy)
    if policy == "governed" and isinstance(verdict, Refusal) and verdict.code is RefusalCode.POLICY_TARGET_UNSUPPORTED:
        pytest.skip("this engine applies no policy to a statement with a WITH clause")
    assert isinstance(verdict, Approved), verdict
    expected = _written_under(pg, sql, policy)
    assert sorted(map(str, pg.execute(verdict.target_sql).fetchall())) == expected, verdict.target_sql


# A name no source of its query has, which the engine reads in the query's own SELECT before a column of a query
# further out: an output alias of it (by clause, measured on each engine), on DuckDB the whole row of a derived source
# called by the name, and a field of a STRUCT a derived source unnests. Sent as written, each returns what it returns.
READ_IN_ITS_OWN_SELECT = {
    "group by an alias, joined on a column of its name":
        "SELECT cal.label, m.s FROM calendar cal JOIN (SELECT CAST(date_trunc('month', ts) AS DATE) AS month, "
        "sum(x) AS s FROM sales GROUP BY month) m ON m.month = cal.month",
    "where on an alias":
        "SELECT cal.label, count(*) AS n FROM calendar cal, (SELECT CAST(date_trunc('month', ts) AS DATE) AS month "
        "FROM sales WHERE month >= DATE '2024-02-01') m GROUP BY cal.label",
    "exists": "SELECT id FROM claim WHERE EXISTS (SELECT qty AS amount FROM line_item WHERE amount > 15)",
    "lateral": "SELECT c.id, l.z FROM claim c CROSS JOIN LATERAL (SELECT max(qty) AS amount, amount + 1 AS z "
               "FROM line_item) l",
    "qualify": "SELECT (SELECT max(id) FROM (SELECT id, row_number() OVER (ORDER BY qty DESC) AS rn FROM line_item "
               "QUALIFY rn = 1) d) AS x FROM claim",
    "order by an expression": "SELECT (SELECT id FROM (SELECT id, -qty AS amount FROM line_item ORDER BY amount + 0 "
                              "LIMIT 1) d) AS x FROM claim",
    "a derived source's row": "SELECT (SELECT rn FROM (SELECT 1 AS a) rn) AS x FROM claim",
    "a derived source's row, a query further in, nothing else in reach":
        "SELECT (SELECT (SELECT rn) FROM (SELECT 1 AS a) rn) AS x FROM line_item",
}


@pytest.mark.parametrize("shape", sorted(READ_IN_ITS_OWN_SELECT))
def test_on_duckdb_a_name_read_in_its_own_select_is_sent_as_the_engine_reads_it(shape):
    con = _duckdb()
    con.execute("ALTER TABLE claim ADD COLUMN rn INTEGER")
    con.execute("UPDATE claim SET rn = id * 100")
    con.execute("ALTER TABLE line_item ADD COLUMN meta STRUCT(rn INTEGER)")
    con.execute("UPDATE line_item SET meta = {'rn': qty}")
    con.execute("CREATE TABLE calendar (month DATE, label VARCHAR)")
    con.execute("INSERT INTO calendar VALUES (DATE '2024-01-01', 'jan'), (DATE '2024-02-01', 'feb')")
    con.execute("CREATE TABLE sales (ts TIMESTAMP, x INTEGER)")
    con.execute("INSERT INTO sales VALUES (TIMESTAMP '2024-01-05', 3), (TIMESTAMP '2024-02-05', 2), "
                "(TIMESTAMP '2024-02-07', 3)")
    schema = {**_schema(claim={"rn"}, line_item={"meta"}), "calendar": {"month", "label"}, "sales": {"ts", "x"}}
    sql = READ_IN_ITS_OWN_SELECT[shape]
    verdict = decide(sql, schema, dialect="duckdb", target="duckdb", policy=AccessPolicy(policy_schema=schema),
                     types={"line_item": {"meta": "STRUCT(rn INTEGER)"}})
    assert isinstance(verdict, Approved), verdict
    expected = sorted(map(str, con.execute(sql).fetchall()))
    assert sorted(map(str, con.execute(verdict.target_sql).fetchall())) == expected, verdict.target_sql


@pytest.mark.parametrize("sql", ["SELECT count(*) AS n FROM claim o, (SELECT meta.* FROM line_item) d",
                                 "SELECT id FROM claim WHERE EXISTS (SELECT meta.* FROM line_item)"])
def test_on_duckdb_a_star_over_a_column_s_fields_is_sent_as_written(sql):
    # DuckDB expands `meta.*` from its own FROM alone, and parses no qualifier before it.
    con = _duckdb()
    _with_meta(con)
    schema = _schema(line_item={"meta"})
    verdict = decide(sql, schema, dialect="duckdb", target="duckdb", policy=AccessPolicy(policy_schema=schema))
    assert isinstance(verdict, Approved), verdict
    assert sorted(con.execute(verdict.target_sql).fetchall()) == sorted(con.execute(sql).fetchall())
    con.execute("ALTER TABLE line_item DROP COLUMN meta")  # stale: the engine's error, whatever claim holds
    con.execute("ALTER TABLE claim ADD COLUMN meta STRUCT(k INTEGER)")
    with pytest.raises(duckdb.Error):
        con.execute(verdict.target_sql)


# Where an alias of the name's SELECT is not what the engine reads (measured): the enclosing claim's amount, which
# a grant without it may not read.
READ_FROM_THE_ENCLOSING_QUERY = {
    "duckdb": [
        "SELECT (SELECT max(z) FROM (SELECT 2 AS amount, sum(qty * amount) AS z FROM line_item) d) AS x FROM claim",
        "SELECT (SELECT count(*) FROM (SELECT qty AS amount FROM line_item GROUP BY qty HAVING max(amount) > 1) d) "
        "AS x FROM claim",
        "SELECT (SELECT max(z) FROM (SELECT qty AS amount, count(*) FILTER (WHERE amount > 1) AS z FROM line_item "
        "GROUP BY qty) d) AS x FROM claim",
        "SELECT (SELECT count(*) FROM (SELECT t.qty AS amount FROM line_item t JOIN line_item u ON amount = u.qty) d) "
        "AS x FROM claim",
        "SELECT (SELECT count(*) FROM (SELECT 2 AS amount, count(*) AS n FROM line_item GROUP BY qty % amount) d) "
        "AS x FROM claim",
        "SELECT (SELECT max(z) FROM (SELECT 2 AS amount, sum(qty) AS z FROM line_item ORDER BY sum(qty * amount)) d) "
        "AS x FROM claim",
        "SELECT (SELECT max(z) FROM (SELECT 2 AS amount, sum(qty * (SELECT amount)) AS z FROM line_item) d) AS x "
        "FROM claim",
    ],
    "sqlite": [
        "SELECT id FROM claim WHERE EXISTS (SELECT qty AS amount, amount + 1 AS z FROM line_item)",
        "SELECT id FROM claim WHERE EXISTS (SELECT qty AS amount, row_number() OVER (PARTITION BY amount) AS r "
        "FROM line_item)",
    ],
}


@pytest.mark.parametrize(("engine", "sql"), [(engine, sql) for engine, sqls in READ_FROM_THE_ENCLOSING_QUERY.items()
                                             for sql in sqls])
def test_a_name_the_engine_reads_from_an_enclosing_query_not_as_an_alias_is_held_to_that_column(engine, sql):
    visible = _schema()
    visible["claim"].discard("amount")
    verdict = decide(sql, visible, dialect=engine, target=engine, policy=AccessPolicy(policy_schema=_schema()))
    assert isinstance(verdict, Refusal), verdict
    approved = decide(sql, _schema(), dialect=engine, target=engine, policy=AccessPolicy(policy_schema=_schema()))
    assert isinstance(approved, Approved) and "claim.amount" in approved.target_sql, approved


def test_from_the_grant_alone_an_alias_is_not_read_before_a_table_that_may_have_the_name():
    # line_item has an `amount` the grant leaves out, which DuckDB reads before the enclosing SELECT's alias.
    con = _duckdb()
    con.execute("ALTER TABLE line_item ADD COLUMN amount INTEGER")
    con.execute("UPDATE line_item SET amount = CASE WHEN id = 1 THEN 100 ELSE 0 END")
    sql = ("SELECT (SELECT count(*) FROM (SELECT qty AS amount FROM line_item WHERE EXISTS (SELECT 1 WHERE "
           "amount > 4)) d) AS x FROM claim")
    assert con.execute(sql).fetchall() == [(1,), (1,)]  # the premise: line_item's amount, not the alias
    verdict = decide(sql, _schema(), dialect="duckdb", target="duckdb")  # no policy: no table listed in full
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict
    # Listed in full, line_item has none, and yet may come to have one, and claim around it has one: two readings.
    verdict = decide(sql, _schema(), dialect="duckdb", target="duckdb", policy=AccessPolicy(policy_schema=_schema()))
    assert isinstance(verdict, Refusal) and verdict.repairable and "two ways" in verdict.message, verdict


def test_on_oracle_a_query_in_a_write_s_returning_does_not_read_the_written_table():
    import sqlglot

    from mnemiq.sql.scope import unbound_qualifiers

    for clause, unbound in (("SET NOTE = (SELECT O.NOTE FROM ORDERS O WHERE O.ID = SINK.REF) WHERE ID = 1", False),
                            ("SET NOTE = 'x' WHERE EXISTS (SELECT 1 FROM ORDERS O WHERE O.ID = SINK.REF)", False),
                            ("SET NOTE = 'x' WHERE ID = 1 RETURNING (SELECT O.NOTE FROM ORDERS O WHERE "
                             "O.ID = SINK.REF)", True)):
        tree = sqlglot.parse_one(f"UPDATE SINK {clause}", read="oracle")
        found = unbound_qualifiers(tree, "oracle")
        assert [c.sql("oracle") for c in tree.find_all(sqlglot.exp.Column) if id(c) in found] == (
            ["SINK.REF"] if unbound else []), clause


# A name read in a SELECT around it, as that SELECT's alias or a subquery's row, or as a field of a value a subquery
# unnests, while another reading is in reach: a column of a query further out, or one a table nearer than the reading
# may come to have; and a name in a call sqlglot does not model, which may aggregate. Each is refused, repairably.
READ_TWO_WAYS = {
    "an enclosing SELECT's alias, from a subquery in its WHERE":
        "SELECT (SELECT count(*) FROM (SELECT qty AS amount FROM line_item WHERE EXISTS (SELECT 1 WHERE amount > 4)) "
        "d) AS x FROM claim",
    "an enclosing SELECT's alias, inside an aggregate of a subquery":
        "SELECT (SELECT max(z) FROM (SELECT 'A' AS ssn, (SELECT max(CAST(ssn AS VARCHAR)) FROM line_item WHERE id = 1) AS z "
        "FROM line_item) d) AS m FROM claim",
    "an enclosing SELECT's alias, in QUALIFY inside an aggregate of a subquery":
        "SELECT (SELECT count(*) FROM (SELECT 'A' AS ssn FROM line_item QUALIFY row_number() OVER () = 1 AND "
        "(SELECT max(CAST(ssn AS VARCHAR)) FROM line_item WHERE id = 1) LIKE '123%') d) AS m FROM claim",
    "a derived source's row, a query further in": "SELECT (SELECT (SELECT ssn) FROM (SELECT 1 AS a) ssn) AS x "
                                                 "FROM claim",
    "an unnested struct's field": "SELECT (SELECT ssn FROM (SELECT unnest(meta) FROM line_item) e LIMIT 1) AS x "
                                  "FROM claim",
    "an unnested struct's field, a query further in":
        "SELECT (SELECT max((SELECT ssn)) FROM (SELECT unnest(meta) FROM line_item) e) AS x FROM claim",
    "an alias in a call this engine does not know":
        "SELECT (SELECT count(*) FROM (SELECT qty AS amount FROM line_item WHERE bit_count(amount) = 1) d) AS n "
        "FROM claim",
    "an alias in a call this engine does not know, in the SELECT list":
        "SELECT (SELECT max(z) FROM (SELECT qty AS amount, bit_count(amount) AS z FROM line_item) d) AS n FROM claim",
}


@pytest.mark.parametrize("shape", sorted(READ_TWO_WAYS))
def test_a_name_with_two_readings_in_reach_is_refused_repairably(shape):
    schema = _schema(line_item={"meta"})
    sql = READ_TWO_WAYS[shape]
    for types in (None, {"line_item": {"meta": "STRUCT(ssn VARCHAR)"}}):
        for visible in (schema, {**schema, "claim": schema["claim"] - {"ssn", "amount"}}):
            verdict = decide(sql, visible, dialect="duckdb", target="duckdb", types=types,
                             policy=AccessPolicy(policy_schema=schema))
            assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, (types, verdict)
            assert verdict.repairable, verdict


def test_on_duckdb_a_subquery_s_aggregate_reads_the_enclosing_column_not_the_alias():
    # The premise of the aggregate shapes: as written, DuckDB returns claim's ssn, not the alias 'A'.
    con = _duckdb()
    con.execute("DELETE FROM claim WHERE id = 2")
    assert SSN in str(con.execute(READ_TWO_WAYS["an enclosing SELECT's alias, inside an aggregate of a subquery"])
                      .fetchall())
    # A predicate on it: true of claim's ssn, false of 'A'.
    assert con.execute(READ_TWO_WAYS["an enclosing SELECT's alias, in QUALIFY inside an aggregate of a subquery"]
                       ).fetchall() == [(1,)]


def test_a_column_a_nearer_table_gained_cannot_take_a_name_read_around_it():
    # `other` is listed with `id` alone and has since gained `k` and `rn`: read as written, each statement reads the
    # gained column, where the guard would read an alias or a subquery's row.
    con = _duckdb()
    con.execute("CREATE TABLE other (id INTEGER, k VARCHAR, rn VARCHAR)")
    con.execute("INSERT INTO other VALUES (1, 'GAINED-K', 'GAINED-RN')")
    schema = {**_schema(), "other": {"id"}}
    for sql in ("SELECT qty AS k, (SELECT max(CAST(k AS VARCHAR)) FROM other) AS m FROM line_item",
                "SELECT (SELECT max(CAST(rn AS VARCHAR)) FROM other) AS m FROM (SELECT 1 AS a) rn",
                "SELECT qty AS k FROM line_item WHERE EXISTS (SELECT 1 FROM other WHERE CAST(k AS VARCHAR) LIKE 'GAIN%')"):
        assert "GAINED" in str(con.execute(sql).fetchall()) or len(con.execute(sql).fetchall()) == 3, sql
        verdict = decide(sql, schema, dialect="duckdb", target="duckdb", policy=AccessPolicy(policy_schema=schema))
        assert isinstance(verdict, Refusal) and verdict.repairable, (sql, verdict)


def test_a_name_beside_an_unnested_value_is_read_from_its_source_or_refused():
    # `wide` is listed with `ssn` and has none; claim around it has. Written bare, DuckDB reads claim's ssn.
    con = _duckdb()
    con.execute("DELETE FROM claim WHERE id = 2")
    _with_meta(con)
    con.execute("CREATE TABLE wide (id INTEGER)")
    con.execute("INSERT INTO wide VALUES (1)")
    schema = {**_schema(line_item={"meta"}), "wide": {"id", "ssn"}}
    visible = {**schema, "claim": schema["claim"] - {"ssn"}}
    for sql in ("SELECT (SELECT (SELECT max(ssn) FROM (SELECT unnest(meta) FROM line_item WHERE id = 1) u) FROM wide w "
                "LIMIT 1) AS x FROM claim c",
                "SELECT (SELECT 1 FROM wide w WHERE EXISTS (SELECT 1 FROM (SELECT unnest(meta) FROM line_item) u "
                "WHERE ssn LIKE '123%') LIMIT 1) AS x FROM claim c"):
        assert SSN in str(con.execute(sql).fetchall()) or con.execute(sql).fetchall() == [(1,)], sql
        # The value's type not known, or known and holding no `ssn`: the engine names the unnested projection by rules
        # not measured here (`scope._engine_name`), so the name is read past it nowhere, refused.
        for types in ({}, {"line_item": {"meta": "STRUCT(k INTEGER)"}}):
            verdict = decide(sql, visible, dialect="duckdb", target="duckdb",
                             policy=AccessPolicy(policy_schema=schema), types=types)
            assert isinstance(verdict, Refusal) and verdict.repairable, verdict


def test_an_alias_the_guard_cannot_tell_is_read_is_refused_where_a_table_further_out_may_have_the_name():
    # An aggregate of outer names alone is read a query out on DuckDB: with `o` listed as `o(id)` and holding a `k`
    # since, as written it returns o's `k`, which no grant covers.
    con = duckdb.connect()
    con.execute("CREATE TABLE o (id INTEGER, k VARCHAR)")
    con.execute("INSERT INTO o VALUES (1, 'GAINED-O-K')")
    sql = ("SELECT (SELECT max(z) FROM (SELECT 'ALIAS' AS k, (SELECT max(CAST(k AS VARCHAR))) AS z "
           "FROM (SELECT 1 AS v) s) d) AS x FROM o")
    assert con.execute(sql).fetchall() == [("GAINED-O-K",)]  # the premise
    schema = {"o": {"id"}}
    verdict = decide(sql, schema, dialect="duckdb", target="duckdb", policy=AccessPolicy(policy_schema=schema))
    assert isinstance(verdict, Refusal) and verdict.repairable and "two ways" in verdict.message, verdict
    # Surely the alias (no aggregate around it), it is read so: the same whatever o holds.
    sure = sql.replace("(SELECT max(CAST(k AS VARCHAR)))", "(SELECT CAST(k AS VARCHAR))")
    verdict = decide(sure, schema, dialect="duckdb", target="duckdb", policy=AccessPolicy(policy_schema=schema))
    assert isinstance(verdict, Approved) and con.execute(verdict.target_sql).fetchall() == [("ALIAS",)], verdict


def test_a_column_further_out_a_derived_table_reaches_is_another_reading_on_sqlite():
    # SQLite reads `o.k` from a derived table inside a subquery when written so, and the enclosing alias bare: with
    # `o.k` listed, the bare name has two readings in reach, refused; with none listed, the alias alone.
    sql = ("SELECT (SELECT count(*) FROM (SELECT v AS k FROM (SELECT id, v FROM t) t WHERE (SELECT k + 0) > 1) d) AS x "
           "FROM o")
    lite = sqlite3.connect(":memory:")
    for statement in ("CREATE TABLE o (id INTEGER, k INTEGER)", "INSERT INTO o VALUES (1, 100)",
                      "CREATE TABLE t (id INTEGER, v INTEGER)", "INSERT INTO t VALUES (1, 1), (2, 2), (3, 3)"):
        lite.execute(statement)
    assert lite.execute(sql.replace("(SELECT k + 0)", "(SELECT o.k + 0)")).fetchall() == [(3,)]  # the premise
    schema = {"o": {"id", "k"}, "t": {"id", "v"}}
    verdict = decide(sql, schema, dialect="sqlite", target="sqlite", policy=AccessPolicy(policy_schema=schema))
    assert isinstance(verdict, Refusal) and verdict.repairable and "two ways" in verdict.message, verdict
    schema = {"o": {"id"}, "t": {"id", "v"}}
    verdict = decide(sql, schema, dialect="sqlite", target="sqlite", policy=AccessPolicy(policy_schema=schema))
    assert isinstance(verdict, Approved) and lite.execute(verdict.target_sql).fetchall() == [(2,)], verdict


def test_an_alias_the_guard_cannot_tell_is_read_inside_a_write_is_refused():
    # The table the write writes lies further out, and may have the name: as for a table read further out, refused.
    from mnemiq.sql.decide_write import decide_write

    schema = {"sink": {"id", "note"}}
    verdict = decide_write("UPDATE sink SET note = (SELECT max(z) FROM (SELECT 'ALIAS' AS ref, (SELECT "
                           "max(CAST(ref AS VARCHAR))) AS z FROM (SELECT 1 AS v) s) d) WHERE id = 1", schema,
                           GrantSet(frozenset(schema), writable=frozenset(schema)),
                           policy=AccessPolicy(policy_schema=schema), dialect="duckdb", target="duckdb",
                           writes_enabled=True)
    assert isinstance(verdict, Refusal) and verdict.repairable and "two ways" in verdict.message, verdict


def test_a_star_over_a_column_s_fields_beside_another_table_is_refused():
    # DuckDB expands `meta.*` from any source of its FROM that has a `meta`; with a table beside it that may come to
    # have one, no qualifier ties it to line_item.
    verdict = decide("SELECT id FROM claim WHERE EXISTS (SELECT meta.* FROM line_item, claim c2)",
                     _schema(line_item={"meta"}), dialect="duckdb", target="duckdb",
                     policy=AccessPolicy(policy_schema=_schema(line_item={"meta"})))
    assert isinstance(verdict, Refusal) and verdict.repairable, verdict


SQLITE_ALIASES = [
    "SELECT id FROM claim WHERE EXISTS (SELECT qty AS amount FROM line_item WHERE amount > 15)",
    "SELECT (SELECT count(*) FROM (SELECT qty AS amount FROM line_item WHERE amount > 4) d) AS x FROM claim",
    "SELECT (SELECT max(id) FROM (SELECT id, -qty AS amount FROM line_item ORDER BY amount + 0 LIMIT 1) d) AS x "
    "FROM claim",
    "SELECT (SELECT count(*) FROM (SELECT qty AS amount FROM line_item GROUP BY qty HAVING max(amount) > 4) d) AS x "
    "FROM claim",
]


@pytest.mark.parametrize("sql", SQLITE_ALIASES)
def test_on_sqlite_a_name_read_as_an_alias_of_its_own_select_is_sent_as_written(sql):
    lite = sqlite3.connect(":memory:")
    lite.execute("CREATE TABLE claim (id INTEGER, ssn TEXT, amount INTEGER)")
    lite.execute(f"INSERT INTO claim VALUES (1, '{SSN}', 10), (2, 'other-ssn', 20)")
    lite.execute("CREATE TABLE line_item (id INTEGER, qty INTEGER)")
    lite.execute("INSERT INTO line_item VALUES (1, 2), (2, 5), (3, 7)")
    verdict = decide(sql, _schema(), dialect="sqlite", target="sqlite", policy=AccessPolicy(policy_schema=_schema()))
    assert isinstance(verdict, Approved), verdict
    expected = sorted(map(str, lite.execute(sql).fetchall()))
    assert sorted(map(str, lite.execute(verdict.target_sql).fetchall())) == expected, verdict.target_sql


def duckdb_written(sql):
    import sqlglot

    return sqlglot.transpile(sql, read="duckdb", write="duckdb")[0]


# Under `governed`, a row filter on line_item and a mask on claim.ssn, which no statement here reads: line_item and
# claim are read through the policy's derived tables, and line_item's keeps the rows with qty > 2.
GOVERNED = {"row_filters": {"line_item": "qty > 2"}, "masked": {("claim", "ssn")}}


def _governed(sql, engine, schema, policy):
    if policy == "none":
        return decide(sql, schema, dialect=engine, target=engine, policy=AccessPolicy(policy_schema=schema))
    return decide(sql, schema, dialect=engine, target=engine, policy=AccessPolicy(**GOVERNED, policy_schema=schema))


def _written_under(con, sql, policy):
    """What the statement as written returns, under `governed` over the rows and values the policy leaves."""
    if policy == "governed":
        con.execute("CREATE TEMPORARY TABLE kept AS SELECT * FROM line_item WHERE qty > 2")
        try:
            return sorted(map(str, con.execute(re.sub(r"\bline_item\b", "kept", sql)).fetchall()))
        finally:
            con.execute("DROP TABLE kept")
    return sorted(map(str, con.execute(sql).fetchall()))


def test_a_view_is_qualified_by_its_own_name_and_reads_the_same():
    con = _duckdb()
    con.execute("CREATE VIEW big AS SELECT id, qty FROM line_item WHERE qty > 3")
    schema = {**_schema(), "big": {"id", "qty"}}
    sql = "SELECT (SELECT max(qty) FROM big WHERE id <= c.id) AS x FROM claim c"
    verdict = decide(sql, schema, dialect="duckdb", target="duckdb", policy=AccessPolicy(policy_schema=schema))
    assert isinstance(verdict, Approved) and "big.qty" in verdict.target_sql, verdict
    assert sorted(map(str, con.execute(verdict.target_sql).fetchall())) == sorted(map(str, con.execute(sql).fetchall()))


# ---------------------------------------------------------------- sent as written

@pytest.mark.parametrize("engine", ["duckdb", "postgres", "oracle", "sqlite"])
def test_a_name_in_a_query_with_no_enclosing_one_the_engine_reads_is_sent_as_written(engine):
    statements = ["SELECT amount FROM claim WHERE id = 1",
                  "WITH w AS (SELECT qty FROM line_item) SELECT max(qty) FROM w",
                  "SELECT amount FROM claim UNION ALL SELECT qty FROM line_item"]
    if engine != "duckdb":
        statements.append("SELECT max(q) FROM (SELECT qty AS q FROM line_item) d")
    schema = _schema()
    if engine == "oracle":
        schema = {table.upper(): {name.upper() for name in names} for table, names in schema.items()}
    for sql in statements:
        written = sql if engine != "oracle" else sql.upper()
        verdict = decide(written, schema, dialect="duckdb" if engine == "sqlite" else engine, target=engine,
                         policy=AccessPolicy(policy_schema=schema))
        assert isinstance(verdict, Approved), (engine, sql, verdict)
        assert "." not in verdict.target_sql, (engine, verdict.target_sql)
    # The premise, on DuckDB: a top-level CTE body reads no name from the query it heads.
    con = _duckdb()
    with pytest.raises(duckdb.Error):
        con.execute("WITH w AS (SELECT ssn AS x FROM line_item) SELECT w.x FROM w, claim").fetchall()


# ---------------------------------------------------------------- read outward, a write, and the binding kept

def test_a_name_read_from_an_enclosing_query_is_qualified_by_that_query_s_source():
    # `amount` is claim's, two queries out, and `other` around claim has one too: sent as `c.amount`.
    con = _duckdb()
    con.execute("CREATE TABLE wide (id INTEGER, note VARCHAR)")
    con.execute("INSERT INTO wide VALUES (1, 'n')")
    con.execute("CREATE TABLE other (id INTEGER, amount INTEGER)")
    con.execute("INSERT INTO other VALUES (1, 99)")
    schema = {**_schema(), "wide": {"id", "note"}, "other": {"id", "amount"}}
    policy = AccessPolicy(policy_schema=schema)
    sql = ("SELECT (SELECT (SELECT (SELECT amount FROM wide LIMIT 1) FROM line_item l LIMIT 1) FROM claim c "
           "WHERE c.id = o.id) AS x FROM other o")
    for engine in ("duckdb", "postgres"):
        verdict = decide(sql, schema, dialect=engine, target=engine, policy=policy)
        assert isinstance(verdict, Approved) and "c.amount" in verdict.target_sql, (engine, verdict)
    verdict = decide(sql, schema, dialect="duckdb", target="duckdb", policy=policy)
    assert sorted(con.execute(verdict.target_sql).fetchall()) == sorted(con.execute(sql).fetchall())
    # Where a query nearer it has a source of that name too, claim is renamed apart, and every name read from it,
    # written `c.id` too, is qualified by its new name.
    shadowed = sql.replace("FROM line_item l", "FROM line_item c")
    for engine in ("duckdb", "postgres"):
        verdict = decide(shadowed, schema, dialect=engine, target=engine, policy=policy)
        assert isinstance(verdict, Approved), (engine, verdict)
        assert "mnemiq_alias.amount" in verdict.target_sql and "mnemiq_alias.id = o.id" in verdict.target_sql, verdict
        assert "line_item AS c" in verdict.target_sql, verdict
    verdict = decide(shadowed, schema, dialect="duckdb", target="duckdb", policy=policy)
    assert sorted(con.execute(verdict.target_sql).fetchall()) == sorted(con.execute(shadowed).fetchall())
    # Read from the outermost query, it is qualified too.
    outermost = "SELECT (SELECT (SELECT amount FROM wide LIMIT 1) FROM line_item l LIMIT 1) AS x FROM claim c"
    verdict = decide(outermost, schema, dialect="duckdb", target="duckdb", policy=policy)
    assert isinstance(verdict, Approved) and "c.amount" in verdict.target_sql, verdict


@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
def test_a_column_a_nearer_table_has_and_the_snapshot_does_not_list_cannot_take_an_outer_name(pg, engine):
    # line_item has an `amount` the snapshot does not list: written bare, `amount` reads it, where every check read
    # claim's. Sent qualified by claim's alias, it reads claim's.
    duck = _duckdb()
    for con in (duck, pg):
        con.execute("ALTER TABLE line_item ADD COLUMN amount INTEGER")
        con.execute("UPDATE line_item SET amount = 99")
    run = (lambda text: duck.execute(text).fetchall()) if engine == "duckdb" else (
        lambda text: pg.execute(text).fetchall())
    sql = "SELECT c.id, (SELECT l.id FROM line_item l WHERE amount > 50 ORDER BY l.id LIMIT 1) AS x FROM claim c"
    assert run(sql) == [(1, 1), (2, 1)]  # the premise: the nearer table's amount
    verdict = decide(sql, _schema(), dialect=engine, target=engine, policy=AccessPolicy(policy_schema=_schema()))
    assert isinstance(verdict, Approved) and "c.amount" in verdict.target_sql, verdict
    assert sorted(run(verdict.target_sql)) == [(1, None), (2, None)]


def test_a_write_s_query_reads_the_stale_column_from_its_own_source_too():
    from mnemiq.authz.grants import GrantSet
    from mnemiq.sql.decide_write import decide_write

    con = _duckdb()
    con.execute("CREATE TABLE sink (id INTEGER, note VARCHAR)")
    sql = "INSERT INTO sink SELECT id, (SELECT ssn FROM line_item LIMIT 1) FROM claim"
    schema = {**_schema(line_item={"ssn"}), "sink": {"id", "note"}}
    visible = {table: set(names) for table, names in schema.items()}
    visible["claim"].discard("ssn")
    verdict = decide_write(sql, visible, GrantSet(frozenset(schema), writable=frozenset({"sink"})),
                           policy=AccessPolicy(policy_schema=schema), dialect="duckdb", target="duckdb",
                           writes_enabled=True)
    if not isinstance(verdict, Refusal):
        assert "line_item.ssn" in verdict.target_sql, verdict
        with pytest.raises(duckdb.Error):
            con.execute(verdict.target_sql)
    assert SSN not in str(con.execute("SELECT * FROM sink").fetchall())
    # A name of the write's own target read in its subquery is qualified by the target's name.
    update = "UPDATE sink SET note = 'seen' WHERE EXISTS (SELECT 1 FROM line_item l WHERE l.qty > 1 AND note IS NULL)"
    verdict = decide_write(update, visible, GrantSet(frozenset(schema), writable=frozenset({"sink"})),
                           policy=AccessPolicy(policy_schema=schema), dialect="duckdb", target="duckdb",
                           writes_enabled=True)
    assert not isinstance(verdict, Refusal) and "AND sink.note IS NULL" in verdict.target_sql, verdict


def test_a_qualifier_that_would_bind_otherwise_is_not_sent(monkeypatch):
    # The qualified statement is bound again: a qualifier naming another source than the one the binding read the
    # name from is refused, never sent.
    import mnemiq.sql.guard as guard

    monkeypatch.setattr(guard, "_pinning_qualifier", lambda *args: guard.exp.to_identifier("c"))
    verdict = _decide("SELECT (SELECT max(qty) FROM line_item l WHERE l.id = c.id) AS x FROM claim c", "duckdb",
                      _schema(), "hidden")
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNPRINTABLE_FOR_TARGET, verdict


def test_a_bound_name_no_from_item_is_named_for_is_refused_in_a_subquery(monkeypatch):
    # A name the binding reads from a table but places in no FROM item is refused in a subquery, never sent bare.
    import mnemiq.sql.guard as guard

    real = guard.column_tables

    def unplaced(*args, placed=None, **kwargs):
        return real(*args, **kwargs)

    monkeypatch.setattr(guard, "column_tables", unplaced)
    verdict = _decide("SELECT (SELECT max(qty) FROM line_item) AS x FROM claim", "duckdb", _schema(), "hidden")
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict
    # With no enclosing query the engine reads names from, nothing is asked of it.
    assert isinstance(_decide("SELECT max(qty) FROM line_item", "duckdb", _schema(), "hidden"), Approved)


def test_in_a_federation_too():
    # Two sources attached to one DuckDB, each table named with its catalog: the qualifier is the table's own name,
    # which the expanded `pg.main.line_item` still goes by.
    con = duckdb.connect()
    for catalog in ("pg", "ops"):
        con.execute(f"ATTACH ':memory:' AS {catalog}")
    con.execute("CREATE TABLE ops.claim (id INTEGER, ssn VARCHAR, amount INTEGER)")
    con.execute(f"INSERT INTO ops.claim VALUES (1, '{SSN}', 10)")
    con.execute("CREATE TABLE pg.line_item (id INTEGER, qty INTEGER)")
    con.execute("INSERT INTO pg.line_item VALUES (1, 2)")
    registry = {"pg": "main", "ops": "main"}
    sql = "SELECT (SELECT ssn FROM pg.line_item LIMIT 1) AS x FROM ops.claim"
    assert SSN in str(con.execute(sql).fetchall())  # the premise
    schema = {"ops.claim": {"id", "ssn", "amount"}, "pg.line_item": {"id", "qty", "ssn"}}
    visible = {"ops.claim": {"id", "amount"}, "pg.line_item": {"id", "qty", "ssn"}}
    verdict = decide(sql, visible, dialect="duckdb", target="duckdb", registry=registry,
                     policy=AccessPolicy(policy_schema=schema))
    _read_from_its_source(verdict, lambda text: con.execute(text).fetchall(), duckdb.Error)
    fresh = {"ops.claim": {"id", "ssn", "amount"}, "pg.line_item": {"id", "qty"}}
    kept = "SELECT c.id, (SELECT max(qty) FROM pg.line_item WHERE id <= c.id) AS x FROM ops.claim c"
    verdict = decide(kept, fresh, dialect="duckdb", target="duckdb", registry=registry,
                     policy=AccessPolicy(policy_schema=fresh))
    assert isinstance(verdict, Approved) and "line_item.qty" in verdict.target_sql, verdict
    assert con.execute(verdict.target_sql).fetchall() == con.execute(kept).fetchall()


def test_a_name_two_sources_of_its_from_have_is_refused_not_given_one():
    # The engine reads `qty` as ambiguous here; a qualifier would choose one of the two.
    sql = "SELECT (SELECT max(qty) FROM (SELECT qty FROM line_item) d CROSS JOIN line_item) AS x FROM claim"
    with pytest.raises(duckdb.Error, match="(?i)ambiguous"):
        _duckdb().execute(sql).fetchall()  # the premise
    for engine in ("duckdb", "postgres"):
        verdict = decide(sql, _schema(), dialect=engine, target=engine, policy=AccessPolicy(policy_schema=_schema()))
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, (engine, verdict)
        assert "ambiguous" in verdict.message, verdict


# ---------------------------------------------------------------- the access policy's derived table

# The snapshot says line_item has `ssn` and `region`; it has neither. claim's ssn is denied, and line_item has a row
# filter: the policy reads line_item through a derived table of its own, which names line_item's columns and the
# filter's. Each of those is read from line_item or fails, never from claim.
WRAPPED = {
    "top level on DuckDB": "SELECT li.ssn AS x FROM claim c CROSS JOIN line_item li",
    "in a subquery": "SELECT (SELECT max(li.ssn) FROM line_item li) AS x FROM claim c",
}
FILTERED = {
    "top level on DuckDB": "SELECT c.id, li.qty FROM claim c CROSS JOIN line_item li",
    "in a subquery": "SELECT (SELECT count(*) FROM line_item li) AS n FROM claim c",
}


def _wrapped_policy(filt, schema, engine="duckdb"):
    up = engine == "oracle"
    key = (lambda t: t.upper()) if up else (lambda t: t)
    stored = {key(t): {key(c) for c in names} for t, names in schema.items()}
    return stored, AccessPolicy(denied={(key("claim"), key("ssn"))}, row_filters={key("line_item"): filt},
                                policy_schema=stored)


@pytest.mark.parametrize("shape", sorted(WRAPPED))
def test_the_policy_s_derived_table_reads_its_own_table_on_duckdb(shape):
    con = _duckdb()
    con.execute("ALTER TABLE claim ADD COLUMN region VARCHAR")
    con.execute("UPDATE claim SET region = 'east'")
    schema = _schema(line_item={"ssn", "region"}, claim={"region"})
    visible, policy = _wrapped_policy("qty > 0", schema)
    unwrapped = WRAPPED[shape].replace("line_item li", "(SELECT id, qty, ssn FROM line_item) li")
    assert SSN in str(con.execute(unwrapped).fetchall())  # the premise: a bare stale name in a derived table
    verdict = decide(WRAPPED[shape], visible, dialect="duckdb", target="duckdb", policy=policy)
    _read_from_its_source(verdict, lambda text: con.execute(text).fetchall(), duckdb.Error)
    # A stale filter column: written bare in the derived table, `region` reads claim's 'east' and keeps every row.
    visible, policy = _wrapped_policy("region = 'east'", schema)
    sql = FILTERED[shape]
    verdict = decide(sql, visible, dialect="duckdb", target="duckdb", policy=policy)
    _read_from_its_source(verdict, lambda text: con.execute(text).fetchall(), duckdb.Error)


@pytest.mark.parametrize("shape", ["in a subquery"])
def test_the_policy_s_derived_table_reads_its_own_table_on_postgresql(pg, shape):
    pg.execute("ALTER TABLE claim ADD COLUMN region VARCHAR(10)")
    pg.execute("UPDATE claim SET region = 'east'")
    schema = _schema(line_item={"ssn", "region"}, claim={"region"})
    for filt, sql in (("qty > 0", WRAPPED[shape]), ("region = 'east'", FILTERED[shape])):
        visible, policy = _wrapped_policy(filt, schema, "postgres")
        verdict = decide(sql, visible, dialect="postgres", target="postgres", policy=policy)
        _read_from_its_source(verdict, lambda text: pg.execute(text).fetchall(), pg_error())


def test_the_policy_s_derived_table_reads_its_own_table_on_sqlite():
    lite = sqlite3.connect(":memory:")
    lite.execute("CREATE TABLE claim (id INTEGER, ssn TEXT, amount INTEGER, region TEXT)")
    lite.execute(f"INSERT INTO claim VALUES (1, '{SSN}', 10, 'east')")
    lite.execute("CREATE TABLE line_item (id INTEGER, qty INTEGER)")
    lite.execute("INSERT INTO line_item VALUES (1, 2)")
    schema = _schema(line_item={"ssn", "region"}, claim={"region"})
    for filt, sql in (("qty > 0", WRAPPED["in a subquery"]), ("region = 'east'", FILTERED["in a subquery"])):
        visible, policy = _wrapped_policy(filt, schema)
        verdict = decide(sql, visible, dialect="sqlite", target="sqlite", policy=policy)
        _read_from_its_source(verdict, lambda text: lite.execute(text).fetchall(), sqlite3.Error)


def test_a_stale_column_of_a_table_the_filter_reads_is_read_from_that_table():
    # The filter reads `entitlement`, which the snapshot says has `who`; it does not, and claim around it does.
    con = _duckdb()
    con.execute("ALTER TABLE claim ADD COLUMN who VARCHAR")
    con.execute("UPDATE claim SET who = 'r'")
    con.execute("CREATE TABLE entitlement (id INTEGER)")
    con.execute("INSERT INTO entitlement VALUES (1), (2), (3)")
    schema = {**_schema(claim={"who"}), "entitlement": {"id", "who"}}
    policy = AccessPolicy(row_filters={"line_item": "id IN (SELECT id FROM entitlement WHERE who = 'r')"},
                          policy_schema=schema)
    visible = {t: set(c) for t, c in schema.items() if t != "entitlement"}
    for sql in FILTERED.values():
        verdict = decide(sql, visible, dialect="duckdb", target="duckdb", policy=policy)
        _read_from_its_source(verdict, lambda text: con.execute(text).fetchall(), duckdb.Error)
    # Where the snapshot is current, the filter keeps what it keeps as written.
    con.execute("ALTER TABLE entitlement ADD COLUMN who VARCHAR")
    con.execute("UPDATE entitlement SET who = CASE WHEN id = 2 THEN 'r' ELSE 'x' END")
    verdict = decide(FILTERED["in a subquery"], visible, dialect="duckdb", target="duckdb", policy=policy)
    assert isinstance(verdict, Approved) and "mnemiq_source" in verdict.target_sql, verdict
    assert con.execute(verdict.target_sql).fetchall() == [(1,), (1,)]


def test_the_policy_s_pin_is_a_name_the_statement_does_not_use():
    # The statement calls claim by the name the pin would take: the derived table reads line_item by another.
    con = _duckdb()
    schema = _schema(line_item={"ssn"})
    visible, policy = _wrapped_policy("qty > 0", schema)
    sql = "SELECT (SELECT max(li.ssn) FROM line_item li) AS x FROM claim mnemiq_source"
    verdict = decide(sql, visible, dialect="duckdb", target="duckdb", policy=policy)
    assert isinstance(verdict, Approved) and "FROM line_item AS mnemiq_source_1" in verdict.target_sql, verdict
    _read_from_its_source(verdict, lambda text: con.execute(text).fetchall(), duckdb.Error)


def test_a_filter_keeps_what_it_keeps_as_written_through_its_pins():
    # An aliased table of the filter's own query, a name written with that alias, and a MAP literal keyed by a column.
    con = _duckdb()
    con.execute("CREATE TABLE entitlement (id INTEGER, who VARCHAR)")
    con.execute("INSERT INTO entitlement VALUES (1, 'r'), (2, 'x'), (3, 'r')")
    schema = {**_schema(), "entitlement": {"id", "who"}}
    visible = {t: set(c) for t, c in schema.items() if t != "entitlement"}
    sql = "SELECT (SELECT count(*) FROM line_item li) AS n FROM claim c"
    for filt, kept in (("id IN (SELECT e.id FROM entitlement e WHERE e.who = 'r')", 2),
                       ("MAP {qty: 1}[qty] = 1", 3)):
        policy = AccessPolicy(row_filters={"line_item": filt}, policy_schema=schema)
        verdict = decide(sql, visible, dialect="duckdb", target="duckdb", policy=policy)
        assert isinstance(verdict, Approved) and "mnemiq_source" in verdict.target_sql, (filt, verdict)
        assert con.execute(verdict.target_sql).fetchall() == [(kept,), (kept,)], (filt, verdict.target_sql)


# Filters whose own queries read a USING join, a derived table over a star, or a WITH query: each source pinned, a
# USING key left as written. `entitlement` holds `who`, or, stale, does not; claim beside it does.
PINNED_FILTERS = [
    "id IN (SELECT id FROM entitlement a JOIN entitlement b USING (id) WHERE a.who = 'r')",
    "id IN (SELECT id FROM (SELECT * FROM entitlement) e WHERE who = 'r')",
    "id IN (WITH e AS (SELECT * FROM entitlement) SELECT id FROM e WHERE who = 'r')",
    "id IN (SELECT e.id FROM (SELECT * FROM entitlement) e WHERE e.who = 'r')",
    "id IN (WITH e AS (SELECT * FROM entitlement) SELECT e.id FROM e WHERE e.who = 'r')",
]


def _entitled(stale: bool):
    con = duckdb.connect()
    con.execute("CREATE TABLE claim (id INTEGER, who VARCHAR)")
    con.execute("INSERT INTO claim VALUES (1, 'r'), (2, 'r'), (3, 'x')")
    con.execute("CREATE TABLE badge (id INTEGER, tag VARCHAR)")
    con.execute("INSERT INTO badge VALUES (1, 't'), (2, 't')")
    con.execute("CREATE TABLE entitlement (id INTEGER" + (")" if stale else ", who VARCHAR)"))
    con.execute("INSERT INTO entitlement VALUES " + ("(1), (2), (3)" if stale else "(1, 'x'), (2, 'r'), (3, 'r')"))
    return con


@pytest.mark.parametrize("filt", PINNED_FILTERS)
def test_a_filter_reading_a_using_join_a_derived_table_or_a_with_query_is_pinned(filt):
    schema = {"claim": {"id", "who"}, "entitlement": {"id", "who"}, "badge": {"id", "tag"}}
    policy = AccessPolicy(row_filters={"claim": filt}, policy_schema=schema)
    verdict = decide("SELECT id FROM claim", {"claim": {"id", "who"}}, dialect="duckdb", target="duckdb",
                     policy=policy)
    assert isinstance(verdict, Approved) and "mnemiq_source_1" in verdict.target_sql, verdict
    fresh = _entitled(stale=False)
    assert sorted(fresh.execute(verdict.target_sql).fetchall()) == sorted(
        fresh.execute(f"SELECT id FROM claim WHERE {filt}").fetchall())
    with pytest.raises(duckdb.Error):
        _entitled(stale=True).execute(verdict.target_sql)


@pytest.mark.parametrize("filt", ["id IN (SELECT id FROM entitlement a NATURAL JOIN badge b WHERE who = 'r')"])
def test_a_filter_no_pin_can_tie_to_its_source_is_refused_and_logged_for_the_operator(filt, caplog):
    # Written bare, a stale `who` read claim's: NATURAL merges `id` without a USING to make the engine check it.
    schema = {"claim": {"id", "who"}, "entitlement": {"id", "who"}, "badge": {"id", "tag"}}
    policy = AccessPolicy(row_filters={"claim": filt}, policy_schema=schema)
    with caplog.at_level("WARNING", logger="mnemiq.sql.rls"):
        verdict = decide("SELECT id FROM claim", {"claim": {"id", "who"}}, dialect="duckdb", target="duckdb",
                         policy=policy)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.POLICY_TARGET_UNSUPPORTED, verdict
    assert any("'claim'" in record.getMessage() and "reads id" in record.getMessage() and "NATURAL" in
               record.getMessage() for record in caplog.records), [record.getMessage() for record in caplog.records]


def test_on_oracle_the_policy_s_derived_table_reads_its_table_by_its_pin():
    schema = {"CLAIM": {"ID", "AMOUNT"}, "LINE_ITEM": {"ID", "QTY"}}
    policy = AccessPolicy(row_filters={"LINE_ITEM": "QTY > 2"}, policy_schema=schema)
    verdict = decide("SELECT C.ID, (SELECT MAX(QTY) FROM LINE_ITEM WHERE ID <= C.ID) AS X FROM CLAIM C", schema,
                     dialect="oracle", target="oracle", policy=policy)
    assert isinstance(verdict, Approved), verdict
    assert "FROM LINE_ITEM MNEMIQ_SOURCE WHERE (MNEMIQ_SOURCE.QTY > 2" in verdict.target_sql, verdict.target_sql


ORACLE_OWN_WORDS = {"ORDERS_W": {"ID", "SYSDATE", "ROWNUM"}}
# A filter whose own query names the columns through its alias, which Oracle reads as its own words bare after it.
OWN_WORD_FILTER = 'ID > 0 AND EXISTS (SELECT 1 FROM ORDERS_W x WHERE x."SYSDATE" = 10 AND x.ROWNUM > 0)'


def _oracle_own_words(filt="ID > 0"):
    policy = AccessPolicy(row_filters={"ORDERS_W": filt}, policy_schema=ORACLE_OWN_WORDS)
    return decide('SELECT "SYSDATE", "ROWNUM" FROM ORDERS_W', ORACLE_OWN_WORDS, dialect="oracle", target="oracle",
                  policy=policy)


def test_on_oracle_the_policy_s_derived_table_quotes_a_column_named_like_oracle_s_own_word():
    verdict = _oracle_own_words()
    assert isinstance(verdict, Approved), verdict
    assert 'MNEMIQ_SOURCE."ROWNUM"' in verdict.target_sql and 'MNEMIQ_SOURCE."SYSDATE"' in verdict.target_sql, (
        verdict.target_sql)
    assert "MNEMIQ_SOURCE.ID" in verdict.target_sql, verdict.target_sql
    # And so does the filter's own query, through its pin.
    verdict = _oracle_own_words(OWN_WORD_FILTER)
    assert isinstance(verdict, Approved), verdict
    assert 'MNEMIQ_SOURCE_1."SYSDATE" = 10' in verdict.target_sql, verdict.target_sql
    assert 'MNEMIQ_SOURCE_1."ROWNUM" > 0' in verdict.target_sql, verdict.target_sql


@pytest.mark.integration
@pytest.mark.skipif(not ORACLE_DSN, reason="set MNEMIQ_ORACLE_TEST_DSN to run against Oracle")
def test_on_oracle_the_policy_s_derived_table_reads_a_column_named_like_oracle_s_own_word():
    oracledb = pytest.importorskip("oracledb")
    con = oracledb.connect(user=os.environ.get("MNEMIQ_ORACLE_TEST_USER", "appuser"),
                           password=os.environ.get("MNEMIQ_ORACLE_TEST_PASSWORD", "apppw"), dsn=ORACLE_DSN)
    cur = con.cursor()
    try:
        try:
            cur.execute("DROP TABLE ORDERS_W PURGE")
        except oracledb.DatabaseError:
            pass
        cur.execute('CREATE TABLE ORDERS_W (ID NUMBER, "SYSDATE" NUMBER, "ROWNUM" NUMBER)')
        cur.execute("INSERT INTO ORDERS_W VALUES (1, 10, 20)")
        cur.execute("INSERT INTO ORDERS_W VALUES (-1, 30, 40)")
        con.commit()
        verdict = _oracle_own_words()
        assert cur.execute(verdict.target_sql).fetchall() == [(10, 20)], verdict.target_sql
        verdict = _oracle_own_words(OWN_WORD_FILTER)
        assert cur.execute(verdict.target_sql).fetchall() == [(10, 20)], verdict.target_sql
    finally:
        try:
            cur.execute("DROP TABLE ORDERS_W PURGE")
        except oracledb.DatabaseError:
            pass
        con.close()


ORACLE_WRITES = {
    "update": ("UPDATE SINK SET NOTE=(SELECT O.NOTE FROM ORDERS O WHERE O.ID=REF) WHERE ID=1", "SINK.REF"),
    "update, aliased": ("UPDATE SINK S SET NOTE=(SELECT O.NOTE FROM ORDERS O WHERE O.ID=REF) WHERE ID=1", "S.REF"),
    "delete": ("DELETE FROM SINK WHERE EXISTS (SELECT 1 FROM ORDERS O WHERE O.ID = REF)", "SINK.REF"),
    "delete, aliased": ("DELETE FROM SINK S WHERE EXISTS (SELECT 1 FROM ORDERS O WHERE O.ID = REF)", "S.REF"),
}


def _oracle_write(sql, schema, policy=None):
    from mnemiq.sql.decide_write import decide_write

    visible = {table: set(columns) for table, columns in schema.items()}
    return decide_write(sql, visible, GrantSet(frozenset(visible), writable=frozenset({"SINK"})),
                        policy=policy or AccessPolicy(policy_schema=schema), dialect="oracle", target="oracle",
                        writes_enabled=True)


@pytest.mark.parametrize("shape", sorted(ORACLE_WRITES))
def test_on_oracle_a_write_s_subquery_reads_the_written_table_by_the_name_it_goes_by(shape):
    sql, qualified = ORACLE_WRITES[shape]
    schema = {"SINK": {"ID", "NOTE", "REF"}, "ORDERS": {"ID", "NOTE"}}
    verdict = _oracle_write(sql, schema)
    assert isinstance(verdict, ApprovedWrite) and f"O.ID = {qualified}" in verdict.target_sql, verdict
    # Written so, it is approved as written.
    asked = sql.replace("O.ID=REF", f"O.ID={qualified}").replace("O.ID = REF", f"O.ID = {qualified}")
    assert isinstance(_oracle_write(asked, schema), ApprovedWrite), asked
    denied = _oracle_write(sql, schema, AccessPolicy(denied={("SINK", "REF")}, policy_schema=schema))
    assert isinstance(denied, Refusal) and denied.code is RefusalCode.UNAUTHORIZED_COLUMN, denied


@pytest.mark.integration
@pytest.mark.skipif(not ORACLE_DSN, reason="set MNEMIQ_ORACLE_TEST_DSN to run against Oracle")
def test_on_oracle_a_write_s_subquery_reads_the_written_table_or_fails():
    # The snapshot says SINK has REF; it does not, and ORDERS does: written bare, Oracle reads ORDERS.REF. Sent
    # qualified, it is Oracle's error; where the snapshot is current, the write changes the rows it does as written.
    oracledb = pytest.importorskip("oracledb")
    con = oracledb.connect(user=os.environ.get("MNEMIQ_ORACLE_TEST_USER", "appuser"),
                           password=os.environ.get("MNEMIQ_ORACLE_TEST_PASSWORD", "apppw"), dsn=ORACLE_DSN)
    cur = con.cursor()

    def fill(ref: bool):
        for name in ("SINK", "ORDERS"):
            try:
                cur.execute(f"DROP TABLE {name} PURGE")
            except oracledb.DatabaseError:
                pass
        cur.execute("CREATE TABLE SINK (ID NUMBER, NOTE VARCHAR2(10)" + (", REF NUMBER)" if ref else ")"))
        cur.execute("INSERT INTO SINK VALUES (1, 'a'" + (", 7)" if ref else ")"))
        cur.execute("CREATE TABLE ORDERS (ID NUMBER, NOTE VARCHAR2(10), REF NUMBER)")
        cur.execute("INSERT INTO ORDERS VALUES (7, 'seven', 7)")
        cur.execute("INSERT INTO ORDERS VALUES (8, 'eight', 9)")
        con.commit()

    def sink():
        return cur.execute("SELECT ID, NOTE FROM SINK ORDER BY ID").fetchall()

    schema = {"SINK": {"ID", "NOTE", "REF"}, "ORDERS": {"ID", "NOTE"}}
    try:
        for shape, (sql, _) in ORACLE_WRITES.items():
            fill(ref=False)
            cur.execute(sql)  # the premise: written bare, REF is read from ORDERS, and the write changes SINK
            assert sink() != [(1, "a")], shape
            con.rollback()
            verdict = _oracle_write(sql, schema)
            assert isinstance(verdict, ApprovedWrite), (shape, verdict)
            with pytest.raises(oracledb.DatabaseError):
                cur.execute(verdict.target_sql)
            assert sink() == [(1, "a")], shape
            fill(ref=True)
            expected = (cur.execute(sql), sink())[1]
            con.rollback()
            cur.execute(verdict.target_sql)
            assert sink() == expected, (shape, verdict.target_sql)
            con.rollback()
    finally:
        try:
            for name in ("SINK", "ORDERS"):
                try:
                    cur.execute(f"DROP TABLE {name} PURGE")
                except oracledb.DatabaseError:
                    pass
        finally:
            con.close()


@pytest.mark.parametrize("sql", ["UPDATE claim SET amount = 0 WHERE amount > 0",
                                 "DELETE FROM claim WHERE amount > 0"])
def test_on_postgresql_a_filtered_update_or_delete_reads_a_stale_filter_column_from_its_own_table(sql):
    # The filter's `who` is listed on entitlement, which does not have it, and claim does: written bare in the copy of
    # the rows the filter admits, it reads claim's and admits row 2 alone. Read from entitlement it is the error.
    from mnemiq.sql.decide_write import decide_write

    psycopg = pytest.importorskip("psycopg")
    con = psycopg.connect(server_dsn(), autocommit=True)
    try:
        for table in ("claim", "entitlement"):
            con.execute(f"DROP TABLE IF EXISTS pg_temp.{table}")
        con.execute("CREATE TEMPORARY TABLE claim (id INTEGER, amount INTEGER, who VARCHAR(5))")
        con.execute("INSERT INTO claim VALUES (1, 10, 'x'), (2, 20, 'r')")
        con.execute("CREATE TEMPORARY TABLE entitlement (id INTEGER)")
        con.execute("INSERT INTO entitlement VALUES (1), (2)")
        schema = {"claim": {"id", "amount", "who"}, "entitlement": {"id", "who"}}
        visible = {"claim": set(schema["claim"])}
        policy = AccessPolicy(row_filters={"claim": "id IN (SELECT id FROM entitlement WHERE who = 'r')"},
                              policy_schema=schema)
        verdict = decide_write(sql, visible, GrantSet(frozenset(visible), writable=frozenset(visible)),
                               policy=policy, dialect="postgres", target="postgres", writes_enabled=True)
        if isinstance(verdict, ApprovedWrite):
            try:
                con.execute(verdict.target_sql)
            except psycopg.Error:
                pass  # entitlement has no `who`: the engine's error
        else:
            assert isinstance(verdict, Refusal), verdict
        left = con.execute("SELECT id, amount FROM claim ORDER BY id").fetchall()
        assert left == [(1, 10), (2, 20)], (left, getattr(verdict, "target_sql", verdict))
        # Where the snapshot is current, the write changes the rows the filter admits as written.
        con.execute("ALTER TABLE entitlement ADD COLUMN who VARCHAR(5)")
        con.execute("UPDATE entitlement SET who = CASE WHEN id = 1 THEN 'r' ELSE 'x' END")
        verdict = decide_write(sql, visible, GrantSet(frozenset(visible), writable=frozenset(visible)),
                               policy=policy, dialect="postgres", target="postgres", writes_enabled=True)
        assert isinstance(verdict, ApprovedWrite), verdict
        con.execute(verdict.target_sql)
        left = con.execute("SELECT id, amount FROM claim ORDER BY id").fetchall()
        assert left == ([(1, 0), (2, 20)] if sql.startswith("UPDATE") else [(2, 20)]), left
    finally:
        con.close()


def test_the_ci_job_with_a_postgresql_server_runs_this_module_with_the_switch_set():
    """The step that runs the declared-key tests with the server and the switch runs this module too, so its PostgreSQL
    cases run in CI and cannot pass by skipping."""
    from pathlib import Path

    workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "postgres-keys.yml"
    runs = [line.split() for line in workflow.read_text().splitlines() if line.lstrip().startswith("- run:")]
    step = [words for words in runs if "pytest" in words and "tests/test_pg_declared_keys.py" in words]
    assert len(step) == 1 and f"tests/{Path(__file__).name}" in step[0], step

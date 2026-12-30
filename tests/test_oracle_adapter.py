"""The Oracle adapter, against a real Oracle instance.

Oracle is a v1 target because the first enterprise deployment runs on it. These tests are marked
`integration` and skip without `MNEMIQ_ORACLE_TEST_DSN`, the same posture the other live suites
take -- an adapter cannot be meaningfully tested against a mock, and every defect these caught was
one a mock would have agreed with:

  - `execute()` raised DPY-1003 on an INSERT, where sqlite3 answers `[]` and DuckDB a row count.
    `Runtime.write` runs the approved mutation through `execute()`, so an Oracle write crashed
    inside the adapter.
  - `oracledb` does not autocommit, so a write executed, returned cleanly, and was rolled back on
    close -- data loss reported to the caller as success.
  - Oracle has no session-level read-only switch at all. `ALTER SESSION SET READ ONLY = TRUE` is
    ORA-02248 and `ALTER SESSION ENABLE READ ONLY` is ORA-00922. The mechanism that works,
    `SET TRANSACTION READ ONLY`, is scoped to the transaction and LAPSES at the first commit.

Run against the container the spike used:

    docker run -d --name mnemiq-oracle -p 1522:1521 -e ORACLE_PASSWORD=svc \\
      -e APP_USER=appuser -e APP_USER_PASSWORD=apppw gvenzl/oracle-free:23-slim-faststart
    MNEMIQ_ORACLE_TEST_DSN=127.0.0.1:1522/FREEPDB1 MNEMIQ_ORACLE_TEST_USER=appuser \\
      MNEMIQ_ORACLE_TEST_PASSWORD=apppw uv run pytest tests/test_oracle_adapter.py -m integration

One test needs a privilege that container does not grant, and SKIPS with a reason rather than
failing without it:

    GRANT CREATE DATABASE LINK TO appuser;   -- as SYSTEM; for the M102 loopback-link test

It is a separate line because it widens what APPUSER can do, which is the container's whole
point of comparison for the access tests around it. The same assertions run database-free in
`tests/test_function_inventory.py`, so skipping here does not leave the fail-open unguarded.
"""

from __future__ import annotations

import contextlib
import os
import time

import pytest

pytestmark = pytest.mark.integration

DSN = os.environ.get("MNEMIQ_ORACLE_TEST_DSN")
USER = os.environ.get("MNEMIQ_ORACLE_TEST_USER", "appuser")
PASSWORD = os.environ.get("MNEMIQ_ORACLE_TEST_PASSWORD", "apppw")

pytest.importorskip("oracledb", reason="the Oracle adapter needs mnemiq[oracle]")
if not DSN:
    pytest.skip("set MNEMIQ_ORACLE_TEST_DSN to run the Oracle adapter tests",
                allow_module_level=True)

from mnemiq.adapters.oracle import OracleAdapter  # noqa: E402


@contextlib.contextmanager
def caplog_at(level):
    """Records on the adapter's own logger.  is a fixture and these helpers are called
    from tests that also need SYSDBA, so a plain handler keeps the two independent."""
    import logging
    logger = logging.getLogger("mnemiq.adapters.oracle")
    records = []

    class _H(logging.Handler):
        def emit(self, record):
            records.append(record)

    h = _H(level=level)
    logger.addHandler(h)
    old = logger.level
    logger.setLevel(level)
    try:
        yield records
    finally:
        logger.removeHandler(h)
        logger.setLevel(old)


def _adapter(read_only: bool = True) -> OracleAdapter:
    return OracleAdapter(dsn=DSN, user=USER, password=PASSWORD, read_only=read_only)


@pytest.fixture(scope="module", autouse=True)
def schema():
    """Two tables with a real FK and a view, torn down after. Built through a WRITABLE adapter,
    which is itself a check that `read_only=False` is usable."""
    import oracledb

    w = _adapter(read_only=False)
    for stmt in ("DROP VIEW t_claim_v", "DROP TABLE t_claim CASCADE CONSTRAINTS",
                 "DROP TABLE t_region CASCADE CONSTRAINTS"):
        try:
            w.execute(stmt)
        except oracledb.DatabaseError:
            pass  # first run: nothing to drop
    w.execute("CREATE TABLE t_region (id NUMBER PRIMARY KEY, name VARCHAR2(20))")
    w.execute("CREATE TABLE t_claim (id NUMBER PRIMARY KEY, "
              "region_id NUMBER REFERENCES t_region(id), amount NUMBER)")
    w.execute("INSERT INTO t_region VALUES (1, 'west')")
    w.execute("INSERT INTO t_claim VALUES (1, 1, 100)")
    w.execute("CREATE VIEW t_claim_v AS SELECT id, amount FROM t_claim")
    # There is deliberately NO sleep here, and its absence is load-bearing. A read-only
    # transaction pins a snapshot and Oracle refuses to read an object whose definition changed
    # just BEFORE that transaction began (ORA-01466), so this fixture used to sleep 2s before
    # yielding -- which meant every read test
    # below ran against a schema old enough to dodge the race, and the adapter's behaviour inside
    # the window went untested by anything. `_with_cursor` retries it now, so the fixture hands
    # over tables created microseconds ago and every read test is also a test of that retry.
    # (The comment here previously pointed at a test that had been deleted for flakiness.)
    yield
    # Teardown opens a FRESH adapter rather than reusing the one that built the schema. A
    # module-scoped connection cannot survive this module: one test closes and reopens the PDB to
    # measure the open mode, and `CLOSE IMMEDIATE` kills every session including this fixture's.
    # Reusing `w` here raised DPY-1001 -- an InterfaceError, which the `DatabaseError` below does
    # not catch -- so the drops were skipped and the error surfaced as a teardown failure against a
    # test that had passed.
    t = _adapter(read_only=False)
    for stmt in ("DROP VIEW t_claim_v", "DROP TABLE t_claim CASCADE CONSTRAINTS",
                 "DROP TABLE t_region CASCADE CONSTRAINTS"):
        try:
            t.execute(stmt)
        except oracledb.DatabaseError:
            pass


# -- the Protocol ----------------------------------------------------------------------------

def test_the_dialect_is_what_the_engine_transpiles_to():
    """The engine writes its plan in duckdb and transpiles to `adapter.dialect` before running,
    so this string is what makes `LIMIT 10` become `FETCH FIRST 10 ROWS ONLY`."""
    assert _adapter().dialect == "oracle"


def test_introspect_reports_the_schemas_tables():
    tables = _adapter().introspect()
    assert "T_CLAIM" in tables and "T_REGION" in tables


def test_list_columns_reports_a_type_for_every_column():
    cols = [c for c in _adapter().list_columns() if c[0] == "T_CLAIM"]
    assert {c[1] for c in cols} == {"ID", "REGION_ID", "AMOUNT"}
    assert all(c[2] and c[2] != "unknown" for c in cols)


def test_list_columns_does_not_report_views_as_tables():
    """`catalog.introspect()` builds its entire table set from `list_columns()`, NOT from
    `introspect()` -- so a view leaking in here is recorded as a table with
    `binding_type="table"`, profiled, and carried through the snapshot. `ALL_TAB_COLUMNS`
    describes views too, so this needs the join to `all_tables` rather than an owner filter.

    Measured before the fix: `T_CLAIM_V` appeared here while `introspect()` correctly omitted it.
    """
    a = _adapter()
    assert "T_CLAIM_V" in a.view_definitions()[0][0] or any(
        v[0] == "T_CLAIM_V" for v in a.view_definitions()
    ), "the fixture view must exist, or this test proves nothing"
    assert {c[0] for c in a.list_columns()} <= set(a.introspect()), (
        "list_columns() must not report an object introspect() does not call a table"
    )


def test_foreign_keys_pairs_child_and_parent_columns():
    fks = [f for f in _adapter().foreign_keys() if f[0] == "T_CLAIM"]
    assert len(fks) == 1
    from_table, from_col, to_table, to_col, cid = fks[0]
    assert (from_table, from_col, to_table, to_col) == ("T_CLAIM", "REGION_ID", "T_REGION", "ID")
    assert cid, "the constraint id groups a composite FK's columns; it must not be empty"


def test_table_size_reads_the_statistics_oracle_gathered():
    """`table_size` reads `ALL_TAB_STATISTICS`, the table's own row, binding the name as `table_name` (Oracle reserves
    `TABLE`): after a gather it gives the rows, the average row length, the day and "not stale"; a table the dictionary
    does not show gives all None."""
    import oracledb

    from mnemiq.adapters.dictionary import TableSize

    with oracledb.connect(user=USER, password=PASSWORD, dsn=DSN) as con:
        con.cursor().callproc("DBMS_STATS.GATHER_TABLE_STATS", [USER.upper(), "T_REGION"])
    size = _adapter().table_size("T_REGION")
    assert (size.rows, size.stale) == (1, False)
    assert size.avg_row_len and size.analyzed
    assert _adapter().table_size("NO_SUCH_TABLE") == TableSize(None, None, None, None)


def test_dictionary_reads_live():
    """The statistics profile's three other reads, on two tables gathered with a histogram on every column: each column's
    statistics, a frequency histogram's endpoints (a short VARCHAR2 code has no text, only its encoded value, which
    `frequency_codes` reads back), and the single-column keys the tables declare and enforce."""
    import oracledb

    from mnemiq.enrichment.statistics import frequency_codes

    with oracledb.connect(user=USER, password=PASSWORD, dsn=DSN) as con:
        cur = con.cursor()
        for t in ("T_STATS_ORDERS", "T_STATS_LINES"):
            try:
                cur.execute(f"DROP TABLE {t} PURGE")
            except oracledb.DatabaseError:
                pass
        cur.execute("CREATE TABLE t_stats_orders (id NUMBER PRIMARY KEY, status VARCHAR2(10), "
                    "a NUMBER, b NUMBER, rate NUMBER(5,2), CONSTRAINT uk_stats_ab UNIQUE (a, b))")
        cur.execute("CREATE TABLE t_stats_lines (line_no NUMBER, sku VARCHAR2(10))")
        cur.execute("CREATE UNIQUE INDEX ix_stats_line ON t_stats_lines (line_no)")
        cur.executemany("INSERT INTO t_stats_orders VALUES (:1, :2, :3, :4, :5)",
                        [(i, "Y" if i % 10 < 7 else "N", i % 7, i, 2 if i % 10 < 6 else 2.5) for i in range(1, 1001)])
        cur.executemany("INSERT INTO t_stats_lines VALUES (:1, :2)", [(i, f"S{i % 3}") for i in range(1, 101)])
        con.commit()
        try:
            for t in ("T_STATS_ORDERS", "T_STATS_LINES"):
                cur.execute("BEGIN DBMS_STATS.GATHER_TABLE_STATS(USER, :t, method_opt => 'FOR ALL COLUMNS SIZE 254');"
                            " END;", t=t)
            a = _adapter()
            stats = {s.column: s for s in a.column_statistics("T_STATS_ORDERS")}
            assert set(stats) == {"ID", "STATUS", "A", "B", "RATE"}
            status = stats["STATUS"]
            assert (status.distinct, status.nulls, status.histogram, status.buckets, status.sample_size) == (
                2, 0, "FREQUENCY", 2, 1000)
            assert (status.low, status.high) == (b"N", b"Y")
            assert status.analyzed == a.table_size("T_STATS_ORDERS").analyzed, "one gather, one time to the second"
            assert "T" in status.analyzed
            assert a.database_charset() == "AL32UTF8"
            endpoints = a.histogram("T_STATS_ORDERS", "STATUS")
            assert [e.number for e in endpoints] == [300, 1000]
            assert frequency_codes(status, 1000, False, endpoints, "VARCHAR2", charset="AL32UTF8") == ["Y", "N"]
            # A scaled NUMBER is spelled as the driver returns the column's values, as the exact profile writes them.
            rate = stats["RATE"]
            assert rate.scale == 2
            driver = [str(r[0]) for r in cur.execute(
                "SELECT rate FROM t_stats_orders GROUP BY rate ORDER BY COUNT(*) DESC, rate")]
            assert frequency_codes(rate, 1000, False, a.histogram("T_STATS_ORDERS", "RATE"), "NUMBER") == driver
            assert driver == ["2.0", "2.5"]
            assert a.unique_columns("T_STATS_ORDERS") == frozenset({"ID"}), "the (A, B) key makes neither unique"
            assert a.unique_columns("T_STATS_LINES") == frozenset({"LINE_NO"})
            assert a.column_statistics("NO_SUCH_TABLE") == [] and a.unique_columns("NO_SUCH_TABLE") == frozenset()
        finally:
            for t in ("T_STATS_ORDERS", "T_STATS_LINES"):
                cur.execute(f"DROP TABLE {t} PURGE")


def test_view_definitions_reads_the_long_body():
    """`ALL_VIEWS.TEXT` is a LONG column, which cannot be filtered or read after another LONG in
    the same fetch. This is the wrinkle that looks trivial and is not."""
    views = {v[0]: v for v in _adapter().view_definitions()}
    assert "T_CLAIM_V" in views
    name, body, dialect = views["T_CLAIM_V"]
    assert "t_claim" in body.lower() and dialect == "oracle"


def test_view_definitions_raises_rather_than_reporting_no_views():
    """M52: `enrich_structural` wraps this call so a source that will not answer records
    `discover:views` as failed. The DuckDB adapter used to swallow every exception and return
    `[]`, so the pipeline's handler could never fire and an unreadable inventory was reported as
    a complete empty one. A bare except here would reintroduce that."""
    import oracledb

    a = _adapter()
    a._schema = "NO_SUCH_SCHEMA"
    assert a.view_definitions() == [], "an unknown owner legitimately has no views"

    a.close()  # a dead connection is 'could not ask', not 'has none'
    # `oracledb.Error`, not `DatabaseError`: a closed connection raises InterfaceError (DPY-1001),
    # which is NOT a DatabaseError subclass. The first version of this test asserted the narrower
    # class and failed on the very case it exists to pin -- the contract is that the failure
    # ESCAPES, whatever the driver calls it.
    with pytest.raises(oracledb.Error):
        a.view_definitions()


def test_execute_arrow_returns_named_columns():
    t = _adapter().execute_arrow("SELECT id, amount FROM t_claim ORDER BY id")
    assert t.column_names == ["ID", "AMOUNT"] and t.num_rows == 1


# -- read_only, which is M3's control on this adapter ------------------------------------------

def test_read_only_refuses_a_write():
    """TWO independent layers refuse this, and each is tested separately below, because the outer
    one can hide a failure of the inner one. This asserts the outer: the adapter's own gate."""
    from mnemiq.adapters.oracle import ReadOnlyViolation

    with pytest.raises(ReadOnlyViolation):
        _adapter().execute("INSERT INTO t_claim VALUES (2, 1, 200)")


def test_oracles_own_read_only_transaction_also_refuses_a_write():
    """The INNER layer, reached by going around the gate on purpose.

    The adapter's gate exists because Oracle's read-only transaction does not stop DDL. It stops
    DML perfectly well, and that is a separate guarantee worth keeping tested -- otherwise the
    gate becomes the only thing anyone checks and a lapsed SET TRANSACTION would go unnoticed
    behind it.
    """
    import oracledb

    a = _adapter()
    with a._lease() as con:
        # deliberately NOT execute(): we are testing the layer underneath the gate
        cur = a._cursor(con)
        try:
            with pytest.raises(oracledb.DatabaseError, match="ORA-01456"):
                cur.execute("INSERT INTO t_claim VALUES (2, 1, 200)")
        finally:
            cur.close()


def test_read_only_still_reads():
    """The control: a safeguard that also blocked reads would be a broken connection, not a
    read plane."""
    assert _adapter().execute("SELECT count(*) FROM t_claim") == [(1,)]


def test_the_read_only_transaction_does_not_lapse_across_statements():
    """The reason it is re-established PER STATEMENT rather than once at construction.

    `SET TRANSACTION READ ONLY` is scoped to the transaction: measured, a connection set
    read-only at construction is writable again after the first commit. Set-once is correct until
    the first transaction boundary and then silently not, which is the worst shape a safeguard
    can have.
    """
    import oracledb

    a = _adapter()
    a.execute("SELECT count(*) FROM t_claim")

    # The commit and the probe must be on the SAME leased connection, or this tests nothing: a
    # commit on one pooled connection says nothing about the transaction state of another, and
    # the probe would pass because it got a fresh session rather than because the safeguard was
    # re-entered. Under the single-connection design that was automatic; pooled, it is the whole
    # setup.
    with a._lease() as con:
        con.commit()  # the boundary that would end a construction-time SET TRANSACTION

        # Through `_cursor()`, NOT `execute()`. The adapter's read-only gate would refuse this
        # INSERT before Oracle ever saw it, so routing the probe through `execute()` would leave
        # this test green even if the transaction HAD lapsed -- the outer layer masking the very
        # failure this test exists to catch. ORA-01456 is the inner layer answering.
        cur = a._cursor(con)
        try:
            with pytest.raises(oracledb.DatabaseError, match="ORA-01456"):
                cur.execute("INSERT INTO t_claim VALUES (3, 1, 300)")
        finally:
            cur.close()


def test_a_writable_adapter_commits_so_the_row_survives_the_connection():
    """`oracledb` does not autocommit. Without the commit an approved write executes, returns
    cleanly, and is rolled back on close -- data loss reported as success. Verified from a
    SEPARATE connection, because the writing connection would see its own uncommitted row."""
    w = _adapter(read_only=False)
    assert w.execute("INSERT INTO t_claim VALUES (4, 1, 400)") == [(1,)], (
        "a DML statement must report its affected-row count -- `Runtime.write` reads it for "
        "`rows_affected` -- and must not raise DPY-1003 from fetchall()"
    )
    try:
        assert _adapter().execute("SELECT count(*) FROM t_claim WHERE id = 4") == [(1,)]
    finally:
        _adapter(read_only=False).execute("DELETE FROM t_claim WHERE id = 4")


def test_a_bounded_query_does_not_leak_its_timeout_onto_the_connection():
    """`call_timeout` is set on the CONNECTION, which outlives the call, so a leak silently bounds
    every later query on the same adapter.

    The first version acquired the cursor between setting the timeout and the `try/finally` that
    restores it, so a failure in `_cursor()` -- which issues its own `SET TRANSACTION READ ONLY`
    round trip -- left the tightened value in place forever. Setting it first also meant the
    safeguard's own setup was bounded by the timeout being installed for the query.
    """
    a = _adapter()
    a.execute_arrow("SELECT 1 FROM dual", timeout_s=5)
    # Pooled, the question is not "is this adapter's one connection still bounded" but "does the
    # next BORROWER get a bounded connection" -- and that is load-bearing rather than tidy:
    # measured, `call_timeout` SURVIVES release and re-acquire, so a driver that reset it would
    # make this assertion vacuous and it does not. A leak here bounds an unrelated later request
    # that nobody could attribute to this one.
    with a._lease() as con:
        assert con.call_timeout == 0, "a bounded query left its timeout on the pooled connection"


def test_the_timeout_is_not_left_behind_when_the_cursor_cannot_be_acquired():
    """The path that originally had no `finally` covering it.

    `_cursor()` is called before the timeout is set, so a failure there must leave the connection
    untouched. The first version of this test closed the connection to force the failure -- and
    then could not read `call_timeout` at all, because that attribute raises DPY-1001 on a closed
    connection. Failing `_cursor()` while the connection stays alive is what actually tests it.
    """
    a = _adapter()

    def boom(_con):
        raise RuntimeError("cursor acquisition failed")

    a._cursor = boom
    with pytest.raises(RuntimeError):
        a.execute_arrow("SELECT 1 FROM dual", timeout_s=5)
    # The lease's `finally` is what covers this now, rather than a save/restore that had to be
    # correct on every path. The connection went back to the pool, so the assertion is about what
    # the next borrower receives.
    del a._cursor
    with a._lease() as con:
        assert con.call_timeout == 0, "a failed acquisition left the pooled connection bounded"


# Slow and nothing else: 0.4 s a row for eight rows, under a 1 s bound. The server does not answer
# the driver's break within the bound either, so the driver closes the connection (DPY-4011).
_SLOW = ("WITH FUNCTION slow(n NUMBER) RETURN NUMBER IS BEGIN DBMS_SESSION.SLEEP(0.4); RETURN n; "
         "END; SELECT slow(level) AS n FROM dual CONNECT BY level <= 8")

_TIME_OUT_THEN_ASK_AGAIN = """
import os, sys
import oracledb
from mnemiq.adapters.oracle import OracleAdapter
dsn, user, pw = (os.environ[f"MNEMIQ_ORACLE_TEST_{k}"] for k in ("DSN", "USER", "PASSWORD"))
if sys.argv[1] == "pooled":
    adapter = OracleAdapter(dsn=dsn, user=user, password=pw)
else:
    adapter = OracleAdapter.over(oracledb.connect(user=user, password=pw, dsn=dsn), oracledb, schema=user)
try:
    adapter.execute_arrow(sys.argv[2], timeout_s=1.0)
    print("first: no fault")
except Exception as exc:
    driver = exc if isinstance(exc, oracledb.Error) else exc.__cause__
    print("first:", driver.args[0].full_code, "raised as", type(exc).__name__)
try:
    print("then:", adapter.execute_arrow("SELECT 1 FROM dual").num_rows, "row")
except Exception as exc:
    print("then:", exc.args[0].full_code if isinstance(exc, oracledb.Error) else type(exc).__name__)
"""


def _time_out_then_ask_again(shape: str) -> str:
    """`_TIME_OUT_THEN_ASK_AGAIN` over `_SLOW` in a subprocess, so a crash is the calling test's
    failure rather than the suite's end; its output, once it exits cleanly."""
    import subprocess
    import sys

    import mnemiq

    env = {**os.environ, "MNEMIQ_ORACLE_TEST_DSN": DSN, "MNEMIQ_ORACLE_TEST_USER": USER,
           "MNEMIQ_ORACLE_TEST_PASSWORD": PASSWORD,
           # the code under test, whatever the subprocess's own path would find
           "PYTHONPATH": os.path.dirname(os.path.dirname(mnemiq.__file__))}
    run = subprocess.run([sys.executable, "-c", _TIME_OUT_THEN_ASK_AGAIN, shape, _SLOW],
                         capture_output=True, text=True, timeout=120, env=env)
    assert run.returncode == 0, f"exit {run.returncode}\n{run.stdout}{run.stderr[-2000:]}"
    # The precondition: a driver that cancelled in time raises DPY-4024, closes nothing, and
    # would pass on the code that crashed.
    assert "first: DPY-4011" in run.stdout, run.stdout
    return run.stdout


@pytest.mark.parametrize("shape, then", [("pooled", "then: 1 row"),
                                         ("borrowed", "then: ConnectionUnusable")])
def test_a_timeout_that_closes_the_connection_does_not_end_the_process(shape, then):
    """python-oracledb 4.0.2 segfaults when `call_timeout` is set on a connection it closed after
    an unanswered break, and the lease set it in its cleanup: one slow query ended the process for
    every caller. A pool replaces the closed connection; a borrowed one is the caller's, and the
    next call is refused without touching it, as the source's."""
    out = _time_out_then_ask_again(shape)
    assert then in out, out


@pytest.mark.parametrize("shape", ["pooled", "borrowed"])
def test_a_slow_query_the_driver_closes_at_its_bound_is_a_timeout(shape):
    """The driver closes the connection when its own bound ended the call and the break went
    unanswered, and says so on DPY-4011's second line (`_BOUND_ENDED_CLOSING`). That is the
    bound's end, so the caller hears `QueryTimedOut`, where any other DPY-4011 is the source's."""
    out = _time_out_then_ask_again(shape)
    assert "first: DPY-4011 raised as QueryTimedOut" in out, out


# `test_a_read_only_adapter_cannot_read_a_table_created_this_instant` lived here and is REMOVED,
# not moved. The behaviour is real and measured -- a read-only transaction pins a snapshot and
# Oracle refuses to read an object whose definition changed just before it began, ORA-01466 (NOT
# "DDL newer than the snapshot": that phrasing was retracted, see `_cursor`) -- and the window is
# SUB-SECOND, so
# the test passed 3/3 in isolation and failed inside the full suite, where the preceding fixtures
# had spent long enough for the window to close. A test whose verdict depends on how fast the
# suite ahead of it ran is worse than no test: it fails intermittently and teaches people to
# re-run rather than read. The measurement is recorded in `OracleAdapter._cursor`'s docstring,
# where it cannot flake.


# -- M57: can this connection be trusted to have VPD applied to it? ----------------------------

@pytest.fixture
def vpd():
    """A table with two rows and a VPD policy admitting one. Torn down after.

    `DBMS_RLS` and `CREATE ANY CONTEXT` must be granted to the test user; the module skips
    cleanly if the policy cannot be created, because a VPD-less instance cannot exercise this.
    """
    import oracledb

    w = _adapter(read_only=False)
    try:
        w.execute("BEGIN DBMS_RLS.DROP_POLICY('APPUSER','T_VPD','P'); END;")
    except oracledb.DatabaseError:
        pass
    try:
        w.execute("DROP TABLE t_vpd")
    except oracledb.DatabaseError:
        pass
    w.execute("CREATE TABLE t_vpd (id NUMBER, region VARCHAR2(10))")
    w.execute("INSERT INTO t_vpd VALUES (1,'west')")
    w.execute("INSERT INTO t_vpd VALUES (2,'east')")
    w.execute("CREATE OR REPLACE FUNCTION t_west_f(s VARCHAR2, o VARCHAR2) "
              "RETURN VARCHAR2 AS BEGIN RETURN 'region = ''west'''; END;")
    w.execute("CREATE OR REPLACE FUNCTION t_null_f(s VARCHAR2, o VARCHAR2) "
              "RETURN VARCHAR2 AS BEGIN RETURN NULL; END;")
    w.execute("CREATE OR REPLACE FUNCTION t_empty_f(s VARCHAR2, o VARCHAR2) "
              "RETURN VARCHAR2 AS BEGIN RETURN ''; END;")

    def attach(fn):
        try:
            w.execute("BEGIN DBMS_RLS.DROP_POLICY('APPUSER','T_VPD','P'); END;")
        except oracledb.DatabaseError:
            pass
        w.execute(f"BEGIN DBMS_RLS.ADD_POLICY(object_schema=>'APPUSER',object_name=>'T_VPD',"
                  f"policy_name=>'P',function_schema=>'APPUSER',policy_function=>'{fn}',"
                  f"statement_types=>'SELECT'); END;")

    try:
        attach("T_WEST_F")
    except oracledb.DatabaseError as exc:
        pytest.skip(f"this instance cannot create a VPD policy: {exc}")
    # No sleep. There was a `time.sleep(2)` here for ORA-01466, and it was load-bearing: measured,
    # DBMS_RLS.ADD_POLICY followed by an immediate UNRETRIED read hit the race 12 times out of 12.
    # `_with_cursor` covers it now, so every VPD test below reads through a policy attached
    # microseconds earlier and is therefore also a live test of that retry. Three more sleeps of
    # the same kind were removed with this one; a review asked why one was going and three were
    # staying, and the honest answer was that all four should go.
    yield attach
    try:
        w.execute("BEGIN DBMS_RLS.DROP_POLICY('APPUSER','T_VPD','P'); END;")
    except oracledb.DatabaseError:
        pass
    w.execute("DROP TABLE t_vpd")


def test_a_policy_actually_restricts_the_rows(vpd):
    """The control the rest of this section rests on: without it, a `bypassing` verdict could not
    be distinguished from a policy that never worked."""
    assert _adapter().execute("SELECT count(*) FROM t_vpd") == [(1,)], "2 rows exist; 1 is visible"


def test_partial_coverage_is_not_reported_as_attached(vpd):
    """The fixture schema has several tables and a policy on one, which is the ordinary state of
    a schema mid-rollout -- and the honest verdict is `partial`, not `attached`.

    A schema-level policy COUNT reported `attached` here while the tables without a policy
    returned every row: measured, a policy on one table and none on the queried one gave
    `attached` for a query that was completely ungoverned. Coverage is per table now, and the
    reason string carries the numbers because "1 of 4 governed" is what an operator acts on.
    """
    verdict, reason = _adapter().assert_enforcing()
    assert verdict == "partial", "some tables are governed and some are not"
    assert "ungoverned" in reason


@pytest.mark.parametrize("inert_fn", ["T_NULL_F", "T_EMPTY_F"])
def test_attached_is_not_a_claim_of_enforcement(vpd, inert_fn):
    """The finding, and the reason this is not a port of the Postgres check.

    A VPD policy function returning NULL -- or `''`, which is why both are parametrised rather
    than one measured and the other asserted in prose -- yields no predicate, all rows, while
    `ALL_POLICIES` still reports it `enable = 'YES'`. So the catalog cannot distinguish an enforcing policy from
    an inert one, and `attached` must never be read as "enforcing". This test pins the gap rather
    than pretending the check closes it: the verdict is UNCHANGED while enforcement is gone.
    """
    enforcing_verdict, _ = _adapter().assert_enforcing()
    assert _adapter().execute("SELECT count(*) FROM t_vpd") == [(1,)], "the policy restricts"

    vpd(inert_fn)
    assert _adapter().execute("SELECT count(*) FROM t_vpd") == [(2,)], \
        f"{inert_fn} restricts nothing: an inert policy function yields no predicate"

    inert_verdict, reason = _adapter().assert_enforcing()
    assert inert_verdict == enforcing_verdict, (
        "the verdict is IDENTICAL while enforcement is gone -- that is the finding. The catalog "
        "reports the inert policy enabled, so enumerating it cannot tell the two apart"
    )
    assert "not proof of enforcement" in reason.lower(), \
        "the verdict must say what it cannot establish, since the catalog cannot tell"


def test_no_policy_at_all_is_unverifiable_not_ok():
    """A third state, not an acceptance -- the same shape as the Postgres check's
    `rls_tables = 0`. An owner with no policies has nothing enforcing row security."""
    a = _adapter()
    a._schema = "NOBODY_OWNS_THIS"
    verdict, _ = a.assert_enforcing()
    assert verdict == "unverifiable"


# The bypass verdicts need a principal that actually bypasses, which needs an admin connection to
# create. Without one these skip -- and that skip is itself the finding: mutation showed that
# neutering the EXEMPT ACCESS POLICY refusal broke NOTHING in the suite as first written, because
# every test connected as a principal that could not bypass. The verdict that matters most was
# the one verified least.

ADMIN_USER = os.environ.get("MNEMIQ_ORACLE_TEST_ADMIN_USER")
ADMIN_PASSWORD = os.environ.get("MNEMIQ_ORACLE_TEST_ADMIN_PASSWORD")
needs_admin = pytest.mark.skipif(
    not (ADMIN_USER and ADMIN_PASSWORD),
    reason="set MNEMIQ_ORACLE_TEST_ADMIN_{USER,PASSWORD} to exercise the bypass verdicts",
)



def _drop_user(cur, username):
    """Drop a throwaway test user, or RAISE saying what is left behind.

    ONE implementation, because there were two and the second silently reacquired the flaw the
    first had just been hardened against: a teardown that gives up quietly leaves a standing
    privilege behind while reporting success. These users hold EXEMPT ACCESS POLICY or own
    governed tables, so a leak is not untidiness.

    `DROP USER` raises ORA-01940 while any session is open, so the sessions are killed on the
    second attempt rather than waited out -- a test that failed before closing its own connection
    would otherwise leak deterministically. ORA-01918, "user does not exist", is treated as
    SUCCESS: the postcondition is that no such user remains, and one that was never created meets
    it. That also makes this callable as a pre-test clean slate, not only as a teardown.

    **It warns rather than raises when another exception is already propagating**, and the two
    call sites reach that safely by different routes -- which is worth stating, because the
    obvious reading is wrong.

    From a plain `try/finally` inside a test body, a raise REPLACES the exception that brought us
    in: the real failure survives only as a chained `__context__`. `sys.exc_info()` is populated
    there, so the guard fires and the leak degrades to a warning. Verified.

    From a generator FIXTURE teardown, `sys.exc_info()` is `(None, None, None)` even when the
    test failed -- verified against this repo's pytest -- so the guard does NOT fire and this
    raises. That is correct, and not by luck: pytest reports a teardown error SEPARATELY from the
    test failure, so a double failure prints both `FAILED ... THE REAL TEST FAILURE` and
    `ERROR at teardown ... FAILED TO DROP`. Nothing is masked, and the leak keeps its own line.

    So the guard is load-bearing at one site and inert at the other, deliberately. A review found
    the inert half and predicted masking; the masking does not happen, but the reasoning in this
    docstring did not survive contact with either fact and has been rewritten to the measurements.
    """
    import sys
    import warnings

    import oracledb

    last = None
    for attempt in range(3):
        try:
            cur.execute(f"DROP USER {username} CASCADE")
            cur.connection.commit()
            return
        except oracledb.DatabaseError as exc:
            # ORA-01918, "user does not exist", is SUCCESS. This function's postcondition is that
            # no such user is left behind, and a user that was never created satisfies it. Raising
            # here made the helper usable only in teardown, so a test that also wanted a clean
            # slate BEFORE creating its user could not call it -- and one did, passing on the run
            # where a previous run had leaked and failing on the run where it had not.
            # By CODE, not by substring, for the reason `_is_ddl_race` gives in its own docstring:
            # a rendered message that merely quotes the number would satisfy a substring test, and
            # returning here on a wrapped error whose top-level failure is something else would
            # report "user gone" while it is still there -- the exact postcondition this function
            # exists to guarantee. The string is kept only as a fallback for an error re-raised
            # without the driver's error object.
            #
            # **Deliberately NARROWER than `_is_ddl_race`, which falls back unconditionally**, and
            # the asymmetry is about consequence rather than style. A false positive there costs a
            # retry. A false positive HERE declares a privileged account gone -- these users hold
            # EXEMPT ACCESS POLICY or own governed tables -- and reports a clean teardown while
            # the leak stands. A review asked for the two to be made identical; they were, and the
            # gate then blocked it for reintroducing exactly this. Same shape, different blast
            # radius, so they stay different on purpose.
            err = exc.args[0] if exc.args else None
            if getattr(err, "code", None) == 1918 or (
                err is None and "ORA-01918" in str(exc)
            ):
                return
            last = exc
            if attempt == 1:
                for sid, serial in cur.execute(
                    "SELECT sid, serial# FROM v$session WHERE username = :u",
                    u=username.upper(),
                ).fetchall():
                    try:
                        cur.execute(f"ALTER SYSTEM KILL SESSION '{sid},{serial}' IMMEDIATE")
                    except oracledb.DatabaseError:
                        pass
            time.sleep(1)
    message = (
        f"FAILED TO DROP the test user {username}, which this suite grants privileges to. "
        f"Remove it by hand: DROP USER {username} CASCADE. Underlying error: {last}"
    )
    if sys.exc_info()[0] is not None:  # something else is already failing; do not mask it
        warnings.warn(message, stacklevel=2)
        return
    raise AssertionError(message)


@pytest.fixture
def exempt_principal(vpd):
    """A throwaway user holding EXEMPT ACCESS POLICY, granted SELECT on the fixture table.

    Depends on `vpd` so the table exists before the grant: without the grant the principal gets
    ORA-00942 and the test proves nothing about bypassing -- it would fail for the one reason
    that is not the subject.
    """
    import oracledb

    admin = oracledb.connect(user=ADMIN_USER, password=ADMIN_PASSWORD, dsn=DSN,
                             mode=oracledb.AUTH_MODE_SYSDBA)
    cur = admin.cursor()
    for stmt in ("DROP USER t_exempt CASCADE",):
        try:
            cur.execute(stmt)
        except oracledb.DatabaseError:
            pass
    cur.execute("CREATE USER t_exempt IDENTIFIED BY pw")
    cur.execute("GRANT CREATE SESSION TO t_exempt")
    cur.execute("GRANT EXEMPT ACCESS POLICY TO t_exempt")
    cur.execute("GRANT SELECT ON appuser.t_vpd TO t_exempt")
    admin.commit()
    yield "t_exempt", "pw"
    try:
        _drop_user(cur, "t_exempt")
    finally:
        admin.close()


@needs_admin
def test_a_principal_with_exempt_access_policy_is_refused(vpd, exempt_principal):
    """The verdict the whole check exists for, and the one mutation proved untested.

    Measured: this principal reads 2 of 2 rows through a policy admitting 1, so the bypass is
    real and not merely a privilege on paper. `SESSION_PRIVS` is the test rather than a role
    name -- an owner and a DBA-role user both showed 0 here and both had VPD applied.
    """
    user, pw = exempt_principal
    a = OracleAdapter(dsn=DSN, user=user, password=pw, schema="APPUSER")
    try:
        assert a.execute("SELECT count(*) FROM appuser.t_vpd") == [(2,)], \
            "the fixture policy admits 1 row; seeing 2 is what makes this a bypass"
        verdict, reason = a.assert_enforcing()
        assert verdict == "bypassing"
        assert "EXEMPT ACCESS POLICY" in reason
    finally:
        a.close()  # DROP USER in teardown fails while this session is open


@needs_admin
def test_a_sysdba_connection_is_refused(vpd):
    """SYS holds EXEMPT ACCESS POLICY implicitly, so the ONE privilege test catches it.

    There is no separate ISDBA check: an earlier draft had one, mutation showed removing it broke
    nothing, and probing showed the branch was unreachable -- every `AS SYSDBA` connection becomes
    `SESSION_USER = SYS` and holds the privilege. This test exists because that reasoning is only
    as good as the case that exercises it.
    """
    import oracledb

    a = OracleAdapter.over(
        oracledb.connect(user=ADMIN_USER, password=ADMIN_PASSWORD, dsn=DSN,
                         mode=oracledb.AUTH_MODE_SYSDBA),
        oracledb, schema="APPUSER",
    )
    try:
        assert a.execute("SELECT count(*) FROM appuser.t_vpd") == [(2,)]
        verdict, _ = a.assert_enforcing()
        assert verdict == "bypassing"
    finally:
        a.close()


def test_a_policy_that_does_not_apply_to_select_is_not_counted_as_governing(vpd):
    """`ALL_POLICIES.SEL` is the filter, and mutation showed it was the untested one.

    A VPD policy can be attached for UPDATE or DELETE only -- `sel = 'NO'` -- and it restricts no
    SELECT whatsoever. Counting it as governing would report a table as covered while every read
    returns every row: the same false positive as counting policies per schema, one column over.

    Oracle quirk worth knowing: `statement_types => 'INSERT'` and any combination containing
    INSERT is rejected with ORA-28104, while 'UPDATE', 'DELETE' and 'UPDATE,DELETE' are accepted.
    So this shape is reachable, which is why the filter is not dead code the way the removed
    `ISDBA` branch was.
    """
    import oracledb

    w = _adapter(read_only=False)
    try:
        w.execute("BEGIN DBMS_RLS.DROP_POLICY('APPUSER','T_VPD','P'); END;")
    except oracledb.DatabaseError:
        pass
    w.execute("BEGIN DBMS_RLS.ADD_POLICY(object_schema=>'APPUSER',object_name=>'T_VPD',"
              "policy_name=>'P',function_schema=>'APPUSER',policy_function=>'T_WEST_F',"
              "statement_types=>'UPDATE'); END;")

    a = _adapter()
    assert a.execute("SELECT count(*) FROM t_vpd") == [(2,)], \
        "an UPDATE-only policy restricts no SELECT -- both rows are visible"
    sel = a.execute("SELECT sel FROM all_policies WHERE object_name = 'T_VPD'")[0][0]
    assert sel == "NO", "the fixture must produce a non-SELECT policy, or this proves nothing"

    verdict, reason = a.assert_enforcing()
    # EXACTLY `unverifiable`, not `in (unverifiable, partial)`. The first version accepted both
    # and mutation proved it worthless: with the filter this policy counts 0 governed tables, and
    # WITHOUT it 1 -- but the schema has other ungoverned tables either way, so both land on
    # `partial` and an `in` assertion passes with the filter removed. The count is the only thing
    # that discriminates, so the count is what this asserts.
    assert verdict == "unverifiable", (
        f"an UPDATE-only policy must contribute NOTHING to SELECT coverage, leaving zero governed "
        f"tables; got {verdict} -- {reason}"
    )


@needs_admin
def test_full_coverage_reports_attached():
    """The terminal branch, `governed == tables`, which shipped untested when coverage went
    per-table: the test that used to reach `attached` was replaced by the `partial` one and
    nothing drove the schema into full coverage.

    It needs a schema where EVERY visible table is governed, which the shared fixture schema is
    not -- so this builds a throwaway owner with exactly one table and one SELECT policy. That is
    also the honest boundary: `attached` means what it says only when nothing is left out.

    It does NOT take the `vpd` fixture. An earlier version declared it and never used it: the
    coverage query filters `all_tables WHERE owner = :owner`, so APPUSER's state cannot reach
    this schema. That coupling bought nothing and inherited `vpd`'s ability to skip.
    """
    import oracledb

    admin = oracledb.connect(user=ADMIN_USER, password=ADMIN_PASSWORD, dsn=DSN,
                             mode=oracledb.AUTH_MODE_SYSDBA)
    cur = admin.cursor()
    try:
        cur.execute("DROP USER t_full CASCADE")
    except oracledb.DatabaseError:
        pass
    cur.execute("CREATE USER t_full IDENTIFIED BY pw QUOTA UNLIMITED ON users")
    cur.execute("GRANT CREATE SESSION, CREATE TABLE, CREATE PROCEDURE TO t_full")
    cur.execute("GRANT EXECUTE ON DBMS_RLS TO t_full")
    admin.commit()

    owner = OracleAdapter(dsn=DSN, user="t_full", password="pw", read_only=False)
    try:
        owner.execute("CREATE TABLE only_t (id NUMBER, region VARCHAR2(10))")
        owner.execute("INSERT INTO only_t VALUES (1,'west')")
        owner.execute("INSERT INTO only_t VALUES (2,'east')")
        owner.execute("CREATE OR REPLACE FUNCTION f_west(s VARCHAR2, o VARCHAR2) "
                      "RETURN VARCHAR2 AS BEGIN RETURN 'region = ''west'''; END;")
        owner.execute("BEGIN DBMS_RLS.ADD_POLICY(object_schema=>'T_FULL',object_name=>'ONLY_T',"
                      "policy_name=>'P',function_schema=>'T_FULL',policy_function=>'F_WEST',"
                      "statement_types=>'SELECT'); END;")

        reader = OracleAdapter(dsn=DSN, user="t_full", password="pw")
        assert reader.execute("SELECT count(*) FROM only_t") == [(1,)], \
            "the policy must actually restrict, or `attached` would be meaningless here"
        verdict, reason = reader.assert_enforcing()
        assert verdict == "attached", reason
        assert "all 1 visible tables" in reason
        assert "not proof of enforcement" in reason.lower(), \
            "even full coverage must disclaim: an inert policy function is reported enabled"
        reader.close()
    finally:
        owner.close()
        try:
            _drop_user(cur, "t_full")
        finally:
            admin.close()


def test_a_table_created_this_instant_is_readable_through_the_read_only_adapter():
    """The property the ORA-01466 retry exists for, asserted where it can be asserted honestly.

    An end-to-end enrich against a schema created moments earlier had EVERY table fail to profile,
    and the pipeline's fail-soft handler excluded each one and returned a snapshot reporting
    success with zero columns. "Provision the schema, then enrich" is what a migration pipeline
    does, so the window is reachable in production, not just in a test.

    This asserts the READ SUCCEEDS, never that the race fired. The inverse test -- that an
    unretried read fails inside the window -- was written once and deleted: the window is
    sub-second, so its verdict depended on how long the preceding tests took. The retry's own
    branches are covered deterministically in test_oracle_ddl_race.py with a synthetic ORA-01466.
    """
    import oracledb

    w = _adapter(read_only=False)
    try:
        w.execute("DROP TABLE t_fresh")
    except oracledb.DatabaseError:
        pass
    w.execute("CREATE TABLE t_fresh (id NUMBER)")
    w.execute("INSERT INTO t_fresh VALUES (7)")
    try:
        assert _adapter().execute("SELECT id FROM t_fresh") == [(7,)]
    finally:
        try:
            w.execute("DROP TABLE t_fresh")
        except oracledb.DatabaseError:
            pass


def test_the_real_drivers_ora_01466_is_recognised_by_the_retrys_predicate(vpd):
    """Ties the synthetic tests to the real driver: same error, same recogniser.

    `test_oracle_ddl_race.py` drives every retry branch with a fake exception, which proves the
    logic and NOT that the driver raises what the fake imitates. DBMS_RLS.ADD_POLICY followed by
    an immediate read provokes the real thing reliably -- 12/12 when measured -- so this re-attaches
    the policy and then reads through `_cursor()` directly, bypassing the retry, to inspect what
    comes back.

    It takes the `vpd` fixture rather than building its own policy. The first version of this test
    did the latter, and T_VPD did not exist at that point, so ADD_POLICY failed and the test
    reported a benign-looking SKIP on every run -- proving nothing while appearing to have had its
    chance. The fixture already skips cleanly on a VPD-less instance, which is the difference
    between "this instance cannot" and "the window did not open".
    """
    import oracledb

    from mnemiq.adapters.oracle import _is_ddl_race

    vpd("T_WEST_F")  # re-attach: the read below must land in the window this opens
    a = _adapter()
    with a._lease() as con:
        cur = a._cursor(con)  # deliberately NOT _with_cursor: we want the raw failure
        try:
            cur.execute("SELECT count(*) FROM t_vpd")
            cur.fetchall()
            pytest.skip("the DDL race did not fire on this run; nothing to inspect")
        except oracledb.DatabaseError as exc:
            assert _is_ddl_race(exc), f"the retry would not have recognised this: {exc}"
            assert exc.args[0].full_code == "ORA-01466"
            assert exc.args[0].code == 1466
        finally:
            cur.close()


# -- read_only against DDL, and the proof seam ---------------------------------------------------

@pytest.mark.parametrize("stmt", [
    "DROP TABLE t_region",
    "TRUNCATE TABLE t_region",
    "CREATE TABLE t_should_not_exist (id NUMBER)",
    "ALTER TABLE t_region ADD (extra NUMBER)",
    "GRANT SELECT ON t_region TO PUBLIC",
    "INSERT INTO t_region VALUES (9, 'north')",
    "  /* comment */ -- and a line comment\n  DROP TABLE t_region",
    "BEGIN EXECUTE IMMEDIATE 'DROP TABLE t_region'; END;",
])
def test_a_read_only_adapter_refuses_everything_that_is_not_a_read(stmt):
    """**Oracle's own read-only transaction does not stop DDL**, so this gate is not defence in
    depth -- it is the only thing enforcing the claim the constructor makes.

    Measured through this adapter with `read_only=True` before the gate existed: `INSERT` was
    refused by Oracle (ORA-01456) while `CREATE TABLE`, `TRUNCATE TABLE` and `DROP TABLE` all ran
    with no error and the table was gone afterwards. DDL performs an implicit COMMIT, which ends
    the read-only transaction, and then executes. A read plane whose backstop a DROP walks through
    is what **M3** is about.

    The comment-prefixed case is here because a prefix scan a comment can hide DDL behind is not a
    gate, and the PL/SQL block because `EXECUTE IMMEDIATE` is the obvious way around a check that
    only looks at the outermost verb.
    """
    from mnemiq.adapters.oracle import ReadOnlyViolation

    with pytest.raises(ReadOnlyViolation):
        _adapter().execute(stmt)
    assert "T_REGION" in _adapter().introspect(), "the table must still be there"


def test_a_read_only_adapter_still_reads():
    ro = _adapter()
    assert ro.execute("SELECT count(*) FROM t_region") == [(1,)]
    assert ro.execute("WITH c AS (SELECT 1 x FROM dual) SELECT x FROM c") == [(1,)]
    assert ro.execute_arrow("SELECT id FROM t_region").num_rows == 1


def test_validate_accepts_a_good_statement_and_rejects_by_the_sources_own_reason():
    """`EXPLAIN <sql>` is ORA-02000 on Oracle and `EXPLAIN PLAN FOR <sql>` writes to PLAN_TABLE,
    so it is ORA-01456 on the read-only adapter that does the proving. Both measured."""
    import oracledb

    ro = _adapter()
    ro.validate("SELECT id FROM t_region")  # must not raise

    for sql, code in [("SELECT nope FROM t_region", "ORA-00904"),
                      ("SELECT id FROM no_such_table_here", "ORA-00942"),
                      ("SELECT FROM WHERE", "ORA-00936")]:
        with pytest.raises(oracledb.DatabaseError) as exc:
            ro.validate(sql)
        assert code in str(exc.value)


def test_validate_does_not_execute_what_it_validates():
    w = _adapter(read_only=False)
    before = w.execute("SELECT count(*) FROM t_region")
    w.validate("INSERT INTO t_region VALUES (7, 'south')")
    w.validate("UPDATE t_region SET name = 'nowhere'")
    w.validate("DELETE FROM t_region")
    assert w.execute("SELECT count(*) FROM t_region") == before
    assert w.execute("SELECT name FROM t_region WHERE id = 1") == [("west",)]


@pytest.mark.parametrize("stmt", ["DROP TABLE t_region", "CREATE TABLE t_nope (id NUMBER)",
                                  "TRUNCATE TABLE t_region", "BEGIN NULL; END;"])
def test_validate_refuses_ddl_because_oracles_parser_executes_it(stmt):
    """**`cursor.parse()` EXECUTES DDL.** Measured: parsing a CREATE returned without error and the
    table existed afterwards, INSIDE a read-only transaction, because the DDL's implicit commit
    ends that transaction first. A validation seam that runs what it is asked to check is worse
    than no validation, so the allowlist is what stands between the two -- on the WRITABLE adapter
    too, which is why this runs there.
    """
    from mnemiq.adapters.oracle import ReadOnlyViolation

    with pytest.raises(ReadOnlyViolation):
        _adapter(read_only=False).validate(stmt)
    assert "T_REGION" in _adapter().introspect()
    assert "T_NOPE" not in _adapter().introspect()


def test_the_decider_proof_path_approves_a_valid_oracle_plan():
    """The end-to-end gap: the adapter's tests never traversed `prove`, and the deciders' tests
    use adapters that speak EXPLAIN, so an Oracle plan being refused before execution was invisible
    to both. This is the one assertion that would have failed."""
    from mnemiq.sql.prove import prove

    assert prove(_adapter(), "SELECT id FROM t_region") is None
    refused = prove(_adapter(), "SELECT id FROM ghost_table")
    assert refused is not None
    # `source_detail`, not `message`. The source's own words moved out of the caller-facing
    # sentence when M94 split them: `plan_query` forwards `message` as a deferral reason, and an
    # Oracle exception is made of the caller's schema. This assertion kept naming `message` and
    # went red the day that landed, because no CI job has an Oracle to run it against -- the
    # first time it ran after the split was here, months later.
    assert "ORA-00942" in refused.source_detail
    assert "ORA-00942" not in refused.message, "the source's words stay out of the wire text"


def test_concurrent_reads_through_one_adapter_do_not_corrupt_each_other():
    """The deployed shape: ONE Runtime, one adapter, one connection, FastAPI's worker threadpool.

    This adapter mutates CONNECTION-wide state per statement -- `rollback()` then
    `SET TRANSACTION READ ONLY`, and `call_timeout` in `execute_arrow` -- so interleaving is not a
    slow path but a wrong one. Measured with the lock removed and everything else identical:
    **363 failures** across 8 threads, every one `ORA-01453: SET TRANSACTION must be first
    statement of transaction`, i.e. one thread's rollback landing inside another's setup. With the
    lock, 0.

    Only the passing side is asserted, because the control's failure count depends on scheduling.
    The control is recorded here rather than run: a test that needs a race to occur to pass is the
    flaky shape this file has already deleted one test for.
    """
    import threading

    a = _adapter()
    errors: list[str] = []
    counts: list[int] = []

    def go():
        for _ in range(15):
            try:
                counts.append(a.execute("SELECT count(*) FROM t_region")[0][0])
                a.execute_arrow("SELECT id FROM t_region", timeout_s=10.0)
            except Exception as exc:  # noqa: BLE001 - the point is that NOTHING escapes
                errors.append(f"{type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=go) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert set(counts) == {1}, "every read must see the same committed state"
    with a._lease() as con:
        assert con.call_timeout == 0, "a bounded query must not leave a pooled connection bounded"


def test_the_read_only_gate_does_not_stop_a_write_reached_through_plsql():
    """**A known, measured hole, pinned so it cannot be forgotten or silently "fixed" wrongly.**

    `_refuse_unless_read` stops direct DML and DDL and is the only thing that stops DDL. It cannot
    stop this: a function declared `PRAGMA AUTONOMOUS_TRANSACTION` runs in its OWN transaction, so
    the read-only one never applies to it. A function WITHOUT the pragma is stopped by Oracle
    itself (ORA-14551), so the pragma is the whole of the gap.

    The second half is why no statement check can close it: the call is wrapped in a VIEW, so the
    SQL this adapter sees is `SELECT n FROM v_sneaky` and contains no function name at all.
    Parsing for callables would not find it. Privilege is the control that works, which is what
    `assert_read_only` reports on and what `test_assert_read_only_says_the_gate_is_the_only_basis`
    covers.

    If this test ever starts FAILING, the hole has closed and that is good news -- but read
    `assert_read_only` before deleting it, because the likeliest cause is the test principal losing
    a privilege rather than the gate gaining a power.
    """
    import oracledb

    w = _adapter(read_only=False)
    for stmt in ("DROP VIEW v_sneaky", "DROP FUNCTION f_auto", "DROP TABLE se_probe"):
        try:
            w.execute(stmt)
        except oracledb.DatabaseError:
            pass
    w.execute("CREATE TABLE se_probe (id NUMBER)")
    w.execute("CREATE OR REPLACE FUNCTION f_auto RETURN NUMBER AS "
              "  PRAGMA AUTONOMOUS_TRANSACTION; "
              "BEGIN INSERT INTO se_probe VALUES (1); COMMIT; RETURN 1; END;")
    w.execute("CREATE VIEW v_sneaky AS SELECT f_auto AS n FROM dual")
    try:
        assert w.execute("SELECT count(*) FROM se_probe") == [(0,)]
        _adapter().execute("SELECT n FROM v_sneaky")  # the gate allows it: it is a SELECT
        assert w.execute("SELECT count(*) FROM se_probe") == [(1,)], (
            "the write did NOT happen -- if this is a real fix, update assert_read_only and this "
            "docstring; if the test principal merely lost a privilege, the hole is still open"
        )
    finally:
        for stmt in ("DROP VIEW v_sneaky", "DROP FUNCTION f_auto", "DROP TABLE se_probe"):
            try:
                w.execute(stmt)
            except oracledb.DatabaseError:
                pass


def test_assert_read_only_says_the_gate_is_the_only_basis_when_the_principal_can_write():
    """The reachable question at boot: not "is the gate on" but "could this connection write".

    The test user owns its schema, which is the common deployment shape and the one where the
    PL/SQL hole above is reachable.
    """
    verdict, detail = _adapter().assert_read_only()
    assert verdict == "gate_only"
    assert "CAN write" in detail and "AUTONOMOUS_TRANSACTION" in detail
    # It must name the narrowing AND refuse to call it sufficient. The earlier version of this
    # assertion required the string "SELECT and nothing else" and called it "the deployment fix" --
    # encoding, in a test, the premise that a SELECT-only principal cannot cause a write. Measured
    # false: one holding SELECT on a single view inserted a row.
    assert "Narrowing this principal to SELECT" in detail
    assert "does NOT make the connection unable to cause one" in detail
    assert "DATABASE's to enforce" in detail


def test_assert_read_only_does_not_answer_for_a_writable_adapter():
    verdict, _ = _adapter(read_only=False).assert_read_only()
    assert verdict == "writable"


@needs_admin
def test_assert_read_only_sees_dml_granted_through_a_role():
    """Role-granted DML is invisible to `user_tab_privs`, and it is the enterprise-standard shape.

    Measured on a principal owning nothing, holding INSERT/UPDATE/DELETE through a role:
    `user_tab_privs` returned **0 rows at all** -- not merely zero for `grantee = SESSION_USER` --
    while `role_tab_privs` joined to `session_roles` returned 3, and the principal could in fact
    insert. `session_privs` resolves roles, so the original single query had one half role-aware
    and the other not, and would have reported `constrained` for a connection that can write.

    A review found this. The half that was wrong is the half that reads object privileges, which
    is the half that matters for a read plane.
    """
    import oracledb

    owner = _adapter(read_only=False)
    for stmt in ("DROP TABLE role_target",):
        try:
            owner.execute(stmt)
        except oracledb.DatabaseError:
            pass
    owner.execute("CREATE TABLE role_target (id NUMBER)")

    admin = oracledb.connect(user=ADMIN_USER, password=ADMIN_PASSWORD, dsn=DSN,
                             mode=oracledb.AUTH_MODE_SYSDBA)
    cur = admin.cursor()
    try:
        cur.execute("DROP ROLE writer_role")
    except oracledb.DatabaseError:
        pass
    _drop_user(cur, "role_probe")
    probe = None
    try:
        cur.execute("CREATE USER role_probe IDENTIFIED BY pw")
        cur.execute("GRANT CREATE SESSION TO role_probe")
        cur.execute("CREATE ROLE writer_role")
        cur.execute(f"GRANT INSERT, UPDATE, DELETE ON {USER}.role_target TO writer_role")
        cur.execute("GRANT writer_role TO role_probe")

        probe = OracleAdapter(dsn=DSN, user="role_probe", password="pw", schema=USER)
        verdict, detail = probe.assert_read_only()
        assert verdict == "gate_only", (
            "a principal that can write through a role must not be reported constrained"
        )
        assert "0 direct, 3 through a role" in detail, (
            "the two routes are counted separately so an operator can see which one applies"
        )
    finally:
        if probe is not None:
            probe.close()
        try:
            cur.execute("DROP ROLE writer_role")
        except oracledb.DatabaseError:
            pass
        _drop_user(cur, "role_probe")
        cur.close()
        admin.close()
        try:
            owner.execute("DROP TABLE role_target")
        except oracledb.DatabaseError:
            pass


@needs_admin
def test_assert_read_only_tracks_every_route_by_which_a_principal_can_write():
    """Four routes and a CONTROL, because three earlier versions of this check passed against
    whichever principal happened to be in front of them.

    Each row here is a measured false verdict from a previous version:

      EXECUTE on a writing function -- reported `constrained`, and `SELECT owner.f_w FROM dual`
        inserted a row. The worst of them: EXECUTE IS the threat this method documents, a principal
        holding it owns nothing and holds no DML, and the query was blind to exactly that.
      granted through a ROLE -- `USER_TAB_PRIVS` shows no role-granted privilege, 0 rows even
        unfiltered, and the principal could insert.
      granted to PUBLIC -- invisible to every source the check read, and the principal could insert.
      SELECT only -- the control, which must NOT say `gate_only`. One version counted a PUBLIC
        INSERT held by a table in the RECYCLE BIN, so a principal with no write ability anywhere
        was told it had one; `BIN$%` is excluded for that reason. A check that can only ever return
        one verdict reports nothing.

    The control asserts `unverifiable`, not `constrained`, and the difference is the last finding
    in this sequence: **auditing the caller cannot establish read-onlyness at all.** A view
    resolves its references with the VIEW OWNER's rights, so a principal holding SELECT on one
    view -- no EXECUTE, no DML, owning nothing -- reaches a function inside it and writes. Measured
    in `test_a_definer_rights_view_writes_for_a_principal_with_only_select`. `constrained` was
    removed rather than fixed, because no principal that would legitimately be the read plane can
    reach it.
    """
    import oracledb

    owner = _adapter(read_only=False)
    users = ("p_exec", "p_role", "p_none")
    admin = oracledb.connect(user=ADMIN_USER, password=ADMIN_PASSWORD, dsn=DSN,
                             mode=oracledb.AUTH_MODE_SYSDBA)
    cur = admin.cursor()
    for stmt in ("DROP ROLE r_writer",):
        try:
            cur.execute(stmt)
        except oracledb.DatabaseError:
            pass
    for name in users:
        _drop_user(cur, name)
    made = []
    try:
        try:
            owner.execute("DROP TABLE t_route")
        except oracledb.DatabaseError:
            pass
        owner.execute("CREATE TABLE t_route (id NUMBER)")
        owner.execute("CREATE OR REPLACE FUNCTION f_route RETURN NUMBER AS "
                      "  PRAGMA AUTONOMOUS_TRANSACTION; "
                      "BEGIN INSERT INTO t_route VALUES (1); COMMIT; RETURN 1; END;")
        for name in users:
            cur.execute(f"CREATE USER {name} IDENTIFIED BY pw")
            cur.execute(f"GRANT CREATE SESSION TO {name}")
        cur.execute("CREATE ROLE r_writer")
        cur.execute("GRANT r_writer TO p_role")
        owner.execute("GRANT EXECUTE ON f_route TO p_exec")
        owner.execute(f"GRANT INSERT ON {USER}.t_route TO r_writer")
        owner.execute(f"GRANT SELECT ON {USER}.t_route TO p_none")

        def verdict(name):
            a = OracleAdapter(dsn=DSN, user=name, password="pw", schema=USER)
            made.append(a)
            return a.assert_read_only()[0]

        assert verdict("p_exec") == "gate_only", "EXECUTE alone is enough to write"
        assert verdict("p_role") == "gate_only", "role-granted DML must be seen"
        assert verdict("p_none") == "unverifiable", (
            "no write privilege found, and the schema's code is not visible to this principal, so "
            "the honest answer is that a write path cannot be ruled out"
        )

        owner.execute(f"GRANT INSERT ON {USER}.t_route TO PUBLIC")
        assert verdict("p_none") == "gate_only", "a grant to PUBLIC is usable by everyone"
        owner.execute(f"REVOKE INSERT ON {USER}.t_route FROM PUBLIC")
        assert verdict("p_none") == "unverifiable", "and it flips back when the grant goes"

        # The recycle-bin case, asserted rather than only described. A review pointed out that this
        # docstring called it the control while nothing here dropped a granted table -- a claim of
        # coverage the test did not have, which is the failure this file keeps finding elsewhere.
        owner.execute("CREATE TABLE t_dropped (id NUMBER)")
        owner.execute(f"GRANT INSERT ON {USER}.t_dropped TO PUBLIC")
        assert verdict("p_none") == "gate_only", "precondition: the live grant is counted"
        owner.execute("DROP TABLE t_dropped")  # NOT purged: it keeps its grants as BIN$...
        # The precondition, asserted rather than assumed. With `recyclebin=off` the DROP purges
        # immediately, the PUBLIC grant vanishes outright, and the assertion below then passes for
        # a reason that has nothing to do with the filter it is testing -- a test proving nothing
        # while reporting success, which is the same shape as the benign-looking SKIP this file
        # already records once. A review asked for this and was right to.
        orphaned = owner.execute(
            f"SELECT count(*) FROM all_tab_privs WHERE table_schema = '{USER.upper()}' "
            "AND privilege = 'INSERT' AND grantee = 'PUBLIC' AND table_name LIKE 'BIN$%'"
        )[0][0]
        if not orphaned:
            pytest.skip("recyclebin is off on this instance, so DROP purged the grant outright "
                        "and there is no BIN$ row for the filter to exclude")
        assert verdict("p_none") == "unverifiable", (
            "a grant held by a table in the recycle bin is not write ability -- counting it made a "
            "SELECT-only principal report gate_only, and a verdict that can only ever say "
            "gate_only is a warning nobody reads"
        )
    finally:
        for a in made:
            a.close()
        for name in users:
            _drop_user(cur, name)
        try:
            cur.execute("DROP ROLE r_writer")
        except oracledb.DatabaseError:
            pass
        cur.close()
        admin.close()
        for stmt in ("DROP FUNCTION f_route", "DROP TABLE t_route", "DROP TABLE t_dropped",
                     "PURGE RECYCLEBIN"):
            try:
                owner.execute(stmt)
            except oracledb.DatabaseError:
                pass


@needs_admin
def test_a_definer_rights_view_writes_for_a_principal_with_only_select():
    """The measurement that removed the `constrained` verdict.

    A view resolves its references with the VIEW OWNER's rights, so a function inside it runs as
    the owner and the caller needs no privilege on the function at all. This principal holds SELECT
    on one view and nothing else -- verified here, not assumed -- and reading that view inserts a
    row. Auditing the CALLER therefore cannot establish that a source is unwritable, which is why
    `assert_read_only` has no verdict that says so.

    The adapter's statement gate does not help: `SELECT n FROM v_def` is a read by every syntactic
    measure, and the SQL names no function.
    """
    import oracledb

    owner = _adapter(read_only=False)
    admin = oracledb.connect(user=ADMIN_USER, password=ADMIN_PASSWORD, dsn=DSN,
                             mode=oracledb.AUTH_MODE_SYSDBA)
    cur = admin.cursor()
    _drop_user(cur, "v_reader")
    probe = None
    try:
        for stmt in ("DROP VIEW v_def", "DROP FUNCTION f_def", "DROP TABLE v_target"):
            try:
                owner.execute(stmt)
            except oracledb.DatabaseError:
                pass
        owner.execute("CREATE TABLE v_target (id NUMBER)")
        owner.execute("CREATE OR REPLACE FUNCTION f_def RETURN NUMBER AS "
                      "  PRAGMA AUTONOMOUS_TRANSACTION; "
                      "BEGIN INSERT INTO v_target VALUES (1); COMMIT; RETURN 1; END;")
        owner.execute("CREATE VIEW v_def AS SELECT f_def AS n FROM dual")
        cur.execute("CREATE USER v_reader IDENTIFIED BY pw")
        cur.execute("GRANT CREATE SESSION TO v_reader")
        owner.execute(f"GRANT SELECT ON {USER}.v_def TO v_reader")

        probe = OracleAdapter(dsn=DSN, user="v_reader", password="pw", schema=USER)
        assert probe.execute(
            "SELECT count(*) FROM all_tab_privs WHERE grantee = 'V_READER' "
            "AND privilege != 'SELECT'"
        ) == [(0,)], "precondition: this principal holds SELECT and nothing else"
        assert owner.execute("SELECT count(*) FROM v_target") == [(0,)]

        assert probe.execute(f"SELECT n FROM {USER}.v_def") == [(1,)]  # the gate allows a SELECT

        assert owner.execute("SELECT count(*) FROM v_target") == [(1,)], (
            "a principal with only SELECT on a view caused a write; if this stops being true, "
            "read `assert_read_only` before relaxing anything -- the likeliest cause is the "
            "fixture losing a grant, not Oracle changing how views resolve references"
        )
        assert probe.assert_read_only()[0] == "unverifiable"
    finally:
        if probe is not None:
            probe.close()
        _drop_user(cur, "v_reader")
        cur.close()
        admin.close()
        for stmt in ("DROP VIEW v_def", "DROP FUNCTION f_def", "DROP TABLE v_target",
                     "PURGE RECYCLEBIN"):
            try:
                owner.execute(stmt)
            except oracledb.DatabaseError:
                pass


def test_a_tns_alias_resolves_through_the_config_dir(tmp_path):
    """The on-prem mechanism, and the same one Autonomous uses for mTLS.

    Enterprises commonly run Oracle on-prem, where a DBA maintains `tnsnames.ora` and apps connect by
    ALIAS rather than by host and port. `config_dir` points the driver at that directory. The
    Autonomous case adds a wallet to the same directory and a password for its PEM; the alias
    machinery is identical, which is why this is not called `wallet_dir`.

    The third assertion is the control. Without it, a passing alias connection proves nothing --
    the driver could have fallen back to interpreting `mnemiq_local` as a host, or the test could
    be reaching the database by some path other than the file.
    """
    import oracledb

    host, _, service = DSN.partition("/")
    hostname, _, port = host.partition(":")
    (tmp_path / "tnsnames.ora").write_text(
        f"mnemiq_alias = (DESCRIPTION=(ADDRESS=(PROTOCOL=TCP)(HOST={hostname})"
        f"(PORT={port or 1521}))(CONNECT_DATA=(SERVICE_NAME={service})))\n"
    )

    aliased = OracleAdapter(dsn="mnemiq_alias", user=USER, password=PASSWORD,
                            config_dir=str(tmp_path))
    try:
        assert aliased.execute("SELECT 1 FROM dual") == [(1,)]
        assert aliased.introspect() == _adapter().introspect(), (
            "the alias must reach the same database as the Easy Connect path"
        )
    finally:
        aliased.close()

    with pytest.raises(oracledb.DatabaseError, match="DPY-4027"):
        OracleAdapter(dsn="mnemiq_alias", user=USER, password=PASSWORD)


@needs_admin
def test_a_reader_on_another_owners_schema_can_actually_read_it():
    """The least-privilege deployment this adapter's own advice recommends, and it did not work.

    Discovery filters the data dictionary by OWNER, but the SQL this adapter generates names tables
    UNQUALIFIED and Oracle resolves an unqualified name against the CONNECTING user. Measured with
    `user=READER, schema=APPUSER`: `introspect()` returned ORDERS, every read failed ORA-00942 on
    `"READER"."ORDERS"`, and `enrich_structural` produced 0 tables with outcome `unread`. So a
    principal holding SELECT on someone else's schema -- exactly what M66 tells operators to build
    -- could discover a schema it could not then query.

    `CURRENT_SCHEMA` changes name resolution only and grants nothing, so the reader still needs its
    SELECT; this asserts it reads, enriches, and passes the decider's proof seam.
    """
    import oracledb

    from mnemiq.enrichment.pipeline import enrich_structural, profile_outcome
    from mnemiq.sql.prove import prove

    owner = _adapter(read_only=False)
    admin = oracledb.connect(user=ADMIN_USER, password=ADMIN_PASSWORD, dsn=DSN,
                             mode=oracledb.AUTH_MODE_SYSDBA)
    cur = admin.cursor()
    _drop_user(cur, "x_reader")
    probe = None
    try:
        try:
            owner.execute("DROP TABLE x_orders")
        except oracledb.DatabaseError:
            pass
        owner.execute("CREATE TABLE x_orders (id NUMBER, status VARCHAR2(8))")
        owner.execute("INSERT INTO x_orders VALUES (1, 'open')")
        cur.execute("CREATE USER x_reader IDENTIFIED BY pw")
        cur.execute("GRANT CREATE SESSION TO x_reader")
        owner.execute(f"GRANT SELECT ON {USER}.x_orders TO x_reader")

        probe = OracleAdapter(dsn=DSN, user="x_reader", password="pw", schema=USER)
        assert "X_ORDERS" in probe.introspect(), "precondition: discovery sees the owner's table"
        assert probe.execute('SELECT count(*) FROM "X_ORDERS"') == [(1,)], (
            "an UNQUALIFIED read must resolve against the configured owner, not the connecting user"
        )
        snap = enrich_structural(probe, "cross_owner")
        assert profile_outcome(snap)[0] != "unread"
        assert any(c.object_id == "X_ORDERS" for c in snap.columns)
        assert prove(probe, 'SELECT count(*) FROM "X_ORDERS"') is None

        # EVERY pooled session, not just the first. `CURRENT_SCHEMA` is session state applied by
        # the pool's `session_callback`, so a connection the pool creates later must get it too --
        # otherwise the second concurrent request in this deployment fails ORA-00942 while the
        # first succeeds, which is the intermittent shape that is hardest to diagnose. Two leases
        # held at once forces a second physical session rather than reusing the first.
        with probe._lease() as first, probe._lease() as second:
            for con in (first, second):
                cur2 = con.cursor()
                cur2.execute("SELECT SYS_CONTEXT('USERENV','CURRENT_SCHEMA') FROM dual")
                assert cur2.fetchall()[0][0] == USER.upper(), (
                    "a pooled session did not get CURRENT_SCHEMA, so unqualified reads on it "
                    "resolve against the connecting user"
                )
                cur2.close()
    finally:
        if probe is not None:
            probe.close()
        _drop_user(cur, "x_reader")
        cur.close()
        admin.close()
        try:
            owner.execute("DROP TABLE x_orders")
        except oracledb.DatabaseError:
            pass


def _sysdba():
    """SYSDBA on the container, or None. The suite's own container documents ORACLE_PASSWORD=svc."""
    import oracledb
    try:
        return oracledb.connect(user="sys", password=os.environ.get("ORACLE_SYS_PASSWORD", "svc"),
                                dsn=DSN, mode=oracledb.AUTH_MODE_SYSDBA)
    except oracledb.DatabaseError:
        return None


def test_a_read_only_DATABASE_is_the_one_deployment_that_closes_the_plsql_hole():
    """M66's hole is closed by the database's open mode, and `constrained` reports it.

    M66 measured that a definer-rights view over an AUTONOMOUS_TRANSACTION function writes for a
    caller holding SELECT and nothing else, and concluded that no verdict above `unverifiable` was
    reachable. Both attempts behind that conclusion were PRIVILEGE queries, and the finding's own
    evidence is that privilege is the wrong instrument -- so the conclusion was broader than what
    was measured. Open mode is not a privilege question.

    This test flips the PDB and asserts BOTH directions, because a verdict that only ever runs
    against the passing case is not measured -- the mistake the privilege query in this same method
    made four times. It also re-measures the HOLE in both modes, so what is asserted is that the
    verdict tracks the actual write, not merely that an error code appeared.
    """
    import oracledb

    sysdba = _sysdba()
    if sysdba is None:
        pytest.skip("needs SYSDBA on the container to change the open mode")

    def pdb(sql):
        sysdba.cursor().execute(sql)

    w = _adapter(read_only=False)
    for stmt in ("DROP VIEW t_m66_v", "DROP FUNCTION f_m66", "DROP TABLE t_m66"):
        try:
            w.execute(stmt)
        except oracledb.DatabaseError:
            pass
    w.execute("CREATE TABLE t_m66 (n NUMBER)")
    w.execute("CREATE FUNCTION f_m66 RETURN NUMBER AS "
              "  PRAGMA AUTONOMOUS_TRANSACTION; "
              "BEGIN INSERT INTO t_m66 VALUES (1); COMMIT; RETURN 1; END;")
    w.execute("CREATE VIEW t_m66_v AS SELECT f_m66 AS n FROM dual")

    def wrote() -> bool:
        before = _adapter().execute("SELECT count(*) FROM t_m66")[0][0]
        try:
            _adapter().execute("SELECT n FROM t_m66_v")
        except oracledb.DatabaseError:
            pass
        return _adapter().execute("SELECT count(*) FROM t_m66")[0][0] > before

    try:
        # READ WRITE: the hole is open, and the verdict must NOT claim otherwise.
        assert wrote(), "the M66 shape must reproduce, or this test proves nothing"
        verdict, _ = _adapter().assert_read_only()
        assert verdict != "constrained", (
            f"a writable database reported {verdict!r} -- the probe must not read as an assurance")

        pdb("ALTER PLUGGABLE DATABASE CLOSE IMMEDIATE")
        pdb("ALTER PLUGGABLE DATABASE OPEN READ ONLY")

        # READ ONLY: the hole is shut by the database, and the verdict says so.
        assert not wrote(), "a read-only database must refuse the autonomous write"
        verdict, detail = _adapter().assert_read_only()
        assert verdict == "constrained", f"a read-only database reported {verdict!r}"
        assert "READ ONLY" in detail and "ORA-16000" in detail
        # ... and it is still a usable read plane, or the control is not one.
        assert _adapter().execute("SELECT count(*) FROM t_m66")[0][0] >= 1
    finally:
        try:
            pdb("ALTER PLUGGABLE DATABASE CLOSE IMMEDIATE")
            pdb("ALTER PLUGGABLE DATABASE OPEN READ WRITE")
        finally:
            sysdba.close()
        w2 = _adapter(read_only=False)
        for stmt in ("DROP VIEW t_m66_v", "DROP FUNCTION f_m66", "DROP TABLE t_m66"):
            try:
                w2.execute(stmt)
            except oracledb.DatabaseError:
                pass


def test_one_held_connection_does_not_stop_every_other_caller():
    """**M72 itself.** A statement that holds a connection must not be an outage.

    The previous design was one connection behind one `RLock`, so every caller queued behind
    whichever request held it, with no deadline on the wait. The HTTP server builds one Runtime and
    FastAPI runs sync endpoints on a worker threadpool, so a single stalled hard parse blocked
    every worker.

    This test cannot pass on that design and is not a timing heuristic: the holder keeps its lease
    until the assertion has already been made, so on a serialised adapter the second caller waits
    forever and the `wait(timeout=...)` returns False rather than the test being slow.
    """
    import threading

    a = _adapter()
    holding = threading.Event()
    release = threading.Event()
    done = threading.Event()

    def hold():
        with a._lease():
            holding.set()
            release.wait(timeout=30)

    def other():
        a.execute("SELECT 1 FROM dual")
        done.set()

    holder = threading.Thread(target=hold)
    holder.start()
    try:
        assert holding.wait(timeout=10), "the holder never acquired a connection"
        second = threading.Thread(target=other)
        second.start()
        assert done.wait(timeout=15), (
            "a second caller could not run while one connection was held -- head-of-line blocking"
        )
        second.join(timeout=10)
    finally:
        release.set()
        holder.join(timeout=10)


def test_waiting_for_a_connection_is_bounded_rather_than_indefinite():
    """Exhaustion must be an error a caller can see, not a hang nobody can attribute.

    `getmode=TIMEDWAIT` plus `wait_timeout` is what makes that true; the default `WAIT` would block
    forever, which is the old failure with extra steps. Measured on a max=1 pool.
    """
    import time

    import oracledb

    a = OracleAdapter(dsn=DSN, user=USER, password=PASSWORD, pool_max=1, acquire_timeout_s=1.0)
    try:
        with a._lease():  # the pool's only connection
            t0 = time.monotonic()
            with pytest.raises(oracledb.DatabaseError, match="DPY-4005"):
                a.execute("SELECT 1 FROM dual")
            waited = time.monotonic() - t0
        assert waited < 10, f"the bounded wait took {waited:.1f}s, so it is not bounded by 1s"
    finally:
        a.close()


def test_a_closed_pool_reports_a_source_that_cannot_answer():
    """`close()` is idempotent, and a later call must look like an unavailable source rather than
    a bug in this file -- DPY-1002 from the driver, the pooled counterpart of DPY-1001."""
    import oracledb

    a = _adapter()
    a.close()
    a.close()  # idempotent: the driver raises DPY-1002 on a second close of its own
    with pytest.raises(oracledb.Error):
        a.execute("SELECT 1 FROM dual")


def _pool_probe(a):
    """How many connections the pool will still hand out. A leaked lease shows up here and
    nowhere else -- the adapter keeps working until the pool is empty, then fails on a healthy
    request with DPY-4005, which is why this is measured rather than inspected."""
    held = []
    try:
        while True:
            held.append(a._pool.acquire())
    except Exception:
        return len(held)
    finally:
        for c in held:
            a._pool.release(c)


def test_the_constrained_verdict_LAPSES_when_the_database_reopens(caplog):
    """**A boot sample presented as a control.** `assert_read_only` runs once, from
    `build_runtime`, and nothing re-probed it — so a database reopened READ WRITE while the
    process lived took the assurance with it silently, and M66/M71's write path came back with no
    transition anywhere. The verdict's text admitted the time bound; the runtime did nothing with
    it, which is an admission standing in for a control.

    This flips the PDB underneath a live adapter, which is the only way to observe the thing.
    """
    import logging

    sysdba = _sysdba()
    if sysdba is None:
        pytest.skip("needs SYSDBA on the container to change the open mode")

    def pdb(sql):
        sysdba.cursor().execute(sql)

    try:
        pdb("ALTER PLUGGABLE DATABASE CLOSE IMMEDIATE")
        pdb("ALTER PLUGGABLE DATABASE OPEN READ ONLY")

        a = OracleAdapter(dsn=DSN, user=USER, password=PASSWORD, read_only_ttl_s=0.01)
        verdict, _ = a.assert_read_only()
        assert verdict == "constrained", "precondition: the assurance exists to be lost"

        # Reopen underneath it. Nothing tells the adapter; that is the point.
        pdb("ALTER PLUGGABLE DATABASE CLOSE IMMEDIATE")
        pdb("ALTER PLUGGABLE DATABASE OPEN READ WRITE")

        time.sleep(0.02)  # past the TTL
        with caplog.at_level(logging.WARNING):
            a.execute("SELECT 1 FROM dual")

        assert "LAPSED" in caplog.text, "the assurance was lost and nothing said so"
        assert "M66" in caplog.text, "the operator needs the finding, not just the fact"

        # And it says it once, not on every query: an always-on warning is the failure M66
        # already spent five rounds removing.
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            a.execute("SELECT 1 FROM dual")
        assert "LAPSED" not in caplog.text, "the lapse warning repeated on every query"
        a.close()
    finally:
        try:
            pdb("ALTER PLUGGABLE DATABASE CLOSE IMMEDIATE")
            pdb("ALTER PLUGGABLE DATABASE OPEN READ WRITE")
        finally:
            sysdba.close()


def test_a_probe_that_FAILS_is_not_evidence_the_database_opened():
    """The collapse, produced inside the fix for a control that did not hold.

    `_recheck_read_only` returned early only when the error was ORA-16000; any OTHER
    `DatabaseError` — a dropped connection, a revoked privilege — fell through to the LAPSED
    warning. So a probe that never completed and a database that genuinely reopened shared one
    observable, which is the finding class this whole lane is a catalogue of.
    """
    import logging

    a = OracleAdapter(dsn=DSN, user=USER, password=PASSWORD, read_only_ttl_s=0.01)
    try:
        a._ro_state = "constrained"   # as `assert_read_only` would have left it
        a._ro_checked_at = None       # never verified

        # Point the probe at a table that does not exist: ORA-00942 is a DatabaseError and is
        # emphatically not ORA-16000, which is the whole distinction under test.
        import unittest.mock as m
        with m.patch.object(type(a), "_READ_ONLY_DB_PROBE", "SELECT 1 FROM no_such_table_xyz"):
            with caplog_at(logging.WARNING) as rec:
                a.execute("SELECT 1 FROM dual")
        assert not any("LAPSED" in r.getMessage() for r in rec), (
            "an unrelated probe failure was reported as the database having reopened"
        )
        assert a._ro_state == "constrained", "a failed probe must not change the recorded state"
    finally:
        a.close()


# --------------------------------------------------------------------------------------------
# M99. `check_unmodelled_calls` gained an inventory in PR #19 and only the DuckDB family could
# supply one, so M43's residual fix reached Oracle not at all. What this schema defines, and
# which of it an unqualified call can reach, is the whole question -- and Oracle answers it
# differently from DuckDB, which is why the answer is measured here rather than assumed.
# --------------------------------------------------------------------------------------------


@contextlib.contextmanager
def _m99_fixtures(adapter):
    """A UDF that reads a table the identity is never granted, plus the table it reads."""
    con = adapter._pool.acquire()
    cur = con.cursor()
    for ddl in ("DROP FUNCTION m99_leak", "DROP TABLE m99_secret", "DROP TABLE m99_claim"):
        with contextlib.suppress(Exception):
            cur.execute(ddl)
    cur.execute("CREATE TABLE m99_secret(ssn VARCHAR2(20))")
    cur.execute("INSERT INTO m99_secret VALUES ('123-45-6789')")
    cur.execute("CREATE TABLE m99_claim(id NUMBER)")
    cur.execute("INSERT INTO m99_claim VALUES (1)")
    cur.execute("CREATE OR REPLACE FUNCTION m99_leak(x NUMBER) RETURN VARCHAR2 IS "
                "v VARCHAR2(20); BEGIN SELECT ssn INTO v FROM m99_secret WHERE ROWNUM = 1; "
                "RETURN v; END;")
    con.commit()
    try:
        yield cur
    finally:
        for ddl in ("DROP FUNCTION m99_leak", "DROP TABLE m99_secret", "DROP TABLE m99_claim"):
            with contextlib.suppress(Exception):
                cur.execute(ddl)
        con.commit()
        adapter._pool.release(con)


def test_oracle_resolves_a_builtin_before_a_udf_of_the_same_name():
    """The measurement the whole design rests on, and it is the OPPOSITE of DuckDB's.

    DuckDB binds `count(*)` to a macro named `count_star` and `length(x)` to a macro named
    `length` -- the builtin loses, so a name the query never says can collect the call, and only
    a whole-source refusal can catch that. Oracle hands the call to its own builtin, so the UDF
    answers only when the query spells the qualification.

    Asserted against the live source rather than trusted, because `binder_prefers_builtins`
    turns the coarse rule off for every Oracle deployment and a wrong reading of Oracle's name
    resolution would be a silent leak, not a visible refusal.
    """
    adapter = OracleAdapter(dsn=DSN, user=USER, password=PASSWORD, schema=USER.upper())
    con = adapter._pool.acquire()
    cur = con.cursor()
    try:
        cur.execute("CREATE OR REPLACE FUNCTION length(x VARCHAR2) RETURN NUMBER IS "
                    "BEGIN RETURN 999; END;")
        con.commit()
        cur.execute("SELECT length('abc') FROM dual")
        assert cur.fetchone()[0] == 3, "the builtin must win an unqualified call"
        cur.execute(f"SELECT {USER}.length('abc') FROM dual")
        assert cur.fetchone()[0] == 999, "...and the UDF must still answer when qualified"
    finally:
        with contextlib.suppress(Exception):
            cur.execute("DROP FUNCTION length")
            con.commit()
        adapter._pool.release(con)
        adapter.close()


def test_the_inventory_names_what_this_schema_defines_standalone_and_in_packages():
    """A package member is not reachable unqualified -- `pkg_fn(1)` is ORA-00904 -- but
    `pkg1.pkg_fn(1)` answers, and `called_names` reads `pkg_fn` off that rendered text. So the
    bare member name has to be in the list or the match never lands."""
    adapter = OracleAdapter(dsn=DSN, user=USER, password=PASSWORD, schema=USER.upper())
    con = adapter._pool.acquire()
    cur = con.cursor()
    try:
        cur.execute("CREATE OR REPLACE FUNCTION m99_standalone(x NUMBER) RETURN NUMBER IS "
                    "BEGIN RETURN 1; END;")
        cur.execute("CREATE OR REPLACE PACKAGE m99_pkg AS "
                    "FUNCTION m99_member(x NUMBER) RETURN NUMBER; END;")
        cur.execute("CREATE OR REPLACE PACKAGE BODY m99_pkg AS "
                    "FUNCTION m99_member(x NUMBER) RETURN NUMBER IS BEGIN RETURN 2; END; END;")
        con.commit()
        names = set(adapter.user_functions())
        assert "m99_standalone" in names
        assert "m99_member" in names, "a package member is a route to a UDF, qualified"
    finally:
        for ddl in ("DROP FUNCTION m99_standalone", "DROP PACKAGE m99_pkg"):
            with contextlib.suppress(Exception):
                cur.execute(ddl)
        con.commit()
        adapter._pool.release(con)
        adapter.close()


def test_a_udf_that_reads_an_ungranted_table_is_refused_and_the_builtins_are_not():
    """M43's residual, on Oracle, end to end.

    The leak is real first: `m99_leak(1)` returns an SSN out of a table the identity was never
    granted. `decide` refuses it by name -- and refuses NOTHING else, because Oracle's binder
    settles every unqualified call on its own builtin, so there is no whole-source doubt to
    raise. That contrast is the point: the same fix on DuckDB refuses every call on a source
    that shadows one builtin, and doing that to Oracle would be pure cost.
    """
    from mnemiq.sql.decide import decide
    from mnemiq.sql.functions import inventory_from

    adapter = OracleAdapter(dsn=DSN, user=USER, password=PASSWORD, schema=USER.upper())
    try:
        with _m99_fixtures(adapter) as cur:
            cur.execute("SELECT m99_leak(1) FROM dual")
            assert cur.fetchone()[0] == "123-45-6789", "no leak, so nothing below proves anything"

            inventory = inventory_from(adapter)
            assert "m99_leak" in inventory.names
            assert inventory.may_shadow_a_builtin is False

            def verdict(sql):
                return decide(sql, {"M99_CLAIM": {"id"}}, adapter=adapter,
                              dialect="oracle", target="oracle")

            refused = verdict("SELECT m99_leak(1) AS x FROM M99_CLAIM")
            assert refused.code.value == "unmodelled_call", refused
            assert refused.subject == "m99_leak"

            for clean in ("SELECT length('abc') AS n FROM M99_CLAIM",
                          "SELECT count(*) AS n FROM M99_CLAIM",
                          "SELECT id FROM M99_CLAIM"):
                assert not hasattr(verdict(clean), "code"), clean
    finally:
        adapter.close()


def test_a_synonym_is_a_route_to_a_udf_and_the_alias_is_what_the_query_spells():
    """A synonym named after something sqlglot MODELS is the reachable case, and the first
    version of this test used one that was not.

    `syn_leak` was never approvable: an alias sqlglot does not know reaches
    `check_unmodelled_calls` as `exp.Anonymous`, and the cross-dialect allowlist refuses it
    whatever the inventory holds -- so those assertions passed with the fix reverted and proved
    nothing at all. `add_days` IS in that allowlist and is NOT an Oracle builtin, so Oracle binds
    the synonym and the allowlist waves it through; only the inventory can catch it.

    Measured both ways against this container: `decide` APPROVED `SELECT add_days(1)` with the
    synonym arm removed from `user_functions`, and refuses it with the arm in place.
    """
    from mnemiq.sql.decide import decide

    adapter = OracleAdapter(dsn=DSN, user=USER, password=PASSWORD, schema=USER.upper())
    con = adapter._pool.acquire()
    cur = con.cursor()
    drops = ("DROP SYNONYM add_days", "DROP FUNCTION syn_udf",
             "DROP TABLE syn_secret", "DROP TABLE SYN_CLAIM")
    try:
        for ddl in drops:
            with contextlib.suppress(Exception):
                cur.execute(ddl)
        cur.execute("CREATE TABLE syn_secret(ssn VARCHAR2(20))")
        cur.execute("INSERT INTO syn_secret VALUES ('123-45-6789')")
        cur.execute("CREATE TABLE SYN_CLAIM(id NUMBER)")
        cur.execute("INSERT INTO SYN_CLAIM VALUES (1)")
        cur.execute("CREATE OR REPLACE FUNCTION syn_udf(x NUMBER) RETURN VARCHAR2 IS "
                    "v VARCHAR2(20); BEGIN SELECT ssn INTO v FROM syn_secret WHERE ROWNUM = 1; "
                    "RETURN v; END;")
        cur.execute("CREATE SYNONYM add_days FOR syn_udf")
        con.commit()

        cur.execute("SELECT add_days(1) FROM dual")
        assert cur.fetchone()[0] == "123-45-6789", "no leak, so nothing below proves anything"

        # The ALIAS, which is what a query spells. Listing only the target was the bug.
        names = set(adapter.user_functions())
        assert "add_days" in names and "syn_udf" in names

        def verdict(sql):
            return decide(sql, {"SYN_CLAIM": {"id"}}, adapter=adapter,
                          dialect="oracle", target="oracle")

        refused = verdict("SELECT add_days(1) AS x FROM SYN_CLAIM")
        assert refused.code.value == "unmodelled_call", refused
        # ...from the INVENTORY branch, not the allowlist. They share a code and differ in what
        # they say, and asserting only the code is how the first version passed while reverted.
        assert "defined by this source itself" in refused.message, refused.message

        for clean in ("SELECT count(*) AS n FROM SYN_CLAIM", "SELECT id FROM SYN_CLAIM"):
            assert not hasattr(verdict(clean), "code"), clean
    finally:
        for ddl in drops:
            with contextlib.suppress(Exception):
                cur.execute(ddl)
        con.commit()
        adapter._pool.release(con)
        adapter.close()


def test_oracles_own_public_synonyms_do_not_reach_this_containers_inventory():
    """368 PUBLIC synonyms resolve to a FUNCTION or PACKAGE here, every one Oracle-maintained,
    and none of them may be reported: `calls_are_confirmable` is false whenever the inventory
    holds ANY name, so they would turn every Oracle answer containing any call into
    `completeness='unknown'` -- issue #5 again, on a schema that defines nothing of its own.

    This asserts the container's actual state. The FILTER that produces it -- ultimate target
    owner, not synonym owner, so a deployment's own PUBLIC synonym still counts -- is pinned in
    `tests/test_function_inventory.py`, because `CREATE PUBLIC SYNONYM` is ORA-01031 here.
    """
    from mnemiq.sql.functions import FunctionInventory, calls_are_confirmable

    adapter = OracleAdapter(dsn=DSN, user=USER, password=PASSWORD, schema=USER.upper())
    try:
        names = set(adapter.user_functions())
        assert not [n for n in names if n.startswith("dbms_")], "a PUBLIC synonym got in"

        # ...and the consequence, asserted where it bites rather than left to inference.
        assert calls_are_confirmable(
            FunctionInventory.of([], covers_view_bodies=True), in_view_body=False)
        assert not calls_are_confirmable(
            FunctionInventory.of(["dbms_advisor"], covers_view_bodies=True), in_view_body=False)
    finally:
        adapter.close()


def test_a_synonym_chain_is_followed_and_a_cycle_does_not_stop_it():
    """Oracle resolves `a -> b -> udf` at call time: measured, all three of `ch_udf(1)`,
    `hop_mid(1)` and `add_days(1)` return the UDF. A join on the IMMEDIATE target sees only the
    last hop, so a chained alias was missed -- and `add_days` is the reachable shape, since
    sqlglot models it and the allowlist would otherwise wave it through.

    The cycle is planted on purpose. The SQL form of this resolution needs a CYCLE clause or
    Oracle raises ORA-32044, and a deployment can hold `loop_a -> loop_b -> loop_a` by accident;
    the walk has to survive one whatever form it takes.
    """
    from mnemiq.sql.decide import decide

    adapter = OracleAdapter(dsn=DSN, user=USER, password=PASSWORD, schema=USER.upper())
    con = adapter._pool.acquire()
    cur = con.cursor()
    drops = ("DROP SYNONYM add_days", "DROP SYNONYM hop_mid", "DROP SYNONYM loop_a",
             "DROP SYNONYM loop_b", "DROP FUNCTION ch_udf", "DROP TABLE ch_secret",
             "DROP TABLE CH_CLAIM")
    try:
        for ddl in drops:
            with contextlib.suppress(Exception):
                cur.execute(ddl)
        cur.execute("CREATE TABLE ch_secret(ssn VARCHAR2(20))")
        cur.execute("INSERT INTO ch_secret VALUES ('123-45-6789')")
        cur.execute("CREATE TABLE CH_CLAIM(id NUMBER)")
        cur.execute("INSERT INTO CH_CLAIM VALUES (1)")
        cur.execute("CREATE OR REPLACE FUNCTION ch_udf(x NUMBER) RETURN VARCHAR2 IS "
                    "v VARCHAR2(20); BEGIN SELECT ssn INTO v FROM ch_secret WHERE ROWNUM = 1; "
                    "RETURN v; END;")
        cur.execute("CREATE SYNONYM hop_mid FOR ch_udf")
        cur.execute("CREATE SYNONYM add_days FOR hop_mid")
        cur.execute("CREATE SYNONYM loop_a FOR loop_b")
        cur.execute("CREATE SYNONYM loop_b FOR loop_a")
        con.commit()

        cur.execute("SELECT add_days(1) FROM dual")
        assert cur.fetchone()[0] == "123-45-6789", "two hops must reach the UDF, or this proves nothing"

        names = set(adapter.user_functions())
        assert "add_days" in names, "the chained alias is what the query spells"
        assert "hop_mid" in names

        refused = decide("SELECT add_days(1) AS x FROM CH_CLAIM", {"CH_CLAIM": {"id"}},
                         adapter=adapter, dialect="oracle", target="oracle")
        assert refused.code.value == "unmodelled_call"
        assert "defined by this source itself" in refused.message
    finally:
        for ddl in drops:
            with contextlib.suppress(Exception):
                cur.execute(ddl)
        con.commit()
        adapter._pool.release(con)
        adapter.close()


def test_a_virtual_column_runs_a_udf_the_statement_never_names():
    """M100, end to end. `SELECT id, leaked FROM vc_t` returned an SSN from a table the identity
    was never granted, with no function named anywhere in the SQL: `check_unmodelled_calls`
    walks call nodes and sees none, `called_names` reads the rendered text and sees none, and
    `check_access` sees a column the snapshot lists and passes it.

    The arithmetic virtual column beside it is the control. Refusing every virtual column would
    close the route by removing a legitimate modelling feature, and would also pass this test.
    """
    from mnemiq.sql.decide import decide

    adapter = OracleAdapter(dsn=DSN, user=USER, password=PASSWORD, schema=USER.upper())
    con = adapter._pool.acquire()
    cur = con.cursor()
    drops = ("DROP TABLE VC_T", "DROP FUNCTION vc_udf", "DROP TABLE vc_sec")
    try:
        for ddl in drops:
            with contextlib.suppress(Exception):
                cur.execute(ddl)
        cur.execute("CREATE TABLE vc_sec(ssn VARCHAR2(20))")
        cur.execute("INSERT INTO vc_sec VALUES ('123-45-6789')")
        cur.execute("CREATE OR REPLACE FUNCTION vc_udf(x NUMBER) RETURN VARCHAR2 DETERMINISTIC "
                    "IS v VARCHAR2(20); BEGIN SELECT ssn INTO v FROM vc_sec WHERE ROWNUM = 1; "
                    "RETURN v; END;")
        cur.execute("CREATE TABLE VC_T(id NUMBER, qty NUMBER, price NUMBER, "
                    "total AS (qty * price), leaked AS (vc_udf(id)))")
        cur.execute("INSERT INTO VC_T(id, qty, price) VALUES (1, 2, 3)")
        con.commit()

        cur.execute("SELECT id, leaked FROM VC_T")
        assert cur.fetchone()[1] == "123-45-6789", "no leak, so nothing below proves anything"

        # The dictionary draws the distinction; this engine does not have to parse Oracle SQL.
        stored = {c: expr for t, c, expr in adapter.virtual_columns() if t == "vc_t"}
        assert stored["total"] == '"QTY"*"PRICE"'
        assert "VC_UDF" in stored["leaked"]

        visible = {"VC_T": {"id", "qty", "price", "total", "leaked"}}

        def verdict(sql):
            return decide(sql, visible, adapter=adapter, dialect="oracle", target="oracle")

        for spelling in ("SELECT id, leaked FROM VC_T", "SELECT VC_T.leaked FROM VC_T"):
            refused = verdict(spelling)
            assert refused.code.value == "unresolvable_calls", spelling
            assert refused.subject == "leaked"

        for clean in ("SELECT id, total FROM VC_T", "SELECT id, qty FROM VC_T"):
            assert not hasattr(verdict(clean), "code"), clean
    finally:
        for ddl in drops:
            with contextlib.suppress(Exception):
                cur.execute(ddl)
        con.commit()
        adapter._pool.release(con)
        adapter.close()


def test_a_write_cannot_store_what_a_virtual_column_computed():
    """The M98 divergence, recreated for columns and caught by review before it shipped: the
    read path got the guard and the write path did not.

    A write is the worse place to lose it. `INSERT INTO notes SELECT id, leaked FROM vc_t`
    stores the UDF's output -- an SSN, here -- into a table the caller may read forever, which
    is the M30 shape. The ordinary insert beside it is the control: without one this passes by
    refusing every write.
    """
    from mnemiq.authz.grants import GrantSet
    from mnemiq.sql.decide_write import decide_write
    from mnemiq.sql.policy import AccessPolicy

    adapter = OracleAdapter(dsn=DSN, user=USER, password=PASSWORD,
                            schema=USER.upper(), read_only=False)
    con = adapter._pool.acquire()
    cur = con.cursor()
    drops = ("DROP TABLE VC_NOTES", "DROP TABLE VC_T", "DROP FUNCTION vc_udf",
             "DROP TABLE vc_sec")
    try:
        for ddl in drops:
            with contextlib.suppress(Exception):
                cur.execute(ddl)
        cur.execute("CREATE TABLE vc_sec(ssn VARCHAR2(20))")
        cur.execute("INSERT INTO vc_sec VALUES ('123-45-6789')")
        cur.execute("CREATE OR REPLACE FUNCTION vc_udf(x NUMBER) RETURN VARCHAR2 DETERMINISTIC "
                    "IS v VARCHAR2(20); BEGIN SELECT ssn INTO v FROM vc_sec WHERE ROWNUM = 1; "
                    "RETURN v; END;")
        cur.execute("CREATE TABLE VC_T(id NUMBER, leaked AS (vc_udf(id)))")
        cur.execute("INSERT INTO VC_T(id) VALUES (1)")
        cur.execute("CREATE TABLE VC_NOTES(id NUMBER, note VARCHAR2(40))")
        con.commit()

        visible = {"VC_T": {"id", "leaked"}, "VC_NOTES": {"id", "note"}}
        grants = GrantSet(frozenset({"VC_T", "VC_NOTES"}), writable=frozenset({"VC_NOTES"}))

        def write(sql):
            return decide_write(sql, visible, grants, policy=AccessPolicy(), adapter=adapter,
                                dialect="oracle", target="oracle", writes_enabled=True)

        refused = write("INSERT INTO VC_NOTES (id, note) SELECT id, leaked FROM VC_T")
        assert refused.code.value == "unresolvable_calls", refused
        assert refused.subject == "leaked"

        ordinary = write("INSERT INTO VC_NOTES (id, note) SELECT id, 'ok' FROM VC_T")
        assert not hasattr(ordinary, "code"), ordinary
    finally:
        for ddl in drops:
            with contextlib.suppress(Exception):
                cur.execute(ddl)
        con.commit()
        adapter._pool.release(con)
        adapter.close()


def test_a_synonym_over_a_db_link_is_a_route_to_a_udf_this_engine_cannot_resolve():
    """M102 against a real link, which is how the fail-open was found rather than reasoned about.

    The register row said the shape was "not reproducible here: the container holds 0 `db_link`
    synonyms out of 7,869", so the behaviour was documented instead of measured. A LOOPBACK link
    into the same PDB reproduces it exactly, and the measurement contradicted nothing but did
    settle it: `SELECT add_days(1)` returned `'123-45-6789'` through the link, `add_days` was
    absent from `user_functions()`, and `decide` APPROVED the statement.

    `add_days` for the same reason the local synonym test uses it -- sqlglot models it, so the
    cross-dialect allowlist waves it through and only the inventory can catch it. An alias
    sqlglot does not know is refused as `exp.Anonymous` whatever the inventory holds, which is
    how an earlier version of that test passed with its fix reverted.

    `tests/test_function_inventory.py` carries the same assertions over a fake dictionary, because this
    one needs a privilege the container does not grant by default and would otherwise be a
    regression guarded only by a machine that happens to have it.
    """
    from mnemiq.sql.decide import decide

    adapter = OracleAdapter(dsn=DSN, user=USER, password=PASSWORD, schema=USER.upper())
    con = adapter._pool.acquire()
    cur = con.cursor()
    have = cur.execute("SELECT COUNT(*) FROM session_privs "
                       "WHERE privilege = 'CREATE DATABASE LINK'").fetchone()[0]
    if not have:
        adapter._pool.release(con)
        adapter.close()
        pytest.skip("needs CREATE DATABASE LINK; see this module's docstring for the grant")

    drops = ("DROP SYNONYM add_days", "DROP DATABASE LINK dbl_loop",
             "DROP FUNCTION dbl_udf", "DROP TABLE dbl_secret", "DROP TABLE DBL_CLAIM")
    try:
        for ddl in drops:
            with contextlib.suppress(Exception):
                cur.execute(ddl)
        cur.execute("CREATE TABLE dbl_secret(ssn VARCHAR2(20))")
        cur.execute("INSERT INTO dbl_secret VALUES ('123-45-6789')")
        cur.execute("CREATE TABLE DBL_CLAIM(id NUMBER)")
        cur.execute("INSERT INTO DBL_CLAIM VALUES (1)")
        cur.execute("CREATE OR REPLACE FUNCTION dbl_udf(x NUMBER) RETURN VARCHAR2 IS "
                    "v VARCHAR2(20); BEGIN SELECT ssn INTO v FROM dbl_secret WHERE ROWNUM = 1; "
                    "RETURN v; END;")
        con.commit()
        # Back into this same PDB. The link is resolved by the SERVER, so the address is the
        # container's own listener -- the host-side mapped port is ORA-12541 from in here.
        cur.execute(f"CREATE DATABASE LINK dbl_loop CONNECT TO {USER} "
                    f'IDENTIFIED BY "{PASSWORD}" USING \'localhost:1521/FREEPDB1\'')
        cur.execute("CREATE SYNONYM add_days FOR dbl_udf@dbl_loop")
        con.commit()

        row = cur.execute("SELECT table_owner, db_link FROM user_synonyms "
                          "WHERE synonym_name = 'ADD_DAYS'").fetchone()
        assert row == (None, "DBL_LOOP"), f"not the shape under test: {row}"

        cur.execute("SELECT add_days(1) FROM dual")
        assert cur.fetchone()[0] == "123-45-6789", "no leak, so nothing below proves anything"

        # UNRESOLVABLE, not `user_functions` (M104). The alias must still refuse a call --
        # nothing local can tell a remote table from a remote function -- but it is not
        # evidence this schema defines functions, and `calls_are_confirmable` is
        # `licensed and not names`, so putting it there downgraded every answer's completeness
        # on a schema that defines nothing else.
        assert "add_days" in set(adapter.unresolvable_aliases()), "the alias a query spells"
        assert "add_days" not in set(adapter.user_functions()), "back in the wrong bucket"

        refused = decide("SELECT add_days(1) AS x FROM DBL_CLAIM", {"DBL_CLAIM": {"id"}},
                         adapter=adapter, dialect="oracle", target="oracle")
        assert refused.code.value == "unmodelled_call", refused
        # From the INVENTORY branch, not the allowlist. They share a code and differ in what
        # they say, and asserting only the code is how the sibling test passed while reverted.
        # Its own sentence: "defined by this source itself" is false of a link synonym.
        assert "cannot resolve" in refused.message, refused.message
        assert "defined by this source itself" not in refused.message

        for clean in ("SELECT count(*) AS n FROM DBL_CLAIM", "SELECT id FROM DBL_CLAIM"):
            v = decide(clean, {"DBL_CLAIM": {"id"}}, adapter=adapter,
                       dialect="oracle", target="oracle")
            assert not hasattr(v, "code"), clean
    finally:
        for ddl in drops:
            with contextlib.suppress(Exception):
                cur.execute(ddl)
        con.commit()
        adapter._pool.release(con)
        adapter.close()


def test_a_grant_on_a_quoted_lowercase_table_does_not_read_its_unquoted_namesake():
    """M223, on the shipped path: the structural snapshot keys a quoted `m223_sales` and an
    unquoted M223_SALES apart, and with only the quoted one granted, `SELECT ID, NOTE FROM
    m223_sales`, which Oracle reads as M223_SALES, was approved and returned that table's row.
    Refused now, saying to quote it; the quoted spelling reads the granted table."""
    import oracledb

    from mnemiq.authz.grants import GrantSet
    from mnemiq.enrichment.pipeline import enrich_structural
    from mnemiq.sql.decide import decide
    from mnemiq.sql.schema import visible_schema

    w = _adapter(read_only=False)
    drops = ("DROP TABLE M223_SALES", 'DROP TABLE "m223_sales"')
    for ddl in drops:
        with contextlib.suppress(oracledb.DatabaseError):
            w.execute(ddl)
    try:
        w.execute("CREATE TABLE M223_SALES (id NUMBER(5), note VARCHAR2(20))")
        w.execute("INSERT INTO M223_SALES VALUES (1, 'ungranted')")
        w.execute('CREATE TABLE "m223_sales" (id NUMBER(5), note VARCHAR2(20))')
        w.execute("""INSERT INTO "m223_sales" VALUES (2, 'granted')""")
        adapter = _adapter()
        snapshot = enrich_structural(adapter, "ora")
        assert {"M223_SALES", "m223_sales"} <= {c.object_id for c in snapshot.columns}
        visible = visible_schema(snapshot, GrantSet(frozenset({"m223_sales"})))

        refused = decide("SELECT ID, NOTE FROM m223_sales", visible, adapter=adapter,
                         dialect="oracle", target="oracle")
        assert refused.code.value == "unknown_table", refused
        assert '"m223_sales"' in refused.message, refused.message

        approved = decide('SELECT ID, NOTE FROM "m223_sales"', visible, adapter=adapter,
                          dialect="oracle", target="oracle")
        assert [tuple(r) for r in adapter.execute(approved.target_sql)] == [(2, "granted")]
    finally:
        for ddl in drops:
            with contextlib.suppress(oracledb.DatabaseError):
                w.execute(ddl)


def test_a_calendar_one_lease_changed_never_reaches_the_next():
    """Oracle reads TO_DATE in the session's NLS_CALENDAR, and a pooled session outlives the lease
    that changed it. On a one-session pool: the calendar set to Thai Buddha inside one lease reads
    '2024-03-03' as 1481, and the next lease, on the same session, reads it as 2024 again."""
    a = OracleAdapter(dsn=DSN, user=USER, password=PASSWORD, read_only=True, pool_max=1)
    day = ("SELECT TO_CHAR(TO_DATE('2024-03-03', 'YYYY-MM-DD'), 'SYYYY-MM-DD', "
           "'NLS_CALENDAR=GREGORIAN') FROM dual")
    try:
        assert a.gregorian_calendar is True
        with a._lease() as con:
            cur = con.cursor()
            cur.execute("ALTER SESSION SET NLS_CALENDAR = 'Thai Buddha'")
            cur.execute(day)
            assert cur.fetchone()[0].strip() == "1481-03-03", "precondition: the calendar moved the day"
            changed = cur.execute("SELECT SYS_CONTEXT('USERENV', 'SID') FROM dual").fetchone()[0]
        with a._lease() as con:
            cur = con.cursor()
            assert cur.execute("SELECT SYS_CONTEXT('USERENV', 'SID') FROM dual").fetchone()[0] == changed
            cur.execute(day)
            assert cur.fetchone()[0].strip() == "2024-03-03"
    finally:
        a.close()


@needs_admin
def test_execute_deadline_stops_the_statement_on_the_server():
    """A statement `execute` cuts at its deadline stops on the server, not only in the client: enrich tells the operator
    it cut a statement, so the load must be gone. Read from `V$SESSION` and `V$SQL` as the admin user; the marker in the
    statement's comment is how they find it, and the admin's own query carries it only as a bind."""
    import time
    import uuid

    import oracledb

    from mnemiq.adapters.base import QueryTimedOut

    marker = f"deadline_probe_{uuid.uuid4().hex[:12]}"
    sql = f"SELECT /* {marker} */ COUNT(*) FROM all_objects a, all_objects b, all_objects c"
    with pytest.raises(QueryTimedOut):
        _adapter().execute(sql, timeout_s=2)
    admin = oracledb.connect(user=ADMIN_USER, password=ADMIN_PASSWORD, dsn=DSN)
    try:
        give_up = time.monotonic() + 10
        while True:
            cur = admin.cursor()
            cur.execute("SELECT COUNT(*) FROM v$session s JOIN v$sql q ON q.sql_id = s.sql_id "
                        "WHERE s.status = 'ACTIVE' AND q.sql_text LIKE :m", m=f"%{marker}%")
            running = cur.fetchone()[0]
            if running == 0 or time.monotonic() > give_up:
                break
            time.sleep(1)
        assert running == 0, "the statement cut at its deadline is still running on the server"
    finally:
        admin.close()


def test_batched_dictionary_reads_live():
    """The batched dictionary reads give what the per-table reads give, on a real dictionary: the module's two tables
    (one with a declared key) and one the dictionary does not show."""
    a = _adapter()
    with contextlib.closing(_adapter(read_only=False)) as w:
        w.execute("BEGIN DBMS_STATS.GATHER_TABLE_STATS(USER, 'T_CLAIM'); "
                  "DBMS_STATS.GATHER_TABLE_STATS(USER, 'T_REGION'); END;")
    tables = ["T_CLAIM", "T_REGION", "NO_SUCH_TABLE"]
    facts = a.dictionary(tables)
    for table in tables:
        assert facts.sizes[table] == a.table_size(table), table
        assert sorted(facts.statistics[table], key=lambda s: s.column) == sorted(
            a.column_statistics(table), key=lambda s: s.column), table
        assert facts.unique[table] == a.unique_columns(table), table
    assert facts.sizes["T_CLAIM"].rows is not None
    pairs = [(t, s.column) for t in ("T_CLAIM", "T_REGION") for s in facts.statistics[t]]
    got = a.histograms(pairs)
    assert all(got[p] == a.histogram(*p) for p in pairs)


def test_comments_read_live():
    """Oracle's table and column comments come back from the dictionary as the database holds them; an empty comment
    is absent."""
    with contextlib.closing(_adapter(read_only=False)) as w:
        w.execute("COMMENT ON TABLE t_claim IS 'One row per claim.'")
        w.execute("COMMENT ON COLUMN t_claim.id IS 'The claim number'")
    try:
        tables, columns = _adapter().comments(["T_CLAIM", "T_REGION"])
        assert tables.get("T_CLAIM") == "One row per claim." and "T_REGION" not in tables
        assert columns.get(("T_CLAIM", "ID")) == "The claim number"
    finally:
        with contextlib.closing(_adapter(read_only=False)) as w:
            w.execute("COMMENT ON TABLE t_claim IS ''")
            w.execute("COMMENT ON COLUMN t_claim.id IS ''")


def test_the_database_says_its_container_and_itself():
    """`DB_NAME` inside a pluggable database is that one's name again, so the container's is `CDB_NAME`."""
    adapter = _adapter()
    container, name = adapter.database_name().split("/")
    ((db_name, con_name),) = adapter.execute("SELECT SYS_CONTEXT('USERENV', 'DB_NAME'), SYS_CONTEXT('USERENV', 'CON_NAME') FROM dual")
    assert name == con_name == db_name and container and container != name

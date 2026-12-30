from __future__ import annotations

import fnmatch
import logging
import re
import threading
import time
from contextlib import contextmanager
from collections.abc import Callable, Sequence
from typing import Any

import pyarrow as pa

from mnemiq.adapters.base import QueryCancelled, QueryTimedOut
from mnemiq.adapters.dictionary import ColumnStatistics, DictionaryFacts, HistogramEndpoint, TableSize
from mnemiq.redact import connection_strings_withheld
from mnemiq.sql.functions import CalledFunctions, split_qualified
from mnemiq.sql.quoting import identifier

logger = logging.getLogger(__name__)


def connect_string_withheld(dsn: str):
    """The door a python-oracledb connection is made through (`connection_strings_withheld`): the pool's creation and
    each acquisition from it, here and in any script that connects as the adapter does. `dsn` is known to it whatever
    it holds -- `user/password@…` written in it, or an Easy Connect option such as `?wallet_password=` -- and is
    withheld wherever it appears, with the rest of that message; the driver's messages that quote a connect string are
    withheld by their shapes as well (`_QUOTED_AFTER`). The driver's finished frames, which held it, are cleared."""
    return connection_strings_withheld([dsn], clear_frames=True)


class DriverMissing(RuntimeError):
    """The optional `oracledb` driver is not installed (`mnemiq[oracle]`). Its own type, so a door
    that shows a caller an instruction for it can tell it from any other RuntimeError (M121)."""


class OracleAdapter:
    """Read an Oracle database through `oracledb` in THIN mode.

    Direct, not through DuckDB. DuckDB ships `ATTACH` scanners for PostgreSQL, MySQL and SQLite
    only; every community Oracle extension reviewed for this was either untested against Oracle,
    a machine conversion of the Postgres one, or proprietary and pre-1.0. A first enterprise
    deployment is the wrong place for any of those, and `pg.py` already establishes the pattern
    of a direct adapter beside the DuckDB path.

    **Thin mode on purpose**: it needs no Oracle Instant Client, so the deployment story is a pip
    install rather than a native library and a LD_LIBRARY_PATH. `oracledb` is an OPTIONAL extra
    (`pip install mnemiq[oracle]`) because only an Oracle deployment needs it, and the import is
    deferred to construction so importing this module never requires the driver.

    GOVERNANCE NOTE, and it is the reason this adapter exists in the shape it does. Under the
    2026-08-29 decision the DATABASE enforces RLS/CLS and mnemiq keeps knowing and showing. Oracle
    enforces with VPD. But VPD has a bypass surface that is wider than Postgres's and shaped
    differently, enumerated from Oracle's documentation rather than discovered a fixture at a time:

      - `EXEMPT ACCESS POLICY` -- exempt from every policy in the database
      - `SYS`, always, and any connection made `AS SYSDBA`
      - out-of-the-box DBA roles, which Oracle states it does not protect VPD tables against
      - direct path export
      - **a policy function that returns NULL**, which yields no predicate and therefore no
        restriction -- fail-open with no privilege involved anywhere

    That last one has no Postgres analogue: every Postgres bypass is privilege-shaped, so a check
    ported from that shape would not look for it. `assert_enforcing` is written against measured
    behaviour rather than that shape -- see its docstring for what it can and cannot establish.
    """

    dialect = "oracle"
    # Whether every statement this adapter runs reads a date in the Gregorian calendar: each lease
    # of the pool pins its session first (`_pin_calendar`), so nothing one lease does reaches the
    # next, and within a lease a read-only adapter's gate refuses the ALTER SESSION that would
    # change it (Codex's reviews). A writable adapter runs a caller's ALTER, and one `over()`
    # someone else's connection leaves their session as it is, so neither says so.
    gregorian_calendar = False
    # The connect string the pool was made with, known to each acquisition's door (`_lease`). An adapter made otherwise
    # has none: its door withholds a quoted connect string by its shape alone.
    _connect_string = ""

    def __init__(self, dsn: str, user: str, password: str, schema: str | None = None,
                 read_only: bool = True, config_dir: str | None = None,
                 wallet_password: str | None = None, pool_max: int = 4,
                 acquire_timeout_s: float = 10.0, probe_timeout_s: float = 30.0,
                 read_only_ttl_s: float = 300.0) -> None:
        """`dsn` is an Easy Connect string or a TNS alias, e.g. `host:1521/FREEPDB1`.

        `config_dir` is a directory holding `tnsnames.ora` (and, for a TLS target, the wallet).
        It serves TWO deployments with one mechanism, which is why it is not called `wallet_dir`:

          ON-PREM, which is the common enterprise case. `tnsnames.ora` maps an alias to a
          descriptor, so `dsn` becomes the alias and the connection details live in the file the
          DBA already maintains. No wallet, no TLS, nothing else changes.

          AUTONOMOUS / TLS, where the same directory also carries the wallet. `wallet_password`
          decrypts `ewallet.pem`, which is the file THIN mode reads -- measured on a real ADB
          wallet, that PEM's first line declares an ENCRYPTED private key, so a password is
          required and is NOT optional the way `cwallet.sso` would suggest. `cwallet.sso` is the
          auto-login file and thick mode only; this adapter is thin by design (see the class
          docstring), so it cannot use it.

          (The PEM header is described rather than quoted: the repo guard flags that literal as a
          secret, correctly -- a scanner that learns to ignore key headers in docstrings is a
          scanner nobody trusts.)

        Both are `None` by default and nothing is passed to the driver when they are, so the plain
        `host:port/service` path is byte-for-byte what it was.

        `read_only` defaults to True and is the same control every other production adapter
        carries -- `runtime.build_runtime` passes `read_only=not settings.write_enabled`, and
        **M3** is the finding that exists because that switch once reached only the adapter while
        the decider approved the write anyway -- the database was the sole control, and a refusal
        that is only a driver error is not a governed decision. The lesson runs the other way from
        the obvious reading: not "the decider is enough" but "the source refusing is not enough".
        **M61** is the same lesson one layer down, where the SOURCE's own read-only mode turned out
        not to cover DDL.

        `schema` is the OWNER whose objects are introspected, defaulting to the connecting user.
        It is stored uppercased because Oracle folds unquoted identifiers UP where Postgres folds
        them down, and the data-dictionary views store the folded form -- so a lowercase schema
        name matches nothing and reports an empty database rather than failing.
        """
        try:
            import oracledb
        except ModuleNotFoundError as exc:
            raise DriverMissing(
                "the Oracle adapter needs the `oracledb` driver: pip install 'mnemiq[oracle]'"
            ) from exc

        self._oracledb = oracledb
        # Only pass what was configured: `oracledb.connect` treats an explicit `config_dir=None`
        # differently from an absent one in some releases, and a plain TCP connection must not
        # start depending on TLS arguments it never had.
        if wallet_password and not config_dir:
            # Passing a wallet password with nowhere to look for a wallet reached the driver
            # silently. Named variables, like the missing-credential path in `adapters.resolve`,
            # because the operator's next action is to set one of them.
            raise ValueError(
                "MNEMIQ_ORACLE_WALLET_PASSWORD is set but MNEMIQ_ORACLE_CONFIG_DIR is not, so "
                "there is no directory to find a wallet in. Set the config directory, or unset "
                "the wallet password if this target does not use TLS"
            )
        extra: dict[str, Any] = {}
        if config_dir:
            extra["config_dir"] = config_dir
            extra["wallet_location"] = config_dir  # the PEM lives beside tnsnames.ora in an ADB zip
        if wallet_password:
            extra["wallet_password"] = wallet_password
        self._lock = threading.RLock()
        self._user = user.upper()
        self._schema = (schema or user).upper()
        self._read_only = read_only
        self._probe_timeout_ms = int(probe_timeout_s * 1000) if probe_timeout_s else 0
        # Fixed here, not read per session: see `_configure_session`.
        self._session_schema = self._schema if self._schema != self._user else None
        # POOLED, one leased connection per operation. This adapter was a single connection behind
        # a single `RLock`, which was correct and was also an outage: `python-oracledb` in thin
        # mode does not make a connection safe for concurrent use, and this adapter mutates
        # CONNECTION-wide state per statement -- `rollback()` then `SET TRANSACTION READ ONLY`, and
        # `call_timeout` -- so serialising was the only correct option available to it. The cost is
        # that ONE slow statement stops the whole engine: the HTTP server builds one Runtime and
        # FastAPI runs sync endpoints on a worker threadpool, so every worker queues behind
        # whichever request is currently holding the lock, with no deadline on the wait (**M72**).
        #
        # A lease per operation is what makes the failure local. Each of the three properties the
        # lock was protecting is preserved by the connection not being shared at all: the read-only
        # transaction is per-transaction state re-entered inside the lease, `call_timeout` is set
        # and cleared inside the lease, and the rollback belongs to one caller's connection.
        #
        # `getmode=TIMEDWAIT` with `wait_timeout` is what bounds the wait. Measured: a max=1 pool
        # raises DPY-4005 after the timeout rather than blocking, so exhaustion becomes an error a
        # caller can see instead of a hang nobody can attribute.
        #
        # Made through the door every driver's connect error passes (`connect_string_withheld`), as each acquisition
        # from it is (`_lease`).
        self._connect_string = dsn
        with connect_string_withheld(dsn):
            self._pool = oracledb.create_pool(
                user=user, password=password, dsn=dsn,
                min=1, max=max(1, pool_max), increment=1,
                getmode=oracledb.POOL_GETMODE_TIMEDWAIT,
                wait_timeout=max(1, int(acquire_timeout_s * 1000)),
                # A pooled connection outlives the request that used it, so it can be dead in the pool
                # while the server looks healthy. `ping_interval` is the driver's check for that, and
                # it is the replacement path this adapter previously did not have at all: a dropped
                # connection left the Runtime with nothing.
                ping_interval=60,
                session_callback=self._configure_session, **extra)
        self._con = None  # `over()` sets this; a pooled adapter has no one connection
        self.gregorian_calendar = read_only  # see the class attribute and `_pin_calendar`
        self._closed = False
        # `constrained` expires: see `_recheck_read_only`.
        self._ro_ttl_s = read_only_ttl_s
        # `None`, not 0.0, and the distinction is the control. `time.monotonic()` counts from an
        # unspecified epoch that on Linux is HOST BOOT, so 0.0 is not "never" -- it is a real
        # instant, and for the first TTL seconds of a host's uptime "never probed" and "probed at
        # boot" are the same number. MEASURED: with the host up 41s and `ttl=60`, the first
        # re-probe was skipped entirely; the process that exists to bound M66's window silently
        # did not, for up to `oracle_read_only_ttl_s` (default 300s) after boot -- exactly when a
        # container starting with its host is coming up.
        self._ro_checked_at: float | None = None
        self._ro_attempted_at: float | None = None
        self._ro_state = "unknown"
        self._ro_unverified = False
        self._ro_unverified_since = 0.0
        self._ro_unverified_next_s = 0.0

    def _configure_session(self, connection, requested_tag) -> None:
        """Session state a pooled connection must carry, applied once per PHYSICAL session.

        Discovery filters the data dictionary by OWNER, but the SQL this adapter generates --
        profiling, the proof seam, the planner's approved statement -- names tables UNQUALIFIED,
        and Oracle resolves an unqualified name against the CONNECTING user. So `user=READER,
        schema=APP` discovered APP's tables and then failed every read with ORA-00942 on
        "READER"."ORDERS". Measured: discovery saw ORDERS, enrich produced 0 tables and outcome
        `unread`. That is precisely the least-privilege deployment this adapter's own advice tells
        operators to adopt, so the recommended configuration was the one that did not work.

        CURRENT_SCHEMA changes NAME RESOLUTION only; it grants nothing, so the reader still needs
        its SELECT. It is session state, not transaction state, so the pool's `session_callback`
        is where it belongs: measured, it survives release and re-acquire and the callback fires
        once per physical session rather than once per lease. Setting it per lease instead would
        add a round trip to every operation to re-assert something already true.

        **It reads `_session_schema`, fixed at construction, and not `_schema`.** Under the single
        connection this ran ONCE, at construction, so a later change to `_schema` could not affect
        the session. Reading `_schema` here restored it lazily instead -- the callback fires when
        the pool grows a connection, which is at an arbitrary later moment -- so setting
        `a._schema = "NO_SUCH_SCHEMA"` to test the dictionary query raised ORA-01435 from an
        `ALTER SESSION` issued minutes later by an unrelated call. Session setup is decided when
        the pool is built.

        Never routed through `execute`: the read-only gate refuses ALTER, correctly, and this is
        the adapter configuring itself rather than running a caller's statement.
        """
        if self._session_schema is None:
            return
        cur = connection.cursor()
        try:
            # Written as `identifier` writes a name: one Oracle cannot hold, a double quote in it, is refused, not sent.
            cur.execute(f"ALTER SESSION SET CURRENT_SCHEMA = {identifier(self._session_schema, 'oracle')}")
        finally:
            cur.close()

    def _pin_calendar(self, connection) -> None:
        """Set the session's calendar to Gregorian, at the start of every lease.

        Oracle reads a date's year, month and day in the session's NLS_CALENDAR, which a logon
        trigger or the database's own default can set: measured on Oracle 23 Free,
        `TO_DATE('2024-03-03', 'YYYY-MM-DD')` is 1481-03-03 under Thai Buddha and 2645-05-24 under
        Persian, and sqlglot prints a `DATE '...'` literal for Oracle as that TO_DATE. The model
        writes the dates a question names, the day-bound rewrite writes the next day from Python's
        calendar, and the value grounding trusts a date only on this (`gregorian_calendar`).

        Per lease, not once per session as `_configure_session` is: a pooled session outlives the
        lease that changed its calendar, and an inline function with an autonomous transaction can
        change it from a statement that leads with WITH (Codex's third review). 0.13 ms a call,
        measured on the local database.

        Bounded by the probe timeout, as `_recheck_read_only` is, then given back the lease's: a
        data query's lease carries no bound until its cursor sets one, so an unbounded pin on a
        wedged session would hold a pooled connection (Codex's fourth review).
        """
        previous = connection.call_timeout
        cur = connection.cursor()
        try:
            if self._probe_timeout_ms:
                _set_call_timeout(connection, self._probe_timeout_ms)
            cur.execute("ALTER SESSION SET NLS_CALENDAR = 'GREGORIAN'")
        finally:
            cur.close()
        if self._probe_timeout_ms:
            _set_call_timeout(connection, previous)

    @classmethod
    def over(cls, connection, oracledb_module, schema: str, read_only: bool = True) -> "OracleAdapter":
        """An adapter over a connection somebody else opened, e.g. one made `AS SYSDBA`.

        It exists so that "which fields does an adapter need" has ONE answer. A test previously
        built this shape by hand with `__new__` and four assignments, and adding a fifth field --
        the concurrency lock -- broke it at a line that looked unrelated to locking. The next field
        would have broken it again.
        """
        a = cls.__new__(cls)
        a._oracledb = oracledb_module
        a._con = connection
        a._pool = None  # a connection we did not open is not ours to pool
        a._schema = schema.upper()
        a._user = schema.upper()
        a._read_only = read_only
        a._probe_timeout_ms = 0
        a._session_schema = None
        a._closed = False
        a._ro_ttl_s = 0.0  # a borrowed connection is not ours to re-probe on a timer
        a._ro_checked_at = None
        a._ro_attempted_at = None
        a._ro_state = "unknown"
        a._ro_unverified = False
        a._ro_unverified_since = 0.0
        a._ro_unverified_next_s = 0.0
        a._lock = threading.RLock()
        return a

    # -- introspection -----------------------------------------------------------------------
    #
    # ALL_* rather than DBA_* throughout: DBA_* needs privileges an application account should
    # not hold, and asking for them would push the deployment toward exactly the over-privileged
    # role that makes VPD stop enforcing. ALL_* shows what this user can actually see, which is
    # also the honest scope for a governed engine.

    # Statements a read-only adapter may run. **Default-deny, and it is not belt-and-braces: it is
    # the only thing enforcing read_only against DDL.** `SET TRANSACTION READ ONLY` blocks INSERT,
    # UPDATE and DELETE (ORA-01456) and does NOT block DDL, because DDL performs an implicit COMMIT
    # -- which ends the read-only transaction -- and then executes. Measured against a live 23ai
    # instance through this adapter with `read_only=True`: `INSERT` was refused, while
    # `CREATE TABLE`, `TRUNCATE TABLE victim` and `DROP TABLE victim` all ran with no error and the
    # table was gone afterwards. A read plane whose backstop a DROP walks through is the thing
    # **M3** exists about.
    #
    # An allowlist of leading keywords rather than a parse: every read this adapter issues --
    # introspection, profiling, the planner's approved SELECT -- begins with SELECT or WITH, and
    # exotic Oracle syntax does not change the first word. Refusing on a failed parse would trade a
    # silent write for a mysterious refusal on valid SQL; refusing on the first word cannot.
    #
    # **WHAT THIS DOES NOT COVER, measured rather than reasoned.** A SELECT can invoke PL/SQL, and
    # a function declared `PRAGMA AUTONOMOUS_TRANSACTION` runs in its OWN transaction -- which is
    # not the read-only one -- so it can INSERT and COMMIT. Measured: `SELECT f_auto FROM dual`
    # through a `read_only=True` adapter inserted a row and committed it. A function WITHOUT the
    # pragma is stopped by Oracle (ORA-14551, "cannot perform a DML operation inside a query"), so
    # the autonomous pragma is the whole of the gap.
    #
    # **No statement-text check can close it, and that is measured too**: wrapping the call in a
    # view makes `SELECT n FROM v_sneaky` write a row while containing no function name at all.
    # Parsing for callable names would not see it; neither would anything else reading the SQL.
    # Privilege is NOT the control, and this comment claimed it was for longer than any other
    # copy of the claim survived. A read connection that cannot write CAN be made to write by a
    # function it calls: measured, a principal holding SELECT on one view and nothing else -- no
    # EXECUTE, no DML, owning nothing -- read that view and a row was inserted, because a view
    # resolves its references with the VIEW OWNER's rights. The correction reached the
    # `assert_read_only` docstring and the boot message and not these three lines, two hundred
    # above them, which is the defect this lane keeps producing.
    #
    # The control that DOES close it is the DATABASE being open read-only, which refuses every
    # write from every principal -- measured on this exact shape, ORA-16000, while plain SELECT
    # kept working. `assert_read_only` reports that as `constrained`, and narrowing the principal
    # is a worthwhile reduction that is not a fix. Both are deployment properties this adapter can
    # observe and not impose; see docs/oracle-deployment.md.
    _READ_LEADERS = frozenset({"SELECT", "WITH"})

    def _refuse_unless_read(self, sql: str) -> None:
        if not self._read_only:
            return
        leader = _leading_keyword(sql)
        if leader not in self._READ_LEADERS:
            raise ReadOnlyViolation(
                f"this adapter is read-only and {leader or 'that statement'} is not a read; "
                f"Oracle's own SET TRANSACTION READ ONLY does not stop DDL, so this does"
            )

    @contextmanager
    def _lease(self, timeout_ms: int | None = None):
        """One connection, held for one operation, then returned.

        This is what makes a slow statement local. Under the previous single-connection design
        every caller queued on one `RLock` with no deadline, so one stalled hard parse was an
        outage rather than a slow request (**M72**).

        **`call_timeout` is cleared on release, and that is measured rather than tidy.** A value
        set on a pooled connection SURVIVES the release and reaches the next borrower: set to 1234
        and released, the next `acquire()` handed back a connection still carrying 1234. Under the
        old design a leaked timeout bounded every later call on the one connection, which the code
        guarded against with a save/restore; pooled, it would instead bound an unrelated later
        REQUEST, which no caller could attribute to anything. Clearing on release makes each lease
        start from the same state whatever the last borrower did.

        `over()` has no pool -- the connection belongs to whoever opened it -- so that path keeps
        the lock and the serialised behaviour it always had.
        """
        if self._pool is None:
            # A borrowed connection is somebody else's state, so the PREVIOUS value is restored
            # rather than cleared -- clearing would impose this adapter's idea of a timeout on a
            # connection it does not own. This branch keeps the save/restore the pooled path no
            # longer needs, and dropping it here was a real regression the DDL-race tests caught:
            # `execute_arrow` sets the timeout through the cursor, and nothing else would have
            # put it back.
            with self._lock:
                previous = self._con.call_timeout
                # Bound or not: read-only, the lease's first call is `_cursor`'s rollback, a round
                # trip on whatever bound the connection carries (Codex's review of #182).
                _usable(self._con)
                if timeout_ms:
                    _set_call_timeout(self._con, timeout_ms)
                try:
                    yield self._con
                finally:
                    # Never raising over the body's error, which is the caller's: a connection
                    # the driver calls unhealthy is not restored, and the next lease refuses
                    # it; one that refuses the restore keeps this lease's bound, the connection
                    # being the caller's to reset and not this adapter's to drop.
                    try:
                        _set_call_timeout(self._con, previous)
                    except Exception:
                        pass
            return
        # Bounded by `wait_timeout`: DPY-4005 rather than an unbounded wait. Measured on a max=1
        # pool, which raised after the configured 1.5s instead of blocking.
        try:
            # Through the pool's door: a connection the pool makes here, or makes again after its ping found one dead,
            # fails with the connect string in the driver's frames.
            with connect_string_withheld(self._connect_string):
                con = self._pool.acquire()
        except (self._oracledb.Error, OSError) as exc:
            # No session was had, so no statement was asked: the fault is the source's whatever
            # its code, and `unavailable_fault` reads the mark before any code list (Codex's
            # seventh review of #159, so that a pool that cannot authenticate does not depend on
            # the list naming its error). The driver's errors and the socket's; a TypeError or
            # an AttributeError is a bug, not an outage, and keeps its reading (the review
            # gate).
            _mark_acquire_fault(exc)
            raise
        try:
            # Set rather than left alone, because a value can arrive on a pooled connection from
            # its last borrower: measured, `call_timeout` survives release and re-acquire. This
            # lease therefore starts from a known state whatever the previous one did.
            #
            # INSIDE the try, and that is the whole point. It sat above it, so a connection that
            # raised here -- a closed or otherwise invalid session, which is exactly the state a
            # pool hands back after a network fault -- was never released. Repeat that and the
            # pool runs out: one poisoned session becomes DPY-4005 for every healthy request,
            # which is M72's own failure mode reintroduced by M72's fix.
            _set_call_timeout(con, timeout_ms or 0)
            try:
                self._pin_calendar(con)
            except (self._oracledb.Error, OSError) as exc:
                # Before the caller's statement, so the fault is the source's, as at acquire.
                _mark_acquire_fault(exc)
                raise
            self._recheck_read_only(con)
            yield con
        finally:
            try:
                _set_call_timeout(con, 0)
            except Exception:
                # Two things this must not do: mask the body's exception, and skip the return.
                # A bare `finally` did both -- a raise here replaced whatever the caller was
                # already failing with, and jumped over `release`.
                #
                # DROPPED rather than released, because a connection that will not accept a
                # timeout reset would go back into the pool carrying an unknown one, and the
                # next borrower would inherit a bound nobody set. One the driver calls unhealthy
                # lands here with no call made (`_usable`); the pool would drop it anyway, at
                # return or the next acquire (python-oracledb 4.0.2's `_check_connection`), and
                # `drop` hands the close to the pool's own thread. `drop` retires it and the
                # pool opens a replacement.
                self._pool.drop(con)
            else:
                self._pool.release(con)

    def _recheck_read_only(self, con) -> None:
        """Re-probe the database's open mode on a bounded cadence, and say so when it lapses.

        **`constrained` was a boot sample presented as a control.** `assert_read_only` runs once,
        from `build_runtime`, and nothing re-probed it — so a database reopened READ WRITE while
        the process lived took the assurance with it silently, and the SELECT-through-
        AUTONOMOUS_TRANSACTION path (**M66**, **M71**) came back with no transition anywhere. The
        verdict's own text admitted the time bound and the runtime did nothing with it, which is
        an admission standing in for a control.

        Probed on the ALREADY-LEASED connection, which is what keeps this from recursing:
        `assert_read_only` reaches the database through `_rows`, and `_rows` takes a lease, so
        re-probing from inside `_lease` through the public path would deadlock on a max=1 pool
        and burn a second connection on any other.

        Bounded by TTL rather than run per operation: one extra round trip per interval, not per
        query. The window is the exposure, and it is stated rather than argued away.

        Only the LAPSE is reported. A deployment that was never `constrained` is already warned at
        boot by `gate_only`/`unverifiable`, and re-announcing it here would rebuild the always-on
        warning M66 spent five rounds removing.
        """
        if not self._read_only or self._ro_ttl_s <= 0 or self._ro_state != "constrained":
            return
        now = time.monotonic()
        # TWO CLOCKS, and conflating them is what produced all three defects on this method.
        #
        #   `_ro_attempted_at` -- when a probe last RAN. It gates the cadence, and it advances
        #                         whatever the outcome, so a failing probe cannot storm.
        #   `_ro_checked_at`   -- when a probe last SUCCEEDED. It is the age of the assurance,
        #                         and only a completed check moves it.
        #
        # One clock could not carry both. Advancing it on failure renewed an assurance nothing had
        # verified; not advancing it made every lease retry -- and each retry is bounded by the
        # probe timeout, so on a wedged session that is thirty seconds of hang per operation while
        # holding a pooled connection: the exact exhaustion this method's own commit was fixing,
        # reached from the fix for the fix.
        if self._ro_attempted_at is not None and now - self._ro_attempted_at < self._ro_ttl_s:
            return
        self._ro_attempted_at = now

        # BOUNDED, and restored. The lease sets `call_timeout` from the CALLER's needs, which for
        # a data query is 0 -- no limit -- so an unbounded probe on a wedged session would hang
        # holding a leased connection, which is the pool exhaustion this whole change exists to
        # prevent. It borrows the probe timeout, the one for statements the engine issues about
        # itself, and hands the connection back exactly as it found it.
        previous = con.call_timeout
        cur = con.cursor()
        try:
            if self._probe_timeout_ms:
                _set_call_timeout(con, self._probe_timeout_ms)
            cur.execute(self._READ_ONLY_DB_PROBE)
            cur.fetchall()
        except self._oracledb.DatabaseError as exc:
            # RETURNS EITHER WAY, and the `if` is only about which fact was established.
            # ORA-16000 means the database is still refusing writes, so the assurance holds.
            # ANY OTHER DatabaseError -- a dropped connection, a revoked privilege, a table that
            # went missing -- means the probe did not run to completion, which is not evidence of
            # anything about the open mode. An earlier version fell through to the LAPSED warning
            # on that branch: a failed probe and an opened database sharing one observable, in the
            # fix for a control that did not hold. The collapse this codebase keeps producing,
            # produced again by the paragraph above it.
            if _is_read_only_database(exc):
                # Everything a fresh check implies, in one place -- see `_record_constrained`.
                self._record_constrained(now)
            else:
                self._report_unverified(exc)
            return
        except Exception as exc:
            self._report_unverified(exc)
            return  # a probe that cannot run establishes nothing
        finally:
            cur.close()
            try:
                _set_call_timeout(con, previous)
            except Exception:
                pass  # the lease's own cleanup drops a connection it cannot reset
        self._ro_checked_at = now
        # The probe RAN and was not refused: this database now accepts writes.
        self._ro_state = "lapsed"
        logger.warning(
            "read-only basis LAPSED: this database answered a write probe that it refused at "
            "boot, so it is no longer open READ ONLY. `read_only=True` now rests on this "
            "adapter's statement gate alone, which cannot see a SELECT that reaches an "
            "AUTONOMOUS_TRANSACTION function through a view (M66, M71). Re-open the read plane "
            "against a read-only database, or accept that gap knowingly")

    def _record_constrained(self, now: float) -> None:
        """Record a check that just SUCCEEDED, and everything that follows from it.

        Two sites established a fresh assurance -- the ORA-16000 branch of `_recheck_read_only`
        and the `constrained` verdict in `assert_read_only` -- and they cleared different fields.
        The second cleared none of the unverified bookkeeping, so a six-hour outage ending in a
        successful re-check left `_ro_unverified_since` six hours stale. Measured: the next failure
        went unreported for twenty-five minutes, suppressed by the OLD incident's backoff, then
        announced 22800s of failed verification twenty-five minutes AFTER verification had
        succeeded. A fresh failure inheriting a stale one, in both directions at once.

        So there is one method, and it owns all of it.
        """
        self._ro_state = "constrained"
        self._ro_checked_at = now
        self._ro_attempted_at = now
        # Clearing the flag is the whole reset, and mutation says so: without it two tests fail,
        # and zeroing `_ro_unverified_since`/`_ro_unverified_next_s` here fails none. The next
        # failure takes the `else` branch in `_report_unverified`, which re-stamps both. Lines that
        # read as hygiene and change nothing are what this file keeps having to delete.
        self._ro_unverified = False

    def _report_unverified(self, exc: Exception) -> None:
        """A probe that could not run leaves the assurance UNVERIFIED, which is not the same as
        confirmed and must not be recorded as it.

        **The ASSURANCE clock is deliberately not advanced here.** The attempt clock already moved,
        before the probe ran and whatever its outcome -- that is what bounds the retry cadence, and
        it is correct. This method must not touch either: it records that the last attempt
        established nothing.

        The single clock this replaced is why. It gated the cadence AND carried the assurance, so
        advancing it on failure renewed a TTL nothing had verified -- a permanently failing probe
        silently kept `constrained` standing forever, because a failed check and a passed check
        moved the same value. Not advancing it instead made every lease retry. Neither is
        survivable, which is the argument for two clocks, not a reason to revert to one.

        Not once, and not per lease. Said once was the first answer and it defeated the age this
        method exists to report: the only line an operator ever saw was the FIRST, carrying an age
        of roughly one TTL, which is the moment the staleness matters least. Every hour after that
        looked exactly like a probe that had recovered -- both silent. An ongoing failure and a
        resolved one sharing one observable is the collapse this whole change set is about.

        So the cadence widens instead of closing: each line waits twice as long as the last, and
        the gap is capped so it never stops. Measured at a 300s TTL, twenty-seven lines across a
        day: the opening one, then 600s, 1200s, 2400s and 4800s after it, then hourly to the end
        of the day. So the doubling phase is the first eighty minutes, not the first several
        hours. Against one line at the start, or the 288 a per-probe line would give -- the
        per-query warning M66 had to remove.
        """
        now = time.monotonic()
        if self._ro_unverified:
            unverified_for = now - self._ro_unverified_since
            if unverified_for < self._ro_unverified_next_s:
                return
            # The cap bounds the GAP to the next line, not the threshold itself. Capping the
            # threshold made it a constant that total elapsed time passes once and never falls
            # back under, so every probe after the first hour logged -- the per-query warning,
            # arrived at by way of a fix for silence.
            gap = min(max(unverified_for, self._ro_ttl_s * 2), self._RO_UNVERIFIED_MAX_GAP_S)
            self._ro_unverified_next_s = unverified_for + gap
        else:
            self._ro_unverified = True
            self._ro_unverified_since = now
            self._ro_unverified_next_s = min(self._ro_ttl_s * 2, self._RO_UNVERIFIED_MAX_GAP_S)
            unverified_for = 0.0

        # The ASSURANCE clock's consumer. Without an age this line says only that checking stopped;
        # the operator still has to decide whether that matters, and the age is what decides it --
        # a lapse of one TTL is a blip, a lapse of hours is an unattended read plane resting on a
        # stale statement. A clock nothing reads would not be a clock, and an age reported once
        # would not be an age.
        standing = ("no successful check at all" if self._ro_checked_at is None
                    else f"a check {now - self._ro_checked_at:.0f}s old")
        logger.warning(
            "read-only basis can no longer be VERIFIED for %.0fs: the open-mode probe did not "
            "complete (%s), so `constrained` is standing on %s rather than on a current one. It "
            "is not evidence the database reopened -- it is evidence nothing is checking. The "
            "next operation retries", unverified_for, exc, standing)

    def close(self) -> None:
        """Release the pool's sessions. Idempotent.

        Not called by `Runtime`, which holds one adapter for the process -- it exists so a test,
        or a caller that builds an adapter for one job, can give the sessions back rather than
        leaving them for the database to time out.

        The pool REFERENCE is kept rather than dropped, so a later call reports the same way the
        driver does: `acquire()` on a closed pool raises DPY-1002, "connection pool is not open",
        which is a source that cannot answer -- the same shape as DPY-1001 on a closed connection,
        which is what this adapter used to produce. Dropping the reference would raise
        `AttributeError` on None instead, turning "the source is gone" into a bug in this file.
        """
        if self._pool is not None and not self._closed:
            self._closed = True
            self._pool.close(force=True)

    def _cursor(self, con):
        """A cursor with the read-only transaction re-established, when `read_only` is set.

        **Per statement, not once at construction, and that is measured rather than stylistic.**
        Oracle has no session-level read-only switch: `ALTER SESSION SET READ ONLY = TRUE` is
        ORA-02248 and `ALTER SESSION ENABLE READ ONLY` is ORA-00922 -- both were tried against a
        live 23ai instance and neither exists. The mechanism that does work is
        `SET TRANSACTION READ ONLY`, and it is scoped to the TRANSACTION: measured, a connection
        set read-only at construction becomes writable again after the first `commit()`.

        So set-once is a fail-open of the worst kind -- correct until the first transaction
        boundary, then silently not, with nothing to observe. `SET TRANSACTION` must also begin a
        transaction, hence the rollback: without it the statement raises ORA-01453 whenever a
        transaction is already open.

        **A read-only transaction cannot read an object whose definition changed just before the
        transaction began** -- ORA-01466. `_with_cursor` retries it, and the reasoning is there.

        Two earlier versions of this docstring got this wrong in different ways. One argued against
        retrying at all, on a mechanism the retry does not use. The other said the cause was "DDL
        newer than the snapshot", which sounds right and is not what happens: measured, a table
        ALTERED by another session after this transaction pinned its snapshot went on reading
        cleanly. What fails is a read whose object changed within about a second BEFORE the
        transaction started -- consistent with the granularity of Oracle's SCN-to-timestamp
        mapping rather than with a strict ordering rule.
        """
        if self._read_only:
            con.rollback()
            cur = con.cursor()
            cur.execute("SET TRANSACTION READ ONLY")
            return cur
        return con.cursor()

    # Measured against a live 23ai instance: a read of a table fails with ORA-01466 0.1s after
    # its CREATE and succeeds at 1.0s, while a control read on the SAME connection at the same
    # moment with no read-only transaction succeeds -- so the refusal comes from the safeguard's
    # pinned snapshot, not from the table. The window is sub-second; these bounds cover it with
    # room and still give up rather than loop.
    _DDL_RACE_BACKOFF = (0.25, 0.75, 1.5)

    def _with_cursor(self, work, timeout_ms: int | None = None):
        """Run `work(cursor)` on a fresh cursor, retrying the ORA-01466 DDL race.

        **This does not weaken the read-only safeguard, and the distinction is the whole reason
        the retry is here.** Every attempt goes through `_cursor()`, which re-issues
        `SET TRANSACTION READ ONLY`; the retry does not fall back to a writable transaction or
        drop the mode to get the read through. All it obtains is a NEWER read-consistent snapshot,
        one whose SCN is past the DDL. An earlier version of this adapter refused to retry on the
        grounds that "a retry loop inside a safeguard is how a safeguard quietly stops being one".
        That is true of a retry that relaxes the safeguard and false of one that re-enters it, and
        the argument was made against a mechanism this retry does not use.

        What changed the call was not the argument but a measurement. An end-to-end enrich against
        a schema created moments earlier had EVERY table fail to profile, and the pipeline's
        fail-soft handler excluded each one and returned a snapshot reporting success with zero
        columns -- an engine that had connected to Oracle and knew nothing about it. "Provision the
        schema, then enrich" is not an exotic sequence; it is what a migration pipeline does.

        Bounded, and it re-raises rather than looping: a persistent ORA-01466 means the definition
        keeps changing under us, which is a real condition the caller must see and not a race to
        wait out.
        """
        last: Exception | None = None
        for pause in (0.0, *self._DDL_RACE_BACKOFF):
            if pause:
                time.sleep(pause)
            # A FRESH lease per attempt, which is what the retry wanted anyway: the point is a
            # newer read-consistent snapshot, and a connection returned to the pool between
            # attempts has had its transaction ended, so the next `SET TRANSACTION READ ONLY`
            # cannot inherit the pinned SCN that failed.
            with self._lease(timeout_ms) as con:
                cur = self._cursor(con)
                try:
                    return work(cur)
                except self._oracledb.DatabaseError as exc:
                    if not (self._read_only and _is_ddl_race(exc)):
                        raise
                    last = exc
                finally:
                    cur.close()
        raise last

    def _rows(self, sql: str, **binds: Any) -> list[tuple]:
        self._refuse_unless_read(sql)

        def _fetch(cur):
            cur.execute(sql, **binds)
            return cur.fetchall()

        # Bounded by the PROBE timeout: every caller of `_rows` is the engine asking the data
        # dictionary about itself -- introspection, view text, the boot advisories -- not a user's
        # query. Those have no legitimate reason to run long, and leaving them unbounded is half
        # of what M72 is about. `execute`/`execute_arrow` carry the caller's data and are not
        # bounded by this.
        return self._with_cursor(_fetch, self._probe_timeout_ms)

    def introspect(self) -> list[str]:
        return [
            r[0]
            for r in self._rows(
                "SELECT table_name FROM all_tables WHERE owner = :owner ORDER BY table_name",
                owner=self._schema,
            )
        ]

    def list_columns(self) -> list[tuple[str, str, str]]:
        """Columns of TABLES only, joined to `all_tables` so a view can never enter the set.

        `ALL_TAB_COLUMNS` describes views as well as tables, and this method -- not
        `introspect()` -- is what the pipeline actually reads: `catalog.introspect()` builds its
        whole table set from `adapter.list_columns()`. So without the join every Oracle view is
        profiled and recorded as `SourceBinding(binding_type="table")`, and `introspect()`'s
        careful `ALL_TABLES` scoping never reaches anything. Measured: a schema with one view
        returned it here while `introspect()` correctly omitted it.

        `SQLiteAdapter.list_columns` enforces the same contract by iterating its own
        `introspect()`; a join does it in one round trip instead of N, and the point is identical
        -- the two methods must not be able to disagree about what counts as a table.
        """
        return [
            (r[0], r[1], (r[2] or "unknown"))
            for r in self._rows(
                "SELECT c.table_name, c.column_name, c.data_type FROM all_tab_columns c "
                "JOIN all_tables t ON t.owner = c.owner AND t.table_name = c.table_name "
                "WHERE c.owner = :owner ORDER BY c.table_name, c.column_id",
                owner=self._schema,
            )
        ]

    def table_columns(self, name: str) -> list[tuple[str, str, str]]:
        """The rows `list_columns` holds for each table whose name equals `name` without regard to case, in its order:
        one table's columns, the name a predicate of the query, for a caller that makes the exact match itself
        (`guard.live_written_columns`)."""
        return [
            (r[0], r[1], (r[2] or "unknown"))
            for r in self._rows(
                "SELECT c.table_name, c.column_name, c.data_type FROM all_tab_columns c "
                "JOIN all_tables t ON t.owner = c.owner AND t.table_name = c.table_name "
                "WHERE c.owner = :owner AND UPPER(c.table_name) = UPPER(:name) ORDER BY c.table_name, c.column_id",
                owner=self._schema, name=name,
            )
        ]

    # Oracle resolves a BUILT-IN SQL function before a schema object of the same name, so a UDF
    # cannot collect a call the query did not qualify. MEASURED on Oracle AI Database 26ai Free,
    # with a `LENGTH` function owned by the connecting user: `SELECT length('abc') FROM dual`
    # returned **3**, and `SELECT appuser.length('abc') FROM dual` returned the UDF's 999.
    #
    # That is the opposite of DuckDB, where `count(*)` binds a macro named `count_star` and
    # `length(x)` binds a macro named `length`. The difference is the whole reason this is a
    # per-engine fact rather than a rule: the coarse "this source cannot be decided at all"
    # refusal exists for a FUNCTION name the query never says, and Oracle's binder never
    # substitutes one.
    #
    # It is NOT a claim that no unnamed user code can run. A virtual column carries an
    # expression, and `SELECT id, leaked FROM t` over `leaked AS (udf(id))` returned an SSN from
    # an ungranted table with no function named anywhere in the statement -- measured here, and
    # filed as M100. Nothing in this guard sees that on any engine, and the coarse rule would
    # not have caught it either: it fires on a name shared with a builtin, and a virtual
    # column's UDF has whatever name its author chose. So this property changes what the guard
    # costs Oracle, not what it protects Oracle from.
    #
    # So Oracle needs no builtin catalogue here. `V$SQLFN_METADATA` would supply one -- 1276
    # names, and readable in the container -- but only through `DB_DEVELOPER_ROLE`, not a direct
    # grant, and hanging the guard on it would turn a missing privilege in a locked-down
    # deployment into "refuse every query that calls anything".
    binder_prefers_builtins = True

    # A call carrying a qualifier (`OTHER.UPPER(x)`, `PKG.MEMBER(x)`) is answered by its qualifier and name
    # (`resolve_called_functions`), placed at a user's code, at none, or at nowhere this adapter can follow.
    resolves_qualified_calls = True

    def user_functions(self) -> list[str]:
        """Function names this schema defines itself, standalone and inside packages, and its object types and
        operators: measured on Oracle Free 23, a type's constructor and an operator answer an unqualified call of
        their name (`DATE_ADD(1, 2)` ran a type's own constructor, `TO_DAYS(1)` an operator's function).

        Both, because both are routes to a UDF even though only one is reachable unqualified.
        MEASURED: `SELECT pkg_fn(1) FROM dual` is ORA-00904 and `SELECT pkg1.pkg_fn(1) FROM dual`
        returns 555, so a package member answers only when the query spells the package -- and
        `called_names` reads `pkg_fn` off that rendered text, which is why the bare member name
        has to be in this list for the match to land.

        Scoped to `self._schema`, the owner the adapter was pointed at, for the reason
        `list_columns` is: an engine asking the data dictionary about the source it governs has
        no business enumerating schemas the caller was never given.

        Synonyms in THIS schema are followed. The first version reasoned about PUBLIC synonyms,
        measured that every existing one belongs to SYS, LBACSYS, DVSYS or XDB, and wrote the gap
        down as acceptable -- while the reachable route was a private synonym in the caller's own
        schema, needing only `CREATE SYNONYM`. The ALIAS is what a query spells, so the alias is
        what has to be here.

        It only matters for an alias sqlglot MODELS, and the measurement had to be redone to say
        so. `CREATE SYNONYM add_days FOR real_udf` over a function reading an ungranted table:
        `decide` APPROVED `SELECT add_days(1)` without this arm and refuses it with it, because
        `add_days` is in the cross-dialect allowlist. An alias sqlglot does not know -- `syn_leak`
        -- was never approvable, since the `exp.Anonymous` check refuses an unlisted name whatever
        the inventory holds. The first version of this note claimed that one as the leak.

        Chains and PUBLIC synonyms are handled in `_synonyms_reaching_functions`, which is where
        the reasoning about which of them to REPORT lives. The short version: a PUBLIC synonym
        counts when its ultimate target belongs to an owner Oracle does not maintain, and the 368
        that reach Oracle's own packages stay out -- reporting those turns `calls_are_confirmable`
        false for every Oracle source, which is issue #5 on a schema that defines nothing.

        A failure RAISES, like `view_definitions` and its DuckDB sibling. Returning `[]` would
        say this schema defines nothing, which is a different claim from being unable to look.
        """
        direct = self._rows(
            "SELECT DISTINCT lower(object_name) AS name FROM all_objects "
            "WHERE owner = :owner AND object_type IN ('FUNCTION', 'TYPE', 'OPERATOR') "
            "UNION "
            "SELECT DISTINCT lower(procedure_name) FROM all_procedures "
            "WHERE owner = :owner AND object_type = 'PACKAGE' "
            "  AND procedure_name IS NOT NULL",
            owner=self._schema,
        )
        resolvable, _links = self._synonyms_reaching_functions()
        return sorted({r[0] for r in direct} | resolvable)

    def resolve_called_functions(self, names) -> CalledFunctions:
        """(defined, unresolvable) among `names`: what `user_functions` and `unresolvable_aliases`
        say of exactly these names, asked of them alone (M101).
        With, as `oracle_code`, the qualified calls among the defined that run Oracle's own code
        `ORACLE_ALLOWED` does not name.

        `user_functions` reads ALL_SYNONYMS whole, and that view costs its size however it is
        filtered. Measured on Oracle Free 23.26.2 with 107,886 synonyms, medians of five: 2,155 ms
        whole, 1,412 to 1,717 ms filtered by name, and 1,406 ms for USER_SYNONYMS holding no rows --
        per `decide` attempt, so a large dictionary made every question slow. This asks O(names):
        own functions and package members by name (0.6 ms), synonyms of those names here or PUBLIC
        through ALL_OBJECTS (23 ms case-insensitive), the synonyms that reach a DB link, by TARGET
        (1.4 ms, then 0.4 ms a hop), and Oracle's own resolver for the rest
        (`DBMS_UTILITY.NAME_RESOLVE`, 0.2 to 0.5 ms a name), in the CURRENT_SCHEMA the adapter sets.

        So a name is decided by Oracle's resolution, not by this engine's model of the synonym
        graph -- the owner's decision, 2026-10-14. The model's fail-closed over-reports go (a
        private alias credited with the function behind a PUBLIC synonym Oracle never consults for
        it); every rule that refuses stays: an alias reaching a DB link is unresolvable, and a
        PUBLIC alias counts only where it ends outside Oracle's own schemas.

        **A synonym reaching a DB link is never resolved.** NAME_RESOLVE follows one to the remote
        database: 77 ms over a live loopback link, and over a dead one 40 seconds and then
        ORA-06564, "does not exist" -- which, read as "not a function", is the M102 leak. Those
        synonyms are found first and reported unasked, and a synonym that exists and still does not
        resolve is unresolvable too, never absent.
        """
        qualified = {str(n): pair for n in names if (pair := split_qualified(str(n))) is not None}
        defined_qualified, unresolvable_qualified, oracle = self._resolve_qualified(qualified)
        wanted = sorted({str(n).lower() for n in names if split_qualified(str(n)) is None})
        if not wanted:
            return CalledFunctions(defined_qualified, unresolvable_qualified, oracle)
        defined_bare, unresolvable_bare = self._resolve_bare(wanted)
        return CalledFunctions(sorted(set(defined_bare) | set(defined_qualified)),
                               sorted(set(unresolvable_bare) | set(unresolvable_qualified)), oracle)

    def _resolve_qualified(self, asked: dict[str, tuple[str, ...]]) -> tuple[list[str], list[str], list[str]]:
        """(defined, unresolvable, oracle) among the qualified calls `asked`, each called name as `qualified_call` wrote
        it with its (qualifier, name) as Oracle stores them, answered by the name as asked: `qualified_reaches` of each,
        from CURRENT_SCHEMA, the login's own schema the one whose every object the dictionary lists. A call placed at
        no code of a user's is in neither; one of Oracle's own code `ORACLE_ALLOWED` does not name is defined, and in
        `oracle` too. No NAME_RESOLVE: a chain is followed a hop at a time in the dictionary, never over a link."""
        defined: list[str] = []
        unresolvable: list[str] = []
        oracle: list[str] = []
        maintained: list[set[str]] = []

        def oracle_maintained() -> set[str]:
            if not maintained:
                maintained.append({r[0] for r in self._rows(_ORACLE_MAINTAINED_SQL)})
            return maintained[0]

        for written, parts in sorted(asked.items()):
            if len(parts) > 3 or any(not part.strip() or len(part) > 128 for part in parts):
                unresolvable.append(written)  # no name Oracle stores, or more parts than a call can have
                continue
            verdict = qualified_reaches(self._rows, self._schema, self._user, parts, oracle_maintained)
            if verdict in ("function", "oracle"):
                defined.append(written)
                if verdict == "oracle":
                    oracle.append(written)
            elif verdict == "link":
                unresolvable.append(written)
        return sorted(defined), sorted(unresolvable), sorted(oracle)

    def _oracle_maintained_stored(self) -> set[str]:
        """The schemas Oracle maintains, as stored."""
        return {r[0] for r in self._rows(_ORACLE_MAINTAINED_SQL)}

    def _resolve_bare(self, wanted: list[str]) -> tuple[list[str], list[str]]:
        """`resolve_called_functions` for the names without a qualifier."""
        defined: set[str] = set()
        candidates: set[tuple[str, str]] = set()
        # Each synonym's name as Oracle lowers it, the name asked: `lower(object_name)` answers what Python's lower
        # case cannot (a capital sigma is a medial sigma wherever it stands, measured on Oracle Free 23).
        lowered: dict[tuple[str, str], str] = {}
        for chunk in _chunks(wanted, 900):
            binds = {f"n{i}": n for i, n in enumerate(chunk)}
            listed = ", ".join(f":{k}" for k in binds)
            defined.update(r[0] for r in self._rows(
                "SELECT lower(object_name) FROM all_objects WHERE owner = :owner "
                f"  AND object_type IN ('FUNCTION', 'TYPE', 'OPERATOR') AND lower(object_name) IN ({listed}) "
                "UNION "
                "SELECT lower(procedure_name) FROM all_procedures WHERE owner = :owner "
                f"  AND object_type = 'PACKAGE' AND lower(procedure_name) IN ({listed})",
                owner=self._schema, **binds))
            for owner, stored, low in self._rows(
                    "SELECT owner, object_name, lower(object_name) FROM all_objects WHERE object_type = 'SYNONYM' "
                    f"  AND owner IN (:owner, 'PUBLIC') AND lower(object_name) IN ({listed})",
                    owner=self._schema, **binds):
                candidates.add((owner, stored))
                lowered[(owner, stored)] = low
        if not candidates:
            return sorted(defined), []
        over_links = self._synonyms_reaching_a_link()
        # NAME_RESOLVE takes the NAME, and Oracle resolves a name to this schema's synonym before
        # a PUBLIC one -- so a PUBLIC candidate sharing its name with a private link synonym would
        # be resolved across that link (the review gate). Such a name is never resolved at all.
        private_links = {stored for owner, stored in over_links if owner == self._schema}
        # The same for a chain out of sight (M177), walked from where NAME_RESOLVE starts: the name
        # in this schema, then PUBLIC's. Not from each candidate: with CURRENT_SCHEMA another than
        # the session user, a private link synonym there that the caller cannot see shadows a
        # PUBLIC one that is safe, and NAME_RESOLVE takes the private one (Codex's review of #194).
        out_of_sight = {stored for stored in sorted({stored for _, stored in candidates})
                        if stored not in private_links and self._out_of_sight(self._schema, stored)}
        unresolvable: set[str] = set()
        oracle_owned: set[str] | None = None
        for owner, stored in sorted(candidates):
            name = lowered[(owner, stored)]
            if (owner, stored) in over_links or stored in private_links | out_of_sight:
                unresolvable.add(name)
                continue
            resolved = self._name_resolve(stored)
            if resolved is _NOT_PLSQL:
                # Oracle's resolver answers a table, a view and an object type alike here, and a call of a type's
                # name runs its constructor (measured on Oracle Free 23: a synonym of another schema's type answered
                # `SELECT name(1)` with an object): the chain in the dictionary decides which.
                if _unqualified_reaches(self._rows, self._schema, self._user, stored,
                                        lambda: self._oracle_maintained_stored()) == "function":
                    defined.add(name)
                continue
            if resolved is _UNRESOLVED or resolved[1] is not None:
                unresolvable.add(name)  # absent from the dictionary yet a synonym, or a link raced in
                continue
            if owner != "PUBLIC":
                defined.add(name)  # this schema's own alias, whoever owns what it reaches
                continue
            if oracle_owned is None:
                oracle_owned = {r[0] for r in self._rows(
                    "SELECT username FROM all_users WHERE oracle_maintained = 'Y'")}
            if resolved[0] not in oracle_owned:
                defined.add(name)
        # `names` wins an overlap, as in `_synonyms_reaching_functions`.
        return sorted(defined), sorted(unresolvable - defined)

    def _synonyms_reaching_a_link(self) -> set[tuple[str, str]]:
        """(owner, synonym), as stored, for every synonym whose chain reaches a DB link -- the link
        synonyms themselves included.

        Backwards, by TARGET, which ALL_SYNONYMS answers cheaply where by NAME it costs its size.
        A PUBLIC link synonym also claims every synonym naming its bare name as a target, since
        Oracle falls back to the PUBLIC synonym when the named schema holds no such object; where
        that schema does hold one, this over-reports, which only refuses a call. `found` is what
        terminates a cycle.
        """
        found = set(self._rows(
            "SELECT owner, synonym_name FROM all_synonyms WHERE db_link IS NOT NULL"))
        frontier = set(found)
        while frontier:
            reached: set[tuple[str, str]] = set()
            for chunk in _chunks(sorted(frontier), 400):
                binds: dict[str, str] = {}
                pairs = []
                for i, (owner, name) in enumerate(chunk):
                    binds[f"o{i}"], binds[f"n{i}"] = owner, name
                    pairs.append(f"(:o{i}, :n{i})")
                reached.update(self._rows(
                    "SELECT owner, synonym_name FROM all_synonyms "
                    f"WHERE (table_owner, table_name) IN ({', '.join(pairs)})", **binds))
            for chunk in _chunks(sorted(n for o, n in frontier if o == "PUBLIC"), 900):
                binds = {f"n{i}": n for i, n in enumerate(chunk)}
                listed = ", ".join(f":{k}" for k in binds)
                reached.update(self._rows(
                    f"SELECT owner, synonym_name FROM all_synonyms WHERE table_name IN ({listed})",
                    **binds))
            frontier = reached - found
            found |= frontier
        return found

    def _out_of_sight(self, owner: str, stored: str) -> bool:
        """Whether resolving `stored` from `owner` passes through a hop this session's dictionary
        does not show, where NAME_RESOLVE could follow it somewhere this engine cannot see (M177).
        Asked from CURRENT_SCHEMA, as NAME_RESOLVE resolves a name.

        `_synonyms_reaching_a_link` reads ALL_SYNONYMS, which shows no other schema's private
        synonym, so a PUBLIC alias to one over a DB link looked like any other alias: NAME_RESOLVE
        followed it across the link, 40 s on a dead one, then DPY-4024 at the adapter's 30 s probe
        timeout and every call in the statement unconfirmable, and a crash at 8 s, measured on
        Oracle Free 23 with two accounts. So the chain is followed hop by hop first, by stored owner
        and name, which ALL_SYNONYMS and ALL_OBJECTS answer from their indexes (0.4 ms each with
        107,886 synonyms, where a folded name costs 1.5 s). A hop over a link, or onto a name the
        dictionary does not show in a schema other than the session user's, is out of sight:
        hidden and missing look alike there, and Oracle resolves a hidden object before any PUBLIC
        synonym. So with CURRENT_SCHEMA another schema, a name not shown there is out of sight
        even where a PUBLIC synonym of it is safe. In the session user's own schema every object
        is shown, so a missing name is missing, and Oracle answers it with the PUBLIC synonym of
        that name, which is followed. A cycle is left to NAME_RESOLVE, which
        answers it at once (ORA-01775).
        """
        seen: set[tuple[str, str]] = set()
        while (owner, stored) not in seen:
            seen.add((owner, stored))
            hop = self._rows("SELECT table_owner, table_name, db_link FROM all_synonyms "
                             "WHERE owner = :owner AND synonym_name = :name", owner=owner, name=stored)
            if hop:
                target_owner, target, link = hop[0]
                if link is not None:
                    return True
                owner, stored = target_owner or owner, target
                continue
            # Only an object in the namespace a name resolves in ends the chain: an index, a
            # trigger or a constraint of the same name shadows nothing, and Oracle goes on to the
            # PUBLIC synonym (Codex's second review of #194).
            if self._rows("SELECT 1 FROM all_objects WHERE owner = :owner AND object_name = :name "
                          f"AND object_type IN ({_SHARED_NAMESPACE}) AND ROWNUM = 1",
                          owner=owner, name=stored):
                return False
            if owner != self._user:
                return True
            owner = "PUBLIC"
        return False

    def _name_resolve(self, stored: str):
        """Oracle's own resolution of the stored name, as a PL/SQL callable (context 1).

        `(schema, db_link)` when it names a PL/SQL object, `_NOT_PLSQL` for ORA-04047 (it names a
        table or a view), and `_UNRESOLVED` where the synonym does not resolve at all -- ORA-06564
        (nothing Oracle can reach), ORA-00980 (a dangling synonym) and ORA-01775 (a cycle), each
        measured on the fixture. Any other error RAISES, and `inventory_from` makes that the whole
        answer's `unavailable`.
        """
        quoted = '"' + stored.replace('"', '""') + '"'

        def _call(cur):
            schema, part1, part2, link = (cur.var(str) for _ in range(4))
            part1_type, object_number = cur.var(int), cur.var(int)
            try:
                cur.callproc("dbms_utility.name_resolve",
                             [quoted, 1, schema, part1, part2, link, part1_type, object_number])
            except self._oracledb.DatabaseError as exc:
                code = getattr(exc.args[0], "code", None) if exc.args else None
                if code == 4047:
                    return _NOT_PLSQL
                if code in _SYNONYM_DOES_NOT_RESOLVE:
                    return _UNRESOLVED
                raise
            return schema.getvalue(), link.getvalue()

        return self._with_cursor(_call, self._probe_timeout_ms)

    def unresolvable_aliases(self) -> list[str]:
        """Aliases over a DB LINK: they must refuse a call, and prove nothing about functions.

        Kept out of `user_functions` because `calls_are_confirmable` is `licensed and not
        names`, so any name there downgrades the whole source. Measured (M104): a schema
        defining nothing of its own, plus one `PUBLIC orders FOR orders@ERP_LINK` over a
        remote TABLE, flipped that flag from True to False -- `completeness='unknown'` on every
        answer carrying a call. A link to a table is the common enterprise shape.

        The alias still refuses a call spelling it, through `FunctionInventory.unresolvable`:
        nothing local can tell a remote table from a remote function, so the refusal stands
        and only the completeness claim is withdrawn.
        """
        _resolvable, links = self._synonyms_reaching_functions()
        return sorted(links)

    def _synonyms_reaching_functions(self) -> tuple[set[str], set[str]]:
        """(aliases that end at a function, aliases over a DB LINK), following chains.

        TWO sets because they answer different questions -- see `unresolvable_aliases`.
        Both refuse a call spelling them; only the first is evidence this schema defines
        functions, and only that claim reaches `calls_are_confirmable`.

        Oracle resolves `a -> b -> udf` at call time: measured, all three of `chain_udf(1)`,
        `chain_b(1)` and `chain_a(1)` returned 42. A join on the IMMEDIATE target sees only the
        last hop, so a chained alias was missed.

        Walked HERE rather than in SQL because the recursive form costs what the answer is not
        worth: `WITH ... UNION ALL ... CYCLE` over `ALL_SYNONYMS` measured **141 ms** a call, and
        116 ms even restricted to this schema, since each iteration rejoins a 7,869-row view with
        no useful access path. Reading that view once is 23.8 ms, and `user_functions` as a
        whole -- these reads, the walks, and two other dictionary queries through `_rows` --
        settles around 40 ms against DuckDB's 13, on this container's 7,869 synonyms. Selecting
        `db_link` alongside is free: 53.8 ms median against 52.1 reverted, over 15 runs on the
        same 7,869 rows, which is inside the spread of either.

        The WALK is linear in the graph and no longer the thing to worry about: the first
        version stored a reachable set per alias and was quadratic, measured on a synthetic
        chain at 3.6 ms for 200 synonyms, 63.2 for 800 and 239.3 for 1,600. Backwards from the
        functions it is 33.9 ms at 40,000. What remains unmeasured is the dictionary READ on an
        instance that size (M101), not the resolution.

        **Keyed by (owner, name), not by name.** The first version keyed the walk on the target's
        bare name, so when a private and a PUBLIC synonym shared one, which link the walk took
        depended on set iteration order -- reached under PYTHONHASHSEED 0, 1, 4 and 7, missed
        under 2, 3, 5 and 6. A control whose verdict moves with the hash seed is not a control.

        The second version kept a by-name fallback to PUBLIC as the ONLY alternative to the
        exact lookup, which read the commonest shape of all -- alias and target sharing a name,
        `PUBLIC add_days FOR app2.add_days` -- as a link from the synonym back to itself, and
        dropped it. The third claimed a target names exactly one object and dropped the fallback;
        that was wrong too, and measured wrong: Oracle takes the PUBLIC synonym when the named
        schema holds no such object. Both links are followed now and neither is preferred.

        The WHOLE graph is read and walked, and only the REPORTING is filtered. A chain may hop
        through a schema this connection does not own, and an edge set narrowed first cannot
        follow it. What comes back is an alias this schema owns, or a PUBLIC one whose chain ends
        outside Oracle's own schemas -- every PUBLIC synonym reaching a function on this
        container is Oracle's own, 368 of them, and reporting those turns `calls_are_confirmable`
        false for every Oracle source, which is issue #5 on a schema that defines nothing.

        That filter is asked as its own reverse walk rather than applied afterwards, which is
        also why no candidate prefilter is needed: an earlier version skipped PUBLIC aliases
        whose IMMEDIATE target was Oracle-maintained, purely to bound a quadratic walk, and gave
        up a chain that leaves Oracle's schemas on a later hop. A fuzz over random graphs found
        68 differences between the two and every one was that gain.

        Termination is `seen` over a set of visited objects, not a hop count. A planted `loop_a -> loop_b -> loop_a` raised
        ORA-32044 from the recursive query, so a cycle is a real shape; a depth cap on top of
        `seen` adds nothing to termination and silently drops a chain longer than the cap.

        A synonym over a DB-LINK object has no local `all_objects` row, so no walk from here
        can tell whether it ends at a function -- and it is REPORTED for exactly that reason
        rather than dropped. Skipping it was a measured fail-open (M102): a call through such
        an alias returned an ungranted SSN and `decide` approved the statement.
        """
        edges: dict[tuple[str, str], tuple[str, str]] = {}
        over_a_link: set[tuple[str, str]] = set()
        for owner, name, target_owner, target_name, db_link in self._rows(
            "SELECT lower(s.owner), lower(s.synonym_name), "
            "       lower(s.table_owner), lower(s.table_name), s.db_link FROM all_synonyms s"
        ):
            # A DB-LINK target cannot be resolved from here at all, so the alias is assumed to
            # reach a function rather than dropped (M102). Dropping it was a MEASURED fail-open:
            # `CREATE SYNONYM add_days FOR m102_udf@zz_loop` over a function reading an
            # ungranted table, `SELECT add_days(1)` returned the SSN through the link, and
            # `decide` APPROVED `SELECT add_days(1) FROM m102_claim` because the alias was
            # missing from `names`.
            #
            # BOTH remote shapes are wrong to follow, which is why this branches on the link and
            # not on the NULL owner it used to test. `ADD_DAYS -> (None, M102_UDF, ZZ_LOOP)` is
            # the unqualified one and has no owner to join on; `ZZ_LINK_SYN2 -> (APPUSER,
            # WEST_F, ZZ_LOOP)` names an owner, and joining on it resolves against the LOCAL
            # `appuser.west_f`, a different object in a different database -- right by accident
            # when a local function shares the name, fail-open when none does.
            #
            # WHAT REPORTING AN ALIAS COSTS, in the three places a non-empty `names` is read:
            #
            #   the refusal -- `may_shadow_a_builtin` is inert on this adapter
            #     (`binder_prefers_builtins`), so `called & names` is the rule that fires, and
            #     `called` is a LEXICAL scan for an identifier before an open paren. So
            #     `SELECT * FROM orders` through `PUBLIC orders FOR orders@ERP_LINK` is still
            #     answered and only `orders(...)` is refused. A scan, not a parse: it
            #     over-collects on purpose, and `FROM customer AS c(id, name)` yields `c`.
            #
            #   the gate in front of it -- `check_unmodelled_calls` returns early while `names`
            #     is EMPTY, so a first alias also switches on the arm behind that gate: a
            #     statement the scan cannot read at all (`UnreadableCalls`) is now refused
            #     whole, not just one whose text spells the alias. Fail-closed and arguably
            #     right -- an unreadable statement against unknown functions cannot be cleared
            #     -- but it is not bounded by the scan, and an earlier note here said it was.
            #
            #   the label -- `calls_are_confirmable` is `licensed and not names`, so where
            #     `licensed` holds ONE alias downgrades the whole source. Measured on that same
            #     `orders` row against a schema defining nothing of its own:
            #     `user_functions() == ['orders']` and the flag goes True -> False,
            #     `completeness='unknown'` on every answer carrying a call. A link to a TABLE is
            #     the common enterprise shape and nothing local tells it from a link to a
            #     function, so this is the issue-#5 blanket downgrade that the
            #     PUBLIC/Oracle-maintained filter below exists to avoid, by another route.
            #
            # The second is the one worth arguing about, and it is taken anyway: a downgraded
            # label is honest about an answer, and the alternative is handing back an ungranted
            # SSN. Narrowing it means a name that must refuse without being evidence the source
            # defines functions -- a third category `FunctionInventory` does not model, filed
            # as M104 so this stays the security fix.
            if db_link is not None:
                over_a_link.add((owner, name))
                continue
            # Defensive, and no longer the DB-link case above. A NULL here used to reach
            # `sorted()` and raise TypeError, which `inventory_from` turns into `unavailable`
            # and the guard turns into refusing EVERY statement on the source -- one such row
            # anywhere in the dictionary would have stopped the whole deployment.
            if target_owner is None or target_name is None:
                continue
            edges[(owner, name)] = (target_owner, target_name)
        if not edges and not over_a_link:
            return set(), set()
        oracle_owned = {
            r[0] for r in self._rows(
                "SELECT lower(username) FROM all_users WHERE oracle_maintained = 'Y'")
        }
        mine = self._schema.lower()

        # Forward and backward both, because each answers a question the other cannot.
        nodes = set(edges) | set(edges.values())
        forward: dict[tuple[str, str], list[tuple[str, str]]] = {}
        backwards: dict[tuple[str, str], list[tuple[str, str]]] = {}
        for at in nodes:
            for step in (edges.get(at), edges.get(("public", at[1]))):
                if step is not None:
                    forward.setdefault(at, []).append(step)
                    backwards.setdefault(step, []).append(at)

        def spread(seeds, adjacency) -> set[tuple[str, str]]:
            """Everything `seeds` reaches. `seen` is what makes a cycle terminate."""
            seen = set(seeds)
            stack = list(seen)
            while stack:
                for nxt in adjacency.get(stack.pop(), ()):
                    if nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)
            return seen

        # WHICH OWNERS TO ASK ABOUT, and this is where the cost lives rather than in the walk.
        # Taking every owner named by an edge pulls SYS in, and `all_objects` for SYS alone is
        # 107 ms against 3.5 ms for the app schema -- `user_functions` went from 30 ms to 157 ms
        # that way, which is the same regression the removed prefilter had been hiding, moved
        # from the walk into the read.
        #
        # Only two sets can matter. What THIS schema's aliases reach, which is a small forward
        # walk. And every non-Oracle-maintained owner named anywhere, since a PUBLIC alias counts
        # only where its chain ends outside Oracle's own schemas, so SYS functions can never
        # decide that arm.
        mine_reaches = spread({t for (o, _), t in edges.items() if o == mine}, forward)
        owners = sorted(
            {owner for owner, _ in mine_reaches}
            | {owner for owner, _ in edges.values() if owner not in oracle_owned}
        )
        # No early-out on an empty `owners`: the chunked loop below simply does not run, and
        # the link aliases still have to be reported without any `all_objects` read at all.
        # Chunked, because an Oracle IN list is capped at 1,000 items (ORA-01795) and this one
        # grows with every non-Oracle owner any synonym targets -- a schema-per-tenant instance
        # passes that mark. 900 leaves room without needing a second measurement.
        functions: set[tuple[str, str]] = set()
        for start in range(0, len(owners), 900):
            chunk = owners[start:start + 900]
            binds = {f"o{i}": owner for i, owner in enumerate(chunk)}
            placeholders = ", ".join(f":{k}" for k in binds)
            functions.update(
                (owner, name)
                for owner, name in self._rows(
                    "SELECT lower(owner), lower(object_name) FROM all_objects "
                    "WHERE object_type IN ('FUNCTION', 'PACKAGE', 'TYPE', 'OPERATOR') "
                    f"  AND lower(owner) IN ({placeholders})",
                    **binds,
                )
            )
        # BACKWARDS from the functions, instead of forwards from every alias. An earlier version
        # stored a reachable set per candidate and was quadratic: measured on a synthetic
        # chain, 3.6 ms at 200 synonyms, 63.2 at 800 and 239.3 at 1,600, which is the wrong shape
        # for the dictionaries M101 is about. Each node is visited once here.
        #
        # A link alias seeds the walk as ITSELF, since there is no local node standing for its
        # target: unprovable, therefore assumed to reach a function. `via_public_link` is the
        # same assumption one hop earlier -- `a -> b` where this schema holds no `b` and the
        # PUBLIC `b` is a link alias, which the `forward`/`backwards` fallback below cannot
        # carry because a link alias contributes no edge to follow.
        unprovable = over_a_link | {at for at in nodes if ("public", at[1]) in over_a_link}
        reaches_any = spread((functions & nodes) | unprovable, backwards)
        # PUBLIC aliases count only where the chain ends outside Oracle's own schemas, so that
        # question is asked of its own smaller target set rather than filtered afterwards. A
        # link alias counts for this arm too: a remote target cannot sit in an Oracle-maintained
        # schema of THIS database, which is the only thing the arm excludes.
        reaches_free = spread(
            {f for f in functions & nodes if f[0] not in oracle_owned} | unprovable, backwards)

        # Keyed on the ALIAS rather than on its target, because a link alias has no target node
        # to test. NOT equivalent for every other row, which an earlier version of this comment
        # claimed: `backwards` also carries the PUBLIC same-bare-name fallback, so an alias can
        # land in `reaches_any` by a link its own target does not have. Measured on
        # `[("app","d","sys","c"), ("public","d","sys","sys_udf")]` with `sys_udf` a function --
        # target-keyed returns `set()`, alias-keyed returns `{"d"}`, because `app.d` collects
        # the PUBLIC `d`'s edge even though Oracle would resolve `d` through the private synonym
        # and never consult the PUBLIC one.
        #
        # Over-reporting, so fail-closed, and a 6,000-graph randomised comparison found 9
        # divergences all in that direction. Kept because the alternative is special-casing the
        # link aliases at the return, and a second code path for the shape this function most
        # recently got wrong is the worse trade.
        reported = {
            (owner, name)
            for owner, name in set(edges) | over_a_link
            if (owner == mine and (owner, name) in reaches_any)
            or (owner == "public" and (owner, name) in reaches_free)
        }
        # SPLIT, because the two answer different questions (M104). An alias that resolves to
        # a function is evidence this schema defines functions; one over a DB LINK is evidence
        # of nothing -- the target may be a table, and nothing local can tell. Both must refuse
        # a call spelling them; only the first may downgrade the source's completeness.
        resolvable = {name for owner, name in reported if (owner, name) not in over_a_link}
        links = {name for owner, name in reported if (owner, name) in over_a_link}
        # `names` WINS an overlap. These are sets of bare NAMES drawn from (owner, name)
        # pairs, so one name can be both -- `app.orders` resolving to a function while
        # `PUBLIC orders` goes over a link. Verified: the split returned `orders` in both
        # halves. The guard checks `unresolvable` first, so a deployer who owns a real
        # `app.orders` was told it "reaches this source through a synonym it cannot resolve",
        # which is the wrong-object message this split was made to stop sending.
        #
        # Completeness is unaffected either way: the name is in `names`, which is what
        # `calls_are_confirmable` reads.
        return resolvable, links - resolvable

    def virtual_columns(self) -> list[tuple[str, str, str]]:
        """(table, column, expression) for every VIRTUAL column in this schema, the table's and the column's names as
        Oracle stores them, the identity the decider binds a name to.

        A virtual column runs its expression on read, so it is a route to user code the
        statement never names. MEASURED: `leaked AS (vc_udf(id))` over a function reading
        another table, and `SELECT id, leaked FROM vc_t` returned an SSN with no function named
        anywhere in the SQL (M100). `check_unmodelled_calls` walks call nodes, `called_names`
        reads the rendered text, and `check_access` sees a column the snapshot lists -- all
        three pass it.

        The EXPRESSION comes back, not a verdict, because which of them is opaque is a question
        about this source's function inventory and that belongs in the decider rather than here.
        `ALL_TAB_COLS.DATA_DEFAULT` is a LONG and arrives quoted: `"APPUSER"."VC_UDF"("ID")` for
        the dangerous one, `"QTY"*"PRICE"` for arithmetic, which is exactly the distinction the
        caller needs to draw.

        0.5 ms on this container, and scoped to `self._schema` for the reason `list_columns` is.

        A failure RAISES, like its siblings.
        """
        return [
            (table, column, expression or "")
            for table, column, expression in self._rows(
                "SELECT table_name, column_name, data_default "
                "FROM all_tab_cols WHERE owner = :owner AND virtual_column = 'YES'",
                owner=self._schema,
            )
        ]

    def foreign_keys(self) -> list[tuple[str, str, str, str, str]]:
        """Declared FKs: (from_table, from_col, to_table, to_col, constraint_id).

        `constraint_id` is the constraint NAME, which groups a composite FK's columns and keeps
        two independent FKs to the same parent distinct -- the same contract SQLite's adapter
        gets from its per-constraint `id`. Joined on `r_constraint_name` and ordered by
        `position` so a composite's columns pair up correctly rather than by luck of row order.
        """
        return [
            (r[0], r[1], r[2], r[3], r[4])
            for r in self._rows(
                "SELECT c.table_name, cc.column_name, rc.table_name, rcc.column_name, c.constraint_name "
                "FROM all_constraints c "
                "JOIN all_cons_columns cc "
                "  ON cc.owner = c.owner AND cc.constraint_name = c.constraint_name "
                "JOIN all_constraints rc "
                "  ON rc.owner = c.r_owner AND rc.constraint_name = c.r_constraint_name "
                "JOIN all_cons_columns rcc "
                "  ON rcc.owner = rc.owner AND rcc.constraint_name = rc.constraint_name "
                " AND rcc.position = cc.position "
                "WHERE c.owner = :owner AND c.constraint_type = 'R' "
                "ORDER BY c.table_name, c.constraint_name, cc.position",
                owner=self._schema,
            )
        ]

    def table_size(self, table: str) -> TableSize:
        """`table`'s size from Oracle's optimizer statistics, reading no table data.

        Only the row whose `OBJECT_TYPE` is `TABLE`: a partitioned table also has a row per partition (and
        subpartition), and a table with partition statistics but no global ones reads as not analysed. A table the
        dictionary does not show, or has never analysed, gives all None. `STALE_STATS` is read three ways, so a NULL is
        unknown rather than fresh. The bind is `table_name`, since Oracle reserves `TABLE`."""
        rows = self._rows(
            "SELECT num_rows, avg_row_len, last_analyzed, stale_stats FROM all_tab_statistics "
            "WHERE owner = :owner AND table_name = :table_name AND object_type = 'TABLE'",
            owner=self._schema, table_name=table,
        )
        return _table_size(*rows[0]) if rows else _NO_SIZE

    def column_statistics(self, table: str) -> list[ColumnStatistics]:
        """Each column's optimizer statistics for `table`, reading no table data. A column the dictionary holds nothing
        for is absent, and a table it does not show gives []. Table-level rows only: partition statistics live in
        another view."""
        rows = self._rows(
            "SELECT s.column_name, s.num_distinct, s.num_nulls, s.histogram, s.num_buckets, s.sample_size, "
            "s.last_analyzed, s.low_value, s.high_value, c.data_scale FROM all_tab_col_statistics s "
            "LEFT JOIN all_tab_columns c "
            "ON c.owner = s.owner AND c.table_name = s.table_name AND c.column_name = s.column_name "
            "WHERE s.owner = :owner AND s.table_name = :table_name",
            owner=self._schema, table_name=table,
        )
        return [_column_statistics(*row) for row in rows]

    def database_charset(self) -> str | None:
        """The database character set (`NLS_CHARACTERSET`), which every user may read; None where it is not shown. It
        decides whether a histogram endpoint without stored text can be read back as a code (`statistics._decoded`)."""
        rows = self._rows("SELECT value FROM nls_database_parameters WHERE parameter = 'NLS_CHARACTERSET'")
        return rows[0][0] if rows else None

    def histogram(self, table: str, column: str) -> list[HistogramEndpoint]:
        """The endpoints of `column`'s histogram, in endpoint order, reading no table data."""
        rows = self._rows(
            "SELECT endpoint_number, endpoint_value, endpoint_actual_value, endpoint_actual_value_raw "
            "FROM all_tab_histograms WHERE owner = :owner AND table_name = :table_name AND column_name = :column_name "
            "ORDER BY endpoint_number",
            owner=self._schema, table_name=table, column_name=column,
        )
        return [HistogramEndpoint(number=n, value=v, actual=a, actual_raw=r) for n, v, a, r in rows]

    def dictionary(self, tables: Sequence[str]) -> DictionaryFacts:
        """`table_size`, `column_statistics` and `unique_columns` for every table in `tables`, each view read once for up
        to `DICTIONARY_BATCH` of them (Oracle refuses an IN-list of more than 1,000 items), through `_rows` and so its
        probe timeout. The same SQL and the same reading of each row as the per-table reads, with the table's name
        added; a table the dictionary does not show gets what its per-table read would."""
        names = list(dict.fromkeys(tables))
        sizes = self.table_sizes(names)
        statistics: dict[str, list[ColumnStatistics]] = {t: [] for t in names}
        constraints: dict[str, list[tuple]] = {t: [] for t in names}
        indexes: dict[str, list[tuple]] = {t: [] for t in names}
        for chunk in _batches(names):
            listed, binds = _in_list(chunk)
            for table, *row in self._rows(
                    "SELECT s.table_name, s.column_name, s.num_distinct, s.num_nulls, s.histogram, s.num_buckets, "
                    "s.sample_size, s.last_analyzed, s.low_value, s.high_value, c.data_scale FROM all_tab_col_statistics s "
                    "LEFT JOIN all_tab_columns c "
                    "ON c.owner = s.owner AND c.table_name = s.table_name AND c.column_name = s.column_name "
                    f"WHERE s.owner = :owner AND s.table_name IN ({listed})",
                    owner=self._schema, **binds):
                statistics[table].append(_column_statistics(*row))
            for table, *row in self._rows(
                    "SELECT c.table_name, c.constraint_name, c.constraint_type, c.status, c.validated, cc.column_name "
                    "FROM all_constraints c JOIN all_cons_columns cc "
                    "ON cc.owner = c.owner AND cc.constraint_name = c.constraint_name AND cc.table_name = c.table_name "
                    f"WHERE c.owner = :owner AND c.table_name IN ({listed}) AND c.constraint_type IN ('P', 'U')",
                    owner=self._schema, **binds):
                constraints[table].append(tuple(row))
            for table, *row in self._rows(
                    "SELECT i.table_name, i.index_name, i.uniqueness, i.status, i.index_type, ic.column_name "
                    "FROM all_indexes i JOIN all_ind_columns ic "
                    "ON ic.index_owner = i.owner AND ic.index_name = i.index_name "
                    f"WHERE i.table_owner = :owner AND i.table_name IN ({listed}) AND i.uniqueness = 'UNIQUE'",
                    owner=self._schema, **binds):
                indexes[table].append(tuple(row))
        return DictionaryFacts(sizes=sizes, statistics=statistics,
                               unique={t: _unique_keyed(constraints[t], indexes[t]) for t in names})

    def comments(self, tables: Sequence[str]) -> tuple[dict[str, str], dict[tuple[str, str], str]]:
        """The tables' comments and their columns' (`ALL_TAB_COMMENTS`, `ALL_COL_COMMENTS`), as the database holds
        them, `DICTIONARY_BATCH` tables at a time, reading no table data. An empty comment is absent."""
        names = list(dict.fromkeys(tables))
        table_comments: dict[str, str] = {}
        column_comments: dict[tuple[str, str], str] = {}
        for chunk in _batches(names):
            listed, binds = _in_list(chunk)
            for table, text in self._rows(
                    "SELECT table_name, comments FROM all_tab_comments "
                    f"WHERE owner = :owner AND comments IS NOT NULL AND table_name IN ({listed})",
                    owner=self._schema, **binds):
                table_comments[table] = text
            for table, column, text in self._rows(
                    "SELECT table_name, column_name, comments FROM all_col_comments "
                    f"WHERE owner = :owner AND comments IS NOT NULL AND table_name IN ({listed})",
                    owner=self._schema, **binds):
                column_comments[(table, column)] = text
        return table_comments, column_comments

    def table_sizes(self, tables: Sequence[str]) -> dict[str, TableSize]:
        """`table_size` for every table in `tables`, `DICTIONARY_BATCH` at a time: what the size check reads."""
        names = list(dict.fromkeys(tables))
        sizes = {t: _NO_SIZE for t in names}
        for chunk in _batches(names):
            listed, binds = _in_list(chunk)
            for table, *row in self._rows(
                    "SELECT table_name, num_rows, avg_row_len, last_analyzed, stale_stats FROM all_tab_statistics "
                    f"WHERE owner = :owner AND object_type = 'TABLE' AND table_name IN ({listed})",
                    owner=self._schema, **binds):
                sizes[table] = _table_size(*row)
        return sizes

    def histograms(self, columns: Sequence[tuple[str, str]]) -> dict[tuple[str, str], list[HistogramEndpoint]]:
        """`histogram` for every (table, column) in `columns`, read `DICTIONARY_BATCH` pairs at a time."""
        pairs = list(dict.fromkeys(columns))
        out: dict[tuple[str, str], list[HistogramEndpoint]] = {p: [] for p in pairs}
        for chunk in _batches(pairs):
            binds = {}
            for i, (table, column) in enumerate(chunk):
                binds[f"t{i}"], binds[f"c{i}"] = table, column
            listed = ", ".join(f"(:t{i}, :c{i})" for i in range(len(chunk)))
            for table, column, n, v, a, r in self._rows(
                    "SELECT table_name, column_name, endpoint_number, endpoint_value, endpoint_actual_value, "
                    "endpoint_actual_value_raw FROM all_tab_histograms "
                    f"WHERE owner = :owner AND (table_name, column_name) IN ({listed}) "
                    "ORDER BY table_name, column_name, endpoint_number",
                    owner=self._schema, **binds):
                out[(table, column)].append(HistogramEndpoint(number=n, value=v, actual=a, actual_raw=r))
        return out

    def unique_columns(self, table: str) -> frozenset[str]:
        """The columns of `table` that a single-column key declares and enforces: an `ENABLED`, `VALIDATED` primary key
        or unique constraint, or a `VALID` unique index on a plain column. A composite key makes no one of its columns
        unique; a disabled, unvalidated (`RELY`) or unusable one enforces nothing; a function-based index keys an
        expression. The dictionary rows come back unfiltered and are read here, so one place decides."""
        constraints = self._rows(
            "SELECT c.constraint_name, c.constraint_type, c.status, c.validated, cc.column_name "
            "FROM all_constraints c JOIN all_cons_columns cc "
            "ON cc.owner = c.owner AND cc.constraint_name = c.constraint_name AND cc.table_name = c.table_name "
            "WHERE c.owner = :owner AND c.table_name = :table_name AND c.constraint_type IN ('P', 'U')",
            owner=self._schema, table_name=table,
        )
        indexes = self._rows(
            "SELECT i.index_name, i.uniqueness, i.status, i.index_type, ic.column_name "
            "FROM all_indexes i JOIN all_ind_columns ic ON ic.index_owner = i.owner AND ic.index_name = i.index_name "
            "WHERE i.table_owner = :owner AND i.table_name = :table_name AND i.uniqueness = 'UNIQUE'",
            owner=self._schema, table_name=table,
        )
        return _unique_keyed(constraints, indexes)

    def view_definitions(self) -> list[tuple[str, str, str]]:
        """(view, body, dialect). A failure RAISES, and that is load-bearing.

        `enrich_structural` wraps this call precisely so a source that will not answer records
        `discover:views` as failed, and the governance layer can tell "this source has no views"
        from "nobody could ask" (M52). The DuckDB adapter used to swallow every exception here and
        return `[]`, which meant the pipeline's handler could never fire and an unreadable
        inventory was reported as a complete empty one. Do not add a bare except to this method.

        `ALL_VIEWS.TEXT` is a LONG column, and LONG cannot be filtered, joined, or read after
        another LONG in the same fetch. `oracledb` returns it as a string when fetched directly,
        which is why this selects it alone and orders by a non-LONG column.
        """
        rows = self._rows(
            "SELECT view_name, text FROM all_views WHERE owner = :owner ORDER BY view_name",
            owner=self._schema,
        )
        return [(r[0], r[1], "oracle") for r in rows if r[1]]

    def database_name(self, catalog: str | None = None) -> str:
        """What the database this session is in calls itself: its container's name and the pluggable database's. Not
        `DB_NAME`, which inside a pluggable database is that one's name again, nor `DB_UNIQUE_NAME`, which a standby has of
        its own though it is the same database."""
        ((container, name),) = self.execute(
            "SELECT SYS_CONTEXT('USERENV', 'CDB_NAME'), SYS_CONTEXT('USERENV', 'CON_NAME') FROM dual",
            timeout_s=self._probe_timeout_ms / 1000 or None)
        return f"{container}/{name}" if container else name

    # -- execution ---------------------------------------------------------------------------

    def execute(self, sql: str, timeout_s: float | None = None, *,
                before_send: Callable[[], None] | None = None) -> list[tuple]:
        """Rows for a query; `[]` for a statement that returns none, which the WRITE PATH needs.

        `timeout_s` bounds the statement as `execute_arrow` bounds one, by the driver's call timeout, and ends it with
        `QueryTimedOut`; enrich passes it for every statement it sends. None, as the write path calls it, is today's
        unbounded call. A statement that times out is attempted once: `_with_cursor` retries only ORA-01466.

        `Runtime.write` runs the approved mutation through this method, and `oracledb` raises
        DPY-1003 from `fetchall()` on a statement that returns no rows -- where sqlite3 answers
        `[]` and DuckDB answers a row count. Without the `description` check an Oracle write
        crashes inside the adapter instead of completing. Measured, not assumed.

        And it COMMITS when not read-only. `oracledb` does not autocommit (`PostgresAdapter`
        passes `autocommit=True` for the same reason), so an approved write would execute, return
        cleanly, and be rolled back on close -- data loss with a success reported to the caller.
        Under `read_only` there is nothing to commit: the transaction is read-only by
        construction, and committing would end it.
        """
        self._refuse_unless_read(sql)

        def _run(cur):
            if timeout_s is not None:
                # Inside the work, after `_cursor()`'s own `SET TRANSACTION READ ONLY`, as `execute_arrow` sets it.
                _set_call_timeout(cur.connection, int(timeout_s * 1000))
            if before_send is not None:
                # A watched runtime's write, checked once its connection is leased and set up, right before the
                # statement: what it raises sends nothing, and no DML has run to roll back.
                before_send()
            cur.execute(sql)
            if cur.description is not None:
                rows = cur.fetchall()
            else:
                # A DML statement: report the affected-row count, which is what `Runtime.write`
                # reads to fill `rows_affected` (`result[0][0]` when it is a single int). Returning
                # `[]` here parsed cleanly and made every Oracle write report no row count at all,
                # silently -- the DuckDB path this adapter is measured against answers a count.
                # `rowcount` is read BEFORE the commit and verified to survive it.
                rows = [(cur.rowcount,)] if cur.rowcount is not None and cur.rowcount >= 0 else []
            if not self._read_only:
                # The LEASED connection, not an adapter-wide one -- `cur.connection` is the only
                # correct referent once connections are per-operation, and committing anything
                # else would commit a different caller's transaction.
                cur.connection.commit()
            return rows

        # Retried only under read_only, where the DDL race lives; a write is never re-executed by
        # `_with_cursor`, which is what makes retrying safe to apply on this shared method.
        if timeout_s is None:
            return self._with_cursor(_run)
        return self._bounded(_run, timeout_s)

    def _bounded(self, work, timeout_s: float | None):
        """`work` through `_with_cursor`, its driver errors read as a bounded call's: the driver's own word for the
        bound's end (`_TIMEOUT_CODES`) is `QueryTimedOut`, someone else's cancel `QueryCancelled`, anything else as the
        driver raised it. One reading for `execute` and `execute_arrow`, so the two cannot disagree."""
        try:
            return self._with_cursor(work)
        except self._oracledb.DatabaseError as exc:
            if timeout_s is not None and _is_timeout(exc):
                raise QueryTimedOut(f"query timed out after {timeout_s}s") from exc
            if _is_cancel(exc):
                raise QueryCancelled(f"the source cancelled the query: {exc}") from exc
            raise

    # Statements `validate` will hand to Oracle's parser. Default-deny for a second, sharper
    # reason than `_READ_LEADERS`: **`cursor.parse()` EXECUTES DDL.** Measured -- 
    # `parse("CREATE TABLE parse_ddl_probe (id NUMBER)")` returned without error and the table
    # existed afterwards, and it did so INSIDE a read-only transaction, because the DDL's implicit
    # commit ends that transaction first. A validation seam that runs what it is asked to check is
    # worse than no validation, so the allowlist is what stands between the two.
    _VALIDATABLE = frozenset({"SELECT", "WITH", "INSERT", "UPDATE", "DELETE", "MERGE"})

    def validate(self, sql: str) -> None:
        """Prove a statement is executable WITHOUT executing it. Raises if it is not.

        The deciders prove every plan against the source before approving it, because a snapshot
        can be stale and only the source knows the truth. They did that by issuing
        `EXPLAIN <sql>`, which is Postgres and DuckDB syntax and **is not Oracle's**: measured,
        `EXPLAIN SELECT id FROM t` is ORA-02000, "missing PLAN keyword". Every Oracle plan would
        have been refused as EXPLAIN_FAILED before execution -- the adapter's own tests never
        traversed the deciders, so nothing caught it.

        Oracle's documented form, `EXPLAIN PLAN FOR <sql>`, is not the fix either: it INSERTS the
        plan into PLAN_TABLE, so on the read-only adapter that does the proving it fails with
        ORA-01456, "may not perform insert, delete, update operation inside a READ ONLY
        transaction". Measured both ways -- it succeeds on a writable connection and fails on the
        read one, which is the one that needs it.

        `cursor.parse()` is the mechanism that fits: it validates syntax, column existence and
        object existence -- ORA-00936, ORA-00904, ORA-00942 respectively -- inside a read-only
        transaction, and measured, parsing `INSERT INTO t VALUES (99)` left the row count
        unchanged. Its one sharp edge is DDL, which it runs; `_VALIDATABLE` is the guard.
        """
        leader = _leading_keyword(sql)
        if leader not in self._VALIDATABLE:
            raise ReadOnlyViolation(
                f"refusing to validate a {leader or 'statement'} statement: Oracle's parser "
                f"EXECUTES DDL, so validation is only safe for {sorted(self._VALIDATABLE)}"
            )
        self._refuse_unless_read(sql)

        def _parse(cur):
            cur.parse(sql)

        # Probe-bounded. A parse is the engine asking the source about a statement, and a hard
        # parse that stalls used to block every other caller; now it bounds itself and holds only
        # its own leased connection while it does.
        self._with_cursor(_parse, self._probe_timeout_ms)

    def source_unavailable(self, exc: BaseException) -> bool:
        """The proof seam's question: did the source not answer, rather than answer no."""
        return unavailable_fault(exc)

    def execute_arrow(self, sql: str, timeout_s: float | None = None, *,
                      before_send: Callable[[], None] | None = None) -> pa.Table:
        """Run a query and return Arrow, bounding it by the driver's own call timeout. `before_send` runs once the
        connection is leased and set up, right before the statement, on every attempt.

        `Connection.call_timeout` is milliseconds and is the driver's supported way to bound a
        round trip; a `threading.Timer` calling `cancel()` -- the shape the SQLite and DuckDB
        adapters use -- is not equivalent here, because it races the fetch rather than the call.
        The lease clears the timeout on release, so one bounded query cannot bound the next.
        """
        # ONE ordering still matters, and it is why the timeout is applied inside `_fetch` rather
        # than handed to `_lease`: `_cursor()` issues its own `SET TRANSACTION READ ONLY` round
        # trip, and a tight query timeout applied before that would bound the SAFEGUARD's setup
        # instead of the query -- on the first attempt and on every DDL-race retry alike.
        #
        # What is gone is the save/restore of a previous value. That existed because one
        # connection was shared for the adapter's lifetime, so a leaked timeout bounded every
        # later call and a `previous` read outside the lock could capture another thread's
        # tightened value and write it back as the original. A leased connection is held by one
        # caller and cleared on release, so there is no previous value to preserve and no other
        # thread to race -- which is the concurrency bug removed rather than guarded.
        self._refuse_unless_read(sql)

        def _fetch(cur):
            if timeout_s is not None:
                _set_call_timeout(cur.connection, int(timeout_s * 1000))
            if before_send is not None:
                before_send()
            cur.execute(sql)
            names = [d[0] for d in cur.description] if cur.description else []
            return names, cur.fetchall()

        # The driver's own word for the bound's end (`_TIMEOUT_CODES`) is a timeout, raised as `QueryTimedOut` rather
        # than letting a driver code reach the caller as an opaque source error, and nothing else is one, however long
        # the call ran: the adapter cannot time the bound, which covers each round trip, some of them the driver's own
        # between rows (Codex's reviews of #179). ORA-01013 is someone else's cancel, since the driver cancels its own
        # bound and reports DPY-4024 (the review gate on M188). `_bounded` reads both, for `execute` too.
        names, rows = self._bounded(_fetch, timeout_s)

        # Column-major, by position, so duplicate output names survive -- a dict would collapse
        # `SELECT a AS x, b AS x` into one column and silently change the result.
        columns = list(zip(*rows)) if rows else [() for _ in names]
        arrays = [pa.array(list(col)) for col in columns]
        return pa.Table.from_arrays(arrays, names=names)


    # -- governance ---------------------------------------------------------------------------

    # The target gap between two UNVERIFIED lines. What is DELIVERED is this rounded UP to the
    # next whole probe cadence, because a line can only be emitted where a probe runs -- so with
    # `read_only_ttl_s` at 2400s against this 3600s cap the widest silence is 4800s, two cadences,
    # not 3600s and not one cadence. "Whichever is longer" was the earlier statement of this and
    # it is wrong wherever the cadence does not divide the cap. Doubling alone goes quiet for a
    # day after a day, which is the silence the cap does prevent, within that rounding.
    _RO_UNVERIFIED_MAX_GAP_S = 3600.0

    # `SELECT ... FOR UPDATE` is the only candidate of five that FLIPPED with the open mode, and
    # it was measured against both -- READ WRITE and READ ONLY -- because a check that only ever
    # runs against one case is not measured, which is the mistake this method's privilege query
    # made four times. `WHERE 1=0` is what makes it safe to run at boot against a customer table:
    # it matches no rows, so it takes no row lock, and it still raises. The others and why they
    # cannot serve: `SYS_CONTEXT('USERENV','DATABASE_ROLE')` reports PRIMARY for a read-only PDB,
    # seeing only a Data Guard standby; a harmless `DELETE ... WHERE 1=0` is refused for PRIVILEGE
    # (ORA-41900) in BOTH modes, because Oracle checks privilege first; `LOCK TABLE` and
    # `SET TRANSACTION READ WRITE` both SUCCEED on a read-only database.
    _READ_ONLY_DB_PROBE = "SELECT 1 FROM dual WHERE 1=0 FOR UPDATE"

    def _database_refuses_writes(self) -> bool:
        """Whether the DATABASE itself refuses every write, measured rather than inferred.

        Runs on the normal read path, inside `SET TRANSACTION READ ONLY` like every other read.
        That looked like it would defeat the probe -- a write inside a read-only transaction is
        ORA-01456, which would be the answer in both modes and so distinguish nothing. Measured
        instead of assumed, and it is not: Oracle checks the open mode FIRST, so the two modes
        return different codes (ORA-01456 writable, ORA-16000 read-only) and the probe never has to
        leave the read-only transaction to tell them apart.

        Any other error answers False. This is a boot advisory; a probe that cannot run must not
        become an assurance, and `unverifiable` below is the honest verdict when it does not.
        """
        try:
            self._rows(self._READ_ONLY_DB_PROBE)
        except self._oracledb.DatabaseError as exc:
            return _is_read_only_database(exc)
        except Exception:
            return False
        return False

    def assert_read_only(self) -> tuple[str, str]:
        """Whether `read_only` rests on this adapter's gate alone, or on privilege as well.

        `_refuse_unless_read` stops direct DML and DDL, and it is the ONLY thing that stops DDL --
        Oracle's `SET TRANSACTION READ ONLY` does not. What it cannot stop is a write reached
        through PL/SQL: an `AUTONOMOUS_TRANSACTION` function runs in its own transaction, and a
        view can hide the call so that the statement text names nothing. Both measured.

        So the honest question at boot is not "is the gate on" but **"could this connection write
        if something got past the gate"**, and that is answerable: a principal that owns the schema
        can always write it, and object or ANY-table grants do the same -- **including grants that
        arrive through a ROLE, which `user_tab_privs` does not show at all**. When the answer is
        yes,
        `read_only` is one bug away from not holding, and narrowing the principal is the deployment
        response -- **though it is a reduction, not a fix, and this docstring said otherwise until
        it was measured.** A principal holding SELECT on one view and nothing else caused a row to
        be inserted, because a view resolves its references with the VIEW OWNER's rights. Dropping
        to SELECT removes every DIRECT write; it does not make the connection unable to cause one.

        Three verdicts. `gate_only` and `unverifiable` both come from auditing the CALLER, which
        cannot establish read-onlyness at all: a view resolves its references with the VIEW OWNER's
        rights, and a principal holding SELECT on one view and nothing else read it and a row was
        inserted, holding no EXECUTE, no DML and owning nothing.

        `constrained` does not audit the caller. It asks whether the DATABASE is open read-only,
        which is a different question and the only one whose answer survives the view. This method
        previously carried a paragraph explaining that no third verdict was reachable; that was
        drawn from two attempts which were BOTH privilege queries, in a method whose own evidence
        is that privilege is the wrong instrument. The generalisation was the error, not the two
        measurements it came from.

        Reports; never refuses. Refusing here would break every deployment that reads as its own
        schema owner, which is most of them, over a risk that requires hostile PL/SQL to realise.
        """
        if not self._read_only:
            return ("writable", "this adapter is not read-only, so the question does not apply")

        # Asked BEFORE any privilege query, because it answers a strictly stronger question and the
        # privilege answer is irrelevant once it holds. M66 deleted `constrained` as unreachable
        # after two attempts, and the conclusion drawn was that no verdict above `unverifiable`
        # exists for a minimal read principal. That conclusion was too broad: both attempts were
        # PRIVILEGE queries, and the row's own evidence is that privilege is the wrong instrument.
        # The open mode is not a privilege question. Measured on the shape M66 could not close --
        # a definer-rights view over an AUTONOMOUS_TRANSACTION function, which writes for a caller
        # holding SELECT and nothing else -- the write is refused with ORA-16000 on a read-only
        # database, while plain SELECT keeps working.
        if self._database_refuses_writes():
            # Recorded so `_recheck_read_only` knows there is an assurance to lose. Without this
            # the verdict is a string a human read once.
            self._record_constrained(time.monotonic())
            return ("constrained", (
                "this database is open READ ONLY, so it refuses every write from every principal, "
                "including the one path this adapter's gate cannot see: a SELECT that reaches an "
                "AUTONOMOUS_TRANSACTION function through a view. Measured on exactly that shape -- "
                "refused with ORA-16000 while plain reads kept working. This is the only "
                "deployment in which read_only is enforced by the database rather than by this "
                "process. Note the scope: it was true when this connection opened, and it is re-probed "
                "on a bounded TTL thereafter -- reopening the database READ WRITE ends it and "
                "is reported as a LAPSED warning within that window, which is the exposure"))
        # Object privileges are read through `ALL_TAB_PRIVS`, across THREE grantee routes, and
        # scoped to the governed schema. Every part of that is a measured correction of a wrong
        # earlier version.
        #
        #   ROUTE. `USER_TAB_PRIVS` does not show role-granted privileges -- 0 rows even
        #   unfiltered for a principal that could insert -- and shows nothing for a grant made to
        #   PUBLIC either, which a principal can also use. Both measured, both reported
        #   `constrained` while the principal wrote.
        #
        #   PRIVILEGE. **EXECUTE belongs in this list and its absence was the worst hole**, because
        #   it is the threat itself: a principal holding EXECUTE on an AUTONOMOUS_TRANSACTION
        #   function owns nothing, holds no DML, and writes anyway. Measured -- verdict
        #   `constrained`, and `SELECT owner.f_writes FROM dual` inserted a row. The method's own
        #   docstring described that attack while the query was blind to it.
        #
        #   DROPPED OBJECTS. `BIN$...` is Oracle's recycle-bin naming, and a dropped table keeps
        #   its grants there. Measured: a SELECT-only principal reported `gate_only` on the
        #   strength of a PUBLIC INSERT held by a table that no longer exists. That is the failure
        #   that matters most for an advisory -- not a missed warning but an unearned one, because
        #   a verdict that cannot reach `constrained` is a warning nobody reads.
        #
        #   SCOPE. Restricted to `table_schema = :owner` because PUBLIC holds **1829** EXECUTE
        #   grants outside it on this instance alone -- DBMS_* and friends. Counting those makes
        #   every connection report `gate_only` forever, and a warning that is always on is a
        #   warning nobody reads. What matters is who can write the schema under governance.
        owned, direct, public, via_role, sysprivs = self._rows(
            "SELECT (SELECT count(*) FROM all_tables "
            "         WHERE owner = SYS_CONTEXT('USERENV','SESSION_USER')) AS owned, "
            "       (SELECT count(*) FROM all_tab_privs WHERE table_schema = :owner "
            "         AND privilege IN ('INSERT','UPDATE','DELETE','EXECUTE','ALTER') AND table_name NOT LIKE 'BIN$%' "
            "         AND grantee = SYS_CONTEXT('USERENV','SESSION_USER')) AS direct, "
            "       (SELECT count(*) FROM all_tab_privs WHERE table_schema = :owner "
            "         AND privilege IN ('INSERT','UPDATE','DELETE','EXECUTE','ALTER') AND table_name NOT LIKE 'BIN$%' "
            "         AND grantee = 'PUBLIC') AS public_grants, "
            "       (SELECT count(*) FROM all_tab_privs WHERE table_schema = :owner "
            "         AND privilege IN ('INSERT','UPDATE','DELETE','EXECUTE','ALTER') AND table_name NOT LIKE 'BIN$%' "
            "         AND grantee IN (SELECT role FROM session_roles)) AS via_role, "
            "       (SELECT count(*) FROM session_privs WHERE privilege IN "
            "         ('INSERT ANY TABLE','UPDATE ANY TABLE','DELETE ANY TABLE', "
            "          'CREATE ANY TABLE','DROP ANY TABLE','ALTER ANY TABLE','CREATE TABLE', "
            "          'CREATE PROCEDURE','CREATE ANY PROCEDURE','EXECUTE ANY PROCEDURE', "
            "          'CREATE ANY TRIGGER','CREATE JOB','CREATE ANY JOB')) AS sysprivs "
            "FROM dual", owner=self._schema
        )[0]
        granted = direct + public + via_role
        if owned or granted or sysprivs:
            return ("gate_only", (
                f"this read-only connection CAN write {self._schema}: it owns {owned} table(s), "
                f"holds {granted} write-shaped object privilege(s) there ({direct} direct, "
                f"{via_role} through a role, {public} granted to PUBLIC -- INSERT/UPDATE/DELETE/"
                f"ALTER, and EXECUTE, which is enough on its own), and holds {sysprivs} "
                "write-shaped system privilege(s). Direct writes are refused by this adapter, but "
                "a SELECT that reaches an AUTONOMOUS_TRANSACTION function -- possibly through a "
                "view, where the statement text names nothing -- is not something any statement "
                "check can see. Narrowing this principal to SELECT removes every direct write "
                "and is worth doing, but it does NOT make the connection unable to cause one: "
                "measured, SELECT on a single view was enough, because a view resolves its "
                "references with the VIEW OWNER's rights. Read-only here is the DATABASE's to "
                "enforce"))

        # No write-shaped privilege found. That is NOT "cannot write", and no further query about
        # THIS CALLER would make it one -- arrived at by deleting two attempts rather than by
        # reasoning. What that does not license is the stronger claim this comment used to make,
        # that no query of any kind could: the open-mode probe above reaches `constrained` and is
        # not a question about the caller at all.
        #
        # Measured: a principal holding SELECT on ONE VIEW and nothing else -- no EXECUTE, no DML,
        # owning nothing -- read that view and a row was inserted, because a view resolves its
        # references with the VIEW OWNER's rights and the function inside ran as the owner. So
        # auditing the CALLER cannot establish read-onlyness at any level of thoroughness.
        #
        # Two verdicts were tried HERE -- both about the caller -- and both removed as unreachable,
        # each verified against a live instance rather than argued. Both remain unreachable; what
        # was wrong was concluding from them that the property itself could not be established:
        #
        #   `constrained` ("no write path exists") -- needs the schema's source to prove absence,
        #   and `ALL_SOURCE` shows a non-owner nothing. DBA_SOURCE shows it but needs SELECT ANY
        #   DICTIONARY, the privilege this method's own advice says not to grant.
        #
        #   `gate_only` by CODE ("the schema declares AUTONOMOUS_TRANSACTION") -- same wall from
        #   the other side. Every principal that can see the source is already `gate_only` by
        #   privilege above: the owner (owns tables), an EXECUTE holder (EXECUTE is write-shaped).
        #   Enumerated over four principal shapes and none reached it. I added that branch in the
        #   same commit that deleted `constrained` for being unreachable.
        return ("unverifiable", (
            f"no write-shaped privilege on {self._schema} was found for this connection, and that "
            "is NOT the same as this connection being unable to write. A view resolves its "
            "references with the VIEW OWNER's rights, so SELECT on one view is enough to reach a "
            "subprogram that writes in its own transaction -- measured, a principal holding "
            "exactly that caused a row to be inserted. **Do not treat read_only=True as a "
            "guarantee here.** This is the best verdict a minimal read principal can produce, so "
            "it is not a misconfiguration to fix; the action is to enforce read-only in the "
            "DATABASE -- a genuinely restricted account, or an accepted and documented risk"))

    def assert_enforcing(self) -> tuple[str, str]:
        """Can this CONNECTION be trusted to have VPD applied to it? -> (verdict, reason).

        M57. Under the 2026-08-29 decision the database enforces row security, which makes the
        connecting principal the single point of failure: a connection privileged enough to bypass
        VPD means nothing enforces, silently, and no adapter previously inspected this at all.

        FOUR verdicts, and `bypassing` is the point. (This said "three" while listing four,
        which is the kind of drift a docstring acquires when a verdict is added to the list and
        not to the sentence above it.)

          `bypassing`    -- measured to bypass. **The caller WARNS; nothing refuses**, and this
                            line said "Refuse." until **M74**. That is a decision and not an
                            oversight: under the 2026-08-29 direction the ENGINE still enforces
                            RLS/CLS, so a bypassing connection today is one where mnemiq's own
                            filters are still in force, and refusing to boot would take a working
                            deployment down over a control that is not yet load-bearing. When
                            delegation lands -- **M57** -- this must become fail-closed. What DID
                            change: the verdict cannot be acknowledged away, because an
                            acknowledgement made while it is latent would still be set on
                            the day enforcement moves to the database and it stops being
                            latent.
          `unverifiable` -- no policy is attached to anything this connection can see, so there is
                            nothing to enforce and nothing to confirm.
          `partial`      -- some tables carry a policy and some do not. NOT an acceptance: the
                            ungoverned ones are ungoverned.
          `attached`     -- every table this connection can see carries an enabled policy, and
                            this principal holds no bypass privilege. **Still NOT a guarantee of
                            enforcement**, and the name says so deliberately.

        `partial` exists because counting policies per SCHEMA is a false positive. Measured: with
        a policy on one table and none on the table actually queried, a schema-level count
        reported `attached` while that query returned every row. That is the same flaw the
        Postgres check documents as `rls_tables` counting enabled-ness rather than coverage --
        which this adapter carried across without carrying the caveat, until a review asked.
        Coverage is per TABLE and the counts are in the reason string, because "3 of 47 governed"
        is the fact an operator needs and a single verdict word cannot hold it.

        Why `attached` is the strongest honest answer, and the reason this is not a port of the
        Postgres check: **a VPD policy function that returns NULL yields no predicate.** Measured
        on 23ai -- 2 of 2 rows returned, no privilege involved anywhere -- while `ALL_POLICIES`
        still reports that policy `enable = 'YES'`. Returning `''` behaves identically. So a
        catalog enumeration sees a healthy, attached, enabled policy that restricts nothing, and
        the obvious implementation -- count the policies, call it enforcing -- is wrong in a way
        that looks right. Establishing enforcement would mean executing the policy function, which
        is arbitrary PL/SQL belonging to the deployment, not to us.

        The privilege test is `SESSION_PRIVS`, not a role name. Measured across five principals:
        `EXEMPT ACCESS POLICY` present is EXACTLY the set that bypassed -- an explicit grantee and
        `SYS`, which holds it implicitly -- while the schema OWNER and a `DBA`-role user both had
        VPD APPLIED and both showed 0. So the Postgres intuitions do not transfer in either
        direction: Oracle's owner does not bypass where Postgres's does, and Oracle's DBA does not
        bypass despite documentation that reads as though it might.

        **A SYSDBA connection is caught by the same privilege test, and is not checked
        separately.** An earlier draft added an `ISDBA` branch as belt-and-braces; mutation showed
        removing it broke nothing, and probing showed why: any `AS SYSDBA` connection becomes
        `SESSION_USER = SYS` and holds EXEMPT ACCESS POLICY implicitly, so the privilege test
        always fires first -- including for a non-SYS user granted SYSDBA, measured as
        `exempt=1 isdba=TRUE session_user=SYS`. The branch was unreachable. An unreachable branch
        in a security check is worse than no branch: it reads as protection, no test can cover it,
        and it rots unnoticed. The FACT is kept here; the dead code is not.
        """
        row = self._rows(
            "SELECT (SELECT count(*) FROM session_privs "
            "         WHERE privilege = 'EXEMPT ACCESS POLICY') AS exempt, "
            "       (SELECT count(*) FROM all_tables WHERE owner = :owner) AS tables, "
            "       (SELECT count(DISTINCT p.object_name) FROM all_policies p "
            "         JOIN all_tables t ON t.owner = p.object_owner "
            "                          AND t.table_name = p.object_name "
            "         WHERE p.object_owner = :owner AND p.enable = 'YES' "
            "           AND p.sel = 'YES') AS governed "
            "FROM dual",
            owner=self._schema,
        )[0]
        exempt, tables, governed = int(row[0]), int(row[1]), int(row[2])

        if exempt:
            return ("bypassing", "this principal holds EXEMPT ACCESS POLICY, which exempts it "
                                 "from every VPD policy in the database. A SYSDBA connection "
                                 "reaches this branch too: it holds the privilege implicitly")
        caveat = ("Not proof of enforcement in any case: a policy function returning NULL, or "
                  "'', is reported enabled and restricts nothing.")
        if governed == 0:
            return ("unverifiable", f"no table owned by {self._schema} that this connection can "
                                    f"see carries an enabled VPD policy on SELECT "
                                    f"({tables} table(s) visible), so nothing is enforcing row "
                                    f"security here")
        if governed < tables:
            return ("partial", f"{governed} of {tables} tables owned by {self._schema} carry an "
                               f"enabled SELECT policy; the other {tables - governed} are "
                               f"ungoverned. {caveat}")
        return ("attached", f"all {tables} visible tables owned by {self._schema} carry an "
                            f"enabled SELECT policy and this principal holds no bypass "
                            f"privilege. {caveat}")


class ReadOnlyViolation(RuntimeError):
    """A read-only adapter was asked to run something that is not a read."""


class ConnectionUnusable(ConnectionError):
    """The driver calls this connection unhealthy, so the adapter wrote no bound on it and did not
    make the call the bound was for (`_usable`).

    A `ConnectionError`, which `unavailable_fault` reads as the source's: the session could not
    be asked."""


_LEAD_COMMENT = re.compile(r"\A(?:\s+|--[^\n]*|/\*.*?\*/)+", re.S)
_LEAD_WORD = re.compile(r"\A[A-Za-z_][A-Za-z_0-9]*")


# What `_name_resolve` returns when Oracle resolves a name to something other than PL/SQL, or to
# nothing; distinct objects, so neither can be mistaken for a resolution.
_NOT_PLSQL = object()
_UNRESOLVED = object()
# ORA-06564 (does not exist), ORA-00980 (synonym translation no longer valid), ORA-01775 (looping
# chain of synonyms): a synonym that does not resolve, which is never read as "not a function".
_SYNONYM_DOES_NOT_RESOLVE = frozenset({6564, 980, 1775})


# The object types sharing the namespace a schema-level name resolves in, the one NAME_RESOLVE
# searches: Oracle's "Database Object Names and Qualifiers". Private synonyms share it too, and
# are followed instead of ending the chain. A materialized view's name is its table's.
_SHARED_NAMESPACE = ", ".join(f"'{t}'" for t in (
    "TABLE", "VIEW", "SEQUENCE", "PROCEDURE", "FUNCTION", "PACKAGE", "TYPE", "OPERATOR",
    "MATERIALIZED VIEW"))

# One hop of a chain, by stored owner and name, and what a name names where a chain ends among the types of the
# namespace a schema-level name resolves in: the statements Superset mode's extension runs for the same walk.
_HOP_SQL = ("SELECT table_owner, table_name, db_link FROM all_synonyms "
            "WHERE owner = :owner AND synonym_name = :name")
_OBJECT_SQL = ("SELECT object_type FROM all_objects WHERE owner = :owner AND object_name = :name "
               f"AND object_type IN ({_SHARED_NAMESPACE})")
_ORACLE_MAINTAINED_SQL = "SELECT username FROM all_users WHERE oracle_maintained = 'Y'"
# The types that hold no code a call could run, and those whose member a qualified call is.
_DATA_TYPES = frozenset({"TABLE", "VIEW", "SEQUENCE", "MATERIALIZED VIEW"})
_MEMBER_HOLDERS = frozenset({"PACKAGE", "TYPE"})

# The members of Oracle's own packages a qualified call may reach, by the package's owner and name as the catalogue
# resolves them: functions of their arguments alone, which read no table. DBMS_LOB's SUBSTR, INSTR and GETLENGTH read a
# file on the database server where their argument is a BFILE; only a column the grant lists can be one there, since
# BFILENAME, which makes one, is refused. Every other member of an Oracle-maintained package or type, and every function
# of an Oracle-maintained schema, is refused. A `*` stands for any run of characters. The same list as Superset mode's
# extension (its `reads.ORACLE_ALLOWED`).
ORACLE_ALLOWED: dict[tuple[str, str], tuple[str, ...]] = {
    ("SYS", "DBMS_LOB"): ("SUBSTR", "INSTR", "GETLENGTH", "COMPARE", "GETCHUNKSIZE", "ISTEMPORARY"),
    ("SYS", "UTL_RAW"): ("CAST_TO_*", "CAST_FROM_*", "LENGTH", "SUBSTR", "CONCAT", "REVERSE", "COMPARE", "CONVERT",
                         "TRANSLATE", "BIT_*"),
    ("SYS", "UTL_ENCODE"): ("BASE64_ENCODE", "BASE64_DECODE"),
    ("SYS", "UTL_I18N"): ("RAW_TO_CHAR", "STRING_TO_RAW", "*_REFERENCE"),
    ("SYS", "DBMS_XMLGEN"): ("CONVERT",),
    ("SYS", "DBMS_ASSERT"): ("ENQUOTE_*",),
    ("SYS", "DBMS_CRYPTO"): ("HASH", "MAC"),
    ("SYS", "DBMS_UTILITY"): ("GET_HASH_VALUE",),
    ("SYS", "DBMS_RANDOM"): ("VALUE", "STRING"),
}


def oracle_member_allowed(owner: str, holder: str, member: str) -> bool:
    """Whether `ORACLE_ALLOWED` names `member` of the package or type `holder` that `owner` owns, all as stored."""
    return any(fnmatch.fnmatchcase(member, pattern) for pattern in ORACLE_ALLOWED.get((owner, holder), ()))


def _walk(rows, login: str, owner: str, stored: str) -> tuple:
    """Where the name `stored`, read in schema `owner` by a session whose user is `login`, ends, as Oracle resolves a
    schema-level name: the schema's object or private synonym of it; each synonym followed to its target; and a name
    the login's own schema holds nothing of (every object there is listed, so a name missing is missing) taken from
    PUBLIC's synonym of it, as Oracle takes it. The same walk as Superset mode's extension (its `reads._walk`).

    `("object", its owner, its name, its types, whether the chain went through PUBLIC)` where an object ends it;
    `("nothing",)` where nothing answers the name at all, in `owner` or PUBLIC; `("link",)` where the chain cannot be
    followed to its end: a hop over a database link, which is never resolved; a cycle; a synonym whose target nothing
    answers; and a name in a schema other than the login's that the session's dictionary lists nothing for."""
    at_owner, name, through_public, hopped, seen = owner, stored, None, False, set()
    while (at_owner, name) not in seen:
        seen.add((at_owner, name))
        hop = rows(_HOP_SQL, owner=at_owner, name=name)
        if hop:
            target_owner, target, link = hop[0]
            if link is not None:
                return ("link",)
            through_public = bool(through_public)
            at_owner, name, hopped = target_owner or at_owner, target, True
            continue
        types = {r[0] for r in rows(_OBJECT_SQL, owner=at_owner, name=name)}
        if types:
            return ("object", at_owner, name, types, bool(through_public))
        if at_owner == login:
            through_public = True if through_public is None else through_public
            at_owner = "PUBLIC"
            continue
        return ("nothing",) if at_owner == "PUBLIC" and not hopped else ("link",)
    return ("link",)


def _unqualified_reaches(rows, schema: str, login: str, stored: str, oracle_maintained) -> str | None:
    """What an unqualified call of the name `stored` reaches from CURRENT_SCHEMA `schema` (`_walk`): `function` where it
    ends at an object that is not data, outside Oracle's own schemas for a chain PUBLIC's synonym starts; None where it
    ends at data, or at Oracle's own code through PUBLIC; `link` where it cannot be followed to its end."""
    end = _walk(rows, login, schema, stored)
    if end[0] != "object":
        return "link"
    _, at_owner, _, types, through_public = end
    if types <= _DATA_TYPES:
        return None
    return None if through_public and at_owner in oracle_maintained() else "function"


def _member_of(holder: tuple, member: str, oracle_maintained) -> str:
    """What a call of `member` of the object `holder` (an `_walk` end) reaches: `placed` for a member of Oracle's own
    package or type that `ORACLE_ALLOWED` names, `oracle` for any other member of Oracle's own, `function` for a member
    of a user's, `link` for an object no member of which a call can name (a table, a function)."""
    _, owner, name, types, _ = holder
    if not types & _MEMBER_HOLDERS:
        return "link"
    if owner in oracle_maintained():
        return "placed" if oracle_member_allowed(owner, name, member) else "oracle"
    return "function"


def qualified_reaches(rows, schema: str, login: str, parts: tuple[str, ...], oracle_maintained) -> str:
    """What a call `parts[0].parts[1](...)` (or of three parts) reaches from a session whose current schema is
    `schema` and whose user is `login`, every part as Oracle stores it, as Oracle reads a qualified call. The same
    reading as Superset mode's extension (its `reads.qualified_reaches`).

    Two parts: the qualifier first as a schema-level name (`_walk`), whose member the call is where it names a package
    or an object type (`_member_of`); else, where nothing answers it, as a schema, the call being that schema's
    function, type or operator. Three parts: a schema (a first part that names nothing else), its package or type, a
    member. `function` where the call runs a user's code; `oracle` where it runs Oracle's own, other than what
    `ORACLE_ALLOWED` names. `placed` where it runs none of that: an allowed member, data, or nothing at all in the
    login's own schema. `link` where it cannot be placed: a chain over a database link or that cannot be followed to
    its end, a qualifier naming anything else, a name in another schema the session's dictionary lists nothing for,
    and a call of more parts."""
    if len(parts) == 2:
        qualifier, name = parts
        holder = _walk(rows, login, schema, qualifier)
        if holder[0] == "link":
            return "link"
        if holder[0] == "object":
            return _member_of(holder, name, oracle_maintained)
        end = _walk(rows, login, qualifier, name)
        if end[0] == "link":
            return "link"
        if end[0] == "nothing" or end[3] <= _DATA_TYPES:
            return "placed"
        return "oracle" if end[1] in oracle_maintained() else "function"
    if len(parts) == 3:
        owner, holder_name, member = parts
        if _walk(rows, login, schema, owner)[0] != "nothing":
            return "link"
        holder = _walk(rows, login, owner, holder_name)
        if holder[0] == "link":
            return "link"
        if holder[0] == "nothing":
            return "placed"
        return _member_of(holder, member, oracle_maintained)
    return "link"


def _chunks(items, size: int):
    """`items` in slices of `size`: an Oracle IN list is capped at 1,000 (ORA-01795)."""
    for start in range(0, len(items), size):
        yield items[start:start + size]


def _leading_keyword(sql: str) -> str:
    """The statement's first keyword, upper-cased, with leading comments stripped.

    Comments are stripped in a loop rather than once: `/* a */ -- b\n DROP` interleaves the two
    forms, and a single pass over either one leaves the other in front of the keyword. A prefix
    scan that a comment can hide DDL behind is not a gate.
    """
    prev = None
    while sql != prev:
        prev = sql
        sql = _LEAD_COMMENT.sub("", sql, count=1)
    m = _LEAD_WORD.match(sql)
    return m.group(0).upper() if m else ""


def _is_read_only_database(exc: Exception) -> bool:
    """ORA-16000: the DATABASE refused a write, as opposed to this connection lacking privilege.

    The distinction is the whole value. Every other instrument in this file asks what the CALLER
    may do, and M66 established that the caller's privileges cannot answer whether a read plane can
    cause a write -- a principal holding SELECT on one view and nothing else caused a row to be
    inserted, because a view resolves its references with the VIEW OWNER's rights. ORA-16000 is not
    a privilege verdict. It is the database saying that nothing writes here, whoever asks.

    Same code-first, string-fallback shape as `_is_ddl_race`, for the same reason.
    """
    err = exc.args[0] if exc.args else None
    if getattr(err, "code", None) == 16000 or getattr(err, "full_code", None) == "ORA-16000":
        return True
    return "ORA-16000" in str(exc)


# Names per IN-list in the batched dictionary reads: Oracle refuses an IN-list of more than 1,000 items (ORA-01795).
DICTIONARY_BATCH = 500

_NO_SIZE = TableSize(rows=None, avg_row_len=None, analyzed=None, stale=None)


def _batches(items: list) -> list[list]:
    return [items[i:i + DICTIONARY_BATCH] for i in range(0, len(items), DICTIONARY_BATCH)]


def _in_list(names: list[str]) -> tuple[str, dict[str, str]]:
    binds = {f"t{i}": name for i, name in enumerate(names)}
    return ", ".join(f":{key}" for key in binds), binds


def _table_size(num_rows, avg_row_len, analyzed, stale) -> TableSize:
    """A table's `ALL_TAB_STATISTICS` row; `STALE_STATS` read three ways, so a NULL is unknown rather than fresh."""
    return TableSize(rows=num_rows, avg_row_len=avg_row_len,
                     analyzed=analyzed.isoformat(timespec="seconds") if analyzed is not None else None,
                     stale={"YES": True, "NO": False}.get(stale))


def _column_statistics(column, distinct, nulls, histogram, buckets, sample_size, analyzed, low, high,
                       scale) -> ColumnStatistics:
    return ColumnStatistics(column=column, distinct=distinct, nulls=nulls, histogram=histogram or "NONE",
                            buckets=buckets, sample_size=sample_size,
                            analyzed=analyzed.isoformat(timespec="seconds") if analyzed is not None else None,
                            low=low, high=high, scale=scale)


def _unique_keyed(constraints, indexes) -> frozenset[str]:
    """The columns a single-column, enforced key declares (`unique_columns`), from its constraint and index rows."""
    keys: dict[tuple[str, str], list[str]] = {}
    for name, kind, status, validated, column in constraints:
        if kind in ("P", "U") and status == "ENABLED" and validated == "VALIDATED":
            keys.setdefault(("constraint", name), []).append(column)
        else:
            keys.setdefault(("constraint", name), []).append("")  # makes the key unusable, whatever its width
    for name, uniqueness, status, index_type, column in indexes:
        usable = uniqueness == "UNIQUE" and status == "VALID" and not (index_type or "").startswith("FUNCTION")
        keys.setdefault(("index", name), []).append(column if usable else "")
    return frozenset(columns[0] for columns in keys.values() if len(columns) == 1 and columns[0])


def _is_ddl_race(exc: Exception) -> bool:
    """ORA-01466: this read-only transaction cannot read a definition that changed a moment ago.

    The CODE is checked first because it is exact. Measured against a live 23ai instance, the real
    exception is `oracledb.exceptions.DatabaseError` carrying `code=1466` and
    `full_code="ORA-01466"`; matching a substring of the rendered message would also be satisfied
    by a message that merely quotes the number. The string remains as a fallback for an error
    re-raised without the driver's own error object, which is the shape a wrapper would produce.
    """
    err = exc.args[0] if exc.args else None
    if getattr(err, "code", None) == 1466 or getattr(err, "full_code", None) == "ORA-01466":
        return True
    return "ora-01466" in str(exc).lower()


def _usable(con) -> None:
    """Raise `ConnectionUnusable`, with no call made, when the driver calls `con` unhealthy.

    python-oracledb 4.0.2 closes a connection itself when a call outlives `call_timeout` and the
    server does not answer the break that follows within the same bound (DPY-4011, "socket timed
    out while recovering from previous socket timeout"); measured on Oracle Free 23 in thin mode
    with a query that was only slow, standalone and pooled alike. Setting `call_timeout` on that
    connection dereferences the socket the driver dropped and segfaults: no `except` catches it,
    and it ends the process for every caller.

    `is_healthy()` is a local check, False for that dropped socket and also for a session the
    server said it is ending while the socket stays open. Skipping only the write ran the next
    statement unbounded on the second (the review gate on the first commit), and a ping to tell
    the two apart runs under whatever bound the connection already carries, which can be none
    (Codex's review of #182). So neither gets the write nor the call it was about to bound: the
    session is gone or going, and the caller hears it as the source's. What this holds is that
    no `call_timeout` write reaches an unhealthy connection and no bound is skipped. A session
    the server starts ending between two checks still gets the calls that come before the next
    one (`_cursor`'s rollback and SET TRANSACTION READ ONLY, the read-only probe, a query asked
    for with no bound), each under whatever bound is already in force on the connection, as
    before this guard (Codex's second review of #182).
    """
    if not con.is_healthy():
        raise ConnectionUnusable(
            "the Oracle driver reports this connection unhealthy, so the adapter wrote no bound "
            "and did not make the call it was for")


def _set_call_timeout(con, ms: int) -> None:
    """Set `con.call_timeout` on a connection `_usable` passes. Every write of `call_timeout` in
    this file goes through here, and a test holds it to that."""
    _usable(con)
    con.call_timeout = ms


# The codes a bounded call's end takes, by the driver's own error list (python-oracledb 4.0.2, read
# again on 26.1.0, the locked version, unchanged), each by its code so a reworded message changes
# nothing: DPY-4024, the call timeout ("call timeout of 300 ms exceeded", measured on Oracle Free
# 23), which thin mode raises after cancelling the call itself and to which the driver maps thick
# mode's DPI-1067; and ORA-03156, the server's own statement timeout. Nothing else is a timeout, and
# no clock makes one (Codex's reviews of #179). ORA-01013, the cancel, matched as one by M187 and
# then once a deadline the adapter measured had passed, is always someone else's: the adapter never
# cancels and the driver reports its own bound as DPY-4024 (`_is_cancel`). DPY-4011, a closed
# connection, is the source's, an outage the runner reads through the adapter's classifier (M188),
# with the one exception the driver names (`_BOUND_ENDED_CLOSING`). The code is read off the
# driver's error object (`full_code`) where the error carries one, so an application error whose
# message quotes a timeout code (`ORA-20001: ... DPY-4024`) is not one (Codex's first review of
# #176); an error with no code, a wrapped or a synthetic one, is read by its text, where the word
# "timeout" alone counts too, the fallback the matcher has always had. A driver error of another
# code whose message says "timeout" (ORA-12170, a connect timeout; ORA-12609, a receive timeout) is
# not the query's timeout: the driver fills `full_code` from the code its message leads with, so an
# error so led is read by its code, those being the connection's and not a bounded call's end, and
# one whose message leads with no code goes down the text branch (the gate on the second commit).
_TIMEOUT_CODES = frozenset({"DPY-4024", "ORA-03156"})
_TIMEOUT_SPELLINGS = tuple(code.lower() for code in sorted(_TIMEOUT_CODES)) + ("timeout",)

# The line thin mode puts under DPY-4011 when a call outlived `call_timeout` and the break it then
# sent went unanswered within the same bound, so the driver closed the connection itself
# (python-oracledb 4.0.2, `_process_message`; still so on 26.1.0, by the live test
# `test_a_slow_query_the_driver_closes_at_its_bound_is_a_timeout`). The bound's end in the driver's
# own words: measured on Oracle Free 23 with a query that was only slow, 0.4 s a row under a 1 s
# bound, so a server that answers ends this way, and is read as a timeout the model may answer with
# a cheaper query rather than an outage that ends the turn. A source that drops off the network
# mid-query leaves the same line, the residual this accepts: each repaired attempt reads as a
# timeout until one meets the outage, at a pool acquire that opens a session, and the loop's attempt
# limit bounds how many (an idle pooled session is pinged only past `ping_interval`). The driver's
# other line under DPY-4011, "socket timed out while awaiting break response from server", is
# reached only with a break already in progress, and the timeout path raises before that check, so
# it follows a break someone else's `cancel()` began (`_break_external`), and stays the source's.
# Matched as a whole line of the driver's own error, never inside another line.
_BOUND_ENDED_CLOSING = "socket timed out while recovering from previous socket timeout"


def _is_cancel(exc: Exception) -> bool:
    """ORA-01013, the cancel, read as `_is_timeout` reads its codes: off the driver's error object
    where the error carries one, so a message quoting the code is not one, and by the text where
    it carries none."""
    code = getattr(exc.args[0], "full_code", None) if exc.args else None
    if isinstance(code, str) and code:
        return code.upper() == "ORA-01013"
    return "ora-01013" in str(exc).lower()


def _is_timeout(exc: Exception) -> bool:
    error = exc.args[0] if exc.args else None
    code = getattr(error, "full_code", None)
    if isinstance(code, str) and code:
        if code.upper() == "DPY-4011":
            lines = str(getattr(error, "message", "")).splitlines()[1:]
            return _BOUND_ENDED_CLOSING in (line.strip() for line in lines)
        return code.upper() in _TIMEOUT_CODES
    text = str(exc).lower()
    return any(spelling in text for spelling in _TIMEOUT_SPELLINGS)


# The driver's own codes that say the connection, the pool, the connect handshake or the wire
# protocol failed, so no session read the statement and answered. Read off the driver's error
# table (`errors.ERR_MESSAGE_FORMATS`,
# python-oracledb 26.1.0, the locked version) code by code rather than one code per incident,
# after two incidents (Codex's second and third reviews of #159: DPY-4005, then DPY-4033); the
# taxonomy test classifies every code in that table, this set, the OperationalErrors or a
# reviewed list of refusals, so a driver whose table differs fails it and sends a maintainer back
# here. Each code here is a plain `DatabaseError`, `InterfaceError`, `ProgrammingError`,
# `NotSupportedError` or `InternalError` with `isrecoverable` False, so neither the type nor the
# flag tells it from a parse refusal. Left out on purpose: the statement's own faults the same
# classes hold (DPY-4004 invalid number, DPY-4007 cannot convert, the bind errors) and the cursor
# and fetch states (DPY-1003, 1004, 1006). The ORA codes a growing pool meets on acquire are
# beside the set, `_UNAVAILABLE_ORA`.
_UNAVAILABLE_DPY = frozenset({
    "DPY-1001", "DPY-1002",  # not connected; pool not open
    "DPY-4005",  # timed out waiting for the pool: `_lease` under `wait_timeout`, pool exhausted
    "DPY-4011",  # the database or network closed the connection (recoverable, named for the test)
    "DPY-4024",  # call timeout exceeded
    "DPY-4033",  # the database closed the connection: idle time exceeded
    "DPY-4035",  # invalid server response to the connection request
    # An unsupported in-band notification, a NotSupportedError: the read buffer's
    # `_check_connected` (impl/thin/packet.pyx) disconnects the transport before raising it,
    # beside the idle-time and connection-closed raises, so the session is gone (Codex's fifth
    # review of #159).
    "DPY-3008",
    # The protocol faults (InternalError), by the driver source files that raise each constant,
    # as a code search of the driver's repository lists them (the installed wheel is compiled,
    # so the files are named here rather than re-read on review; Codex's fourth review of #159
    # found 5000 and 5009). ERR_MESSAGE_TYPE_UNKNOWN 5000, ERR_UNKNOWN_SERVER_PIGGYBACK 5009 and
    # ERR_UNKNOWN_TRANSACTION_SYNC_VERSION 5014: impl/thin/messages/base.pyx, the response parser.
    # ERR_UNKNOWN_TRANSACTION_STATE 5010: impl/thin/connection.pyx, the state the server sends.
    # ERR_BUFFER_LENGTH_INSUFFICIENT 5001, ERR_INTEGER_TOO_LARGE 5002 and
    # ERR_UNEXPECTED_NEGATIVE_INTEGER 5003: impl/thin/packet.pyx (the read buffer) and
    # impl/base/buffer.pyx (the base buffer the value decoders share). ERR_UNEXPECTED_REFUSE
    # 5005: impl/thin/messages/connect.pyx. ERR_UNEXPECTED_END_OF_DATA 5006: impl/base/utils.pyx,
    # called from the protocol message, the read buffer and the OSON decoder. ERR_UNEXPECTED_DATA
    # 5004: impl/thin/messages/network_services.pyx (connect time) and the vector, OSON and Arrow
    # value decoders. Two seams ask this classifier, through `source_unavailable`: the proof
    # (`prove_outcome`), where a `cursor.parse` decodes no value, so each of these is the wire's or
    # the handshake's, never the statement's; and the runner while a statement runs (M188), where
    # a value decoder can raise 5001 to 5006 on one statement's rows, which then reads as the
    # source unavailable: reported as an outage and not run again, a reading both lanes accepted
    # (a result the driver could not read is not the model's to repair either way, and the turn
    # reports the class alone).
    # Left out: ERR_UNEXPECTED_XML_TYPE 5007 (impl/thin/dbobject.pyx) and
    # ERR_NUMBER_TOO_LARGE 5015 (impl/base/decoders.pyx), a value's; ERR_UNEXPECTED_PIPELINE_FAILURE
    # 5011 (impl/base/pipeline.pyx), 5012 not implemented and 5013 creation, the driver's or the
    # caller's.
    "DPY-5000", "DPY-5001", "DPY-5002", "DPY-5003", "DPY-5004", "DPY-5005", "DPY-5006",
    "DPY-5009", "DPY-5010", "DPY-5014",
    # Connect-time configuration a growing pool can surface on acquire: tnsnames lookup and its
    # include cycle, credentials and an expired access token, connect descriptor and its address
    # list, protocol and its handler, wallet, server_type, TLS, password type and its handler,
    # a password verifier the driver cannot use.
    "DPY-2018", "DPY-2033", "DPY-2049", "DPY-2056", "DPY-2057", "DPY-3015",
    "DPY-4000", "DPY-4001", "DPY-4017", "DPY-4018", "DPY-4019", "DPY-4021", "DPY-4026",
    "DPY-4027", "DPY-4028", "DPY-4030", "DPY-4032", "DPY-4034",
    # Added by 26.0 and 26.1 to the codes above: an ANO (native encryption or integrity) service's
    # status failure, raised by impl/thin/messages/network_services.pyx as the connect handshake
    # negotiates, an InternalError like 5004 there; and a transaction priority the database does not
    # support, raised by impl/thin/messages/auth.pyx when a connect parameter asks for one (also by
    # setting it on a live connection, which mnemiq never does). The other codes they added are the
    # caller's or a value's (the taxonomy test lists them), or OperationalErrors (6008 server
    # verification, 6009 EZTLS refused).
    "DPY-3043", "DPY-5016",
})
# The ORA codes a session cannot be had under, which a growing pool meets on acquire and no
# statement causes: the call timeout (03156); the credentials and the account (01017 logon
# denied, 01045 CREATE SESSION revoked, Codex's sixth review of #159; 28000 locked, 28001
# expired); the instance not available, starting or shutting down (01033, 01034, 01089, 01090,
# 01092) or open to restricted sessions alone (01035); the session and process limits (00018,
# 00020, 02391); the profile's connect time, which logs a session off mid-use (02399), and an
# authentication protocol the server no longer accepts (28040); Codex's seventh review of #159
# for the last two; and a session killed by the administrator (00028), met as the error ORA-00604
# wraps (its eighth). The TNS ranges are matched beside this set, and a fault on the pool's
# acquire is unavailable whatever its code (`_acquire_fault`).
_UNAVAILABLE_ORA = frozenset({18, 20, 28, 1017, 1033, 1034, 1035, 1045, 1089, 1090, 1092, 2391,
                              2399, 3156, 28000, 28001, 28040})


_ACQUIRE_FAULT = "mnemiq_raised_on_acquire"


def _mark_acquire_fault(exc: BaseException) -> None:
    """Mark an exception the pool's `acquire` raised, on the instance; a class the mark cannot be
    set on (a slotted one) is left as it is, and read by its code."""
    try:
        setattr(exc, _ACQUIRE_FAULT, True)
    except Exception:  # noqa: BLE001 -- the mark is an aid to the reading, never its failure
        pass


def _acquire_fault(exc: BaseException) -> bool:
    return getattr(exc, _ACQUIRE_FAULT, False) is True


def unavailable_fault(exc: BaseException) -> bool:
    """Whether a python-oracledb error says the source could not be asked, rather than that it
    answered no: the proof seam's `source_unavailable` (Codex's review of #159). A fault the
    pool's `acquire` raised is one whatever its code: no session was had.

    The driver types its network faults `OperationalError` (its DPY-6xxx, and the ORA codes it
    lists as such: ORA-03113, ORA-03114 and ORA-01013, the cancel, among them) and flags a dead
    session recoverable (DPY-4011, which it cross-references ORA-03113 to).
    One of its OperationalError codes says nothing by itself: ORA-00604 wraps the error a
    recursive SQL raised, and is read by the codes in its message (Codex's eighth review of
    #159). Everything else it leaves a plain `DatabaseError`, `InterfaceError` or
    `InternalError`, so the rest is named: `_UNAVAILABLE_DPY`, read off the driver's error table,
    and among the ORA codes `_UNAVAILABLE_ORA` (the call timeout, and what a growing pool meets
    on acquire: the credentials, the account, the instance's state, the session and process
    limits, a session killed) with the TNS ranges (ORA-12150 to 12236, ORA-12500 to 12699) its
    list leaves out. A parse refusal (ORA-00904, ORA-00942, ORA-00936) is none of these and keeps
    its reading, as do the driver's data faults (DPY-4004) and `ReadOnlyViolation`, this
    adapter's own refusal to parse DDL.
    """
    if isinstance(exc, (ConnectionError, TimeoutError)) or _acquire_fault(exc):
        return True
    error = exc.args[0] if getattr(exc, "args", None) else None
    if error is None or not hasattr(error, "full_code"):
        return False
    try:
        import oracledb
    except ImportError:  # pragma: no cover -- an oracledb error exists only with the driver
        return False
    if getattr(error, "isrecoverable", False):
        return True
    code = getattr(error, "code", 0) or 0
    if code == 604:
        # ORA-00604, an error at a recursive SQL level, is typed OperationalError by the driver
        # and wraps whatever the recursive SQL raised: a SERVERERROR trigger failing on a
        # missing table wraps ORA-00942, a statement's refusal (Codex's eighth review of #159).
        # Read by the errors it wraps, the other entries of the error stack, each a line of its
        # own in the message: unavailable where one of them is, a refusal otherwise. A code
        # quoted inside an entry's text (`ORA-20001: ... see ORA-03113`, an application error
        # raised by a trigger) is prose, not an entry (Codex's ninth review of #159). A message
        # naming no other entry keeps the driver's reading below (the review gate).
        nested = [int(n) for n in re.findall(r"^\s*ORA-(\d{5}):", str(getattr(error, "message", "")),
                                             re.MULTILINE)
                  if int(n) != 604]
        if nested:
            return any(_ora_unavailable(n) for n in nested)
    if isinstance(exc, oracledb.OperationalError):
        return True
    return error.full_code in _UNAVAILABLE_DPY or _ora_unavailable(code)


def _operational_ora() -> frozenset[int]:
    """The ORA codes the driver types OperationalError, read off the driver's own table, for a
    code that ORA-00604 wraps, where the driver's typing of the outer code says nothing; the
    installed driver's list, less 00604 itself, where the table cannot be read."""
    try:
        from oracledb import errors

        return frozenset(int(code) for code in errors.ERR_OPERATIONAL_ERROR_CODES) - {604}
    except Exception:  # noqa: BLE001 -- a driver without the table: python-oracledb 4.0.2's list
        return frozenset({22, 378, 600, 602, 603, 609, 1012, 1013, 1033, 1034, 1041, 1043, 1089,
                          1090, 1092, 3111, 3113, 3114, 3122, 3135, 12153, 12203, 12500, 12571,
                          27146, 28511})


def code_unavailable(code: str) -> bool:
    """Whether an Oracle error's code, as text (`DPY-4011`, `ORA-12516`), names the source not being reached rather
    than an answer, as `unavailable_fault` reads the driver's own error: a code of `_UNAVAILABLE_DPY`, or an ORA code
    `_ora_unavailable` counts (the TNS ranges, what a growing pool meets, the codes the driver types
    OperationalError). For an error that reaches mnemiq only as its text, through Superset. A resolution refusal
    (ORA-00904, ORA-00942) is none of these."""
    match = re.fullmatch(r"(DPY|ORA)-(\d{4,5})", code.strip().upper())
    if match is None:
        return False
    if match.group(1) == "DPY":
        return match.group(0) in _UNAVAILABLE_DPY
    return _ora_unavailable(int(match.group(2)))


def _ora_unavailable(code: int) -> bool:
    return (code in _UNAVAILABLE_ORA or code in _operational_ora()
            or 12150 <= code <= 12236 or 12500 <= code <= 12699)

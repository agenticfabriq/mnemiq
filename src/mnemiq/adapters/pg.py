from __future__ import annotations

from collections.abc import Callable

import pyarrow as pa

from mnemiq.adapters.base import QueryTimedOut
from mnemiq.adapters.pg_functions import (
    LATER_RELATIONS, MINIMUM_RELEASE, ON_SEARCH_PATH, SERVER_RELEASE, function_statements, rolsuper)

# The function inventory's statements on a connection of this adapter's own: an unqualified name reaches the schemas on
# its search path, a statement may read a table of any schema, and a superuser is a role whose `rolsuper` is true, read
# from `pg_roles`: a role a superuser made a member of one is not.
_INVENTORY = function_statements(reached=ON_SEARCH_PATH, read=LATER_RELATIONS, superuser=rolsuper)

# How many bytes the database's encoding takes for its widest character. PostgreSQL folds an unquoted name's characters
# past ASCII by the server's locale where that is one (`downcase_identifier` in `scansup.c`), and its ASCII letters
# alone where it is more (UTF8). Read with functions Superset lets a statement call on PostgreSQL, which refuses
# `current_setting` and `current_database` (`DISALLOWED_SQL_FUNCTIONS`), so the Superset catalogue reads it alike.
NAME_FOLD_COLUMN = "widest"
NAME_FOLD_SQL = ("SELECT pg_catalog.pg_encoding_max_length(pg_catalog.pg_char_to_encoding("
                 f"pg_catalog.getdatabaseencoding())) AS {NAME_FOLD_COLUMN}")
# The widest character any PostgreSQL encoding takes, in bytes (`MAX_MULTIBYTE_CHAR_LEN` in `pg_wchar.h`; measured: the
# widest of PostgreSQL 16's 42 encodings is 4): a wider answer is no encoding's width.
WIDEST_ENCODING = 4


def folds_ascii_only(rows) -> bool:
    """Whether the server whose answer to `NAME_FOLD_SQL` is `rows` folds only the ASCII letters of an unquoted name:
    where its encoding's widest character takes more than one byte. Raises ValueError for any answer but one row
    holding one whole number from 1 to `WIDEST_ENCODING`, which says nothing about the fold."""
    if len(rows) != 1 or len(rows[0]) != 1:
        raise ValueError(f"the server's encoding width came back as {len(rows)} rows, not one value")
    (widest,) = rows[0]
    if type(widest) is not int:  # `type`, since a bool is an int too
        raise ValueError(f"the server's encoding width came back as a {type(widest).__name__}, not a whole number")
    if not 1 <= widest <= WIDEST_ENCODING:
        raise ValueError(f"the server's encoding width came back as {widest} bytes per character, which no encoding "
                         f"takes (each takes 1 to {WIDEST_ENCODING})")
    return widest > 1


def unavailable_fault(exc: BaseException) -> bool:
    """Whether a psycopg error says the source could not be asked, rather than that it answered
    no: the proof seam's `source_unavailable` (Codex's review of #159). psycopg types a lost
    connection and a cancelled statement (its statement timeout, `QueryCanceled`)
    `OperationalError`, and a statement's own faults (`UndefinedColumn`, `SyntaxError`,
    `InsufficientPrivilege`) `ProgrammingError`, which keep their reading as a refusal."""
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    try:
        import psycopg
    except ImportError:  # pragma: no cover -- a psycopg error exists only with the driver
        return False
    return isinstance(exc, psycopg.OperationalError)


class PostgresAdapter:
    """Native Postgres via psycopg -- executes BIRD gold SQL exactly as written (PG dialect),
    for grading. The engine's own SQL runs via DuckDBAdapter (DuckDB ATTACH); this is the gold
    side only, so a gold query is never transpiled.

    A statement decided against it is decided with PostgreSQL's own function inventory, read live on its connection
    by the statements Superset mode reads it with (`mnemiq.adapters.pg_functions`): its functions by name, its
    builtins, what an unqualified call reaches, its virtual columns, and the operators, casts, domain checks, types and
    operator families it runs that this engine does not trust."""

    dialect = "postgres"
    # PostgreSQL resolves an unqualified call among every function of the name on the search path, `pg_catalog`'s
    # included, an exact match of the argument types first, wherever it is: measured on PostgreSQL 16, `length(id)` with
    # `id` an integer ran a user's `length(integer)` in `public`, `pg_catalog` having no `length(integer)`. So a user
    # function can take a call written for a builtin, as on DuckDB, and every name the source defines is read.
    binder_prefers_builtins = False

    def __init__(self, dsn: str) -> None:
        """Connected through the door every driver's connect error passes (`connection_strings_withheld`). The DSN is
        parsed first, inside it: libpq's parser quotes the piece of a DSN it stopped at (`missing "=" after "<piece>"`),
        which can be part of a password, and `UnparseableDSN` quotes none of it."""
        import psycopg

        from mnemiq.adapters.duckdb import parse_dsn
        from mnemiq.redact import connection_strings_withheld

        with connection_strings_withheld([dsn], clear_frames=True):
            parse_dsn(dsn)
            self._con = psycopg.connect(dsn, autocommit=True)
        self._ascii_only: bool | None = None

    def folds_names_ascii_only(self) -> bool:
        """Whether the server folds only the ASCII letters of an unquoted name (`folds_ascii_only`), asked of it once:
        a decider reads a PostgreSQL name by the answer (`identifiers.read_names_as_the_server`). A failed read raises
        and is asked again next time."""
        if self._ascii_only is None:
            with self._con.cursor() as cur:
                cur.execute(NAME_FOLD_SQL)
                self._ascii_only = folds_ascii_only(cur.fetchall())
        return self._ascii_only

    def execute(self, sql: str, timeout_s: float | None = None) -> list[tuple]:
        """Rows for `sql`; with `timeout_s`, bounded by the server's statement timeout for this statement alone (RESET
        after, so the session's own setting comes back) and its end raised as `QueryTimedOut`."""
        import psycopg

        with self._con.cursor() as cur:
            if timeout_s is None:
                cur.execute(sql)
                return cur.fetchall()
            cur.execute(f"SET statement_timeout = {max(1, int(timeout_s * 1000))}")
            try:
                cur.execute(sql)
                return cur.fetchall()
            except psycopg.errors.QueryCanceled as exc:
                if "statement timeout" in str(exc):
                    raise QueryTimedOut(f"query timed out after {timeout_s}s") from exc
                raise
            finally:
                cur.execute("RESET statement_timeout")

    def source_unavailable(self, exc: BaseException) -> bool:
        """The proof seam's question: did the source not answer, rather than answer no."""
        return unavailable_fault(exc)

    def unsupported_release(self) -> str | None:
        """None where the server runs PostgreSQL 14 or later (`MINIMUM_RELEASE`, read as `server_version_num`), whose
        catalogue holds every column the inventory reads; else the release it runs, in words. Read now, as each of the
        inventory's statements is; a failure raises."""
        ((number, release),) = self.execute(SERVER_RELEASE)
        return None if int(number) >= MINIMUM_RELEASE else f"PostgreSQL {release}"

    def user_functions(self) -> list[str]:
        return [name for (name,) in self._inventory("user_functions")]

    def builtin_functions(self) -> list[str]:
        return [name for (name,) in self._inventory("builtin_functions")]

    def reachable_user_functions(self) -> list[str]:
        return [name for (name,) in self._inventory("reachable_user_functions")]

    def virtual_columns(self) -> list[tuple[str, str, str]]:
        return [(table, column, expression) for table, column, expression, _ in self._inventory("virtual_columns")]

    def unnamed_user_code(self) -> list[str]:
        return [description for description, _, _ in self._without_jit(_INVENTORY["unnamed_user_code"].whole(""))]

    def _inventory(self, method: str) -> list[tuple]:
        """Every row of `method`'s statement, read now: a function made since the last decision reads as what it is.
        A failure raises, so a source that could not say is never read as one defining nothing. No schema is put in
        place: none of these statements names the configured one (`ON_SEARCH_PATH`, `LATER_RELATIONS`)."""
        return self.execute(_INVENTORY[method].whole(""))

    def _without_jit(self, sql: str) -> list[tuple]:
        """Every row of `sql`, read in a transaction of its own with JIT compilation off, for the unnamed-code statement:
        compiling a catalogue read costs more than running it (measured on PostgreSQL 16 with 8,500 functions, an
        earlier form of the statement planned above `jit_above_cost`, spent 48 ms in JIT and ran in 14 ms without it).
        This form plans far under that (about 5,000 there), and a larger catalogue's plan is not compiled either. The
        other reads plan far under it too, and are sent without the transaction's round trips."""
        with self._con.transaction(), self._con.cursor() as cur:
            cur.execute("SET LOCAL jit = off")
            cur.execute(sql)
            return cur.fetchall()

    def execute_arrow(self, sql: str, timeout_s: float | None = None, *,
                      before_send: Callable[[], None] | None = None) -> pa.Table:
        with self._con.cursor() as cur:
            if timeout_s is not None:
                cur.execute(f"SET statement_timeout = {int(timeout_s * 1000)}")
            if before_send is not None:
                before_send()  # right before the statement, after its timeout is set
            cur.execute(sql)
            names = [d.name for d in cur.description] if cur.description else []
            rows = cur.fetchall()
        # Column-major, by position -- so duplicate output names survive (a dict would not).
        columns = list(zip(*rows, strict=False)) if rows else [() for _ in names]
        arrays = [pa.array(list(col)) for col in columns]
        return pa.Table.from_arrays(arrays, names=names)

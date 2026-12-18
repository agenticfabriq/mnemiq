from __future__ import annotations

import pyarrow as pa

from mnemiq.adapters.base import QueryTimedOut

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
    side only, so a gold query is never transpiled."""

    dialect = "postgres"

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

    def execute_arrow(self, sql: str, timeout_s: float | None = None) -> pa.Table:
        with self._con.cursor() as cur:
            if timeout_s is not None:
                cur.execute(f"SET statement_timeout = {int(timeout_s * 1000)}")
            cur.execute(sql)
            names = [d.name for d in cur.description] if cur.description else []
            rows = cur.fetchall()
        # Column-major, by position -- so duplicate output names survive (a dict would not).
        columns = list(zip(*rows, strict=False)) if rows else [() for _ in names]
        arrays = [pa.array(list(col)) for col in columns]
        return pa.Table.from_arrays(arrays, names=names)

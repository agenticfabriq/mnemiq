"""What a call sends an attached PostgreSQL source through DuckDB's scanner -- a name, a query, a statement on the
source, as DuckDB writes each -- and how the scanner's answers and failures are read. Used by the adapters
(`mnemiq.adapters.duckdb`) and by a call's locks (`mnemiq.adapters.call_locks`), and using neither."""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import contextmanager

import duckdb

from mnemiq.adapters.base import StatementRefused
from mnemiq.execute.runner import StatementWithheld
from mnemiq.sql.identifiers import ascii_lower
from mnemiq.sql.quoting import identifier

# The tag of the dollar-quoted string a statement is given to `postgres_query` in.
_DOLLAR_TAG = "$q$"


def _quoted(name: str) -> str:
    """`name`, a catalog, schema or table name mnemiq did not write, as a DuckDB quoted identifier
    (`mnemiq.sql.quoting.identifier`): an embedded double quote doubled."""
    return identifier(name, "duckdb")


def attach_literal(target: str) -> str:
    """`target` as the SQL string literal ATTACH takes: single quotes doubled. Interpolated bare, a
    `'` anywhere in a DSN -- a quoted libpq value such as `options='-c x=y'` or a password -- ended
    the literal and the ATTACH failed to parse (M152)."""
    return "'" + target.replace("'", "''") + "'"


def _postgres_query(catalog: str, sql: str) -> str:
    """`postgres_query` on the attached Postgres `catalog`, running `sql` there as written: `sql`
    in a dollar-quoted string, which DuckDB reads with no escapes, so nothing in it is changed on
    the way. A `sql` holding the quote's tag would end the string early and is refused instead
    (`ValueError`), whatever put the tag there."""
    if _DOLLAR_TAG in sql:
        raise ValueError("the statement holds the tag of the dollar-quoted string it would be sent in")
    return f"postgres_query({attach_literal(catalog)}, {_DOLLAR_TAG}{sql}{_DOLLAR_TAG})"


def _postgres_execute(catalog: str, sql: str) -> str:
    """The CALL of `postgres_execute` on the attached Postgres `catalog`, running `sql` there as written, in the call's
    transaction on it: `sql` in a dollar-quoted string, as `_postgres_query` sends one."""
    if _DOLLAR_TAG in sql:
        raise ValueError("the statement holds the tag of the dollar-quoted string it would be sent in")
    return f"CALL postgres_execute({attach_literal(catalog)}, {_DOLLAR_TAG}{sql}{_DOLLAR_TAG})"


def _ended_by_statement_timeout(exc: Exception) -> bool:
    return "canceling statement due to statement timeout" in str(exc)


def _ended_by_lock_timeout(exc: Exception) -> bool:
    """The server's English message, as those here are read. A source whose messages are in another language says it
    otherwise: what a call's locks rest on is then how long the failure took (`_Sources.in_other_words`)."""
    return "canceling statement due to lock timeout" in str(exc)


def _cancelled_by_request(exc: Exception) -> bool:
    """A Postgres source's own cancel, which `pg_cancel_backend` from another session raises through
    the attach as an IOException this classifier calls unavailable (measured, the review gate on
    M188). The server's English message: a source whose `lc_messages` is another language says it
    otherwise, and that cancel keeps the outage reading."""
    return "canceling statement due to user request" in str(exc)


def unavailable_fault(exc: BaseException) -> bool:
    """Whether a DuckDB error says the source could not be asked, rather than that it answered
    no: the proof seam's `source_unavailable` (Codex's review of #159). DuckDB types a closed or
    locked connection, an I/O fault, a remote fetch and a transaction conflict `OperationalError`,
    and its interrupt, which is what a timeout raises here, apart from everything. A statement's
    own faults are `ProgrammingError` (binder, catalog, parser) and keep their reading, a refusal
    the repair loop handles. An I/O fault at the proof is the attached source's own (a moved file,
    a lock): a statement reading a file by name, `read_parquet` or a path, is refused as an
    unknown table before any proof (measured). Python's own connection and timeout errors count
    as well, so a wrapper raising them is read the same way. So does a call not let in in time
    (`NoConnectionInTime`, a `ConnectionError`), which says nothing about the statement. A connect
    the server refuses -- its connections used up among other causes -- is DuckDB's `IOException`,
    an `OperationalError`."""
    return isinstance(exc, (duckdb.OperationalError, duckdb.InterruptException, ConnectionError, TimeoutError))


# The scanner's own words for a read of a table the source did not start (DuckDB 1.5.4), as one that could not have its
# lock is not, whatever language the source gives the reason in.
_READ_NOT_STARTED = ("Failed to prepare COPY", "Failed to fetch header for COPY")

# What has DuckDB read an attached PostgreSQL source's catalogue again, on the statement after it: sent holding the
# database's catalogue lock exclusive (`_Hold.read_again`, `_Locks.begin_again`).
_READ_CATALOGUE_AGAIN = "CALL pg_clear_cache()"

# Turns DuckDB's optimiser off, or on again, for the one connection it is sent on, a locked configuration or not; which
# optimisers are off (`disabled_optimizers`) is a setting of the whole database's, and locked (DuckDB 1.5.4).
_OPTIMISER = "PRAGMA {}_optimizer".format

# DuckDB's setting for reading a large table in parts, each on a connection of its own (`_Locks.read_alone`).
READ_IN_PARTS = "pg_use_ctid_scan"

# The statement types checked and sent holding the catalogue lock shared (`_CatalogueLock`): a read, a write of rows,
# and an EXPLAIN. Every other type -- a CALL, a DDL statement, a SET, a COPY among them -- is checked and sent holding
# it exclusive, and so is a statement whose plan holds `pg_clear_cache`'s node (`_READ_AGAIN_NODE`).
_SHARED_TYPES = frozenset({duckdb.StatementType.SELECT, duckdb.StatementType.INSERT, duckdb.StatementType.UPDATE,
                           duckdb.StatementType.DELETE, duckdb.StatementType.EXPLAIN})
_QUOTED_NAME = re.compile(r'"((?:[^"]|"")*)"')


class StatementNotSent(StatementRefused, duckdb.PermissionException):
    """A `StatementRefused` of DuckDB's own type for a permission refused, which every reader of an adapter's error takes
    as the source refusing the statement (the runner, the proof), never as the source not answering. A write tells the
    two apart (`mnemiq.runtime.Runtime.write`)."""


def _not_read(why: str) -> StatementNotSent:
    """The refusal of a statement on an attached source, a PostgreSQL one or a SQLite file, saying `why` in words naming
    no value and no connection string."""
    return StatementNotSent(f"mnemiq does not send this statement: {why}")


def _lines(name: str) -> tuple[str, ...]:
    """`name` as DuckDB's plan can give it (`projected_scans`): its lines, empty ones left out."""
    return tuple(line for line in name.split("\n") if line)


# A token without the blanks and comments after it; every character past ASCII is one of a name's to DuckDB.
_WORD = re.compile(rf"{_QUOTED_NAME.pattern}|(?:[\w$]|[^\x00-\x7f])+|.?", re.DOTALL)


def _words(text: str) -> tuple[list[tuple], list[str]]:
    """DuckDB's tokens of `text`, and the text from the start of each to the next one's. The tokenizer gives where each
    token starts as an offset in the text's UTF-8 bytes, so the words are read from those bytes: read as an index of the
    text's characters, a character of more than one byte before a word moved the word read off it."""
    tokens, data = duckdb.tokenize(text), text.encode("utf-8")
    return tokens, [data[start:tokens[i + 1][0] if i + 1 < len(tokens) else len(data)].decode("utf-8", errors="replace")
                    for i, (start, _) in enumerate(tokens)]


# The words one of which follows ASOF where it is a join's.
_JOIN_WORDS = frozenset({"join", "inner", "left", "right", "full", "semi", "anti"})


def _without_asof(statement: str) -> str:
    """`statement` with each ASOF JOIN of it a plain JOIN of the same tables on the same condition, which names the same
    columns: what is planned with DuckDB's optimiser off, or all but two parts of it, and never run. DuckDB 1.5.4 cannot
    plan every ASOF JOIN so: its `PhysicalPlanGenerator::PlanAsOfLoopJoin` estimates the join's rows once both sides are
    planned, their scans' data moved away, where the optimiser has not estimated them before. Once a release can,
    `test_duckdb_alone_cannot_plan_an_asof_join_with_its_optimiser_off` fails, and this may go.

    Rather a word too many than one too few: a type's name goes too (`'q'::asof LEFT JOIN`), and what then does not bind
    is not planned so (`mnemiq.adapters.duckdb._unplannable_columns`, `mnemiq.adapters.call_locks._scanned`). After a
    dot, and no number's point, it is always a name."""
    if "asof" not in ascii_lower(statement):
        return statement
    tokens, words = _words(statement)
    bare = [ascii_lower(_WORD.match(word)[0]) for word in words]
    for i, word in enumerate(bare[:-1]):
        a_name = bare[i - 1] == "." and tokens[i - 1][1] == duckdb.token_type.operator
        if word == "asof" and bare[i + 1] in _JOIN_WORDS and not a_name:
            words[i] = " "
    return "".join(words)


def _recorded_types(cursor, catalog: str, schema: str, table: str) -> dict[str, str] | None:
    """Each column of the attached table and its type as DuckDB recorded them (`duckdb_columns().data_type`'s form);
    None where DuckDB's catalog finds no such table, or none as it is asked: for some names, `json` say, it looks for a
    file then, which it may not."""
    try:
        return {column: kind for column, kind, *_ in cursor.execute(
            f"DESCRIBE {_quoted(catalog)}.{_quoted(schema)}.{_quoted(table)}").fetchall()}
    except (duckdb.CatalogException, duckdb.PermissionException):
        return None


def _recorded_type(cursor, catalog: str, schema: str, name: str) -> str | None:
    """The attached type written out, an enum by its labels and a composite by its fields: DuckDB writes one by its name.
    None where DuckDB's catalog finds no such type, or one of its own that is none without more, `list` say."""
    try:
        of = cursor.execute(f"SELECT NULL::{_quoted(catalog)}.{_quoted(schema)}.{_quoted(name)}").description[0][1]
    except (duckdb.CatalogException, duckdb.BinderException):
        return None
    if of.id == "enum":
        return f"ENUM({', '.join(map(attach_literal, dict(of.children)['values']))})"
    return f"STRUCT({', '.join(f'{_quoted(field)} {kind}' for field, kind in of.children)})" if of.id == "struct" else str(of)


@contextmanager
def _as_the_calls(what: str) -> Iterator[None]:
    """A statement the check sends the source, for `what`: the source not answering, its statement timeout or a cancel
    ending it, the call's time running out, its turn withholding it and a lack of memory leave as they came, for the
    call to read as it reads its statement's own (`_bounded`); any other failure, the statement unwritable among them,
    refuses the statement being checked."""
    try:
        yield
    except (duckdb.InterruptException, duckdb.OutOfMemoryException, MemoryError, StatementWithheld):
        raise
    except Exception as exc:
        if isinstance(exc.__cause__, KeyboardInterrupt):  # which DuckDB's client raises as an error of its own
            raise exc.__cause__ from None
        if unavailable_fault(exc) or _ended_by_statement_timeout(exc) or _cancelled_by_request(exc):
            raise
        raise _not_read(f"{what} could not be read from the source, and the statement is decided by them") from exc


def _source_read(cursor, catalog: str, statement: str, what: str, columns: str = "*") -> list[tuple]:
    """The rows of the catalogue `statement` on the attached PostgreSQL `catalog`, or `columns` of them, read on `cursor`
    (`_Bounded`), for the check reading `what`: bounded on the source by what is left of the call's time while it runs
    (`_Bounded.bounded`), and failing as `_as_the_calls` says."""
    with _as_the_calls(what), cursor.bounded(catalog):
        return cursor.execute(f"SELECT {columns} FROM {_postgres_query(catalog, statement)}").fetchall()

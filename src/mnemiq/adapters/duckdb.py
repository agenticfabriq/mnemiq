from __future__ import annotations

import functools
import hashlib
import json
import logging
import math
import os
import re
import threading
import time
import uuid
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext, suppress
from types import SimpleNamespace
from typing import NamedTuple

import duckdb
import pyarrow as pa
from sqlglot import exp

from mnemiq.adapters import pg_locks, pg_projection
from mnemiq.adapters.base import (STRICTNESS, NoConnectionInTime, OutsideTheSource, QueryCancelled, QueryTimedOut,
                                  SourceNotReached, SourceStoppedAnswering, TableKind, TargetFacts)
from mnemiq.adapters.call_locks import (ENDS_THE_CALLS, MAKES_A_QUERY, RUNS_WHAT_IT_EXPLAINS, _asked_alone, _BeginAgain, _CheckAgain,
                                        _Locks, _own_lock_wait, _round_ms, _source_limits, _sources, _unanswered,
                                        keep_functions, own_lock_waits)
from mnemiq.adapters.duckdb_file import OUTSIDE_THE_FILE, PlainTables
from mnemiq.adapters.pg_keys import DECLARED_KEYS, EQ, pg_catalog_operator, schema_literal
from mnemiq.adapters.pg_scanner import (_DOLLAR_TAG, _OPTIMISER, _QUOTED_NAME, _READ_CATALOGUE_AGAIN, _SHARED_TYPES, _as_the_calls,
                                        _cancelled_by_request, _ended_by_statement_timeout, _lines, _not_read,
                                        _postgres_execute, _postgres_query, _quoted, _recorded_types, _source_read,
                                        _without_asof, _WORD, _words, attach_literal, unavailable_fault)
from mnemiq.duckdb_extensions import (
    connect_duckdb,
    external_access_off,
    load_extension,
    lock_configuration,
    statement_cursor,
)
from mnemiq.execute.runner import StatementWithheld
from mnemiq.redact import SHOWN_KEYS, connection_strings_withheld, shown_as
from mnemiq.sql.identifiers import ascii_lower
from mnemiq.sql.marks import parse_one
from mnemiq.sql.scope import table_and_columns_written
from mnemiq.sql.write_targets import check_write_target

logger = logging.getLogger(__name__)


# The columns `DECLARED_KEYS` selects its key's expressions as, in the key's order: the declared keys
# are ordered by them on DuckDB's side too, so the order of a composite key's columns, and of the
# relationships made from them, does not rest on DuckDB keeping `postgres_query`'s row order.
_DECLARED_KEYS_ORDER = "from_table, key_position, constraint_name"

# Where a DuckDB file records the foreign keys its source declared: a schema of its own, outside `main`, so no reader
# of the source's tables takes it for one. `scripts/copy_oracle_to_duckdb.py` writes it; `foreign_keys` reads it.
KEYS_SCHEMA = "mnemiq"
KEYS_TABLE = "declared_keys"
# The copy's progress, one row: `copying` from its first write, `complete` once its tables, comments and keys are all in.
COPY_STATE_TABLE = "copy_state"
COPY_SOURCE_TABLE = "copy_source"


class ReservedSchema(ValueError):
    """A DuckDB-file source names the schema mnemiq keeps its own records of a copy in, as if it held the tables."""


# The ATTACH types mnemiq attaches a source by, spelled as it spells them. A Postgres source is attached by
# `attach_postgres` alone, which turns DuckDB's filter pushdown off first; DuckDB knows that scanner by other names
# too (POSTGRES_SCANNER), which would attach it by the plain ATTACH with pushdown on, so any other spelling of any
# type is refused rather than read as one of these.
ATTACH_TYPES = frozenset({"DUCKDB", "POSTGRES", "SQLITE"})


class UnsupportedAttachType(ValueError):
    """An ATTACH type not in `ATTACH_TYPES`, as spelled: refused before DuckDB is opened or the source connected to."""


def attach_type_allowed(attach_type: str) -> str:
    """`attach_type`, where it is one of `ATTACH_TYPES` exactly as spelled there; else `UnsupportedAttachType`, naming
    it."""
    if attach_type not in ATTACH_TYPES:
        raise UnsupportedAttachType(
            f"attach type {attach_type!r} is not one mnemiq attaches a source by; use one of "
            f"{', '.join(sorted(ATTACH_TYPES))}, spelled so")
    return attach_type


# Every schema name a Postgres database stores. The configured schema is matched against them on
# DuckDB's side, without regard to case, as `introspect` and `list_columns` match it.
_PG_DATABASE = "SELECT pg_catalog.current_database()::pg_catalog.text"
_PG_SCHEMAS = "SELECT nspname FROM pg_catalog.pg_namespace"

# Views for a Postgres source, read through `postgres_query` as declared keys are: DuckDB's proxy
# reports every attached-Postgres view as a BASE TABLE, so asking it finds nothing at all. Every
# relation, function and operator named with `pg_catalog`, as every catalogue statement mnemiq sends
# to Postgres is (`mnemiq.adapters.pg_keys`): measured, on a database whose search path an ordinary
# role put ahead of `pg_catalog`, its `public.pg_get_viewdef(oid, boolean)` answered for every view.
_PG_VIEW_QUERY = (
    "SELECT c.relname, pg_catalog.pg_get_viewdef(c.oid, true) "
    f"FROM pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n ON n.oid {EQ} c.relnamespace "
    f"WHERE c.relkind {EQ} 'v' AND n.nspname {EQ} 'public' ORDER BY c.relname"
)
# The source's own statement timeout, read once a bounded attachment is made (`attach_postgres`), and kept for the
# check where the source keeps it (`_source_limits`).
_PG_STATEMENT_TIMEOUT = f"SELECT setting FROM pg_catalog.pg_settings WHERE name {EQ} 'statement_timeout'"


# The relation kinds DuckDB's scanner lists, and so binds a name to: a table, view, materialized view, foreign table or
# partitioned table.
_PG_SCANNED_KINDS = "(" + " OR ".join(f"c.relkind {EQ} '{kind}'" for kind in "rvmfp") + ")"


def _target_facts_statement(schema: str, tables: Sequence[str]) -> str:
    """The statement reading, for each of `tables` in `schema`, every relation DuckDB's scanner could bind that name
    to: the name asked, the relation's kind (`relkind`), whether any table inherits from it (a partition is listed in
    `pg_inherits` too), whether an INSTEAD OF INSERT trigger is on it (`tgtype` bits 64, INSTEAD, and 4, INSERT; a
    view's trigger cannot be disabled, measured on PostgreSQL 16), and whether an INSERT rule or an UPDATE rule is on it
    (`ev_type` 3 or 2).
    Schema and table are matched without regard to ASCII letter case, as DuckDB binds a name (an exact match first,
    else one differing in the case of ASCII letters alone, measured), so every relation it could write is among the
    rows and none it could not. Both sides are lowered in the "C" collation, which folds ASCII letters alone: a
    catalogue name's own, where the name asked, a text, would otherwise be lowered in the database's default
    collation, which in a UTF-8 locale folds other letters too ("Ä" to "ä", measured).

    Every function, operator, type and collation named with `pg_catalog` (`mnemiq.adapters.pg_keys`): measured, an
    ordinary role's `public.lower(name)` took `lower(c.relname COLLATE "C")` from `pg_catalog`'s `lower(text)` by exact
    match, and the statement then matched no relation at all. And each name is given to `lower` as text, its own
    argument type, so the call is an exact match of it."""
    asked = ", ".join(schema_literal(table) for table in tables)
    folded = 'pg_catalog.lower(CAST({} AS pg_catalog.text) COLLATE pg_catalog."C")'.format
    # Each column named: `postgres_query` refuses a result holding two of one name, as two bare EXISTS are (measured).
    return ("SELECT asked.name AS name, CAST(c.relkind AS pg_catalog.text) AS relkind, "
            f"EXISTS (SELECT 1 FROM pg_catalog.pg_inherits AS i WHERE i.inhparent {EQ} c.oid) AS inherited, "
            f"EXISTS (SELECT 1 FROM pg_catalog.pg_trigger AS t WHERE t.tgrelid {EQ} c.oid "
            f"AND (CAST(t.tgtype AS integer) {pg_catalog_operator('&')} 68) {EQ} 68) AS insert_trigger, "
            f"EXISTS (SELECT 1 FROM pg_catalog.pg_rewrite AS r WHERE r.ev_class {EQ} c.oid AND r.ev_type {EQ} '3') "
            "AS insert_rule, "
            f"EXISTS (SELECT 1 FROM pg_catalog.pg_rewrite AS r WHERE r.ev_class {EQ} c.oid AND r.ev_type {EQ} '2') "
            "AS update_rule "
            f"FROM pg_catalog.unnest(CAST(ARRAY[{asked}] AS pg_catalog.text[])) AS asked(name) "
            f"JOIN pg_catalog.pg_class AS c ON {folded('c.relname')} {EQ} {folded('asked.name')} "
            f"JOIN pg_catalog.pg_namespace AS n ON n.oid {EQ} c.relnamespace "
            f"WHERE {folded('n.nspname')} {EQ} {folded(schema_literal(schema))} "
            f"AND {_PG_SCANNED_KINDS}")


def _kind_of(relkind: str, inherited: bool, insert_trigger: bool) -> TableKind:
    """The kind a relation of `relkind` is, `inherited` saying whether any table inherits from it and `insert_trigger`
    whether an INSTEAD OF INSERT trigger takes rows for it."""
    if relkind == "p":
        return TableKind.PARTITIONED
    if relkind == "v" and insert_trigger:
        return TableKind.TRIGGER_VIEW
    if relkind in ("v", "m"):
        return TableKind.VIEW
    if relkind == "f":
        return TableKind.FOREIGN
    return TableKind.INHERITANCE_PARENT if inherited else TableKind.ORDINARY


def postgres_database_name(cursor, catalog: str) -> str:
    """What the PostgreSQL database attached as `catalog` calls itself, asked of the server."""
    return cursor.execute(f"SELECT * FROM {_postgres_query(catalog, _PG_DATABASE)}").fetchone()[0]


def postgres_target_facts(cursor, catalog: str, schema: str, tables: Sequence[str]) -> dict[str, TargetFacts]:
    """What each of `tables` in `schema` of the attached PostgreSQL `catalog` is, for a write through DuckDB's scanner
    (`mnemiq.sql.write_targets`). Read on `cursor` through `postgres_query`, as declared keys are, since DuckDB's
    catalogue lists every relation as a plain table. A name matches each relation DuckDB could bind it to, one
    differing from it in the case of ASCII letters alone included (`_target_facts_statement`). Where a name matches
    several relations, the latest of their kinds in `STRICTNESS` stands, the one a write is refused on most, a rule on
    any of them counts, and the answer says so (`several`). A table no relation matches is absent, so its caller cannot
    tell what it is. A name `schema_literal` cannot write raises."""
    names = list(dict.fromkeys(tables))
    if not names:
        return {}
    statement = _target_facts_statement(schema, names)
    found: dict[str, TargetFacts] = {}
    for name, relkind, inherited, insert_trigger, insert_rule, update_rule in cursor.execute(
            f"SELECT * FROM {_postgres_query(catalog, statement)}").fetchall():
        facts = TargetFacts(kind=_kind_of(relkind, inherited, insert_trigger), insert_rule=bool(insert_rule),
                            update_rule=bool(update_rule))
        seen = found.get(name)
        found[name] = facts if seen is None else TargetFacts(
            kind=max(facts.kind, seen.kind, key=STRICTNESS.index), insert_rule=seen.insert_rule or facts.insert_rule,
            update_rule=seen.update_rule or facts.update_rule, several=True)
    return found


# DuckDB's own catalogue, as mnemiq reads it on a connection a source is attached to. mnemiq names DuckDB's catalogue
# functions in full and reads them outside the source's schema, so a relation or macro of the source's with one of those
# names does not take their place: each function a reading calls is named with its catalog and schema, `lower` as
# `duckdb_columns()`; none reads a view of DuckDB's; and an adapter's run on a cursor whose search path is reset first
# (`DuckDBAdapter._catalogue_cursor`; a federation's never holds a source's schema), for `duckdb_columns()` looks names
# up in that path itself. These two relations hold the rows of `information_schema.columns` and
# `information_schema.tables` (its tables, then its views), in their order.
COLUMNS = ("(SELECT database_name, schema_name, table_name, column_name, column_index, data_type "
           "FROM system.main.duckdb_columns() WHERE NOT internal)")
RELATIONS = ("(SELECT database_name, schema_name, table_name FROM system.main.duckdb_tables() UNION ALL "
             "SELECT database_name, schema_name, view_name FROM system.main.duckdb_views() WHERE NOT internal)")
# The rows of either, or of a function of DuckDB's catalogue, in one catalog, and in one schema of it, each given as a
# parameter and matched without regard to case, as DuckDB matches a name.
_IN_CATALOG = "system.main.lower(database_name) = system.main.lower(?)"
_IN_SCHEMA = f"{_IN_CATALOG} AND system.main.lower(schema_name) = system.main.lower(?)"
# Takes a cursor back to the search path it opened with, DuckDB's own, once the setup of a call has used a source.
OUTSIDE_THE_SOURCE = "RESET search_path"


def duckdb_user_functions(con) -> list[str]:
    """Function names a DuckDB connection defines itself, anywhere in any attached catalog.

    `internal` is the discriminator and the whole reason this is answerable: DuckDB marks its own
    945 builtins `internal = true`, and anything a deployment adds comes back false.

    Module-level because `FederatedAdapter` is a DuckDB connection too -- ATTACH per source into
    one connection -- and a second copy of these three queries is a second thing to keep true.
    """
    return [r[0] for r in con.execute(
        "SELECT DISTINCT system.main.lower(function_name) FROM system.main.duckdb_functions() WHERE NOT internal"
    ).fetchall()]


def duckdb_builtin_functions(con) -> list[str]:
    """The other half of the same catalogue, split on the same flag."""
    return [r[0] for r in con.execute(
        "SELECT DISTINCT system.main.lower(function_name) FROM system.main.duckdb_functions() WHERE internal"
    ).fetchall()]


def duckdb_search_path(con) -> str:
    """The search path an unqualified name is looked up in on `con`, as DuckDB writes it."""
    return str(con.execute("SELECT system.main.current_setting('search_path')").fetchall()[0][0])


def duckdb_reachable_user_functions(con, path: str | None = None) -> list[str]:
    """Those an unqualified call can reach: the ones whose schema is on the search path, `path` where it is given, else
    `con`'s own."""
    path = duckdb_search_path(con) if path is None else path
    entries = {e.strip().strip('"').lower() for e in path.split(",") if e.strip()}
    return [fn for db, schema, fn in con.execute(
        "SELECT DISTINCT system.main.lower(database_name), system.main.lower(schema_name), "
        "system.main.lower(function_name) FROM system.main.duckdb_functions() WHERE NOT internal").fetchall()
        if f"{db}.{schema}" in entries or schema in entries]


def attached_connection_strings(con) -> list[str]:
    """The connection strings `con`'s Postgres catalogs were attached by, as DuckDB lists them: the very text the
    scanner quotes when a connect fails (`Unable to connect to Postgres at "<it>"`): each source's host, port, database
    and service (`_attach_by_its_place`). Read from DuckDB when an error passes, so a call's door knows them without any
    caller passing them."""
    cursor = con.cursor()
    try:
        return [path for (path,) in cursor.execute(
            "SELECT path FROM system.main.duckdb_databases() WHERE type = 'postgres'").fetchall() if path]
    finally:
        cursor.close()


def source_faults(con, known: Sequence[str] = (), *, statement_excerpts: bool = False, clear_frames: bool = False):
    """The door the scanner's errors enter mnemiq by on `con`: what is raised inside leaves with every connection string
    `con` attached by, and each of `known`, withheld (`connection_strings_withheld`). A connect that fails -- the server
    down, a password refused, its connections used up -- raises the scanner's `IOException` quoting the string of the
    ATTACH, from whichever statement needed a connection; through this door it names the source by host and database in
    mnemiq's words. Every adapter call on `con` passes it (`admitted_cursor`), and so does every attach
    (`attach_postgres`), which also clears the finished frames below it (`clear_frames`): those held the string whole."""
    return connection_strings_withheld(known, attached=lambda: attached_connection_strings(con),
                                       statement_excerpts=statement_excerpts, clear_frames=clear_frames)


class UnparseableDSN(ValueError):
    """A Postgres DSN libpq's parser cannot read. Its message never quotes the DSN."""


class UnpinnedSearchPath(UnparseableDSN):
    """A Postgres DSN whose connections this engine can neither set to search `pg_catalog` first nor show to do so
    already (`search_path_pinned`): a configuration error, met by every door that meets `UnparseableDSN`. Its message
    never quotes the DSN."""


class FiltersNotWithheld(UnparseableDSN):
    """DuckDB would not turn its filter pushdown off, or would not show it off once turned off (`withhold_filters`) --
    off is what keeps a read's filter from a Postgres source -- so the source is not attached: a configuration error,
    met by every door that meets `UnparseableDSN`, as `UnpinnedSearchPath` is. Its message quotes neither a DSN nor
    DuckDB's own words."""


# DuckDB's setting for whether its PostgreSQL scanner sends a read's filter to PostgreSQL, on by default (DuckDB 1.5.4).
# On, PostgreSQL receives `"vc" = 'a' COLLATE "C"` for `vc = 'a'`, `"vc" IN ('a', 'b')`, a LIKE's prefix as `>=` and
# `<`, and resolves each operator on the connection's search path, where an exact match of the argument types anywhere on
# it is taken before a builtin that needs a value converted, pg_catalog searched first or not: measured on PostgreSQL
# 16, an ordinary role's `= (varchar, varchar)` in public took `"vc" = 'a'` from pg_catalog's `= (text, text)` and ran
# as the attachment's role -- on a read, on the scan an UPDATE or DELETE makes, and, made while a statement ran, in the
# statement's later scans, each a statement of its own that PostgreSQL resolves when it arrives. Off, none of a read's
# filters reaches PostgreSQL (measured in its own statement log), and DuckDB filters the rows itself; the ctid range a
# scan reads its part of a table by is not one of them, compared by pg_catalog's own `tid` operators, exact matches the
# pinned path resolves there.
FILTER_PUSHDOWN = "pg_experimental_filter_pushdown"


def withhold_filters(con) -> None:
    """Turn DuckDB's filter pushdown off for every PostgreSQL source `con`'s database attaches (`FILTER_PUSHDOWN`), for
    every cursor of it: a setting of the database, so `SET GLOBAL` (a plain `SET` is the connection's own, measured,
    and a cursor starts without it). Then read it back, and raise `FiltersNotWithheld` where DuckDB refuses the setting
    (a release that names it otherwise, the scanner not loaded) or does not read it as off: a source is never attached
    with its filters in a state this engine has not seen. An interrupt, or DuckDB or Python running out of memory
    (`duckdb.InterruptException`, `duckdb.OutOfMemoryException`, which the engine reads as passing elsewhere too, and
    `MemoryError`), is no refusal of the setting: it leaves as it came, for its caller to read. Run before the ATTACH,
    and before `lock_configuration`, which locks the configuration on a local-only deployment alone and there refuses
    any later `SET` of it; elsewhere neither decider approves such a statement."""
    try:
        con.execute(f"SET GLOBAL {FILTER_PUSHDOWN} = false")
        (value,) = con.execute(f"SELECT current_setting('{FILTER_PUSHDOWN}')").fetchone()
    except (duckdb.InterruptException, duckdb.OutOfMemoryException, MemoryError):
        raise
    except Exception:  # noqa: BLE001 -- refused below, in words of our own
        value = None
    if value is not False:
        raise FiltersNotWithheld(
            f"DuckDB did not turn its setting `{FILTER_PUSHDOWN}` off, and only off does it keep a read's filter from "
            "a Postgres source, so the source is not attached; run mnemiq with a DuckDB release whose PostgreSQL "
            "scanner has the setting, as the one uv.lock pins does")


def bounded_dsn(dsn: str, statement_timeout_s: float | None) -> str:
    """`dsn` with a server-side `statement_timeout` every connection made from it carries (M152).

    DuckDB's interrupt does not bound a Postgres scan: measured, the ROLLBACK it issues waits on
    the connection still streaming the scan, so the request waited for the server's query to
    finish while Postgres kept running it. A timeout the SERVER enforces ends the statement, and
    the client with it. DuckDB's own `pg_statement_timeout_millis` was measured too and never
    reached the connection a scan runs on.

    The bound becomes the connection's `options`, which REPLACES whatever options libpq would
    otherwise apply -- from the DSN, a connection service, or PGOPTIONS. So they are carried
    behind it, VERBATIM, and only where they are known exactly: the DSN's own `options`, an
    empty one included, else PGOPTIONS, which libpq reads only when neither the DSN nor a service
    supplies options. A connection SERVICE without options in the DSN is left unbounded, with a
    warning, and so is a `servicefile=` DSN; `attach_postgres` gives a service's DSN the options libpq itself applied
    for the service before it gets here (`search_path_pinned`), so an attached service arrives with options.
    Its options come from a file this engine cannot reliably find (libpq's compiled-in directory,
    for one), and the server cannot report them either: `pg_settings` hides `role` and every
    custom setting -- measured on Postgres 16, `-c app.tenant_id=42` in effect and not listed. A
    bound rebuilt from the server's account dropped both: the bounded connection ran as the LOGIN
    role (review gate), and lost the custom setting a row policy may read (Codex's review of
    #140). Ours goes FIRST: a `-c statement_timeout` the operator wrote comes later and wins, so an
    explicit setting is theirs to keep. A DBA's per-role limit is the other case: startup options
    override it, so `attach_postgres` applies this only where the source's own limit is looser.
    """
    if not statement_timeout_s:
        return dsn
    from psycopg.conninfo import make_conninfo

    parsed = _as_libpq_reads(dsn)
    if parsed is None or "servicefile" in parsed:
        # libpq 18's keyword, which psycopg's parser rejects outright: this DSN cannot be rebuilt
        # here at all, so it is left as configured rather than refused at startup.
        logger.warning("the Postgres DSN names a service file (`servicefile=`), which this engine "
                       "cannot rewrite, so no server-side statement timeout is added. Put "
                       "`-c statement_timeout=...` in the service's options instead.")
        return dsn
    service = parsed.get("service") or os.environ.get("PGSERVICE")
    if service and "options" not in parsed:
        logger.warning(
            "the Postgres connection names a service (%r) whose options this engine cannot read, "
            "so no server-side statement timeout is added: it would replace them. Put "
            "`-c statement_timeout=...` in the service's options instead.", service)
        return dsn
    bound = f"-c statement_timeout={int(statement_timeout_s * 1000)}"
    # By the key's PRESENCE: libpq takes an explicitly empty `options=''` as set, and reads
    # PGOPTIONS only when the key is absent -- measured, an empty value suppressed a PGOPTIONS
    # tenant setting that `or` then carried into the bounded connection (Codex's review of #142).
    existing = parsed["options"] if "options" in parsed else os.environ.get("PGOPTIONS")
    return make_conninfo(dsn, options=f"{bound} {existing}" if existing else bound)


_SERVICEFILE = re.compile(r"(?:^|[\s?&])servicefile\s*=", re.IGNORECASE)  # keyword or URI form


def _as_libpq_reads(dsn: str) -> dict | None:
    """`dsn`'s settings as libpq's parser reads them (`parse_dsn`), so a word inside a quoted value -- an
    `application_name` holding `servicefile=` -- is never taken for a setting. None for a DSN naming a `servicefile`,
    which psycopg's parser refuses outright, so this engine can neither read nor rewrite it; any other DSN the parser
    refuses raises `UnparseableDSN`."""
    try:
        return parse_dsn(dsn)
    except UnparseableDSN:
        if _SERVICEFILE.search(dsn):
            return None
        raise


def connect_bounded(dsn: str, statement_timeout_s: float | None) -> str:
    """`dsn` with libpq's `connect_timeout` no longer than the statement time limit, for every connection the scanner
    opens from it. A call that opens a connection of its own (`bound_pool`) does so in its setup, which DuckDB's
    interrupt does not end: without it, a server that accepted the connection and never answered held the call, and
    its slot (`Admission`), for as long as the operating system kept the connection open. The limit is the statement
    limit's whole seconds; libpq waits at least 2 s whatever is set, and applies it to each address it tries. A shorter
    `connect_timeout` of the operator's, in the DSN or PGCONNECT_TIMEOUT, is kept. A source named by a connection
    service (`service=`, or PGSERVICE) takes its connect bound from the service, as `bounded_dsn` leaves it its
    options: a keyword here would override the service's own `connect_timeout` -- measured, libpq read a service's 2
    as 30 -- so its DSN is left as it is unless it sets one itself; so is a `servicefile=` DSN, which this engine
    cannot rewrite. Each is read as libpq reads the DSN (`_as_libpq_reads`): an explicitly empty `connect_timeout`
    sets no bound there, and PGCONNECT_TIMEOUT is read only where the DSN has none, so ours stands in for both."""
    if not statement_timeout_s:
        return dsn
    from psycopg.conninfo import make_conninfo

    parsed = _as_libpq_reads(dsn)
    if parsed is None or "servicefile" in parsed:
        return dsn
    if (parsed.get("service") or os.environ.get("PGSERVICE")) and "connect_timeout" not in parsed:
        return dsn
    bound = max(1, math.floor(statement_timeout_s))
    # By the key's presence, as libpq reads it: an explicitly empty value sets no bound, and PGCONNECT_TIMEOUT is read
    # only where the DSN has no `connect_timeout` at all.
    own = parsed["connect_timeout"] if "connect_timeout" in parsed else os.environ.get("PGCONNECT_TIMEOUT")
    try:
        if own and 0 < int(own) <= bound:
            return dsn
    except ValueError:  # not a number libpq reads: ours stands in its place
        pass
    return make_conninfo(dsn, connect_timeout=str(bound))


# The search path a connection has, every name in the statement `pg_catalog`'s, so it resolves nothing on that path.
_SEARCH_PATH_PROBE = "SELECT pg_catalog.current_setting('search_path')"


# What PostgreSQL splits a startup option's arguments at (`pg_split_opts`, by `isspace`), unless a backslash escapes it.
_OPTION_SEPARATORS = " \t\n\r\v\f"


def _option_value(text: str) -> str:
    """`text` as one argument of libpq's `options`: each backslash doubled, and each whitespace character escaped."""
    escaped = text.replace("\\", "\\\\")
    for separator in _OPTION_SEPARATORS:
        escaped = escaped.replace(separator, "\\" + separator)
    return escaped


def search_path_pinned(dsn: str) -> str:
    """`dsn` with every connection made from it searching `pg_catalog` first, whatever search path the database, the
    role or the connection's options set, so a function or operator that `pg_catalog` and another schema both define
    for the same argument types, and a type both define, resolves to `pg_catalog`'s.

    The path a connection would have is read first, on a connection of its own (`_search_path_of`), and set again with
    `pg_catalog` in front as a startup option, which outranks a database's and a role's settings: `-c
    search_path=pg_catalog, pg_temp, <that path>`, last in the connection's options, so that a path set earlier in them
    does not undo it. The connection's temporary schema is named right after `pg_catalog`: where a path does not name
    it, PostgreSQL searches it first of all for a type or a table, ahead of `pg_catalog` (never for a function or an
    operator), so a temporary type named like one of `pg_catalog`'s would take its name. The path keeps every other
    schema it had, in its order, and only the places of `pg_catalog` and the temporary schema can change; PostgreSQL
    searches a schema named twice once, where it is first named. Every name DuckDB and this engine read and write a
    source by is qualified with its schema.

    The options it follows are the connection's own: the DSN's, or PGOPTIONS, carried as `bounded_dsn` carries them, and
    where the DSN names a connection service and sets no options of its own, those libpq applied for the service, read
    from the connection that read the path (`ConnectionInfo.get_parameters`). The DSN's options replace a service's, so
    the service's own are carried, then the pin. Where a plain DSN's path cannot be read, the probe's connection
    failing, `UnpinnedSearchPath` is raised, and the source is not attached: attached without it, its connections
    would search `pg_catalog` and their temporary schema alone, dropping the schemas the path names: a view's
    definition read through them would name each table with its schema, and a function written in SQL that a
    statement runs looks each name in its body up on that path. So it is where a service's options cannot be read, the
    service not defined or the probe's connection failing, and for a `servicefile=` DSN, which this engine's parser
    cannot read."""
    parsed = _as_libpq_reads(dsn)
    if parsed is None or "servicefile" in parsed:
        raise UnpinnedSearchPath(
            "the Postgres DSN names a service file (`servicefile=`), which this engine cannot read, so it cannot set "
            "its connections to search pg_catalog first; name the connection settings in the DSN, or a service with "
            "`service=` and the file with PGSERVICEFILE")
    if (parsed.get("service") or os.environ.get("PGSERVICE")) and "options" not in parsed:
        try:
            setting, existing = _search_path_of(dsn)
        except Exception as exc:  # noqa: BLE001 -- said below in words of our own
            # libpq's own words for a service its service file does not define, before it connects anywhere: its
            # English text, so a libpq that translates its messages has the service declined by the sentence below,
            # which says the connection failed, rather than this one.
            undefined = "definition of service" in str(exc)
        else:
            return _with_pin(dsn, setting, existing)
        if undefined:
            raise UnpinnedSearchPath(
                "the Postgres connection names a service that the connection service file libpq reads does not "
                "define (PGSERVICEFILE, else the default file), so its options cannot be read; define the service "
                "there, or name the connection settings in the DSN")
        raise UnpinnedSearchPath(
            "the Postgres connection names a service, and this engine could not read the options libpq applies for "
            "it, which a connection of its own reads before the source is attached: that connection failed, the "
            "source refusing it or not answering it. So it cannot set the source's connections to search pg_catalog "
            "first without replacing the service's options; give the DSN options of its own, or start once the "
            "source accepts the connection")
    try:
        setting = _search_path_of(dsn)[0]
    except Exception:  # noqa: BLE001 -- said below in words of our own, outside this block, so its text is not chained
        setting = None
    if setting is None:
        raise UnpinnedSearchPath(
            f"this engine could not read the search path a connection to the Postgres source at {shown_as(dsn)} gets, "
            "which a connection of its own reads before the source is attached: that connection failed, the source "
            "refusing it or not answering it. So it does not attach the source with pg_catalog alone on the path in "
            "place of the schemas the path names; start once the source accepts the connection")
    return _with_pin(dsn, setting, parsed["options"] if "options" in parsed else os.environ.get("PGOPTIONS"))


# What the pin puts ahead of a connection's own search path: `pg_catalog`, then the connection's temporary schema.
_PINNED_FIRST = "pg_catalog, pg_temp"


def _with_pin(dsn: str, setting: str, existing: str | None) -> str:
    """`dsn` with `existing`, the options its connections apply, then `-c search_path=pg_catalog, pg_temp,
    <setting>`."""
    from psycopg.conninfo import make_conninfo

    setting = setting.strip()
    path = f"{_PINNED_FIRST}, {setting}" if setting not in ("", '""') else _PINNED_FIRST
    pin = f"-c search_path={_option_value(path)}"
    return make_conninfo(dsn, options=f"{existing} {pin}" if existing else pin)


def _search_path_of(dsn: str) -> tuple[str, str | None]:
    """The search path a connection made from `dsn` has (`_SEARCH_PATH_PROBE`), and the options libpq applied to it:
    the DSN's, a connection service's, or PGOPTIONS, None for none."""
    import psycopg

    with psycopg.connect(dsn, autocommit=True) as probe:
        (setting,) = probe.execute(_SEARCH_PATH_PROBE).fetchone()
        options = probe.info.get_parameters().get("options")
    return setting, options


def parse_dsn(dsn: str) -> dict:
    """`dsn`'s settings as libpq's parser reads them, or `UnparseableDSN`. The parser's own error quotes the piece of
    the DSN it stopped at (`missing "=" after "<piece>"`), which can be part of a password, so it is not kept: the
    refusal is raised after its `except` block, where it carries no context, and its words are ours."""
    from psycopg.conninfo import conninfo_to_dict

    try:
        return conninfo_to_dict(dsn)
    except Exception:  # noqa: BLE001 -- any parser error: refused below, in words of our own
        pass
    raise UnparseableDSN("the Postgres DSN could not be parsed: libpq's parser refuses it; check its syntax")


# The server connections the default `pg_pool_max` is sized for, on each attached Postgres source: PostgreSQL's default
# `max_connections` of 100 leaves 97 to a role that is not a superuser, and this keeps some of those for other clients.
PG_CONNECTION_BUDGET = 90

# The most calls at once a deployment that sets no `pg_pool_max` gets, however few threads DuckDB runs.
PG_POOL_MAX_CEILING = 12

# The most of DuckDB's threads that default counts: a machine with more gets the default of one with this many.
PG_POOL_THREADS_COUNTED = 8

# How long a call with no time limit of its own waits to be let in when the adapter has no statement limit either.
_ADMISSION_WAIT_S = 30.0


def default_pg_pool_max(threads: int) -> int:
    """`pg_pool_max` where a deployment sets none: the most calls at once with calls x (1 + t) within
    `PG_CONNECTION_BUDGET`, t being `threads` counted up to `PG_POOL_THREADS_COUNTED`, at most `PG_POOL_MAX_CEILING`
    and never fewer than 1 -- 12 at DuckDB's 6 threads or fewer, 11 at 7, 10 at 8 and at any number more.

    The server holds at most `pg_pool_max` x (2 + k) - 1 connections to the source (`bound_pool`), k being the most
    scans of large tables in one statement reading the source more than once. That stays within calls x (1 + t), and
    so within the budget, for every statement with fewer than t scans of large tables -- 7 at most. A machine with
    more than `PG_POOL_THREADS_COUNTED` threads gets the default of one with that many, so there a statement with
    that many scans of large tables or more can take more than the budget, and a deployment running such statements
    sets its own `pg_pool_max`."""
    return max(1, min(PG_POOL_MAX_CEILING, PG_CONNECTION_BUDGET // (1 + min(threads, PG_POOL_THREADS_COUNTED))))


def pg_pool_max_for(con, pool_max: int | None) -> int:
    """`pool_max`, or where a deployment set none, `default_pg_pool_max` for the threads `con`'s database runs."""
    if pool_max is not None:
        return pool_max
    (threads,) = con.execute("SELECT current_setting('threads')").fetchone()
    return default_pg_pool_max(int(threads))


def bound_pool(con, pool_max: int) -> None:
    """Size an attached Postgres source's pool at `pool_max` connections, and let a call that finds none of them free
    open one of its own, for every database attached after this. `pool_max` is also how many calls `Admission` lets in
    at once.

    Each call runs in one transaction at a time, on a cursor of its own (`statement_cursor`), and a transaction takes a
    connection from the attachment's pool or, finding none free, opens one (`pg_pool_acquire_mode = 'force'`). A
    connection opened while the pool already holds `pool_max` is closed when the transaction holding it ends, so the
    pool keeps at most `pool_max` open between calls. So a call let in waits for no other call's connection -- measured,
    a statement scanning a large table held every pooled connection while runs given 1 s each answered in 0.2 s at most,
    where a call that waited for a pooled connection was answered as the source not answering at the statement limit.

    The calls let in bound the server's connections. A scan of a large table -- one whose pages, by the server's
    statistics, make more than one whole task of `pg_pages_per_task` (1,000), so 2,000 or more -- runs its further
    tasks on connections the pool opens while it holds fewer than `pool_max`, and a statement reading the source more
    than once opens one more connection for each scan of a large table in it. So with `pool_max` calls at once the
    server holds at most `pool_max` x (2 + k) - 1 connections to the source, k being the most scans of large tables in
    one such statement (0 where no statement reads the source more than once). Both settings are the database's, so
    this runs before the ATTACH and before `lock_configuration` refuses a later `SET`."""
    if not isinstance(pool_max, int) or isinstance(pool_max, bool) or pool_max < 1:
        raise ValueError(f"pg_pool_max must be a whole number of connections, at least 1, not {pool_max!r}")
    con.execute("SET pg_pool_acquire_mode = 'force'")
    con.execute(f"SET pg_pool_max_connections = {pool_max}")


class Admission:
    """At most `slots` calls at once on an adapter's attached Postgres sources, the size of each one's pool
    (`bound_pool`). A call waits to be let in no longer than its own time limit -- the run of a statement, a value
    probe -- and a call without one (a catalogue read, a proof, a write) no longer than `wait_s`, the statement time
    limit; one still waiting then raises `NoConnectionInTime` and is answered as the source not answering. The wait
    comes before the call's cursor and its interrupt, so no interrupt is left waiting on a statement that has not
    started. A call let in waits for no other call's connection: it takes one the pool holds free or opens its own."""

    # Each call on a pooled source runs in a transaction (`statement_cursor`), to hold one pooled connection at a time.
    pooled = True

    def __init__(self, slots: int, wait_s: float | None) -> None:
        self.slots = slots
        self._slots = threading.BoundedSemaphore(slots)
        self._wait_s = wait_s or _ADMISSION_WAIT_S
        # Whether a statement time limit is set: with none, a call without a limit of its own waits for a table on the
        # source as long as the source lets it (`_Locks.begin_again`).
        self.limited = bool(wait_s)

    @property
    def wait_s(self) -> float:
        """How long a call without a time limit of its own waits to be let in: the statement time limit."""
        return self._wait_s

    @contextmanager
    def admitted(self, timeout_s: float | None) -> Iterator[None]:
        wait_s = self._wait_s if timeout_s is None else timeout_s
        if not self._slots.acquire(timeout=max(0.0, wait_s)):
            raise NoConnectionInTime(f"no connection to the source came free within {wait_s:g}s")
        try:
            yield
        finally:
            self._slots.release()


class _Unbounded:
    """The admission of an adapter with no pooled source: every call is let in at once, and runs its statements
    without a transaction of its own."""

    pooled = False

    def admitted(self, timeout_s: float | None):
        return nullcontext()


UNBOUNDED = _Unbounded()


class _InOneTransaction(_Unbounded):
    """The same, each call one transaction, for an adapter of SQLite files alone: a file is then to the statement as it
    was to the check of its views (`_Locks.files_alone`). DuckDB writes to one file in a transaction, so one string of
    statements does."""

    pooled = True


IN_ONE_TRANSACTION = _InOneTransaction()


def _waiting_a_round(dsn: str, own_ms: int) -> str:
    """`dsn` with every connection made from it waiting for a lock no longer than a round (`_round_ms`). DuckDB reads a
    large table's parts on connections of its own, which take no setting but their DSN's: one waits for a lock on a
    table the call holds only behind a change that waits for the call itself, so it gives up and the call reads again
    (`_Locks.gives_way`)."""
    from psycopg.conninfo import make_conninfo

    options = f"{parse_dsn(dsn).get('options', '')} -c lock_timeout={_round_ms(own_ms)}"
    return make_conninfo(dsn, options=options.strip())


def _attach_waiting_a_round(con, catalog: str, attach: Callable[[], None], own_ms: int) -> None:
    """Attach `catalog` again by `attach`, its connections now waiting a round for a lock. By the version DuckDB asks a
    source as it attaches it, it reads a large table in parts; without an answer it reads none so for as long as the
    source is attached, and says nothing of it. So an ATTACH that took a round or more is made once more, once what the
    question reads can be read, waited for as the source has it."""
    con.execute(f"DETACH {catalog}")
    started = time.monotonic()
    attach()
    if (time.monotonic() - started) * 1000 < _round_ms(own_ms):
        return
    con.execute("BEGIN")
    con.execute(_own_lock_wait(catalog, own_ms))
    con.execute(_postgres_execute(catalog, "LOCK TABLE pg_catalog.pg_settings IN ACCESS SHARE MODE"))
    con.execute("COMMIT")
    con.execute(f"DETACH {catalog}")
    attach()


class UnnamedSecretAdds(UnparseableDSN):
    """DuckDB keeps a secret for PostgreSQL on this machine that has no name and sets something the source's connection
    string does not, or a secret in a file it cannot read (`refuse_an_unnamed_secret_that_adds`): a configuration error,
    met by every door that meets `UnparseableDSN`. Its message names settings, or DuckDB's folder of secrets, and no
    value."""


def refuse_an_unnamed_secret_that_adds(con, dsn: str) -> None:
    """Raise `UnnamedSecretAdds` where DuckDB keeps, on the machine mnemiq runs on, a secret for PostgreSQL that has no
    name and sets something `dsn`, a source's connection string, does not. DuckDB gives that secret to
    every PostgreSQL connection that names none, and mnemiq's name one of their own (`_attach_by_its_place`), so it is not
    used: who keeps an `sslmode` there is told so, rather than connected to without it. One that sets only what `dsn`
    names too would change nothing. Nor do its `options` count, which mnemiq sets for every source (`search_path_pinned`),
    or its `connect_timeout` where `dsn` has the one mnemiq sets (`connect_bounded`). Asked before mnemiq connects to the
    source at all, so that a refusal comes before the source is reached. A `servicefile=` DSN is not asked about:
    `search_path_pinned` declines it.

    The settings are read from DuckDB's listing of the secret, `key=value` pairs with a `;` between, by the names libpq
    gives them. A value holding a `;` is split as well, which can add to the settings found and never hide one, so a
    string is refused over a value and never passed over a setting; what is found and is no setting's name, a piece of a
    value, is not shown.

    DuckDB reads each file it keeps a secret in to answer, and one it cannot read fails the question: refused too, the
    folder named and DuckDB's words given, which name the file for most faults and not for every one. An interrupt or
    running out of memory leaves as it came, as in `withhold_filters`."""
    from psycopg import pq

    given = _as_libpq_reads(dsn)
    if given is None:
        return
    folder = ""
    try:
        # The folder first: after an internal error of DuckDB's, one of what a bent file gives, it answers nothing more.
        (named,) = con.execute("SELECT system.main.current_setting('secret_directory')").fetchone()
        folder = f" ({named})"
        kept = con.execute("SELECT secret_string FROM system.main.duckdb_secrets() "
                           "WHERE name = '__default_postgres'").fetchone()
    except (duckdb.InterruptException, duckdb.OutOfMemoryException):
        raise
    except duckdb.Error as exc:
        raise UnnamedSecretAdds(
            "DuckDB could not read a file it keeps a secret in on the machine mnemiq runs on. mnemiq needs none of them: "
            f"move the file out of its folder{folder}, or make it one DuckDB can read. DuckDB's words: {exc}") from None
    if kept is None:
        return
    adds = ({pair.split("=")[0] for pair in kept[0].split(";")}
            - {"", "name", "type", "provider", "serializable", "scope", "options"} - set(given))
    if adds:
        settings = {"uri", *(option.keyword.decode() for option in pq.Conninfo.get_defaults())}
        named = sorted(adds & settings) + (["one not shown here"] if adds - settings else [])
        raise UnnamedSecretAdds(
            "DuckDB keeps an unnamed secret for PostgreSQL on the machine mnemiq runs on, with settings the source's "
            f"connection string does not name ({', '.join(named)}). mnemiq connects by the connection string alone and "
            "does not attach the source without them: put in that string what the source needs of the secret, or drop the "
            "secret in DuckDB (DROP PERSISTENT SECRET __default_postgres)")


def _attach_by_its_place(con, dsn: str, catalog: str, clause: str, known: list[str]) -> None:
    """ATTACH the source `dsn` names, by the settings of it that say where the source is (`redact.SHOWN_KEYS`), which
    DuckDB lists the source by from then on and the scanner's errors quote. Every other setting goes to DuckDB as a secret
    used once: made for this ATTACH alone, under a name of its own, each value a parameter and so in no statement's
    text, and dropped whether or not the source was attached, since nothing on the connection needs it then: the scanner
    keeps what it connects by, and makes each later connection from that. `known` is told the string the ATTACH holds."""
    from psycopg.conninfo import make_conninfo

    settings = _as_libpq_reads(dsn)
    place = make_conninfo("", **{key: value for key, value in settings.items() if key in SHOWN_KEYS})
    rest = {key: value for key, value in settings.items() if key not in SHOWN_KEYS}
    known.append(place)
    secret = f"mnemiq_{uuid.uuid4().hex}"
    try:
        con.execute(f"CREATE TEMPORARY SECRET {secret} (TYPE postgres{''.join(f', {key} ${key}' for key in rest)})", rest)
        con.execute(f"ATTACH {attach_literal(place)} AS {catalog} {clause.removesuffix(')')}, SECRET {secret})")
    finally:
        con.execute(f"DROP SECRET IF EXISTS {secret}")  # it may be the CREATE that failed


def attach_postgres(con, target: str, catalog: str, clause: str,
                    statement_timeout_s: float | None, pool_max: int) -> None:
    """ATTACH a Postgres source, its pool sized at `pool_max` (`bound_pool`), every connection searching `pg_catalog`
    first (`search_path_pinned`), sent no filter of a read (`withhold_filters`, first, before any connection is made),
    given no table for DuckDB's secrets, listed by DuckDB by its host, port, database and service alone
    (`_attach_by_its_place`), and bounded server-side at `statement_timeout_s` unless the source already bounds it
    tighter (M152). Every Postgres source either adapter attaches is attached here. One whose string leaves out a setting
    DuckDB's own unnamed secret on this machine has is not (`refuse_an_unnamed_secret_that_adds`).

    Startup options override a role's `ALTER ROLE ... SET statement_timeout` -- measured: a role
    limited to 2 s read 30s once our option was on its connection -- so the bound is not applied
    blind. The source is attached as configured and its effective limit read; it is re-attached
    with `bounded_dsn`'s DSN only where that limit is off or looser, or cannot be read. The limit
    is read first, so a source whose own options carry a tight enough limit keeps it. A connection service's own
    options reach the DSN with the search path (`search_path_pinned`), so it is bounded as any DSN with options is.

    The limit the catalog's connections then run under is kept for the check (`_source_limits`): the source's own,
    where it is kept, as read here; ours, where the source is re-attached with it -- the tighter of the two that can
    hold then, as an operator's own later `-c statement_timeout` wins over ours (`bounded_dsn`), where the source's
    limit was read, and ours whatever an operator's own sets where it could not be; none known, where the limit was
    neither read nor replaced.

    The source is attached once more, last, with its connections waiting a round at a time for a lock
    (`_attach_waiting_a_round`), whatever it is bounded by; the lock timeout it had as configured is kept
    (`_Sources.lock_waits`), none where it cannot be read.

    Through `source_faults`, with every string made of `target` here: a connect that fails, or a statement DuckDB cannot
    parse (whose excerpt is a window of the ATTACH), raises with the string withheld.
    """
    known = [target]  # and each string made of it below, the one an ATTACH holds and can quote among them
    with source_faults(con, known, statement_excerpts=True, clear_frames=True):
        _as_libpq_reads(target)  # first: an unparseable DSN fails before any connection
        withhold_filters(con)  # and a database that would send a filter attaches nothing
        attached = connect_bounded(target, statement_timeout_s)  # every connection's connect bounded, from the first
        if attached != target:
            known.append(attached)
        refuse_an_unnamed_secret_that_adds(con, attached)  # before mnemiq's first connection to the source
        # Every connection searches pg_catalog first, from the first one DuckDB opens (`search_path_pinned`).
        pinned = search_path_pinned(attached)
        if pinned != attached:
            known.append(pinned)
        attached = pinned
        bound_pool(con, pool_max)
        # Without DuckDB's table of secrets: each source is connected to by its own connection string. Sent always, with no
        # fallback: a scanner that does not know the option fails the ATTACH, and the source is not attached without it.
        clause = f"{clause.removesuffix(')')}, SECRET_STORAGE_TABLE '')"
        _attach_by_its_place(con, attached, catalog, clause, known)
        bounded, _source_limits(con)[catalog] = _bounded_as_configured(con, catalog, attached, statement_timeout_s)
        known.append(bounded)
        own_wait, in_english = None, False
        try:
            setting, language = con.execute(
                f"SELECT * FROM {_postgres_query(catalog, pg_locks.LOCK_TIMEOUT)}").fetchone()
            own_wait, in_english = pg_locks.lock_timeout_ms(setting), pg_locks.messages_in_english(language)
        except Exception:  # noqa: BLE001 -- unreadable: as one with none, each statement then bounded by its own limit
            pass
        own_wait = own_wait or 0
        bounded = _waiting_a_round(bounded, own_wait)
        known.append(bounded)
        _attach_waiting_a_round(
            con, catalog, functools.partial(_attach_by_its_place, con, bounded, catalog, clause, known), own_wait)
        _sources(con).lock_waits[catalog] = own_wait
        if not in_english:
            _sources(con).in_other_words.add(catalog)


def _bounded_as_configured(con, catalog: str, attached: str,
                           statement_timeout_s: float | None) -> tuple[str, int | None]:
    """The DSN `catalog`, attached by `attached`, is bounded by, and the statement timeout its connections then run
    under, as `attach_postgres` says: `attached` itself where the source's own limit is tighter, or no bound is asked
    for or can be added."""
    own = None
    try:
        (setting,) = con.execute(f"SELECT * FROM postgres_query({attach_literal(catalog)}, "
                                 f"{attach_literal(_PG_STATEMENT_TIMEOUT)})").fetchone()
        own = int(setting)
        if statement_timeout_s and 0 < own <= statement_timeout_s * 1000:
            return attached, own  # the source's own limit is tighter; ours would only raise it
    except Exception:  # noqa: BLE001 -- unreadable: the DSN alone decides
        pass
    if not statement_timeout_s:
        return attached, own
    bounded = bounded_dsn(attached, statement_timeout_s)
    return bounded, own if bounded == attached else int(statement_timeout_s * 1000)


class _SchemaUnresolved(LookupError):
    """The configured schema matches no stored Postgres schema, or more than one, without regard to
    case. Its message is written here from schema names alone, and quotes no DSN."""


# The scanner's words for a connection it could not open (`PostgresUtils::PGConnect`): the server refused it, its
# connections used up among other causes, or the connect timed out.
_CONNECT_REFUSED = "Unable to connect to Postgres"

# The share of a call's own time limit that, spent waiting for a connection, for its database's catalogue lock
# (`_Waiting`) and for the tables it reads (`_Locks`), makes the call's cut-off at that limit the source not answering
# rather than a statement too slow to finish.
_WAITED_MOST = 0.5
# How much sooner than a call's own limit the source's statement timeout may end it and still be ending it at that
# limit (seconds): the bound on the check's reads is what is left of the call's time, rounded up to a millisecond, and
# the source's cancel and the error's way back take a moment more, never less.
_AT_THE_LIMIT_S = 0.1
# How long the statement bounding one of the check's reads by what is left of the call's time may take to come back
# before the bound is sent again from what is left then (`_Bounded.bounded`), in seconds. The bound holds for each
# statement DuckDB sends the source for the read, by the time that statement has run.
_BOUND_SENT_WITHIN_S = 0.1


def execute_bounded(con, sql: str, timeout_s: float | None, setup: Sequence[str] = (),
                    admission=UNBOUNDED, before_send: Callable[[], None] | None = None, *,
                    checked: bool = False, targets: Sequence[str] = ()) -> pa.Table:
    """Run `sql` on a cursor of `con` of its own (`statement_cursor`, `setup` run on it first) once `admission` lets
    the call in, interrupted if it overruns `timeout_s`, and with a source's own statement-timeout cancellation raised
    as the interrupt it is -- one body for the single-source and the federated adapter, so they cannot disagree about
    what a timeout looks like (Codex's review of #134 found the federated one never translated it). The cursor is
    opened here, so whatever a caller passes, the statement runs, and the timeout interrupts, on the call's own
    cursor. `before_send` runs once the call is let in and set up, right before the statement is sent (`_bounded`).
    `checked`, which an adapter with a PostgreSQL source attached passes, has each statement's projected columns
    checked before it is sent, and the columns of a table it writes in the PostgreSQL catalogs `targets`
    (`check_projections`)."""
    return _bounded(con, setup, sql, timeout_s, lambda result: result.to_arrow_table(), admission, before_send,
                    checked=checked, targets=targets)


def execute_rows_bounded(con, sql: str, timeout_s: float | None, setup: Sequence[str] = (),
                         admission=UNBOUNDED, before_send: Callable[[], None] | None = None, *,
                         checked: bool = False, targets: Sequence[str] = ()) -> list[tuple]:
    """`execute`'s rows under the bound `execute_bounded` applies, its end raised as `QueryTimedOut`: the adapters'
    word for a timeout on `execute`, which enrich reads (the interrupt stays `execute_arrow`'s, which the runner
    reads). `before_send`, which a watched runtime passes with a write, runs once the call is let in and set up, right
    before the statement is sent: what it raises stops the call, its transaction rolled back (`_bounded`). `checked` and
    `targets` as `execute_bounded` takes them."""
    try:
        return _bounded(con, setup, sql, timeout_s, lambda result: result.fetchall(), admission, before_send,
                        checked=checked, targets=targets)
    except duckdb.InterruptException as exc:
        if timeout_s is None:
            raise
        raise QueryTimedOut(f"query timed out after {timeout_s}s") from exc


# The node DuckDB's plan reads a table of an attached PostgreSQL source by (DuckDB 1.5.4), and the other nodes of the
# scanner's a plan may hold: a write's, which reads what it changes by a scan beneath it; and `pg_clear_cache`'s, which
# reads nothing. A plan holding any other node of the scanner's is not read: its statement is refused, `postgres_query`'s
# among them, which sends PostgreSQL a query as written, and no check of the columns it returns could make that safe.
_SCAN_NODE, _SQLITE_NODE = "POSTGRES_SCAN", "SQLITE_SCAN"  # and the one it reads a table of a SQLite file by
_OTHER_NODES = frozenset({"PG_INSERT", "PG_UPDATE", "PG_DELETE", "PG_CLEAR_CACHE"})
# Those that write a table's columns, by DuckDB's record of their types, and name the table; and the node an INSERT with
# an ON CONFLICT is planned as, which names none: it scans the table it writes, so each table scanned is taken for it.
_WRITE_NODES, _MERGE_NODE = frozenset({"PG_INSERT", "PG_UPDATE"}), "MERGE_INTO"
# The nodes of a statement that makes a view or a macro of DuckDB's: what one reads shows in no later statement that uses
# it, and an operator calls a macro of its name. mnemiq makes none, and sends no statement that does.
_MADE_OF_A_QUERY = frozenset({"CREATE_VIEW", "CREATE_MACRO"})
# The catalogs attached through DuckDB's PostgreSQL scanner. Named in DuckDB's `system` catalog, as each catalogue read
# of the check's is: a name left bare is looked for first in the catalog a call uses, an attached source, and DuckDB
# asks the source for each such name it does not hold -- `duckdb_columns()` asked PostgreSQL for one name of DuckDB's
# own after another, 17 in all, on every call of a source attached alone. Which relations of a catalog a scan could
# read is read from the source (`pg_projection.column_facts_statement`), and their columns as DuckDB recorded them by
# DESCRIBE, which asks the source nothing: DuckDB's own list of an attached source's tables cost 6 to 7 ms a statement
# on 2,200 of them.
_POSTGRES_CATALOGS = ("SELECT database_name FROM system.main.duckdb_databases() WHERE type = 'postgres' "
                      "ORDER BY database_name")
# Where more than one is attached, which of them a statement's scans could read (`_catalogs_to_read`): each relation of
# an attached PostgreSQL catalog that DuckDB's record holds under a name the scans read, and each whose name holds a
# line break, which DuckDB's plan cannot give whole (`_lines`), by catalog, name and schema. Read from DuckDB's record
# of their columns, which sends a source nothing once DuckDB holds its record; its list of tables (`duckdb_tables()`)
# began a transaction on every attached source on each call (measured, DuckDB 1.5.4). A relation of no column is no
# scan's.
_RECORDED_NAMES = (
    "SELECT DISTINCT c.database_name, c.table_name, c.schema_name FROM system.main.duckdb_columns() AS c "
    "JOIN system.main.duckdb_databases() AS d ON d.database_name = c.database_name AND d.type = 'postgres' "
    "WHERE system.main.list_contains(?, c.table_name) "
    "OR system.main.contains(c.table_name, system.main.chr(10))")
# Every decimal column, or list of one, DuckDB's record of its attached PostgreSQL catalogs holds
# (`_Bounded.recorded_decimals`).
_RECORDED_DECIMALS = (
    f"SELECT c.* EXCLUDE (column_index) FROM {COLUMNS} AS c JOIN system.main.duckdb_databases() AS d "
    "ON d.database_name = c.database_name AND d.type = 'postgres' WHERE system.main.starts_with(c.data_type, 'DECIMAL(')")

# What DuckDB 1.5.4 says of a function or a type it does not have and an extension it has not loaded does.
_NAMED_IN_AN_EXTENSION = re.compile(r'(Function )?with name "([^"]+)" is not in the catalog, but it exists in the ')
# The most names of a DuckDB file's views, tables and macros the log is told at once.
_NAMED_AT_MOST = 20

# The words a query in parentheses can begin with in DuckDB 1.5.4, none of which names an EXPLAIN option it takes (all but
# VALUES it reserves): a parenthesized group right after EXPLAIN that begins with one of them, or with a parenthesis, is
# the query it explains, not its options.
_QUERY_WORDS = frozenset({"SELECT", "WITH", "TABLE", "FROM", "VALUES", "PIVOT", "PIVOT_LONGER", "PIVOT_WIDER", "UNPIVOT",
                          "DESC", "DESCRIBE", "SHOW", "SUMMARIZE"})
def _options(tokens: list[tuple], words: list[str]) -> range:
    """The tokens of the parenthesized group of options right after EXPLAIN, the first token, where there is one."""
    if len(tokens) > 2 and tokens[1][1] == duckdb.token_type.operator and words[1].startswith("(") and not (
            words[2].startswith("(") or (re.match(r"\w*", words[2]).group(0).upper() in _QUERY_WORDS)):
        depth = 0
        for i in range(1, len(tokens)):
            if tokens[i][1] == duckdb.token_type.operator:
                depth += {"(": 1, ")": -1}.get(words[i][:1], 0)
                if depth == 0:
                    return range(2, i)
        return range(2, len(tokens))
    return range(0)


def _explained(text: str) -> str:
    """The statement the EXPLAIN statement `text` explains: all after EXPLAIN, or after its options and their bracket."""
    tokens, words = _words(text)
    return "".join(words[_options(tokens, words).stop + 1:])


def _explains_by_running(text: str) -> bool:
    """Whether an EXPLAIN statement `text` runs what it explains: any word DuckDB's tokenizer reads in it, a keyword or
    a name, being ANALYZE (or ANALYSE); and, in the parenthesized group of options right after EXPLAIN, a quoted name
    being one, its quotes taken off as DuckDB takes them (`""` a quote) -- DuckDB folds an option's name to lower case,
    quoted or not. A quoted name anywhere else is a name of the query's own (an option is named only in that group). A
    plain EXPLAIN plans and sends no table's rows."""
    tokens, words = _words(text)
    options = _options(tokens, words)
    for i, (_, kind) in enumerate(tokens):
        if kind not in (duckdb.token_type.keyword, duckdb.token_type.identifier):
            continue
        quoted = _QUOTED_NAME.match(words[i]) if i in options else None
        word = quoted.group(1).replace('""', '"') if quoted else re.match(r"\w*", words[i]).group(0)
        if word.upper() in ("ANALYZE", "ANALYSE"):
            return True
    return False


def projected_scans(cursor, statement: str, nodes: list[tuple[str, dict]] | None = None,
                    written: set[str] | None = None) -> list[tuple[str, tuple[str, ...]]]:
    """Each PostgreSQL scan DuckDB's own plan of `statement` (one statement) holds, as (the table it names, the columns
    it projects, in the plan's order; none for a scan that reads no column, whose projections the plan gives empty):
    the physical plan `EXPLAIN (FORMAT JSON)` gives on `cursor`, every node of it walked. The columns a scan projects
    are the ones the scanner's COPY reads, from whichever clause of the statement they come, a field of a composite
    column given as `column.field` where the COPY reads the whole column (`_projected`). A plan this cannot read -- a
    scan giving no table, or no projections at all --, or one holding a node of the scanner's other than its table scan
    and those `_OTHER_NODES` names, refuses the statement; a statement DuckDB cannot plan raises as DuckDB does.

    The plan writes each value as lines: DuckDB 1.5.4 joins a scan's columns with line breaks and gives a value of more
    than one line as a list of them, so a name holding a line break reaches the plan as more than one entry, and one
    ending in a line break, among several columns, loses it. The table and the columns here are as the plan gives them,
    a table's lines joined again; `_lines` is how they are matched to the names DuckDB recorded. Where `nodes` is given,
    every node of the plan is added to it, its name and what the plan says of it; where `written` is, each table it
    writes values to, or may."""
    nodes, written = [] if nodes is None else nodes, set() if written is None else written
    rows = cursor.execute(f"EXPLAIN (FORMAT JSON) {statement}").fetchall()
    plans = [plan for key, plan in rows if key == "physical_plan"]
    if len(plans) != 1:
        raise _not_read("DuckDB gave no physical plan of it to read its columns from")
    scans: list[tuple[str, tuple[str, ...]]] = []

    def walk(node: dict) -> None:
        name, info = node.get("name") or "", node.get("extra_info") or {}
        nodes.append((name, info))
        table = info.get("Table Name" if name in _WRITE_NODES else "Table")
        if isinstance(table, list) and table and all(isinstance(line, str) for line in table):
            table = "\n".join(table)
        if name in _WRITE_NODES and isinstance(table, str):
            written.add(table)
        if name == _SCAN_NODE:
            projected = info.get("Projections")
            if isinstance(projected, str):
                columns = (projected,) if projected else ()
            elif isinstance(projected, list) and all(isinstance(column, str) for column in projected):
                columns = tuple(projected)
            else:
                columns = None
            if not isinstance(table, str) or columns is None:
                raise _not_read("DuckDB's plan holds a PostgreSQL scan whose table or columns could not be read")
            scans.append((table, columns))
        elif name.startswith(("POSTGRES", "PG_")) and name not in _OTHER_NODES:
            raise _not_read(f"DuckDB's plan reads the source by {name}, whose columns are not checked")
        elif name in _MADE_OF_A_QUERY:
            raise _not_read(MAKES_A_QUERY)
        for child in node.get("children") or ():
            walk(child)

    for node in json.loads(plans[0]):
        walk(node)
    if any(name == _MERGE_NODE for name, _ in nodes):
        written.update(table for table, _ in scans)
    return scans


def _projected(kinds: dict[str, str], columns: Sequence[str]) -> list[str] | None:
    """The recorded columns (`kinds`) a scan projecting `columns`, as the plan gives them, may read: each column whose
    lines are all among the plan's, and each column a field of which the plan's lines could be (`c.a`: DuckDB projects a
    field of a composite column so, and its COPY reads the whole column `c`). A field is written after the column's
    name and a dot, and then broken into lines as the plan breaks every value, so a field of "x<LF>y" is the lines x
    and y.a: its lines but the last among the plan's, and a line of the plan's starting with its last line and a dot.
    Every line of the plan's must be one of those columns' or of a field of one; but where the scan reads a field, a
    line of the plan's none of them accounts for may be a later line of the field's own name, and the table is taken.
    So exactly the columns named, where no name holds a line break or a dot, and otherwise every column the plan's
    lines could stand for. None where the table does not hold them."""
    asked = {line for column in columns for line in _lines(column)}
    found, covered, a_field = [], set(), False
    for column in kinds:
        whole = set(_lines(column))
        *before, last = column.split("\n")
        head = set(_lines("\n".join(before)))
        fields = {line for line in asked if line.startswith(last + ".")} if head <= asked else set()
        if whole <= asked or fields:
            found.append(column)
            covered |= (whole if whole <= asked else set()) | (head | fields if fields else set())
            a_field = a_field or bool(fields)
    return found if covered >= asked or (found and a_field) else None


def _where(catalog: str, schema: str, table: str, column: str) -> str:
    return f"column {_quoted(column)} of {_quoted(catalog)}.{_quoted(schema)}.{_quoted(table)}"


class _Stale(NamedTuple):
    """A column whose record by DuckDB is not known to be the source's, described (`where`): what the check read of its
    type on the source (`live`), and the record (`recorded`; None: of no such table). `read`: the statement reads it,
    not only writes it; `wrong`: such a record, made anew, reads it as something else, and not only a field of it as
    text; `made`: it is of a type DuckDB can record otherwise than the source has it from a fresh reading too, an enum,
    a composite, or one it reads through a cast."""

    where: str
    live: tuple
    recorded: str | None
    read: bool
    wrong: bool = True
    made: bool = False

    @property
    def pair(self) -> bytes:
        """The type and the record as they are remembered (`_CatalogueLock.as_new`): their digest, as an enum's labels
        alone can be megabytes."""
        return hashlib.sha256(repr((self.live, self.recorded)).encode()).digest()


class _TargetUnread(Exception):
    """The source of the catalog named, of which the statement reads no column, did not answer the check about the table
    written: the call, whose transaction that ended and which had sent nothing yet, begins again and compares no table
    there (`_send`)."""


@contextmanager
def _asking(cursor, catalog: str, reads: Sequence[str]) -> Iterator[None]:
    """The check's reads of the catalogue of `catalog`'s source. Where it is none of those the statement may read a column
    of (`reads`), and so is asked about the table written alone, one that fails is `_TargetUnread` while the call has time
    left, the source's own statement timeout ending it included; those it reads a column of have to answer."""
    try:
        yield
    except duckdb.Error as exc:
        if catalog not in reads and _unanswered(cursor, exc):
            raise _TargetUnread(catalog) from exc
        raise


def _still_written_so(cursor, statement: str, relations: Mapping[str, Mapping], locks: _Locks) -> None:
    """Refuse the write `statement` where the table it writes is none it may write through DuckDB, by the rule it was decided
    by (`check_write_target`): a migration can have made it a parent of other tables since, or given it a rule. Asked once
    more under the call's lock, and only where the facts of a table of the statement's (`relations`) say it may be such. The
    table an INSERT writes is among them only where it is compared: not in a string of several statements, nor where its
    source did not answer about it (`_TargetUnread`)."""
    for catalog, of in relations.items() if locks.kind.name in ("INSERT", "UPDATE", "DELETE", "MERGE_INTO") else ():
        for (schema, name), facts in of.items():
            if facts.kind == "r" and not facts.has_children and not facts.has_rules:
                continue
            ast = parse_one(statement, read="duckdb")
            if not locks.is_written((ast.this or ast).find(exp.Table), catalog, schema, name):  # a TRUNCATE has no `this`
                continue
            with _as_the_calls("the table it writes"), cursor.bounded(catalog):
                now = postgres_target_facts(cursor, catalog, schema, [name])
            if refused := check_write_target(ast, name, SimpleNamespace(target_facts=lambda _, now=now: now)):
                raise _not_read(refused.message)


def _unreadable_columns(cursor, statement: str, hold, targets: Sequence[str], told: Callable[[], tuple],
                        call: _Locks | None) -> tuple[list[_Stale], dict[str, tuple[list, list]], Callable[[], None]]:
    """Check what `statement`'s scans project, once (`check_projections`): raise the refusal of a column that may not be
    read, and return each column whose reading turns on DuckDB's record of it being the source's (`pg_projection.STALE`,
    `pg_projection.made_reason`, `pg_projection.recorded_as_text`), but one whose record is known to be so from fresh
    readings (`_CatalogueLock.as_new`): that is refused, or let by, at once. None of them where every column may be
    read. With them, for a call that holds locks, what each source says of the tables of those names, by catalog: the
    facts, and the versions of its catalogue's rows (`pg_locks.versions_statement`), to be compared with the next time
    (`_Locks.reads_record_again`); and what is left to do before the statement is sent, once every such column is let by
    (`_Locks.account`). A plan holding `pg_clear_cache`'s node has `hold` taken exclusive, the check then starting again
    (`_Hold.exclusive_now`).

    The columns of each table the statement writes values to are compared too, since DuckDB makes a value of the type
    it recorded before it sends it: every column, of every table of that name DuckDB has a record of in the catalogs
    `targets`, as the plan gives the name alone. No other source is asked of a table that is only written, so the write
    waits for none on its account. A column that is only written is refused where the statement gives it a value and
    DuckDB holds no decimal of its digits (`_gives_a_value`, of what `told` answers, `_told` of the statement), where
    DuckDB's record of it stays behind (`_refuse`), and for nothing else."""
    nodes: list[tuple[str, dict]] = []
    written: set[str] = set()
    every = projected_scans(cursor, statement, nodes, written)
    scans: list[tuple[str, tuple[str, ...] | None]] = [(table, columns) for table, columns in every if columns]
    locks = cursor.locks
    if any(name == _READ_AGAIN_NODE for name, _ in nodes):
        hold.exclusive_now(wait=locks is None or not locks.later)
        if len(nodes) == 1 and locks is not None and locks.kind == duckdb.StatementType.CALL:  # it is the whole of it
            return [], {}, lambda: None
    read_of = {_lines(table) for table, _ in scans}  # the tables it reads a column of
    # one of a name no statement of the check can hold (`pg_keys.quoted`, `_postgres_query`) is not compared
    written = {table for table in written if "\\" not in table and _DOLLAR_TAG not in table}
    targets = targets if written else ()
    if targets:
        scans += [(table, None) for table in sorted(written)]  # None: all its columns
    if locks is None and not scans:
        return [], {}, lambda: None
    tables = sorted({table for table, columns in scans if columns} if locks is None else
                    {*(table for table, _ in every), *locks.unscanned})
    recorded: dict[str, set[pg_locks.Name]] = {}
    if call is not None and tables:  # DuckDB makes its record of every source next, in the check made without locks too
        call.ready_all(cursor)
    catalogs = _catalogs_to_read(cursor, tables, recorded) if tables else []
    if locks is not None:
        naming = locks.naming(cursor, statement, listed=bool(tables))
        locks.lock_first(cursor, naming, catalogs, tables, recorded, dict.fromkeys(targets, sorted(written)))
    # The sources it may read a column of: they have to answer, where one asked of the table written alone need not.
    reads = [catalog for catalog in catalogs if read_of and (
        not recorded or any(_lines(name) in read_of for _, name in recorded.get(catalog, ())))]
    rows: dict[str, list[tuple]] = {}
    for catalog in dict.fromkeys((*reads, *targets)):
        named = {*(tables if read_of else ()), *(written if catalog in targets else ())}
        with _asking(cursor, catalog, reads):
            rows[catalog] = _column_facts(cursor, catalog, sorted(named))
    live = {catalog: pg_projection.facts_from_rows(read) for catalog, read in rows.items()}
    # Every relation of those catalogs the plan's scan could read, by its name and the columns it projects as DuckDB
    # recorded them: the plan names a scan's table alone, so a table of that name in two schemas, or two catalogs, is
    # read in both. One the source holds and DuckDB cannot describe -- its record holds no such relation, or held none
    # as it was asked -- is DuckDB's record not being the source's.
    asked: dict[str, dict[tuple[str, str, str], str]] = {}  # catalog -> (schema, table, column) -> DuckDB's type
    read: set[tuple[str, str, str, str]] = set()  # those of them the statement reads
    stale: list[_Stale] = []
    # Whichever of them the statement could read is locked before anything is decided by these facts. A catalog whose
    # facts may be older than its locks is in `older`, and is compared with the source before they decide.
    older: frozenset[str] = frozenset()
    if locks is not None:
        of_tables = {catalog: rows[catalog] if read_of and catalog in rows else _relation_facts(cursor, catalog, tables)
                     for catalog in catalogs}
        relations = {catalog: pg_projection.relations_of((*of_tables.get(catalog, ()), *rows.get(catalog, ())))
                     for catalog in (*catalogs, *targets)}
        older, gone = locks.lock_rest(cursor, naming, catalogs, tables, recorded, relations,
                                      dict.fromkeys(targets, sorted(written)))
        stale += [_Stale(where, (), None, True) for where in gone]
    for table, columns in scans:
        candidates = []
        for catalog in targets if columns is None else reads:
            for schema, name in sorted({(s, t) for s, t, _ in live[catalog] if _lines(t) == _lines(table)}):
                kinds = _recorded_types(cursor, catalog, schema, name)
                if kinds is None:
                    if columns is not None:
                        where = f"the source's table {_quoted(catalog)}.{_quoted(schema)}.{_quoted(name)}"
                        stale.append(_Stale(where, (catalog, schema, name), None, True))
                    continue
                found = list(kinds) if columns is None else _projected(kinds, columns)
                there = [pg_locks.folded(column) for *table_of, column in live[catalog] if table_of == [schema, name]]
                # one added since, or renamed
                if columns is not None and (len(there) > len(kinds) or not set(there) <= set(map(pg_locks.folded, kinds))):
                    where = f"the source's table {_quoted(catalog)}.{_quoted(schema)}.{_quoted(name)}"
                    stale.append(_Stale(where, (catalog, schema, name), None, True))
                if found is not None:
                    candidates.append((catalog, schema, name, kinds, found))
        if not candidates and columns is not None:  # DuckDB's record of a table the source no longer holds so
            stale.append(_Stale(f"table {_quoted(table)} as DuckDB's plan reads it", (table,), None, True))
        for catalog, schema, name, kinds, found in candidates:
            for column in found:
                asked.setdefault(catalog, {})[(schema, name, column)] = kinds[column]
                if columns is not None:
                    read.add((catalog, schema, name, column))
    if older:
        locks.compare(cursor, older, rows, asked, targets)
    for catalog, columns in sorted(asked.items()):
        names = sorted(columns)
        facts = [live[catalog].get(key, pg_projection.ColumnFacts(found=False)) for key in names]
        needed = {function for key, fact in zip(names, facts, strict=True)
                  if (catalog, *key) in read and pg_projection.needs_function_read(fact, columns[key])
                  for function in pg_projection.functions_run(fact)}
        untrusted = _untrusted_functions(cursor, catalog, needed) if needed else frozenset()
        made_of = []  # the columns of an enum or a composite, compared once what it is made of is read too
        for key, fact in zip(names, facts, strict=True):
            reason = pg_projection.refusal_reason(fact, columns[key], untrusted)
            where, is_read = _where(catalog, *key), (catalog, *key) in read
            if not is_read and not fact.found:
                continue
            if not is_read and reason != pg_projection.STALE and not (
                    reason == pg_projection.UNHELD_DIGITS and _gives_a_value(cursor, *told(), catalog, *key)):
                reason = None  # DuckDB makes the value and PostgreSQL its type of it: the record alone matters
            if reason == pg_projection.STALE:
                stale.append(_Stale(where, (catalog, fact), columns[key], is_read, made=fact.made_as is not None))
            elif reason == pg_projection.UNTRUSTED_OWNER:
                raise _not_read(f"{where} is not read through DuckDB: its type, a type it is made of, or a type "
                                "DuckDB casts it to, belongs to a role other than a trusted superuser, so a cast "
                                "PostgreSQL resolves for it on the server could run that role's code; DuckDB reads an "
                                "enum holding a label, a composite holding an attribute, an array of either and some "
                                "built-in types with no cast, which mnemiq takes as such only for a type whose name "
                                "begins with no underscore, or an array whose name is an underscore and its element's")
            elif reason == pg_projection.UNHELD_DIGITS:
                raise _unheld(where, is_read)
            elif reason is not None:
                raise _not_read(f"{where} is not read through DuckDB: DuckDB reads a column of its type through a "
                                "cast PostgreSQL resolves on the server, and a cast from its type, or the conversion "
                                "PostgreSQL makes of it to text in place of one, runs a function this engine does not "
                                "trust")
            elif fact.made_as is not None and columns[key].startswith(("ENUM(", "STRUCT(")):
                # or of a type DuckDB records as one it found by its name, a domain's say, and reads as that one
                made_of.append((key, fact))
            elif fact.uncast is None and not pg_projection.recorded_as_text(columns[key], fact):
                # the type it was before, or how DuckDB records this one: it is read once two new readings agree
                stale.append(_Stale(where, (catalog, fact), columns[key], is_read, wrong=False, made=True))
        if made_of:
            with _asking(cursor, catalog, reads):
                made = _made_of(cursor, catalog, {fact.made_as for _, fact in made_of})
            for key, fact in made_of:
                kind = cursor.recorded_type(catalog, *key)
                reason = pg_projection.made_reason(kind, fact, made)
                if reason == pg_projection.TOO_DEEP:
                    if (catalog, *key) in read:
                        raise _not_read(f"{_where(catalog, *key)} is not read through DuckDB: its type holds types "
                                        f"more than {pg_projection.DEEPEST} deep within one another, past what mnemiq "
                                        "compares with DuckDB's record of them")
                elif reason is not None:
                    stale.append(_Stale(
                        _where(catalog, *key), (catalog, fact, pg_projection.all_made_of(fact.made_as, made)),
                        str(kind), (catalog, *key) in read, reason == pg_projection.STALE, made=True))
    known = [each for each in stale if each.pair in hold._lock.as_new]
    for each in known:
        _refuse(each, known=True)
    stale = [each for each in stale if each not in known]
    if locks is None:
        return stale, {}, lambda: None

    def account() -> None:
        files = [(info.get("File"), info["Table"]) for name, info in nodes
                 if name == _SQLITE_NODE and isinstance(info.get("Table"), str)]
        read_there = {catalog: relations[catalog] for catalog in catalogs}
        locks.account(cursor, statement, tables, read_there, recorded, files)
        _still_written_so(cursor, statement, relations, locks)

    said = {}
    if stale:
        versions = pg_locks.versions_statement(sorted({*tables, *(written if targets else ())}))
        for catalog in dict.fromkeys((*rows, *of_tables)):
            with _asking(cursor, catalog, catalogs):
                said[catalog] = (sorted(map(repr, rows.get(catalog, of_tables.get(catalog)))),
                                 sorted(map(repr, _source_read(cursor, catalog, versions, "the tables it reads"))))
    return stale, said, account


def _unheld(where: str, is_read: bool) -> duckdb.PermissionException:
    """The refusal of a statement that reads, or only writes, the numeric column described (`where`), of digits DuckDB
    holds no decimal of (`pg_projection.numeric_reading`)."""
    why = "DuckDB holds no decimal of its precision and scale, and would {} its numbers as others or fail"
    return _not_read(f"{where} is not read through DuckDB: {why.format('read')}" if is_read else
                     f"{where} is not written through DuckDB: {why.format('write')}. Leave it out of what is written, an "
                     "INSERT by listing the columns it writes")


def _fact_now(cursor, call: _Locks | None, catalog: str, key: Sequence[str]) -> pg_projection.ColumnFacts:
    """What the live catalogue of `catalog` says of the one column `key`, its schema, its table and its name."""
    if call is not None:
        call.asks(cursor, catalog)
    facts = pg_projection.facts_from_rows(_column_facts(cursor, catalog, [key[1]]))
    return facts.get(tuple(key), pg_projection.ColumnFacts(found=False))


def _unbound(cursor, statement: str, hold, call: _Locks | None) -> duckdb.PermissionException | None:
    """The refusal of `statement`, of which DuckDB made no plan with its optimiser off, where its text names a table DuckDB
    records with a column of digits it cannot plan over, compared with another number, say: it names the column, or the
    table alone where the text does not spell the column. None where the text names no such table. Where the source has
    other digits by now, DuckDB reads the catalogue again, for the statement sent next: this one is refused, but for a
    check made with no lock on a source (`_read_anew`), after which it is checked again."""
    words = {_name(word) for word in map(_WORD.match, _words(statement)[1])}
    words |= {_lines(ascii_lower(part)) for part in re.split("['$]", statement)}  # DuckDB reads a string as a table's name
    found = sorted((_lines(ascii_lower(column)) not in words, catalog, schema, table, column)
                   for catalog, schema, table, column, kind in cursor.recorded_decimals(call)
                   if pg_projection.unplannable(kind) and _lines(ascii_lower(table)) in words)
    if not found or not _may_name_unplannable(cursor, statement, {_lines(each[3]) for each in found}):
        return None
    untold, catalog, *key = found[0]
    where = "a column of " + ".".join(map(_quoted, (catalog, *key[:2]))) if untold else _where(catalog, *key)
    if pg_projection.unplannable_now(_fact_now(cursor, call, catalog, key)):
        return _unheld(where, True)
    if call is not None:  # nothing is held on a source while the catalogue lock is waited for
        call.anew()
    hold.read_again(cursor)
    return _not_read(f"DuckDB's record of {where} was not the source's, and DuckDB has read the source's catalogue again "
                     "now. Send the statement again")


def _unplannable_columns(cursor, statement: str, hold, told: Callable[[], tuple], call: _Locks | None) -> list[_Stale]:
    """The columns `statement` names, or gives a value, that DuckDB records with digits it cannot plan over
    (`pg_projection.unplannable`), found before DuckDB plans it as it will run: by a plan made with DuckDB's optimiser
    off, which it can make over such a column too, and which holds every table of the other and each column of theirs the
    statement names, one the optimiser leaves out among them. Such a column the source holds with digits DuckDB has no
    decimal of is refused, as `_unreadable_columns` refuses it; one the source holds otherwise is returned, for DuckDB
    to read the catalogue again (`check_projections`). The source is asked of such a column alone, and no lock is taken
    there for what this decides: where it finds one, the statement is not sent on this check. `call` is the call's locks,
    those of a check made without them too, for how its own connection waits (`_Locks.asks`).

    It is planned on the call's own cursor: another would take a second connection of the source's, and see another
    transaction's catalogue. The optimiser is on again before anything else is planned on it; where the plan fails, the
    call's time runs out or it is cancelled before that, this raises, and the cursor is closed with nothing sent, or the
    call begins again, the optimiser on (`_Locks`). An ASOF JOIN is planned here as a plain one (`_without_asof`), which may
    not bind, where the statement reads a name DuckDB made of the join's text. DuckDB fails to plan some statements over such
    a column with its optimiser off too, by an internal error. That ends the transaction, and with it every lock the call
    held on a source: what is asked of the source after it is asked in another (`_Locks.anew`), which the call's time bounds
    (`_Bounded.bounded`); a cursor that is no call's is left as it is.

    Where there is no plan, the text is asked instead: a statement that names a table with such a column is refused
    (`_unbound`). One that names none goes on to the plan it is run by where it does not bind as a plain JOIN, and DuckDB
    then says of its own text what is wrong with it. So does a MERGE that is the call's first statement, since DuckDB 1.5.4
    fails so on every WHEN NOT MATCHED BY SOURCE: the call begins again, to hold what it reads, and makes no such plan of it
    (`_Locks.go_without_the_first_plan`). Any other internal error is raised as it is."""
    if call is not None and call.no_first_plan:
        if refused := _unbound(cursor, statement, hold, call):
            raise refused
        return []
    written: set[str] = set()
    planned = _without_asof(statement)
    cursor.execute(_OPTIMISER("disable"))
    try:
        scans = projected_scans(cursor, planned, None, written)
    except duckdb.InternalException:
        if call is None:
            raise
        call.anew()
        if refused := _unbound(cursor, statement, hold, call):
            raise refused from None
        if call.later or not cursor.is_a_merge(statement):
            raise
        call.go_without_the_first_plan()
    except (duckdb.BinderException, duckdb.CatalogException, duckdb.ParserException):  # which end no transaction
        if planned == statement:
            raise
        if refused := _unbound(cursor, statement, hold, call):
            raise refused from None
        scans = []
    except duckdb.Error as exc:  # without the line of the text it quotes, which is not the statement's
        raise exc if planned == statement else type(exc)(str(exc).split("\n\nLINE ")[0]) from None
    cursor.execute(_OPTIMISER("enable"))
    named = [(_lines(table), {line for column in columns for line in _lines(column)}) for table, columns in scans if columns]
    targets = {_lines(table) for table in written}
    if not _may_name_unplannable(cursor, statement, targets.union(table for table, _ in named)):
        return []
    found = []
    for catalog, *key, kind in cursor.recorded_decimals(call):
        table, column = _lines(key[1]), set(_lines(key[2]))
        is_read = any(table == each and column <= lines for each, lines in named)
        if pg_projection.unplannable(kind) and (
                is_read or table in targets and _gives_a_value(cursor, *told(), catalog, *key)):
            fact = _fact_now(cursor, call, catalog, key)
            if pg_projection.unplannable_now(fact):
                raise _unheld(_where(catalog, *key), is_read)
            found.append(_Stale(_where(catalog, *key), (catalog, fact), kind, True))
    return found


def _name(word: re.Match) -> tuple[str, ...]:
    """The name a word of a statement, as `_WORD` matches it, is one of, in lower case and as `_lines` reads a name."""
    return _lines(ascii_lower(word[0] if word[1] is None else word[1].replace('""', '"')))


def _may_name_unplannable(cursor, statement: str, tables: set[tuple[str, ...]]) -> bool:
    """Whether a table `statement` names has a column DuckDB cannot plan over, by DuckDB's record of it, which asks the
    source nothing. `tables` are those of its plan, which gives each without its schema, as `_lines` reads a name: so
    each is looked up under every name the statement's text spells it by, as DuckDB binds that name, and DuckDB opens no
    other source for one it does not find (`_asked_alone`). True too where the text spells one by no name DuckDB finds."""
    tables = {tuple(map(ascii_lower, table)) for table in tables}
    left, words = set(tables), [_WORD.match(word) for word in _words(statement)[1]] if tables else []
    spelled: dict[str, tuple[str, ...]] = {}  # each name the text gives one of them, and the table's, once however often
    for i, word in enumerate(words):
        name = _name(word)
        if name in tables:
            first = i
            while first > 1 and words[first - 1][0] == ".":
                first -= 2
            spelled["".join(each[0] for each in words[first:i + 1])] = name
    with _asked_alone(cursor) if spelled else nullcontext():
        for each, name in spelled.items():
            # A column of the name, say; or one like a file's name, which DuckDB looks for where no table has it.
            with suppress(duckdb.ProgrammingError, duckdb.PermissionException):
                columns = cursor.execute(f"DESCRIBE SELECT * FROM {each}").fetchall()
                if any(pg_projection.unplannable(kind) for _, kind, *_ in columns):
                    return True
                left.discard(name)
    return bool(left)


def _told(statement: str) -> tuple:
    """The table the write `statement` writes and the columns it gives a value (`table_and_columns_written`), read from
    its text by the write decision's own parser: DuckDB's plan of a write names its table alone, with no schema and no
    column. None for both where the text is not read."""
    try:
        return table_and_columns_written(parse_one(statement, read="duckdb"))
    except Exception:  # noqa: BLE001 -- a text not read here may give any column a value
        return None, None


def _gives_a_value(cursor, target, names, catalog: str, schema: str, table: str, column: str) -> bool:
    """Whether a write of `target` that gives the columns `names` a value, None being every one (`_told`), gives this
    column of this table one, their names compared as the write decision compares them for DuckDB. A table named with no
    schema is one of the schema the call is in, and one named with a schema or a catalog alone may be of either. Where
    the text did not tell the table, it does."""
    if target is None:
        return True
    named = {target.catalog or catalog, target.db or cursor.execute("SELECT current_schema()").fetchone()[0]}
    return (ascii_lower(target.name) == ascii_lower(table)
            and {ascii_lower(each) for each in named} <= {ascii_lower(catalog), ascii_lower(schema)}
            and (names is None or ascii_lower(column) in {ascii_lower(name.name) for name in names}))


def _refuse(each: _Stale, known: bool = False) -> None:
    """Refuse the statement for a column whose record is not the source's, whether it reads the column or only writes it, as
    DuckDB goes by its record for both. Where the record is `known` to be how DuckDB records the type
    (`_CatalogueLock.as_new`), it is refused for one it reads alone, and that the record reads as something else."""
    if known and not (each.read and each.wrong):
        return
    if each.recorded is None:  # a table, not a column of one
        raise _not_read(f"{each.where} is not read through DuckDB: once DuckDB has read the source's catalogue again its "
                        "record still has the table otherwise than the source, or has one for the name whose own differs "
                        "from it in the case of its letters. Where the table was being changed, send the statement again")
    raise _not_read(f"{each.where} is not {'read' if each.read else 'written'} through DuckDB: DuckDB's record of it is not "
                    "the source's even once DuckDB has read the source's catalogue again. Send the statement again, as it "
                    "may have been changing" + (
                        "; where that stays so, read the column through a view that converts it" if each.read else ""))


def _catalogs_to_read(cursor, tables: Sequence[str],
                      recorded: dict[str, set[pg_locks.Name]] | None = None) -> list[str]:
    """The attached PostgreSQL catalogs a scan of one of `tables` (as DuckDB's plan names them) could read: each whose
    DuckDB record holds a relation of one of those names (`_RECORDED_NAMES`, matched as `_lines` reads a name) --
    DuckDB binds a scan from that record, so the catalog it reads holds the scan's table there. A catalog holding none
    is sent none of the check's catalogue statements for a scan. The one attached PostgreSQL catalog where there is no
    other. Where there are more, `recorded` is given every relation of those names DuckDB's record holds, by catalog."""
    catalogs = [catalog for (catalog,) in cursor.execute(_POSTGRES_CATALOGS).fetchall()]
    if len(catalogs) < 2:
        return catalogs
    wanted = {_lines(table) for table in tables}
    names = [row for row in cursor.execute(_RECORDED_NAMES, [list(tables)]).fetchall() if _lines(row[1]) in wanted]
    holding = {row[0] for row in names}
    if recorded is not None:
        for catalog, name, *schema in names:
            recorded.setdefault(catalog, set()).update((of, name) for of in schema)
    return [catalog for catalog in catalogs if catalog in holding]


def _column_facts(cursor, catalog: str, tables: Sequence[str]) -> list[tuple]:
    """What the live catalogue of `catalog` says of each column of every relation a scan of one of `tables` could read
    (`pg_projection.column_facts_statement`)."""
    what = "the types of the columns it reads"
    try:
        statement = pg_projection.column_facts_statement(tables)
    except ValueError as exc:  # a name a literal cannot hold here
        raise _not_read(f"{what} could not be read from the source, and the statement is decided by them") from exc
    return _source_read(cursor, catalog, statement, what)


def _relation_facts(cursor, catalog: str, tables: Sequence[str]) -> list[tuple]:
    """The same of each relation alone, where no scan reads a column (`pg_locks.relations_statement`)."""
    statement = pg_locks.relations_statement(tables, pg_projection.SCANNED_KINDS)
    return _source_read(cursor, catalog, statement, "the tables it reads")


def _made_of(cursor, catalog: str, types: set[int]) -> dict[int, list[pg_projection.Part]]:
    """What the live catalogue of `catalog` has each enum and composite of `types` made of
    (`pg_projection.made_of_statement`), by oid, and each type met in one in turn."""
    made: dict[int, list[pg_projection.Part]] = {}
    for of, *part in _source_read(cursor, catalog, pg_projection.made_of_statement(types),
                                  "what the types of the columns it reads are made of"):
        made.setdefault(of, []).append(pg_projection.Part(*part))
    return made


def _untrusted_functions(cursor, catalog: str, functions: set[int]) -> frozenset[int]:
    """Those of `functions` the live catalogue of `catalog` shows this engine does not trust."""
    rows = _source_read(cursor, catalog, pg_projection.untrusted_functions_statement(functions),
                        "the functions of the casts from the types of the columns it reads")
    return frozenset(int(oid) for (oid,) in rows)


def check_projections(cursor, statement, hold=None, targets: Sequence[str] = (), *, after: _Locks | None = None) -> None:
    """Refuse `statement` (one statement, as DuckDB's parser gives it, `extract_statements`) on `cursor`, before it is
    sent, where a PostgreSQL column it reads may not be read through DuckDB (`mnemiq.adapters.pg_projection`): the
    columns read from DuckDB's own plan of it (`projected_scans`), the facts from the source's live catalogue. A column
    whose reading turns on DuckDB's record of it -- its type, and a numeric's digits, an enum's labels and a composite's
    fields, asked of the source for a statement that reads one --, or a relation the scan could read that DuckDB's
    record does not describe, has DuckDB read the source's catalogue again, and the statement checked again from its plan
    on; still not the source's, it is refused, unless the source was changed since, or another call had the record read,
    when a call that can begin again has it read once more (`_Locks.reads_record_again`). Before each such plan, one made
    with DuckDB's optimiser off finds the columns of digits DuckDB cannot plan over (`_unplannable_columns`). An EXPLAIN
    that plans alone is checked for those alone, and refused where that plan cannot be read (`projected_scans`) or it runs
    what it explains; a part of a statement DuckDB's parser gives no text of its own (a PIVOT's, which it runs while
    planning) is refused before anything is planned. A table the statement writes values to is compared too, in the
    catalogs `targets`, and a column of digits DuckDB holds no decimal of is written no more than it is read
    (`_unreadable_columns`).

    Of an enum or a composite DuckDB can record other than the source has from a new reading as well. Two readings that
    give the same record show it, both made for this call, whose transaction read the source's type too, and none is made
    for it after (`_CatalogueLock.as_new`): such a column is refused, but where all the record lacks is what a field is
    that it has as text (`pg_projection.UNTOLD`). And where DuckDB knows a type it is taken to read through a cast by its
    name, and does not record it as text (`pg_projection.recorded_as_text`), the same two readings tell that from the
    record of a type the column was before; it is then read as any column read through a cast, by its owners and casts.
    The first statement of a call that holds locks has the catalogue read again with none held, and is checked without them
    first (`_read_anew`): that check goes on `after` the one with those locks, from the records it met.

    `hold` is the call's hold of its database's catalogue lock (`_Hold`), through which the catalogue is read again;
    without one, the check is made outside any call, and the catalogue read again on `cursor` (`_Unlocked`). On
    `cursor` as `_Bounded` holds it (any other cursor as one with no time limit), each of the check's reads of the
    source's catalogue is bounded on the source by what is left of the call's time while that read runs
    (`_Bounded.bounded`)."""
    text = statement.query
    if statement.type == duckdb.StatementType.EXPLAIN:
        if _explains_by_running(text):
            raise _not_read(RUNS_WHAT_IT_EXPLAINS)
        text = _explained(text)
    if not text.strip():
        raise _not_read("DuckDB's parser gives a part of it no text of its own, so it cannot be planned ahead")
    if not isinstance(cursor, _Bounded):
        cursor = _Bounded(cursor, None)
    hold = _Unlocked() if hold is None else hold
    told = functools.cache(lambda: _told(text))  # read once, and only where a column asks: it can list thousands of rows
    locks = cursor.locks
    if (call := locks or after) is not None:  # and once however often the call begins again
        told = call.told = call.told or told
    # A column, as it is on the source -> DuckDB's record of it at each check so far.
    met: dict[tuple, tuple] = {} if after is None else after.met
    for readings_left in (3, 2, 1, 0) if after is None else (2, 1, 0):  # one was made for the latter
        # Found so, a column is refused below, or DuckDB's record read again: the statement is not sent on this check.
        stale, found, account = _unplannable_columns(cursor, text, hold, told, call), {}, None
        if not stale:
            if statement.type == duckdb.StatementType.EXPLAIN:
                return
            stale, found, account = _unreadable_columns(cursor, text, hold, targets, told, call)
        met = {(each.where, each.live): (*met.get((each.where, each.live), ()), each.recorded) for each in stale}
        if stale and locks is not None and not locks.later:
            locks.reads_record_again(hold, found, met)  # or it returns: no reading would mend it
            unsettled = stale
            break
        unsettled = []
        for each in stale:
            # Known for the record DuckDB makes of the type only by two readings alike, the type being the same on the
            # source throughout; the record it held before is none: it can be of a state the source has come back to.
            records = met[each.where, each.live]
            if each.made and len(records) > 2 and records[-1] == records[-2]:
                hold._lock.remember(each.pair)
                _refuse(each, known=True)
            elif each.made or len(records) < 2:
                unsettled.append(each)
            else:
                _refuse(each)
        if not unsettled:
            break
        if readings_left and hold.read_again(cursor, at_once=locks is not None):
            met = {}  # another call's record: compared as the one held before is, and shows nothing of a new one
    for each in unsettled:
        _refuse(each)
    account()


def _within(deadline: float | None) -> None:
    """Raise the call's interrupt where its time ran out at `deadline` (`time.monotonic()`), as its timer would have:
    the timer interrupts what the cursor runs then, and DuckDB clears an interrupt that comes between two statements
    when the next one starts (measured, DuckDB 1.5.4), so a step that sends one asks this first."""
    if deadline is not None and time.monotonic() >= deadline:
        raise duckdb.InterruptException("INTERRUPT Error: the call's time ran out before its statement was sent")


_READ_AGAIN_NODE = "PG_CLEAR_CACHE"
# How often a call waiting for the catalogue lock reads its turn's send check (`_Waiting`), in seconds.
_PEEK_EVERY_S = 0.05


class _Waiting:
    """How long a call may go on: until its time runs out at `deadline` (`time.monotonic()`), when it raises the call's
    interrupt (`_within`), and while `peek` -- the turn's send check read without recording a send, a `before_send`'s
    `peek` -- does not withhold its statement (`StatementWithheld`). Read before each statement the check sends
    (`_Bounded`) and through each wait for the catalogue lock, so a call that may go on no longer sends nothing more
    and leaves holding nothing.

    A wait for the lock ends at `deadline` too, or, for a call with no time limit of its own, once its waits for the
    lock come to `wait_s` -- the statement time limit, which bounds such a call's wait to be let in (`Admission`) --
    and one that ends so raises `NoConnectionInTime`, as does one that wakes past it, the lock free or not: the
    statement was never sent, so the call is answered as the source not answering in time, as a call let in too late
    is, never as a query too slow. Every wait for the lock is added to `waited` (seconds, its one item), which the
    call's whole time reads (`_bounded`)."""

    def __init__(self, deadline: float | None, peek: Callable[[], bool] | None = None,
                 wait_s: float = _ADMISSION_WAIT_S, waited: list[float] | None = None, limited: bool = True) -> None:
        self.deadline, self.peek, self._wait_s = deadline, peek, wait_s
        self.limited = deadline is not None or limited  # `Admission.limited`
        self.waited = [0.0] if waited is None else waited

    @property
    def wait_s(self) -> float:
        """How long a call with no time limit of its own may wait, in all."""
        return self._wait_s

    def ahead(self) -> None:
        """Raise where the call may go on no longer."""
        _within(self.deadline)
        if self.peek is not None and self.peek():
            raise StatementWithheld()

    def wait(self, turn: threading.Condition) -> None:
        """Wait on `turn`, held, until it is notified, or no longer than the call may wait for the lock; and once it
        wakes, go on only where the call may wait still (`_may_wait`), so one that wakes past what it may wait raises
        as one that may wait no longer does, whether or not the lock has come free."""
        left = self._may_wait()
        if self.peek is not None and self.peek():
            raise StatementWithheld()
        started = time.monotonic()
        try:
            turn.wait(left if self.peek is None else min(left, _PEEK_EVERY_S))
        finally:
            self.waited[0] += time.monotonic() - started
        self._may_wait()

    def _may_wait(self) -> float:
        """How much longer the call may wait for the lock: until its time runs out, or, without a time limit of its
        own, until its waits for the lock come to `wait_s`. Raises `NoConnectionInTime` where it may wait no longer."""
        now = time.monotonic()
        left = (self.deadline - now if self.deadline is not None else self._wait_s - self.waited[0])
        if left <= 0:
            limit = "its time" if self.deadline is not None else f"the {self._wait_s:g}s it may wait for them"
            raise NoConnectionInTime(f"the call waited {self.waited[0]:.2f}s for other calls on the source to send "
                                     f"their statements, until {limit} ran out, so its own was not sent")
        return left


# Pairs of `_CatalogueLock.as_new`. Forgetting them is safe: a type met again is one not met yet, its catalogue read
# again as at first.
_MOST_REMEMBERED = 1_000


class _CatalogueLock:
    """Who may use DuckDB's record of a database's attached PostgreSQL catalogues at once. One for each DuckDB database
    (`_catalogue_lock`): each adapter opens one of its own (`connect_duckdb`), and `pg_clear_cache` has DuckDB read
    again the record of every PostgreSQL catalog attached to the database it runs on, and of none other (measured,
    DuckDB 1.5.4).

    Each statement of a call is checked and sent holding it shared, from the check's first read of the record (the
    plan) until DuckDB's `execute` of the statement returns, which binds it first: so no reading again that mnemiq asks
    for comes between the two. A string of several is one hold, to the last one's `execute`. A call's setup, and mnemiq's
    own reads of a catalogue, hold it shared too (`admitted_cursor`): DuckDB makes its record for the first statement that
    asks it of a source, whichever that is. `execute` returns once the statement's first rows are ready, which for an
    aggregate, a sort, a write or a read that finds few rows is once it has run, so a read again can wait for statements to
    run to their end, and the calls held back behind it with it. Any number of calls hold it shared at once. mnemiq's own
    reading of the record again (`_READ_CATALOGUE_AGAIN`, `_Hold.read_again`), with the making of the new one, and a
    statement of another type than `_SHARED_TYPES` or one that calls `pg_clear_cache`, hold it exclusive: alone, once every
    call holding it shared has given it up.

    THE ORDER OF A CALL'S LOCKS: this one, and then those on its sources (`_Locks`). A call that holds a lock on a
    source never waits for this one: a change to that table would then wait for the call, the call for another that
    holds this one, and that one, in its statement, for the change. So the hold is taken before the call's first lock on
    a source and lasts until its last statement is sent; a call that begins again gives back every lock on its sources,
    and its transaction, before it asks for this one (`_Locks.give_back`), and, holding it alone, has the record read
    again and the new one made before it takes a lock there (`_Locks.begin_again`); and on a later statement of a string,
    which cannot, this one is taken exclusive only where nothing has to be waited for (`_AtOnce`).
    A call does wait for a source holding this one -- a round at a time in its check, but as long as its time
    or the source lets it in its statement, and in the check of a later one of a string --, and whoever waits for this
    one then holds nothing on a source.

    A call waiting for it exclusive goes before every call that asks for it shared after (writer preference), so calls
    that keep coming do not keep the record from being read again. A thread that holds it takes it again however it
    holds it, and shared while it holds it exclusive, so a call made within another's hold on the same thread waits for
    nothing that thread holds; one that holds it shared and asks for it exclusive is refused (`_not_read`), never left
    waiting on its own hold. Every wait is bounded by how long the call may go on (`_Waiting`).

    `generation` counts mnemiq's readings of the record again, so a call that found the record stale has it read again
    only where no call has since its hold began. `record_held` is whether DuckDB is known to hold its record of every
    attached PostgreSQL catalog, so that planning a statement has none read: whatever changes that is sent holding the
    lock exclusive, so it is not known once a call has held it so. `as_new` holds each type DuckDB records otherwise than
    the source has it however often it reads the catalogue, as `_Stale.pair` gives it: all the source says of the type,
    and the record. `set_up` holds the statements of calls' setups run since a call last held the lock exclusive, as each
    that drops the record does: DuckDB holds the record of the catalog such a statement names (`admitted_cursor`)."""

    def __init__(self) -> None:
        self._turn = threading.Condition()
        self._shared: dict[int, int] = {}  # each thread holding it shared, and how many times
        self._owner: int | None = None  # the thread holding it exclusive
        self._depth = 0  # how many times the owner holds it exclusive
        self._writers = 0  # calls waiting for it exclusive
        self.generation = 0
        self.record_held = False
        self.as_new: set[bytes] = set()
        self.set_up: set[str] = set()

    def remember(self, pair: bytes) -> None:
        with self._turn:
            if len(self.as_new) >= _MOST_REMEMBERED:
                self.as_new.clear()
            self.as_new.add(pair)

    def waiting(self) -> int:
        """How many calls are waiting for it exclusive."""
        with self._turn:
            return self._writers

    def acquire(self, exclusive: bool, waiting: _Waiting) -> None:
        me = threading.get_ident()
        with self._turn:
            if self._owner == me:
                if exclusive:
                    self._depth += 1
                else:
                    self._shared[me] = self._shared.get(me, 0) + 1
                return
            if not exclusive:
                if self._shared.get(me):
                    self._shared[me] += 1
                    return
                while self._owner is not None or self._writers:
                    waiting.wait(self._turn)
                self._shared[me] = 1
                return
            if self._shared.get(me):
                raise _not_read("DuckDB would read the source's catalogue again for it while a statement this "
                                "thread checked is still to be sent")
            self._writers += 1
            try:
                while self._owner is not None or self._shared:
                    waiting.wait(self._turn)
            finally:
                self._writers -= 1
                self._turn.notify_all()  # a call held back by this one alone goes on
            self._owner, self._depth = me, 1
            self.set_up.clear()

    def changed(self) -> None:
        """A statement was sent holding it exclusive: `record_held` is not known any more."""
        self.record_held = False

    def release(self, exclusive: bool) -> None:
        me = threading.get_ident()
        with self._turn:
            if exclusive:
                self.changed()
                self._depth -= 1
                if self._depth == 0:
                    self._owner = None
            else:
                self._shared[me] -= 1
                if not self._shared[me]:
                    del self._shared[me]
            self._turn.notify_all()


_CATALOGUE_LOCKS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_CATALOGUE_LOCKS_MADE = threading.Lock()


def _catalogue_lock(con) -> _CatalogueLock:
    """The catalogue lock of the DuckDB database the connection `con` opened (`_CatalogueLock`), kept while `con` is."""
    with _CATALOGUE_LOCKS_MADE:
        lock = _CATALOGUE_LOCKS.get(con)
        if lock is None:
            lock = _CATALOGUE_LOCKS[con] = _CatalogueLock()
        return lock


class _AtOnce:
    """In place of `_Waiting`, for a call that may not wait for the catalogue lock, holding locks on a source: where it
    would have to, its statement is refused."""

    @staticmethod
    def wait(turn: threading.Condition) -> None:
        raise _not_read("DuckDB has to read the source's catalogue again for a later statement of a string, and other "
                        "calls on the source are under way; the string may be sent again")


class _Hold:
    """A call's hold of its database's catalogue lock (`_CatalogueLock`): shared, or exclusive where `exclusive`, taken
    and waited for within how long the call may go on (`waiting`). One held shared is exclusive from the time the
    catalogue is read again (`read_again`) until the check that is made for is done (`checked`)."""

    def __init__(self, lock: _CatalogueLock, waiting: _Waiting, exclusive: bool) -> None:
        self._lock, self._waiting, self.exclusive = lock, waiting, exclusive
        self._held, self._for_the_check, self.generation = False, False, 0

    def __enter__(self) -> _Hold:
        self._take()
        return self

    def __exit__(self, *exc) -> None:
        self.give()

    def _take(self, waiting: _Waiting | _AtOnce | None = None) -> None:
        self._lock.acquire(self.exclusive, waiting or self._waiting)
        self._held, self.generation = True, self._lock.generation

    def give(self) -> None:
        """Hold it no longer; nothing where it is not held."""
        if self._held:
            self._held = False
            self._lock.release(self.exclusive)

    def read_again(self, cursor, at_once: bool = False) -> bool:
        """Have DuckDB read the source's catalogue again (`_READ_CATALOGUE_AGAIN`) on `cursor`, holding the lock
        exclusive, the check then reading the statement again from its plan (`check_projections`). A hold of it shared
        is given up first, so the call never waits on its own hold, and is exclusive from then on: DuckDB drops its
        record here and makes the new one for the next statement planned, from what that one's transaction sees of the
        source, so no other call's may come between. Not sent, and True, where another call has had DuckDB read the
        catalogue again since this hold was taken: the record is then the one made for that call.

        It waits for the lock, so the call holds none on a source: each it held was given back before
        (`_Locks.give_back`). With `at_once`, for a later statement of a string, whose call does hold some, it is refused
        where it would have to wait (`_AtOnce`)."""
        if not self.exclusive:
            seen = self.generation
            self.give()
            self.exclusive = self._for_the_check = True
            self._take(_AtOnce() if at_once else None)
            if self.generation != seen:
                return True
        cursor.execute(_READ_CATALOGUE_AGAIN)
        self._lock.changed()
        self._lock.generation += 1
        self.generation = self._lock.generation
        return False

    def checked(self) -> None:
        """The check is done: a hold made exclusive for it alone (`read_again`) is shared again, with no other call
        between, so that none waits for the statement to run."""
        if self._for_the_check:
            self._lock.acquire(False, self._waiting)  # at once: this thread holds it exclusive
            self._lock.release(True)
            self.exclusive = self._for_the_check = False

    def exclusive_now(self, wait: bool = True) -> None:
        """Hold the lock exclusive from now on, the check starting again from the statement's plan (`_CheckAgain`): a
        statement whose plan holds `pg_clear_cache`'s node. Where it is held exclusive already, it stays so. Without
        `wait`, refused where another call holds it (`_AtOnce`)."""
        if self.exclusive:
            self._for_the_check = False
            return
        self.give()
        self.exclusive = True
        self._take(None if wait else _AtOnce())
        raise _CheckAgain()


class _Unlocked:
    """The hold of a check made outside any call (`check_projections` alone): no lock, the catalogue read again on the
    cursor."""

    def __init__(self) -> None:
        self._lock = _CatalogueLock()

    @staticmethod
    def read_again(cursor, at_once: bool = False) -> bool:
        cursor.execute(_READ_CATALOGUE_AGAIN)
        return False

    @staticmethod
    def exclusive_now(wait: bool = True) -> None:
        pass


class _Bounded:
    """The call's cursor as the check reads the plan and the catalogue on it (`check_projections`): each statement it
    sends is sent only while the call may go on (`_Waiting`: its time left, and its turn not withholding its statement,
    read without recording a send), and each of its reads of a source's catalogue runs bounded on the source by the
    call's time too (`bounded`), capped by each catalog's statement timeout in `limits` (`_source_limits`)."""

    def __init__(self, cursor, deadline: float | None, peek: Callable[[], bool] | None = None,
                 limits: dict[str, int | None] | None = None, locks: _Locks | None = None) -> None:
        self._cursor, self._waiting = cursor, _Waiting(deadline, peek)
        self._limits = {} if limits is None else limits
        # The locks the call takes for its check (`_Locks`); None for a check made outside any call, which takes none.
        self.locks = locks
        self._sent_with: dict[str, float] = {}  # when each bound a statement of the call's locks left in force was sent

    def execute(self, *args):
        self._waiting.ahead()
        return self._cursor.execute(*args)

    def in_time(self) -> None:
        _within(self._waiting.deadline)

    def is_a_merge(self, statement: str) -> bool:
        return self._cursor.extract_statements(statement)[0].type.name == "MERGE_INTO"  # DuckDB has the type from 1.4 on

    def recorded_decimals(self, call: _Locks | None) -> list[tuple[str, str, str, str, str]]:
        """What `_RECORDED_DECIMALS` answers, read outside the source's schema, where DuckDB would ask the source for the
        names of its own it looks up: the call's search path is reset for it and set back after. On the call's cursor, so
        within the call's time and on the one connection of the source the call has: one of its own opened another. DuckDB
        makes its record of every source for it, where it holds none yet (`_Locks.ready_all`)."""
        if call is not None:
            call.ready_all(self)
        path = duckdb_search_path(self)
        self.execute(OUTSIDE_THE_SOURCE)
        recorded = self.execute(_RECORDED_DECIMALS).fetchall()
        self.execute(f"SET search_path = {attach_literal(path)}")
        return recorded

    def recorded_type(self, catalog: str, schema: str, table: str, column: str):
        """The type DuckDB's record has of the column, as DuckDB binds a read of it, which it is not sent: nothing is
        asked of the source, and no text of the type is read back, which DuckDB's parser does not take of every type."""
        return self._cursor.sql(f"SELECT {_quoted(column)} FROM {_quoted(catalog)}.{_quoted(schema)}.{_quoted(table)}"
                                ).types[0]

    @contextmanager
    def bounded(self, catalog: str) -> Iterator[None]:
        """While this runs, have the attached PostgreSQL `catalog`'s source end each statement of the call's
        transaction on it once it has run what is left of the call's time, or at the limit it was attached under where
        that is sooner -- its own, or the bound mnemiq attached it with, as attaching it showed (`_source_limits`), so
        nothing is read on the source to find it --
        (`pg_projection.time_limit_statement`), sent through `postgres_execute` on the call's own connection; and give
        the source's own limit back after (`TIME_LIMIT_RESTORED`), so nothing else the call sends runs under the
        bound. A read held on the source by a lock, which DuckDB's interrupt does not end, as it does not end a scan,
        so ends at the bound. The bound is what is left when it is sent; where the statement setting it
        took longer than `_BOUND_SENT_WITHIN_S` to come back, it is sent once more with what is left then, so that
        time counts against the read's. Where the read fails, the bound goes with the call's transaction. Without a
        time limit, nothing is sent: the source's own limit bounds the read."""
        deadline = self._waiting.deadline
        if deadline is None:
            yield
            return
        own = self._limits.get(catalog)
        self._waiting.ahead()
        sent = self._sent_with.pop(catalog, None)
        if sent is None:
            sent = time.monotonic()
            self._cursor.execute(_postgres_execute(catalog,
                                                   pg_projection.time_limit_statement(_ms_left(deadline), own)))
        if time.monotonic() - sent > _BOUND_SENT_WITHIN_S:
            self._waiting.ahead()
            bound = pg_projection.time_limit_statement(_ms_left(deadline), own)  # from what is left now
            self._cursor.execute(_postgres_execute(catalog, bound))
        yield
        self.execute(_postgres_execute(catalog, pg_projection.TIME_LIMIT_RESTORED))

    def lock(self, catalog: str, statement: str) -> None:
        """Send `catalog`'s source `statement`, which takes the call's locks (`pg_locks`), in one string with the bound
        on it, what is left of the call's time; the bound stays in force for the read of the check's that follows, and
        `bounded` then sends none before it."""
        self._waiting.ahead()
        deadline = self._waiting.deadline
        if deadline is not None:
            bound = pg_projection.time_limit_statement(_ms_left(deadline), self._limits.get(catalog))
            statement = f"{bound}; {statement}"
        sent = time.monotonic()
        self._cursor.execute(_postgres_execute(catalog, statement))
        if deadline is not None:
            self._sent_with[catalog] = sent

    def end_with_the_call(self, catalog: str) -> None:
        """Have `catalog`'s source end each later statement of the call's transaction on it once it has run what is now
        left of the call's time; nothing without a time limit."""
        deadline = self._waiting.deadline
        if deadline is not None:
            self.execute(_postgres_execute(catalog, pg_projection.time_limit_statement(
                _ms_left(deadline), self._limits.get(catalog))))


def _ms_left(deadline: float) -> int:
    """What is left of a call's time until `deadline` (`time.monotonic()`), in whole milliseconds rounded up, at least
    one."""
    return max(1, math.ceil((deadline - time.monotonic()) * 1000))


# How DuckDB says that a function or a type it does not know is one of an extension's that is not loaded.
_OF_AN_EXTENSION = re.compile(r"is not in the catalog, but it exists in the (\w+) extension")


def _send(cursor, sql: str, checked: bool, before_send: Callable[[], None] | None, deadline: float | None = None,
          lock: _CatalogueLock | None = None, wait_s: float = _ADMISSION_WAIT_S, waited: list[float] | None = None,
          limits: dict[str, int | None] | None = None, locks: _Locks | None = None, targets: Sequence[str] = ()):
    """Send `sql` on `cursor`, `before_send` run right before; where `checked`, each statement of it as DuckDB's
    parser splits it is checked first (`check_projections`), and sent before the next is checked, so each is planned
    as it will run, after those before it, and each statement of the check and each of `sql` is sent only while the
    call's time, which runs out at `deadline`, has not, and while `before_send`'s `peek`, where it has one, does not
    withhold it -- read before each statement of the check, recording nothing, as `before_send` itself is read once,
    right before the statement. The statements are checked and sent holding the catalogue lock of the call's database,
    `lock` (`_CatalogueLock`), shared where each one's type reads or writes rows (`_SHARED_TYPES`) and exclusive
    otherwise, from the first one's check until DuckDB's `execute` of the last returns -- one hold, so that no wait for
    it comes once a statement of the string holds anything on a source --, waiting for it no longer than `deadline`, or,
    without one, `wait_s` in all, each wait added to `waited` (`_Waiting`). Each of the check's reads of a source's
    catalogue is bounded on it by what is left of the call's time, capped by the catalog's statement timeout in
    `limits` (`_Bounded`). A check that cannot reach the source raises `SourceNotReached`, or, for a read that was sent
    once and gave way, `SourceStoppedAnswering`.

    `locks` are the call's locks on what its statements read (`_Locks`), taken as each is checked and held until the
    call ends; a check made without a call's transaction to hold them in takes none. Where they have the call begin
    again, its statement not sent, the statement is checked from its start, the catalogue lock given up in between.

    A table a statement writes is locked and compared, in the catalogs `targets`, only where it is the call's one
    statement: where a source it reads no column of does not answer about it (`_TargetUnread`), the call begins again,
    which it may not once a statement before it was sent, with what is left of its time and without that source: each
    that does not answer loses its own comparison and no other, and with none left the statement is sent as one that is
    not compared."""
    if not checked:
        if before_send is not None:
            before_send()
        _within(deadline)
        return cursor.execute(sql)
    statements = cursor.extract_statements(sql)
    if any(statement.type == duckdb.StatementType.TRANSACTION for statement in statements):
        raise _not_read(ENDS_THE_CALLS)
    targets = targets if len(statements) == 1 else ()
    peek = getattr(before_send, "peek", None)
    lock = _CatalogueLock() if lock is None else lock
    waited = [0.0] if waited is None else waited
    exclusive = any(statement.type not in _SHARED_TYPES for statement in statements)
    result, sent, again = None, 0, locks is not None and locks.gave_way
    if locks is not None and statements:
        locks.statement(statements[0].type, later=False)
    while True:
        try:
            if again:  # before the hold is asked for, so that it is waited for with nothing held on a source
                locks.give_back()
            with _Hold(lock, _Waiting(deadline, peek, wait_s, waited), exclusive) as hold:
                if again:
                    locks.begin_again(hold, functools.partial(_read_anew, _Bounded(cursor, deadline, peek, limits),
                                                              statements[0], hold, targets, locks))
                    hold.checked()
                for i, statement in enumerate(statements):
                    if locks is not None and i > 0:
                        locks.statement(statement.type, later=True)
                    _checked(cursor, statement, hold, deadline, peek, limits, locks, targets)
                    if i == 0 and before_send is not None:
                        before_send()
                    _within(deadline)
                    sent += 1
                    # One statement: sent as the caller wrote it, which is that statement.
                    result = cursor.execute(sql if len(statements) == 1 else statement.query)
                    if hold.exclusive:  # and the next of the string is checked in the same hold
                        lock.changed()
            break
        except _BeginAgain:
            again = True
        except _TargetUnread as unread:
            # Told each time: a role that may not read what the check asks never answers, and nothing else shows it.
            logger.warning("the source of catalog %r did not say what its columns' types are (%s): a write that reads none "
                           "of them goes on without the check of those it writes there", unread.args[0],
                           "its statement timeout ended it" if _ended_by_statement_timeout(unread.__cause__)
                           else "it refused, or its answer was not read")
            targets, again = [catalog for catalog in targets if catalog != unread.args[0]], True
            locks.start_over()
        except duckdb.Error as exc:
            # Of the check's plan, or of an EXPLAIN, which is how a statement is proved before it is sent (`prove`).
            missing = _OF_AN_EXTENSION.search(str(exc)) if isinstance(exc, duckdb.CatalogException) else None
            if missing is not None:
                raise _not_read(
                    f"it calls a function or casts to a type of DuckDB's extension {missing[1]}, and mnemiq "
                    "loads no extension for a statement: write it without one. A PostgreSQL column of a type DuckDB has none of "
                    "its own for is read as the text PostgreSQL casts it to, an inet's with its netmask ('10.0.0.1/32'): compare it "
                    "with that text, with no cast") from None
            held_up = None if sent or locks is None else locks.ran_out(exc)
            if held_up is None:
                raise
            raise held_up from exc
    if result is None:  # nothing to check: DuckDB answers an empty statement as it does
        if before_send is not None:
            before_send()
        result = cursor.execute(sql)
    return result


@contextmanager
def _reaching_the_source(locks: _Locks | None) -> Iterator[None]:
    """A check of a statement not sent yet, on a source that may refuse the connection it takes: the statement was then not
    sent, or, of a read that gave way to a change, not again (`_Locks.lost`)."""
    try:
        yield
    except duckdb.IOException as exc:
        if _CONNECT_REFUSED not in str(exc):
            raise
        if locks is not None and locks.gave_way:  # its read was sent once, and gave way
            raise locks.lost(f": {exc}") from exc
        raise SourceNotReached(f"the call could not reach the source to check its statement, so the statement was "
                               f"not sent: {exc}") from exc


def _read_anew(cursor: _Bounded, statement, hold: _Hold, targets: Sequence[str], locks: _Locks) -> None:
    """Check `statement` with no lock taken on a source, `hold` held alone since DuckDB was told to read its record again:
    DuckDB makes the new one for this check's plan, and is told so again where two are needed to show how it records a
    type (`check_projections`), each from what this call's transaction sees of the source. Nothing is decided here but
    what that shows (`_CatalogueLock.as_new`): the statement is checked under its locks next, and what would refuse it here
    does so there. What ends a call as its check asks a source something ends it here too: its time running out, a cancel,
    the source not answering (`_as_the_calls`)."""
    try:
        with _reaching_the_source(locks):
            locks.ready(cursor, statement.query)
            locks.views(cursor, statement.query)
            check_projections(cursor, statement, hold, targets, after=locks)
    except duckdb.Error:
        with suppress(duckdb.PermissionException), _as_the_calls("what the statement reads"):
            raise


def _checked(cursor, statement, hold: _Hold, deadline: float | None, peek: Callable[[], bool] | None,
             limits: dict[str, int | None] | None, locks: _Locks | None, targets: Sequence[str] = ()) -> None:
    """Check `statement`, the next to be sent of a call's string, holding the catalogue lock by `hold`: from its start
    again where it is held exclusive only then, or a table it reads is to be locked first (`_CheckAgain`)."""
    while True:
        bounded = _Bounded(cursor, deadline, peek, limits, locks)
        try:
            with _reaching_the_source(locks):
                if locks is not None:
                    locks.ready(bounded, statement.query)
                    locks.views(bounded, statement.query)
                check_projections(bounded, statement, hold, targets)
                hold.checked()
            break
        except _CheckAgain:
            continue
    if locks is not None:
        locks.sending(bounded, statement.type)


def _interrupt(cursor) -> None:
    """The timer's target: interrupt the statement on the call's own cursor. A timer that fires as the call ends can
    find the cursor already closed, with nothing left on it to interrupt."""
    try:
        cursor.interrupt()
    except duckdb.ConnectionException:
        pass


@contextmanager
def admitted_cursor(con, setup: Sequence[str], admission, timeout_s: float | None = None,
                    waiting: _Waiting | None = None) -> Iterator[duckdb.DuckDBPyConnection]:
    """A call's cursor of `con` (`statement_cursor`, `setup` run on it first) once `admission` lets the call in, within
    `timeout_s` or, without one, the statement limit; a transaction of its own where a pooled source is attached. Every
    error the call raises, its setup's and its caller's statements' included, leaves through `source_faults`, with no
    connection string in it.

    The setup -- a `USE` of the source's catalog: a single source's on every call, a federation's of each catalog a
    write reads as it is sent (`FederatedAdapter.execute_write`) -- is where a call on an attached Postgres source takes
    its connection, before any statement of its caller is sent. A setup that cannot reach the source (a connect refused,
    the server's connections used up among other causes) raises `SourceNotReached`, so a write is answered as not
    sent and may be sent again, never as refused by the source.

    Where DuckDB has no record of a source yet, the setup has it make one, and the call's transaction sees that source
    from then on as it was at that moment: the check would compare the types of before a migration that comes after, and
    find them alike. So a call whose setup may do so, as it begins (`_CatalogueLock.set_up`), rolls its transaction back
    once it is set up, begins another and is set up in that: DuckDB, which keeps the record, reads nothing of a source for
    it, and what the call then sees of one is no older than the check of its first statement. So `setup` must be one that
    can be run again, and it may take its time twice within the call's limit.

    The call holds the database's catalogue lock shared (`_CatalogueLock`), as its setup or any statement of it can be
    the one DuckDB reads the source's catalogue for: throughout, waiting for it no longer than the statement limit; or,
    where the caller gives how long it may wait (`waiting`), through the setup alone, each of its statements then sent
    holding it, and waiting for it, as `_send` has them."""
    hold = _Hold(_catalogue_lock(con), waiting or _Waiting(None, None, getattr(admission, "wait_s", _ADMISSION_WAIT_S)),
                 exclusive=False)
    set_up = _catalogue_lock(con).set_up
    with (source_faults(con), admission.admitted(timeout_s),
          statement_cursor(con, transaction=admission.pooled) as cursor, hold):
        try:
            again = admission.pooled and not set_up.issuperset(setup)  # before the setup: another call may end one like it
            for statement in setup:
                cursor.execute(statement)
            if again:
                with suppress(duckdb.Error):  # one its source has ended is gone; were one left, the BEGIN fails
                    cursor.execute("ROLLBACK")
                for statement in ("BEGIN", *setup):
                    cursor.execute(statement)
                set_up.update(setup)
        except duckdb.Error as exc:
            if unavailable_fault(exc):
                # The source's own words name it and say why. Made in the raise, held by no local a traceback keeps:
                # `source_faults` withholds the connection string from the error and its cause, not from a string.
                raise SourceNotReached(f"the call could not reach the source, so none of its statements was sent: "
                                       f"{exc}") from exc
            raise
        if waiting is not None:
            hold.give()
        yield cursor


def _bounded(con, setup: Sequence[str], sql: str, timeout_s: float | None, fetch, admission,
             before_send: Callable[[], None] | None = None, *, checked: bool = False, targets: Sequence[str] = ()):
    """The call: let in by `admission`, then on a cursor of its own, the statement interrupted when what is left of
    `timeout_s` runs out -- one limit for the wait to be let in, the setup and the run, so a call that waited most of it
    has the rest to run, not its whole limit again. One that has no time left when its statement would start is
    answered as no connection in time, and so is one cut off at its limit after waiting at least half of it
    (`_WAITED_MOST`), to be let in and for its database's catalogue lock together (`_Waiting`): its statement had too
    little time to show anything about its cost. A fault anywhere in the call,
    the setup's included, is read as one: the source's statement timeout as the interrupt it is, a cancel as the
    cancel; and a cut-off at the call's own limit, by its timer or by the source's statement timeout, after it waited
    at least half of it is answered as no connection in time either way. Where `checked`, each statement is checked
    within the same limit before it is sent (`_send`), the tables it reads, and one it writes in the catalogs `targets`,
    locked until the call ends (`_Locks`), a wait for one of them counted as those are. A read that gives way to a change,
    which waits for the call while a part of the read waits behind it, is sent once more within that limit too,
    `before_send` run before it again (`_Locks`, `read_alone`)."""
    started = time.monotonic()
    waited, lock_waited = 0.0, [0.0]
    waiting = _Waiting(None if timeout_s is None else started + timeout_s, getattr(before_send, "peek", None),
                       getattr(admission, "wait_s", _ADMISSION_WAIT_S),
                       lock_waited if timeout_s is None else None)  # with a limit, counted in `waited`
    try:
        with admitted_cursor(con, setup, admission, timeout_s, waiting) as cursor:
            timer = None
            if timeout_s is not None:
                waited = time.monotonic() - started
                left = timeout_s - waited
                if left <= 0:
                    raise NoConnectionInTime(f"no time was left of {timeout_s:g}s once a connection came free")
                timer = threading.Timer(left, _interrupt, args=(cursor,))
                timer.start()
            try:
                # `before_send` after the wait to be let in, the setup and the check, the last thing before the
                # statement is sent: raising there sends nothing, and a transaction the call began is rolled back
                # before its cursor closes (`statement_cursor`).
                deadline = None if timeout_s is None else started + timeout_s
                wait_s = getattr(admission, "wait_s", _ADMISSION_WAIT_S)
                lock = _catalogue_lock(con) if checked else None
                limits = _source_limits(con) if checked else None
                locks = None
                if checked and admission.pooled:
                    waiting = _Waiting(deadline, getattr(before_send, "peek", None), wait_s, lock_waited,
                                       getattr(admission, "limited", True))
                    locks = _Locks(con, cursor, setup, lock, waiting)
                    checked = admission is not IN_ONE_TRANSACTION or not locks.files_alone(cursor, sql)
                while True:
                    try:
                        answer = fetch(_send(cursor, sql, checked, before_send, deadline, lock, wait_s, lock_waited,
                                             limits, locks, targets))
                        if locks is None or locks.read_whole(_Bounded(cursor, deadline, None, limits)):
                            if locks is not None:
                                locks.leave_nothing_to_the_commit(_Bounded(cursor, deadline, None, limits))
                            return answer
                        if not locks.may_read_again:
                            raise SourceStoppedAnswering("a table the statement read was being rewritten on the source "
                                                         "while it ran; its transaction was rolled back, so nothing it "
                                                         "wrote was applied")
                    except duckdb.Error as exc:
                        if locks is None or not locks.gives_way(exc):
                            raise
                    locks.read_alone()
            except duckdb.IOException as exc:
                # A connection a statement's scan asked for, refused: the statement failed whole and the call's
                # transaction is rolled back, so nothing it wrote in it is applied (measured, a write failing
                # part-way left no row in SQLite or PostgreSQL). The statement had been sent, though: what it set off
                # outside its transaction may have happened.
                if _CONNECT_REFUSED not in str(exc):
                    raise
                raise SourceStoppedAnswering(f"the source stopped answering while the call's statement ran, so the "
                                             f"statement did not complete: {exc}") from exc
            except duckdb.InterruptException as exc:
                # Only the call's own timer interrupts its cursor.
                if timeout_s is not None and waited + lock_waited[0] >= _WAITED_MOST * timeout_s:
                    raise NoConnectionInTime(
                        f"the call waited {waited + lock_waited[0]:.2f}s of its {timeout_s:g}s for a connection, for "
                        "other calls on the source and for its tables there, and the rest was too little to run its "
                        "statement") from exc
                raise
            finally:
                if timer is not None:
                    timer.cancel()
    except Exception as exc:
        if timeout_s is not None and _ended_by_statement_timeout(exc):
            # At the call's own limit only: a source's own limit that came sooner ended a statement too slow for it.
            if (waited + lock_waited[0] >= _WAITED_MOST * timeout_s
                    and time.monotonic() >= started + timeout_s - _AT_THE_LIMIT_S):
                raise NoConnectionInTime(
                    f"the call waited {waited + lock_waited[0]:.2f}s of its {timeout_s:g}s for a connection, for "
                    "other calls on the source and for its tables there, and the source ended it at its time limit: "
                    "the rest was too little to run its statement") from exc
            raise duckdb.InterruptException(
                f"query timed out after {timeout_s}s: the source ended it at its statement "
                "timeout") from exc
        if _cancelled_by_request(exc):
            raise QueryCancelled(f"the source cancelled the query: {exc}") from exc
        raise


class DuckDBAdapter:
    """DuckDB as the universal executor: ATTACH a source and read it via DuckDB's scanner.

    The engine's plan is written in duckdb and executed here, so DuckDB-native functions
    (YEAR, EXTRACT, LISTAGG) always work -- regardless of what the underlying source is.
    Build one via a factory: DuckDBAdapter.postgres(dsn) or DuckDBAdapter.sqlite(path).
    """

    dialect = "duckdb"

    # The statements that set this adapter's own connection state, which DuckDB keeps per connection
    # rather than for the database: run once on `_con`, and again on each call's cursor
    # (`statement_cursor`). Empty for an adapter given a connection rather than building one, since
    # nothing was run on that connection either.
    _connection_state: tuple[str, ...] = ()
    # Who may run at once (`Admission`): `pg_pool_max` calls on an attached Postgres source; any number otherwise.
    _admission = UNBOUNDED
    # Whether each statement is checked before it is sent: on an attached Postgres source, its projected columns with it
    # (`check_projections`); on a SQLite file, the views it reads (`_Locks.files_alone`).
    _checked = False
    # What a DuckDB file keeps besides its plain tables: not listed, and no statement that uses it is sent. None for any
    # other source, and for a file the operator trusts (`trust_views`), which is read whole and by DuckDB's own means.
    _plain: PlainTables | None = None
    # The last statement that may have given a file that is not trusted a view or a macro, None before the first.
    _changed: object | None = None

    def __init__(
        self,
        *,
        attach_target: str,
        attach_type: str,
        extension: str,
        catalog: str,
        table_schema: str,
        fk_via_postgres: bool,
        read_only: bool = True,
        local_only: bool = False,
        statement_timeout_s: float | None = None,
        pg_pool_max: int | None = None,
        trust_views: bool = False,
    ) -> None:
        attach_type = attach_type_allowed(attach_type)  # first: an ATTACH type mnemiq does not use opens nothing
        if attach_type == "DUCKDB" and table_schema.casefold() == KEYS_SCHEMA:
            # Refused before the file is opened: every reader of the source's tables reads the configured schema, so
            # naming this one would enrich the copy's declared keys, source and state as tables of the source.
            raise ReservedSchema(
                f"schema {table_schema!r} of a DuckDB file holds mnemiq's own records of a copy (its declared keys, "
                "source and state), not tables to enrich; name the schema that holds the tables, usually main")
        self._catalog = catalog
        self._table_schema = table_schema
        self._fk_via_postgres = fk_via_postgres
        self._attach_type = attach_type
        self._read_only = read_only
        self._con = connect_duckdb(local_only=local_only)
        try:
            # A DuckDB file needs no extension: the engine already speaks its own format. INSTALLing a
            # nonexistent "duckdb" extension would fail, so the empty string means "nothing to load".
            if extension:
                load_extension(self._con, extension, local_only=local_only)
            # READ_ONLY unless a write is explicitly enabled -- the backstop under the write path.
            clause = f"(TYPE {attach_type}, READ_ONLY)" if read_only else f"(TYPE {attach_type})"
            if self._attach_type == "POSTGRES":
                slots = pg_pool_max_for(self._con, pg_pool_max)
                attach_postgres(self._con, attach_target, catalog, clause, statement_timeout_s, slots)
                self._admission = Admission(slots, statement_timeout_s)
                self._checked = True
            else:
                if attach_type == "SQLITE":
                    keep_functions(self._con)
                    self._admission, self._checked = IN_ONE_TRANSACTION, True
                self._con.execute(f"ATTACH {attach_literal(attach_target)} AS {catalog} {clause}")
            own_wait = own_lock_waits(self._con, [catalog])
            self._connection_state = (*own_wait, f"USE {catalog}.{table_schema}")
            with source_faults(self._con, clear_frames=True):  # a USE of a Postgres catalog can be the statement that connects
                if own_wait:  # one transaction: what the first statement sets holds for the second
                    self._con.execute("BEGIN")
                for statement in self._connection_state:
                    self._con.execute(statement)
                if own_wait:
                    self._con.execute("COMMIT")
            kept_out = attach_type == "DUCKDB" and trust_views is not True  # no other value is trust
            if self._checked or kept_out:
                external_access_off(self._con)
            if kept_out:
                self._read_what_is_kept()
            lock_configuration(self._con, local_only=local_only)
        except BaseException:
            # Closed here: a source attached before a later step failed would stay attached while the failure is held.
            self._con.close()
            raise

    def _kept(self) -> PlainTables | None:
        """`_plain`, read again first where a statement sent since may have changed what the file keeps."""
        while (kept := self._plain) is not None and kept.after is not self._changed:
            self._read_what_is_kept()
        return kept

    def _read_what_is_kept(self) -> None:
        """Reads what a DuckDB file that is not trusted keeps, and names to the operator's log what its listings leave out."""
        with self._catalogue_cursor() as cursor:  # `_changed` is taken before the reading: what ends during it is after it
            self._plain = PlainTables(cursor, self._catalog, self._table_schema, self._changed)
        if names := self._plain.named:
            more = f" and {len(names) - _NAMED_AT_MOST} more" if len(names) > _NAMED_AT_MOST else ""
            logger.warning("DuckDB file %r keeps views or macros. mnemiq does not read them, nor a table that may call one "
                           "of them, by a default, a check, a generated column or an index; \"trust_views\": true in the "
                           "file's entry of the manifest has all of them read. Left out: %s%s", self._catalog,
                           ", ".join(names[:_NAMED_AT_MOST]), more)

    @property
    def why_not_reported(self) -> str:
        """What to add where a table the operator named is not reported: what is left out of a DuckDB file not trusted."""
        return ("; a view of a DuckDB file, and a table that may call a macro of it, are reported only where its entry sets "
                "\"trust_views\": true"
                if (kept := self._kept()) is not None and kept.left_out else "")

    @contextmanager
    def _cursor(self) -> Iterator[duckdb.DuckDBPyConnection]:
        """A cursor of `_con` for one call, set up as `_con` is (`statement_cursor`), once the
        adapter's `Admission` lets the call in. Every read and statement of this adapter runs on
        one."""
        with admitted_cursor(self._con, self._connection_state, self._admission) as cursor:
            yield cursor

    @contextmanager
    def _catalogue_cursor(self) -> Iterator[duckdb.DuckDBPyConnection]:
        """A cursor of `_con` for a reading of DuckDB's own catalogue: `_cursor`'s, its search path then reset, so the
        reading runs outside the source's schema (`OUTSIDE_THE_SOURCE`). The setup before that is what connects to the
        source, so a PostgreSQL server that cannot be reached raises `SourceNotReached` here too (`admitted_cursor`)."""
        with admitted_cursor(self._con, (*self._connection_state, OUTSIDE_THE_SOURCE), self._admission) as cursor:
            yield cursor

    @classmethod
    def postgres(cls, dsn: str, schema: str = "src", read_only: bool = True, *,
                 local_only: bool = False,
                 statement_timeout_s: float | None = None,
                 pg_pool_max: int | None = None) -> "DuckDBAdapter":
        return cls(attach_target=dsn, attach_type="POSTGRES", extension="postgres",
                   catalog=schema, table_schema="public", fk_via_postgres=True, read_only=read_only,
                   local_only=local_only, statement_timeout_s=statement_timeout_s, pg_pool_max=pg_pool_max)

    @classmethod
    def duckdb(cls, path: str, schema: str = "d", read_only: bool = True, *,
               local_only: bool = False, trust_views: bool = False) -> "DuckDBAdapter":
        """A DuckDB file as the source.

        The class calls itself the universal executor and could attach Postgres and SQLite and not
        DuckDB, so a warehouse that IS DuckDB had no adapter at all. `main` is DuckDB's default
        schema, and no extension is needed to read its own format.
        """
        return cls(attach_target=path, attach_type="DUCKDB", extension="",
                   catalog=schema, table_schema="main", fk_via_postgres=False,
                   read_only=read_only, local_only=local_only, trust_views=trust_views)

    @classmethod
    def sqlite(cls, path: str, schema: str = "s", read_only: bool = True, *,
               local_only: bool = False) -> "DuckDBAdapter":
        return cls(attach_target=path, attach_type="SQLITE", extension="sqlite",
                   catalog=schema, table_schema="main", fk_via_postgres=False, read_only=read_only,
                   local_only=local_only)

    def close(self) -> None:
        """Closes its DuckDB connection, and with it the source it attached: a runtime whose build failed after this
        adapter opened closes it (`runtime.build_runtime`), as does a sweep or an eval done with it."""
        self._con.close()

    def introspect(self) -> list[str]:
        # Catalog and schema matched without regard to case, as DuckDB resolves identifiers, and by
        # parameter: configured as `MAIN` while DuckDB reports `main`, a case-sensitive predicate
        # returned nothing, so the live-column inventory was empty and a guarded word read a column
        # unchecked (M225, Codex's seventh review).
        with self._catalogue_cursor() as cur:
            rows = cur.execute(
                f"SELECT table_name FROM {RELATIONS} WHERE {_IN_SCHEMA}", [self._catalog, self._table_schema],
            ).fetchall()
        return [r[0] for r in rows if not self._leaves_out(r[0])]

    def list_columns(self) -> list[tuple[str, str, str]]:
        with self._catalogue_cursor() as cur:
            rows = cur.execute(
                f"SELECT table_name, column_name, data_type FROM {COLUMNS} WHERE {_IN_SCHEMA} "
                "ORDER BY table_name, column_index",
                [self._catalog, self._table_schema],
            ).fetchall()
        return [(r[0], r[1], r[2]) for r in rows if not self._leaves_out(r[0])]

    def table_columns(self, name: str) -> list[tuple[str, str, str]]:
        """The rows `list_columns` holds for each table whose name equals `name` without regard to case, in its order:
        one table's columns read where the caller needs no other's (the columns an INSERT writing every column of a
        table writes, `guard.live_written_columns`), which makes the exact match itself. The name is a predicate of
        the query, so the source returns only those rows."""
        with self._catalogue_cursor() as cur:
            rows = cur.execute(
                f"SELECT table_name, column_name, data_type FROM {COLUMNS} WHERE {_IN_SCHEMA} "
                "AND system.main.lower(table_name) = system.main.lower(?) ORDER BY table_name, column_index",
                [self._catalog, self._table_schema, name],
            ).fetchall()
        return [(r[0], r[1], r[2]) for r in rows if not self._leaves_out(r[0])]

    def comments(self, tables: Sequence[str]) -> tuple[dict[str, str], dict[tuple[str, str], str]]:
        """The tables' comments and their columns', from DuckDB's own catalogue, for a DuckDB file: the shape
        `OracleAdapter.comments` reads, so a store built on a DuckDB copy of an Oracle schema keeps the comments the copy
        wrote as `COMMENT ON`. An empty comment is absent.

        Only a DuckDB file is asked. Every other kind this class attaches answers `({}, {})`: DuckDB's scanner reports
        no comment for an attached SQLite or Postgres table, so an empty answer is the truth there, not a failed read.
        Catalog and schema are matched without regard to case and by parameter, as `introspect` matches them; the
        tables exactly, since they are the names `introspect` reported."""
        if self._attach_type != "DUCKDB":
            return {}, {}
        names = list(dict.fromkeys(tables))
        if not names:
            return {}, {}
        scope = [self._catalog, self._table_schema, names]
        with self._catalogue_cursor() as cur:
            table_comments = {table: text for table, text in cur.execute(
                f"SELECT table_name, comment FROM system.main.duckdb_tables() WHERE {_IN_SCHEMA} "
                "AND system.main.list_contains(?, table_name) AND comment IS NOT NULL AND comment <> '' "
                "ORDER BY table_name", scope).fetchall()}
            column_comments = {(table, column): text for table, column, text in cur.execute(
                f"SELECT table_name, column_name, comment FROM system.main.duckdb_columns() WHERE {_IN_SCHEMA} "
                "AND system.main.list_contains(?, table_name) AND comment IS NOT NULL AND comment <> '' "
                "ORDER BY table_name, column_index", scope).fetchall()}
        return table_comments, column_comments

    def foreign_keys(self) -> list[tuple[str, str, str, str, str]]:
        """Declared FKs: (from_table, from_col, to_table, to_col, constraint_id), one row for each
        column pair of a key, each source column with the target column at its own position.

        A Postgres source is read by the statement the Superset catalogue reads keys with
        (`DECLARED_KEYS`), run whole in Postgres through `postgres_query`, in this adapter's own
        schema, by the name Postgres stores it under (`_stored_schema`): only keys declared there
        whose target is there too, never a partition's copy of one. A DuckDB file is read from its
        `mnemiq.declared_keys` table when it holds one (`_declared_keys_table`), and reports none
        when it does not. A SQLite source, whose keys DuckDB's scanner does not expose, returns [].
        A read that fails returns [] as well, and enrichment infers relationships from the data
        instead; it logs a WARNING naming the exception's type, never its text, which can carry
        the DSN, or saying why the schema could not be resolved.
        """
        if not self._fk_via_postgres:
            return self._declared_keys_table() if self._attach_type == "DUCKDB" else []
        try:
            with self._cursor() as cur:
                schema = self._stored_schema(cur)
                rows = cur.execute(
                    "SELECT from_table, from_column, to_table, to_column, constraint_name FROM "
                    f"{_postgres_query(self._catalog, DECLARED_KEYS.whole(schema))} "
                    f"ORDER BY {_DECLARED_KEYS_ORDER}"
                ).fetchall()
        except Exception as exc:  # noqa: BLE001 -- any failure: enrichment falls back to inference
            why = str(exc) if isinstance(exc, _SchemaUnresolved) else type(exc).__name__
            logger.warning("the declared foreign keys of Postgres schema %r could not be read (%s); "
                           "relationships will be inferred from the data instead",
                           self._table_schema, why)
            return []
        return [(r[0], r[1], r[2], r[3], r[4]) for r in rows]

    def copy_state(self) -> str | None:
        """What a DuckDB file made by `scripts/copy_oracle_to_duckdb.py` records of that copy: `complete`, or `copying`
        when a copy stopped before its tables, comments and keys were all published (an interrupted `--replace` leaves
        new tables beside old keys). None for a file with no such record, as any DuckDB file the copy did not make, and
        for every other kind this class attaches."""
        if self._attach_type != "DUCKDB":
            return None
        with self._catalogue_cursor() as cur:
            found = cur.execute(
                f"SELECT database_name FROM {RELATIONS} WHERE {_IN_CATALOG} AND schema_name = ? AND table_name = ?",
                [self._catalog, KEYS_SCHEMA, COPY_STATE_TABLE]).fetchall()
        if not found or self._leaves_out(COPY_STATE_TABLE, KEYS_SCHEMA):
            return None
        with self._cursor() as cur:  # the source's own rows, read with it in use, as a statement reads them
            row = cur.execute(
                f"SELECT state FROM {_quoted(found[0][0])}.{KEYS_SCHEMA}.{COPY_STATE_TABLE}").fetchone()
        return row[0] if row else None

    def copied_from(self) -> tuple[str, str, str | None] | None:
        """The Oracle source a DuckDB file made by `scripts/copy_oracle_to_duckdb.py` records it is a copy of: the target, the
        owner of its tables, and the pluggable database that target reached. None for any other file or kind, and for a file
        that records more than one."""
        if self._attach_type != "DUCKDB":
            return None
        with self._catalogue_cursor() as cur:
            columns = cur.execute(
                f"SELECT database_name, column_name FROM {COLUMNS} WHERE {_IN_CATALOG} AND schema_name = ? AND table_name = ?",
                [self._catalog, KEYS_SCHEMA, COPY_SOURCE_TABLE]).fetchall()
        named = {name for _catalog, name in columns}
        if not {"target", "owner"} <= named or self._leaves_out(COPY_SOURCE_TABLE, KEYS_SCHEMA):
            return None
        with self._cursor() as cur:  # the source's own rows, read with it in use, as a statement reads them
            rows = cur.execute(f"SELECT target, owner, {'con_name' if 'con_name' in named else 'NULL'} "
                               f"FROM {_quoted(columns[0][0])}.{KEYS_SCHEMA}.{COPY_SOURCE_TABLE}").fetchall()
        return tuple(rows[0]) if len(rows) == 1 else None

    def database_name(self, catalog: str | None = None) -> str | None:
        """What the PostgreSQL database this attaches calls itself, whatever its connection string says; None for a file."""
        if self._attach_type != "POSTGRES":
            return None
        with self._cursor() as cur:
            return postgres_database_name(cur, self._catalog)

    def _declared_keys_table(self) -> list[tuple[str, str, str, str, str]]:
        """A DuckDB file's declared keys, from the table `scripts/copy_oracle_to_duckdb.py` writes them to.

        DuckDB enforces no key a copy could carry over without refusing an orphan row, so the copy records Oracle's
        declared keys as rows in `mnemiq.declared_keys` (`KEYS_SCHEMA`, `KEYS_TABLE`). It lives outside `main` so that
        `introspect` and `list_columns`, which read only the configured schema, never enrich it as a table. Read only
        when DuckDB's catalogue holds it in this file's catalog; a file without one reports no keys. Ordered by
        `from_table, constraint_name, position`, `position` being the pair's place in its key
        (`ALL_CONS_COLUMNS.position`), so a composite key's pairs come out in the order it declares them, the order
        `OracleAdapter.foreign_keys` reads: sorted by column name instead, a key on (Z, A) became (A, Z), and the
        relationship's id differed from a run on Oracle."""
        with self._catalogue_cursor() as cur:
            found = cur.execute(
                f"SELECT database_name FROM {RELATIONS} WHERE {_IN_CATALOG} AND schema_name = ? AND table_name = ?",
                [self._catalog, KEYS_SCHEMA, KEYS_TABLE]).fetchall()
        if not found or self._leaves_out(KEYS_TABLE, KEYS_SCHEMA):
            return []
        with self._cursor() as cur:  # the source's own rows, read with it in use, as a statement reads them
            try:
                rows = cur.execute(
                    "SELECT from_table, from_column, to_table, to_column, constraint_name "
                    f"FROM {_quoted(found[0][0])}.{KEYS_SCHEMA}.{KEYS_TABLE} "
                    "ORDER BY from_table, constraint_name, position").fetchall()
            except Exception as exc:  # noqa: BLE001 -- a malformed table: enrichment falls back to inference
                logger.warning("the declared foreign keys in %s.%s could not be read (%s); relationships will be "
                               "inferred from the data instead", KEYS_SCHEMA, KEYS_TABLE, type(exc).__name__)
                return []
        return [(r[0], r[1], r[2], r[3], r[4]) for r in rows]

    def _stored_schema(self, cur) -> str:
        """The configured schema's name as Postgres stores it, which the key statement compares
        exactly.

        The configured name is matched to the stored names without regard to case, so a source
        configured as `SALES` reads the keys of a stored `sales`. Where it matches no stored schema,
        or names two (`Sales` and `sales`), which one is meant is not settled: this raises, and no
        key is read, rather than one schema's keys given as another's. Read on `cur`, the key read's
        own cursor."""
        stored = [name for (name,) in cur.execute(
            f"SELECT nspname FROM {_postgres_query(self._catalog, _PG_SCHEMAS)} "
            "WHERE lower(nspname) = lower(?) ORDER BY nspname", [self._table_schema]).fetchall()]
        if not stored:
            raise _SchemaUnresolved("no schema is stored under that name, in any letter case")
        if len(stored) > 1:
            names = f"{', '.join(map(repr, stored[:-1]))} and {stored[-1]!r}"
            raise _SchemaUnresolved(f"schemas {names} {'both' if len(stored) == 2 else 'all'} "
                                    "match it without regard to case")
        return stored[0]

    @property
    def functions_cover_view_bodies(self) -> bool:
        """Whether `user_functions()` also answers for what a VIEW BODY here may call.

        For a DuckDB file it does: bodies are DuckDB views and run against this catalogue. For a
        Postgres attachment it does not -- measured, a Postgres view body calling a Postgres UDF
        runs server-side and returns its value, where DuckDB's binder never looked.

        Keyed on the ATTACH TYPE, and only `DUCKDB` grants it. It used to read
        `not self._fk_via_postgres`, which is a flag named for foreign-key discovery: SQLite got
        the licence (harmless only because SQLite stores no user functions, an argument nothing
        wrote down), and a future `mysql()` classmethod would naturally pass
        `fk_via_postgres=False` and silently certify server-side bodies calling MySQL stored
        functions. An allowlist of one, so a new attachment kind gets the conservative answer
        without anyone having to notice.

        A property rather than a field, so a test can read the real derivation off a bare
        instance. As a field the only way to check it without a live Postgres was to restate the
        derivation in the test, which passes whatever `__init__` does.
        """
        return self._attach_type == "DUCKDB"

    def user_functions(self) -> list[str]:
        """Function names this database defines itself, from `duckdb_functions()`.

        `internal` is the discriminator, and it is the whole reason this is answerable here:
        DuckDB marks its own 945 builtins `internal = true`, and anything a deployment adds --
        a macro, a table macro -- comes back false. Measured on a fresh connection: `count` and
        `median` are internal, a `CREATE MACRO` is not.

        That settles the question parsing cannot. sqlglot types `median` as a builtin before the
        source binds it, so a UDF wearing that name is invisible to the decider (M43's residual)
        and forces lineage to decline certification on every call (issue #5).

        Names only, unqualified, because both callers ask "is this name bound to something this
        source defines" and a schema-qualified call resolves through the search path anyway.
        Duplicates collapse: DuckDB lists one row per overload.

        DuckDB's catalogue is the right one even for a Postgres attachment, which is not
        obvious and was measured rather than assumed. Queries execute on `self._con`'s cursors, and
        DuckDB's binder resolves calls against its own catalogue: against a Postgres source
        holding `CREATE FUNCTION median(int) RETURNS int AS $$ SELECT 99 $$`, `SELECT median(1)`
        returned 1.0 from DuckDB's aggregate, and both `public.median(1)` and
        `src.public.median(1)` failed to bind. A Postgres UDF is simply not reachable from a
        generated query, so reporting DuckDB's non-internal names answers the question both
        callers ask. An earlier version raised here on the theory that this catalogue was the
        wrong one; it was throwing away a correct answer.

        What that does NOT cover is a Postgres VIEW BODY. Reading `src.public.v_med`, whose body
        calls that same function, returned 99 -- the function ran server-side, inside Postgres,
        where DuckDB's binder never looked. Lineage walking view bodies is asking a different
        question of a different catalogue, and wants `pg_proc`. Naming the gap here so the two
        do not get conflated.

        A failure RAISES, like `view_definitions`. Returning `[]` would tell the caller this
        source defines nothing, which is a different claim from being unable to look.
        """
        with self._catalogue_cursor() as cur:
            return duckdb_user_functions(cur)

    def reachable_user_functions(self) -> list[str]:
        """The subset of `user_functions()` a query can call WITHOUT qualifying it.

        `duckdb_functions()` carries `database_name` and `schema_name` and the first version of
        `user_functions` threw both away, which made every name look reachable. Measured on an
        attached file holding `CREATE MACRO other.median(x)`: `SELECT median(id) FROM claim`
        returned **1.5**, DuckDB's builtin, because `other` is not on the search path -- and the
        engine refused the whole source, `SELECT id FROM claim` included, on the theory that
        `median` was shadowed. One unrelated macro in one unused schema made a legitimate source
        answer nothing.

        Only the coarse rule wants this. `names` stays the full list, because a query MAY
        qualify -- `other.median(1)` returns 999 -- and the bare name read off the rendered text
        is what catches that.

        The search path, not `current_schema()`: DuckDB resolves an unqualified function against
        every entry, and reading only the current one would call an entry further down the path
        unreachable. `database.schema` and a bare `schema` are both accepted because the setting
        holds either.
        """
        with self._cursor() as cur:  # set up as `_con` is: its search path is the one read
            path = duckdb_search_path(cur)
            cur.execute(OUTSIDE_THE_SOURCE)
            return duckdb_reachable_user_functions(cur, path)

    def builtin_functions(self) -> list[str]:
        """The other half of `duckdb_functions()`: names this engine considers its own.

        Only ever used to intersect with `user_functions()`, and that intersection is the set of
        names a call can reach WITHOUT the query spelling them. Measured on an attached
        read-only DuckDB file holding `CREATE MACRO count_star() AS (SELECT ssn FROM secret)`:
        `SELECT count(*) FROM claim` returned the SSN. `count_star` is DuckDB's binder name for
        `COUNT(*)` and appears in no spelling of that query, in any dialect -- and it could only
        be reached because `count_star` is a builtin. A macro named `safe_helper` has no such
        route, which is why the intersection and not the mere presence of macros is the test.

        The same catalogue query as `user_functions`, so the two partitions are of one table and
        cannot disagree about what `internal` means. Two round trips rather than one because
        `user_functions` shipped first and its callers do not all want this; the window between
        them is the same staleness a single query already has against a source someone is
        editing.

        A failure RAISES, like its sibling, and `inventory_from` turns that into "builtins not
        known". Know what that costs before omitting this method: a source with any user
        function at all then has every read AND every write against it refused. It is the
        conservative reading and it is not a soft one.
        """
        with self._catalogue_cursor() as cur:
            return duckdb_builtin_functions(cur)

    def view_definitions(self) -> list[tuple[str, str, str]]:
        """(view, body, dialect) for every view in the source. A failure RAISES.

        It used to return `[]` on any failure, and that single choice defeated the whole
        availability signal above it: `enrichment/pipeline.py` wraps this call in a `try/except`
        precisely so a source that will not answer records `discover:views` as `failed`, and it
        could never fire because the exception was eaten here. The job said `done`, the snapshot
        carried an empty `views`, and `inventory_for` reported a COMPLETE inventory of nothing --
        so a granted view over a filtered table was absent from it, its base filter was narrowed
        away, and the read was approved unfiltered. `SQLiteAdapter.view_definitions` never
        swallowed, which is why the test pinning that contract stayed green.

        An empty list still means "this source reports no views" and is answered honestly by a
        query that succeeds with no rows. What it must never mean again is "nobody could ask".

        **DuckDB's `information_schema` cannot answer this for an attached Postgres**: it
        reports every view as `BASE TABLE`, so the obvious discovery path finds no views at all
        and the governance that depends on knowing one silently does nothing. Measured on
        Pagila -- 7 views, 0 reported. So a Postgres source is asked through `postgres_query`,
        exactly as declared FKs already are, and the body comes back as Postgres SQL.

        A native DuckDB file answers correctly from `duckdb_views()`. A SQLite source attached
        through DuckDB's scanner exposes neither, and returns [] -- the same posture as
        `foreign_keys`, and the reason `SQLiteAdapter` answers for itself. A DuckDB file that is not trusted
        reports none: its views are not read.
        """
        if self._plain is not None:
            return []
        if self._fk_via_postgres:  # the source is Postgres, reached through the attachment
            try:
                with self._cursor() as cur:
                    rows = cur.execute(f"SELECT * FROM {_postgres_query(self._catalog, _PG_VIEW_QUERY)}").fetchall()
            except Exception as exc:  # the caller records `discover:views` failed
                if unavailable_fault(exc):
                    # The source not answering -- a connect refused, no connection in time -- raised as every read
                    # raises it (`list_columns`), so the proof seam and the runner read it as unavailable, never as a
                    # failed read of its views.
                    raise
                raise RuntimeError(f"could not read view definitions from Postgres: {exc}") from exc
            return [(r[0], r[1], "postgres") for r in rows]
        try:
            with self._catalogue_cursor() as cur:
                rows = cur.execute(
                    "SELECT view_name, sql FROM system.main.duckdb_views() WHERE NOT internal "
                    "AND schema_name = ? ORDER BY view_name", [self._table_schema]
                ).fetchall()
        except Exception as exc:  # the caller records `discover:views` failed
            if unavailable_fault(exc):
                raise
            raise RuntimeError(f"could not read view definitions from DuckDB: {exc}") from exc
        return [(r[0], r[1], "duckdb") for r in rows]

    def target_facts(self, tables: Sequence[str]) -> dict[str, TargetFacts]:
        """What each of `tables`, named as this source's snapshot names them, is for a write through this adapter
        (`mnemiq.sql.write_targets`), read from the source when asked. A PostgreSQL source is read in its configured
        schema (`postgres_target_facts`); a table it does not report is absent. Only PostgreSQL is read: a SQLite
        source or a DuckDB file answers each table as an ordinary one with no rule, as every write to one was decided
        before this was asked. Raises where the source cannot be read."""
        names = list(dict.fromkeys(tables))
        if self._attach_type != "POSTGRES":
            return {name: TargetFacts(kind=TableKind.ORDINARY) for name in names}
        with self._cursor() as cur:
            return postgres_target_facts(cur, self._catalog, self._table_schema, names)

    def _leaves_out(self, name: str, schema: str | None = None) -> bool:
        """Whether `name`, of the configured schema where none is given, is not a plain table of a file not trusted."""
        return (kept := self._kept()) is not None and kept.leaves_out(schema or self._table_schema, name)

    @contextmanager
    def _outside_the_file(self, sql: str) -> Iterator[None]:
        """What `sql` needs besides the plain tables of a DuckDB file that is not trusted, raised as `OutsideTheSource`: a
        view or a macro of the file (`PlainTables`), before `sql` is sent; and what DuckDB then refuses for want of it, a
        file or an address (`external_access_off`) or a function of an extension a table's column calls. DuckDB's own words
        can name a path, so they go to the operator's log alone. A function `sql` itself calls is left as DuckDB says it,
        for a statement can be written without it. Where `sql` holds more than reads and writes of rows, which no decider lets
        through but a caller of the adapter itself may send, what the file keeps is read again before the next statement."""
        kept, changes = self._kept(), False
        try:
            if kept is not None:
                with statement_cursor(self._con) as cursor:
                    if (refused := kept.refusal(cursor, sql)) is not None:
                        raise refused
                    changes = not self._read_only and any(  # a MERGE by its name: DuckDB has the type from 1.4 on
                        each.type not in _SHARED_TYPES and each.type.name != "MERGE_INTO"
                        or each.type == duckdb.StatementType.EXPLAIN and _explains_by_running(each.query)
                        for each in cursor.extract_statements(sql))
            yield
        except (duckdb.PermissionException, duckdb.CatalogException) as exc:
            missing = _NAMED_IN_AN_EXTENSION.search(str(exc))
            tables = False
            if missing is not None:  # a function is named by a call of it: a table can give a column its name
                named = re.escape(missing[2]) + (r'"?\s*\(' if missing[1] else r"\b")
                tables = re.search(rf"\b{named}", sql, re.IGNORECASE) is None
            if self._plain is None or not (tables or isinstance(exc, duckdb.PermissionException)):
                raise
            logger.warning("a statement on DuckDB file %r needs what is outside the file: %s", self._catalog, exc)
            raise OutsideTheSource(OUTSIDE_THE_FILE) from exc
        finally:
            if changes:  # whether it failed or not: of two statements the first may stand
                self._changed = object()

    def execute(self, sql: str, timeout_s: float | None = None, *,
                before_send: Callable[[], None] | None = None) -> list[tuple]:
        with self._outside_the_file(sql):
            return execute_rows_bounded(self._con, sql, timeout_s, self._connection_state, self._admission, before_send,
                                        checked=self._checked, targets=(self._catalog,))

    def execute_arrow(self, sql: str, timeout_s: float | None = None, *,
                      before_send: Callable[[], None] | None = None) -> pa.Table:
        """Run a query and return Arrow, cancelling it if it overruns. A LIMIT bounds rows;
        only an interrupt bounds a query that never produces a first row -- and on a Postgres
        source only the server's statement timeout does (M152), so its cancellation is raised as
        the interrupt it is, and the runner's timed-out guidance reaches the model."""
        with self._outside_the_file(sql):
            return execute_bounded(self._con, sql, timeout_s, self._connection_state, self._admission, before_send,
                                   checked=self._checked, targets=(self._catalog,))

    def source_unavailable(self, exc: BaseException) -> bool:
        """The proof seam's question: did the source not answer, rather than answer no."""
        return unavailable_fault(exc)


class DuckDBPostgresAdapter(DuckDBAdapter):
    """Compat: Query a Postgres source through DuckDB's postgres extension (ATTACH).

    Preserved as a thin subclass so existing imports and call sites are unchanged.
    """

    def __init__(self, dsn: str, schema: str = "src", read_only: bool = True, *,
                 local_only: bool = False, statement_timeout_s: float | None = None) -> None:
        super().__init__(attach_target=dsn, attach_type="POSTGRES", extension="postgres",
                         catalog=schema, table_schema="public", fk_via_postgres=True,
                         read_only=read_only, local_only=local_only,
                         statement_timeout_s=statement_timeout_s)

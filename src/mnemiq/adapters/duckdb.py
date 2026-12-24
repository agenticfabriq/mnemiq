from __future__ import annotations

import logging
import math
import os
import re
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, nullcontext

import duckdb
import pyarrow as pa

from mnemiq.adapters.base import (STRICTNESS, NoConnectionInTime, QueryCancelled, QueryTimedOut, SourceNotReached,
                                  SourceStoppedAnswering, TableKind, TargetFacts)
from mnemiq.adapters.pg_keys import DECLARED_KEYS, EQ, pg_catalog_operator, schema_literal
from mnemiq.duckdb_extensions import connect_duckdb, load_extension, lock_configuration, statement_cursor
from mnemiq.redact import connection_strings_withheld, shown_as
from mnemiq.sql.quoting import identifier

logger = logging.getLogger(__name__)

# The tag of the dollar-quoted string a statement is given to `postgres_query` in.
_DOLLAR_TAG = "$q$"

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


def _quoted(name: str) -> str:
    """`name`, a catalog, schema or table name mnemiq did not write, as a DuckDB quoted identifier
    (`mnemiq.sql.quoting.identifier`): an embedded double quote doubled."""
    return identifier(name, "duckdb")


# Every schema name a Postgres database stores. The configured schema is matched against them on
# DuckDB's side, without regard to case, as `introspect` and `list_columns` match it.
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
# The source's own statement timeout, read once a bounded attachment is made (`_attach_postgres`).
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


def duckdb_user_functions(con) -> list[str]:
    """Function names a DuckDB connection defines itself, anywhere in any attached catalog.

    `internal` is the discriminator and the whole reason this is answerable: DuckDB marks its own
    945 builtins `internal = true`, and anything a deployment adds comes back false.

    Module-level because `FederatedAdapter` is a DuckDB connection too -- ATTACH per source into
    one connection -- and a second copy of these three queries is a second thing to keep true.
    """
    return [r[0] for r in con.execute(
        "SELECT DISTINCT lower(function_name) FROM duckdb_functions() WHERE NOT internal"
    ).fetchall()]


def duckdb_builtin_functions(con) -> list[str]:
    """The other half of the same catalogue, split on the same flag."""
    return [r[0] for r in con.execute(
        "SELECT DISTINCT lower(function_name) FROM duckdb_functions() WHERE internal"
    ).fetchall()]


def duckdb_reachable_user_functions(con) -> list[str]:
    """Those an unqualified call can reach: the ones whose schema is on the search path."""
    path = con.execute("SELECT current_setting('search_path')").fetchall()[0][0]
    entries = {e.strip().strip('"').lower() for e in str(path).split(",") if e.strip()}
    return [fn for db, schema, fn in con.execute(
        "SELECT DISTINCT lower(database_name), lower(schema_name), lower(function_name) "
        "FROM duckdb_functions() WHERE NOT internal").fetchall()
        if f"{db}.{schema}" in entries or schema in entries]


def attach_literal(target: str) -> str:
    """`target` as the SQL string literal ATTACH takes: single quotes doubled. Interpolated bare, a
    `'` anywhere in a DSN -- a quoted libpq value such as `options='-c x=y'` or a password -- ended
    the literal and the ATTACH failed to parse (M152)."""
    return "'" + target.replace("'", "''") + "'"


def attached_connection_strings(con) -> list[str]:
    """The connection strings `con`'s Postgres catalogs were attached by, as DuckDB lists them: the very text the
    scanner quotes when a connect fails (`Unable to connect to Postgres at "<it>"`), its password included. Read from
    DuckDB when an error passes, so a call's door knows them without any caller passing them."""
    cursor = con.cursor()
    try:
        return [path for (path,) in cursor.execute(
            "SELECT path FROM duckdb_databases() WHERE type = 'postgres'").fetchall() if path]
    finally:
        cursor.close()


def source_faults(con, known: Sequence[str] = (), *, statement_excerpts: bool = False, clear_frames: bool = False):
    """The door the scanner's errors enter mnemiq by on `con`: what is raised inside leaves with every connection string
    `con` attached by, and each of `known`, withheld (`connection_strings_withheld`). A connect that fails -- the server
    down, a password refused, its connections used up -- raises the scanner's `IOException` quoting the attach string,
    password and all, from whichever statement needed a connection; through this door it names the source by host and
    database instead. Every adapter call on `con` passes it (`admitted_cursor`), and so does every attach
    (`attach_postgres`), which also clears the finished frames below it (`clear_frames`)."""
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

    Each call is one transaction on a cursor of its own (`statement_cursor`), and the transaction takes a connection
    from the attachment's pool or, finding none free, opens one (`pg_pool_acquire_mode = 'force'`). A connection opened
    while the pool already holds `pool_max` is closed when the call holding it ends, so the pool keeps at most
    `pool_max` open between calls. So a call let in waits for no other call's connection -- measured, a statement
    scanning a large table held every pooled connection while runs given 1 s each answered in 0.2 s at most, where a
    call that waited for a pooled connection was answered as the source not answering at the statement limit.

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

    # Each call on a pooled source is one transaction (`statement_cursor`), to hold one pooled connection throughout.
    pooled = True

    def __init__(self, slots: int, wait_s: float | None) -> None:
        self.slots = slots
        self._slots = threading.BoundedSemaphore(slots)
        self._wait_s = wait_s or _ADMISSION_WAIT_S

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


def attach_postgres(con, target: str, catalog: str, clause: str,
                    statement_timeout_s: float | None, pool_max: int) -> None:
    """ATTACH a Postgres source, its pool sized at `pool_max` (`bound_pool`), every connection searching `pg_catalog`
    first (`search_path_pinned`), sent no filter of a read (`withhold_filters`, first, before any connection is made),
    and bounded server-side at `statement_timeout_s` unless the source already bounds it tighter (M152). Every Postgres
    source either adapter attaches is attached here.

    Startup options override a role's `ALTER ROLE ... SET statement_timeout` -- measured: a role
    limited to 2 s read 30s once our option was on its connection -- so the bound is not applied
    blind. The source is attached as configured and its effective limit read; it is re-attached
    with `bounded_dsn`'s DSN only where that limit is off or looser, or cannot be read. The limit
    is read first, so a source whose own options carry a tight enough limit keeps it. A connection service's own
    options reach the DSN with the search path (`search_path_pinned`), so it is bounded as any DSN with options is.

    Through `source_faults`, with both strings it attaches by: a connect that fails here, or a statement DuckDB cannot
    parse (whose excerpt is a window of the ATTACH, connection string and all), raises with the string withheld.
    """
    known = [target]  # and each bounded string, once made: each is what an ATTACH below can quote
    with source_faults(con, known, statement_excerpts=True, clear_frames=True):
        _as_libpq_reads(target)  # first: an unparseable DSN fails before any connection
        withhold_filters(con)  # and a database that would send a filter attaches nothing
        attached = connect_bounded(target, statement_timeout_s)  # every connection's connect bounded, from the first
        if attached != target:
            known.append(attached)
        # Every connection searches pg_catalog first, from the first one DuckDB opens (`search_path_pinned`).
        pinned = search_path_pinned(attached)
        if pinned != attached:
            known.append(pinned)
        attached = pinned
        bound_pool(con, pool_max)
        con.execute(f"ATTACH {attach_literal(attached)} AS {catalog} {clause}")
        if not statement_timeout_s:
            return
        try:
            (setting,) = con.execute(f"SELECT * FROM postgres_query({attach_literal(catalog)}, "
                                     f"{attach_literal(_PG_STATEMENT_TIMEOUT)})").fetchone()
            if 0 < int(setting) <= statement_timeout_s * 1000:
                return  # the source's own limit is tighter; ours would only raise it
        except Exception:  # noqa: BLE001 -- unreadable: the DSN alone decides
            pass
        bounded = bounded_dsn(attached, statement_timeout_s)
        if bounded == attached:
            return
        known.append(bounded)
        con.execute(f"DETACH {catalog}")
        con.execute(f"ATTACH {attach_literal(bounded)} AS {catalog} {clause}")


def _postgres_query(catalog: str, sql: str) -> str:
    """`postgres_query` on the attached Postgres `catalog`, running `sql` there as written: `sql`
    in a dollar-quoted string, which DuckDB reads with no escapes, so nothing in it is changed on
    the way. A `sql` holding the quote's tag would end the string early and is refused instead
    (`ValueError`), whatever put the tag there."""
    if _DOLLAR_TAG in sql:
        raise ValueError("the statement holds the tag of the dollar-quoted string it would be sent in")
    return f"postgres_query({attach_literal(catalog)}, {_DOLLAR_TAG}{sql}{_DOLLAR_TAG})"


class _SchemaUnresolved(LookupError):
    """The configured schema matches no stored Postgres schema, or more than one, without regard to
    case. Its message is written here from schema names alone, and quotes no DSN."""


def _ended_by_statement_timeout(exc: Exception) -> bool:
    return "canceling statement due to statement timeout" in str(exc)


def _cancelled_by_request(exc: Exception) -> bool:
    """A Postgres source's own cancel, which `pg_cancel_backend` from another session raises through
    the attach as an IOException this classifier calls unavailable (measured, the review gate on
    M188). The server's English message: a source whose `lc_messages` is another language says it
    otherwise, and that cancel keeps the outage reading."""
    return "canceling statement due to user request" in str(exc)


# The scanner's words for a connection it could not open (`PostgresUtils::PGConnect`): the server refused it, its
# connections used up among other causes, or the connect timed out.
_CONNECT_REFUSED = "Unable to connect to Postgres"

# The share of a call's own time limit that, spent waiting for a connection, makes the call's cut-off the source not
# answering rather than a statement too slow to finish.
_WAITED_MOST = 0.5


def execute_bounded(con, sql: str, timeout_s: float | None, setup: Sequence[str] = (),
                    admission=UNBOUNDED, before_send: Callable[[], None] | None = None) -> pa.Table:
    """Run `sql` on a cursor of `con` of its own (`statement_cursor`, `setup` run on it first) once `admission` lets
    the call in, interrupted if it overruns `timeout_s`, and with a source's own statement-timeout cancellation raised
    as the interrupt it is -- one body for the single-source and the federated adapter, so they cannot disagree about
    what a timeout looks like (Codex's review of #134 found the federated one never translated it). The cursor is
    opened here, so whatever a caller passes, the statement runs, and the timeout interrupts, on the call's own
    cursor. `before_send` runs once the call is let in and set up, right before the statement is sent (`_bounded`)."""
    return _bounded(con, setup, sql, timeout_s, lambda result: result.to_arrow_table(), admission, before_send)


def execute_rows_bounded(con, sql: str, timeout_s: float | None, setup: Sequence[str] = (),
                         admission=UNBOUNDED, before_send: Callable[[], None] | None = None) -> list[tuple]:
    """`execute`'s rows under the bound `execute_bounded` applies, its end raised as `QueryTimedOut`: the adapters'
    word for a timeout on `execute`, which enrich reads (the interrupt stays `execute_arrow`'s, which the runner
    reads). `before_send`, which a watched runtime passes with a write, runs once the call is let in and set up, right
    before the statement is sent: what it raises stops the call, its transaction rolled back (`_bounded`)."""
    try:
        return _bounded(con, setup, sql, timeout_s, lambda result: result.fetchall(), admission, before_send)
    except duckdb.InterruptException as exc:
        if timeout_s is None:
            raise
        raise QueryTimedOut(f"query timed out after {timeout_s}s") from exc


def _interrupt(cursor) -> None:
    """The timer's target: interrupt the statement on the call's own cursor. A timer that fires as the call ends can
    find the cursor already closed, with nothing left on it to interrupt."""
    try:
        cursor.interrupt()
    except duckdb.ConnectionException:
        pass


@contextmanager
def admitted_cursor(con, setup: Sequence[str], admission, timeout_s: float | None = None
                    ) -> Iterator[duckdb.DuckDBPyConnection]:
    """A call's cursor of `con` (`statement_cursor`, `setup` run on it first) once `admission` lets the call in, within
    `timeout_s` or, without one, the statement limit; a transaction of its own where a pooled source is attached. Every
    error the call raises, its setup's and its caller's statements' included, leaves through `source_faults`, with no
    connection string in it.

    The setup -- a `USE` of the source's catalog: a single source's on every call, a federation's of each catalog a
    write reads as it is sent (`FederatedAdapter.execute_write`) -- is where a call on an attached Postgres source takes
    its connection, before any statement of its caller is sent. A setup that cannot reach the source (a connect refused,
    the server's connections used up among other causes) raises `SourceNotReached`, so a write is answered as not
    sent and may be sent again, never as refused by the source."""
    with (source_faults(con), admission.admitted(timeout_s),
          statement_cursor(con, transaction=admission.pooled) as cursor):
        try:
            for statement in setup:
                cursor.execute(statement)
        except duckdb.Error as exc:
            if unavailable_fault(exc):
                # The source's own words name it and say why. Made in the raise, held by no local a traceback keeps:
                # `source_faults` withholds the connection string from the error and its cause, not from a string.
                raise SourceNotReached(f"the call could not reach the source, so none of its statements was sent: "
                                       f"{exc}") from exc
            raise
        yield cursor


def _bounded(con, setup: Sequence[str], sql: str, timeout_s: float | None, fetch, admission,
             before_send: Callable[[], None] | None = None):
    """The call: let in by `admission`, then on a cursor of its own, the statement interrupted when what is left of
    `timeout_s` runs out -- one limit for the wait to be let in, the setup and the run, so a call that waited most of it
    has the rest to run, not its whole limit again. One that has no time left when its statement would start is
    answered as no connection in time, and so is one cut off at its limit after waiting at least half of it
    (`_WAITED_MOST`): its statement had too little time to show anything about its cost. A fault anywhere in the call,
    the setup's included, is read as one: the source's statement timeout as the interrupt it is, a cancel as the
    cancel."""
    started = time.monotonic()
    try:
        with admitted_cursor(con, setup, admission, timeout_s) as cursor:
            timer, waited = None, 0.0
            if timeout_s is not None:
                waited = time.monotonic() - started
                left = timeout_s - waited
                if left <= 0:
                    raise NoConnectionInTime(f"no time was left of {timeout_s:g}s once a connection came free")
                timer = threading.Timer(left, _interrupt, args=(cursor,))
                timer.start()
            try:
                if before_send is not None:
                    # After the wait to be let in and the setup, the last thing before the statement is sent: raising
                    # here sends nothing, and closing the cursor rolls back a transaction the call began.
                    before_send()
                return fetch(cursor.execute(sql))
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
                if timeout_s is not None and waited >= _WAITED_MOST * timeout_s:
                    raise NoConnectionInTime(
                        f"the call waited {waited:.2f}s of its {timeout_s:g}s for a connection, and the rest was too "
                        "little to run its statement") from exc
                raise
            finally:
                if timer is not None:
                    timer.cancel()
    except Exception as exc:
        if timeout_s is not None and _ended_by_statement_timeout(exc):
            raise duckdb.InterruptException(
                f"query timed out after {timeout_s}s: the source ended it at its statement "
                "timeout") from exc
        if _cancelled_by_request(exc):
            raise QueryCancelled(f"the source cancelled the query: {exc}") from exc
        raise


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
            else:
                self._con.execute(f"ATTACH {attach_literal(attach_target)} AS {catalog} {clause}")
            self._connection_state = (f"USE {catalog}.{table_schema}",)
            with source_faults(self._con, clear_frames=True):  # a USE of a Postgres catalog can be the statement that connects
                for statement in self._connection_state:
                    self._con.execute(statement)
            lock_configuration(self._con, local_only=local_only)
        except BaseException:
            # Closed here: a source attached before a later step failed would stay attached while the failure is held.
            self._con.close()
            raise

    @contextmanager
    def _cursor(self) -> Iterator[duckdb.DuckDBPyConnection]:
        """A cursor of `_con` for one call, set up as `_con` is (`statement_cursor`), once the
        adapter's `Admission` lets the call in. Every read and statement of this adapter runs on
        one."""
        with admitted_cursor(self._con, self._connection_state, self._admission) as cursor:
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
               local_only: bool = False) -> "DuckDBAdapter":
        """A DuckDB file as the source.

        The class calls itself the universal executor and could attach Postgres and SQLite and not
        DuckDB, so a warehouse that IS DuckDB had no adapter at all. `main` is DuckDB's default
        schema, and no extension is needed to read its own format.
        """
        return cls(attach_target=path, attach_type="DUCKDB", extension="",
                   catalog=schema, table_schema="main", fk_via_postgres=False,
                   read_only=read_only, local_only=local_only)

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
        with self._cursor() as cur:
            rows = cur.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE lower(table_catalog) = lower(?) AND lower(table_schema) = lower(?)",
                [self._catalog, self._table_schema],
            ).fetchall()
        return [r[0] for r in rows]

    def list_columns(self) -> list[tuple[str, str, str]]:
        with self._cursor() as cur:
            rows = cur.execute(
                "SELECT table_name, column_name, data_type FROM information_schema.columns "
                "WHERE lower(table_catalog) = lower(?) AND lower(table_schema) = lower(?) "
                "ORDER BY table_name, ordinal_position",
                [self._catalog, self._table_schema],
            ).fetchall()
        return [(r[0], r[1], r[2]) for r in rows]

    def table_columns(self, name: str) -> list[tuple[str, str, str]]:
        """The rows `list_columns` holds for each table whose name equals `name` without regard to case, in its order:
        one table's columns read where the caller needs no other's (the columns an INSERT writing every column of a
        table writes, `guard.live_written_columns`), which makes the exact match itself. The name is a predicate of
        the query, so the source returns only those rows."""
        with self._cursor() as cur:
            rows = cur.execute(
                "SELECT table_name, column_name, data_type FROM information_schema.columns "
                "WHERE lower(table_catalog) = lower(?) AND lower(table_schema) = lower(?) "
                "AND lower(table_name) = lower(?) ORDER BY table_name, ordinal_position",
                [self._catalog, self._table_schema, name],
            ).fetchall()
        return [(r[0], r[1], r[2]) for r in rows]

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
        with self._cursor() as cur:
            table_comments = {table: text for table, text in cur.execute(
                "SELECT table_name, comment FROM duckdb_tables() "
                "WHERE lower(database_name) = lower(?) AND lower(schema_name) = lower(?) "
                "AND list_contains(?, table_name) AND comment IS NOT NULL AND comment <> '' "
                "ORDER BY table_name", scope).fetchall()}
            column_comments = {(table, column): text for table, column, text in cur.execute(
                "SELECT table_name, column_name, comment FROM duckdb_columns() "
                "WHERE lower(database_name) = lower(?) AND lower(schema_name) = lower(?) "
                "AND list_contains(?, table_name) AND comment IS NOT NULL AND comment <> '' "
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
        with self._cursor() as cur:
            found = cur.execute(
                "SELECT table_catalog FROM information_schema.tables "
                "WHERE lower(table_catalog) = lower(?) AND table_schema = ? AND table_name = ?",
                [self._catalog, KEYS_SCHEMA, COPY_STATE_TABLE]).fetchall()
            if not found:
                return None
            row = cur.execute(
                f"SELECT state FROM {_quoted(found[0][0])}.{KEYS_SCHEMA}.{COPY_STATE_TABLE}").fetchone()
        return row[0] if row else None

    def _declared_keys_table(self) -> list[tuple[str, str, str, str, str]]:
        """A DuckDB file's declared keys, from the table `scripts/copy_oracle_to_duckdb.py` writes them to.

        DuckDB enforces no key a copy could carry over without refusing an orphan row, so the copy records Oracle's
        declared keys as rows in `mnemiq.declared_keys` (`KEYS_SCHEMA`, `KEYS_TABLE`). It lives outside `main` so that
        `introspect` and `list_columns`, which read only the configured schema, never enrich it as a table. Read only
        when `information_schema.tables` holds it in this file's catalog; a file without one reports no keys. Ordered by
        `from_table, constraint_name, position`, `position` being the pair's place in its key
        (`ALL_CONS_COLUMNS.position`), so a composite key's pairs come out in the order it declares them, the order
        `OracleAdapter.foreign_keys` reads: sorted by column name instead, a key on (Z, A) became (A, Z), and the
        relationship's id differed from a run on Oracle."""
        with self._cursor() as cur:
            found = cur.execute(
                "SELECT table_catalog FROM information_schema.tables "
                "WHERE lower(table_catalog) = lower(?) AND table_schema = ? AND table_name = ?",
                [self._catalog, KEYS_SCHEMA, KEYS_TABLE]).fetchall()
            if not found:
                return []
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
        with self._cursor() as cur:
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
            return duckdb_reachable_user_functions(cur)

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
        with self._cursor() as cur:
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
        `foreign_keys`, and the reason `SQLiteAdapter` answers for itself.
        """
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
            with self._cursor() as cur:
                rows = cur.execute(
                    "SELECT view_name, sql FROM duckdb_views() WHERE NOT internal "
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

    def execute(self, sql: str, timeout_s: float | None = None, *,
                before_send: Callable[[], None] | None = None) -> list[tuple]:
        return execute_rows_bounded(self._con, sql, timeout_s, self._connection_state, self._admission, before_send)

    def execute_arrow(self, sql: str, timeout_s: float | None = None, *,
                      before_send: Callable[[], None] | None = None) -> pa.Table:
        """Run a query and return Arrow, cancelling it if it overruns. A LIMIT bounds rows;
        only an interrupt bounds a query that never produces a first row -- and on a Postgres
        source only the server's statement timeout does (M152), so its cancellation is raised as
        the interrupt it is, and the runner's timed-out guidance reaches the model."""
        return execute_bounded(self._con, sql, timeout_s, self._connection_state, self._admission, before_send)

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

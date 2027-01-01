"""The locks one call holds on what its statements read of an attached PostgreSQL source, and how the call goes on where
one is not to be had (`_Locks`): `mnemiq.adapters.pg_locks` writes the statements, and `mnemiq.adapters.duckdb` runs the
call. """

from __future__ import annotations

import json
import logging
import re
import threading
import time
import weakref
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence, Set
from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass, field
from functools import cache
from itertools import accumulate
from types import MappingProxyType
from typing import TYPE_CHECKING, NamedTuple, NoReturn

import duckdb

from mnemiq.adapters import pg_locks
from mnemiq.adapters.base import NoConnectionInTime, SourceNotReached, SourceStoppedAnswering
from mnemiq.adapters.pg_locks import folded
from mnemiq.adapters.pg_projection import SCANNED_KINDS, digits_of, types_of
from mnemiq.adapters.pg_scanner import (_OPTIMISER, _QUOTED_NAME, _READ_NOT_STARTED, _SHARED_TYPES,
                                        READ_IN_PARTS, _as_the_calls, _ended_by_lock_timeout,
                                        _ended_by_statement_timeout, _lines, _not_read, _postgres_execute, _quoted,
                                        _recorded_type, _recorded_types, _source_read, _without_asof,
                                        _WORD, _words, attach_literal, unavailable_fault)
from mnemiq.duckdb_extensions import connect_duckdb

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from mnemiq.adapters.duckdb import _Bounded, _CatalogueLock, _Hold, _Waiting

# The statement timeout each attached PostgreSQL catalog was attached under, as attaching it showed (`attach_postgres`):
# the one its connections run under, or, where an operator's own later `-c statement_timeout` wins over the bound
# mnemiq attached it with, that bound -- the tighter of the two where the source's own limit was read, and whatever the
# operator's sets where it could not be; in milliseconds, 0 for none, None where the attach neither set one nor read
# one; by catalog, for each DuckDB connection a source is attached on. The check's bound on each of its reads of a
# catalog's catalogue is capped by it (`_Bounded.bounded`), so nothing is read on the source to find it.
_SOURCE_LIMITS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_SOURCE_LIMITS_MADE = threading.Lock()


def _source_limits(con) -> dict[str, int | None]:
    """The statement timeout of each PostgreSQL catalog attached on the DuckDB connection `con` (`_SOURCE_LIMITS`), kept
    while `con` is."""
    with _SOURCE_LIMITS_MADE:
        limits = _SOURCE_LIMITS.get(con)
        if limits is None:
            limits = _SOURCE_LIMITS[con] = {}
        return limits


def _round_ms(own_ms: int) -> int:
    """How long a wait for a lock lasts at a time (`pg_locks.ROUND_MS`), where the source's own lock timeout, `own_ms`,
    does not end it sooner."""
    return min(pg_locks.ROUND_MS, own_ms) if own_ms else pg_locks.ROUND_MS


def _own_lock_wait(catalog: str, own_ms: int) -> str:
    """The statement a call's own connection to `catalog` is sent before any other: it waits for a lock as the source
    has it, `own_ms`, for the call's transaction. Among what follows on it are DuckDB's reading of the source's
    catalogue, and a write, whose wait for a row is a wait for a lock: neither is to be cut off at a round, as the
    call's own locks are (`pg_locks`)."""
    return _postgres_execute(catalog, pg_locks.lock_timeout_statement(own_ms))


def own_lock_waits(con, catalogs: Iterable[str] | None = None) -> tuple[str, ...]:
    """`_own_lock_wait` for each of `catalogs` attached on `con`, or, with none named, for every one: the first
    statements of the setup of a call that reads DuckDB's record of them, or has DuckDB read their sources."""
    waits = _sources(con).lock_waits
    return tuple(_own_lock_wait(catalog, waits[catalog]) for catalog in sorted(waits if catalogs is None else catalogs)
                 if catalog in waits)


# What a statement's names are looked up in, written with neither catalog nor schema (`_Locks.naming`): the first
# catalog and schema; and all of them, as DuckDB takes them back (`_path`), which a statement before it in its string
# can have set.
_SURROUNDINGS = "SELECT current_catalog(), current_schema(), current_setting('search_path')"

# The schemas of a source DuckDB's record holds, PostgreSQL's own left out: no relation of theirs goes.
_RECORDED_SCHEMAS = ("SELECT schema_name FROM system.main.duckdb_schemas() WHERE database_name = ? "
                     "AND schema_name NOT IN ('pg_catalog', 'information_schema', 'pg_toast')")


# The types no table of DuckDB's own has a key of, where a source's has one.
_NO_KEY = re.compile(r"INTERVAL|STRUCT\(|MAP\(|UNION\(|VARIANT|.*\]$", re.DOTALL)

# The schemas of PostgreSQL's own catalogue, which no database of DuckDB's own can have: a statement that names one of a
# source plans over none.
_OF_THE_SERVER = frozenset({"pg_catalog", "information_schema"})

# The databases attached that are SQLite files, by the file.
_SQLITE_FILES = "SELECT path, database_name FROM system.main.duckdb_databases() WHERE type = 'sqlite'"
# What of a file's list is a view: whatever it does not say is a table, an index or a trigger, in just that word. SQLite
# goes by an entry's own text and has it a view all the same, and DuckDB reads the word of a value of any type, and no
# further than a NUL.
_IS_A_VIEW = "type IS NOT ''table'' AND type IS NOT ''index'' AND type IS NOT ''trigger''"
# The tables and the views of one, each as the file writes it, asked of SQLite. Read in the call's transaction, which
# has the file stay as it is for what the call goes on to read there.
_OF_A_FILE = (f"SELECT name, type, sql FROM system.main.sqlite_query({{}}, 'SELECT name, CASE WHEN {_IS_A_VIEW} THEN "
              f"''view'' ELSE type END AS type, sql FROM main.sqlite_master WHERE type = ''table'' OR {_IS_A_VIEW}')")
# And how many views it has.
_VIEWS_OF_A_FILE = ("SELECT many FROM system.main.sqlite_query({}, 'SELECT count(*) AS many FROM main.sqlite_master "
                    f"WHERE {_IS_A_VIEW}')")
# How deep the views of a file may be made of one another, and of how many one may be made, each counted wherever DuckDB
# plans it: once in a view SQLite reads whole.
_VIEWS_DEEP, _VIEWS_MOST = 100, 1000
# What a view's plan may read beside the tables of its file: nothing but what its own text gives.
_READS_ITS_TEXT = frozenset({"CTE_SCAN", "DUMMY_SCAN", "EMPTY_RESULT", "GENERATE_SERIES", "JSON_EACH", "JSON_TREE",
                             "RANGE", "UNNEST"})
# The functions of DuckDB's a view of a SQLite file may call: those SQLite has too, which work on what they are given
# and nothing else. (`filter` is one of DuckDB's, and the word before an aggregate's condition.)
_A_VIEW_CALLS = frozenset("""
    abs acos acosh asin asinh atan atan2 atanh avg ceil ceiling concat concat_ws cos cosh count cume_dist degrees
    dense_rank exp filter first_value floor format generate_series group_concat hex instr json json_array
    json_array_length json_each json_extract json_group_array json_group_object json_object json_pretty json_quote
    json_tree json_type json_valid lag last_value lead length ln log log10 log2 lower ltrim max min mod nth_value
    ntile nullif octet_length percent_rank pi pow power printf radians random rank replace round row_number rtrim
    sign sin sinh sqrt strftime string_agg substr substring sum tan tanh trim trunc typeof unhex unicode upper
    """.split())
# What DuckDB says of a view's text it does not plan itself, everything the text names being there. SQLite is then given
# the view whole, and reads nothing but its file.
_FOR_SQLITE = re.compile(r"Binder Error: (?!Catalog |Schema |Referenced table |Ambiguous )|"
                         r"Catalog Error: (?:Scalar|Aggregate|Window) Function with name ")
# The settings of the connection that decide what a view's text means to DuckDB. It does not read one by those that
# decide how it parses a statement's own (`integer_division`).
_READ_BY = ("SELECT name, value FROM system.main.duckdb_settings() "
            "WHERE name IN ('default_collation', 'lambda_syntax', 'old_implicit_casting')")


def _unanswered(cursor, exc: duckdb.Error) -> bool:
    """Whether a source left a question of the check unanswered, by `exc`: refused it, or ended it at its own statement
    timeout. Raises where it is the call's time that ran out (`mnemiq.adapters.duckdb._Bounded.in_time`)."""
    if not isinstance(exc, duckdb.PermissionException) and not _ended_by_statement_timeout(exc):
        return False
    cursor.in_time()
    return True


class _BeginAgain(Exception):
    """The call's transaction begins again, none of its statement sent (`_Locks.give_back`, `_Locks.begin_again`)."""


class _CheckAgain(Exception):
    """The statement's check starts again from its plan, in the call's transaction as it is: the catalogue lock now held
    exclusive (`_Hold.exclusive_now`), or a table to be locked that the plan did not show (`_Locks.account`)."""


class _Known:
    """What the calls on one DuckDB connection have seen of the relations of a name, so that a call can lock them before
    it reads anything: each as it was last read, by catalog and name. A guess only, and only of what to lock first:
    what must be locked is read again under those locks, each time (`_Locks.lock_rest`)."""

    def __init__(self) -> None:
        self._seen: dict[tuple[str, tuple[str, ...]], dict[pg_locks.Name, pg_locks.Relation]] = {}
        self._failed: dict[tuple[str, pg_locks.Name], int] = {}

    def seen(self, catalog: str, table: str) -> dict[pg_locks.Name, pg_locks.Relation]:
        return self._seen.get((catalog, _lines(table)), {})

    def learn(self, catalog: str, table: str, relations: dict[pg_locks.Name, pg_locks.Relation]) -> None:
        self._seen[catalog, _lines(table)] = {name: of for name, of in relations.items()
                                              if _lines(name[1]) == _lines(table)}

    def first_lock(self, catalog: str, names: Sequence[pg_locks.Name], taken: bool) -> None:
        for name in names:
            if taken:
                self._failed.pop((catalog, name), None)
            else:
                self._failed[catalog, name] = self._failed.get((catalog, name), 0) + 1

    def lockable_first(self, catalog: str, name: pg_locks.Name) -> bool:
        """Whether the first lock on `name` is worth asking for: LOCK TABLE takes its kind for the role, as last seen,
        and, for a view, did not fail twice running. It asks the view's owner for SELECT on the whole of each table the
        view reads, which nothing seen of the view shows."""
        relation = self.seen(catalog, name[1]).get(name)
        return relation is None or relation.by_first_lock and not (
            relation.kind == "v" and self._failed.get((catalog, name), 0) > 1)


@dataclass
class _Sources:
    """What is kept of the PostgreSQL sources attached on one DuckDB connection, for the locks of the calls on it.

    `lock_waits`: the lock timeout each catalog's connections have as the source or its DSN sets it, in milliseconds (0
    for none). Every connection DuckDB opens waits for a lock no longer than a round of it instead (`_waiting_a_round`),
    and a call's own connection is given this back first (`_own_lock_wait`). `in_other_words`: the catalogs whose source
    is not known to write its messages in English (`pg_locks.messages_in_english`): what one says of a wait for a lock
    that ran out is not known, so how long the failure took to come tells it (`_Locks._take`, `_Locks.gives_way`).
    `known`: what the calls have seen of the relations of a name (`_Known`). `made`: whether a statement that can make
    something in DuckDB's own database was ever sent on it, any but a read and a write of rows. `functions`: the names
    of DuckDB's functions there (`keep_functions`), which no view of a SQLite file is taken without. `readers`:
    those of them that may read a table or a view no name of the text shows. `runners`: those of `readers` that may run
    or plan what they are given, by no name that a function of values has too, or an operator."""

    lock_waits: dict[str, int] = field(default_factory=dict)
    in_other_words: set[str] = field(default_factory=set)
    known: _Known = field(default_factory=_Known)
    made: bool = False
    functions: frozenset[str] | None = None
    readers: frozenset[str] | None = None
    runners: frozenset[str] | None = None


_SOURCES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _sources(con) -> _Sources:
    """What is kept of the PostgreSQL sources attached on the DuckDB connection `con`, while `con` is."""
    with _SOURCE_LIMITS_MADE:
        sources = _SOURCES.get(con)
        if sources is None:
            sources = _SOURCES[con] = _Sources()
        return sources


def keep_functions(con) -> None:
    """Keep the names of the functions DuckDB has on the connection `con`: its extensions loaded, and before a source is
    attached, for DuckDB goes to every PostgreSQL source there is for them. Nothing adds one after that: an adapter
    loads no extension once its sources are attached, and lets nobody make a macro."""
    names, values, readers = (frozenset(map(folded, con.execute(
        f"SELECT system.main.list(DISTINCT function_name) FROM system.main.duckdb_functions() WHERE {which}").fetchone()[0]))
        for which in ("true", "function_type IN ('scalar', 'aggregate')",
                      "function_type NOT IN ('scalar', 'aggregate', 'macro') OR "
                      "system.main.contains(system.main.lower(macro_definition), 'select')"))
    kept = _sources(con)
    kept.functions, kept.readers = names, readers - {*map(folded, _READS_ITS_TEXT)} | {"json_serialize_plan"}
    kept.runners = kept.readers - values - {"glob"} | {"json_serialize_plan"}  # GLOB is an operator; and it lists files alone


# The kinds of statement whose text shows what they read (`pg_locks.Naming.hidden`).
_ROWS = _SHARED_TYPES - {duckdb.StatementType.EXPLAIN}

# Those DuckDB gives no parse tree of, whose text names each file they read.
_NO_TREE = _SHARED_TYPES - {duckdb.StatementType.SELECT}

# An unquoted name as DuckDB's tokenizer reads it to its end.
_WRITTEN = re.compile(r"(?:[A-Za-z0-9_$]|[^\x00-\x7f])*")
# Unicode's spaces, which DuckDB's parser takes for spaces outside quotes, and its tokenizer for letters.
_SPACES = re.compile("[\u00a0\u2000-\u200b\u202f\u205f\u2060\u3000\ufeff]")

# What stands before its query in a view's text: its name, and those of its columns, each plain or in quotes.
_GAP = r"(?:[ \t\r\n\f]|--[^\r\n]*\r?\n|/\*(?:[^*/]|\*(?!/)|/(?!\*))*+\*/)*+"
_LETTER = rf"[^\x00-\x7f{_SPACES.pattern[1:-1]}]"  # any character beyond ASCII but those spaces
_NAMED = _GAP + rf"""(?>"(?:[^"]|"")*+"|'(?:[^']|'')*+'|(?![0-9$])(?:[A-Za-z0-9_$]|{_LETTER})++)""" + _GAP
_BEFORE_ITS_QUERY = re.compile(rf"CREATE VIEW {_NAMED}(?:\({_NAMED}(?:,{_NAMED})*+\){_GAP})?(?i:AS)")

# How a CREATE begins that makes no view and no macro, and an EXPLAIN of a read or a write of rows.
_KEEPS_NO_QUERY = re.compile(rf"{_GAP}CREATE{_GAP}(?:OR{_GAP}REPLACE{_GAP})?(?:LOCAL{_GAP})?(?:(?:TEMP|TEMPORARY|UNLOGGED|"
                             rf"PERSISTENT){_GAP})?(?:TABLE|UNIQUE|INDEX|SCHEMA|SEQUENCE|TYPE|SECRET)\b", re.IGNORECASE)
_EXPLAINS_ROWS = re.compile(rf"{_GAP}EXPLAIN{_GAP}(?:ANALY[SZ]E{_GAP}|\([\w\s,]*\){_GAP})?(?:\({_GAP})*(?:SELECT|WITH|FROM|VALUES|TABLE|"
                            r"PIVOT|UNPIVOT|DESCRIBE|SHOW|SUMMARIZE|INSERT|UPDATE|DELETE)\b", re.IGNORECASE)

# Why a statement is refused that makes one, whatever it runs on, and an EXPLAIN that runs what it explains.
MAKES_A_QUERY = "it makes a view or a macro, and what that reads would show in no statement that uses it"
ENDS_THE_CALLS = "it begins or ends a transaction, and each call is one of its own"
RUNS_WHAT_IT_EXPLAINS = "EXPLAIN ANALYZE runs the statement it explains, which is not checked ahead"
# And one that calls either of these, whatever it gives them.
_OF_A_TEXT = ("json_execute_serialized_sql", "json_serialize_plan")
_GIVEN_A_TEXT = "it calls {}, which runs or plans a query it is given as text: what that reads shows nowhere in the statement"

# What a function that takes a table or a query as a string (`pg_locks.READS_BY_STRING`) is given where it is the same
# on every connection: a plain string, or a name; and no more to it. Or nothing. Read in one pass, no part of it twice.
_GIVEN = re.compile(r"""\([ \t\r\n]*+(?:('(?:[^']|'')*+'|(?:[A-Za-z_][A-Za-z0-9_]*+|"(?:[^"]|"")*+"|\.)++)[ \t\r\n]*+[,)]|\))""")

# A string, as it is written: in quotes, or between two of a tag.
_STRING = re.compile(r"[eE]?'((?:[^']|'')*)'|(\$\w*\$)(.*?)\2", re.DOTALL)

# Why a statement is refused where a function of those is given something else (`_Names.worked_out`).
_WORKED_OUT = ("it calls a function that reads the table or the query it is given as text, or `histogram`, which "
               "DuckDB has as one of those too, with more than one plain string or one plain name, or with such a "
               "function's name in it: what that reads is worked out as it is planned, and may be another as it is "
               "sent")

# How often a call's locks may fail for another reason than a wait before its statement is refused: once where a
# snapshot came first or LOCK TABLE refused the role, and again where a relation went or changed as it was asked for.
_LOCK_TRIES = 4

# How often DuckDB is told to read its record again for one statement of a call that has no time limit of any kind, each
# time because its table was changed since the last, or another call had the record read (`_Locks.reads_record_again`).
# A migration changes a table far less often in a row. It bounds the readings alone: such a call waits for a table
# another session holds as long as that takes.
_READINGS = 100


class _Names(NamedTuple):
    """The names that stand in a statement, as DuckDB's tokenizer reads them, its strings and its comments left out
    (`_names_in`), each folded as DuckDB does and its quotes taken off: every one (`words`); each pair of two joined by
    a dot (`joined`), as a table written with its schema or its catalog has to be; whether a function that takes a table
    or a query as a string is called (`by_string`), and whether what one is given is worked out as the statement is
    planned (`worked_out`), by the time or a setting, say; each that a parenthesis follows, as it does a function's
    (`called`); what its strings hold (`strings`), and a name given to one of those functions, which reads it as a string
    (`_read_as`); what each function is given first (`given`): one plain string or name, "" for nothing, None for anything
    else; and whether the keyword DEFAULT is among them (`says_default`)."""

    words: frozenset[str]
    joined: frozenset[tuple[str, str]]
    by_string: bool
    worked_out: bool
    called: frozenset[str]
    strings: tuple[str, ...]
    given: tuple[tuple[str, str | None], ...]
    says_default: bool


def _names_in(text: str) -> _Names:
    tokens, data = duckdb.tokenize(text), text.encode("utf-8")
    starts = [start for start, _ in tokens]
    pieces = [data[start:end].decode("utf-8", errors="replace")
              for start, end in zip(starts, [*starts, len(data)][1:], strict=True)]
    names: list[str | None] = []  # None for a token that is no name
    as_parsed = []
    for (_, kind), piece in zip(tokens, pieces, strict=True):
        if (quoted := _QUOTED_NAME.match(piece)) is not None:
            names.append(folded(quoted.group(1).replace('""', '"')))
        elif kind in (duckdb.token_type.keyword, duckdb.token_type.identifier):
            piece = _SPACES.sub(" ", piece)
            names.append(folded(_WRITTEN.match(piece).group(0)))
        else:
            names.append(None)
        as_parsed.append(piece)
    if as_parsed != pieces:
        return _names_in("".join(as_parsed))
    # What each is followed by: the sign the next token begins with, a comment or a space aside.
    after = [*(piece.lstrip()[:1] for piece in pieces[1:]), ""][:len(names)]
    joined = {(name, names[i + 2]) for i, name in enumerate(names[:-2])
              if name is not None and after[i] == "." and names[i + 2] is not None}
    text, behind = "".join(pieces), accumulate(map(len, pieces))
    given = tuple((name, (found[1] or "") if (found := _GIVEN.match(text, at)) else None)
                  for name, at, sign in zip(names, behind, after, strict=True) if name is not None and sign == "(")
    by_string = [one for name, one in given if name in pg_locks.READS_BY_STRING]
    return _Names(frozenset(name for name in names if name is not None), frozenset(joined), bool(by_string),
                  any(not one or any(name in folded(one) for name in pg_locks.READS_BY_STRING) for one in by_string),
                  frozenset(name for name, _ in given),
                  (*((held[1] or "").replace("''", "'") or held[3] or "" for piece in pieces
                     if (held := _STRING.match(piece)) is not None),
                   *(_read_as(one) for one in by_string if one and one[0] != "'")), given,
                  any(name == "default" and piece[0] != '"' for name, piece in zip(names, pieces, strict=True)))


def _read_as(one: str) -> str:
    """The string DuckDB reads `one` as, which is one, or a name each part of which can be in quotes (`_Names.given`)."""
    return one[1:-1].replace("''", "'") if one[0] == "'" else _QUOTED_NAME.sub(lambda part: part[1].replace('""', '"'), one)


def _handed(text: str, runners: Set[str]) -> Iterator[tuple[str, str | None]]:
    """Each of `runners` the statement `text` calls, with what it is given (`_Names.given`), and the same of what each reads
    that as (`_read_as`)."""
    for name, one in _names_in(text).given:
        if name in runners:
            yield name, one
            if one:
                yield from _handed(_read_as(one), runners)


def _no_default(names: _Names) -> None:
    """Refuse a write that says DEFAULT for a column of a SQLite file, which DuckDB works out by the file's own text: that
    can call what no view of the file may. Left out, the column is SQLite's to fill."""
    if names.says_default and "insert" in names.words:
        raise _not_read("it says DEFAULT, for which DuckDB would work out the own text of a SQLite file, unchecked: "
                        "leave the column out, and SQLite fills it")


def _names_with_strings(text: str) -> _Names:
    """`_names_in`, and with them the names in its strings and in the strings of those: a table can be named in one."""
    names = _names_in(text)
    for given in map(_names_with_strings, names.strings):
        names = names._replace(words=names.words | given.words, joined=names.joined | given.joined,
                               called=names.called | given.called)
    return names


Table = tuple[str, str, str]  # a table's catalog, its schema and its name

# How a database a statement is planned in is opened (`_Looks`): nothing the statement names is anywhere but there -- no
# file, no other server, no extension, no variable of this process's.
_APART = {"threads": 1, "memory_limit": "64MB", "enable_external_access": False, "python_enable_replacements": False}
# And how it is set: an EXPLAIN there gives the plan as DuckDB binds it too, before its optimizer takes scans out of it;
# and of the optimizer's parts, some of which work values out as they plan, those alone run without which DuckDB 1.5.4
# cannot plan a MERGE with a WHEN NOT MATCHED BY SOURCE, nor every ASOF JOIN, though none is planned there as written.
_AS_WRITTEN = "SET explain_output = 'all'; SET disabled_optimizers = '{}'; SET lock_configuration = true".format
_NEEDED_TO_PLAN = frozenset({"join_order", "build_side_probe_side"})

# DuckDB's own database, which a statement beside a source may write to.
_IN_MEMORY = "memory"
_DUCKDBS_OWN = (_IN_MEMORY, "main")
_ITS_KEYS = ("SELECT database_name, schema_name, table_name, constraint_type, constraint_column_names "
             f"FROM system.main.duckdb_constraints() WHERE database_name = '{_IN_MEMORY}' "
             "AND constraint_type IN ('PRIMARY KEY', 'UNIQUE')")
# A numeric: PostgreSQL lets one have more digits after its point than in all, and DuckDB records it so, but makes no
# table with it.
_DIGITS = re.compile(r"DECIMAL\((\d+),(\d+)\)")

# The one database that stays in it, called as no source is, and a table of it that is gone.
_LOOKS_OWN = "mnemiq's looks"
_GONE = f"{_quoted(_LOOKS_OWN)}.main.gone"
_SAYS_GONE = "Table with name gone does not exist"

# What DuckDB raises of a type it makes none of its own by, which is left out: two fields of a composite differ in case
# alone, say, or `main` has one of DuckDB's own by the name.
_NOT_MADE = (duckdb.BinderException, duckdb.CatalogException, duckdb.InvalidInputException, duckdb.ParserException)

# The names of DuckDB's own views.
_OWN_VIEWS = "SELECT DISTINCT view_name FROM system.main.duckdb_views() WHERE internal"


class _Looks:
    """The databases of DuckDB's own, in memory, that statements are planned in (`_scanned`): each by one look at a
    time, on the one connection it was opened by, since a cursor of it has neither its settings nor its temporary views.
    `KEPT` of them at most are kept for later looks, opening one taking ten times as long as a look. Where all are in
    use one more is opened, and closed after, so no look waits for another; and one that a look fails in, in any other
    way than its statement not planning, is closed too.

    DuckDB finds a view of its own where a name written alone is no table's. Each name it finds one by stands there for
    a table the source does not have: a temporary view that cannot be read, which DuckDB finds before any other
    relation."""

    KEPT = 4

    def __init__(self) -> None:
        self._kept: list[duckdb.DuckDBPyConnection] = []
        self._turn = threading.Lock()

    @contextmanager
    def one(self, tables: Collection[str]) -> Iterator[duckdb.DuckDBPyConnection]:
        """A database for one look, which leaves it as it found it, at tables of the names `tables`, folded: one of its
        own where a name of DuckDB's own is among them, which stands for the table there."""
        own = _own_names().isdisjoint(tables)
        with self._turn:
            con = self._kept.pop() if own and self._kept else None
        con, kept = con or _opened(_own_names() - set(tables)), False
        try:
            yield con
            with self._turn:
                kept = own and len(self._kept) < self.KEPT
                if kept:
                    self._kept.append(con)
        finally:
            if not kept:
                con.close()


_LOOKS = _Looks()


@cache
def _said_alone() -> frozenset[str]:
    """The functions of DuckDB's that take nothing, some of which a name alone stands for (`current_user`, `localtime`), but
    those a view of a SQLite file may call (`_A_VIEW_CALLS`)."""
    with closing(connect_duckdb(local_only=True, settings=_APART)) as con:
        return frozenset(name for (name,) in con.execute(
            "SELECT function_name FROM system.main.duckdb_functions() WHERE system.main.len(parameters) = 0 "
            "AND varargs IS NULL AND function_type IN ('scalar', 'macro')").fetchall()) - _A_VIEW_CALLS


@cache
def _own_names() -> frozenset[str]:
    """The names, folded, by which DuckDB finds a view of its own where they are written alone, as it says itself."""
    con = connect_duckdb(local_only=True, settings=_APART)
    try:
        return frozenset(folded(name) for (name,) in con.execute(_OWN_VIEWS).fetchall() if _found(con, name))
    finally:
        con.close()


def _found(con, name: str) -> bool:
    try:
        con.execute(f"EXPLAIN FROM {_quoted(name)}")
    except duckdb.CatalogException:
        return False
    return True


def _opened(own: Iterable[str], settings: Iterable[tuple[str, str]] = ()) -> duckdb.DuckDBPyConnection:
    """A database for `_Looks`, with a view that cannot be read by each of the names `own`, and `settings` set."""
    con = connect_duckdb(local_only=True, settings=_APART)
    try:
        parts = {name for (name,) in con.execute("SELECT name FROM system.main.duckdb_optimizers()").fetchall()}
        con.execute("; ".join([
            f"ATTACH ':memory:' AS {_quoted(_LOOKS_OWN)}", f"USE {_quoted(_LOOKS_OWN)}", "DETACH memory",
            *_unreadable("TEMPORARY VIEW", map(_quoted, sorted(own))),
            *(f"SET {name} = {attach_literal(value)}" for name, value in settings),
            _AS_WRITTEN(",".join(sorted(parts - _NEEDED_TO_PLAN)))]))
    except BaseException:
        con.close()
        raise
    return con


@contextmanager
def _asked_alone(cursor) -> Iterator[None]:
    """While DuckDB is asked for names it need not have: where it finds no table of one it looks for those of names like
    it, for its error's words, in every database attached, opening each, and fails where one cannot be. Not on the
    connection `cursor` meanwhile, a locked configuration taking this setting too (`OPEN_SETTINGS`). The words of a
    statement's own error stay as they are."""
    cursor.execute("SET SESSION catalog_error_max_schemas = 0")
    try:
        yield
    finally:
        with suppress(duckdb.Error):  # one that ends the call, as the one it may come after does
            cursor.execute("RESET SESSION catalog_error_max_schemas")


def _made_there(cursor, catalog: str, schema: str) -> bool:
    """Whether `catalog`, DuckDB's own database, has the schema: where it has not, DuckDB says so of a table there."""
    try:
        cursor.execute(f"DESCRIBE {_written((catalog, schema, 'made'))}")
    except duckdb.CatalogException as exc:
        return "because schema" not in str(exc)
    return True


def _unreadable(kind: str, names: Iterable[str]) -> list[str]:
    """The statements that make a view, or a macro, by each of `names` that cannot be read, over a table that is gone."""
    return [f"CREATE TABLE {_GONE} (id INTEGER)", *(f"CREATE {kind} {name} AS (FROM {_GONE})" for name in names),
            f"DROP TABLE {_GONE}"]


def _table(place: Table, columns: Mapping[str, str], keys: Iterable[str] = ()) -> str:
    """The statement that makes a table at `place` with `columns`, by their types, and `keys`."""
    parts = [*(f"{_quoted(column)} {_makeable(kind)}" for column, kind in columns.items()), *keys]
    return f"CREATE TABLE {_written(place)} ({', '.join(parts)})"


def _nodes(plan: str) -> Iterator[tuple[dict, Table | None]]:
    """Each node of the plan `plan`, as `EXPLAIN (FORMAT JSON)` gives it, and the table it names, if any."""
    left = json.loads(plan)
    while left:
        node = left.pop()
        left += node.get("children") or ()
        table = (node.get("extra_info") or {}).get("Table")
        if table is not None:  # its names, each in quotes where it needs them; and in lines, where one holds more
            table = _place(_read_back(table if isinstance(table, str) else "\n".join(table)))
        yield node, table


def _makeable(kind: str) -> str:
    """The type `kind` of DuckDB's record of a column as a table of its own can have it."""
    return _DIGITS.sub(lambda of: of[0] if int(of[2]) <= int(of[1]) else "DOUBLE", kind)


# A name as DuckDB writes it among others, in quotes where it needs them: a table's in a plan, a schema's in a search
# path.
_WRITTEN_BY_DUCKDB = re.compile(r'''"((?:[^"]|"")*)"|([^".,]+)''')


# A search path each of whose schemas is written with its catalog.
_ONE_NAME = r'(?:"(?:[^"]|"")*"|[^".,]+)'
_PATH = re.compile(rf"(?:{_ONE_NAME}\.{_ONE_NAME}(?:,|$))+")


def _read_back(names: str) -> list[str]:
    return [quoted.replace('""', '"') or name for quoted, name in _WRITTEN_BY_DUCKDB.findall(names)]


def _place(table: Iterable[str]) -> Table:
    """`table`, each of its names as DuckDB compares them (`folded`)."""
    catalog, schema, name = map(folded, table)
    return catalog, schema, name


def _written(table: Table) -> str:
    return ".".join(map(_quoted, table))


def _places(table: Table) -> set[Table]:
    """Where a statement finds `table`, a PostgreSQL source's, in an empty database of DuckDB's own (`_scanned`): in its
    schema, and, of the schema `public`, where one written with its catalog alone is, which for a database of DuckDB's
    own is `main`."""
    catalog, schema, name = _place(table)
    return {(catalog, of, name) for of in ({"public", "main"} if schema == "public" else {schema})}


# What kind each join of a query is, in the tree DuckDB's parser gives of it, as text, where a string's own quotes are
# escaped; and the kinds SQLite has. By any other (`a asof JOIN b`, `a semi JOIN b`) SQLite reads `a` under that name.
_A_JOIN = re.compile(r'"(?:ref_type|join_type)":"(\w+)"')
_SQLITES_JOINS = frozenset({"REGULAR", "NATURAL", "CROSS", "INNER", "LEFT", "RIGHT", "FULL"})


def _may_have_an_asof_join(con, text: str) -> bool:
    """Whether the statement `text` has an ASOF JOIN, as DuckDB's own tree of it says, or may have one: it gives a tree of a
    SELECT alone."""
    (tree,) = con.execute("SELECT json_serialize_sql(?)", [text]).fetchone()
    return not tree.startswith('{"error":false') or "ASOF" in _A_JOIN.findall(tree)


def _scanned(text: str, tables: Mapping[Table, Mapping[str, str]], taken: Iterable[Table], path: str,
             keys: Mapping[Table, Sequence[str]] = MappingProxyType({}),
             types: Mapping[Table, str] = MappingProxyType({}), beside: Iterable[tuple[str, str]] = ()) -> set[Table]:
    """The tables DuckDB's plan of the statement `text` scans, before it is optimized, in an empty database of its own
    (`_Looks`) that has `tables`, each with its columns and their types, and with its `keys`, names looked up along
    `path`; and the `types` and the schemas `beside` them. Raises as DuckDB does where the statement does not plan
    there: where it reads or writes, among others, what stands at a place of `taken`, a view there that cannot be read,
    so that its name is found there as over the source and not further on.

    An ASOF JOIN is planned there as in the check's first plan, a plain one of the same tables (`_without_asof`), which hangs
    on no part of DuckDB's optimizer, and never as it is written. So a statement that reads a column by the name DuckDB makes
    of the join's text does not plan there.

    One of `tables` at such a place is not there: DuckDB does not tell the two apart. Of several of them at one place,
    their names apart in case alone, which is read is all one, all being given: one stands there, with the columns of
    each."""
    stands: dict[Table, dict[str, str]] = {}
    of: dict[Table, set[Table]] = {}
    own = {_place(table) for table in tables}
    at = _read_back(path)
    schemas = [(folded(catalog), folded(schema)) for catalog, schema in zip(at[::2], at[1::2], strict=True)]
    # A name written alone is looked up along `path`, and found nowhere after it, though DuckDB goes on, to `main` and
    # to its own: a table another call has it find on the path would be read in its place (`_Locks.account`).
    taken = {*map(_place, taken), *((*schemas[0], name) for name in {name for *_, name in own}
                                    if own.isdisjoint((*schema, name) for schema in schemas))}
    for table, columns in tables.items():
        # Where `main` has a table of the name itself, it is there and no stand-in for `public`'s.
        for place in {_place(table), *(_places(table) - own)} - taken:
            there = stands.setdefault(place, {})
            named = {folded(column) for column in there}
            there.update((column, kind) for column, kind in columns.items() if folded(column) not in named)
            of.setdefault(place, set()).add(table)
    kinds = {place: _makeable(kind) for table, kind in types.items() for place in _places(table)}
    kinds |= {_place(table): _makeable(kind) for table, kind in types.items()}
    of_places = {*schemas, _DUCKDBS_OWN, *(tuple(map(folded, schema)) for schema in beside),
                 *(place[:2] for place in (*stands, *taken, *kinds))}
    catalogs = sorted({catalog for catalog, _ in of_places})
    made = [_table(place, columns, [key for table in of[place] for key in keys.get(table, ())])
            for place, columns in stands.items()]
    with _LOOKS.one({name for *_, name in stands}) as con:
        con.execute("; ".join([
            *(f"ATTACH ':memory:' AS {_quoted(catalog)}" for catalog in catalogs),
            *(f"CREATE SCHEMA IF NOT EXISTS {_quoted(catalog)}.{_quoted(schema)}"
              for catalog, schema in sorted(of_places))]))
        for place, kind in kinds.items():
            with suppress(*_NOT_MADE):
                con.execute(f"CREATE TYPE {_written(place)} AS {kind}")
        con.execute("; ".join([
            *made, *_unreadable("VIEW", map(_written, sorted(taken))), f"SET search_path = {attach_literal(path)}"]))
        for planned in (plain := _without_asof(text), text):
            try:
                plans, error = con.execute(f"EXPLAIN (FORMAT JSON) {planned}").fetchall(), None
                break
            except duckdb.Error as exc:
                error = exc
            if plain == text or _may_have_an_asof_join(con, text):
                break
        con.execute("; ".join([f"USE {_quoted(_LOOKS_OWN)}", *(f"DETACH {_quoted(catalog)}" for catalog in catalogs)]))
    if error is not None:
        raise error
    return {table for _, plan in plans for _, place in _nodes(plan) for table in of.get(place, ())}


# The names a WITH gives, each with its place there; how many of them count where a part of a query stands; and the
# same of the WITHs around that one.
_Given = tuple[dict[str, int], int, "_Given | None"]


def _is_given(name: str, by: _Given | None) -> bool:
    while by is not None:
        places, until, by = by
        if places.get(name, until) < until:
            return True
    return False


def _relations(statements: list) -> Iterator[tuple[str, str, str]]:
    """Each relation the parse tree `statements` names, the catalog and the schema it is written with before it, but for
    those a WITH around it gives."""
    left: list[tuple[object, _Given | None]] = [(statements, None)]
    while left:
        part, own = left.pop()
        if isinstance(part, list):
            left += [(of, own) for of in part]
        elif isinstance(part, dict):
            if given := part.get("cte_map", {"map": ()})["map"]:  # each to what stands behind it
                places = {folded(one["key"]): i for i, one in enumerate(given)}
                left += [(one["value"], (places, i, own)) for i, one in enumerate(given)]
                own = places, len(given), own
            if "table_name" in part or part.get("type") == "BASE_TABLE":
                *at, name = (folded(part[key]) for key in ("catalog_name", "schema_name", "table_name"))
                if any(at) or not _is_given(name, own):
                    yield *at, name
            again = ({folded(part["cte_name"]): 0}, 1, own) if "cte_name" in part else own  # to its own (RECURSIVE)
            left += [(of, again if key == "right" else own) for key, of in part.items() if key != "cte_map"]


def _reads(cursor, text: str, listed: Set[str], not_called: frozenset[str]) -> tuple[Set[str] | None, str]:
    """Those of `listed`, the tables and views of a SQLite file, that a view of it with this `text` reads, as DuckDB's
    parser takes its query: whatever the names look like, and wherever it reads them. Or None, and why: where it reads
    another relation, calls any of `not_called`, itself -- what its strings say is called by none it may call --, has a
    join SQLite does not have, or is not read as a view of one query (`_BEFORE_ITS_QUERY`). Asked on the call's own connection: the tree of a long query is larger than `_APART` has room
    for."""
    before = _BEFORE_ITS_QUERY.match(text)
    # A quote or a tag in a comment, or in a name, has DuckDB take Unicode's spaces behind it for letters.
    if before is None or _SPACES.search(text) and re.search(r"/\*|\$", before[0]):
        return None, "what stands before its query is not read"
    query = text[before.end():]
    if calls := _names_in(query).called & not_called:
        return None, f"it calls {', '.join(sorted(calls))}"
    try:
        (tree,) = cursor.execute("SELECT json_serialize_sql(?)", [query]).fetchone()
        if others := set(_A_JOIN.findall(tree)) - _SQLITES_JOINS:
            return None, f"DuckDB reads a join in it that SQLite does not have: {', '.join(sorted(others))}"
        tree = json.loads(tree)
    except (duckdb.OutOfMemoryException, RecursionError) as exc:
        return None, f"it is too long: {exc}"
    if len(tree.get("statements", ())) != 1:
        return None, tree.get("error_message", "DuckDB reads no one query in it")
    names, others = set(), set()
    for *at, name in _relations(tree["statements"]):
        (names if name in listed and at in (["", ""], ["", "main"]) else others).add(name)
    return (None, f"it reads {', '.join(sorted(others))}") if others else (names, "")


def _asks_the_time(text: str) -> bool:
    """Whether the `text` of a SQLite file's view says CURRENT_DATE, CURRENT_TIME or CURRENT_TIMESTAMP with no quotes:
    that is the time to SQLite, whatever columns there are, unless it stands for a table's column or gives one its
    name."""
    words = [_WORD.match(word)[0].lower() for word in _words(text)[1]]
    return any(word in ("current_date", "current_time", "current_timestamp") and before not in (".", "as")
               for before, word in zip(words, words[1:], strict=False))


def _view_made(con, view: Table, text: str) -> tuple[dict[str, str] | None, list[str], str]:
    """The columns of the SQLite file's `view`, made with its own `text` in the database `con`, which has the file's
    tables, and as tables those views of it made before; the names of those it reads, each as often as it does; and what
    DuckDB says where it makes none. No columns for one that reads anything else, before DuckDB's optimizer could take
    it out. Nothing of it is left there."""
    con.execute("BEGIN")
    try:
        (one,) = con.extract_statements(text)
        con.execute(one)
        plans = dict(con.execute(f"EXPLAIN (FORMAT JSON) FROM {_written(view)}").fetchall())
        leaves = [(node["name"], table) for node, table in _nodes(plans["logical_plan"]) if not node.get("children")]
        columns = _recorded_types(con, *view)
    except (duckdb.Error, ValueError) as exc:
        return None, [], str(exc)
    finally:
        con.execute("ROLLBACK")
    alone = bool(leaves) and all(name in _READS_ITS_TEXT if table is None else table[:2] == _place(view)[:2]
                                 for name, table in leaves)
    return columns if alone else None, [table[2] for _, table in leaves if table is not None], ""


class _Locks:
    """The locks one call holds on the relations its statements could read (`mnemiq.adapters.pg_locks`), on its own
    connection to each source, from before the check reads what it decides by until the call ends; and how the call goes
    on where one is not to be had at once.

    A call never waits long for one lock while it holds another. A lock another session holds or waits for is waited for
    a round at a time (`_round_ms`); at the end of one the call's transaction begins again, which first gives back every
    lock it holds and DuckDB's catalogue lock with them (`give_back`; the order of the two kinds is `_CatalogueLock`'s to
    say), and it asks again: until its time runs out, or, without a time limit of its own, the statement time limit, or
    until it has waited as long as a lock timeout of the source's own allows; and with no limit of either kind until the
    source gives the lock, or its statement timeout is up. It is then answered as the source not answering, nothing of
    its statement sent. It begins again too, bounded the same way, where the facts read before a lock was held turn out
    not to be the source's once it is (`compare`), and where DuckDB's record is not the source's, each time the source
    was changed since DuckDB last read it, or another call had it read (`reads_record_again`); and once where a relation
    the statement could read is not accounted for by a lock right before it would be sent (`account`). A write that goes
    on without a source that did not answer the check about its table begins again as a call made anew (`start_over`).

    `older` names the catalogs whose facts may be older than the locks, the transaction's snapshot having come first: it
    is set where such a lock is taken (`lock_rest`), and the check compares what it read of those catalogs before it
    decides by it. What `compare` compares is what this check rests on: which relation a name is, its columns' types, a
    numeric's digits with them, and whether its rows are where the snapshot has them. A check that rests on more has to
    compare that too, where a lock holds it. What an enum or a composite is made of no lock on a table holds, and so no
    comparison under one: the check asks it once the tables the statement could read or write are locked, and compared
    where that is needed, on the call's own connection, as its transaction sees it (`mnemiq.adapters.duckdb._made_of`).

    A part of a table DuckDB reads on a connection of its own waits for the call's own lock where a change to the table
    waits for the call in between. The part gives up after a round (`_waiting_a_round`), and the call gives way: it
    begins again, the change goes first, and the read is checked and read once more, every part on the call's own
    connection (`read_alone`), where nothing it waits for can wait for it."""

    def __init__(self, con, cursor, setup: Sequence[str], lock: _CatalogueLock, waiting: _Waiting) -> None:
        self._cursor, self._setup, self._lock, self._waiting = cursor, setup, lock, waiting
        self._sources = sources = _sources(con)
        self._waits, self._other_words, self._known = sources.lock_waits, sources.in_other_words, sources.known
        self._limits = _source_limits(con)
        self._sent = 0.0  # when the call's last statement was sent
        self._reads = True  # whether every statement of the call's string only reads
        self._writes = False  # whether one is neither a read nor an EXPLAIN
        self._since: float | None = None  # when the call was first held up, and began again for that
        self._starts_over = False  # it begins again for no wait of its own (`start_over`)
        self._unsaid: set[str] = set()  # the catalogs whose source once did not say what `compare` asks
        self._unheld: set[str] = set()  # and those a table written in which is checked, and not held (`_not_held`)
        self._locked_s: dict[str, float] = {}  # how long it has waited for each source's locks, of what that allows
        self.gave_way = False  # to a change, once: every part of a table is then read on the call's own connection
        self.kind, self._later = duckdb.StatementType.SELECT, False
        self._first, self._tries = True, 0
        # What the source said the last time DuckDB was told to read its record again for the statement, and how often.
        self._found: object = None
        self._readings = 0
        self._stale: int | None = None  # the reading of it that is to be made again (`_CatalogueLock.generation`)
        self._read_by_call: int | None = None  # and the last the call had made
        # The columns whose record was behind as that was asked for, as `check_projections` has met them.
        self.met: dict[tuple, tuple] = {}
        self.told: Callable[[], tuple] | None = None  # what the statement's text says it writes (`check_projections`)
        self.no_first_plan = False  # DuckDB fails to make the statement's (`go_without_the_first_plan`)
        self._every = False  # whether every relation of a scan's name is locked, whatever the text shows
        # Of the statement being checked (`naming`): the names in it, and what they are looked up along.
        self._names, self._path = _names_in(""), ""
        # And of the SQLite files it names (`views`): the views it names, with their columns, the tables, and their
        # schemas.
        self._views: dict[Table, dict[str, str]] = {}
        self._in_files: list[Table] = []
        self._files: list[tuple[str, str]] = []
        # The tables it reads or writes that its plan does not show, DuckDB having taken their scans out (`account`).
        self.unscanned: frozenset[str] = frozenset()
        self._begun()

    def _begun(self) -> None:
        """What holds of a transaction just begun, its setup run."""
        self._held: dict[str, set[pg_locks.Name]] = {}
        self._named: dict[str, dict[pg_locks.Name, pg_locks.Relation]] = {}
        self._apart: dict[str, set[int]] = {}  # the children of a relation held that nothing the role may do locks
        self._older: set[str] = set()
        self._patient = {catalog for catalog, own in self._waits.items() if _own_lock_wait(catalog, own) in self._setup}

    # -- the call's course ------------------------------------------------------------------------------------------

    def statement(self, kind, later: bool) -> None:
        """The check of a statement of `kind` starts, `later` where one before it in the string was sent."""
        self.kind, self._later = kind, later
        self._sources.made |= kind not in _SHARED_TYPES
        self._tries, self._found, self._readings, self._every, self.unscanned = 0, None, 0, False, frozenset()
        self.told, self.no_first_plan = None, False

    @property
    def later(self) -> bool:
        """Whether the statement being checked is a later one of its string, whose call holds locks on its sources."""
        return self._later

    def sending(self, cursor: _Bounded, kind) -> None:
        """A statement of `kind` is about to be sent. One whose tables are each read whole on the call's own connection
        (`gave_way`) is ended by its source at the end of the call's time, since DuckDB, interrupted there, still reads
        such a table to its end."""
        self._reads = self._reads and kind == duckdb.StatementType.SELECT
        self._writes |= kind not in (duckdb.StatementType.SELECT, duckdb.StatementType.EXPLAIN)
        self._sent = time.monotonic()
        if self.gave_way:
            for catalog in sorted(self._held):
                cursor.end_with_the_call(catalog)

    def leave_nothing_to_the_commit(self, cursor: _Bounded) -> None:
        """Have each source the call is on check now what a write leaves to the end of its transaction, a deferred
        foreign key say, within what is left of the call's time. PostgreSQL commits with no statement timeout in force,
        whatever is set, and can wait there for another session, every lock of the call's held."""
        for catalog in sorted(self._patient) if self._writes else ():
            with cursor.bounded(catalog):
                cursor.execute(_postgres_execute(catalog, "SET CONSTRAINTS ALL IMMEDIATE"))

    def give_back(self) -> None:
        """Roll the call's transaction back, which gives back every lock it holds on a source, for it to begin again
        (`begin_again`). Raises `NoConnectionInTime` where the call may go on no longer: past its time, or, without a limit
        of its own, the statement time limit after it first began again, less what it had waited before. With no statement
        time limit either, that is counted anew after each wait for a table (`_take`): it asks again until the source gives
        them, or a limit of the source's own ends that. And what `lost` says where the source is not there any more.
        A call that starts over (`start_over`) is not held up by anything, and none of this is counted for it."""
        if self._starts_over:
            self._starts_over = False
            self._roll_back()
            return
        now = time.monotonic()
        if self._since is None:
            self._since = now - self._waiting.waited[0]
        until = self._waiting.deadline
        if now >= (self._since + self._waiting.wait_s if until is None else until):
            limit = ("its time" if until is not None else "the statement time limit" if self._waiting.limited else
                     f"the {self._waiting.wait_s:g}s it may go on beside its waits for a table")
            raise self._not_answering(f"until {limit} ran out")
        self._roll_back()

    def start_over(self) -> None:
        """Have the call begin again as one made anew: for a write that goes on without a source that did not answer the
        check about its table. How long that took is no wait of the call's, and does not explain why its time ran out
        (`ran_out`): what it may still wait is counted from the next time it is held up."""
        self._since, self._starts_over = None, True
        self._tries, self._found, self._readings, self._every = 0, None, 0, False

    def go_without_the_first_plan(self) -> NoReturn:
        """Have the call begin again as one made anew, to lock what its statement reads and compare it, though DuckDB fails to
        plan that with its optimiser off, by an error that ended the call's transaction: each check from now on asks the
        statement's text instead (`mnemiq.adapters.duckdb._unplannable_columns`)."""
        self.no_first_plan = True
        self.start_over()
        raise _BeginAgain()

    def _roll_back(self) -> None:
        try:
            self._cursor.execute("ROLLBACK")
        except duckdb.InterruptException:  # the call's time ran out (`ran_out`)
            raise
        except duckdb.Error as exc:  # its connection to the source is gone: nothing else fails a ROLLBACK
            raise self.lost() from exc

    def anew(self) -> None:
        """Go on in another transaction, set up as the call's was, which holds nothing on a source: for a check whose own an
        error of DuckDB's has ended, or that is to wait for the catalogue lock after it asked a source something
        (`mnemiq.adapters.duckdb._unbound`)."""
        self._roll_back()
        self._begin()

    def begin_again(self, hold: _Hold, read_anew: Callable[[], None]) -> None:
        """Begin the call's transaction again, its setup with it, holding the catalogue lock by `hold`, which was waited for
        with nothing held on a source (`give_back`). Where the statement needs DuckDB to read its record of the sources
        again (`reads_record_again`), and no other call has had it read since, it is read first, `hold` then exclusive:
        in a transaction of its own, set up as the call's and rolled back after, `read_anew` has DuckDB make the new record
        and compares it with what that transaction sees. So the record is this call's own; and the call's transaction,
        begun after, has read nothing of a source, so that its first locks still come before its snapshot
        (`lock_first`)."""
        stale, self._stale = self._stale, None
        if stale is not None and hold.generation == stale and not hold.read_again(self._cursor):
            self._begin()
            read_anew()
            self._roll_back()
            self._read_by_call = hold.generation
        self._begin()

    def _begin(self) -> None:
        self._cursor.execute("BEGIN")
        self._cursor.execute(_OPTIMISER("enable"))  # a first plan that failed left it off (`_unplannable_columns`)
        try:
            for statement in self._setup:
                self._cursor.execute(statement)
        except duckdb.Error as exc:
            if unavailable_fault(exc) and not isinstance(exc, duckdb.InterruptException):
                raise self.lost(f": {exc}") from exc
            raise
        if self.gave_way:  # DuckDB's setting, for the call's cursor alone
            self._cursor.execute(f"SET {READ_IN_PARTS} = false")
        self._begun()

    def lost(self, why: str = "") -> ConnectionError:
        """What the call is answered with where the source is not there as it begins again: nothing of its statement was
        sent, but for a read that gave way to a change (`read_alone`), which was once."""
        if self.gave_way:
            return SourceStoppedAnswering("the source stopped answering before a read that gave way to a change was "
                                          f"sent again, so it did not complete{why}")
        return SourceNotReached("the source stopped answering while the call waited to send its statement, so the "
                                f"statement was not sent{why}")

    def _not_answering(self, until: str) -> NoConnectionInTime:
        return NoConnectionInTime("a table the statement reads or writes was being changed on the source, or was locked "
                                  "there by another session, or DuckDB's record of the source was being read again, "
                                  f"{until}, so the statement was not sent"
                                  + (" again; the call may be made again" if self.gave_way else
                                     "; it may be sent again"))

    def ran_out(self, exc: duckdb.Error) -> NoConnectionInTime | None:
        """What the call is answered with where `exc`, raised before any statement of its string was sent, is its time
        running out while it had begun again: what held it up is what it began again for, and nothing its statement
        did. None where it was not held up (`start_over`)."""
        ended = isinstance(exc, duckdb.InterruptException) or _ended_by_statement_timeout(exc)
        return self._not_answering("until its time ran out") if ended and self._since is not None else None

    def gives_way(self, exc: Exception) -> bool:
        """Whether the call reads again after `exc`: a connection of its read's gave up on a lock, which one other than
        the call's own does behind a change waiting for the call, and it has not read again before. A string that wrote
        is not sent again."""
        return self.may_read_again and (_ended_by_lock_timeout(exc) or self._may_have_given_up(exc))

    def _may_have_given_up(self, exc: Exception) -> bool:
        """Whether `exc` can be a wait for a lock that ran out, on a source whose words for one are not known
        (`_Sources.in_other_words`): a read the source did not start, a round or more after the statement was sent, and
        no later than the source's statement timeout would have ended it."""
        if _ended_by_statement_timeout(exc) or not any(words in str(exc) for words in _READ_NOT_STARTED):
            return False
        took_ms = (time.monotonic() - self._sent) * 1000
        return any(took_ms >= _round_ms(self._waits.get(catalog) or 0)
                   and not 0 < (self._limits.get(catalog) or 0) <= took_ms for catalog in self._other_words)

    @property
    def may_read_again(self) -> bool:
        return self._reads and not self.gave_way

    def read_alone(self) -> None:
        """Have the statement sent once more, the call beginning again (`_send`), every part of a table read from then on on
        the call's own connection (`_begin`)."""
        self._waiting.ahead()
        self.gave_way, self._first = True, True

    def ready(self, cursor, text: str) -> None:
        """Have the call's own connection wait for a lock as its source has it (`_own_lock_wait`), before anything else
        is sent on it, planning `text` included: to each source whose catalog's name stands in it, or, while DuckDB is
        not known to hold its record of them, to every one a statement that need not name its catalogs could read."""
        written = folded(text)
        unnamed = not self._lock.record_held and (
            self.kind not in _ROWS or any(name in written for name in pg_locks.READS_BY_STRING))
        for catalog, own in self._waits.items():
            if catalog not in self._patient and (unnamed or folded(catalog) in written):
                self._wait_as_the_source(cursor, catalog, own)

    def ready_all(self, cursor) -> None:
        """The same to every source, before DuckDB's record of them all is listed, while it is not known to hold it."""
        if not self._lock.record_held:
            for catalog in self._waits:
                self.asks(cursor, catalog)

    def asks(self, cursor, catalog: str) -> None:
        """The same to the source of `catalog`, before the check asks it anything."""
        if catalog in self._waits and catalog not in self._patient:
            self._wait_as_the_source(cursor, catalog, self._waits[catalog])

    def _wait_as_the_source(self, cursor, catalog: str, own: int) -> None:
        cursor.execute(_own_lock_wait(catalog, own))
        self._patient.add(catalog)

    # -- which relations --------------------------------------------------------------------------------------------

    def views(self, cursor, text: str) -> None:
        """Before anything of the statement `text` is planned: check each view of a SQLite file it names, in its strings
        too, by the view's text as it is checked by its own (`_views_of`): one that reads tables and views of its file
        alone, and itself through none of them, stands among what the statement is planned over (`_shown`), and for any
        other the statement is refused. A file it does not name is not opened, nor a view it does not name looked at."""
        self._views, self._in_files, self._files = {}, [], []
        if any(name in folded(text) for name in _OF_A_TEXT):  # an EXPLAIN works it out too
            for name, one in _handed(text, pg_locks.READS_BY_STRING.union(_OF_A_TEXT)):
                if name in _OF_A_TEXT or one is None:  # it can stand in what is worked out
                    raise _not_read(_GIVEN_A_TEXT.format(name) if name in _OF_A_TEXT else _WORKED_OUT)
        files = [catalog for _, catalog in cursor.execute(_SQLITE_FILES).fetchall()]
        if not files:
            return
        names = _names_with_strings(text)
        if names.worked_out:
            raise _not_read(_WORKED_OUT)
        catalog, _, path = cursor.execute(_SURROUNDINGS).fetchone()
        path = {folded(name) for name in _read_back(path)[::2]} or {folded(catalog)}
        for catalog in files:
            of = folded(catalog)
            if of not in names.words | path:
                continue
            _no_default(names)
            listed = self._listed(cursor, catalog)
            self._files.append((catalog, "main"))
            self._in_files += [(catalog, "main", name) for of_it, (name, kind, _) in listed.items()
                               if kind == "table" and of_it in names.words]
            named = {name for name, (_, kind, _) in listed.items() if kind == "view" and (
                names.joined & {(of, name), ("main", name)} or of in path and name in names.words)}
            if named:
                self._views |= self._views_of(cursor, catalog, listed, named)

    @staticmethod
    def _listed(cursor, catalog: str) -> dict[str, tuple[str, str, str]]:
        """The tables and the views of the SQLite file `catalog`, by their names folded: each one's name, its kind and
        its text."""
        return {folded(name): (name, kind, sql or "") for name, kind, sql in
                cursor.execute(_OF_A_FILE.format(attach_literal(catalog))).fetchall()}

    def files_alone(self, cursor, sql: str) -> bool:
        """Whether the statements `sql` may be sent as they are, SQLite files alone being attached: they read no view of
        one, or none but those taken here (`_views_of`), any other being refused. What they read is what DuckDB's parse
        tree of them names (`_relations`): each view among these is taken first, whatever stands beside it. Where they
        call a function that reads what no name shows too (`_Sources.readers`), and where DuckDB gives no tree, they go
        as they are if no file has a view, and a write or an EXPLAIN if it names a file and none it names has.
        Otherwise, and where no file is found, or no statement, they are checked as beside a PostgreSQL source."""
        files = {folded(catalog): catalog for _, catalog in cursor.execute(_SQLITE_FILES).fetchall()}
        if not files:
            return False

        @cache
        def has_views(file: str) -> bool:
            ((many,),) = cursor.execute(_VIEWS_OF_A_FILE.format(attach_literal(files[file]))).fetchall()
            return int(many) > 0  # `sqlite_query` gives what is no column as text

        statements = cursor.extract_statements(sql)
        self._leaves_nothing(statements, sql)
        kinds = {statement.type for statement in statements}
        self._sources.made |= not kinds <= _SHARED_TYPES
        if len(files) == 1 and not has_views(*files):
            return True
        try:
            text = cursor.execute("SELECT json_serialize_sql(?)", [sql]).fetchone()[0]
            tree = json.loads(text)
        except (duckdb.OutOfMemoryException, RecursionError):
            return not any(map(has_views, files))
        names, some = _names_with_strings(sql), set(files)
        hides = not names.called.isdisjoint(self._sources.readers)
        if tree["error"]:
            if not hides and kinds <= _NO_TREE:
                some &= names.words
            return bool(some) and not any(map(has_views, some))
        listed, views = cache(lambda file: self._listed(cursor, files[file])), {}
        unseen = hides and any(map(has_views, files))
        for catalog, schema, name in _relations(tree["statements"]):
            of = [file for file in files if (catalog, schema) in ((file, "main"), ("", file))]
            there = [file for file in of or (files if (catalog, schema) in (("", ""), ("", "main")) else ())
                     if has_views(file) and name in listed(file)]
            # What is found in no file can be a list of DuckDB's own, which reads every view.
            unseen |= not there and any(map(has_views, of or files))
            for file in there:
                if listed(file)[name][1] == "view":
                    views.setdefault(file, set()).add(name)
        for file, named in views.items():
            self._views_of(cursor, files[file], listed(file), named)
        return len(tree["statements"]) > 0 and not unseen

    def _leaves_nothing(self, statements: list, sql: str) -> None:
        """Refuse, of the `statements` of `sql` over SQLite files alone, what one behind it would not show, whether a file
        has a view yet or not: one that makes a view or a macro of DuckDB's own, as `sqlite_attach` does and an EXPLAIN
        that runs one; and one whose function may run what no plain string of the text says (`_Sources.runners`). And one
        that begins or ends a transaction, the call being one, or says DEFAULT (`_no_default`)."""
        for statement in statements:
            kind, text = statement.type, statement.query
            if not text:  # DuckDB's own part of a PIVOT
                continue
            if kind == duckdb.StatementType.TRANSACTION:
                raise _not_read(ENDS_THE_CALLS)
            if kind == duckdb.StatementType.CREATE and not _KEEPS_NO_QUERY.match(text):
                raise _not_read(MAKES_A_QUERY)
            if (kind == duckdb.StatementType.EXPLAIN and not _EXPLAINS_ROWS.match(text)
                    and _names_in(text).words & {"analyze", "analyse"}):
                raise _not_read(RUNS_WHAT_IT_EXPLAINS)
        written = folded(sql)
        if "default" in written:
            _no_default(_names_in(sql))
        if any(name in written for name in self._sources.runners):
            for name, one in _handed(sql, self._sources.runners):
                if name == "sqlite_attach":
                    raise _not_read(MAKES_A_QUERY)
                if name in _OF_A_TEXT:
                    raise _not_read(_GIVEN_A_TEXT.format(name))
                if one is None:
                    raise _not_read(f"it gives {name}, which may read or run what it is given, more than one plain string "
                                    "or one plain name first: what that comes to shows nowhere in the statement")

    def _views_of(self, cursor, catalog: str, listed: Mapping[str, tuple[str, str, str]], named: set[str]
                  ) -> dict[Table, dict[str, str]]:
        """Each view `named` of the SQLite file `catalog`, whose tables and views are `listed`, with its columns. Each
        is made with its own text in an empty database of DuckDB's own (`_opened`), opened for this alone, that has the
        file's tables, and, as tables, the views it reads, made before it (`_reads`). One DuckDB has SQLite read whole
        is not made there, and is taken where DuckDB's plan of it on the call's connection says so (`_FOR_SQLITE`):
        asked only once every view it reads is made, itself none of them. So whatever DuckDB finds in one there that it
        does not here, a setting or a column of another type, it comes to no view that has not been made. One that calls
        a function of DuckDB's that SQLite does not have is taken in no case (`_A_VIEW_CALLS`)."""
        views = {name for name, (_, kind, _) in listed.items() if kind == "view"}
        not_called = self._sources.functions - _A_VIEW_CALLS
        reads_of: dict[str, Set[str]] = {}
        made: dict[str, dict[str, str]] = {}
        size: dict[str, tuple[int, int]] = {}  # how deep each is made of others, and of how many
        why: dict[str, str] = {}
        left = sorted(named)
        while left and len(why) <= _VIEWS_MOST:
            if (name := left.pop()) not in why:
                found, why[name] = _reads(cursor, listed[name][2], listed.keys(), not_called)
                if found is not None:
                    reads_of[name] = found
                    left += found & views
        settings = cursor.execute(_READ_BY).fetchall()
        with closing(_opened(_own_names() - listed.keys(), settings)) as con:
            # DuckDB finds these before its own functions where a view says one's name alone, and behind any column.
            con.execute("; ".join([
                f"ATTACH ':memory:' AS {_quoted(catalog)}", f"USE {_quoted(catalog)}", f"CREATE SCHEMA {(none := f'{_quoted(catalog)}.not_called')}",
                *_unreadable("MACRO", (f"{none}.{_quoted(name)}()" for name in sorted(_said_alone())))]))
            path = f"{_quoted(catalog)}.main,{none}"
            with_none_called = f"SET search_path = {attach_literal(path)}"
            con.execute(with_none_called)
            for name in {of for found in reads_of.values() for of in found - views}:
                table = (catalog, "main", listed[name][0])
                if columns := _recorded_types(cursor, *table):
                    con.execute(_table(table, columns))
            left, before = [*reversed(reads_of)], None  # those one reads are found after it
            while left != before and not named <= made.keys():
                before, left = left, []
                for name in before:
                    self._waiting.ahead()  # no interrupt stops DuckDB as it plans
                    view = (catalog, "main", listed[name][0])
                    columns, reads, why[name] = _view_made(con, view, listed[name][2])
                    if columns is not None and _asks_the_time(listed[name][2]):  # its table has a column so called
                        columns, why[name] = None, "it asks for the time by a name that is a column to DuckDB"
                    if columns is None and _SAYS_GONE in why[name]:  # refused where DuckDB makes it with its own
                        con.execute(f"USE {_quoted(catalog)}")
                        called, _, said = _view_made(con, view, listed[name][2])
                        con.execute(with_none_called)
                        why[name] = said if called is None else "it says a function of DuckDB's with no parenthesis"
                    others = reads_of[name] & views
                    whole = columns is None and _FOR_SQLITE.match(why[name]) is not None and others <= made.keys()
                    beneath = [size.get(of, (0, 0)) for of in (others if whole else reads)]
                    size[name] = deep, many = (1 + max((deep for deep, _ in beneath), default=0),
                                               1 + sum(many for _, many in beneath))
                    within = deep <= _VIEWS_DEEP and many <= _VIEWS_MOST
                    if whole and within:
                        columns = self._given_whole(cursor, view)
                    if columns is None or not within:
                        left.append(name)
                    else:
                        con.execute(_table(view, columns))
                        made[name] = columns
        for name in sorted(named - made.keys()):
            logger.info("why the SQLite views the statement reads are not taken: %s",
                        {of: said for of, said in why.items() if said})
            raise _not_read(
                f"the view {_written((catalog, 'main', listed[name][0]))} of a SQLite file could not be checked: it "
                "names what is no table and no view of its file, reads itself, is made of views more than "
                f"{_VIEWS_DEEP} deep or of more than {_VIEWS_MOST}, calls a function SQLite does not have, says one of "
                "DuckDB's with no parenthesis (`current_user`, and `CURRENT_TIMESTAMP` where DuckDB works it out), or is "
                "written as DuckDB does not read it, or not as SQLite does (`a asof JOIN b`)")
        return {(catalog, "main", listed[name][0]): made[name] for name in named}

    @staticmethod
    def _given_whole(cursor, view: Table) -> dict[str, str] | None:
        """The columns of a SQLite file's `view` where DuckDB's plan of it has SQLite read it whole, or None."""
        try:
            plans = dict(cursor.execute(f"EXPLAIN (FORMAT JSON) FROM {_written(view)}").fetchall())
            leaves = [node for node, _ in _nodes(plans["physical_plan"]) if not node.get("children")]
            whole = leaves and all((node.get("extra_info") or {}).get("Function") == "SQLITE_QUERY" for node in leaves)
        except (duckdb.Error, KeyError, ValueError):
            return None
        return _recorded_types(cursor, *view) if whole else None

    def naming(self, cursor, text: str, listed: bool) -> pg_locks.Naming:
        """How `text`, the statement being checked, shows what it reads, for the first choice of what to lock
        (`pg_locks.Naming`). `listed` says that DuckDB's record of every source it could read was, so that DuckDB holds
        that record. One whose tables are worked out as it is planned is refused: it is planned once more as it is
        sent."""
        self._lock.record_held = self._lock.record_held or listed
        self._names = names = _names_in(text)
        if names.worked_out:
            raise _not_read(_WORKED_OUT)
        catalog, schema, path = cursor.execute(_SURROUNDINGS).fetchone()
        self._path = path or f"{_quoted(catalog)}.{_quoted(schema)}"
        if not _PATH.fullmatch(self._path):
            raise _not_read("a statement of its string had names looked up in a schema of no catalog")
        return pg_locks.Naming(folded(text), names.words, names.joined, (catalog, schema),
                               hidden=self._every or self._later or self.kind not in _ROWS or names.by_string)

    # -- the locks ----------------------------------------------------------------------------------------------------

    def lock_first(self, cursor, naming: pg_locks.Naming, catalogs: Sequence[str], tables: Sequence[str],
                   recorded: dict[str, set[pg_locks.Name]], written: Mapping[str, Sequence[str]]) -> None:
        """Lock what the statement could read of `tables` in each of `catalogs`, and the tables it writes in others
        (`written`, by catalog), before the call's transaction there has a snapshot (`pg_locks.first_lock_statement`), as
        far as it is known ahead: from DuckDB's record where more than one catalog is attached (`recorded`), and else, as of
        a table written, for which that is not listed, since DuckDB opens every source to list it, the relation of the
        schema a bare name is looked up in, and those seen before. Not where the first attempt failed, on a later statement
        of a string, where the call has read the catalog's facts already (`_CheckAgain`), or for a relation LOCK TABLE does
        not take: those are locked once the facts are read (`lock_rest`)."""
        written = {catalog: names for catalog, names in written.items() if catalog not in self._unheld}
        every = dict.fromkeys((*catalogs, *written))
        for catalog in every:
            self.asks(cursor, catalog)
            if self._later or not self._first or catalog in self._held:
                continue
            unlisted = [*(tables if not recorded and catalog in catalogs else ()), *written.get(catalog, ())]
            known = [name for table in unlisted for name in self._known.seen(catalog, table)]
            at = naming.lookup if folded(naming.lookup[0]) == folded(catalog) else None
            bare = [(at[1], table) for table in unlisted] if at is not None else []
            spelled = {(folded(schema), table) for schema, table in known}  # as the source spells its schema
            names = {*recorded.get(catalog, ()), *known, *(
                name for name in bare if (folded(name[0]), name[1]) not in spelled
                and _recorded_types(cursor, catalog, *name) is not None)}
            names = {name for name in names if naming.could_read(catalog, name, one_catalog=len(every) < 2)
                     and self._may_use(catalog, name)}
            if not names or not all(self._known.lockable_first(catalog, name) for name in names):
                continue
            own = self._waits.get(catalog)
            statement = pg_locks.first_lock_statement(names, _round_ms(own or 0), own)
            taken = self._take(cursor, catalog, statement)
            self._known.first_lock(catalog, sorted(names), taken)
            if not taken:
                self._first = False
                raise _BeginAgain()
            self._held[catalog] = names

    def _may_use(self, catalog: str, name: pg_locks.Name) -> bool:
        relation = self._known.seen(catalog, name[1]).get(name)
        return relation is None or relation.may_use

    def lock_rest(self, cursor, naming: pg_locks.Naming, catalogs: Sequence[str], tables: Sequence[str],
                  recorded: dict[str, set[pg_locks.Name]], relations: dict[str, dict[pg_locks.Name, pg_locks.Relation]],
                  written: Mapping[str, Sequence[str]]) -> tuple[frozenset[str], list[str]]:
        """Lock every relation the statement could read, and each it could write (`written`, by catalog), that the call
        does not hold yet, of those the source has (`relations`, read under the first locks); and return the catalogs
        whose facts may be older than the locks (`older`), and each relation DuckDB's record holds, the statement could
        read and the source does not have, described: DuckDB's record is not the source's.

        A relation in a schema the role may not use, as the source says it, is asked no lock, which it would refuse:
        whether the statement could read it is `account`'s to say. Nothing else is left out, and a lock refused for any
        other reason is never taken for that; but a table that is written is checked all the same where it cannot be
        locked (`_not_held`)."""
        written = {catalog: names for catalog, names in written.items() if catalog not in self._unheld}
        every, gone = dict.fromkeys((*catalogs, *written)), []
        for catalog in every:
            here = {*(tables if catalog in catalogs else ()), *written.get(catalog, ())}
            wanted = {_lines(table) for table in here}
            live = {name: of for name, of in relations[catalog].items() if _lines(name[1]) in wanted}
            for table in here:
                self._known.learn(catalog, table, live)
            one = len(every) < 2
            self._named[catalog] = {name: of for name, of in live.items()
                                    if of.may_use and naming.could_read(catalog, name, one_catalog=one)}
            gone += [f"the source's table {_quoted(catalog)}.{_quoted(schema)}.{_quoted(table)}" for schema, table in
                     (sorted(self._recorded_alone(cursor, naming, catalog, tables, recorded, live, one))
                      if catalog in catalogs else ())]
            held = self._held.setdefault(catalog, set())
            missing = {name: of for name, of in self._named[catalog].items() if name not in held}
            if missing:
                try:
                    self._lock_later(cursor, catalog, missing)
                except duckdb.Error as exc:
                    if catalog not in written or not _unanswered(cursor, exc):
                        raise
                    self._not_held(catalog)
                held |= set(missing)
        return frozenset(self._older & set(every)), gone

    def is_written(self, table, catalog: str, schema: str, name: str) -> bool:
        """Whether `table`, as the text of a write names it, can be `name` in `schema` of `catalog`: one written alone is in any
        schema such a name is looked up in, of which a string can set several, and one written with its catalog in any."""
        *within, last = (folded(part.name) for part in table.parts)
        place, at = (folded(catalog), folded(schema)), [folded(part) for part in _read_back(self._path)]
        return last == folded(name) and (
            set(within) <= set(place) if within else place in zip(at[::2], at[1::2], strict=True))

    def _not_held(self, catalog: str) -> NoReturn:
        """Begin again, the table the statement writes in `catalog` checked there and not held: its source did not let it be
        locked, or does not say what is to be compared under the lock, to the role of the call. What the table is made of
        is still compared with DuckDB's record (`mnemiq.adapters.duckdb.check_projections`), and can change before the
        write is sent."""
        # Told each time: such a role never is answered, and nothing else shows it.
        logger.warning("the source of catalog %r did not let the table a write writes be held until it has run, or did not "
                       "say that it is: the write is checked, and a change of the table can still come before it is sent",
                       catalog)
        self._unheld.add(catalog)
        self._first = True
        self.start_over()
        raise _BeginAgain()

    def _recorded_alone(self, cursor, naming: pg_locks.Naming, catalog: str, tables: Sequence[str],
                        recorded: dict[str, set[pg_locks.Name]], live, one: bool) -> set[pg_locks.Name]:
        """The relations of `tables` in `catalog` the statement could read and DuckDB's record holds, that the source
        does not have (`live`)."""
        if recorded:
            return {name for name in recorded.get(catalog, ()) if name not in live
                    and naming.could_read(catalog, name, one_catalog=one)}
        # One written alone is the one of the schema such names are looked up in, where the source has it so; else it is
        # of that schema as the record spells it, or of `main`, where DuckDB looks next.
        at_home = folded(naming.lookup[0]) == folded(catalog)
        asked = {(schema, table) for table in tables if at_home and (naming.lookup[1], table) not in live
                 for schema in (naming.lookup[1], "main")}
        # Of two of `tables` that differ in case alone, each: `joined` has names folded.
        asked |= {("public", table) for table in tables if (folded(catalog), folded(table)) in naming.joined}
        asked |= {(schema, table) for table in tables for schema, name in naming.joined if name == folded(table)}
        # A table is written with its schema or its catalog as names joined by a dot, or not at all.
        every = naming.hidden or not naming.words.issuperset(map(folded, tables))
        # Each schema as DuckDB's record spells it, which the text need not: of two that differ in case alone, each.
        named = {(folded(schema), table) for schema, table in asked}
        schemas = [schema for (schema,) in cursor.execute(_RECORDED_SCHEMAS, [catalog]).fetchall()]
        asked = {(schema, table) for schema in schemas for table in tables
                 if every or (folded(schema), table) in named}
        return {name for name in asked if name not in live and _recorded_types(cursor, catalog, *name) is not None}

    def _lock_later(self, cursor, catalog: str, missing: dict[pg_locks.Name, pg_locks.Relation]) -> None:
        """Lock `missing` in `catalog` though the call's transaction there has its snapshot: its facts may be older than
        these locks from now on. A parse locks a relation, and what a view reads, with nothing that inherits from
        either: so what stands beneath them is locked after (`pg_locks.children_statement`) -- beneath every relation
        the call then holds, or, on a later statement of a string, whose call holds more than it reads, beneath
        `missing` as the snapshot has them. A child in a schema the role may not use is locked by nothing it may do: it
        is kept `_apart`, and its rows are looked at once the statement has run (`read_whole`)."""
        self._older.add(catalog)
        own = self._waits.get(catalog)
        round_ms = None if self._later else _round_ms(own or 0)
        taken = self._take(cursor, catalog, pg_locks.later_lock_statement(missing, round_ms, own))
        if taken and any(not of.by_lock_table and (of.kind == "v" or of.has_children) for of in missing.values()):
            apart = self._apart.setdefault(catalog, set())
            statement = pg_locks.children_statement([of.oid for of in missing.values()], apart,
                                                    only_these=not self._later)
            below = _source_read(cursor, catalog, statement, "the tables it reads")
            children = [(schema, table) for schema, table, _, may_use in below if may_use is True]
            apart.update(int(oid) for *_, oid, may_use in below if may_use is not True)
            taken = not children or self._take(cursor, catalog,
                                               pg_locks.children_lock_statement(children, round_ms, own))
        if not taken:
            self._tries += 1
            if self._later or self._tries >= _LOCK_TRIES:
                raise _not_read("the tables it reads could not be held on the source while it runs")
            raise _BeginAgain()

    def _take(self, cursor, catalog: str, statement: str) -> bool:
        """Send `statement`, which takes locks in `catalog`'s source: whether it took them. One whose wait ran out has
        the call begin again (`_BeginAgain`); on a later statement of a string, which cannot, it is raised as it
        came."""
        started, own, deadline = time.monotonic(), self._waits.get(catalog), self._waiting.deadline
        try:
            with _as_the_calls("the tables it reads"):
                cursor.lock(catalog, statement)
            return True
        except duckdb.Error as exc:
            waited = time.monotonic() - started
            cause = exc.__cause__ or exc
            # In words that are not known, a failure that took a round to come, or what was left of the call's time, is
            # one; another comes at once next time.
            whole = _round_ms(own or 0) / 1000
            if deadline is not None:
                whole = min(whole, deadline - started)
            in_other_words = catalog in self._other_words and not self._later and waited >= whole
            if not (_ended_by_lock_timeout(cause) or _ended_by_statement_timeout(cause) or in_other_words
                    or isinstance(cause, duckdb.InterruptException)):
                if isinstance(exc, duckdb.PermissionException):
                    return False
                raise
            if self._later:
                self._waiting.waited[0] += waited
                raise cause from None
            self._locked_s[catalog] = self._locked_s.get(catalog, 0.0) + waited
            ends = [(own, "lock timeout")]
            if self._waiting.limited:
                self._waiting.waited[0] += waited
            else:  # a wait for a table counts for nothing, and what comes between two of them starts over
                self._since, self._waiting.waited[0] = None, 0.0
                ends.append((self._limits.get(catalog), "statement timeout"))
            for limit_ms, whose in ends:
                if limit_ms and self._locked_s[catalog] * 1000 >= limit_ms:
                    raise self._not_answering(f"for the {limit_ms / 1000:g}s the source's {whose} allows") from exc
            raise _BeginAgain() from None

    def account(self, cursor, text: str, scans: Sequence[str],
                relations: dict[str, dict[pg_locks.Name, pg_locks.Relation]], recorded: dict[str, set[pg_locks.Name]],
                files: Sequence[tuple[str, str]]) -> None:
        """The last word on the call's locks before its statement `text` is sent, for every statement, whatever its plan
        holds, and leaning on nothing that chose the locks (`pg_locks.Naming.could_read`): DuckDB, planning the same
        text over the tables the call holds alone, shows that it reads no other (`_shown`). `scans` are the tables of
        its plan's scans, those it does not show (`unscanned`) with them; `relations` every relation of their names the
        source has, and `recorded` those DuckDB's record has, by catalog; `files` the tables its plan scans in SQLite
        files.

        A lock holds a table, and nothing holds that there is none. One made or renamed where DuckDB looks for a name
        before the place it found it in is read in its stead once another call has it in DuckDB's record, held by no
        one. So a name written alone has to be of a table where it is looked up first. A search path of several schemas
        is of this string's own making, by a statement whose type holds the catalogue lock exclusive (`_SHARED_TYPES`):
        no other call has anything read into the record until the string is sent, and the table may be in any of them.

        Where it is not shown, and a relation of the scans' names is there to be locked, the call begins again, once,
        with every one of them locked, whatever the text shows. Else, and on a later statement of a string, which cannot
        begin again, the statement is refused: it names what the source does not have, or a table in a schema the role
        may not use, which nothing it may do locks."""
        names = {_lines(table) for table in scans}

        def of_names(relations: Iterable[pg_locks.Name]) -> Iterator[pg_locks.Name]:
            return (name for name in relations if _lines(name[1]) in names and folded(name[0]) not in _OF_THE_SERVER)

        held = {(catalog, *name) for catalog, of in self._held.items() for name in of_names(of)}
        left = {(catalog, *name): live[name] for catalog, live in relations.items() for name in of_names(live)
                if (catalog, *name) not in held}
        taken = {place for table in {*left, *self._recorded_yet(cursor, scans, relations, recorded)}
                 for place in _places(table)}
        if self._shown(cursor, text, names, held, taken, files):
            return
        if any(of.may_use for of in left.values()) and not (self._later or self._every):
            self._every = True
            raise _BeginAgain()
        if any(not of.may_use for of in left.values()):
            raise _not_read("it could read a table in a schema of the source that the role mnemiq connects as may not "
                            "use, or names one that is not where such a name is looked up first")
        raise _not_read("a table it could read is not held on the source while it runs" if left else
                        "the source has no such table as it names, or not where such a name is looked up first, or it "
                        "reads what is no table of a schema of its: a file, a catalogue's own view, or a function or a "
                        "setting of DuckDB's scanner; or a table it names has a column of a type DuckDB itself makes "
                        "no table with, a composite two of whose fields differ in case alone, say")

    def _recorded_yet(self, cursor, tables: Sequence[str], relations, recorded: dict[str, set[pg_locks.Name]]
                      ) -> set[Table]:
        """The relations of `tables` DuckDB's record has and the source does not (`relations`), that one the call holds
        would stand for in its last look (`_scanned`), were they left out there: where more than one catalog is
        attached, all (`recorded`); and else those of `public`, of `main`, of a schema names are looked up in, and of
        one called as a catalog is."""
        if recorded:
            return {(catalog, *name) for catalog, of in recorded.items() for name in of
                    if name not in relations.get(catalog, {}) and folded(name[0]) not in _OF_THE_SERVER}
        found, near = set(), {"public", "main", *map(folded, (*_read_back(self._path), *relations))}
        for catalog, live in relations.items():
            for (schema,) in cursor.execute(_RECORDED_SCHEMAS, [catalog]).fetchall():
                if folded(schema) in near:
                    found |= {(catalog, schema, table) for table in tables if (schema, table) not in live
                              and _recorded_types(cursor, catalog, schema, table) is not None}
        return found

    def _shown(self, cursor, text: str, names: set[tuple[str, ...]], held: set[Table], taken: set[Table],
               files: Sequence[tuple[str, str]]) -> bool:
        """Whether DuckDB, asked, plans the statement `text` over the tables `held` alone: the same text, in an empty
        database of its own (`_scanned`), where the others of their names, `taken`, are there to be found and their rows
        can be neither read nor written, however the text names them, and where a name of no table is not found at all.
        It finds each name there as it does here, so what plans there reads the same tables here; a view of a SQLite
        file, checked by its own text before (`views`), stands there as a table. Each of `names`, the tables of the
        statement's own scans, is then scanned there too.

        A lock is needed for a relation whose rows the statement reads or writes, which is when code of its owner's
        could run, and rows be missed. A statement that names one and does neither plans there all the same: a WITH
        clause nothing reads, a table the statement makes, a function that gives a table's columns.

        What it names beside them is put there only where it does not plan without: every table, type and schema the
        source has under a name in the text (`_called`), and then, for an INSERT, each table with its keys, which an ON
        CONFLICT clause needs; a key's column is text there where a table of DuckDB's own has no key of its type. One of
        a source that is scanned there, as one whose scan DuckDB took out of the plan here is, has the statement checked
        again with it locked (`_CheckAgain`). The table an INSERT writes is scanned nowhere, and is not asked for here.

        DuckDB plans the statement here by its record of each source, which can be older. So a table stands there with
        the columns of that record, and one the record has not, or a type, is not there, and the statement is refused;
        and where the record has a table the source has no longer, that DuckDB would find first, its name is taken
        (`_found_first`)."""
        columns_of = {table: _recorded_types(cursor, *table) for table in held}
        if files:
            at = [(catalog, "main", name) for path, catalog in cursor.execute(_SQLITE_FILES).fetchall()
                  for file, name in files if file == path]
            columns_of |= {table: _recorded_types(cursor, *table) for table in at}
        tables = {table: columns for table, columns in columns_of.items() if columns is not None} | self._views
        of_a_source, keys, types, schemas = set(held), {}, {}, []
        # Over the held alone; then with what the text names beside them; then with the keys of those.
        for step in range(3 if self.kind == duckdb.StatementType.INSERT else 2):
            self._waiting.ahead()  # no interrupt stops DuckDB as it plans
            if step == 1:
                called = self._called(cursor)
                of_a_source |= called["relation"]
                beside = {table for table in called["relation"] if _lines(table[2]) not in names}
                with _asked_alone(cursor):
                    own, of_own = self._of_duckdb(cursor)
                    for table in (*sorted(beside), *self._in_files, *own):
                        if table not in tables and (columns := _recorded_types(cursor, *table)) is not None:
                            tables[table] = columns
                    taken |= {place for table in self._found_first(cursor, beside, called["relation"])
                              for place in _places(table)}
                    types = {kind: of for kind in called["type"] | own - tables.keys()
                             if (of := _recorded_type(cursor, *kind)) is not None}
                schemas = [*(schema[:2] for schema in called["schema"]), *of_own, *self._files]
            elif step == 2:
                for table, kind, columns in (*self._keys(cursor, of_a_source & tables.keys()),
                                             *self._own_keys(cursor, own & tables.keys())):
                    keys.setdefault(table, []).append(f"{kind} ({', '.join(map(_quoted, columns))})")
                    of = tables[table]
                    of |= {column: "VARCHAR" for column in columns if _NO_KEY.match(of.get(column, ""))}
            try:
                scanned = _scanned(text, tables, taken, self._path, keys, types, schemas)
            except duckdb.OutOfMemoryException as exc:
                raise _not_read("it is too large to be checked: planned over nothing but the tables the call holds, it "
                                f"takes more than the {_APART['memory_limit']} of memory that is given") from exc
            except duckdb.Error as exc:
                said = exc
                continue
            unscanned = {name for *_, name in scanned & (of_a_source - held)}
            if unscanned - self.unscanned:
                self.unscanned |= unscanned
                raise _CheckAgain()
            return not unscanned and names <= {_lines(name) for *_, name in scanned}
        logger.info("DuckDB does not plan the statement over the tables the call holds: %s", said)
        return False

    def _called(self, cursor) -> dict[str, set[Table]]:
        """What each source the statement names, or looks names up in, has under a name in its text: the relations, the
        types and the schemas (`pg_locks.called_statement`). Asked of the source on the call's own connection, in its
        transaction and by its snapshot, as the check's facts are (`_source_read`). DuckDB's record, which it goes by,
        is asked of each of these alone: its lists of all it has open every database attached."""
        found: dict[str, set[Table]] = {"relation": set(), "type": set(), "schema": set()}
        path = set(map(folded, _read_back(self._path)[::2]))
        for catalog in self._waits:
            if folded(catalog) in self._names.words | path:
                self.asks(cursor, catalog)
                statement = pg_locks.called_statement(self._names.words, SCANNED_KINDS)
                for what, schema, name in _source_read(cursor, catalog, statement, "what it names"):
                    found[what].add((catalog, schema, name))
                self._held.setdefault(catalog, set())  # the call's transaction there has its snapshot (`lock_first`)
        return found

    def _of_duckdb(self, cursor) -> tuple[set[Table], list[tuple[str, str]]]:
        """Where the text can name something of DuckDB's own database, and the schemas of it the text can name. The
        database holds nothing but what statements sent to mnemiq's adapter made there: found with its schema, or
        without in `main` or a schema of it names are looked up in. What DuckDB has there of its own is not among
        them."""
        if not self._sources.made:
            return set(), []
        (own, main), at = _DUCKDBS_OWN, list(map(folded, _read_back(self._path)))
        alone = {main, *(schema for of, schema in zip(at[::2], at[1::2], strict=True) if of == own)}
        schemas = {schema for schema in alone | {of for of, _ in self._names.joined} - _OF_THE_SERVER
                   if schema and _made_there(cursor, own, schema)}
        return {(own, schema, name) for schema in schemas for name in self._names.words - _own_names() - {""}
                if schema in alone or (schema, name) in self._names.joined}, [(own, schema) for schema in schemas]

    def _found_first(self, cursor, beside: set[Table], live: set[Table]) -> set[Table]:
        """The relations DuckDB's record has and the source has not (`live`), where DuckDB can look for the name of one
        of `beside`, as the statement writes it, before it comes to that: in the schema `public` of a catalog, or in a
        schema of the catalog names are looked up in, called as the name before it is; or in one of several schemas
        names are looked up in. A name written alone is otherwise of a table where it is looked up first, or of none
        (`_scanned`)."""
        at = _read_back(self._path)
        path = list(zip(at[::2], at[1::2], strict=True))
        places = set(map(_place, live))
        first = {_place(place) for name in {folded(name) for *_, name in beside} for place in (
            *((*schema, name) for schema in path if len(path) > 1),
            *(place for of, called in self._names.joined if called == name
              for place in ((of, "public", name), (path[0][0], of, name))))}
        sources = set(map(folded, self._waits))
        return {place for place in first - places
                if place[0] in sources and _recorded_types(cursor, *place) is not None}

    @staticmethod
    def _keys(cursor, tables: set[Table]) -> Iterator[tuple[Table, str, list[str]]]:
        """Each key of `tables`, of sources: its table, its kind and its columns (`pg_locks.keys_statement`)."""
        for catalog in sorted({catalog for catalog, *_ in tables}):
            of = {table[1:] for table in tables if table[0] == catalog}
            rows = _source_read(cursor, catalog, pg_locks.keys_statement(of), "the keys of the table it writes")
            keys: dict[tuple, list[str]] = {}
            for schema, table, key, primary, column in rows:
                keys.setdefault((schema, table, key, primary), []).append(column)
            for (schema, table, _, primary), columns in keys.items():
                yield (catalog, schema, table), "PRIMARY KEY" if primary else "UNIQUE", columns

    def _own_keys(self, cursor, tables: set[Table]) -> Iterator[tuple[Table, str, list[str]]]:
        """The same of `tables` of DuckDB's own database, where there are any: DuckDB's list of keys opens every
        database attached (`_ITS_KEYS`)."""
        if tables:
            self.ready_all(cursor)
            for *table, kind, columns in cursor.execute(_ITS_KEYS).fetchall():
                if _place(table) in tables:
                    yield _place(table), kind, columns

    # -- the facts, where they may be older than the locks ------------------------------------------------------------

    def compare(self, cursor, older: frozenset[str], facts: dict[str, list[tuple]],
                asked: dict[str, dict[tuple[str, str, str], str]], written: Collection[str]) -> None:
        """Compare what the check read in each of the catalogs `older` with the source as it is, now that its relations
        are locked (`pg_locks.comparison_statement`), and begin again where anything differs or the comparison fails or
        falls short: the type of each column `asked` for, a numeric's digits with it, as the `facts` have it. A later
        statement of a string, which cannot begin again, is refused. A source that fails it twice, where it holds a table
        the statement writes (`written`), does not answer that: the table is then not held (`_not_held`). Once, a column
        may have gone since the facts were read. One whose own statement timeout ends it does not answer either."""
        for catalog in sorted(older):
            named = self._named[catalog]
            of = {key for key in asked.get(catalog, ()) if key[:2] in named}
            columns, digits = ({key: kind for key, kind in found(facts.get(catalog, ())).items() if key in of}
                               for found in (types_of, digits_of))
            holds_a_target = catalog in written and catalog not in self._unheld
            try:
                same = self._unchanged(cursor, catalog, named, columns, not self._later, digits)
            except duckdb.Error as exc:
                if not holds_a_target or not _unanswered(cursor, exc):
                    raise
                self._not_held(catalog)
            if not same:
                if same is None and holds_a_target:
                    if catalog in self._unsaid:
                        self._not_held(catalog)
                    self._unsaid.add(catalog)
                if self._later:
                    raise _not_read("a table it reads was changed on the source since the statements before it were "
                                    "sent")
                raise _BeginAgain()

    def _unchanged(self, cursor, catalog: str, named: dict[pg_locks.Name, pg_locks.Relation],
                   columns: dict[tuple[str, str, str], int], only_these: bool,
                   digits: Mapping[tuple[str, str, str], str] = MappingProxyType({})) -> bool | None:
        """Whether the source has what is `named` as the facts have it (`pg_locks.comparison_statement`); None where it did
        not say."""
        of, at_once, left = self._apart.get(catalog, ()), pg_locks.DIGITS_AT_ONCE, sorted(digits)
        while True:
            now, left = {column: digits[column] for column in left[:at_once]}, left[at_once:]
            same = "".join(f" AND typeof(now_{i}) = typeof(was_{i})" for i in range(len(now)))
            try:
                rows = _source_read(cursor, catalog, pg_locks.comparison_statement(named, columns, of, only_these, now),
                                    "the tables it reads", f"names, types{same} AS types, held, same, uncovered")
            except duckdb.PermissionException:  # it failed on the source: a column its row type no longer has, say
                return None
            if not pg_locks.unchanged(rows, named):
                return False
            if not left:
                return True

    def reads_record_again(self, hold: _Hold, found: object, met: dict[tuple, tuple]) -> None:
        """DuckDB's record is not the source's as the check of the call's first statement has just read it: have DuckDB read
        the source's catalogue again for the statement, the call beginning again (`begin_again`), so that no lock on a
        source is held while the catalogue lock is waited for.

        `found` is what the source says of the tables the statement reads (`_unreadable_columns`), and `met` the record of
        each column that is behind, by the column and all the source says of its type, as the check that is made without
        locks then counts them. Where the source said the same the last time, of the tables and of those types, and the
        call itself has had the record read since, and no other call after it, DuckDB's record of it is another whenever it
        is read: this returns, and the statement is refused. A record another call had read can be of the source as it was
        for a moment in between, a table made and dropped again, of which neither answer shows anything. There, and where
        the source says something else -- the next statement of a migration, which the call has waited for, or a change that
        came once the record was read and before the call had its locks --, the record is read again: for as long as the
        call may go on, and `_READINGS` times at most for one that has no limit. It is then answered as the source not
        answering."""
        said = found, set(met)
        if said == self._found and hold.generation == self._read_by_call:
            return
        self._found, self.met = said, met
        self._readings += 1
        if not self._waiting.limited and self._readings > _READINGS:
            raise self._not_answering(f"each of the {_READINGS} times its catalogue was read again for the statement")
        self._stale = hold.generation
        raise _BeginAgain()

    def read_whole(self, cursor) -> bool:
        """Whether the tables the statement read held, once it had run, the rows its snapshot reads of them: asked only
        where it read one nothing locked for it (`_lock_later`)."""
        return all(self._unchanged(cursor, catalog, {}, {}, only_these=False)
                   for catalog in sorted(self._apart) if self._apart[catalog])

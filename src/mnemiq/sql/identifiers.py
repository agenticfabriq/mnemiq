"""How the ENGINE resolves an identifier -- the one place that question is answered.

M55. Every resolver in this package has to decide whether two spellings name one object, and each
one that answered independently answered differently. `guard.py` had it wrong twice in consecutive
commits; `scope.py` ignored quoting entirely, which let a quoted CTE hide a base table from the
grant check (M79); `qualify.py` folds case and says so, naming this as the fix; `views.py` widens a
set of spellings and is not yet here.

Three rules, and a dialect needs all of them:

  * WHICH WAY unquoted names fold. Oracle folds them UP where the others fold them down, so one
    hardcoded direction is wrong for one of them -- and wrong in the direction that VOUCHES, since
    a name that matches too widely lets a local alias stand in for a real table.
  * HOW FAR the fold reaches. DuckDB, SQLite and Postgres fold ASCII letters only: measured,
    with a table `ä` and a CTE `Ä`, `... FROM ä` read the table on SQLite 3.50, DuckDB and
    Postgres 16 (UTF8). Python's `str.lower` folds every letter -- and the Kelvin sign to `k` --
    so it merged two objects those engines keep apart, and a CTE vouched for a table read past the
    view check (Codex's review of #144). Oracle folds each letter UP by its one-character
    uppercase: `ä` is stored `Ä`, and `orderſ` reads `ORDERS`; but `straße` is stored `STRAßE`,
    where Python's `str.upper` gives `STRASSE`, one object with `strasse` (measured, Oracle Free).
    PostgreSQL folds ASCII alone only where its server encoding takes more than one byte per
    character (UTF8 among them): where it takes one (LATIN1, WIN1252, ISO_8859_5, SQL_ASCII) it
    folds every other byte of an unquoted name by the database's locale too (`downcase_identifier`
    in PostgreSQL's `scansup.c`). Measured on PostgreSQL 16: in a LATIN1 database with a de_DE
    locale an unquoted `ÄREA` is the column `ärea`, in WIN1252 `ŠKODA` is `škoda`, in ISO_8859_5
    `ДОМ` is `дом`; in a LATIN1 database with the C locale `ÄREA` is `Ärea`, as in UTF8. SQL_ASCII
    folds each byte of a UTF-8 character on its own: under a de_DE LATIN1 locale an unquoted `ärea`
    fails, and under a de_DE CP1252 locale an unquoted `⊊_t` (U+228A, a symbol) is the table `⚚_t`
    (U+269A), another valid name. So a PostgreSQL name's reading is held to what its server says
    (`read_names_as_the_server`).
    The direction of a comparison decides how far it may fold: one that GRANTS or VOUCHES folds no
    wider than the engine -- this resolver, `AccessPolicy.names`, the view check's known objects
    and the facts grant check do (M154). Comparisons that only RESTRICT still fold every letter,
    which applies a filter, mask or denial to more: `qualify.names_one_object`'s default,
    `views.py`'s mention side, the write path's CTE match. The read guard's CTE-name set folds
    every letter too, with no failure reproduced. The normalisation design (M55) owns the rest.
  * WHETHER quoting makes a name case-SENSITIVE. Postgres and Oracle preserve a quoted name, so
    `"Claim"` and `Claim` are two objects. DuckDB and SQLite fold quoted names too, so they are one.
    Measured on duckdb 1.5.4: `WITH claim AS (...) SELECT * FROM "CLAIM"` reads the CTE.

Getting the second rule wrong in either direction has a cost, which is why it is a flag rather than
an assumption. Too wide and a quoted CTE vouches for an unquoted reference the engine sends to a
base table. Too narrow and `WITH "claim" AS (...) SELECT * FROM claim` -- one object everywhere
that folds down, and the ordinary shape of a model quoting a definition but not its reference -- is
refused.
"""

from __future__ import annotations

import functools
import inspect
import logging
import string
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass

from sqlglot import exp

from mnemiq.sql.verdict import Approved, ApprovedWrite

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IdentifierRules:
    fold: Callable[[str], str]
    quoting_preserves_case: bool
    # A character whose unquoted fold on the engine is not measured to be `fold`'s.
    unmeasured: Callable[[str], bool] = lambda c: False


_ASCII_LOWER = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)


def ascii_lower(text: str) -> str:
    """Fold ASCII letters only, as DuckDB, SQLite and Postgres fold an identifier."""
    return text.translate(_ASCII_LOWER)


def _oracle_upper(text: str) -> str:
    """Fold as Oracle does: each letter to its uppercase where that is ONE character, and a letter
    whose uppercase is longer -- `ß`, whose is `SS` -- kept as it is. Letters only: a circled
    letter, a small Roman numeral and the combining ypogegrammeni (U+0345) have a one-character
    uppercase too, and no measurement says Oracle folds them, so they are kept -- keeping only
    makes two spellings look like two.

    Swept on Oracle Free (AL32UTF8), each letter as an unquoted alias whose folded name the driver
    reports: of the 5,781 letters below U+3000 Oracle accepts, and all 898 cased letters above it,
    none is folded here where Oracle keeps it -- the direction that would vouch. 27 Greek letters
    with a subscript iota (U+1F80 on) Oracle folds to a single letter and this keeps, since
    Python's uppercase of them is two characters; that only makes two spellings look like two.
    The sweep is `test_live_oracle_sweep_never_folds_a_letter_oracle_keeps`, and a table name
    folds as an alias does (`test_live_oracle_folds_table_names_and_aliases_alike`).
    """
    return "".join(u if c.isalpha() and len(u := c.upper()) == 1 else c for c in text)


def _oracle_unmeasured(c: str) -> bool:
    """A character `_oracle_upper` keeps although it has an uppercase, and whose fold on Oracle
    the sweep did not show to be kept: a Greek letter from U+1F80 on, where the 27 with a
    subscript iota that Oracle folds to one letter are, and a non-letter (a circled letter, a
    small Roman numeral, U+0345), which the sweep did not cover. The other letters it keeps, `ß`
    among them, Oracle was measured to keep."""
    return (c.upper() != c and _oracle_upper(c) == c
            and (not c.isalpha() or 0x1F80 <= ord(c) <= 0x1FFF))


# The code points Oracle's LOWER does not lower as Python lowers each of them: U+0130 is lowered to `i` alone, and
# U+023A and U+023E are kept (measured on Oracle Free 23, AL32UTF8, `LOWER` of every code point as VARCHAR2).
_ORACLE_LOWER_APART = {"\u0130": "i", "\u023a": "\u023a", "\u023e": "\u023e"}


def oracle_lower(text: str) -> str:
    """`text` in lower case as Oracle's `LOWER` writes it, the case Oracle's dictionary reports a name in where it is
    asked for `lower(object_name)`: a code point at a time, so that a capital sigma is a medial sigma wherever it
    stands (Python's lower case writes a final one at the end of a word), and the code points `_ORACLE_LOWER_APART`
    lists as Oracle lowers them."""
    return "".join(_ORACLE_LOWER_APART.get(c) or c.lower() for c in text)


@dataclass(frozen=True)
class ServerAnswer:
    """What a decision's PostgreSQL server said when asked whether it folds only the ASCII letters of an unquoted name,
    for the words of a refusal: `ascii_only` as it said, None where it was not asked (no server to ask, or no reading
    needed it yet) or did not answer; `fault`, the type of the error that stopped it answering."""

    ascii_only: bool | None
    fault: str | None = None


class _ServerAsked:
    """A PostgreSQL server's answer to whether it folds only the ASCII letters of an unquoted name
    (`folds_names_ascii_only`, an adapter's), asked the first time a reading needs it and kept: False where it could
    not answer, the error's type kept as its `fault`, and while it is being asked."""

    def __init__(self, ask: Callable[[], bool]) -> None:
        self._ask = ask
        self._answer: bool | None = None
        self._asking = False
        self.fault: str | None = None

    def __call__(self) -> bool:
        if self._answer is None:
            self._answer = False  # until it answers: a reading the asking itself makes is not known
            self._asking = True
            try:
                self._answer = self._ask() is True
            except Exception as exc:  # noqa: BLE001 -- whatever stops the answer, the server's fold is not known
                self.fault = type(exc).__name__
                logger.warning("the PostgreSQL server did not say how it folds an unquoted name (%s); a name holding "
                               "a character past ASCII is not read, and the decision is refused as the source not "
                               "answering", self.fault)
            finally:
                self._asking = False
        return self._answer

    def said(self) -> ServerAnswer:
        """The answer as far as it was asked, without asking."""
        if self._answer is None or self._asking or self.fault is not None:
            return ServerAnswer(None, self.fault)
        return ServerAnswer(self._answer)


# Whether the PostgreSQL server names are read for is known to fold only the ASCII letters of an unquoted name: a word,
# or a question asked of the server when a reading first needs it. Not known unless said: each decision asks its own
# server (`read_names_as_the_server`), and a caller deciding with no server to ask may say it
# (`postgres_folds_ascii_only`).
_POSTGRES_FOLDS_ASCII_ONLY: ContextVar[bool | _ServerAsked] = ContextVar("postgres_folds_ascii_only", default=False)


def _postgres_unmeasured(c: str) -> bool:
    """A character past ASCII, where the PostgreSQL server is not known to fold ASCII letters alone: a server whose
    encoding takes one byte per character folds it by its locale, which nothing here knows, and a server whose
    encoding is not known may be one. Any such character, not only a letter: under SQL_ASCII the server folds the
    bytes of a UTF-8 character one at a time, so a lower-case letter's change too, and under a CP1252 locale the symbol
    `⊊` (U+228A) is read as the symbol `⚚` (U+269A) (measured). The server is asked only here, for a character past
    ASCII, so a statement that holds none is decided without asking it."""
    if c <= "\x7f":
        return False
    said = _POSTGRES_FOLDS_ASCII_ONLY.get()
    return not (said if isinstance(said, bool) else said())


_POSTGRES_NAMES = frozenset({"postgres", "postgresql"})

_RULES: dict[str, IdentifierRules] = {
    "postgres": IdentifierRules(ascii_lower, True, _postgres_unmeasured),
    "postgresql": IdentifierRules(ascii_lower, True, _postgres_unmeasured),
    "oracle": IdentifierRules(_oracle_upper, True, _oracle_unmeasured),
    "duckdb": IdentifierRules(ascii_lower, False),
    "sqlite": IdentifierRules(ascii_lower, False),
}

# An unknown dialect gets the STRICTEST reading, not a guess. Treating quoting as significant, and
# folding ASCII alone, can only make two spellings look like two objects, and this package's
# consumers all fail closed on that -- an extra table node reaches the grant check rather than
# slipping past it.
_UNKNOWN = IdentifierRules(ascii_lower, True)


def rules_for(dialect: str | None) -> IdentifierRules:
    return _RULES.get((dialect or "").lower(), _UNKNOWN)


def _known_ascii_only() -> bool:
    """Whether the PostgreSQL server names are read for is already known to fold ASCII letters alone: the caller's
    word, or a server asked in this decision that said so. Asks nothing."""
    said = _POSTGRES_FOLDS_ASCII_ONLY.get()
    return said if isinstance(said, bool) else said.said().ascii_only is True


def postgres_server_answer() -> ServerAnswer:
    """What this decision's PostgreSQL server said, as far as it was asked (`ServerAnswer`), for a refusal of a name
    whose reading is not known to say why: never asks."""
    said = _POSTGRES_FOLDS_ASCII_ONLY.get()
    return said.said() if isinstance(said, _ServerAsked) else ServerAnswer(None)


class postgres_folds_ascii_only:
    """Within the block, a PostgreSQL server's names are read as one that folds only the ASCII letters of an unquoted
    name, as a server whose encoding takes more than one byte per character (UTF8) does; `known=False` reads them as
    a server's whose fold is not known. For a caller that knows its server and decides with no adapter to ask; a
    decision whose adapter can be asked reads its server's answer instead (`read_names_as_the_server`)."""

    def __init__(self, known: bool | _ServerAsked = True) -> None:
        self._known = known
        self._token = None

    def __enter__(self) -> None:
        self._token = _POSTGRES_FOLDS_ASCII_ONLY.set(self._known)

    def __exit__(self, *exc) -> None:
        _POSTGRES_FOLDS_ASCII_ONLY.reset(self._token)


def read_names_as_the_server(decider):
    """`decider` (`decide`, `decide_write`) run with each PostgreSQL name read as the server it decides for reads it.
    Where the statement runs on PostgreSQL (its `target`, else its `dialect`) and the decision's adapter can say whether
    the server folds only ASCII letters (`folds_names_ascii_only`), it is asked, once in the decision, the first time
    the decision needs the exact reading of an unquoted name holding a character past ASCII (`_postgres_unmeasured`):
    where it says so, the name is read with its ASCII letters folded alone; where it says its encoding takes one byte
    per character, the name reads as not known, refused saying to quote it, for the binding and the grant check alike;
    where it does not answer, the decision is refused as the source not answering (`authz_guard._not_known`). A
    decision that needs no such reading, a statement refused before it needs one among them, asks nothing; one that
    asked and got no answer is never approved. With no adapter to ask, the caller's word stands
    (`postgres_folds_ascii_only`), else not known. Every door decides through one of the two deciders, so the
    reading is set here for each decision rather than at each door, as `deadline.bounded` bounds it."""
    signature = inspect.signature(decider)

    @functools.wraps(decider)
    def run(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        engine = bound.arguments.get("target") or bound.arguments.get("dialect")
        adapter = bound.arguments.get("adapter")
        ask = getattr(adapter, "folds_names_ascii_only", None) if adapter is not None else None
        if (engine or "").lower() not in _POSTGRES_NAMES or ask is None:
            return decider(*args, **kwargs)
        asked = _ServerAsked(ask)
        with postgres_folds_ascii_only(asked):
            verdict = decider(*args, **kwargs)
        if asked.fault is not None and isinstance(verdict, (Approved, ApprovedWrite)):
            # A reading the decision asked for went unanswered, whatever it then concluded: never an approval.
            from mnemiq.sql.authz_guard import source_not_answering  # imports this module: imported where used

            return source_not_answering("how it folds an unquoted name", asked.fault)
        return verdict

    return run


def resolve(text: str, *, quoted: bool, dialect: str | None) -> str:
    """What this identifier resolves to in `dialect`. Compare these, never the text as typed."""
    rules = rules_for(dialect)
    return text if (quoted and rules.quoting_preserves_case) else rules.fold(text)


def resolve_exactly(text: str, *, quoted: bool, dialect: str | None) -> str | None:
    """`resolve`, or None where an unquoted `text` holds a character the engine may fold another
    way. `resolve` keeps such a character, which only makes two spellings look like two; a check
    that APPROVES a name because it reads as written needs the engine's own reading, and has none
    for these (M223)."""
    rules = rules_for(dialect)
    if not (quoted and rules.quoting_preserves_case) and any(map(rules.unmeasured, text)):
        return None
    return resolve(text, quoted=quoted, dialect=dialect)


def names_written(tree: exp.Expression, *, calls: bool = False) -> Iterator[exp.Identifier]:
    """Every name `tree` writes, each with its quoting, in the order `find_all` walks them: each Identifier, and a
    collation's name written bare (`x COLLATE dé`), which sqlglot holds as a word, not a name, given here as the
    unquoted Identifier it is to the engine: PostgreSQL folds a collation's name as any name. Quoted, a collation's name
    is an Identifier already; qualified (`public.dé`), a column's parts. With `calls`, a function's name written bare
    too (`Äfn(x)`), which sqlglot holds as text, and the engine folds as any name; quoted (`"Äfn"(x)`), it is an
    Identifier already."""
    for node in tree.find_all(exp.Identifier, exp.Var, exp.Anonymous):
        if isinstance(node, exp.Identifier):
            yield node
        elif isinstance(node, exp.Var):
            if isinstance(node.parent, exp.Collate) and node.arg_key == "expression":
                yield exp.Identifier(this=node.name, quoted=False)
        elif calls and isinstance(node.this, str):
            yield exp.Identifier(this=node.this, quoted=False)


def name_not_known(tree: exp.Expression, dialect: str | None, *, calls: bool = False) -> exp.Identifier | None:
    """The first name `tree` writes (`names_written`, a bare function's name among them with `calls`) whose reading on
    `dialect` is not known (`resolve_exactly`): one unquoted holding a character the engine may fold another way. A
    check that holds a statement or a row filter to what its names read needs each one's reading; None where every
    name has one."""
    for name in names_written(tree, calls=calls):
        if name.name and resolve_exactly(name.name, quoted=bool(name.quoted), dialect=dialect) is None:
            return name
    return None


def reads_column_names(dialect: str | None) -> bool:
    """Whether this module holds the engine's rules, so a column's name is read as the engine reads it
    (`columns_read`) rather than as written."""
    return (dialect or "").lower() in _RULES


def columns_read(name: str, *, quoted: bool, stored, dialect: str | None) -> tuple[str, ...]:
    """The columns of `stored`, one table's column names as stored, that the engine (`dialect`) reads the column name
    `name`, written quoted or not, as: the one reading of a column's name that the shared binding
    (`scope.column_tables`) and the grant check (`authz_guard.check_access`) both make.

    The name as the engine reads it (`resolve_exactly`) against each stored name as the engine reads that, the reading
    `qualify.stored_key` gives a table's name. Where quoting keeps case, at most one column answers: on PostgreSQL an
    unquoted `Ssn` is the column ssn, never a column created as `"Ssn"`, and on Oracle an unquoted `ssn` is SSN. On
    DuckDB and SQLite, which read every spelling of a name alike, every stored name differing from it in case alone
    answers, so two of them mean the engine's choice cannot be told here. A catalog DuckDB reads never holds two: it
    names the second of such a pair in an attached PostgreSQL table `ssn_1` (measured on DuckDB 1.5.4). Empty where
    the engine's reading of the name is not known (`resolve_exactly`).

    On an engine this module has no rules for (`reads_column_names`), MySQL among them, the name is read as written,
    as every check read a column's name there before: the strict reading `rules_for` gives such an engine's tables
    folds an unquoted name, and MySQL reads a column's name in any case, so that reading would refuse every column a
    catalog stores in upper case.

    A scan of `stored`, for a caller asking about one name: each stored name read by `resolve`, quoted, the key
    `column_index` files it under, so a caller asking about many names of one table builds that index once and looks
    each up (`columns_read_in`) to the same answers."""
    if not reads_column_names(dialect):
        return tuple(column for column in stored if column == name)
    read = resolve_exactly(name, quoted=quoted, dialect=dialect)
    if read is None:
        return ()
    return tuple(column for column in stored if resolve(column, quoted=True, dialect=dialect) == read)


def column_index(stored, dialect: str | None) -> dict[str, tuple[str, ...]]:
    """`stored`, one table's column names as stored, keyed by how the engine (`dialect`) reads each -- `resolve`,
    quoted, the reading `columns_read` compares a name's reading with; the name as written on an engine this module
    has no rules for (`reads_column_names`) -- each key's names in `stored`'s order. Built once by a caller asking
    about many names of one table (`columns_read_in`), so a check of every column of a wide table stays linear in its
    width."""
    rules = reads_column_names(dialect)
    index: dict[str, list[str]] = {}
    for column in stored:
        index.setdefault(resolve(column, quoted=True, dialect=dialect) if rules else column, []).append(column)
    return {key: tuple(columns) for key, columns in index.items()}


def columns_read_in(name: str, *, quoted: bool, index: dict[str, tuple[str, ...]],
                    dialect: str | None) -> tuple[str, ...]:
    """`columns_read` of `name` against a table's `column_index`, by one lookup of the name read as `columns_read`
    reads it."""
    if not reads_column_names(dialect):
        return index.get(name, ())
    read = resolve_exactly(name, quoted=quoted, dialect=dialect)
    return () if read is None else index.get(read, ())


def column_as_stored(name: str, dialect: str | None) -> exp.Identifier:
    """A column's stored name as an identifier the engine reads as that column (`columns_read`): bare where the bare
    word is read as it and is no word the engine reserves (`reserved_words.reserved`), else quoted, and a name that
    is no bare word at all (`*`, `a b`) quoted as sqlglot quotes one. On PostgreSQL a column stored as `Secret` is
    `"Secret"`, since the bare word is the column secret, and one stored as `select` or `user` is `"select"` and
    `"user"`: the parser reads neither as a name after a qualifier, and PostgreSQL reads a bare `user` as its own
    function. DuckDB reads every spelling of a name alike, so there a word stays bare unless DuckDB reserves it.
    A PostgreSQL name holding a character past ASCII, where the decision does not already know its server folds
    ASCII letters alone (`_known_ascii_only`), is quoted without asking how the server reads it bare: its stored
    spelling is known, and quoted it reads as that on every server. Where it does know, the name is spelled as before."""
    from mnemiq.sql.reserved_words import reserved  # a leaf module, imported where used as the rest of this package does

    if (dialect or "").lower() in _POSTGRES_NAMES and any(c > "\x7f" for c in name) and not _known_ascii_only():
        # Never a question to the server for a name the deciders write themselves. So a decision that reads no unquoted
        # name past ASCII, in the statement or its row filters, asks nothing, and a stored name past ASCII a policy's
        # rewrite writes is quoted even on a UTF8 server (`mnemiq_source."région"` where it was
        # `mnemiq_source.région`): the same column, in other text than before.
        return exp.to_identifier(name, quoted=True)
    bare = columns_read(name, quoted=False, stored=(name,), dialect=dialect) == (name,) and not reserved(name, dialect)
    return exp.to_identifier(name, quoted=None if bare else True)


def resolve_identifier(node: exp.Expression | None, dialect: str | None) -> str | None:
    """Resolve an `exp.Identifier`, or None when there is nothing to read."""
    while isinstance(node, exp.TableAlias):
        node = node.this
    if not isinstance(node, exp.Identifier):
        return None
    return resolve(node.name, quoted=bool(node.args.get("quoted")), dialect=dialect)


def entry_name(entry: exp.Expression, dialect: str | None) -> str | None:
    """The name a FROM item is read by, as the engine resolves it: a pivoted item's PIVOT or UNPIVOT alias, else
    its own alias as written, quoted or not, else a table's own name; None for an item with neither. On PostgreSQL
    `"O"` and `o` are two names, on Oracle `"o"` and `O`, and on DuckDB, which folds quoted names, each pair is one.
    The one reading of an item's name, for the binder and the shape check alike."""
    pivots = entry.args.get("pivots") or []
    alias = pivots[-1].args.get("alias") if pivots else entry.args.get("alias")
    if alias is not None and alias.this is not None:
        return resolve_identifier(alias, dialect)
    return resolve_identifier(entry.this, dialect) if isinstance(entry, exp.Table) else None


def reference_name(node: exp.Expression, dialect: str | None) -> str:
    """The name a check asks a policy about for a reference written `node`: on Oracle the stored name Oracle looks an
    identifier up by (`resolve_identifier`, an unquoted one folded), never its spelling; on every other engine its name
    as written, which each check folds as it does."""
    if (dialect or "").lower() == "oracle" and isinstance(node, exp.Identifier):
        return resolve_identifier(node, dialect)
    return node.name


def resolve_name(node: exp.Expression, dialect: str | None) -> str | None:
    """Resolve the name a node is KNOWN BY.

    A CTE is known by the name it DEFINES and a table reference by the name it READS, and those
    live in different places: `alias_or_name` on `claim AS c` is the alias `c`, so reading it for
    both made every aliased reference miss.
    """
    if isinstance(node, exp.CTE):
        return resolve_identifier(node.args.get("alias"), dialect)
    if isinstance(node, exp.Table):
        return resolve_identifier(node.this, dialect)
    return resolve_identifier(node, dialect)


def resolve_stored(name: str, dialect: str | None) -> str:
    """Resolve a name that came from a CATALOG rather than from a query.

    As an UNQUOTED identifier, which is right only where the engine never tells names apart by
    case: DuckDB and SQLite keep `Secret` as created and read `secret` as it, and `check_access`
    folds a stored column name this way there (M170). Where quoting keeps case (Postgres, Oracle)
    a mixed-case stored name belongs to a column created with quotes and its fold is a DIFFERENT
    name -- `"Amount"` beside `amount` -- so this must not be applied to such a catalog's names
    without knowing which were quoted (the review gate's case on M170).

    The rest of the plan-versus-snapshot comparison runs on as-typed text: `visible` and the
    policy maps are keyed by stored names, and each check looks a table up by the name as
    written. That is sound only where the engine reads a name as written, so `check_access`
    decides a table reference only there and otherwise says how to write it
    (`authz_guard.not_read_as_written`, M223). This paragraph once said the as-typed comparison
    could only refuse; on Oracle, with a quoted `sales` granted beside SALES, it approved the
    unquoted spelling, which reads SALES. A column's name is read as the engine reads it
    (`columns_read`), against the stored names as they are where quoting keeps case: on Postgres
    an unquoted `Ssn` is the column ssn, never the column created as `"Ssn"`. On Oracle each name
    of a SELECT is also bound as Oracle binds it, by its fold to the stored name
    (`scope.oracle_bindings`), and the grant, the deny, the mask and the computed-column check
    are asked about the column it binds to.
    """
    return resolve(name, quoted=False, dialect=dialect)


_ENGINE_NAMES = {"postgres": "PostgreSQL", "postgresql": "PostgreSQL", "oracle": "Oracle", "duckdb": "DuckDB",
                 "mysql": "MySQL", "sqlite": "SQLite", "bigquery": "BigQuery", "snowflake": "Snowflake",
                 "tsql": "SQL Server", "redshift": "Redshift", "clickhouse": "ClickHouse", "trino": "Trino",
                 "presto": "Presto", "databricks": "Databricks", "spark": "Spark"}


def engine_name(engine: str | None) -> str:
    """An engine's name as a refusal writes it (`PostgreSQL`, not `postgres`); another engine's with a capital."""
    name = (engine or "").lower()
    if not name:
        return "this engine"
    return _ENGINE_NAMES.get(name, name[:1].upper() + name[1:])

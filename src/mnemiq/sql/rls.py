from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json
import logging
import re
import secrets
import threading

import sqlglot
from sqlglot import exp
from sqlglot.errors import OptimizeError
from sqlglot.tokens import TokenType

from mnemiq.sql.authz_guard import OCCURRENCE, POLICYS, oracle_bound, source_not_answering
from mnemiq.sql.deadline import paused
from mnemiq.sql.identifiers import (column_as_stored, engine_name, entry_name, name_not_known, postgres_server_answer,
                                    reference_name, resolve_exactly, resolve_identifier, resolve_name)
from mnemiq.sql.marks import carry, is_marked, mark, marked, parse_one, placed, token_places, unmark
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.qualify import expand_tables, names_one_object, object_key
from mnemiq.sql.reading import as_duckdb_reads, dotted_map_keys, is_lambda_parameter, map_struct
from mnemiq.sql.reserved_words import bare_table_reserved, reserved
from mnemiq.sql.scope import (MERGED, NO_ONE_TABLE, KnownColumns,
                              _from_items,
                              base_tables, column_tables, cte_bindings, cte_references, from_entry,
                              known_columns, scope_resolved)
from mnemiq.sql.verdict import Refusal, RefusalCode

logger = logging.getLogger(__name__)


# The stand-in for the table a filter is attached to, so the predicate can be validated as the
# query it becomes. Chosen to be unspellable in SQL a policy author would write.
_SUBJECT = "__mnemiq_filtered__"

# Engines that may evaluate a statement's own predicates on rows a row filter removes, and the
# derived tables for which therefore carry a fence (M160). Oracle merges a filtered derived table
# into the outer query, or pushes the outer predicates into it, so the caller's condition can run
# before the policy's: measured on Oracle Free 23, where a `NO_MERGE` hint did not stop it. A view
# reading ROWNUM is neither merged nor has predicates pushed into it, and `ROWNUM > 0` holds for
# every row, so the fence changes which rows the outer query sees first and never which rows.
# PostgreSQL pulls a derived table up into the query around it and pushes that query's conditions
# into it, so the caller's condition can run on a row before the filter that removes it: measured
# on PostgreSQL 16 under a filter holding an IN, EXISTS or NOT EXISTS subquery, `= ANY (ARRAY(...))`
# or a function call, depending on the plan. A query with an OFFSET is neither pulled up nor has
# conditions pushed into it, and OFFSET 0 skips no row, so the fence there is OFFSET 0, on every
# filtered derived table, whatever its filter's shape. DuckDB pushes the caller's conditions into
# a derived table and below the joins its filter's subqueries become, and into a MATERIALIZED WITH
# as well: measured on DuckDB 1.5.4, in memory and over an attached PostgreSQL, a condition that
# fails on a value (`chr`, `substring`) under an IN, EXISTS, NOT IN, NOT EXISTS or scalar subquery,
# or an OR with one. It evaluated none of them inside a query with an OFFSET, so the fence there is
# OFFSET 0 as well: on every filtered derived table DuckDB runs, its own tables, attached ones and a
# federation's alike.
# A row filter is applied on these engines alone: on any other, a statement reading a filtered table is refused
# (`_unfenced`), and on DuckDB only while this process's DuckDB holds the fence's check (`_duckdb_keeps_the_fence`).
_FENCED = frozenset({"oracle", "postgres", "duckdb"})
# The engines whose fence is OFFSET 0 (`_derived_table`); Oracle's is `ROWNUM > 0`.
OFFSET_FENCED = frozenset({"postgres", "duckdb"})

# A row filter runs as its operator wrote it, but for the qualifier written before each name to tie it to
# its source (`_pinned_filter`). Its parse is what the validators read; the
# text rides on the parse's root, marked under this key, through the rewrite, to the deciders, which print
# it in the parse's place (`with_filters_held`, `as_written`). Printed from the parse, a filter
# loses what sqlglot's tree has no slot for: `list_reverse_sort([id, NULL], 'NULLS FIRST')` reads
# as ARRAY_REVERSE_SORT, which has no null order, so a filter keeping no row on DuckDB kept the row
# once governed. M218 is what makes the text safe to print: a filter is applied only to a statement
# decided as the engine that runs it, so the text is that engine's SQL.
_AS_WRITTEN = "mnemiq_row_filter_as_written"
_PLACEHOLDER = re.compile(r"\bmnemiq_row_filter_[0-9a-f]{16}\b")


def _parsed(filt: str, dialect: str, wrapped: bool = False) -> exp.Expression:
    """A row filter's parse, bare or as the WHERE of the query it becomes, read as DuckDB reads
    it (`as_duckdb_reads`): the one installed, the validator's and the typing rules' alike."""
    if dotted_map_keys(filt, dialect):
        raise ValueError("a MAP literal keyed by a dotted name, which the parser reads as its last part alone")
    text = f"SELECT 1 FROM {_SUBJECT} WHERE {filt}" if wrapped else filt
    return as_duckdb_reads(parse_one(text, read=dialect))


def _known_to_a_filter(cols: set[str], policy_schema: dict[str, set[str]] | None,
                       schemas: dict[str, str] | None) -> KnownColumns:
    """The map of columns a row filter's text is bound with: the policy's schema, which is every column of the
    snapshot's, so its tables are listed in full: one lacking a name under a derived star does not have it, as the
    deciders read it (M215); the filtered row's own `cols`; and the schema each source of a federation is registered
    with (`schemas`), so a name written with one is read from the table the engine reads."""
    known = KnownColumns(policy_schema or {})
    known.complete, known.schemas = frozenset(known), schemas or {}
    known[_SUBJECT] = set(cols)
    return known


def _names_bound(wrapped: exp.Expression, engine: str, table: str, schema: KnownColumns | None = None,
                 **asked) -> dict[int, str] | None:
    """`column_tables` of a row filter's text, `wrapped`, for every reader of one: None, which refuses the filter of
    `table`, where the names of its queries cannot be bound, logged where two sources of one FROM go by one name."""
    try:
        return column_tables(wrapped, engine, schema, **asked)
    except OptimizeError:
        logger.warning("the row filter for %r has two sources in one FROM that go by the same name, so which one a "
                       "name reads cannot be told; the filter is refused", table)
        return None


_NO_ONE_COLUMN = "cannot be tied to one column of a table it may read"


def _not_read(node: exp.Expression, dialect: str, table: str, why: str) -> None:
    """Log that the row filter of `table` is refused for the name `node`, and `why`. No way to write it instead is given:
    which one keeps the filter's meaning is its author's to say, since inside a subquery a name alone is read from the
    subquery's own table first. The caller is told only that the policy is not valid."""
    logger.warning("the row filter for %r reads %s, which %s; the filter is refused", table, node.sql(dialect=dialect),
                   why)


def _validate_filter(
    filt: str,
    cols: set[str],
    dialect: str,
    policy_schema: dict[str, set[str]] | None = None,
    *,
    executes_as: str | None = None,
    schemas: dict[str, str] | None = None,
    table_name: str = "",
) -> exp.Expression | None:
    """Parse a row filter and confirm it can only speak about what it is entitled to; else None.

    Two scopes, two rules. **Outside** a subquery the predicate is a WHERE on one table and may
    name only that table's own columns -- nothing else is in scope there. **Inside** a subquery
    it may name any table in `policy_schema`, the policy author's visibility.

    M28: the single rule was the outer one, applied everywhere, which made child-table tenancy
    structurally inexpressible -- `payment` has no `store_id`, so the only way to say "payments
    belonging to this store's customers" is to reach through `customer`, and that was refused.
    The shipped pagila policy did exactly that, so the two tables the coverage warning told the
    author to filter became unqueryable instead.

    The subquery is resolved against the POLICY's visibility and never the caller's, because
    the policy is what defines the caller's boundary and resolving it through that boundary is
    circular -- and because an entitlements table, the standard shape for this, is one no
    caller is ever granted. Without a `policy_schema` a subquery cannot be checked at all, so
    it is refused: an unvalidatable filter must not become a filter that silently does nothing.
    """
    try:
        expr = _parsed(filt, dialect)
    except Exception:
        return None
    if not isinstance(expr, exp.Condition):
        return None  # a statement, not a predicate -- `DELETE FROM t` is not a row filter

    # Validate the predicate as the query it will become, so the ONE scope-aware resolver
    # answers "which table does this column belong to" here as well.
    #
    # This used to build its own alias map with a descendant-wide `find_all`, so a nested
    # `FROM other e` overwrote an outer `FROM entitlement e` and an invalid column was checked
    # against the wrong table. That is the third place a flat alias map has been a bypass --
    # `check_access`, `check_cls`, and here. There is now one resolver and no local maps.
    if _SUBJECT in filt:
        # The stand-in is a real identifier at execution time and is exempt from the table
        # check below, so a filter naming it would read whatever table happens to carry that
        # name. Unspellable by convention is not unspellable.
        return None
    schema = _known_to_a_filter(cols, policy_schema, schemas)
    try:
        wrapped = _parsed(filt, dialect, wrapped=True)
    except Exception:
        return None
    # Each name read as the engine reads it before it is bound or held to the policy: one whose unquoted reading is not
    # known (`identifiers.name_not_known`, which reads a statement's names too: on PostgreSQL any character past ASCII
    # where the server is not known to fold ASCII alone, a collation's name as well) is no name the checks below can
    # hold the filter to, for the server may read another column, table or collation. A function's name too: the
    # filter is sent as written, its calls the operator's own, so a bare one the server folds would call another
    # function. (A statement's call to a function the engine cannot model is refused as that, by name.)
    identifier = name_not_known(wrapped, executes_as or dialect, calls=True)
    if identifier is not None:
        logger.warning("a row filter names %s unquoted, whose reading on %s is not known here; the filter is refused: "
                       "write the name quoted, as it is stored", identifier.sql(dialect=dialect),
                       engine_name(executes_as or dialect))
        return None
    # And each word as written, which the parse may not keep: sqlglot reads a call whose name's Unicode upper case is a
    # built-in's (`ſqrt`, with a long s) as that built-in, and a keyword so spelled (`ıs`) as the keyword, while the
    # filter is sent as written, so the server reads the word, by its fold. Any word but a literal and a quoted name.
    word = _word_not_known(filt, dialect, executes_as or dialect)
    if word is not None:
        logger.warning("a row filter writes %s unquoted, whose reading on %s is not known here; the filter is refused: "
                       "write the name quoted, as it is stored", word, engine_name(executes_as or dialect))
        return None
    resolved = _names_bound(wrapped, executes_as or dialect, table_name, schema)
    if resolved is None or _names_bound(wrapped, executes_as or dialect, table_name) is None:
        # Scopes unreadable -> the filter cannot be validated, so it is refused. Bound without the schema too, as
        # `raising_conversion` reads it.
        return None

    for table in base_tables(wrapped, executes_as or dialect):
        # `"pg.entitlement"` is not `pg.entitlement`, and a dotted key cannot
        dotted = any("." in part for part in (table.text("catalog"), table.text("db"), table.name))
        key = object_key(table)
        if dotted or (key != _SUBJECT and key not in schema):
            named = exp.Table(**{part: table.args.get(part) for part in ("this", "db", "catalog")})
            return _not_read(named, dialect, table_name, "is no table of the policy's schema")

    for node in wrapped.walk():
        if _parameter_in_another_case(node):
            return None  # a lambda's parameter spelled in another case than declared: no predicate
    for column in wrapped.find_all(exp.Column):
        owner = resolved.get(id(column))
        if owner is None:
            if column.table:
                # Qualified by something no scope here defines.
                return _not_read(column, dialect, table_name, _NO_ONE_COLUMN)
            # Unqualified: the subquery's own tables, or a correlated reference to the row
            # being filtered. Fail-closed across both rather than resolving ambiguity.
            reachable = {c for t in base_tables(wrapped, executes_as or dialect)
                         for c in schema.get(object_key(t), ())}
            if column.name not in reachable:
                return _not_read(column, dialect, table_name, _NO_ONE_COLUMN)
        elif column.name not in schema.get(owner, set()):
            return _not_read(column, dialect, table_name, _NO_ONE_COLUMN)
    mark(expr, _AS_WRITTEN, _without_a_closing_semicolon(filt, dialect))
    return expr


# The tokens whose text is no word the server folds: a literal of each kind, and a quoted name, which reads as written.
_AS_WRITTEN_TOKENS = frozenset({
    TokenType.STRING, TokenType.NATIONAL_STRING, TokenType.RAW_STRING, TokenType.NATIONAL_RAW_STRING,
    TokenType.HEREDOC_STRING, TokenType.UNICODE_STRING, TokenType.BIT_STRING, TokenType.HEX_STRING,
    TokenType.BYTE_STRING, TokenType.IDENTIFIER,
})


def _word_not_known(filt: str, dialect: str, engine: str) -> str | None:
    """The first word of `filt`, as `dialect`'s tokenizer reads its text, that is neither a literal nor a quoted name
    (`_AS_WRITTEN_TOKENS`) and whose reading as an unquoted name on `engine` is not known
    (`identifiers.resolve_exactly`): on PostgreSQL any word holding a character past ASCII where the server is not
    known to fold ASCII alone. A filter that cannot be tokenized gives its whole text, so it is refused."""
    try:
        tokens = sqlglot.tokenize(filt, read=dialect)
    except Exception:  # noqa: BLE001 -- a filter whose words cannot be read is not held to them
        return filt
    for token in tokens:
        if (token.token_type not in _AS_WRITTEN_TOKENS and any(c > "\x7f" for c in token.text)
                and resolve_exactly(token.text, quoted=False, dialect=engine) is None):
            return token.text
    return None


def _invalid_filter(name: str, engine: str) -> Refusal:
    """The refusal of `name`'s row filter where `_validate_filter` cannot hold it to the policy: not a valid predicate;
    or, where the PostgreSQL server was asked how it folds a name the filter holds and did not answer, the source not
    answering, which is nothing the policy's author or the caller can mend."""
    if engine.lower() in ("postgres", "postgresql") and (fault := postgres_server_answer().fault) is not None:
        return source_not_answering("how it folds an unquoted name", fault)
    return Refusal(
        code=RefusalCode.INVALID_ROW_FILTER,
        message=f"The row-access policy for {name!r} is not a valid predicate.",
        subject=name,
    )


_NAME_TOKENS = frozenset({TokenType.VAR, TokenType.IDENTIFIER})
_NOT_A_COLUMN_AFTER = frozenset({TokenType.L_PAREN, TokenType.L_BRACE, TokenType.STRING})
_WORD = re.compile(r"[^\W\d]\w*")


def _unaccounted_names(filt: str, dialect: str) -> list[str]:
    """Every name in the filter's text that its parse lost or read as a date part, which the checks
    above therefore never saw. The filter runs as written (M222), so its engine reads every name in
    it, and the checks read only the parse: sqlglot drops `secret` from `list_reverse_sort(xs,
    secret)` and `decode(blob, secret)`, and reads it as a date part in `date_diff(secret, a, b)`,
    where DuckDB reads a column the policy may not hold (Codex's review of #193).

    Each name is accounted for where it stands, never across the filter: counted by word, a
    keyword kept in one place stood in for a name dropped in another, `first.all` beside a `UNION
    ALL` and a `NULLS FIRST` (Codex's tenth review of #193), and a word the reprint adds or repeats
    could do the same (its twelfth). A word is accounted for by a name the parse holds at its own
    offset (sqlglot records one on every Identifier it builds from the text). One without is
    excused only by its own place: a word the engine reserves, not after a dot (`_reserved_apart`);
    a place where a fresh name in its stead does not parse, which only a keyword fits; a struct
    literal's field, a name the filter gives; or a place where the fresh name prints and one print
    of the word goes, so the parse held the word there as a node of its own (`SYSDATE` as the
    call). A quoted name is excused by none but the field. A place that holds the fresh name as a
    date part, outside EXTRACT and an INTERVAL, which are keywords in every engine, excuses no
    word: the engine reads a bare one there as a column. That too is decided where the word
    stands: a quoted 'day' as the unit beside a column `day` the policy holds refused the filter
    while the date parts were counted by word (Codex's fifteenth review of #193). A function's
    name is left out: it reads no data."""
    # A keyword the parser takes as an identifier is a name too: `comment` tokenizes as COMMENT,
    # and DuckDB reads `date_diff(comment, a, b)` as the column (Codex's second review of #193).
    # A type's name among them is left to `_keywords_dropped`, which probes it where it stands with
    # every other keyword, and kept for the date-part check, which `date_diff(date, a, b)` would
    # otherwise pass.
    parser = sqlglot.Dialect.get_or_raise(dialect).parser_class
    named = _NAME_TOKENS | parser.ID_VAR_TOKENS
    counted = named - parser.TYPE_TOKENS
    tree = _parsed(filt, dialect)

    def names(text: str) -> list:
        tokens = sqlglot.tokenize(text, read=dialect)
        return [(i, t) for i, t in enumerate(tokens) if t.token_type in named
                and not (i + 1 < len(tokens) and tokens[i + 1].token_type is TokenType.L_PAREN)]

    tokens = sqlglot.tokenize(filt, read=dialect)
    places = token_places(filt, dialect)
    held = {place[0] for node in tree.find_all(exp.Identifier) if (place := placed(node, places)) is not None}
    fresh = _fresh_name(filt)

    def printed(expression: exp.Expression, word: str) -> int:
        return sum(1 for _, t in names(expression.sql(dialect=dialect)) if t.text.casefold() == word)

    lost = set()
    for i, t in names(filt):
        word = t.text.casefold()
        if t.token_type not in counted or t.start in held:
            continue
        quoted = t.token_type is TokenType.IDENTIFIER  # a name wherever it stands
        if not quoted and _reserved_apart(tokens, i, dialect):
            continue
        probe = _probe(filt, t, fresh, dialect)
        if probe is None:
            if not quoted:
                continue  # a place only a keyword fits
        elif _a_field_of(probe, fresh):
            continue  # a struct literal's field, a name the filter gives, not reads
        elif not quoted and fresh not in _date_parts(probe) and printed(probe, fresh) and (
                printed(_raw(filt, dialect), word) > printed(probe, word)):
            continue  # held as a node of its own here (`SYSDATE` as the call it is), printed in its place
        lost.add(word)
    return sorted(lost | set(_keywords_dropped(filt, dialect, counted)))


def _date_parts(tree: exp.Expression) -> set[str]:
    """The words the parse holds as date parts, outside EXTRACT and an INTERVAL. A date part holds
    its text; a MAP key read as a lambda's parameter holds the parameter's Identifier
    (`as_duckdb_reads`), a name the lambda declares. A collation's name is a Var too, in COLLATE's
    place, and names no column (Codex's thirteenth review of #193)."""
    return {v.name.casefold() for v in tree.find_all(exp.Var) if isinstance(v.this, str)
            and not _in_extract_or_interval(v)
            and not (isinstance(v.parent, exp.Collate) and v.arg_key == "expression")}


def _raw(filt: str, dialect: str) -> exp.Expression:
    """The filter's own parse, compared with a probe's, which is parsed the same way."""
    return _where(filt, dialect)


def _where(text: str, dialect: str) -> exp.Expression:
    """`text` parsed as the WHERE it stands in, where a name cannot follow a predicate as its
    alias: alone, `id mnemiq_name_probe` is `id` aliased, so ISNULL's place took a name and
    `id ISNULL` refused its table's reads and writes (Codex's sixteenth review of #193)."""
    return parse_one(f"SELECT 1 FROM {_SUBJECT} WHERE {text}", read=dialect)


def _a_field_of(probe: exp.Expression, fresh: str) -> bool:
    """Whether `fresh` stands in the probe as a struct literal's field: `{X: 1}`, whose field the
    parse rebuilds without an offset and the reprint prints as a string."""
    return any(isinstance(e, exp.PropertyEQ) and isinstance(e.this, exp.Identifier) and e.this.name == fresh
               for struct in probe.find_all(exp.Struct) for e in struct.expressions)


def _in_extract_or_interval(var: exp.Var) -> bool:
    return (isinstance(var.parent, exp.Extract) and var.arg_key == "this") or isinstance(
        var.parent, (exp.Interval, exp.IntervalSpan))


def _fresh_name(filt: str) -> str:
    fresh = "mnemiq_name_probe"
    while fresh in filt.casefold():
        fresh += "_"
    return fresh


def _probe(filt: str, token, fresh: str, dialect: str) -> exp.Expression | None:
    """The filter parsed again with `fresh` in the token's place, or None where it does not parse:
    a place only a keyword fits."""
    try:
        return _where(filt[:token.start] + fresh + filt[token.end + 1:], dialect)
    except sqlglot.errors.ParseError:
        return None


def _reserved_apart(tokens, i: int, dialect: str) -> bool:
    """Whether token `i` is a word its engine reserves, not after a dot: one the engine reads as a
    keyword wherever it stands, so no name (`reserved_words`). After a dot Postgres and DuckDB read
    it as a column label (`e.all`); before one it is no qualifier either grammar takes."""
    after_a_dot = i > 0 and tokens[i - 1].token_type is TokenType.DOT
    return not after_a_dot and reserved(tokens[i].text, dialect)


def _keywords_dropped(filt: str, dialect: str, counted) -> list[str]:
    """Each word in the filter's text the count leaves out, a type's name or any other keyword,
    standing where its parse holds no name: sqlglot drops `date` from `decode(blob, date)` (Codex's
    third review of #193) and `values` from `decode(blob, values)` (its fourth), where DuckDB reads
    the column. Every keyword, not a list of them: `values` is neither a name nor a type to the
    parser, and a list of the ones found is the next one missed.

    Not counted against the reprint, which respells types in ways no count absorbs (`DECIMAL` as
    `DECIMAL(18, 3)`, Oracle's `DATE '2020-01-01'` as TO_DATE): counted, 37 of the 286 casts
    DuckDB accepts were refused. So the filter is parsed again with a fresh name in each one's
    place. A place that drops a name drops that one too; a column's or a type's place keeps it;
    and a place only the keyword fits, an operator's or a multi-word type's, does not parse. A
    place that holds the fresh name as a date part reads no column either, though the name
    prints: sqlglot holds `values` in `date_diff(values, a, b)` as one, and DuckDB reads the
    column (Codex's fourteenth review of #193). A word
    is read from the text where the token stands, so a string's contents are never one. A name
    directly before a parenthesis, a brace or a string is a call, a type's parameters, a
    constructor or a typed literal, never a column, and is left alone: a fresh name before the
    brace of `MAP {1: x}` is dropped, which refused every map literal."""
    fresh = _fresh_name(filt)
    tokens = sqlglot.tokenize(filt, read=dialect)
    dropped = []
    for i, t in enumerate(tokens):
        if t.token_type in counted or not _WORD.fullmatch(filt[t.start:t.end + 1]) or (
                i + 1 < len(tokens) and tokens[i + 1].token_type in _NOT_A_COLUMN_AFTER) or (
                _reserved_apart(tokens, i, dialect)):
            continue
        probe = _probe(filt, t, fresh, dialect)
        if probe is None:
            continue
        if fresh not in probe.sql(dialect=dialect).casefold() or fresh in _date_parts(probe):
            dropped.append(t.text.casefold())
    return dropped


def _lost_names(filt: str, table: str, dialect: str) -> Refusal | None:
    """The refusal for a filter whose text names what its parse does not read (`_unaccounted_names`),
    after the conversion check, whose advice is the more useful where both apply. The caller is
    told only that the policy is not valid; the names go to the operator's log."""
    lost = _unaccounted_names(filt, dialect)
    if not lost:
        return None
    logger.warning("the row filter for %r names %s, which the parse does not read as a column or a "
                   "table; write a date part or a constant quoted", table, lost)
    return Refusal(
        code=RefusalCode.INVALID_ROW_FILTER,
        message=f"The row-access policy for {table!r} is not a valid predicate.",
        subject=table,
    )


def _names_in(ast: exp.Expression) -> frozenset[str]:
    """Every table and alias a statement names, lowercased: in scope for a filter placed in it (a
    write's target, in the copy of its admitted rows), and counted for one placed in its own derived
    table (a read) too, which only refuses more."""
    names = {table.name.lower() for table in ast.find_all(exp.Table) if table.name}
    names |= {alias.this.name.lower() for alias in ast.find_all(exp.TableAlias) if isinstance(alias.this, exp.Identifier)}
    return frozenset(names)


def _a_word_read_as_a_column(filt: str, table: str, dialect: str, policy: AccessPolicy,
                             columns, executes_as: str | None = None,
                             outer: frozenset[str] = frozenset(),
                             live: dict | None = None) -> Refusal | None:
    """The refusal for a filter whose text holds bare a word its engine reads as a same-named
    column of a table in the filter's scope, where the parse reads a function or a literal, so
    the checks above never saw the column (M225). The filter runs as written (M222), so the
    engine binds the column: on DuckDB `current_catalog = 'allow'` filtered by a column of that
    name, and on SQLite and Oracle `true = 'x'` did (M230's words). M194's rule for a statement,
    with the filtered table's columns and the policy's columns of every table its subqueries read.
    The caller is told only that the policy is not valid; the words go to the operator's log."""
    from mnemiq.sql.guard import function_words, words_read_as_columns  # guard imports scope, which imports this module's peers

    engine = (executes_as or dialect).lower()
    try:
        wrapped = _parsed(filt, dialect, wrapped=True)
    except Exception:  # noqa: BLE001 -- unparseable is the validator's refusal, made before this runs
        return None
    from mnemiq.sql.guard import a_table_named_in_text

    try:  # M232, read off the text as written, which the engine runs
        aliased = a_table_named_in_text(filt, dialect, outer)
    except sqlglot.errors.SqlglotError:
        aliased = "(the text could not be read)"  # it parsed, so this is not expected: refused
    if aliased is not None:
        logger.warning("the row filter for %r reads the table named %r through a word the parse reads "
                       "as a function, literal or type; give the table another alias", table, aliased)
        return Refusal(
            code=RefusalCode.INVALID_ROW_FILTER,
            message=f"The row-access policy for {table!r} is not a valid predicate.",
            subject=table,
        )
    schema = policy.policy_schema or {}

    def columns_of(key: str) -> set[str]:
        # The snapshot's columns of `key`, and the live table's (M225): the snapshot can lag the
        # source, and a column it does not list the engine still reads. Only ever added, never granted.
        return ({c.lower() for k, names in schema.items() if k.lower() == key.lower() for c in names}
                | {c.lower() for k, names in (live or {}).items() if k.lower() == key.lower() for c in names})

    taken = {c.lower() for c in columns} | columns_of(table)
    for read in base_tables(wrapped, engine):
        if object_key(read) != _SUBJECT:
            taken |= columns_of(object_key(read))
    try:
        words = words_read_as_columns(filt, engine, taken, dialect)
    except sqlglot.errors.SqlglotError:
        words = ["(the text could not be tokenized)"]  # it parsed, so this is not expected: refused
    if not words:
        return None
    # PostgreSQL's `user`, `current_date` and the rest are the function wherever they stand bare, never a column of a
    # table in scope (`guard._FUNCTION_WORDS`): the policy meant the column, which is written quoted.
    functions = [word for word in words if word in function_words(engine)]
    if functions:
        logger.warning("the row filter for %r names %s bare, which %s reads as its own function wherever the word "
                       "stands unquoted, never the column of that name a table in its scope has; to filter on the "
                       "column, quote it in the policy as it is stored (%s for a column stored in lower case)",
                       table, functions, engine_name(engine), ", ".join(f'"{word}"' for word in functions))
    others = [word for word in words if word not in functions]
    if others:
        logger.warning("the row filter for %r names %s bare, which %s reads as a column of a table in its "
                       "scope where the parse reads a function or a literal; quote the column, or write "
                       "the function as a call", table, others, engine)
    return Refusal(
        code=RefusalCode.INVALID_ROW_FILTER,
        message=f"The row-access policy for {table!r} is not a valid predicate.",
        subject=table,
    )


def _without_a_closing_semicolon(filt: str, dialect: str) -> str:
    """The filter's text less a closing `;`, which its parse ignores and a parenthesised
    predicate cannot hold. Any other `;` is a second statement, and the parse refused it."""
    tokens = sqlglot.tokenize(filt, read=dialect)
    if tokens and tokens[-1].token_type is TokenType.SEMICOLON:
        return filt[: tokens[-1].start]
    return filt


def with_filters_held(tree: exp.Expression, registry: dict[str, str] | None = None,
                      dialect: str = "duckdb") -> tuple[exp.Expression, dict[str, str]]:
    """A copy of `tree` with each row filter the rewrite placed held out of it: the filter's parse
    swapped for a placeholder column, and the text each placeholder stands for, which `as_written`
    puts back once the copy is printed (M222). The placeholder survives the deciders' print and
    re-read in every engine an adapter executes as, where a filter's parse does not. Fresh names
    each call, so no statement can spell one in advance. A federation's `registry` expands the
    text's tables as `expand_tables` expands the tree's (`_expanded`), in the filter's `dialect`."""
    tree = tree.copy()
    held = [node for node in tree.walk() if is_marked(node, _AS_WRITTEN)]
    texts: dict[str, str] = {}
    for node in held:
        name = f"mnemiq_row_filter_{secrets.token_hex(8)}"
        texts[name] = _expanded(marked(node, _AS_WRITTEN), registry or {}, dialect)
        node.replace(exp.column(name))
    return tree, texts


def _expanded(text: str, registry: dict[str, str], dialect: str) -> str:
    """`text` with each `catalog.table` it reads written `catalog.schema.table`, as `expand_tables`
    writes a federated statement's tree, so a filter's own subquery names what DuckDB can find. The
    catalog, as written, quotes kept, is replaced where the parse found it, by what `expand_tables` would print there, and
    the result is read back: it must parse to the expanded tree, or ValueError."""
    tree = _parsed(text, dialect)
    spans = []
    for table in tree.find_all(exp.Table):
        db = table.args.get("db")
        if table.text("db") not in registry or table.args.get("catalog"):
            continue
        place = placed(db, token_places(text, dialect))
        if place is None:
            raise ValueError("a federated filter's catalog has no place in its text")
        segment = db.sql(dialect=dialect) + "." + exp.to_identifier(registry[db.name]).sql(dialect=dialect)
        spans.append((place[0], place[1] + 1, segment))
    if not spans:
        return text
    out = text
    for start, end, segment in sorted(spans, reverse=True):
        out = out[:start] + segment + out[end:]
    expected = tree.copy()
    expand_tables(expected, registry)
    if _parsed(out, dialect) != expected:
        raise ValueError("a federated filter's tables did not expand as its statement's did")
    return out


def as_written(sql: str, texts: dict[str, str], dialect: str) -> str:
    """`sql`, printed from a tree `with_filters_held`, with each placeholder replaced by its
    filter's text as written: in parentheses, and closed on a new line so that a line comment in
    the text ends there. Raises ValueError unless every placeholder printed exactly once, as a
    condition of a WHERE joined to the rest by AND alone, which is where the rewrite puts a filter
    and where parentheses give it the meaning the parse had. Anywhere else (under a NOT, an OR, a
    comparison a printer added) the text would not mean what was validated."""
    if not texts:
        return sql
    if sorted(_PLACEHOLDER.findall(sql)) != sorted(texts):
        raise ValueError("a row filter did not print exactly once")
    standing = [c.name for c in parse_one(sql, read=dialect).find_all(exp.Column)
                if c.name in texts and not c.table and _a_where_conjunct(c)]
    if sorted(standing) != sorted(texts):
        raise ValueError("a row filter printed where it is not a condition of a WHERE")
    return _PLACEHOLDER.sub(lambda m: f"({texts[m.group(0)]}\n)", sql)


def _a_where_conjunct(node: exp.Expression) -> bool:
    parent = node.parent
    while isinstance(parent, (exp.Paren, exp.And)):
        parent = parent.parent
    return isinstance(parent, exp.Where)


# Conversions that raise on a value they cannot read (M159). A row filter runs over every row of
# its table, the ones it removes included, so one bad value in a hidden row fails every question on
# the table, and the error can quote that value. sqlglot's typed parses, and Oracle's conversions it
# leaves untyped. TRY_CAST and a DEFAULT ... ON CONVERSION ERROR clause do not raise.
_PARSES = (exp.ToNumber, exp.StrToDate, exp.StrToTime)
_UNTYPED_CONVERSIONS = frozenset({"to_binary_double", "to_binary_float", "to_timestamp_tz",
                                  "to_dsinterval", "to_yminterval"})
# Text read as JSON, which DuckDB refuses on malformed text and quotes ("Input: ..."): every
# scalar JSON reader in `duckdb_functions()` that does so in 1.5.4, measured, by how sqlglot parses
# it (a test re-measures the list, at the arguments it knows for each reader). Oracle's JSON functions default to NULL ON ERROR, so this is
# DuckDB's alone. Safe over a column the snapshot types JSON, or over `TRY_CAST(value AS JSON)`.
_JSON_PARSES = (exp.JSONExtract, exp.JSONExtractScalar, exp.ParseJSON, exp.JSONKeys, exp.JSONType)
_UNTYPED_JSON_PARSES = frozenset({
    "from_json", "from_json_strict", "json_array_length", "json_contains", "json_deserialize_sql",
    "json_exists", "json_merge_patch", "json_pretty", "json_structure", "json_transform",
    "json_transform_strict", "json_value"})
# The strict transforms raise where a WELL-FORMED value does not fit the structure asked for, and
# quote it (measured: `json_transform_strict(attrs, '{"a":"INTEGER"}')` over a JSON column whose
# `a` holds text; `json_transform` gives NULL there), so a typed column does not make them safe
# (Codex's review of #160). Only a constant cannot fail on a row.
_STRICT_JSON_TRANSFORMS = frozenset({"from_json_strict", "json_transform_strict"})
# A comparison converts a text column to the other side's type, row by row, in both engines:
# DuckDB on `=`, `<>` and IN (its ordering comparisons refuse at bind, on no row's value), Oracle
# on every comparison (an implicit TO_NUMBER or TO_DATE). Seen only where the snapshot types both
# sides; an untyped column compared to a number is not.
_COMPARISONS = (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.NullSafeEQ,
                exp.NullSafeNEQ, exp.In, exp.Between)
_ARITHMETIC = (exp.Add, exp.Sub, exp.Mul, exp.Div, exp.Mod, exp.IntDiv)
_INTEGER_RANK = {exp.DataType.Type.TINYINT: 1, exp.DataType.Type.SMALLINT: 2,
                 exp.DataType.Type.INT: 3, exp.DataType.Type.BIGINT: 4,
                 exp.DataType.Type.INT128: 5}
# Every value of these renders as text, so a cast of one to unbounded text cannot fail (DuckDB).
_RENDERS_AS_TEXT = (set(_INTEGER_RANK) | exp.DataType.NUMERIC_TYPES | exp.DataType.TEMPORAL_TYPES
                    | exp.DataType.TEXT_TYPES | {exp.DataType.Type.BOOLEAN})
# Each engine's non-raising spelling, as the refusal names it. Oracle's DEFAULT clause is kept by
# sqlglot on CAST and TO_NUMBER only: given a format argument, `CAST(d AS DATE DEFAULT NULL ON
# CONVERSION ERROR, 'YYYY-MM-DD')` is read as TO_DATE and rendered without the clause, and
# TO_DATE's own DEFAULT does not parse.
_SAFE_FORM = {
    "duckdb": ("TRY_CAST(value AS type), which gives NULL where the value does not convert "
               "(for JSON, read from TRY_CAST(value AS JSON), and json_transform rather than "
               "json_transform_strict)"),
    "oracle": ("CAST(value AS type DEFAULT NULL ON CONVERSION ERROR) with no format argument, or "
               "TO_NUMBER(value DEFAULT NULL ON CONVERSION ERROR)"),
}


def _cast_cannot_fail(source: str | None, to: exp.DataType, engine: str) -> bool:
    """Whether every value of a column typed `source` converts to `to` without error."""
    if source is None:
        return False  # the snapshot did not say: unknown, and refused
    try:
        known = exp.DataType.build(source, dialect=engine)
    except Exception:
        return False
    if known == to:
        return True
    if known.this in _INTEGER_RANK and to.this in _INTEGER_RANK:
        return _INTEGER_RANK[known.this] <= _INTEGER_RANK[to.this]
    return (engine == "duckdb" and to.this in (exp.DataType.Type.TEXT, exp.DataType.Type.VARCHAR)
            and not to.expressions and known.this in _RENDERS_AS_TEXT)


# A value that is one of several branches: CASE, COALESCE (IFNULL and NVL parse to it), IF.
_BRANCHED = (exp.Case, exp.Coalesce, exp.If)


def _branches(value: exp.Expression) -> list[exp.Expression]:
    """The values a branched expression can be, its conditions left out."""
    if isinstance(value, exp.Case):
        default = value.args.get("default")
        return ([branch.args["true"] for branch in value.args.get("ifs", [])]
                + ([default] if default is not None else []))
    if isinstance(value, exp.If):
        return [branch for branch in (value.args.get("true"), value.args.get("false"))
                if branch is not None]
    return [value.this, *value.expressions]


_READER_LOCK = threading.Lock()
_READER = None


def _duckdb(sql: str, params=()):
    """One value from DuckDB's own reading of a constant expression, through mnemiq's local-only
    door (M107): what a literal or a cast means is the engine's to say, not Python's."""
    global _READER
    from mnemiq.duckdb_extensions import connect_duckdb

    with paused(), _READER_LOCK:  # a shared reader's wait is not the decider's work (M227)
        if _READER is None:
            _READER = connect_duckdb(local_only=True)
        return _READER.execute(sql, list(params)).fetchone()[0]


def _duckdb_rows(sql: str, params=()):
    """Every row of a catalogue question put to the same local-only reader."""
    global _READER
    from mnemiq.duckdb_extensions import connect_duckdb

    with paused(), _READER_LOCK:  # a shared reader's wait is not the decider's work (M227)
        if _READER is None:
            _READER = connect_duckdb(local_only=True)
        return _READER.execute(sql, list(params)).fetchall()


def _json_text(text: str) -> bool:
    """Whether a literal is JSON as DuckDB reads it: asked of DuckDB's own `json_valid`, since
    it is DuckDB's reader that fails on the row. Python's grammar differs both ways (it takes a
    lone surrogate escape DuckDB refuses; it refuses `[1,]` and `-NaN`, which DuckDB reads: the
    review gate and Codex's fourth review of #160), and `json_valid` agreed with
    `json_extract_string` on every literal measured. Through mnemiq's own door, local-only (the
    JSON functions are built in, so nothing is fetched; M107). Without the driver, Python's
    reader with every object pair kept and the result encoded, the stricter side."""
    try:
        return bool(_duckdb("SELECT json_valid($1)", [text]))
    except Exception:  # noqa: BLE001 -- no DuckDB here: Python's reader stands in
        try:
            json.dumps(json.loads(text, object_pairs_hook=lambda pairs: pairs),
                       ensure_ascii=False).encode("utf-8")
        except (ValueError, UnicodeEncodeError):
            return False
        return True


def _json_cannot_fail(source, type_of, engine: str, *, chosen_by_the_row: bool = False) -> bool:
    """Whether the text a JSON function reads is already JSON, or NULL where it is not.

    `chosen_by_the_row`: the source is one branch of a CASE, COALESCE or IF, so the row's data
    decides whether it is read. A constant at the top is read on every row and fails every read
    at once, which the operator sees; on a branch it fails on the rows that take the branch,
    which can be the hidden ones (the review gate on #160), so there a constant is safe only
    where it is JSON.
    """
    while isinstance(source, exp.Paren):
        source = source.this  # `(attrs)` is `attrs` (Codex's second review of #160)
    if source is None or isinstance(source, exp.Null):
        return True
    if not _reads_a_column(source) and not chosen_by_the_row:
        return True  # a constant cannot fail on a row
    if isinstance(source, exp.Literal):
        return source.is_string and _json_text(source.this)
    if isinstance(source, exp.Cast):  # TryCast is a Cast
        if source.to.this != exp.DataType.Type.JSON:
            # To any other type it is text again, which the reader parses: `TRY_CAST(region AS
            # VARCHAR)` raised as `region` does (Codex's review of #160).
            return False
        # TRY_CAST: NULL where the text is not JSON. CAST: JSON where what is cast is.
        return isinstance(source, exp.TryCast) or _json_cannot_fail(
            source.this, type_of, engine, chosen_by_the_row=True)
    if isinstance(source, _BRANCHED):
        # `COALESCE(attrs, '{}'::JSON)`: JSON on every branch, so JSON whichever is taken.
        return all(_json_cannot_fail(branch, type_of, engine, chosen_by_the_row=True)
                   for branch in _branches(source))
    known = _known_type(source, type_of, engine)
    if known is not None and known.this not in exp.DataType.TEXT_TYPES:
        # A value of a known non-text type, JSON itself or a number, a boolean, a date, a list, a
        # struct, a subquery of one of those: serialised to JSON, never parsed (measured,
        # `json_contains(COALESCE(attrs, []), '1')` runs; Codex's fifth review of #160).
        return True
    if not isinstance(source, exp.Column):
        return False
    known = type_of(source)
    try:
        return known is not None and exp.DataType.build(known, dialect=engine).this == (
            exp.DataType.Type.JSON)
    except Exception:
        return False


def _branch_type(value, type_of, engine: str) -> exp.DataType | None:
    """The type of a branched value, from its branches: measured on DuckDB, NULL and a text
    literal take the other branches' type (`CASE WHEN c THEN 7 ELSE 'b' END` is INTEGER, and
    converts a text column it is compared with), a text column beside a number is a bind fault
    on no row's value, and the rest share a type. Unknown where any branch's type is. Measured
    on Oracle too: a mixed CASE or COALESCE is ORA-00932 at parse. Oracle's NVL is not read
    here as Oracle types it (its leading argument's type, the other converted row by row):
    `_nvl_converts_a_text_column` refuses that conversion before this typing is consulted, so a
    mixed NVL reads as text here only on a filter already refused, and a text-led NVL compared
    with a number (`NVL(region, id) = 7`, ORA-01722 on the hidden row) is caught through
    `_converts_a_text_column`. A value whose every branch is a text literal or NULL is text, not
    a literal: DuckDB types it VARCHAR (measured: beside a number it is the bind fault, and an
    outer CASE holding it beside a text column stays text, so the outer value is refused where
    a comparison converts it; Codex's third review of #160)."""
    known, literal = [], False
    for branch in _branches(value):
        while isinstance(branch, exp.Paren):
            branch = branch.this  # `(NULL)` is NULL (Codex's fourth review of #160)
        if isinstance(branch, exp.Null):
            continue
        if isinstance(branch, exp.Literal) and branch.is_string:
            literal = True
            continue
        typed = _known_type(branch, type_of, engine)
        if typed is None:
            return None
        known.append(typed)
    # On DuckDB a JSON branch makes the whole value JSON, the other branches converted to it row
    # by row (measured: `COALESCE(attrs, region)` is JSON, and malformed text on the row that
    # takes region; Codex's fourth review of #160). The walk refuses that mix at the branched
    # node itself, on DuckDB, through `_coerces_to_json`; the typing below reads a JSON branch
    # beside text as text, which only a comparison visited earlier in the walk consults, and a
    # refusal there or at the node is a refusal either way.
    text = [typed for typed in known if typed.this in exp.DataType.TEXT_TYPES]
    if text:
        return text[0]
    if known:
        return known[0]
    return exp.DataType.build("VARCHAR") if literal else None


# DuckDB's calls that return JSON, typed by name so nothing runs (Codex's nineteenth review of
# #160: `list_contains([region], to_json(id))`, `region = to_json(id)`, a CASE between them and
# `[to_json(id)] = [region]` were of unknown type on the call's side and approved, where DuckDB
# unifies the text to JSON and parses it). By sqlglot's node where it has one, by name where
# it does not: the names the local reader's own catalogue lists with a JSON or JSON[] return
# (`_json_returners`; twelve on 1.5.4, the typed list below where the catalogue cannot be
# asked). `json_transform`, `from_json` and `json_value` are not among them: the first two
# return the structure they are asked for, the third VARCHAR, and typed JSON they would pass
# beside a JSON value where they return text (the review gate on the twenty-first round, twice).
# A name the catalogue does not list, a source-defined function among them, is unknown here,
# and unknown beside text is not refused, since that would refuse `lower(region) = 'x'` (the
# residual; the review gate on the twentieth round).
_JSON_CALL_NODES = (exp.JSONExtract, exp.JSONObject, exp.JSONArray, exp.JSONArrayAgg,
                    exp.JSONObjectAgg, exp.ParseJSON)
_JSON_RETURNERS_KNOWN = frozenset({"to_json", "row_to_json", "array_to_json", "json_quote",
                                   "json_object", "json_array", "json_merge_patch",
                                   "json_extract", "json_extract_path", "json_structure",
                                   "json_serialize_sql", "json_serialize_plan"})
_JSON_RETURNERS: frozenset[str] | None = None
_JSON_EXTRACTS = frozenset({"json_extract", "json_extract_path"})
# The json extension's aggregate macros, which the catalogue lists with no return type (Codex's
# twenty-second review of #160: `region = (SELECT json_group_array(id) FROM claim)` approved,
# region parsed as JSON on the row): typed JSON by name.
_JSON_MACROS = frozenset({"json_group_array", "json_group_object", "json_group_structure"})
# The extracts that return text, VARCHAR or VARCHAR[] by the path's shape (the same review:
# `(attrs ->> '$.a') = 7` approved, the text converted to a number on the row).
_TEXT_EXTRACT_NODES = (exp.JSONExtractScalar,)
_TEXT_EXTRACT_NAMES = frozenset({"json_extract_string", "json_extract_path_text"})


def _json_returners() -> frozenset[str]:
    """The calls the local reader's catalogue answers with JSON or JSON[] (any overload), the
    typed list where the catalogue cannot be asked (logged: a missing name is an approval)."""
    global _JSON_RETURNERS
    if _JSON_RETURNERS is None:
        try:
            rows = _duckdb_rows("SELECT DISTINCT lower(function_name) FROM duckdb_functions() "
                                "WHERE return_type IN ('JSON', 'JSON[]')")
            _JSON_RETURNERS = (frozenset(name for (name,) in rows) or _JSON_RETURNERS_KNOWN) | _JSON_MACROS
        except Exception:  # noqa: BLE001 -- the catalogue could not be asked: the typed list
            logger.warning("DuckDB's catalogue could not be asked which calls return JSON; "
                           "the typed list stands in (M159)")
            _JSON_RETURNERS = _JSON_RETURNERS_KNOWN | _JSON_MACROS
    return _JSON_RETURNERS


def _call_name(node: exp.Expression) -> str | None:
    """The name of the call the engine makes, lowercased, whether sqlglot parses it as `Anonymous`
    or gives it a node of its own; None for anything not a call. sqlglot promotes calls to nodes of
    their own between releases (30.29 parses `from_json` as `exp.FromJson`, which 30.12 left
    `Anonymous`), so a name matched on `Anonymous` alone lets a promoted call walk past the check
    that names it, which fails open (M228)."""
    if isinstance(node, exp.Anonymous):  # first: `Anonymous` is itself a `Func`
        return node.name.lower()
    if isinstance(node, exp.Func):
        return node.sql_name().lower()
    return None


def _call_args(node: exp.Expression) -> list[exp.Expression]:
    """A call's arguments in order: `Anonymous` keeps them in `expressions`, a node of its own in
    its named args, in the order the node declares them (`FromJson`: this, expression, options)."""
    if isinstance(node, exp.Anonymous):
        return list(node.expressions)
    args: list[exp.Expression] = []
    for key in node.arg_types:
        value = node.args.get(key)
        if isinstance(value, list):
            args.extend(v for v in value if isinstance(v, exp.Expression))
        elif isinstance(value, exp.Expression):
            args.append(value)
    return args


def _is_json_call(node: exp.Expression) -> bool:
    return isinstance(node, _JSON_CALL_NODES) or (
        isinstance(node, exp.Anonymous) and node.name.lower() in _json_returners())


def _is_text_extract(node: exp.Expression) -> bool:
    return isinstance(node, _TEXT_EXTRACT_NODES) or (
        isinstance(node, exp.Anonymous) and node.name.lower() in _TEXT_EXTRACT_NAMES)


def _scalar_projections(node: exp.Expression) -> list[exp.Expression] | None:
    """A scalar subquery's one projection per branch, unaliased, else None: one for a SELECT,
    one per branch of a set operation (Codex's twenty-third review of #160: `(SELECT attrs ...
    UNION ALL SELECT attrs ... LIMIT 1)` was unknown, and JSON beside text approved). A bare
    SELECT or set operation reads the same, never wrapped in a Subquery of its own, which would
    re-parent the live node and cut it off from the filter's tree (the review gate on the
    twenty-seventh round: a correlated column in a branch lost its SELECT's enclosing one)."""
    columns = _set_columns(node)
    return columns[0] if columns is not None and len(columns) == 1 else None


def _set_columns(node: exp.Expression) -> list[list[exp.Expression]] | None:
    """A query's projections by position, one list per output column holding each branch's
    expression: a SELECT's own, a set operation's per branch, a VALUES list's per row (`region
    = (VALUES (1))` was unknown, and the text converted on the row: Codex's twenty-fifth review
    of #160); None where the branches' widths differ or a branch is no query."""
    if isinstance(node, exp.Subquery):
        node = node.this
    if not isinstance(node, (exp.Select, exp.SetOperation, exp.Values)):
        return None
    rows, pending = [], [node]
    while pending:
        query = pending.pop()
        while isinstance(query, (exp.Subquery, exp.Paren)):
            query = query.this  # a parenthesised branch, `((SELECT ...) UNION ALL (SELECT ...))`
        if isinstance(query, exp.SetOperation):
            pending.extend((query.right, query.left))
        elif isinstance(query, exp.Select) and query.selects:
            rows.append([projection.unalias() for projection in query.selects])
        elif isinstance(query, exp.Values) and query.expressions:
            rows.extend([list(row.expressions) for row in query.expressions if isinstance(row, exp.Tuple)])
        else:
            return None
    if not rows or any(len(row) != len(rows[0]) for row in rows):
        return None
    return [[row[position] for row in rows] for position in range(len(rows[0]))]


def _scalar_projection(node: exp.Expression) -> exp.Expression | None:
    """The first branch's projection (the walk's handle on the subquery), else None."""
    branches = _scalar_projections(node)
    return branches[0] if branches else None


def _subquery_type(node: exp.Expression, type_of) -> str | None:
    """A scalar subquery's type: its one projection's, each branch of a set operation typed and
    the branches unified as DuckDB unifies them (`typeof((SELECT id ... UNION ALL SELECT region
    ... LIMIT 1))` is VARCHAR, not the first branch's INTEGER: the review gate on the
    twenty-sixth round), None where a branch cannot be typed."""
    branches = _scalar_projections(node)
    if not branches:
        return None
    kinds = [_pure_type(branch, type_of) for branch in branches]
    if any(kind is None for kind in kinds):
        return None
    if len(set(kinds)) == 1:
        return kinds[0]
    try:
        # Unified as a set operation unifies, not as COALESCE does: DuckDB refuses
        # `COALESCE(NULL::INTEGER, NULL::VARCHAR)` and unions the two to VARCHAR.
        branches_sql = " UNION ALL ".join(f"SELECT NULL::{k} AS x" for k in kinds)
        return _duckdb(f"SELECT typeof(x) FROM ({branches_sql}) LIMIT 1")
    except Exception:  # noqa: BLE001 -- the branches cannot be unified by the probe: unknown
        return None


def _is_typed_call(node: exp.Expression) -> bool:
    """A call whose type is known here without running it: a JSON returner or a text extract."""
    return _is_json_call(node) or _is_text_extract(node)


def _extract_path(node: exp.Expression) -> exp.Expression | None:
    """The path argument of a JSON extract, or None where the call has none."""
    if isinstance(node, (exp.JSONExtract, exp.JSONExtractScalar)):
        return node.expression
    if isinstance(node, exp.Anonymous) and node.name.lower() in _JSON_EXTRACTS | _TEXT_EXTRACT_NAMES:
        return node.expressions[1] if len(node.expressions) > 1 else None
    return None


_SCALAR_PATH_TYPES = frozenset({"VARCHAR", "TEXT", "STRING", "CHAR", "BPCHAR"})


def _path_shape(path: exp.Expression | None, type_of) -> str | None:
    """Whether an extract's path makes it a scalar or a list, by the path's own type, as DuckDB
    decides it: one string literal (or a parsed JSON path) is a scalar, a list literal of string
    literals a list, a column or a cast by its declared type (a text column is one path, so
    `json_extract_string(attrs, region)` is one VARCHAR, where a list reading let `= 7` through
    and the engine converted the hidden row's value: Codex's twenty-sixth review of #160), and
    anything else is None: the reader cannot tell the shape without running the call."""
    while isinstance(path, exp.Paren):
        path = path.this
    if path is None or (isinstance(path, exp.Literal) and path.is_string) or isinstance(path, exp.JSONPath):
        return "scalar"
    if isinstance(path, exp.Array):
        return "list" if all(isinstance(e, exp.Literal) and e.is_string for e in path.expressions) else None
    declared = None
    if isinstance(path, exp.Column):
        declared = type_of(path)
    elif isinstance(path, exp.Cast):
        declared = path.to.sql(dialect="duckdb")
    if declared is None:
        return None
    declared = declared.strip().upper()
    if declared.endswith("[]"):
        return "list" if declared[:-2].split("(")[0] in _SCALAR_PATH_TYPES else None
    return "scalar" if declared.split("(")[0] in _SCALAR_PATH_TYPES else None


def _json_call_type(node: exp.Expression, type_of) -> str:
    """JSON (VARCHAR for a text extract), or the list of it for an extract whose path is a list
    (`json_extract(x, ['$.a'])` is JSON[] to DuckDB, and so is a column holding a list of paths;
    typed as a scalar it unified with `[region]` as a list of text would not: the review gate
    on the twentieth and twenty-first rounds). The path's shape is read by `_path_shape` off the
    ORIGINAL node, whose columns the resolver knows (a copy's are known to none, and read there
    a column path has no shape); a path the reader cannot read is refused by the walk, which
    reads the original too, before this type is relied on."""
    leaf = "VARCHAR" if _is_text_extract(node) else "JSON"
    return leaf + "[]" if _path_shape(_extract_path(node), type_of) == "list" else leaf


# The arrow sqlglot reads as a lambda outside the calls DuckDB hands one to (`attrs -> '$.a'`
# inside a call's arguments: Codex's nineteenth review of #160) is re-read as the JSON extract
# it is before any rule here runs (`reading.py`), so a Lambda reaching these rules is a lambda
# to DuckDB too, and the extract meets the JSON readers' rules as `json_extract(attrs, '$.a')`.


def _known_type(value, type_of, engine: str) -> exp.DataType | None:
    """`value`'s type where it is plain to see: a typed column, a literal, a cast, arithmetic, an
    interval, a list, a struct or a row, a scalar subquery's one projection, a branched value
    whose branches are typed, NULLIF's first argument (Codex's second review of #160). A call
    DuckDB answers with JSON is typed through `_pure_type`, as a `NULL::JSON`."""
    while isinstance(value, exp.Paren):
        value = value.this
    if isinstance(value, exp.Boolean):
        return exp.DataType.build("BOOLEAN")
    if isinstance(value, exp.DateStrToDate):  # Oracle's DATE '...' literal
        return exp.DataType.build("DATE")
    if isinstance(value, exp.Interval):
        return exp.DataType.build("INTERVAL")
    if isinstance(value, exp.Array):
        return exp.DataType(this=exp.DataType.Type.ARRAY)
    if isinstance(value, (exp.Struct, exp.Tuple)) or (
            isinstance(value, exp.Anonymous) and value.name.lower() == "row"):
        return exp.DataType(this=exp.DataType.Type.STRUCT)
    parameter = _lambda_parameter_type(value, type_of)  # a lambda's parameter, the element walked
    if parameter is not None and parameter is not _UNREADABLE:
        try:
            return exp.DataType.build(parameter, dialect=engine)
        except Exception:
            return None
    if isinstance(value, exp.Column):
        known = type_of(value)
        try:
            return None if known is None else exp.DataType.build(known, dialect=engine)
        except Exception:
            return None
    if isinstance(value, exp.Cast):
        return value.to
    if isinstance(value, exp.Subquery):
        inner = value.this
        if isinstance(inner, exp.Select) and len(inner.selects) == 1:
            return _known_type(inner.selects[0].unalias(), type_of, engine)
        return None  # a set operation's is typed through `_type_of_value`, by `_subquery_type`
    if isinstance(value, (exp.Nullif, exp.Max, exp.Min)):
        return _known_type(value.this, type_of, engine)
    if isinstance(value, exp.Nvl2):
        return _known_type(value.args["true"], type_of, engine)  # Oracle: its second argument's
    if isinstance(value, (exp.Count, exp.Sum, exp.Avg)):
        # A number of some width, which is all this reader's callers ask (text or not); the
        # width is `_duckdb_type`'s to tell, and it never reads this answer.
        return exp.DataType.build("DOUBLE")
    if isinstance(value, _BRANCHED):
        return _branch_type(value, type_of, engine)
    if isinstance(value, exp.Neg):
        return _known_type(value.this, type_of, engine)  # `-id` is id's type
    if isinstance(value, exp.Literal) and value.is_number or isinstance(value, _ARITHMETIC):
        return exp.DataType.build("DOUBLE")
    return None


def _coerces_to_json(node: exp.Expression, type_of, engine: str) -> bool:
    """DuckDB types a CASE, COALESCE or IF with a JSON branch as JSON and converts every other
    branch to JSON on the rows that take it: `COALESCE(attrs, region)`, `COALESCE(attrs, 'x')`
    and `IF(c, 'x', attrs)` are Malformed JSON on those rows (measured; Codex's fourth review
    of #160), with no JSON reader around them. So beside a JSON branch every branch must be JSON
    already, NULL, a literal that is JSON, or a value of a known type that is not text: a
    number, a boolean, a date, a list, a struct or a JSON-typed subquery is serialised, not
    parsed (measured, `COALESCE(attrs, 0)`, `COALESCE(attrs, [])`, `COALESCE(attrs, d)` run;
    Codex's fifth review). Text, and a value of unknown type, is parsed on the rows that take
    it."""
    return _values_coerce_to_json(_branches(node), type_of, engine)


def _untypable(value: exp.Expression, type_of, engine: str) -> bool:
    """Whether the value's type cannot be told (a call, a subquery with an aggregate) or cannot
    be read: asked of DuckDB's own grammar where DuckDB executes, of the reader here elsewhere."""
    if engine == "duckdb":
        kind = _duckdb_type(value, type_of)
        return kind is None or kind is _UNREADABLE
    return _type_of_value(value, type_of, engine) is None


def _type_of_value(value: exp.Expression, type_of, engine: str) -> exp.DataType | None:
    """A value's type as the reader here knows it, else as DuckDB types a pure expression (a
    list element or a struct field read out of a container, `[attrs][1]`, `({'a': attrs}).a`,
    which the reader does not follow; Codex's tenth review of #160)."""
    known = _known_type(value, type_of, engine)
    if known is not None or engine != "duckdb":
        return known
    if _scalar_projection(value) is not None:
        # A scalar subquery is its projection's type, the projection alone handed to the probe,
        # never the subquery, whose FROM would run (as `_duckdb_type` reads it): `region =
        # (SELECT json_group_array(id) FROM claim)` (Codex's twenty-second review of #160).
        kind = _subquery_type(value, type_of)
    else:
        kind = _pure_type(value, type_of)
    if kind is None:
        return None
    try:
        return exp.DataType.build(kind, dialect="duckdb")
    except Exception:  # noqa: BLE001
        return None


def _values_coerce_to_json(values, type_of, engine: str) -> bool:
    """`_coerces_to_json`'s reading over any values DuckDB unifies to one type: a branched
    value's branches, a list's elements, a map's keys or its values (Codex's ninth review of
    #160: `[attrs, region]` is JSON[], region parsed on every row), a list search's element and
    argument."""
    typed = [_type_of_value(value, type_of, engine) for value in values]
    if not any(known is not None and known.this == exp.DataType.Type.JSON for known in typed):
        return False
    return not all(
        (known is not None and known.this not in exp.DataType.TEXT_TYPES)
        or _json_cannot_fail(value, type_of, engine, chosen_by_the_row=True)
        for value, known in zip(values, typed))


# What may be handed to DuckDB to type: a value expression of columns, literals, casts,
# arithmetic, lists, structs, maps, branched values and the comparisons and boolean operators their
# conditions are made of, which binds without running anything once each column is a typed
# NULL. No function call, no subquery: typing those would evaluate policy text on the
# validator's connection (a table function reading a file, a subquery over a billion rows),
# which a validator must not do (the review gate on #160); their type is unknown here.
_PURE = (exp.Column, exp.Identifier, exp.Literal, exp.Boolean, exp.Null, exp.Paren, exp.Neg,
         exp.Cast, exp.DataType, exp.DataTypeParam, exp.ColumnDef,  # a UNION's or STRUCT's member
         exp.Interval, exp.Var, exp.DateStrToDate,
         exp.Case, exp.If, exp.Coalesce, exp.Nullif, exp.Array, exp.Struct, exp.PropertyEQ,
         exp.ToMap, exp.Map,  # `MAP {'a': attrs}`, `MAP(['a'], [attrs])` (the review gate)
         exp.Bracket, exp.Dot,  # `[attrs][1]`, `({'a': attrs}).a` (Codex's tenth review)
         exp.Tuple,  # `('a', 1)`, a row value, as `map_from_entries` takes them
         exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.And, exp.Or, exp.Not, exp.Is,
         exp.In, exp.Between, exp.Like, exp.ILike, *_ARITHMETIC)


def _pure_type(value: exp.Expression, type_of) -> str | None:
    """DuckDB's type for a pure value expression (`_PURE`: columns, literals, casts, arithmetic),
    each column replaced by a NULL of its snapshot type, so the expression binds and nothing
    runs; None for anything else, or where a column's type is not known."""
    while isinstance(value, exp.Paren):
        value = value.this
    if isinstance(value, exp.Column):
        # The value itself: its declared type, since replacing the root of the copy rebinds
        # nothing and the probe would ask DuckDB for a column with no FROM (the review gate on
        # the twenty-fourth round: `[region] = [(SELECT attrs FROM claim LIMIT 1)]` approved).
        return type_of(value)
    if _is_union_extract(value):
        return _union_member_type(value, type_of)
    # A call that returns JSON is a typed NULL to the probe, as a column is: nothing of it runs,
    # and what it holds (`to_json(id)` beside `[region]`) is JSON to DuckDB's unification.
    # A scalar subquery with one pure projection is that projection to the probe: `[region] =
    # [(SELECT json_group_array(id) FROM claim)]` (the review gate on the twenty-third round),
    # the projection alone handed over, never the subquery, whose FROM would run.
    json_calls = [node for node in value.walk() if _is_typed_call(node) or _scalar_projection(node) is not None
                  or _is_union_extract(node)]
    inside_a_json_call = {id(inner) for call in json_calls for inner in call.walk() if inner is not call}
    if not all(id(node) in inside_a_json_call or _is_typed_call(node) or _scalar_projection(node) is not None
               or _is_union_extract(node)
               or isinstance(node, (*_PURE, *_PURE_CALL_NODES, *_LAMBDA_CALL_NODES, exp.Lambda)) or (
               isinstance(node, exp.Anonymous)
               and node.name.lower() in _LIST_CONSTRUCTORS | _PURE_CALLS | _LAMBDA_CALLS)
               for node in value.walk()):
        return None
    # A MAP literal's keys are the Columns or the Vars `as_duckdb_reads` made them (`MAP {id: 1}`
    # is keyed by the column, MAP(INTEGER, INTEGER); the review gate on #160 found them typed as
    # names, and this typer re-read them for itself until round 54), typed below with the other
    # columns and parameters; a map whose struct sqlglot wraps otherwise, or an entry that is no
    # key-value pair, is not pure.
    for to_map in value.find_all(exp.ToMap):
        if not isinstance(to_map.this, exp.Struct):
            return None
        if not all(isinstance(item, exp.PropertyEQ) for item in to_map.this.expressions):
            return None
    # The types are read off the original nodes, which the resolver knows by identity; the
    # copy's are then replaced in the same traversal order.
    declared = [type_of(column) for column in value.find_all(exp.Column)
                if id(column) not in inside_a_json_call]
    if None in declared:
        return None
    # A lambda's parameter referenced inside the value but bound by a lambda outside it (a
    # part of the body probed on its own, `x[1]` or `x.k` as a comparison's side) is a typed
    # NULL of the element walked, as a column is; one bound inside the value DuckDB binds
    # itself. Read untyped, `list_filter([[attrs]], x -> x[1] = region)` was approved and
    # raised Malformed JSON on the row (the review gate on the forty-seventh round).
    free: dict[str, str] = {}
    for node in value.walk():
        if not isinstance(node, (exp.Identifier, exp.Column, exp.Var)) or node.args.get("table"):
            continue
        # The nearest lambda DECLARING the name, through every enclosing one: inside `y ->
        # ...` a reference bound by the outer `x -> ...` read only the nearest lambda and was
        # skipped, its parts and containers untyped (Codex's fortieth review of #160).
        lam = node.find_ancestor(exp.Lambda)
        while lam is not None and node.name not in {p.name for p in lam.expressions}:
            lam = lam.find_ancestor(exp.Lambda)
        if lam is None or any(n is lam for n in value.walk()):
            continue
        kind_of = _lambda_parameter_type(node, type_of)
        if kind_of is None or kind_of is _UNREADABLE:
            return None
        free[node.name] = kind_of
    typed_nulls = value.copy()
    for node in list(typed_nulls.walk()):
        if isinstance(node, (exp.Identifier, exp.Column, exp.Var)) and not node.args.get("table") and node.name in free:
            lam = node.find_ancestor(exp.Lambda)
            while lam is not None and node.name not in {p.name for p in lam.expressions}:
                lam = lam.find_ancestor(exp.Lambda)  # declared inside the copy: DuckDB binds it
            if lam is None:
                try:
                    node.replace(parse_one(_stand_in(free[node.name]), read="duckdb"))
                except Exception:  # noqa: BLE001 -- a type the reader cannot stand in for: unknown
                    return None
    if _is_typed_call(value):
        return _json_call_type(value, type_of)
    if _scalar_projection(value) is not None:
        return _subquery_type(value, type_of)
    # Typed calls first, so a scalar subquery inside one goes with it (the review gate on the
    # twenty-fourth round: typing it from the copy, whose nodes `type_of` does not know, made
    # the whole value unknown and disarmed the typed-call reading); then each scalar subquery
    # outside a typed call and outside another, typed from the ORIGINAL node's projection and
    # replaced in the copy in the same traversal order.
    # Each nested call is typed from the ORIGINAL node, as the subqueries below are: the copy's
    # columns are known to no resolver, so a column path there read as no shape and the call
    # fell to the scalar leaf (the review gate on the thirtieth round). Same traversal order.
    nested = list(value.find_all(*_JSON_CALL_NODES, *_TEXT_EXTRACT_NODES, exp.Anonymous))
    copies = list(typed_nulls.find_all(*_JSON_CALL_NODES, *_TEXT_EXTRACT_NODES, exp.Anonymous))
    for original, call in zip(nested, copies):
        if _is_typed_call(original):
            call.replace(exp.Cast(this=exp.Null(), to=exp.DataType.build(_json_call_type(original, type_of))))
        elif _is_union_extract(original):
            member = _union_member_type(original, type_of)
            if member is None:
                return None  # a member the reader cannot name: the value is unknown, as before
            call.replace(exp.Cast(this=exp.Null(), to=exp.DataType.build(member, dialect="duckdb")))
    originals = [sq for sq in value.find_all(exp.Subquery)
                 if id(sq) not in inside_a_json_call and _scalar_projection(sq) is not None]
    inside_another = {id(inner) for sq in originals for inner in sq.walk() if inner is not sq}
    originals = [sq for sq in originals if id(sq) not in inside_another]
    projected = [_subquery_type(sq, type_of) for sq in originals]
    if None in projected:
        return None
    copies = [sq for sq in typed_nulls.find_all(exp.Subquery) if _scalar_projection(sq) is not None]
    copies = [sq for sq in copies if not any(sq is not other and sq.find_ancestor(exp.Subquery) is other for other in copies)]
    if len(copies) != len(originals):
        return None  # the copy and the original disagree on the subqueries: not shown safe
    for subquery, kind_of in zip(copies, projected):
        subquery.replace(exp.Cast(this=exp.Null(), to=exp.DataType.build(kind_of, dialect="duckdb")))
    for column, kind_of in zip(list(typed_nulls.find_all(exp.Column)), declared):
        column.replace(exp.Cast(this=exp.Null(), to=exp.DataType.build(kind_of, dialect="duckdb")))
    try:
        return _duckdb(f"SELECT typeof({typed_nulls.sql(dialect='duckdb')})")
    except Exception:  # noqa: BLE001 -- unreadable by DuckDB: the type cannot be told
        return None


# `_duckdb_type`'s answer for a text or JSON branch: a text literal beside it is taken as it is
# (or the mix is a bind fault on no row's value), or parsed by `_coerces_to_json`'s rule.
_TEXT = "text"
_UNREADABLE = "unreadable"  # a declared or engine-reported type the reader here cannot parse
_LIST_CONSTRUCTORS = frozenset({"array_value", "list_pack"})  # `list_value` parses as a list
# Container accessors that build a value from their arguments and run nothing, typed by DuckDB
# like the containers they read (Codex's twelfth review of #160: `map_values(MAP(['a'],
# [attrs])) = map_values(MAP(['a'], [region]))`, `list_extract([attrs], 1) = region` and the
# struct and key twins were of unknown type on both sides, and parsed region as JSON on the
# hidden row); by sqlglot's node where it has one, by name where it does not.
_ARRAY_SORT = getattr(exp, "ArraySort", None) or getattr(exp, "SortArray")  # renamed in sqlglot 30.29 (M228)
_PURE_CALL_NODES = (exp.MapKeys, exp.StructExtract, exp.ArrayDistinct, exp.MapFromEntries,
                    exp.ArraySlice, _ARRAY_SORT, exp.Flatten, exp.ArrayReverse)
_PURE_CALLS = frozenset({"map_values", "map_entries", "list_extract", "array_extract", "list_element",
                         "array_element", "list_slice", "list_reverse", "list_unique",
                         "list_distinct", "array_distinct", "map_keys", "struct_extract",
                         "flatten", "list_sort", "map_from_entries", "row",
                         "union_value",  # typed by DuckDB from its argument's stand-in
                         "list_any_value",  # an element of the list, the list's element type (round 55: the arrow
                         # it read, `list_any_value(attrs -> ['$.a'])`, was refused as a lambda before, JSON beside text now)
                         "element_at"})  # a map looked up: a LIST of the value type (`V[]`), from stand-ins
# Calls that hand DuckDB a lambda, typed by DuckDB from the list walked and the lambda's body
# with the parameters bound by the engine itself (`list_transform([attrs], x -> x)` is JSON[],
# `list_filter(tags, x -> true)` VARCHAR[], the parameters identifiers to sqlglot, no column's):
# read as an untyped part, the first was approved beside `[region]` and raised Malformed JSON
# on the row, and the second refused beside `tags` where it runs (Codex's thirty-ninth review
# of #160).
_LAMBDA_CALL_NODES = (exp.Transform, exp.ArrayFilter)
_LAMBDA_CALLS = frozenset({"list_transform", "array_transform", "list_apply", "array_apply", "apply",
                           "list_filter", "array_filter", "filter", "list_reduce", "array_reduce", "reduce"})


def _is_union_extract(node: exp.Expression) -> bool:
    return (isinstance(node, exp.Anonymous) and node.name.lower() == "union_extract"
            and len(node.expressions) == 2)


def _union_member_type(call: exp.Expression, type_of) -> str | None:
    """`union_extract(u, 'a')` is the type of u's member `a`, read off u's own type: DuckDB
    types the extract of a NULL stand-in as NULL, so the probe cannot answer it, and left
    unknown the call made its container unknown, `[union_extract(TRY_CAST(region AS UNION(a
    VARCHAR)), 'a')] = [[id]]` casting the hidden text to a list unread (Codex's twenty-ninth
    review of #160). None where the tag is no string literal or names no member."""
    if not _is_union_extract(call):
        return None
    tag = call.expressions[1]
    if not (isinstance(tag, exp.Literal) and tag.is_string):
        return None
    inner = _pure_type(call.expressions[0], type_of)
    if inner is None:
        return None
    try:
        kind = _parse_type(inner)
    except ValueError:
        return None
    if kind[0] != "union":
        return None
    for name, member in kind[1]:
        if name is not None and name.lower() == tag.name.lower():
            return _castable(member)
    return None
# A list searched for a value (the element type unified with the value's), or two lists searched
# against each other; by sqlglot's node where it has one, by name where it does not.
_LIST_SEARCHES = (exp.ArrayContains, exp.ArrayPosition, exp.ArrayOverlaps, exp.ArrayContainsAll,
                  exp.Contains, exp.ArrayContainedBy)
_LIST_PAIRS = (exp.ArrayOverlaps, exp.ArrayContainsAll, exp.ArrayContainedBy)
_LIST_SEARCH_NAMES = frozenset({"list_has", "array_has", "list_position", "list_indexof",
                                "array_indexof", "list_has_all", "array_has_all", "list_has_any",
                                "array_has_any", "array_contains", "list_contains"})
_LIST_PAIR_NAMES = frozenset({"list_has_all", "array_has_all", "list_has_any", "array_has_any"})
# A map looked up by a key, which DuckDB converts to the map's key type (Codex's eleventh
# review of #160: `element_at(MAP([attrs], [1]), region)` parses region as JSON on every row).
_MAP_LOOKUPS = frozenset({"element_at", "map_extract", "map_extract_value", "map_contains"})
_MAP_ONLY_LOOKUPS = frozenset({"map_extract", "map_extract_value", "map_contains"})
_TEXT_NAMES = frozenset({"VARCHAR", "TEXT", "STRING", "CHAR", "BPCHAR", "NVARCHAR", "NCHAR", "NAME"})


def _split_top(text: str) -> list[str]:
    """`text` split on the commas outside any parentheses, brackets or quotes."""
    parts, depth, quote, current = [], 0, None, []
    for ch in text:
        if quote:
            current.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in "\"'":
            quote = ch
        elif ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
            continue
        current.append(ch)
    if current:
        parts.append("".join(current).strip())
    return [part for part in parts if part]


def _parse_type(text: str):
    """A DuckDB type, in DuckDB's words, as a tree: `("leaf", NAME)`, `("array", element)`,
    `("struct", [(name or None, field), ...])`, `("map", key, value)`, `("union", [(name,
    member), ...])`. DuckDB's own grammar, read directly: sqlglot's DataType reads a nested
    unnamed struct (`STRUCT(STRUCT(JSON))`, which `row(row(attrs))` gives) as a struct literal
    (the review gate on #160). A leaf keeps its parameters beside its name (`DECIMAL(2,1)`,
    `ENUM('x')`: without its labels an ENUM is no cast target, and the unification's failure
    read as a bind fault let a struct holding one through; Codex's fourteenth review)."""
    text = text.strip()
    bracket = re.search(r"\[\d*\]$", text)
    if bracket is not None:
        return ("array", _parse_type(text[:bracket.start()]))
    quoted = re.match(r'("(?:[^"]|"")*")\s*(?:\((.*)\))?$', text, re.S)
    if quoted is not None:
        # DuckDB quotes a type name that is a keyword (`typeof([])` is `"NULL"[]`): kept as
        # spelled, so a cast target rebuilds, and read bare by `_bare` (Codex's sixteenth
        # review of #160, whose fix refused every type the reader could not parse).
        return ("leaf", quoted.group(1), f"({quoted.group(2)})" if quoted.group(2) is not None else "")
    head = re.match(r"([A-Za-z_][A-Za-z_0-9 ]*?)\s*(?:\((.*)\))?$", text, re.S)
    if head is None:
        raise ValueError(text)
    name, inner = head.group(1).strip().upper(), head.group(2)
    if name not in ("STRUCT", "MAP", "UNION"):
        return ("leaf", name, f"({inner})" if inner is not None else "")
    if name == "STRUCT":
        fields = []
        for item in _split_top(inner or ""):
            label, rest = _split_label(item)
            fields.append((label, _parse_type(rest)))
        return ("struct", fields)
    if name == "MAP":
        key, value = _split_top(inner or "")
        return ("map", _parse_type(key), _parse_type(value))
    if name == "UNION":
        members = []
        for item in _split_top(inner or ""):
            label, rest = _split_label(item)
            members.append((label, _parse_type(rest)))
        return ("union", members)
    raise ValueError(text)


def _bare(name: str) -> str:
    """A leaf's name without DuckDB's quoting: `"NULL"` is NULL."""
    if name.startswith('"') and name.endswith('"'):
        return name[1:-1].replace('""', '"').upper()
    return name


def _split_label(item: str) -> tuple[str | None, str]:
    """A struct field or union member: `name TYPE` or, unnamed, `TYPE` (a space outside any
    parentheses separates the name, a quoted name kept whole)."""
    if item.startswith('"'):
        # A doubled quote inside the name is one quote (`"a""b" JSON` names a""b: Codex's
        # sixteenth review of #160); the first lone quote closes the name. Nothing after it
        # means the quoted token is an unnamed field's TYPE, a keyword DuckDB quotes as a type
        # name (`typeof(row(NULL, 1))` is `STRUCT("NULL", INTEGER)`: the review gate).
        name, position = [], 1
        while position < len(item):
            if item[position] == '"':
                if item[position + 1:position + 2] == '"':
                    name.append('"')
                    position += 2
                    continue
                rest = item[position + 1:].strip()
                if not rest or rest.startswith(("[", "(")):
                    return None, item  # the type itself, with its array suffix or parameters
                return "".join(name), rest
            name.append(item[position])
            position += 1
        raise ValueError(f"unterminated quoted name in {item!r}")
    depth = 0
    for position, ch in enumerate(item):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif ch == " " and depth == 0:
            rest = item[position + 1:].strip()
            if rest.upper().startswith(("WITH ", "WITHOUT ")):
                return None, item  # an unnamed `TIMESTAMP WITH TIME ZONE` (the review gate)
            return item[:position], rest
    return None, item


def _castable(node) -> str:
    """The type back in DuckDB's words as a cast target, an unnamed struct's fields named by
    position (`STRUCT(f1 JSON)`), which `row(attrs)` gives and no cast accepts (Codex's
    thirteenth review of #160)."""
    kind = node[0]
    if kind == "leaf":
        return node[1] + node[2]
    if kind == "array":
        return _castable(node[1]) + "[]"
    if kind == "map":
        return f"MAP({_castable(node[1])}, {_castable(node[2])})"
    fields = [f'"{(name or f"f{position}").replace(chr(34), chr(34) * 2)}" {_castable(field)}'
              for position, (name, field) in enumerate(node[1], 1)]
    return f"{'STRUCT' if kind == 'struct' else 'UNION'}({', '.join(fields)})"


def _holds_union(node) -> bool:
    kind = node[0]
    if kind == "leaf":
        return False
    if kind == "array":
        return _holds_union(node[1])
    if kind == "map":
        return _holds_union(node[1]) or _holds_union(node[2])
    return kind == "union" or any(_holds_union(field) for _, field in node[1])


def _holds_json(node) -> bool:
    kind = node[0]
    if kind == "leaf":
        return _bare(node[1]) == "JSON"
    if kind == "array":
        return _holds_json(node[1])
    if kind == "map":
        return _holds_json(node[1]) or _holds_json(node[2])
    return any(_holds_json(field) for _, field in node[1])


def _text_becomes_json(kind, unified) -> bool:
    """Whether converting a value of type `kind` to `unified` parses text as JSON anywhere: the
    two types walked side by side, a list's element with the element, a struct's fields paired
    by name where both name them (DuckDB matches them so, and `{'a': attrs, 'b': region}`
    beside `{'b': region, 'a': attrs}` runs) and by position otherwise, a map's key with the
    key and value with the value. Shapes that do not line up cannot be told, and are read as
    converting."""
    if unified[0] == "leaf":
        return _bare(unified[1]) == "JSON" and kind[0] == "leaf" and _bare(kind[1]) in _TEXT_NAMES
    if kind[0] != unified[0]:
        return True
    if kind[0] == "array":
        return _text_becomes_json(kind[1], unified[1])
    if kind[0] == "map":
        return _text_becomes_json(kind[1], unified[1]) or _text_becomes_json(kind[2], unified[2])
    if len(kind[1]) != len(unified[1]):
        return True
    if all(name is not None for name, _ in kind[1]) and all(name is not None for name, _ in unified[1]):
        by_name = {name.lower(): field for name, field in unified[1]}  # folded as DuckDB folds
        if len(by_name) != len(unified[1]) or any(name.lower() not in by_name for name, _ in kind[1]):
            return True
        pairs = [(field, by_name[name.lower()]) for name, field in kind[1]]
    else:
        pairs = [(inner, outer) for (_, inner), (_, outer) in zip(kind[1], unified[1])]
    return any(_text_becomes_json(inner, outer) for inner, outer in pairs)


_CONTAINER_KINDS = frozenset({"array", "struct", "map"})


_PULLS_TEXT: dict[str, bool] = {}  # the leaf types asked and found not to pull text


def _pulls_text(castable: str) -> bool:
    """Whether a text beside this leaf type inside a container can fail to convert on the
    row: `[TRY_CAST(region AS BIT)] = [region]` cast 'north' to BIT and raised, UUID and
    VARINT the same, where INTEGER, BOOLEAN, DATE and the rest are serialised and the
    comparison runs (measured, DuckDB 1.5.4; Codex's thirty-eighth review of #160, through a
    lambda). Asked of DuckDB with no data: a text no type accepts but one that accepts every
    text (a text or a blob type, beside which no row can fail), beside a NULL of the type
    inside a list, binds only where the text is kept as text or accepted whole (the gate on
    the forty-fifth round: the probe tells "serialised" from "converted whole" by nothing,
    and need not). Not shown safe where it cannot be asked; only the answer "no" is kept,
    so a failure of the reader does not stick for the process (the same gate)."""
    if castable not in _PULLS_TEXT:
        try:
            _duckdb(f"SELECT [chr(1)] = [NULL::{castable}]")
        except Exception:  # noqa: BLE001 -- the text may be converted: not shown safe
            return True
        if len(_PULLS_TEXT) >= 256:
            _PULLS_TEXT.clear()  # the keys are cast targets written in filters: bounded
        _PULLS_TEXT[castable] = False
    return _PULLS_TEXT[castable]


def _text_pulled(x, y) -> bool:
    """Whether one of two leaf types is text and the other one DuckDB converts the text to
    where they meet (`_pulls_text`); JSON is left to its own rule."""
    for text, other in ((x, y), (y, x)):
        if (_bare(text[1]) in _TEXT_NAMES and _bare(other[1]) not in _TEXT_NAMES
                and _bare(other[1]) != "JSON" and _pulls_text(_castable(other))):
            return True
    return False


def _named_pairs(left, right):
    """A struct's fields paired by folded name where both sides name every field, a field the
    other side lacks left out: DuckDB fills it with NULL (`{'a': region} = {'b': [id]}` runs,
    `{'a': region, 'c': 1} = {'b': 1, 'a': [id]}` raises on `a`; measured in a comparison, a
    COALESCE, a CASE and a list literal; Codex's thirty-eighth review of #160), by position
    otherwise."""
    if all(n is not None for n, _ in left) and all(n is not None for n, _ in right):
        by_name = {n.lower(): g for n, g in right}
        return [(f, by_name[n.lower()]) for n, f in left if n.lower() in by_name]
    return [(f, g) for (_, f), (_, g) in zip(left, right)]


def _text_meets_a_typed_container(a, b) -> bool:
    """Whether the two types, walked side by side, put a text leaf against a list, a struct or
    a map at a NESTED position: inside a container DuckDB casts the text to that type on the
    row, and `'north'` is no list (measured: `[json_extract_string(attrs, ['$.a'])] = [region]`
    raised quoting the hidden row's value, Codex's twenty-seventh review of #160; `[region] =
    [[id]]` and the struct twin the same). Beside a number or a date inside a container the
    number is serialised instead and the comparison runs, so only a container counts."""
    def walk(x, y, depth):
        if x[0] == "leaf" and y[0] == "leaf":
            # Inside a container a text leaf beside a leaf DuckDB converts text to (BIT, UUID,
            # VARINT, measured) is the cast on the row; beside a number, a date or a boolean
            # the typed side is serialised and the comparison runs (`_text_pulled`).
            return bool(depth) and _text_pulled(x, y)
        if depth and ((x[0] == "leaf" and _bare(x[1]) in _TEXT_NAMES and y[0] in _CONTAINER_KINDS)
                      or (y[0] == "leaf" and _bare(y[1]) in _TEXT_NAMES and x[0] in _CONTAINER_KINDS)):
            return True
        if x[0] == "array" and y[0] == "array":
            return walk(x[1], y[1], depth + 1)
        if x[0] == "map" and y[0] == "map":
            return walk(x[1], y[1], depth + 1) or walk(x[2], y[2], depth + 1)
        if x[0] in ("struct", "union") and y[0] == x[0]:
            # Fields paired by name where both sides name every field, as DuckDB pairs them
            # (`{'a': region, 'b': 1} = {'b': 1, 'a': [id]}` raised on the row where pairing
            # by position read `region` against `1`: the review gate on the thirty-second
            # round), by position otherwise; a struct field the other side lacks reads NULL (`_named_pairs`). A UNION type's members the same: `[TRY_CAST([id] AS UNION(a
            # INTEGER[]))] = [TRY_CAST(region AS UNION(a VARCHAR))]` cast the text member to a
            # list on the row (Codex's twenty-eighth review), unread while the walk stopped at
            # the union. Names folded as DuckDB folds them (`{'A': region} = {'a': region}`
            # runs, the same review).
            pairs = _paired_fields(x[1], y[1])
            if pairs is None and x[0] == "struct":
                pairs = _named_pairs(x[1], y[1])  # a struct field the other side lacks reads NULL
            return pairs is None or any(walk(f, g, depth + 1) for f, g in pairs)
        return False
    return walk(a, b, 0)


def _paired_fields(left, right):
    """A struct's or a union's fields paired as DuckDB pairs them: by folded name where both
    sides name every field (None where a left name is missing on the right, or a name repeats),
    by position otherwise."""
    if all(n is not None for n, _ in left) and all(n is not None for n, _ in right):
        by_name = {n.lower(): g for n, g in right}
        if len(by_name) != len(right) or any(n.lower() not in by_name for n, _ in left):
            return None
        return [(f, by_name[n.lower()]) for n, f in left]
    return [(f, g) for (_, f), (_, g) in zip(left, right)]


_LITERAL_NODES = (exp.Literal, exp.Null, exp.Boolean, exp.Neg, exp.Paren, exp.Tuple, exp.Array,
                  exp.Struct, exp.PropertyEQ, exp.Identifier, exp.ToMap)


class _JsonMeetsText(Exception):
    """A JSON part and a text or untyped part unified by the value's own syntax."""


def _shape_from_type(node):
    """A parsed type in the shape form `_shape_of` builds: a leaf is `json`, `text` or `other`."""
    kind = node[0]
    if kind == "leaf":
        name = _bare(node[1])
        return ("leaf", "json" if name == "JSON" else "text" if name in _TEXT_NAMES else "other")
    if kind == "array":
        return ("array", _shape_from_type(node[1]))
    if kind == "map":
        return ("map", _shape_from_type(node[1]), _shape_from_type(node[2]))
    return ("struct", [(name, _shape_from_type(field)) for name, field in node[1]])


def _unify(a, b):
    """The shape DuckDB gives two shapes it unifies: a list's items, a builder's list and
    element, a map's keys with the keys and its values with the values, a struct's fields
    paired by folded name where both sides name every field and by position otherwise (as
    `_named_pairs` pairs them; a named field one side lacks kept as it is). JSON wins a
    leaf and text is kept over the rest, so a JSON leaf meeting a text one, at any depth,
    is a text parsed as JSON on the row (`_JsonMeetsText`); a part the reader cannot read
    meets nothing safely; shapes of different kinds are left as the first, a bind fault on
    no row's value."""
    if a[0] == "leaf" and b[0] == "leaf":
        if {a[1], b[1]} == {"json", "text"} or "unreadable" in (a[1], b[1]):
            raise _JsonMeetsText
        return ("leaf", "json" if "json" in (a[1], b[1]) else "text" if "text" in (a[1], b[1]) else "other")
    if a[0] != b[0]:
        return a
    if a[0] == "array":
        return ("array", _unify(a[1], b[1]))
    if a[0] == "map":
        return ("map", _unify(a[1], b[1]), _unify(a[2], b[2]))
    if all(n is not None for n, _ in a[1]) and all(n is not None for n, _ in b[1]):
        fields = list(a[1])
        for name, g in b[1]:
            i = next((k for k, (n, _) in enumerate(fields) if n.lower() == name.lower()), None)
            if i is None:
                fields.append((name, g))
            else:
                fields[i] = (fields[i][0], _unify(fields[i][1], g))
        return ("struct", fields)
    # By position where a side leaves a field unnamed (`row(...)`): the review gate on the
    # forty-sixth round, where a row's JSON part met nothing and `list_append([row(
    # lower(region))], row(attrs))` was approved, raising Malformed JSON on the row.
    paired = [(n, _unify(f, g)) for (n, f), (_, g) in zip(a[1], b[1])]
    longer = a[1] if len(a[1]) >= len(b[1]) else b[1]
    return ("struct", paired + list(longer[len(paired):]))


def _unify_all(shapes):
    out = None
    for shape in shapes:
        out = shape if out is None else _unify(out, shape)
    return out if out is not None else ("leaf", "other")


def _element_of(shape):
    return shape[1] if shape[0] == "array" else shape


def _shape_of(value: exp.Expression, type_of):
    """The shape of a value the reader cannot type, its own container syntax walked and
    unified as DuckDB unifies it (`_unify`): a list literal's or constructor's items, a
    builder's list and element (an appended value one element, a concatenated list's
    elements, a transform's lambda body, a slice's list), a map's keys and its values, a
    struct's or a row's fields each its own. A part that is no such syntax is its declared
    type's shape where the reader has one, and a `text` leaf otherwise, a text it may be. A
    struct's fields and a row's parts never unify with each other, nor a map's keys with its
    values: `{'a': lower(region), 'b': attrs}` and `MAP {lower(region): attrs}` run (the
    review gate on the forty-fifth round, which read every part of a value as one group),
    where `[{'a': lower(region)}, {'a': attrs}]` and `MAP {lower(region): 1, attrs: 2}` raise
    Malformed JSON on the row (measured)."""
    while isinstance(value, exp.Paren):
        value = value.this
    if _is_filter(value):
        args = _builder_arguments(value)
        return _shape_of(args[0], type_of) if args else ("leaf", "other")  # the list, filtered
    if _is_list_builder(value):
        args = _builder_arguments(value)
        if _is_slice(value):
            return _shape_of(args[0], type_of) if args else ("leaf", "other")
        if _is_transform(value):
            # The lambda's parameter inside the body is typed as the element walked, a list
            # raising by itself unreadable (`_lambda_parameter_type`, through `_duckdb_type`).
            return ("array", _unify_all(_shape_of(arg.this, type_of) for arg in args if isinstance(arg, exp.Lambda)))
        if _is_append_or_prepend(value) and len(args) >= 2:
            if isinstance(value, exp.Anonymous):
                lst, element = (args[0], args[1]) if _is_append(value) else (args[1], args[0])
            else:
                lst, element = value.this, value.args.get("expression")
            return ("array", _unify(_element_of(_shape_of(lst, type_of)), _shape_of(element, type_of)))
        return ("array", _unify_all(_element_of(_shape_of(arg, type_of)) for arg in args))
    if isinstance(value, exp.Array) or _is_list_call(value):
        return ("array", _unify_all(_shape_of(item, type_of) for item in value.expressions))
    if isinstance(value, exp.ToMap) and isinstance(value.this, exp.Struct):
        entries = [item for item in value.this.expressions if isinstance(item, exp.PropertyEQ)]
        return ("map", _unify_all(_shape_of(item.this, type_of) for item in entries),
                _unify_all(_shape_of(item.expression, type_of) for item in entries))
    if isinstance(value, exp.Map):
        keys, values = value.args.get("keys"), value.args.get("values")
        return ("map", _element_of(_shape_of(keys, type_of)) if keys is not None else ("leaf", "other"),
                _element_of(_shape_of(values, type_of)) if values is not None else ("leaf", "other"))
    if isinstance(value, exp.MapFromEntries) and isinstance(value.this, exp.Array):
        parts = []
        for entry in value.this.expressions:
            if isinstance(entry, exp.Struct):
                parts.append([item.expression if isinstance(item, exp.PropertyEQ) else item for item in entry.expressions])
            else:
                parts.append(list(entry.expressions) if _is_row(entry) else [])
        return ("map", _unify_all(_shape_of(p[0], type_of) for p in parts if len(p) == 2),
                _unify_all(_shape_of(p[1], type_of) for p in parts if len(p) == 2))
    if _is_row(value):
        return ("struct", [(None, _shape_of(part, type_of)) for part in value.expressions])
    if isinstance(value, exp.Struct):
        return ("struct", [(item.this.name if isinstance(item, exp.PropertyEQ) and isinstance(item.this, exp.Identifier) else None,
                            _shape_of(item.expression if isinstance(item, exp.PropertyEQ) else item, type_of))
                           for item in value.expressions])
    kind = _duckdb_type(value, type_of, json_as_text=False)
    if kind is None or kind is _TEXT:
        return ("leaf", "text")
    if kind is _UNREADABLE:
        return ("leaf", "unreadable")  # not shown safe, wherever it sits
    try:
        return _shape_from_type(_parse_type(kind))
    except ValueError:
        return ("leaf", "unreadable")


def _unknown_meets_json(unknown, values, type_of) -> bool:
    """Whether a value of unknown type beside a typed one holding JSON puts text, or a part
    the reader cannot type, where the JSON is, or JSON where the typed one holds text
    (`_text_meets_json` over `_shape_of`), the text parsed as JSON on the row. The typed
    sides are read with JSON kept apart from text, since `_duckdb_type` folds a bare JSON
    column into text and `lower(region) = attrs` was approved and raised Malformed JSON on
    the row (measured while taking the gate's advisories on the forty-fifth round). Refused
    whole before, wherever a typed side held JSON (the same gate): `{'a': lower(region),
    'b': attrs} = {'a': 'x', 'b': attrs}` runs, the fields never meeting, where `{'a':
    lower(region)} = {'a': attrs}` raises. A typed side the reader cannot parse is not
    shown safe."""
    typed = []
    for value in _unwrapped(values):
        kind = _duckdb_type(value, type_of, json_as_text=False)
        if kind is None or kind is _TEXT:
            continue
        if kind is _UNREADABLE:
            return True
        try:
            node = _parse_type(kind)
        except ValueError:
            return True
        if _holds_json(node):
            typed.append(node)
    return any(_text_meets_json(_shape_of(u, type_of), node) for u in unknown for node in typed)


def _text_meets_json(shape, kind) -> bool:
    """Whether an unknown value's shape (`_shape_of`) puts text, or a part the reader cannot
    type, where the typed side holds JSON, or JSON where it holds text, walked side by side
    as DuckDB unifies the two (a struct's fields by name, a field one side lacks reading
    NULL): the text is parsed as JSON on the row, at the top (`lower(region) = attrs`) as
    inside a container. Shapes that do not line up are not shown safe."""
    if shape[0] == "leaf" and shape[1] == "unreadable":
        return True  # a part the reader cannot read: not shown safe (the gate on the forty-sixth round)
    if shape[0] == "leaf" and kind[0] == "leaf":
        name = _bare(kind[1])
        return (shape[1] == "text" and name == "JSON") or (shape[1] == "json" and name in _TEXT_NAMES)
    if shape[0] != kind[0]:
        return True
    if shape[0] == "array":
        return _text_meets_json(shape[1], kind[1])
    if shape[0] == "map":
        return _text_meets_json(shape[1], kind[1]) or _text_meets_json(shape[2], kind[2])
    return any(_text_meets_json(f, g) for f, g in _named_pairs(shape[1], kind[1]))


def _json_part_beside_text(value: exp.Expression, type_of) -> bool:
    """Whether a value the reader cannot type unifies, in its own container syntax, a part
    whose type holds JSON with a part that is text or that the reader cannot type: the
    builder or constructor unifies them as a comparison's sides are unified, the text is
    parsed as JSON on the row, and the value raises by itself, whatever it is compared to.
    `list_append([lower(region)], attrs) = ['north', '{}']` raised Malformed JSON and was
    approved, the literal side's exemption dropping the walk's finding (Codex's
    thirty-eighth review of #160), and so was the same beside another unknown. Beside a
    number the JSON value is serialised: `list_append([id], attrs) = [1, 2]` runs. Which
    parts unify is DuckDB's (`_shape_of`)."""
    try:
        _shape_of(value, type_of)
    except _JsonMeetsText:
        return True
    return False


def _shape_differs(x, y) -> bool:
    """Whether two parsed types differ in shape anywhere: a leaf against a list, a struct or a
    map, or two containers of different kinds, at the top or inside. Inside a builder or a
    lambda the engine casts the part to the slot's type on the row (`list_transform(
    [lower(region)], x -> id) = [[id]]` raised Unimplemented type for cast (INTEGER ->
    INTEGER[]) on the first row: the review gate on the forty-fourth round), where two typed
    values at a comparison's top fail at bind time. Two leaves of different types are no
    shape, the number serialised beside text and the comparison run, unless the typed leaf
    is one DuckDB converts text to (`_text_pulled`: `x -> TRY_CAST(region AS BIT)` where
    `[region]` is compared raised on the row, Codex's thirty-eighth review)."""
    if x[0] == "leaf" or y[0] == "leaf":
        return x[0] != y[0] or _text_pulled(x, y)
    if x[0] != y[0]:
        return True
    if x[0] == "array":
        return _shape_differs(x[1], y[1])
    if x[0] == "map":
        return _shape_differs(x[1], y[1]) or _shape_differs(x[2], y[2])
    pairs = _paired_fields(x[1], y[1])  # a struct's or a union's fields, as DuckDB pairs them
    if pairs is None and x[0] == "struct":
        pairs = _named_pairs(x[1], y[1])  # a field the other side lacks reads NULL
    return pairs is None or any(_shape_differs(f, g) for f, g in pairs)


def _typed_part_meets(part: str, kind) -> bool:
    """Whether a part of an unknown value that the reader CAN type (a column, a cast, a pure
    value) meets `kind`, the type the other side holds at that part's slot: by shape, a leaf
    against a container or two containers of different kinds refused at any depth, since the
    part sits inside a builder or a lambda that casts it to the slot's type on the row
    (`_shape_differs`). `TRY_CAST([region] AS VARCHAR[])` appended to `[[lower(region)]]`
    beside `[[region], [region]]` is a list against a list and runs, and was refused as an
    untyped part meeting a list (Codex's thirty-seventh review of #160). A part whose type
    holds JSON where its slot holds text is refused, the slot's text parsed as JSON on the
    row (`list_append([id], attrs) = [region, region]`); beside a JSON slot it is JSON
    against JSON and runs (`MAP {lower(region): attrs} = MAP {'x': attrs}`: the gate on the
    forty-fifth round, where any JSON part was refused). A JSON part beside the unknown's
    own text is `_json_part_beside_text`'s. The part's type is asked with JSON kept apart
    from text, which `_duckdb_type` folds together for the comparisons it answers for. A
    type the reader cannot read is not shown safe."""
    if part is _UNREADABLE:
        return True
    try:
        parsed = _parse_type(part)
    except ValueError:
        return True
    return (_holds_json(parsed) and _text_becomes_json(kind, parsed)) or _shape_differs(parsed, kind)


def _unknown_meets_a_container(value: exp.Expression, kind, type_of) -> bool:
    """Whether a value the reader cannot type puts an untyped part against a list, a struct or
    a map of the other side's type: its own list and struct syntax is walked beside the type,
    and where the syntax ends in a part the reader could not type, that part meets whatever
    the type holds there. `[lower(region)] = [region]` ends in text and runs; `[struct_insert(
    {'a': id}, b := region)] = [{'a': id, 'b': [id]}]` and `list_transform([region], x -> x) =
    [[id]]` end against a struct and a list, which the engine casts the text to on the row
    (Codex's thirty-first review of #160). A part the reader CAN type (a column, a cast, a
    pure value) meets its slot by shape instead (`_typed_part_meets`): a typed list appended,
    concatenated, sliced or returned by a lambda is a list, not text (Codex's thirty-seventh
    review), and a typed number where a list is compared is the cast on the row."""
    while isinstance(value, exp.Paren):
        value = value.this
    if _is_filter(value) and kind[0] == "array":
        args = _builder_arguments(value)
        return bool(args) and _unknown_meets_a_container(args[0], kind, type_of)  # the list, filtered
    if _is_list_builder(value) and kind[0] == "array":
        # A call that builds a list from lists and elements: `list_append`, `list_prepend`,
        # `list_concat`, a slice, `list_transform` with a lambda (Codex's thirty-fifth review
        # of #160: each refused as a bare unknown where it runs). A list-shaped argument is
        # walked against the list's type, a lambda's body and any other argument against the
        # element's. A slice is a list only over list-shaped syntax: over text it slices the
        # text and is text (`array_slice(lower(region), 1, 1)` is VARCHAR), so any other first
        # argument is read as the cast; its indices are not read. A transform's input list
        # says nothing of its output's type, so its lambda body alone is walked (the review
        # gate on the first draft, both).
        args = _builder_arguments(value)
        if _is_slice(value):
            if args and _is_list_shaped(args[0]):
                return _unknown_meets_a_container(args[0], kind, type_of)
            part = _duckdb_type(args[0], type_of, json_as_text=False) if args else None
            return part is None or part is _TEXT or _typed_part_meets(part, kind)  # a typed list: its type
        if _is_transform(value):
            return any(_unknown_meets_a_container(arg.this, kind[1], type_of) for arg in args if isinstance(arg, exp.Lambda))
        if _is_append_or_prepend(value) and len(args) >= 2:
            # By position, not by shape: an appended or prepended list is ONE element of the
            # result (`list_append([[region]], [lower(region)])`, Codex's thirty-sixth review of
            # #160, refused where it runs). sqlglot's node holds the list in `this` and the
            # element in `expression` for both, prepend's written order turned around; the
            # anonymous spellings keep the written order, `list_prepend(element, list)`.
            if isinstance(value, exp.Anonymous):
                lst, element = (args[0], args[1]) if _is_append(value) else (args[1], args[0])
            else:
                lst, element = value.this, value.args.get("expression")
            return _unknown_meets_a_container(lst, kind, type_of) or (element is not None and _unknown_meets_a_container(element, kind[1], type_of))
        for arg in args:
            if _is_list_shaped(arg):
                if _unknown_meets_a_container(arg, kind, type_of):
                    return True
                continue
            part = _duckdb_type(arg, type_of, json_as_text=False)
            if part is not None and part is not _TEXT:
                if _typed_part_meets(part, kind):  # a typed argument is a list of the result's type
                    return True
            elif _unknown_meets_a_container(arg, kind[1], type_of):
                return True
        return False
    if (isinstance(value, exp.Array) or _is_list_call(value)) and kind[0] == "array":
        # `[a, b]`, and the call forms `array_value(a, b)`, `list_value(...)`, `list_pack(...)`
        # (Codex's thirty-fourth review of #160: `array_value(lower(region)) = [region]` runs
        # and was refused as a bare unknown).
        return any(_unknown_meets_a_container(item, kind[1], type_of) for item in value.expressions)
    if isinstance(value, exp.ToMap) and isinstance(value.this, exp.Struct) and kind[0] == "map":
        # `MAP {k: v}`: each key against the key type, each value against the value type
        # (`MAP {1: lower(region)} = MAP {1: region}` runs and was refused as a bare unknown:
        # Codex's thirty-second review of #160).
        return any(_unknown_meets_a_container(item.this, kind[1], type_of) or _unknown_meets_a_container(item.expression, kind[2], type_of)
                   for item in value.this.expressions if isinstance(item, exp.PropertyEQ))
    if isinstance(value, exp.Map) and kind[0] == "map":
        # `MAP([k...], [v...])`: the keys list's items against the key type, the values list's
        # against the value type (Codex's thirty-third review of #160: refused as a bare
        # unknown where it runs).
        keys, values = value.args.get("keys"), value.args.get("values")
        if not (isinstance(keys, exp.Array) and isinstance(values, exp.Array)):
            return True  # a keys or values argument that is no list literal: unread, the cast (the gate)
        return any(_unknown_meets_a_container(item, kind[1], type_of) for item in keys.expressions) \
            or any(_unknown_meets_a_container(item, kind[2], type_of) for item in values.expressions)
    if isinstance(value, exp.MapFromEntries) and isinstance(value.this, exp.Array) and kind[0] == "map":
        # `map_from_entries([(k, v), ...])`: each entry's first part against the key type, its
        # second against the value type (the same review).
        for entry in value.this.expressions:
            if isinstance(entry, exp.Struct):  # `{'key': k, 'value': v}` entries are accepted too
                parts = [item.expression if isinstance(item, exp.PropertyEQ) else item for item in entry.expressions]
            else:
                parts = list(entry.expressions) if _is_row(entry) else []
            if len(parts) != 2:
                return True  # an entry the walk cannot read: the cast (the gate)
            if _unknown_meets_a_container(parts[0], kind[1], type_of) or _unknown_meets_a_container(parts[1], kind[2], type_of):
                return True
        return False
    if _is_row(value) and kind[0] == "struct":
        # `row(a, b)` and `(a, b)`: positional fields against the struct's (the same review).
        return any(_unknown_meets_a_container(part, field, type_of) for part, (_, field) in zip(value.expressions, kind[1]))
    if isinstance(value, exp.Struct) and kind[0] == "struct":
        items = [(item.this.name.lower() if isinstance(item, exp.PropertyEQ) and isinstance(item.this, exp.Identifier) else None,
                  item.expression if isinstance(item, exp.PropertyEQ) else item) for item in value.expressions]
        if all(name is not None for name, _ in items) and all(n is not None for n, _ in kind[1]):
            by_name = {n.lower(): field for n, field in kind[1]}
            # A field the other side lacks reads NULL, no cast (`_named_pairs`; the gate on the
            # forty-fifth round: `[{'a': lower(region)}, {'b': attrs}]` runs).
            return any(name in by_name and _unknown_meets_a_container(part, by_name[name], type_of) for name, part in items)
        return any(_unknown_meets_a_container(part, field, type_of) for (_, part), (_, field) in zip(items, kind[1]))
    part = _duckdb_type(value, type_of, json_as_text=False)
    if part is None or part is _TEXT:
        return kind[0] in _CONTAINER_KINDS  # a part the reader cannot type, or text, meets whatever is there
    return _typed_part_meets(part, kind)


def _is_list_call(value: exp.Expression) -> bool:
    return isinstance(value, exp.Anonymous) and value.name.lower() in _LIST_CONSTRUCTORS


_LIST_BUILDER_NODES = (exp.ArrayAppend, exp.ArrayPrepend, exp.ArrayConcat, exp.ArraySlice, exp.Transform)
_LIST_BUILDER_NAMES = frozenset({"list_slice", "array_slice", "list_append", "array_append", "list_prepend",
                                 "array_prepend", "list_concat", "array_concat", "list_cat", "array_cat",
                                 "list_transform", "array_transform", "apply", "list_apply", "array_apply"})


def _is_slice(value: exp.Expression) -> bool:
    return isinstance(value, exp.ArraySlice) or (
        isinstance(value, exp.Anonymous) and value.name.lower() in ("list_slice", "array_slice"))


def _is_transform(value: exp.Expression) -> bool:
    return isinstance(value, exp.Transform) or (
        isinstance(value, exp.Anonymous) and value.name.lower() in ("list_transform", "array_transform", "apply", "list_apply", "array_apply"))


def _is_filter(value: exp.Expression) -> bool:
    return isinstance(value, exp.ArrayFilter) or (
        isinstance(value, exp.Anonymous) and value.name.lower() in ("list_filter", "array_filter", "filter"))


def _is_append(value: exp.Expression) -> bool:
    return isinstance(value, exp.ArrayAppend) or (
        isinstance(value, exp.Anonymous) and value.name.lower() in ("list_append", "array_append"))


def _is_append_or_prepend(value: exp.Expression) -> bool:
    return _is_append(value) or isinstance(value, exp.ArrayPrepend) or (
        isinstance(value, exp.Anonymous) and value.name.lower() in ("list_prepend", "array_prepend"))


def _is_list_builder(value: exp.Expression) -> bool:
    return isinstance(value, _LIST_BUILDER_NODES) or (
        isinstance(value, exp.Anonymous) and value.name.lower() in _LIST_BUILDER_NAMES)


def _builder_arguments(value: exp.Expression) -> list:
    if isinstance(value, exp.Anonymous):
        return list(value.expressions)
    out = [value.this] if value.this is not None else []
    expression = value.args.get("expression")
    if expression is not None:
        out.append(expression)
    out.extend(value.expressions or [])
    return out


def _is_list_shaped(value: exp.Expression) -> bool:
    """List syntax: a literal, a constructor, a builder, or a slice over one of these (a slice
    over anything else slices text, through any depth of slicing: the gate's third round on
    the forty-second commit, `list_slice(list_slice(lower(region), 1, 3), 1, 2)`)."""
    while isinstance(value, exp.Paren):
        value = value.this
    if _is_slice(value):
        args = _builder_arguments(value)
        return bool(args) and _is_list_shaped(args[0])
    return isinstance(value, exp.Array) or _is_list_call(value) or _is_list_builder(value)


def _is_row(value: exp.Expression) -> bool:
    return isinstance(value, exp.Tuple) or (isinstance(value, exp.Anonymous) and value.name.lower() == "row")


def _bare_value(value: exp.Expression) -> bool:
    """A value with no list, struct, map or row syntax at its top: what the engine casts whole."""
    while isinstance(value, exp.Paren):
        value = value.this
    if _is_slice(value):
        # A slice is list syntax only over list-shaped syntax, through any depth; over text it
        # is text, and beside a literal list it is cast whole on the row (the gate on the
        # forty-second round).
        return not _is_list_shaped(value)
    return not (isinstance(value, (exp.Array, exp.Struct, exp.ToMap, exp.Map, exp.MapFromEntries))
                or _is_row(value) or _is_list_call(value) or _is_list_builder(value))


def _pure_literal(value: exp.Expression) -> bool:
    """A container written out of literals alone, which DuckDB coerces to the other side's
    type (`[region] = [['x']]` runs); one holding a column, a call or a cast is typed as itself
    and the other side is cast to it. By node class, since sqlglot's Array and Struct are
    functions to `find`."""
    return all(isinstance(node, _LITERAL_NODES) for node in value.walk())


def _unwrapped(values) -> list:
    out = []
    for value in values:
        while isinstance(value, exp.Paren):
            value = value.this
        if value is not None and not isinstance(value, exp.Null):
            out.append(value)
    return out


def _json_inside_a_container(values, type_of) -> bool:
    """Whether DuckDB's unification of `values` (a branched value's branches, a comparison's
    sides) converts text to JSON inside a list or a struct, on the rows that take the branch
    or on every row: `CASE WHEN id = 1 THEN [attrs] ELSE [region] END` is JSON[], and Malformed
    JSON on the row that takes region, as are the struct twin and `[attrs] = [region]` (measured
    on DuckDB 1.5.4; Codex's eighth review of #160), where `[id]` beside `[attrs]` is serialised
    and runs. Each value's type is DuckDB's own (`_duckdb_type`, nothing runs), and so is the
    unified type (`typeof(COALESCE(NULL::T1, ...))`): refused where it holds JSON and a value's
    type differs from it with text where the unified type has JSON (`_text_becomes_json`), or
    cannot be told. A mix DuckDB cannot unify is a bind fault on no row's value, not this
    class."""
    kinds = []
    for value in values:
        while isinstance(value, exp.Paren):
            value = value.this
        if value is None or isinstance(value, exp.Null):
            continue
        kinds.append(_duckdb_type(value, type_of))
    if any(kind is _UNREADABLE for kind in kinds):
        return True  # a declared type the reader cannot parse: not shown safe
    try:
        known = [_parse_type(kind) for kind in kinds if kind is not None and kind is not _TEXT]
    except ValueError:
        return True  # a type the reader here cannot read: not shown safe
    # Text against a typed container at a nested position, JSON or not: the text is cast to
    # the container's type on the row. Both sides must be typed by something other than their
    # literals: a literal side is coerced to the other (`[region] = [['x']]` runs, measured),
    # and a literal text cast to a container fails on no row's value.
    typed = [(value, _parse_type(kind)) for value, kind in zip(_unwrapped(values), kinds)
             if kind is not None and kind is not _TEXT and kind is not _UNREADABLE]
    # A value the reader cannot type, beside a container typed by something other than its
    # literals, is refused where its untyped part meets a list, a struct or a map of that type:
    # the engine casts whatever text the part holds to that shape on the row, and dropping the
    # unknown operand read the rest as safe (Codex's thirty-first review of #160). Where the
    # untyped part meets text or a number, unknown stays approved by design (`[region] =
    # [lower(region)]` runs).
    # A container of literals alone is coerced to the other side INSIDE a container only; at
    # the top level DuckDB casts the untyped text to the literal's type on the row instead
    # (`lower(region) = ['x']` raised, `[lower(region)] = ['x']` runs: the review gate on the
    # thirty-seventh round), so an unknown value with no container syntax of its own is
    # refused beside a literal container too.
    unknown = [value for value, kind in zip(_unwrapped(values), kinds) if kind is None]
    if any(_json_part_beside_text(u, type_of) for u in unknown):
        return True  # the value raises by itself, whatever it is compared to
    if unknown and _unknown_meets_json(unknown, values, type_of):
        return True
    if unknown and any(any(_unknown_meets_a_container(u, parsed, type_of) and (not _pure_literal(value) or _bare_value(u))
                           for u in unknown) for value, parsed in typed):
        return True
    for i, (left, kind_l) in enumerate(typed):
        for right, kind_r in typed[i + 1:]:
            if _text_meets_a_typed_container(kind_l, kind_r) and not (
                    _pure_literal(left) or _pure_literal(right)):
                return True
    if not any(_holds_json(node) for node in known):
        return False
    if any(_holds_union(node) for node in known) and any(node != known[0] for node in known):
        # Two UNION types unify by the operator and the operand order, not by their members
        # (measured, DuckDB 1.5.4: COALESCE and a list keep the first operand's type, CASE and
        # IF the last's, at the top level and inside a struct alike), so the COALESCE asked
        # below answers for one operator only. Refused wherever the UNION sits: the operator
        # that happens to keep the text member runs, a false refusal (Codex's fifteenth review
        # of #160, and the review gate on the sixteenth round's draft, which exempted a branch
        # and let the struct-nested pair and a list search through).
        return True
    try:
        unified = _parse_type(_duckdb("SELECT typeof(COALESCE("
                                      + ", ".join(f"NULL::{_castable(node)}" for node in known) + "))"))
    except Exception:  # noqa: BLE001 -- not shown safe: the unification could not be asked
        # A mix DuckDB cannot unify is a bind fault on no row's value, and was left alone; so was
        # a cast target the reader here had rebuilt wrongly (an ENUM without its labels, Codex's
        # fourteenth review), which is the fail-open side. Refused, fail-closed: the statement
        # the engine cannot bind is refused either way.
        return True
    return any(node != unified and _text_becomes_json(node, unified) for node in known)


def _duckdb_type(branch: exp.Expression, type_of, json_as_text: bool = True) -> str | None:
    """The type DuckDB gives a branch, in DuckDB's words, or `_TEXT`. A column's is the
    snapshot's; a cast's its target; a pure value expression's (`7`, `1.5`, `id + 1`, `INTERVAL
    '1 day'`, `[1, 2]`, a nested CASE) is asked of DuckDB with each column replaced by a NULL of
    its snapshot type, so nothing runs and the answer is the engine's (`typeof(7)` is INTEGER,
    `typeof(1.5)` DECIMAL(2,1), `typeof(id + 1)` over an INTEGER id is INTEGER, where the type
    reader here says DOUBLE for each: the review gate on #160). None where it cannot be told
    without running something: a call, a subquery whose projection is not pure. The type
    reader's guess is not taken instead (Codex's seventh review of #160: it typed a nested CASE
    of integers and a counted subquery DOUBLE, and 'nan' passed the cast to DOUBLE where DuckDB
    converts it to INTEGER and BIGINT on the row that takes it, and fails). A bare JSON is
    `_TEXT` too, text to the comparisons this answers for, unless `json_as_text` is off: a
    part of an unknown value's syntax that holds JSON decides the unknown's type."""
    while isinstance(branch, exp.Paren):
        branch = branch.this
    kind = None
    parameter = _lambda_parameter_type(branch, type_of)
    if parameter is _UNREADABLE:
        return _UNREADABLE
    if parameter is not None:
        kind = parameter
    elif isinstance(branch, exp.Column):
        kind = type_of(branch)
    elif isinstance(branch, exp.Cast):
        kind = branch.to.sql(dialect="duckdb")
    elif _scalar_projection(branch) is not None:
        # A scalar subquery is its one projection's type (the gate's `(SELECT id + 1 FROM
        # entitlement LIMIT 1)` beside 'nan'); the projection alone is handed to DuckDB, never
        # the subquery, whose FROM would run; a set operation's branches unified.
        kind = _subquery_type(branch, type_of)
    else:
        kind = _pure_type(branch, type_of)
    if kind is None:
        return None
    try:
        parsed = _parse_type(kind)  # DuckDB's own grammar: a nested unnamed struct reads too
    except ValueError:
        # A declared type (a column's, from the snapshot; a cast's target) the reader cannot
        # parse is not an unknown value: it may hold JSON, and reading it as unknown let a
        # UNION("a""b" JSON) member pass (Codex's sixteenth review of #160). Refused by every
        # reader of this answer.
        return _UNREADABLE
    if parsed[0] == "leaf" and (_bare(parsed[1]) in _TEXT_NAMES or (json_as_text and _bare(parsed[1]) == "JSON")):
        return _TEXT
    return kind


def _stand_in(kind: str) -> str:
    """A value of type `kind` DuckDB types a part of: a typed NULL for a leaf, where a NULL
    container's element or field types as NULL (`typeof((NULL::JSON[])[1])` is `"NULL"`,
    measured), a one-element list, a struct of stand-in fields and a one-entry map for the
    containers."""
    parsed = _parse_type(kind)

    def build(node) -> str:
        if node[0] == "leaf":
            return f"NULL::{_castable(node)}"
        if node[0] == "array":
            return f"[{build(node[1])}]"
        if node[0] == "map":
            return f"MAP([{build(node[1])}], [{build(node[2])}])"
        fields = ", ".join(f"'{(name or f'f{position}').replace(chr(39), chr(39) * 2)}': {build(field)}"
                           for position, (name, field) in enumerate(node[1], 1))
        return "{" + fields + "}"

    return build(parsed)


def _declares(lam: exp.Lambda, name: str) -> bool:
    """Whether the lambda declares a parameter so named, the name folded."""
    return name.lower() in {p.name.lower() for p in lam.expressions}


def _parameter_in_another_case(node: exp.Expression) -> bool:
    """Whether `node` names a lambda's parameter in another case than the nearest lambda
    declaring it, folded, spells it. DuckDB binds `X` under `x -> ...` to the parameter in a
    WHERE (Codex's forty-first review of #160: an inner `X -> ...` shadowed an outer `x`, and
    `list_transform(tags, x -> list_transform([attrs], X -> x = region))` was approved, Malformed
    JSON on the row) and to a column of the folded name in a SELECT list where one is in scope
    (the review gate on round 50, measured on DuckDB 1.5.4: `list_transform(tags, X -> x)`
    read the column `x`, so a filter `(SELECT list_transform(['q'], X -> x) FROM o LIMIT 1) =
    ['SECRET']` was an oracle on a hidden `o.x`). Two bindings for one spelling, neither the
    parameter's own: such a filter is no predicate here, and the author spells the parameter
    as declared. sqlglot reads the exact spelling as an Identifier and any other as a Column."""
    if not isinstance(node, (exp.Identifier, exp.Column)) or node.args.get("table"):
        return False
    if isinstance(node, exp.Identifier) and (
            isinstance(node.parent, exp.Column)                                            # read through its Column
            or (isinstance(node.parent, exp.Dot) and node is node.parent.expression)        # a struct field's name, `x.X`
            or (isinstance(node.parent, exp.PropertyEQ) and node is node.parent.this)):    # a struct key, `{X: tags}`; a MAP's is a Column or a Var (`as_duckdb_reads`)
        # A name in another role than a reference: a field or a key spelled like a parameter in
        # another case names no parameter, and read as one it refused `list_transform([{X:
        # tags}], x -> list_transform(x.X, y -> y = region))`, which DuckDB runs (Codex's
        # forty-second review of #160). A declaration needs no exemption: its own lambda is the
        # nearest and spells it; a body that is a bare name (`X -> x`) has the lambda as its
        # parent too and is a reference (the review gate on round 51).
        return False
    lam = node.find_ancestor(exp.Lambda)
    while lam is not None:
        if _declares(lam, node.name):
            return node.name not in {p.name for p in lam.expressions}
        lam = lam.find_ancestor(exp.Lambda)
    return False


def _reads_a_column(node: exp.Expression) -> bool:
    """Whether a value reads a row's data: a column, or a lambda's parameter, which stands for
    an element of the list walked and is no constant. Every rule asking this through
    `find(exp.Column)` read a parameter as a constant or a literal (the review gate's three
    rounds on the forty-seventh commit, one assumption: `list_filter(tags, x -> x = id)` and
    `x::INT = 1` were approved, text converted on the row), where the wholesale refusal of a
    list the reader could not type had covered them."""
    return any(isinstance(inner, exp.Column) or is_lambda_parameter(inner) for inner in node.walk())


def _type_from_shape(shape) -> str | None:
    """A DuckDB type for a shape (`_shape_of`): JSON and VARCHAR leaves, the containers over
    them; None where a leaf's type the shape does not carry (`other`), `_UNREADABLE` for one
    the reader could not read."""
    if shape[0] == "leaf":
        return {"json": "JSON", "text": "VARCHAR", "unreadable": _UNREADABLE}.get(shape[1])
    parts = [_type_from_shape(part) for part in ([shape[1]] if shape[0] == "array" else [shape[1], shape[2]] if shape[0] == "map" else [field for _, field in shape[1]])]
    if any(part is _UNREADABLE for part in parts):
        return _UNREADABLE
    if any(part is None for part in parts):
        return None
    if shape[0] == "array":
        return parts[0] + "[]"
    if shape[0] == "map":
        return f"MAP({parts[0]}, {parts[1]})"
    fields = ", ".join(f'"{(name or f"f{position}").replace(chr(34), chr(34) * 2)}" {part}'
                       for position, ((name, _), part) in enumerate(zip(shape[1], parts), 1))
    return f"STRUCT({fields})"


def _lambda_parameter_type(node: exp.Expression, type_of) -> str | None:
    """The type of a lambda's parameter, for a reference to it inside the body: the element
    type of the list the call walks for the first parameter, BIGINT for an index parameter
    (`(x, i) -> ...`), as DuckDB binds them. None for a name that is no parameter, or where
    the list walked cannot be typed, which leaves the parameter to the shape rules
    (`_shape_of`); `_UNREADABLE` where the list's type cannot be read. The body's own
    comparisons are walked like any other, and reading the parameter as untyped text they
    approved `list_filter([attrs], x -> x = region)`, Malformed JSON on the row (the review
    gate on the forty-seventh round)."""
    if not isinstance(node, (exp.Identifier, exp.Column, exp.Var)) or node.args.get("table"):
        return None
    name = node.name
    lam = node.find_ancestor(exp.Lambda)
    while lam is not None:
        params = [p.name for p in lam.expressions]
        if name in params:
            call = lam.parent
            args = _builder_arguments(call) if isinstance(call, exp.Func) else []
            walked = next((arg for arg in args if arg is not lam), None)
            if walked is None:
                return _UNREADABLE
            # `list_reduce(list, (acc, x[, i]) -> ...)` binds the accumulator and the element
            # to the element's type and the third parameter to the index; a transform or a
            # filter binds the first to the element and the second to the index (the gate).
            reduce = isinstance(call, exp.Anonymous) and call.name.lower() in ("list_reduce", "array_reduce", "reduce")
            if params.index(name) >= (2 if reduce else 1):
                return "BIGINT"
            if reduce and params.index(name) == 0 and len(args) >= 3:
                # `list_reduce(list, lambda, initial)`: the accumulator is the initial value's
                # type (the gate: read as the element's, `acc = 'z'` over a JSON initial was
                # text against text and approved, Malformed JSON on the row).
                kind = _duckdb_type(args[2], type_of, json_as_text=False)
                if kind is _TEXT:
                    return "VARCHAR"  # a text initial: `acc = id` converts the text on the row (the gate on the forty-seventh commit)
                return kind
            kind = _duckdb_type(walked, type_of, json_as_text=False)
            if kind is None or kind is _TEXT:
                # A list the reader cannot type is read by its shape, which carries the JSON
                # its parts hold (`[TRY_CAST(lower(region) AS JSON)]`: the gate, where an
                # untyped parameter read `x = 'zz'` as text against text).
                try:
                    return _type_from_shape(_element_of(_shape_of(walked, type_of)))
                except _JsonMeetsText:
                    return _UNREADABLE  # the list raises by itself
            if kind is _UNREADABLE:
                return _UNREADABLE
            try:
                parsed = _parse_type(kind)
            except ValueError:
                return _UNREADABLE
            return _castable(parsed[1]) if parsed[0] == "array" else _UNREADABLE
        lam = lam.find_ancestor(exp.Lambda)
    return None


def _literal_cannot_convert(node: exp.Expression, type_of, engine: str) -> bool:
    """A text literal on a branch beside a branch of a known non-text type takes the branches'
    type, and is converted on the rows that take it: `CASE WHEN id = 1 THEN 7 ELSE 'north' END =
    7` runs on the first row and fails on the second (measured on DuckDB; Codex's fifth review of
    #160), as do a DATE, a BOOLEAN and an INTERVAL beside `'x'`. Whether a literal converts is
    DuckDB's to say, asked through TRY_CAST to the type DuckDB unifies the typed branches to
    (Python's parsers take an out-of-range integer, Unicode digits, a basic ISO date and `nan`,
    which DuckDB refuses: the review gate); refused where DuckDB cannot be asked. A text branch
    (a column, a cast) beside the literal means the value is text, or the mix is a bind fault on
    no row's value, so no literal is converted. A branch whose type cannot be told without
    running it, a call or a subquery with an aggregate, leaves the literal's target unknown,
    and the literal is refused (Codex's seventh review of #160); a cast in its place, `CAST('7'
    AS DOUBLE)`, is a typed branch and not a literal."""
    literals, kinds, unknown = [], [], False
    for branch in _branches(node):
        while isinstance(branch, exp.Paren):
            branch = branch.this
        if isinstance(branch, exp.Literal) and branch.is_string:
            literals.append(branch.this)
        elif not isinstance(branch, exp.Null):
            # JSON kept apart from text: a literal beside a JSON branch is parsed as JSON on
            # the row, `attrs = 'a'` Malformed JSON (the review gate on the forty-seventh
            # round), where `'{"a": 1}'` converts; asked of DuckDB through TRY_CAST like any
            # other type.
            kind = _duckdb_type(branch, type_of, json_as_text=False)
            if kind is None or kind is _UNREADABLE:
                unknown = True
            elif kind is _TEXT:
                return False
            else:
                kinds.append(kind)
    if not literals:
        return False
    if unknown:
        return True
    if not kinds:
        return False
    try:
        unified = _duckdb("SELECT typeof(COALESCE(" + ", ".join(f"NULL::{k}" for k in kinds) + "))")
        if _parse_type(unified)[0] != "leaf":
            # To a list, a struct or a map, TRY_CAST gives a container of NULLs where an
            # element does not convert (`TRY_CAST('[north]' AS INTEGER[])` is `[NULL]`), not
            # NULL, so it cannot say whether the literal converts; the literal is refused, and
            # `CAST('[1]' AS INTEGER[])` is a typed branch (the review gate on #160).
            return True
        return any(not _duckdb(f"SELECT TRY_CAST($1 AS {unified}) IS NOT NULL", [text])
                   for text in literals)
    except Exception:  # noqa: BLE001 -- unreadable: the literal may fail on a row, refused
        return True


def _nvl_converts_a_text_column(node: exp.Expression, type_of, engine: str) -> bool:
    """Oracle's NVL and NVL2 take their leading argument's type and convert the other argument
    to it row by row: `NVL(id, region)` is ORA-01722 on a row whose id is NULL and whose region
    is not a number (measured; the review gate on #160), where COALESCE and CASE refuse the mix
    at parse, on no row's value."""
    if isinstance(node, exp.Coalesce) and node.args.get("is_nvl"):
        lead, others = node.this, node.expressions
    elif isinstance(node, exp.Nvl2):
        lead, others = node.args["true"], [node.args["false"]]
    else:
        return False
    typed = _known_type(lead, type_of, engine)
    if typed is None or typed.this in exp.DataType.TEXT_TYPES:
        return False
    return any((known := _known_type(other, type_of, engine)) is not None
               and known.this in exp.DataType.TEXT_TYPES and _reads_a_column(other)
               for other in others)


def _sides(node: exp.Expression) -> list:
    """The values a comparison, NULLIF, IN or BETWEEN sets against each other."""
    if isinstance(node, exp.In):
        sides = [node.this, *node.expressions]
        query = node.args.get("query")
        if query is not None:
            # The set query's one projection, a set operation's branches unified: typed as the
            # scalar subquery it would be (`region IN (SELECT attrs ... UNION ALL SELECT attrs
            # ...)` parsed region as JSON on the row, the query dropped as no plain SELECT:
            # Codex's twenty-fourth review of #160). The node itself, never re-wrapped.
            sides.append(query)
        return sides
    if isinstance(node, exp.Between):
        return [node.this, node.args.get("low"), node.args.get("high")]
    # `= ANY (SELECT ...)`, `= ALL (...)` and `= SOME (...)` compare with each value the subquery
    # yields (the same review: `region = ANY(SELECT attrs FROM claim)` approved and parsed);
    # sqlglot wraps ANY's query in a Subquery and ALL's and SOME's in none, read alike.
    return [side.this if isinstance(side, (exp.Any, exp.All)) else side
            for side in (node.this, node.expression)]


def _json_beside_a_literal(sides, type_of) -> bool:
    """Whether a comparison sets a JSON value against a text literal no JSON parses: DuckDB
    converts the literal to JSON, `attrs = 'a'` Malformed JSON on every row where
    `'{"a": 1}'` converts (the review gate on the forty-seventh round, where the text-column
    rule counts no literal and the container rule coerces a literal side to the other). The
    JSON side is read with JSON kept apart from text; whether the literal parses is asked of
    DuckDB through TRY_CAST, with no data."""
    literals = [side.this for side in sides if isinstance(side, exp.Literal) and side.is_string]
    if not literals:
        return False
    for side in sides:
        if isinstance(side, exp.Literal):
            continue
        kind = _duckdb_type(side, type_of, json_as_text=False)
        if kind is None or kind is _TEXT or kind is _UNREADABLE:
            continue
        try:
            parsed = _parse_type(kind)
        except ValueError:
            continue
        if parsed[0] == "leaf" and _bare(parsed[1]) == "JSON":
            try:
                return any(not _duckdb("SELECT TRY_CAST($1 AS JSON) IS NOT NULL", [text]) for text in literals)
            except Exception:  # noqa: BLE001 -- not shown safe
                return True
    return False


def _converts_a_text_column(node: exp.Expression, type_of, engine: str) -> bool:
    """Whether a comparison sets a text column against a value of another type."""
    text = other = False
    for side in _sides(node):
        while isinstance(side, exp.Paren):
            side = side.this  # `(region) = 7` converts the column as `region = 7` does (Codex, #160)
        known = _type_of_value(side, type_of, engine)  # a container accessor's, as DuckDB's
        if known is None:
            continue
        if known.this in exp.DataType.TEXT_TYPES:
            # A text side holding a column is converted row by row: the column itself, or a
            # text-typed value over one (`NVL(region, id) = 7` on Oracle, `COALESCE(region, 'x')
            # = 7` on DuckDB, measured). A text literal holds no column and is never counted.
            # The column may sit in a condition: a literal the row chooses by a column is read on
            # the rows that choose it, and whether it converts is not evaluated here, so
            # `CASE WHEN id > 0 THEN 'x' ELSE '1' END = 7` is refused (it fails on the rows with
            # id > 0, the review gate on #160) and so is the same with '0', which would run; the
            # operator writes such literals in the other side's type.
            text = text or _reads_a_column(side)
        else:
            other = True
    return text and other


def raising_conversion(filt: str, table: str, dialect: str, policy: AccessPolicy, *, executes_as: str | None = None,
                       schemas: dict[str, str] | None = None) -> exp.Expression | None:
    """The first conversion in `table`'s row filter that can raise on a row's value, else None.

    For a filter `_validate_filter` accepted. Two rules, by the shape. An explicit conversion
    (a cast, a parse) is type-aware where the snapshot knows the operand's type, which takes a
    bare column: `CAST(id AS BIGINT)` over an INTEGER cannot fail, and is kept; an operand
    reading no column is a constant, which cannot fail on a row; anything else is refused, an
    expression's type, or a column's the snapshot does not record, being unknown. An implicit
    conversion (a comparison, NULLIF, Oracle's NVL and NVL2) is refused only where both sides'
    types are known and one is a text column or a text-typed value over one: a side of unknown
    type (`UPPER(region) > 0`, `NVL(id, TRIM(region))`) is not counted, since refusing every
    comparison with an untyped expression would refuse most filters, and the guide says so. The
    check matches known spellings; it is not a proof.
    """
    engine = (executes_as or dialect).lower()
    wrapped = _parsed(filt, dialect, wrapped=True)
    owners = _names_bound(wrapped, engine, table)
    # A name written with a schema is read from the table `_pinned_filter` ties it to, so its type is that column's.
    in_full = _names_bound(wrapped, engine, table, _known_to_a_filter(set(), policy.policy_schema, schemas))
    if owners is None or in_full is None:
        return wrapped  # refused when it was validated; here too, as no type of its columns can be told
    owners |= {id(c): in_full.get(id(c)) for c in wrapped.find_all(exp.Column) if c.args.get("db") is not None}

    def types_of(key: str) -> dict[str, str]:
        key = table if key == _SUBJECT else key
        return next((cols for obj, cols in policy.policy_types.items()
                     if names_one_object(key, [obj])), {})

    def type_of(column: exp.Column) -> str | None:
        owner = owners.get(id(column))
        if owner is None and not column.table:
            # Unqualified, which the resolver leaves unowned: the one table of the column's own
            # SELECT that has a column of that name, as `_validate_filter` reads it. None where no
            # table or more than one does -- a correlated reference among them -- so it is unknown.
            select = column.find_ancestor(exp.Select)
            # The SELECT's own sources, not a subquery's inside it: `COALESCE(attrs, (SELECT attrs
            # FROM claim WHERE id = 1))` reads the outer `attrs` from the filtered table alone,
            # and counting the subquery's `claim` beside it read the name as ambiguous and the
            # JSON column as unknown (Codex's fifth review of #160).
            own = [t for t in base_tables(select, engine)
                   if t.find_ancestor(exp.Select) is select] if select is not None else []
            while select is not None and select.args.get("from_") is None:
                # A SELECT with no FROM at all reads the enclosing one's sources, as the engine
                # resolves a correlated name (`(SELECT region) = 7`: Codex's twenty-third
                # review of #160, the column unknown and the conversion unread). One with a
                # FROM, a derived table among its sources, keeps its own, so a derived column
                # is not read as the outer base column of the same name (the review gate).
                select = select.find_ancestor(exp.Select)
                own = [t for t in base_tables(select, engine)
                       if t.find_ancestor(exp.Select) is select] if select is not None else []
            having = [key for key in {object_key(t) for t in own}
                      if column.name.lower() in types_of(key)]
            owner = having[0] if len(having) == 1 else None
        return None if owner is None else types_of(owner).get(column.name.lower())

    for node in wrapped.args["where"].walk():  # the WHERE node itself first: the filter is a boolean position
        if engine == "duckdb":
            text = _text_in_a_boolean_position(node, type_of, engine)
            if text is not None:
                return text
        if engine == "duckdb" and _is_union_extract(node) and not (
                isinstance(node.expressions[1], exp.Literal) and node.expressions[1].is_string):
            return node.expressions[1]  # the TAG: a constant the engine resolves and the reader
            # cannot (`'a' || ''`, `CAST('a' AS VARCHAR)`), which left the whole container
            # unknown and a raising comparison approved (Codex's thirtieth review of #160)
        if engine == "duckdb" and _is_typed_call(node) and _extract_path(node) is not None \
                and _path_shape(_extract_path(node), type_of) is None:
            return _extract_path(node)  # the PATH, whose shape the reader cannot tell: scalar
            # or list is the engine's call, and either reading approves a conversion the other
            # refuses; returned rather than the call so the refusal names the path
        if engine == "duckdb" and isinstance(node, (exp.SetOperation, exp.Values)):
            # A set operation unifies its branches' projections as a branched value's branches
            # are unified, each branch converted to the unified type on the rows it yields:
            # `(SELECT attrs ... UNION ALL SELECT region ... LIMIT 1) IS NOT NULL` parsed region
            # as JSON (Codex's twenty-fourth review of #160).
            columns = _set_columns(node)
            if columns is not None and any(len(column) > 1 and (
                    _values_coerce_to_json(column, type_of, engine)
                    or _json_inside_a_container(column, type_of)) for column in columns):
                return node  # per output position, whatever the width (the twenty-fifth
                # review); a VALUES list's rows unify as a set operation's branches do (the gate)
        called = _call_name(node)
        if engine == "duckdb" and (isinstance(node, _JSON_PARSES) or called in _UNTYPED_JSON_PARSES):
            # The typed readers parse their first argument; an untyped one may parse any (both of
            # `json_contains` and `json_merge_patch` do), so each argument must be safe. An untyped
            # reader is named by the engine's call, never by sqlglot's node: sqlglot promotes
            # readers to nodes of their own between releases (`from_json` in 30.29, M228).
            sources = [node.this] if isinstance(node, _JSON_PARSES) else _call_args(node)
            if called in _STRICT_JSON_TRANSFORMS:
                if any(_reads_a_column(source) for source in sources):
                    return node  # raises on a well-formed value too, see _STRICT_JSON_TRANSFORMS
                continue
            if all(_json_cannot_fail(source, type_of, engine) for source in sources):
                continue
            return node
        if isinstance(node, (*_COMPARISONS, exp.Nullif)):
            # NULLIF compares its two arguments as `=` does (measured: `NULLIF(region, 7)`
            # converts the column, Codex's second review of #160).
            if _converts_a_text_column(node, type_of, engine):
                return node
            if engine == "duckdb" and (_json_inside_a_container(_sides(node), type_of)
                                       or _json_beside_a_literal(_sides(node), type_of)):
                return node
            continue
        if engine == "oracle" and _nvl_converts_a_text_column(node, type_of, engine):
            return node
        if engine == "duckdb" and isinstance(node, _BRANCHED) and (
                _coerces_to_json(node, type_of, engine)
                or _json_inside_a_container(_branches(node), type_of)
                or _literal_cannot_convert(node, type_of, engine)):
            return node
        if engine == "duckdb" and (isinstance(node, exp.Bracket)
                                   or (isinstance(node, exp.ToMap) and isinstance(node.this, exp.Bracket))
                                   or (isinstance(node, exp.Anonymous) and node.name.lower() in _MAP_LOOKUPS)):
            # A map looked up by a key: the key is converted to the map's key type, so a text
            # key beside a JSON-keyed map is parsed on every row (Codex's eleventh review of
            # #160). The map is typed by DuckDB; its key type stands in for the map beside
            # the key under both readings. A list subscripted by a number converts nothing.
            # A subscripted map literal is parsed with the bracket inside the map (the review
            # gate on cd17747: `MAP {...}[region]`), so the map is rebuilt over its struct.
            map_only = isinstance(node, exp.Anonymous) and node.name.lower() in _MAP_ONLY_LOOKUPS
            if isinstance(node, exp.ToMap):
                bracket = node.this
                container = exp.ToMap(this=bracket.this.copy())
                container.parent = node
                key = bracket.expressions[0] if bracket.expressions else None
            elif isinstance(node, exp.Bracket):
                container, key = node.this, (node.expressions[0] if node.expressions else None)
            else:
                operands = list(node.expressions)
                container, key = (operands + [None, None])[:2]
            kind = _type_of_value(container, type_of, engine) if container is not None else None
            if (key is not None and kind is not None and kind.this == exp.DataType.Type.MAP
                    and kind.expressions and isinstance(kind.expressions[0], exp.DataType)):
                key_type = exp.Cast(this=exp.Null(), to=kind.expressions[0].copy())
                key_type.parent = node
                pair = [key_type, key]
                if _values_coerce_to_json(pair, type_of, engine) or _json_inside_a_container(pair, type_of):
                    return node
            elif key is not None and kind is None and map_only:
                return node  # a map the reader cannot type may be keyed by JSON (the gate)
        if engine == "duckdb" and (isinstance(node, _LIST_SEARCHES) or (
                isinstance(node, exp.Anonymous) and node.name.lower() in _LIST_SEARCH_NAMES)):
            # A list search unifies the list's element type with what is searched for, or with
            # the other list's elements: `list_contains([attrs], region)` and `array_position`
            # parse region as JSON on every row (Codex's tenth review of #160). Read as the
            # element (the list subscripted) beside the argument, or the two lists together.
            if isinstance(node, exp.Anonymous):
                operands = list(node.expressions)
                haystack, needle = (operands + [None, None])[:2]
            else:
                haystack, needle = node.this, node.args.get("expression")
            if isinstance(node, exp.Contains):
                # DuckDB's `contains` searches a string as well as a list: a list search only
                # where the reader types the first argument as a list (the review gate: over a
                # JSON column it is the string search, and over a list a call returns it is
                # left to the other rules).
                kind = _type_of_value(haystack, type_of, engine) if haystack is not None else None
                if kind is None or kind.this not in (exp.DataType.Type.ARRAY, exp.DataType.Type.LIST):
                    haystack = None
            if haystack is not None and needle is not None:
                pairs = isinstance(node, _LIST_PAIRS) or (
                    isinstance(node, exp.Anonymous) and node.name.lower() in _LIST_PAIR_NAMES)
                element = exp.Bracket(this=haystack.copy(), expressions=[exp.Literal.number(1)])
                element.parent = node
                pair = [haystack, needle] if pairs else [element, needle]
                if _values_coerce_to_json(pair, type_of, engine) or _json_inside_a_container(pair, type_of):
                    return node
                lists = pair if pairs else [element]
                if any(_untypable(value, type_of, engine) for value in lists):
                    # A list the reader cannot type (`list_distinct([attrs])`, a call) may hold
                    # JSON, and the search would parse what it looks for (the review gate on
                    # e12b82d): refused, fail-closed. The value searched for, where untyped
                    # beside a JSON element, is refused above, and beside a text element it
                    # parses nothing. Typed in DuckDB's own grammar: sqlglot's DataType does
                    # not read `STRUCT(INTEGER, "NULL"[])`, which `row(id, [])` is, and the
                    # valid search over it was refused (Codex's eighteenth review of #160).
                    return node
        if engine == "duckdb" and (isinstance(node, (exp.Array, exp.ToMap)) or (
                isinstance(node, exp.Anonymous) and node.name.lower() in _LIST_CONSTRUCTORS)):
            # A list's elements, and a map's keys and its values, are unified to one type as a
            # branched value's branches are: `[attrs, region]` is JSON[], region parsed on every
            # row (Codex's ninth review of #160: indexed, wrapped in a struct, or as a map's
            # values, approved and Malformed JSON on the hidden row). The list spelled as a
            # call (`array_value`, `list_value`, `list_pack`) and a map literal subscripted at
            # once (`MAP {...}['b']`, whose struct sqlglot wraps in the bracket) are the same
            # shapes (the review gate on 3d52790).
            if isinstance(node, exp.ToMap):
                struct = map_struct(node)
                items = struct.expressions if struct is not None else []
                groups = [[item.this for item in items if isinstance(item, exp.PropertyEQ)],
                          [item.expression for item in items if isinstance(item, exp.PropertyEQ)]]
            else:
                groups = [node.expressions]
            if any(_values_coerce_to_json(group, type_of, engine) or _json_inside_a_container(group, type_of)
                   for group in groups if group):
                return node
        untyped = isinstance(node, exp.Anonymous) and node.name.lower() in _UNTYPED_CONVERSIONS
        if not (untyped or isinstance(node, (exp.Cast, *_PARSES))):
            continue
        if (isinstance(node, exp.TryCast) or node.args.get("safe")
                or node.args.get("default") is not None):
            continue  # TRY_CAST, or Oracle's DEFAULT ... ON CONVERSION ERROR
        operands = node.expressions if untyped else [node.this]
        if not any(_reads_a_column(arg) for arg in operands):
            continue  # a constant cannot fail on a row
        if isinstance(node, exp.Cast) and isinstance(node.this, (exp.Column, exp.Identifier)):
            # The operand's type: the snapshot's for a column, the element walked for a
            # lambda's parameter (`CAST(x AS JSON)` over a JSON element, `i::VARCHAR` over the
            # index: round 47).
            if is_lambda_parameter(node.this):
                source = _lambda_parameter_type(node.this, type_of)
            else:
                source = type_of(node.this) if isinstance(node.this, exp.Column) else None
            if source is not None and source is not _UNREADABLE and _cast_cannot_fail(source, node.to, engine):
                continue
        return node
    return None


def _spelled_for(node: exp.Expression, engine: str) -> str:
    """The node's text for the operator's log: the engine's dialect where its generator prints it,
    DuckDB's otherwise, the tree's own repr last. The log line rendered `CAST(MAP {region: 1}[region]
    AS INT)` for Postgres and Oracle, whose generators name a struct's field by a plain identifier,
    and raised out of both deciders before the refusal it describes was built, so one such policy
    failed every read and write of its table (Codex's forty-eighth review of #160)."""
    for dialect in (engine, "duckdb"):
        try:
            return node.sql(dialect=dialect)
        except Exception:  # noqa: BLE001 -- a log line must not fail the refusal it describes
            continue
    return repr(node)


def _typed_boolean(value: exp.Expression, type_of, engine: str) -> bool:
    kind = _type_of_value(value, type_of, engine)
    return kind is not None and kind.this == exp.DataType.Type.BOOLEAN


def _text_in_a_boolean_position(node: exp.Expression, type_of, engine: str) -> exp.Expression | None:
    """The text column DuckDB converts to BOOLEAN where `node` consumes a boolean: the sides of AND
    and OR, NOT's operand, the left of IS TRUE and IS FALSE, an IF's condition (which a searched
    CASE's WHEN arms are to the parser, so the walk meets them as IF nodes; a simple CASE's arms are
    IF nodes too, and their WHEN value is compared with the operand, no condition: Codex's
    fifty-second review of #160), a list filter's lambda result (`list_filter(tags, x -> x)` over
    text elements, the same review; `filter` and `array_filter` are the one node), a simple CASE's operand
    beside a WHEN value the reader types as BOOLEAN (a literal or a comparison: the review gate on
    round 70) and each WHEN value beside an operand it types so (round 73's gate), and every WHERE, HAVING and ON the filter holds, the filter's own
    WHERE, a subquery's, an aggregate's FILTER clause (a WHERE to the parser) and a join's ON among
    them (the review gate on round 69). Text that is no boolean's spelling raises on the row
    (`region IS TRUE` over 'north': Codex's fifty-first review of #160), where a number converts
    and `TRY_CAST(value AS BOOLEAN)` gives NULL; the validator's enumerated comparisons never saw
    these positions. A text literal reads no row and is not counted in a boolean position, as the
    comparisons count none (`'true' AND id = 1` runs; `'north' AND id = 1` raises on the operator's
    own text and on no row's value, as `'north' = id` would, and over an empty table runs); a
    literal on a branched value is another matter, counted where the branch's type converts it
    (`_coerces_to_json`). A value the reader cannot type is not counted either, as nowhere else
    (`upper(region) IS TRUE` raises and passes). None where no operand is a text column."""
    if isinstance(node, (exp.And, exp.Or)):
        operands = [node.this, node.expression]
    elif isinstance(node, exp.Not):
        operands = [node.this]
    elif isinstance(node, exp.Is) and isinstance(node.expression, exp.Boolean):
        operands = [node.this]
    elif isinstance(node, exp.If) and isinstance(node.parent, exp.Case) and node.parent.this is not None \
            and any(node is arm for arm in node.parent.args.get("ifs") or ()):
        # A simple CASE's arm: its WHEN value is compared with the operand, read below. The arms
        # alone: an IF as the operand or as the ELSE result is a condition under the same parent
        # (`CASE IF(region, true, false) WHEN true THEN true ELSE false END` and `CASE id WHEN 2 THEN
        # true ELSE IF(region, true, false) END` each raised on 'north' and both deciders approved
        # them: Codex's fifty-third review of #160).
        return None
    elif isinstance(node, (exp.If, exp.Where, exp.Having)):
        operands = [node.this]
    elif isinstance(node, exp.ArrayFilter) and isinstance(node.expression, exp.Lambda):
        operands = [node.expression.this]  # the predicate's result, per element
    elif isinstance(node, exp.Join):
        operands = [node.args["on"]] if node.args.get("on") is not None else []
    elif isinstance(node, exp.Case) and node.this is not None:
        # The operand is compared with each WHEN value, and a text one beside a boolean converts
        # on the row whichever side holds the boolean: the operand beside a boolean WHEN value
        # (the review gate on round 70), and each WHEN value beside a boolean operand (`CASE true
        # WHEN region THEN true ELSE false END` raised on 'north' and both deciders approved it
        # once the arm rule above kept the IF rule from reading it: the review gate on round 73).
        whens = [branch.this for branch in node.args.get("ifs") or ()]
        operands = list(whens) if _typed_boolean(node.this, type_of, engine) else []
        if any(_typed_boolean(when, type_of, engine) for when in whens):
            operands.append(node.this)
    else:
        return None
    for operand in operands:
        if not _reads_a_column(operand):
            continue
        kind = _type_of_value(operand, type_of, engine)
        if kind is not None and kind.this in exp.DataType.TEXT_TYPES:
            return operand
    return None


def _raising_refusal(node: exp.Expression, table: str, engine: str) -> Refusal:
    safe = _SAFE_FORM.get(engine, "a form that cannot fail, or a column of the right type")
    if engine == "duckdb" and node.parent is not None and _is_union_extract(node.parent) \
            and node.parent.expressions[1] is node:
        safe = ("the union member's tag as one string literal: a tag the engine resolves as a "
                "constant and the reader cannot leaves the extract's type, and so the "
                "conversion it meets, unread")
    elif engine == "duckdb" and node.parent is not None and _is_typed_call(node.parent) \
            and _extract_path(node.parent) is node:
        safe = ("the extract's path as one string literal, a list of string literals, or a text "
                "column: whether this path makes the extract one value or a list cannot be told "
                "without running it, and the two are converted differently")
    if engine == "duckdb" and isinstance(node, _BRANCHED):
        safe += (", and a text literal on a branch as CAST('...' AS type): beside a branch of "
                 "another type it is converted to that type on the rows that take it, and beside "
                 "a call or an aggregate the type it would be converted to cannot be told")
    # The conversion is the policy's text, so it goes to the operator's log only.
    logger.warning("row filter for %r: %s can raise on a row's value, which fails every read of "
                   "the table and can quote that value in the error; write %s (M159)",
                   table, _spelled_for(node, engine), safe)
    return Refusal(
        code=RefusalCode.INVALID_ROW_FILTER,
        message=(f"The row-access policy for {table!r} converts a value in a way that can fail on "
                 "the table's data, so it cannot be applied. The operator must rewrite the "
                 f"conversion as {safe}; the server log names it."),
        subject=table,
    )


def _spelled_name(name: str | exp.Identifier, engine: str | None) -> exp.Identifier:
    """`name` as an identifier the engine reads back as that name: quoted where the engine
    reserves the bare word (`null`, `true`, `false`, ...), else as written.

    Forced quoting only where the word is reserved: a bare reserved word is no name to the
    engine, so the governed query will not parse (M233); but quoting a NON-reserved bare
    identifier folds differently on Oracle and Postgres, which would change the identity the
    outer query's references resolve to, so those stay bare. An identifier written quoted stays
    quoted, for the same reason the other way: on PostgreSQL `"O"` unquoted is `o`, another name,
    and on Oracle `"o"` unquoted is `O`."""
    ident = name.copy() if isinstance(name, exp.Identifier) else exp.to_identifier(name)
    if not ident.args.get("quoted") and bare_table_reserved(ident.name, engine):
        ident.set("quoted", True)
    return ident


# The words Oracle reads as its own after a qualifier too, which a column of that name is read by only quoted (measured
# on Oracle Free 23: `S.ROWNUM` and `S.SYSDATE` are ORA-03050, `S."ROWNUM"` the column).
_ORACLE_OWN_WORDS = frozenset({"SYSDATE", "SYSTIMESTAMP", "CURRENT_DATE", "CURRENT_TIMESTAMP", "LOCALTIMESTAMP"})


def _stored_on_oracle(name: str) -> exp.Identifier:
    """A column of the snapshot, named for Oracle as stored: bare where Oracle reads the bare word as that column (an
    upper-case name that is no word Oracle answers itself, `authz_guard.ORACLE_ANSWERED`, and reserves none), else
    quoted."""
    from mnemiq.sql.authz_guard import ORACLE_ANSWERED  # authz_guard imports this module

    plain = (re.fullmatch(r"[A-Z][A-Z0-9_$#]*", name) is not None and name not in ORACLE_ANSWERED
             and name not in _ORACLE_OWN_WORDS and not reserved(name, "oracle"))
    return exp.to_identifier(name, quoted=not plain)


def _stored_column(name: str, engine: str | None) -> exp.Identifier:
    """A column of the snapshot, named for `engine` (not Oracle, `_stored_on_oracle`) as stored
    (`identifiers.column_as_stored`): on PostgreSQL a column stored as `Secret` is `"Secret"`, since the bare word is
    the column secret, another one or none."""
    return column_as_stored(name, engine)


def _known_as(table: exp.Table) -> exp.Identifier | str:
    """The identifier a table reference is known by in its query, its alias or else its own name,
    as written, quoting kept."""
    alias = table.args.get("alias")
    identifier = alias.this if alias is not None and alias.this is not None else table.this
    return identifier if isinstance(identifier, exp.Identifier) else table.alias_or_name


def _spelled_table(table: exp.Table, engine: str | None) -> exp.Table:
    """The table a filtered derived table reads from: the statement's own reference to it, its catalog, schema and
    name each as written, quotes kept, so the engine reads the table the statement names. Never rebuilt from the
    table's key, which has lost its quotes: on PostgreSQL `"Claim"` is the table Claim, and the bare word `Claim` is
    the table claim, another one or none. A part written bare is quoted where the engine reserves the bare word
    (`bare_table_reserved`). Its ONLY is kept, so a read of an inheritance parent stays a read of that table alone.
    Nothing else of the reference is kept: its alias, and any other clause it carries."""
    node = _reference(table)
    for part in (node.args.get("catalog"), node.args.get("db"), node.this):
        if isinstance(part, exp.Identifier) and bare_table_reserved(part.name, engine):
            part.set("quoted", True)
    return node


def _reference(table: exp.Table) -> exp.Table:
    """The table a reference reads, exactly as written: its catalog, schema and name, quotes kept, and its ONLY."""
    node = exp.Table(**{part: table.args[part].copy() for part in ("catalog", "db", "this")
                        if table.args.get(part) is not None})
    if table.args.get("only"):
        node.set("only", True)
    return node


def _derived_table(
    table: exp.Table, alias: str | exp.Identifier, cols: set[str], masked_cols: set[str], filt: exp.Expression | None,
    fence: bool = False, engine: str | None = None, rows_only: str = "", pin: exp.Identifier | None = None,
) -> exp.Subquery:
    """(SELECT <cols, masked->NULL AS c> FROM table [WHERE filt [AND ROWNUM > 0] [OFFSET 0]]) AS alias; on Oracle, with
    no column to project, a constant named `rows_only`, for a table read for its rows alone none of whose columns may be
    read. `table` is the statement's reference to the table, which the derived table reads as written
    (`_spelled_table`); each column, projected or masked, is named as the snapshot stores it (`_stored_column`, and on
    Oracle `_stored_on_oracle` or as written), so the derived table reads that column and gives it that name.

    With `pin` (`_pin`), the table is read as `table AS pin` and each column projected as `pin.c`, as `filt`'s own
    names already are (`_pinned_filter`): no other source in reach goes by the pin, so a column the table does not
    have is the engine's error, never one the engine reads from another source.

    `fence` only where there is a filter: a mask removes no row, and a merged mask still reads
    NULL, so only a filter has rows for the outer predicates to reach first (`_FENCED`). The fence is
    `AND ROWNUM > 0` on Oracle and `OFFSET 0` on PostgreSQL and DuckDB (`OFFSET_FENCED`)."""
    projections: list[exp.Expression] = []
    if not cols and (engine or "").lower() == "oracle":
        projections.append(exp.alias_(exp.Literal.number(1), rows_only or ROWS_ONLY))
    # Folded on both sides: `cols` carries the snapshot's column spelling and `masked_cols` the
    # policy's, and a mask that matches the table but not the column name nulls nothing.
    folded_masked = {m.lower() for m in masked_cols}
    oracle = (engine or "").lower() == "oracle"
    for c in sorted(cols):
        if c.lower() in folded_masked:
            projections.append(exp.alias_(exp.null(), c if oracle else _stored_column(c, engine)))
        elif pin is not None and oracle:
            projections.append(exp.column(_stored_on_oracle(c), table=pin.copy()))
        else:
            projections.append(exp.column(c if oracle else _stored_column(c, engine),
                                          table=pin.copy() if pin is not None else None))
    source = _spelled_table(table, engine)
    if pin is not None:
        source.set("alias", exp.TableAlias(this=pin.copy()))
    inner = exp.select(*projections).from_(source)
    if filt is not None:
        inner = inner.where(filt)
        if fence and (engine or "").lower() in OFFSET_FENCED:
            inner.set("offset", exp.Offset(expression=exp.Literal.number(0)))
        elif fence:
            inner = inner.where(exp.GT(this=exp.column("ROWNUM"), expression=exp.Literal.number(0)))
    return exp.Subquery(this=inner, alias=exp.TableAlias(this=_spelled_name(alias, engine)))


# The name of the constant the policy's derived table projects for a table it may project no column of, where the
# statement uses no name of it (`_rows_only`).
ROWS_ONLY = "MNEMIQ_ROW"
# The alias the policy's derived table reads its table by (`_pin`), and the pattern every such alias matches.
PIN = "mnemiq_source"
PIN_NAME = re.compile(r"mnemiq_source(_[1-9]\d*)?", re.IGNORECASE)
# The name a WITH query of the statement is given where a row filter is laid into it (`_withs_apart`).
WITH_NAME = "mnemiq_with"


def _pin(taken: set[str], engine: str | None, base: str = PIN) -> exp.Identifier:
    """`base`, or `<base>_<n>` for the least n, as a name `taken` does not hold, folded: `taken` is every name the
    statement and the policy's filters write and every column name of the schema, so no source and no column in reach of
    a derived table's own names goes by it. Upper case on Oracle, as Oracle folds it, unquoted; the name is added to
    `taken`."""
    name, n = base, 0
    while name.lower() in taken:
        n += 1
        name = f"{base}_{n}"
    taken.add(name.lower())
    return exp.to_identifier(name.upper() if (engine or "").lower() == "oracle" else name)


def _pins_taken(ast: exp.Expression, policy: AccessPolicy, schema: dict[str, set[str]], dialect: str) -> set[str]:
    """Every name, folded, that the statement writes, that a row filter of the policy writes, and that the schema
    holds as a table or a column: what a pin must not be (`_pin`), so no source and no column in reach goes by it."""
    taken = {identifier.name.lower() for identifier in ast.find_all(exp.Identifier)}
    for text in policy.row_filters.values():
        try:
            taken |= {identifier.name.lower() for identifier in parse_one(text, read=dialect).find_all(exp.Identifier)}
        except Exception:  # noqa: BLE001 -- a filter that does not parse is refused where it is read
            continue
    return taken | {part.lower() for table, names in schema.items() for part in [*table.split("."), *names]}


def _taken_by_oracle(withs: list[exp.With], named: dict[int, exp.CTE], engine: str | None) -> exp.Table | None:
    """On Oracle, the first name one of the statement's WITH queries reads that is its own or a later one's of its
    clause: Oracle takes it for that query, which recurses or is refused (ORA-32031), and the decider for a table, but
    for its own name in a recursion written RECURSIVE (`scope.cte_bindings`, whose answer `named` is)."""
    for clause in withs if (engine or "").lower() == "oracle" else ():
        for at, cte in enumerate(clause.expressions):
            names = {resolve_name(query, engine) for query in clause.expressions[at:]}
            itself_or_inner = {id(query) for query in cte.find_all(exp.CTE)}
            for table in cte.this.find_all(exp.Table):
                if resolve_name(table, engine) in names and id(named.get(id(table))) not in itself_or_inner:
                    return table
    return None


def _withs_apart(withs: list[exp.With], reads: list[tuple[exp.Table, exp.CTE]], taken: set[str],
                 engine: str | None) -> None:
    """Give each query of the statement's own WITH clauses, `withs`, a name of its own (`_pin`), and read it by that
    name wherever the statement does (`reads`, each with the query it names: `scope.cte_bindings`), still known there as
    the statement knows it: `FROM w` as `FROM mnemiq_with AS w`, `FROM w AS x` as `FROM mnemiq_with AS x`. So a row
    filter's tables are the ones its operator named, whatever the statement calls its WITH queries, in the filter's text
    and in a function it calls alike; and what the statement writes of a query, a column by its name among them, reads
    as before. Two queries one clause gives one name share the new one, so the engine refuses them as it did."""
    oracle = (engine or "").lower() == "oracle"
    named: dict[int, exp.Identifier] = {}
    for clause in withs:
        given: dict[str | None, exp.Identifier] = {}
        for cte in clause.expressions:
            name = resolve_name(cte, engine)
            if name is None or name not in given:
                given[name] = _pin(taken, engine, WITH_NAME)
            named[id(cte)] = given[name]
    for table, cte in reads:
        if table.args.get("alias") is None:
            # As written; on Oracle as Oracle stores it, quoted, for a bare word there can begin a clause (`x FULL`).
            known = exp.to_identifier(resolve_name(table, engine), quoted=True) if oracle else table.this.copy()
            table.set("alias", exp.TableAlias(this=known))
        table.set("this", named[id(cte)].copy())
    for clause in withs:
        for cte in clause.expressions:
            cte.args["alias"].set("this", named[id(cte)].copy())


def _pinned_filter(filt: exp.Expression, cols: set[str], dialect: str, policy_schema: dict[str, set[str]] | None,
                   executes_as: str | None, pin: exp.Identifier, taken: set[str], name: str,
                   schemas: dict[str, str] | None = None) -> exp.Expression | Refusal:
    """`filt`, a validated row filter (`_validate_filter`), with every name it reads tied to the one source it was
    validated against: each source of its own queries' FROM, a table, a WITH query's name or a derived table, is
    given a pin of its own (`_pin`), as an alias where it has none and in place of the alias where it has one, each
    name written with that source's name or alias is written with the pin, and each bare name is qualified by the pin
    of its source, its own table's `pin` for a name of the filtered row. A key a USING join names is left as written,
    as the engine reads it on both sides. The text the filter runs as (`_AS_WRITTEN`) is changed only there, where its
    parse found each name, and read back to the pinned parse, or refused. No other source in reach goes by a pin, so a
    column a source does not have is the engine's error, never one the engine reads from another source.

    A filter with a name no pin can tie to one source (one a NATURAL join may merge, one of a source with no name) is
    refused, for every statement that reads the table, and logged with the word for the operator."""
    from mnemiq.sql.guard import _a_using_key, _natural

    text = marked(filt, _AS_WRITTEN)
    prefix = f"SELECT 1 FROM {_SUBJECT} WHERE "
    wrapped = _parsed(text, dialect, wrapped=True)
    schema = _known_to_a_filter(cols, policy_schema, schemas)
    engine = executes_as or dialect

    def unpinned(word: str, why: str) -> Refusal:
        logger.warning("the row filter for %r reads %s, %s, so no pin ties it to one source; every statement that "
                       "reads the table is refused", name, word, why)
        return Refusal(
            code=RefusalCode.POLICY_TARGET_UNSUPPORTED,
            message=(f"The access policy's row filter for {name!r} reads a name that cannot be tied to the one table "
                     "it reads, so it cannot be applied as decided. This is a limit of this deployment, not of your "
                     "grants."),
            subject=name,
        )

    placed_at: dict[int, tuple] = {}
    items: dict[int, tuple] = {}
    resolved = _names_bound(wrapped, engine, name, schema, placed=placed_at, items=items)
    if resolved is None:
        return unpinned("its names", "which cannot be bound to the sources of its queries")
    places = token_places(prefix + text, dialect)
    where = wrapped.args["where"].this
    edits: list[tuple[int, int, str]] = []  # (start, end exclusive, replacement)

    def spelled(identifier: exp.Identifier) -> str:
        return identifier.sql(dialect=dialect)

    # The source each written qualifier names, read before any alias is changed.
    written = {id(column): _entry_read(column, items) for column in where.find_all(exp.Column)
               if column.table and not isinstance(column.this, exp.Star)}
    subject = wrapped.args["from_"].this
    # Each source of the filter's queries' FROM, by its pin: a table or a WITH query read by name, a derived table.
    pins: dict[int, exp.Identifier] = {}
    for holder in where.find_all(exp.From, exp.Join):
        source = holder.this
        alias = source.args.get("alias")
        named = alias.this if alias is not None and alias.this is not None else None
        if isinstance(source, exp.Table) and isinstance(source.this, exp.Identifier):
            anchor = named if named is not None else source.this
        elif isinstance(source, exp.Subquery) and named is not None:
            anchor = named
        else:
            continue  # no name to pin: a name read from it is refused below
        place = placed(anchor, places)
        if place is None:
            return unpinned(anchor.sql(dialect=dialect), "whose place in its text cannot be found")
        own = _pin(taken, engine)
        pins[id(source)] = own
        if named is not None:
            edits.append((place[0], place[1] + 1, spelled(own)))
            alias.set("this", own.copy())
        else:
            edits.append((place[1] + 1, place[1] + 1, " " + spelled(own)))
            source.set("alias", exp.TableAlias(this=own.copy()))

    def pin_of(source) -> exp.Identifier | None:
        return pin if source is subject else pins.get(id(source))

    def as_stored(column: exp.Column) -> bool:
        """On Oracle, a name read through a pin is written quoted as stored where the bare word after a qualifier is
        no column to Oracle (`_stored_on_oracle`); False where its place in the text is not found."""
        identifier = column.this
        if engine.lower() != "oracle" or not isinstance(identifier, exp.Identifier) or identifier.quoted:
            return True
        stored = _stored_on_oracle(resolve_identifier(identifier, "oracle"))
        if not stored.quoted:
            return True
        place = placed(identifier, places)
        if place is None:
            return False
        edits.append((place[0], place[1] + 1, spelled(stored)))
        column.set("this", stored)
        return True

    for column in list(where.find_all(exp.Column)):
        if isinstance(column.this, exp.Star):
            continue
        if column.table:
            source = written.get(id(column))
            own = pin_of(source) if source is not None else None
            if own is None:
                if source is not None:
                    return unpinned(column.sql(dialect=dialect), "which names a source with no name to pin")
                continue  # a column's field, or a name no source of the filter goes by: read as before
            first = placed(column.args.get("catalog") or column.args.get("db") or column.args["table"], places)
            last = placed(column.args["table"], places)
            if first is None or last is None:
                return unpinned(column.sql(dialect=dialect), "whose place in its text cannot be found")
            edits.append((first[0], last[1] + 1, spelled(own)))  # a table's name with its schema too
            column.set("catalog", None)
            column.set("db", None)
            column.set("table", own.copy())
            if not as_stored(column):
                return unpinned(column.sql(dialect=dialect), "whose place in its text cannot be found")
            continue
        owner = resolved.get(id(column))
        if not isinstance(owner, str) or owner.startswith("\0"):
            continue
        query = column.find_ancestor(exp.Select)
        if query is not None and _a_using_key(column, query, engine):
            continue  # read on both sides of the USING join, from its own FROM
        found = placed_at.get(id(column))
        if found is not None and found[1] == MERGED:
            return unpinned(column.sql(dialect=dialect), "which a NATURAL join may merge"
                            if query is not None and _natural(query) else "which a join merges")
        entry = _from_items(found[0]).get(found[1]) if found is not None and isinstance(found[1], str) else None
        own = pin_of(from_entry(entry[0])) if entry is not None else None
        place = placed(column.this, places)
        if own is None or place is None:
            return unpinned(column.sql(dialect=dialect), "which is read from a source with no name to pin"
                            if place is not None else "whose place in its text cannot be found")
        if isinstance(column.parent, exp.PropertyEQ) and column.arg_key == "this":
            # A MAP literal's key: a dotted key is read as its last part alone, so in parentheses (`guard`'s advice).
            edits.append((place[0], place[0], "(" + spelled(own) + "."))
            edits.append((place[1] + 1, place[1] + 1, ")"))
            column.set("table", own.copy())
            column.replace(exp.Paren(this=column.copy()))
            continue
        edits.append((place[0], place[0], spelled(own) + "."))
        column.set("table", own.copy())
        if not as_stored(column):
            return unpinned(column.sql(dialect=dialect), "whose place in its text cannot be found")
    out = prefix + text
    for start, stop, segment in sorted(edits, key=lambda edit: (edit[0], edit[1]), reverse=True):
        out = out[:start] + segment + out[stop:]
    pinned_text = out[len(prefix):]
    try:
        pinned = _parsed(pinned_text, dialect)
    except Exception:  # noqa: BLE001 -- a text that does not read back is not sent
        return unpinned("its text as pinned", "which does not read back")
    if pinned != where:
        return unpinned("its text as pinned", "which reads back otherwise")
    mark(pinned, _AS_WRITTEN, pinned_text)
    return pinned


def _rows_only(ast: exp.Expression) -> str:
    """`ROWS_ONLY`, or `ROWS_ONLY_<n>` for the least n, so that no name the statement writes is it, as written or as
    Oracle folds it."""
    taken = {name for identifier in ast.find_all(exp.Identifier)
             for name in (identifier.name, resolve_exactly(identifier.name, quoted=bool(identifier.args.get("quoted")),
                                                           dialect="oracle"))}
    name, n = ROWS_ONLY, 0
    while name in taken:
        n += 1
        name = f"{ROWS_ONLY}_{n}"
    return name


def _projected_on_oracle(ast: exp.Expression, bound: dict, visible: dict[str, set[str]], policy: AccessPolicy,
                         computed: frozenset) -> Callable[[str], set[str]]:
    """What the policy's derived table over a table projects on Oracle: the columns the statement reads of it, each name
    by the column Oracle binds it to (`oracle_bound`), and each USING key; every column, where a star or a NATURAL
    join reads the table; and of them never one the policy denies or the source computes on read (`computed`, the
    names Oracle stores). A table read for its rows alone projects one column of its own the policy lets it, unmasked
    where one is: no name of the statement binds to the table, so none can bind to the column instead of what it
    reads; and none, where there is no such column."""
    read: dict[str, set[str]] = {}
    for binding in bound.values():
        if binding.kind == "column":
            read.setdefault(binding.table, set()).add(binding.column)
    whole: set[str] = set()

    def direct(select: exp.Expression | None) -> list[str]:
        if not isinstance(select, exp.Select):
            return []
        sources = [select.args["from_"].this] if select.args.get("from_") is not None else []
        sources += [join.this for join in select.args.get("joins") or ()]
        return [object_key(source) for source in sources if isinstance(source, exp.Table)]

    for select in ast.find_all(exp.Select):
        if any(isinstance(projection, exp.Star) or (isinstance(projection, exp.Column)
                                                    and isinstance(projection.this, exp.Star))
               for projection in select.expressions):
            whole.update(direct(select))
    for join in ast.find_all(exp.Join):
        keys = [reference_name(key, "oracle") for key in join.args.get("using") or () if hasattr(key, "name")]
        natural = (join.args.get("method") or "").upper() == "NATURAL"
        for table in direct(join.find_ancestor(exp.Select)):
            if natural:
                whole.add(table)
            read.setdefault(table, set()).update(key for key in keys if key in visible.get(table, ()))

    def projected(table: str) -> set[str]:
        allowed = {column for column in visible[table]
                   if not policy.denies(table, column) and (table, column) not in computed}
        if table in whole:
            return allowed
        chosen = read.get(table, set()) & allowed
        if not chosen and allowed:
            unmasked = sorted(column for column in allowed if not policy.masks(table, column))
            chosen = {(unmasked or sorted(allowed))[0]}
        return chosen

    return projected


@dataclass(frozen=True)
class Narrowing:
    """What the access policy did to ONE object, so an answer can say it was narrowed.

    TABLE-GRANULAR on purpose. Column granularity would require the loop to know which projected
    column each masked source column reaches, and it does not -- a masked column can be consumed by
    an aggregate and never appear in the output at all. Claiming per-column detail the loop cannot
    support is how a disclosure becomes a lie, so this names the OBJECT and stops there.

    Each flag has exactly one meaning and it is written on the field. Do not paraphrase them here:
    an earlier draft of this docstring glossed `columns` as "columns were masked on this table",
    which is the rewrite-based reading the field explicitly disclaims -- two contracts for one
    field, in the type whose purpose is to not over-claim. The field comment is the contract.

    It carries NO predicate and NO policy identity. The caller is entitled to know its answer was
    narrowed; it is not entitled to the rule that narrowed it, which would leak the shape of other
    principals' access.
    """

    object: str          # the table, in the query's own spelling
    rows: bool           # a row filter was applied to it
    # TRUE when the query references a column name this table masks AND either ownership resolved
    # to THIS table, or ownership could not be resolved at all. That is the whole rule; the two
    # halves are why neither "your answer lost a column" nor "the rewrite masked something" is a
    # safe reading of it.
    #
    # Where ownership RESOLVES, the flag is exact. `SELECT p.ssn FROM person p JOIN claim c` with
    # `claim.ssn` masked no longer reports `claim` -- it did until ownership resolution landed,
    # which was tolerable for an internal flag and a lie once a caller-facing sentence was built
    # on it.
    #
    # Where ownership does NOT resolve -- resolver failure, a CTE qualifier, a genuinely ambiguous
    # unqualified name -- it still over-reports, deliberately: the same fallback makes the masking
    # itself apply, and that direction only ever masks MORE. So a disclosure on those queries can
    # still name a table whose column the caller never read. That is the residual, it is bounded to
    # the unresolved cases, and `tests/test_mask_attribution.py` pins each one.
    #
    # And it UNDER-reports independently of any of that: a table wrapped for its ROW FILTER has its
    # masked columns NULLed regardless, so `SELECT id FROM claim` under a filter plus a mask on
    # `ssn` rewrites to `... NULL AS ssn ...` while this stays False. Kept, because a caller reading
    # `id` was not narrowed by a mask on `ssn`.
    columns: bool


@dataclass(frozen=True)
class PinnedRead:
    """One read the policy's rewrite put in a statement: the derived table, or the filtered copy a keyed write reads,
    that reads `source` (its catalog, schema and name as the statement wrote them, and its ONLY) by the pin `pin`, for
    the narrowed object `object`. The check of the text that runs finds each pin once, reading that table
    (`as_sent.outside_the_rewrite`)."""

    pin: str
    object: str
    source: exp.Table


def _record(into: list[Narrowing], one: Narrowing) -> None:
    """One OBJECT, one record -- the loop walks table NODES, and an object can appear many times.

    A self-join, or a DELETE whose WHERE reads its own target, reaches the same table twice and
    would otherwise emit "claim, claim" to anyone listing or counting narrowed objects. Merging
    ORs the flags, because two references can be narrowed differently: one filtered, one masked.
    """
    for i, existing in enumerate(into):
        if existing.object == one.object:
            into[i] = Narrowing(object=one.object,
                                rows=existing.rows or one.rows,
                                columns=existing.columns or one.columns)
            return
    into.append(one)


def check_filter_targets(policy: AccessPolicy) -> Refusal | None:
    """Refuse everything while a row filter names no object the snapshot holds (M50).

    Every read, not only reads of a table the key might have meant: which table a misspelled key
    meant is the one thing this cannot know. The caller is not told the key -- it names a table
    the policy governs, which the caller may not be granted -- only that the operator must act;
    `build_access_policy` logs the key for them.
    """
    if not policy.unknown_filter_targets:
        return None
    return Refusal(
        code=RefusalCode.INVALID_ROW_FILTER,
        message=("This identity's access policy has a row filter that names no table this "
                 "deployment knows, so no query can be governed for it. The operator must "
                 "correct the policy; the server log names the filter."),
    )


def unplaceable_policy(ast: exp.Expression, policy: AccessPolicy, dialect: str | None) -> Refusal | None:
    """Refuse to rewrite a statement whose read list fell back when a CTE in it is named after a
    table the policy governs (Codex's review of #111).

    When the walk misses a read, `base_tables` falls back to every table node -- CTE references
    included -- which is right for authorization, where over-reporting refuses. The rewrite reads
    the same list, so a CTE named like a filtered table was filtered as if it were the table:
    `WITH claim(amount) AS (VALUES ((SELECT max(amount) FROM claim)) UNION ALL SELECT 1) SELECT
    amount FROM claim` under `amount > 10` was APPROVED and answered `[30]` where the truth is
    `[30, 1]` -- measured on DuckDB, read and write paths both.

    Only that collision is refused. A missed read with no CTE named after a governed table is
    placed correctly -- M121's write through a scope that missed its FROM table is approved and
    row-filtered -- and refusing it would decline a policy this engine can apply. Any fallback, not
    only a missed read: a scope that does not resolve at all gives `base_tables` the same list
    (review gate), so `scope_resolved` decides, which answers for every cause.
    """
    if policy.empty or scope_resolved(ast, dialect):
        return None
    governed = list(policy.row_filters) + [t for t, _ in policy.masked | policy.denied]
    for cte in cte_references(ast, dialect):
        if names_one_object(cte.name, governed):
            return Refusal(
                code=RefusalCode.UNMODELLED_SOURCE,
                message=(
                    f"The query names a CTE {cte.name!r} after a table with a row or column "
                    "policy, in a statement this engine cannot fully resolve -- a table read "
                    "inside a VALUES or a set-operation branch is one cause -- so it cannot tell "
                    "the two apart to apply the policy. Rename the CTE, or write it with joins "
                    "and subqueries."
                ),
                subject=cte.name,
            )
    return None


def _decided_as_its_engine(name: str, dialect: str | None, executes_as: str | None) -> Refusal | None:
    """A row filter is SQL in the source's own dialect, and is applied only to a statement decided
    as the engine that runs it (M218). Decided in another dialect, the filter is translated with no
    equivalence behind it: DuckDB's `greatest(id, NULL)` and `concat(region, NULL)` skip the NULL
    where SQLite's rendering, `MAX(id, NULL)` and `region || NULL`, gives NULL, so a filter that
    excludes a row on one admits it on the other (Codex, executed on SQLite), and a function can
    keep its spelling and change its meaning, which no comparison of renderings sees (MySQL's
    GREATEST and CONCAT give NULL where DuckDB's skip it). Every shipped door decides as the
    adapter's own dialect, so this refuses what only a direct call reaches: `decide`'s defaults,
    duckdb for postgres, among them."""
    if not executes_as or executes_as.lower() == (dialect or "").lower():
        return None
    return Refusal(
        code=RefusalCode.POLICY_TARGET_UNSUPPORTED,
        message=(
            f"The row-access policy for {name!r} is written in the SQL of the engine that runs it "
            f"and is applied only to a statement decided as that engine; this one is decided as "
            f"{dialect!r} and runs as {executes_as!r}. This is a deployment setting, not a limit "
            f"on your grants."
        ),
        subject=name,
    )


def _unfenced(name: str, engine: str | None) -> Refusal | None:
    """The refusal of a row filter where the engine that runs the statement applies none: one outside `_FENCED`, or
    DuckDB where this process's DuckDB does not keep the fence (`_duckdb_keeps_the_fence`). A row filter is applied
    only as a fenced derived table, so a statement reading the filtered table is refused there, and a mask alone is
    not. None where the filter is applied."""
    engine = (engine or "").lower()
    if engine in _FENCED and (engine != "duckdb" or _duckdb_keeps_the_fence()):
        return None
    logger.warning("the row filter for %r is not applied on %s, which has no fence for its derived table here; every "
                   "statement reading the table is refused", name, engine or "an unnamed engine")
    return Refusal(
        code=RefusalCode.POLICY_TARGET_UNSUPPORTED,
        message=(f"The row-access policy for {name!r} cannot be applied on this source, so a statement reading it is "
                 "refused. This is a limit of this deployment, not of your grants."),
        subject=name,
    )


# The DuckDB check's answer once it is definite (`_duckdb_keeps_the_fence`): empty until then.
_FENCE_CHECKED: list[bool] = []
_FENCE_LOCK = threading.Lock()


def _duckdb_keeps_the_fence() -> bool:
    """Whether this process's DuckDB keeps the fence (`_FENCED`): the check's answer (`_check_the_duckdb_fence`), kept
    once it is definite. A check that could not be run, its connection or its table failing, or DuckDB interrupted or
    out of memory, answers False for the read that asked, and runs again for the next."""
    if _FENCE_CHECKED:
        return _FENCE_CHECKED[0]
    with _FENCE_LOCK:
        if not _FENCE_CHECKED:
            held = _check_the_duckdb_fence()
            if held is None:
                return False
            _FENCE_CHECKED.append(held)
        return _FENCE_CHECKED[0]


def _forget_the_fence_check() -> None:
    """Forget the check's answer, so the next read checks again."""
    with _FENCE_LOCK:
        _FENCE_CHECKED.clear()


def _check_the_duckdb_fence() -> bool | None:
    """The check, on two rows of its own in memory: the policy's derived table as `_derived_table` builds it, under a
    NOT EXISTS filter that admits one of them, read under a condition that fails on the other's value only, answers the
    admitted row; and the plan DuckDB makes of it keeps a LIMIT, the OFFSET, between the filter and the condition.
    True or False where DuckDB answered the probe, an error of its own included (False); None where the check could
    not be run. Each answer but True is logged."""
    import duckdb

    from mnemiq.duckdb_extensions import connect_duckdb

    pin = exp.to_identifier(PIN)
    filt = parse_one(f"NOT EXISTS (SELECT 1 FROM mnemiq_fence_grant AS g WHERE g.id <> {PIN}.id)", read="duckdb")
    derived = _derived_table(exp.to_table("mnemiq_fence_probe"), "probe", {"id", "note"}, set(), filt, fence=True,
                             engine="duckdb", pin=pin)
    probe = exp.select(exp.column("id", table="probe")).from_(derived).where(
        parse_one("chr(CASE WHEN probe.note = 'hidden' THEN -1 ELSE 65 END) <> ''", read="duckdb")).sql(dialect="duckdb")
    transient = (duckdb.InterruptException, duckdb.OutOfMemoryException)
    try:
        con = connect_duckdb(local_only=True)  # the check loads no extension, and so installs none
        try:
            con.execute("CREATE TABLE mnemiq_fence_probe (id INTEGER, note VARCHAR)")
            con.execute("INSERT INTO mnemiq_fence_probe VALUES (1, 'hidden'), (2, 'shown')")
            con.execute("CREATE TABLE mnemiq_fence_grant (id INTEGER)")
            con.execute("INSERT INTO mnemiq_fence_grant VALUES (2)")
            try:
                plan = "\n".join(str(cell) for row in con.execute("EXPLAIN " + probe).fetchall() for cell in row)
                answer = con.execute(probe).fetchall()
            except transient:
                raise
            except duckdb.Error as exc:  # DuckDB's own answer to the probe: the fence did not hold it
                logger.warning("DuckDB %s: the fence of a row filter's derived table did not hold its check (%s); "
                               "every statement reading a table with a row filter is refused", duckdb.__version__, exc)
                return False
        finally:
            con.close()
    except Exception as exc:  # noqa: BLE001 -- a check not run is no answer: this read is refused, the next asks again
        logger.warning("DuckDB %s: the check of the fence of a row filter's derived table could not be run (%s); this "
                       "statement is refused, and the next that reads a table with a row filter checks again",
                       duckdb.__version__, exc)
        return None
    held = answer == [(2,)] and "LIMIT" in plan.upper()
    if not held:
        logger.warning("DuckDB %s: the fence of a row filter's derived table did not hold its check (answer %r, a "
                       "LIMIT in the plan: %s); every statement reading a table with a row filter is refused",
                       duckdb.__version__, answer, "LIMIT" in plan.upper())
    return held


def apply_row_and_mask(
    ast: exp.Expression,
    policy: AccessPolicy,
    visible: dict[str, set[str]],
    dialect: str = "duckdb",
    exclude: exp.Expression | None = None,
    executes_as: str | None = None,
    live: dict | None = None,
    computed: frozenset = frozenset(),
    reads: list | None = None,
    known: KnownColumns | None = None,
) -> tuple[exp.Expression | Refusal, list[Narrowing]]:
    """Wrap each base table that has a row filter or a referenced masked column in a derived
    table that applies the filter and NULLs masked columns AT THE SOURCE. Returns the rewritten
    AST, or a Refusal for a policy-invalid filter.

    On Oracle a name is placed on the column Oracle binds it to (`oracle_bound`), and the derived
    table of a SELECT projects only what the statement reads of the table, never a column the policy
    denies or one the source computes on read (`computed`, as Oracle stores their names;
    `_projected_on_oracle`).

    `exclude` skips ONE node, by identity. It exists for the target of an UPDATE/DELETE, which is
    the single position where a derived table is not SQL -- there is nothing to mutate through
    `UPDATE (SELECT ...) AS claim`. That target is keyed to the rows its filter admits instead, in
    `apply_row_filters_to_write`, on PostgreSQL, and such a write is refused on every other engine
    (on Oracle since M160). By identity and never by name: `UPDATE claim ... WHERE id IN (SELECT id FROM
    claim ...)` is two nodes with one name that need opposite treatment, and matching on the name
    would skip both -- the flat-name-set bypass M31 and the view rounds each paid for once.

    `known` is the decision's map of columns (`known_columns`), made here where none is given.

    `reads`, where given, collects one `PinnedRead` for each derived table the rewrite puts in: its pin, the object it
    narrows and the table it reads, which the check of the text that runs holds the text to (`as_sent`).
    """
    # The list rides with the AST rather than beside it, and the return type is a tuple so a
    # caller CANNOT quietly drop it: an ignored narrowing is exactly the silence this exists to
    # end, and it would be invisible at the call site if the signature still returned one value.
    narrowed: list[Narrowing] = []
    if not policy.row_filters and not policy.masked:
        return ast, narrowed

    # Folded on BOTH sides: the table keys come from the snapshot and `name` below comes from the
    # query, and comparing them exactly is what let `CLAIM` and `claim` name different objects.
    masked_by_table: dict[str, set[str]] = {}
    for tbl, col in policy.masked:
        masked_by_table.setdefault(tbl.lower(), set()).add(col.lower())

    # WHICH table a masked column name belongs to. Matching the bare name against every table
    # marked a table as masked whenever any table masked that name -- so `SELECT p.ssn FROM person
    # p JOIN claim c` with only `claim.ssn` masked reported `claim`, and the caller-facing sentence
    # built on that flag told them a column was masked when nothing they read was.
    #
    # SAFETY IS THE CONSTRAINT, not accuracy: the old behaviour masked MORE than necessary, never
    # less. So attribution only ever NARROWS this set where the owner is known, and every
    # unresolved case keeps the old answer:
    #   * `column_tables` returns None -- scopes could not be resolved at all -> mask, as before.
    #   * a column has no entry -- its qualifier names a CTE or derived table -> mask, as before.
    #   * an unqualified `ssn` across two tables that both mask it is genuinely ambiguous, and
    #     resolution declines to guess -> mask, as before.
    # Only a column resolved to a DIFFERENT base table is dropped, which is the reported defect
    # and the one case where the old answer was certainly wrong. A column read through a derived
    # table's star is resolved to the table the star reaches by the schema (M181): the grant's
    # columns beside the policy's, since a table the schema does not list takes any name, and
    # the policy's alone let `wide` take `secret` first and dropped claim's mask as another
    # table's (the review gate).
    #
    # And only where the binding was made in the column's own scope (`bound_here`): a name bound a scope
    # out, where which source the engine reads depends on what each position of a FROM can see,
    # keeps every table masking that name masked, so a binding of that walk that differs from the
    # engine's never leaves the table the engine reads unmasked.
    #
    # Each name by the column it reads (`identifiers.reference_name`): on Oracle the stored name
    # Oracle looks it up by, so a spelling Oracle folds onto a masked column's name masks it; and a
    # name Oracle binds to a base table's column (`oracle_bound`) masks that table too.
    engine = executes_as or dialect
    oracle = (engine or "").lower() == "oracle"
    schema = known if known is not None else known_columns(visible, policy)
    taken = _pins_taken(ast, policy, schema, dialect)
    own: set[int] = set()
    items: dict[int, tuple] = {}
    owners = column_tables(ast, engine, schema, bound_here=own, items=items)
    bound = oracle_bound(ast, schema) if oracle else {}
    projected = (_projected_on_oracle(ast, bound, visible, policy, computed)
                 if oracle and isinstance(ast, exp.Query) else None)
    rows_only = _rows_only(ast) if projected is not None else ROWS_ONLY
    referenced_masked: set[str] = set()
    for column in ast.find_all(exp.Column):
        owner = None if owners is None else owners.get(id(column))
        name = reference_name(column.this, engine).lower()
        binding = bound.get(id(column))
        for tbl, cols in masked_by_table.items():
            if name in cols and (owner is None or owner in NO_ONE_TABLE
                                 or owner.lower() == tbl or id(column) not in own):
                referenced_masked.add(tbl)  # a qualifier two sources go by: either may be read
            elif binding is not None and binding.kind == "column" and binding.table.lower() == tbl \
                    and binding.column.lower() in cols:
                referenced_masked.add(tbl)  # the column Oracle binds it to

    in_full = [(column, _entry_read(column, items)) for column in ast.find_all(exp.Column)
               if column.args.get("db") is not None]
    # Each read of the statement's own WITH queries, with the query it names, before any filter's text is in the tree:
    # with one in it, they are named apart from whatever it reads (`_withs_apart`).
    withs = list(ast.find_all(exp.With))
    named = cte_bindings(ast, engine) if withs else {}
    with_reads = [(table, named[id(table)]) for table in ast.find_all(exp.Table) if id(table) in named]
    taken_by_oracle = _taken_by_oracle(withs, named, engine)
    # Resolved before the loop mutates the tree: `replace` invalidates the scope it was read from.
    for table_node in base_tables(ast, executes_as or dialect):
        if exclude is not None and table_node is exclude:
            continue
        name = object_key(table_node)
        if name not in visible:
            continue
        needs_filter = policy.row_filter_for(name) is not None
        needs_mask = name.lower() in referenced_masked
        if not (needs_filter or needs_mask):
            continue
        for column, entry in in_full:
            if entry is table_node or (entry is None and resolve_identifier(column.args["table"], engine)
                                       == entry_name(table_node, engine)):
                # The derived table goes by the last part of the name alone, so the name in full does not name it.
                spelled = column.sql(dialect=dialect)
                return Refusal(code=RefusalCode.UNKNOWN_COLUMN, subject=spelled, message=(
                    f"{spelled!r} is written with more than its table's own name, which cannot be read here. Give the "
                    "table an alias and write its columns by it (`alias.column`).")), []
        filt: exp.Expression | None = None
        if needs_filter:
            elsewhere = _decided_as_its_engine(name, dialect, executes_as)
            if elsewhere is not None:
                return elsewhere, []
            filt = _validate_filter(
                policy.row_filter_for(name), visible[name], dialect, policy.policy_schema,
                executes_as=executes_as, schemas=schema.schemas, table_name=name,
            )
            if filt is None:
                return _invalid_filter(name, executes_as or dialect), []
            raising = raising_conversion(policy.row_filter_for(name), name, dialect, policy,
                                         executes_as=executes_as, schemas=schema.schemas)
            if raising is not None:
                return _raising_refusal(raising, name, (executes_as or dialect).lower()), []
            lost = _lost_names(policy.row_filter_for(name), name, dialect)
            if lost is not None:
                return lost, []
            read_as_column = _a_word_read_as_a_column(policy.row_filter_for(name), name, dialect, policy,
                                                      visible[name], executes_as, outer=_names_in(ast), live=live)
            if read_as_column is not None:
                return read_as_column, []
            # A valid filter, applied only where the engine fences its derived table.
            unfenced = _unfenced(name, engine)
            if unfenced is not None:
                return unfenced, []
        # The table is read by a pin of its own, and each name the filter reads by its source (`_pinned_filter`).
        pin = _pin(taken, engine)
        if filt is not None:
            filt = _pinned_filter(filt, visible[name], dialect, policy.policy_schema, executes_as, pin, taken, name,
                                  schema.schemas)
            if isinstance(filt, Refusal):
                return filt, []
        derived = _derived_table(
            table_node, _known_as(table_node), visible[name] if projected is None else projected(name),
            # `.lower()`: this dict is keyed folded and `name` is the QUERY's spelling.
            # Missing it left `needs_mask` correctly true while the column set handed to
            # the projection was EMPTY, so the masked column was emitted as its real
            # value instead of NULL -- the mask silently doing nothing.
            masked_by_table.get(name.lower(), set()), filt,
            # The engine that RUNS it, as everywhere else here: the fence is about its optimizer,
            # and the engine decides which reserved table/alias names must be quoted (M233).
            fence=(executes_as or dialect).lower() in _FENCED,
            engine=(executes_as or dialect),
            rows_only=rows_only,
            pin=pin,
        )
        if (executes_as or dialect).lower() == "oracle":
            _as_written_on_oracle(derived, table_node)
            # The derived table is the occurrence of the table it replaces, and the table it reads none of the
            # statement's (`authz_guard.mark_decided`).
            mark(derived, POLICYS, name)
            carry(table_node, derived, OCCURRENCE)
            unmark(derived.this.args["from_"].this, OCCURRENCE)
        if reads is not None:
            reads.append(PinnedRead(pin=pin.name, object=name, source=_reference(table_node)))
        table_node.replace(derived)
        _record(narrowed, Narrowing(object=name, rows=needs_filter, columns=needs_mask))
    if any(one.rows for one in narrowed):
        if taken_by_oracle is not None:
            return Refusal(code=RefusalCode.UNMODELLED_SOURCE, subject=taken_by_oracle.name, message=(
                f"A WITH query reads {taken_by_oracle.name!r}, which Oracle takes for the WITH query of that name, itself "
                "or a later one, and not for a table. Give the WITH query of that name another one.")), []
        _withs_apart(withs, with_reads, taken, engine)
    return ast, narrowed


def _entry_read(column: exp.Column, items: dict[int, tuple]) -> exp.Expression | None:
    """The FROM entry the shared binding reads the qualified `column` from (`column_tables`' `items`), or the table a
    write writes; None where it says none: a name of a write's own clauses read from its FROM or USING."""
    level, key, _ = items.get(id(column), (None, None, None))
    found = (key, None) if level is None else _from_items(level).get(key)
    return from_entry(found[0]) if found is not None and found[0] is not None else None


def _as_written_on_oracle(derived: exp.Subquery, table_node: exp.Table) -> None:
    """On Oracle the derived table reads the table exactly as the statement writes it, quotes included (it is known by
    the name the statement gives it, as on every engine: `_known_as`); and each column it projects is written so that
    Oracle reads it as the name the grant lists: unquoted where Oracle's fold of the name is measured to be itself
    (`resolve_exactly`), else quoted."""
    table = table_node.copy()
    table.set("alias", derived.this.args["from_"].this.args.get("alias"))  # the pin, where it reads by one
    derived.this.args["from_"].set("this", table)
    for projection in derived.this.expressions:
        identifier = projection.args.get("alias") if isinstance(projection, exp.Alias) else projection.this
        if isinstance(identifier, exp.Identifier) and not identifier.args.get("quoted") \
                and resolve_exactly(identifier.name, quoted=False, dialect="oracle") != identifier.name:
            identifier.set("quoted", True)


# The identity of a row by which a filtered UPDATE or DELETE is keyed to the rows its filter admits
# (`_keyed_to_the_filtered_rows`), on the one engine that documents the copy it reads as computed apart from the
# statement around it: PostgreSQL, where a MATERIALIZED WITH is. The row's table and its place in it, since `ctid` alone
# repeats across the partitions of a partitioned table. Every other engine refuses such a write.
_ROW_KEYS = {"postgres": (("tableoid", "mnemiq_row_oid"), ("ctid", "mnemiq_row_key"))}
# The names of the filtered copy a keyed write reads and of the identities it keeps, and the parts of an UPDATE or a
# DELETE kept in a keyed write: its table, SET, WHERE and RETURNING. Any other part (FROM, USING, a hint, ORDER BY,
# LIMIT, a WITH) refuses it.
_FILTERED_ROWS = "mnemiq_fence"
_FILTERED_KEYS = "mnemiq_keys"
_KEYED_PARTS = {exp.Update: frozenset({"this", "expressions", "where", "returning"}),
                exp.Delete: frozenset({"this", "where", "returning"})}


def _unkeyable(asked: exp.Expression, ast: exp.Expression, name: str, known: KnownColumns, live: dict | None,
               engine: str) -> Refusal | None:
    """The refusal of a filtered UPDATE or DELETE that `_keyed_to_the_filtered_rows` cannot key, or None where it can
    be keyed. `asked` is the statement as its caller wrote it, and `ast` the same statement with the policy's derived
    tables in place, which hold the text of each filter it reads.

    Refused, off `asked`: a write with no WHERE, or with a part the keyed write does not keep (one joining other tables
    to the target with FROM or USING among them). And, as a second guard beside the binding check
    (`_bound_past_the_copy`): a column named with its schema or catalog, a function called with its schema, a field of
    a column or any longer dotted path. The keyed write asks its condition inside a WITH query, where the table written
    is not in scope, so no such name reaches that table there; refusing them keeps every name the condition writes one
    the binding check reads as the engine does. A filter is held to none of these: its text is the policy's, and is
    never shown to the caller.

    Refused, off `ast`: a table with a column named like the row identity or like the names the keyed write gives,
    which the engine would read in their place; and a table or CTE named like the keyed write's WITH queries, by the
    statement or by a filter it reads, which would be read as them."""
    kept = _KEYED_PARTS[type(asked)]
    if not isinstance(asked.args.get("where"), exp.Where):
        return Refusal(
            code=RefusalCode.POLICY_TARGET_UNSUPPORTED,
            message=(f"An UPDATE or DELETE of {name!r}, which has a row filter, is accepted only with a WHERE: give "
                     "it one that names the rows it changes. This is a limit of this deployment, not of your grants."),
            subject=name,
        )
    if any(key not in kept and value is not None and value is not False for key, value in asked.args.items()):
        return Refusal(
            code=RefusalCode.POLICY_TARGET_UNSUPPORTED,
            message=(f"An UPDATE or DELETE of {name!r}, which has a row filter, is accepted only with its own SET, "
                     "WHERE and RETURNING: one that joins other tables to it (FROM, USING) or has another clause is "
                     "refused. Read other tables in a subquery in its WHERE or SET. This is a limit of this "
                     "deployment, not of your grants."),
            subject=name,
        )
    qualified = next((c for c in asked.find_all(exp.Column) if c.args.get("db") or c.args.get("catalog")), None)
    dotted = asked.find(exp.Dot)
    if qualified is None and dotted is not None and isinstance(dotted.expression, exp.Func):
        return Refusal(
            code=RefusalCode.POLICY_TARGET_UNSUPPORTED,
            message=(f"An UPDATE or DELETE of {name!r}, which has a row filter, names the function "
                     f"{dotted.sql(dialect=engine)!r} with its schema: call each function by its name alone, as "
                     f"{dotted.expression.sql(dialect=engine, normalize_functions=False)}. This is a limit of this "
                     "deployment, not of your grants."),
            subject=name,
        )
    if qualified is not None or dotted is not None:
        spelled = (qualified or dotted).sql(dialect=engine)
        return Refusal(
            code=RefusalCode.POLICY_TARGET_UNSUPPORTED,
            message=(f"An UPDATE or DELETE of {name!r}, which has a row filter, names {spelled!r} with more than its "
                     "table: name each column by its table's name or alias alone, as amount or claim.amount, and "
                     "not with its schema or catalog. This is a limit of this deployment, not of your grants."),
            subject=name,
        )
    columns = {c.lower() for c in known.get(name, set())}
    columns |= {c.lower() for c in ((live or {}).get(name.lower()) or ())}
    reserved_names = {part for pair in _ROW_KEYS[engine] for part in pair} | {_FILTERED_ROWS, _FILTERED_KEYS}
    named = {t.name.lower() for t in ast.find_all(exp.Table)} | {c.alias.lower() for c in ast.find_all(exp.CTE)}
    if columns & reserved_names or named & {_FILTERED_ROWS, _FILTERED_KEYS}:
        return Refusal(
            code=RefusalCode.POLICY_TARGET_UNSUPPORTED,
            message=(f"An UPDATE or DELETE of {name!r}, which has a row filter, is refused on this source: a name in "
                     "the table or the statement is one the filtered write needs for itself. This is a limit of this "
                     "deployment, not of your grants."),
            subject=name,
        )
    return None


def _keyed_to_the_filtered_rows(where: exp.Expression, target: exp.Table, name: str, columns: set[str],
                                policy: AccessPolicy, predicate: exp.Expression, engine: str,
                                pin: exp.Identifier) -> tuple[exp.Expression, tuple[exp.CTE, exp.CTE]]:
    """A filtered UPDATE's or DELETE's WHERE, keyed to the rows its filter admits, and the two WITH queries it reads,
    which lead the write:

        WITH mnemiq_fence AS MATERIALIZED (SELECT <row identity>, <columns> FROM <table> AS <pin> WHERE <filter>),
             mnemiq_keys AS MATERIALIZED (SELECT <row identity> FROM mnemiq_fence AS <target> WHERE <where>)
        UPDATE <target> ... WHERE (SELECT COUNT(*) FROM mnemiq_keys) >= 0
                              AND <row identity> IN (SELECT <row identity> FROM mnemiq_keys)

    The statement's own WHERE is asked of the materialized copy of the rows the filter admits, under the target's own
    name or alias, so a column named by that name or alias, or by itself, binds to the copy (a column named with its
    schema or catalog is refused, `_unkeyable`, and each binding is checked, `_bound_past_the_copy`). The keys it
    picks are counted in full before the write reads any row of the table, and the write then changes the rows whose
    identity they hold. SET and RETURNING stay on the write, which reaches only those rows. The copy projects the
    table's granted columns as the read path's derived table does (`_derived_table`), reading its table by `pin` with
    `predicate` pinned to its sources (`_pinned_filter`), and `as_sent.outside_the_rewrite` accepts its read of the
    table as the policy's."""
    keys = _ROW_KEYS[engine]
    known_as = _spelled_name(_known_as(target), engine)
    masked = {c for t, c in policy.masked if t.lower() == name.lower()}
    body = _derived_table(target, _FILTERED_ROWS, columns, masked, predicate, engine=engine, pin=pin).this
    body.set("expressions", [exp.alias_(exp.column(system, table=pin.copy()), kept) for system, kept in keys]
             + body.expressions)
    copy = exp.CTE(this=body, alias=exp.TableAlias(this=exp.to_identifier(_FILTERED_ROWS)), materialized=True)
    picked = exp.select(*[exp.column(kept, table=known_as.copy()) for _, kept in keys]).from_(
        exp.Table(this=exp.to_identifier(_FILTERED_ROWS), alias=exp.TableAlias(this=known_as.copy()))).where(where)
    chosen = exp.CTE(this=picked, alias=exp.TableAlias(this=exp.to_identifier(_FILTERED_KEYS)), materialized=True)
    counted = exp.GTE(this=exp.Subquery(this=exp.select(exp.Count(this=exp.Star())).from_(_FILTERED_KEYS)),
                      expression=exp.Literal.number(0))
    identity = [exp.column(system, table=known_as.copy()) for system, _ in keys]
    held = exp.select(*[exp.column(kept, table=_FILTERED_KEYS) for _, kept in keys]).from_(_FILTERED_KEYS)
    member = exp.In(this=identity[0] if len(identity) == 1 else exp.Tuple(expressions=identity),
                    query=exp.Subquery(this=held))
    return exp.and_(counted, member), (copy, chosen)


def _bound_past_the_copy(ctes: tuple[exp.CTE, exp.CTE], name: str, visible: dict[str, set[str]],
                        known: KnownColumns, engine: str) -> bool:
    """Whether a column in the keyed write's own condition binds anywhere but the copy of the admitted rows (or a table
    the caller may read), by the guard's own reading of the query that picks the keys, standing alone with the copy
    (`column_tables`): a column it cannot bind there reaches past it, to the table written. The copy's body and every
    derived table's are skipped; each read of a filtered table there is the policy's own. A query whose columns cannot
    be bound is read as reaching past it."""
    copy, chosen = ctes
    picked = chosen.this.copy()
    picked.set(_with_arg(exp.Select), exp.With(expressions=[copy.copy()]))
    named: set[int] = set()
    bound = column_tables(picked, engine, known, named=named)
    if bound is None:
        return True
    readable = {table.lower() for table in visible}
    for column in picked.find_all(exp.Column):
        if id(column) in named or _in_a_source_body(column, picked):
            continue
        table = bound.get(id(column))
        if (table is None or table in NO_ONE_TABLE
                or table.lower() == name.lower() or table.lower() not in readable):
            return True
    return False


def _with_arg(kind: type[exp.Expression]) -> str:
    """The name under which this sqlglot keeps a WITH on `kind`: `with_` on 30.x, `with` on 25.x."""
    return "with_" if "with_" in kind.arg_types else "with"


def _in_a_source_body(node: exp.Expression, root: exp.Expression) -> bool:
    """Whether `node` is inside a CTE's body or a derived table under `root`."""
    node = node.parent
    while node is not None and node is not root:
        if isinstance(node, exp.CTE) or (isinstance(node, exp.Subquery) and isinstance(node.parent, (exp.From,
                                                                                                    exp.Join))):
            return True
        node = node.parent
    return False


# The parts of an INSERT that only add rows: the table and its column list, the rows (VALUES, a query, DEFAULT
# VALUES, DuckDB's BY NAME) and what it returns of the rows it added. An allow-list: every other part, a later
# parser's new ones included, is read as reading the table's own rows (`check_filtered_insert`).
_ADDS_ROWS_ONLY = frozenset({"this", "expression", "default", "by_name", "returning"})


def insert_parts_beyond_adding(ast: exp.Insert) -> dict[str, object]:
    """The parts of INSERT `ast` outside `_ADDS_ROWS_ONLY`, by the name sqlglot keeps each under: empty for a plain
    INSERT, which adds rows and reads none of its table's own. Absent is None or False as sqlglot stores it; anything
    else set, an empty value included, is a part."""
    return {key: value for key, value in ast.args.items()
            if key not in _ADDS_ROWS_ONLY and value is not None and value is not False}


def adds_rows_only(ast: exp.Insert) -> bool:
    """Whether INSERT `ast` only adds rows: no part outside `_ADDS_ROWS_ONLY`, and no hint anywhere in it, its query's
    included."""
    return not insert_parts_beyond_adding(ast) and ast.find(exp.Hint) is None


def check_filtered_insert(ast: exp.Expression, policy: AccessPolicy, target: exp.Expression | None,
                          engine: str | None = None) -> Refusal | None:
    """Refuse an INSERT into a table with a row filter that reads the rows already in that table.

    A plain INSERT adds rows and reads none of the table's own, and is approved. One that also updates or replaces a
    row already there, or skips the rows it would add where a row already holds the key -- ON CONFLICT (DO UPDATE or
    DO NOTHING), INSERT OR REPLACE, INSERT OR IGNORE, INSERT IGNORE, ON DUPLICATE KEY UPDATE, an Oracle hint such as
    IGNORE_ROW_ON_DUPKEY_INDEX -- reads them, whichever row it names, and is refused on a row-filtered table: read off
    the parse as any part of the INSERT outside `_ADDS_ROWS_ONLY`, or a hint anywhere in it, its query's included. An
    UPDATE or DELETE is keyed to the rows its filter admits instead (`apply_row_filters_to_write`), where the engine
    (`engine`) keys one, and the refusal says so only there; a table with no row filter takes every INSERT."""
    if not isinstance(ast, exp.Insert) or not isinstance(target, exp.Table):
        return None
    name = object_key(target)
    if policy.row_filter_for(name) is None:
        return None
    if adds_rows_only(ast):
        return None
    keyed = (engine or "").lower() in _ROW_KEYS
    return Refusal(
        code=RefusalCode.POLICY_TARGET_UNSUPPORTED,
        message=(f"An INSERT into {name!r}, which has a row filter, is accepted only as a plain INSERT ... VALUES or "
                 "INSERT ... SELECT: one that also updates or replaces rows already in the table, or skips the rows "
                 "it would add where a row already holds the key (ON CONFLICT, OR REPLACE, OR IGNORE, IGNORE, ON "
                 "DUPLICATE KEY UPDATE), or that carries a hint, is refused. "
                 + ("Change existing rows with an UPDATE or DELETE that has its own WHERE. " if keyed else "")
                 + "This is a limit of this deployment, not of your grants."),
        subject=name,
    )


def apply_row_filters_to_write(
    ast: exp.Expression,
    policy: AccessPolicy,
    visible: dict[str, set[str]],
    target: exp.Expression | None,
    dialect: str = "duckdb",
    executes_as: str | None = None,
    live: dict | None = None,
    reads: list | None = None,
    known: KnownColumns | None = None,
) -> tuple[exp.Expression | Refusal, list[Narrowing]]:
    """Govern a write with the read path's RLS. Returns the rewritten AST or a Refusal, and what
    the policy narrowed.

    M7 filed "two implementations with different semantics" and M30 measured what the second one
    permitted. The measurements, on `2af9443`: the write path bound a filter only to the table
    being *written*, so every table a write *read* was unfiltered -- `INSERT INTO scratch SELECT
    id, amount FROM claim` copied governed rows into an ungoverned table, where a later plain
    SELECT returns them forever. One approved write turned a filtered table into an unfiltered
    copy. And it parsed the filter with a bare `parse_one` rather than validating it, so a policy
    naming an arbitrary table was spliced in unchecked, a non-predicate became `WHERE id = 1 AND
    DELETE FROM claim`, and a typo raised `ParseError` out of the decider instead of refusing.

    So this is not a new implementation; it is the split that lets there be only one. Reads are
    wrapped by `apply_row_and_mask` unchanged. The UPDATE/DELETE target cannot be wrapped, so its
    WHERE is keyed to the rows the filter admits (`_keyed_to_the_filtered_rows`), with a predicate
    that went through the SAME `_validate_filter`, which is what closes the validation half rather
    than patching its five symptoms one at a time. Keyed on PostgreSQL only, by its row identity
    (`_ROW_KEYS`); every other engine, DuckDB and Oracle among them, refuses a filtered UPDATE or
    DELETE, and so does PostgreSQL where it cannot key one (`_unkeyable`) or a column of the keyed
    write's condition binds past the copy (`_bound_past_the_copy`). Fencing the target's derived
    table is no part of it: the target is not read through one (`_FENCED` fences the reads).

    An INSERT target is exempt: a plain INSERT does not read its target, and filtering rows on the
    way IN is not what a row filter means. An INSERT that does read its target's rows is refused
    on a row-filtered table before this runs (`check_filtered_insert`).
    """
    # `executes_as` forwarded, or the write path governs its reads with the PARSE dialect
    # while the read path uses the executing one -- two resolvers, one statement, and the
    # write half is the one that copies unfiltered rows somewhere durable.
    #
    # The statement as its caller wrote it, kept before the rewrite below writes the text of each filter the statement
    # reads into it: a keyed write's naming rules hold the caller's statement, and never a filter (`_unkeyable`).
    filtered_target = (isinstance(ast, (exp.Update, exp.Delete)) and isinstance(target, exp.Table)
                       and policy.row_filter_for(object_key(target)) is not None)
    asked = ast.copy() if filtered_target else None
    known = known if known is not None else known_columns(visible, policy)
    rewritten, narrowed = apply_row_and_mask(ast, policy, visible, dialect=dialect,
                                            exclude=target, executes_as=executes_as, reads=reads, known=known)
    if isinstance(rewritten, Refusal):
        return rewritten, []
    ast = rewritten

    if not isinstance(ast, (exp.Update, exp.Delete)) or not isinstance(target, exp.Table):
        return ast, narrowed
    name = object_key(target)
    filt = policy.row_filter_for(name)
    if filt is None:
        return ast, narrowed
    elsewhere = _decided_as_its_engine(name, dialect, executes_as)
    if elsewhere is not None:
        return elsewhere, []
    predicate = _validate_filter(filt, visible.get(name, set()), dialect, policy.policy_schema,
                                 executes_as=executes_as, schemas=known.schemas, table_name=name)
    if predicate is None:
        return _invalid_filter(name, executes_as or dialect), []
    raising = raising_conversion(filt, name, dialect, policy, executes_as=executes_as, schemas=known.schemas)
    if raising is not None:
        return _raising_refusal(raising, name, (executes_as or dialect).lower()), []
    lost = _lost_names(filt, name, dialect)
    if lost is not None:
        return lost, []
    bound = _a_word_read_as_a_column(filt, name, dialect, policy, visible.get(name, set()), executes_as,
                                     outer=_names_in(ast), live=live)
    if bound is not None:
        return bound, []
    engine = (executes_as or dialect).lower()
    if engine not in _ROW_KEYS:
        # Refused on Oracle, where the engine may evaluate the statement's own WHERE on rows the filter removes
        # (M160, measured for an UPDATE; the owner's decision, 2026-10-15: reads fenced, these writes refused), and on
        # every engine that documents no copy of the rows computed apart from the statement (`_ROW_KEYS`).
        return Refusal(
            code=RefusalCode.POLICY_TARGET_UNSUPPORTED,
            message=(f"An UPDATE or DELETE of {name!r}, which has a row filter, is refused: a "
                     "filtered table's rows cannot be changed on this source. Rows can be added "
                     "to it with a plain INSERT ... VALUES or INSERT ... SELECT. This is a limit "
                     "of this deployment, not of your grants."),
            subject=name,
        ), []
    unkeyed = _unkeyable(asked, ast, name, known, live, engine)
    if unkeyed is not None:
        return unkeyed, []
    # The copy reads its table by a pin of its own, and each name the filter reads by its source, as a read does.
    taken = _pins_taken(ast, policy, known, dialect)
    pin = _pin(taken, engine)
    pinned = _pinned_filter(predicate, visible.get(name, set()), dialect, policy.policy_schema, executes_as, pin,
                            taken, name, known.schemas)
    if isinstance(pinned, Refusal):
        return pinned, []
    keyed, ctes = _keyed_to_the_filtered_rows(ast.args.get("where").this, target, name, visible.get(name, set()),
                                              policy, pinned, engine, pin)
    if reads is not None:
        reads.append(PinnedRead(pin=pin.name, object=name, source=_reference(target)))
    ast.set("where", exp.Where(this=keyed))
    ast.set(_with_arg(type(ast)), exp.With(expressions=list(ctes)))
    if _bound_past_the_copy(ctes, name, visible, known, engine):
        return Refusal(
            code=RefusalCode.POLICY_TARGET_UNSUPPORTED,
            message=(f"An UPDATE or DELETE of {name!r}, which has a row filter, is refused on this source: a column "
                     "its WHERE names cannot be told to belong to the table's own rows. Name each column by its "
                     "table's name or alias alone. This is a limit of this deployment, not of your grants."),
            subject=name,
        ), []
    # The target is EXCLUDED from the loop above -- it cannot be wrapped in a derived table -- so
    # its narrowing is recorded here or nowhere. An implementer who wires up the read path and
    # stops ships a governed DELETE narrowed from 47 rows to 3 that reports nothing: this feature's
    # own silence, one decider over.
    _record(narrowed, Narrowing(object=name, rows=True, columns=False))
    return ast, narrowed

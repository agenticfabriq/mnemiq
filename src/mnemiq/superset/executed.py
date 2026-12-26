"""A statement is sent to Superset only as Superset would run it: read from Superset's own dry run.

Superset's `execute_sql` does not run the text it is sent. It reads the statement with its own SQL parser, puts each
table a row rule applies to for the caller in a subquery carrying the rule, puts the call's `limit` in place of the
statement's own, and runs its own rendering of the result (`SQLExecutor._prepare_sql` and `execute` in
`superset/sql/execution/executor.py`). A dry run (`dry_run: true`) answers that rendering, `statements[].executed_sql`,
without running it. Before it sends a statement, on either engine, `SupersetSqlAdapter` asks the extension's
`tables_read` which tables Superset's own access check reads in it (and how Superset would run it were a row rule to
apply to each), then has Superset dry-run it with the options the real call carries, and asks the extension's
`table_rules` whether a rule applies to the caller on each table the statement reads; it sends the statement only when
`check_tables_read` finds every table mnemiq reads among the tables Superset reads, each as tables of one catalog and
those the statement names no catalog of as tables of one catalog together, and `check_executed` finds that what
Superset would run is the statement mnemiq decided:

- neither statement writes a quoted name mnemiq's parse does not hold as written (`_no_quoted_built_ins`): it calls
  no built-in (a function sqlglot models) by a quoted name, and names no built-in type so, before its modifiers or
  not, where it casts or anywhere else: sqlglot builds such a call or type from the name's spelling, its quoting
  dropped, and Superset renders it so, where the engine reads a quoted name as written; nor writes one inside an
  optimizer hint, where mnemiq's parse holds no name;
- read with mnemiq's own parser, with each of Superset's wraps of a table put back as the table (a function in FROM
  may stand wrapped too, or not: `_named_source`), the executed statement reads node for node as the statement sent,
  but for these: the name of a call of a function sqlglot does not model, written bare, may be written in any case the
  engine folds to one (`_one_name`); a call of a built-in is compared by its kind and its arguments, not by the name
  it was written with; and the top-level row limit is excepted where the call asks Superset for one, and must then be
  a plain count of at most the rows asked;
- every occurrence of every table mnemiq reads is wrapped where a rule applies to it for the caller, and where mnemiq
  cannot tell whether one does; and, in Superset's rendering of the statement with a rule on every table it reads
  (the extension's `tables_read`, its `ruled`), every occurrence, so for whoever's rules apply;
- every column qualifier of the executed statement names one table or subquery of its query or of a query around it,
  and each of the statement's own names the same source there as it does in the statement sent;
- and `check_tables_read` finds every table Superset reads among the tables mnemiq reads, too.

A wrap is the derived table Superset's `RLSAsSubqueryTransformer` (`superset/sql/parse.py`) writes: `(SELECT * FROM
<table> WHERE <rule>) <alias>` (`AS <alias>` on PostgreSQL, the same derived table), the table as it was but for its
alias, which moves to the subquery, or, for a table with none, its name quoted as written. Its rule is Superset's: it
is compared with nothing, and no refusal quotes it. Only the checks of the whole rendering read it, that it is one
query mnemiq can read (`_statement`), that it writes no quoted name mnemiq does not read as written
(`_no_quoted_built_ins`), and that each column's qualifier names a source (`_qualifiers`, whose refusal names a column
of the statement sent and never one of a rule); the first two refuse in a fixed sentence: a rule need not stand in a
wrap, so nothing found in the rendering is named. Every other refusal of `check_executed` and `check_unruled` names
only a part of the statement sent, or the call's row limit; `check_tables_read`'s may name a table Superset's reading
of the statement names, which the extension's `tables_read` reads before any rule.

A statement Superset reads apart from mnemiq is refused whichever way they part: a table mnemiq reads that is not among
the tables Superset reads, by `check_tables_read`, and by `check_executed`, since no wrap stands at that table; a table
Superset reads where mnemiq reads none, by `check_tables_read` where Superset's reading names it, and by
`check_executed`, since a wrap stands where mnemiq reads no table.

Any other difference, in a node's kind or in any of its arguments, is refused; and only a query is checked, never a
text mnemiq's parser keeps as a command it does not model.
"""

from __future__ import annotations

import urllib.parse
from collections.abc import Mapping

import sqlglot
from sqlglot import exp
from sqlglot.dialects.dialect import Dialect
from sqlglot.errors import SqlglotError
from sqlglot.tokens import TokenType

from mnemiq.sql.identifiers import resolve_exactly
from mnemiq.sql.marks import hints, own_names, parse, placed, placed_in_a_type
from mnemiq.sql.scope import base_tables
from mnemiq.superset.names import RefusedStatement

__all__ = ["check_executed", "check_tables_read", "check_unruled", "executed_sql", "physical_reads", "rule_key"]

# The longest piece of a statement a refusal quotes.
_QUOTED = 160
# Nodes too small to say where a statement was read otherwise: a refusal quotes the node around one instead.
_LEAVES = (exp.Identifier, exp.Literal, exp.Var, exp.TableAlias, exp.DataType, exp.Star, exp.Null, exp.Boolean)

_NOT_SHOWN = ("Superset's dry run of the statement did not show the one statement it would run, so mnemiq did not send "
              "it; send one SELECT")
_UNREAD = ("Superset would run a different statement from this one, which mnemiq could not read as one query, so it was "
           "not sent; write the statement another way")
_UNSENT = "mnemiq could not read the statement as one query, so it was not sent; send one SELECT"
_UNTOLD = ("mnemiq sends a statement to Superset only when Superset reads each table mnemiq reads in it, and mnemiq could "
           "not tell which tables Superset reads in this one, so it was not sent; send one plain SELECT")
# Superset's rendering writes a quoted name its parse does not hold as written (`_no_quoted_built_ins`). The statement
# itself writes no such name, as it is checked first, so the model can act only on the calls and casts it writes; the
# sentence names nothing the rendering holds.
_QUOTED_RAN = ("Superset would run this statement with a quoted name that mnemiq reads as a built-in function, type or "
               "keyword, or with its quotes dropped, or in an optimizer hint, where the engine may run another one than "
               "mnemiq reads, so it was not sent; write the functions the statement calls and the types it casts to "
               "another way, or leave out those it can do without")
# The statement writes a quoted name inside an optimizer hint (`_quoted_in_a_hint`), whose names mnemiq's parse holds
# nowhere, so it cannot read them as the engine does.
_HINTED = ("the statement writes a quoted name inside an optimizer hint, where mnemiq cannot read the name as the engine "
           "does, so it was not sent; leave the hint out")


def rule_key(catalog: str, schema: str, table: str) -> str:
    """The key `check_executed` reads a table's rule by: its catalog, schema and name as a statement names them, the
    parts it does not name left out, written as Superset writes a table it looks rules up for (`Table.__str__` in
    `superset/sql/parse.py`)."""
    return ".".join(urllib.parse.quote(part, safe="").replace(".", "%2E") for part in (catalog, schema, table) if part)


def physical_reads(sent: str, *, dialect: str) -> dict[str, tuple[str, str, str]]:
    """Each table mnemiq reads in `sent` (`base_tables`, a CTE's reference left out), by its `rule_key`: the catalog,
    schema and name the statement names it by, "" for a part it does not name. Raises `RefusedStatement` for a text
    that is not one statement."""
    return {rule_key(table.catalog, table.db, table.name): (table.catalog, table.db, table.name)
            for table in base_tables(_statement(sent, dialect, unread=_UNSENT), dialect)}


def executed_sql(payload: Mapping) -> str:
    """The statement a dry run's answer says Superset would run: exactly one, with its `executed_sql`. Raises
    `RefusedStatement` for any other answer."""
    statements = payload.get("statements")
    if payload.get("_response_truncated") or not isinstance(statements, list) or len(statements) != 1:
        raise RefusedStatement(_NOT_SHOWN)
    [statement] = statements
    executed = statement.get("executed_sql") if isinstance(statement, dict) else None
    if not isinstance(executed, str) or not executed.strip():
        raise RefusedStatement(_NOT_SHOWN)
    return executed


def check_tables_read(sent: str, read: frozenset[tuple[str | None, str | None, str]] | None, *, schema: str,
                      dialect: str) -> None:
    """Return when every table mnemiq reads in `sent` (`base_tables`, a CTE's reference left out) is among `read`, the
    tables Superset's own access check reads in it, as the extension's `tables_read` answers them: each `(catalog,
    schema, table)`, qualified as Superset qualifies a table it applies row rules to. A table mnemiq reads matches by
    its name and the schema that qualifies it, `schema` (the session's, in Superset's spelling) where it names none,
    and, where it names one, its catalog. Superset qualifies a table named with no catalog by one catalog, the
    database's own, which `read` does not say: so the tables of `read` that such a table matches must all be of one
    catalog, the same for every such table, where a table named by its catalog matches tables of that catalog alone.
    Those include a table of another catalog the statement names elsewhere by its catalog: a statement reading a table
    by its catalog and one of the same schema and name by none is refused here. A source with no name (a function in
    FROM, `_named_source`) reads no table, and is not looked for. And every table `read` holds must be one mnemiq
    reads, matched the same way. Raise `RefusedStatement` for a table that is not there on either side, for one
    matching tables of more than one catalog, or a table named with no catalog matching tables of another catalog than
    another such table, and where `read` is None: mnemiq cannot tell."""
    if read is None:
        raise RefusedStatement(_UNTOLD)
    # A function in FROM is no table an access check or a rule is keyed by.
    reads = [table for table in base_tables(_statement(sent, dialect, unread=_UNSENT), dialect) if _named_source(table)]

    def matches(table: exp.Table, catalog: str | None, in_schema: str | None, name: str) -> bool:
        return name == table.name and in_schema == (table.db or schema) and (not table.catalog or catalog == table.catalog)

    # The catalogs of the tables of `read` that the tables mnemiq reads with no catalog match: one at most.
    defaulted: set[str | None] = set()
    for table in reads:
        named = _named(table, dialect)
        catalogs = {entry[0] for entry in read if matches(table, *entry)}
        if not catalogs:
            raise RefusedStatement(f"mnemiq sends a statement to Superset only when Superset reads each table mnemiq "
                                   f"reads in it, which mnemiq could not confirm for {named}, so it was not sent; "
                                   f"read {named} in a plain FROM or JOIN, under an alias of its own")
        if len(catalogs) > 1:
            raise RefusedStatement(f"mnemiq sends a statement to Superset only when each table mnemiq reads in it is "
                                   f"one table Superset reads, and Superset reads {named} in it in more than one "
                                   "catalog, so it was not sent; write the statement another way")
        if not table.catalog:
            defaulted |= catalogs
            if len(defaulted) > 1:
                raise RefusedStatement(f"mnemiq sends a statement to Superset only when Superset reads every table the "
                                       f"statement names no catalog of in one catalog, the database's own, and "
                                       f"Superset reads {named} in it in another catalog than another such table, so "
                                       "it was not sent; write the statement another way")
    for entry in sorted(read, key=lambda entry: tuple(part or "" for part in entry)):
        # An entry with no name is Superset's reading of a source with no name, a function in FROM: no table either.
        if entry[2] and not any(matches(table, *entry) for table in reads):
            _, in_schema, name = entry
            named = exp.Table(this=exp.to_identifier(name),
                              db=exp.to_identifier(in_schema) if in_schema else None).sql(dialect=dialect)
            raise RefusedStatement(f"mnemiq sends a statement to Superset only when each table Superset reads in it is "
                                   f"one mnemiq reads, and Superset reads {named} in it, which mnemiq does not read, "
                                   "so it was not sent; write the statement another way")


def check_executed(sent: str, executed: str, *, rules: Mapping[str, bool | None], dialect: str,
                   limit: int | None = None) -> None:
    """Return when `executed`, the statement Superset would run for `sent`, is `sent` as mnemiq read it, each table
    mnemiq reads under its row rule where one may apply; raise `RefusedStatement` saying why not, in words its writer
    can act on. `rules` says, by `rule_key`, whether a rule applies to the caller on each table mnemiq reads: True,
    False, or None where mnemiq cannot tell; a table it leaves out is one mnemiq cannot tell of. A source with no name
    (a function in FROM, `_named_source`) is no table a rule is keyed by: it may stand wrapped or not. `limit` is the
    row limit the call asks Superset for, if any. Both statements are read in `dialect`."""
    decided = _statement(sent, dialect, unread=_UNSENT)
    ran = _statement(executed, dialect, unread=_UNREAD)
    _no_quoted_built_ins(sent, decided, executed, ran, dialect)
    reads = base_tables(decided, dialect)
    walk = _Walk({id(table) for table in reads}, limit, dialect)
    if not walk.alike(decided, ran, root=True):
        raise RefusedStatement(_different(walk.at, dialect))
    if limit is not None and not _limited(ran.args.get("limit"), limit):
        written = "FETCH FIRST n ROWS ONLY" if dialect == "oracle" else "LIMIT n"
        raise RefusedStatement(f"Superset would run this statement with another row limit than the {limit:,} rows "
                               f"asked, so it was not sent; state the row limit as {written}")
    for table in reads:
        told = rules.get(rule_key(table.catalog, table.db, table.name))
        if told is not False and id(table) not in walk.wrapped and _named_source(table):
            raise RefusedStatement(_unruled(_named(table, dialect), told))
    _qualifiers(walk, ran, dialect)


def check_unruled(sent: str, executed: str, *, dialect: str) -> list[str]:
    """Return the names of the columns `sent` answers with, in their order, when `executed`, the statement Superset ran
    for `sent`, is `sent` as mnemiq read it, node for node, with no table read under a row rule; raise
    `RefusedStatement` saying which, where Superset put a table mnemiq reads in a rule's wrap, and where it ran anything
    else. What a catalogue read is held to: a read of `pg_catalog` that a rule narrows answers with rows missing, and
    nothing in the rows says so (`SupersetSqlAdapter._catalogue_rows`), which then holds the answer's columns to the
    names returned. Both statements are read in `dialect`."""
    decided = _statement(sent, dialect, unread=_UNSENT)
    ran = _statement(executed, dialect, unread=_UNREAD)
    _no_quoted_built_ins(sent, decided, executed, ran, dialect)
    reads = base_tables(decided, dialect)
    walk = _Walk({id(table) for table in reads}, None, dialect)
    if not walk.alike(decided, ran, root=True):
        raise RefusedStatement(_different(walk.at, dialect))
    for table in reads:
        if id(table) in walk.wrapped:
            raise RefusedStatement(f"Superset ran {_named(table, dialect)} under a row rule, so the rows it answered "
                                   "may not be all of that table's")
    return list(decided.named_selects)


def _named_source(table: exp.Table) -> bool:
    """Whether `table`, a source `base_tables` gives, is a table by its name: not a function in FROM
    (`generate_series(1, 3)`, `unnest(...)`), which sqlglot keeps as a table with no name, and which neither Superset's
    access check nor its row rules can key a table by."""
    return isinstance(table.this, exp.Identifier)


def _unruled(named: str, told: bool | None) -> str:
    if told is None:
        return (f"mnemiq sends a statement to Superset only when Superset would apply each row rule that applies to "
                f"a table it reads at each place it reads it, and mnemiq could not tell whether one applies to "
                f"{named}, so it was not sent")
    return (f"mnemiq sends a statement to Superset only when Superset would apply each row rule that applies to a "
            f"table it reads at each place it reads it, which mnemiq could not confirm for {named}, so it was not "
            f"sent; read {named} in a plain FROM or JOIN, under an alias of its own")


def _statement(text: str, dialect: str, *, unread: str) -> exp.Expression:
    try:
        parsed = [tree for tree in parse(text, read=dialect) if tree is not None]
    except SqlglotError:
        raise RefusedStatement(unread) from None
    # Only a query is checked: a text mnemiq's parser keeps as a command it does not model (`exp.Command`: an EXPLAIN,
    # a CALL, a SHOW) reads no table here, so nothing about it could be confirmed.
    if len(parsed) != 1 or not isinstance(parsed[0], exp.Query) or parsed[0].find(exp.Command) is not None:
        raise RefusedStatement(unread)
    # A table's name part sqlglot keeps as text, no name (the empty middle of `shop..orders`), names nothing here.
    if any(table.args.get(part) is not None and not isinstance(table.args[part], exp.Expression)
           for table in parsed[0].find_all(exp.Table) for part in ("this", "db", "catalog")):
        raise RefusedStatement(unread)
    return parsed[0]


class _Walk:
    """The statement sent and the one Superset would run, walked together: `alike` holds them to be one statement,
    each table of `reads` in the second either as it was or under a wrap (`wrapped`, by the table's id). `placed` maps
    each node of the first, by id, to its counterpart in the second (a wrapped table's is its wrap), `columns` pairs
    their columns, and `at` is the node of the first where they were first read apart. Both are read in `dialect`."""

    def __init__(self, reads: set[int], limit: int | None, dialect: str) -> None:
        self.reads, self.limit, self.dialect = reads, limit, dialect
        self.wrapped: set[int] = set()
        self.placed: dict[int, exp.Expression] = {}
        self.columns: list[tuple[exp.Column, exp.Column]] = []
        self.at: exp.Expression | None = None

    def alike(self, sent, ran, *, root: bool = False) -> bool:
        if isinstance(sent, exp.Table) and id(sent) in self.reads and self._wraps(ran, sent):
            self.placed[id(sent)] = ran
            self.wrapped.add(id(sent))
            return True
        if isinstance(sent, exp.Expression) or isinstance(ran, exp.Expression):
            if type(sent) is not type(ran):
                self._read_apart(sent)
                return False
            self.placed[id(sent)] = ran
            if isinstance(sent, exp.Column):
                self.columns.append((sent, ran))
            keys = set(sent.args) | set(ran.args)
            if root and self.limit is not None:
                keys.discard("limit")  # Superset's own, in place of the statement's (`_limited`)
            if isinstance(sent, exp.Func):
                if not self._one_function(sent, ran):
                    self._read_apart(sent)
                    return False
                if _bare_names(sent, ran):
                    keys.discard("this")  # compared as the engine reads it, above
            for key in sorted(keys):
                if not self.alike(sent.args.get(key), ran.args.get(key)):
                    self._read_apart(sent)
                    return False
            return True
        if isinstance(sent, list) and isinstance(ran, list):
            return len(sent) == len(ran) and all(self.alike(one, other) for one, other in zip(sent, ran, strict=True))
        return sent == ran

    def _read_apart(self, node) -> None:
        if self.at is None and isinstance(node, exp.Expression):
            self.at = node

    def _one_function(self, sent: exp.Func, ran: exp.Func) -> bool:
        """Whether two calls of one kind pass as one by the names they are written with. A call of a function sqlglot
        does not model, its name written bare (`exp.Anonymous` holding text), may be rendered in another case: one
        where the engine folds both names alike (`_one_name`); by a quoted name (an `exp.Identifier`), it is compared
        as written, with the rest of the node. Any other call is compared by its kind and its arguments, not by the
        name it was written with: neither text calls a built-in by a quoted name (`_no_quoted_built_ins`, checked
        first)."""
        return not _bare_names(sent, ran) or _one_name(sent.this, ran.this, self.dialect)

    def _wraps(self, ran, table: exp.Table) -> bool:
        """Whether `ran` is Superset's wrap of `table`: `(SELECT * FROM <table> WHERE <rule>) <alias>`, the table as it
        is but for its alias, which the subquery takes, or for a table with none, its name quoted (`"orders"`); each
        call of a function in FROM inside it compared with the statement's as `alike` compares calls (`_same_source`)."""
        if not isinstance(ran, exp.Subquery) or _given(ran) - {"this", "alias"}:
            return False
        inner = ran.this
        if not isinstance(inner, exp.Select) or _given(inner) != {"expressions", "from_", "where"}:
            return False
        star, source = inner.expressions, inner.args["from_"]
        if len(star) != 1 or not isinstance(star[0], exp.Star) or _given(star[0]) or _given(source) != {"this"}:
            return False
        wrapped = source.this
        if not isinstance(wrapped, exp.Table) or wrapped.args.get("alias") is not None:
            return False
        if not all(self._same_source(table.args.get(key), wrapped.args.get(key))
                   for key in (set(table.args) | set(wrapped.args)) - {"alias"}):
            return False
        alias = table.args.get("alias") or exp.TableAlias(this=exp.Identifier(this=table.name, quoted=True))
        return _same(ran.args.get("alias"), alias)

    def _same_source(self, mine, theirs) -> bool:
        """`_same`, for a part of a table the statement sent reads (`mine`) and of the table Superset wraps (`theirs`),
        each call in them compared by its name as `alike` compares one (`_one_function`)."""
        if isinstance(mine, exp.Expression) or isinstance(theirs, exp.Expression):
            if type(mine) is not type(theirs):
                return False
            keys = set(mine.args) | set(theirs.args)
            if isinstance(mine, exp.Func):
                if not self._one_function(mine, theirs):
                    return False
                if _bare_names(mine, theirs):
                    keys.discard("this")
            return all(self._same_source(mine.args.get(key), theirs.args.get(key)) for key in keys)
        if isinstance(mine, list) and isinstance(theirs, list):
            return len(mine) == len(theirs) and all(map(self._same_source, mine, theirs))
        return mine == theirs


def _bare_names(sent: exp.Func, ran: exp.Func) -> bool:
    """Whether both are calls of a function mnemiq does not model, each by a name written bare: text, which the engine
    folds, where a quoted name is an `exp.Identifier`, compared as written with the rest of the node."""
    return isinstance(sent, exp.Anonymous) and isinstance(sent.this, str) and isinstance(ran.this, str)


def _no_quoted_built_ins(sent: str, decided: exp.Expression, executed: str, ran: exp.Expression,
                         dialect: str) -> None:
    """Raise `RefusedStatement` where `sent`, the statement, or `executed`, what Superset would run for it, writes a
    quoted name its parse (`decided`, `ran`) does not hold as written (`_quoted_built_in`): a built-in called so, or a
    built-in type named so, before its modifiers or not; or a quoted name inside an optimizer hint (`_quoted_in_a_hint`).
    The statement's refusal of a name outside a hint names it, which the statement writes, and of a hint is a fixed
    sentence (`_HINTED`); the rendering's names nothing it read there (`_QUOTED_RAN`): the rendering holds each row
    rule that applies to the caller, not only in a wrap's WHERE, and a name found in it may be a rule's."""
    if (found := _quoted_built_in(sent, decided, dialect)) is not None:
        name, called = found
        if called:
            raise RefusedStatement(f'the statement writes {name} directly before "(", a quoted name mnemiq reads as a '
                                   "built-in function or type, where Superset may run another one than the engine "
                                   "reads, so it was not sent; write a built-in's name without quotes")
        raise RefusedStatement(f"the statement writes {name}, a quoted name mnemiq reads as a built-in type or "
                               "keyword, or with its quotes dropped, where Superset may run another one than the "
                               "engine reads, so it was not sent; write a built-in's name without quotes, or, for a "
                               "name of the schema's own, write that part another way or leave it out")
    if _quoted_in_a_hint(sent, dialect):
        raise RefusedStatement(_HINTED)
    if _quoted_built_in(executed, ran, dialect) is not None:
        raise RefusedStatement(_QUOTED_RAN)
    if _quoted_in_a_hint(executed, dialect):
        raise RefusedStatement(_QUOTED_RAN)


def _quoted_built_in(text: str, tree: exp.Expression, dialect: str) -> tuple[str, bool] | None:
    """The first quoted name `text` writes that its parse, `tree`, does not hold as written, written as `dialect`
    writes it, and whether it stands directly before "("; None where there is none. A quoted name passes only as a name
    of the parse, an `exp.Identifier` at the name's place, which `_Walk` compares as written, quoting and all.

    Before "(", sqlglot reads a name as a call, quoted or not. A call of a function it does not model holds the name. A
    call of a built-in, whatever sqlglot builds it as (a function; an operator, MOD; one of the engine's grammar,
    COALESCE; a call it reads by a parser of its own, CEIL or TRIM, which keeps no place), is built from the name's
    spelling with its quoting dropped, and Superset renders it so, by the name bare or as other syntax; where the
    engine reads a quoted name as written, as a function of that name. So a quoted name before "(" passes only as a
    call's of a function sqlglot does not model, or a derived table's or a CTE's before its columns; anything else is
    refused, a type's name before its modifiers too.

    Anywhere else, a name sqlglot reads as a type it reads by its spelling, quoting dropped, where that spells a
    built-in type ("INTEGER", "int4", "text"); it keeps as text, quoting dropped, some keywords written quoted ("year"
    in EXTRACT), an argument's name (`f("x" => 1)`) and an operator's schema (`OPERATOR("pg_catalog".+)`); and on
    Oracle a type of the schema's own. Superset renders each so, where the engine reads a quoted name as written. A
    type's name sqlglot keeps (one of the schema's own on PostgreSQL) is a name inside the type at the token's own
    place (`_typed_name`). So a quoted name anywhere else passes as a name of the parse, or as a type's name it keeps;
    anything else is refused.

    Each name is read at its place only where the parse of `text` set that place from `text`'s own tokens
    (`marks.own_names`): sqlglot reads some types from another text (a VECTOR's string modifier), whose names carry
    offsets into that text, and such a name may stand at a quoted name's very offsets, spelling it; it holds nothing
    of `text`. Where `text` cannot be read again as `tree`, no name holds any quoted name.

    Read only after `text` was parsed (`_statement`), which refuses a text holding a directive that could set a node's
    place."""
    tokens = sqlglot.tokenize(text, read=dialect)
    if not any(token.token_type == TokenType.IDENTIFIER for token in tokens):
        return None
    places = {(token.start, token.end): token.text for token in tokens}
    own = own_names(text, tree, dialect)
    names = {place for node in own if (place := placed(node, places)) is not None}
    typed = {place for node in own if (place := _typed_name(node, places)) is not None}
    for token, following in zip(tokens, [*tokens[1:], None]):
        if token.token_type != TokenType.IDENTIFIER or (token.start, token.end) in names:
            continue
        called = following is not None and following.token_type == TokenType.L_PAREN
        if called or (token.start, token.end) not in typed:
            return exp.to_identifier(token.text, quoted=True).sql(dialect=dialect), called
    return None


def _typed_name(node: exp.Identifier, places: dict[tuple[int, int], str]) -> tuple[int, int] | None:
    """Where `node`, a quoted name inside a type, one of the names the parse of the text of `places`
    (`marks.token_places`) placed itself (`marks.own_names`), stands in that text, as the name of a type sqlglot keeps
    as written: the place of a token of that text spelling it (`marks.placed_in_a_type`); None for any other node. A
    type sqlglot reads from another text (a quoted name's, a literal's) carries offsets into that text, and its names
    are none of `own_names`."""
    return placed_in_a_type(node, places) if node.args.get("quoted") else None


def _quoted_in_a_hint(text: str, dialect: str) -> bool:
    """Whether `text` writes a comment opening with "+", an optimizer hint's form, wherever it stands (`marks.hints`),
    holding a character that opens a quoted name in `dialect`. sqlglot keeps a hint as text, reads it by a parser of
    its own that places no name, or keeps it as a comment, so no name in it is held as written."""
    quotes = {quote if isinstance(quote, str) else quote[0]
              for quote in Dialect.get_or_raise(dialect).tokenizer_class.IDENTIFIERS}
    return any(quote in hint for hint in hints(text, dialect) for quote in quotes)


def _one_name(sent: str, ran: str, dialect: str) -> bool:
    """Whether `dialect` reads two names written bare as one: the same text, or the same once folded as the engine
    folds an unquoted name (`resolve_exactly`). A name holding a character the engine may fold another way is read as
    written."""
    if sent == ran:
        return True
    folded = resolve_exactly(sent, quoted=False, dialect=dialect)
    return folded is not None and folded == resolve_exactly(ran, quoted=False, dialect=dialect)


def _given(node: exp.Expression) -> set[str]:
    """The arguments `node` carries a value in."""
    return {key for key, value in node.args.items() if value is not None and value is not False and value != []}


def _same(a, b) -> bool:
    """Whether two parses are one node: of one type, each argument equal, a name in its exact case and quoting."""
    if isinstance(a, exp.Expression) or isinstance(b, exp.Expression):
        return type(a) is type(b) and all(_same(a.args.get(key), b.args.get(key)) for key in set(a.args) | set(b.args))
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(_same, a, b))
    return a == b


def _limited(written, limit: int) -> bool:
    """Whether `written`, the executed statement's top-level row limit, is a plain count of at most `limit` rows:
    Oracle's FETCH FIRST n ROWS ONLY, or a LIMIT n, neither a share of the rows nor keeping its ties."""
    if isinstance(written, exp.Fetch):
        options = written.args.get("limit_options")
        if options is not None and (options.args.get("percent") or options.args.get("with_ties")):
            return False
        count = written.args.get("count")
    elif isinstance(written, exp.Limit) and not written.args.get("offset"):
        count = written.expression
    else:
        return False
    return (isinstance(count, exp.Literal) and not count.is_string and count.this.isdigit()
            and 0 < int(count.this) <= limit)


def _qualifiers(walk: _Walk, ran: exp.Expression, dialect: str) -> None:
    """Raise `RefusedStatement` where a column qualifier of `ran` names no one source of its query or of a query
    around it, or a column of the statement sent is qualified by another source in `ran` than in the statement."""
    sent_of = {id(theirs): mine for mine, theirs in walk.columns}
    for column in ran.find_all(exp.Column):
        if column.args.get("table") is not None and _source_of(column, dialect) is None:
            mine = sent_of.get(id(column))
            named = f" {_quoted(mine, dialect)}" if mine is not None else ""
            raise RefusedStatement(
                f"Superset would run this statement with the column{named} qualified by a name that is no one table "
                "or subquery of its query, so it was not sent; alias each table and subquery, and qualify each column "
                "by its alias")
    for mine, theirs in walk.columns:
        if mine.args.get("table") is None:
            continue
        source = _source_of(mine, dialect)
        if source is not None and walk.placed.get(id(source)) is not _source_of(theirs, dialect):
            raise RefusedStatement(
                f"Superset would run this statement with the column {_quoted(mine, dialect)} qualified by another "
                "table or subquery than the statement reads it from, so it was not sent; alias each table and "
                "subquery, and qualify each column by its alias")


def _source_of(column: exp.Column, dialect: str) -> exp.Expression | None:
    """The source `column`'s qualifier names: among the sources of the nearest query around it that has one by that
    name, as `dialect` reads names; None when no query has one, or the nearest has two."""
    name = _read(column.args.get("table"), dialect)
    if name is None:
        return None
    node = column.parent
    while node is not None:
        if isinstance(node, exp.Select):
            found = [source for source in _sources(node) if _read(_exposed(source), dialect) == name]
            if found:
                return found[0] if len(found) == 1 else None
        node = node.parent
    return None


def _sources(select: exp.Select) -> list[exp.Expression]:
    """The sources of `select`'s FROM and its joins, a table in parentheses standing for the table inside."""
    found = [select.args["from_"].this] if select.args.get("from_") is not None else []
    found += [join.this for join in select.args.get("joins") or []]
    out = []
    for source in found:
        while isinstance(source, exp.Subquery) and source.args.get("alias") is None \
                and isinstance(source.this, (exp.Table, exp.Subquery)):
            source = source.this
        out.append(source)
    return out


def _exposed(source: exp.Expression) -> exp.Expression | None:
    """The identifier a source goes by: its alias, else a table's name."""
    alias = source.args.get("alias")
    if isinstance(alias, exp.TableAlias) and alias.this is not None:
        return alias.this
    return source.this if isinstance(source, exp.Table) else None


def _read(identifier, dialect: str) -> str | None:
    """The name `dialect` reads `identifier` as, or None where it is no identifier or its reading is not known
    exactly (`resolve_exactly`)."""
    if not isinstance(identifier, exp.Identifier):
        return None
    return resolve_exactly(identifier.name, quoted=bool(identifier.args.get("quoted")), dialect=dialect)


def _different(at: exp.Expression | None, dialect: str) -> str:
    if at is None:
        return "Superset would run a different statement from this one, so it was not sent; write it another way"
    return (f"Superset would run a different statement from this one: it reads {_quoted(_around(at), dialect)} "
            "otherwise than mnemiq does, so the statement was not sent; write that part of it another way")


def _around(node: exp.Expression) -> exp.Expression:
    """`node`, or the nearest node around it that is more than a name, a literal or a type."""
    while isinstance(node, _LEAVES) and node.parent is not None:
        node = node.parent
    return node


def _quoted(node: exp.Expression, dialect: str) -> str:
    text = " ".join(node.sql(dialect=dialect).split())
    return text if len(text) <= _QUOTED else text[:_QUOTED - 3] + "..."


def _named(table: exp.Table, dialect: str) -> str:
    """`table`'s name, its schema and catalog with it, as the statement writes them."""
    return exp.Table(**{part: table.args[part].copy() for part in ("this", "db", "catalog")
                        if isinstance(table.args.get(part), exp.Expression)}).sql(dialect=dialect)

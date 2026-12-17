from __future__ import annotations

import collections
import unicodedata
import logging

import sqlglot
from sqlglot import exp
from sqlglot.tokens import TokenType

from mnemiq.sql.authz_guard import _clause_of, _table_refusal
from mnemiq.sql.identifiers import columns_read, engine_name, entry_name, resolve_identifier, resolve_name
from mnemiq.sql.marks import RefusedText, mark, parse, parse_one, placed, refusal_for, token_places
from mnemiq.sql.qualify import object_key
from mnemiq.sql.reading import as_duckdb_reads, dotted_map_keys, unprintable
from mnemiq.sql.scope import (_bound_root, _from_items, another_reading, column_tables, from_entry, items_holding,
                              levels_read, names_from_a_value, names_given, sources_seen)
from mnemiq.sql.verdict import Refusal, RefusalCode

logger = logging.getLogger(__name__)

MAX_ROWS = 1000

# What a shaped tree carries for its deciders, each a mark (`marks`): the row cap the guard imposed, whether the
# statement bounded itself, and whether it wrote its first sort key's null order (`_with_limit`, `check_shape`).
ROW_CAP = "row_cap"
WROTE_LIMIT = "wrote_limit"
NULL_ORDER_WRITTEN = "null_order_written"

# Everything the engine is willing to run is one of these. Not a blocklist: a blocklist is a
# bet that you thought of every dangerous statement, and that bet is always lost eventually.
_ALLOWED_ROOTS = (exp.Select, exp.Union)


def check_shape(
    sql: str, dialect: str = "duckdb", max_rows: int = MAX_ROWS, executes_as: str | None = None,
    columns: dict[str, set[str]] | None = None, *, reread=None,
) -> exp.Expression | Refusal:
    """Parse and enforce the shape of the query. Returns the AST, with a LIMIT guaranteed.

    The limit is *injected*, not requested: asking a model to add LIMIT is a request, and
    rewriting the tree is a guarantee.

    **Register M88.** `columns` is the schema -- table to column names, the same `visible` map
    `decide` hands `check_access` two lines later -- and supplying it ends a guess this file has
    been paying for in three findings. Is a bare `claim_amount` the COLUMN or the whole ROW?
    Without a schema that is unanswerable, so the rules fail closed and refuse legitimate queries
    (M84's `sum(claim_amount)`, M85's distinct-count, M88's `WHERE claim_amount > 10`). With one it
    is not a judgement call at all: DuckDB resolves the name to the COLUMN when one exists and to
    the row only when none does -- measured both ways -- so a name that is a known column is a
    column, and the row rules simply do not apply to it.

    Optional, and its absence changes nothing. A caller that cannot supply a schema keeps the
    fail-closed behaviour and the false refusals that come with it; loosening on a missing map
    would make forgetting to pass it a silent grant, which is the shape this whole file exists
    against.

    `reread`, where given, is applied to the parse before any check: how a decider reads back a statement it
    rendered (`as_sent.list_filters_read_back`).

    A statement holding a directive sqlglot's parser reads (`marks.DIRECTIVES`), or whose parse holds a value beyond a
    node's places, is refused (`marks`), before anything else is read of it.
    """
    try:
        statements = parse(sql, read=dialect)
    except RefusedText as refused:
        return refusal_for(refused)
    except Exception:
        return Refusal(
            code=RefusalCode.PARSE_ERROR,
            message="That is not valid SQL. Return a single SELECT statement.",
        )

    statements = [s for s in statements if s is not None]
    if len(statements) != 1:
        # sqlglot.parse_one() would fold "SELECT 1; DROP TABLE t" into a Block and return it
        # without raising -- so we count statements ourselves.
        return Refusal(
            code=RefusalCode.NOT_A_SINGLE_STATEMENT,
            message="Return exactly one statement. Multiple statements are never executed.",
        )

    dotted = dotted_map_keys(sql, dialect)
    if dotted:
        # The parse has already lost the key's qualifier (`reading`), so the text decides.
        key = dotted[0]
        return Refusal(
            code=RefusalCode.UNMODELLED_CALL,
            message=(f"A MAP literal keyed by a dotted name ({key}) is read by the parser as its last part "
                     "alone, so the engine cannot say what the query reads. Spell the key in parentheses, "
                     f"MAP {{({key}): ...}}, or as MAP([{key}], [...])."),
            subject=key,
        )
    ast = as_duckdb_reads(statements[0])  # one tree for the guards and the render: `reading`
    if reread is not None:
        ast = reread(ast)
    if not isinstance(ast, _ALLOWED_ROOTS):
        return Refusal(
            code=RefusalCode.NOT_SELECT_ONLY,
            message="Only SELECT queries are allowed. This engine never modifies data.",
            subject=type(ast).__name__.upper(),
        )
    # A SELECT ... INTO has a Select root, so it clears the check above, but it is a write: DuckDB and
    # SQLite render it as CREATE TABLE ... AS and Postgres as SELECT ... INTO, each creating the target,
    # and INTO TEMP plants a connection-local table that can shadow a real one (M234). Refused anywhere
    # it appears (a CTE-led or parenthesised SELECT carries the clause inside).
    if ast.find(exp.Into) is not None:
        return Refusal(
            code=RefusalCode.NOT_SELECT_ONLY,
            message="Only SELECT queries are allowed. A SELECT ... INTO writes a table; this engine never modifies data.",
            subject="INTO",
        )

    # `executes_as`, not `dialect`. One is what we PARSE as and the other is what will RUN the
    # statement, and identifier folding belongs to the second: `decide` defaults to parsing duckdb
    # and targeting postgres, so keying the fold on the parse dialect answers for the wrong engine.
    # Production passes them equal, which is exactly why the mismatch would not have surfaced.
    unnamed = unnamed_read(ast, executes_as or dialect)
    if unnamed is not None:
        return unnamed
    lacked = lacked_by_the_engine(ast, dialect, executes_as or dialect) or a_table_clause_not_literal(ast, dialect)
    if lacked is not None:
        return lacked
    misgrouped = misgrouped_set_chain(ast, executes_as or dialect)
    if misgrouped is not None:
        return misgrouped
    if _has_projection_star(ast, executes_as or dialect, columns) \
            or _projects_a_row(ast, columns, executes_as or dialect) \
            or _uses_a_row_outside_the_projection(ast, columns, executes_as or dialect):
        return Refusal(
            code=RefusalCode.SELECT_STAR,
            message=(
                "Name the columns you need explicitly -- the engine must know which columns a "
                "query reads. That rules out `SELECT *` and `COLUMNS(...)`, and using a table's "
                "own name as a value anywhere in the statement, which means the whole row: "
                "`SELECT claim`, `WHERE claim[\'ssn\'] = ...`, `WHERE claim > ...`, `ORDER BY "
                "claim`. A field read like that never names the field as a column, so nothing "
                "can check whether you may read it. Name the column instead and qualify it: "
                "`FROM claim_amount c` then `WHERE c.claim_amount > 10`, or `SELECT c.ssn` -- a "
                "named column is allowed if your grants permit it, and refused by name if not."
            ),
        )

    positional = bound_by_position(ast, executes_as or dialect, columns)
    if positional is not None:
        return positional

    # The schema said which of these are columns; qualifying them is what makes that answer
    # checkable by the engine rather than taken on trust (M90). Before `_with_limit` so the
    # returned tree is the one that runs, and before `check_cls` ever sees it -- a qualified
    # reference is one that grant checking can rule on.
    # Read before qualifying, which rebuilds columns without their source positions.
    null_order_written = _first_key_writes_null_order(ast, sql, dialect)
    _qualify_schema_resolved(ast, columns, executes_as or dialect)
    shaped = _with_limit(ast, max_rows, executes_as or dialect)
    if not isinstance(shaped, Refusal):
        mark(shaped, NULL_ORDER_WRITTEN, null_order_written)
    return shaped


def bound_by_position(ast: exp.Expression, dialect: str,
                       columns: dict[str, set[str]] | None) -> Refusal | None:
    """A column the statement reaches by POSITION rather than by name, which no name-based check
    can read: refused as unnamed, before any grant is consulted (M183 to M186).

    The resolver binds a qualified column through a derived table by what the derived table
    EXPOSES under the name. Three shapes expose columns by position instead, measured on DuckDB:
    a star in a branch of a set operation inside a derived table or CTE lines the branches up by
    position, so `(SELECT * FROM claim UNION ALL SELECT * FROM wide) d` serves wide's second
    column under claim's name `secret` (M183); a column list over a star renames by position, so
    `(SELECT * FROM claim) d(x, y)` serves `secret` as `y` (M184); and DuckDB's `#2` is the second
    column whatever its name (M185). A PIVOT or UNPIVOT source has no projection the resolver
    models, and traversing it was an AssertionError rather than a verdict (M186). Each is refused
    with the advice to name the columns; a set operation of named branches, a column list over
    named projections, and VALUES under either (the ui lane's 42 recorded statements) are not
    these shapes and pass.
    """
    for positional in ast.find_all(exp.PositionalColumn):
        return Refusal(
            code=RefusalCode.SELECT_STAR,
            message=(f"`#{positional.this.name}` names a column by its position, which the engine "
                     "cannot check by name. Name the column instead."),
            subject=f"#{positional.this.name}",
        )
    for pivot in ast.find_all(exp.Pivot):
        kind = "UNPIVOT" if pivot.args.get("unpivot") else "PIVOT"
        return Refusal(
            code=RefusalCode.UNMODELLED_SOURCE,
            message=(f"A {kind} source reshapes a table in a way the engine cannot attribute "
                     "column by column. Write the reshaping as a query over named columns "
                     "(a UNION ALL of one SELECT per column, or CASE expressions) instead."),
            subject=kind,
        )
    for alias in ast.find_all(exp.Alias):
        if isinstance(alias.this, exp.Columns):
            # `COLUMNS(*) AS "x_\0"` renames every column it expands by a pattern, so the names
            # the outer query reads are derived and no node names the column read (Codex's
            # review of #167: `d.x_secret` over it returned a withheld secret).
            return Refusal(
                code=RefusalCode.SELECT_STAR,
                message=("`COLUMNS(...)` with an alias template renames the columns it expands "
                         "by a pattern, so the engine cannot tell which column a derived name "
                         "reads. Name the columns, and alias each one."),
                subject=alias.alias,
            )
    ctes = _visible_ctes(ast, {}, dialect)
    memo: dict[int, bool] = {}
    for table in ast.find_all(exp.Table):
        alias = table.args.get("alias")
        if alias is None or not alias.args.get("columns"):
            continue
        # A column list on a table REFERENCE renames by position too (Codex's review of #167):
        # over a base table, `FROM claim d(secret, id)` serves secret as `d.id`; over a CTE
        # whose body expands a star, the same; over a table function, its columns. Refused
        # whatever stands behind the name: telling a CTE of named projections apart would need
        # the CTE visible at the reference's own scope, and a lookup at the root let an inner
        # WITH shadowing an outer name through (the review gate); no recorded statement lists
        # columns on a reference (the ui lane's count).
        return Refusal(
            code=RefusalCode.SELECT_STAR,
            message=(f"The column list on {table.alias_or_name!r} renames what it reads by "
                     "position, so the new names say nothing about which columns are read. "
                     "Name the columns in a SELECT instead of listing them on the alias."),
            subject=table.alias_or_name or None,
        )
    for node in ast.find_all(exp.Subquery, exp.CTE, exp.Lateral):
        body = node.this
        if isinstance(node, exp.Lateral):
            # A LATERAL's column list sits on the LATERAL's alias, over its subquery (the ui
            # lane's replay of #167: `LATERAL (SELECT * FROM claim) l(x, y)` served secret as
            # `l.y` under hidden, denied and masked alike).
            body = body.this if isinstance(body, exp.Subquery) else body
        while isinstance(body, exp.Paren):
            body = body.this
        if not isinstance(body, exp.Query):
            continue
        if body.find(exp.Table) is None:
            # No table or CTE is named under it, so no star in it reaches a base table: `WITH
            # t(a, b) AS (SELECT * FROM (VALUES (1, 2)))`, the shape of every recorded statement
            # a column list appears in (the ui lane's count), where the star walk's fail-closed
            # reading of VALUES would refuse it.
            continue
        alias = node.args.get("alias")
        if isinstance(body, exp.SetOperation):
            # The branches' stars, each asked whether it reaches a base table in its own scope.
            for select in _output_selects(body):
                inner = _visible_ctes(select, ctes, dialect)
                for projection in select.expressions:
                    if _is_star(projection) and _expands_a_base_table(
                            select, projection, inner, columns, memo, frozenset(), dialect):
                        return Refusal(
                            code=RefusalCode.SELECT_STAR,
                            message=("A `*` in a branch of a UNION, INTERSECT or EXCEPT inside a "
                                     "subquery or CTE lines the branches' columns up by position, "
                                     "so a name outside it can read another table's column. Name "
                                     "the columns in every branch."),
                            subject=node.alias_or_name or None,
                        )
        if alias is not None and alias.args.get("columns") and _star_reaches_base(
                body, ctes, memo, columns, frozenset(), dialect):
            return Refusal(
                code=RefusalCode.SELECT_STAR,
                message=(f"The column list on {node.alias_or_name!r} renames a `*` by position, "
                         "so the new names say nothing about which columns are read. Name the "
                         "columns in the SELECT instead of listing them on the alias."),
                subject=node.alias_or_name or None,
            )
    return None


def _output_selects(ast: exp.Expression) -> list[exp.Select]:
    """The SELECTs whose projections actually leave the engine.

    For a UNION that is every branch; for a plain query it is just the root. Inner SELECTs
    (subqueries, CTE bodies, EXISTS) do not return columns to the caller -- whatever they
    project is bounded by the explicit projection that wraps them.
    """
    if isinstance(ast, exp.Select):
        return [ast]
    # SetOperation, not Union: EXCEPT and INTERSECT are its SIBLINGS in sqlglot, not its
    # subclasses, so keying on Union read `... EXCEPT ...` as having no output projection at all.
    if isinstance(ast, exp.SetOperation):
        return [*_output_selects(ast.left), *_output_selects(ast.right)]
    if isinstance(ast, exp.Subquery):
        return _output_selects(ast.this)  # redundant parentheses nest Subquery in Subquery
    return []



# The engines that bind INTERSECT tighter than UNION and EXCEPT, against the parser's left fold.
_INTERSECT_BINDS_TIGHTER = frozenset({"duckdb", "postgres", "postgresql", "mysql"})


# The niladic names sqlglot reads as a function with no Column node, which DuckDB binds to a
# same-named column of the query's own FROM before the function (M194). Not `current_user`,
# for one reason only: sqlglot prints `exp.CurrentUser` with its parentheses for DuckDB,
# MySQL, SQLite and Oracle, and bare for Postgres, where the word is reserved, so the target
# SQL reads the function on each (the ui lane's replay of #175, measured through the target
# SQL on DuckDB; the bare spelling there reads the column, the review gate). The other
# names print bare, which is the leak; one that came to print with parentheses would leave
# this tuple on the same measurement, not on reasoning.
# The bare niladic words an engine binds to a column of that name where the table has one,
# read off the statement AS PRINTED FOR THE TARGET: what reaches the engine is the printed
# text, not the class the parser chose. Oracle's `SYSDATE` parses to the CURRENT_TIMESTAMP
# node with a time zone and prints a bare `CURRENT_TIMESTAMP` on DuckDB, which bound the
# column while the node's printed name matched nothing (the review gate on the seventh
# commit); MySQL's `UTC_TIMESTAMP()` parses to a node of its own and prints the same bare
# word (the gate on the eighth); and `now()` written as MySQL prints `NOW()` for Postgres,
# a call there, which the Postgres parser reads back as the CURRENT_TIMESTAMP node and a
# re-parse of the printing refused (the gate on the same round). A word is bare where it is a
# token of its own, no literal or quoted name, not after a dot and not before `(`
# (`_bare_niladic_words`): a word inside `'a current_timestamp'` is no word (the gate), and
# `kw.current_date` and `"current_date"` are columns the grant check reads, and `current_date()`
# is the call.
_NILADIC_WORDS = ("current_date", "current_timestamp", "current_time", "localtime",
                  "localtimestamp", "session_user", "current_catalog")
# Words an engine reads as a same-named column of a table read, where the parse reads the boolean
# literal, so no grant check saw the column (M230): measured on SQLite 3.50.4 and Oracle Free 23,
# where `SELECT true FROM kw` returned kw's column `true`. DuckDB and Postgres read the literal
# (measured), and are not held to them. The value's repair is a comparison, which has no column.
_LITERAL_WORDS: dict[str, tuple[str, ...]] = {"sqlite": ("true", "false"), "oracle": ("true", "false")}
_LITERAL_ADVICE = {"true": "(1 = 1)", "false": "(1 = 0)"}
# The other way round: the words an engine reads as its own function wherever they stand bare, in any case of letter,
# a same-named column of a table read or not. PostgreSQL parses its SQL-standard niladic functions as keywords:
# measured on PostgreSQL 16.13, a table holding a column named each, the bare word in lower, upper and mixed case
# returned the session's role, schema or catalog or the clock, never the column (`true`, `false` and `null` read as
# the literals the parse reads too). sqlglot reads `user`, `current_role` and `system_user` as columns, so the grant
# check approved a column PostgreSQL never reads; the rest it reads as the functions, where a table read holding such
# a column says the writer may mean it. Held where a table read has a column of the name, as each word above is, and
# never accounted for by a column reference the checks read (`words_read_as_columns`).
# The clock's among them, whose function the repair can name a call for (`_call_advice`).
_CLOCK_WORDS = frozenset({"current_date", "current_time", "current_timestamp", "localtime", "localtimestamp"})
_FUNCTION_WORDS: dict[str, tuple[str, ...]] = {
    engine: ("current_catalog", "current_date", "current_role", "current_schema", "current_time", "current_timestamp",
             "current_user", "localtime", "localtimestamp", "session_user", "system_user", "user")
    for engine in ("postgres", "postgresql")}


def _words_for(engine: str | None) -> tuple[str, ...]:
    """The words `engine` reads as a same-named column where a table read has one, and those it reads as its own
    function where one has (`_FUNCTION_WORDS`)."""
    key = (engine or "").lower()
    return tuple(dict.fromkeys(_NILADIC_WORDS + _LITERAL_WORDS.get(key, ()) + _FUNCTION_WORDS.get(key, ())))


def function_words(engine: str | None) -> frozenset[str]:
    """The words `engine` reads as its own function wherever they stand bare (`_FUNCTION_WORDS`)."""
    return frozenset(_FUNCTION_WORDS.get((engine or "").lower(), ()))


def _granted_spelling(table: str, name: str, visible) -> str | None:
    """The spelling of the column `name` (a word, in lower case) of `table` that a repair names: one the grant
    (`visible`) lists on every table keyed in a spelling of `table`'s, the word's own first and else the first in
    order, so the words name the same column every time and never one the grant leaves out; None where it lists
    none."""
    tables = [set(names) for key, names in (visible or {}).items() if key.lower() == table.lower()]
    granted = set.intersection(*tables) if tables else set()
    return min((n for n in granted if n.lower() == name), key=lambda n: (n != name, n), default=None)


# A token of these types is a literal or a quoted name, never a bare word: what a regex over the
# text took for a quote (`'` inside DuckDB's `$$'$$`) cut a bare `current_catalog` out of a row
# filter, which then passed (Codex's first review of M225's branch).
_QUOTED_TOKENS = frozenset({TokenType.STRING, TokenType.NATIONAL_STRING, TokenType.RAW_STRING,
                            TokenType.HEREDOC_STRING, TokenType.BIT_STRING, TokenType.HEX_STRING,
                            TokenType.BYTE_STRING, TokenType.UNICODE_STRING, TokenType.IDENTIFIER})


def _bare_tokens(sql: str, engine: str | None, dialect: str | None = None) -> list[tuple[int, str]]:
    """Each of `engine`'s words (`_words_for`) that `sql` holds bare, as (offset, lowercased word): a
    token that is no literal or quoted name, not after a dot and not before `(`. Read by sqlglot's
    tokenizer for `dialect` (the engine's where none is given), which reads strings, dollar quotes,
    quoted names and comments as the parse it is matched with does."""
    words = set(_words_for(engine))
    tokens = sqlglot.tokenize(sql, read=dialect or engine)
    found = []
    for i, token in enumerate(tokens):
        word = token.text.lower()
        if word not in words or token.token_type in _QUOTED_TOKENS:
            continue
        if i and tokens[i - 1].token_type is TokenType.DOT:
            continue
        if i + 1 < len(tokens) and tokens[i + 1].token_type is TokenType.L_PAREN:
            continue
        found.append((token.start, word))
    return found


def _bare_niladic_words(sql: str, engine: str | None = None, dialect: str | None = None) -> collections.Counter:
    """How many times `sql` holds each of `engine`'s words bare (`_bare_tokens`). With no engine,
    the niladic words alone."""
    return collections.Counter(word for _, word in _bare_tokens(sql, engine, dialect))


# The nodes whose Identifier declares a name rather than reading a column, by allow-list: everything
# else is a read. A JOIN's USING key had been excused as "not a column reference" and is one: written
# as DuckDB for SQLite, `USING (localtimestamp)` was a function to the checks, a column to SQLite,
# and the join answered on the withheld key (Codex's fourth review of M230's branch).
_DECLARING = (exp.Alias, exp.TableAlias, exp.Table)


def _declares_a_name(node: exp.Identifier) -> bool:
    """Whether `node` declares a name where it stands: an alias, a table's or a CTE's name, a
    column alias list, a table's name, or a column's qualifier, never the column's own name."""
    parent = node.parent
    if isinstance(parent, _DECLARING):
        return True
    return isinstance(parent, exp.Column) and parent.this is not node


def words_read_as_columns(text: str, engine: str | None, taken, dialect: str | None = None,
                          checked: collections.Counter | None = None) -> list[str]:
    """The words of `engine` that `text` holds bare as reads no check saw, among `taken`, the
    lowercased names of the columns the tables in scope have: each a column the engine reads where
    the checks read a function's node or a literal.

    Decided where each word stands, by its offset in the parse of `text` as `dialect` (the engine's
    where none is given); sqlglot records one on every Identifier it builds from the text. A word
    where that parse declares a name (`_declares_a_name`: an output alias, a table's alias, a CTE's
    name, a column alias list, a table's name or a column's qualifier) is no read: `SELECT id AS
    true` reads no column `true` (Codex's second review of this change). Any other word is a read,
    a USING key among them (its fourth). Which reads the checks saw depends on whose
    tree they read:
    - `checked` None: the parse of `text` is the tree the checks read (a row filter, run as written
      in its engine's dialect), so a column reference at the word's offset was checked.
    - `checked` given: the checks read another tree (a statement, parsed as the dialect the model
      writes and run as printed for the target), and `checked` counts per word the unqualified
      column references the checks read there. A column reference in the target's parse proves
      nothing about them: written as DuckDB for SQLite, `localtimestamp` was a function to the
      checks and a column to SQLite, and excused by the target's parse it was approved (Codex's
      third review). So that many reads of each word are accounted for, and no more.
    A word the engine reads as its own function wherever it stands bare (`_FUNCTION_WORDS`, PostgreSQL's `user`) is
    accounted for by neither: a column the checks read there is one the engine never reads.
    A text that does not parse holds no names, so each bare word in it is a read."""
    read_as = dialect or engine
    own = function_words(engine)
    names: set[int] = set()
    columns: set[int] = set()
    try:
        places = token_places(text, read_as)  # a name read from another text (a quoted type's) stands nowhere here
        for node in parse_one(text, read=read_as).find_all(exp.Identifier):
            place = placed(node, places)
            if place is None:
                continue
            if _declares_a_name(node):
                names.add(place[0])
            elif isinstance(node.parent, exp.Column) and node.parent.this is node:
                columns.add(place[0])
    except sqlglot.errors.SqlglotError:
        pass
    reads = collections.Counter(
        word for start, word in _bare_tokens(text, engine, dialect)
        if start not in names and not (checked is None and start in columns and word not in own))
    if checked is not None:
        reads -= collections.Counter({word: n for word, n in checked.items() if word not in own})
    return sorted(word for word, count in reads.items() if count > 0 and word in taken)


# The call spellings the repair may name, per dialect the model writes in (the statement it
# retries with is parsed as `dialect` and printed for the target, so a target's spelling
# could be a column to the parser: the review gate), in order of preference; the first the
# decider approves as the retry is named (`_call_advice`): parsed as a call the function
# guard models, and printed for the target with no bare niladic word a table the statement
# reads has as a column. Measured: `now()` on DuckDB and MySQL is a plain call the guard
# models; Postgres's `now()` parses to the CURRENT_TIMESTAMP node and `localtimestamp` to
# its own, where `clock_timestamp()` is unmodelled without an adapter's function inventory
# and was advised beside a column named `current_timestamp`, then refused on the retry
# (Codex's first review of #175); `today()` on DuckDB, `curdate()` on MySQL and `SYSDATE` on
# Oracle parse to niladic nodes too (the gate), `get_current_timestamp()` is unmodelled, and
# `current_date()` reads the column on DuckDB (the ui lane's replay). A table holding every
# candidate's name leaves the repair with no example. An engine not listed the same. Only
# Postgres ever falls through to a second spelling: the first elsewhere is a plain call the
# guard models, and wins wherever it prints as one (the gate).
_CALL_ADVICE: dict[str, tuple[str, ...]] = {
    "duckdb": ("now()", "localtimestamp"),
    "postgres": ("now()", "localtimestamp"),
    "postgresql": ("now()", "localtimestamp"),
    "mysql": ("now()", "sysdate()"),
    "sqlite": ("datetime('now')", "date('now')"),
    "oracle": ("SYSTIMESTAMP", "SYSDATE"),
}


def _call_advice(dialect: str | None, target: str | None, taken: frozenset[str]) -> str | None:
    """The first of the dialect's call spellings the decider approves as the retry: a call the
    function guard models (a typed node, or a name on its allow-list) whose printing for the
    target holds no bare niladic word in `taken`, the words the tables read have as columns, and
    which the target reads back as no column (SQLite reads a bare `LOCALTIMESTAMP` as one)."""
    from mnemiq.sql.authz_guard import _KNOWN_FUNCTIONS  # authz_guard imports this module

    for call in _CALL_ADVICE.get((dialect or "").lower(), ()):
        try:
            node = parse_one(f"SELECT {call}", read=dialect).selects[0]
            printed = node.sql(dialect=target)
        except Exception:  # noqa: BLE001 -- a spelling the dialect cannot parse or the target cannot print is no advice
            continue
        if isinstance(node, exp.Anonymous) and str(node.this).upper() not in _KNOWN_FUNCTIONS:
            continue
        if set(_bare_niladic_words(printed)) & taken:
            continue
        try:
            if parse_one(f"SELECT {printed}", read=target).find(exp.Column) is not None:
                continue
        except Exception:  # noqa: BLE001 -- a printing the target does not read back is no advice
            continue
        return call
    return None


def _a_type(node: exp.DataType) -> bool:
    """Whether a type node stands as a type (a cast's target, a column's type), not as a value."""
    top = node
    while isinstance(top.parent, exp.DataType):
        top = top.parent
    return top.arg_key in ("to", "kind") or isinstance(top.parent, (exp.Cast, exp.TryCast, exp.ColumnDef))


def a_table_named_by_a_word(ast: exp.Expression, engine: str | None) -> Refusal | None:
    """A reference to a table in scope that the parse reads as a function, a literal or a type
    (M232). With `FROM kw AS current_date`, DuckDB reads `current_date.secret`, `(current_date).secret`,
    `current_date['secret']` and a bare `current_date` (the whole row) through kw, where sqlglot reads
    the CURRENT_DATE node; SQLite and Oracle read `true.secret` through a table aliased `true`, where
    sqlglot reads the literal; and DuckDB reads `bigint['secret']` through a table aliased `bigint`,
    where sqlglot reads an array of the BIGINT type (measured). No column is attributed, so no grant
    check saw `secret`. Found where it stands, on any engine: a node of the checks' tree that is no
    column or name, prints for the engine as one bare word, and spells a table or alias in scope; a
    type standing as a cast's target or a column's type is a type, so a table named `date` keeps
    `CAST(x AS DATE)`. The repair costs one alias."""
    named = {table.name.lower() for table in ast.find_all(exp.Table) if table.name}
    named |= {alias.this.name.lower() for alias in ast.find_all(exp.TableAlias) if isinstance(alias.this, exp.Identifier)}
    if not named:
        return None
    for node in ast.walk():
        if not isinstance(node, (exp.Func, exp.Boolean, exp.Null, exp.DataType)):
            continue
        if isinstance(node, exp.DataType) and _a_type(node):
            continue
        try:
            tokens = sqlglot.tokenize(node.sql(dialect=engine), read=engine)
        except Exception:  # noqa: BLE001 -- a node that does not print or tokenize spells no word
            continue
        if len(tokens) != 1 or tokens[0].token_type in _QUOTED_TOKENS:
            continue
        word = tokens[0].text.lower()
        if word in named:
            return Refusal(
                code=RefusalCode.AMBIGUOUS_NILADIC_NAME,
                message=(f"{word!r} names a table here, and the parser reads it as a SQL function, "
                         f"literal or type where the engine reads the table, so no check can tell "
                         f"which column it reads. Give the table another alias."),
                subject=word,
            )
    return None


_WHERE = "SELECT 1 WHERE "


def _duckdb_column_reads(text: str) -> list[tuple[int, str]] | None:
    """Where DuckDB's own parser reads a column reference in a filter's text: (offset, the first part of
    its name, lowercased), from `json_serialize_sql`, which records each node's place; None where
    DuckDB does not parse the text."""
    import json

    from mnemiq.sql.rls import _duckdb  # rls imports this module's checks

    full = _WHERE + text
    tree = json.loads(_duckdb("SELECT json_serialize_sql($1)", [full]))
    if tree.get("error"):
        return None
    encoded = full.encode("utf-8")
    found: list[tuple[int, str]] = []

    def place(location) -> int:
        """DuckDB's place is in UTF-8 bytes, sqlglot's in characters: before any non-ASCII text the two
        agree, after it they do not (Codex's eleventh review of M230's branch: a reference shifted onto
        another's offset was excused). A place that is no character boundary matches nothing (-1)."""
        if not isinstance(location, int) or not 0 <= location <= len(encoded):
            return -1
        try:
            return len(encoded[:location].decode("utf-8")) - len(_WHERE)
        except UnicodeDecodeError:
            return -1

    def walk(node) -> None:
        if isinstance(node, dict):
            if node.get("class") == "COLUMN_REF" and node.get("column_names"):
                found.append((place(node.get("query_location")), str(node["column_names"][0]).lower()))
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)
    walk(tree.get("statements", []))
    return found


def a_table_named_in_text(text: str, dialect: str | None, outer: frozenset[str] = frozenset()) -> str | None:
    """M232 for a text the engine runs as written, a row filter: a reference, through a table or alias
    in scope, that the parse of the text reads as no name, so as a function, literal or type. Read off
    the text, never a reprint: sqlglot prints `int8` as BIGINT, so a filter's `int8['secret']` under
    `FROM kw AS int8` passed a check of the reprint while DuckDB read kw's column (Codex's fifth review
    of M230's branch). `outer` is every table and alias in scope from outside the text: the filtered
    table's own name, and a write's, whose filter is placed in its statement (its sixth).

    Where the engine reads a reference is the engine's to say. On DuckDB, its own parser: a column
    reference whose name starts with a table or alias in scope, at an offset where sqlglot's parse
    holds no name. Narrower rules over sqlglot's tokens refused a type, an interval's unit and the
    keyword after IS in turn (its seventh to tenth reviews), each a place DuckDB reads no reference.
    Elsewhere, where only a word before a dot was measured to read the table (`true.secret` on SQLite
    and Oracle; Postgres rejects such an alias), a word spelling a name in scope with no name at its
    offset, before a dot. A text DuckDB does not parse is refused, as its engine would refuse it."""
    tree = parse_one(text, read=dialect)
    named = {table.name.lower() for table in tree.find_all(exp.Table) if table.name} | set(outer)
    named |= {alias.this.name.lower() for alias in tree.find_all(exp.TableAlias) if isinstance(alias.this, exp.Identifier)}
    if not named:
        return None
    places = token_places(text, dialect)
    held = {place[0] for node in tree.find_all(exp.Identifier) if (place := placed(node, places)) is not None}
    if (dialect or "").lower() == "duckdb":
        # Anywhere in the text, string literals included. Passing over a literal's contents would let
        # through a filter wherever sqlglot and DuckDB disagree on a literal's boundaries, which could
        # not be reviewed; so a filter whose comparison value holds such a character (a no-break space)
        # is refused, an accepted fail-closed cost (Codex's fifteenth review, the owner on 2026-11-03).
        if any(ord(char) > 127 and unicodedata.category(char)[0] in ("Z", "C") for char in text):
            # DuckDB folds Unicode spacing, format and control characters (an em space, a BOM, even
            # inside a comment) before it parses, which shifts every place it reports against this
            # text, so none can be trusted (Codex's twelfth to fourteenth reviews of M230's branch).
            # A superset by category, not a list of characters: `str.isspace` misses U+FEFF.
            return "(the filter's references could not be placed)"
        reads = _duckdb_column_reads(text)
        if reads is None:
            return "(the text DuckDB does not parse)"
        # Each place DuckDB reports must be where the text spells that reference, or the places are not
        # the text's, and the filter is refused. DuckDB normalises Unicode whitespace before it parses,
        # so a reference after an em space was placed on another name's offset and excused by the name
        # there (Codex's twelfth review of M230's branch). With every place spelling its own reference,
        # a name the parse holds at one is that reference's.
        spelled = {token.start: token.text.lower() for token in sqlglot.tokenize(text, read=dialect)
                   if token.token_type not in _QUOTED_TOKENS or token.token_type is TokenType.IDENTIFIER}
        if any(spelled.get(start) != first for start, first in reads):
            return "(the filter's references could not be placed)"
        return next((first for start, first in reads if first in named and start not in held), None)
    tokens = sqlglot.tokenize(text, read=dialect)
    for i, token in enumerate(tokens):
        word = token.text.lower()
        if word not in named or token.token_type in _QUOTED_TOKENS or token.start in held:
            continue
        if i + 1 < len(tokens) and tokens[i + 1].token_type is TokenType.DOT:
            return word
    return None


def _returned_target(ast: exp.Expression) -> tuple[exp.Returning, exp.Table] | None:
    """An INSERT's RETURNING and the table it writes, whose row the RETURNING reads though a plain INSERT reads no
    table (`scope._target_reads`); None for any other statement, or a target that is no one table. Found by node type,
    not by arg name. Measured: DuckDB 1.5.4 read `INSERT INTO claim (id, note) SELECT 7, 'x' RETURNING current_date`
    as claim's column current_date, and SQLite 3.50.4 `... RETURNING true` as claim's column true."""
    from mnemiq.sql.scope import insert_target  # scope imports this module's checks

    if not isinstance(ast, exp.Insert):
        return None
    returning = next((arg for arg in ast.args.values() if isinstance(arg, exp.Returning)), None)
    written = insert_target(ast) if returning is not None else None
    return (returning, written) if written is not None else None


def _tables_words_bind_to(ast: exp.Expression, engine: str | None) -> list[exp.Table]:
    """The tables whose columns a bare word of `ast` may be read as: those it reads (`base_tables`), and an INSERT's
    target where its RETURNING reads the row written (`_returned_target`): the tables the source is asked about."""
    from mnemiq.sql.scope import base_tables  # scope imports this module's checks

    tables = list(base_tables(ast, engine))
    returned = _returned_target(ast)
    if returned is not None and not any(table is returned[1] for table in tables):
        tables.append(returned[1])
    return tables


class LiveColumnsUnavailable(Exception):
    """The source runs the statement but cannot list its columns, so a word that reads as a column
    cannot be told from the function: the decider fails closed (M225)."""


def live_columns_for_bare_words(ast: exp.Expression, policy, adapter, engine: str | None,
                                printed: str | None = None) -> dict:
    """The columns the source says the statement's tables (`_tables_words_bind_to`) and the policy's hold
    now, lowercased by table, when a word the engine reads as a column (`_words_for`) appears in the
    statement or a row filter; else {}. The snapshot can lag the source, so a filter or a read of such a column the
    snapshot does not list was approved (M225). Raises if the source must be asked and cannot answer,
    and the caller fails closed; with no source, {} (the snapshot alone decides, as before). The words are read off
    `printed` where the caller holds the statement as printed for the engine."""
    texts = [f for f in (policy.row_filters or {}).values() if f] if policy is not None else []
    try:
        texts.append(printed if printed is not None else ast.sql(dialect=engine))
    except Exception:  # noqa: BLE001 -- a statement the engine cannot print is refused downstream (unprintable),
        pass            # so there is no live word to check here; the row filters are still scanned
    if not any(_bare_niladic_words(text, engine) for text in texts):
        return {}
    if adapter is None:
        return {}  # no execution source (enrichment, tests): the snapshot alone decides, as before (c)
    if not hasattr(adapter, "list_columns"):
        # A source that runs the statement but cannot be inventoried: a federated adapter without the
        # method read as "no source" and the check failed open (Codex's second review of (c)). Refuse.
        raise LiveColumnsUnavailable("the source cannot list its columns")
    wanted = {object_key(table).lower() for table in _tables_words_bind_to(ast, engine)}
    if policy is not None:
        wanted |= {key.lower() for key in (policy.policy_schema or {})}
    live: dict[str, set[str]] = {}
    # The execution source's inventory where the adapter narrows discovery (a scoped wrapper), else its
    # own: the statement runs on the source, so its columns are what the engine reads.
    inventory = adapter.execution_columns if hasattr(adapter, "execution_columns") else adapter.list_columns
    for row in inventory():  # raises on a source that cannot list its columns: fail closed
        table = str(row[0]).lower()
        if table in wanted:
            live.setdefault(table, set()).add(str(row[1]).lower())
    return live


def live_written_columns(table: exp.Table, adapter, dialect: str | None,
                         registry: dict[str, str] | None = None) -> tuple[str, ...] | None:
    """The columns the execution source says `table` holds now, as it stores them: what an INSERT that does not list its
    columns writes, which can be more than the snapshot lists (a column added at the source after it was read, which
    no grant lists). None with no source (enrichment, tests): the snapshot alone decides, as before. Read by the
    source for the table's name alone where it can (`table_columns`, the execution source's, as on a scoped wrapper),
    else from the execution source's whole inventory where the adapter narrows discovery, as
    `live_columns_for_bare_words` reads it; and only the rows of the one table the engine (`dialect`) reads the
    reference as: each listed name read as a stored name (`stored_parts`, a federation's `catalog.table` split by its
    `registry`) against the reference read as the engine reads it (`engine_parts`), so on Oracle or PostgreSQL a
    table differing from it in case alone is no stand-in for it. Raises `LiveColumnsUnavailable` where the source
    cannot list its columns, where which table the engine reads cannot be told, or where the source lists no column
    of it; and whatever the source raises where it does not answer. The caller fails closed."""
    from mnemiq.sql.qualify import engine_parts, stored_parts

    if adapter is None:
        return None
    wanted = engine_parts(table, dialect)  # None where the engine's reading cannot be told: then no listing matches
    scoped = getattr(adapter, "table_columns", None)
    if scoped is not None and wanted:
        # The source's rows for the tables of the name the engine reads, without regard to case, read by the source
        # itself rather than out of its whole inventory; the match below is the exact one either way.
        rows = scoped(wanted[-1])
    else:
        inventory = getattr(adapter, "execution_columns", None) or getattr(adapter, "list_columns", None)
        if inventory is None:
            raise LiveColumnsUnavailable("the source cannot list its columns")
        rows = inventory()
    found = tuple(dict.fromkeys(str(row[1]) for row in rows if stored_parts(str(row[0]), registry, dialect) == wanted))
    if not found:
        raise LiveColumnsUnavailable("the source lists no column of the table written")
    return found


def niladic_names(ast: exp.Expression, columns, dialect: str | None = None,
                  target: str | None = None, live: dict | None = None, printed: str | None = None,
                  visible: dict | None = None, registry: dict | None = None) -> Refusal | None:
    """A column named like a niladic SQL function is read through the function's node, which
    no grant, deny or mask check sees: DuckDB binds a bare `current_date` to a same-named
    column of the query's own FROM before the function, and sqlglot reads the name as
    `CurrentDate` with no Column node, so bare `current_date`, `current_timestamp`,
    `current_time`, `localtime`, `localtimestamp`, `session_user` and `current_catalog`, in a
    projection, an aggregate, a WHERE, an ORDER BY, a derived table, a CTE and a write, each
    returned a withheld column's value or an oracle on it (M194, the ui lane's replay of #169).
    An INSERT's RETURNING binds the word to the target's column too: the words of the RETURNING alone are
    read against the target's columns (`_returned_target`), while the source query's words keep the tables it
    reads, where a word bound to the target only by the RETURNING's presence would refuse a valid write.
    The call form is no safer: `current_date()` and `today()` parse to the same node and the
    target SQL prints the bare name, which the engine binds to the column. Refused where a
    table the statement reads has a column so named: DuckDB binds the column only from the
    query's own FROM, and every path to it (a derived star, a CTE star, USING, LATERAL)
    reaches a base table the statement reads, so a known table the statement never reads
    fires nothing, nor does a query with no FROM (the ui lane's replay of #175: the broad
    form over every known table was cost there; measured cost of that broader form, 0 of
    2,803 corpus statements using CURRENT_DATE or CURRENT_TIMESTAMP, the register, no
    corpus schema having such a column). Where no table read has one the name is the
    function to every engine measured. With no schema beyond the grant a withheld column is
    unknown here, a residual the register records. The repair names the column with its
    table, and a call the dialect the query is written in parses as a call the function
    guard models and that prints for the target with no bare niladic word a table read has
    as a column (`_call_advice`), since the retry is parsed as that dialect. The tables read
    are found as the engine that runs the query binds them (`target`), as the decider finds
    them: whether a CTE stands in front of a base table folds names by the engine's rule
    (the review gate on the fifth commit). The words are read off the statement as printed
    for the target (`_bare_niladic_words`), what the engine binds, or off `printed` where the caller holds the
    statement as printed for the target (the statement as rendered, decided again); a statement the target
    cannot print is read as printed for the dialect and the fall-back logged, and the
    decider's own printing for the target fails the statement after this. Where the repair spells the column as
    stored, it names a spelling the grant (`visible`) lists (`_granted_spelling`); a word PostgreSQL reads as its
    own function whose column the grant lists in no spelling is given no spelling for the column.

    Only a table the grant holds is asked about, as the table check reads its name (`authz_guard._table_refusal`, with
    the deployment's `registry`): a statement naming any other is refused by that check, in the words a table that
    does not exist gets, and a refusal here would say instead that the table exists and has a column of the word's
    name. Every table read where `visible` is not given."""
    from mnemiq.sql.scope import base_tables  # scope imports this module's checks

    engine = target or dialect
    aliased = a_table_named_by_a_word(ast, engine)  # M232: the same words naming a table
    if aliased is not None:
        return aliased
    referenced = {object_key(table) for table in base_tables(ast, engine)
                  if visible is None or _table_refusal(table, visible, engine, registry) is None}
    returned = _returned_target(ast)
    if returned is not None and visible is not None and _table_refusal(returned[1], visible, engine,
                                                                       registry) is not None:
        returned = None  # a target the grant does not hold is the table check's

    def columns_of(table: str) -> set[str]:
        # Every inventory keyed by a spelling that folds onto the table's: a grant keyed `KW`
        # and a policy keyed `kw` are one table to DuckDB, and read under the grant's key
        # alone the policy's `current_date` was unseen and the bare name approved (Codex's
        # first review of #175). Folded on every engine, which refuses more where quoting
        # keeps `"KW"` and `kw` apart, never less.
        snapshot = {n.lower() for key, names in (columns or {}).items() if key.lower() == table.lower() for n in names}
        # The live table's columns too (M225): the snapshot can lag the source, and a column it does
        # not list the engine still reads. Only ever added, so a live column refuses, never grants.
        return snapshot | {n.lower() for key, names in (live or {}).items() if key.lower() == table.lower() for n in names}

    taken = frozenset(name for table in referenced for name in columns_of(table))
    try:
        printed = printed if printed is not None else ast.sql(dialect=engine)
    except Exception as exc:  # noqa: BLE001 -- the decider's own printing fails the statement after this
        try:
            printed = ast.sql(dialect=dialect)
        except Exception:  # noqa: BLE001
            # Printed for neither. Where the statement's dialect is the target's, as on DuckDB, this is the same
            # print again, and it raised out of `decide`, so the server answered 500 (`DATE()` with no argument,
            # which sqlglot's DuckDB printer cannot print). Refused as the decider's own printing would refuse it.
            return unprintable(engine, exc, policys=False, tree=ast)
        logger.warning("niladic rule: the statement could not be printed for %s (%s); read as printed for %s", engine, exc, dialect)
    # A word the dialect's parser reads as a column (`localtimestamp` on SQLite, which has no
    # such keyword) is the column, and the grant check reads it: each such column reference
    # that prints bare accounts for one bare occurrence, and the occurrences beyond them are
    # the function's spelling. By occurrence, not by word: taken off for the whole statement,
    # a quoted `"current_timestamp"` read in a subquery switched the rule off for the bare
    # word beside it and the column leaked (the gate's second round on this commit).
    # The checks read `ast`, parsed as `dialect`; the engine runs `printed`. A column reference the
    # checks read accounts for one bare occurrence of its word, by count, never by the target's parse.
    checked = collections.Counter(
        column.name.lower() for column in ast.find_all(exp.Column)
        if not column.table and _bare_niladic_words(column.sql(dialect=engine), engine))
    # A USING key the checks read as a name is a column they checked, as the join-key rule reads it.
    checked += collections.Counter(
        key.name.lower() for join in ast.find_all(exp.Join) for key in join.args.get("using") or ()
        if isinstance(key, exp.Identifier) and _bare_niladic_words(key.sql(dialect=engine), engine))
    found = [(name, sorted(table for table in referenced if name in columns_of(table)))
             for name in words_read_as_columns(printed, engine, taken, checked=checked)]
    if returned is not None:
        # The RETURNING's words against the target's columns, read off the RETURNING alone as printed for the engine
        # (as a SELECT list, so an output alias declares a name and reads none), each column reference the checks
        # read there accounting for one bare occurrence of its word, as above.
        returning, written = returned
        owner = object_key(written)
        try:
            text = exp.select(*(e.copy() for e in returning.expressions)).sql(dialect=engine)
        except Exception as exc:  # noqa: BLE001 -- what cannot be printed for the engine is not read here
            return unprintable(engine, exc, policys=False, tree=ast)
        held = collections.Counter(
            column.name.lower() for column in returning.find_all(exp.Column)
            if not column.table and _bare_niladic_words(column.sql(dialect=engine), engine))
        found += [(name, [owner]) for name in words_read_as_columns(text, engine, frozenset(columns_of(owner)),
                                                                     checked=held)]
        taken |= columns_of(owner)
    for name, owners in found:
        if name in _LITERAL_ADVICE:
            # Quoted: sqlglot reads `kw.true` as no column at all, so the repair would be refused. A spelling the
            # grant lists where it lists one; else the word's own, which the grant check then refuses as hidden.
            stored = _granted_spelling(owners[0], name, visible) or min(
                (n for key, names in (columns or {}).items() if key.lower() == owners[0].lower()
                 for n in names if n.lower() == name), key=lambda n: (n != name, n), default=name)
            column = exp.to_identifier(stored, quoted=True).sql(dialect=engine)
            return Refusal(
                code=RefusalCode.AMBIGUOUS_NILADIC_NAME,
                message=(f"{name!r} names a column of {owners[0]!r} and a SQL literal, and the "
                         f"engine reads the column where that table is in the FROM. Write "
                         f"{owners[0]}.{column} for the column, or for the value a comparison, "
                         f"{_LITERAL_ADVICE[name]}."),
                subject=name,
            )
        if name in function_words(engine):
            # The engine reads the function, never the column (`_FUNCTION_WORDS`): the column is written qualified or
            # quoted, as a spelling the grant lists, and a clock's function as a call, as below; a session's (`user`)
            # has no other spelling.
            reads = (f"{engine_name(engine)} reads the function wherever the word stands unquoted and unqualified, "
                     "never the column")
            stored = _granted_spelling(owners[0], name, visible)
            quoted = None if stored is None else exp.to_identifier(stored, quoted=True).sql(dialect=engine)
            # After the table's name the word is a name, bare where the engine reads it bare as the column (`user`),
            # else quoted (`"USER"`, which PostgreSQL would read bare as user).
            column = None if stored is None else (
                f"{owners[0]}.{stored if columns_read(stored, quoted=False, stored=(stored,), dialect=engine) else quoted}"
                f" or {quoted}")
            if name not in _CLOCK_WORDS:
                return Refusal(
                    code=RefusalCode.AMBIGUOUS_NILADIC_NAME,
                    message=(f"{name!r} names a column of {owners[0]!r} and a SQL function, and {reads}."
                             + (f" Write {column} for the column." if column else "")),
                    subject=name,
                )
        else:
            reads, column = "the engine reads the column where that table is in the FROM", f"{owners[0]}.{name}"
        call = _call_advice(dialect, engine, taken)
        advice = f"such as {call}" if call else "with its own name and parentheses"
        return Refusal(
            code=RefusalCode.AMBIGUOUS_NILADIC_NAME,
            message=(f"{name!r} names a column of {owners[0]!r} and a SQL function, and {reads}. "
                     + (f"Write {column} for the column, or for the function a call written as one in this query's "
                        f"dialect, {advice}." if column else
                        f"For the function, write a call in this query's dialect, {advice}.")),
            subject=name,
        )
    return None


def misgrouped_set_chain(ast: exp.Expression, engine: str) -> Refusal | None:
    """Refuse a set-operation chain the parser groups differently from the engine: sqlglot folds
    an unparenthesised chain left to right, so `A UNION ALL B INTERSECT C` is an INTERSECT over a
    UNION, where DuckDB binds INTERSECT tighter and reads `A UNION ALL (B INTERSECT C)` (M203,
    measured; Postgres documents the same precedence and MySQL has it from 8.0.31, so both are
    held to it unmeasured, the review gate on the ninth commit; Oracle and SQLite group left to
    right as the parser does, and are not refused). Every rule
    over the tree then reads a shape the engine does not run. Not a cost alone: in a RECURSIVE
    body the resolver found no recursive part and read the CTE's own references as the base
    table, so a row filter on it was injected into them, and the approved statement answered
    `[1]` where the original answers `[1, 2, 3]` (Codex's sixth review of #170). The shape is
    an INTERSECT whose bare left operand is a UNION or an EXCEPT; a parenthesised operand is a
    subquery to the parser and grouped as written. The corpus holds no such chain (the ui lane's
    count, 2026-10-19)."""
    if (engine or "").lower() not in _INTERSECT_BINDS_TIGHTER:
        return None
    for node in ast.find_all(exp.Intersect):
        if isinstance(node.this, (exp.Union, exp.Except)):
            return Refusal(
                code=RefusalCode.PARSE_ERROR,
                message=("A UNION or EXCEPT followed by INTERSECT without parentheses is grouped "
                         "one way by the parser and another by the engine, which binds INTERSECT "
                         "tighter, so the statement cannot be checked as it would run. Write the "
                         "parentheses: `A UNION ALL (B INTERSECT C)` or `(A UNION ALL B) INTERSECT C`."),
                subject="INTERSECT",
            )
    return None


def unnamed_read(ast: exp.Expression, engine: str, write: bool = False) -> Refusal | None:
    """Two DuckDB spellings that read a column no node names, so no grant, deny or mask check
    sees the read; refused before any check runs, by both deciders (M192, M193: measured on
    DuckDB 1.5.4, each returned a withheld value under deny, under mask and hidden with the
    schema listing it; Codex's first review of #169 copied the denied value into a writable
    table through the write decider's own shape check, which had not run this).

    Method-call syntax: `x.f()` is `f(x)` to DuckDB, and sqlglot reads `secret.lower()` as a Dot
    over an identifier and a call, with no Column node; `secret.max()`, `claim.secret.lower()`,
    `WHERE secret.starts_with('Z')`, `ORDER BY secret.lower()` and `HAVING secret.max() LIKE
    'Z%'` the same. Whether the left side is a column is not for the decider to resolve: the
    grant lists only the visible columns, so a hidden one is exactly the name a visible-schema
    lookup misses. Executed as DuckDB, every Dot whose right side is a call is refused, the
    schema-qualified `main.lower(note)` with it (the plain spelling exists, and the advice names
    it). Executed as Oracle, which has no method syntax on a bare column (a method of an
    object-typed column is reached only through a table alias, `c.secret.f()`), anything but a
    bare identifier on the left is refused (an alias-led Dot, a Column, a parenthesised
    column), and a bare identifier is a package or schema name (`DBMS_LOB.SUBSTR(note, 10,
    1)`), whose column sits in the arguments and is checked, and whose function the inventory
    judges. The walk visits every Dot, so a chain (`secret.lower().upper()`) is refused at
    its outer call; the left side's spelling (quoted, upper-cased, parenthesised, a struct
    column, a derived table's alias) never matters.

    `COLUMNS(...)` inside an expression: as a projection on its own the resolver reads it, and
    among the outermost projections the star check refuses it, but inside a call, a WHERE, an
    ORDER BY, a struct or a derived table's expression (`upper(COLUMNS('e'))`, `WHERE
    COLUMNS('ecr') LIKE 'Z%'`, `struct_pack(COLUMNS('e'))`, `concat(*COLUMNS('e'))`) the engine
    expands it into reads of columns that appear in no node. Every COLUMNS that is not a bare
    projection is refused, the qualified `x.COLUMNS(...)` spelling (a Dot over a call) with it.

    A star, or a bare COLUMNS, is read by the outermost star check (`_has_projection_star`), by
    the resolver for a derived table or a CTE the outer query reads by name and whose own Select
    does not consume it (a DISTINCT, a GROUP BY, an ORDER BY ALL or by position reads every
    column: `SELECT count(*) FROM (SELECT DISTINCT * FROM claim) d` answers by whether two
    withheld values are equal, M198), and by nothing else; `COUNT(*)` and an EXISTS's projection
    read no value, unless an INTERSECT or EXCEPT under the EXISTS compares it, and a PIVOT or
    UNPIVOT source is refused as unmodelled with its own code (`_projection_is_read` is that
    whole list). A star in a scalar subquery, an IN list or a RETURNING is read by none of them,
    and its Select names no Column: `SELECT (SELECT * FROM one LIMIT 1) AS s FROM pub` over a one-column table
    returned the withheld value hidden, denied and masked, and `WHERE (SELECT * FROM one LIMIT
    1) LIKE 'Z%'` was an oracle (M196). Every star whose query is not the outermost one, a
    derived table, a CTE, an EXISTS or `COUNT(*)` is refused. In a write (`write=True`, the
    write decider's shape check) the outermost, derived and CTE readings do not exist either:
    the INSERT's source has no outermost check, so `INSERT INTO sink SELECT * FROM claim` and
    `INSERT INTO sink SELECT COLUMNS('secret') FROM claim` were approved and copied the
    withheld value into a table the same grant reads (Codex's second review of #169; M195).
    Every star and every COLUMNS but `COUNT(*)`'s and an EXISTS's is refused there: a write names
    every column it reads. A column reached by position (`#2`) is the same read under another
    spelling, refused on the read side by `bound_by_position` and, since M197, in the write
    decider's shape check as well.
    """
    for dot in ast.find_all(exp.Dot):
        if isinstance(dot.expression, exp.Anonymous) and str(dot.expression.this).upper() == "COLUMNS":
            continue  # the qualified star spelling, refused below with the star's own code
        if not isinstance(dot.expression, (exp.Anonymous, exp.Func)):
            continue
        left = dot.this
        if engine == "duckdb" or not isinstance(left, exp.Identifier):
            # The same shape as a schema-qualified call (`public.customer_rows()`), which the
            # function inventory refuses as an unmodelled call: one code for both readings,
            # since the decider cannot tell what either reads.
            return Refusal(
                code=RefusalCode.UNMODELLED_CALL,
                message=(f"`{dot.sql()}` is a call the engine cannot see into: DuckDB's method "
                         "syntax `x.f()` names the column where no check can read it, and a "
                         "qualified call names a function the engine does not model. Write the "
                         "call as `f(x)` over a plain column."),
                subject=dot.this.sql(),
            )
    for expansion in ast.find_all(exp.Columns):
        if expansion.find_ancestor(exp.Pivot) is not None or (
                isinstance(expansion.parent, exp.Select) and _projection_is_read(expansion, write)):
            continue  # a PIVOT's own refusal; a bare projection the resolver or star check reads
        return Refusal(
            code=RefusalCode.SELECT_STAR,
            message=("`COLUMNS(...)` inside an expression expands to columns no check can "
                     "see. Use it only as a projection on its own, or name the columns."),
            subject=expansion.sql(),
        )
    for call in ast.find_all(exp.Anonymous):
        if str(call.this).upper() == "COLUMNS":
            return Refusal(
                code=RefusalCode.SELECT_STAR,
                message=("`COLUMNS(...)` inside an expression expands to columns no check can "
                         "see. Use it only as a projection on its own, or name the columns."),
                subject=call.sql(),
            )
    for star in ast.find_all(exp.Star):
        if isinstance(star.parent, exp.Columns):
            continue  # `COLUMNS(*)`: the COLUMNS loop above ruled on it (Codex's fifth review)
        if _projection_is_read(star, write):
            continue
        return Refusal(
            code=RefusalCode.SELECT_STAR,
            message=("`*` here expands to columns no check can see: a star is read only as the "
                     "outermost projection, in a derived table or a CTE the query reads by "
                     "name, under EXISTS or as COUNT(*), and in a write only as the last two. "
                     "Name the columns instead."),
            subject=star.parent.sql() if isinstance(star.parent, exp.Column) else star.sql(),
        )
    return None


# Each construct, the engines that have it, and how to write it elsewhere. Elsewhere a dialect's printer
# writes it in another shape: QUALIFY and DISTINCT ON move the query into a subquery, CONNECT BY into a
# recursive CTE, a SEMI or ANTI join's right side into an EXISTS. The statement checked is the statement
# run, so each is refused where the dialect it is read in or the engine that runs it lacks it (an
# allow-list: an engine not named has none of them).
_NATIVE = (
    ("QUALIFY", frozenset({"duckdb"}),
     "compute the window in a subquery and filter on it in the outer query's WHERE"),
    ("DISTINCT ON", frozenset({"duckdb", "postgres", "postgresql"}),
     "number the rows with ROW_NUMBER() OVER (PARTITION BY ... ORDER BY ...) in a subquery and keep "
     "row 1 in the outer query's WHERE"),
    ("CONNECT BY", frozenset({"oracle"}), "write the hierarchy as a WITH RECURSIVE query"),
    ("SEMI or ANTI join", frozenset({"duckdb"}),
     "write it as WHERE EXISTS (SELECT 1 FROM ... WHERE ...) or WHERE NOT EXISTS (...)"),
    ("ORDER BY ALL", frozenset({"duckdb"}), "name the columns to order by"),
)


def _uses(ast: exp.Expression, construct: str) -> bool:
    if construct == "QUALIFY":
        return ast.find(exp.Qualify) is not None
    if construct == "DISTINCT ON":
        return any(distinct.args.get("on") is not None for distinct in ast.find_all(exp.Distinct))
    if construct == "CONNECT BY":
        return ast.find(exp.Connect) is not None
    if construct == "ORDER BY ALL":
        return any(isinstance(node.this, exp.Var) and node.this.name.upper() == "ALL"
                   for node in ast.find_all(exp.Ordered))
    return any((join.args.get("kind") or "").upper() in ("SEMI", "ANTI") for join in ast.find_all(exp.Join))


def named_by_a_string(ast: exp.Expression) -> Refusal | None:
    """A name written as a string (`dynamic_identifier('...')`, Snowflake's `IDENTIFIER('...')`), refused on every
    engine: none of them has the call."""
    if ast.find(exp.DynamicIdentifier) is None:
        return None
    return Refusal(
        code=RefusalCode.UNMODELLED_CALL,
        message=("A name written as a string (dynamic_identifier('...'), IDENTIFIER('...')) is not accepted: no "
                 "engine this runs on has that call. Write the column or table name itself."),
        subject="dynamic_identifier",
    )


def lacked_by_the_engine(ast: exp.Expression, *engines: str | None) -> Refusal | None:
    """A name written as a string, which no engine has (`named_by_a_string`); a construct one of `engines` does not
    have (`_NATIVE`), refused with how to write it there; and on DuckDB, which has SEMI and ANTI joins, one written
    with a side (`LEFT SEMI`, `RIGHT ANTI`), which is not DuckDB's syntax. The deciders ask it of the dialect the
    statement is read in and of the engine that runs it: a construct either lacks is one that dialect's printer
    writes in another shape."""
    by_a_string = named_by_a_string(ast)
    if by_a_string is not None:
        return by_a_string
    for engine in dict.fromkeys(engines):
        name = (engine or "").lower()
        shown = engine_name(engine)
        for construct, native, advice in _NATIVE:
            if name not in native and _uses(ast, construct):
                article = "A " if construct.startswith("SEMI") else ""
                return Refusal(
                    code=RefusalCode.UNMODELLED_SOURCE,
                    message=f"{article}{construct} is not supported on {shown}; {advice}.",
                    subject=construct,
                )
        if name == "duckdb" and any((join.args.get("kind") or "").upper() in ("SEMI", "ANTI")
                                    and join.args.get("side") for join in ast.find_all(exp.Join)):
            return Refusal(
                code=RefusalCode.UNMODELLED_SOURCE,
                message=("A LEFT or RIGHT SEMI or ANTI join is not supported on DuckDB; write it as SEMI JOIN "
                         "or ANTI JOIN with the table to keep on the left, or as WHERE EXISTS / WHERE NOT EXISTS."),
                subject="SEMI or ANTI join",
            )
    return None


# The clauses written on a table reference whose values the engine evaluates, by sqlglot's argument
# name, and on a query (`sample`, DuckDB's USING SAMPLE and Oracle's SAMPLE as sqlglot places them).
_TABLE_CLAUSES = {"sample": "TABLESAMPLE or SAMPLE", "version": "AS OF", "system_time": "FOR SYSTEM_TIME",
                  "when": "AT or BEFORE", "changes": "CHANGES", "rows_from": "ROWS FROM"}
# What such a clause may hold: literals, a sign or parentheses around them, and the clause's own node;
# a keyword only as a sample's method (`BERNOULLI`).
_CLAUSE_LITERALS = (exp.Literal, exp.Neg, exp.Paren, exp.Null, exp.Boolean, exp.TableSample, exp.Version,
                    exp.HistoricalData)


def _a_clause_literal(node: exp.Expression) -> bool:
    return isinstance(node, _CLAUSE_LITERALS) or (isinstance(node, exp.Var) and node.arg_key == "method"
                                                  and isinstance(node.parent, exp.TableSample))


def a_table_clause_not_literal(ast: exp.Expression, dialect: str | None = None) -> Refusal | None:
    """A clause on a table reference -- TABLESAMPLE or SAMPLE and its seed, a time-travel AS OF or AT,
    CHANGES, ROWS FROM -- that holds anything but literals, refused; and a PARTITION or SUBPARTITION
    clause, whose partition name no grant or policy covers. Inside such a clause no source of the FROM
    is seen (`scope._sight`): PostgreSQL reads a name there from the enclosing query (measured on 16),
    and DuckDB and Oracle take only a constant, so a literal is all it is read for. The refusal quotes the
    value as `dialect`, the statement's own, writes it."""
    for node in ast.find_all(exp.Table, exp.Subquery, exp.Select):
        if isinstance(node, exp.Table) and node.args.get("partition") is not None:
            return Refusal(
                code=RefusalCode.UNMODELLED_SOURCE,
                message=(f"A PARTITION or SUBPARTITION clause on {node.name or 'a table'} is not supported: "
                         "the partition it names is no column and no grant or policy covers it. Read the "
                         "table without it, filtering its rows in WHERE."),
                subject="PARTITION",
            )
        for key, label in _TABLE_CLAUSES.items():
            value = node.args.get(key)
            if not isinstance(value, (exp.Expression, list)):
                continue
            for part in (value if isinstance(value, list) else [value]):
                other = next((inner for inner in part.walk() if not _a_clause_literal(inner)), None)
                if other is not None:
                    article = "An" if label[0] in "AEIOU" else "A"
                    return Refusal(
                        code=RefusalCode.UNMODELLED_SOURCE,
                        message=(f"{article} {label} clause takes only literal values here, and "
                                 f"`{other.sql(dialect=dialect)}` is not one. Write it with numbers or strings, "
                                 "or leave the clause out."),
                        subject=label,
                    )
    return None


def _projection_is_read(node: exp.Expression, write: bool) -> bool:
    """Whether some check reads this star or bare COLUMNS: `COUNT(*)`; the projection of an
    EXISTS, unless an INTERSECT or EXCEPT on the way compares the values (`EXISTS (SELECT *
    FROM one INTERSECT SELECT 'Z')` is true only on the withheld value: Codex's third review of
    #169) or a DISTINCT, a GROUP BY, an ORDER BY by position or ALL, or a UNION without ALL
    consumes them (`... UNION SELECT 'Z' OFFSET 1`: the fourth); and, on the read side only, the outermost query's (the star check), a derived
    table's or a CTE's (the resolver, where the outer query names what it reads). A star or
    COLUMNS anywhere else, a scalar subquery (`WHERE (SELECT COLUMNS('secret') FROM one LIMIT
    1) = 'Z'`, the same review), an IN list, a value in parentheses, an INSERT's source, is read
    by nothing."""
    holder = node.parent
    if isinstance(holder, exp.Column):
        holder = holder.parent  # `t.*`
    if isinstance(holder, exp.Count):
        return True
    if node.find_ancestor(exp.Pivot) is not None:
        return True  # a PIVOT or UNPIVOT source is refused as unmodelled, with its own code
    if not isinstance(holder, exp.Select):
        return False
    query, compared, wrappers = holder, False, [holder]
    while isinstance(query.parent, (exp.SetOperation, exp.Paren)):
        query = query.parent
        wrappers.append(query)
        compared = compared or isinstance(query, (exp.Intersect, exp.Except))
    outer = query.parent
    if isinstance(outer, exp.Exists):
        # Existence reads the values where an INTERSECT or EXCEPT compares them, or where a
        # deduplication or a grouping decides how many rows there are and an OFFSET or a
        # HAVING then asks: `EXISTS (SELECT * FROM one UNION SELECT 'Z' OFFSET 1)` is true only
        # where the withheld value differs from the guess (Codex's fourth review of #169). The
        # rule is broader than the oracle, fail-closed: any consumer on the climb (a DISTINCT, a
        # GROUP BY, an ORDER BY by position or ALL, a UNION without ALL) refuses, with or
        # without the OFFSET, since a LIMIT, a QUALIFY or a HAVING can ask the same question.
        return not compared and not any(_consumes_its_projection(wrapper) or (
            isinstance(wrapper, exp.SetOperation) and bool(wrapper.args.get("distinct")))
            for wrapper in wrappers)
    if write:
        return False
    if outer is None:
        return True  # the outermost projection: `_has_projection_star` rules on it
    if isinstance(outer, exp.CTE):
        return not any(_consumes_its_projection(wrapper) for wrapper in wrappers)
    while isinstance(outer, exp.Subquery) and isinstance(outer.parent, exp.Subquery):
        wrappers.append(outer)
        outer = outer.parent  # `((SELECT ...)) d` nests Subquery in Subquery
    if not isinstance(outer, exp.Subquery) or not isinstance(outer.parent, (exp.From, exp.Join, exp.Lateral)):
        return False
    wrappers.append(outer)
    return not any(_consumes_its_projection(wrapper) for wrapper in wrappers)  # M198


_WRAPPERS = (exp.Select, exp.Subquery, exp.SetOperation, exp.Paren)


def _consumes_its_projection(node: exp.Expression) -> bool:
    """Whether the query, or a wrapper around it, reads every column of its projection, star
    included: a DISTINCT (plain or ON) compares them, a GROUP BY (ALL, or by position: a star
    under any other GROUP BY is DuckDB's own error) groups by them, an ORDER BY ALL or by
    position orders by them, in the Select's own ORDER BY, a window's, or the ORDER BY sqlglot
    hangs on a wrapping Subquery (`((SELECT * FROM pair) ORDER BY 2 LIMIT 1) d`: the review gate
    on the fourth round) or on a set operation (`(SELECT * FROM pair UNION ALL SELECT * FROM
    pair ORDER BY 2 LIMIT 1) d`, whose branches the positional check refuses as well). Measured on DuckDB 1.5.4: `SELECT count(*) FROM (SELECT DISTINCT *
    FROM claim) d`, the GROUP BY ALL twin and the CTE spelling answer 1 or 2 by whether two
    rows' withheld values are equal, and `(SELECT * FROM claim ORDER BY 2 LIMIT 1) d` serves the
    id of the smallest (the ui lane's replay of #169; M198). A name in any of those clauses is a
    Column the checks read; a position or ALL is not."""
    if isinstance(node, exp.Select) and (node.args.get("distinct") is not None
                                         or node.args.get("group") is not None):
        return True  # a set operation's own DISTINCT is M183's: its branches bind by position
    for ordered in node.find_all(exp.Ordered):
        if ordered.find_ancestor(*_WRAPPERS) is not node:
            continue  # a subquery's own ORDER BY, judged with that subquery's projection
        key = ordered.this
        while isinstance(key, exp.Paren):
            key = key.this
        if not isinstance(key, exp.Column):
            # A key is left alone only as a bare column name, which the checks read. Every
            # other spelling consumes the projection, fail-closed: a position (`2`, `(2)`,
            # `-(-2)`, `2 COLLATE nocase`, each the position to DuckDB: the ui lane, Codex's
            # sixth review and the gate found one after another), ALL, and a constant or an
            # expression (`2::INT`, `id + 1`), which DuckDB reads otherwise and are refused
            # all the same rather than told apart spelling by spelling.
            return True
    return False


def _is_star(projection: exp.Expression) -> bool:
    """`COUNT(*)` contains an `exp.Star` too, so this asks about the PROJECTION, not the tree.

    `exp.Columns` is the other spelling and it is not a subclass of `exp.Star`: DuckDB's
    `COLUMNS(*)` and `COLUMNS('regex')` expand to a column set the same way and parsed straight
    past a check that only knew `Star`. `SELECT COLUMNS(*) FROM claim` returned every column
    including a DENIED one, and `COLUMNS('s.*')` returned ONLY that column -- the denied value
    exfiltrated without its name ever appearing in the query.

    Searched rather than matched, because the expansion can sit inside another node and anything
    CONTAINING one returns an unbounded column set whatever wraps it -- `min(COLUMNS(*))` is still
    one output column per input column.

    Matched by NAME as well as by type, and that is not belt-and-braces: an unqualified
    `COLUMNS(*)` parses to `exp.Columns`, while a qualified `claim.COLUMNS(*)` parses to
    `Dot(Identifier, Anonymous(this="COLUMNS", ...))` -- no `exp.Columns` node anywhere in it. A
    type check alone therefore misses the qualified spelling.

    Searching for a bare `exp.Star` instead would be simpler and wrong: `COUNT(*)` contains one and
    collapses it to a single column, which is the most common analytics query there is. What is
    refused is the expansion, not the asterisk.
    """
    if isinstance(projection, exp.Star | exp.Columns):
        return True
    if isinstance(projection, exp.Column) and isinstance(projection.this, exp.Star):
        return True
    for node in projection.walk():
        if isinstance(node, exp.Columns):
            return True
        if isinstance(node, exp.Anonymous) and str(node.this).upper() == "COLUMNS":
            return True
    return False


def _names_a_source(select: exp.Select, projection: exp.Expression,
                    columns: dict[str, set[str]] | None = None,
                    dialect: str | None = None) -> exp.Expression | None:
    """The SOURCE this projection references as a whole row, or None if it references none.

    Keyed on naming a SOURCE, which is what separates it from the legitimate use -- `UNNEST(tags)`
    over a list column names a COLUMN, expands ROWS, and returns one column. And on the reference
    being BARE, since a qualified one names a column even where the column shares its table's name.
    The source name is folded because DuckDB folds: `SELECT CLAIM FROM claim` returns the struct.
    Folded, two sources can answer to one name (`"O"` and `o`), and then the base table among them
    is the answer, the stricter reading (`_stricter`).
    """
    entries = _from_entries(select)
    for column in projection.find_all(exp.Column):
        if column.table:
            continue  # qualified: it names a column
        source = _binds_to_a_row(column, columns, dialect)
        named = _folded_matches(entries, column.name)
        if source is not None and named:
            return _stricter(named)
    return None


# Aggregates whose result carries NO VALUE out of their argument. That is the criterion, and it is
# narrower than it first looks -- an earlier wording said "result type cannot be the argument's",
# which is both wrong about these three and dangerous as a guide for extending the tuple. Measured
# on DuckDB against `claim(id, salary, ssn)`:
#
#   sum(claim)       -> Binder Error, no function matches      (no value escapes: it does not run)
#   avg(claim)       -> likewise
#   count(claim)     -> 2                                      (no value escapes: a cardinality)
#   max(claim)       -> the whole STRUCT, ssn included         <- LEAKS
#   array_agg(claim) -> a LIST of whole structs, ssn included  <- LEAKS
#
# `count` is the one that shows the old wording was wrong: it takes a struct without erroring at
# all, and is safe for the other reason -- it discards values and returns how many there were. And
# `array_agg`'s result type is `LIST(argument)`, which is not the argument's type, so the old
# criterion would have admitted the worst leak of the set.
#
# NOT `exp.AggFunc`, for the same reason: `max` and `min` are aggregates and both carry the row out
# through a projection that looks like one. Being an aggregate implies nothing here.
_COLLAPSING_AGGREGATES = (exp.Sum, exp.Avg, exp.Count)


def _every_bare_reference_is_aggregated(select: exp.Select, projection: exp.Expression, *,
                                        through_distinct: bool) -> bool:
    """The shared walk. `through_distinct` is the part each caller has to decide for itself.

    **Register M85.** sqlglot parses `count(DISTINCT claim_amount)` as `Count(this=Distinct(...))`,
    so a node sits between the column and the aggregate and a direct-parent test says no -- the M84
    deferral, one phrasing over, on what a model writes for "how many different claim amounts".

    Stepping over `Distinct` in a SHARED predicate was the first attempt and it widened the star
    walk too: `count(DISTINCT t) FROM (SELECT * FROM claim) t` stopped being examined at all. The
    two callers are asking different questions and can afford different answers. `_projects_a_row`
    asks whether a VALUE leaves, and `DISTINCT` changes nothing about that -- `count` still returns
    a cardinality. The star walk asks whether to LOOK at a projection at all, and a projection it
    declines to walk is one whose inner star nobody examines; there, anything short of certainty is
    a reason to keep walking.
    """
    sources = {entry.alias_or_name.lower() for entry in _from_entries(select)}
    bare = [
        column for column in projection.find_all(exp.Column)
        if not column.table and column.name.lower() in sources
    ]
    if not bare:
        return False
    return all(
        isinstance(_past_distinct(column.parent) if through_distinct else column.parent,
                   _COLLAPSING_AGGREGATES)
        for column in bare
    )


def _past_distinct(node: exp.Expression | None) -> exp.Expression | None:
    """The node above, stepping over a `DISTINCT` wrapper and nothing else.

    Deliberately not a loop over "harmless" wrappers. Everything skipped has to be a node that
    cannot extract a field, and `Distinct` is the only one that qualifies; a general skip is how
    `Bracket` got walked past when this rule was first written.
    """
    return node.parent if isinstance(node, exp.Distinct) else node


def _projects_a_row(ast: exp.Expression,
                    columns: dict[str, set[str]] | None = None,
                    dialect: str | None = None) -> bool:
    """Is a whole ROW projected as a value, anywhere in the statement?

    A third spelling of the same expansion, containing no star at all. DuckDB resolves a bare
    reference to a source NAME as the entire row: `SELECT claim FROM claim` returns a struct
    holding every value including a denied one, and `SELECT UNNEST(claim) FROM claim` spreads it
    back into columns. `check_cls` finds no `exp.Column` for the denied name in either, because the
    column is never spelled.

    EVERY select, not only the ones whose projections leave the engine. An explicit outer
    projection bounds the column COUNT and not the column SET once one item is a whole row, so
    `SELECT x FROM (SELECT claim AS x FROM claim) t` carried the struct out through a projection
    that looks entirely ordinary. Scanning every select is what reaches it: the derived table's
    body is itself a select, and it is there that the row is taken.

    A SUBQUERY source is skipped HERE and handled by the star walk instead, which recurses into
    that subquery's own projection with the CTE scopes already resolved. It is emphatically NOT
    covered by this scan: `_names_a_source` looks at `exp.Column` nodes, and a star or `COLUMNS(*)`
    inside the derived table yields none -- so `SELECT UNNEST(t) FROM (SELECT * FROM claim) t`
    passes this check entirely and is refused by the walk. Claiming the sibling scan covered it is
    how that shape briefly became permitted again.

    A TABLE source gets no exemption, whether or not it names a CTE. That refuses `SELECT c FROM c`
    over a CTE, whose struct is in fact bounded -- a deliberate false refusal, taken because the
    alternative is resolving CTE scopes a second way here, and a rarely-written shape is a better
    price than a second copy of a rule this file has already had wrong twice.
    """
    for select in ast.find_all(exp.Select):
        for projection in select.expressions:
            source = _names_a_source(select, projection, columns, dialect)
            if source is None or isinstance(source, exp.Subquery):
                continue
            if _every_bare_reference_is_aggregated(select, projection,
                                                   through_distinct=True):
                continue
            return True
    return False




def _resolve_bare(column: exp.Column,
                  columns: dict[str, set[str]] | None,
                  dialect: str | None = None) -> tuple[str, exp.Expression | None]:
    """What a bare name binds to: ``("column", source | None)``, ``("row", source)`` or ``("", None)``.

    **One resolver, two callers.** `_binds_to_a_row` asks whether to refuse and `_schema_qualifier`
    asks what to qualify with, and every time this file has answered one question in two places the
    two have drifted -- four findings this week, three of them leaks. Both read this.

    Innermost scope decides, as SQL does. At each scope:

    * a SELECT ALIAS of the same name wins over any table column, so the reference is neither a row
      nor a column of a table and nothing may be rewritten. `ORDER BY claim_amount` against
      `amount AS claim_amount` was qualified to `claim_amount.claim_amount` and repointed the sort;
    * exactly ONE source claiming the name resolves it to that column;
    * a CTE reference is skipped when reading the schema: it is an `exp.Table`, so the lookup
      would hand it the columns of whatever BASE table it shadows, and `WITH other AS (...)`
      borrowed the granted `other`'s column list and returned a struct with a denied field in it;
    * two or more claiming it is unresolvable, and so is a name that collides with a source no
      snapshot claims -- both answer "row", which refuses. Leaving an ambiguous one bare put the
      M90 leak back verbatim: measured, a snapshot claiming the name on two tables that do not have
      it returned the whole struct with a denied column in it.

    Every source of the scope counts, each once: two that fold to one name (`other "id" JOIN claim
    ID`) are two holders, not one, and a bare name both hold is the engine's ambiguity, refused
    here as a row, never qualified with one of them. And the qualifier written must name the holder
    alone as the engine reads names (`_entry_name`): where another source goes by the holder's name
    too (`"SECRET"` beside `secret` on DuckDB, which folds quoted names), the qualified reference
    would be ambiguous where the bare one was not, so it is refused rather than rewritten.
    """
    lookup = (
        {key.lower(): {name.lower() for name in names} for key, names in columns.items()}
        if columns else {}
    )
    name = column.name.lower()
    root = column
    while root.parent is not None:
        root = root.parent
    cte_names = {cte.alias_or_name.lower() for cte in root.find_all(exp.CTE)}
    scope = column.parent
    while scope is not None:
        if isinstance(scope, exp.Select):
            entries = _from_entries(scope)
            holders = [
                source for source in entries
                if isinstance(source, exp.Table)
                and source.name.lower() not in cte_names
                and name in lookup.get(object_key(source).lower(), frozenset())
            ]
            named = _folded_matches(entries, column.name)
            if named:
                if len(holders) == 1 and _named_once(holders[0], entries, dialect):
                    return "column", holders[0]
                return "row", _stricter(named)
            if holders:
                return "column", None  # an ordinary column; no collision to arbitrate
        scope = scope.parent
    return "", None


def _schema_qualifier(column: exp.Column, columns: dict[str, set[str]] | None,
                      dialect: str | None = None) -> str | None:
    """The source to qualify this bare name with, when the SCHEMA is what resolved it to a column.

    **Register M90.** Letting the schema decide "column or row" (M88) put a stale snapshot in the
    fail-OPEN direction: one claiming a column the table no longer has makes `SELECT claim FROM
    claim` pass as a column reference while the engine binds it to the row STRUCT and hands back
    every field, a denied one included. `prove`'s EXPLAIN succeeds either way, because a query that
    resolves to a row is perfectly valid SQL, so nothing downstream separates them.

    A freshness promise is not available -- nothing in this process knows when the catalog was
    built. So the query stops RELYING on the claim: the reference is QUALIFIED, which makes the
    schema's answer checkable by the engine. Right, and the query means exactly what it did; stale,
    and the binder refuses it. `SELECT claim.claim FROM claim` is a Binder Error on DuckDB where the
    bare form returns the struct.

    The qualifier keeps the source's own quoting -- rebuilding it bare folded `"Claim"` to `claim`,
    which names no source against postgres and turned a legitimate query into `EXPLAIN_FAILED`.

    Here, before any check, a name that COLLIDES with a source, the case the schema had to
    arbitrate. A bare name in a scope that reads names from an enclosing query is qualified by the
    source the shared binding reads it from once every check has bound it, whether or not it
    collides with a source (`qualify_bound`): that is where the engine would look for a name its
    own FROM does not have.
    """
    if column.table:
        return None
    kind, source = _resolve_bare(column, columns, dialect)
    return _qualifier_of(source) if kind == "column" and source is not None else None


def _qualifier_of(source: exp.Table) -> str:
    """How to spell this source in a qualifier, keeping the quoting it was written with."""
    alias = source.args.get("alias")
    identifier = alias.this if alias is not None and alias.this is not None else source.this
    return identifier.sql(dialect="duckdb") if isinstance(identifier, exp.Identifier) else str(identifier)


def _qualify_schema_resolved(ast: exp.Expression, columns: dict[str, set[str]] | None,
                             dialect: str | None = None) -> None:
    """Qualify the bare PROJECTION names the schema resolved to a column, in place.

    **Projections only, and the narrowing is the finding.** Four versions of an exemption for
    select aliases each reopened something: scope-wide disarmed the projection check entirely,
    outside-the-projection reopened M86's oracle in WHERE and a frequency count in GROUP BY, and
    ORDER-BY-and-HAVING still exempted `ORDER BY claim['ssn']`, because only the BARE name binds to
    an alias and a subscript on it is the struct again. Every version was a rule about WHERE a
    reference sits rather than what the engine does with it, and every one was wrong towards the
    leak.

    There is no alias question in the projection: a lateral alias sees only EARLIER items, so a
    bare name there binds to the table. Confining the rewrite removes the exemption and everything
    that kept going wrong inside it, and `_binds_to_a_row` keeps its full strength in every clause
    -- an aliased `ORDER BY claim_amount` is neither rewritten nor refused, because the schema
    resolves it to a column and nothing needs to touch it.

    The cost is that staleness is only caught where the rewrite reaches. A snapshot claiming a
    column the table lacks still lets a WHERE-clause row use through, which is an oracle rather
    than an escape -- the projection is where a struct actually leaves in the answer, and that is
    the half now checked by the engine instead of trusted.
    """
    for select in ast.find_all(exp.Select):
        for projection in select.expressions:
            _qualify_in(projection, columns, dialect)


def _qualify_in(node: exp.Expression, columns: dict[str, set[str]] | None,
                dialect: str | None = None) -> None:
    for column in node.find_all(exp.Column):
        qualifier = _schema_qualifier(column, columns, dialect)
        if qualifier:
            # Parsed rather than constructed, so a quoted qualifier stays quoted.
            column.set("table", parse_one(qualifier, read="duckdb", into=exp.Identifier))


def qualify_bound(ast: exp.Expression, dialect: str | None, columns: dict[str, set[str]] | None,
                  types: dict[str, dict[str, str]] | None = None) -> Refusal | None:
    """Qualify, in place, each bare name the shared binding (`column_tables`) reads from one FROM item by the name
    that item goes by in its FROM, so that the engine reads it from that item or from none: a name the schema lists
    on a table that no longer has it is then the engine's error, never a column of another source. The binding is
    the one every check held the statement to, and the qualifier names the item as written there, its alias where
    it has one, else the table's own name, quoting kept (on Oracle an unquoted name reads as stored upper case).

    Only a name in a scope that reads names from an enclosing query (`levels_read`) is qualified, whether it is read
    from its own FROM or from an enclosing query's: a name in any other scope the engine reads from its own FROM, or
    from its SELECT's own aliases, or fails (measured on DuckDB 1.5, SQLite, PostgreSQL 16 and Oracle Free 23). A
    name read from an enclosing query is qualified too, so that a source nearer it that has, or comes to have, a
    column of that name cannot take it.

    A name is left as written where the engine does not read it from one FROM item: a key a USING join of its
    SELECT names, which the engine reads on both sides and merges (a FULL JOIN's is both sides' value); a name
    standing for a derived source's own named projection; an item of a star's EXCLUDE, RENAME or REPLACE; a column
    whose fields a star expands (`_a_field_star`); a name beside a nearer DuckDB source whose names are a value's
    fields (`_a_nearer_source_names_from_a_value`); and a bare item the engine reads its SELECT's output name for
    (an ORDER BY or DISTINCT ON item, and in HAVING where the engine reads an alias there) where the SELECT has an
    output of that name; a name the binding reads as an output alias or a derived source's row is no column of a
    FROM item, and is never qualified (`scope._read_in_its_own_select`). A name two items of a FROM with a
    NATURAL join may have is refused: NATURAL merges it without a USING to make the engine check it is there. So is
    one that two items of its FROM have, a base table and a derived source the binding reads before it: the engine
    reads it as ambiguous, and a qualifier would choose one.

    A qualifier must name its item alone, wherever the engine looks: no other source of the item's FROM, and no
    source of a scope the walk to it passes, goes by the name; and the engine must have no other reading of it
    should the item lack the column (`scope.another_reading`): another source of that name in an enclosing scope,
    or, on DuckDB, a column of that name that may hold fields, in the item's scope or an enclosing one, which DuckDB
    reads `q.x` as a field of (`types`, each table's declared column types, tells which may; a column of no
    recorded type may). Where the item's own name does not, the item is renamed apart first (`_renamed_apart`), and
    the name is qualified by the item's new name; so is every item a qualifier written in the statement is read from
    where that qualifier does not name it alone. Where no qualifier names the item alone (it has no name, or is no
    item of a scope the walk passes), the name is refused: the engine could read it from another source than the one
    every check read it from. Unless it is read from the outermost scope of the walk past sources whose names the
    statement itself gives (`_nothing_else_reads_it`): nothing lies beyond, and nothing nearer comes to have the
    name, so as written it reads that source alone.

    The statement as renamed is bound again, and so is each name qualified: where either binds any column otherwise
    than the statement decided, it is refused as not sent as decided."""
    named: set[int] = set()
    placed: dict[int, tuple] = {}
    items: dict[int, tuple] = {}
    resolved = column_tables(ast, dialect, columns, named=named, placed=placed, items=items)
    if resolved is None:
        return None
    # A source whose name, as a qualifier, would not name it alone is renamed apart first (`_renamed_apart`): one a
    # written qualifier reads, and one a bare name below would be qualified by.
    renamed = _renamed_apart(ast, dialect, columns, types, resolved, named, items,
                             _bare_plans(ast, dialect, columns, types, resolved, placed))
    if isinstance(renamed, Refusal):
        return renamed
    if renamed:
        # Bound again as renamed: each name binds as it did as written, or the statement is not sent.
        again: set[int] = set()
        placed = {}
        rebound = column_tables(ast, dialect, columns, named=again, placed=placed)
        if rebound is None or again != named or rebound != resolved:
            logger.warning("a statement whose sources were renamed apart binds otherwise as renamed; not sent")
            return Refusal(
                code=RefusalCode.UNPRINTABLE_FOR_TARGET,
                message=("This statement, with each source that shares a name with another renamed apart, would bind "
                         "otherwise, so it cannot be sent as decided. Give each source an alias no other source of "
                         "the statement has."),
            )
    for column, plan in _bare_plans(ast, dialect, columns, types, resolved, placed):
        if isinstance(plan, Refusal):
            return plan
        if isinstance(plan, tuple):
            return _not_pinned(column, dialect, None)
        if plan is not None:
            column.set("table", plan)
    again = set()
    rebound = column_tables(ast, dialect, columns, named=again)
    if rebound is None or again != named or any(rebound.get(key) != value for key, value in resolved.items()):
        logger.warning("a name qualified by its binding binds otherwise as qualified; not sent")
        return Refusal(
            code=RefusalCode.UNPRINTABLE_FOR_TARGET,
            message=("Each name of this statement, qualified by the source it is read from, would bind otherwise, so "
                     "it cannot be sent as decided. Qualify each column with the alias of its table."),
        )
    return None


def _bare_plans(ast: exp.Expression, dialect: str | None, columns, types, resolved: dict, placed: dict) -> list:
    """What `qualify_bound` does with each bare name the binding (`resolved`, `placed`) reads from a table, in a scope
    that reads names from an enclosing query, as `(column, plan)`: None to send it as written, a qualifier, a
    Refusal, or `(level, key)`, the FROM item it is read from where that item's own name would not name it alone
    but the item could be renamed apart (`_renamed_apart`). Empty where no scope is bound."""
    root = _bound_root(ast, dialect) if resolved else None
    if root is None:
        return []
    owners = {id(scope.expression): scope for scope in root.traverse()}
    plans: list = []
    for column in list(ast.find_all(exp.Column)):
        table = resolved.get(id(column))
        if column.table or not isinstance(table, str) or table.startswith("\0") \
                or column.find_ancestor(exp.Star) is not None:
            continue
        own = owners.get(id(column.find_ancestor(exp.Select, exp.SetOperation)))
        if own is None or not isinstance(own.expression, exp.Select) or next(levels_read(own, dialect), None) is None:
            continue  # no enclosing query the engine reads names from: it binds the name here or fails
        plans.append((column, _bare_plan(column, dialect, columns, types, resolved, placed)))
    return plans


def _bare_plan(column: exp.Column, dialect: str | None, columns, types, resolved: dict, placed: dict):
    """`_bare_plans`' answer for one bare name."""
    if id(column) not in placed:
        return _not_pinned(column, dialect, None)  # bound to a table, from no FROM item this can name
    level, item, own = placed[id(column)]  # `own` as the binding's own scopes hold it
    if _a_field_star(column):
        # Read from its own FROM alone, and named by no qualifier: as written where no other source of that FROM
        # may come to have a column of its name.
        source = _from_items(level).get(item, (None, None))[1] if isinstance(item, str) else None
        if level is own and names_given(own, dialect, but=source):
            return None
        return _not_pinned(column, dialect, "a star over its fields reads it from any source of its FROM that "
                                            "has it, and no qualifier may stand before such a star")
    if _reads_an_output_name(column, own.expression, dialect) \
            or _a_using_key(column, own.expression, dialect):
        return None
    if _a_value_may_name_it(column, own, level, dialect, resolved, types):
        return Refusal(
            code=RefusalCode.UNKNOWN_COLUMN,
            message=(f"{column.sql(dialect=dialect)!r} may be a field of the value a subquery around it unnests, "
                     "or a column of a table further out; which one the engine reads cannot be told. Read the "
                     "field from its column (`column.field`), or qualify the name with the alias of its table."),
            subject=column.name,
        )
    if _natural(own.expression) and items_holding(own, column, columns, dialect) > 1:
        return _not_pinned(column, dialect, "a NATURAL join may merge it, and no USING names it")
    if level is own and items_holding(own, column, columns, dialect, surely=True) > 1:
        return Refusal(
            code=RefusalCode.UNKNOWN_COLUMN,
            message=(f"{column.sql(dialect=dialect)!r} is a column of more than one source of its FROM, which the "
                     "engine reads as ambiguous. Qualify it with the alias of the one it means."),
            subject=column.name,
        )
    qualifier = _pinning_qualifier(column, level, item, own, dialect, columns, types)
    if qualifier is None and _nothing_else_reads_it(own, level, dialect):
        return None  # read from the outermost scope, past sources whose names are the statement's own
    if qualifier is None:
        if isinstance(item, str) and _renameable(_entry_of(level, item), dialect):
            return (level, item)
        return _not_pinned(column, dialect, None)
    return qualifier


def _reads_an_output_name(column: exp.Column, select: exp.Select, dialect: str | None) -> bool:
    """Whether the engine reads the bare `column` as an output name of its SELECT: a projection's alias, or a
    projected column's name, read for a bare ORDER BY or DISTINCT ON item, and for a bare HAVING name outside any
    call, aggregate, FILTER or window on the engines that read an alias there before a column of its FROM (DuckDB,
    MySQL; SQLite reads the column first, measured), so a column a table of the FROM comes to have never takes it."""
    name = resolve_identifier(column.this, dialect)
    outputs = {resolve_identifier(projection.args.get("alias"), dialect) if isinstance(projection, exp.Alias)
               else resolve_identifier(projection.this, dialect) if isinstance(projection, exp.Column) else None
               for projection in select.expressions}
    if name not in outputs:
        return False
    clause, bare = _clause_of(column, dialect)
    if clause in ("order", "distinct"):
        return bare
    if clause == "having" and (dialect or "").lower() in ("duckdb", "mysql"):
        node = column.parent
        while node is not None and not isinstance(node, exp.Having):
            if isinstance(node, (exp.AggFunc, exp.Filter, exp.Window, exp.WindowSpec, exp.Anonymous)):
                return False
            node = node.parent
        return True
    return False


def _a_field_star(column: exp.Column) -> bool:
    """Whether `column` heads a star over its fields (DuckDB's `meta.*`), which DuckDB expands from its own FROM alone
    (measured on DuckDB 1.5: over a table with no such column it is an error, whatever an enclosing query has), and
    reads as no qualified name (`t.meta.*` is its parse error): sent as written."""
    node = column
    while isinstance(node.parent, exp.Dot) and node.arg_key == "this":
        node = node.parent
    return node is not column and isinstance(node.expression, exp.Star)


def _natural(select: exp.Select) -> bool:
    """Whether a join of the SELECT's own FROM is NATURAL."""
    return any((join.args.get("method") or "").upper() == "NATURAL" for join in select.find_all(exp.Join)
               if join.find_ancestor(exp.Select) is select)


def _a_using_key(column: exp.Column, select: exp.Select, dialect: str | None) -> bool:
    """Whether a USING clause of the SELECT's own joins names the column, which the engine reads on both sides."""
    name = resolve_identifier(column.this, dialect)
    for join in select.find_all(exp.Join):
        if join.find_ancestor(exp.Select) is not select:
            continue
        for key in join.args.get("using") or ():
            if resolve_identifier(key if isinstance(key, exp.Identifier) else key.this, dialect) == name:
                return True
    return False


def _pinning_qualifier(column: exp.Column, level, item, own, dialect: str | None, columns,
                       types) -> exp.Identifier | None:
    """The qualifier that names the FROM item `item` of `level` (its key there, or a write's own source) alone
    wherever the engine looks for `column` (`qualify_bound`), or None where none does."""
    if isinstance(item, exp.Expression):
        node = item  # a write's own source (`level_sources`)
    else:
        found = _from_items(level).get(item)
        if found is None:
            return None
        node = from_entry(found[0])
    alias = node.args.get("alias")
    if alias is not None and alias.this is not None:
        identifier = alias.this
    elif isinstance(node, exp.Table) and isinstance(node.this, exp.Identifier):
        identifier = node.this
    else:
        return None  # an item with no name: no qualifier reads it
    if not isinstance(identifier, exp.Identifier) or (node.args.get("pivots")):
        return None
    probe = exp.Column(this=column.this.copy(), table=identifier.copy())
    return identifier.copy() if _names_it_alone(probe, node, level, own, dialect, columns, types) else None


def _names_it_alone(column: exp.Column, node: exp.Expression, level, own, dialect: str | None, columns,
                    types) -> bool:
    """Whether the qualifier of `column`, a name of the scope `own`, names the FROM entry `node` of `level` alone
    wherever the engine looks for it: `level` is on the walk out of `own` (`sources_seen`), no source of a scope the
    walk passes before it and no other source of its FROM goes by the qualifier, and the engine has no other reading
    of it should `node` lack the column (`scope.another_reading`)."""
    name = resolve_identifier(column.args.get("table"), dialect)
    walk = sources_seen(own, dialect)
    depth = next((index for index, (scope, _) in enumerate(walk) if scope is level), None)
    if depth is None:
        return False
    for index, (_, entries) in enumerate(walk[:depth + 1]):
        holders = [other for named, other, _ in entries if named == name]
        if len(holders) != (1 if index == depth else 0) or (index == depth and holders[0] is not node):
            return False  # another source goes by the name, there or nearer
    return another_reading(own, column, dialect, columns, types, beside=True) is None


# The alias a FROM item is renamed to where its name, written as a qualifier, does not name it alone (`_renamed_apart`),
# and `<ALIAS>_<n>` after it: a name no identifier of the statement and no table or column of the schema has.
ALIAS = "mnemiq_alias"


def _renamed_apart(ast: exp.Expression, dialect: str | None, columns, types, resolved: dict, named: set[int],
                   items: dict[int, tuple], plans: list) -> bool | Refusal:
    """Rename apart, in place, each FROM item a written qualifier is read from (`column_tables`' `items`) where that
    qualifier does not name it alone wherever the engine looks (`_names_it_alone`): another source of a scope in reach
    goes by the same name, or on DuckDB a column of that name may hold fields; and each item a bare name is read from
    whose own name would not name it alone as the qualifier `qualify_bound` adds (`_bare_plans`, a plan of `(level,
    key)`). The item takes a fresh alias (`ALIAS`), and every qualifier the binding reads from it (a star over it, and
    a star's EXCLUDE, RENAME or REPLACE item naming it, among them) is written with that alias, so the engine reads
    each such name from that item or from none: a column the schema lists on an item that no longer has it is then
    the engine's error, never a column of another source of the same name, and a column a nearer source of that name
    comes to have cannot take it (measured on DuckDB 1.5, SQLite and Oracle Free 23, which read `q.x` from an
    enclosing `q` where the nearest `q` lacks `x`, and PostgreSQL 16, which reads it from the nearest `q` alone).
    Where the qualifier is read from a write's own target, the sources nearer it that go by its name are renamed
    instead, so the target keeps the name its own clauses read it by.

    Refused (UNKNOWN_COLUMN) where an item cannot be renamed so: one this cannot name, a pivoted one, or one whose
    query reads its name otherwise than through a qualifier the binding read from it (bare, as its row or otherwise,
    or as a qualifier the binding read from no item). True where an item was renamed, False where none was."""
    chosen: dict[int, tuple] = {}  # id(FROM entry) -> (scope, key, entry, why): the items to rename
    for column, plan in plans:
        if isinstance(plan, tuple):
            level, key = plan
            entry = _entry_of(level, key)
            chosen.setdefault(id(entry), (level, key, entry, column))
    for column in ast.find_all(exp.Column):
        found = items.get(id(column))
        if found is None or not column.table or not isinstance(column.this, exp.Identifier):
            continue
        level, key, own = found
        if own is None:
            continue  # a write's own clause: no query is nearer it, and no scope beyond it
        if level is None:
            # Read from a write's own target: each source of a query nearer it going by the qualifier is renamed.
            name = resolve_identifier(column.args.get("table"), dialect)
            for scope, entries in sources_seen(own, dialect):
                for entry_named, entry, _ in entries:
                    if entry_named == name:
                        nearer = _key_for(scope, entry)
                        if nearer is not None:
                            chosen.setdefault(id(entry), (scope, nearer, entry, column))
            continue
        entry = _entry_of(level, key)
        if entry is None:
            return _not_renamed(column, dialect)  # read from an item this cannot name
        if _names_it_alone(column, entry, level, own, dialect, columns, types):
            continue
        chosen.setdefault(id(entry), (level, key, entry, column))
    if not chosen:
        return False
    taken = {identifier.name.lower() for identifier in ast.find_all(exp.Identifier)}
    taken |= {part.lower() for table, names in (columns or {}).items() for part in [*table.split("."), *names]}
    for level, key, entry, column in chosen.values():
        refusal = _rename_item(ast, level, key, entry, column, dialect, resolved, named, items, taken)
        if refusal is not None:
            return refusal
    return True


def _renameable(entry: exp.Expression | None, dialect: str | None) -> bool:
    """Whether a FROM entry can take an alias of its own: a table, or an aliased source; never a pivoted one, whose
    name is its PIVOT's alias."""
    if entry is None or entry_name(entry, dialect) is None or entry.args.get("pivots"):
        return False
    alias = entry.args.get("alias")
    return isinstance(entry, exp.Table) or (alias is not None and alias.this is not None)


def _entry_of(level, key) -> exp.Expression | None:
    """The FROM entry of the item `key` of `level` (`_from_items`), or None."""
    found = _from_items(level).get(key)
    return from_entry(found[0]) if found is not None else None


def _key_for(level, entry: exp.Expression) -> str | None:
    """The key of the FROM item of `level` whose entry is `entry`, or None."""
    return next((key for key, (node, _) in _from_items(level).items() if from_entry(node) is entry), None)


def _fresh_alias(taken: set[str], dialect: str | None) -> exp.Identifier:
    """`ALIAS`, or `ALIAS_<n>` for the least n, as a name `taken` does not hold, folded; upper case on Oracle, as
    Oracle folds it, unquoted. The name is added to `taken`."""
    name, n = ALIAS, 0
    while name.lower() in taken:
        n += 1
        name = f"{ALIAS}_{n}"
    taken.add(name.lower())
    return exp.to_identifier(name.upper() if (dialect or "").lower() == "oracle" else name)


def _rename_item(ast: exp.Expression, level, key, entry: exp.Expression, why: exp.Column, dialect: str | None,
                 resolved: dict, named: set[int], items: dict[int, tuple], taken: set[str]) -> Refusal | None:
    """Give the FROM item `key` of `level`, whose entry is `entry`, a fresh alias, and write every name the binding
    reads through it with that alias (`_renamed_apart`); a Refusal where that cannot be done so, nothing changed."""
    old = entry_name(entry, dialect)
    if old is None or entry.args.get("pivots"):
        return _not_renamed(why, dialect)
    references = [column for column in ast.find_all(exp.Column)
                  if (found := items.get(id(column))) is not None and found[0] is level and found[1] == key]
    for column in level.expression.find_all(exp.Column):
        if any(column is other for other in references):
            continue
        if column.table and resolve_identifier(column.args.get("table"), dialect) == old \
                and id(column) not in items:
            return _not_renamed(why, dialect)  # a qualifier of its name the binding read from no item
        if not column.table and isinstance(column.this, exp.Identifier) \
                and resolve_identifier(column.this, dialect) == old:
            table = resolved.get(id(column))
            if id(column) in named or not isinstance(table, str) or table.startswith("\0"):
                return _not_renamed(why, dialect)  # its name read bare, as a row or otherwise
    fresh = _fresh_alias(taken, dialect)
    alias = entry.args.get("alias")
    if alias is not None and alias.this is not None:
        alias.set("this", fresh)
    elif isinstance(entry, exp.Table):
        entry.set("alias", exp.TableAlias(this=fresh))
    else:
        return _not_renamed(why, dialect)
    for column in references:
        column.set("table", fresh.copy())
        column.set("db", None)
        column.set("catalog", None)
    return None


def _not_renamed(column: exp.Column, dialect: str | None) -> Refusal:
    """The refusal of a qualified name whose source shares its name with another source in reach and cannot be
    renamed apart (`_renamed_apart`)."""
    return Refusal(
        code=RefusalCode.UNKNOWN_COLUMN,
        message=(f"{column.sql(dialect=dialect)!r} names a source by a name another source of the statement goes by, "
                 "and the engine may read it from either. Give each source an alias no other source of the statement "
                 "has."),
        subject=column.table,
    )


def _a_value_may_name_it(column: exp.Column, own, level, dialect: str | None, resolved: dict, types) -> bool:
    """Whether, on DuckDB, a source of `own` or of a scope between it and `level` that unnests a value
    (`scope.names_from_a_value`) may expose the column's name, which DuckDB reads before `level`'s: the fields of a
    STRUCT it unnests by the snapshot's declared type (`types`), or, where the type is not known or the unnest is not
    of a STRUCT column alone, any name (measured on DuckDB 1.5: `(SELECT unnest(meta) FROM t)` has a column for each
    field of `meta`)."""
    if (dialect or "").lower() != "duckdb":
        return False
    name = resolve_identifier(column.this, dialect)
    for scope, entries in sources_seen(own, dialect):
        if scope is level:
            return False
        for _, _, source in entries:
            if names_from_a_value(source):
                fields = _value_names(source, resolved, types, dialect)
                if fields is None or name in fields:
                    return True
    return False


def _value_names(source, resolved: dict, types, dialect: str | None) -> set[str] | None:
    """The names a derived source that unnests a value exposes: each projection's name, and for an `unnest` of a
    column alone whose declared type is a STRUCT, each field's; None where they cannot be told."""
    names: set[str] = set()
    for projection in source.expression.selects:
        inner = projection.unalias()
        if not isinstance(inner, exp.Explode):
            names.add(resolve_identifier(exp.to_identifier(projection.alias_or_name), dialect))
            continue
        argument = inner.this
        table = resolved.get(id(argument)) if isinstance(argument, exp.Column) else None
        if projection is not inner or inner.expressions or not isinstance(table, str) or table.startswith("\0"):
            return None
        wanted = resolve_identifier(argument.this, dialect)
        declared = next((kind for listed, kind in ((types or {}).get(table) or {}).items()
                         if resolve_identifier(exp.to_identifier(listed), dialect) == wanted), None)
        try:
            kind = exp.DataType.build(declared, dialect="duckdb") if declared else None
        except Exception:  # noqa: BLE001 -- a type this cannot read tells nothing
            kind = None
        if kind is None or kind.this != exp.DataType.Type.STRUCT:
            return None
        names |= {resolve_identifier(field.this, dialect) for field in kind.expressions
                  if isinstance(field, exp.ColumnDef)}
    return names


def _nothing_else_reads_it(own, level, dialect: str | None) -> bool:
    """Whether a name of `own` the binding reads from the outermost scope `level` of the walk (`levels_read`) can be
    read from nothing else as written: no scope lies beyond `level`, and every source of each scope nearer than it
    has names the statement itself gives (`scope.names_given`), so none comes to have a column of the name that the
    snapshot does not list."""
    walk = sources_seen(own, dialect)
    depth = next((index for index, (scope, _) in enumerate(walk) if scope is level), None)
    if depth is None or depth != len(walk) - 1:
        return False
    return all(names_given(scope, dialect) for scope, _ in walk[:depth])


def _not_pinned(column: exp.Column, dialect: str | None, why: str | None) -> Refusal:
    """The refusal of a bare name in a subquery that no qualifier can tie to the source it is read from."""
    spelled = column.sql(dialect=dialect)
    reason = why or ("no qualifier names its source alone: another source goes by that source's name, the source "
                     "has none, or a column of that name may be read as holding the field")
    return Refusal(
        code=RefusalCode.UNKNOWN_COLUMN,
        message=(f"{spelled!r} cannot be tied to the one source it is read from ({reason}), and in a subquery the "
                 "engine looks for a name it does not find in its own FROM in the query around it. Qualify it with "
                 "the alias of its table, and give that table an alias no other source of the statement has."),
        subject=column.name,
    )


def _binds_to_a_row(column: exp.Column,
                    columns: dict[str, set[str]] | None,
                    dialect: str | None = None) -> exp.Expression | None:
    """The source this bare name binds to as a WHOLE ROW, or None if it is a column.

    The refusing half of `_resolve_bare`, which carries the scope rules and the measurements
    behind them.
    """
    kind, source = _resolve_bare(column, columns, dialect)
    return source if kind == "row" else None


def _uses_a_row_outside_the_projection(
    ast: exp.Expression, columns: dict[str, set[str]] | None = None, dialect: str | None = None
) -> bool:
    """Is a whole-row reference used anywhere but the projection?

    **Register M86.** `_projects_a_row` scans `select.expressions`, so WHERE, ORDER BY, GROUP BY
    and HAVING were unguarded. `check_cls` walks the whole statement but can only rule on columns
    that are SPELLED, and `claim['ssn']` yields `Column(claim)` with no `exp.Column` named `ssn` --
    so `policy.denies` is asked about `claim`, answers no, and the row count answers the predicate.
    A caller who may not read `ssn` recovers it one guess at a time.

    **Blanket, matching what the projection already does, after two narrower rules leaked.** The
    first refused subscripts, dots and calls on the reasoning that only those can reach a field.
    That is true of EXTRACTING a value and false about the threat: DuckDB compares structs
    field-by-field, so `WHERE claim > {'claim_identifier': 1, 'ssn': <guess>}` is a binary search
    over a denied column with no subscript, dot or call anywhere in it -- measured 1/0/0 across the
    real value. `ORDER BY claim` and `GROUP BY claim` leak the same way. Once comparison operators
    are dangerous too, what is left to permit is nothing, and the discriminating rule was only ever
    a list of the leaks that had been thought of.

    **Given a schema this costs nothing** (M88): `WHERE claim_amount > 10` is allowed, because
    `_binds_to_a_row` can see that `claim_amount` is a column of the table in scope. Without one it
    is refused, the same fail-closed price the projection rule pays, and the qualified spelling
    `WHERE c.claim_amount > 10` is the rewrite -- which the refusal message names.
    """
    for select in ast.find_all(exp.Select):
        for column in select.find_all(exp.Column):
            if column.table:
                continue  # qualified: it names a column, and `check_cls` can rule on it
            if _in_projection(column, select):
                continue  # `_projects_a_row` owns that clause, with its own exemptions
            # ONE lookup, which is also the scope rule. Asking `_binds_to_a_row` whether this is a
            # row and then a second function WHICH row is how two answers to one question get
            # into a file; this returns the source it bound to, or None for a column, a list-typed
            # name like `tags[1]`, or a name that resolves nowhere.
            source = _binds_to_a_row(column, columns, dialect)
            if source is None:
                continue
            # A DERIVED TABLE is bounded by its own projection, and the star walk decides whether
            # that projection reaches a base table -- the same division of labour `_projects_a_row`
            # keeps. Refusing here would forbid `UNNEST(t) FROM (SELECT id FROM claim) t`, which is
            # explicit and legitimate. A CTE reference is an `exp.Table` and gets no exemption, for
            # the reason `_projects_a_row` already gives: resolving CTE scopes a second way here is
            # a worse price than refusing a rarely-written shape.
            #
            # So a derived table's row is read through its projection here too, wherever it is
            # used: in a WHERE, an ON, an ORDER BY, a CAST or a comparison, `(SELECT * FROM claim)
            # note` is every column of claim, refused as the star in it is; a projection of named
            # columns is checked column by column in its own scope. A CTE it reads is taken for a
            # base table here, which refuses more, never less.
            if isinstance(source, exp.Subquery):
                if _star_reaches_base(source.this, {}, {}, columns, frozenset(), dialect):
                    return True
                continue
            # M84: `sum` of a struct is a type error, so nothing escapes either way; M85: a
            # `DISTINCT` between the column and the aggregate changes neither. This is the
            # THIRD site making this judgement, and it kept deferring
            # `HAVING count(DISTINCT claim_amount) > 1` while the projection stopped.
            if isinstance(_past_distinct(column.parent), _COLLAPSING_AGGREGATES):
                continue
            return True
    return False


def _in_projection(column: exp.Expression, select: exp.Select) -> bool:
    """Is this column part of the SELECT list, rather than a clause hanging off it?"""
    node = column
    while node is not None and node is not select:
        if node.parent is select:
            return any(node is projection for projection in select.expressions)
        node = node.parent
    return False


def _from_entries(select: exp.Select) -> list[exp.Expression]:
    """Every source the SELECT reads from, in FROM order, each once: a list, never a map keyed by
    name, since two sources can be written alike and a map keeps one of them.

    A parenthesised join is read as every table of it, at any depth (`_group_items`), as each
    engine reads `SELECT *` over one: every item's columns (measured on PostgreSQL 16, DuckDB 1.5
    and Oracle Free 23)."""
    found: list[exp.Expression] = []
    # sqlglot spells this arg "from" in older versions and "from_" from v30 on. Reading the
    # wrong key silently yields no sources -- which would make every star look safe.
    from_ = select.args.get("from") or select.args.get("from_")
    if from_ is not None:
        found.extend(_group_items(from_.this))
    for join in select.args.get("joins") or []:
        found.extend(_group_items(join.this))
    return found


def _group_items(node: exp.Expression) -> list[exp.Expression]:
    """The FROM items `node` stands for. sqlglot reads a parenthesised join, `((SELECT ...) o JOIN
    r ON ...)`, as a subquery with no alias around its first item, `o`, which carries the join's
    other items as its own `joins`; a join nested in one nests the same way. So parentheses with
    no alias around anything but a query are read through, and an item's own joins are items too.
    An aliased join (`(...) g`) is one item, `g`, whose columns are every item's (`_a_group`)."""
    if (isinstance(node, exp.Subquery) and not node.alias
            and not isinstance(node.this, (exp.Select, exp.SetOperation))):
        found = _group_items(node.this)
    else:
        found = [node]
    for join in node.args.get("joins") or ():
        found.extend(_group_items(join.this))
    return found


def _a_group(node: exp.Expression) -> bool:
    """Whether `node`, read for its columns, is FROM items rather than a query: a join (an item
    carrying joins, where a SELECT's own joins are its FROM's), a table, or parentheses around
    either."""
    if isinstance(node, (exp.Select, exp.SetOperation)):
        return False
    return bool(node.args.get("joins")) or isinstance(node, exp.Table) or (
        isinstance(node, exp.Subquery) and not node.alias
        and not isinstance(node.this, (exp.Select, exp.SetOperation)))


def _entry_name(entry: exp.Expression, dialect: str | None) -> str | None:
    """The name a FROM item is read by, as the engine resolves it (`identifiers.entry_name`, the binder's reading
    too): a pivoted item's PIVOT or UNPIVOT alias, else its alias as written, quoted or not, else a table's own
    name; None for an item with neither. On PostgreSQL `"O"` and `o` are two names, on Oracle `"o"` and `O`, and
    on DuckDB each pair is one."""
    return entry_name(entry, dialect)


def _named_once(entry: exp.Expression, entries: list[exp.Expression], dialect: str | None) -> bool:
    """Whether no other source of `entries` goes by `entry`'s name, so a qualifier naming it reads it."""
    name = _entry_name(entry, dialect)
    return name is not None and sum(_entry_name(other, dialect) == name for other in entries) == 1


def _folded_matches(entries: list[exp.Expression], name: str) -> list[exp.Expression]:
    """The sources a bare `name` may stand for as a whole row, every letter folded: the wider
    reading, which only ever finds more rows to refuse."""
    return [entry for entry in entries if entry.alias_or_name and entry.alias_or_name.lower() == name.lower()]


def _stricter(named: list[exp.Expression]) -> exp.Expression:
    """Of several sources one name may stand for, a base table's, whose row nothing bounds, before
    a derived table's."""
    return next((entry for entry in named if not isinstance(entry, exp.Subquery)), named[0])


# A CTE name resolves to its body AND to the scope that body was written in -- never to the
# scope it is read from. `Scope` is that pair, and pairing them is the whole point: a bare
# `name -> body` map has to borrow some caller's names to interpret the body, and the caller's
# names are not the ones the body was written against.
# Keyed by RESOLVED identifier, never by the name as typed -- `identifiers.resolve_name` owns that
# rule for every resolver in this package, after this file got it wrong twice in consecutive
# commits. Two spellings name one object or two
# depending on quoting, and getting that wrong in either direction has a cost: too wide and a CTE
# vouches for a base table, too narrow and ordinary SQL is refused.
Scope = dict[str, tuple[exp.Expression, "Scope"]]
# A key no CTE can be named, an object and not a string (a quoted identifier can spell any
# string, and a CTE so named would have overwritten a string key: the review gate): under it a
# scope carries the recursive parts of its RECURSIVE CTEs, (id of the recursive part's node, the
# CTE's name, its entry), which `_scope_within` binds for a SELECT sitting in that part as the
# star resolver descends into the body.
_RECURSIVE_PARTS: object = object()


def _visible_ctes(node: exp.Expression, outer: Scope, dialect: str) -> Scope:
    """The CTE names visible inside `node`, each bound to the scope ITS OWN body sees.

    Lexical, and lexical at the definition site. Two rules make that different from "the names
    around the reference", and both were live bypasses:

      * a non-recursive CTE cannot see a LATER sibling, so in
        `WITH a AS (SELECT * FROM claim), claim AS (...) SELECT * FROM a` the `claim` inside `a`
        is the base table, not the sibling defined after it;
      * an inner WITH at the reference site cannot rebind a name inside an outer CTE's body, so
        `WITH a AS (SELECT * FROM claim) SELECT * FROM (WITH claim AS (...) SELECT * FROM a) z`
        does not make `a`'s star explicit either.

    Both returned every column of `claim`, `ssn` included. Carrying one flat map -- or merging
    the caller's -- lets a projection vouch for a star it has no relationship to; `cls.py` records
    the same defect in the CLS resolver, where one alias meant two tables and the map kept
    whichever was seen last.
    """
    # "with" in older sqlglot, "with_" from v30 on -- the same rename `_sources` guards against
    # for "from". Reading only the old key made every CTE invisible: `source.name in ctes` was
    # never true, so a CTE source fell through to the base-table branch. That direction refuses
    # legitimate SQL rather than permitting a star, which is the only reason the tests caught it.
    with_ = node.args.get("with") or node.args.get("with_")
    if with_ is None:
        return outer

    recursive = bool(with_.args.get("recursive"))
    scope: Scope = dict(outer)
    for cte in with_.expressions:
        key = resolve_name(cte, dialect)
        # snapshot BEFORE binding this name: the body sees the outer scope and its preceding
        # siblings, plus itself only when the WITH is RECURSIVE, and then only in its RECURSIVE
        # PART, the right side of the body's UNION: in the anchor the name is the base table
        # (DuckDB, measured: `WITH RECURSIVE claim AS (SELECT * FROM claim UNION ALL ...)
        # SELECT * FROM claim` returned the base table's hidden column, the anchor's star bound
        # to the CTE and vouched for by nothing: M201). Only a UNION makes a CTE recursive: an
        # INTERSECT or EXCEPT body is a plain CTE, its own name the base table everywhere in it
        # (`... INTERSECT SELECT * FROM claim` expanded the CTE and returned the hidden column:
        # the ui lane's replay of #170 at 3e98092), and a body with no UNION has no recursive
        # part. The rule `_in_recursive_part` in `scope` states for the name resolver.
        body_scope: Scope = dict(scope)
        entry = (cte.this, body_scope)
        body = cte.this
        while isinstance(body, (exp.Subquery, exp.Paren)):
            body = body.this
        if recursive and isinstance(body, exp.Union):
            body_scope[_RECURSIVE_PARTS] = (*body_scope.get(_RECURSIVE_PARTS, ()), (id(body.right), key, entry))
        scope[key] = entry
    return scope


def _scope_within(select: exp.Expression, scope: Scope) -> Scope:
    """The scope a SELECT sees: `scope`, plus a RECURSIVE CTE's own name where the SELECT sits in
    that CTE's recursive part."""
    parts = scope.get(_RECURSIVE_PARTS, ())
    if not parts:
        return scope
    above = {id(n) for n in [select, *_ancestors(select)]}
    bound = [(key, entry) for part, key, entry in parts if part in above]
    if not bound:
        return scope
    seen: Scope = dict(scope)
    for key, entry in bound:
        seen[key] = entry
    return seen


def _ancestors(node: exp.Expression) -> list[exp.Expression]:
    out, node = [], node.parent
    while node is not None:
        out.append(node)
        node = node.parent
    return out


def _star_reaches_base(node: exp.Expression, ctes: Scope, memo: dict[int, bool],
                       columns: dict[str, set[str]] | None,
                       stack: frozenset[int], dialect: str) -> bool:
    """Does this expression's own OUTPUT projection reach a base table's unbounded column set?

    The recursion is the point. "Its projection is explicit" is a claim about the derived table,
    and it is only true when that projection names columns -- `(SELECT a, b FROM t)` yes,
    `(SELECT * FROM t)` no. Answering it by looking one level down let a base-table star through
    inside a wrapper, so the column set was unbounded after all.

    Unreadable is not safe. A node `_output_selects` cannot decompose has no known projection,
    so it is treated as reaching a base table rather than as reaching nothing -- the same rule
    `_expands_a_base_table` already applies to sources it cannot see. Returning False there made
    every gap in that function a silent hole, which is how EXCEPT and doubled parentheses got
    through.

    `memo` keeps this linear, and is only sound BECAUSE the scopes above are lexical: each node
    then sits in exactly one scope, so its answer cannot depend on the path that reached it. While
    a CTE body was interpreted against its caller's names, the memo cached one caller's answer for
    all of them and two union branches gave opposite verdicts depending on their order. Without
    it, a CTE named twice per level is re-walked once per path -- 8s of pre-execution gate on
    1.2KB of model-written SQL.
    """
    if id(node) in stack:
        return False  # a recursive CTE names itself; the base case is the branch that ends
    if id(node) in memo:
        return memo[id(node)]

    if _a_group(node):
        # FROM items rather than a query, a join or a table read for its columns (an aliased
        # parenthesised join, `(...) g`): every item's, each read as a FROM item is.
        answer = any(_source_reaches_base(item, ctes, memo, columns, stack, dialect)
                     for item in _group_items(node))
        memo[id(node)] = answer
        return answer
    selects = _output_selects(node)
    answer = True  # cannot be read -> cannot be vouched for
    if selects:
        inner, within = _visible_ctes(node, ctes, dialect), stack | {id(node)}
        answer = any(
            _expands_a_base_table(select, projection, _scope_within(select, inner), columns, memo, within, dialect)
            for select in selects
            for projection in select.expressions
            # A row reference joins the walk too: naming a DERIVED TABLE is bounded by that
            # table's projection exactly as a star over it is, and only this recursion can say
            # whether that projection reaches a base table.
            #
            # The aggregate exemption is applied to the ROW-REFERENCE half only, never to
            # `_is_star`: a star is a star whatever wraps it, and skipping the walk for one would
            # be the leak this guard was built for.
            #
            # It also stops at a SUBQUERY source, which is the whole difference between this caller
            # and `_projects_a_row`. Over a base table, `count(DISTINCT claim_amount)` carries no
            # value out and there is nothing here to examine (M85). Over a derived table the row
            # reference is a door onto that table's own projection, and declining to walk it is
            # declining to look at the star inside -- `count(DISTINCT t) FROM (SELECT * FROM claim)
            # t` is the shape, and a shared step-over let it through once already.
            if _is_star(projection) or (
                _skipped_row_source(select, projection, dialect, columns) is not None
            )
        )
    memo[id(node)] = answer
    return answer


def _expands_a_base_table(select: exp.Select, star: exp.Expression, ctes: Scope,
                          columns: dict[str, set[str]] | None, memo: dict[int, bool],
                          stack: frozenset[int], dialect: str) -> bool:
    """Would this star pull in the columns of a real source table?

    Over a base table the columns are unbounded: we would not know what we are returning, and
    column-level authorization would have nothing to check. Over a subquery or a CTE they are
    determined by that source's projection -- so that projection is what gets asked, rather than
    assumed. A wrapper does not make a star explicit, and treating it as if it did returned a
    DENIED column in full: `SELECT claim.ssn FROM claim` was refused `unauthorized_column` while
    `SELECT * FROM (SELECT * FROM claim) t` came back with the same values, masks and denials
    alike passing through untouched because neither `check_cls` nor `referenced_masked` sees an
    `exp.Column` for a star.

    A qualifier binds the source the engine reads it as (`_entry_name`): a quoted alias as
    written, an unquoted one folded as the engine folds it, so on PostgreSQL `O.*` over `(SELECT
    ...) "O" JOIN claim o` expands claim. Where two sources go by its name the engine refuses the
    star as ambiguous (DuckDB, Oracle; PostgreSQL refuses the statement), and so does this. A
    qualifier naming no source is read over every source, as a star with none.
    """
    entries = _from_entries(select)
    if not entries:
        return True  # a star over sources we cannot see is not a star we can vouch for

    table = star.args.get("table") if isinstance(star, exp.Column) else None
    qualifier = resolve_identifier(table, dialect) if table is not None else None
    named = [entry for entry in entries if qualifier is not None and _entry_name(entry, dialect) == qualifier]
    if len(named) > 1 or (qualifier is not None and not named):
        return True  # two sources go by the qualifier, or none of this FROM does: refused
    return any(_source_reaches_base(source, ctes, memo, columns, stack, dialect)
               for source in named or entries)


def _source_reaches_base(source: exp.Expression, ctes: Scope, memo: dict[int, bool],
                         columns: dict[str, set[str]] | None,
                         stack: frozenset[int], dialect: str) -> bool:
    """Whether a FROM item's columns reach a base table's unbounded set: a derived table's and a
    CTE's by their own projection, anything else's always."""
    if isinstance(source, exp.Subquery):
        # a derived table whose projection really is explicit answers False
        return _star_reaches_base(source.this, ctes, memo, columns, stack, dialect)
    # A CTE reference is always a BARE name. Matching on `source.name` alone let a
    # schema-qualified base table be vouched for by an unrelated CTE that merely shares it:
    # `WITH claim AS (SELECT id FROM policy) SELECT * FROM main.claim` resolves to the CTE
    # here and to the base table in the database, which returned every column of `claim`.
    if isinstance(source, exp.Table) and not source.db and not source.catalog \
            and resolve_name(source, dialect) in ctes:
        body, body_scope = ctes[resolve_name(source, dialect)]
        # `body_scope`, not `ctes`: the body is interpreted where it was written
        return _star_reaches_base(body, body_scope, memo, columns, stack, dialect)
    return True


def _skipped_row_source(select: exp.Select, projection: exp.Expression,
                        dialect: str,
                        columns: dict[str, set[str]] | None) -> exp.Expression | None:
    """A row source this projection names that the star walk must examine, or None.

    None means "nothing here for the walk": no bare source reference at all, or every one of them
    aggregated into a scalar over a BASE table. A subquery source is never None, because the walk is
    what reads that subquery's own projection.

    **Every source it names, not the first.** `_names_a_source` returns the first match, so asking
    it alone let `count(DISTINCT claim_amount) + count(DISTINCT t) FROM claim_amount, (SELECT *
    FROM claim) t` resolve to the base table, take the exemption, and leave the star inside the
    derived table unwalked -- the shape one addend over from the one this exemption is pinned not
    to open.
    """
    entries = _from_entries(select)
    named = [
        entry
        for column in projection.find_all(exp.Column)
        if not column.table and _binds_to_a_row(column, columns, dialect) is not None
        for entry in _folded_matches(entries, column.name)
    ]
    if not named:
        return None
    # A CTE reference is an `exp.Table`, so matching `exp.Subquery` alone missed the CTE spelling
    # of exactly the shape above: `WITH c AS (SELECT * FROM claim) SELECT count(DISTINCT c) FROM c`
    # took the exemption and left that star unwalked.
    #
    # Resolved through `resolve_name`, and on the table's NAME rather than `alias_or_name`, which is
    # the ALIAS when the reference is aliased -- `FROM c AS x` answers `x`, misses a CTE named `c`,
    # and reopens the same gap one spelling over. `_expands_a_base_table` resolves identifiers the
    # same way, which is the part that has to agree.
    #
    # It is NOT the same question otherwise, deliberately: this matches every CTE in the statement
    # while that one matches the lexically visible scope. Being wrong here costs a walk that was
    # not needed; being wrong there costs a star nobody examined. So this one over-approximates and
    # says so rather than pretending the two are one rule.
    root = select
    while root.parent is not None:
        root = root.parent
    cte_names = {
        name for name in (resolve_name(cte, dialect) for cte in root.find_all(exp.CTE)) if name
    }
    for source in named:
        if isinstance(source, exp.Subquery):
            return source
        if isinstance(source, exp.Table) and resolve_name(source, dialect) in cte_names:
            return source
    return None if _every_bare_reference_is_aggregated(
        select, projection, through_distinct=True
    ) else named[0]


def _has_projection_star(ast: exp.Expression, dialect: str,
                         columns: dict[str, set[str]] | None = None) -> bool:
    """A star that would return columns we cannot name.

    Three things this deliberately does not reject -- a guard that refuses legitimate
    analytics SQL is broken, not safe (all 99 TPC-DS queries must pass it):

    - `COUNT(*)` contains an exp.Star, so a naive find_all(exp.Star) would refuse `SELECT
      count(*) FROM claim`, the most common analytics query there is.
    - An *inner* star returns nothing to the caller: `EXISTS (SELECT * FROM t)` discards its
      projection, and `SELECT a FROM (SELECT * FROM t)` still returns exactly `a`.
    - A star over a *derived table or CTE* expands an explicit projection, so the output
      columns are known: `SELECT * FROM (SELECT a, b FROM t)` returns exactly a and b.

    What is refused is a star that expands a **base table**, directly or through a wrapper the
    walker can follow -- there the column set is unbounded, and neither we nor column-level
    authorization can say what comes back. The third exemption above is the narrow one: it holds
    when the derived table or CTE projects named columns, and not when it projects a star of its
    own. "A wrapper the walker can follow" is the honest limit rather than a universal: what it
    follows is what `_output_selects` decomposes, and a shape it cannot read is refused rather
    than waved through, so THAT gap costs a false refusal instead of a leak.

    Name resolution is the other half, and there a WIDER match vouches for a star rather than
    refusing it, so the two rules that could widen one are asserted rather than assumed: a CTE
    reference is a bare name, and a body is read in the scope it was written in.

    A CTE name matches on what the identifier RESOLVES to, which is the rule `qualify.py` already
    states for these engines: unquoted is case-insensitive, quoted is preserved. Matching the name
    as typed is wrong in both directions and both were live. Too wide:
    `WITH "Claim" AS (...) SELECT * FROM Claim` matched, while Postgres -- the default transpile
    target -- folds the reference to `claim` and resolves it to the base table, whose columns then
    reached no grant check at all; `decide` approved exactly that with `tables=['policy']`. Too
    narrow: requiring identical quoting refused `WITH "claim" AS (...) SELECT * FROM claim`, which
    is one object in every DOWN-folding engine here -- Oracle is the exception and the paragraph
    below is why -- and is the ordinary shape of a model quoting a definition but not its
    reference.

    The fold direction is the EXECUTING dialect's, because Oracle folds unquoted names up where
    the others fold them down -- one constant is wrong for one of them in the direction that
    vouches.

    The fold itself belongs to `identifiers.resolve_name`, which knows both rules per dialect
    -- so the false refusal this paragraph used to record, a quoted CTE against an unquoted
    reference on DuckDB, is gone: DuckDB folds quoted names and the resolver now says so.
"""
    # The top level keeps its own fail-open reading: a statement whose shape `_output_selects`
    # does not recognise returns no columns to a caller here, and refusing every such statement
    # would refuse writes and DDL this function is not the gate for. Fail-CLOSED starts one level
    # down, where the question is whether a wrapper can be vouched for.
    if not _output_selects(ast):
        return False
    return _star_reaches_base(ast, {}, {}, columns, frozenset(), dialect)


def _with_limit(ast: exp.Expression, max_rows: int, engine: str = "duckdb") -> exp.Expression | Refusal:
    """Bound the result, and mark the tree when the bound is ours (M118).

    A limit the query set itself is the query's business: `LIMIT 10` for a top ten returns ten
    rows on purpose. One the guard imposed is a cut nobody asked for, and a result that fills it
    may have been cut -- so the tree carries the mark `ROW_CAP` for the caller to say so.

    It also carries `WROTE_LIMIT`: whether the statement bounded itself, kept or clamped. A
    reader asking whether the statement set a LIMIT cannot ask the tree, whose LIMIT may be the cap's,
    nor `row_cap`, which also marks a clamped one (M161: the logic lint refused for the cap's LIMIT).
    """
    existing = ast.args.get("limit")
    wrote = existing is not None and not _states_no_bound(existing, engine)
    if wrote:
        count = _written_count(existing)
        if count is None:
            # Replacing a bound we cannot read changes the answer: a top-5 WITH TIES became a
            # thousand rows, a percentage became a fixed count (M162). Keeping it uncapped is no
            # better -- ties and percentages are unbounded, and the adapters fetch every row. So
            # the statement states its bound as a count, which the cap can then be checked against.
            #
            # The share is counted in rows, not read off CUME_DIST: CUME_DIST gives a whole peer
            # group its last row's share, so ten tied rows filtered at 50% kept none (Codex, #156).
            # CEIL is Oracle's rounding of FETCH ... PERCENT, and it never empties a non-empty
            # result, where DuckDB's own `LIMIT 10%` of 7 rows returns none. Multiplied before
            # divided: in DuckDB's doubles `7 / 100.0 * 100` rounds up to 8.
            return Refusal(
                code=RefusalCode.UNREADABLE_LIMIT,
                message=(f"State the row limit as a plain number of rows, at most {max_rows:,}: "
                         "`LIMIT n`, or `FETCH FIRST n ROWS ONLY`. A limit given as a percentage, "
                         "WITH TIES, or an expression cannot be checked against this engine's "
                         f"{max_rows:,}-row bound. To keep ties, rank in a subquery and filter on "
                         "`RANK() OVER (ORDER BY ...) <= n`. For a share of the rows, number "
                         "them in a subquery with `ROW_NUMBER() OVER (ORDER BY ...) AS rn` and "
                         "`COUNT(*) OVER () AS total`, and filter on "
                         "`rn <= CEIL(total * p / 100.0)`; use RANK() in place of ROW_NUMBER() to "
                         "keep ties as well."),
            )
        if count <= max_rows:
            mark(ast, WROTE_LIMIT, True)
            return ast
    capped = ast.limit(max_rows)
    mark(capped, ROW_CAP, max_rows)
    mark(capped, WROTE_LIMIT, wrote)
    return capped


def _first_key_writes_null_order(ast: exp.Expression, sql: str, dialect: str) -> bool:
    """Is the root's first sort key followed, in the text, by NULLS FIRST or NULLS LAST?

    sqlglot records every key's null order, written or the dialect's default, and keeps no mark of
    which; the logic lint leaves a written one alone (M161). So the text decides, at the key's own
    position: a NULLS clause in a window or a subquery says nothing about the root's top-N. Only a
    column key is read, because only a column key is linted."""
    order = ast.args.get("order")
    if order is None or not order.expressions:
        return False
    key = order.expressions[0].this
    ident = key.this if isinstance(key, exp.Column) else None
    try:
        tokens = sqlglot.tokenize(sql, read=dialect)
    except Exception:
        return False
    place = placed(ident, {(token.start, token.end): token.text for token in tokens})
    if place is None:
        return False  # no place, or none of a token of the text spelling the key
    end = place[1]
    words = [t.text.upper() for t in tokens if t.start > end][:3]
    if words[:1] in (["ASC"], ["DESC"]):
        words = words[1:]
    return words[:2] in (["NULLS", "FIRST"], ["NULLS", "LAST"])


def _states_no_bound(limit: exp.Expression, engine: str) -> bool:
    """`LIMIT NULL` means no bound, and so does a negative number in SQLite, so the cap applies exactly
    as if no LIMIT were written. On main (`70188c4`, before #156) SQLite's `LIMIT -1` was kept as
    written and ran uncapped (the ui lane's review of #156). Only a negative PLAIN NUMBER: `-(-5)` is
    five rows and `-0` none, so anything else under the minus is left to `_written_count`, which
    refuses it. Keyed on the engine that runs the statement, like the rest of this module; elsewhere
    a negative LIMIT is an error, and it is refused there too. `LIMIT ALL` means no bound as well:
    sqlglot 30.12 parsed it as no limit, and 30.29 keeps it as the keyword, a `Var`, where the dialect
    reads it as one (Postgres, DuckDB); a quoted `"all"` is a column, and refused (M228)."""
    if isinstance(limit, exp.Fetch):
        return False
    if isinstance(limit.expression, exp.Null):
        return True
    if isinstance(limit.expression, exp.Var) and limit.expression.name.upper() == "ALL":
        return True
    minus = limit.expression
    if not isinstance(minus, exp.Neg) or engine.lower() != "sqlite":
        return False
    number = minus.this
    if not isinstance(number, exp.Literal) or number.is_string:
        return False
    try:
        return int(number.name) > 0
    except ValueError:
        return False


def _written_count(limit: exp.Expression) -> int | None:
    """The number of rows a LIMIT or FETCH clause states, or None where it states no plain count.

    sqlglot keeps LIMIT's count in `expression` and FETCH's in `count`. Reading only the first, an
    Oracle `FETCH FIRST 5 ROWS ONLY` counted as unreadable and ran as the 1,000-row cap (M162). A
    percentage or WITH TIES is not a row count: DuckDB's `LIMIT 10%` read as ten rows and ran
    uncapped. `FETCH FIRST ROW ONLY` states no count, and means one row."""
    options = limit.args.get("limit_options")
    if options is not None and (options.args.get("percent") or options.args.get("with_ties")):
        return None
    node = limit.args.get("count") if isinstance(limit, exp.Fetch) else limit.expression
    if node is None:
        return 1 if isinstance(limit, exp.Fetch) else None
    if not isinstance(node, exp.Literal) or node.is_string:
        return None
    try:
        return int(node.name)
    except ValueError:
        return None

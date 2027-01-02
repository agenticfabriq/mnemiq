from __future__ import annotations

import re
from collections import Counter

import sqlglot
from sqlglot import exp
from sqlglot.dialects.dialect import Dialect
from sqlglot.tokens import TokenType

from mnemiq.sql.functions import (
    FunctionInventory,
    Unanswered,
    UnreadableCalls,
    UnrenderedForOracle,
    as_oracle_receives,
    call_spellings,
    called_names,
    oracle_called_part,
    qualified_call,
    qualified_call_nodes,
    split_qualified,
)
from mnemiq.sql.identifiers import (column_as_stored, column_index, columns_read, columns_read_in, engine_name,
                                    name_not_known, postgres_server_answer, reads_column_names, reference_name,
                                    resolve, resolve_exactly, resolve_identifier, resolve_stored, rules_for)
from mnemiq.sql.marks import is_marked, mark, marked, parse_one
from mnemiq.sql.qualify import engine_key, engine_parts, object_key, stored_key, stored_parts
from mnemiq.sql.scope import (
    AMBIGUOUS_SOURCE,
    GENERATED_NAME,
    INVISIBLE_SOURCE,
    NO_ONE_TABLE,
    NOT_IN_THE_NEAREST,
    UNTOLD_OUTPUT,
    TWO_READINGS,
    UNBOUND_SOURCE,
    KnownColumns,
    OracleBinding,
    base_tables,
    bound_tables,
    candidate_tables,
    column_tables,
    fields_as_members,
    insert_columns,
    insert_target,
    oracle_bindings,
    insert_clause_columns,
    insert_clause_query,
    unbound_qualifiers,
    write_clause_tables,
    write_from_items,
)
from mnemiq.sql.verdict import Refusal, RefusalCode


def check_unmodelled_source(ast: exp.Expression) -> Refusal | None:
    """Refuse a statement that reads through a source this engine does not model (M65).

    `check_access` walks `base_tables`, and `SELECT x FROM LATERAL (VALUES ((SELECT max(store_id)
    FROM customer))) AS lv(x)` gives it `[]` while scope resolution reports success -- so the
    decider APPROVED a read of `customer` with `customer` absent from `visible`, measured on DuckDB
    and Postgres. An empty list is a normal answer, and nothing downstream can tell "read nothing"
    from "could not see what was read". `views.unrecognised_source` is the whitelist built for
    this, and it was applied to view bodies and to the audit record but not to the statement the
    decider approves. Same rule, one level out: what the engine cannot model, it does not approve.
    """
    from mnemiq.sql.views import ALIASED_JOIN, unrecognised_source, unsupported_join

    join = unsupported_join(ast)
    shape = join or unrecognised_source(ast)
    if shape is None:
        return None
    if join is not None:
        return Refusal(
            code=RefusalCode.UNMODELLED_SOURCE,
            message=(f"A {shape} is not supported. Write the join without the parentheses"
                     + (" and the alias" if shape == ALIASED_JOIN else "")
                     + ", qualifying each column with its own table's alias."),
            subject=shape,
        )
    return Refusal(
        code=RefusalCode.UNMODELLED_SOURCE,
        message=(
            f"The query reads through a {shape.lower()} rather than a named table or a subquery "
            "over one, so this engine cannot tell which tables it reads. Write it with tables, "
            "joins and subqueries instead."
        ),
        subject=shape.lower(),
    )


def _query_in_insert_clause(ast: exp.Expression) -> str | None:
    """The clause of an INSERT that holds a query in its VALUES list or its ON CONFLICT, or None."""
    if not isinstance(ast, exp.Insert):
        return None
    if isinstance(ast.expression, exp.Values) and ast.expression.find(exp.Query) is not None:
        return "VALUES list"
    conflict = ast.args.get("conflict")
    if conflict is not None and conflict.find(exp.Query) is not None:
        return "ON CONFLICT clause"
    return None


def _pseudo_column(ast: exp.Expression, dialect: str | None) -> Refusal | None:
    """Every reference on Oracle to an unquoted ROWNUM, or to a name Oracle reads as ROWID (M163).

    Read before the column checks, not inside them, because those exempt three places where a
    name is not looked up -- a select alias, a qualifier naming a CTE or subquery, a statement
    with no base table -- and Oracle reads the pseudo-column in each. Measured on Oracle 23, all
    approved before this: `SELECT s.ROWID FROM (SELECT id FROM claim) s` and its CTE form ran and
    returned row addresses, and `s.ROWNUM` and `SELECT id AS rownum FROM claim WHERE rownum <= 5`
    were left for Oracle to reject (ORA-03050, ORA-00923), with the source's error where this
    advice belongs (Codex's review of #161).

    Which spellings, also measured: Oracle folds an unquoted name to upper case and keeps a quoted
    one as written, and reads ROWID wherever the name comes out as ROWID -- `"ROWID"` returns row
    addresses too, and no table can have that column (ORA-03050). ROWNUM it reads unquoted only:
    quoted, `"ROWNUM"` is an ordinary name a table may have, decided below like any other.

    A field too, by the same names (M165). `c.payload."ROWID"` reaches here as a field of
    `payload`, and Oracle reads that field as ROWID under the bound the row cap writes: measured on
    23, `SELECT c.payload."ROWID" FROM claim c` returns the key's value, and the row addresses
    with `FETCH FIRST n ROWS ONLY`. With an alias, or a deeper path, it returns the key. Those
    are refused all the same, so that one rule covers every spelling: telling which ones Oracle
    reads as ROWID would mean modelling how it names the columns of its FETCH FIRST rewrite.
    `JSON_VALUE` reads the key under the bound, so the refusal says to use it.
    """
    if (dialect or "").lower() != "oracle":
        return None
    for node in ast.find_all(exp.Column, exp.Dot):
        identifier = node.this if isinstance(node, exp.Column) else node.expression
        if not isinstance(identifier, exp.Identifier):
            continue
        folded = resolve(identifier.name, quoted=bool(identifier.quoted), dialect="oracle")
        if folded == "ROWID" or (folded == "ROWNUM" and not identifier.quoted):
            if isinstance(node, exp.Dot):
                return _pseudo_field_refusal(node, folded)
            return _pseudo_column_refusal(node.name)
    return None


def _pseudo_field_refusal(field: exp.Dot, pseudo: str) -> Refusal:
    """A field named as a pseudo-column, refused saying to read it with JSON_VALUE (M165)."""
    name = field.expression.name
    # The path the statement read, which may go on past the name: `c.payload.a.rowid.b` is `b`.
    while isinstance(field.parent, exp.Dot) and field.parent.this is field:
        field = field.parent
    path, node = [], field
    while isinstance(node, exp.Dot) and isinstance(node.expression, exp.Identifier):
        path.insert(0, node.expression.name)
        node = node.this
    read = "JSON_VALUE on the column, with a path naming the field"
    # A path is written out only for a column behind an alias, the one form Oracle reads a field
    # through, only with plain names, which need no quoting in the path, and only where the path
    # ends: an array step after it (`x[0]`) is not one this writes.
    if (isinstance(node, exp.Column) and node.table and not node.args.get("db")
            and not isinstance(field.parent, exp.Bracket)
            and all(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", step) for step in path)):
        read = f"JSON_VALUE({node.sql(dialect='oracle')}, '$.{'.'.join(path)}')"
    return Refusal(
        code=RefusalCode.UNKNOWN_COLUMN,
        message=(f"{name!r} names a field here, and Oracle can read that name as its {pseudo} "
                 f"pseudo-column instead. Read the field with {read}."),
        subject=name,
    )


def _pseudo_column_refusal(name: str) -> Refusal:
    """ROWNUM or ROWID refused saying what to write instead, not as a column the table lacks."""
    if name.lower() == "rownum":
        # Refused, not admitted. ROWNUM is numbered before the ORDER BY of its own block, so
        # `WHERE ROWNUM <= 5 ORDER BY x` sorts five arbitrary rows, and `ROWNUM > 5` is always
        # empty -- both ran and answered wrong once it was admitted (the ui lane, measured on
        # Oracle 23). FETCH FIRST is the one bound that is right in either place, and the row cap
        # reads it (M162). NULLS LAST, on the FIRST key, because Oracle puts NULLs first on a
        # descending key and the logic lint refuses that on a written limit, reading the first
        # key only (M161): one repair, not two.
        return Refusal(
            code=RefusalCode.UNKNOWN_COLUMN,
            message=("ROWNUM is numbered before the ORDER BY of its own query block, so what it "
                     "returns depends on where it is written, and it cannot be checked against "
                     "the row bound. For the first n rows in an order, write ORDER BY with "
                     "NULLS LAST on the first sort key, then FETCH FIRST n ROWS ONLY."),
            subject=name,
        )
    # Not admitted either: a physical row address is not data an answer reports, and Oracle
    # cannot read it through the view an access policy puts over a table (ORA-01446, measured),
    # so admitting it would fail every governed statement that names it.
    return Refusal(
        code=RefusalCode.UNKNOWN_COLUMN,
        message=("ROWID is a row's physical address, not data an answer reports, and it "
                 "cannot be read through an access policy. Leave it out."),
        subject=name,
    )


def _unknown_column(name: str, read: str | None = None) -> Refusal:
    """No table has the column: `name` as written, or, where the engine reads it as another name (`read`), that one."""
    if read is not None:
        return Refusal(
            code=RefusalCode.UNKNOWN_COLUMN,
            message=(f"{name} is read here as {read!r}, and no table in this query has a column {read!r}. Use only "
                     "the columns listed on the schema cards."),
            subject=name,
        )
    return Refusal(
        code=RefusalCode.UNKNOWN_COLUMN,
        message=(
            f"No table in this query has a column {name!r}. "
            "Use only the columns listed on the schema cards."
        ),
        subject=name,
    )


# The clauses of its own SELECT in which each engine reads a select alias, as a bare item
# (`ORDER BY x`, `GROUP BY x`) and inside an expression (`ORDER BY x + 0`, `WHERE x = 1`),
# measured on DuckDB and SQLite (M164's fix: DuckDB reads one in a later projection, in WHERE,
# GROUP BY, HAVING, QUALIFY, ORDER BY and inside a window's ORDER BY or PARTITION BY, not in
# a JOIN's ON, and inside an expression everywhere but GROUP BY, where it fails to bind; SQLite
# in WHERE, GROUP BY, HAVING, ORDER BY and an ON, bare and inside an expression alike, not in
# a projection or a window), on Oracle 23 for a bare ORDER BY item (the register's measurement;
# GROUP BY and HAVING there not measured, so not admitted), and as documented for Postgres
# (GROUP BY and ORDER BY, where an output name is read as a bare item alone and inside an
# expression as an input column: `ORDER BY xmin + 0` reads the system column, the review gate)
# and MySQL (GROUP BY, HAVING and ORDER BY; inside an expression not measured, so not
# admitted). An engine not listed reads a bare alias in ORDER BY alone, which every engine
# does: fail-closed, since an alias admitted where the engine reads a column, a pseudo-column
# or a function instead is M164's leak, and an alias refused where the engine would read it
# costs a retry. Where a column and an alias share the name the engine reads the column
# (measured on both), which is checked by its name.
_ALIAS_BARE: dict[str | None, frozenset[str]] = {
    "duckdb": frozenset({"select", "where", "group", "having", "order", "qualify", "window", "distinct"}),
    "sqlite": frozenset({"where", "group", "having", "order", "join"}),
    "postgres": frozenset({"group", "order", "distinct"}),  # DISTINCT ON reads a bare alias as ORDER BY does, measured on Postgres 16 (Codex's fifth review of #177)
    "postgresql": frozenset({"group", "order", "distinct"}),
    "mysql": frozenset({"group", "having", "order"}),
    "oracle": frozenset({"order"}),
    None: frozenset({"order"}),
}
_ALIAS_IN_EXPRESSION: dict[str | None, frozenset[str]] = {
    "duckdb": frozenset({"select", "where", "having", "order", "qualify", "window"}),
    "sqlite": frozenset({"where", "group", "having", "order", "join"}),
    None: frozenset(),
}


def _is_distinct_on(node: exp.Expression | None) -> bool:
    """A SELECT's own `DISTINCT ON (...)`: sqlglot wraps an aggregate's DISTINCT in the same node
    (`count(DISTINCT x)`), which is part of its clause's expression (the review gate on the
    fourth commit of #177, where every alias inside one was read as a DISTINCT ON item and
    `HAVING count(DISTINCT x) > 0` refused on SQLite, which runs it)."""
    return isinstance(node, exp.Distinct) and isinstance(node.parent, exp.Select) and node.args.get("on") is not None


# The engines measured reading redundant parentheses around a bare item through: an engine not
# listed keeps them an expression, fail-closed, as the table above admits nothing unmeasured
# (the review gate on the sixth commit: Oracle reads `ORDER BY ((alias))` as the bare item, measured on Oracle 23 (its one clause with an alias)).
_READS_THROUGH_PARENTHESES = frozenset({"duckdb", "postgres", "postgresql", "mysql", "sqlite", "oracle"})


def _is_wrapper(node: exp.Expression, dialect: str | None) -> bool:
    """Parentheses around a bare item that the engine reads through: a grouping set's, a
    DISTINCT ON list's, a one-item set among them (`GROUPING SETS ((x), ())` parses `(x)` as a
    Paren), structure on every engine; and, on the engines measured (`_READS_THROUGH_PARENTHESES`),
    redundant ones around a GROUP BY, ROLLUP, CUBE, GROUPING SETS, DISTINCT ON or ORDER BY item
    to any depth: `GROUP BY ((secret))` reads the alias as `GROUP BY secret` does on DuckDB, Postgres, MySQL, SQLite and Oracle 23,
    measured, where the parentheses made the item an expression and the table refused it
    (Codex's fourth review of #177). A list in GROUP BY (`GROUP BY (secret, id)`) is its items on
    DuckDB and Postgres and an error on MySQL and SQLite, measured; in ORDER BY it is a row
    constructor, an expression, which Postgres reads as input columns (measured: no alias
    bound), so it stays one there. Parentheses beside anything else (`(secret) + 0`) are an
    expression still."""
    if not isinstance(node, (exp.Tuple, exp.Paren)):
        return False
    parent = node.parent
    if isinstance(parent, (exp.Rollup, exp.Cube, exp.GroupingSets)) or _is_distinct_on(parent):
        return True
    if (dialect or "").lower() not in _READS_THROUGH_PARENTHESES:
        return False
    if isinstance(parent, exp.Group):
        return True
    if isinstance(node, exp.Tuple):
        # A list is structure directly under its clause alone: wrapped in parentheses it is a row
        # constructor, an expression, and the parentheses above it do not make it bare (Codex's
        # fifth review of #177: `ORDER BY ((ctid, id))` inherited the outer parentheses' bare
        # reading through the recursion, where Postgres reads the system column inside the row).
        return False
    if isinstance(parent, exp.Ordered):
        return True
    return _is_wrapper(parent, dialect)


def _windowed(node: exp.Expression) -> bool:
    """Whether an aggregate (a Func or a WITHIN GROUP, or the FILTER over one) is a window
    function's, whose FILTER predicate and ORDER BY DuckDB binds an output alias in, measured
    (`count(*) FILTER (WHERE secret = 1) OVER ()`, `string_agg(id ORDER BY secret) OVER ()`),
    where a plain aggregate's bind none (Codex's fourth review of #177); Postgres binds none in
    either, and its table admits no `window`."""
    if isinstance(node.parent, exp.Filter):
        node = node.parent
    return isinstance(node.parent, exp.Window)


def _clause_of(column: exp.Column, dialect: str | None) -> tuple[str, bool]:
    """The clause of its own SELECT a column sits in, and whether it is the whole item there:
    `where`, `group`, `having`, `order`, `qualify`, `join` (an ON), `window` (an OVER's own
    ORDER BY or PARTITION BY, whatever clause holds it, and a window function's own FILTER
    predicate and ORDER BY, which DuckDB binds an alias in, measured: Codex's fourth review of
    #177), `aggregate` (a plain aggregate's own ORDER
    BY or FILTER predicate, which bind to source columns alone: DuckDB rejects an alias there,
    measured, and with a hidden column of the alias's name read it, Codex's first and third
    reviews of #177), `limit` (a
    LIMIT or OFFSET, where no engine measured reads an alias), or `select`, the projection
    list, or `distinct` (the SELECT's own DISTINCT ON item, `_is_distinct_on`: DuckDB reads a
    bare alias there and the source column inside an expression, measured, where `DISTINCT ON
    (secret + 0)` beside an alias `secret` deduplicated on the hidden column and was admitted
    as the projection list's expression, Codex's second review of #177; an aggregate's own
    DISTINCT is its clause's expression); a set operation's ORDER BY is `order`,
    sqlglot holding it under the operation. A ROLLUP, CUBE or GROUPING SETS wrapper, a
    grouping set's parentheses and a DISTINCT ON list's are structure, not an expression:
    `GROUP BY ROLLUP(x)` is a bare item (the same review, where the wrapper made it an
    expression and DuckDB's table refused it). Redundant parentheses around a bare item are
    structure on the engines measured alone (`_is_wrapper`, `_READS_THROUGH_PARENTHESES`):
    `GROUP BY ((x))` is a bare item there (the fourth) and an expression on any other engine,
    fail-closed. Where an alias and a source column
    share a name the engine reads the column first everywhere but a bare ORDER BY item (and
    HAVING on DuckDB), measured, which the resolver binds under the complete schema and the
    grant alone cannot see: the register's residual, recorded at #167."""
    clause, node, bare = None, column.parent, True
    while node is not None and not isinstance(node, (exp.Select, exp.SetOperation)):
        if isinstance(node, (exp.Window, exp.WindowSpec)):
            return "window", bare
        if isinstance(node, exp.Order) and isinstance(node.parent, (exp.Func, exp.WithinGroup)):
            # WITHIN GROUP (ORDER BY ...) is no Func to sqlglot (the gate on the second commit),
            # and under OVER it is not measured on DuckDB, so it stays the aggregate's, fail-closed
            # (the gate on the sixth commit); a Func's own ORDER BY under OVER is the window's.
            windowed = isinstance(node.parent, exp.Func) and _windowed(node.parent)
            return ("window" if windowed else "aggregate"), False
        if isinstance(node, exp.Where) and isinstance(node.parent, exp.Filter):
            # An aggregate's FILTER (WHERE ...) binds to source columns alone, as its ORDER BY
            # does: read as the SELECT's WHERE, where DuckDB admits an alias, `count(*) FILTER
            # (WHERE secret = 1)` beside an alias `secret` counted the hidden column's rows, and
            # DuckDB rejects the alias there with no such column (Codex's third review of #177).
            # A window function's FILTER is the window's, where DuckDB binds the alias (the fourth).
            return ("window" if _windowed(node.parent) else "aggregate"), False
        if isinstance(node, (exp.Limit, exp.Offset)):
            return "limit", False
        kind = next((name for cls, name in ((exp.Where, "where"), (exp.Group, "group"), (exp.Having, "having"),
                                            (exp.Order, "order"), (exp.Qualify, "qualify"), (exp.Join, "join"))
                     if isinstance(node, cls)), None)
        if kind is None and _is_distinct_on(node):
            kind = "distinct"  # the SELECT's own DISTINCT ON, not an aggregate's DISTINCT (`count(DISTINCT x)`), the same node to sqlglot (the gate)
        if kind is not None:
            if clause is None:
                clause = kind
        elif _is_wrapper(node, dialect):
            pass  # parentheses the engine reads through: a grouping set's, a DISTINCT ON list's, redundant ones around a bare item
        elif not isinstance(node, (exp.Ordered, exp.Alias, exp.Rollup, exp.Cube, exp.GroupingSets)):
            bare = False  # the column sits inside an expression of the clause
        node = node.parent
    if clause in ("where", "having", "qualify", "join"):
        bare = True  # a predicate: an output name there is always inside an expression
    return clause or "select", bare


def not_read_as_written(table: exp.Table, held, dialect: str | None,
                        registry: dict[str, str] | None = None) -> Refusal | None:
    """The repair for a reference whose written name is not the held name the engine reads it as
    (M223), where `held`, the names the caller may use here, has either; None where it is read as
    written and held, or where neither is held, which the caller's own check refuses.

    Every check after the grant looks a table up by the name as written, so a reference is decided
    only where that is the name the engine reads. Measured before this, on Oracle: with a quoted
    `sales` granted beside an ungranted SALES, `SELECT ID FROM sales` was approved and Oracle
    returned SALES's rows. A held name the engine reads under another spelling (`CLAIM` for a
    listed `claim`) is the same repair, not an unauthorized table. The words name only what was
    written and names the caller holds, so they say nothing about whether an ungranted table
    exists.

    Matched part by part, never by the parts joined (M226): a held table stored as `aux.secret`
    and the reference `aux.secret`, table `secret` in schema `aux`, join to one key, and the
    engine reads them as two tables. `registry` says how a held key splits (`qualify.key_parts`);
    None is a single source.
    """
    name, read = object_key(table), engine_parts(table, dialect)
    if name in held and read == stored_parts(name, registry, dialect):
        return None
    written = ".".join(table.args[arg].sql(dialect=dialect)
                       for arg in ("catalog", "db", "this") if table.args.get(arg) is not None)
    listed = [key for key in held if read is not None and stored_parts(key, registry, dialect) == read]
    if len(listed) == 1:
        return Refusal(
            code=RefusalCode.UNKNOWN_TABLE,
            message=f"{written} names the table listed as {listed[0]!r}. {_write_as_listed(listed[0], dialect)}",
            subject=listed[0],
        )
    if name in held:
        return Refusal(
            code=RefusalCode.UNKNOWN_TABLE,
            message=(f"{written} is read here as another name than the table listed as {name!r}. "
                     f"{_write_as_listed(name, dialect)}"),
            subject=name,
        )
    return None


def _unmeasured_name(ast: exp.Expression, dialect: str | None) -> Refusal | None:
    """A table or a CTE named unquoted with a character whose fold on the engine was never
    measured (`identifiers.resolve_exactly`), refused saying to quote it (M223).

    Which CTE a reference binds to is read by the shared rules, which keep such a character: with
    `WITH "ᾀ" AS (...) SELECT ... FROM ᾀ` both read as `ᾀ`, the reference was taken for the CTE and
    left unchecked, where Oracle folds the unquoted `ᾀ` to one letter of its own and reads a table
    of that name (Codex's review of the M223 branch); unquoted in the CTE and quoted in the
    reference, the same the other way. Quoted, a name reads as written on every engine.

    On PostgreSQL every character past ASCII is such a character unless the server is known to fold ASCII alone
    (`identifiers.read_names_as_the_server`): a server whose encoding takes one byte per character folds it by its
    locale, so with `"Ärea"` granted an unquoted `ÄREA` reads the column `ärea` on a LATIN1 database. Where the server
    was asked and did not answer, nothing about the statement is wrong: that is refused as the source not answering
    (`source_not_answering`), which no rewording mends."""
    for node in ast.find_all(exp.Table, exp.CTE):
        if isinstance(node, exp.Table):
            parts = [node.args.get(arg) for arg in ("catalog", "db", "this")]
        else:
            alias = node.args.get("alias")
            parts = [alias.this if isinstance(alias, exp.TableAlias) else None]
        for part in parts:
            if isinstance(part, exp.Identifier) and resolve_exactly(
                    part.name, quoted=bool(part.quoted), dialect=dialect) is None:
                return _not_known(part, dialect, RefusalCode.UNKNOWN_TABLE, "Write the name quoted, as it is stored.")
    # Every other name the same way: an alias, a qualifier, a column's or an output's name, a collation's. Each is
    # matched to a source, a column or a collation by how the engine reads it, and a match that approves needs the
    # engine's own reading, which these characters do not have unquoted.
    part = name_not_known(ast, dialect)
    if part is not None:
        return _not_known(part, dialect, RefusalCode.UNKNOWN_COLUMN, "Write the name quoted.")
    return None


def _not_known(part: exp.Identifier, dialect: str | None, code: RefusalCode, repair: str) -> Refusal:
    """The refusal of `part`, a name whose unquoted reading is not known (`_unmeasured_name`): saying to quote it, and on
    PostgreSQL why; or, where the PostgreSQL server was asked how it folds a name and did not answer, the source not
    answering."""
    postgres = (dialect or "").lower() in ("postgres", "postgresql")
    answer = postgres_server_answer() if postgres else None
    if answer is not None and answer.fault is not None:
        return source_not_answering("how it folds an unquoted name", answer.fault)
    why = ""
    if answer is not None:
        said = ("as this database's does" if answer.ascii_only is False
                else "and this database's encoding is not known here")
        why = (" PostgreSQL folds an unquoted name's characters past ASCII by the database's locale where its "
               f"encoding takes one byte per character, {said}.")
    return Refusal(code=code, message=f"How {part.sql(dialect=dialect)} reads unquoted here is not known.{why} {repair}",
                   subject=part.name)


def _what_each_place_sees(dialect: str | None) -> str:
    """What this engine reads each place of a FROM as seeing, checked for the engine that runs the
    statement (`scope._sight`), for the refusal of a name read where a table of that FROM cannot be
    seen. An ON is read as seeing the tables since the last comma on every engine, which is narrower
    than DuckDB's own reading."""
    engine = (dialect or "").lower()
    if engine == "duckdb":
        return ("Checked for DuckDB, a join's ON is read as seeing only the tables joined up to it since the "
                "last comma, a LATERAL or a subquery in a FROM only the tables before it, and a SEMI or ANTI "
                "join's right side only in that join's own ON.")
    named = engine_name(engine)
    lateral = "a LATERAL or an APPLY" if engine == "oracle" else "a LATERAL"
    return (f"Checked for {named}, a join's ON is read as seeing only the tables joined up to it since the "
            f"last comma, {lateral} only the tables before it, and a subquery in a FROM that is not "
            "LATERAL none of them.")
def _unreadable_on_oracle(ast: exp.Expression) -> Refusal | None:
    """On Oracle, as it receives the statement: a name holding a double quote, which Oracle refuses in every name
    (ORA-25716, measured on Oracle Free 23). A name with a character whose fold on Oracle is not measured is refused
    for every engine by `_unmeasured_name`, each table, alias, column and call part alike."""
    for node in ast.find_all(exp.Identifier):
        source = isinstance(node.parent, exp.Table) or (isinstance(node.parent, exp.TableAlias)
                                                        and node.parent.this is node)
        code = RefusalCode.UNKNOWN_TABLE if source else RefusalCode.UNKNOWN_COLUMN
        if '"' in node.name:
            return Refusal(code=code, message=(f"{node.sql(dialect='oracle')} holds a double quote, which no name on "
                                               "Oracle can hold. Write the name without one."),
                           subject=node.name)
    return None


def _as_listed(key: str, dialect: str | None) -> str | None:
    """`key` written so the engine reads it as that name, bare where that reads back, else quoted;
    None where neither does, or where the key holds a dot, whose parts the key does not mark
    (Codex's second review of the M223 branch). Each spelling is parsed back and kept only where it
    names the key as written and as read, so `Sales Data` is quoted."""
    if "." in key:
        return None
    for quoted in (False, True):
        spelled = exp.to_identifier(key, quoted=quoted).sql(dialect=dialect)
        try:
            table = parse_one(f"SELECT 1 FROM {spelled}", read=dialect).find(exp.Table)
        except sqlglot.errors.ParseError:
            continue
        if (table is not None and object_key(table) == key
                and engine_key(table, dialect) == stored_key(key, dialect)):
            return spelled
    return None


def _write_as_listed(key: str, dialect: str | None) -> str:
    spelled = _as_listed(key, dialect)
    return f"Write it as listed: {spelled}." if spelled is not None else "Write it as it is listed."


def check_access(ast: exp.Expression, visible: dict[str, set[str]],
                 dialect: str | None = None,
                 columns: dict[str, set[str]] | None = None,
                 registry: dict[str, str] | None = None, *,
                 as_received: bool = False) -> Refusal | None:
    """Re-check every table and column the query touches against what the identity may see.

    On Oracle, the checks run on the statement as Oracle receives it: `ast` itself where `as_received` says it is that
    statement (the decider decides the statement Oracle is sent), else its rendering for Oracle read back by Oracle's
    parser (`_as_oracle_receives`), which must read no table or column the statement as written does not. There every
    name of a SELECT is bound as Oracle binds it (`oracle_bindings`), a statement with no table included, and the grant
    is checked on the column it binds to.

    `columns` is the schema the resolver binds a derived table's star through (M181): the grant's
    and the policy's columns together, from `known_columns`, so a column hidden from this
    identity still binds to the table that has it and is refused as unknown there; without it,
    the grant's alone.

    `dialect` is the ENGINE that will run this, not the one it was parsed as. Identifier folding differs between them -- Oracle folds unquoted names up, the rest fold them down, and quoting is significant in Postgres and Oracle but not DuckDB -- so a resolver keyed on the wrong one answers for the wrong engine. Threading it to SOME call sites and not others is worse than either: `check_access` said a name was a CTE while the audit list said it was a base read, in the same statement.

    Retrieval scoping (the semantic store) means the model was never *shown* a forbidden
    table. It can still *name* one -- `users`, `employees`, `salaries` are in every schema it
    was trained on. This is the lock that makes naming it useless.
    """
    if as_received and (dialect or "").lower() == "oracle":
        return _schema_type(ast) or _check_access(ast, visible, dialect, columns, registry, received=True)
    return _check_access(ast, visible, dialect, columns, registry, received=False)


def _table_refusal(table: exp.Table, visible: dict[str, set[str]], dialect: str | None,
                   registry: dict[str, str] | None) -> Refusal | None:
    """A table the statement reads held to the grant (`visible`), as the engine (`dialect`) reads its name: refused
    where it is not the held name the engine reads (`not_read_as_written`), or where the grant does not hold it."""
    misread = not_read_as_written(table, visible, dialect, registry)
    if misread is not None:
        return misread
    name = object_key(table)
    if name not in visible:
        return Refusal(
            code=RefusalCode.UNAUTHORIZED_TABLE,
            message=f"You may not query {name!r}. Answer using only the tables provided.",
            subject=name,
        )
    return None


def table_held(table: exp.Table, visible: dict[str, set[str]], dialect: str | None,
               registry: dict[str, str] | None = None) -> bool:
    """Whether the grant (`visible`) holds `table` as the engine (`dialect`) reads its name: the table check
    (`_table_refusal`) refuses nothing about it."""
    return _table_refusal(table, visible, dialect, registry) is None


def check_tables(ast: exp.Expression, visible: dict[str, set[str]], dialect: str | None,
                 registry: dict[str, str] | None = None) -> Refusal | None:
    """The refusal of the first table `ast` reads (`base_tables`) that `check_access` refuses for its name
    (`_table_refusal`), before any column or call is read; None where the grant holds each. For a refusal that would
    otherwise come before `check_access`, so a table the caller may not read is still the refusal it gets."""
    for table in base_tables(ast, dialect):
        refused = _table_refusal(table, visible, dialect, registry)
        if refused is not None:
            return refused
    return None


def _check_access(ast: exp.Expression, visible: dict[str, set[str]], dialect: str | None,
                  columns: dict[str, set[str]] | None, registry: dict[str, str] | None, *,
                  received: bool) -> Refusal | None:
    """`check_access`; `received` where `ast` is the statement as Oracle receives it, read in Oracle's scopes."""
    oracle = (dialect or "").lower() == "oracle"
    as_received = oracle and received
    # tables, and the aliases that stand for them. `base_tables` -- not `find_all` minus a flat
    # set of CTE names -- because a reference inside a CTE body naming that same CTE reads the
    # base table, and skipping it let an ungranted table through (M31).
    unmeasured = _unmeasured_name(ast, dialect) or (_unreadable_on_oracle(ast) if as_received else None)
    if unmeasured is not None:
        return unmeasured
    alias_to_table: dict[str, str] = {}
    named: set[int] = set()
    resolved = column_tables(ast, dialect, columns if columns is not None else visible, named=named)
    for table in base_tables(ast, dialect):
        refused = _table_refusal(table, visible, dialect, registry)
        if refused is not None:
            return refused
        alias_to_table[table.alias_or_name] = object_key(table)

    pseudo = _pseudo_column(ast, dialect)
    if pseudo is not None:
        return pseudo

    if resolved is None and ast.find(exp.Select) is not None:
        return _unreadable_scopes_refusal(ast)

    if not alias_to_table and not as_received:
        # A query over CTEs alone, or over no table; their sources were checked above. On Oracle its names are read
        # all the same, as Oracle receives them: such a query runs what a name names.
        return _as_oracle_receives(ast, visible, columns, registry) if oracle else None

    # Names are compared as the engine reads them (`identifiers.columns_read`, the shared binding's reading too, M170):
    # a reference's name as the engine resolves it, an unquoted one folded and a quoted one as written, against the
    # stored names as the engine reads them. DuckDB and SQLite keep a name's case without telling names apart by it, so
    # `SECRET` and a stored `Secret` are one column, and both sides fold. Where quoting keeps case (PostgreSQL, Oracle)
    # the stored side never folds, so a column created with quotes stays another column than an unquoted spelling of it
    # (the review gate's case, `"Amount"` beside `amount`): on PostgreSQL an unquoted `Ssn` is the column ssn, granted
    # or not, never the column `"Ssn"`; compared as typed, it met a granted `"Ssn"` while PostgreSQL read its ungranted
    # twin ssn, in the same table or another source of the FROM. On an engine whose rules this package does not hold,
    # as typed on both sides, as before. One exception, in the HIDDEN direction alone: a USING key is also read as the
    # engine folds it, against the hidden names folded the same way (below), since with the complete schema the key
    # carries no positive check and a spelling the engine folds onto a hidden name passed as typed; that refuses more,
    # never less. On Oracle a key's grant side stays as typed.
    folds = not rules_for(dialect).quoting_preserves_case
    measured = reads_column_names(dialect)

    def as_engine(names) -> set[str]:
        return {resolve_stored(n, dialect) for n in names} | set(names) if folds else set(names)

    def written(identifier: exp.Expression | None, text: str, *, fold_oracle: bool = True) -> str:
        if measured and (fold_oracle or not oracle) and isinstance(identifier, exp.Identifier):
            return resolve_identifier(identifier, dialect) or text
        return text

    # Every column is held to the table it binds to (`column_tables`, `write_clause_tables`).

    # A JOIN KEY is not an `exp.Column`, and it reads the column all the same (M103 closed the
    # denied and masked key in `check_cls`); a key HIDDEN from the grant was read by nothing
    # (M200): `claim JOIN (SELECT 1 AS id, 'Z' AS secret) x USING (id, secret)` with `secret`
    # absent from the grant was approved, and whether rows match says whether the hidden value
    # is the guess, through a derived star the same. A USING key is refused where a base table
    # the join's SELECT reaches (through a derived table or a CTE too) has it hidden, or is not
    # listed in full so that hiding cannot be ruled out; a NATURAL join names nothing, so one
    # over any such table with a hidden column, or not listed in full, is refused.
    complete = getattr(columns, "complete", frozenset()) if columns is not None else frozenset()
    listed = columns if columns is not None else visible
    def cte_body(table: exp.Table) -> exp.Expression | None:
        """The body of the CTE this reference names, from the nearest enclosing WITH that defines
        the name outward (a name defined in two scopes is the inner one's: the review gate), as
        the engine scopes it: a reference inside a CTE's own body, or inside a sibling's, sees
        only the siblings declared before that CTE, so `WITH pair AS (SELECT * FROM pair)` reads
        the base table inside its body (the review gate's third round)."""
        # Names meet as the engine resolves them (M170): `WITH W AS (...) SELECT ... FROM w` reads
        # the CTE on DuckDB, where a granted base table `w` would otherwise be read instead
        # (Codex's third review of #170). A qualified reference (`pg.claim`) never names a CTE,
        # whatever a CTE is called: it is the base table (the review gate on that fix, where
        # folding the bare name alone let a CTE named `claim` capture it).
        if table.args.get("db") or table.args.get("catalog"):
            return None
        # Resolved by the shared identifier rules for every engine, not folded only where the
        # engine folds: Oracle keeps a quoted `"claim"` and upper-folds an unquoted `claim`, so
        # the two are different names there (Codex's fourth review of #170).
        name = resolve_identifier(table.this, dialect) or object_key(table)
        enclosing, above = [], table.parent
        while above is not None:
            if isinstance(above, exp.CTE):
                enclosing.append(above)
            above = above.parent
        node: exp.Expression | None = table
        while node is not None:
            with_ = node.args.get("with_") if isinstance(node, exp.Expression) else None
            if isinstance(with_, exp.With):
                ctes = list(with_.expressions)
                own = next((c for c in enclosing if c.parent is with_), None)
                candidates = ctes[:ctes.index(own)] if own is not None else ctes
                for cte in candidates:
                    declared = resolve_identifier(cte.args.get("alias"), dialect) or cte.alias_or_name
                    if declared == name:
                        return cte.this
            node = node.parent
        return None

    def bases(node: exp.Expression, following: frozenset[int] = frozenset()) -> set[str]:
        """The base tables an input reads, a CTE name followed to its body (a CTE defined in an
        outer scope reads as a base table inside the join's own SELECT: the review gate); a
        name whose body is already being followed is read as a base table of that name, never
        dropped (fail-closed). Every table reference of the input, not the scope walk's base
        reads alone: that walk, over the input on its own, dropped a reference the engine
        binds to a CTE of an OUTER scope (`WITH R AS (SELECT * FROM claim) ... (WITH r AS
        (SELECT * FROM r) SELECT * FROM r) d JOIN ... USING (secret)`, where the inner body's
        `r` is the outer `R` folded), whose scope the input's tree does not hold, so the
        input read no base table and the hidden key went unchecked (Codex's third review of
        #174). `cte_body` reads the enclosing WITHs outward from the reference, the outer
        one included, and a name no WITH declares is the base table."""
        found: set[str] = set()
        for table in node.find_all(exp.Table):
            body = cte_body(table)
            if body is None or id(body) in following:
                found.add(object_key(table))
            else:
                found |= bases(body, following | {id(body)})
        return found

    for join in ast.find_all(exp.Join):
        # The join's own inputs: what stands left of it in its SELECT (the FROM and the joins
        # before it) and its right side, each followed to the base tables it reads; not every
        # table the SELECT mentions, a WHERE's subquery among them (the review gate).
        select = join.parent if isinstance(join.parent, exp.Select) else None
        if select is not None and select.args.get("from_") is not None:
            earlier = select.args.get("joins") or []
            before = next(i for i, j in enumerate(earlier) if j is join)  # by identity: two
            inputs = [select.args["from_"].this, *(j.this for j in earlier[:before]), join.this]  # equal joins
            reached = set().union(*(bases(i) for i in inputs))
        else:
            reached = bases(ast)
        # Every base table here passed the grant above, whatever alias it carries: the alias map
        # is one name per alias and a reused alias in another scope would drop a table from it
        # (Codex's second review: `claim t JOIN ... USING (secret) WHERE EXISTS (SELECT 1 FROM
        # sink t)` dropped claim), so the reached set is not narrowed by it.
        reached = {t for t in reached if t in visible}
        hidden_on = {t: as_engine(set(listed.get(t, ())) - set(visible[t])) for t in reached}

        def folded(names) -> set[str]:
            # Every hidden name as the engine would fold it typed unquoted: on Oracle a grant
            # spells a column `secret` or `SECRET` as its author did (the catalog boundary
            # above), and both are the one column an unquoted `USING (secret)` names. For the
            # hidden set only: folding a stored name is fail-closed here and fail-open on the
            # grant side (a quoted-case `"Amount"` granted would let `USING (amount)` through
            # where the engine reads another column: the review gate).
            return {resolve(n, quoted=False, dialect=dialect) for n in names}

        for key in join.args.get("using") or ():
            # Hidden under EITHER reading is refused: as `written` reads the key (the engine's reading of it on
            # every engine whose rules this package holds, but on Oracle, where the key's grant side stays as
            # typed; as typed on an engine without rules), or as the engine resolves it, against the hidden names
            # folded the same way. As typed alone, `USING (secret)` passed a hidden `SECRET` on Oracle with the
            # complete schema, where `USING (SECRET)` was refused (Codex's fifth review); folded alone, a hidden
            # `secret` spelled so was missed (the review gate). Without the complete schema the key is held to the
            # grant as `written` reads it: on PostgreSQL `USING (Ssn)` is the column ssn, never a granted "Ssn".
            spelled = key.name if hasattr(key, "name") else str(key)
            # As typed on Oracle, beside the folded reading below: the key's grant check keeps the catalog
            # boundary's reading there (a column the grant spells `id` is no key `ID`, and the reverse).
            typed = written(key, spelled, fold_oracle=False)
            as_engine_reads = resolve_identifier(key, dialect) or spelled
            for table in sorted(reached):
                hidden = typed in hidden_on[table] or as_engine_reads in folded(hidden_on[table])
                granted = typed in as_engine(visible[table])
                if hidden or (table not in complete and not granted):
                    return Refusal(
                        code=RefusalCode.UNKNOWN_COLUMN,
                        message=(f"The join key {spelled!r} is not a column of {table!r} you may read. "
                                 "Join with an explicit ON over the columns provided."),
                        subject=spelled,
                    )
        if (join.args.get("method") or "").upper() == "NATURAL":
            for table in sorted(reached):
                if hidden_on[table] or table not in complete:
                    return Refusal(
                        code=RefusalCode.UNKNOWN_COLUMN,
                        message=(f"A NATURAL join reads whatever columns these tables share, and "
                                 f"{table!r} has columns you may not read, or is not listed in "
                                 "full. Join with an explicit ON or USING naming the columns."),
                        subject=table,
                    )

    # A SELECT alias is a name the query invents for an expression, and GROUP BY / ORDER BY /
    # HAVING may refer to it: `SELECT year(d) AS y, count(*) FROM t GROUP BY y` is ordinary,
    # correct SQL -- and without this the engine could not answer "count X by year" at all,
    # on the engines that read an alias there (`_ALIAS_BARE`, `_ALIAS_IN_EXPRESSION`: on Oracle
    # a bare name in WHERE is a column, a pseudo-column or a function, M164). The
    # aliases of the reference's OWN SELECT, since no engine resolves a name to another scope's
    # alias (the ui lane's replay of #167: statement-wide, `SELECT (SELECT max(secret) FROM
    # claim) AS secret FROM wide` let the inner hidden `secret` through on the outer alias). In
    # ORDER BY and HAVING, which sqlglot resolves to the projections before listing a scope's
    # columns so the resolver never visits them, a name is also any column the SELECT projects
    # by name (`ORDER BY d_week_seq1` over `SELECT d_week_seq1 ... FROM (...) y`), itself
    # checked as a projection.
    # Where the scopes could not be resolved at all, the statement-wide set stands, the rule the
    # fallback has always had (TPC-DS q23 and q24, and a WITH inside an UPDATE's SET).
    statement_aliases = {written(alias.args.get("alias"), alias.alias)
                         for alias in ast.find_all(exp.Alias) if alias.alias}
    own_aliases: dict[int, set[str]] = {}
    own_outputs: dict[int, set[str]] = {}

    def aliases_of(column: exp.Column) -> set[str]:
        if resolved is None:
            return statement_aliases
        clause, bare = _clause_of(column, dialect)
        reads = _ALIAS_BARE if bare else _ALIAS_IN_EXPRESSION
        if clause not in reads.get((dialect or "").lower(), reads[None]):
            # The engine reads no select alias in this clause, so the name is a column, a
            # pseudo-column or a no-argument function to it: on Oracle, `SELECT id AS mq_leak
            # FROM claim WHERE mq_leak = 1` ran a function of that name and returned every row
            # (M164, measured on Oracle 23), and `AS ORA_ROWSCN ... WHERE ORA_ROWSCN IS NOT NULL`
            # filtered on the pseudo-column, where the alias had let the bare name through.
            return set()
        select = column.find_ancestor(exp.Select, exp.SetOperation)
        while isinstance(select, (exp.SetOperation, exp.Subquery, exp.Paren)):
            # A set operation's ORDER BY names its output, which is the first branch's (the
            # review gate: `SELECT id AS x FROM claim UNION SELECT id FROM other ORDER BY x`),
            # a parenthesised branch unwrapped (sqlglot reads it as a subquery).
            select = select.left if isinstance(select, exp.SetOperation) else select.this
        if not isinstance(select, exp.Select):
            return set()
        clause = column.find_ancestor(exp.Order, exp.Having, exp.Select, exp.SetOperation)
        # A window's ORDER BY inside OVER (...) binds to source columns, not the output.
        ordering = isinstance(clause, (exp.Order, exp.Having, exp.SetOperation)) and not (
            isinstance(clause, exp.Order) and isinstance(clause.parent, (exp.Window, exp.WindowSpec)))
        store = own_outputs if ordering else own_aliases
        names = store.get(id(select))
        if names is None:
            names = set()
            for projection in select.selects:
                if isinstance(projection, exp.Alias) and projection.alias:
                    names.add(written(projection.args.get("alias"), projection.alias))
                elif store is own_outputs and isinstance(projection, exp.Column):
                    names.add(written(projection.this, projection.name))
            store[id(select)] = names
        return names

    # A write's own clauses -- its SET, WHERE, RETURNING, ON CONFLICT -- are in no scope; each column
    # there is bound among the write's own sources (`write_clause_tables`), as a query's is.
    writing = isinstance(ast, (exp.Insert, exp.Update, exp.Delete))
    written_by = (write_clause_tables(ast, dialect, columns if columns is not None else visible, named)
                  if writing else {})

    # As Oracle receives a SELECT, every name in it is also bound as Oracle binds it, over every column of every table
    # in reach, and the grant is checked on the column it binds to (`oracle_bindings`, `_binding_refusal`): a name no
    # source its scope can see has runs a function of that name or is refused (measured on Oracle Free 23). A word
    # Oracle answers itself (`ORACLE_ANSWERED`) is no binding refusal. Both readings hold every name: the rules below
    # first, each name as the shared binding reads it, so a name the grant withholds keeps its own refusal; then the
    # bindings.
    bindings = (oracle_bindings(ast, listed, ORACLE_ANSWERED, oracle_aliases)
                if as_received and isinstance(ast, exp.Query) else {})

    def or_as_bound(column: exp.Column, refusal: Refusal) -> Refusal:
        """`refusal`, a name refused as no column of what the shared binding bound it to; on Oracle, where Oracle binds
        the name to a base table's column, to a column listed in another spelling, or through a pivoted source, and
        refuses it, that refusal instead, which names the column Oracle reads, says how to write it, or names the
        source this engine does not model as the cause."""
        bound = bindings.get(id(column))
        if bound is None or bound.kind not in ("column", "listed", "unmodelled"):
            return refusal
        return _binding_refusal(column, bound, visible, dialect) or refusal

    for column in ast.find_all(exp.Column):
        name = written(column.this, column.name)  # the refusal keeps the spelling written
        qualifier = column.table
        # Resolved per scope, not from one flat map: an alias can name two different tables in
        # one statement, and keeping only the last let a column be checked against the wrong
        # one (Codex review, 2026-08-12). An unqualified column resolves too where its scope's
        # only source is a derived table (M181), so both spellings of a read through a star
        # meet the same table here.
        if writing and column.find_ancestor(exp.Select) is None:
            table = written_by.get(id(column))
        else:
            table = resolved.get(id(column)) if resolved is not None else None
        if table is None and id(column) in named:
            # A named projection of its own derived source, or a CTE's or LATERAL's column-list
            # name (`WITH w(n) AS (SELECT 1) ... SELECT n FROM w`): the nodes it stands for are
            # checked in that scope, and the name says nothing about a base table here.
            continue
        if isinstance(column.this, exp.Star) and table not in NO_ONE_TABLE:
            if table is not None or id(column) in named or not qualifier:
                continue  # a star over a source of its FROM: the shape check and the exposure read it
            spelled = column.sql(dialect=dialect)
            return Refusal(
                code=RefusalCode.SELECT_STAR,
                message=(f"{spelled!r} is qualified by a name no table or subquery of its own FROM goes by. "
                         "Name the columns, qualified with a source of that FROM."),
                subject=spelled,
            )
        unbound = _unbound_source_refusal(column, table, dialect)
        if unbound is not None:
            return unbound
        if table == GENERATED_NAME:
            return Refusal(
                code=RefusalCode.UNKNOWN_COLUMN,
                message=(f"{column.name!r} is a name the engine makes up for a duplicate column "
                         "of a subquery's output, which says nothing about which column is "
                         "read. Alias each column of the subquery distinctly and read it by "
                         "that name."),
                subject=column.name,
            )
        if table is not None:
            # The column of the table the engine reads the name as (`columns_read`), among every column the table is
            # known to have, granted or hidden: exactly one, and granted.
            refused = _not_one_granted_column(column, table, visible, listed, dialect)
            if refused is not None:
                return or_as_bound(column, _read_as_another_name(
                    column, [table] if qualifier else alias_to_table.values(), visible, listed, dialect,
                    aliases_of(column)) or refused)
        elif qualifier:
            # Bound to no source, in its own scope or outward as the engine binds it: refused. A
            # column bound to a CTE's or subquery's own named projection is in `named`, above. Where
            # the statement reads through a source this engine does not model (a VALUES list joined to
            # a table), that source is named as the cause.
            unmodelled = check_unmodelled_source(ast)
            if unmodelled is not None:
                return unmodelled
            spelled = column.sql(dialect=dialect)
            return or_as_bound(column, Refusal(
                code=RefusalCode.UNKNOWN_COLUMN,
                message=(f"{spelled!r} names no table or subquery this engine can bind it to. Qualify it "
                         "with the alias of a table or subquery the query reads, as written in its FROM."),
                subject=spelled,
            ))
        elif _left_out_by_star(column):
            # An EXCLUDE item names a column the star leaves out, and reads none; a RENAME item no
            # source of its star has renames nothing (DuckDB ignores it, measured), and reads none.
            continue
        elif alias_to_table and name not in aliases_of(column):
            # Bound to no source as the engine binds a bare name, and no alias of its own SELECT:
            # refused (a statement that reads no table at all is read on Oracle by the bindings below),
            # naming a source this engine does not model where the statement reads through one,
            # and saying why where it sits in a subquery in a FROM, which reads no table beside it off
            # DuckDB.
            unmodelled = check_unmodelled_source(ast)
            if unmodelled is not None:
                return unmodelled
            if (dialect or "").lower() != "duckdb" and _in_a_derived_table(column) and any(
                    name in as_engine(visible.get(table, ())) for table in set(alias_to_table.values())):
                engine = engine_name(dialect)
                return or_as_bound(column, Refusal(
                    code=RefusalCode.UNKNOWN_COLUMN,
                    message=(f"{column.name!r} is not a column of the tables its subquery in a FROM reads, and "
                             f"on {engine} a subquery in a FROM that is not LATERAL reads no other table of its "
                             "query. Read it from a table of that subquery's own FROM, or write the subquery as "
                             "LATERAL."),
                    subject=column.name,
                ))
            return or_as_bound(column, _no_output_named(column, dialect)
                               or _read_as_another_name(column, alias_to_table.values(), visible, listed,
                                                        dialect, aliases_of(column))
                               or _unknown_column(column.name, _read_otherwise(
                                   column, dialect, {n for t in alias_to_table.values() for n in visible.get(t, ())})))

    if as_received:
        # Every name by the column Oracle binds it to. A bare word (a Var) Oracle may read as a name is refused by the
        # one rule for bare words, which every decider asks right after this (`lambdas.check_words`).
        for node in ast.find_all(exp.Column):
            bound = bindings.get(id(node))
            if bound is not None:
                refused = _binding_refusal(node, bound, visible, dialect)
                if refused is not None:
                    return refused
        return None
    # On Oracle, every check above again, on the statement as Oracle receives it.
    return _as_oracle_receives(ast, visible, columns, registry) if oracle else None


def _table_columns(table: str, visible: dict[str, set[str]], listed) -> set[str]:
    """Every name a catalog stores for `table` (`listed`'s `stored` where it has them, the grant's and the policy
    schema's; else all it lists, with the grant's own): what `_not_one_granted_column` reads a column's name against."""
    stored = getattr(listed, "stored", None)
    return set(visible[table]) | set((stored if stored is not None else listed).get(table, ()))


def _table_index(table: str, visible: dict[str, set[str]], listed, dialect: str | None) -> dict[str, tuple[str, ...]]:
    """`_table_columns` keyed as the engine reads each (`identifiers.column_index`), for a caller asking about many of
    the table's columns."""
    return column_index(_table_columns(table, visible, listed), dialect)


def _not_one_granted_column(column: exp.Column, table: str, visible: dict[str, set[str]], listed,
                            dialect: str | None, index: dict[str, tuple[str, ...]] | None = None) -> Refusal | None:
    """The refusal of `column`, which the shared binding binds to the base table `table`, unless the engine reads its
    name as exactly one column of the table, among every name a catalog stores for it (`listed`'s `stored` where it
    has them, the grant's and the policy schema's; else all it lists, with the grant's own), and the grant (`visible`)
    holds that column. Two columns read alike (on DuckDB or SQLite, a schema holding two names that differ in case
    alone, which no catalog of theirs holds) are the engine's choice, which cannot be told here: refused, in words that
    do not say whether either is hidden. A deny's or a mask's spelling of a name is no column of its own. On an engine
    whose rules this package does not hold, the name as written whatever node holds it (MySQL parses `c."Amount"` with
    a string where the name stands), as before; on one whose rules it holds, a node that is no name reads none.
    `index`, where given, is the table's `_table_index`, built once by a caller asking about many of its columns; else
    the table's columns are scanned for this one name (`identifiers.columns_read`), the same reading."""
    granted = visible[table]
    identifier = column.this
    quoted = bool(identifier.args.get("quoted"))
    read = (() if not (isinstance(identifier, exp.Identifier) or not reads_column_names(dialect)) else
            columns_read_in(column.name, quoted=quoted, index=index, dialect=dialect) if index is not None else
            columns_read(column.name, quoted=quoted, stored=_table_columns(table, visible, listed), dialect=dialect))
    if len(read) == 1 and read[0] in granted:
        return None
    if len(read) > 1:
        spelled = column.sql(dialect=dialect)
        return Refusal(
            code=RefusalCode.UNKNOWN_COLUMN,
            message=(f"Which column of {table!r} {engine_name(dialect)} reads {spelled} as cannot be told here. Use "
                     "only listed columns."),
            subject=column.name,
        )
    otherwise = _read_otherwise(column, dialect, granted)
    if otherwise is not None:
        return Refusal(
            code=RefusalCode.UNKNOWN_COLUMN,
            message=(f"{column.sql(dialect=dialect)} is read by {engine_name(dialect)} as {otherwise!r}, and {table!r} "
                     f"has no column {otherwise!r}. Use only listed columns."),
            subject=column.name,
        )
    return Refusal(
        code=RefusalCode.UNKNOWN_COLUMN,
        message=f"{table!r} has no column {column.name!r}. Use only listed columns.",
        subject=column.name,
    )


def _read_otherwise(column: exp.Column, dialect: str | None, granted) -> str | None:
    """The name the engine reads `column` as, where its name as written is a column the grant lists (`granted`) and
    the engine reads another (on PostgreSQL an unquoted `Ssn` is ssn), so a refusal names what is read and never
    says a listed column is missing; else None."""
    identifier = column.this
    if not isinstance(identifier, exp.Identifier) or not reads_column_names(dialect) or column.name not in granted:
        return None
    quoted = bool(identifier.args.get("quoted"))
    if columns_read(column.name, quoted=quoted, stored=(column.name,), dialect=dialect):
        return None  # read as the listed column itself (on DuckDB and SQLite, every spelling is)
    return resolve_exactly(column.name, quoted=quoted, dialect=dialect)


def _no_output_named(column: exp.Column, dialect: str | None) -> Refusal | None:
    """The refusal of an unqualified name in a set operation's own ORDER BY that names none of its outputs, on an
    engine whose reading of a name is known here (`reads_column_names`): that ORDER BY reads the operation's outputs
    alone, by the names its first SELECT gives them, never a table's column, so the words name the output the engine
    looks for (on PostgreSQL an unquoted `Ssn` is ssn, on Oracle SSN) and say nothing of any table. None elsewhere,
    for a name whose reading is not known (`resolve_exactly`), and for a field read off it (`claim.note`, which the
    engine reads as a table's column and this as a field of a column `claim`)."""
    identifier = column.this
    if (not reads_column_names(dialect) or column.table or not isinstance(identifier, exp.Identifier)
            or isinstance(column.parent, exp.Dot)):
        return None
    query = column.find_ancestor(exp.Select, exp.SetOperation)
    order = query.args.get("order") if isinstance(query, exp.SetOperation) else None
    if order is None or column.find_ancestor(exp.Order) is not order:
        return None
    read = resolve_exactly(column.name, quoted=bool(identifier.args.get("quoted")), dialect=dialect)
    if read is None:
        return None
    named = f"no output of this set operation is named {read!r}"
    return Refusal(
        code=RefusalCode.UNKNOWN_COLUMN,
        message=((f"{column.sql(dialect=dialect)} is read by {engine_name(dialect)} as {read!r}, and {named}"
                  if read != column.name else named[:1].upper() + named[1:])
                 + ". A set operation's ORDER BY reads only its outputs, by the names its first SELECT gives "
                   "them: order by one of those."),
        subject=column.name,
    )


def _read_as_another_name(column: exp.Column, tables, visible: dict[str, set[str]], listed,
                          dialect: str | None, outputs=frozenset()) -> Refusal | None:
    """The repair for a column refused as no granted column it is read as, where its name as written is a column the
    grant lists on a table the statement reads (`tables`) and the engine reads the name as another: on PostgreSQL an
    unquoted `Ssn` is ssn, never the column listed as `"Ssn"`, so it is to be written quoted. Asked of the granted
    columns alone, by the name as written, so the words say nothing about whether a column the grant leaves out has
    the name the engine reads. Not given where the advised spelling would be read where the column stands as an output
    name of its own SELECT (`outputs`, as the engine reads them there): beside `note AS "Ssn"`, `ORDER BY "Ssn"` sorts
    by note."""
    identifier = column.this
    if not isinstance(identifier, exp.Identifier):
        return None
    quoted = bool(identifier.args.get("quoted"))
    for table in sorted(set(tables)):
        granted = visible.get(table, ())
        if column.name not in granted or resolve(column.name, quoted=True, dialect=dialect) in outputs:
            continue
        known = set(granted) | set(listed.get(table, ()))
        if column.name in columns_read(column.name, quoted=quoted, stored=known, dialect=dialect):
            continue  # read as the listed column itself: refused for another reason
        read = resolve_exactly(column.name, quoted=quoted, dialect=dialect)
        reads_as = f"as {read!r}" if read is not None else "in a way not known here"
        return Refusal(
            code=RefusalCode.UNKNOWN_COLUMN,
            message=(f"{column.sql(dialect=dialect)} is read by {engine_name(dialect)} {reads_as}, and the column is "
                     f"listed as {column.name!r} on {table!r}. Write it as listed: "
                     f"{column_as_stored(column.name, dialect).sql(dialect=dialect)}."),
            subject=column.name,
        )
    return None


def check_written_columns(ast: exp.Expression, visible: dict[str, set[str]], dialect: str | None,
                          columns: dict[str, set[str]] | None = None,
                          registry: dict[str, str] | None = None,
                          live: tuple[str, ...] | None = None) -> Refusal | None:
    """Each column an INSERT writes held to the grant as an UPDATE's SET target is held to it by `check_access`, and
    refused in its words: the names of its column list or of a DuckDB `BY NAME` source (`scope.insert_columns`), which
    name no `exp.Column`, each read as the engine (`dialect`) reads it (`_not_one_granted_column`, `columns_read`), so
    on PostgreSQL an unquoted `Ssn` writes the column ssn. An INSERT that writes every column of its table (no list) is
    refused where the table has a column the grant leaves out -- among the columns the snapshot lists and those the
    source holds now (`live`, `guard.live_written_columns`), so a column added after the snapshot counts -- or where
    the table is not listed in full (`columns`' `complete`), so none can be ruled out, as a NATURAL join is; its words
    name the table and no column. Its own clauses -- everything outside its source query: its conflict target, its
    update, its RETURNING -- are held as one: a query inside them is refused whole (`scope.insert_clause_query`), and
    each column they name (`scope.insert_clause_columns`) must be a column of the target the grant holds, as
    `check_access` holds them where it reads them, and is held so where it reads none (a source of constants reads no
    table): one bound to no column of the target -- a reference to the whole row, a name the snapshot does not know --
    is refused in the words `check_access` gives it in an UPDATE (`_unknown_column`). A target the grant does not hold
    as the engine reads its name (`table_held`) is left to the checks of the table, which refuse it in their own words,
    as an UPDATE's target is refused before its SET is read."""
    target = insert_target(ast)
    if target is None or not table_held(target, visible, dialect, registry):
        return None
    table = object_key(target)
    names = insert_columns(ast)
    listed = columns if columns is not None else visible
    if names is None:
        stored = getattr(listed, "stored", None)
        granted = visible[table]
        known = set(granted) | set((stored if stored is not None else listed).get(table, ())) | set(live or ())
        readings = column_index(granted, dialect)  # once: each column is then one lookup, not a pass over the grant
        hidden = any(not columns_read_in(name, quoted=True, index=readings, dialect=dialect) for name in known)
        if hidden or table not in getattr(listed, "complete", ()):
            return Refusal(
                code=RefusalCode.UNKNOWN_COLUMN,
                message=(f"Unless an INSERT lists each column it writes, it writes every column of {table!r}, and "
                         f"{table!r} has columns you may not write, or is not listed in full. List the columns it "
                         "writes."),
                subject=table,
            )
    query = insert_clause_query(ast)
    if query is not None:
        return _insert_clause_query_refusal(ast, query)
    clauses = insert_clause_columns(ast, dialect, listed)
    unbound = next((column for column, bound in clauses if not bound), None)
    if unbound is not None:
        return _unknown_column(unbound.name)
    index = _table_index(table, visible, listed, dialect)  # once for every column the INSERT names
    for column in [*(exp.Column(this=name.copy()) for name in names or ()), *(column for column, _ in clauses)]:
        refused = _not_one_granted_column(column, table, visible, listed, dialect, index)
        if refused is not None:
            return _read_as_another_name(column, [table], visible, listed, dialect) or refused
    return None


def _insert_clause_query_refusal(ast: exp.Insert, query: exp.Expression) -> Refusal:
    """The refusal of a query inside an INSERT's own clauses (`scope.insert_clause_query`), naming the clause."""
    conflict = ast.args.get("conflict")
    if conflict is not None and query.find_ancestor(exp.OnConflict) is conflict:
        place = "ON DUPLICATE KEY UPDATE" if conflict.args.get("duplicate") else "ON CONFLICT clause"
        advice = "Set the column from a value or from the row being inserted instead."
    else:
        place, advice = "RETURNING", "Return the columns of the row written by name instead."
    return Refusal(
        code=RefusalCode.UNMODELLED_SOURCE,
        message=(f"A query inside an INSERT's {place} is not supported, so this engine cannot tell which columns of "
                 f"the row written or met it reads. {advice}"),
        subject=place,
    )


def written_columns_unread(table: str, reason: str | None) -> Refusal:
    """The refusal of an INSERT that writes every column of `table` where the source could not say which columns it
    holds now (`guard.live_written_columns`): where it did not answer (`reason`, the fault's type: an outage), as a
    catalogue question the source did not answer is refused (`source_not_answering`); where it answered nothing that
    tells (it cannot list its columns, lists none of the table, or refused the question), saying to list the columns
    written, which needs no such answer."""
    if reason is not None:
        return source_not_answering(f"which columns {table!r} holds", reason)
    return Refusal(
        code=RefusalCode.UNKNOWN_COLUMN,
        message=(f"Which columns {table!r} holds now could not be read from the source, and an INSERT that does not "
                 "list each column it writes writes every one of them. List the columns it writes."),
        subject=table,
    )


def check_bound_as_written(ast: exp.Expression, columns, dialect: str | None) -> Refusal | None:
    """The statement as written, before it is rendered for the engine and read back (`decide` on Oracle, which decides
    the statement as Oracle receives it): its fields read as fields (`fields_as_members`), each column the shared
    binding (`column_tables`) binds to no one source refused as `check_access` refuses it there
    (`_unbound_source_refusal`), and a statement whose scopes cannot be read refused. Oracle's printer writes some
    constructs in another shape, an APPLY as a JOIN LATERAL that ends no join, so the statement as received can bind a
    name the statement as written binds to none; both are held to the rules."""
    written = ast.copy()
    if fields_as_members(written, dialect, columns) is not None:
        return None  # the statement as received is refused the same way, or read with its fields
    resolved = column_tables(written, dialect, columns)
    if resolved is None:
        return _unreadable_scopes_refusal(written) if written.find(exp.Select) is not None else None
    for column in written.find_all(exp.Column):
        refused = _unbound_source_refusal(column, resolved.get(id(column)), dialect)
        if refused is not None:
            return refused
    return None


def _unreadable_scopes_refusal(ast: exp.Expression) -> Refusal:
    """The refusal of a statement whose scopes the shared binding cannot read (`column_tables` answers None)."""
    # Which table each column reads cannot be told (a VALUES list inside a set operation is one
    # shape), so no column can be checked against its table: refused, never read by name alone.
    # A write with no query in it has no scope to read: its one target is every column's table,
    # and `decide_write` holds it to one target. A source shape this engine does not model is
    # named where it is the cause.
    shape = check_unmodelled_source(ast)
    if shape is not None:
        return shape
    if write_from_items(ast):
        return Refusal(
            code=RefusalCode.UNMODELLED_SOURCE,
            message=("An UPDATE ... FROM or a DELETE ... USING that also holds a query (a subquery, or a "
                     "LATERAL or a subquery in that FROM or USING) is not supported here: this engine cannot "
                     "tell which table each of its columns reads. Join the tables in the FROM or USING and "
                     "compare their columns in the write's own WHERE, or leave the FROM or USING out and read "
                     "those tables in a subquery."),
            subject="FROM",
        )
    place = _query_in_insert_clause(ast)
    if place is not None:
        return Refusal(
            code=RefusalCode.UNMODELLED_SOURCE,
            message=(f"A query inside an INSERT's {place} is not supported, so this engine cannot tell "
                     "which tables it reads. "
                     + ("Write the INSERT as INSERT ... SELECT, reading the tables in that SELECT."
                        if place == "VALUES list" else
                        "Set the column from a value or from the row being inserted (excluded) instead.")),
            subject=place,
        )
    return Refusal(
        code=RefusalCode.UNMODELLED_SOURCE,
        message=("This engine cannot tell which table each column of this statement reads, so it "
                 "cannot check them. A VALUES list inside a UNION, INTERSECT or EXCEPT is one cause: "
                 "write it with SELECTs over tables and subqueries instead."),
        subject=None,
    )


def _unbound_source_refusal(column: exp.Column, table: str | None, dialect: str | None) -> Refusal | None:
    """The refusal of a column the shared binding (`column_tables`) bound to no one source: read through a star whose
    qualifier names none, through a qualifier two sources go by or as a bare name two tables hold, or where a source
    its place in the FROM cannot see holds it or goes by its qualifier (`scope._sight`); None for any other."""
    qualifier = column.table
    if table == UNBOUND_SOURCE:
        spelled = column.sql(dialect=dialect)
        return Refusal(
            code=RefusalCode.UNKNOWN_COLUMN,
            message=(f"{spelled!r} is read through a `*` whose qualifier names no table or subquery of "
                     "its own FROM, which this engine does not read. Name the columns, qualified with "
                     "a source of that FROM."),
            subject=spelled,
        )
    if table == AMBIGUOUS_SOURCE and not qualifier:
        spelled = column.sql(dialect=dialect)
        return Refusal(
            code=RefusalCode.UNKNOWN_COLUMN,
            message=(f"{spelled!r} is a column of more than one table of its FROM, which the engine "
                     "reads as ambiguous. Qualify it with the alias of the table you mean."),
            subject=spelled,
        )
    if table == AMBIGUOUS_SOURCE:
        spelled = column.sql(dialect=dialect)
        return Refusal(
            code=RefusalCode.UNKNOWN_COLUMN,
            message=(f"{spelled!r} is read through a name more than one source of the query goes by, "
                     "one alias written twice as the engine reads names, so which source it reads "
                     "cannot be told. Give each source an alias of its own."),
            subject=spelled,
        )
    if table == TWO_READINGS:
        spelled = column.sql(dialect=dialect)
        return Refusal(
            code=RefusalCode.UNKNOWN_COLUMN,
            message=(f"{spelled!r} may be read two ways here: as an output alias, a subquery's row or a column a "
                     "subquery names itself, of a query around it, or inside a call this engine does not know, and as "
                     "a column of another table in reach, which may come to have it. Which one the engine reads cannot "
                     "be told. Qualify it with the alias of its table or subquery, or write out the expression the "
                     "alias stands for."),
            subject=spelled,
        )
    if table == NOT_IN_THE_NEAREST:
        spelled = column.sql(dialect=dialect)
        return Refusal(
            code=RefusalCode.UNKNOWN_COLUMN,
            message=(f"{spelled!r}: the nearest table or subquery called {qualifier!r} has no column {column.name!r}, "
                     "and this engine reads a qualified name from the nearest source of that name alone. Qualify it "
                     "by the source you mean, under an alias no nearer source has."),
            subject=spelled,
        )
    if table == UNTOLD_OUTPUT and not qualifier:
        spelled = column.sql(dialect=dialect)
        return Refusal(
            code=RefusalCode.UNKNOWN_COLUMN,
            message=(f"{spelled!r} is read past a subquery with a column named by the engine itself, or with columns "
                     "that cannot be listed (a COLUMNS pattern, a set operation BY NAME, a `*` over such a subquery), "
                     "which may be the one this reads, so where it is read cannot be told. Give that column an alias "
                     "or name the columns, or qualify the name with the alias of its table."),
            subject=spelled,
        )
    if table == UNTOLD_OUTPUT:
        spelled = column.sql(dialect=dialect)
        return Refusal(
            code=RefusalCode.UNKNOWN_COLUMN,
            message=(f"{spelled!r}: the nearest table or subquery called {qualifier!r} has a column named by the "
                     "engine itself, or columns that cannot be listed (a COLUMNS pattern, a set operation BY NAME, a "
                     "`*` over such a subquery), which may be the one this reads, so where it is read cannot be told. "
                     "Give that column an alias or name the columns, or qualify the name by the source you mean, under "
                     "an alias no nearer source has."),
            subject=spelled,
        )
    if table == INVISIBLE_SOURCE:
        spelled = column.sql(dialect=dialect)
        return Refusal(
            code=RefusalCode.UNKNOWN_COLUMN,
            message=(f"{spelled!r} is read where a table of its FROM that "
                     + ("goes by that name" if qualifier else "has that column")
                     + f" cannot be seen. {_what_each_place_sees(dialect)} "
                     + ("Read it where that table can be seen, or join the table before the place that reads it."
                        if qualifier else
                        "Qualify it with the alias of a table that place can see, or join the table before "
                        "the place that reads it.")),
            subject=spelled,
        )
    return None


def _in_a_derived_table(column: exp.Column) -> bool:
    """Whether the column sits inside a subquery that is an item of a FROM, not a LATERAL's."""
    node = column.parent
    while node is not None:
        if isinstance(node, exp.Subquery) and isinstance(node.parent, (exp.From, exp.Join)):
            return True
        node = node.parent
    return False


def _left_out_by_star(column: exp.Column) -> bool:
    """Whether the column is an item of a star's EXCLUDE, or of its RENAME (one the binder bound
    to no source: none of the star's sources has it)."""
    node, star = column, column.find_ancestor(exp.Star)
    while star is not None and node.parent is not star:
        node = node.parent
    return star is not None and node.arg_key in ("except_", "rename")





def _known_function_names() -> frozenset[str]:
    """Every function name sqlglot can model, in ANY dialect.

    Not `exp.Func` subclasses alone: those carry `sql_names()` for 623 names and miss `now`
    and `date_part`, which live in each dialect's PARSER table rather than on a class. Missing
    them is not academic -- see the guard below for what it cost.
    """
    names: set[str] = set()

    def walk(cls: type) -> None:
        for sub in cls.__subclasses__():
            try:
                names.update(n.upper() for n in sub.sql_names())
            except Exception:  # a class that does not declare names is simply not a source
                pass
            walk(sub)

    walk(exp.Func)
    for dialect in Dialect.classes.values():
        try:
            names.update(k.upper() for k in dialect.parser_class.FUNCTIONS)
        except Exception:
            continue
    return frozenset(names)


# Builtins sqlglot parses as no node of its own and its printers write for a call it models: AGE, which the PostgreSQL
# printer writes for date_diff by month or year, a builtin of PostgreSQL and DuckDB over its arguments alone (measured on
# PostgreSQL 16 and DuckDB 1.5; Oracle has none, and refuses the statement itself).
_PRINTED_BUILTINS = frozenset({"AGE"})
_KNOWN_FUNCTIONS = _known_function_names() | _PRINTED_BUILTINS


# The words Oracle answers itself, as a builtin or a pseudo-column, unquoted, whatever function a schema defines
# (measured on Oracle Free 23: USER, UID, LEVEL, ROWNUM and ROWID no schema can define; SESSIONTIMEZONE, DBTIMEZONE,
# ORA_ROWSCN, CONNECT_BY_ISLEAF, CONNECT_BY_ISCYCLE and ORA_INVOKING_USER answered the builtin with a schema function of
# that name defined; COLUMN_VALUE, OBJECT_VALUE, OBJECT_ID and CURRENT_SCHEMA ran the schema's, and are not here).
# SYSDATE, SYSTIMESTAMP, CURRENT_DATE, CURRENT_TIMESTAMP and LOCALTIMESTAMP sqlglot reads as functions.
# Where no source's column has its name, such a word binds as Oracle's own (`answered`), not as a schema's function,
# and is no binding refusal. Every other rule still reads it: in a statement that reads a table it is a bare name no
# granted table lists, an unknown column, and ROWNUM and ROWID have refusals of their own wherever they stand; so a
# statement using one of the others is approved only where it reads no table.
ORACLE_ANSWERED = frozenset({"USER", "UID", "LEVEL", "ROWNUM", "ROWID", "SESSIONTIMEZONE", "DBTIMEZONE", "ORA_ROWSCN",
                             "CONNECT_BY_ISLEAF", "CONNECT_BY_ISCYCLE", "ORA_INVOKING_USER"})


def not_read_back_by_oracle() -> Refusal:
    """The refusal of a statement whose rendering for Oracle Oracle's parser cannot read back: what each name in it
    reads cannot be confirmed. Repairable: another spelling may read back."""
    return Refusal(
        code=RefusalCode.UNRESOLVABLE_CALLS,
        message=("This query could not be read back as Oracle would receive it, so this engine cannot confirm what "
                 "each name in it reads. Answer using only the listed tables and columns and standard SQL."),
        repairable_override=True,
    )


def _as_oracle_receives(ast: exp.Expression, visible: dict[str, set[str]], columns, registry) -> Refusal | None:
    """`check_access` on the statement as Oracle receives it (`as_oracle_receives`), for a caller that hands the
    statement as written (`decide` hands the statement as received itself), its fields read as `decide` reads the
    statement's (`fields_as_members`): refused where it reads a table or a column the statement as written does not
    (`reads_only_what_it_names`), and where any check refuses it there. None where the statement does not render for
    Oracle at all, and so is never sent there; refused where its rendering cannot be read back."""
    try:
        _, received = as_oracle_receives(ast)
    except UnrenderedForOracle:
        return None  # never sent to Oracle: the decider refuses a statement it cannot print, saying why
    except UnreadableCalls:
        return not_read_back_by_oracle()
    # On Oracle a name whose qualifier names no source the name can see is no column: it runs a function or a package
    # member of that name, with no parentheses (measured on Oracle Free 23: `SELECT APP.LEAK_FN`, `PKG.NOARG`, `OTHER.F`,
    # `OTHER.PKG.ID` beside a local table `PKG`, `OTHER.F` inside a derived table beside a source aliased `OTHER`, and
    # in a SELECT with no FROM, each ran it), or it is an error. Read before any reference is read as a field, since
    # Oracle reads a field only after an alias; refused whatever the catalogue holds, after the column rules of the
    # statement as decided, whose refusals name a column a person may not read.
    refused = _unbound_qualifier(received) or _schema_type(received)
    if refused is not None:
        return refused
    schema = columns if columns is not None else visible
    misread = fields_as_members(received, "oracle", schema)
    if misread is not None:
        return misread
    decided = ast.copy()
    fields_as_members(decided, "oracle", schema)
    return (reads_only_what_it_names(received, decided, schema)
            or _check_access(received, visible, "oracle", columns, registry, received=True))


def check_oracle_received(received: exp.Expression, written: exp.Expression, columns, *, sent: str | None = None,
                          sql: str | None = None, dialect: str | None = None) -> Refusal | None:
    """The checks the statement as Oracle receives it (`received`, read back from its rendering `sent`) meets against
    the statement as written (`written`, parsed from `sql` as `dialect`), before either is read further: no type is
    named with a schema, it calls and casts to no name the text as written spells another way (`renamed_for_oracle`),
    and it reads nothing the statement as written does not (`reads_only_what_it_names`)."""
    renamed = renamed_for_oracle(sql, dialect, sent, received) if sql is not None and sent is not None else None
    return _schema_type(received) or renamed or reads_only_what_it_names(received, written, columns)


def _oracle_reading(parts: tuple[tuple[str, bool], ...]) -> tuple[str | None, ...]:
    return tuple(resolve_exactly(text, quoted=quoted, dialect="oracle") for text, quoted in parts)


def renamed_for_oracle(sql: str, dialect: str | None, sent: str, received: exp.Expression) -> Refusal | None:
    """The refusal of a call or a type the rendering for Oracle (`sent`, read back as `received`) writes under another
    name than the text as written (`sql`, in `dialect`): each read by Oracle's rule for names (`resolve_exactly`), and
    the calls compared call by call among those spelled alike but for case that both write: each written call is
    matched with one call sent that Oracle reads as it (sqlglot writes `"upper"(x)` as `UPPER(x)`, which Oracle reads as
    the builtin, whatever other call is written `upper(x)`; and an unquoted name in upper case letter by letter, where
    Oracle keeps `ß`), and a call the rendering writes besides (`DATE '...'` as `TO_DATE(...)`, `ID % 3` as `MOD`) is
    none of the statement's; a quoted call written that the rendering sends under no name spelled alike
    (`"lcase"(x)` as `LOWER(x)`), the quoted name naming the object as written, and an unquoted one is asked of the
    source as written instead (`unsent_calls`); and a type written quoted against its rendering, which sqlglot writes
    unquoted (`CAST(x AS "Shape_T")` as `Shape_T`)."""
    def spelled(parts) -> str:
        return ".".join(f'"{text}"' if quoted else text for text, quoted in parts)

    def alike(parts) -> tuple[str, ...]:
        return tuple(text.casefold() for text, _ in parts)

    written: dict[tuple[str, ...], list] = {}
    for parts in call_spellings(sql, dialect):
        written.setdefault(alike(parts), []).append(parts)
    sending: dict[tuple[str, ...], list] = {}
    for parts in call_spellings(sent, "oracle"):
        sending.setdefault(alike(parts), []).append(parts)
    for key, calls in written.items():
        if key not in sending:
            quoted = next((call for call in calls if any(part_quoted for _, part_quoted in call)), None)
            if quoted is not None:
                return Refusal(
                    code=RefusalCode.UNPRINTABLE_FOR_TARGET,
                    message=(f"Written for Oracle, {spelled(quoted)} would be sent under another name, which reads "
                             "another object than the one written. Write it as Oracle stores it, unquoted where it is "
                             "stored in upper case."),
                    subject=quoted[-1][0],
                )
            continue  # an unquoted name sent as another (`LCASE` as `LOWER`): asked of the source (`unsent_calls`)
        left = Counter(map(_oracle_reading, sending[key]))
        for call in calls:
            reading = _oracle_reading(call)
            if left[reading] > 0:
                left[reading] -= 1
                continue
            sent_as = next((parts for parts in sending[key] if _oracle_reading(parts) != reading), sending[key][0])
            return _renamed(call[-1][0], spelled(call), spelled(sent_as))
    try:
        tokens = Dialect.get_or_raise(dialect).tokenize(sql)
    except Exception:  # noqa: BLE001 -- the statement's own reading refuses it
        tokens = []
    quoted = {token.text for token in tokens if token.token_type is TokenType.IDENTIFIER}
    for kind in oracle_type_names(received):
        if kind in quoted and resolve(kind, quoted=False, dialect="oracle") != kind:
            return _renamed(kind, f'"{kind}"', kind)
    return None


def unsent_calls(sql: str, dialect: str | None, sent: str) -> frozenset[str]:
    """The calls the text as written (`sql`, in `dialect`) writes, unquoted, that its rendering for Oracle (`sent`)
    writes under no name spelled alike (`LCASE(x)` as `LOWER(x)`), as called names (`qualified_call`,
    `oracle_called_part`): Oracle would run what the schema defines of each for the text as written, so each is asked
    of the source beside the calls sent. Raises `UnreadableCalls` where a name's fold on Oracle is not known."""
    def alike(parts) -> tuple[str, ...]:
        return tuple(text.casefold() for text, _ in parts)

    sending = {alike(parts) for parts in call_spellings(sent, "oracle")}
    found: set[str] = set()
    for parts in call_spellings(sql, dialect):
        if alike(parts) in sending or any(quoted for _, quoted in parts):
            continue
        found.add(oracle_called_part(parts[-1][0]))
        if len(parts) > 1:
            found.add(qualified_call(*parts))
    return frozenset(found)


def _renamed(subject: str, written: str, sent: str) -> Refusal:
    return Refusal(
        code=RefusalCode.UNPRINTABLE_FOR_TARGET,
        message=(f"Written for Oracle, {written} would be sent as {sent}, which Oracle reads as another name. Write "
                 "it as Oracle stores it, unquoted where it is stored in upper case."),
        subject=subject,
    )


def _column_key(column: exp.Column) -> tuple[tuple[str, ...], str]:
    parts = tuple(resolve_identifier(column.args[key], "oracle") or "" for key in ("catalog", "db", "table")
                  if column.args.get(key) is not None)
    this = column.this
    if isinstance(this, exp.Star):
        return parts, "*"
    return parts, (resolve_identifier(this, "oracle") or "") if isinstance(this, exp.Identifier) else this.sql("oracle")


def reads_only_what_it_names(received: exp.Expression, decided: exp.Expression, columns) -> Refusal | None:
    """The refusal of the first table or column the statement as Oracle receives it reads where the statement as
    decided does not, whatever the grant lists: a table by its name; a name Oracle binds to a column of a base table
    (`oracle_bindings`) by that column, so a name another scope reads under the same spelling does not count (a
    rendering `WEEK` reads ORDERS.WEEK though the statement reads SAFE.WEEK in a subquery; `SESSION_USER()` is written
    `SESSION_USER`, which Oracle reads as the column of that name where the table has one); any other name by its
    spelling."""
    tables = {object_key(table) for table in base_tables(decided, "oracle")}
    for table in base_tables(received, "oracle"):
        if object_key(table) not in tables:
            return Refusal(
                code=RefusalCode.UNKNOWN_TABLE,
                message=(f"Sent to Oracle, this query would read {object_key(table)!r}, which the query as written does "
                         "not name. Answer using only the tables provided."),
                subject=object_key(table),
            )
    bound_in = oracle_bindings(decided, columns, ORACLE_ANSWERED, oracle_aliases)
    read = {(binding.table, binding.column) for binding in bound_in.values() if binding.kind == "column"}
    names = {_column_key(column) for column in decided.find_all(exp.Column)}
    bound = oracle_bindings(received, columns, ORACLE_ANSWERED, oracle_aliases)
    for column in received.find_all(exp.Column):
        binding = bound.get(id(column))
        if binding is not None and binding.kind == "column":
            unread = (binding.table, binding.column) not in read
        else:
            unread = _column_key(column) not in names
        if unread:
            spelled = column.sql(dialect="oracle")
            return Refusal(
                code=RefusalCode.UNKNOWN_COLUMN,
                message=(f"Sent to Oracle, part of this query would be written {spelled!r}, which the query as written "
                         "does not read there, and Oracle would read it as a column or run a function of that name. "
                         "Write it with the listed columns and standard SQL functions."),
                subject=spelled,
            )
    return None


def oracle_aliases(column: exp.Expression) -> tuple[frozenset[str], bool]:
    """The select aliases Oracle reads a bare name as where `column` sits, resolved by Oracle's rule for names (an
    unquoted name folded to upper case, a quoted one as written; one whose fold is not measured, `resolve_exactly`,
    none), and whether Oracle reads them before a column of the same name. Only a bare item of the query's own ORDER BY reads one (`_ALIAS_BARE`), and before a column of its name
    (measured on Oracle Free 23: `SELECT id AS region ... ORDER BY region` ordered by id). Inside an expression there
    no alias is read: Oracle 23 reads one (`ORDER BY region || ''` ordered by id too), and earlier releases are not
    measured. A set operation's ORDER BY reads the names of its first branch's output."""
    if not isinstance(column, exp.Column) or column.args.get("table") is not None:
        return frozenset(), False
    clause, bare = _clause_of(column, "oracle")
    if clause != "order" or not bare:
        return frozenset(), False
    query = column.find_ancestor(exp.Select, exp.SetOperation)
    while isinstance(query, (exp.SetOperation, exp.Subquery, exp.Paren)):
        query = query.left if isinstance(query, exp.SetOperation) else query.this
    if not isinstance(query, exp.Select):
        return frozenset(), False
    names = set()
    for projection in query.selects:
        named = projection.args.get("alias") if isinstance(projection, exp.Alias) and projection.alias else (
            projection.this if isinstance(projection, exp.Column) else None)
        if isinstance(named, exp.Identifier):
            names.add(resolve_exactly(named.name, quoted=bool(named.args.get("quoted")), dialect="oracle"))
    return frozenset(name for name in names if name), bare


def oracle_bound(ast: exp.Expression, columns) -> dict[int, OracleBinding]:
    """What Oracle binds each name of a SELECT to (`oracle_bindings`) over `columns`, with the select aliases it reads
    (`oracle_aliases`) and the words it answers itself (`ORACLE_ANSWERED`, bound as `answered` where no column has the
    name): the column every policy check on Oracle asks about for a name bound to one. Empty for any other
    statement."""
    return oracle_bindings(ast, columns, ORACLE_ANSWERED, oracle_aliases) if isinstance(ast, exp.Query) else {}


def _binding_refusal(node: exp.Expression, bound: OracleBinding, visible: dict[str, set[str]],
                     dialect: str | None) -> Refusal | None:
    """The refusal of a name by what Oracle binds it to (`oracle_bindings`): a column the grant leaves out, a name that
    binds to no column, to a column its qualifier's source lacks or to more than one, a name the engine made up, and a
    pivoted source's; None for a granted column, a source's output name, a select alias, a word Oracle answers (which
    the grant's own rules still read, `ORACLE_ANSWERED`) and a column a USING or a NATURAL join joins, checked as the
    join's (its key, and a NATURAL join's every column)."""
    spelled = node.sql(dialect=dialect) if isinstance(node, exp.Column) else node.name
    if bound.kind == "column":
        if bound.column in visible.get(bound.table, ()):
            return None
        return Refusal(
            code=RefusalCode.UNKNOWN_COLUMN,
            message=f"{bound.table!r} has no column {bound.column!r}. Use only listed columns.",
            subject=bound.column,
        )
    if bound.kind in ("output", "alias", "answered", "joined"):
        return None  # `joined`: the join's own reading checks both sides (a USING key, a NATURAL join's columns)
    if bound.kind == "unbound":
        return _unbound_qualifier_refusal(spelled) if node.args.get("table") is not None else _unseen_name(spelled)
    if bound.kind == "generated":
        return Refusal(
            code=RefusalCode.UNKNOWN_COLUMN,
            message=(f"{node.name!r} is a name the engine makes up for a duplicate column of a subquery's output, which "
                     "says nothing about which column is read. Alias each column of the subquery distinctly and read "
                     "it by that name."),
            subject=node.name,
        )
    if bound.kind == "unmodelled":
        return Refusal(
            code=RefusalCode.UNMODELLED_SOURCE,
            message=(f"{spelled!r} reads a PIVOT or UNPIVOT source, whose columns this engine cannot attribute. Write "
                     "the reshaping as a query over named columns instead."),
            subject=spelled,
        )
    if bound.kind == "listed":
        written_as = exp.to_identifier(bound.column, quoted=True).sql(dialect="oracle")
        return Refusal(
            code=RefusalCode.UNKNOWN_COLUMN,
            message=(f"{spelled} is read by Oracle as {resolve_identifier(node.this, 'oracle')!r}, and the column is "
                     f"listed as {bound.column!r} on {bound.table!r}. Write it as listed: {written_as}."),
            subject=node.name,
        )
    if bound.kind == "unmeasured":
        return Refusal(
            code=RefusalCode.UNKNOWN_COLUMN,
            message=(f"How {spelled} reads unquoted here is not known. Write the name quoted, as it is stored."),
            subject=node.name,
        )
    if bound.kind == "ambiguous" and node.args.get("table") is not None:
        qualifier = node.args["table"].sql(dialect="oracle")
        return Refusal(
            code=RefusalCode.UNKNOWN_COLUMN,
            message=(f"{spelled!r} is qualified by {qualifier}, a name more than one source of this part of the query "
                     "goes by as Oracle reads names. Give each source an alias of its own."),
            subject=spelled,
        )
    if bound.kind == "ambiguous":
        return Refusal(
            code=RefusalCode.UNKNOWN_COLUMN,
            message=(f"{spelled!r} names a column of more than one table this part of the query reads. Qualify it "
                     "with the alias of the table you mean."),
            subject=spelled,
        )
    if bound.kind == "alike":
        return Refusal(
            code=RefusalCode.UNMODELLED_SOURCE,
            message=(f"{spelled!r} is read in a part of the query where two sources are written alike but for quoting, "
                     "which this engine does not tell apart. Give each source an alias of its own."),
            subject=spelled,
        )
    if bound.kind == "unreadable":
        return Refusal(
            code=RefusalCode.UNMODELLED_SOURCE,
            message=(f"{spelled!r} is read through a source whose own parts this engine cannot read, so which column "
                     "it reads cannot be told. Write that source as a plain query over the listed tables."),
            subject=spelled,
        )
    return _unknown_column(node.name)  # `missing`: its qualifier's source has no such column


def oracle_type_names(ast: exp.Expression) -> list[str]:
    """Every type the statement names that is no type sqlglot models, unqualified, as written (`CAST(x AS SHAPE_T)`,
    `JSON_VALUE(... RETURNING SHAPE_T)`): a type the schema can define, whose MAP or ORDER member Oracle runs to order
    or compare its objects (measured on Oracle Free 23). A type named with a schema is refused outright
    (`_schema_type`)."""
    found = []
    for node in ast.find_all(exp.DataType):
        kind = node.args.get("kind")
        if node.this is exp.DataType.Type.USERDEFINED and isinstance(kind, str) and "." not in kind:
            found.append(kind)
    return found


def oracle_called_names(ast: exp.Expression) -> frozenset[str]:
    """The names an Oracle statement may call beyond those `called_names` reads, as called names: each type
    `oracle_type_names` reads (`oracle_called_part`). Raises `UnreadableCalls` where Oracle's fold of one is not
    known."""
    return frozenset(oracle_called_part(kind) for kind in oracle_type_names(ast))


def check_oracle_sent(tree: exp.Expression, decided: exp.Expression, visible: dict[str, set[str]], policy, columns,
                      placeholders, *, policys: bool, computed: frozenset = frozenset()) -> Refusal | None:
    """The statement as it is sent to Oracle, read again: every table it reads is one the statement as decided
    (`decided`) reads, as Oracle reads its name; and, bound again (`oracle_bindings`), every name binds to a granted
    column the policy neither denies nor masks as stored and the source does not compute on read (`computed`, the
    names Oracle stores), to a source's output, a select alias or a word Oracle answers, or is one of the placeholders
    a row filter is held out of the tree by. A rewrite that reads anything else is refused as the policy's
    (`policys`), else as the statement's."""
    if not isinstance(tree, exp.Query):
        return None
    read = {engine_parts(table, "oracle") for table in base_tables(decided, "oracle")}
    for table in base_tables(tree, "oracle"):
        if engine_parts(table, "oracle") not in read:
            return Refusal(
                code=RefusalCode.POLICY_TARGET_UNSUPPORTED if policys else RefusalCode.UNKNOWN_TABLE,
                message=(f"Sent to Oracle, this query would read {table.sql(dialect='oracle')}, a table the statement as "
                         "decided does not read by that name, so it is not sent."),
                subject=object_key(table),
            )
    bindings = oracle_bindings(tree, columns, ORACLE_ANSWERED, oracle_aliases)
    for node in [*tree.find_all(exp.Column), *tree.find_all(exp.Var)]:
        bound = bindings.get(id(node))
        if is_marked(node, DECIDED) and not _binds_as_decided(node, bound, marked(node, DECIDED)):
            return Refusal(
                code=RefusalCode.POLICY_TARGET_UNSUPPORTED if policys else RefusalCode.UNKNOWN_COLUMN,
                message=("Sent to Oracle, this query would read a name it writes as another column than the statement "
                         "as decided reads, so it is not sent."
                         + (" This is the access policy's rewrite, not the statement." if policys else "")),
                subject=node.sql(dialect="oracle"),
            )
        if bound is None or bound.kind in ("output", "alias", "answered", "joined"):
            continue
        if bound.kind == "column" and bound.column in visible.get(bound.table, ()) \
                and not policy.masks(bound.table, bound.column) and not policy.denies(bound.table, bound.column) \
                and (bound.table, bound.column) not in computed:
            continue
        if bound.kind == "unbound" and node.args.get("table") is None and node.name in placeholders:
            continue
        spelled = node.sql(dialect="oracle")
        if policys:
            return Refusal(
                code=RefusalCode.POLICY_TARGET_UNSUPPORTED,
                message=("The access policy's rewrite of this statement would read, sent to Oracle, a name the statement "
                         "as decided does not read that way, so it is not sent. This is the policy's rewrite, not the "
                         "statement."),
                subject=spelled,
            )
        return _binding_refusal(node, bound, visible, "oracle") or _unseen_name(spelled)
    return None


# What each name of the statement as decided binds to, kept on its node through every rewrite (`mark_decided`); which
# occurrence of a source each FROM entry is, kept on its node and carried onto the access policy's derived table that
# replaces a table; and the table each of the policy's derived tables reads (`rls.apply_row_and_mask`). Each is a mark
# (`marks`), read only as one.
DECIDED = "mnemiq_decided_binding"
OCCURRENCE = "mnemiq_occurrence"
POLICYS = "mnemiq_policys_table"
_FROM_ENTRIES = (exp.Table, exp.Subquery, exp.Lateral, exp.Unnest)


def mark_decided(ast: exp.Expression, columns) -> None:
    """Number each FROM entry of `ast`, each occurrence of a source its own, and keep on each name what Oracle binds it
    to there (`oracle_bound`), the occurrence it is read through and the occurrence that holds the column it reads
    (`_supplier`), so what is sent after any rewrite is held to them (`check_oracle_sent`)."""
    for index, node in enumerate(ast.find_all(*_FROM_ENTRIES)):
        mark(node, OCCURRENCE, index)
    bound = oracle_bound(ast, columns)
    for node in [*ast.find_all(exp.Column), *ast.find_all(exp.Var)]:
        binding = bound.get(id(node))
        if binding is None:
            continue
        reached = _supplier(binding) if binding.kind == "column" else None
        mark(node, DECIDED, (binding.kind, binding.table, binding.column, _occurrence(binding.source),
                             _occurrence(reached)))


def _occurrence(node: exp.Expression | None) -> int | None:
    return marked(node, OCCURRENCE)


def _policys(via: exp.Expression | None) -> str | None:
    """The table the access policy's derived table reads, where `via` (an output's source) is one."""
    if isinstance(via, exp.Select) and isinstance(via.parent, exp.Subquery):
        via = via.parent
    return marked(via, POLICYS)


def _binds_as_decided(node: exp.Expression, bound: OracleBinding | None, decided: tuple) -> bool:
    """Whether a name of the statement as decided binds, in what is sent, as it did there: to the same thing, through
    the same occurrence of its source; and, where it read a base table's column, held by the same occurrence of the
    table (`_supplier`), which may be the policy's derived table that replaced it, projecting the column (masked as
    NULL where the policy masks it), directly or through the stars of the statement's own derived tables and CTEs over
    it. Never to the output of a policy's derived table where it read anything else."""
    if bound is None:
        return False
    kind, table, column, at, reached = decided
    if kind in ("column", "output") and _occurrence(bound.source) != at:
        return False
    if (bound.kind, bound.table, bound.column) == (kind, table, column):
        if kind == "output":
            return _policys(bound.via) is None
        if kind == "column":
            return _occurrence(_supplier(bound)) == reached
        return True
    if kind == "column" and bound.kind == "output":
        name = resolve_identifier(node.this, "oracle") if isinstance(node, exp.Column) else node.name
        supplier = _supplier(bound)
        return (name == column and supplier is not None and marked(supplier, POLICYS) == table
                and _occurrence(supplier) == reached)
    return False


def _supplier(bound: OracleBinding) -> exp.Expression | None:
    """The FROM entry holding what a name bound as `bound` reads, by the reading that binds it (`bound.through`): the
    access policy's derived table whose projection it reads, or the base table whose column it reads; None where it
    reads a projection of anything else, or through no FROM entry the binding names."""
    last = bound.through[-1] if bound.through else None
    if isinstance(last, exp.Subquery) and is_marked(last, POLICYS):
        return last
    return last if bound.kind == "column" and isinstance(last, exp.Table) else None


def _unseen_name(spelled: str) -> Refusal:
    return Refusal(
        code=RefusalCode.UNKNOWN_COLUMN,
        message=(f"{spelled!r} is no column of a table this part of the query can see, and on Oracle such a name runs "
                 "a function of that name or is no column at all. A derived table or a WITH query does not see the "
                 "tables of the query it sits in, and a query with no FROM sees none. Use only the listed tables and "
                 "columns, each in the part of the query that reads its table."),
        subject=spelled,
    )


def _unbound_qualifier(received: exp.Expression) -> Refusal | None:
    """The refusal of the first name whose qualifier names no source the name can see (`unbound_qualifiers`); where the
    qualifier is the table an UPDATE or a DELETE writes, by its name or its alias, refused as that: in the write's own
    SET, WHERE or RETURNING the binding read here does not place a write's own table, so such a name is never read as
    its column there; in a query inside them it is read through the name that table goes by (`unbound_qualifiers`)."""
    unbound = unbound_qualifiers(received, "oracle")
    written = _written_table_names(received)
    for column in received.find_all(exp.Column):
        if id(column) in unbound:
            spelled = column.sql(dialect="oracle")
            qualifier = column.args.get("table")
            if (written and column.args.get("db") is None and column.args.get("catalog") is None
                    and resolve_identifier(qualifier, "oracle") in written):
                return _written_table_qualifier_refusal(spelled, column.table)
            return _unbound_qualifier_refusal(spelled)
    return None


def _written_table_names(received: exp.Expression) -> frozenset[str]:
    """The names an UPDATE's or a DELETE's own table goes by, as Oracle reads them: its name and its alias."""
    table = received.this if isinstance(received, (exp.Update, exp.Delete)) else None
    if not isinstance(table, exp.Table):
        return frozenset()
    names = {resolve_identifier(table.this, "oracle"), resolve_identifier(table.args.get("alias"), "oracle")}
    return frozenset(name for name in names if name is not None)


def _written_table_qualifier_refusal(spelled: str, qualifier: str) -> Refusal:
    return Refusal(
        code=RefusalCode.UNKNOWN_COLUMN,
        message=(f"{spelled!r} qualifies a column with {qualifier!r}, the table this statement writes, in the "
                 "statement's own SET, WHERE or RETURNING, which this deployment does not accept there. Name the "
                 "column there without a qualifier; in a subquery, name it by the written table's alias, or by its "
                 "name where it has none. This is a limit of this deployment, not of your grants."),
        subject=spelled,
    )


def _unbound_qualifier_refusal(spelled: str) -> Refusal:
    return Refusal(
        code=RefusalCode.UNKNOWN_COLUMN,
        message=(f"{spelled!r} names no table or alias this part of the query can see, and on Oracle such a "
                 "name runs a function of that name or is no column at all. A derived table or a WITH query "
                 "does not see the tables of the query it sits in, a set operation's branch does not see "
                 "another branch's, a LATERAL sees only the tables before it, a join's ON only the tables "
                 "joined before it in its own join (a comma ends one), a query with no FROM sees none, and a "
                 "name of three parts names a table read with no alias (schema.table.column). Use only the "
                 "listed tables and columns, each qualified by an alias of its own query."),
        subject=spelled,
    )


def _schema_type(received: exp.Expression) -> Refusal | None:
    """The refusal of a type named with a schema (`CAST(x AS OTHER.T)`, `RETURNING OTHER.T`), which no source here
    places (measured on Oracle Free 23: a CAST to, and a JSON_VALUE returning, another schema's object type ran none of
    its code)."""
    for node in received.find_all(exp.DataType):
        kind = node.args.get("kind")
        if node.this is exp.DataType.Type.USERDEFINED and isinstance(kind, str) and "." in kind:
            return Refusal(
                code=RefusalCode.UNMODELLED_CALL,
                message=(f"{kind} is a type of a schema, and this engine cannot confirm what reading a value as that "
                         "type runs. Use a built-in type."),
                subject=kind,
            )
    return None


def check_unmodelled_calls(
    ast: exp.Expression,
    inventory: FunctionInventory | None = None,
    *dialects: str,
    called: frozenset[str] | None = None,
    also: frozenset[str] = frozenset(),
) -> Refusal | None:
    """Refuse a call this engine cannot model, because it cannot say what such a call reads.

    `check_access` re-checks every `exp.Table` against the identity's visible set, and the RLS
    rewrite wraps each one. A function in PROJECTION position produces no `exp.Table` at all,
    so both walk past it: measured, `SELECT customer_rows() AS x` and
    `SELECT pg_read_file('/etc/passwd')` were APPROVED with `tables=[]` for a caller granted
    only `claim`, while `SELECT id FROM customer` was correctly refused in the same run (M43).

    A **whitelist**, the same inversion `unrecognised_source` took for source shapes, and for
    the reason its docstring gives: enumerate dangerous functions and an unlisted one passes,
    with every review round finding another nobody thought of.

    The allowlist is sqlglot's whole function vocabulary, ACROSS DIALECTS, and that detail is
    the guard. The first version tested `isinstance(node, exp.Anonymous)`, which asks whether
    the ONE dialect being parsed happens to model the name. Production parses as `duckdb`
    (`Agent.dialect` from the adapter), sqlglot models `now` and `date_part` only under
    postgres, and so the first version refused `SELECT id FROM claim WHERE created_at < now()`
    -- measured through `decide`, on the shipped default. Its control test asserted the
    opposite while pinning `dialect="postgres"`, the one dialect where the claim held.

    Not a claim that an unknown call reads data. It is a claim that the decider cannot tell,
    and the decider's premise is that it sees every table a query reads. An opaque call makes
    that premise false, so the honest verdict is that this query cannot be decided.

    The allowlist alone was names, not identities: a UDF named `median` is modelled by sqlglot
    and passed. Measured through this function on the shipped default, with a macro in an
    attached read-only DuckDB file, `SELECT median(id) FROM claim` was APPROVED with
    `tables=['claim']` and returned an SSN from a table the identity was never granted. So did
    `SELECT count(*) FROM claim`, against a macro named `count_star` -- a name that appears in
    no spelling of that query, because it is DuckDB's binder name for `COUNT(*)`.

    `inventory` closes that, in the two shapes the leak comes in. A call reachable under its
    OWN name must be spelled, so `called_names` finds it however sqlglot rewrote the node, and
    the refusal names it. A call reachable under a BUILTIN's name is not derivable at all, and
    cannot happen unless the source defines a name a builtin also has -- so that case condemns
    the whole SOURCE, every statement against it, whether or not anything here looks like a
    call. `SELECT id + 1 FROM claim` was the measurement: no `exp.Func` node in it, `+` shadowed
    by a macro, and an SSN in the result.

    A third arrival, and it is the one that has to be written down rather than inferred: an
    inventory that was ASKED and could not answer carries the same empty `names` as one that
    answered "none", and reaches `_cannot_resolve` for it. `never_asked` does not, because that
    is every fixture and the state the engine shipped in -- without an inventory this is the
    allowlist alone, which is where it started.

    **WHICH SOURCES THAT ACTUALLY COVERS, because the paragraphs above read as if it were all of
    them.** Only an adapter implementing `user_functions` is asked -- that method alone decides
    `never_asked`; `virtual_columns` is a separate path, and an adapter missing it yields an
    empty opaque set rather than landing here. When this paragraph was written the DuckDB
    family was the only one asked, and it named `OracleAdapter` as the live adapter
    implementing neither, so an Oracle schema function called `median` passed here exactly as
    every source did before the inventory existed (M99).

    **Oracle answers both now**, at different times: `user_functions` at `ce4e16a`,
    `virtual_columns` three commits later at `77d24b0`. So every `names`-driven rule below
    applies to it. `binder_prefers_builtins` is True there, which rules out the coarse shadow
    arm and leaves two: `called & names`, and -- for any statement the scan cannot read at all
    -- the `UnreadableCalls` refusal, which fires whatever the scan returns. `adapters/oracle.py`
    records that second arm as the correction to a note of its own that framed the first as the
    only one.

    An adapter still implementing `user_functions` gets asked; one that does not gets
    `never_asked` and the bare allowlist, which remains the reason this is not fail-closed by
    default: that would refuse every call-bearing query on the adapters that cannot answer. The
    older Oracle exposure is filed as deployment preconditions M66 and M71, which
    `adapters/oracle.py` documents at length.

    `called`, where given, is what the statement calls as the source is handed it (`functions.called_in`), read in
    place of `called_names`' printing of `ast`: the statement as rendered, decided again.

    A call carrying a qualifier, where the source places qualified calls (`places_qualified`), is the source's to
    place, whatever name sqlglot models: refused below unless it places the call at no code of a user's, and Oracle's
    own members only where its allow-list names them (`adapters/oracle.py`, `ORACLE_ALLOWED`).

    On an Oracle target, `also` holds, as called names, the types the statement names that sqlglot does not model
    (`oracle_called_names`), asked of the source with its calls; and each such type (`oracle_type_names`) is refused
    unless a source asked about it by name says the schema defines no such type and no synonym of it reaches code of a
    user's.

    On a PostgreSQL target an operator named with its schema, `OPERATOR(other.+)`, is refused unless the schema is
    `pg_catalog` (`_names_pg_catalog`): it runs that schema's operator wherever the search path leads, and the source's
    answer below speaks only for the operators on the search path. On a DuckDB target every `OPERATOR(...)` is refused:
    DuckDB reads `a OPERATOR(other.+) b` as a call of a function named `other`, which a macro of that name answers
    (measured on DuckDB 1.5.4), and the statement spells no such call. And a source that runs code of its own no call
    names (`FunctionInventory.unnamed_code`: an operator, a cast, a domain's check, a type's own functions or an
    operator family's that this engine does not trust) answers nothing.
    """
    placing = inventory is not None and inventory.asked_names is not None and inventory.places_qualified
    try:
        placed_by_source = qualified_call_nodes(ast) if placing else {}
    except UnreadableCalls:
        placed_by_source = {}  # refused below, where the calls are read
    # The engine that runs the statement is the last dialect given (`decide` passes the parse dialect, then the target).
    target_is_oracle = bool(dialects) and _executes_on_oracle(dialects[-1])
    for call in ast.find_all(exp.Anonymous):
        name = str(call.this)
        known = resolve(name, quoted=False, dialect="oracle") if target_is_oracle else name.upper()
        if known in _KNOWN_FUNCTIONS or id(call) in placed_by_source:
            continue
        return Refusal(
            code=RefusalCode.UNMODELLED_CALL,
            message=(
                f"{name}() is a function this engine cannot model, so it cannot confirm what "
                "the query reads. Answer using only the listed tables and columns and "
                "standard SQL functions."
            ),
            subject=name,
        )
    operators = [node for node in ast.find_all(exp.Operator) if isinstance(node, exp.Operator)]
    if operators and dialects and _executes_on_postgres(dialects[-1]):
        for node in operators:
            operator = str(node.args.get("operator") or "")
            if not _names_pg_catalog(operator):
                return _operator_off_pg_catalog(operator)
    if operators and dialects and _executes_on_duckdb(dialects[-1]):
        return _operator_on_duckdb(str(operators[0].args.get("operator") or ""))

    inventory = inventory if inventory is not None else FunctionInventory.never_asked()
    if inventory.unsupported_release:
        return _release_unsupported(inventory.unsupported_release)
    if inventory.asked and not inventory.available:
        # Asked and could not answer, which is not the same as answering "none" -- and the
        # empty `names` an `unavailable` inventory carries would otherwise fall through every
        # test below and clear the statement. The collapse this type exists to prevent, in the
        # guard written to use it: measured, a raising `user_functions()` on a source holding a
        # `median` macro left `SELECT median(id) FROM claim` approved.
        if inventory.unanswered:
            return source_not_answering(inventory.unanswered_question, inventory.reason)
        return _cannot_resolve(inventory)
    if inventory.unnamed_code:
        return _runs_unnamed_code(sorted(inventory.unnamed_code)[0])
    # On an Oracle target, a call carrying a qualifier runs what the qualifier names, whatever builtin shares its bare
    # name: only a source asked about the call can place it (`places_qualified`, below). With no inventory, or one
    # answering for the whole source, nothing placed it, so it is refused before anything below can clear it.
    types = oracle_type_names(ast) if target_is_oracle else []
    if inventory.asked_names is None and target_is_oracle:
        try:
            qualified = sorted(name for name in called_names(ast, *dialects) if split_qualified(name))
        except UnreadableCalls:
            return _cannot_resolve(inventory, unreadable=True)
        for name in qualified:
            return _unplaced(name)
        for kind in types:
            return _unplaced_type(kind)
    # A whole-source answer naming nothing clears every statement. A narrow one (M101) says only
    # that none of the names it was ASKED about is defined, so it clears nothing until the
    # statement's own calls are known to be among them.
    if inventory.asked_names is None and not (inventory.names or inventory.unresolvable):
        return None

    if inventory.may_shadow_a_builtin:
        # No `exp.Func` test in front of this, deliberately, and that absence is the fix for a
        # leak this function's first version had. `exp.Add`, `exp.DPipe` and `exp.AtTimeZone`
        # are not `exp.Func` subclasses, while DuckDB lists `+`, `||` and `timezone` as
        # internal functions a macro can shadow -- measured, `SELECT id + 1 FROM claim` was
        # APPROVED and returned an SSN with a `"+"` macro in the source. Enumerating the node
        # types that bind to a catalogue entry is the blocklist this codebase keeps refusing to
        # write; proving a statement CALL-FREE is as hard as naming its calls, so a source
        # whose names cannot be trusted answers nothing.
        return _cannot_resolve(inventory)

    try:
        called = ((called if called is not None else called_names(ast, *dialects)) | also
                  | frozenset(oracle_called_part(kind) for kind in types))
    except UnreadableCalls:
        # Cannot enumerate, so cannot clear. The same verdict as shadowing, and for the same
        # reason -- an empty set read as "no calls" would clear all of them -- but its own
        # sentence: this one is about THIS statement, and blaming the adapter for it would
        # send the deployer to fix a catalogue method that is working.
        return _cannot_resolve(inventory, unreadable=True)
    if not inventory.answers_for(called):
        # The answer was given for other names than this statement calls -- the decider asks
        # about exactly these, so this is two renderings disagreeing, and an unasked name is
        # nothing ruled out. The same verdict as an unreadable statement, for the same reason.
        return _cannot_resolve(inventory, unreadable=True)

    for kind in types:
        if oracle_called_part(kind) in inventory.names | inventory.unresolvable:
            return _unplaced_type(kind, defined=True)

    # UNRESOLVABLE FIRST, and with its own sentence. "Defined by this source itself" is false
    # of a synonym over a database link -- the source cannot see the target either -- and a
    # deployer told to rename their function will look for one that is not there.
    for name in sorted(called & inventory.unresolvable):
        return Refusal(
            code=RefusalCode.UNMODELLED_CALL,
            message=(
                f"{name}() reaches this source through a synonym it cannot resolve, so this "
                "engine cannot confirm what the query reads. Answer using only the listed "
                "tables and columns and standard SQL functions."
            ),
            subject=name,
        )

    for name in sorted(called & inventory.names):
        # Oracle's own code the allow-list leaves out has its own sentence: "defined by this source itself" is false
        # of UTL_HTTP.REQUEST, and a deployer told so will look for a function of theirs that is not there.
        made = ("is Oracle's own code, which mnemiq does not allow" if name in inventory.oracle_code
                else "is defined by this source itself")
        return Refusal(
            code=RefusalCode.UNMODELLED_CALL,
            message=(
                f"{name}() {made}, so this engine cannot confirm "
                "what the query reads. Answer using only the listed tables and columns and "
                "standard SQL functions."
            ),
            subject=name,
        )
    # A call qualified by a schema or a package runs what the qualifier names, whatever builtin
    # shares its bare name: decided only where the source placed it (`places_qualified`) at no
    # code of a user's, and refused otherwise.
    if inventory.asked_names is not None and not inventory.places_qualified:
        for name in sorted(name for name in called if split_qualified(name)):
            return _unplaced(name)
    return None


def _executes_on_oracle(dialect) -> bool:
    return isinstance(dialect, str) and dialect.lower() == "oracle"


def _executes_on_postgres(dialect) -> bool:
    return isinstance(dialect, str) and dialect.lower() in ("postgres", "postgresql")


def _executes_on_duckdb(dialect) -> bool:
    return isinstance(dialect, str) and dialect.lower() == "duckdb"


def _names_pg_catalog(operator: str) -> bool:
    """Whether `OPERATOR(<operator>)`, as the statement is sent, runs an operator `pg_catalog` holds, where nothing but
    a superuser makes one: an operator with no schema, which PostgreSQL resolves on the search path as it resolves a
    bare symbol, `pg_catalog` searched first; or one whose schema is `pg_catalog`, unquoted in any case of its letters,
    which PostgreSQL folds to lower case, or quoted as stored. A symbol holds no dot, so the schema is all before the
    one dot there is; two dots or more name no schema here."""
    if "." not in operator:
        return True
    schema, _, symbol = operator.partition(".")
    schema, symbol = schema.strip(), symbol.strip()
    if not symbol or "." in symbol or '"' in symbol:
        return False
    return schema == '"pg_catalog"' or (schema.isascii() and schema.lower() == "pg_catalog")


def _operator_off_pg_catalog(operator: str) -> Refusal:
    """The refusal of an operator named with a schema other than `pg_catalog`."""
    return Refusal(
        code=RefusalCode.UNMODELLED_CALL,
        message=(
            f"OPERATOR({operator}) runs an operator of a schema other than pg_catalog, which this engine cannot "
            "model, so it cannot confirm what the query reads. Write the operator itself, without OPERATOR(), or "
            "answer using only the listed tables and columns and standard SQL functions."
        ),
        subject=operator,
    )


def _operator_on_duckdb(operator: str) -> Refusal:
    """The refusal of `OPERATOR(...)` on DuckDB, which runs it as a call of the function its qualifier names."""
    return Refusal(
        code=RefusalCode.UNMODELLED_CALL,
        message=(
            f"OPERATOR({operator}) is read by DuckDB as a call of a function, which this engine cannot model, so it "
            "cannot confirm what the query reads. Write the operator itself, without OPERATOR(), or "
            "answer using only the listed tables and columns and standard SQL functions."
        ),
        subject=operator,
    )


def _runs_unnamed_code(code: str) -> Refusal:
    """The refusal of every statement against a source running code of its own that no call names (`unnamed_code`),
    saying what was checked (`mnemiq.adapters.pg_functions.unnamed_user_code`). The source's own configuration, which no
    attempt changes, as for a name defined like a builtin (`_cannot_resolve`)."""
    return Refusal(
        code=RefusalCode.UNRESOLVABLE_CALLS,
        message=(
            f"This source has the {code}, which PostgreSQL runs for a query whose values call for it, with no function "
            "named, and which this engine does not trust. It trusts an operator, a cast, a domain's check, a type's "
            "own functions, and an operator family's support functions and the operators it holds, only where every "
            "function and operator each runs, an operator's estimators, negator and commutator included, and every "
            "function and operator those depend on, is PostgreSQL's own, made when the cluster was initialized, or a "
            "superuser's: a function written in C or internal, not an aggregate, or one whose whole body, kept as "
            "text, applies one operator, named with its schema, to its two arguments, trusted as that operator is. "
            "Anything else made later that they depend on must be a type, cast, schema, collation or their extension; "
            "an operator made later must be a superuser's, and a cast made later must be between two types a "
            "superuser owns. Not trusted behind any of them: any other function written in SQL or PL/pgSQL; "
            "PostgreSQL's own functions that run a statement given as text or read a relation named by an argument, "
            "under any name; an aggregate other than PostgreSQL's own; a table or a view. So this engine cannot "
            "confirm what this query executes against it. No query can be decided against this source."
        ),
        subject=code,
    )


def _release_unsupported(release: str) -> Refusal:
    """The refusal of every statement against a PostgreSQL source on a release older than this engine reads
    (`FunctionInventory.unsupported_release`): the operator's to change, which no rewrite of the statement mends."""
    return Refusal(
        code=RefusalCode.UNRESOLVABLE_CALLS,
        message=(
            f"This source runs {release}, and this engine needs PostgreSQL 14 or later: it reads what a query runs on "
            "PostgreSQL, the functions, operators, casts, domain checks and types a statement reaches, from catalogue "
            "columns release 14 added. So it cannot confirm what this query executes against it. No query can be "
            "decided against this source until it runs PostgreSQL 14 or later."
        ),
        subject=release,
    )


def _unplaced(name: str) -> Refusal:
    """The refusal of a qualified call no source placed."""
    return Refusal(
        code=RefusalCode.UNMODELLED_CALL,
        message=(
            f"{name}() is qualified by a schema or a package, and this source could not "
            "say what it runs, so this engine cannot confirm what the query reads. Answer "
            "using only the listed tables and columns and standard SQL functions, unqualified."
        ),
        subject=name,
    )


def _unplaced_type(kind: str, *, defined: bool = False) -> Refusal:
    """The refusal of a type the schema may define: Oracle runs its MAP or ORDER member to order or compare its
    objects."""
    why = "is a type this source defines" if defined else "is a type no source here could say is built in"
    return Refusal(
        code=RefusalCode.UNMODELLED_CALL,
        message=(f"{kind} {why}, and reading a value as that type can run its code, so this engine cannot confirm what "
                 "the query runs. Use a built-in type."),
        subject=kind,
    )


def check_opaque_columns(ast: exp.Expression, opaque, dialect: str | None = None,
                         columns: dict[str, set[str]] | None = None) -> Refusal | None:
    """Refuse a column whose stored expression this engine cannot attribute.

    A virtual column runs user code on read, and the statement never names it. MEASURED on
    Oracle: `leaked AS (vc_udf(id))` over a function reading another table, and
    `SELECT id, leaked FROM vc_t` returned an SSN from a table the identity was never granted.
    `check_unmodelled_calls` walks call nodes and sees none; `called_names` reads the rendered
    text and sees none; `check_access` sees a column the snapshot lists and passes it.

    Third time this codebase has met code reached with no call in the text -- after `count(*)`
    binding a macro named `count_star`, and `SELECT id + 1` binding one named `+`. The first two
    were answered by asking the source a different question rather than enumerating shapes, and
    so is this: `opaque` comes from the source's own dictionary.

    REPAIRABLE, unlike the other arrivals at this code. Selecting a different column is a real
    rewrite, and the message names the one to avoid.

    On Oracle (`dialect`, the engine that runs it) a column is the one Oracle reads, never a
    spelling: a name Oracle binds to a column of a base table (`oracle_bound`) is that table's
    column of that stored name, and any other name, and a join key, the stored name Oracle looks it
    up by (`identifiers.reference_name`); each table and column is compared with `opaque`, which
    Oracle's dictionary reports by the names it stores, as they are.
    """
    if isinstance(opaque, Unanswered):
        return source_not_answering("which of its columns are computed", opaque.reason)
    if opaque is None:
        # ASKED and could not answer. Every column could be computed by an expression nobody can
        # read, and `check_access` passes a listed column, so there is nothing else looking.
        # Retried rather than final: `decide` re-reads the catalogue on every attempt.
        return Refusal(
            code=RefusalCode.UNRESOLVABLE_CALLS,
            message=(
                "This source could not say which of its columns are computed, so this engine "
                "cannot confirm what reading them executes. Try again."
            ),
            repairable_override=True,
        )
    if not opaque:
        return None
    tables = base_tables(ast, dialect)
    referenced = {object_key(t) for t in tables}
    # Scope-aware, like `check_access` and `check_cls`. A flat alias map keyed on the written
    # case let `SELECT Q.leaked FROM vc_t Q` through while refusing the lowercase spelling, and
    # one alias meaning two tables across UNION branches changed the verdict with branch order.
    # The schema a derived star is read through (M181): the caller's (the grant's and the
    # policy's columns, from `known_columns`) with the catalogue's pairs beside it, so a virtual
    # column reached through `(SELECT * FROM plain JOIN vc_t) d` binds to the table that
    # computes it rather than to a table the schema does not list, which would take any name.
    # What the caller's schema lists in full stays so (M215): read as listed from the grant alone,
    # `plain` before `vc_t` would settle `leaked` on plain, which computes nothing.
    schema = KnownColumns({table: set(names) for table, names in (columns or {}).items()})
    schema.complete, schema.schemas = getattr(columns, "complete", frozenset()), getattr(columns, "schemas", {})
    for table, name in opaque:
        schema.setdefault(table, set()).add(name)
    named: set[int] = set()  # columns bound to a CTE's or derived table's own named projection
    resolved = column_tables(ast, dialect, schema, named=named)
    oracle = (dialect or "").lower() == "oracle"
    fold = (lambda name: name) if oracle else str.lower
    computed = opaque
    bound = oracle_bound(ast, columns or {}) if oracle else {}
    # Each table by the name the engine reads it as: on Oracle the stored name its reference folds to (its name part,
    # `engine_parts`), as the dictionary reports it; elsewhere folded.
    read_as: dict[str, set[str]] = {}
    for table in tables:
        parts = engine_parts(table, dialect) if oracle else None
        read_as.setdefault(object_key(table), set()).add(parts[-1] if parts else fold(object_key(table)))

    def reads(table: str, name: str) -> bool:
        return any((as_read, name) in computed for as_read in read_as.get(table, {fold(table)}))

    def refuse(name: str, why: str, repair: str) -> Refusal:
        return Refusal(
            code=RefusalCode.UNRESOLVABLE_CALLS,
            message=(
                f"{name!r} is computed by an expression this source stores and this engine "
                f"cannot attribute, so it cannot confirm what {why} executes. {repair}"
            ),
            subject=name,
            repairable_override=True,
        )

    # A JOIN KEY is not an `exp.Column`, and it reads the column all the same. `USING (leaked)`
    # names it as a bare identifier, and a NATURAL join names nothing at all -- both evaluate the
    # expression per row, and whether rows match leaks its value a bit at a time. Measured: both
    # passed a guard that walked only column nodes, while `WHERE leaked = 'x'` was refused, which
    # is the same channel one syntax over.
    for join in ast.find_all(exp.Join):
        for key in join.args.get("using") or ():
            name = fold(reference_name(key, dialect)) if hasattr(key, "name") else str(key).lower()
            for table in referenced:
                if reads(table, name):
                    return refuse(name, "joining on it", "Join on a different column.")
        if (join.args.get("method") or "").upper() == "NATURAL":
            # It names no column, so there is nothing to check against: the keys are whatever the
            # two tables share. Any opaque column on a table in this statement could be one.
            # Lowercased, like the USING arm and the column loop. `opaque` keys arrive
            # lowercase from the adapter and an Oracle query naturally writes `FROM VC_T`, so
            # comparing raw let the uppercase spelling through -- the case that source actually
            # produces, while the lowercase one was refused.
            lowered = {as_read for t in referenced for as_read in read_as.get(t, {fold(t)})}
            for table, column in sorted(opaque):
                if fold(table) in lowered:
                    return refuse(column, "a NATURAL join on this table",
                                  "Join with an explicit ON or USING naming the columns.")

    for column in ast.find_all(exp.Column):
        # A qualifier names the table directly; without one, any table in scope could own it,
        # and an opaque column anywhere in scope is one this statement may be reading. On Oracle, for a
        # name Oracle binds to a base table's column, that column by its stored name and the table the
        # shared binding bound it to (`bound_tables`): where the two readings differ, both count.
        name = fold(reference_name(column.this, dialect))
        binding = bound.get(id(column))
        if binding is not None and binding.kind == "column":
            asked = [(table, name) for table in bound_tables(column, resolved, referenced, named)]
            asked.append((binding.table, fold(binding.column)))
        else:
            asked = [(table, name) for table in candidate_tables(column, resolved, referenced, named)]
        for table, read in asked:
            if reads(table, read):
                return refuse(read, "reading it", "Answer without that column.")
    return None


def source_not_answering(asked: str, reason: str) -> Refusal:
    """The source did not answer a catalogue question the decider put (M180): an outage, refused
    as the proof seam refuses one, SOURCE_UNAVAILABLE, which no rewrite mends and the agent
    reports as the source being down after one model call. The reason kept is the fault's type
    (M94)."""
    return Refusal(
        code=RefusalCode.SOURCE_UNAVAILABLE,
        message=(f"The source did not answer when asked {asked}, so this query could not be "
                 "checked against it. That is not about the query. Try again, and tell the "
                 "operator if it persists; the server log has the source's error."),
        source_detail=reason or None,
    )


def _cannot_resolve(inventory: FunctionInventory, *, unreadable: bool = False) -> Refusal:
    """Nothing here can be attributed, so nothing here can be decided.

    Several ways to arrive, and each gets its OWN SENTENCE, because a refusal that sends the
    reader to the wrong place is worse than a vague one. Sharing an owner is not enough to
    share a sentence: two of these are the source failing, and "it would not name its builtins"
    and "it would not name its own functions" are found by looking in different places.

      * the source defines a name it also lists as a builtin -- the DEPLOYER renames it
      * the adapter has no `builtin_functions` -- its AUTHOR implements it
      * it has one and the call raised -- the SOURCE is the problem, and it may be transient
      * `user_functions` itself raised -- likewise, and earlier
      * this one statement would not render -- about the STATEMENT, not the source at all

    Worth RETRYING, and saying so with `repairable_override`: the statement that would not
    render, since a rewrite can fix it, and both catalogue calls that RAISED, since `decide`
    re-asks the source on every attempt and a blip resolves itself. Not worth retrying: a source
    that redefines a builtin's name, and an adapter with no `builtin_functions` at all. Neither
    is a thing an attempt of ours changes, and the loop stops on them (M98).

    Two of them were caught borrowing another's sentence, and both times the effect was to send
    someone to fix working code. That is the failure this list is arranged against.
    """
    if unreadable:
        # "defines functions of its own" is FALSE where only `unresolvable` is populated -- a
        # synonym over a database link is not the source's function, and the source cannot see
        # its target either. Widening the gate to `names or unresolvable` made this arm
        # reachable in that state, and a deployer reading it goes looking for a UDF that does
        # not exist. The same argument the sibling arm's own sentence rests on.
        has_own = bool(inventory.names)
        why = (
            "this source defines functions of its own"
            if has_own
            else "this source has names this engine cannot resolve"
        )
        return Refusal(
            code=RefusalCode.UNRESOLVABLE_CALLS,
            message=(
                "This query could not be rendered, so this engine cannot confirm which "
                f"functions it asks the source for, and {why}. "
                "Answer using only the listed tables and columns and standard SQL."
            ),
            # The one arrival that is about the STATEMENT, so the one a rewrite can fix -- and
            # the message asks for one. The code alone would send it to the no-retry path with
            # the other arrivals, under a card saying rephrasing will not help.
            repairable_override=True,
        )
    if not inventory.available:
        # Retried, because it may be transient and `decide` re-asks the source on every attempt
        # (`inventory_from` reads LIVE, not from the snapshot). A single blip should not tell a
        # caller to page an operator. If it is not a blip the attempts run out and it says so.
        return Refusal(
            code=RefusalCode.UNRESOLVABLE_CALLS,
            message=(
                f"This source could not say {inventory.unanswered_question}, so this engine cannot "
                "confirm what this query executes against it."
            ),
            repairable_override=True,
        )
    shadowed = sorted(inventory.names & inventory.builtins) if inventory.builtins else []
    if shadowed:
        # The source's own configuration. Every attempt lands here until someone renames it.
        detail = f"This source defines {shadowed[0]!r} under a name it also lists as a builtin"
        retry = False
    elif inventory.builtins_asked:
        # ASKED and failed, so the same call that raised is made again next attempt -- the same
        # argument as the `user_functions` arrival above, which is why leaving this one out was
        # a contradiction rather than a nuance.
        detail = ("This source defines functions of its own and could not say which names are "
                  "its builtins")
        retry = True
    else:
        # The adapter has no such method, which is not a thing an attempt changes.
        detail = ("This source defines functions of its own and was never asked which names are "
                  "its builtins")
        retry = False
    return Refusal(
        code=RefusalCode.UNRESOLVABLE_CALLS,
        message=(
            f"{detail}, so this engine cannot confirm what this query executes against it. "
            + ("Try again." if retry else "No query can be decided against this source.")
        ),
        subject=shadowed[0] if shadowed else None,
        repairable_override=True if retry else None,
    )

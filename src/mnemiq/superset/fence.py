"""In Superset mode, a table read that a row rule may apply to is read through a derived table ending in OFFSET 0
(ROWNUM > 0 on Oracle), the fence:

- PostgreSQL: `(SELECT * FROM <table> OFFSET 0) AS <alias>`
- Oracle: `(SELECT * FROM <table> WHERE ROWNUM > 0) <alias>`

The derived table reads every row of its table (`OFFSET 0` and `ROWNUM > 0` keep every one), and the columns
`SELECT *` gives. So on Oracle a statement or a made dataset naming a column the table keeps INVISIBLE fails with
ORA-00904 once that table is read through the fence, when Oracle runs it: Superset's dry run of a statement does not
send it to the database, so it passes there. A build runs a dataset's fenced SQL under a filter that keeps no row
(`SupersetSqlAdapter.confirm_resolves`) before it makes the dataset, whose step then fails, or rewrites an earlier
one, which is then left as built.

The fence's alias is the table's own, or, for a table with none, the table's name as written, so each name the
statement qualifies by it names the same columns.

`fence` puts the fence around the table reads a caller chooses, in the text as written: only each such table's
reference changes, nothing else is printed again. `unfence` takes it away again, for the deciders, which read each
table as itself: SQL that Superset holds, a virtual dataset's, is read through `unfence` (`names.from_superset`).

Where the fence goes, and the cost of it, are the callers': each statement `SupersetSqlAdapter` sends, each table read
on which a row rule applies to the caller or mnemiq cannot tell whether one does; every table read of a virtual dataset
a build makes, always, since its viewers' rules are not the builder's to know.
"""

from __future__ import annotations

from collections.abc import Callable

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.tokens import TokenType

from mnemiq.sql.marks import parse, placed, token_places
from mnemiq.sql.scope import base_tables
from mnemiq.superset.names import RefusedStatement, UnreadableStatement, for_superset
from mnemiq.superset.settings import superset_dialect

__all__ = ["fence", "fence_text", "is_fence", "made_dataset_sql", "unfence"]

# The parts of a table's name, outermost first.
_PARTS = ("catalog", "db", "this")
# What a table fenced may carry: its name's parts and an alias of its own (no column list).
_FENCEABLE = frozenset({*_PARTS, "alias"})


def fence_text(table: str, alias: str, dialect: str) -> str:
    """The fence around `table`, a table's name as written, under `alias`, a name as written: the derived table each
    fenced read is sent as, in `dialect`."""
    if dialect == "oracle":
        return f"(SELECT * FROM {table} WHERE ROWNUM > 0) {alias}"
    return f"(SELECT * FROM {table} OFFSET 0) AS {alias}"


def is_fence(node: exp.Expression, dialect: str) -> bool:
    """Whether `node` is a fence as `fence_text` writes it: a derived table under an alias of its own (no column list)
    whose query is `SELECT *` from one table, named and nothing more, with `OFFSET 0` and nothing else on PostgreSQL,
    and `WHERE ROWNUM > 0` (ROWNUM unquoted) and nothing else on Oracle."""
    if not isinstance(node, exp.Subquery) or _given(node) != {"this", "alias"}:
        return False
    alias = node.args["alias"]
    if not isinstance(alias, exp.TableAlias) or _given(alias) != {"this"} or not isinstance(alias.this, exp.Identifier):
        return False
    select = node.this
    clause = "where" if dialect == "oracle" else "offset"
    if not isinstance(select, exp.Select) or _given(select) != {"expressions", "from_", clause}:
        return False
    if len(select.expressions) != 1 or not isinstance(select.expressions[0], exp.Star) \
            or _given(select.expressions[0]):
        return False
    source = select.args["from_"]
    if _given(source) != {"this"} or not _plain_table(source.this, aliased=False):
        return False
    if dialect == "oracle":
        condition = select.args["where"].this
        return (isinstance(condition, exp.GT) and _given(condition) == {"this", "expression"}
                and isinstance(condition.this, exp.Column) and _given(condition.this) == {"this"}
                and isinstance(condition.this.this, exp.Identifier) and not condition.this.this.args.get("quoted")
                and condition.this.this.name.upper() == "ROWNUM" and _zero(condition.expression))
    offset = select.args["offset"]
    return isinstance(offset, exp.Offset) and _given(offset) == {"expression"} and _zero(offset.expression)


def made_dataset_sql(sql: str) -> str:
    """The SQL a virtual dataset a build makes is sent with, and Superset then holds: `sql`, the plan's SELECT as the
    deciders read it, with each table named as Superset names it (`names.for_superset`) and every table it reads read
    through the fence (`fence`), whoever's rules apply. Raises as both do."""
    return fence(for_superset(sql), dialect=superset_dialect())


def fence(sql: str, *, dialect: str, fenced: Callable[[exp.Table], bool] = lambda table: True) -> str:
    """`sql`, one query, with each table it reads (`base_tables`, a CTE's reference and a table function left out) for
    which `fenced` answers True read through the fence (`fence_text`), where it stands in the text; a table already read
    through one is left as it is. Nothing else in the text changes.

    Raises `RefusedStatement`, saying how to repair it, where such a table is not read in a plain FROM or JOIN by its
    name and at most an alias (an ONLY, a sample, an alias's column list, a table in parentheses), and where the
    statement names a column by that table's schema too: no derived table answers to such a name. Raises
    `UnreadableStatement` for a text that is not one query, or whose fenced text would not read back as the statement
    with those tables fenced."""
    tree = _one_query(sql, dialect)
    chosen = [table for table in base_tables(tree, dialect)
              if isinstance(table.this, exp.Identifier) and not _in_a_fence(table, dialect) and fenced(table)]
    if not chosen:
        return sql
    if (named := _named_by_schema(tree, chosen)) is not None:
        raise RefusedStatement(f"the statement names the column {named.sql(dialect=dialect)} by its table's schema "
                               "too, which mnemiq does not send to Superset where a row rule may apply, so it was not "
                               "sent; alias the table and qualify the column by the alias")
    places = token_places(sql, dialect)
    spans: list[tuple[int, int, str]] = []
    for table in chosen:
        if not _plain_table(table, aliased=True) or not isinstance(table.parent, (exp.From, exp.Join)) \
                or table.parent.this is not table:
            named = exp.Table(**{part: table.args[part].copy() for part in _PARTS
                                 if isinstance(table.args.get(part), exp.Identifier)}).sql(dialect=dialect)
            raise RefusedStatement(f"mnemiq reads a table a row rule may apply to only through a derived table, and "
                                   f"could not for {named}, so the statement was not sent; read {named} in a plain "
                                   "FROM or JOIN, by its name and an alias alone")
        parts = [table.args[part] for part in _PARTS if table.args.get(part) is not None]
        first, name = placed(parts[0], places), placed(table.this, places)
        alias = table.args.get("alias")
        named_by = placed(alias.this, places) if alias is not None else name
        if first is None or name is None or named_by is None:
            raise UnreadableStatement("a table's name has no place in the text")
        end = named_by[1] if alias is not None else name[1]
        spans.append((first[0], end + 1, fence_text(sql[first[0]:name[1] + 1],
                                                    sql[named_by[0]:named_by[1] + 1], dialect)))
    out = sql
    for start, end, text in sorted(spans, reverse=True):
        out = out[:start] + text + out[end:]
    _reads_back(out, tree, chosen, dialect)
    return out


def _named_by_schema(tree: exp.Expression, chosen: list[exp.Table]) -> exp.Column | None:
    """A column `tree` names by the schema and name of a table in `chosen` (`shop.orders.id`), which no derived table
    answers to; None where there is none. A column whose qualifier names no such table (a field of a column, `t.x.f`)
    is not one."""
    named = {(table.db.casefold(), table.name.casefold()) for table in chosen if table.db}
    for column in tree.find_all(exp.Column):
        if column.args.get("db") is not None and (column.db.casefold(), column.table.casefold()) in named:
            return column
    return None


def unfence(sql: str, *, dialect: str) -> str:
    """`sql` with each fence (`is_fence`) read as the table it fences, under the fence's alias, where it stands in the
    text: `<table> AS <alias>` on PostgreSQL, `<table> <alias>` on Oracle; nothing else changes. `sql` itself where it
    holds no fence, or is no one query mnemiq can read."""
    try:
        tree = _one_query(sql, dialect)
    except UnreadableStatement:
        return sql
    fences = [node for node in tree.find_all(exp.Subquery)
              if is_fence(node, dialect) and isinstance(node.parent, (exp.From, exp.Join))]
    if not fences:
        return sql
    tokens = list(sqlglot.tokenize(sql, read=dialect))
    places = token_places(sql, dialect)
    spans: list[tuple[int, int, str]] = []
    for node in fences:
        span = _fence_span(node, sql, tokens, places, dialect)
        if span is None:
            return sql
        spans.append(span)
    out = sql
    for start, end, text in sorted(spans, reverse=True):
        out = out[:start] + text + out[end:]
    return out


def _fence_span(node: exp.Subquery, sql: str, tokens: list, places: dict,
                dialect: str) -> tuple[int, int, str] | None:
    """Where `node`, a fence, stands in `sql` (`tokens` its tokens), and the text that reads its table in its place;
    None where its tokens are not the fence's as `fence_text` writes them."""
    table = node.this.args["from_"].this
    parts = [table.args[part] for part in _PARTS if table.args.get(part) is not None]
    first, name, alias = placed(parts[0], places), placed(table.this, places), placed(node.args["alias"].this, places)
    if first is None or name is None or alias is None:
        return None
    starts = {token.start: index for index, token in enumerate(tokens)}
    ends = {token.end: index for index, token in enumerate(tokens)}
    begin, after, named = starts.get(first[0]), ends.get(name[1]), starts.get(alias[0])
    if begin is None or after is None or named is None or begin < 4:
        return None
    before = [token.token_type for token in tokens[begin - 4:begin]]
    if before != [TokenType.L_PAREN, TokenType.SELECT, TokenType.STAR, TokenType.FROM]:
        return None
    if dialect == "oracle":
        tail = [TokenType.WHERE, TokenType.VAR, TokenType.GT, TokenType.NUMBER, TokenType.R_PAREN]
    else:
        tail = [TokenType.OFFSET, TokenType.NUMBER, TokenType.R_PAREN]
    following = tokens[after + 1:named]
    kinds = [token.token_type for token in following]
    if kinds not in (tail, [*tail, TokenType.ALIAS]):
        return None
    table_text, alias_text = sql[first[0]:name[1] + 1], sql[alias[0]:alias[1] + 1]
    joined = f"{table_text} {alias_text}" if dialect == "oracle" else f"{table_text} AS {alias_text}"
    return tokens[begin - 4].start, alias[1] + 1, joined


def _reads_back(out: str, tree: exp.Expression, chosen: list[exp.Table], dialect: str) -> None:
    """Raise `UnreadableStatement` unless `out`, read as one query and each fence in it read as its table under the
    fence's alias, is `tree` with each table of `chosen` given an alias where it had none (its name as written), and
    each of them is now the table of a fence."""
    reread = _one_query(out, dialect)
    expected = tree.copy()
    chosen_ids = {id(table) for table in chosen}
    for mine, copied in list(zip(tree.walk(), expected.walk(), strict=True)):
        if id(mine) in chosen_ids and copied.args.get("alias") is None:
            copied.set("alias", exp.TableAlias(this=copied.this.copy()))
    if _tables_for_fences(reread, dialect) != _tables_for_fences(expected, dialect) + len(chosen) \
            or not _same(reread, expected):
        raise UnreadableStatement("the statement with its tables fenced does not read as the statement")


def _tables_for_fences(tree: exp.Expression, dialect: str) -> int:
    """Each fence in `tree` (`is_fence`, in a FROM or a JOIN) replaced, in place, by the table it reads under the
    fence's alias; how many were."""
    fences = [node for node in tree.find_all(exp.Subquery)
              if is_fence(node, dialect) and isinstance(node.parent, (exp.From, exp.Join))]
    for node in fences:
        table = node.this.args["from_"].this.copy()
        table.set("alias", node.args["alias"].copy())
        node.replace(table)
    return len(fences)


def _one_query(sql: str, dialect: str) -> exp.Expression:
    try:
        parsed = [tree for tree in parse(sql, read=dialect) if tree is not None]
    except SqlglotError as exc:
        raise UnreadableStatement("the statement does not parse") from exc
    if len(parsed) != 1 or not isinstance(parsed[0], exp.Query) or parsed[0].find(exp.Command) is not None:
        raise UnreadableStatement("the text is not one query")
    return parsed[0]


def _in_a_fence(table: exp.Table, dialect: str) -> bool:
    """Whether `table` is the one table a fence reads: its FROM's, of a query that is a fence's, in a FROM or a JOIN."""
    source = table.parent
    select = source.parent if isinstance(source, exp.From) else None
    subquery = select.parent if isinstance(select, exp.Select) else None
    return (isinstance(subquery, exp.Subquery) and is_fence(subquery, dialect)
            and isinstance(subquery.parent, (exp.From, exp.Join)))


def _plain_table(node: exp.Expression, *, aliased: bool) -> bool:
    """Whether `node` is a table named by its parts and nothing more, each a name, and, when `aliased`, at most an
    alias of its own with no column list."""
    if not isinstance(node, exp.Table) or _given(node) - (_FENCEABLE if aliased else frozenset(_PARTS)):
        return False
    if any(node.args.get(part) is not None and not isinstance(node.args[part], exp.Identifier) for part in _PARTS):
        return False
    alias = node.args.get("alias")
    return alias is None or (isinstance(alias, exp.TableAlias) and _given(alias) == {"this"}
                             and isinstance(alias.this, exp.Identifier))


def _zero(node: exp.Expression) -> bool:
    return isinstance(node, exp.Literal) and not node.is_string and node.this == "0"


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

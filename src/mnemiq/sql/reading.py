"""Where sqlglot's tree and DuckDB's reading part, the tree is re-read as DuckDB reads it, once,
before anything reads it: the guards, the typing rules, and the rendering of what runs.

A MAP literal's bare key is an expression to DuckDB, a column or a lambda's parameter, and
sqlglot parses it as a struct's key, an Identifier, which it writes back as a string. So
`SELECT map_keys(MAP {secret: 1})[1] FROM claim` read a hidden column past the grant check,
which walks Columns, and the plan's round trip to the target wrote `MAP {'secret': 1}`, a
string, so the statement run was not the statement checked (nothing leaked by that accident,
and `MAP {id: 1}[id]` answered for the string where the author asked for the column); a row
filter `list_transform(tags, x -> MAP {X: x}[x] IS NULL) = [true]` removed every row and
installed as `MAP {'X': x}[x] IS NULL` kept every row, the policy reversed (Codex's forty-third
review of #160, measured on DuckDB 1.5.4). Read as the Column it is, the key renders as
written, quoted or not, the grant check sees the read, the row filter's case guard reads a
lambda's parameter in another case as the reference it is, and the typing rules read the
column. A struct literal's key (`{X: tags}`) is a name to DuckDB and stays one. A key spelled
exactly as an enclosing lambda's parameter is that parameter, which DuckDB binds before any
column (measured: `list_transform([7], x -> MAP {x: 1}[7])` over a table with a column `x` reads
the parameter), so it becomes a Var, bare in the render and no Column to any guard; a parameter
spelled in another case stays a Column, and is refused as an unknown one, since DuckDB binds
it to a column of the folded name in a SELECT list where one is in scope.

The arrow parts the two readings the same way: sqlglot reads `a -> b` as a lambda inside any
call, DuckDB only inside the calls it hands a lambda to (`lambda_takers`) and as the JSON
extract anywhere else, so the arrow's left side is a column to the engine and a lambda's
parameter to every reader of the tree: with `secret` hidden, `SELECT concat(secret -> 1) FROM
claim` passed the grant check, which walks Columns, and DuckDB ran `json_extract(secret, 1)`,
raising with the hidden value quoted (M213, the review gate on round 54 of #160). Such a
Lambda becomes the `exp.JSONExtract` it is, its left side the Column, or the row of Columns,
DuckDB reads, so the grant check sees the read and the typing rules read the extract as they
read `json_extract(value, path)`.

One divergence no tree can undo: sqlglot reads a dotted MAP key, `MAP {x.region: 1}`, as its
last part alone, `region`, before any node exists, so the re-reading made it the base column
and `list_transform([{region: 'south'}], x -> MAP {x.region: 1}[region] IS NULL) = [false]`,
which removes every row (the key is the element's field), was installed as `MAP {region: 1}`
and kept every row, the policy reversed (Codex's forty-fourth review of #160). Such a key is
found in the text's tokens (`dotted_map_keys`) and the statement refused, with the spellings
sqlglot keeps in the advice: `MAP {(x.region): 1}`, or `MAP([x.region], [1])`.

sqlglot builds `exp.ToMap` over a Struct from DuckDB's `MAP {...}` syntax alone, so for a tree
parsed in any other dialect this is a no-op; the name says whose reading it restores.
"""

from __future__ import annotations

import logging
import re
import threading

import sqlglot
from sqlglot import exp
from sqlglot.errors import ErrorLevel, UnsupportedError
from sqlglot.tokens import TokenType

from mnemiq.sql.deadline import paused
from mnemiq.sql.marks import build_type, parse_one, placed
from mnemiq.sql.verdict import Refusal, RefusalCode

logger = logging.getLogger(__name__)

# The calls DuckDB hands a lambda to. Anywhere else `a -> b` is DuckDB's JSON extract, which
# sqlglot reads as a lambda inside a call's arguments or beside an operator (`list_contains(
# [region], attrs -> '$.a')`, `region = attrs -> '$.a'`: Codex's nineteenth review of #160), so a
# reader trusting the parse sees a statement the engine does not run, and the arrow's left side,
# a column to DuckDB, is a lambda's parameter to sqlglot: `concat(secret -> map_keys(MAP {secret:
# 1})[1])` read a hidden column through a key this module had made a Var (the review gate on
# round 54 of #160; DuckDB raises quoting the value).
LAMBDA_TAKERS_KNOWN = frozenset({"list_transform", "array_transform", "apply", "list_apply",
                                 "array_apply", "list_filter", "array_filter", "filter",
                                 "list_reduce", "array_reduce", "reduce"})
LAMBDA_TAKER_NODES = (exp.Transform, exp.ArrayFilter, exp.Reduce)
_TAKERS: frozenset[str] | None = None
_TAKERS_LOCK = threading.Lock()


def lambda_takers() -> frozenset[str]:
    """The calls DuckDB hands a lambda to, asked of the local reader's own catalogue
    (`duckdb_functions()`, a LAMBDA among the parameter types: eleven names on 1.5.4), the
    list above where the catalogue cannot be asked. A typed list missed `array_apply` and
    listed `list_sort`, `list_any_value` and `list_grade_up`, which take none (the review gate
    on the twentieth and twenty-first rounds of #160)."""
    global _TAKERS
    with paused(), _TAKERS_LOCK:  # a shared reader's wait is not the decider's work (M227)
        if _TAKERS is None:
            try:
                from mnemiq.duckdb_extensions import connect_duckdb

                rows = connect_duckdb(local_only=True).execute(
                    "SELECT DISTINCT lower(function_name) FROM duckdb_functions() "
                    "WHERE list_contains(parameter_types, 'LAMBDA')").fetchall()
                _TAKERS = frozenset(name for (name,) in rows) or LAMBDA_TAKERS_KNOWN
            except Exception:  # noqa: BLE001 -- the catalogue could not be asked: the typed list
                logger.warning("DuckDB's catalogue could not be asked which calls take a lambda; "
                               "the typed list stands in (M159)")
                _TAKERS = LAMBDA_TAKERS_KNOWN
        return _TAKERS


def arrow_read_as_a_lambda(node: exp.Expression) -> bool:
    """Whether sqlglot's Lambda is DuckDB's JSON arrow: a Lambda under anything but a call DuckDB
    hands a lambda to, or in any slot of such a call but the lambda's own, the second argument
    (`list_transform(secret -> ['$'], x -> x)` reads `secret` through the arrow in the list's
    slot, where the parent alone said lambda: the review gate on round 55 of #160)."""
    if not isinstance(node, exp.Lambda):
        return False
    parent = node.parent
    if isinstance(parent, LAMBDA_TAKER_NODES):
        return node is not parent.args.get("expression") and node is not parent.args.get("merge")
    if isinstance(parent, exp.Anonymous) and parent.name.lower() in lambda_takers():
        return len(parent.expressions) < 2 or parent.expressions[1] is not node
    return True


_OPENERS = (TokenType.L_PAREN, TokenType.L_BRACKET, TokenType.L_BRACE)
_CLOSERS = (TokenType.R_PAREN, TokenType.R_BRACKET, TokenType.R_BRACE)


def dotted_map_keys(sql: str, dialect: str | None) -> list[str]:
    """The dotted keys of the MAP literals in `sql` that sqlglot's parse loses, read off the text's
    tokens: after `MAP {` or a comma at the map's own depth, up to the colon, a key that is a
    chain of identifiers joined by dots and nothing else (`x.region`, `a.b.c`, `"x".region`).
    Any other key sqlglot keeps whole, `x[1].f`, `x.f(1)`, `claim.region::VARCHAR`, `(x.region)`,
    a CASE over a dotted name (the review gate on round 57 of #160, where a dot anywhere at the
    map's depth was flagged and each of these was refused)."""
    try:
        tokens = sqlglot.Dialect.get_or_raise(dialect or "duckdb").tokenize(sql)
    except Exception:  # noqa: BLE001 -- text the tokenizer refuses: the parser will say so
        return []
    found: list[str] = []
    stack: list[list] = []  # one frame per open bracket: [is a MAP brace, the key's tokens or None]
    for position, token in enumerate(tokens):
        kind = token.token_type
        if kind in _OPENERS:
            if stack and stack[-1][0] and stack[-1][1] is not None:
                stack[-1][1].append(token)  # a bracket or a parenthesis in the key: no chain of names
            is_map = kind == TokenType.L_BRACE and position > 0 and tokens[position - 1].token_type == TokenType.MAP
            stack.append([is_map, [] if is_map else None])
            continue
        if kind in _CLOSERS:
            if stack:
                stack.pop()
            continue
        if not stack or not stack[-1][0]:
            continue
        frame = stack[-1]
        if kind == TokenType.COLON and frame[1] is not None:
            if _dotted_chain(frame[1]):
                found.append(".".join(_spelled(k) for k in frame[1][::2]))
            frame[1] = None
        elif kind == TokenType.COMMA:
            frame[1] = []
        elif frame[1] is not None:
            frame[1].append(token)
    return found


# A bare identifier is whatever the tokenizer read as one (`TokenType.VAR`): the tokenizer has decided,
# in every script and spelling DuckDB takes (Codex's forty-fifth review of #160 found an ASCII-only
# class letting `MAP {é.region: 1}` through; the review gate then found a decomposed `é` and a name
# starting with a non-ASCII digit, which the tokenizer takes and a Unicode word class does not). A
# keyword the tokenizer typed as itself (`END`, `KEY`) is a name where it is spelled as a word. A
# string or a number literal is none.
_NAME = re.compile(r"^[^\W\d][\w$]*$")
_LITERALS = (TokenType.STRING, TokenType.NUMBER, TokenType.NATIONAL_STRING, TokenType.RAW_STRING,
             TokenType.HEREDOC_STRING, TokenType.BYTE_STRING, TokenType.BIT_STRING, TokenType.HEX_STRING,
             TokenType.UNICODE_STRING)


def _is_name(token) -> bool:
    return token.token_type in (TokenType.IDENTIFIER, TokenType.VAR) or (
        token.token_type not in (TokenType.DOT, *_LITERALS) and _NAME.match(token.text) is not None)


def _spelled(token) -> str:
    """A name as written: a quoted identifier with its quotes, so the advice parses."""
    return '"' + token.text.replace('"', '""') + '"' if token.token_type == TokenType.IDENTIFIER else token.text


def _dotted_chain(key: list) -> bool:
    """Whether a key's tokens are identifiers joined by dots and nothing else, the one shape sqlglot
    reduces to its last identifier: `x.region`, `a.b.c`, a quoted name among them."""
    if len(key) < 3 or len(key) % 2 == 0:
        return False
    names, dots = key[::2], key[1::2]
    return all(d.token_type == TokenType.DOT for d in dots) and all(_is_name(n) for n in names)


def map_struct(node: exp.ToMap) -> exp.Struct | None:
    """The struct a MAP literal is built from, through the bracket or the parentheses sqlglot
    wraps it in (`MAP {...}['b']`, `(MAP {...})`), or None where the map is spelled otherwise."""
    struct = node.this
    while isinstance(struct, (exp.Bracket, exp.Paren)):
        struct = struct.this
    return struct if isinstance(struct, exp.Struct) else None


def is_lambda_parameter(node: exp.Expression) -> bool:
    """Whether `node` references an enclosing lambda's parameter in its exact spelling: an
    Identifier (sqlglot's reading of a bare parameter), an unqualified Column, or the Var a MAP
    literal's key becomes here. A lambda sqlglot read out of DuckDB's JSON arrow declares
    nothing (`arrow_read_as_a_lambda`): its left side is a column to the engine."""
    if not isinstance(node, (exp.Identifier, exp.Column, exp.Var)) or node.args.get("table"):
        return False
    lam = node.find_ancestor(exp.Lambda)
    while lam is not None:
        if not arrow_read_as_a_lambda(lam) and node.name in {p.name for p in lam.expressions}:
            return True
        lam = lam.find_ancestor(exp.Lambda)
    return False


# Where an Identifier NAMES something, by the node it hangs from and the slot it fills there: a column's and a table's
# own parts, an alias and a column list, a CTE's name, a lambda's declared parameters, a field's name (the right of
# a dot), a call's name, a named argument's or a struct key's name (the value beside it is a value), a column or a
# JSON_TABLE column definition, a type, an INSERT's column list, a USING key (which the join-key rules read), a
# window's name where it is referenced, an ordinality name, a conflict target, a list comprehension's variable,
# a collation, a PIVOT's names. Derived from every slot sqlglot 30.29 fills with an Identifier over the test corpus
# and the constructs that reach each one; every slot not listed holds a value.
_NAME_SLOTS: dict[type, frozenset[str]] = {
    exp.Column: frozenset({"this", "table", "db", "catalog"}),
    exp.Table: frozenset({"this", "db", "catalog"}),
    exp.TableAlias: frozenset({"this", "columns"}),
    exp.Alias: frozenset({"alias"}),
    exp.Aliases: frozenset({"expressions"}),
    exp.CTE: frozenset({"alias"}),
    exp.Lambda: frozenset({"expressions"}),
    exp.Dot: frozenset({"expression"}),
    exp.Anonymous: frozenset({"this"}),
    exp.Kwarg: frozenset({"this"}),
    exp.PropertyEQ: frozenset({"this"}),
    exp.ColumnDef: frozenset({"this"}),
    exp.JSONColumnDef: frozenset({"this"}),
    exp.DataType: frozenset({"this", "kind", "expressions"}),
    exp.DataTypeParam: frozenset({"this", "expression"}),
    exp.Schema: frozenset({"this", "expressions"}),
    exp.Join: frozenset({"using"}),
    exp.Window: frozenset({"alias"}),
    exp.Unnest: frozenset({"offset"}),
    exp.OnConflict: frozenset({"conflict_keys", "constraint"}),
    exp.Comprehension: frozenset({"expression", "position"}),
    exp.Collate: frozenset({"expression"}),
    exp.Pivot: frozenset({"columns", "expressions"}),
}


def names_a_value(node: exp.Identifier) -> bool:
    """Whether an Identifier stands where the engine reads a value (a column, or a lambda's parameter), decided by
    the slot it fills (`_NAME_SLOTS`): `a` in `f(a => v)` and `y` in `v AS y` are names, `v` in both is a value.
    Three slots are names only in context: the head of a dotted name whose chain ends in a call (a qualified call's
    schema, which the call checks refuse or model) or that is a table's name; a window's own name in a WINDOW
    clause; a database link inside a table's name. An Identifier with no parent stands in no statement."""
    parent = node.parent
    if parent is None:
        return False
    key = node.arg_key
    for cls in type(parent).__mro__:
        if key in _NAME_SLOTS.get(cls, ()):
            return False
    if isinstance(parent, exp.Dot) and key == "this":
        top = parent
        while isinstance(top.parent, exp.Dot) and top.parent.this is top:
            top = top.parent
        return not (isinstance(top.expression, exp.Func) or isinstance(top.parent, exp.Table))
    if isinstance(parent, exp.Window) and key == "this" and parent.arg_key == "windows":
        return False
    if isinstance(parent, (exp.Placeholder, exp.Parameter)) and parent.find_ancestor(exp.Table) is not None:
        return False
    return True


# Where a Var (a bare word the parse did not read as a column) is a keyword to every engine: an INTERVAL's unit and
# an interval type's span, an EXTRACT's part, a sample's method, a collation, a named argument's name, an upsert's
# action.
_KEYWORD_VAR_SLOTS: dict[type, frozenset[str]] = {
    exp.Interval: frozenset({"unit"}),
    exp.IntervalSpan: frozenset({"this", "expression"}),
    exp.Extract: frozenset({"this"}),
    exp.TableSample: frozenset({"method"}),
    exp.Collate: frozenset({"expression"}),
    exp.Kwarg: frozenset({"this"}),
    exp.OnConflict: frozenset({"action"}),
}
# The date and time calls whose unit the printer for an engine writes as a quoted string or as an INTERVAL's unit, so
# the engine reads it as a keyword (measured on DuckDB 1.5 and PostgreSQL 16); elsewhere a unit is written as a bare
# argument, which the engine may read as a column.
_UNIT_KEYWORD_CALLS: dict[str, frozenset[type]] = {
    "duckdb": frozenset({exp.DateAdd, exp.DateSub, exp.DatetimeAdd, exp.DatetimeSub, exp.TimestampAdd,
                         exp.TimestampSub, exp.TimeAdd, exp.TimeSub, exp.TsOrDsAdd, exp.DateDiff, exp.DatetimeDiff,
                         exp.TimestampDiff, exp.TimeDiff, exp.TsOrDsDiff, exp.TimestampTrunc, exp.DatetimeTrunc,
                         exp.DateTrunc, exp.TimeSlice}),
    "postgres": frozenset({exp.DateAdd, exp.DateSub, exp.DatetimeAdd, exp.DatetimeSub, exp.TimestampAdd,
                           exp.TimestampSub, exp.TsOrDsAdd, exp.DateDiff, exp.TsOrDsDiff, exp.TimestampTrunc,
                           exp.DateTrunc, exp.LastDay}),
}


# The date and time calls some engine's printer writes with the unit as a keyword (`_UNIT_KEYWORD_CALLS`, any engine).
UNIT_CALLS = frozenset().union(*_UNIT_KEYWORD_CALLS.values())


def var_is_a_keyword(node: exp.Var, engine: str | None) -> bool:
    """Whether `engine` reads a Var where it stands as a keyword, never as a column: in a keyword slot
    (`_KEYWORD_VAR_SLOTS`); as the unit of a date or time call the engine's printer quotes or writes as an INTERVAL's
    unit (`_UNIT_KEYWORD_CALLS`); `ALL` in ORDER BY ALL on DuckDB; a database link inside a table's name. A MAP
    literal's key holding an Identifier (a key spelled as an enclosing lambda's parameter, `as_duckdb_reads`) is that
    parameter's reference, read by the Identifier rules; a Var holding an Identifier anywhere else is no keyword. Any
    other Var stands where the engine may read a column."""
    parent, key = node.parent, node.arg_key
    if parent is None:
        return False
    if isinstance(node.this, exp.Identifier):
        return _a_map_key(node)
    if key in _KEYWORD_VAR_SLOTS.get(type(parent), ()):
        return True
    name = {"postgresql": "postgres"}.get((engine or "").lower(), (engine or "").lower())
    if key == "unit" and type(parent) in _UNIT_KEYWORD_CALLS.get(name, ()):
        return True
    if isinstance(parent, exp.Ordered) and key == "this" and node.name.upper() == "ALL":
        return name == "duckdb"
    return isinstance(parent, (exp.Placeholder, exp.Parameter)) and parent.find_ancestor(exp.Table) is not None


def _a_map_key(node: exp.Expression) -> bool:
    """Whether `node` is the key of an item of a MAP literal's struct (`map_struct`)."""
    item = node.parent
    if not (isinstance(item, exp.PropertyEQ) and node.arg_key == "this" and isinstance(item.parent, exp.Struct)):
        return False
    holder = item.parent.parent
    while isinstance(holder, (exp.Bracket, exp.Paren)):
        holder = holder.parent
    return isinstance(holder, exp.ToMap) and map_struct(holder) is item.parent


def _arrow_right_side(lam: exp.Lambda) -> exp.Expression:
    """The right side of a JSON arrow as the engine reads it: each name in it spelled like the arrow's left side,
    alone or leading a dotted name (`c` and `c.secret` in `concat(c -> c.secret)`), is a column, which every column
    rule reads. A name a lambda inside the right side declares stays that lambda's parameter. Changed in place and
    returned."""
    params = {p.name for p in lam.expressions}
    body = lam.this
    if not isinstance(body, exp.Expression):
        return body
    for ident in [node for node in body.walk() if isinstance(node, exp.Identifier)]:
        if ident.name not in params or not names_a_value(ident):
            continue
        holder, shadowed = ident.parent, False
        while holder is not None and holder is not lam:
            if isinstance(holder, exp.Lambda) and ident.name in {p.name for p in holder.expressions}:
                shadowed = True
                break
            holder = holder.parent
        if shadowed:
            continue
        top, parts = ident, [ident]
        while isinstance(top.parent, exp.Dot) and top.parent.this is top and isinstance(top.parent.expression, exp.Identifier):
            top = top.parent
            parts.append(top.expression)
        head = [part.copy() for part in parts[:4]]
        column: exp.Expression = exp.Column(this=head[-1], **dict(zip(("table", "db", "catalog"), reversed(head[:-1]))))
        for field in parts[4:]:
            column = exp.Dot(this=column, expression=field.copy())
        if top is body:
            lam.set("this", column)
        else:
            top.replace(column)
    return lam.this


# What sqlglot's SELECT around a bare VALUES may carry besides its star and its source: the modifiers
# it moved off the VALUES, which go back onto it.
_VALUES_MODIFIERS = ("order", "limit", "offset")


def bare_values(select: exp.Expression) -> exp.Values | None:
    """The VALUES under the SELECT sqlglot 30.29 writes around a set operation's bare VALUES operand,
    or None for any other node.

    sqlglot 30.29 parses a VALUES that stands as a set-operation operand, parenthesised or not, as
    `SELECT * FROM (VALUES ...) AS _values`, where 30.12 kept the VALUES itself, and DuckDB reads a
    VALUES. The star is the parser's: the star walk refused it as a star reaching a table, and the
    row filter's typer read the star in place of the row, so `(VALUES (attrs) UNION ALL SELECT
    region LIMIT 1) IS NOT NULL` was approved and raised quoting the row (Codex's review of the port,
    M228). Only that exact SELECT, in that place: a lone unqualified star over a VALUES aliased
    `_values`, with nothing else but modifiers, as a set operation's operand. A CTE body's VALUES
    both versions wrap the same way, and it is left as both read it. The alias must be the parser's:
    no column list and no place in the text. A statement may write `AS _values(col1, col0)` itself,
    and read as a bare VALUES its column list was dropped, so its ORDER BY read another column and
    the approved statement answered with another row (Codex's second review of the port)."""
    if not isinstance(select, exp.Select):
        return None
    place = select.parent
    while isinstance(place, (exp.Subquery, exp.Paren)) and not place.alias:
        place = place.parent
    if not isinstance(place, exp.SetOperation):
        return None
    source = select.args.get("from_") or select.args.get("from")
    values = source.this if isinstance(source, exp.From) else None
    star = select.expressions[0] if len(select.expressions) == 1 else None
    allowed = {"expressions", "from", "from_", *_VALUES_MODIFIERS}
    alias = values.args.get("alias") if isinstance(values, exp.Values) else None
    parsers = (isinstance(alias, exp.TableAlias) and isinstance(alias.this, exp.Identifier)
               and alias.this.name == "_values" and not alias.this.quoted
               and not alias.columns and placed(alias.this) is None)
    if (parsers and isinstance(star, exp.Star) and not any(star.args.values())
            and not any(value for key, value in select.args.items() if key not in allowed)):
        return values
    return None


def as_duckdb_reads(ast: exp.Expression) -> exp.Expression:
    """The tree re-read as DuckDB reads it, in place: every SELECT sqlglot writes around a set operation's
    bare VALUES operand the VALUES again, its modifiers moved back (`bare_values`), as 30.12 parsed it; a Lambda
    outside a lambda taker the JSON extract over Columns, innermost first; and then every MAP
    literal's bare key the Column it is, or the Var of an enclosing lambda's parameter spelled
    exactly; the right side of each such JSON extract is read as columns (`_arrow_right_side`). The Var carries the
    key's own Identifier, so its name compares bare and its render keeps the quotes: rendered
    by name, `"x.secret"` became `x.secret`, which the next parse reduced to `secret`, and
    `MAP {secret: 1}` ran against the column where the text read the parameter (Codex's
    forty-sixth review of #160); a doubled quote tokenized nowhere and raised out of the
    decider the same way."""
    for select in list(ast.find_all(exp.Select)):
        values = bare_values(select)
        if values is None:
            continue
        select.args["from_" if "from_" in select.args else "from"].set("this", None)
        values.set("alias", None)
        for key in _VALUES_MODIFIERS:
            if select.args.get(key) is not None:
                values.set(key, select.args[key])
        if select is ast:
            ast = values
        else:
            select.replace(values)
    for lam in reversed(list(ast.find_all(exp.Lambda))):
        if not arrow_read_as_a_lambda(lam):
            continue
        columns = [exp.Column(this=p.copy()) if isinstance(p, exp.Identifier) else p.copy() for p in lam.expressions]
        left = columns[0] if len(columns) == 1 else exp.Tuple(expressions=columns)
        lam.replace(exp.JSONExtract(this=left, expression=_arrow_right_side(lam).copy()))
    for node in list(ast.find_all(exp.ToMap)):
        struct = map_struct(node)
        for item in struct.expressions if struct is not None else ():
            if isinstance(item, exp.PropertyEQ) and isinstance(item.this, exp.Identifier):
                key = item.this
                item.set("this", exp.Var(this=key.copy()) if is_lambda_parameter(key) else exp.Column(this=key.copy()))
    return ast


def unprintable(target: str, exc: Exception, *, policys: bool, tree: exp.Expression) -> Refusal:
    """The refusal for a plan the target's generator cannot print. sqlglot raises where a DuckDB MAP
    literal's key, the Column or the Var it is here, must name a struct's field for Postgres or
    Oracle (Codex's forty-seventh review of #160), and the error escaped both deciders. The
    statement's where the statement as asked does not print; the policy's (`policys`) where the
    statement prints and its governed rewrite does not, which no rewrite of the question repairs.
    The advice names the MAP literal where `tree`, the statement rendered, holds one, whatever the
    error (the generator's ValueError is the one measured, and sqlglot's own errors from the row-cap
    fallback's re-read or the write decider's plain re-parse arrive here too); a statement without
    one gets the engine's name alone, since advice about a construct it does not hold would spend
    the repair pass (the review gate on rounds 61 and 62); the advice calls the literal the likely
    cause, not the cause, since the error may be another's (the gate on round 63)."""
    logger.warning("the plan could not be printed for %s (%s)", target, exc)
    if policys:
        return Refusal(code=RefusalCode.POLICY_TARGET_UNSUPPORTED,
                       message=(f"The access policy's rewrite of this statement cannot be printed for the "
                                f"{target} engine, where the statement as asked can; the policy, not the "
                                "statement, needs another spelling."),
                       subject=target)
    advice = (" The likely cause is a MAP literal keyed by a column or a lambda's parameter, which that engine's "
              "printer cannot name; spell the lookup without one." if tree.find(exp.ToMap) is not None else "")
    if isinstance(exc, LostTryCast):
        advice += (f" TRY_CAST has no rendering on {target}; write the conversion in the form that engine cannot "
                   "fail on.")
    return Refusal(code=RefusalCode.UNPRINTABLE_FOR_TARGET,
                   message=f"The statement cannot be printed for the {target} engine; spell it as that engine reads it.{advice}",
                   subject=target)


# A construct the target's generator cannot render raises rather than printing a blank: at the
# default level sqlglot logs `MAP_FROM_ENTRIES unsupported` and writes `SELECT  AS m FROM claim`
# for Postgres, a statement that is not the one decided (M216, Codex's forty-eighth review of
# #160); raised, it is the unprintable refusal.
UNSUPPORTED_RAISES = {"unsupported_level": ErrorLevel.RAISE}


class LostTryCast(UnsupportedError):
    """The rendering wrote a TRY_CAST as CAST: `kept`'s own error, so the refusal's advice can name it."""


def kept(tree: exp.Expression, text: str, target: str) -> str:
    """`text`, the tree rendered for the target, where the rendering kept every TRY_CAST: sqlglot
    writes `CAST` for the engines that lack it (Postgres, MySQL and SQLite among ours; Snowflake and
    ClickHouse the same) with no warning, so a row filter validated as a
    non-raising conversion ran as a raising one there, and on SQLite, whose CAST gives 0 for text
    it cannot read, as one admitting the row the filter excluded (M217, Codex's forty-ninth review
    of #160). Measured by re-reading the text in the target's dialect and counting its TRY_CAST
    nodes against the tree's; fewer raises sqlglot's own error, which the render step refuses on.
    Oracle keeps the spelling, which that engine then refuses to run (it has CAST ... DEFAULT NULL
    ON CONVERSION ERROR), and the proof step reports that refusal."""
    wanted = sum(1 for _ in tree.find_all(exp.TryCast))
    if wanted and sum(1 for _ in parse_one(text, read=target).find_all(exp.TryCast)) < wanted:
        raise LostTryCast(f"TRY_CAST has no rendering for {target}: its non-raising conversion would run as CAST")
    return text


def rendered_for(tree: exp.Expression, read: str, write: str) -> str:
    """The decided tree rendered for the engine that runs it, `write`, by that engine's own printer alone:
    never printed in another dialect first, whose printer writes a construct that dialect lacks in another
    shape (QUALIFY and DISTINCT ON in a subquery, a SEMI join as an EXISTS), so that a name the deciders
    bound in one place would be read in another. A construct `write` cannot render raises
    (`UNSUPPORTED_RAISES`), and so does a rendering that loses a TRY_CAST (`kept`).

    Read and run in one dialect, the statement is printed, read back and printed again by that dialect,
    which writes its own constructs as it reads them (DuckDB reads a CROSS APPLY it prints as a LATERAL
    join with no ON, and writes that back as a comma); sqlglot cannot read back a LIMIT straight after
    GROUP BY ROLLUP, CUBE or GROUPING SETS, which the row cap puts there (M137), so there the statement is
    read back without the cap and the cap put back. Read in another dialect, the tree is rendered once,
    straight for `write`, each data type alone first read as `read` writes it (`_types_as_written`):
    sqlglot reads some types loosely in one dialect and exactly in its own text (BigQuery's FLOAT is
    64-bit; read as written it is DuckDB's DOUBLE, where the parse gives REAL)."""
    if (read or "").lower() != (write or "").lower():
        tree = _types_as_written(tree.copy(), read)
        text = tree.sql(dialect=write, **UNSUPPORTED_RAISES)
        try:
            return kept(tree, text, write)
        except sqlglot.errors.ParseError:
            uncapped = tree.copy()
            uncapped.set("limit", None)
            kept(uncapped, uncapped.sql(dialect=write, **UNSUPPORTED_RAISES), write)
            return text
    try:
        again = as_duckdb_reads(parse_one(tree.sql(dialect=write), read=write))
    except sqlglot.errors.ParseError:
        limit = tree.args.get("limit")
        uncapped = tree.copy()
        uncapped.set("limit", None)
        again = as_duckdb_reads(parse_one(uncapped.sql(dialect=write), read=write))
        kept(again, again.sql(dialect=write, **UNSUPPORTED_RAISES), write)
        if limit is not None:
            again.set("limit", limit.copy())
        return again.sql(dialect=write, **UNSUPPORTED_RAISES)
    return kept(again, again.sql(dialect=write, **UNSUPPORTED_RAISES), write)


def _types_as_written(tree: exp.Expression, read: str) -> exp.Expression:
    """`tree` with each data type replaced by the one `read` reads back from its own text for it, where
    that text reads back at all; a type alone, so no statement is restructured."""
    for node in list(tree.find_all(exp.DataType)):
        if isinstance(node.parent, exp.DataType):
            continue  # read with the type around it
        try:
            again = build_type(node.sql(dialect=read), read)  # read again as any text is (`marks`)
        except (sqlglot.errors.SqlglotError, ValueError):
            continue
        if node is tree:
            return again
        node.replace(again)
    return tree


def _unset(value) -> bool:
    return value is None or value is False or value == [] or value == ""


def same_tree(a, b) -> bool:
    """Whether two trees are the same node for node: the same class at every node, the same arguments set, and every
    leaf equal exactly, a name's case and quoting and a literal's kind included. An argument left unset and one set to
    nothing (None, False, an empty list or text) are the same; comments and positions are not compared."""
    if type(a) is not type(b):
        return _unset(a) and _unset(b)
    if isinstance(a, exp.Expression):
        keys = {key for key, value in a.args.items() if not _unset(value)}
        if keys != {key for key, value in b.args.items() if not _unset(value)}:
            return False
        return all(same_tree(a.args[key], b.args[key]) for key in keys)
    if isinstance(a, list):
        return len(a) == len(b) and all(same_tree(x, y) for x, y in zip(a, b))
    return a == b

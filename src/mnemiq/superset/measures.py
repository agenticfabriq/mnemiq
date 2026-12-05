"""A measure: one named aggregate expression, with the kind that decides how its number is shown.

A measure is a definition, never a value. Its statement is decided under the asker's grants with the deciders every
ask-path statement meets (authorization, and the fan-out guard where it is on), and its value is computed through
Superset as whoever asks, each time, and handed back without being kept.

A measure approved is the measure as the deciders decided it (`MeasureApproved`): its expression is the approved
statement's own, printed as that statement prints it, and that text is what a builder sends Superset. A measure whose
decided text is not the measure over its dataset as Superset runs it is refused (`check_measure`), never sent as
written; where a chart Superset's MCP makes would plot it, so is one that MCP would save as other text or refuse
(`sql_text_problem`, which the plan check asks).

Whether an expression aggregates is read as Superset reads it (an aggregate function not directly under a window),
and fails closed: a function mnemiq does not model, or SQL that does not parse, is "cannot tell", and the measure is
refused rather than guessed at.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from enum import Enum, StrEnum

import sqlglot
from sqlglot import exp

from mnemiq.authz.grants import GrantSet
from mnemiq.contract import Snapshot
from mnemiq.execute.runner import run
from mnemiq.sql.marks import parse_one, token_places
from mnemiq.superset.adapter import JINJA_DELIMITERS
from mnemiq.superset.history import Decided, decide_statement, run_decided
from mnemiq.superset.settings import superset_dialect
from mnemiq.sql.verdict import Approved, Refusal

__all__ = ["Aggregation", "Decided", "Measure", "MeasureApproved", "MeasureKind", "MeasureRefused", "aggregates",
           "check_measure", "display_format", "measure_statement", "measure_value", "run_decided", "scales_by_100",
           "sql_text_problem", "superset_text_problem"]

_NAME = re.compile(r"^[a-z][a-z0-9_]{0,62}$")
_CURRENCY = re.compile(r"^[A-Z]{3}$")
MAX_LABEL = 120


class MeasureKind(StrEnum):
    CURRENCY = "currency"
    PERCENT = "percent"
    COUNT = "count"
    NUMBER = "number"


@dataclass(frozen=True)
class Measure:
    name: str
    label: str
    expression: str
    kind: MeasureKind
    dataset_id: int
    description: str
    asked_by: str
    currency: str | None = None


class Aggregation(Enum):
    AGGREGATES = "aggregates"
    ROW_LEVEL = "row_level"
    CANNOT_TELL = "cannot_tell"


@dataclass(frozen=True)
class MeasureRefused:
    """Why a measure is refused. `repairable` is False where no rewrite of the measure would pass: the deciders'
    refusal is not one the model can act on (`Refusal.repairable`), such as Superset not answering the proof."""

    reason: str
    repairable: bool = True


@dataclass(frozen=True)
class MeasureApproved:
    """A measure the deciders approved: `measure` with its expression as they decided it, the text a builder sends
    Superset (a chart's SQL metric, a saved metric), and `approved`, the statement they approved, the measure over its
    dataset (`measure_statement`)."""

    measure: Measure
    approved: Approved


_FORMATS = {
    MeasureKind.CURRENCY: ",.2f",
    MeasureKind.PERCENT: ",.1%",
    MeasureKind.COUNT: ",d",
    MeasureKind.NUMBER: ",.2f",
}


# What sqlglot puts between a window and its own function: `SUM(x) FILTER (WHERE y > 0) OVER ()` parses as a Window over
# a Filter over the Sum, and `FIRST_VALUE(x) IGNORE NULLS OVER ()` as a Window over an IgnoreNulls.
_WINDOW_WRAPPERS = (exp.Filter, exp.IgnoreNulls, exp.RespectNulls)


def _is_windowed(agg: exp.Expression) -> bool:
    """Whether `agg` is the function a window computes over, looking through the wrappers sqlglot places between them."""
    node = agg
    while isinstance(node.parent, _WINDOW_WRAPPERS) and node.parent.this is node:
        node = node.parent
    return isinstance(node.parent, exp.Window)


def aggregates(expression: str) -> Aggregation:
    """Whether `expression` aggregates: some aggregate function not directly under a window. `SUM(x) OVER ()` is a
    row-level value, `SUM(SUM(x)) OVER ()` aggregates. A function mnemiq does not model, SQL that does not parse and
    anything but one bare expression are `CANNOT_TELL`."""
    try:
        tree = parse_one(f"SELECT {expression}", read=superset_dialect())
    except sqlglot.errors.SqlglotError:
        return Aggregation.CANNOT_TELL
    if not isinstance(tree, exp.Select) or len(tree.expressions) != 1 \
            or {key for key, value in tree.args.items() if value} - {"expressions"}:
        return Aggregation.CANNOT_TELL
    if any(tree.find_all(exp.Anonymous)):
        return Aggregation.CANNOT_TELL
    if any(not _is_windowed(agg) for agg in tree.find_all(exp.AggFunc)):
        return Aggregation.AGGREGATES
    return Aggregation.ROW_LEVEL


def _folded(node: exp.Expression | None) -> Decimal | None:
    """The number a constant expression is (a literal, a string literal Postgres reads as a number in arithmetic, a
    cast, a sign, and `+ - * /` of constants), else None: also where Decimal cannot hold the result (a constant past
    its exponent range, `1e1000000`, overflows), so such a constant is never read as 100."""
    if isinstance(node, (exp.Cast, exp.TryCast, exp.Paren)):
        return _folded(node.this)
    if isinstance(node, exp.Neg):
        inner = _folded(node.this)
        try:
            return None if inner is None else -inner
        except ArithmeticError:
            return None
    if isinstance(node, exp.Literal):
        try:
            value = Decimal(node.this)
        except InvalidOperation:
            return None
        return value if value.is_finite() else None
    if isinstance(node, (exp.Add, exp.Sub, exp.Mul, exp.Div)):
        left, right = _folded(node.left), _folded(node.right)
        if left is None or right is None:
            return None
        try:
            return {exp.Add: left.__add__, exp.Sub: left.__sub__, exp.Mul: left.__mul__,
                    exp.Div: left.__truediv__}[type(node)](right)
        except ArithmeticError:  # InvalidOperation, a division by zero, Overflow
            return None
    return None


def _is(node: exp.Expression | None, *numbers: str) -> bool:
    value = _folded(node)
    try:
        return value is not None and abs(value) in {Decimal(n) for n in numbers}
    except ArithmeticError:  # `abs` rounds to the context, and a constant past its range overflows
        return False


def _bare(node: exp.Expression | None) -> exp.Expression | None:
    while isinstance(node, (exp.Cast, exp.TryCast, exp.Paren)):
        node = node.this
    return node


def _divides_by_100(node: exp.Expression | None) -> bool:
    """`y / 100` or `y * 0.01` (through parentheses, casts and NULLIF): a divisor that makes a division by it a
    multiplication by 100."""
    node = _bare(node)
    if isinstance(node, exp.Nullif):
        node = _bare(node.this)
    return (isinstance(node, exp.Div) and _is(node.right, "100")) \
        or (isinstance(node, exp.Mul) and (_is(node.left, "0.01") or _is(node.right, "0.01")))


def scales_by_100(expression: str) -> bool:
    """Whether `expression` puts its value on a 0 to 100 scale, where a percent measure is a fraction: it multiplies
    by a constant that is 100 (`100`, `100.0`, `100::numeric`, `'100'`, `-100`, `10 * 10`), divides by one that is
    0.01 or by a quotient over 100 (`a / (b / 100.0)`), or a CASE gives 100 as a branch's value, anywhere in its
    tree. False when it does not parse (the measure's own check refuses that), and when its constants are nested too
    deep to fold (a chain of thousands of terms): the chart's check still refuses a percent shown above 100%."""
    try:
        return _scales_by_100(expression)
    except RecursionError:
        return False


def _scales_by_100(expression: str) -> bool:
    try:
        tree = parse_one(f"SELECT {expression}", read=superset_dialect())
    except sqlglot.errors.SqlglotError:
        return False
    if any(_is(node.left, "100") or _is(node.right, "100") for node in tree.find_all(exp.Mul)):
        return True
    if any(_is(node.right, "0.01") or _divides_by_100(node.right) for node in tree.find_all(exp.Div)):
        return True
    for case in tree.find_all(exp.Case):
        branches = [item.args.get("true") for item in case.args.get("ifs") or []] + [case.args.get("default")]
        if any(_is(branch, "100") for branch in branches):
            return True
    return False


def display_format(kind: MeasureKind, currency: str | None) -> tuple[str, dict | None]:
    """The d3 format Superset shows `kind` in, and its currency when it has one. Only a currency measure carries a
    currency: a percent never does."""
    fmt = _FORMATS[kind]
    if kind is MeasureKind.CURRENCY and currency:
        return fmt, {"symbol": currency, "symbolPosition": "prefix"}
    return fmt, None


def measure_statement(measure: Measure | tuple[Measure, ...], source: str,
                      dimensions: tuple[str | tuple[str, str], ...] = (), filters: tuple[str, ...] = ()) -> str:
    """The statement that computes `measure` over `source` (a quoted table name, an unparenthesized join,
    `a JOIN b ON ...`: the deciders refuse a parenthesized join as an unmodelled source, or a derived table, a dataset
    the build made read as Superset reads a virtual one, `(<its SQL>) AS "virtual_table"`, with no `AS` on Oracle),
    grouped by `dimensions` and narrowed by `filters`. A dimension is an expression, or an expression and the alias it
    is selected under. A tuple of measures computes each, in order, after the dimensions, as a chart that plots several
    does.

    Grouped in Superset mode's dialect: by position on PostgreSQL, and on Oracle by each dimension's expression, as
    Superset's query groups, since Oracle before 23 refuses `GROUP BY 1` and reads no select-list alias there."""
    measures = measure if isinstance(measure, tuple) else (measure,)
    expressions = [item if isinstance(item, str) else item[0] for item in dimensions]
    selected = [item if isinstance(item, str) else f"{item[0]} AS {item[1]}" for item in dimensions]
    select = ", ".join([*selected, *(f"{m.expression} AS {m.name}" for m in measures)])
    sql = f"SELECT {select} FROM {source}"
    if filters:
        sql += " WHERE " + " AND ".join(f"({f})" for f in filters)
    if dimensions:
        grouped = expressions if superset_dialect() == "oracle" else [str(i) for i in range(1, len(dimensions) + 1)]
        sql += " GROUP BY " + ", ".join(grouped)
    return sql


def _marker(*texts: str) -> str | None:
    return next((d for text in texts for d in JINJA_DELIMITERS if d in text), None)


# What rc2's MCP does to every chart name (`GenerateChartRequest.sanitize_chart_name`) and every SQL metric's label
# (`ColumnRef.sanitize_label`, both in `superset/mcp_service/chart/schemas.py`): `sanitize_user_input`
# (`superset/mcp_service/utils/sanitization.py`) strips the ends, removes zero-width, control and line-separator
# characters (`_remove_dangerous_unicode`), unescapes entities and cleans out HTML with nh3, which escapes `<`, `>`, `&`
# and a no-break space and restores only `&amp;` (`_strip_html_tags`), and refuses a script scheme or an event handler
# (`_check_dangerous_patterns`). A text it changes is saved as other text: a chart a build then cannot find again by its
# name, or a metric whose format a build set, and checks, under a label the chart does not show. One it refuses makes no
# chart. So neither holds any of these.
_RC2_CHANGED_CHARACTERS = frozenset("<>&\u00a0")
_RC2_REMOVED = re.compile(r"[\u0000-\u001f\u007f-\u009f\u200b-\u200d\u2028\u2029\ufeff]")
_RC2_REFUSED = (re.compile(r"\b(javascript|vbscript|data):", re.IGNORECASE), re.compile(r"on\w+\s*=", re.IGNORECASE))


def superset_text_problem(text: str, what: str) -> str | None:
    """Why rc2's MCP would save `text`, a chart's title or a measure's label (`what` names which, in the reason), as
    other text, or refuse it; None when it keeps it as written. The reason is mnemiq's and does not repeat the text."""
    if text != text.strip():
        return f"{what} starts or ends with a space, which Superset removes; write it without one"
    if any(character in _RC2_CHANGED_CHARACTERS for character in text):
        return f"{what} holds <, >, & or a no-break space, which Superset saves as other text; write it without them"
    if _RC2_REMOVED.search(text):
        return (f"{what} holds a control, zero-width or line-separator character, which Superset removes; write it "
                "with plain spaces")
    if any(pattern.search(text) for pattern in _RC2_REFUSED):
        return (f"Superset refuses {what} that reads as a script scheme (javascript:, vbscript:, data:) or an event "
                "handler (a word starting with on, then =); reword it")
    return None


# What rc2's MCP does to an SQL metric's text (`ColumnRef.sanitize_sql`, which calls `sanitize_sql_expression` in
# `superset/mcp_service/utils/sanitization.py`): it strips the ends, removes zero-width, control and line-separator
# characters, unescapes HTML entities, and refuses a text over 2000 characters, an HTML tag-like construct, `;`, `--`,
# `/*` or `*/` anywhere (a quoted value too), a DDL or DML keyword as a word, and two stored procedures by name.
_RC2_SQL_MAX = 2000
_RC2_SQL_REMOVED = re.compile(r"[\u200B-\u200D\uFEFF\u0000-\u0008\u000B\u000C\u000E-\u001F\u0085\u2028\u2029]")
_RC2_SQL_TAG = re.compile(r"<\s*/?\s*[a-zA-Z][\w-]*\s*(?:>|\s+[\w-]+\s*=|/>)", re.IGNORECASE)
_RC2_SQL_KEYWORD = re.compile(r"\b(DROP|DELETE|INSERT|UPDATE|CREATE|ALTER|EXEC|EXECUTE|GRANT|REVOKE|TRUNCATE|MERGE)\b",
                              re.IGNORECASE)


def sql_text_problem(text: str) -> str | None:
    """Why rc2's MCP would save `text`, a measure's SQL sent as a chart's SQL metric in the chart config it validates,
    as other text, or refuse it; None when it keeps it as written. The reason is mnemiq's and does not repeat the
    text."""
    what = "the expression"
    if text != text.strip():
        return f"{what} starts or ends with a space, which Superset removes; write it without one"
    if len(text) > _RC2_SQL_MAX:
        return f"{what} is longer than the {_RC2_SQL_MAX} characters Superset keeps for an SQL metric; write it shorter"
    if _RC2_SQL_REMOVED.search(text):
        return f"{what} holds a control, zero-width or line-separator character, which Superset removes"
    if html.unescape(text) != text:
        return (f"{what} holds an HTML entity (such as &amp;), which Superset saves as the character it names; write "
                "the character itself")
    if _RC2_SQL_TAG.search(text):
        return f"{what} holds a construct shaped as an HTML tag, which Superset refuses in an SQL metric"
    if ";" in text:
        return f"{what} holds ;, which Superset refuses in an SQL metric even inside a quoted value"
    if "--" in text or "/*" in text or "*/" in text:
        return f"{what} holds -- or /* or */, which Superset refuses in an SQL metric even inside a quoted value"
    if (keyword := _RC2_SQL_KEYWORD.search(text)) is not None:
        return (f"{what} holds the word {keyword.group(0).upper()}, which Superset refuses in an SQL metric even "
                "inside a quoted value")
    if "xp_cmdshell" in text.lower() or "sp_executesql" in text.lower():
        return f"{what} names a stored procedure Superset refuses in an SQL metric"
    return None


def _marker_as_printed(expression: str) -> str | None:
    """A template marker `expression` spells once printed as the deciders print it, an escape string decoded (`E'\\x7b`
    printed as `{`), or None; None too where it does not read as SQL (its own check says why). The text as written is
    held to the markers first (`_marker`)."""
    try:
        printed = parse_one(f"SELECT {expression}", read=superset_dialect()).sql(dialect=superset_dialect())
    except (sqlglot.errors.SqlglotError, ValueError):
        return None
    return _marker(printed)


def _holds_a_comment(expression: str) -> bool:
    """Whether `expression` holds an SQL comment, as Superset mode's dialect reads one: a character, not a space, that
    no token of it covers (`token_places`). False where it does not read as SQL (its own check says why)."""
    try:
        places = token_places(expression, superset_dialect())
    except sqlglot.errors.SqlglotError:
        return False
    covered = {offset for start, end in places for offset in range(start, end + 1)}
    return any(not character.isspace() and offset not in covered for offset, character in enumerate(expression))


def check_measure(measure: Measure, *, source: str, dimension_names: tuple[str, ...] = (), adapter,
                  snapshot: Snapshot, grants: GrantSet, guard_fanout: bool | None) -> MeasureApproved | MeasureRefused:
    """The measure as the deciders decided it over `source`, with the statement they approved, or the reason it is
    refused (`_as_decided` among them). Nothing is sent to Superset except the deciders' own probe."""
    if not _NAME.match(measure.name):
        return MeasureRefused(f"the measure name {measure.name!r} must be lower case letters, digits and _, starting "
                              "with a letter, at most 63 characters")
    if not measure.label.strip() or len(measure.label) > MAX_LABEL:
        return MeasureRefused(f"the measure's label must be 1 to {MAX_LABEL} characters")
    if (found := _marker(measure.label, measure.expression, measure.description)) is not None:
        return MeasureRefused(f"the measure holds {found}, which Superset reads as a template marker; write it "
                              f"without {found}")
    if (problem := superset_text_problem(measure.label, "the measure's label")) is not None:
        return MeasureRefused(problem)
    if (found := _marker_as_printed(measure.expression)) is not None:
        return MeasureRefused(f"the measure holds a value that mnemiq prints as {found}, which Superset reads as a "
                              f"template marker; write the value so that it does not spell {found}")
    if _holds_a_comment(measure.expression):
        return MeasureRefused("the expression holds a comment, which Superset refuses in an SQL metric; remove the "
                              "comment")
    if measure.currency is not None and not _CURRENCY.match(measure.currency):
        return MeasureRefused(f"the currency {measure.currency!r} must be an ISO 4217 code such as USD, never a "
                              "symbol")
    if measure.label.casefold() in {name.casefold() for name in dimension_names}:
        return MeasureRefused(f"the label {measure.label!r} is also the name of a dimension; name the measure "
                              "differently")
    shape = aggregates(measure.expression)
    if shape is Aggregation.CANNOT_TELL:
        return MeasureRefused("cannot tell whether the function aggregates: the expression holds a function mnemiq "
                              "does not model, or is not one SQL expression")
    if shape is Aggregation.ROW_LEVEL:
        return MeasureRefused("the expression does not aggregate: it gives one value per row, not one per group")
    verdict = decide_statement(measure_statement(measure, source), adapter=adapter, snapshot=snapshot, grants=grants,
                               guard_fanout=guard_fanout)
    if isinstance(verdict, Refusal):
        return MeasureRefused(f"{verdict.code.value}: {verdict.message}", repairable=verdict.repairable)
    decided = _as_decided(verdict, source, adapter.dialect)
    if isinstance(decided, MeasureRefused):
        return decided
    return MeasureApproved(replace(measure, expression=decided), verdict)


# Why a measure the deciders approved is not sent: Superset would run another measure than the one they checked.
_READ_OTHERWISE = ("the statement mnemiq checked reads its dataset otherwise than Superset reads it, so the measure "
                   "Superset would run is not the one mnemiq checked")
_NOT_PRINTED = ("mnemiq cannot write the expression it checked back as one measure for Superset; write it with plain "
                "names and standard SQL")
# What the approved statement of a measure over its dataset holds: its one expression, its FROM, and the row cap.
_STATEMENT_PARTS = frozenset({"expressions", "from_", "joins", "limit"})


def _from_clause(select: exp.Select, dialect: str) -> str:
    """`select`'s FROM and joins, printed in `dialect` under a bare `SELECT 1`."""
    joins = [join.copy() for join in select.args.get("joins") or []]
    source = select.args.get("from_")
    return exp.Select(expressions=[exp.Literal.number(1)], from_=source.copy() if source is not None else None,
                      joins=joins or None).sql(dialect=dialect)


def _as_decided(approved: Approved, source: str, dialect: str) -> str | MeasureRefused:
    """The measure's expression as the deciders decided it: the one expression of the statement they approved, the
    measure over `source` (`measure_statement`), printed in `dialect` as that statement prints it. Superset is sent this
    text: a name a subquery reads from a table is qualified by that table, a literal is spelled as the engine receives
    it, and a bare date compared with a column that holds a time of day bounds the whole day it names, as the deciders
    read it (`close_day_bounds`), so the measure counts what mnemiq's own answers and value check count.

    Refused where Superset would run another measure: the statement reads `source` otherwise than as given (a rewrite
    around the dataset, which Superset does not run), or the expression does not print back as the approved
    statement's own text."""
    try:
        tree = parse_one(approved.target_sql, read=dialect)
        given = parse_one(f"SELECT 1 FROM {source}", read=dialect)
    except sqlglot.errors.SqlglotError:
        return MeasureRefused(_NOT_PRINTED)
    if not isinstance(tree, exp.Select) or not isinstance(given, exp.Select) or len(tree.expressions) != 1 \
            or not isinstance(tree.expressions[0], exp.Alias) \
            or {key for key, value in tree.args.items() if value} - _STATEMENT_PARTS:
        return MeasureRefused(_NOT_PRINTED)
    if _from_clause(tree, dialect) != _from_clause(given, dialect):
        return MeasureRefused(_READ_OTHERWISE, repairable=False)
    expression = tree.expressions[0].this.sql(dialect=dialect)
    if not approved.target_sql.startswith(f"SELECT {expression} AS "):
        return MeasureRefused(_NOT_PRINTED)
    return expression


def measure_value(approved: Approved, adapter, timeout_s: float) -> float | None:
    """The one number `approved` returns when run as whoever `adapter` acts for, or None when it returns no row or a
    null. It is returned, never stored. A failed run raises `ExecutionError`."""
    table = run(adapter, approved.target_sql, timeout_s=timeout_s).table
    if table.num_rows == 0 or table.num_columns == 0:
        return None
    value = table.column(0)[0].as_py()
    return None if value is None else float(value)

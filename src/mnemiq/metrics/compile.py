"""A checked metric request, compiled to one SQL statement in the source's dialect.

    SELECT <breakdown>, <measures> FROM <base> <joins> WHERE <metric filter> AND <filters> AND <window>
    GROUP BY <breakdown> ORDER BY <metric> LIMIT <n>

Built with sqlglot's expression builder, so a value is always a literal node and never text spliced into SQL. Every
column of an expression is qualified with its own table's alias, since a name such as `station_id` can be on both
sides of a join. A join is a plain `JOIN`, as Verity's renderer writes it, one per step of a dimension's path, shared
where two dimensions' paths share a prefix; only the dimensions a request names are joined.

Dates are the one place sqlglot's rendering is not trusted across dialects: its date truncation writes `DATE_TRUNC` for
SQLite, which has none, and `TRUNC(d, 'WEEK')` for Oracle, whose formats are `IW` and `Q`. Grains, date literals and
relative windows come from this module's own table per dialect instead. A relative window is computed against the
source's own current date when the SQL runs, never a date the model was told, so the same request gives the same SQL
on any day, and a pinned clock pins it.
"""

from __future__ import annotations

from collections.abc import Sequence
import re
from datetime import date, timedelta

import sqlglot
from sqlglot import exp

from mnemiq.contract import Column
from mnemiq.metrics.request import CheckedRequest, Window

DIALECTS = ("duckdb", "postgres", "oracle", "sqlite")
_PLACEHOLDER = "mnemiq_metric_column"
_ORACLE_FORMAT = {"day": "DD", "week": "IW", "month": "MM", "quarter": "Q", "year": "YYYY"}
_SQLITE_GRAIN = {
    "day": "date({c})",
    "week": "date({c}, 'weekday 0', '-6 days')",  # back to Monday, as Oracle's IW and ISO weeks start
    "month": "date({c}, 'start of month')",
    "quarter": "date({c}, 'start of month', '-' || ((CAST(strftime('%m', {c}) AS INTEGER) - 1) % 3) || ' months')",
    "year": "date({c}, 'start of year')",
}
_SQLITE_START = {"day": "date('now')", "week": "date('now', 'weekday 0', '-6 days')",
                 "month": "date('now', 'start of month')", "year": "date('now', 'start of year')"}
_NUMERIC = ("int", "num", "dec", "float", "double", "real")
_TEXT = ("char", "text", "string", "clob")
_PLAIN_NUMBER = re.compile(r"-?[0-9]+(\.[0-9]+)?")  # never nan, inf or 1_000


class UnsupportedDialect(ValueError):
    """The source's dialect is not one the compiler writes; the question takes the writer path."""


class UnsupportedExpression(ValueError):
    """An expression the compiler cannot place in its query as written: one with a subquery, whose own columns would be
    requalified as the outer table's and change the result. The question takes the writer path."""


def compile_request(checked: CheckedRequest, columns: Sequence[Column], dialect: str) -> str:
    if dialect not in DIALECTS:
        raise UnsupportedDialect(f"metrics are compiled for {', '.join(DIALECTS)}, not {dialect!r}")
    request = checked.request
    first = checked.metrics[0]  # every requested metric shares its base, filter and time column (`check_request`)
    base = first.metric.measure.source
    types = {(c.object_id.lower(), c.name.lower()): c.data_type for c in columns}
    dimensions = {offered.dimension.id: offered for offered in first.dimensions}

    aliases: dict[tuple[str, ...], str] = {(): "t0"}
    joins: list[tuple[str, str, exp.Expression]] = []

    def alias_of(path) -> str:
        key: tuple[str, ...] = ()
        previous = "t0"
        for step in path:
            key = (*key, step.id)
            if key not in aliases:
                alias = aliases[key] = f"t{len(aliases)}"
                joins.append((step.to, alias, exp.and_(*(
                    exp.EQ(this=exp.column(k.left, table=previous), expression=exp.column(k.right, table=alias))
                    for k in step.join_keys))))
            previous = aliases[key]
        return previous

    def qualified(text: str, alias: str) -> exp.Expression:
        node = sqlglot.parse_one(text, read=dialect)
        if node.find(exp.Select) is not None:
            raise UnsupportedExpression("an expression with a subquery is not compiled")
        for column in list(node.find_all(exp.Column)):
            column.set("table", exp.to_identifier(alias))
            column.set("db", None)
            column.set("catalog", None)
        return node

    time_column = first.time_dimension
    time_type = types.get((base.lower(), time_column.lower()))
    time_node = exp.column(time_column, table="t0")

    selected: list[exp.Expression] = []
    grouped: list[exp.Expression] = []
    for by in request.by:
        if by.dimension == time_column:
            node = time_node.copy() if by.grain is None else _grain(time_node, by.grain, time_type, dialect)
            name = time_column if by.grain is None else f"{time_column}_{by.grain}"
        else:
            offered = dimensions[by.dimension]
            node = qualified(offered.dimension.expression(), alias_of(offered.path))
            name = by.dimension
        selected.append(exp.alias_(node, name))
        grouped.append(node.copy())
    for offered in checked.metrics:
        selected.append(exp.alias_(qualified(offered.metric.measure.expr, "t0"), offered.metric.id))

    conditions: list[exp.Expression] = []
    if first.metric.filter:
        conditions.append(exp.paren(qualified(first.metric.filter, "t0")))
    for condition in request.filters:
        offered = dimensions[condition.dimension]
        node = qualified(offered.dimension.expression(), alias_of(offered.path))
        literals = [_literal(value, offered.dimension, types) for value in condition.values]
        conditions.append(exp.EQ(this=node, expression=literals[0]) if condition.op == "="
                          else exp.In(this=node, expressions=literals))
    if request.window is not None:
        conditions += _window(time_node, request.window, time_type, dialect)

    query = exp.select(*selected).from_(exp.to_table(base).as_("t0"))
    for table, alias, on in joins:
        query = query.join(exp.to_table(table).as_(alias), on=on)
    if conditions:
        query = query.where(exp.and_(*conditions))
    if grouped:
        query = query.group_by(*grouped)
    if request.order is not None:
        # The breakdown after the metric, so rows that tie on it come in one order every time.
        query = query.order_by(exp.Ordered(this=exp.column(request.order.metric),
                                           desc=request.order.direction == "desc"), *(node.copy() for node in grouped))
    if request.limit is not None:
        query = query.limit(request.limit)
    return query.sql(dialect=dialect)


def _is_text(data_type: str | None) -> bool:
    return data_type is not None and any(word in data_type.lower() for word in _TEXT)


def _literal(value: str, dimension, types) -> exp.Expression:
    """A string literal, or a number where the dimension is one numeric column and the value reads as a number."""
    column_type = types.get((dimension.source.lower(), dimension.expression().strip().lower()))
    if column_type and any(word in column_type.lower() for word in _NUMERIC):
        if _PLAIN_NUMBER.fullmatch(value):
            return exp.Literal.number(value)
    return exp.Literal.string(value)


def _fragment(template: str, dialect: str, column: exp.Expression | None = None) -> exp.Expression:
    node = sqlglot.parse_one(template.format(c=_PLACEHOLDER), read=dialect)
    if column is None:
        return node
    for placeholder in list(node.find_all(exp.Column)):
        if placeholder.name == _PLACEHOLDER:
            placeholder.replace(column.copy())
    return node


def _as_date(column: exp.Expression, data_type: str | None, dialect: str) -> exp.Expression:
    """The time column as a date: as it is where it is one (and on SQLite, whose date functions read ISO text), cast
    from its first ten characters where it is ISO text."""
    if dialect == "sqlite" or not _is_text(data_type):
        return column.copy()
    if dialect == "oracle":
        return _fragment("TO_DATE(SUBSTR({c}, 1, 10), 'YYYY-MM-DD')", dialect, column)
    return _fragment("CAST(SUBSTR({c}, 1, 10) AS DATE)", dialect, column)


def _grain(column: exp.Expression, grain: str, data_type: str | None, dialect: str) -> exp.Expression:
    day = _as_date(column, data_type, dialect)
    if dialect == "sqlite":
        return _fragment(_SQLITE_GRAIN[grain], dialect, day)
    if dialect == "oracle":
        return _fragment(f"TRUNC({{c}}, '{_ORACLE_FORMAT[grain]}')", dialect, day)
    return _fragment(f"DATE_TRUNC('{grain}', {{c}})", dialect, day)


def _date_literal(day: date, data_type: str | None, dialect: str) -> exp.Expression:
    if dialect == "sqlite" or _is_text(data_type):
        return exp.Literal.string(day.isoformat())  # ISO text compares as dates do
    # Read in the source's own dialect, so each writes its own literal: Oracle's is TO_DATE with an explicit format, never
    # a bare CAST that reads by the session's date format.
    return sqlglot.parse_one(f"DATE '{day.isoformat()}'", read=dialect)


def _start(unit: str, dialect: str) -> str:
    """Today's day, week (Monday), month or year, as SQL in `dialect`."""
    if dialect == "sqlite":
        return _SQLITE_START[unit]
    if dialect == "oracle":
        return "TRUNC(CURRENT_DATE)" if unit == "day" else f"TRUNC(CURRENT_DATE, '{_ORACLE_FORMAT[unit]}')"
    return "CURRENT_DATE" if unit == "day" else f"CAST(DATE_TRUNC('{unit}', CURRENT_DATE) AS DATE)"


def _shift(sql: str, n: int, unit: str, dialect: str) -> str:
    """`sql` moved `n` days or months, as SQL in `dialect`."""
    if dialect == "sqlite":
        return f"date({sql}, '{n:+d} {unit}s')"
    if dialect == "oracle":
        return f"({sql}) + {n}" if unit == "day" else f"ADD_MONTHS({sql}, {n})"
    if dialect == "postgres":
        return f"CAST(({sql}) + INTERVAL '{n} {unit}' AS DATE)"
    return f"CAST(({sql}) + INTERVAL '{n}' {unit.upper()} AS DATE)"


_RELATIVE = {  # name: (the period's unit, its length, how many periods back)
    "today": ("day", (1, "day"), 0), "yesterday": ("day", (1, "day"), 1),
    "this_week": ("week", (7, "day"), 0), "last_week": ("week", (7, "day"), 1),
    "this_month": ("month", (1, "month"), 0), "last_month": ("month", (1, "month"), 1),
    "this_year": ("year", (12, "month"), 0), "last_year": ("year", (12, "month"), 1),
}


def _window(column: exp.Expression, window: Window, data_type: str | None, dialect: str) -> list[exp.Expression]:
    if window.relative is not None:
        unit, (length, step), back = _RELATIVE[window.relative]
        start = _start(unit, dialect)
        low = start if back == 0 else _shift(start, -length, step, dialect)
        high = _shift(start, length, step, dialect) if back == 0 else start
        day = _as_date(column, data_type, dialect)
        return [exp.GTE(this=day, expression=_fragment(low, dialect)),
                exp.LT(this=day.copy(), expression=_fragment(high, dialect))]
    bounds = []
    if window.start is not None:
        bounds.append(exp.GTE(this=column.copy(), expression=_date_literal(window.start, data_type, dialect)))
    bounds.append(exp.LT(this=column.copy(),
                         expression=_date_literal(window.end + timedelta(days=1), data_type, dialect)))
    return bounds

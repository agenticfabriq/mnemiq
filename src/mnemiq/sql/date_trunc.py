"""A date truncation another SQL dialect writes, sent to Oracle as Oracle's TRUNC means it, or not sent.

Oracle has no DATE_TRUNC (Oracle 23ai answers ORA-00904), so a writer's `DATE_TRUNC('day', created)` reaches it only
as sqlglot renders it: `TRUNC(created, 'DAY')`, the unit's name as Oracle's format. Oracle reads `'DAY'` as the first
day of the week, by the session's territory, so a daily grouping returns weekly numbers and looks right. `'WEEK'`,
`'QUARTER'`, `'HOUR'` and `'MINUTE'` are no format of Oracle's at all, and `'MONTH'` and `'YEAR'` happen to be the
right ones. Each such call is written instead with the format that truncates to its unit exactly
(`ORACLE_TRUNC_FORMATS`); a call by any other unit, by a unit not written as a plain string or keyword, by a keyword
where the writer's dialect reads a bare word as a column (DuckDB and PostgreSQL), or with more than its unit and its
value, is refused rather than sent.

sqlglot reads Oracle's own `TRUNC(created, 'DAY')` and a `DATE_TRUNC('day', created)` written in Oracle into one node,
so how a call was written is read from the statement's tokens: the name at the place the parse found the call
(`marks.placed`), and the arguments written after it, which a parse can drop (DuckDB's reading of a third one) or
read otherwise (a quoted name as a unit). A TRUNC the statement writes is Oracle's own, read as Oracle reads it, and
kept as written.

Oracle's TRUNC returns a DATE whatever it truncates, where PostgreSQL's date_trunc returns a timestamp. By every unit
here the truncated value has no fraction of a second to lose, so it groups, orders and compares with a timestamp as
PostgreSQL's does (measured). A DATE is not a timestamp everywhere else, though: EXTRACT reads no hour or minute from
it (ORA-30076). So a truncation to the hour or the minute is sent cast back to a TIMESTAMP, as PostgreSQL's date_trunc
returns one. A truncation to the day or coarser stays the DATE TRUNC returns, and one subtracted from another gives a
number of days, as Oracle's own TRUNC does, where PostgreSQL gives an interval.
"""

from __future__ import annotations

from sqlglot import exp
from sqlglot.dialects.dialect import Dialect
from sqlglot.tokens import TokenType

from mnemiq.sql.identifiers import engine_name
from mnemiq.sql.marks import placed
from mnemiq.sql.verdict import Refusal, RefusalCode

# The units of a date truncation another dialect writes, each by the format with which Oracle's TRUNC truncates to that
# unit exactly: measured on Oracle 23ai against PostgreSQL 16's date_trunc over the same timestamps, a week from its
# Monday as both ISO and PostgreSQL count one. A unit is one of these words as written, in ASCII letters of any case;
# any other (a second or less, a decade, a century, a millennium, an abbreviation or a plural) is not sent.
ORACLE_TRUNC_FORMATS = {"minute": "MI", "hour": "HH24", "day": "DD", "week": "IW", "month": "MM", "quarter": "Q",
                        "year": "YYYY"}

# The units whose truncation is sent cast to a TIMESTAMP, as EXTRACT reads no hour or minute from a DATE.
_TIME_OF_DAY = frozenset({"minute", "hour"})

# The names sqlglot reads a date truncation from in DuckDB, PostgreSQL, SQLite and Oracle, but for TRUNC, which only
# Oracle reads as one, and which is Oracle's own; each by the place of the unit among its arguments, as sqlglot reads
# them: first in DATE_TRUNC (PostgreSQL's and DuckDB's order) and DuckDB's DATETRUNC, second in BigQuery's
# TIMESTAMP_TRUNC.
_UNIT_AT = {"DATE_TRUNC": 0, "DATETRUNC": 0, "TIMESTAMP_TRUNC": 1}
# The units a name means otherwise than `ORACLE_TRUNC_FORMATS`: TIMESTAMP_TRUNC is BigQuery's, whose week starts on a
# Sunday.
_OTHERWISE = {"TIMESTAMP_TRUNC": frozenset({"week"})}
# What a unit is written as: one plain string, or one unquoted word. A quoted name is a column's in PostgreSQL and
# DuckDB, which sqlglot reads as a unit all the same.
_PLAIN = (TokenType.STRING, TokenType.VAR)
# The dialects that read an unquoted word among a call's arguments as a column's name, never as a unit, where sqlglot
# reads it as a unit all the same: DuckDB's and PostgreSQL's DATE_TRUNC(DAY, TS) truncates by the unit a column DAY
# holds, and fails where no column has that name. Oracle and SQLite have no DATE_TRUNC of their own, and a writer in
# either is read as writing the keyword.
_A_WORD_IS_A_COLUMN = frozenset({"duckdb", "postgres"})
_OPENING = (TokenType.L_PAREN, TokenType.L_BRACKET, TokenType.L_BRACE)
_CLOSING = (TokenType.R_PAREN, TokenType.R_BRACKET, TokenType.R_BRACE)


def _not_sent(call: str, subject: str | None, repair: str = "Truncate by one of those") -> Refusal:
    return Refusal(
        code=RefusalCode.UNPRINTABLE_FOR_TARGET,
        message=(f"{call} is not sent to Oracle, which has no DATE_TRUNC: this engine sends one there, as Oracle's "
                 "TRUNC, only by a unit written as one of 'minute', 'hour', 'day', 'week' (from Monday), 'month', "
                 f"'quarter' or 'year', and the value it truncates, with nothing else. {repair}, or write the statement "
                 "with Oracle's own date functions."),
        subject=subject)


def _arguments(tokens: list, index: int) -> list[list] | None:
    """The arguments the call named by token `index` is written with, each as its tokens, an empty one left out as
    sqlglot's parse leaves it out of every call; None where no parenthesis follows the name."""
    if index + 1 >= len(tokens) or tokens[index + 1].token_type is not TokenType.L_PAREN:
        return None
    depth, arguments = 0, [[]]
    for token in tokens[index + 1:]:
        if token.token_type in _OPENING:
            depth += 1
            if depth == 1:
                continue
        elif token.token_type in _CLOSING:
            depth -= 1
            if depth == 0:
                return [argument for argument in arguments if argument]
        elif token.token_type is TokenType.COMMA and depth == 1:
            arguments.append([])
            continue
        arguments[-1].append(token)
    return None


def _written(sql: str, tokens: list) -> str:
    """An argument as the statement spells it: a plain string's text, or the text its tokens span."""
    if len(tokens) == 1 and tokens[0].token_type is TokenType.STRING:
        return tokens[0].text
    return sql[tokens[0].start:tokens[-1].end + 1]


def _unit(name: str | None, arguments: list | None, sql: str, dialect: str | None) -> str | Refusal:
    """The unit of `ORACLE_TRUNC_FORMATS` a call written as `name` with `arguments` truncates to, as `sql`, written in
    `dialect`, spells it; or the refusal, naming the unit so."""
    if name not in _UNIT_AT:
        return _not_sent("A date truncation this engine cannot match to the statement as written", None)
    count = len(arguments) if arguments is not None else 0
    if count <= _UNIT_AT[name]:
        return _not_sent(f"{name} written with {count or 'no'} arguments", None)
    argument = arguments[_UNIT_AT[name]]
    written = _written(sql, argument)
    # The unit as written, not as parsed: sqlglot reads a quoted name, a bind variable's or another string's spelling
    # as a unit too, and spells some abbreviations out (a 'D' as DAY, a 'q' as QUARTER) where PostgreSQL has none.
    if len(argument) != 1 or argument[0].token_type not in _PLAIN:
        return _not_sent(f"{name} by {written}, a unit not written as a plain string or keyword,", written)
    if argument[0].token_type is TokenType.VAR and (dialect or "").lower() in _A_WORD_IS_A_COLUMN:
        return _not_sent(f"{name} by {written}, which {engine_name(dialect)} reads as a column's name, not a unit,",
                         written, repair="Write the unit as a string, such as 'day'")
    # One of the words in ASCII letters, in any case: Python lower-cases a letter outside ASCII to an ASCII one (the
    # Kelvin sign to k), which no engine reads as that letter.
    part = argument[0].text.lower() if argument[0].text.isascii() else None
    if part not in ORACLE_TRUNC_FORMATS or part in _OTHERWISE.get(name, ()):
        return _not_sent(f"{name} by the unit '{written}'", written)
    if count != 2:
        return _not_sent(f"{name} written with {count} arguments", written)
    return part


def oracle_truncations(tree: exp.Expression, sql: str, dialect: str | None) -> Refusal | None:
    """`tree`, the statement `sql` read in `dialect`, with each date truncation another dialect writes made Oracle's
    TRUNC by the format meaning its unit (`ORACLE_TRUNC_FORMATS`), cast to a TIMESTAMP by the hour or the minute
    (`_TIME_OF_DAY`), in place; or, changing nothing, the refusal of the first one Oracle has no exact equivalent of. A
    TRUNC `sql` writes is left as it is."""
    found = list(tree.find_all(exp.DateTrunc, exp.TimestampTrunc))
    if not found:
        return None
    tokens = Dialect.get_or_raise(dialect).tokenize(sql)
    places = {(token.start, token.end): token.text for token in tokens}
    index = {(token.start, token.end): i for i, token in enumerate(tokens)}
    units = []
    for call in found:
        place = placed(call, places)
        name = places[place].upper() if place is not None else None
        if name == "TRUNC":
            continue  # Oracle's own TRUNC: the writer's format, read as Oracle reads it
        unit = _unit(name, _arguments(tokens, index[place]) if place is not None else None, sql, dialect)
        if isinstance(unit, Refusal):
            return unit
        units.append((call, unit))
    # Each call after every call inside it (`found` lists a call before any inside it), as the cast built around one
    # copies what it truncates, and a call replaced inside it afterwards would be replaced in a tree no longer sent.
    for call, unit in reversed(units):
        truncated = exp.DateTrunc(this=call.this, unit=exp.Literal.string(ORACLE_TRUNC_FORMATS[unit]),
                                  unabbreviate=False)
        call.replace(exp.cast(truncated, exp.DataType.build("TIMESTAMP")) if unit in _TIME_OF_DAY else truncated)
    return None

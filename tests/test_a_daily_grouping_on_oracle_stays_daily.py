"""On Oracle, a DATE_TRUNC another dialect writes is sent as Oracle's TRUNC by the format that truncates to its unit
exactly, or the statement is refused; a TRUNC the statement writes is Oracle's own and is sent as written.

Oracle has no DATE_TRUNC. sqlglot renders a `DATE_TRUNC('day', CREATED)` read as Oracle, as SQLite, or as DuckDB over a
DATE as `TRUNC(CREATED, 'DAY')`, which Oracle reads as the first day of the week by the session's territory: a daily
grouping returned weekly numbers and looked right. Read as PostgreSQL or DuckDB over a timestamp it rendered
`TIMESTAMP_TRUNC(CREATED, DAY)`, refused for its bare DAY. Each unit with an exact format is now sent by it (a week from
its Monday, as PostgreSQL's), by the hour or the minute cast back to a TIMESTAMP, from every dialect, on the read path,
under a row filter, on the write path and in Superset mode; any other unit, a unit not written as a plain string or
keyword, a keyword where DuckDB or PostgreSQL would read a column of that name, or a third argument is refused, naming
it as written, and after a table or column the caller may not read (or a table it may not write), which is refused as
such. A write calling a function under a quoted name Oracle would be sent under another is refused, as a read is.

The live tests plant rows on Oracle and hold each unit's rows and buckets to PostgreSQL's date_trunc over the same
values (computed here, and read from PostgreSQL itself where `MNEMIQ_PG_DSN` is set), grouped by the truncation and by
its text, and its hour and minute read back with EXTRACT. They skip without
`MNEMIQ_ORACLE_TEST_DSN`, like the adapter suite, whose module docstring has the container recipe.
"""

from __future__ import annotations

import datetime as dt
import os
from collections import Counter

import pytest

from mnemiq.authz.grants import GrantSet
from mnemiq.contract import Column, DeferralReason, Snapshot
from mnemiq.generate.generator import FakeGenerator
from mnemiq.generate.plan_query import Deferred, plan_query
from mnemiq.semantic.retrieval import ContextPacket, RetrievedCard
from mnemiq.sql.decide import decide
from mnemiq.sql.decide_write import decide_write
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.verdict import Approved, ApprovedWrite, Refusal, RefusalCode
from mnemiq.superset.history import decide_statement
from tests.test_function_inventory_by_name import _ByName

GRANT = {"EVENTS": {"ID", "CREATED", "AMOUNT"}}
PLAIN = AccessPolicy(policy_schema=GRANT)
FORMATS = {"minute": "MI", "hour": "HH24", "day": "DD", "week": "IW", "month": "MM", "quarter": "Q", "year": "YYYY"}
DIALECTS = ("oracle", "duckdb", "postgres", "sqlite")
# The dialects in which a bare word in the unit's place is read as the keyword (Oracle and SQLite have no DATE_TRUNC of
# their own), and those that read it as a column's name, as DuckDB and PostgreSQL read any bare word among a call's
# arguments.
KEYWORD_READERS = ("oracle", "sqlite")
WORD_READERS = ("duckdb", "postgres")
CAP = " FETCH FIRST 1000 ROWS ONLY"


def _truncated(unit: str, value: str = "CREATED") -> str:
    """`value` truncated to `unit` as Oracle is sent it: by the hour or the minute cast to a TIMESTAMP, by the day or
    coarser the DATE TRUNC returns."""
    truncated = f"TRUNC({value}, '{FORMATS[unit]}')"
    return f"CAST({truncated} AS TIMESTAMP)" if unit in ("hour", "minute") else truncated


def _decide(sql, dialect="oracle", policy=PLAIN):
    return decide(sql, GRANT, dialect=dialect, target="oracle", policy=policy)


def _sent(verdict) -> str:
    assert isinstance(verdict, Approved), verdict
    return verdict.target_sql


def _refused(verdict, subject) -> Refusal:
    assert isinstance(verdict, Refusal), verdict
    assert verdict.code is RefusalCode.UNPRINTABLE_FOR_TARGET and verdict.subject == subject, verdict
    assert verdict.repairable
    return verdict


# --- each unit, by its format ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("unit", sorted(FORMATS))
def test_a_grouping_by_each_unit_is_sent_by_the_format_that_truncates_to_it(unit):
    sql = (f"SELECT DATE_TRUNC('{unit}', CREATED) AS B, COUNT(*) AS N FROM EVENTS "
           f"GROUP BY DATE_TRUNC('{unit}', CREATED)")
    assert _sent(_decide(sql)) == (f"SELECT {_truncated(unit)} AS B, COUNT(*) AS N FROM EVENTS "
                                   f"GROUP BY {_truncated(unit)}{CAP}")


@pytest.mark.parametrize("dialect", DIALECTS)
@pytest.mark.parametrize("unit", sorted(FORMATS))
def test_each_dialect_the_writer_may_use_is_sent_the_same_truncation(dialect, unit):
    """PostgreSQL and DuckDB read DATE_TRUNC over a timestamp as one node, SQLite, Oracle and DuckDB over a DATE as
    another; each is sent by the unit's format."""
    assert _sent(_decide(f"SELECT DATE_TRUNC('{unit}', CREATED) AS B FROM EVENTS", dialect)) == (
        f"SELECT {_truncated(unit)} AS B FROM EVENTS{CAP}")
    if dialect == "duckdb":
        assert _sent(_decide(f"SELECT DATE_TRUNC('{unit}', CAST(CREATED AS DATE)) AS B FROM EVENTS", dialect)) == (
            f"SELECT {_truncated(unit, 'CAST(CREATED AS DATE)')} AS B FROM EVENTS{CAP}")


@pytest.mark.parametrize("unit, field", [("hour", "HOUR"), ("minute", "MINUTE")])
def test_the_time_of_day_of_a_truncation_is_read_from_a_timestamp(unit, field):
    """EXTRACT reads no hour or minute from a DATE (ORA-30076), the type Oracle's TRUNC returns."""
    sent = _sent(_decide(f"SELECT EXTRACT({field} FROM DATE_TRUNC('{unit}', CREATED)) AS F FROM EVENTS"))
    assert sent == f"SELECT EXTRACT({field} FROM {_truncated(unit)}) AS F FROM EVENTS{CAP}"


def test_a_daily_truncation_is_never_sent_as_the_week_s_first_day():
    for dialect in DIALECTS:
        sent = _sent(_decide("SELECT date_trunc('day', CREATED) AS B FROM EVENTS", dialect))
        assert "'DAY'" not in sent and "TRUNC(CREATED, 'DD')" in sent, (dialect, sent)


# --- what has no exact format is refused, naming it ------------------------------------------------------------------

@pytest.mark.parametrize("dialect", DIALECTS)
@pytest.mark.parametrize("unit", ["microsecond", "millisecond", "second", "decade", "century", "millennium", "days",
                                  "dow"])
def test_a_unit_with_no_exact_format_is_refused_naming_it(dialect, unit):
    refused = _refused(_decide(f"SELECT DATE_TRUNC('{unit}', CREATED) AS B FROM EVENTS", dialect), unit)
    assert refused.message.startswith(f"DATE_TRUNC by the unit '{unit}' is not sent to Oracle")


ABBREVIATIONS = ["d", "m", "w", "q", "y", "h", "s", "dd", "mm", "mi", "hh", "hh24", "iw", "ww", "ddd", "yyyy", "mon",
                 "min", "hr", "yr", "qtr", "wk", "days", "hours", "minutes", "months", "weeks", "years"]


@pytest.mark.parametrize("dialect", DIALECTS)
@pytest.mark.parametrize("unit", ABBREVIATIONS + [word.upper() for word in ABBREVIATIONS])
def test_an_abbreviation_or_a_plural_of_a_unit_is_refused_naming_it(dialect, unit):
    """The unit is the word written, whatever sqlglot spells it out to (it reads a 'D' as DAY, a 'q' as QUARTER)."""
    _refused(_decide(f"SELECT DATE_TRUNC('{unit}', CREATED) AS B FROM EVENTS", dialect), unit)
    if len(unit) == 1:
        _refused(_decide(f"SELECT DATE_TRUNC({unit}, CREATED) AS B FROM EVENTS", dialect), unit)
        _refused(_decide(f"SELECT TIMESTAMP_TRUNC(CREATED, {unit}) AS B FROM EVENTS", dialect), unit)


# Spaced, or spelled with a letter from outside ASCII that looks like the word's or lower-cases to it: a Kelvin sign for
# the k of week, a Cyrillic a in day, a full-width d.
NOT_THE_WORD = [" day", "day ", "wee\u212a", "d\u0430y", "\uff44ay"]


@pytest.mark.parametrize("dialect", DIALECTS)
@pytest.mark.parametrize("unit", NOT_THE_WORD, ids=["leading-space", "trailing-space", "kelvin-sign", "cyrillic-a",
                                                     "full-width-d"])
def test_a_unit_written_otherwise_than_as_the_word_is_refused(dialect, unit):
    _refused(_decide(f"SELECT DATE_TRUNC('{unit}', CREATED) AS B FROM EVENTS", dialect), unit)
    if " " not in unit:
        _refused(_decide(f"SELECT DATE_TRUNC({unit}, CREATED) AS B FROM EVENTS", dialect), unit)
        _refused(_decide(f"SELECT TIMESTAMP_TRUNC(CREATED, {unit}) AS B FROM EVENTS", dialect), unit)


@pytest.mark.parametrize("dialect", DIALECTS)
@pytest.mark.parametrize("unit", sorted(FORMATS))
@pytest.mark.parametrize("case", [str.lower, str.upper, str.capitalize, lambda word: word[0] + word[1:].upper()],
                         ids=["lower", "upper", "capitalized", "mixed"])
def test_each_unit_is_read_in_any_case_of_letter(dialect, unit, case):
    """Written as a string; and as a bare word where the writer's dialect reads one as the keyword."""
    written = case(unit)
    assert _sent(_decide(f"SELECT DATE_TRUNC('{written}', CREATED) AS B FROM EVENTS", dialect)) == (
        f"SELECT {_truncated(unit)} AS B FROM EVENTS{CAP}")
    bare = _decide(f"SELECT DATE_TRUNC({written}, CREATED) AS B FROM EVENTS", dialect)
    if dialect in KEYWORD_READERS:
        assert _sent(bare) == f"SELECT {_truncated(unit)} AS B FROM EVENTS{CAP}"
    else:
        _refused(bare, written)


def test_the_refusal_says_what_is_sent_and_how_to_write_it():
    assert _decide("SELECT DATE_TRUNC('second', CREATED) AS B FROM EVENTS").message == (
        "DATE_TRUNC by the unit 'second' is not sent to Oracle, which has no DATE_TRUNC: this engine sends one there, "
        "as Oracle's TRUNC, only by a unit written as one of 'minute', 'hour', 'day', 'week' (from Monday), 'month', "
        "'quarter' or 'year', and the value it truncates, with nothing else. Truncate by one of those, or write the "
        "statement with Oracle's own date functions.")


NOT_A_UNIT = "a unit not written as a plain string or keyword,"


@pytest.mark.parametrize("dialect, sql, subject, says", [
    ("oracle", "SELECT DATE_TRUNC(:u, CREATED) AS B FROM EVENTS", ":u", f"DATE_TRUNC by :u, {NOT_A_UNIT}"),
    ("duckdb", "SELECT DATE_TRUNC(:u, CREATED) AS B FROM EVENTS", ":u", f"DATE_TRUNC by :u, {NOT_A_UNIT}"),
    ("oracle", "SELECT DATE_TRUNC('da' || 'y', CREATED) AS B FROM EVENTS", "'da' || 'y'",
     f"DATE_TRUNC by 'da' || 'y', {NOT_A_UNIT}"),
    ("oracle", "SELECT DATE_TRUNC(q'[day]', CREATED) AS B FROM EVENTS", "q'[day]'",
     f"DATE_TRUNC by q'[day]', {NOT_A_UNIT}"),
    # A quoted name is a column's to PostgreSQL and DuckDB, whatever sqlglot reads it as.
    *[(dialect, 'SELECT DATE_TRUNC("day", CREATED) AS B FROM EVENTS', '"day"', f'DATE_TRUNC by "day", {NOT_A_UNIT}')
      for dialect in DIALECTS],
    ("oracle", "SELECT DATE_TRUNC('day', CREATED, ID) AS B FROM EVENTS", "day", "DATE_TRUNC written with 3 arguments"),
    ("postgres", "SELECT DATE_TRUNC('day', CREATED, ID) AS B FROM EVENTS", "day",
     "DATE_TRUNC written with 3 arguments"),
    # DuckDB's reading keeps two arguments and drops the third.
    ("duckdb", "SELECT DATE_TRUNC('day', CREATED, ID) AS B FROM EVENTS", "day", "DATE_TRUNC written with 3 arguments"),
    # Written value first, the parse reads the column as the unit.
    ("oracle", "SELECT DATE_TRUNC(CREATED, 'day') AS B FROM EVENTS", "CREATED", "DATE_TRUNC by the unit 'CREATED'"),
    # BigQuery's TIMESTAMP_TRUNC starts a week on Sunday.
    ("oracle", "SELECT TIMESTAMP_TRUNC(CREATED, Week) AS B FROM EVENTS", "Week", "TIMESTAMP_TRUNC by the unit 'Week'"),
])
def test_a_unit_not_written_as_one_or_another_argument_is_refused_naming_it_as_written(dialect, sql, subject, says):
    assert _refused(_decide(sql, dialect), subject).message.startswith(f"{says} is not sent to Oracle")


# --- the other spellings, and Oracle's own TRUNC ---------------------------------------------------------------------

@pytest.mark.parametrize("dialect, sql", [
    ("oracle", "SELECT date_trunc('Day', CREATED) AS B FROM EVENTS"),
    ("oracle", "SELECT DATE_TRUNC(DAY, CREATED) AS B FROM EVENTS"),
    ("oracle", "SELECT TIMESTAMP_TRUNC(CREATED, DAY) AS B FROM EVENTS"),
    ("duckdb", "SELECT DATETRUNC('day', CREATED) AS B FROM EVENTS"),
    ("sqlite", "SELECT TIMESTAMP_TRUNC(CREATED, DAY) AS B FROM EVENTS"),
])
def test_the_other_spellings_of_a_daily_truncation_are_sent_by_day(dialect, sql):
    assert _sent(_decide(sql, dialect)) == f"SELECT TRUNC(CREATED, 'DD') AS B FROM EVENTS{CAP}"


@pytest.mark.parametrize("written", ["TRUNC(CREATED, 'DAY')", "TRUNC(CREATED)", "TRUNC(CREATED, 'MM')",
                                     "trunc(CREATED, 'iw')", "TRUNC(CREATED, 'HH')"])
def test_oracle_s_own_trunc_is_sent_as_written(written):
    """The writer's own Oracle: `TRUNC(CREATED, 'DAY')` is the week's first day there, as written."""
    sent = _sent(_decide(f"SELECT {written} AS B FROM EVENTS"))
    assert sent == f"SELECT {written.replace('trunc', 'TRUNC').replace('iw', 'IW')} AS B FROM EVENTS{CAP}"


def test_a_statement_writing_both_keeps_oracle_s_own_and_truncates_the_other():
    sent = _sent(_decide("SELECT DATE_TRUNC('day', CREATED) AS D, TRUNC(CREATED, 'DAY') AS W FROM EVENTS"))
    assert sent == f"SELECT TRUNC(CREATED, 'DD') AS D, TRUNC(CREATED, 'DAY') AS W FROM EVENTS{CAP}"


def test_the_statement_as_written_keeps_its_own_truncation():
    """Only the statement rendered for Oracle is rewritten: the one as written, which the decider also holds to the
    shared binding, is left as it was read."""
    from mnemiq.sql.decide import _as_oracle_receives
    from mnemiq.sql.guard import check_shape

    sql = "SELECT DATE_TRUNC('day', CREATED) AS D, TRUNC(CREATED, 'DAY') AS W FROM EVENTS"
    written = check_shape(sql, dialect="oracle", executes_as="oracle", columns=GRANT)
    before = written.sql(dialect="oracle")
    received = _as_oracle_receives(written, GRANT, sql, "oracle", visible=GRANT, policy=PLAIN, registry=None)
    assert written.sql(dialect="oracle") == before and "TRUNC(CREATED, 'DAY') AS D" in before
    assert "TRUNC(CREATED, 'DD') AS D" in received.sql(dialect="oracle")


def test_a_value_holding_commas_of_its_own_is_one_argument():
    sent = _sent(_decide("SELECT DATE_TRUNC('day', COALESCE(CREATED, CREATED)) AS B FROM EVENTS"))
    assert sent == f"SELECT TRUNC(COALESCE(CREATED, CREATED), 'DD') AS B FROM EVENTS{CAP}"


def test_a_truncation_inside_another_is_sent_by_each_unit():
    sent = _sent(_decide("SELECT DATE_TRUNC('month', DATE_TRUNC('week', CREATED)) AS B FROM EVENTS"))
    assert sent == f"SELECT TRUNC(TRUNC(CREATED, 'IW'), 'MM') AS B FROM EVENTS{CAP}"


NESTED = [(outer, inner) for outer in sorted(FORMATS) for inner in ("day", "week", "month")]


@pytest.mark.parametrize("outer, inner", NESTED)
def test_each_truncation_of_a_nested_one_is_sent_by_its_own_unit(outer, inner):
    """The cast around a truncation to the hour or the minute holds the truncation inside it as sent too."""
    sent = _sent(_decide(f"SELECT DATE_TRUNC('{outer}', DATE_TRUNC('{inner}', CREATED)) AS B FROM EVENTS"))
    assert sent == f"SELECT {_truncated(outer, _truncated(inner))} AS B FROM EVENTS{CAP}"
    verdict = _write(f"UPDATE EVENTS SET CREATED = DATE_TRUNC('{outer}', DATE_TRUNC('{inner}', CREATED)) WHERE ID = 1")
    assert isinstance(verdict, ApprovedWrite), verdict
    assert verdict.target_sql == f"UPDATE EVENTS SET CREATED = {_truncated(outer, _truncated(inner))} WHERE ID = 1"


@pytest.mark.parametrize("dialect", DIALECTS)
@pytest.mark.parametrize("call", ["DATE_TRUNC('day', CREATED, )", "DATE_TRUNC(, 'day', CREATED)",
                                  "TIMESTAMP_TRUNC(CREATED, DAY, )"])
def test_an_empty_argument_is_no_argument(dialect, call):
    """sqlglot's parse leaves an empty argument out of every call (COALESCE(a, , b) is sent as COALESCE(a, b)), so a
    truncation is held to the arguments it reads."""
    verdict = _decide(f"SELECT {call} AS B FROM EVENTS", dialect)
    if "DAY" in call and dialect in WORD_READERS:
        _refused(verdict, "DAY")  # a bare word, a column's name there
    else:
        assert _sent(verdict) == f"SELECT TRUNC(CREATED, 'DD') AS B FROM EVENTS{CAP}"


# --- a bare word, which DuckDB and PostgreSQL read as a column ---------------------------------------------------------

BARE = [("DATE_TRUNC(DAY, CREATED)", "DAY", "DATE_TRUNC"), ("DATE_TRUNC(day, CREATED)", "day", "DATE_TRUNC"),
        ("DATE_TRUNC(Month, CREATED)", "Month", "DATE_TRUNC"), ("TIMESTAMP_TRUNC(CREATED, HOUR)", "HOUR", "TIMESTAMP_TRUNC")]
BARE_TO_A_WORD_READER = ([(dialect, *bare) for dialect in WORD_READERS for bare in BARE]
                         + [("duckdb", "DATETRUNC(day, CREATED)", "day", "DATETRUNC")])
# A table with columns named as units, as a bare word reads one in DuckDB and PostgreSQL.
WITH_UNIT_NAMES = {"EVENTS": {"ID", "CREATED", "AMOUNT", "DAY", "MONTH", "HOUR"}}


def _with_unit_names(sql, dialect):
    return decide(sql, WITH_UNIT_NAMES, dialect=dialect, target="oracle",
                  policy=AccessPolicy(policy_schema=WITH_UNIT_NAMES))


@pytest.mark.parametrize("dialect, call, word, name", BARE_TO_A_WORD_READER)
def test_a_bare_word_duckdb_and_postgresql_read_as_a_column_is_refused(dialect, call, word, name):
    """DuckDB and PostgreSQL read `DATE_TRUNC(DAY, CREATED)` as a truncation by the unit a column DAY holds, and refuse
    it where no table has one. Sent as Oracle's TRUNC by the day, every row would be truncated by the day whatever the
    column holds. Refused whether or not a table read has such a column, on a read and on a write, saying to write the
    unit as a string."""
    engine = {"duckdb": "DuckDB", "postgres": "PostgreSQL"}[dialect]
    for verdict in (_decide(f"SELECT {call} AS B FROM EVENTS", dialect),
                    _with_unit_names(f"SELECT {call} AS B FROM EVENTS", dialect),
                    _write(f"UPDATE EVENTS SET AMOUNT = 0 WHERE {call} = DATE '2024-01-03'", dialect)):
        refused = _refused(verdict, word)
        assert refused.message.startswith(
            f"{name} by {word}, which {engine} reads as a column's name, not a unit, is not sent to Oracle"), refused
        assert "Write the unit as a string, such as 'day', or write the statement" in refused.message, refused


@pytest.mark.parametrize("dialect", KEYWORD_READERS)
@pytest.mark.parametrize("call, word, name", BARE)
def test_a_bare_word_is_the_unit_to_an_oracle_or_sqlite_writer(dialect, call, word, name):
    """Neither has a DATE_TRUNC of its own to read a column in: the writer is read as writing the keyword."""
    for verdict in (_decide(f"SELECT {call} AS B FROM EVENTS", dialect),
                    _with_unit_names(f"SELECT {call} AS B FROM EVENTS", dialect)):
        assert _sent(verdict) == f"SELECT {_truncated(word.lower())} AS B FROM EVENTS{CAP}"


def test_duckdb_reads_a_bare_word_unit_as_a_column_s_value():
    """What the refusal rests on, in DuckDB itself: a column DAY holding 'week' truncates by the week."""
    duckdb = pytest.importorskip("duckdb")
    con = duckdb.connect()
    con.execute("CREATE TABLE T (TS TIMESTAMP, DAY VARCHAR)")
    con.execute("INSERT INTO T VALUES (TIMESTAMP '2024-01-03 13:47:21', 'week')")
    assert con.execute("SELECT DATE_TRUNC(DAY, TS) FROM T").fetchall() == [(dt.datetime(2024, 1, 1),)]


# --- every path that sends a statement to Oracle ---------------------------------------------------------------------

@pytest.mark.parametrize("unit", ["day", "hour"])
def test_the_policy_s_rewrite_sends_the_unit_s_format(unit):
    """Under a row filter the statement is rewritten, sent as rewritten and decided again as sent."""
    sent = _sent(_decide(f"SELECT DATE_TRUNC('{unit}', CREATED) AS B, SUM(AMOUNT) AS S FROM EVENTS "
                         f"GROUP BY DATE_TRUNC('{unit}', CREATED)",
                         policy=AccessPolicy(row_filters={"EVENTS": "AMOUNT > 0"}, policy_schema=GRANT)))
    assert sent.startswith(f"SELECT {_truncated(unit)} AS B, SUM(AMOUNT) AS S FROM (SELECT ")
    assert sent.endswith(f"GROUP BY {_truncated(unit)}{CAP}") and "'DAY'" not in sent


def _write(sql, dialect="oracle"):
    return decide_write(sql, GRANT, GrantSet(frozenset(GRANT), writable=frozenset(GRANT)), policy=PLAIN,
                        dialect=dialect, target="oracle", writes_enabled=True)


@pytest.mark.parametrize("dialect", ["oracle", "postgres"])
def test_a_write_on_oracle_is_sent_by_the_unit_s_format(dialect):
    verdict = _write("UPDATE EVENTS SET AMOUNT = 0 WHERE DATE_TRUNC('day', CREATED) = DATE '2024-01-03'", dialect)
    assert isinstance(verdict, ApprovedWrite), verdict
    assert verdict.target_sql.startswith("UPDATE EVENTS SET AMOUNT = 0 WHERE TRUNC(CREATED, 'DD') = ")
    verdict = _write("INSERT INTO EVENTS (ID, CREATED, AMOUNT) SELECT ID + 1000, DATE_TRUNC('week', CREATED), AMOUNT "
                     "FROM EVENTS WHERE ID < 5", dialect)
    assert isinstance(verdict, ApprovedWrite), verdict
    assert verdict.target_sql == ("INSERT INTO EVENTS (ID, CREATED, AMOUNT) SELECT ID + 1000, TRUNC(CREATED, 'IW'), "
                                  "AMOUNT FROM EVENTS WHERE ID < 5")
    verdict = _write("DELETE FROM EVENTS WHERE DATE_TRUNC('hour', CREATED) = TIMESTAMP '2024-01-03 10:00:00'", dialect)
    assert isinstance(verdict, ApprovedWrite), verdict
    assert verdict.target_sql.startswith("DELETE FROM EVENTS WHERE CAST(TRUNC(CREATED, 'HH24') AS TIMESTAMP) = ")


def test_a_write_by_a_unit_with_no_exact_format_is_refused():
    _refused(_write("DELETE FROM EVENTS WHERE DATE_TRUNC('second', CREATED) = TIMESTAMP '2024-01-03 10:00:00'"),
             "second")


SCHEMA_NAMED = [
    ("oracle", "TIMESTAMP_TRUNC(CREATED, DAY)", "timestamp_trunc"),
    ("oracle", "DATE_TRUNC('day', CREATED)", "date_trunc"),
    ("postgres", "DATE_TRUNC('day', CREATED)", "date_trunc"),
]


@pytest.mark.parametrize("dialect, call, name", SCHEMA_NAMED)
def test_a_write_naming_a_function_the_schema_defines_is_refused_as_a_read_is(dialect, call, name):
    """Oracle runs the schema's function of a name the statement writes: sent as TRUNC, the write would run another
    function than the one written. Asked of the source as on the read path, by the name as written."""
    write = f"UPDATE EVENTS SET AMOUNT = 0 WHERE {call} = DATE '2024-01-03'"
    read = f"SELECT {call} AS B FROM EVENTS"
    for defined in ((name,), ()):
        source = _ByName(defined=defined)
        wrote = decide_write(write, GRANT, GrantSet(frozenset(GRANT), writable=frozenset(GRANT)), adapter=source,
                             policy=PLAIN, dialect=dialect, target="oracle", writes_enabled=True)
        asked = sorted(set().union(*source.asked))
        read_verdict = decide(read, GRANT, adapter=_ByName(defined=defined), dialect=dialect, target="oracle",
                              policy=PLAIN)
        if defined:
            for verdict in (wrote, read_verdict):
                assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNMODELLED_CALL, verdict
                assert verdict.subject == name, verdict
            assert name in asked, asked
        else:
            assert isinstance(wrote, ApprovedWrite) and "TRUNC(CREATED, 'DD')" in wrote.target_sql, wrote
            assert isinstance(read_verdict, Approved), read_verdict


def test_a_write_keeps_oracle_s_own_trunc():
    verdict = _write("DELETE FROM EVENTS WHERE TRUNC(CREATED, 'DAY') = DATE '2023-12-31'")
    assert isinstance(verdict, ApprovedWrite) and "TRUNC(CREATED, 'DAY')" in verdict.target_sql, verdict


# --- a table the caller may not read is refused as such, first -------------------------------------------------------

# A truncation Oracle is not sent, over `{table}`, with the subject of its refusal.
UNSENT = [
    ("SELECT DATE_TRUNC('second', CREATED) AS B FROM {table}", "second"),
    ("SELECT DATE_TRUNC('day', CREATED, ID) AS B FROM {table}", "day"),
    ("WITH A AS (SELECT CREATED FROM {table}) SELECT DATE_TRUNC('second', CREATED) AS B FROM A", "second"),
]
UNSENT_WRITES = [
    "UPDATE {table} SET AMOUNT = 0 WHERE DATE_TRUNC('second', CREATED) = TIMESTAMP '2024-01-03 10:00:00'",
    "DELETE FROM {table} WHERE DATE_TRUNC('second', CREATED) = TIMESTAMP '2024-01-03 10:00:00'",
    "INSERT INTO EVENTS (ID, CREATED, AMOUNT) SELECT ID + 1000, DATE_TRUNC('second', CREATED), AMOUNT FROM {table}",
]


def _unauthorized(verdict) -> None:
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNAUTHORIZED_TABLE, verdict
    assert verdict.subject == "ARCHIVE" and not verdict.repairable, verdict


@pytest.mark.parametrize("dialect", DIALECTS)
@pytest.mark.parametrize("sql, subject", UNSENT)
def test_a_table_the_caller_may_not_read_is_refused_before_a_truncation_oracle_is_not_sent(dialect, sql, subject):
    """A table outside the grant is refused as such, which no other statement repairs; the truncation's refusal asks
    the writer for another statement, which may read other tables."""
    _refused(_decide(sql.format(table="EVENTS"), dialect), subject)
    _unauthorized(_decide(sql.format(table="ARCHIVE"), dialect))


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_table_s_name_is_read_as_oracle_reads_it_before_a_truncation_oracle_is_not_sent(dialect):
    """Unquoted, `events` is Oracle's EVENTS, written otherwise than as listed; quoted, `"events"` is another table,
    which the caller may not read. Each is that refusal, whatever the writer's dialect, on a read and on a write."""
    for sql in ("SELECT DATE_TRUNC('second', CREATED) AS B FROM {table}",
                "DELETE FROM {table} WHERE DATE_TRUNC('second', CREATED) = TIMESTAMP '2024-01-03 10:00:00'"):
        decided = _write if sql.startswith("DELETE") else _decide
        refused = decided(sql.format(table="events"), dialect)
        assert isinstance(refused, Refusal) and refused.code is RefusalCode.UNKNOWN_TABLE, refused
        assert refused.subject == "EVENTS", refused
        refused = decided(sql.format(table='"events"'), dialect)
        assert isinstance(refused, Refusal) and refused.code is RefusalCode.UNAUTHORIZED_TABLE, refused
        assert refused.subject == "events", refused


@pytest.mark.parametrize("dialect", WORD_READERS)
def test_a_table_the_caller_may_not_read_is_refused_before_a_bare_word_unit(dialect):
    _refused(_decide("SELECT DATE_TRUNC(DAY, CREATED) AS B FROM EVENTS", dialect), "DAY")
    _unauthorized(_decide("SELECT DATE_TRUNC(DAY, CREATED) AS B FROM ARCHIVE", dialect))


@pytest.mark.parametrize("dialect", DIALECTS)
@pytest.mark.parametrize("sql", UNSENT_WRITES)
def test_a_write_reading_a_table_the_caller_may_not_read_is_refused_before_its_truncation(dialect, sql):
    _refused(_write(sql.format(table="EVENTS"), dialect), "second")
    _unauthorized(_write(sql.format(table="ARCHIVE"), dialect))


# A policy denying, or masking, the column each truncation reads; and one denying another column, which leaves it read.
POLICY_SCHEMA = {"EVENTS": {"ID", "CREATED", "AMOUNT", "NOTE"}}
DENIED = AccessPolicy(denied={("EVENTS", "CREATED")}, policy_schema=POLICY_SCHEMA)
MASKED = AccessPolicy(masked={("EVENTS", "CREATED")}, policy_schema=POLICY_SCHEMA)
ANOTHER_DENIED = AccessPolicy(denied={("EVENTS", "NOTE")}, policy_schema=POLICY_SCHEMA)


def _column_refused(verdict, code) -> None:
    assert isinstance(verdict, Refusal) and verdict.code is code and verdict.subject == "CREATED", verdict


@pytest.mark.parametrize("dialect", DIALECTS)
@pytest.mark.parametrize("sql, subject", UNSENT)
def test_a_column_the_policy_denies_is_refused_before_a_truncation_oracle_is_not_sent(dialect, sql, subject):
    """A column the caller may not read is refused as such, which the Ask path defers on, as a table is; a masked one
    used in the truncation is refused as it is anywhere but a bare projection. A policy on another column leaves the
    truncation's refusal."""
    sql = sql.format(table="EVENTS")
    refused = _decide(sql, dialect, policy=DENIED)
    _column_refused(refused, RefusalCode.UNAUTHORIZED_COLUMN)
    assert not refused.repairable
    _column_refused(_decide(sql, dialect, policy=MASKED), RefusalCode.MASKED_COLUMN_IN_PREDICATE)
    _refused(_decide(sql, dialect, policy=ANOTHER_DENIED), subject)


def _write_under(sql, dialect, policy, writable=GRANT):
    return decide_write(sql, GRANT, GrantSet(frozenset(GRANT), writable=frozenset(writable)), policy=policy,
                        dialect=dialect, target="oracle", writes_enabled=True)


@pytest.mark.parametrize("dialect", DIALECTS)
@pytest.mark.parametrize("sql", UNSENT_WRITES)
def test_a_write_s_column_the_policy_denies_or_masks_is_refused_before_its_truncation(dialect, sql):
    """A write needs a column's raw value, so a masked one is refused as a denied one is."""
    sql = sql.format(table="EVENTS")
    _column_refused(_write_under(sql, dialect, DENIED), RefusalCode.UNAUTHORIZED_COLUMN)
    _column_refused(_write_under(sql, dialect, MASKED), RefusalCode.UNAUTHORIZED_COLUMN)
    _refused(_write_under(sql, dialect, ANOTHER_DENIED), "second")


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_write_to_a_table_the_caller_may_not_write_is_refused_before_its_truncation(dialect):
    sql = "INSERT INTO EVENTS (ID, CREATED, AMOUNT) SELECT ID + 1000, DATE_TRUNC('second', CREATED), AMOUNT FROM EVENTS"
    refused = _write_under(sql, dialect, PLAIN, writable={})
    assert isinstance(refused, Refusal) and refused.code is RefusalCode.UNAUTHORIZED_WRITE, refused
    assert refused.subject == "EVENTS", refused
    _refused(_write_under(sql, dialect, PLAIN), "second")


ASK_SNAPSHOT = Snapshot(version="v1", source_id="only", created_at="t", columns=[
    Column(id=f"{table}.{name}", object_id=table, name=name) for table in ("EVENTS", "ARCHIVE")
    for name in ("ID", "CREATED")])


def _ask(replies, dialect):
    generator = FakeGenerator(['{"sql": "%s"}' % reply for reply in replies])
    packet = ContextPacket(question="q", cards=[RetrievedCard(object_id="EVENTS", card="TABLE EVENTS", score=1.0)],
                           grant_fingerprint="fp", enrichment_version="v1", withheld=None)
    outcome = plan_query(packet, ASK_SNAPSHOT, GrantSet(frozenset({"EVENTS"})), generator, dialect=dialect,
                         target="oracle")
    return outcome, generator


@pytest.mark.parametrize("dialect", ["oracle", "postgres"])
def test_the_ask_path_defers_on_a_table_the_caller_may_not_read_before_its_truncation(dialect):
    """Asked to repair the truncation, a writer can answer from a table the caller may read, and the question is
    answered from another table than the one it needed: the Ask path defers on access, without asking for a repair."""
    outcome, generator = _ask(["SELECT DATE_TRUNC('second', CREATED) AS B FROM ARCHIVE",
                               "SELECT DATE_TRUNC('minute', CREATED) AS B FROM EVENTS"], dialect)
    assert isinstance(outcome, Deferred) and outcome.code is DeferralReason.AUTHORIZATION, outcome
    assert outcome.refusal == RefusalCode.UNAUTHORIZED_TABLE.value and generator.calls == [None], outcome
    # On a table the caller may read, the truncation is repaired.
    outcome, generator = _ask(["SELECT DATE_TRUNC('second', CREATED) AS B FROM EVENTS",
                               "SELECT DATE_TRUNC('minute', CREATED) AS B FROM EVENTS"], dialect)
    assert isinstance(outcome, Approved) and len(generator.calls) == 2, outcome


@pytest.mark.parametrize("dialect", ["oracle", "postgres"])
def test_the_ask_path_defers_on_a_column_the_caller_may_not_read_before_its_truncation(dialect):
    """The same with a column the policy denies (one marked as holding direct personal data): no repair is asked for,
    which could answer from another column."""
    snapshot = ASK_SNAPSHOT.model_copy(update={"columns": [
        *ASK_SNAPSHOT.columns, Column(id="EVENTS.HIRED", object_id="EVENTS", name="HIRED", pii_level="direct")]})
    generator = FakeGenerator(['{"sql": "%s"}' % reply for reply in (
        "SELECT DATE_TRUNC('second', HIRED) AS B FROM EVENTS", "SELECT DATE_TRUNC('minute', CREATED) AS B FROM EVENTS")])
    packet = ContextPacket(question="q", cards=[RetrievedCard(object_id="EVENTS", card="TABLE EVENTS", score=1.0)],
                           grant_fingerprint="fp", enrichment_version="v1", withheld=None)
    outcome = plan_query(packet, snapshot, GrantSet(frozenset({"EVENTS"})), generator, dialect=dialect,
                         target="oracle")
    assert isinstance(outcome, Deferred) and outcome.code is DeferralReason.AUTHORIZATION, outcome
    assert outcome.refusal == RefusalCode.UNAUTHORIZED_COLUMN.value and generator.calls == [None], outcome


# --- a call Oracle would be sent under another name, on a write as on a read -----------------------------------------

NOTED = {"EVENTS": {"ID", "CREATED", "AMOUNT", "NOTE"}}
# Quoted, each names the function stored under that name exactly, where sqlglot writes it for Oracle as a builtin.
QUOTED = ["\"DATE_TRUNC\"('day', CREATED)", "\"date_trunc\"('day', CREATED)", "\"Date_Trunc\"('day', CREATED)",
          "\"LCASE\"(NOTE)", "\"Lcase\"(NOTE)", "\"IFNULL\"(NOTE, 'x')", "\"CEILING\"(AMOUNT)", "\"lower\"(NOTE)",
          "\"Lower\"(NOTE)"]


def _noted(sql, dialect, defined=None, *, write=False):
    adapter = None if defined is None else _ByName(defined=defined)
    policy = AccessPolicy(policy_schema=NOTED)
    if write:
        return decide_write(sql, NOTED, GrantSet(frozenset(NOTED), writable=frozenset(NOTED)), adapter=adapter,
                            policy=policy, dialect=dialect, target="oracle", writes_enabled=True)
    return decide(sql, NOTED, adapter=adapter, dialect=dialect, target="oracle", policy=policy)


@pytest.mark.parametrize("dialect", ["oracle", "postgres", "duckdb"])
@pytest.mark.parametrize("call", QUOTED)
def test_a_write_calling_a_quoted_name_oracle_would_be_sent_under_another_is_refused_as_a_read_is(dialect, call):
    """Sent as the builtin, the write would run another function than the one it names. Refused in the read's words,
    whatever the source defines."""
    name = call[1:call.index('"', 1)]
    for defined in (None, (), (name,)):
        read = _noted(f"SELECT {call} AS V FROM EVENTS", dialect, defined)
        assert isinstance(read, Refusal) and read.code is RefusalCode.UNPRINTABLE_FOR_TARGET, read
        assert read.subject == name, read
        for write in (f"UPDATE EVENTS SET NOTE = {call} WHERE ID = 1", f"DELETE FROM EVENTS WHERE {call} IS NULL",
                      f"INSERT INTO EVENTS (ID, NOTE) SELECT ID + 1000, {call} FROM EVENTS"):
            wrote = _noted(write, dialect, defined, write=True)
            assert isinstance(wrote, Refusal), (write, wrote)
            assert (wrote.code, wrote.subject, wrote.message) == (read.code, read.subject, read.message), write


@pytest.mark.parametrize("dialect", ["oracle", "postgres"])
@pytest.mark.parametrize("call, sent", [("LCASE(NOTE)", "LOWER(NOTE)"), ("\"LOWER\"(NOTE)", "LOWER(NOTE)"),
                                        ("IFNULL(NOTE, 'x')", "COALESCE(NOTE, 'x')"), ("CEILING(AMOUNT)", "CEIL(AMOUNT)"),
                                        ("DATE_TRUNC('day', CREATED)", "TRUNC(CREATED, 'DD')")])
def test_a_write_calling_a_name_as_oracle_reads_it_is_sent(dialect, call, sent):
    """Unquoted, or quoted as Oracle stores the builtin's name, a call names what Oracle runs for the name sent."""
    wrote = _noted(f"UPDATE EVENTS SET NOTE = {call} WHERE ID = 1", dialect, write=True)
    assert isinstance(wrote, ApprovedWrite) and wrote.target_sql == f"UPDATE EVENTS SET NOTE = {sent} WHERE ID = 1", wrote


class _OracleSource(_ByName):
    dialect = "oracle"


SNAPSHOT = Snapshot(version="v1", source_id="only", created_at="t", columns=[
    Column(id="EVENTS.ID", object_id="EVENTS", name="ID", data_type="NUMBER"),
    Column(id="EVENTS.CREATED", object_id="EVENTS", name="CREATED", data_type="TIMESTAMP(6)"),
    Column(id="EVENTS.AMOUNT", object_id="EVENTS", name="AMOUNT", data_type="NUMBER")])


def test_superset_mode_on_oracle_sends_the_unit_s_format():
    """Superset mode decides a statement in its source's dialect (`decide_statement`)."""
    verdict = decide_statement("SELECT DATE_TRUNC('day', CREATED) AS B, SUM(AMOUNT) AS S FROM EVENTS "
                               "GROUP BY DATE_TRUNC('day', CREATED)", adapter=_OracleSource(), snapshot=SNAPSHOT,
                               grants=GrantSet(frozenset({"EVENTS"})), guard_fanout=False)
    assert _sent(verdict) == (f"SELECT TRUNC(CREATED, 'DD') AS B, SUM(AMOUNT) AS S FROM EVENTS "
                              f"GROUP BY TRUNC(CREATED, 'DD'){CAP}")


# --- live: Oracle's buckets are PostgreSQL's -------------------------------------------------------------------------

ORACLE_DSN = os.environ.get("MNEMIQ_ORACLE_TEST_DSN")
PG_DSN = os.environ.get("MNEMIQ_PG_DSN")
TABLE = "MNEMIQ_TRUNC_EVENTS"
LIVE_GRANT = {TABLE: {"ID", "TS", "D", "AMOUNT"}}
# Each boundary a unit can get wrong: a Sunday and the Monday after it, a year's first days in the last ISO week of the
# year before and the last days in the first of the next, a leap day, a quarter's last second and the next one's first,
# the last microsecond of a day and of a year, and an hour's.
VALUES = [dt.datetime(2020, 12, 27, 23, 59, 59, 999999), dt.datetime(2020, 12, 28),
          dt.datetime(2021, 1, 1, 12, 30, 15, 500000), dt.datetime(2021, 1, 3, 23), dt.datetime(2021, 1, 4, 0, 0, 1),
          dt.datetime(2024, 2, 29, 13, 47, 21, 123456),
          dt.datetime(2024, 3, 31, 23, 59, 59), dt.datetime(2024, 4, 1), dt.datetime(2024, 4, 1, 0, 59, 59, 999999),
          dt.datetime(2024, 4, 1, 1), dt.datetime(2024, 12, 29, 10), dt.datetime(2024, 12, 30, 0, 0, 1),
          dt.datetime(2024, 12, 31, 23, 59, 59, 999999), dt.datetime(2025, 1, 1), dt.datetime(2025, 6, 15, 8, 5, 30)]


def _postgres_date_trunc(unit: str, value: dt.datetime) -> dt.datetime:
    """PostgreSQL's date_trunc(unit, timestamp), as its documentation states it: the value with every field below the
    unit at its start, a week from its Monday and a quarter from its first month."""
    if unit == "week":
        day = value.date() - dt.timedelta(days=value.weekday())
        return dt.datetime(day.year, day.month, day.day)
    if unit == "quarter":
        return dt.datetime(value.year, 3 * ((value.month - 1) // 3) + 1, 1)
    keep = ["year", "month", "day", "hour", "minute"].index(unit) + 1
    parts = [value.year, value.month, value.day, value.hour, value.minute][:keep]
    return dt.datetime(*parts, *([1] * max(0, 3 - keep)))


@pytest.fixture(scope="module")
def oracle_cursor():
    if not ORACLE_DSN:
        pytest.skip("set MNEMIQ_ORACLE_TEST_DSN to run against Oracle")
    oracledb = pytest.importorskip("oracledb")
    con = oracledb.connect(user=os.environ.get("MNEMIQ_ORACLE_TEST_USER", "appuser"),
                           password=os.environ.get("MNEMIQ_ORACLE_TEST_PASSWORD", "apppw"), dsn=ORACLE_DSN)
    cursor = con.cursor()

    def drop():
        try:
            cursor.execute(f"DROP TABLE {TABLE} PURGE")
        except oracledb.DatabaseError:
            pass  # not there

    drop()
    cursor.execute(f"CREATE TABLE {TABLE} (ID NUMBER, TS TIMESTAMP(6), D DATE, AMOUNT NUMBER)")
    # Bound as a DATE otherwise, which drops the fraction of a second.
    cursor.setinputsizes(None, oracledb.DB_TYPE_TIMESTAMP, oracledb.DB_TYPE_DATE, None)
    cursor.executemany(f"INSERT INTO {TABLE} VALUES (:1, :2, :3, :4)",
                       [(i, value, value.replace(microsecond=0), i * 10) for i, value in enumerate(VALUES, 1)])
    con.commit()
    yield cursor
    drop()
    con.close()


def _rows(cursor, verdict) -> list[tuple]:
    return [tuple(row) for row in cursor.execute(_sent(verdict)).fetchall()]


@pytest.mark.integration
@pytest.mark.parametrize("territory", ["AMERICA", "GERMANY"])  # a week from Sunday there, from Monday here
@pytest.mark.parametrize("column", ["TS", "D"])
@pytest.mark.parametrize("unit", sorted(FORMATS))
def test_live_each_unit_s_rows_and_buckets_are_postgresql_s(oracle_cursor, territory, column, unit):
    oracle_cursor.execute(f"ALTER SESSION SET NLS_TERRITORY = '{territory}'")
    values = [value if column == "TS" else value.replace(microsecond=0) for value in VALUES]
    truth = [_postgres_date_trunc(unit, value) for value in values]
    for dialect in DIALECTS:
        rows = decide(f"SELECT ID, DATE_TRUNC('{unit}', {column}) AS B FROM {TABLE} ORDER BY ID", LIVE_GRANT,
                      dialect=dialect, target="oracle", policy=AccessPolicy(policy_schema=LIVE_GRANT))
        assert _rows(oracle_cursor, rows) == list(enumerate(truth, 1)), dialect
        buckets = decide(f"SELECT DATE_TRUNC('{unit}', {column}) AS B, COUNT(*) AS N, SUM(AMOUNT) AS S FROM {TABLE} "
                         f"GROUP BY DATE_TRUNC('{unit}', {column}) ORDER BY B", LIVE_GRANT, dialect=dialect,
                         target="oracle", policy=AccessPolicy(policy_schema=LIVE_GRANT))
        expected = {}
        for i, bucket in enumerate(truth, 1):
            count, total = expected.get(bucket, (0, 0))
            expected[bucket] = (count + 1, total + i * 10)
        assert _rows(oracle_cursor, buckets) == [(b, n, s) for b, (n, s) in sorted(expected.items())], dialect


@pytest.mark.integration
def test_live_the_rendering_a_daily_truncation_had_returns_each_week_s_sunday(oracle_cursor):
    """`TRUNC(TS, 'DAY')`, what `DATE_TRUNC('day', TS)` was sent as, and the writer's own Oracle sent as written."""
    oracle_cursor.execute("ALTER SESSION SET NLS_TERRITORY = 'AMERICA'")
    rows = _rows(oracle_cursor, decide(f"SELECT ID, TRUNC(TS, 'DAY') AS B FROM {TABLE} ORDER BY ID", LIVE_GRANT,
                                       dialect="oracle", target="oracle",
                                       policy=AccessPolicy(policy_schema=LIVE_GRANT)))
    days = [_postgres_date_trunc("day", value) for value in VALUES]
    assert rows == [(i, day - dt.timedelta(days=(day.weekday() + 1) % 7)) for i, day in enumerate(days, 1)]
    differ = sum(b != day for (_, b), day in zip(rows, days))
    assert differ == sum(day.weekday() != 6 for day in days) > 0  # every day but a Sunday


@pytest.mark.integration
@pytest.mark.parametrize("text", ["TO_CHAR({})", "CAST({} AS VARCHAR2(40))", "{} || ''"])
@pytest.mark.parametrize("unit", sorted(FORMATS))
def test_live_a_grouping_by_a_truncation_s_text_has_postgresql_s_buckets(oracle_cursor, unit, text):
    for setting in ("NLS_TERRITORY = 'AMERICA'", "NLS_DATE_FORMAT = 'DD-MON-RR'",
                    "NLS_TIMESTAMP_FORMAT = 'DD-MON-RR HH.MI.SSXFF AM'"):
        oracle_cursor.execute(f"ALTER SESSION SET {setting}")
    labelled = text.format(f"DATE_TRUNC('{unit}', TS)")
    verdict = decide(f"SELECT {labelled} AS T, COUNT(*) AS N FROM {TABLE} GROUP BY {labelled}", LIVE_GRANT,
                     dialect="oracle", target="oracle", policy=AccessPolicy(policy_schema=LIVE_GRANT))
    buckets = Counter(_postgres_date_trunc(unit, value) for value in VALUES)
    assert sorted(n for _, n in _rows(oracle_cursor, verdict)) == sorted(buckets.values())


@pytest.mark.integration
@pytest.mark.parametrize("column", ["TS", "D"])
@pytest.mark.parametrize("unit, field", [("hour", "HOUR"), ("minute", "MINUTE")])
def test_live_extract_reads_the_time_of_day_of_a_truncation(oracle_cursor, column, unit, field):
    verdict = decide(f"SELECT ID, EXTRACT({field} FROM DATE_TRUNC('{unit}', {column})) AS F FROM {TABLE} ORDER BY ID",
                     LIVE_GRANT, dialect="oracle", target="oracle", policy=AccessPolicy(policy_schema=LIVE_GRANT))
    assert _rows(oracle_cursor, verdict) == [(i, getattr(_postgres_date_trunc(unit, value), field.lower()))
                                             for i, value in enumerate(VALUES, 1)]


@pytest.mark.integration
@pytest.mark.parametrize("outer, inner", NESTED)
def test_live_a_nested_truncation_s_rows_are_postgresql_s(oracle_cursor, outer, inner):
    verdict = decide(f"SELECT ID, DATE_TRUNC('{outer}', DATE_TRUNC('{inner}', TS)) AS B FROM {TABLE} ORDER BY ID",
                     LIVE_GRANT, dialect="oracle", target="oracle", policy=AccessPolicy(policy_schema=LIVE_GRANT))
    assert _rows(oracle_cursor, verdict) == [(i, _postgres_date_trunc(outer, _postgres_date_trunc(inner, value)))
                                             for i, value in enumerate(VALUES, 1)]


@pytest.mark.integration
@pytest.mark.parametrize("inner", ["day", "week"])
def test_live_a_write_of_a_nested_truncation_stores_postgresql_s_bucket(oracle_cursor, inner):
    """Sent as approved, inside a transaction rolled back after."""
    verdict = decide_write(f"UPDATE {TABLE} SET TS = DATE_TRUNC('hour', DATE_TRUNC('{inner}', TS)) WHERE ID = 3",
                           LIVE_GRANT, GrantSet(frozenset(LIVE_GRANT), writable=frozenset(LIVE_GRANT)),
                           policy=AccessPolicy(policy_schema=LIVE_GRANT), dialect="oracle", target="oracle",
                           writes_enabled=True)
    assert isinstance(verdict, ApprovedWrite), verdict
    try:
        oracle_cursor.execute(verdict.target_sql)
        (stored,) = oracle_cursor.execute(f"SELECT TS FROM {TABLE} WHERE ID = 3").fetchone()
    finally:
        oracle_cursor.connection.rollback()
    assert stored == _postgres_date_trunc("hour", _postgres_date_trunc(inner, VALUES[2]))


@pytest.mark.integration
@pytest.mark.skipif(not PG_DSN, reason="set MNEMIQ_PG_DSN to read PostgreSQL's date_trunc")
@pytest.mark.parametrize("unit", sorted(FORMATS))
def test_live_the_buckets_computed_here_are_postgresql_s_own(unit):
    psycopg = pytest.importorskip("psycopg")
    with psycopg.connect(PG_DSN) as con:
        got = [row[0] for row in con.execute(
            "SELECT date_trunc(%s, v) FROM unnest(%s::timestamp[]) WITH ORDINALITY AS t(v, n) ORDER BY n",
            (unit, VALUES)).fetchall()]
    assert got == [_postgres_date_trunc(unit, value) for value in VALUES]


@pytest.mark.integration
@pytest.mark.skipif(not PG_DSN, reason="set MNEMIQ_PG_DSN to read PostgreSQL's date_trunc")
def test_live_the_nested_buckets_computed_here_are_postgresql_s_own():
    psycopg = pytest.importorskip("psycopg")
    with psycopg.connect(PG_DSN) as con:
        for outer, inner in NESTED:
            got = [row[0] for row in con.execute(
                "SELECT date_trunc(%s, date_trunc(%s, v)) FROM unnest(%s::timestamp[]) WITH ORDINALITY AS t(v, n) "
                "ORDER BY n", (outer, inner, VALUES)).fetchall()]
            assert got == [_postgres_date_trunc(outer, _postgres_date_trunc(inner, v)) for v in VALUES], (outer, inner)


@pytest.mark.integration
@pytest.mark.skipif(not PG_DSN, reason="set MNEMIQ_PG_DSN to read PostgreSQL's date_trunc")
def test_live_postgresql_reads_a_bare_word_unit_as_a_column_s_value():
    """What the refusal of a bare word rests on, in PostgreSQL itself: a column day holding 'week' truncates by the
    week."""
    psycopg = pytest.importorskip("psycopg")
    with psycopg.connect(PG_DSN) as con:
        con.execute("CREATE TEMP TABLE trunc_units (ts timestamp, day text)")
        con.execute("INSERT INTO trunc_units VALUES (TIMESTAMP '2024-01-03 13:47:21', 'week')")
        assert con.execute("SELECT date_trunc(day, ts) FROM trunc_units").fetchall() == [(dt.datetime(2024, 1, 1),)]

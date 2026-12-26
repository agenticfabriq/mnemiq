"""A PostgreSQL name is read as its server folds it: an unquoted name holding a character past ASCII is refused, saying
to quote it, unless the server is known to fold ASCII letters alone.

PostgreSQL folds the ASCII letters of an unquoted name to lower case and, on a database whose encoding takes one byte
per character (LATIN1, WIN1252, ISO_8859_5, SQL_ASCII), every other byte by the database's locale too: on LATIN1 with
a de_DE locale an unquoted `ÄREA` is the column `ärea`, and on SQL_ASCII with a de_DE CP1252 locale, which folds each
byte of a UTF-8 character on its own, the symbol in an unquoted `⊊_t` (U+228A) becomes another, `⚚_t` (U+269A), a
letter in neither. The deciders folded ASCII letters alone, so with a table
`"Ärea_t"` granted and a table `ärea_t` not, an unquoted `Ärea_t` was approved and PostgreSQL read `ärea_t`; and with a
column `"Ärea"` granted beside `ärea`, an unquoted `Ärea` read `ärea`. Each decision now asks its adapter whether the
server folds ASCII alone (`folds_names_ascii_only`: Superset's `execute_sql`, or the native adapter's connection), and
where the answer is no, or there is none, an unquoted name holding a character past ASCII, any such character, is
refused, saying to quote it, for the binding and the grant check alike; where the server was asked and did not answer,
the decision is refused as the source not answering, which no rewording mends, and a decision that asked and got no
answer is never approved. A row filter's names are held to the same reading before the filter is bound: the filter is
sent as written, so an unquoted name in it the server folds would test another column, or read another entitlement
table, than the one the policy was checked against. A collation's name, which the server folds as any name, is held to
it too, in a statement and in a row filter, and so is a function's name in a row filter. A stored name the deciders
write themselves is quoted without asking. Superset mode reads the server's answer as Superset sent it, before a
column's declared type converts it, held to the count of rows Superset reports and to the widths encodings have. A
quoted name, and an ASCII one, read as before; so does every name where the server says it folds ASCII alone (UTF8).
DuckDB over an attached PostgreSQL binds a name itself and sends it quoted, so it reads as before.

The live cases make a LATIN1 and a UTF8 database on the server MNEMIQ_TEST_PG_KEYS_DSN names, and a SQL_ASCII one
where the server has a CP1252 locale, and drop them; without the server they skip, or fail where
MNEMIQ_TEST_PG_KEYS_REQUIRED is 1 (`tests/pg_server.py`). The LATIN1 database takes a LATIN1 locale where the server has
one, under which PostgreSQL folds `Ä` to `ä`, and the C locale otherwise, under which it does not; the refusals hold
under either, since the server's answer is its encoding, and only the case that shows the fold itself needs the
former. Without a CP1252 locale the SQL_ASCII cases skip.
"""

from __future__ import annotations

import logging
import uuid

import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from mnemiq.adapters.pg import NAME_FOLD_SQL, PostgresAdapter, folds_ascii_only
from mnemiq.authz.grants import GrantSet
from mnemiq.contract import Column, Snapshot
from mnemiq.generate.plan_query import decide_with_snapshot
from mnemiq.sql.decide import decide
from mnemiq.sql.decide_write import decide_write
from mnemiq.sql.identifiers import columns_read, postgres_folds_ascii_only, resolve_exactly
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.verdict import Approved, ApprovedWrite, Refusal, RefusalCode
from mnemiq.superset.adapter import SupersetSqlAdapter
from mnemiq.superset.client import SupersetUnavailable
from mnemiq.superset.payload import ResultCut, SupersetQueryFailed
from tests.pg_server import server_dsn
from tests.superset_fake import RecordingClient, as_rc2_answers, tables_read_as_mnemiq

REPAIR = "Write the name quoted"
WHY = ("PostgreSQL folds an unquoted name's characters past ASCII by the database's locale where its encoding takes one "
       "byte per character")
NOT_KNOWN = "this database's encoding is not known here"  # no server answered
SAID = "as this database's does"  # the server answered: one byte per character

# Two tables differing only in the case of a letter past ASCII, `"Ärea_t"` granted; and a table with two such columns,
# `"Ärea"` granted.
TABLES = {"Ärea_t": {"v"}, "ärea_t": {"v"}}
COLUMNS = {"claim": {"id", "Ärea", "ärea"}, "sink": {"id", "x"}}
# Two tables named by symbols, no letters: `"⊊_t"` granted; SQL_ASCII under a CP1252 locale reads an unquoted `⊊_t` as
# `⚚_t`.
SYMBOLS = {"⊊_t": {"v"}, "⚚_t": {"v"}}
TABLE_GRANTED = {"Ärea_t": {"v"}, "⊊_t": {"v"}}
COLUMN_GRANTED = {"claim": {"id", "Ärea"}, "sink": {"id", "x"}}

# Each reads the table `"Ärea_t"` as the deciders read it, and `ärea_t` where PostgreSQL folds `Ä` by its locale.
UNQUOTED_TABLE = [
    "SELECT v FROM Ärea_t",
    "SELECT v FROM ÄREA_T",
    "SELECT x.v FROM Ärea_t AS x",
    "SELECT v FROM public.Ärea_t",
    "SELECT (SELECT MAX(v) FROM Ärea_t) AS m",
    "WITH w AS (SELECT v FROM Ärea_t) SELECT v FROM w",
    'WITH "Ärea_t" AS (SELECT \'cte\' AS v) SELECT v FROM Ärea_t',  # the CTE vouched for the table PostgreSQL reads
    'SELECT v FROM "Ärea_t" UNION ALL SELECT v FROM Ärea_t',
]
# Each reads the column `"Ärea"` as the deciders read it, and `ärea` where PostgreSQL folds `Ä` by its locale.
UNQUOTED_COLUMN = [
    "SELECT id, Ärea FROM claim",
    "SELECT id, ÄREA FROM claim",
    "SELECT id FROM claim WHERE Ärea = 'c:ärea'",
    "SELECT MAX(Ärea) AS m FROM claim",
    "INSERT INTO sink (id, x) SELECT id, Ärea FROM claim",
    "UPDATE claim SET id = 2 WHERE Ärea = 'c:ärea'",
    "UPDATE claim SET Ärea = 'w' WHERE id = 1",
]
# Each reads the table `"⊊_t"` as the deciders read it, and `⚚_t` on SQL_ASCII under a CP1252 locale.
UNQUOTED_SYMBOL = ["SELECT v FROM ⊊_t", "SELECT x.v FROM ⊊_t AS x"]
# Approved where the server folds ASCII alone, as before servers were asked: an unquoted table must still be written as
# listed (`ÄREA_T` is refused for that, as before), while a column is read as the engine folds it.
AS_BEFORE = [UNQUOTED_TABLE[0], UNQUOTED_TABLE[2], UNQUOTED_COLUMN[0], UNQUOTED_COLUMN[1], UNQUOTED_COLUMN[-1],
             UNQUOTED_SYMBOL[0]]
QUOTED = ['SELECT v FROM "Ärea_t"', 'SELECT id, "Ärea" FROM claim', 'UPDATE claim SET "Ärea" = \'w\' WHERE id = 1',
          'SELECT v FROM "⊊_t"']
ASCII = ["SELECT id FROM claim", "SELECT ID FROM claim", "UPDATE claim SET id = 2 WHERE id = 1"]


def _write(sql: str) -> bool:
    return sql.split()[0].upper() in ("INSERT", "UPDATE", "DELETE")


def _decided(sql, *, adapter=None, engine="postgres"):
    """`sql` decided for PostgreSQL with both worlds' tables, `"Ärea_t"` and `"Ärea"` granted, their twins not."""
    schema = {**TABLES, **SYMBOLS, **COLUMNS}
    visible = {**TABLE_GRANTED, **COLUMN_GRANTED}
    policy = AccessPolicy(policy_schema=schema)
    if _write(sql):
        return decide_write(sql, visible, GrantSet(frozenset(visible), writable=frozenset(visible)), adapter=adapter,
                            policy=policy, dialect=engine, target=engine, writes_enabled=True)
    return decide(sql, visible, adapter=adapter, dialect=engine, target=engine, policy=policy)


def _approved(verdict) -> bool:
    return isinstance(verdict, (Approved, ApprovedWrite))


def _refused_saying_to_quote(verdict, said: str = NOT_KNOWN) -> None:
    assert isinstance(verdict, Refusal), f"approved: {getattr(verdict, 'target_sql', verdict)}"
    assert verdict.code in (RefusalCode.UNKNOWN_TABLE, RefusalCode.UNKNOWN_COLUMN), verdict
    assert REPAIR in verdict.message and WHY in verdict.message and said in verdict.message, verdict.message
    assert verdict.repairable


def _refused_as_the_source_not_answering(verdict, fault: str) -> None:
    assert isinstance(verdict, Refusal), f"approved: {getattr(verdict, 'target_sql', verdict)}"
    assert verdict.code is RefusalCode.SOURCE_UNAVAILABLE, verdict
    assert not verdict.repairable
    assert "did not answer when asked how it folds an unquoted name" in verdict.message, verdict.message
    assert REPAIR not in verdict.message and verdict.source_detail == fault, verdict


class _Says:
    """An adapter that answers the fold question with `answer` (raising it where it is an exception), and an EXPLAIN
    with no rows, so a statement the checks approve is approved."""

    def __init__(self, answer) -> None:
        self.answer = answer
        self.asked = 0

    def folds_names_ascii_only(self) -> bool:
        self.asked += 1
        if isinstance(self.answer, BaseException):
            raise self.answer
        return self.answer

    def execute(self, sql, timeout_s=None):
        return []


# --- the reading -----------------------------------------------------------------------------------------------------

def test_an_unquoted_postgres_name_past_ascii_has_no_known_reading_unless_the_server_folds_ascii_alone():
    assert resolve_exactly("ÄREA", quoted=False, dialect="postgres") is None
    assert resolve_exactly("ärea", quoted=False, dialect="postgresql") is None  # SQL_ASCII folds its bytes too
    assert resolve_exactly("⊊_t", quoted=False, dialect="postgres") is None  # a symbol: SQL_ASCII + CP1252 reads ⚚_t
    assert resolve_exactly("ÄREA", quoted=True, dialect="postgres") == "ÄREA"
    assert resolve_exactly("AREA", quoted=False, dialect="postgres") == "area"
    assert columns_read("ÄREA", quoted=False, stored={"Ärea", "ärea"}, dialect="postgres") == ()
    with postgres_folds_ascii_only():
        assert resolve_exactly("ÄREA", quoted=False, dialect="postgres") == "Ärea"
        assert resolve_exactly("⊊_t", quoted=False, dialect="postgres") == "⊊_t"
        assert columns_read("ÄREA", quoted=False, stored={"Ärea", "ärea"}, dialect="postgres") == ("Ärea",)
        with postgres_folds_ascii_only(False):
            assert resolve_exactly("ÄREA", quoted=False, dialect="postgres") is None
        assert resolve_exactly("ÄREA", quoted=False, dialect="postgres") == "Ärea"
    assert resolve_exactly("ÄREA", quoted=False, dialect="postgres") is None


@pytest.mark.parametrize("engine,name,read", [("duckdb", "ÄREA", "Ärea"), ("sqlite", "ÄREA", "Ärea"),
                                              ("oracle", "ärea", "ÄREA")])
def test_another_engine_reads_a_name_past_ascii_as_before(engine, name, read):
    assert resolve_exactly(name, quoted=False, dialect=engine) == read
    with postgres_folds_ascii_only():
        assert resolve_exactly(name, quoted=False, dialect=engine) == read


@pytest.mark.parametrize("rows,ascii_only", [([(1,)], False), ([(4,)], True), ([(3,)], True)])
def test_the_server_folds_ascii_alone_where_its_encoding_takes_more_than_one_byte(rows, ascii_only):
    assert folds_ascii_only(rows) is ascii_only


# No PostgreSQL encoding takes more than four bytes per character (measured: the widest of the server's 42 is 4), so a
# wider answer is no encoding's width.
@pytest.mark.parametrize("rows", [[], [(1,), (4,)], [(1, 4)], [(True,)], [(0,)], [("4",)], [(None,)], [(5,)], [(99,)],
                                  [(2**70,)]])
def test_an_answer_that_says_nothing_of_the_fold_raises(rows):
    with pytest.raises(ValueError):
        folds_ascii_only(rows)


# --- deciding with no server to ask ----------------------------------------------------------------------------------

@pytest.mark.parametrize("sql", UNQUOTED_TABLE + UNQUOTED_COLUMN + UNQUOTED_SYMBOL)
def test_an_unquoted_name_past_ascii_is_refused_saying_to_quote_it_where_no_server_says_how_it_folds(sql):
    _refused_saying_to_quote(_decided(sql))


@pytest.mark.parametrize("sql", QUOTED + ASCII)
def test_a_quoted_name_and_an_ascii_name_are_decided_as_before(sql):
    assert _approved(_decided(sql)), _decided(sql)


@pytest.mark.parametrize("sql", AS_BEFORE)
def test_a_caller_may_say_its_server_folds_ascii_alone(sql):
    with postgres_folds_ascii_only():
        assert _approved(_decided(sql)), _decided(sql)


# --- deciding with the server's answer -------------------------------------------------------------------------------

@pytest.mark.parametrize("sql", AS_BEFORE)
def test_a_server_folding_ascii_alone_reads_each_name_as_before(sql):
    says = _Says(True)
    assert _approved(_decided(sql, adapter=says)), _decided(sql, adapter=_Says(True))
    assert says.asked == 1


@pytest.mark.parametrize("sql", AS_BEFORE)
def test_a_server_folding_by_its_locale_refuses_an_unquoted_name_past_ascii_saying_why(sql):
    says = _Says(False)
    _refused_saying_to_quote(_decided(sql, adapter=says), said=SAID)
    assert says.asked == 1


@pytest.mark.parametrize("sql", AS_BEFORE)
def test_a_server_that_does_not_answer_is_the_source_not_answering(sql):
    """Nothing about the statement is wrong where the server did not say how it folds a name: refused as the source not
    answering, which no rewording mends, as an unanswered function inventory is."""
    says = _Says(RuntimeError("no answer"))
    _refused_as_the_source_not_answering(_decided(sql, adapter=says), "RuntimeError")
    assert says.asked == 1


@pytest.mark.parametrize("sql", ASCII + QUOTED + ["SELECT secret FROM vault"])
def test_a_decision_that_reads_no_unquoted_name_past_ascii_asks_nothing(sql):
    """Asked only where its answer is read: a statement of ASCII names, quoted names, or one refused before any name
    past ASCII is read (an ungranted table), asks the server nothing."""
    says = _Says(RuntimeError("asked"))
    _decided(sql, adapter=says)
    assert says.asked == 0


def test_a_decision_asks_its_server_once():
    says = _Says(True)
    verdict = _decided('SELECT a.v, b.v FROM Ärea_t AS a JOIN Ärea_t AS b ON a.v = b.v WHERE a.v IN '
                       '(SELECT v FROM Ärea_t)', adapter=says)
    assert _approved(verdict), verdict
    assert says.asked == 1


def test_a_server_that_does_not_say_is_logged(caplog):
    with caplog.at_level(logging.WARNING, logger="mnemiq.sql.identifiers"):
        _decided(UNQUOTED_TABLE[0], adapter=_Says(RuntimeError("no answer")))
    assert "did not say how it folds an unquoted name (RuntimeError)" in caplog.text


def test_a_server_answer_overrides_the_callers_word():
    with postgres_folds_ascii_only():
        _refused_saying_to_quote(_decided(UNQUOTED_TABLE[0], adapter=_Says(False)), said=SAID)


def test_the_server_asked_is_the_one_the_statement_runs_on():
    """`decide`'s own default: written as DuckDB, run on PostgreSQL. The PostgreSQL server is asked, and its word read."""
    says = _Says(True)
    assert _approved(decide("SELECT v FROM Ärea_t", TABLE_GRANTED, adapter=says, dialect="duckdb", target="postgres"))
    assert says.asked == 1
    _refused_saying_to_quote(decide("SELECT v FROM Ärea_t", TABLE_GRANTED, adapter=_Says(False), dialect="duckdb",
                                    target="postgres"), said=SAID)


@pytest.mark.parametrize("engine", ["duckdb", "oracle", "sqlite"])
def test_another_engine_does_not_ask_the_server(engine):
    says = _Says(RuntimeError("asked"))
    decide("SELECT v FROM t", {"t": {"v"}}, adapter=says, dialect=engine, target=engine)
    assert says.asked == 0


# --- a row filter's names are read as the server folds them ----------------------------------------------------------

# A filtered table with a column `"Égal"` beside `égal`, and two entitlement tables `"Éligible"` and `éligible`: names
# whose only letter of another case is past ASCII. The filter is the operator's text, sent as written: an unquoted name
# in it that the server folds by its locale would test another column, or read another table, than the one the policy
# was checked against.
FILTERED = {"filtered": {"id", "Égal", "égal", "note"}, "Éligible": {"id"}, "éligible": {"id"}}
FILTERED_GRANTED = {"filtered": {"id", "note", "Égal"}}
UNQUOTED_FILTERS = ["Égal = 'EU'", "id IN (SELECT id FROM Éligible)"]
QUOTED_FILTERS = ['"Égal" = \'EU\'', 'id IN (SELECT id FROM "Éligible")']
QUOTED_NAMES = ['"Égal"', '"Éligible"']
FILTERED_READ = "SELECT id FROM filtered"
FILTERED_WRITE = "UPDATE filtered SET note = 'w' WHERE id > 0"


def _filtered(sql, filt, *, adapter=None):
    policy = AccessPolicy(row_filters={"filtered": filt}, policy_schema=FILTERED)
    if _write(sql):
        return decide_write(sql, FILTERED_GRANTED, GrantSet(frozenset(FILTERED_GRANTED),
                                                            writable=frozenset(FILTERED_GRANTED)),
                            adapter=adapter, policy=policy, dialect="postgres", target="postgres", writes_enabled=True)
    return decide(sql, FILTERED_GRANTED, adapter=adapter, dialect="postgres", target="postgres", policy=policy)


@pytest.mark.parametrize("answer", [None, False])
@pytest.mark.parametrize("sql", [FILTERED_READ, FILTERED_WRITE])
@pytest.mark.parametrize("filt", UNQUOTED_FILTERS)
def test_a_row_filter_naming_an_unquoted_name_past_ascii_is_refused_as_invalid(filt, sql, answer):
    """With no server to ask, or one whose encoding takes one byte per character, the statement's own names are ASCII
    and the filter's are not: the filter cannot be held to the policy, and is refused before it is bound."""
    verdict = _filtered(sql, filt, adapter=None if answer is None else _Says(answer))
    assert isinstance(verdict, Refusal), getattr(verdict, "target_sql", verdict)
    assert verdict.code is RefusalCode.INVALID_ROW_FILTER, verdict


@pytest.mark.parametrize("sql", [FILTERED_READ, FILTERED_WRITE])
@pytest.mark.parametrize("filt", UNQUOTED_FILTERS)
def test_a_row_filter_is_read_as_before_where_the_server_folds_ascii_alone(filt, sql):
    assert _approved(_filtered(sql, filt, adapter=_Says(True))), _filtered(sql, filt, adapter=_Says(True))


@pytest.mark.parametrize("sql", [FILTERED_READ, FILTERED_WRITE])
@pytest.mark.parametrize("filt,name", list(zip(QUOTED_FILTERS, QUOTED_NAMES, strict=True)))
def test_a_row_filter_naming_each_name_quoted_is_held_to_the_policy_as_written(filt, name, sql):
    verdict = _filtered(sql, filt)
    assert _approved(verdict), verdict
    assert name in verdict.target_sql, verdict.target_sql


@pytest.mark.parametrize("sql", [FILTERED_READ, FILTERED_WRITE])
@pytest.mark.parametrize("filt", UNQUOTED_FILTERS)
def test_a_row_filter_whose_server_does_not_answer_is_the_source_not_answering(filt, sql):
    _refused_as_the_source_not_answering(_filtered(sql, filt, adapter=_Says(RuntimeError("no answer"))),
                                         "RuntimeError")


# --- a collation's name is read as the server folds it --------------------------------------------------------------

# PostgreSQL folds an unquoted collation's name as it folds any name, by the database's locale on a server whose
# encoding takes one byte per character; sqlglot holds the bare name as a word (a Var), not as a name, so it is read
# here as the unquoted name it is to the server, in a statement and in a row filter alike.
COLLATED = {"claim": {"id", "note"}}
BARE_COLLATIONS = ["SELECT note FROM claim ORDER BY note COLLATE dé",
                   "SELECT id FROM claim WHERE note COLLATE Äc < 'b'",
                   "UPDATE claim SET note = 'w' WHERE note COLLATE Äc < 'b'"]
QUOTED_COLLATIONS = ['SELECT note FROM claim ORDER BY note COLLATE "dé"',
                     'SELECT id FROM claim WHERE note COLLATE "Äc" < \'b\'',
                     'UPDATE claim SET note = \'w\' WHERE note COLLATE "Äc" < \'b\'']
# Each statement as main approves it, where the server folds ASCII alone.
MAIN_COLLATED = {
    BARE_COLLATIONS[0]: "SELECT note FROM claim ORDER BY note COLLATE dé LIMIT 1000",
    BARE_COLLATIONS[1]: "SELECT id FROM claim WHERE note COLLATE Äc < 'b' LIMIT 1000",
    BARE_COLLATIONS[2]: "UPDATE claim SET note = 'w' WHERE note COLLATE Äc < 'b'",
}
BARE_COLLATION_FILTER = "note COLLATE Äc < 'b'"
QUOTED_COLLATION_FILTER = 'note COLLATE "Äc" < \'b\''


def _collated(sql, *, adapter=None, filt=None):
    policy = AccessPolicy(policy_schema=COLLATED, **({"row_filters": {"claim": filt}} if filt else {}))
    if _write(sql):
        return decide_write(sql, COLLATED, GrantSet(frozenset(COLLATED), writable=frozenset(COLLATED)),
                            adapter=adapter, policy=policy, dialect="postgres", target="postgres", writes_enabled=True)
    return decide(sql, COLLATED, adapter=adapter, dialect="postgres", target="postgres", policy=policy)


@pytest.mark.parametrize("sql", BARE_COLLATIONS)
def test_a_bare_collation_name_past_ascii_is_refused_saying_to_quote_it_where_the_server_may_fold_it(sql):
    _refused_saying_to_quote(_collated(sql))
    says = _Says(False)
    _refused_saying_to_quote(_collated(sql, adapter=says), said=SAID)
    assert says.asked == 1


@pytest.mark.parametrize("sql", BARE_COLLATIONS)
def test_a_bare_collation_name_whose_server_does_not_answer_is_the_source_not_answering(sql):
    _refused_as_the_source_not_answering(_collated(sql, adapter=_Says(RuntimeError("no answer"))), "RuntimeError")


@pytest.mark.parametrize("sql", BARE_COLLATIONS)
def test_a_bare_collation_name_is_read_as_before_where_the_server_folds_ascii_alone(sql):
    verdict = _collated(sql, adapter=_Says(True))
    assert _approved(verdict) and verdict.target_sql == MAIN_COLLATED[sql], verdict


@pytest.mark.parametrize("answer", [None, False, True])
@pytest.mark.parametrize("sql", QUOTED_COLLATIONS)
def test_a_quoted_collation_name_is_decided_as_before_and_asks_nothing(sql, answer):
    says = None if answer is None else _Says(answer)
    verdict = _collated(sql, adapter=says)
    assert _approved(verdict) and ('"dé"' in verdict.target_sql or '"Äc"' in verdict.target_sql), verdict
    assert says is None or says.asked == 0


@pytest.mark.parametrize("answer", [None, False])
@pytest.mark.parametrize("sql", ["SELECT id FROM claim", "UPDATE claim SET note = 'w' WHERE id > 0"])
def test_a_row_filter_naming_a_bare_collation_past_ascii_is_refused_as_invalid(sql, answer):
    verdict = _collated(sql, adapter=None if answer is None else _Says(answer), filt=BARE_COLLATION_FILTER)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, verdict


@pytest.mark.parametrize("sql", ["SELECT id FROM claim", "UPDATE claim SET note = 'w' WHERE id > 0"])
def test_a_row_filter_naming_a_bare_collation_whose_server_does_not_answer_is_the_source_not_answering(sql):
    _refused_as_the_source_not_answering(
        _collated(sql, adapter=_Says(RuntimeError("no answer")), filt=BARE_COLLATION_FILTER), "RuntimeError")


@pytest.mark.parametrize("sql", ["SELECT id FROM claim", "UPDATE claim SET note = 'w' WHERE id > 0"])
def test_a_row_filter_naming_a_collation_is_held_as_before_where_its_reading_is_known(sql):
    """Bare, where the server folds ASCII alone; quoted, on any server: approved, the collation as written."""
    verdict = _collated(sql, adapter=_Says(True), filt=BARE_COLLATION_FILTER)
    assert _approved(verdict) and "COLLATE Äc <" in verdict.target_sql, verdict
    for answer in (None, False):
        verdict = _collated(sql, adapter=None if answer is None else _Says(answer), filt=QUOTED_COLLATION_FILTER)
        assert _approved(verdict) and 'COLLATE "Äc" <' in verdict.target_sql, verdict


# --- a row filter's function name is read as the server folds it ----------------------------------------------------

# PostgreSQL folds an unquoted function's name as any name; sqlglot holds a bare one as text, not as a name. A row
# filter is sent as written, so its call is the operator's own: a bare `Äfn` there reads the function `äfn` on a server
# whose encoding takes one byte per character. A statement's call to a function the engine cannot model is refused as
# such.
BARE_CALL_FILTER = "Äfn(note)"
QUOTED_CALL_FILTER = '"Äfn"(note)'
CALLED = ["SELECT id FROM claim", "UPDATE claim SET note = 'w' WHERE id > 0"]


@pytest.mark.parametrize("answer", [None, False])
@pytest.mark.parametrize("sql", CALLED)
def test_a_row_filter_calling_a_bare_function_past_ascii_is_refused_as_invalid(sql, answer):
    says = None if answer is None else _Says(answer)
    verdict = _collated(sql, adapter=says, filt=BARE_CALL_FILTER)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, verdict
    assert says is None or says.asked == 1


@pytest.mark.parametrize("sql", CALLED)
def test_a_row_filter_calling_a_bare_function_whose_server_does_not_answer_is_the_source_not_answering(sql):
    _refused_as_the_source_not_answering(
        _collated(sql, adapter=_Says(RuntimeError("no answer")), filt=BARE_CALL_FILTER), "RuntimeError")


@pytest.mark.parametrize("sql", CALLED)
def test_a_row_filter_calling_a_function_is_held_as_before_where_its_name_reads_as_written(sql):
    """Bare, where the server folds ASCII alone; quoted, on any server, asking nothing: approved, the call as
    written."""
    verdict = _collated(sql, adapter=_Says(True), filt=BARE_CALL_FILTER)
    assert _approved(verdict) and "Äfn(mnemiq_source.note)" in verdict.target_sql, verdict
    for answer in (None, False):
        says = None if answer is None else _Says(answer)
        verdict = _collated(sql, adapter=says, filt=QUOTED_CALL_FILTER)
        assert _approved(verdict) and '"Äfn"(mnemiq_source.note)' in verdict.target_sql, verdict
        assert says is None or says.asked == 0


@pytest.mark.parametrize("answer", [None, False, True])
@pytest.mark.parametrize("sql", ["SELECT id FROM claim WHERE Äfn(note)", 'SELECT id FROM claim WHERE "Äfn"(note)'])
def test_a_statement_calling_a_function_past_ascii_is_refused_as_a_call_it_cannot_model(sql, answer):
    verdict = _collated(sql, adapter=None if answer is None else _Says(answer))
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNMODELLED_CALL, verdict


# A row filter's words are read as written, not only as parsed: the filter is sent as written, while sqlglot reads a
# call whose name's Unicode upper case is a built-in's as that built-in (`ſqrt`, with a long s, as SQRT; `sıgn`, with
# a dotless i, as SIGN; `ﬂoor`, with a ligature, as FLOOR; `compreß` as COMPRESS) and a keyword so spelled as the
# keyword (`ıs`), so the parse holds no name past ASCII where PostgreSQL reads one, by its fold.
PROMOTED_FILTERS = ["ſqrt(id) > 0", "sıgn(id) > 0", "ﬂoor(id) > 0", "compreß(note) IS NOT NULL", "note ıs NULL"]


@pytest.mark.parametrize("answer", [None, False])
@pytest.mark.parametrize("sql", CALLED)
@pytest.mark.parametrize("filt", PROMOTED_FILTERS)
def test_a_row_filter_writing_a_word_past_ascii_the_parse_reads_as_a_builtin_is_refused_as_invalid(filt, sql, answer):
    says = None if answer is None else _Says(answer)
    verdict = _collated(sql, adapter=says, filt=filt)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, verdict
    assert says is None or says.asked == 1


@pytest.mark.parametrize("sql", CALLED)
@pytest.mark.parametrize("filt", PROMOTED_FILTERS)
def test_a_row_filter_writing_a_word_past_ascii_whose_server_does_not_answer_is_the_source_not_answering(filt, sql):
    _refused_as_the_source_not_answering(_collated(sql, adapter=_Says(RuntimeError("no answer")), filt=filt),
                                         "RuntimeError")


@pytest.mark.parametrize("sql", CALLED)
@pytest.mark.parametrize("filt", PROMOTED_FILTERS[:4])
def test_a_row_filter_writing_a_word_past_ascii_is_decided_as_before_where_the_server_folds_ascii_alone(filt, sql):
    """UTF8 reads the word as written: decided as before, the filter's text as the operator wrote it."""
    verdict = _collated(sql, adapter=_Says(True), filt=filt)
    assert _approved(verdict) and filt.split("(")[0] + "(mnemiq_source." in verdict.target_sql, verdict


@pytest.mark.parametrize("answer", [None, False])
@pytest.mark.parametrize("filt", ["note = 'é'", "note = E'é'", "note = $$é$$", 'note COLLATE "Äc" < \'é\'',
                                  '"Äfn"(note)'])
def test_a_row_filter_whose_words_past_ascii_are_literals_or_quoted_names_is_held_as_before(filt, answer):
    """A literal and a quoted name read as written on every server: a filter whose characters past ASCII are all in
    them is held to the policy as before, asking nothing."""
    says = None if answer is None else _Says(answer)
    verdict = _collated("SELECT id FROM claim", adapter=says, filt=filt)
    assert _approved(verdict), verdict
    assert says is None or says.asked == 0


def test_a_row_filter_is_held_to_its_parse_and_to_its_words(caplog):
    """Both readings run: a name the parse holds (a column, a bare call) is refused by the parse's reading, and a word
    the parse reads as a built-in by the words' reading; the log says which found it."""
    with caplog.at_level(logging.WARNING, logger="mnemiq.sql.rls"):
        _collated("SELECT id FROM claim", filt="Äfn(note)")
        _collated("SELECT id FROM claim", filt="nöte IS NULL")
    assert "a row filter names Äfn unquoted" in caplog.text and "a row filter names nöte unquoted" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="mnemiq.sql.rls"):
        _collated("SELECT id FROM claim", filt="ſqrt(id) > 0")
    assert "a row filter writes ſqrt unquoted" in caplog.text, caplog.text


@pytest.mark.parametrize("filt,refused", [("ⓐFN(NOTE) = 1", True), ("ᾀFN(NOTE) = 1", True), ("ÄFN(NOTE) = 1", False),
                                         ('"ⓐFN"(NOTE) = 1', False)])
def test_an_oracle_row_filter_calling_a_function_whose_fold_is_unmeasured_is_refused(filt, refused):
    """Oracle's fold of a circled letter and of a Greek letter with a subscript iota is unmeasured, so a filter calling
    such a function bare is refused, as such a name in a statement is; a letter whose fold was measured (Ä), and a
    quoted name, are held to the policy as before."""
    visible = {"ORDERS": {"ID", "NOTE"}}
    verdict = decide("SELECT ID FROM ORDERS", visible, dialect="oracle", target="oracle",
                     policy=AccessPolicy(policy_schema=visible, row_filters={"ORDERS": filt}))
    if refused:
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, verdict
    else:
        assert _approved(verdict), verdict


# The policy's rewrite projects each column of a filtered or masked table by its stored name; on a server known to fold
# ASCII alone it is written as main writes it (`région` bare), byte for byte; elsewhere quoted, without asking.
REWRITTEN = {"claim": {"id", "ärea", "Ärea", "région", "note"}}
REWRITE_CASES = [
    ("filter, read", "SELECT id FROM claim", {"row_filters": {"claim": "id > 0"}}),
    ("mask, read", 'SELECT id, "région" FROM claim', {"masked": {("claim", "région")}}),
    ("filter, update", "UPDATE claim SET note = 'w' WHERE id > 0", {"row_filters": {"claim": "id > 0"}}),
]
MAIN_REWRITE = {
    "filter, read": "SELECT id FROM (SELECT mnemiq_source.id, mnemiq_source.note, mnemiq_source.région, mnemiq_source.\"Ärea\", mnemiq_source.\"ärea\" FROM claim AS mnemiq_source WHERE (mnemiq_source.id > 0\n) OFFSET 0) AS claim LIMIT 1000",
    "mask, read": "SELECT id, \"région\" FROM (SELECT mnemiq_source.id, mnemiq_source.note, NULL AS région, mnemiq_source.\"Ärea\", mnemiq_source.\"ärea\" FROM claim AS mnemiq_source) AS claim LIMIT 1000",
    "filter, update": "WITH mnemiq_fence AS MATERIALIZED (SELECT mnemiq_source.tableoid AS mnemiq_row_oid, mnemiq_source.ctid AS mnemiq_row_key, mnemiq_source.id, mnemiq_source.note, mnemiq_source.région, mnemiq_source.\"Ärea\", mnemiq_source.\"ärea\" FROM claim AS mnemiq_source WHERE (mnemiq_source.id > 0\n)), mnemiq_keys AS MATERIALIZED (SELECT claim.mnemiq_row_oid, claim.mnemiq_row_key FROM mnemiq_fence AS claim WHERE id > 0) UPDATE claim SET note = 'w' WHERE (SELECT COUNT(*) FROM mnemiq_keys) >= 0 AND (claim.tableoid, claim.ctid) IN (SELECT mnemiq_keys.mnemiq_row_oid, mnemiq_keys.mnemiq_row_key FROM mnemiq_keys)"
}


def _rewritten(sql, extra, *, adapter=None):
    policy = AccessPolicy(policy_schema=REWRITTEN, **extra)
    if _write(sql):
        return decide_write(sql, REWRITTEN, GrantSet(frozenset(REWRITTEN), writable=frozenset(REWRITTEN)),
                            adapter=adapter, policy=policy, dialect="postgres", target="postgres", writes_enabled=True)
    return decide(sql, REWRITTEN, adapter=adapter, dialect="postgres", target="postgres", policy=policy)


@pytest.mark.parametrize("case,sql,extra", REWRITE_CASES)
def test_a_server_known_to_fold_ascii_alone_gets_mains_rewrite_byte_for_byte(case, sql, extra):
    with postgres_folds_ascii_only():
        verdict = _rewritten(sql, extra)
    assert _approved(verdict) and verdict.target_sql == MAIN_REWRITE[case], verdict


def test_a_server_asked_in_the_decision_that_folds_ascii_alone_gets_mains_rewrite():
    """Asked for the statement's own unquoted `ärea`, the server said it folds ASCII alone: the rewrite after it then
    spells the stored names as main does."""
    says = _Says(True)
    verdict = _rewritten("SELECT id, ärea FROM claim", {"row_filters": {"claim": "id > 0"}}, adapter=says)
    assert _approved(verdict) and says.asked == 1, verdict
    assert "mnemiq_source.région," in verdict.target_sql and '"région"' not in verdict.target_sql, verdict.target_sql


@pytest.mark.parametrize("case,sql,extra", REWRITE_CASES)
def test_a_stored_name_past_ascii_is_quoted_without_asking_where_the_server_is_not_known_to_fold_ascii_alone(
        case, sql, extra):
    """Not known (no adapter, or one not yet asked): `"région"`, whose stored spelling is known, is quoted without
    asking how the server reads it bare, so a server that would not answer is never asked."""
    says = _Says(RuntimeError("asked"))
    for adapter in (None, says):
        verdict = _rewritten(sql, extra, adapter=adapter)
        assert _approved(verdict), verdict
        assert '"région"' in verdict.target_sql and "région," not in verdict.target_sql.replace('"région",', ""), \
            verdict.target_sql
    assert says.asked == 0


def test_a_decision_that_asked_and_got_no_answer_is_never_approved():
    """Whatever a decision concludes after a reading it asked for went unanswered, it is not an approval."""
    from mnemiq.sql.identifiers import read_names_as_the_server

    @read_names_as_the_server
    def decider(sql, visible, adapter=None, dialect="postgres", target="postgres"):
        assert resolve_exactly("Ärea", quoted=False, dialect="postgres") is None  # asks, and gets no answer
        return decide(sql, visible, dialect=dialect, target=target)  # no adapter of its own: the same question

    says = _Says(RuntimeError("no answer"))
    _refused_as_the_source_not_answering(decider("SELECT id FROM claim", {"claim": {"id"}}, adapter=says),
                                         "RuntimeError")
    assert says.asked == 1
    assert _approved(decider("SELECT id FROM claim", {"claim": {"id"}}, adapter=_Says(False)))


# --- Superset mode asks through execute_sql --------------------------------------------------------------------------

def _superset(widest, *, dtype="int64", dialect="postgres"):
    def answer(request):
        assert request["sql"] == NAME_FOLD_SQL, request
        return {"success": True, "columns": [{"name": "widest", "type": dtype}], "rows": [{"widest": widest}],
                "row_count": 1}
    return SupersetSqlAdapter(RecordingClient(answer), database_id=7, schema="sales", dialect=dialect)


@pytest.mark.parametrize("widest,ascii_only", [(1, False), (4, True)])
def test_superset_mode_reads_the_fold_once_a_request_and_afresh(widest, ascii_only):
    adapter = _superset(widest)
    assert adapter.folds_names_ascii_only() is ascii_only
    assert adapter.folds_names_ascii_only() is ascii_only
    [call] = adapter.client.calls
    assert call.tool == "execute_sql" and call.request["force_refresh"] is True
    assert _superset(widest).folds_names_ascii_only() is ascii_only  # the next request's adapter asks again


def test_superset_mode_raises_where_the_answer_says_nothing_of_the_fold():
    with pytest.raises(SupersetQueryFailed):
        _superset("4", dtype="object").folds_names_ascii_only()


def test_superset_mode_on_oracle_is_never_asked():
    with pytest.raises(SupersetQueryFailed):
        _superset(4, dialect="oracle").folds_names_ascii_only()


@pytest.mark.parametrize("failure,fault", [
    (SupersetUnavailable("Superset did not answer"), "SupersetUnavailable"),
    ({"success": False, "error": "no", "error_type": "TABLE_SECURITY_ACCESS_ERROR"}, "SupersetAccessRefused"),
    ({"success": False, "error": "t", "error_type": "timed_out"}, "QueryTimedOut"),
    ({"success": False, "error": "function blocked", "error_type": "GENERIC_DB_ENGINE_ERROR"}, "SupersetQueryFailed"),
])
@pytest.mark.parametrize("sql", ["SELECT v FROM Ärea_t", "UPDATE claim SET Ärea = 'w' WHERE id = 1"])
def test_superset_mode_refuses_as_the_source_not_answering_where_the_fold_read_fails(failure, fault, sql):
    """Superset unavailable, an access refusal, a time limit or a failed statement, when the fold is read: the decision
    is the source not answering, and the read is not kept, so the next decision asks again."""
    def answer(request):
        if request["sql"] == NAME_FOLD_SQL:
            return failure
        return {"success": True, "columns": [], "rows": []}
    adapter = SupersetSqlAdapter(RecordingClient(answer), database_id=7, schema="public", dialect="postgres")
    for _ in range(2):
        _refused_as_the_source_not_answering(_decided(sql, adapter=adapter), fault)
    assert sum(call.request["sql"] == NAME_FOLD_SQL for call in adapter.client.calls) == 2


@pytest.mark.parametrize("columns,rows", [
    ([{"name": "widest", "type": "int64"}], [{"widest": 4.5}]),  # read into an int64 column, 4.5 would be 4
    ([{"name": "widest", "type": "int64"}], [{"widest": 5}]),  # wider than any encoding
    ([{"name": "widest", "type": "int64"}], [{"widest": 99}]),
    ([{"name": "widest", "type": "int64"}], [{"widest": 2**70}]),
    ([{"name": "widest", "type": "int64"}], [{"widest": 4.0}]),
    ([{"name": "widest", "type": "int64"}], [{"widest": True}]),
    ([{"name": "widest", "type": "int64"}], [{"widest": "4"}]),
    ([{"name": "widest", "type": "int64"}], [{"widest": None}]),
    ([{"name": "width", "type": "int64"}], [{"width": 4}]),  # another column than the statement's
    ([{"name": "width", "type": "int64"}], [{"widest": 4}]),  # a row the answer's one column does not name
    ([{"name": "widest", "type": "int64"}], [{"widest": 4, "x": 1}]),  # a row holding more than its column
    ([{"name": "widest", "type": "int64"}, {"name": "x", "type": "int64"}], [{"widest": 4, "x": 1}]),
    ([{"name": "widest", "type": "int64"}], [{"widest": 4}, {"widest": 4}]),
    ([{"name": "widest", "type": "int64"}], []),
    ([], [{"widest": 4}]),
])
def test_superset_mode_holds_the_width_to_one_whole_number_as_superset_sent_it(columns, rows):
    """The width is read from the answer as Superset sent it, before a column's declared type converts a value: a
    fractional width, a bool, text, another column's name or any other shape says nothing of the fold, and is no
    answer. A decision that needs it is refused as the source not answering. Each carries the count of rows it
    delivers, as Superset reports it, so the shape alone refuses it."""
    def answer(request):
        if request["sql"] == NAME_FOLD_SQL:
            return {"success": True, "columns": columns, "rows": rows, "row_count": len(rows)}
        return {"success": True, "columns": [], "rows": []}

    adapter = SupersetSqlAdapter(RecordingClient(answer), database_id=7, schema="public", dialect="postgres")
    with pytest.raises(SupersetQueryFailed):
        adapter.folds_names_ascii_only()
    _refused_as_the_source_not_answering(_decided("SELECT v FROM Ärea_t", adapter=adapter), "SupersetQueryFailed")


@pytest.mark.parametrize("row_count", [2, 0, "1", True, 1.0, None, "absent"])
def test_superset_mode_holds_the_width_to_the_row_count_superset_reports(row_count):
    """An answer delivering one row whose count of rows says another number, no whole number, or nothing (Superset
    reports the count of every result) is not shown to be whole: no answer, refused as the source not answering, and
    asked again at the next decision. Every answer is built as Superset 7.0.0rc2 builds it (`as_rc2_answers`, which
    gives the count where a handler leaves it out), the width's then given its count or left without one."""
    def answer(request):
        if request["sql"] == NAME_FOLD_SQL:
            sent = as_rc2_answers(request, {"success": True, "columns": [{"name": "widest", "type": "int64"}],
                                            "rows": [{"widest": 4}]})
            if row_count == "absent":
                return {key: value for key, value in sent.items() if key != "row_count"}
            return {**sent, "row_count": row_count}
        return as_rc2_answers(request, {"success": True, "columns": [], "rows": []})

    adapter = SupersetSqlAdapter(RecordingClient(answer, as_rc2=False), database_id=7, schema="public",
                                 dialect="postgres")
    with pytest.raises(SupersetQueryFailed):
        adapter.folds_names_ascii_only()
    for _ in range(2):
        _refused_as_the_source_not_answering(_decided("SELECT v FROM Ärea_t", adapter=adapter), "SupersetQueryFailed")
    assert sum(call.request["sql"] == NAME_FOLD_SQL for call in adapter.client.calls) == 3


def test_superset_mode_reads_a_width_whose_row_count_agrees():
    def answer(request):
        return {"success": True, "columns": [{"name": "widest", "type": "int64"}], "rows": [{"widest": 4}],
                "row_count": 1}

    adapter = SupersetSqlAdapter(RecordingClient(answer), database_id=7, schema="public", dialect="postgres")
    assert adapter.folds_names_ascii_only() is True


# rc2's own rendering of the width read, the statement it runs and answers as `statements[].executed_sql`
# (`SQLStatement(NAME_FOLD_SQL, engine="postgresql").format()` in Superset 7.0.0rc2, with its sqlglot 30.18.0).
_WIDTH_AS_RC2_RUNS = ("SELECT\n  pg_catalog.pg_encoding_max_length(pg_catalog.pg_char_to_encoding("
                      "pg_catalog.getdatabaseencoding())) AS widest")


def _width_answer(**account) -> dict:
    """Superset's answer to the width read, as Superset 7.0.0rc2 builds one for a server whose widest character takes
    four bytes, its account of the one statement it ran (`statements`) changed by `account`."""
    statement = {"original_sql": NAME_FOLD_SQL, "executed_sql": _WIDTH_AS_RC2_RUNS, "row_count": 1, "data": None}
    return {"success": True, "columns": [{"name": "widest", "type": "int64"}], "rows": [{"widest": 4}],
            "row_count": 1, "statements": [{**statement, **account}]}


_WIDTH_NOT_TAKEN_WHOLE = {
    "no account of the statement run": {"statements": None},
    "an account of two statements": {"statements": [_width_answer()["statements"][0]] * 2},
    "an account naming no statement run": {"statements": [{**_width_answer()["statements"][0], "executed_sql": " "}]},
    "another statement run": {"statements": [_width_answer(executed_sql="SELECT 4 AS widest")["statements"][0]]},
    "the statement run under a limit of its own": {
        "statements": [_width_answer(executed_sql=f"{_WIDTH_AS_RC2_RUNS} LIMIT 1")["statements"][0]]},
    "the statement's count of two": {"statements": [_width_answer(row_count=2)["statements"][0]]},
    "the statement's count missing": {"statements": [{"original_sql": NAME_FOLD_SQL,
                                                      "executed_sql": _WIDTH_AS_RC2_RUNS, "data": None}]},
}


def test_superset_mode_reads_the_width_from_the_answer_rc2_builds():
    def answer(request):
        assert request["sql"] == NAME_FOLD_SQL, request
        return _width_answer()

    adapter = SupersetSqlAdapter(RecordingClient(answer, as_rc2=False), database_id=7, schema="public",
                                 dialect="postgres")
    assert adapter.folds_names_ascii_only() is True


@pytest.mark.parametrize("change", list(_WIDTH_NOT_TAKEN_WHOLE.values()), ids=list(_WIDTH_NOT_TAKEN_WHOLE))
def test_superset_mode_takes_the_width_only_whole_as_every_catalogue_read(change):
    """The width read is a catalogue read, and is taken only whole as every other one is (`_taken_whole`): with
    Superset's account of the one statement it ran, that statement the one sent, and its count of rows the rows
    delivered. An answer with the width as sent but anything else in that account is no answer: refused as the source
    not answering, and asked again at the next decision."""
    def answer(request):
        if request["sql"] == NAME_FOLD_SQL:
            sent = _width_answer()
            return {key: value for key, value in sent.items() if key != "statements"} if change["statements"] is None \
                else {**sent, **change}
        return as_rc2_answers(request, {"success": True, "columns": [], "rows": []})

    adapter = SupersetSqlAdapter(RecordingClient(answer, as_rc2=False), database_id=7, schema="public",
                                 dialect="postgres")
    with pytest.raises(SupersetQueryFailed, match="cannot be read whole"):
        adapter.folds_names_ascii_only()
    for _ in range(2):
        _refused_as_the_source_not_answering(_decided("SELECT v FROM Ärea_t", adapter=adapter), "SupersetQueryFailed")
    assert sum(call.request["sql"] == NAME_FOLD_SQL for call in adapter.client.calls) == 3


def test_superset_mode_keeps_a_cut_width_answer_as_cut():
    adapter = _superset(4)
    adapter.client.answer = lambda request: {"success": True, "columns": [{"name": "widest", "type": "int64"}],
                                             "rows": [{"widest": 4}], "_response_truncated": True}
    with pytest.raises(ResultCut):
        adapter.folds_names_ascii_only()


# --- live: LATIN1 and UTF8 databases ---------------------------------------------------------------------------------

# LATIN1 locales a server may have, under which PostgreSQL folds a letter past ASCII; the C locale, which every server
# has and under which it does not, comes last.
_LATIN1_LOCALES = ("de_DE.iso88591", "en_US.iso88591", "de_DE.ISO-8859-1", "en_US.ISO-8859-1", "fr_FR.iso88591",
                   "C")


def _connect(dsn, dbname=None, **options):
    kwargs = {"dbname": dbname} if dbname else {}
    return psycopg.connect(dsn, autocommit=True, client_encoding="UTF8", **kwargs, **options)


# CP1252 locales a server may have, under which a SQL_ASCII database folds the bytes of a UTF-8 symbol: none is a
# default, so without one the SQL_ASCII cases skip.
_CP1252_LOCALES = ("de_DE.cp1252", "de_DE.CP1252", "en_US.cp1252", "en_US.CP1252")
_LOCALES = {"LATIN1": _LATIN1_LOCALES, "UTF8": ("C",), "SQL_ASCII": _CP1252_LOCALES}


def _made(dsn: str, encoding: str) -> tuple[str, str] | None:
    """A database of `encoding` made for this module, and its locale: the first of `_LOCALES[encoding]` the server
    takes; None for SQL_ASCII where it takes none."""
    name = f"m_fold_{encoding.lower()}_{uuid.uuid4().hex[:10]}"
    with _connect(dsn) as con:
        for locale in _LOCALES[encoding]:
            try:
                con.execute(f"CREATE DATABASE {name} ENCODING '{encoding}' LC_COLLATE '{locale}' "
                            f"LC_CTYPE '{locale}' TEMPLATE template0")
                break
            except psycopg.Error:
                continue
        else:
            if encoding == "SQL_ASCII":
                return None
            pytest.fail(f"the server made no {encoding} database")
    with _connect(dsn, name) as con:
        con.execute('CREATE TABLE "Ärea_t" (v text); CREATE TABLE "ärea_t" (v text); '
                    "INSERT INTO \"Ärea_t\" VALUES ('t:Ärea_t'); INSERT INTO \"ärea_t\" VALUES ('t:ärea_t'); "
                    'CREATE TABLE claim (id int, "Ärea" text, "ärea" text); '
                    "INSERT INTO claim VALUES (1, 'c:Ärea', 'c:ärea'); CREATE TABLE sink (id int, x text); "
                    'CREATE TABLE filtered (id int, "Égal" text, "égal" text, note text); '
                    "INSERT INTO filtered VALUES (1, 'EU', 'US', 'n'), (2, 'US', 'EU', 'n'); "
                    'CREATE TABLE "Éligible" (id int); CREATE TABLE "éligible" (id int); '
                    'INSERT INTO "Éligible" VALUES (1); INSERT INTO "éligible" VALUES (2)')
        if encoding == "SQL_ASCII":
            con.execute('CREATE TABLE "⊊_t" (v text); CREATE TABLE "⚚_t" (v text); '
                        "INSERT INTO \"⊊_t\" VALUES ('t:⊊_t'); INSERT INTO \"⚚_t\" VALUES ('t:⚚_t')")
    return name, locale


@pytest.fixture(scope="module")
def databases():
    dsn = server_dsn()
    made = {encoding: _made(dsn, encoding) for encoding in ("LATIN1", "UTF8", "SQL_ASCII")}
    yield dsn, made
    with _connect(dsn) as con:
        for database in made.values():
            if database is not None:
                con.execute(f"DROP DATABASE IF EXISTS {database[0]} WITH (FORCE)")


def _run(dsn, name, sql):
    """`sql`'s rows, and after a write the rows of claim and sink, in a transaction rolled back."""
    with psycopg.connect(dsn, dbname=name, client_encoding="UTF8") as con:
        try:
            cur = con.execute(sql)
            if cur.description:
                return sorted(map(tuple, cur.fetchall()))
            return (sorted(con.execute("SELECT * FROM claim").fetchall()),
                    sorted(con.execute("SELECT * FROM sink").fetchall()))
        finally:
            con.rollback()


def _touches_the_twin(sql, result) -> bool:
    """Whether `_run`'s result for `sql` read or wrote the table or column the grant leaves out: a read returned a value
    of it, or a row it chose (`... WHERE Ärea = 'c:ärea'`, which no granted value equals); a write copied its value
    into sink, changed a row it chose (the row's id), or wrote it (claim's columns are id, "Ärea", "ärea")."""
    if isinstance(result, list):
        chose = "= 'c:ärea'" in sql and bool(result)
        return chose or any(value in ("t:ärea_t", "c:ärea") for row in result for value in row)
    claim, sink = result
    return (any(x == "c:ärea" for _, x in sink) or any(row[0] == 2 for row in claim)
            or any(row[2] == "w" for row in claim))


def _superset_on(dsn, name):
    """Superset mode on the database: `execute_sql` runs each statement there, a dry run accepted; no row rule
    applies, and Superset reads the tables mnemiq reads (`tables_read_as_mnemiq`)."""
    def answer(request):
        if "sql" not in request:
            return {"tables": [{"table": table, "applies": False} for table in request["tables"]]} \
                if "tables" in request else {"refused": "request", "field": "tables"}
        if "timeout" not in request:
            return tables_read_as_mnemiq(request)
        if request.get("dry_run"):
            return {"success": True, "rows": None, "columns": None, "statements": []}
        with psycopg.connect(dsn, dbname=name, client_encoding="UTF8", autocommit=True) as con:
            try:
                cur = con.execute(request["sql"])
            except psycopg.Error as exc:
                return {"success": False, "error": str(exc), "error_type": "GENERIC_DB_ENGINE_ERROR"}
            names = [d.name for d in cur.description]
            rows = cur.fetchall()
        types = ["int64" if rows and all(type(row[i]) is int for row in rows) else "object"
                 for i in range(len(names))]
        return {"success": True, "columns": [{"name": n, "type": t} for n, t in zip(names, types, strict=True)],
                "rows": [dict(zip(names, row, strict=True)) for row in rows], "row_count": len(rows)}
    return SupersetSqlAdapter(RecordingClient(answer), database_id=1, schema="public", dialect="postgres")


def _snapshot() -> Snapshot:
    columns = [Column(id=f"{table}.{column}", object_id=table, name=column)
               for table, names in {**TABLES, **SYMBOLS, **COLUMNS}.items() for column in sorted(names)]
    return Snapshot(version="v1", source_id="s", created_at="t", columns=columns)


def _native_dsn(dsn: str, name: str) -> str:
    """The database's DSN for the native adapter, its text sent as UTF8: a SQL_ASCII server's default client encoding
    is SQL_ASCII, in which the driver cannot send a name past ASCII at all, quoted or not."""
    return make_conninfo(dsn, dbname=name, client_encoding="UTF8")


def _decided_live(path, dsn, name, sql, *, asking=True):
    """`sql` decided as the path decides it on the database: Superset mode as plan_query decides (grants per table, as
    Superset gives them: `"Ärea_t"` and claim, every column of each), the native adapter with the column grant; with
    no adapter where not `asking`."""
    if path == "superset":
        grants = GrantSet(frozenset({"Ärea_t", "⊊_t", "claim", "sink"}))
        return decide_with_snapshot(sql, snapshot=_snapshot(), grants=grants,
                                    adapter=_superset_on(dsn, name) if asking else None,
                                    dialect="postgres", target="postgres")
    return _decided(sql, adapter=PostgresAdapter(_native_dsn(dsn, name)) if asking else None)


def _live_cases(path):
    tables = [sql for sql in UNQUOTED_TABLE if not _write(sql)]
    return tables if path == "superset" else tables + UNQUOTED_COLUMN


@pytest.mark.parametrize("path,sql", [(p, s) for p in ("superset", "native") for s in _live_cases(p)])
def test_live_latin1_an_unquoted_name_past_ascii_is_refused(databases, path, sql):
    dsn, made = databases
    name, _ = made["LATIN1"]
    verdict = _decided_live(path, dsn, name, sql)
    if _approved(verdict):  # what PostgreSQL then does, for the failure's message
        result = _run(dsn, name, verdict.target_sql)
        touched = "reads or writes what the grant leaves out" if _touches_the_twin(sql, result) else "touches what is granted"
        pytest.fail(f"approved {verdict.target_sql!r}, which on PostgreSQL {touched}: {result}")
    _refused_saying_to_quote(verdict, said=SAID)


@pytest.mark.parametrize("path", ["superset", "native"])
@pytest.mark.parametrize("encoding", ["LATIN1", "UTF8"])
def test_live_a_quoted_name_and_an_ascii_name_read_what_they_name(databases, path, encoding):
    dsn, made = databases
    name, _ = made[encoding]
    verdict = _decided_live(path, dsn, name, 'SELECT v FROM "Ärea_t"')
    assert _approved(verdict), verdict
    assert _run(dsn, name, verdict.target_sql) == [("t:Ärea_t",)]
    verdict = _decided_live(path, dsn, name, "SELECT ID FROM claim")
    assert _approved(verdict), verdict
    assert _run(dsn, name, verdict.target_sql) == [(1,)]
    if path == "native":
        verdict = _decided_live(path, dsn, name, 'SELECT id, "Ärea" FROM claim')
        assert _run(dsn, name, verdict.target_sql) == [(1, "c:Ärea")]


@pytest.mark.parametrize("path,sql", [(p, s) for p in ("superset", "native") for s in _live_cases(p)])
def test_live_utf8_reads_an_unquoted_name_past_ascii_as_before(databases, path, sql):
    """UTF8 folds ASCII letters alone, as the deciders do: each statement is decided as it was, and what it reads is
    what the deciders read."""
    dsn, made = databases
    name, _ = made["UTF8"]
    verdict = _decided_live(path, dsn, name, sql)
    with postgres_folds_ascii_only():  # the reading before servers were asked, the server not asked
        before = _decided_live(path, dsn, name, sql, asking=False)
    assert _approved(verdict) == _approved(before), (verdict, before)
    if sql in AS_BEFORE:
        assert _approved(verdict), verdict
    if _approved(verdict):
        assert verdict.target_sql == before.target_sql
        result = _run(dsn, name, verdict.target_sql)
        assert not _touches_the_twin(sql, result), result


@pytest.mark.parametrize("encoding,ascii_only", [("LATIN1", False), ("UTF8", True)])
def test_live_each_adapter_says_how_its_server_folds(databases, encoding, ascii_only):
    dsn, made = databases
    name, _ = made[encoding]
    assert PostgresAdapter(_native_dsn(dsn, name)).folds_names_ascii_only() is ascii_only
    assert _superset_on(dsn, name).folds_names_ascii_only() is ascii_only


def test_live_latin1_folds_a_letter_past_ascii_by_its_locale(databases):
    """Why: on a LATIN1 database with a LATIN1 locale PostgreSQL itself reads an unquoted `ÄREA` as `ärea`, the table
    and the column the grant leaves out. Under the C locale, all a server may offer, it does not fold, and this case
    has nothing to show."""
    dsn, made = databases
    name, locale = made["LATIN1"]
    if locale == "C":
        pytest.skip("the server has no LATIN1 locale, and under C PostgreSQL folds no letter past ASCII")
    assert _run(dsn, name, "SELECT v FROM ÄREA_T") == [("t:ärea_t",)]
    assert _run(dsn, name, "SELECT ÄREA FROM claim") == [("c:ärea",)]


def test_live_duckdb_over_an_attached_latin1_database_binds_and_quotes_a_name_itself(databases, monkeypatch):
    """A direct PostgreSQL source is read through DuckDB, which binds an unquoted name itself, folding ASCII alone as
    the deciders read it for DuckDB, and sends PostgreSQL each name quoted: the unquoted `Ärea_t` reads `"Ärea_t"`.
    DuckDB reads such a database's names only where the connection asks for UTF8."""
    from mnemiq.adapters.duckdb import DuckDBPostgresAdapter

    monkeypatch.setenv("PGCLIENTENCODING", "UTF8")
    dsn, made = databases
    name, _ = made["LATIN1"]
    adapter = DuckDBPostgresAdapter(make_conninfo(dsn, dbname=name))
    listed: dict[str, set[str]] = {}
    for table, column, _type in adapter.list_columns():
        listed.setdefault(table, set()).add(column)
    visible = {"Ärea_t": listed["Ärea_t"], "claim": listed["claim"] - {"ärea"}}
    verdict = decide("SELECT v FROM Ärea_t", visible, adapter=adapter, dialect="duckdb", target="duckdb",
                     policy=AccessPolicy(policy_schema=listed))
    assert _approved(verdict), verdict
    assert [tuple(map(str, row)) for row in adapter.execute(verdict.target_sql)] == [("t:Ärea_t",)]
    verdict = decide("SELECT id, ÄREA FROM claim", visible, adapter=adapter, dialect="duckdb", target="duckdb",
                     policy=AccessPolicy(policy_schema=listed))
    assert _approved(verdict), verdict
    assert [tuple(map(str, row)) for row in adapter.execute(verdict.target_sql)] == [("1", "c:Ärea")]


def _sql_ascii(databases):
    dsn, made = databases
    if made["SQL_ASCII"] is None:
        pytest.skip("the server has no CP1252 locale, under which a SQL_ASCII database folds the bytes of a symbol")
    return dsn, made["SQL_ASCII"][0]


def test_live_sql_ascii_folds_the_bytes_of_a_symbol_into_another(databases):
    """Why any character past ASCII, not only a letter: SQL_ASCII under a CP1252 locale folds each byte of a UTF-8
    character on its own, and CP1252 has capitals among the bytes UTF-8 continues a character with, so the unquoted
    symbol `⊊` (e2 8a 8a) is read as `⚚` (e2 9a 9a), another table."""
    dsn, name = _sql_ascii(databases)
    assert _run(dsn, name, 'SELECT v FROM "⊊_t"') == [("t:⊊_t",)]
    assert _run(dsn, name, "SELECT v FROM ⊊_t") == [("t:⚚_t",)]


@pytest.mark.parametrize("path", ["superset", "native"])
def test_live_sql_ascii_an_unquoted_symbol_is_refused_and_a_quoted_one_reads_its_table(databases, path):
    dsn, name = _sql_ascii(databases)
    for sql in UNQUOTED_SYMBOL:
        verdict = _decided_live(path, dsn, name, sql)
        if _approved(verdict):
            result = _run(dsn, name, verdict.target_sql)
            pytest.fail(f"approved {verdict.target_sql!r}, which on PostgreSQL reads {result}")
        _refused_saying_to_quote(verdict, said=SAID)
    verdict = _decided_live(path, dsn, name, 'SELECT v FROM "⊊_t"')
    assert _approved(verdict), verdict
    assert _run(dsn, name, verdict.target_sql) == [("t:⊊_t",)]


def _filtered_live(dsn, name, sql, filt):
    """`sql` decided through the native adapter with `filt` on filtered; what PostgreSQL then reads or changes."""
    verdict = _filtered(sql, filt, adapter=PostgresAdapter(_native_dsn(dsn, name)))
    if not _approved(verdict):
        return verdict, None
    with psycopg.connect(dsn, dbname=name, client_encoding="UTF8") as con:
        try:
            cur = con.execute(verdict.target_sql)
            if cur.description:
                return verdict, sorted(row[0] for row in cur.fetchall())
            return verdict, sorted(row[0] for row in con.execute("SELECT id FROM filtered WHERE note = 'w'"))
        finally:
            con.rollback()


@pytest.mark.parametrize("sql", [FILTERED_READ, FILTERED_WRITE])
@pytest.mark.parametrize("filt", UNQUOTED_FILTERS)
def test_live_latin1_a_row_filter_naming_an_unquoted_name_past_ascii_is_refused(databases, filt, sql):
    """On LATIN1 under de_DE PostgreSQL would read the filter's `Égal` as `égal`, and `Éligible` as `éligible`: the
    filter as checked keeps the row with id 1, the filter as read the row with id 2."""
    dsn, made = databases
    verdict, touched = _filtered_live(dsn, made["LATIN1"][0], sql, filt)
    assert touched is None, f"approved {verdict.target_sql!r}, which on PostgreSQL reads or changes rows {touched}"
    assert verdict.code is RefusalCode.INVALID_ROW_FILTER, verdict


@pytest.mark.parametrize("encoding,unquoted", [("LATIN1", False), ("UTF8", False), ("UTF8", True)])
@pytest.mark.parametrize("sql", [FILTERED_READ, FILTERED_WRITE])
@pytest.mark.parametrize("which", [0, 1])
def test_live_a_row_filter_keeps_the_rows_it_names(databases, encoding, unquoted, sql, which):
    """Each quoted, on either database, and unquoted on UTF8, which folds ASCII alone: the row with id 1, alone."""
    dsn, made = databases
    filt = (UNQUOTED_FILTERS if unquoted else QUOTED_FILTERS)[which]
    verdict, touched = _filtered_live(dsn, made[encoding][0], sql, filt)
    assert touched == [1], (verdict, touched)


def _noted(databases):
    """The LATIN1 database, holding a table noted (1, 'a'), (2, 'B'), (3, 'c'), two collations differing in the case of
    a letter past ASCII, `"Äc"` (C: `'B' < 'b'`) and `"äc"` (the database's locale; under a LATIN1 one `'b' < 'B'`),
    and two functions so differing, `"Äfn"` (true for 'a') and `"äfn"` (true for 'B'); and its locale."""
    dsn, made = databases
    name, locale = made["LATIN1"]
    with _connect(dsn, name) as con:
        con.execute(f'CREATE COLLATION IF NOT EXISTS "Äc" (locale = \'C\'); '
                    f'CREATE COLLATION IF NOT EXISTS "äc" (locale = \'{locale}\'); '
                    'CREATE OR REPLACE FUNCTION "Äfn"(text) RETURNS boolean LANGUAGE sql AS $$ SELECT $1 = \'a\' $$; '
                    'CREATE OR REPLACE FUNCTION "äfn"(text) RETURNS boolean LANGUAGE sql AS $$ SELECT $1 = \'B\' $$; '
                    "CREATE TABLE IF NOT EXISTS noted (id int, note text); DELETE FROM noted; "
                    "INSERT INTO noted VALUES (1, 'a'), (2, 'B'), (3, 'c')")
    return dsn, name, locale


def _decided_on_noted(dsn, name, cases):
    """Each (statement, row filter, refusal code or None) of `cases` decided through the native adapter on noted: the
    code expected, or approved and reading the rows expected."""
    noted = {"noted": {"id", "note"}}
    for sql, filt, refused, expected in cases:
        policy = AccessPolicy(policy_schema=noted, **({"row_filters": {"noted": filt}} if filt else {}))
        if _write(sql):
            verdict = decide_write(sql, noted, GrantSet(frozenset(noted), writable=frozenset(noted)),
                                   adapter=PostgresAdapter(_native_dsn(dsn, name)), policy=policy, dialect="postgres",
                                   target="postgres", writes_enabled=True)
        else:
            verdict = decide(sql, noted, adapter=PostgresAdapter(_native_dsn(dsn, name)), dialect="postgres",
                             target="postgres", policy=policy)
        if refused is None or _approved(verdict):
            assert _approved(verdict), verdict
            with psycopg.connect(dsn, dbname=name, client_encoding="UTF8") as con:
                try:
                    cur = con.execute(verdict.target_sql)
                    rows = sorted(row[0] for row in (cur.fetchall() if cur.description else
                                                     con.execute("SELECT id FROM noted WHERE note = 'w'")))
                finally:
                    con.rollback()
            assert refused is None and rows == expected, f"approved {verdict.target_sql!r}, which reaches rows {rows}"
        else:
            assert verdict.code is refused, verdict


def test_live_latin1_a_bare_collation_name_is_refused_and_the_server_folds_it(databases):
    """Under a LATIN1 locale PostgreSQL reads a bare `Äc` as `äc`, so a predicate held to `"Äc"` chooses the rows `äc`
    chooses. The native adapter's decision refuses the bare name, in a statement and in a row filter, under any locale,
    since the server's answer is its encoding; quoted, it reads `"Äc"`."""
    dsn, name, locale = _noted(databases)
    _decided_on_noted(dsn, name, [
        ("SELECT id FROM noted WHERE note COLLATE Äc < 'b'", None, RefusalCode.UNKNOWN_COLUMN, None),
        ("SELECT id FROM noted", "note COLLATE Äc < 'b'", RefusalCode.INVALID_ROW_FILTER, None),
        ('SELECT id FROM noted WHERE note COLLATE "Äc" < \'b\'', None, None, [1, 2]),
        ("SELECT id FROM noted", 'note COLLATE "Äc" < \'b\'', None, [1, 2])])
    if locale == "C":
        pytest.skip("the server has no LATIN1 locale, and under C PostgreSQL folds no letter past ASCII")
    assert sorted(row[0] for row in _run(dsn, name, "SELECT id FROM noted WHERE note COLLATE Äc < 'b'")) == [1]


def test_live_latin1_a_row_filter_calling_a_bare_function_is_refused_and_the_server_folds_it(databases):
    """Under a LATIN1 locale PostgreSQL reads a bare `Äfn` as the function `äfn`, so a row filter held to `"Äfn"`
    (the row 'a') reads or changes the row `äfn` chooses ('B'). The native adapter's decision refuses the bare call in a
    row filter, for a read and a write, under any locale; quoted, the filter keeps the row 'a'. A statement calling
    either is refused as a call the engine cannot model."""
    dsn, name, locale = _noted(databases)
    _decided_on_noted(dsn, name, [
        ("SELECT id FROM noted", "Äfn(note)", RefusalCode.INVALID_ROW_FILTER, None),
        ("UPDATE noted SET note = 'w' WHERE id > 0", "Äfn(note)", RefusalCode.INVALID_ROW_FILTER, None),
        ("SELECT id FROM noted", '"Äfn"(note)', None, [1]),
        ("UPDATE noted SET note = 'w' WHERE id > 0", '"Äfn"(note)', None, [1]),
        ("SELECT id FROM noted WHERE Äfn(note)", None, RefusalCode.UNMODELLED_CALL, None)])
    if locale == "C":
        pytest.skip("the server has no LATIN1 locale, and under C PostgreSQL folds no letter past ASCII")
    assert sorted(row[0] for row in _run(dsn, name, "SELECT id FROM noted WHERE Äfn(note)")) == [2]

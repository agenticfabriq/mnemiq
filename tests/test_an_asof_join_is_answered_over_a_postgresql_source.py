"""An ASOF JOIN over a PostgreSQL source is answered as DuckDB answers it, and so is a MERGE with a WHEN NOT MATCHED BY
SOURCE.

The check each statement passes before it is sent (`mnemiq.adapters.duckdb.check_projections`) has DuckDB plan it with its
optimiser off first, for the columns it names. DuckDB 1.5.4 cannot plan every ASOF JOIN so, nor that MERGE, though it plans
both as they run. So that plan is made of the statement with each ASOF JOIN a plain JOIN, which names the same columns; and
where it alone fails, by an internal error, over no table with a numeric DuckDB cannot plan over, the statement goes on to
the plan it is run by.

The statements run on the server MNEMIQ_TEST_PG_KEYS_DSN names, through mnemiq's own adapters, each that DuckDB may fail to
plan in a process of its own. Without the server they skip, or fail where MNEMIQ_TEST_PG_KEYS_REQUIRED is 1
(`tests/pg_server.py`).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import duckdb
import pytest

from mnemiq.adapters import duckdb as duckdb_module
from tests.test_a_numeric_duckdb_cannot_plan_over_is_refused_before_it_plans import _alone
from tests.test_a_postgresql_source_is_sent_no_filter import _attached
from tests.test_digits_labels_and_fields_changed_on_a_postgresql_source_are_noticed import WRITABLE, worlds

__all__ = ["worlds"]  # the fixture

ON = "ON x.id = b.id AND x.t >= b.t"
# Each ASOF JOIN over `t_a` (1 at 10, 2 at 20) and `t_b` (1 at 5, x; 2 at 25, y), and its rows. `{a}`, `{b}` and `{w}`
# stand for the tables' names.
ASOF = {
    "two tables": (f"SELECT x.id, b.v FROM {{a}} x ASOF JOIN {{b}} b {ON}", [[1, "x"]]),
    "a subquery on the left": (f"SELECT x.id, b.v FROM (SELECT * FROM {{a}}) x ASOF JOIN {{b}} b {ON}", [[1, "x"]]),
    "a subquery on the right": (f"SELECT x.id, b.v FROM {{a}} x ASOF JOIN (SELECT * FROM {{b}}) b {ON}", [[1, "x"]]),
    "a WITH on the left": (f"WITH x AS (SELECT * FROM {{a}}) SELECT x.id, b.v FROM x ASOF JOIN {{b}} b {ON}", [[1, "x"]]),
    "a join on the left": (f"SELECT x.id, b.v FROM {{a}} x JOIN {{a}} y ON x.id = y.id ASOF JOIN {{b}} b {ON}", [[1, "x"]]),
    "values on the left": (f"SELECT x.id, b.v FROM (VALUES (2, 30)) x(id, t) ASOF JOIN {{b}} b {ON}", [[2, "y"]]),
    "an ASOF LEFT JOIN": (f"SELECT x.id, b.v FROM (SELECT * FROM {{a}}) x ASOF LEFT JOIN {{b}} b {ON} ORDER BY x.id",
                          [[1, "x"], [2, None]]),
    "an ASOF RIGHT JOIN": (f"SELECT x.id, b.v FROM (SELECT * FROM {{a}}) x ASOF RIGHT JOIN {{b}} b {ON} ORDER BY b.v",
                           [[1, "x"], [None, "y"]]),
    "an ASOF FULL OUTER JOIN": (f"SELECT x.id, b.v FROM (SELECT * FROM {{a}}) x ASOF FULL OUTER JOIN {{b}} b {ON} "
                                "ORDER BY x.id, b.v", [[1, "x"], [2, None], [None, "y"]]),
    "another condition": (f"SELECT x.t, b.t AS u FROM {{a}} x ASOF JOIN {{b}} b {ON} AND x.t + b.t > 1", [[10, 5]]),
    "a condition of inequality": ("SELECT x.id, b.v FROM {a} x ASOF JOIN {b} b ON x.id <> b.id AND x.t >= b.t", [[2, "x"]]),
    "USING": ("SELECT x.id, b.v FROM (SELECT * FROM {a}) x ASOF JOIN {b} b USING (id, t)", [[1, "x"]]),
    "two of them": (f"SELECT x.id, b.v, c.v AS w FROM {{a}} x ASOF JOIN {{b}} b {ON} ASOF JOIN {{b}} c ON x.id = c.id AND "
                    "x.t > c.t", [[1, "x", "x"]]),
    "after a number that begins with its point": (f"SELECT x.id, b.v FROM (SELECT * FROM {{a}}) x JOIN {{a}} y ON x.id = y.id "
                                                  f"AND y.t > .5 ASOF JOIN {{b}} b {ON}", [[1, "x"]]),
    "a count over it": (f"SELECT count(*) FROM (SELECT * FROM {{a}}) x ASOF JOIN {{b}} b {ON}", [[1]]),
    "in a condition": (f"SELECT id FROM {{a}} WHERE id IN (SELECT x.id FROM (SELECT * FROM {{a}}) x ASOF JOIN {{b}} b {ON})",
                       [[1]]),
    "in a scalar subquery of a WITH": ("WITH q AS (SELECT (SELECT max(b.v) FROM (SELECT * FROM {a}) x aSoF /* the last "
                                       f"*/ JOIN {{b}} b {ON}) AS v) SELECT v FROM q", [["x"]]),
}
WRITES = (f"INSERT INTO {{w}} SELECT x.id, b.v FROM (SELECT * FROM {{a}}) x ASOF JOIN {{b}} b {ON}",
          f"UPDATE {{w}} SET v = q.v FROM (SELECT x.id, b.v FROM (SELECT * FROM {{a}}) x ASOF JOIN {{b}} b {ON}) q "
          "WHERE q.id = 1",
          f"SELECT 1; INSERT INTO {{w}} SELECT x.id, b.v FROM (SELECT * FROM {{a}}) x ASOF JOIN {{b}} b {ON}")
BY_SOURCE = ("MERGE INTO {w} w USING {a} s ON w.id = s.id WHEN NOT MATCHED BY SOURCE THEN DELETE",
             "MERGE INTO {w} w USING {a} s ON w.id = s.id WHEN MATCHED THEN UPDATE SET v = 'here' "
             "WHEN NOT MATCHED BY SOURCE THEN UPDATE SET v = 'gone'")
# A numeric DuckDB cannot plan over (`mnemiq.adapters.pg_projection.unplannable`), its table beside the others.
DIGITS = ("CREATE TABLE public.t_case (id integer PRIMARY KEY, c numeric(4, 18), n integer DEFAULT 3);\n"
          "INSERT INTO public.t_case VALUES (1, 0, 3); GRANT DELETE ON public.t_case TO PUBLIC;\n")


def _tables(worlds, more: str = ""):
    return worlds("CREATE TABLE public.t_a (id integer, t integer); INSERT INTO public.t_a VALUES (1, 10), (2, 20);\n"
                  "CREATE TABLE public.t_b (id integer, t integer, v text);\n"
                  "INSERT INTO public.t_b VALUES (1, 5, 'x'), (2, 25, 'y');\n"
                  "CREATE TABLE public.t_w (id integer, v text); INSERT INTO public.t_w VALUES (1, 'was'), (9, 'was');\n"
                  f"GRANT DELETE ON public.t_w TO PUBLIC;\n{more}")


def _over(sql: str, shape: str) -> str:
    prefix = "" if shape.startswith("single") else "fa.public."
    return sql.replace("{a}", f"{prefix}t_a").replace("{b}", f"{prefix}t_b").replace("{w}", f"{prefix}t_w").replace(
        "{c}", f"{prefix}t_case")


def _door(shape: str) -> str:
    return "execute" if shape.startswith("single") else "execute_write"


@pytest.mark.parametrize("shape", WRITABLE)
@pytest.mark.parametrize("form", ASOF)
def test_an_asof_join_is_proven_and_answered(worlds, form, shape):
    sql, rows = ASOF[form]
    sql = _over(sql, shape)
    answers = _alone(_tables(worlds), shape, ("prove", sql), ("execute", sql), ("execute_arrow", sql))
    assert [answer for _, answer in answers] == ["proven", rows, rows]


@pytest.mark.parametrize("shape", WRITABLE)
@pytest.mark.parametrize("sql", WRITES)
def test_a_write_of_what_an_asof_join_reads_is_sent(worlds, sql, shape):
    world, sql = _tables(worlds), _over(sql, shape)
    _alone(world, shape, *([("prove", sql)] if ";" not in sql else []), (_door(shape), sql))
    assert ("x",) in world.run("SELECT v FROM public.t_w WHERE id = 1")


@pytest.mark.parametrize("shape", WRITABLE)
@pytest.mark.parametrize(("sql", "left"), [(BY_SOURCE[0], [(1, "was")]),
                                             (BY_SOURCE[1], [(1, "here"), (9, "gone")])])
def test_a_merge_of_what_its_source_does_not_match_is_sent(worlds, sql, left, shape):
    """With another table that has a numeric DuckDB cannot plan over at the source, which the statement does not name."""
    world, sql = _tables(worlds, DIGITS), _over(sql, shape)
    (_, proof), (_, answer) = _alone(world, shape, ("prove", sql), (_door(shape), sql))
    assert proof == "proven" and isinstance(answer, list), answer
    assert world.run("SELECT id, v FROM public.t_w ORDER BY id") == left


@pytest.mark.parametrize("shape", WRITABLE)
def test_a_merge_of_a_table_with_a_numeric_duckdb_cannot_plan_over_is_refused_by_name(worlds, shape):
    """By the column's name, or, where the statement does not spell the column, by the table's."""
    world = _tables(worlds, DIGITS)
    merge = "MERGE INTO {c} w USING {a} s ON w.id = s.id WHEN NOT MATCHED BY SOURCE THEN "
    answers = _alone(world, shape, *[(door, _over(merge + then, shape)) for then in ("UPDATE SET c = 0.5", "DELETE")
                                     for door in ("prove", _door(shape))])
    for i, (planned, answer) in enumerate(answers):
        named = 'column "c" of "' if i < 2 else 'a column of "'
        assert not planned and answer.startswith("StatementNotSent") and named in answer, answer
        assert '"public"."t_case" is not read through DuckDB' in answer and "Stack Trace" not in answer
    assert world.run("SELECT id, c, n FROM public.t_case") == [(1, 0, 3)]


@pytest.mark.parametrize("name", ["'t_case'", "'T_Case' /* the table's */", "$$t_case$$", "$a$t_case$a$", "E't_case'"])
def test_a_table_named_by_a_string_is_found_where_the_text_is_asked(worlds, name):
    """DuckDB reads one where a table's name stands."""
    world = _tables(worlds, DIGITS)
    merge = "MERGE INTO t_w w USING (SELECT * FROM {name} WHERE {c} > '0.5') s ON w.id = s.id WHEN NOT MATCHED BY SOURCE THEN DELETE"
    answers = _alone(world, "single writable", *[("execute", merge.replace("{name}", each).replace("{c}", column)) for each, column in (
        (name, "c"), (name.replace("t_case", "t_b").replace("T_Case", "T_B"), "v"))])
    assert answers[0][0] == 0 and 'column "c" of "src"."public"."t_case" is not read through DuckDB' in answers[0][1], answers
    assert answers[1][0] == 1 and isinstance(answers[1][1], list), answers


@pytest.mark.parametrize("shape", WRITABLE)
def test_an_internal_error_after_a_statement_of_the_same_call_goes_on_as_it_is(worlds, shape):
    """The error ends the transaction the first statement was sent in, so nothing of the call is kept."""
    world = _tables(worlds)
    sql = _over("UPDATE {w} SET v = 'first' WHERE id = 1; " + BY_SOURCE[0], shape)
    ((_, answer),) = _alone(world, shape, (_door(shape), sql))
    assert answer.startswith("InternalException"), answer
    assert world.run("SELECT id, v FROM public.t_w ORDER BY id") == [(1, "was"), (9, "was")]


# An ASOF JOIN that names the numeric DuckDB cannot plan over: in its condition, as a column of either side it gives, and
# through a star.
NAMES_IT = (
    "SELECT x.id FROM {c} x ASOF JOIN {a} b ON x.id = b.id AND x.c >= b.t",
    "SELECT b.c FROM {a} x ASOF JOIN {c} b ON x.id >= b.id", "SELECT x.id FROM {c} x ASOF JOIN {c} b USING (id, c)",
    "SELECT x.id FROM {c} x ASOF JOIN {c} b USING (c, id)",
    "SELECT x.id FROM {c} x NATURAL JOIN {c} y ASOF JOIN {a} b ON x.id >= b.id",  # which does not spell the column
    "SELECT x.id FROM {c} x ASOF JOIN {a} b ON x.id >= b.id AND x.c > '0.5'",
    "SELECT x.id FROM (SELECT * FROM {c}) x ASOF LEFT JOIN {a} b ON x.id >= b.id",
    "WITH q AS (SELECT x.id FROM (SELECT * FROM {a}) x ASOF JOIN {c} b ON x.id >= b.id WHERE b.c > '0.5') SELECT id FROM q",
    "SELECT (SELECT max(b.c) FROM (SELECT * FROM {a}) x ASOF JOIN {c} b ON x.id >= b.id) AS m",
    "SELECT x.id FROM {c} x ASOF JOIN {a} b ON x.id >= b.id WHERE x.c > 0.5",
    "SELECT asof\U0001f3e0.id FROM {c} AS asof\U0001f3e0 JOIN {a} b ON asof\U0001f3e0.id = b.id WHERE asof\U0001f3e0.c > '0.5'",
    "SELECT 1; SELECT x.id FROM {c} x ASOF JOIN {a} b ON x.id >= b.id WHERE x.c > '0.5'",
    "INSERT INTO {w} (id) SELECT x.id FROM {c} x ASOF JOIN {a} b ON x.id >= b.id WHERE x.c > '0.5'",
    "INSERT INTO {c} (id, c) SELECT x.id + 7, 0.0000000001 FROM (SELECT * FROM {a}) x ASOF JOIN {b} b ON x.id >= b.id")
NAMES_NONE = ("SELECT x.id FROM {c} x ASOF JOIN {a} b ON x.id >= b.id", "SELECT x.n - 2 FROM (SELECT id, n FROM {c}) x ASOF JOIN {a} b ON x.id >= b.id")


@pytest.mark.parametrize("shape", WRITABLE)
def test_a_numeric_duckdb_cannot_plan_over_is_refused_by_name_through_an_asof_join(worlds, shape):
    door = _door(shape)
    answers = _alone(_tables(worlds, DIGITS), shape, *[(door if "INSERT" in sql else "execute", _over(sql, shape))
                                                      for sql in (*NAMES_IT, *NAMES_NONE)])
    for sql, (planned, answer) in zip(NAMES_IT, answers, strict=False):
        assert planned == sql.startswith("SELECT 1;") and answer.startswith("StatementNotSent"), (sql, planned, answer)
        column = "a column of" if "NATURAL" in sql else 'column "c" of'
        assert f'{column} "{"src" if shape.startswith("single") else "fa"}"."public"."t_case" is not ' in answer, (sql, answer)
    assert [answer for _, answer in answers[len(NAMES_IT):]] == [[[1]], [[1]]]


# Reads a column by the name DuckDB makes of the join's text, which the plain JOIN's text does not give; `{t}` is a table
# the outer query reads the id of alone.
BY_ITS_NAME = "SELECT COLUMNS('ASOF') FROM (SELECT EXISTS (FROM (SELECT * FROM {t}) x ASOF JOIN {a} b USING (id)))"


@pytest.mark.parametrize("shape", WRITABLE)
def test_a_statement_that_does_not_bind_as_a_plain_join_is_refused(worlds, shape):
    """By the numeric where it names a table with one DuckDB cannot plan over, and else before it is sent, since it does not
    plan over the tables the call holds, where the join is a plain one too: what the call sent before it is undone."""
    world = _tables(worlds, DIGITS)
    over = {t: _over(BY_ITS_NAME.replace("{t}", t), shape) for t in ("{c}", "{b}")}
    named, other, later = _alone(world, shape, ("execute", over["{c}"]), ("execute", over["{b}"]), (_door(shape), _over(
        "UPDATE {w} SET v = 'first' WHERE id = 1; ", shape) + over["{b}"]))
    assert named[0] == 0 and '"public"."t_case" is not read through DuckDB' in named[1], named
    for planned, answer in (other, later):
        assert planned and answer.startswith("StatementNotSent") and "the source has no such table as it names" in answer, answer
    assert world.run("SELECT v FROM public.t_w WHERE id = 1") == [("was",)]


def test_a_type_named_asof_before_a_join_is_read_as_one(worlds):
    """Its name goes with the join's word, and what is left does not bind: the statement is answered where it names no table
    with a numeric DuckDB cannot plan over, and refused before it is planned as it runs where it names one."""
    world = _tables(worlds, DIGITS + "CREATE TYPE public.asof AS ENUM ('q');")
    sql = "SELECT x.id FROM {t} x JOIN t_a y ON 'q' = 'q'::asof AND x.id = y.id LEFT JOIN t_b z ON 'q' = 'q'::asof LEFT JOIN t_w w ON true"
    answered, refused, read = _alone(world, "single writable", *[("execute", each) for each in (
        sql.replace("{t}", "t_b") + " WHERE z.id = 1 AND w.id = 9", sql.replace("{t}", "t_case"), sql.replace(
            "{t}", "t_case") + " WHERE x.c > '0.5'")])
    assert answered[0] == 1 and sorted(answered[1]) == [[1], [2]], answered
    for (planned, answer), column in ((refused, "a column of"), (read, 'column "c" of')):
        assert planned == 0 and f'{column} "src"."public"."t_case" is not read through DuckDB' in answer, answer
    # and on a later statement of a call, where nothing it sent before is undone for that
    (_, later), = _alone(world, "single writable", ("execute", "UPDATE t_w SET v = 'first' WHERE id = 1; "
                                                   + sql.replace("{t}", "t_b") + " WHERE z.id = 1 AND w.id = 9"))
    assert sorted(later) == [[1], [2]] and world.run("SELECT v FROM public.t_w WHERE id = 1") == [("first",)]


@pytest.mark.parametrize("shape", WRITABLE)
def test_an_internal_error_of_the_first_plan_stands_but_for_a_merge(worlds, monkeypatch, shape):
    adapter, _ = _attached(shape, _tables(worlds, 'CREATE TABLE public."t\U0001f3e0" (id integer, c numeric(4, 18));').as_reader)
    plan, planned = duckdb_module.projected_scans, []

    def fails_first(*args):
        planned.append(args[1])
        if len(planned) == 1:
            raise duckdb.InternalException("INTERNAL Error: of the first plan")
        return plan(*args)

    monkeypatch.setattr(duckdb_module, "projected_scans", fails_first)
    for sql in ("SELECT id FROM {a}", "UPDATE {w} SET v = 'x' WHERE id = 5", f"SELECT x.id FROM {{a}} x ASOF JOIN {{b}} b {ON}"):
        planned.clear()
        with pytest.raises(duckdb.InternalException, match="of the first plan"):
            getattr(adapter, _door(shape) if "UPDATE" in sql else "execute")(_over(sql, shape), *(
                [["fa"]] if "UPDATE" in sql and _door(shape) == "execute_write" else []))
        assert len(planned) == 1
    planned.clear()  # a MERGE that names a table with such a column, in letters past ASCII
    with pytest.raises(duckdb.PermissionException, match='"public"."t\U0001f3e0" is not read'):
        adapter.execute(_over("MERGE INTO {w} w USING {a} s ON w.id = s.id WHEN MATCHED THEN DELETE", shape).replace(
            "t_a", "t\U0001f3e0"))


def test_a_check_on_a_cursor_that_is_no_calls_leaves_its_transaction_alone(monkeypatch):
    def fails(*args):
        raise duckdb.InternalException("INTERNAL Error: of the first plan")

    monkeypatch.setattr(duckdb_module, "projected_scans", fails)
    with duckdb.connect() as con:
        con.execute("CREATE TABLE kept (id integer); BEGIN; INSERT INTO kept VALUES (1)")
        merge, = con.extract_statements("MERGE INTO kept USING (SELECT 2 AS id) s USING (id) WHEN NOT MATCHED BY SOURCE THEN DELETE")
        for cursor in (con, duckdb_module._Bounded(con, None)):
            with pytest.raises(duckdb.InternalException):
                duckdb_module.check_projections(cursor, merge)
        assert con.execute("SELECT id FROM kept").fetchall() == [(1,)]


# What stays of a statement, and a join's own ASOF, that goes.
KEPT = ('SELECT id FROM "asof" JOIN t_b USING (id)', 'SELECT x.id FROM t_a "asof" JOIN t_b x USING (id)',
        "SELECT 1 AS asof", "SELECT x.asof FROM t_a x JOIN t_b y ON y.id = x.asof LEFT JOIN t_b z ON true",
        "SELECT (x.r) . /* of r */ asof FROM t_a x JOIN t_b y ON (x.r) . /* of r */ ASOF JOIN t_b z ON true",
        "SELECT 'x ASOF JOIN y', $$x ASOF JOIN y$$, E'x ASOF JOIN y' FROM t_a /* ASOF JOIN */ x -- ASOF JOIN",
        "SELECT asof(1), main.asof(2)", "SELECT x.id FROM t_a AS asof\U0001f3e0 JOIN t_b x USING (id)",
        "SELECT x.id FROM t_a a$asof JOIN t_b x USING (id)",
        "SELECT x.id FROM t_a asof$ JOIN t_b x USING (id)", "SELECT 1 AS asof FROM t_a a\u017fof JOIN t_b x USING (id)", "SELECT id FROM t_a")


def test_only_the_word_of_a_join_is_taken_out():
    assert duckdb_module._without_asof("FROM a ASOF JOIN b USING (id)") == "FROM a  JOIN b USING (id)"
    for sql in KEPT:
        assert duckdb_module._without_asof(sql) == sql
    for before in ("t > .5 ", "t > 5.", "t > .5", "v = 'a'", 'a "asof"', "v = 'q'::asof ", "a\U0001f3e0 ", "v = 'q'::"):
        assert duckdb_module._without_asof(f"{before}ASOF JOIN b") == f"{before} JOIN b"
    for word in ("ASOF ", "asof\n", "aSoF/* the last */", "asof -- the last\n"):
        for join in ("JOIN", "inner join", "LEFT JOIN", "LEFT OUTER JOIN", "RIGHT JOIN", "FULL JOIN", "SEMI JOIN", "Anti Join"):
            for before, after in (("SELECT x.asof, 'é ASOF JOIN' FROM t_a x ", " t_b y ON x.id >= y.asof"),
                                  ('SELECT 1 FROM "asof"', " (SELECT 1 AS asof) y USING (asof)")):
                assert duckdb_module._without_asof(before + word + join + after) == f"{before} {join}{after}"


@pytest.mark.parametrize("shape", WRITABLE)
def test_what_is_named_asof_is_read_and_the_statement_run_is_the_one_sent(worlds, shape):
    """DuckDB's own log of what it ran holds the statement as it was sent, and the other text explained alone."""
    adapter, _ = _attached(shape, _tables(
        worlds, 'CREATE TABLE public."asof" (id integer, "asof" integer); INSERT INTO public."asof" VALUES (1, 7);').as_reader)
    named = '"asof"' if shape.startswith("single") else 'fa.public."asof"'
    adapter._con.execute("CALL enable_logging('QueryLog')")
    for sql, rows in ((f'SELECT "asof".asof FROM {named} AS "asof" JOIN {{a}} x ON x.id = "asof".id', [(7,)]),
                      (f"SELECT x.t, y.asof, 'x ASOF JOIN y' FROM {{a}} x ASOF JOIN {named} y ON y.id = x.id AND "
                       "y.asof <= x.t /* ASOF JOIN */", [(10, 7, "x ASOF JOIN y")])):
        sql = _over(sql, shape)
        adapter._con.execute("CALL truncate_duckdb_logs()")
        assert adapter.execute(sql) == rows
        ran = [ran for (ran,) in adapter._con.execute(
            "SELECT message FROM duckdb_logs WHERE type = 'QueryLog' ORDER BY timestamp").fetchall()]
        assert ran.count(sql) == 1 and f"EXPLAIN (FORMAT JSON) {sql}" in ran, ran
        for other in (each for each in ran if "x.id" in each and not each.endswith(sql)):
            assert other == f"EXPLAIN (FORMAT JSON) {duckdb_module._without_asof(sql)}", other


@pytest.mark.parametrize("shape", WRITABLE)
def test_an_error_that_quotes_the_statement_quotes_it_as_it_was_sent(worlds, shape):
    """DuckDB's own, as it words it of the statement planned as it runs, or without the line it quotes."""
    adapter, _ = _attached(shape, _tables(worlds).as_reader)
    asof = f"FROM {{a}} x ASOF JOIN {{b}} b {ON}"
    for sql in (f"SELECT nope {asof}", f"SELECT x.id {asof} JOIN {{b}}x USING (id)", f"SELECT nope(x.id) {asof}",
                f"SELECT sum(x.id), x.t {asof}", f"SELECT x.id {asof} WHERE", "SELECT x.id FROM {a} x ASOF JOIN {b} b ON x.id = b.id",
                f"SELECT x.id {asof} LIMIT 'x'", f"SELECT strftime(DATE '2020-01-01', '%Q') {asof}", f"SELECT x.id {asof} WHERE b.v ~ '('"):
        sql = _over(sql, shape)
        with pytest.raises(duckdb.Error) as said, adapter._con.cursor() as cursor:
            if shape.startswith("single"):
                cursor.execute("USE src.public")
            cursor.execute(f"EXPLAIN (FORMAT JSON) {sql}")
        for send in (adapter.execute, adapter.execute_arrow):
            with pytest.raises(type(said.value)) as raised:
                send(sql)
            words, line, _ = str(said.value).partition("\n\nLINE ")
            ends_the_call = not isinstance(said.value, (duckdb.BinderException, duckdb.CatalogException, duckdb.ParserException))
            assert str(raised.value) == (words if ends_the_call else str(said.value)), sql
            assert not line or ends_the_call or "ASOF JOIN" in str(raised.value)
    assert adapter.execute(_over(f"SELECT x.id {asof}", shape)) == [(1,)]


@pytest.mark.parametrize("shape", WRITABLE)
def test_an_error_over_a_statement_with_no_asof_join_is_told_at_the_first_plan(worlds, shape):
    """In DuckDB's own words, the line it quotes among them, and with no other plan made."""
    answers = _alone(_tables(worlds), shape, *[("execute", _over(sql, shape)) for sql in (
        "SELECT nope FROM {a}", "SELECT id FROM {a} LIMIT 'asof'", "SELECT id AS asof FROM {a} WHERE")])
    for (planned, answer), said in zip(answers, ("Binder Error", "Conversion Error", "Parser Error"), strict=True):
        assert planned == 0 and said in answer and ("LINE 1: " in answer or said == "Parser Error"), answer


# DuckDB alone, over tables of its own.
_DUCKDB_ALONE = """
import sys
import duckdb
con = duckdb.connect()
con.execute("CREATE TABLE a (id integer, t integer); CREATE TABLE b (id integer PRIMARY KEY, t integer)")
if sys.argv[1] == "off":
    con.execute("PRAGMA disable_optimizer")
print(len(con.execute("EXPLAIN " + sys.argv[2]).fetchall()))
"""


@pytest.mark.parametrize("sql", ["SELECT x.id FROM (SELECT * FROM a) x ASOF JOIN b ON x.t >= b.t",
                                 "SELECT a.id FROM a ASOF JOIN b ON a.t >= b.t AND a.id + b.id > 1"])
def test_duckdb_alone_cannot_plan_an_asof_join_with_its_optimiser_off(sql):
    """Why `mnemiq.adapters.duckdb._without_asof` is there: where this fails, DuckDB can, and it may go."""
    ran = {how: subprocess.run([sys.executable, "-c", _DUCKDB_ALONE, how, sql], capture_output=True, text=True, timeout=120)
           for how in ("on", "off")}
    assert ran["on"].returncode == 0, ran["on"].stderr
    assert ran["off"].returncode != 0


def test_the_ci_job_with_a_postgresql_server_runs_this_module():
    workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "postgres-keys.yml"
    runs = [line.split() for line in workflow.read_text().splitlines() if line.lstrip().startswith("- run:")]
    assert any(f"tests/{Path(__file__).name}" in run and "pytest" in run for run in runs)

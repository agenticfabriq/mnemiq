"""A statement over a PostgreSQL numeric of digits DuckDB cannot plan over is refused, naming the column, before DuckDB
plans it as it would run; and one that names no such column is sent.

DuckDB has no decimal whose scale is past its precision, a numeric(2,5) say, and cannot plan every statement over a column
it records so. So the check each statement passes before it is sent (`mnemiq.adapters.duckdb.check_projections`) has
DuckDB plan it with its optimiser off first, reads from that plan which columns it names, and from DuckDB's record of
their tables which digits they have.

The statements run on the server MNEMIQ_TEST_PG_KEYS_DSN names, through mnemiq's own adapters, most in a process of their
own. Without the server they skip, or fail where MNEMIQ_TEST_PG_KEYS_REQUIRED is 1 (`tests/pg_server.py`).
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
import types
from decimal import Decimal
from pathlib import Path

import duckdb
import psycopg
import pytest

import mnemiq
from mnemiq.adapters import duckdb as duckdb_module
from mnemiq.adapters import pg_projection
from mnemiq.adapters.base import QueryTimedOut, SourceNotReached
from mnemiq.adapters.duckdb import DuckDBAdapter
from mnemiq.adapters.federated import FederatedAdapter, SourceSpec
from mnemiq.catalog import ColumnInfo, TableInfo
from mnemiq.contract.semantic import Column, Snapshot
from mnemiq.enrichment.pipeline import enrich_structural, profile_outcome
from mnemiq.enrichment.profiling import profile_table
from mnemiq.execute.runner import StatementWithheld
from mnemiq.semantic.values import harvest_values
from mnemiq.sql.decide import decide
from mnemiq.sql.prove import prove
from mnemiq.sql.verdict import Approved
from tests.test_a_postgresql_source_is_sent_no_filter import (_BEGIN_WRITABLE, _CATALOGUE_BATCH, _CHECK_COPY,
                                                              _attached, _sent, _statements)
from tests.test_digits_labels_and_fields_changed_on_a_postgresql_source_are_noticed import (GIVES_NONE, GIVES_ONE,
                                                                                            WRITABLE, worlds)

__all__ = ["worlds"]  # the fixture

# Digits DuckDB cannot plan over: a scale past the precision, and a scale below 0 DuckDB records as one.
KINDS = ["numeric(2, 5)", "numeric(37, 38)", "numeric(2, 5)[]", "numeric(4, 18)", "numeric(3, 16)", "numeric(4, 19)",
         "numeric(1, 20)", "numeric(10, 19)", "numeric(18, 19)", "numeric(38, 39)", "numeric(4, -238)",
         "numeric(4, 18)[]"]
NOT_READ = 'column "c" of "{}"."public"."t_case" is not read through DuckDB: DuckDB holds no decimal of its precision'
NOT_WRITTEN = NOT_READ.replace("is not read", "is not written")

# What reads the column, in a filter, beside a constant, or through a star: `{c}`, or an array's element.
NAMES_IT = (
    "SELECT c FROM {t}", "SELECT * FROM {t}", "SELECT {c} + 0.5 AS x FROM {t}", "SELECT id FROM {t} ORDER BY {c}",
    "SELECT id FROM {t} WHERE {c} > {v}", "SELECT id FROM {t} WHERE {c} IN ({v}, {w})",
    "SELECT CASE WHEN id = 1 THEN {c} ELSE {v} END AS x FROM {t}", "SELECT coalesce({c}, {v}) AS x FROM {t}",
    "SELECT {c} FROM {t} UNION ALL SELECT {v}", "FROM {t} AS x(id, b, n) WHERE {b} > {v}", "SELECT x.id FROM {t} x WHERE x.{c} > {v}",
    "WITH x AS (SELECT * FROM {t}) SELECT id FROM x WHERE {c} > {v}", "SELECT id FROM (SELECT * FROM {t}) x",
    "SELECT id FROM {t} WHERE {c} > {v} AND false", "SELECT id FROM {t} JOIN {o} USING (id) WHERE {c} > {v}",
    "UPDATE {t} SET n = 5 WHERE {c} > {v}", "DELETE FROM {t} WHERE {c} > {v}", "INSERT INTO {o} SELECT id FROM {t} WHERE {c} > {v}")
NAMES_NONE = (
    "SELECT id FROM {t}", "SELECT count(*) FROM {t}", "SELECT n FROM {t} x WHERE id = 1", "SELECT o.id FROM {o} o JOIN {t} USING (id)",
    "WITH t_case AS (SELECT {v} AS c) SELECT c FROM t_case WHERE c > {v}", "SELECT id AS c FROM {t} WHERE id = 1")


# Sends each of the statements given through an adapter of its own, and says of each what came of it and how often the
# check had DuckDB plan it as it would run: more than once where the call began again, its record or its locks to be had
# first.
_SENDER = """
import json, sys
import psycopg
from mnemiq.adapters import duckdb as duckdb_module
from mnemiq.sql.prove import prove
from tests.test_a_postgresql_source_is_sent_no_filter import _attached
asked = json.load(sys.stdin)
adapter, prefix = _attached(asked["shape"], asked["reader"])
planned, check = [], duckdb_module._unreadable_columns
duckdb_module._unreadable_columns = lambda *args: planned.append(1) or check(*args)
for door, sql in asked["statements"]:
    planned.clear()
    sql = sql.replace("{t}", prefix + "t_case").replace("{o}", prefix + "t_ids").replace("{rows}", prefix + "t_rows")
    try:
        if door == "maker":
            with psycopg.connect(asked["maker"], autocommit=True) as con:
                con.execute(sql)
            answer = "ran"
        elif door == "own":
            adapter._con.execute(sql)
            answer = "ran"
        elif door == "prove":
            refused = prove(adapter, sql)
            answer = f"StatementNotSent: {refused.source_detail}" if refused else "proven"
        elif door == "execute_arrow":
            answer = [list(row.values()) for row in adapter.execute_arrow(sql).to_pylist()]
        else:
            answer = getattr(adapter, door)(sql, *([["fa"]] if door == "execute_write" else []))
    except Exception as exc:
        answer = f"{type(exc).__name__}: {exc}"
    print(json.dumps([len(planned), answer], default=str), flush=True)
"""


def _alone(world, shape: str, *statements: tuple[str, str]) -> list[tuple[int, object]]:
    """How often the check had DuckDB plan each of `statements` (the adapter's method, `maker` for one of the source's own, or
    `own` for one sent on the adapter's connection to DuckDB; the statement) as it would run, and what came of it, all
    sent by one adapter of `shape` in a process of its own."""
    root = Path(__file__).resolve().parents[1]
    path = os.pathsep.join([str(root), str(Path(mnemiq.__file__).resolve().parents[1])])
    asked = {"shape": shape, "reader": world.as_reader, "maker": world.as_maker, "statements": statements}
    ran = subprocess.run([sys.executable, "-c", _SENDER], input=json.dumps(asked), capture_output=True, text=True,
                         timeout=600, cwd=root, env=os.environ | {"PYTHONPATH": path})
    answers = [tuple(json.loads(line)) for line in ran.stdout.splitlines()]
    assert ran.returncode == 0, (ran.returncode, statements[len(answers)] if len(answers) < len(statements) else None,
                                 ran.stderr[-2000:])
    assert len(answers) == len(statements)
    return answers


def _tables(worlds, kind: str, more: str = ""):
    zero = "'{0}'" if kind.endswith("[]") else "0"
    return worlds(f"CREATE TABLE public.t_case (id integer PRIMARY KEY, c {kind}, n integer DEFAULT 3);\n"
                  f"INSERT INTO public.t_case VALUES (1, {zero}, 3);\n"
                  "CREATE TABLE public.t_ids (id integer); INSERT INTO public.t_ids VALUES (1);\n"
                  "CREATE TABLE public.t_rows (c integer); INSERT INTO public.t_rows VALUES (3);\n"
                  f"GRANT DELETE ON public.t_case TO PUBLIC;\n{more}")


def _with(sql: str, kind: str, v: str = "'0.5'", w: str = "'0.25'") -> str:
    element = "[1]" if kind.endswith("[]") else ""
    return sql.replace("{c}", f"c{element}").replace("{b}", f"b{element}").replace("{v}", v).replace("{w}", w)


# Each kind through a single source, and three of them through a federation.
EACH = [(kind, WRITABLE[0]) for kind in KINDS] + [(kind, WRITABLE[1]) for kind in ("numeric(2, 5)", "numeric(4, 18)",
                                                                                   "numeric(10, 19)")]


@pytest.mark.parametrize(("kind", "shape"), EACH)
def test_a_statement_that_names_the_column_is_refused_by_its_name_before_duckdb_plans_it(worlds, kind, shape):
    """Through each of the adapter's methods, and at the proof."""
    world, catalog = _tables(worlds, kind), "src" if shape.startswith("single") else "fa"
    write = "execute" if shape.startswith("single") else "execute_write"
    held = world.run("SELECT id, c::text, n FROM public.t_case")
    reads = [_with(sql, kind) for sql in NAMES_IT]
    many = "[{}]" if kind.endswith("[]") else "{}"
    gives = [_with(sql, kind, many.format(v)) for sql in GIVES_ONE for v in ("0.0000000001", "'0'")]
    asked = [("execute" if sql.startswith(("SELECT", "WITH", "FROM")) else write, sql) for sql in reads]
    asked += [("execute_arrow", sql) for sql in reads if sql.startswith("SELECT")] + [("prove", sql) for sql in reads]
    wrong = [(sql, answer) for (_, sql), answer in zip(asked, _alone(world, shape, *asked), strict=True)
             if answer[0] or NOT_READ.format(catalog) not in str(answer[1]) or "StatementNotSent" not in answer[1]]
    assert not wrong, wrong[0]
    # A write by the methods a read is sent by too, and one of several statements, whose table is not compared.
    asked = [(door, sql) for sql in gives for door in dict.fromkeys((write, "execute", "prove"))]
    asked += [("execute", f"SELECT 1; {gives[0]}")]
    wrong = [(sql, answer) for (_, sql), answer in zip(asked, _alone(world, shape, *asked), strict=True)
             if answer[0] and not sql.startswith("SELECT 1;") or NOT_WRITTEN.format(catalog) not in str(answer[1])]
    assert not wrong, wrong[0]
    assert world.run("SELECT id, c::text, n FROM public.t_case") == held


@pytest.mark.parametrize(("kind", "shape"), EACH)
def test_a_statement_that_names_no_such_column_is_answered(worlds, kind, shape):
    world = _tables(worlds, kind)
    write = "execute" if shape.startswith("single") else "execute_write"
    reads = [("execute", _with(sql, kind, "0.5")) for sql in NAMES_NONE]
    writes = [(write, sql) for sql in GIVES_NONE]
    answers = _alone(world, shape, *reads, *[("prove", sql) for _, sql in reads + writes], *writes)
    assert [answer for _, answer in answers[:len(reads)]] == [[[1]], [[1]], [[3]], [[1]], [], [[1]]]
    assert [answer for _, answer in answers[len(reads):-len(writes)]] == ["proven"] * len(reads + writes)
    assert world.run("SELECT id, c IS NULL, n FROM public.t_case ORDER BY id") == [
        (1, False, 4), (2, True, 7), (3, True, 6), (6, True, 8)], answers


@pytest.mark.parametrize(("kind", "shape"), EACH)
def test_a_column_made_so_after_duckdb_recorded_it_is_refused_whichever_record_duckdb_plans_by(worlds, kind, shape):
    """By the record of before, which DuckDB can plan over, the column is refused for what the source has it as; and once
    another column of the statement has had DuckDB read the catalogue again, the first plan is made again too, by the new
    record, and refuses the one the statement names and DuckDB's optimiser would leave out."""
    many = "[]" if kind.endswith("[]") else ""
    catalog = "src" if shape.startswith("single") else "fa"
    world = _tables(worlds, f"numeric(10, 2){many}", "ALTER TABLE public.t_case ADD d numeric(10, 2);\n"
                                                     "UPDATE public.t_case SET d = 19.99;\n")
    left_out = _with("SELECT d FROM (SELECT d, {c} > {v} AS x FROM {t}) y", kind)
    answers = _alone(
        world, shape, ("execute", left_out), ("maker", f"ALTER TABLE public.t_case ALTER c TYPE {kind}"),
        ("execute", _with("SELECT id FROM {t} WHERE {c} > {v}", kind)), ("execute", left_out),
        ("maker", "ALTER TABLE public.t_case ALTER d TYPE numeric(12, 4)"), ("execute", left_out), ("execute", left_out),
        ("execute", "SELECT d FROM {t}"))
    assert [answer for _, answer in answers[:2]] == [[["19.99"]], "ran"]
    assert NOT_READ.format(catalog) in answers[2][1] and answers[2][0]
    assert answers[3:5] == [(1, [["19.99"]]), (0, "ran")]  # the column left out of the plan DuckDB runs
    assert NOT_READ.format(catalog) in answers[5][1] and answers[5][0]  # refused at the check's second start
    assert NOT_READ.format(catalog) in answers[6][1] and not answers[6][0]
    assert answers[7] == (1, [["19.9900"]])


@pytest.mark.parametrize("shape", WRITABLE)
@pytest.mark.parametrize(("door", "sql", "answer", "holds"), [
    ("execute", "SELECT id FROM {t} WHERE c > '0.5'", [[1]], "19.9900"), ("prove", "UPDATE {t} SET c = 1.5", "proven", "19.9900"),
    ("write", "UPDATE {t} SET c = 1.2345", [[1]], "1.2345")], ids=["a read", "a proof", "a write"])
def test_a_column_made_one_duckdb_can_plan_over_is_used_once_duckdb_has_read_the_catalogue_again(
        worlds, door, sql, answer, holds, shape):
    world = _tables(worlds, "numeric(4, 18)")
    door = door if door != "write" else "execute" if shape.startswith("single") else "execute_write"
    answers = _alone(world, shape, ("execute", "SELECT id FROM {t} WHERE c > '0.5'"),
                     ("maker", "ALTER TABLE public.t_case ALTER c TYPE numeric(12, 4) USING 19.99"), (door, sql))
    # Checked twice where it is sent: with no lock held on the source, and under the call's locks.
    assert "holds no decimal" in answers[0][1] and answers[1:] == [(0, "ran"), (2 * (door != "prove"), answer)]
    assert world.run("SELECT c::text FROM public.t_case") == [(holds,)]


@pytest.mark.parametrize("shape", WRITABLE)
def test_a_column_made_one_duckdb_can_plan_over_and_not_read_is_refused_only_where_it_is_used(worlds, shape):
    """Digits DuckDB holds no decimal of still, a numeric(4,-254), which it records as a DECIMAL(4,2): its record is read
    again, and what leaves the column out of the plan it runs is answered, as for an adapter attached since."""
    world, left_out = _tables(worlds, "numeric(4, 18)"), "SELECT id FROM (SELECT * FROM {t}) x"
    answers = _alone(world, shape, ("execute", left_out), ("maker", "ALTER TABLE public.t_case ALTER c TYPE numeric(4, -254)"),
                     ("execute", left_out), ("execute", "SELECT c FROM {t}"))
    assert "holds no decimal" in answers[0][1] and answers[2] == (2, [[1]])
    assert answers[3][0] == 1 and "holds no decimal" in answers[3][1]


# Statements that begin with a bracket, which the proof puts EXPLAIN before: a question's SQL can.
BRACKETED = ("(SELECT id FROM {t}) UNION ALL (SELECT id FROM {t})", "((SELECT id FROM {t})) UNION ALL (SELECT 3)",
             "(WITH x AS (SELECT id FROM {t}) SELECT id FROM x) UNION ALL (SELECT 3)", "(FROM {t}) UNION ALL (FROM {t})",
             "(TABLE {t}) UNION ALL (FROM {t})", "(VALUES (1)) UNION ALL (SELECT id FROM {t})", "(VALUES (1))",
             "/* a */ ( /* b */ SELECT id FROM {t}) UNION ALL (SELECT 3)", "(SELECT id FROM {t}) EXCEPT (VALUES (5))")


def test_a_statement_that_begins_with_a_bracket_is_proven_and_decided_as_it_was(worlds):
    adapter, _ = _attached("single read-only", _tables(worlds, "numeric(10, 2)").as_reader)
    for sql in (each.replace("{t}", "t_ids") for each in BRACKETED):
        assert prove(adapter, sql) is None, sql
        asked = []
        monitor = types.SimpleNamespace(dialect="duckdb", execute=lambda sent: asked.append(sent) or adapter.execute(sent))
        verdict, by_its_shape = (decide(sql, {"t_ids": {"id"}}, asks, target="duckdb") for asks in (monitor, None))
        assert type(verdict) is type(by_its_shape), (sql, verdict)  # the proof changes nothing of it
        assert bool(asked) is isinstance(verdict, Approved), sql


OTHER = "CREATE SCHEMA other; CREATE TABLE other.t_case (id integer, c {}, n integer);\n" \
    "INSERT INTO other.t_case VALUES (1, 0, 3); GRANT SELECT ON other.t_case TO PUBLIC;\n"


@pytest.mark.parametrize("shape", WRITABLE)
def test_the_table_of_the_schema_the_statement_names_decides(worlds, shape):
    """DuckDB's plan names a table without its schema: each is looked up as the statement spells it. The column here is
    one DuckDB's optimiser leaves out."""
    world = _tables(worlds, "numeric(10, 2)", OTHER.format("numeric(4, 18)"))
    single = shape.startswith("single")
    catalog = "src" if single else "fa"
    here = ["public.t_case", 'src."PUBLIC".T_Case', 't_case', "src . public /* other.t */ . t_case"] if single else [
        "fa.public.t_case", 'FA."PUBLIC".T_Case', "fa . public -- other\n . t_case"]
    there = ["other.t_case", 'src.OTHER."T_CASE"', "src /* public */ . other . /* . */ t_case"] if single else [
        "fa.other.t_case", 'fa.OTHER."T_CASE"', "fa /* public */ . other . /* . */ t_case"]
    answers = _alone(world, shape, *[("execute", f"SELECT id FROM (SELECT * FROM {name}) x") for name in here + there],
                     ("execute", f"SELECT x.id FROM {here[0]} x JOIN (SELECT * FROM {there[0]}) y ON x.id = y.id"))
    first = 1 if single else 2  # DuckDB reads the sources' catalogues in the first call of a federation, before its locks
    assert answers[:len(here)] == [(first, [[1]])] + [(1, [[1]])] * (len(here) - 1)
    for planned, answer in answers[len(here):]:
        assert not planned and f'column "c" of "{catalog}"."other"."t_case" is not read through DuckDB' in answer


# Statements DuckDB fails to plan by an error of its own, its optimiser off too: what compares such a column with another
# numeric or a number of a fraction. The last spells no name of the column.
INTERNAL = ("SELECT id FROM {t} WHERE c > 0.5", "SELECT id FROM {t} WHERE c IN (SELECT c FROM {m})", "SELECT x.id FROM {t} x JOIN {m} y USING (c)",
            "SELECT c FROM {t} UNION ALL SELECT c FROM {m}", "UPDATE {t} SET n = 9 WHERE c = 0.5",
            "SELECT x.id FROM {t} x NATURAL JOIN {m} y")
MONEY = "CREATE TABLE public.t_money (id integer, c numeric(10, 2)); INSERT INTO public.t_money VALUES (1, 0);\n" \
    "CREATE TABLE public.t_two (a numeric(10, 2), c numeric(4, 18));\n"


@pytest.mark.parametrize("shape", WRITABLE)
@pytest.mark.parametrize("kind", ["numeric(4, 18)", "numeric(4, 12)", "numeric(2, 5)"])
def test_what_duckdb_fails_to_plan_by_an_error_of_its_own_is_refused_in_mnemiqs_words(worlds, kind, shape):
    """Naming the column, or the table alone where the statement does not spell the column; the call sends nothing of it,
    and the adapter answers on."""
    world = _tables(worlds, kind, MONEY)
    adapter, prefix = _attached(shape, world.as_reader)
    catalog = prefix.split(".")[0] or "src"
    for i, sql in enumerate(INTERNAL):
        sql = sql.replace("{t}", f"{prefix}t_case").replace("{m}", f"{prefix}t_money")
        with pytest.raises(duckdb.InternalException):  # DuckDB's own word, at what it is asked first
            adapter._con.execute("EXPLAIN " + (sql if prefix else sql.replace("t_case", "src.public.t_case").replace(
                "t_money", "src.public.t_money")))
        named = "a " if i == len(INTERNAL) - 1 else ""
        why = re.escape(NOT_READ.format(catalog)).replace(re.escape('column "c" of'), f'{named}column (?:"c" )?of')
        sends = [adapter.execute, adapter.execute_arrow] + ([lambda q: adapter.execute_write(q, ["fa"])] if prefix else [])
        for send in sends:
            with pytest.raises(duckdb.PermissionException, match=why) as refused:
                send(sql)
            assert ('column "c" of' in str(refused.value)) is not bool(named) and "Stack Trace" not in str(refused.value)
            assert refused.value.__suppress_context__  # nor in what a log shows of it
        proof = prove(adapter, sql)
        assert re.search(why, proof.source_detail) and "Stack Trace" not in proof.source_detail
        assert adapter.execute(f"SELECT id FROM {prefix}t_case") == [(1,)]
    with pytest.raises(duckdb.PermissionException, match='column "c" of .*"t_two" is not read'):  # not its column `a`
        adapter.execute(f"SELECT a FROM {prefix}t_two WHERE c > 0.5")
    ids = f"{prefix}t_ids"
    with pytest.raises(duckdb.PermissionException, match=NOT_READ.format(catalog)):
        adapter.execute(f"UPDATE {ids} SET id = 7; SELECT id FROM {prefix}t_case WHERE c > 0.5")
    assert world.run("SELECT id FROM public.t_ids") == [(1,)] and world.run("SELECT n FROM public.t_case") == [(3,)]


@pytest.mark.parametrize("sql", ["SELECT id FROM {t} WHERE c > '0.5'", "SELECT id FROM {t} WHERE c > 0.5"])
@pytest.mark.parametrize("shape", WRITABLE)
def test_a_refusal_asks_the_source_for_the_columns_types_alone_within_the_calls_time(worlds, sql, shape):
    """Its table's, in one statement, and no name of DuckDB's own, which it asks for once and remembers: so at the first
    call of an adapter. Ended with the call where the source does not answer."""
    world = _tables(worlds, "numeric(4, 18)")
    adapter, prefix = _attached(shape, world.as_reader)
    sql = sql.replace("{t}", f"{prefix}t_case")

    def refused() -> None:
        with pytest.raises(duckdb.PermissionException, match='column "c" of'):
            adapter.execute(sql)

    asked = [query for query in _statements(_sent(adapter._con, refused)) if _CATALOGUE_BATCH not in query
             and query not in ("COMMIT", "ROLLBACK", _BEGIN_WRITABLE)]
    # Beside it, how long a statement of the call's own waits for a lock, as the source has it, first in each transaction.
    own = [query for query in asked if query.removeprefix(f"{_BEGIN_WRITABLE}; ") == "SET LOCAL lock_timeout = 0"]
    asked = [query for query in asked if query not in own]
    assert own and len(asked) == 1 and _CHECK_COPY.fullmatch(asked[0]), (own, asked)
    with psycopg.connect(world.dsn) as holder:  # held until this block ends
        holder.execute("LOCK TABLE pg_catalog.pg_range IN ACCESS EXCLUSIVE MODE")
        started = time.monotonic()
        with pytest.raises(QueryTimedOut):
            adapter.execute(sql, 1.0)
        assert time.monotonic() - started < 10  # the source's own limit is 30 s
        holder.rollback()
    refused()


@pytest.mark.parametrize("shape", WRITABLE)
def test_a_statement_over_the_table_takes_one_connection_of_each_source(worlds, shape):
    """A role allowed one, and calls let in one at a time: answered, refused and proven as with any number."""
    each = [_tables(worlds, "numeric(4, 18)") for _ in range(1 if shape.startswith("single") else 2)]
    adapter, prefix = _attached(shape, *(world.as_reader for world in each), pg_pool_max=1)
    for world in each:
        with psycopg.connect(world.dsn, autocommit=True) as con:
            con.execute(f'ALTER ROLE "{world.reader}" CONNECTION LIMIT 1')
    table = f"{prefix}t_case"
    for _ in range(3):
        assert adapter.execute(f"SELECT id FROM {table}") == [(1,)]
        assert adapter.execute(f"SELECT count(*) FROM {table} WHERE n = 3") == [(1,)]
        for sql in (f"SELECT id FROM {table} WHERE c > '0.5'", f"SELECT id FROM {table} WHERE c > 0.5"):
            with pytest.raises(duckdb.PermissionException, match='column "c" of'):
                adapter.execute(sql)
            assert "holds no decimal" in prove(adapter, sql).source_detail
        if prefix:
            assert adapter.execute(f"SELECT x.id FROM {table} x JOIN fb.public.t_case y ON x.id = y.id") == [(1,)]
    for world in each:  # the limit held: the one connection is the adapter's
        with pytest.raises(psycopg.OperationalError, match="too many connections"):
            world.run("SELECT 1")


@pytest.mark.parametrize("sql", ["SELECT id FROM fa.public.t_case", "UPDATE fa.public.t_case SET n = 5",
                                 "UPDATE fa.public.t_case SET n = 5 WHERE c > 0.5"])
def test_a_source_gone_as_duckdbs_whole_record_is_read_is_told_as_that(worlds, sql):
    """DuckDB makes its record of every source attached for it, at the first call over such a table: another source that
    refuses connections by then is an answer not had, and a write not sent, never a statement the source refused."""
    first, gone = _tables(worlds, "numeric(4, 18)"), _tables(worlds, "numeric(4, 18)")
    adapter, _ = _attached("federated writable", first.as_reader, gone.as_reader)
    with psycopg.connect(gone.dsn, autocommit=True) as con:
        con.execute(f'ALTER ROLE "{gone.reader}" NOLOGIN')
        con.execute("SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE usename = %s", [gone.reader])
        with pytest.raises(SourceNotReached, match="was not sent"):
            adapter.execute(sql) if sql.startswith("SELECT") else adapter.execute_write(sql, ["fa"])
        assert first.run("SELECT n FROM public.t_case") == [(3,)]
        con.execute(f'ALTER ROLE "{gone.reader}" LOGIN')
    assert adapter.execute("SELECT id FROM fa.public.t_case") == [(1,)]


@pytest.mark.parametrize("shape", WRITABLE)
def test_an_error_of_duckdbs_own_over_an_old_record_has_the_catalogue_read_again_for_the_next(worlds, shape):
    world = _tables(worlds, "numeric(4, 18)")
    sql, now = "SELECT id FROM {t} WHERE c > 0.5", "ALTER TABLE public.t_case ALTER c TYPE numeric(12, 4) USING 19.99"
    answers = _alone(world, shape, ("execute", "SELECT id FROM {t}"), ("maker", now), ("execute", sql), ("execute", sql))
    assert 'record of column "c" of' in answers[2][1] and "Send the statement again" in answers[2][1] and not answers[2][0]
    # The federation's record is made again in that call, before its locks.
    assert answers[3] == (1 if shape.startswith("single") else 2, [[1]])


def test_an_error_of_duckdbs_own_over_no_such_column_goes_on_as_it_is(worlds, monkeypatch):
    """One raised for another reason: over a table of no such digits, though another has some; and over that one under
    another schema's name for it."""
    world = _tables(worlds, "numeric(4, 18)", MONEY + "CREATE SCHEMA other; CREATE TABLE other.t_case (id integer);\n"
                                                       "GRANT SELECT ON other.t_case TO PUBLIC;\n")
    adapter, _ = _attached("single writable", world.as_reader)

    def fails(*args):
        raise duckdb.InternalException("INTERNAL Error: of another kind")

    adapter.execute("SELECT id FROM t_case")
    monkeypatch.setattr(duckdb_module, "projected_scans", fails)
    for sql in ("SELECT id FROM t_money", "SELECT id FROM other.t_case", "SELECT 1"):
        with pytest.raises(duckdb.InternalException, match="of another kind"):
            adapter.execute(sql)
    with pytest.raises(duckdb.PermissionException, match='a column of "src"."public"."t_case" is not read'):
        adapter.execute("SELECT id FROM t_case")


@pytest.mark.parametrize("shape", WRITABLE)
def test_a_table_the_source_no_longer_holds_is_planned_over_by_no_record_of_it(worlds, shape):
    """Another schema's table of its name is there still: DuckDB reads the catalogue again, and finds the table gone."""
    world = _tables(worlds, "numeric(4, 18)", OTHER.format("numeric(10, 2)"))
    _, _, (planned, answer), again = _alone(
        world, shape, ("execute", "SELECT id FROM {t}"), ("maker", "DROP TABLE public.t_case"),
        ("execute", "SELECT id FROM {t} WHERE c > '0.5'"), ("execute", "SELECT id FROM {t} WHERE c > '0.5'"))
    assert not planned and "CatalogException" in answer and "does not exist" in answer
    assert "CatalogException" in again[1]


def test_a_table_the_text_does_not_spell_is_found_in_duckdbs_record_whole(worlds):
    """One read through a view of DuckDB's own, which no statement sent through the adapter makes. Over such a view none is
    sent, whichever columns it has."""
    world = _tables(worlds, "numeric(4, 18)")
    answers = _alone(world, "single writable", ("own", "CREATE VIEW memory.main.v AS SELECT id, n FROM src.public.t_case"),
                     ("execute", "SELECT id FROM memory.main.v WHERE n > 1"),
                     ("own", "CREATE VIEW memory.main.w AS SELECT * FROM src.public.t_case"),
                     ("execute", "SELECT id FROM memory.main.w WHERE c > '0.5'"),
                     ("execute", "SELECT w.id FROM memory.main.w JOIN t_ids USING (id) WHERE w.c > '0.5'"))
    assert answers[1][0] and "the source has no such table as it names" in answers[1][1]
    for planned, answer in answers[3:]:  # beside a table the text does spell, too
        assert not planned and NOT_READ.format("src") in answer


def test_a_federations_second_source_is_looked_up_as_its_first_is(worlds):
    """Its table of the name holds such digits, and the first's does not."""
    first, second = _tables(worlds, "numeric(10, 2)"), _tables(worlds, "numeric(4, 18)")
    adapter, _ = _attached("federated writable", first.as_reader, second.as_reader)
    planned, check = [], duckdb_module._unreadable_columns
    duckdb_module._unreadable_columns = lambda *args: planned.append(1) or check(*args)
    try:
        for sql in ("SELECT id FROM (SELECT * FROM fb.public.t_case) x", "SELECT x.id FROM fa.public.t_case x JOIN "
                    "(SELECT * FROM fb.public.t_case) y ON x.id = y.id", "EXPLAIN SELECT id FROM fb.public.t_case WHERE c > '0.5'"):
            with pytest.raises(duckdb.PermissionException, match='column "c" of "fb"."public"."t_case" is not read'):
                adapter.execute(sql)
        with pytest.raises(duckdb.PermissionException, match='column "c" of "fb"."public"."t_case" is not written'):
            adapter.execute_write("UPDATE fb.public.t_case SET c = 0", ["fb"])
        assert not planned
        assert adapter.execute("SELECT id FROM (SELECT * FROM fa.public.t_case) x") == [(1,)]
    finally:
        duckdb_module._unreadable_columns = check


def test_a_table_is_looked_up_once_however_often_the_statement_names_it(worlds, monkeypatch):
    world = _tables(worlds, "numeric(10, 2)")
    adapter, _ = _attached("single writable", world.as_reader)
    sent, execute = [], duckdb_module._Bounded.execute
    monkeypatch.setattr(duckdb_module._Bounded, "execute", lambda self, *args: sent.append(args[0]) or execute(self, *args))
    assert adapter.execute("SELECT t_case.id, t_case.n, t_ids.id FROM public.t_case JOIN t_ids ON t_case.id = t_ids.id") == [(1, 3, 1)]
    assert sorted(sql for sql in sent if sql.startswith("DESCRIBE SELECT")) == [
        f"DESCRIBE SELECT * FROM {name}" for name in ("public.t_case", "t_case", "t_ids")]


@pytest.mark.parametrize("explain", ["", "EXPLAIN "])
def test_a_plan_that_cannot_be_read_is_refused_for_an_explain_too(worlds, explain):
    adapter, _ = _attached("single writable", _tables(worlds, "numeric(10, 2)").as_reader)
    with pytest.raises(duckdb.PermissionException, match="PG_CREATE_TABLE_AS, whose columns are not checked"):
        adapter.execute(f"{explain}CREATE TABLE src.public.t_new AS SELECT 1 AS a")


@pytest.mark.parametrize("name", ['"a ""b"" . c"', '"T.Case"', '"select"', "\"'\"", '"tables"', '"é_t"', '"two\nlines"', "a$b"])
def test_a_table_is_looked_up_by_its_name_however_it_is_written(worlds, monkeypatch, name):
    """Quoted as DuckDB quotes it, and one no word of a statement can be but a name; its columns read once, by the
    spelling, and not from DuckDB's whole record."""
    world = worlds(f"CREATE TABLE public.{name} (id integer, c numeric(4, 18)); INSERT INTO public.{name} VALUES (1, 0);\n"
                   f"CREATE SCHEMA other; CREATE TABLE other.{name} (id integer, c numeric(4, 2));\n"
                   f"INSERT INTO other.{name} VALUES (1, 0); GRANT SELECT ON other.{name} TO PUBLIC;\n")
    adapter, _ = _attached("single read-only", world.as_reader)
    looked, look = [], duckdb_module._may_name_unplannable
    monkeypatch.setattr(duckdb_module, "_may_name_unplannable", lambda *args: looked.append(look(*args)) or looked[-1])
    for spelled in (name, f"public.{name}", f"src.public.{name}"):
        with pytest.raises(duckdb.PermissionException, match='column "c" of "src"."public"'):
            adapter.execute(f"SELECT c FROM {spelled}")
        assert adapter.execute(f"SELECT x.id FROM {spelled} AS x") == [(1,)]
    assert looked == [True] * 6
    monkeypatch.setattr(duckdb_module, "_unreadable_columns", lambda *args: pytest.fail("planned as it would run"))
    writable, _ = _attached("single writable", world.as_reader)
    with pytest.raises(duckdb.PermissionException, match='(?s)column "c" of "src"."public".* is not written'):
        writable.execute(f"UPDATE {name} SET c = 0")
    monkeypatch.undo()
    looked, look = [], duckdb_module._may_name_unplannable
    monkeypatch.setattr(duckdb_module, "_may_name_unplannable", lambda *args: looked.append(look(*args)) or looked[-1])
    for sql in (f"SELECT id FROM other.{name}", f"SELECT count(*) FROM {name}"):  # the second reads no column
        assert adapter.execute(sql) == [(1,)] and looked[-1] is False


def test_a_column_whose_name_is_two_lines_is_found_as_duckdbs_plan_gives_it(worlds):
    world = worlds('CREATE TABLE public.t_lines (id integer, "c\nd" numeric(4, 18), c integer);\n'
                   "INSERT INTO public.t_lines VALUES (1, 0, 2);\n")
    adapter, _ = _attached("single read-only", world.as_reader)
    with pytest.raises(duckdb.PermissionException, match='column "c\nd" of "src"."public"."t_lines" is not read'):
        adapter.execute("EXPLAIN SELECT * FROM t_lines")
    assert adapter.execute("SELECT id, c FROM t_lines") == [(1, 2)]


@pytest.mark.parametrize("sql", ["SELECT id FROM t_case WHERE c > '0.5'", "UPDATE t_case SET c = 1.5"])
def test_a_column_recorded_so_still_once_the_catalogue_was_read_again_is_refused(worlds, monkeypatch, sql):
    world = _tables(worlds, "numeric(4, 18)")
    adapter, _ = _attached("single writable", world.as_reader)
    adapter.execute("SELECT id FROM t_case")
    with psycopg.connect(world.as_maker, autocommit=True) as con:
        con.execute("ALTER TABLE public.t_case ALTER c TYPE numeric(12, 4)")
    monkeypatch.setattr(duckdb_module, "_READ_CATALOGUE_AGAIN", "SELECT 1")  # DuckDB keeps the record it has
    with pytest.raises(duckdb.PermissionException, match='"t_case" .* DuckDB\'s record of it is not the source\'s even once'):
        adapter.execute(sql)
    assert world.run("SELECT c::text FROM public.t_case") == [("0.0000",)]


@pytest.mark.parametrize("kind", ["numeric(4, 18)", "numeric(2, 5)"])
def test_enrichment_measures_the_other_columns_of_the_table_and_reads_no_value_of_this_one(worlds, kind):
    adapter, _ = _attached("single read-only", _tables(worlds, kind).as_reader)
    table = TableInfo("t_case", [ColumnInfo("id", "integer"), ColumnInfo("c", "decimal(4,18)"), ColumnInfo("n", "integer")])
    stats = {each.column: (each.row_count, each.distinct_count) for each in profile_table(adapter, table)}
    assert stats == {"id": (1, 1), "c": (1, None), "n": (1, 1)}
    columns = [Column(id=f"t_case.{name}", object_id="t_case", name=name, data_type="text", distinct_count=1) for name in ("c", "n")]
    assert harvest_values(adapter, Snapshot(source_id="s", version="1", created_at="", columns=columns)) == [("t_case", "n", "3")]


def test_enrichment_of_a_source_with_such_a_column_ends_with_every_table_and_names_the_column_once(worlds):
    """Listed with the type DuckDB records it by, with no count of its own beside those of its table's others. A
    federation's sources are each enriched so, alone."""
    adapter, _ = _attached("single read-only", _tables(worlds, "numeric(2, 5)").as_reader)
    snapshot = enrich_structural(adapter, "s")
    columns = {each.id: (each.data_type, each.row_count, each.distinct_count) for each in snapshot.columns}
    assert {name: found for name, found in columns.items() if name.startswith("t_")} == {
        "t_case.id": ("INTEGER", 1, 1), "t_case.c": ("DECIMAL(2,5)", 1, None), "t_case.n": ("INTEGER", 1, 1),
        "t_ids.id": ("INTEGER", 1, 1), "t_rows.c": ("INTEGER", 1, 1)}
    assert [job.id for job in snapshot.jobs if job.status != "done"] == ["profile:t_case.c"]
    outcome, said = profile_outcome(snapshot)
    assert outcome == "unmeasured" and said.count("t_case.c (") == 1 and said.count("holds no decimal") == 1


@pytest.mark.parametrize("shape", WRITABLE)
def test_a_composites_field_and_a_column_converted_as_the_settings_page_says_are_read_as_the_source_has_them(worlds, shape):
    """DuckDB records a composite's field of any digits as a DOUBLE, and a domain as text: neither is such a decimal, nor
    refused as one. A column is converted in a view, or itself, to its own scale and a precision above it; one of a scale
    below 0 to scale 0."""
    more = ("CREATE TYPE public.pair AS (a numeric(2, 5), b numeric(2, 5)[]); CREATE DOMAIN public.small AS numeric(2, 5);\n"
            "CREATE TABLE public.t_kinds (id integer, p public.pair, d public.small, c numeric(2, 5), e numeric(3, -2));\n"
            "INSERT INTO public.t_kinds VALUES (1, ROW(0.00099, ARRAY[0.00099]), 0.00099, 0.00099, 99900);\n"
            "CREATE VIEW public.t_view AS SELECT id, c::numeric(6, 5) AS c, e::numeric(5, 0) AS e FROM public.t_kinds;\n")
    world = _tables(worlds, "numeric(2, 5)", more)
    adapter, prefix = _attached(shape, world.as_reader)
    kinds, view, whole = f"{prefix}t_kinds", f"{prefix}t_view", [(1, Decimal("0.00099"), Decimal(99900))]
    assert adapter.execute(f"SELECT p.a, p.b[1], p.a > '0.5', p.b[1] + 0.5, d FROM {kinds}") == [
        (0.00099, 0.00099, False, 0.50099, "0.00099")]
    alike = ("c = '0.00099'", "c < '1'", "c < 1", "CAST(c AS text) = '0.00099'", "CAST(c AS text) LIKE '0.%'", "c + 0.5 > 0.5",
             "e = '99900'", "CAST(e AS text) = '99900'")
    assert [adapter.execute(f"SELECT * FROM {view} WHERE {each}") for each in alike] == [whole] * len(alike)
    with pytest.raises(duckdb.PermissionException, match='column "c" of'):
        adapter.execute(f"SELECT c FROM {kinds}")
    with psycopg.connect(world.dsn, autocommit=True) as con:  # and the column itself, once given that precision
        con.execute("DROP VIEW public.t_view; ALTER TABLE public.t_kinds ALTER c TYPE numeric(6, 5), ALTER e TYPE numeric(5, 0)")
    assert [adapter.execute(f"SELECT id, c, e FROM {kinds} WHERE {each}") for each in alike] == [whole] * len(alike)


def test_the_statement_itself_is_planned_with_duckdbs_optimiser_on(worlds):
    """Each of several sent as one, a write and a read among them; and the next, once a first plan has failed."""
    world = _tables(worlds, "numeric(10, 2)")
    adapter, _ = _attached("single writable", world.as_reader)
    pruned = "SELECT id FROM (SELECT * FROM t_case) x"

    def columns_read(sql: str) -> list[str]:
        return [query for query in _statements(_sent(adapter._con, lambda: adapter.execute(sql))) if '"t_case"' in query]

    for sql in (pruned, f"SELECT 1; {pruned}", f"UPDATE t_case SET n = 4; {pruned}"):
        assert any('SELECT "id" FROM' in query for query in columns_read(sql)), sql
        assert not any('"c"' in query for query in columns_read(sql)), sql
    ((_, plan),) = adapter.execute(f"EXPLAIN (FORMAT JSON) {pruned}")
    assert '"Projections": "id"' in plan
    for fails in ("SELECT nosuch FROM t_case", "SELECT 1 FROM nosuch"):
        with pytest.raises(duckdb.ProgrammingError):
            adapter.execute(fails)
        assert not any('"c"' in query for query in columns_read(pruned))


@pytest.mark.parametrize("sql", ["SELECT id FROM t_case WHERE c > '0.5'", "SELECT id FROM t_case WHERE c > 0.5"])
def test_a_read_of_duckdbs_whole_record_ends_with_the_calls_time(worlds, monkeypatch, sql):
    """One of a source of many tables, say, here one that would not end; and the adapter answers on, its record free."""
    adapter, _ = _attached("single writable", _tables(worlds, "numeric(4, 18)").as_reader)
    adapter.execute("SELECT id FROM t_case")
    monkeypatch.setattr(duckdb_module, "_RECORDED_DECIMALS", "SELECT 'a', 'b', 'c', 'd', 'e' FROM range(1000000000000) t(i) WHERE i < 0")
    for ends in ("in its time", "in the statement's"):
        started = time.monotonic()
        with pytest.raises(QueryTimedOut):
            adapter.execute(sql, 0.5)
        assert time.monotonic() - started < 5, ends
    monkeypatch.undo()
    with pytest.raises(duckdb.PermissionException, match='column "c" of'):
        adapter.execute(sql, 5)
    adapter.execute("CALL pg_clear_cache()", 5)  # which waits for every hold of the record to end
    assert adapter.execute("SELECT id FROM t_case", 5) == [(1,)]


@pytest.mark.parametrize("ends", ["the call's time", "its turn"])
def test_a_call_that_ends_during_the_first_plan_sends_nothing(worlds, monkeypatch, ends):
    """The first plan is part of the call: its time limit covers it, and a turn that withholds the statement does."""
    world = _tables(worlds, "numeric(10, 2)")
    adapter, _ = _attached("single writable", world.as_reader)
    adapter.execute("SELECT id FROM t_case")
    plan, sent, withheld = duckdb_module.projected_scans, [], []

    def before_send() -> None:
        sent.append("sent")

    before_send.peek = lambda: bool(withheld)

    def slow(cursor, sql, *args):
        answer = plan(cursor, sql, *args)
        time.sleep(0.6 if ends == "the call's time" else 0)
        withheld.extend([] if ends == "the call's time" else ["now"])
        return answer

    monkeypatch.setattr(duckdb_module, "projected_scans", slow)
    started = time.monotonic()
    with pytest.raises(QueryTimedOut if ends == "the call's time" else StatementWithheld):
        adapter.execute("UPDATE t_case SET n = 9", 0.5, before_send=before_send)
    assert time.monotonic() - started < 1.2 and not sent  # one plan, not two
    monkeypatch.undo()
    assert world.run("SELECT n FROM public.t_case") == [(3,)]
    assert adapter.execute("SELECT n FROM t_case", 5) == [(3,)]


def test_a_write_to_such_a_column_is_not_sent_where_the_source_does_not_say_what_it_is_now(worlds, monkeypatch):
    """DuckDB's record alone has it so, which can be one of before; another table's write is sent, as without the check."""
    world = _tables(worlds, "numeric(4, 18)")
    adapter, _ = _attached("single writable", world.as_reader)

    def unanswered(*args):
        raise duckdb.PermissionException("the source does not say")

    monkeypatch.setattr(duckdb_module, "_column_facts", unanswered)
    with pytest.raises(duckdb.PermissionException, match="does not say"):
        adapter.execute("UPDATE t_case SET c = 0")
    assert adapter.execute("UPDATE t_case SET n = 4") == [(1,)]
    assert world.run("SELECT c = 0, n FROM public.t_case") == [(True, 4)]


def test_a_source_that_is_no_postgresql_one_is_planned_once(tmp_path, monkeypatch):
    """A file's statement is sent as it is: neither planned first nor checked."""
    monkeypatch.setattr(duckdb_module, "check_projections", lambda *args: pytest.fail("checked"))
    file, lite = str(tmp_path / "a.duckdb"), str(tmp_path / "a.sqlite")
    duckdb.connect(file).execute("CREATE TABLE t (id integer); INSERT INTO t VALUES (1)")
    with contextlib.closing(sqlite3.connect(lite)) as con:
        con.executescript("CREATE TABLE t (id integer); INSERT INTO t VALUES (1)")
    both = FederatedAdapter([SourceSpec(id=c, kind="sqlite", target=lite, catalog=c, schema="main") for c in ("a", "b")])
    for adapter, table in ((DuckDBAdapter.duckdb(file), "t"), (DuckDBAdapter.sqlite(lite), "t"), (both, "a.main.t")):
        assert adapter.execute(f"SELECT id FROM {table}") == [(1,)]
        assert adapter.execute_arrow(f"SELECT id FROM {table}").num_rows == 1


def test_the_digits_duckdb_cannot_plan_over_are_none_mnemiq_reads():
    """Each recorded type, and whether DuckDB can plan over it: the scale is no more than the precision. None it cannot is
    a reading `numeric_reading` gives, and each it can is one."""
    unsafe = {(p, s) for p in range(1, 39) for s in range(256) if pg_projection.unplannable(f"DECIMAL({p},{s})")}
    assert unsafe == {(p, s) for p in range(1, 39) for s in range(256) if s > p}
    for precision, scale in ((p, s) for p in range(1, 39) for s in range(256)):
        reading = pg_projection.numeric_reading((precision << 16 | scale) + 4)
        assert (reading is None) is ((precision, scale) in unsafe), (precision, scale)
    assert pg_projection.unplannable("DECIMAL(4,18)[][]") and pg_projection.unplannable("DECIMAL(5,6)[]")
    # The same of a column as the source has it, by the record DuckDB would make of it: none of another type's.
    for (precision, scale), now in {(4, 18): True, (4, -238): True, (10, 19): True, (5, -2): True, (4, 12): True,
                                    (1, 2): True, (5, 6): True, (37, 38): True, (4, 274): True, (4, 268): True,
                                    (4, 260): False, (4, -254): False, (5, 5): False, (1, 1): False, (38, 38): False,
                                    (10, 2): False, (50, 40): False, (39, 39): False}.items():
        facts = pg_projection.ColumnFacts(found=True, uncast="builtin:1700", modifier=(precision << 16 | scale & 0x7FF) + 4)
        assert pg_projection.unplannable_now(facts) is now, (precision, scale)
        assert not pg_projection.unplannable_now(dataclasses.replace(facts, uncast="enum"))
    assert not pg_projection.unplannable_now(pg_projection.ColumnFacts(found=False))
    for kind in ("DOUBLE", "VARCHAR", "INTEGER[]", "ENUM('DECIMAL(4,18)')", 'STRUCT("DECIMAL(4,18)" DOUBLE)', "DECIMAL(10,2)[]",
                 "DECIMAL(5,5)"):
        assert not pg_projection.unplannable(kind), kind


def test_the_ci_job_with_a_postgresql_server_runs_this_module():
    workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "postgres-keys.yml"
    runs = [line.split() for line in workflow.read_text().splitlines() if line.lstrip().startswith("- run:")]
    assert any(f"tests/{Path(__file__).name}" in run and "pytest" in run for run in runs)

"""Whether a correction's SQL may be kept as the answer to its question: asked by one function when it is given, when it
is approved, and whenever a person asks (`mnemiq corrections list --check`).
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import sqlglot
from sqlglot import exp

from mnemiq.authz.grants import GrantSet, classified_levels
from mnemiq.contract import Snapshot
from mnemiq.enrichment.statistics import estimated_tables
from mnemiq.execute.runner import (
    DEFAULT_TIMEOUT_S, ExecutionError, QueryCancelledError, SourceUnavailableError, run,
)
from mnemiq.feedback.personal import may_name_a_person
from mnemiq.generate.plan_query import decide_with_snapshot
from mnemiq.sql.verdict import Approved, RefusalCode


_ASKED_OF = 3  # tables, before a source is taken not to answer
_BRIEF = {
    **dict.fromkeys((RefusalCode.UNKNOWN_TABLE, RefusalCode.UNAUTHORIZED_TABLE), "it names a table the snapshot does not hold, or not so spelled"),
    **dict.fromkeys((RefusalCode.UNKNOWN_COLUMN, RefusalCode.UNAUTHORIZED_COLUMN), "it names a column the snapshot does not hold"),
    **dict.fromkeys((RefusalCode.PARSE_ERROR, RefusalCode.NOT_A_SINGLE_STATEMENT, RefusalCode.NOT_SELECT_ONLY),
                    "it is not one SELECT"),
    RefusalCode.VALUE_GROUNDING: "it filters on a value its column does not hold",
    RefusalCode.FAN_OUT: "it totals rows a join has multiplied",
}


@dataclass(frozen=True)
class Checked:
    """A correction that passed. `sql` is the plan the check approved and `tables` what that plan reads, which are what
    a person is told, never what they typed. `personal` says it names a personal column and holds a written value, so it
    may name a person, and its question with it (`feedback.personal`).

    `gold` is the plan with the row limit the person wrote, or none, where the plan has the engine's own: an eval has to
    see that a result is longer than an answer may be (`eval.harness.run_case`)."""

    sql: str
    gold: str
    tables: list[str]
    personal: bool


@dataclass(frozen=True)
class Failed:
    """One that did not, and why, in words for the person who wrote it: no exception text of the source's. `unanswered`
    where it says nothing of the SQL: the source did not answer, or somebody stopped the statement."""

    reason: str
    unanswered: bool = False
    # The same with nothing in it of what the SQL or the data holds, for a snapshot and a run's log, which are read by
    # more than who may read the correction. None where `reason` holds none.
    brief: str | None = None


def check_correction(sql: str, snapshot: Snapshot, adapter, *, values=None,
                     timeout_s: float | None = None) -> Checked | Failed:
    """`sql` held to every check a question's own SQL is, over the whole schema, then run for at least one row. The
    person giving it is taken to read everything the snapshot holds.

    `values`, the value index the snapshot was saved with, finds a value its column does not hold: such a statement runs,
    and an aggregate over no row is still a row.

    A statement reading a table profiled from the source's statistics is planned and not run: nothing after the profile
    reads such a table's rows (`estimated_tables`)."""
    dialect = getattr(adapter, "dialect", "duckdb")
    classified = classified_levels(snapshot)
    everything = GrantSet(frozenset(column.object_id for column in snapshot.columns), pii_clearance=classified)
    verdict = decide_with_snapshot(sql, snapshot=snapshot, grants=everything, adapter=adapter, dialect=dialect,
                                   target=dialect, values=values, guard_fanout=True)
    if not isinstance(verdict, Approved):
        if missing := _not_in_the_snapshot(sql, everything.objects, dialect):
            return Failed(f"the latest snapshot holds no {' or '.join(missing)}: run `mnemiq enrich` if it is new, or "
                          "check its spelling", brief=_BRIEF[RefusalCode.UNKNOWN_TABLE])
        code = getattr(verdict, "code", None)
        return Failed(getattr(verdict, "message", None) or getattr(verdict, "reason", None) or "it was refused",
                      unanswered=code == RefusalCode.SOURCE_UNAVAILABLE,
                      brief=_BRIEF.get(code, f"it does not pass a check a question's own SQL does ({code})"))
    tables = list(verdict.tables)
    if not estimated_tables(snapshot) & set(tables):
        try:
            result = run(adapter, verdict.target_sql, timeout_s=timeout_s or DEFAULT_TIMEOUT_S)
        except ExecutionError as exc:
            return Failed(exc.message, unanswered=isinstance(exc, (SourceUnavailableError, QueryCancelledError)))
        if result.table.num_rows == 0:
            return Failed("it ran and returned no row, so nothing shows that it answers the question")
    read = {table.casefold() for table in tables}
    personal = {column.name.casefold() for column in snapshot.columns
                if column.object_id.casefold() in read and column.pii_levels() & classified}
    gold = verdict.plan_sql
    if verdict.row_cap is not None:
        written = next(one for one in sqlglot.parse(sql, read=dialect) if isinstance(one, exp.Query))
        plan = sqlglot.parse_one(gold, read=dialect)
        plan.set("limit", written.args.get("limit"))
        gold = plan.sql(dialect=dialect)
    return Checked(sql=verdict.plan_sql, gold=gold, tables=tables,
                   personal=may_name_a_person(verdict.plan_sql, dialect, personal))


_LOCK = threading.Lock()
_open, _before = 0, logging.NOTSET  # how many `unquoted` blocks are open, and what was disabled before the first


@contextmanager
def unquoted() -> Iterator[None]:
    """Nothing is logged in the block. What a source says of a statement it refuses quotes the statement, and the engine
    logs it for whoever asked; one laid by a run was asked by nobody, and the run's log is read by more than who may read
    it. What came of each is said by its `Failed`. Blocks can overlap, as the benchmark builders' threads do: the log is off
    while any is open, and as it was once none is."""
    global _open, _before
    with _LOCK:
        if not _open:
            _before = logging.root.manager.disable
            logging.disable(logging.CRITICAL)
        _open += 1
    try:
        yield
    finally:
        with _LOCK:
            _open -= 1
            if not _open:
                logging.disable(_before)


def source_answers(snapshot: Snapshot, adapter) -> bool:
    """Whether the source answers a read of one row, rows there or not, of any of the first tables it was enriched with.
    Asked once a correction has failed: an outage can read as SQL the source rejected, in words that differ by the
    source. True where every table was profiled from the source's statistics, whose rows are not read."""
    dialect = getattr(adapter, "dialect", "duckdb")
    estimated = estimated_tables(snapshot)
    tables = [one.source_object for one in snapshot.source_bindings if one.object_id not in estimated][:_ASKED_OF]
    for table in tables:
        plain = exp.select("1").from_(exp.Table(this=exp.to_identifier(table, quoted=True))).limit(1).sql(dialect=dialect)
        try:
            run(adapter, plain, timeout_s=DEFAULT_TIMEOUT_S)
            return True
        except ExecutionError:  # or the table is gone: the next one says
            continue
    return not tables


def _not_in_the_snapshot(sql: str, held: frozenset[str], dialect: str) -> list[str]:
    """The tables `sql` names that the snapshot does not hold, for a refusal whose own words tell the model it may not
    read them: everything held may be read here."""
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except sqlglot.errors.SqlglotError:
        return []
    known = {name.casefold() for name in held} | {cte.alias.casefold() for cte in tree.find_all(exp.CTE)}
    return sorted({table.name for table in tree.find_all(exp.Table) if table.name and table.name.casefold() not in known})

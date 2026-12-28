"""Whether a correction's SQL may be kept as the answer to its question: asked by one function when it is given, when it
is approved, and whenever a person asks (`mnemiq corrections list --check`).
"""

from __future__ import annotations

from dataclasses import dataclass

import sqlglot
from sqlglot import exp

from mnemiq.authz.grants import GrantSet
from mnemiq.contract import PII_LEVELS, Snapshot
from mnemiq.enrichment.statistics import estimated_tables
from mnemiq.execute.runner import DEFAULT_TIMEOUT_S, ExecutionError, run
from mnemiq.generate.plan_query import decide_with_snapshot
from mnemiq.semantic.values import SENSITIVE_PII
from mnemiq.sql.verdict import Approved

# Where a written value is a count or a position, never a value of a column.
_COUNTS = (exp.Limit, exp.Offset, exp.Fetch, exp.Order, exp.Group)


@dataclass(frozen=True)
class Checked:
    """A correction that passed. `sql` is the plan the check approved and `tables` what that plan reads, which are what
    a person is told, never what they typed. `personal` says it may compare a personal column with a value, which its
    question then likely names as well."""

    sql: str
    tables: list[str]
    personal: bool


@dataclass(frozen=True)
class Failed:
    """One that did not, and why, in words for the person who wrote it: no exception text of the source's."""

    reason: str


def check_correction(sql: str, snapshot: Snapshot, adapter, *, values=None,
                     timeout_s: float | None = None) -> Checked | Failed:
    """`sql` held to every check a question's own SQL is, over the whole schema, then run for at least one row. The
    person giving it is taken to read everything the snapshot holds.

    `values`, the value index the snapshot was saved with, finds a value its column does not hold: such a statement runs,
    and an aggregate over no row is still a row.

    A statement reading a table profiled from the source's statistics is planned and not run: nothing after the profile
    reads such a table's rows (`estimated_tables`)."""
    dialect = getattr(adapter, "dialect", "duckdb")
    everything = GrantSet(frozenset(column.object_id for column in snapshot.columns), pii_clearance=frozenset(PII_LEVELS))
    verdict = decide_with_snapshot(sql, snapshot=snapshot, grants=everything, adapter=adapter, dialect=dialect,
                                   target=dialect, values=values, guard_fanout=True)
    if not isinstance(verdict, Approved):
        if missing := _not_in_the_snapshot(sql, everything.objects, dialect):
            return Failed(f"the latest snapshot holds no {' or '.join(missing)}: run `mnemiq enrich` if it is new, or "
                          "check its spelling")
        return Failed(getattr(verdict, "message", None) or getattr(verdict, "reason", None) or "it was refused")
    tables = list(verdict.tables)
    if not estimated_tables(snapshot) & set(tables):
        try:
            result = run(adapter, verdict.target_sql, timeout_s=timeout_s or DEFAULT_TIMEOUT_S)
        except ExecutionError as exc:
            return Failed(exc.message)
        if result.table.num_rows == 0:
            return Failed("it ran and returned no row, so nothing shows that it answers the question")
    return Checked(sql=verdict.plan_sql, tables=tables,
                   personal=_may_name_a_person(verdict.plan_sql, snapshot, tables, dialect))


def _not_in_the_snapshot(sql: str, held: frozenset[str], dialect: str) -> list[str]:
    """The tables `sql` names that the snapshot does not hold, for a refusal whose own words tell the model it may not
    read them: everything held may be read here."""
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except sqlglot.errors.SqlglotError:
        return []
    known = {name.casefold() for name in held} | {cte.alias.casefold() for cte in tree.find_all(exp.CTE)}
    return sorted({table.name for table in tree.find_all(exp.Table) if table.name and table.name.casefold() not in known})


def _may_name_a_person(sql: str, snapshot: Snapshot, tables: list[str], dialect: str) -> bool:
    """Whether the plan may compare a personal column with a written value, by the column's name or one the statement
    gives what it reads from it. Where it cannot tell, it says so: the cost is a person asked to read it once more."""
    read = {table.casefold() for table in tables}
    personal = {column.name.casefold() for column in snapshot.columns
                if column.object_id.casefold() in read and column.pii_levels() & SENSITIVE_PII}
    if not personal:
        return False
    tree = sqlglot.parse_one(sql, read=dialect)
    grown = True
    while grown:  # a name given to what is read from one is personal too, through any number of derived tables
        given = {alias.alias.casefold() for alias in tree.find_all(exp.Alias) if _names(alias) & personal}
        if _names(tree) & personal:  # a column list names by position
            given |= {name.name.casefold() for listed in tree.find_all(exp.TableAlias) for name in listed.columns}
        grown = not given <= personal
        personal |= given
    return any(_meets(value, personal) for value in tree.find_all(exp.Literal))


def _meets(value: exp.Literal, personal: set[str]) -> bool:
    """Whether the first part of the statement around `value` that names a column names a personal one. What a `CASE`
    gives is not met there: it goes on to whatever the `CASE` stands in, as a derived table's value does."""
    if not any(character.isalnum() for character in value.name):
        return False  # a separator names nobody
    part, given = value, False
    while (around := part.parent) is not None:
        if isinstance(around, _COUNTS):
            return False
        given = (isinstance(around, exp.If) and part.arg_key in ("true", "false")
                 or isinstance(around, exp.Case) and (part.arg_key == "default" or given))
        if not given:
            if names := _names(around):
                return bool(names & personal)
            if not value.is_string and isinstance(around, exp.Predicate):
                return False  # a number beside no column: `count(*) > 5`
        part = around
    return False


def _names(tree: exp.Expression) -> set[str]:
    return {column.name.casefold() for column in tree.find_all(exp.Column)}

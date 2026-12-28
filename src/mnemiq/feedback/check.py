"""Whether a correction's SQL may be shown to the SQL writer: asked when it is written, when it is approved, and each time
a snapshot is made, by one function, so a correction the schema has moved away from is found whichever comes first.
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

# Where a value stands against a column: a comparison, or a clause that is true or false by a function of both.
_COMPARES = (exp.Predicate, exp.Case, exp.Where, exp.Having, exp.Qualify, exp.Join)


@dataclass(frozen=True)
class Checked:
    """A correction that passed. `sql` is the plan the check approved and `tables` what that plan reads, which are what
    is kept and shown, never what a person typed. `personal` says it compares a personal column with a value, which its
    question then likely names as well."""

    sql: str
    tables: list[str]
    personal: bool


@dataclass(frozen=True)
class Failed:
    """One that did not, and why, in words for the person who wrote it: no exception text of the source's."""

    reason: str


def check_correction(sql: str, snapshot: Snapshot, adapter, *, timeout_s: float | None = None) -> Checked | Failed:
    """`sql` held to every check a question's own SQL is, over the whole schema, then run for at least one row. The
    person writing it may read everything here; who is shown it is decided for each question (`semantic.retrieval`).

    A statement reading a table profiled from the source's statistics is planned and not run: nothing after the profile
    reads such a table's rows (`estimated_tables`)."""
    dialect = getattr(adapter, "dialect", "duckdb")
    everything = GrantSet(frozenset(column.object_id for column in snapshot.columns), pii_clearance=frozenset(PII_LEVELS))
    verdict = decide_with_snapshot(sql, snapshot=snapshot, grants=everything, adapter=adapter, dialect=dialect,
                                   target=dialect, guard_fanout=True)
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
    return Checked(sql=verdict.plan_sql, tables=tables, personal=_compares_a_personal_column(verdict.plan_sql, snapshot,
                                                                                            tables, dialect))


def _not_in_the_snapshot(sql: str, held: frozenset[str], dialect: str) -> list[str]:
    """The tables `sql` names that the snapshot does not hold, for a refusal whose own words tell the model it may not
    read them: everything held may be read here."""
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except sqlglot.errors.SqlglotError:
        return []
    known = {name.casefold() for name in held} | {cte.alias.casefold() for cte in tree.find_all(exp.CTE)}
    return sorted({table.name for table in tree.find_all(exp.Table) if table.name and table.name.casefold() not in known})


def _compares_a_personal_column(sql: str, snapshot: Snapshot, tables: list[str], dialect: str) -> bool:
    """Whether the plan compares a personal column with a written value, by the column's name or one the statement gives
    what it reads from it. Where it cannot tell, it says so: the cost is a person asked once more."""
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
    for value in tree.find_all(exp.Literal):
        where = value.find_ancestor(*_COMPARES)
        if where is not None and any(column.name.casefold() in personal and column.find_ancestor(*_COMPARES) is where
                                     for column in where.find_all(exp.Column)):
            return True
    return False


def _names(tree: exp.Expression) -> set[str]:
    return {column.name.casefold() for column in tree.find_all(exp.Column)}

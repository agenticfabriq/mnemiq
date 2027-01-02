from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pyarrow as pa


class QueryTimedOut(RuntimeError):
    """An adapter's own word that the statement ran past its time limit, raised by an adapter
    whose driver ends a bounded call with an error of its own (Oracle's call timeout, SQLite's
    interrupt). The runner reads it as the timeout, the statement's cost and the model's to
    make cheaper (M188): the bare `RuntimeError` it replaces reached the model as "The source
    rejected this query." A `RuntimeError` still, so a caller catching that keeps catching it."""


class QueryCancelled(RuntimeError):
    """An adapter's own word that the source ended the statement on a cancel the bound did not
    send: an operator's or another session's (Postgres's "canceling statement due to user request",
    Oracle's ORA-01013, which its driver never raises for its own bound). Neither an outage nor a
    timeout: the driver's classifier calls the cancel unavailable, the right reading at the proof,
    but at the run that reading would end the turn telling the caller the source did not answer
    (the review gate on M188). The runner reports it as the cancel it is, and the turn ends on it
    rather than reaching the repair loop, where a model writing the same SQL again would run the
    stopped statement a second time (Codex's second review of #179). A cancel worded in another
    language is not recognised and keeps the outage reading: it ends the turn too, and is never run
    again."""


class NoConnectionInTime(ConnectionError):
    """An adapter's own word that the call's statement was not sent within the time the call may wait: no connection to
    the source came free in it, or, through DuckDB, other calls on the source held the statement back
    (`mnemiq.adapters.duckdb._CatalogueLock`), or a table it reads was being changed or was locked there
    (`mnemiq.adapters.call_locks._Locks`), after its check may have read the source's catalogue. The statement was
    not sent, so nothing of it ran and nothing was written. One exception: a call with a time limit of its own, cut off
    at that limit after waiting at least half of it (`mnemiq.adapters.duckdb._bounded`), may have had its statement sent
    and stopped, its transaction rolled back, so nothing it wrote in the transaction is applied, though what it set off
    outside the transaction may have happened; a write given no time limit, as the runtime sends every write, is never
    answered so. A read, too, may have been sent once, given up for a change to a table it reads, and not sent again
    (`mnemiq.adapters.call_locks._Locks.read_alone`). A `ConnectionError`, which the proof seam and the runner read as the
    source not answering, never as a fault of the statement."""


class SourceNotReached(NoConnectionInTime):
    """An adapter's own word that a call's setup could not open a connection it needed to the source -- refused, the
    server's connections used up among other causes, or not answered within the connect's time limit --, or that the
    source ended one while the call waited for a table there, before its statement
    (`mnemiq.adapters.call_locks._Locks.lost`): so none of the call's statements was sent. A `NoConnectionInTime`:
    nothing ran and nothing was written."""


class SourceStoppedAnswering(ConnectionError):
    """An adapter's own word that a connection a running statement needed could not be opened -- refused, or not
    answered within the connect's time limit -- so the statement failed whole and the call's transaction was rolled
    back: nothing it wrote in the transaction is applied. Or that a table it read was rewritten on the source while it
    ran, which its answer does not show, and its transaction rolled back for that (`mnemiq.adapters.call_locks._Locks`,
    `read_whole`). Or that the source went before a read that gave way to a change was sent again (`_Locks.lost`).
    Unlike `SourceNotReached` the statement had been sent, so anything it set off outside the transaction -- a trigger's
    call out, a sequence's advance -- may have happened. A `ConnectionError`, read as the source not answering, never as
    a fault of the statement."""


class StatementRefused(Exception):
    """An adapter's own word that it refused a statement itself: it was not sent, and nothing of it ran. Of a string of
    several statements, those before it were. Its words say why, naming no value and no connection string."""


class OutsideTheSource(RuntimeError):
    """An adapter's own word that a statement needs what is outside its source and mnemiq does not read: a view a
    DuckDB file keeps, say, or another file. The words are mnemiq's and name no path, so the caller reads them as they are.
    `repairable` says whether the proof's refusal is the model's to repair (`mnemiq.sql.prove`): not where no rewriting of
    the statement mends it."""

    def __init__(self, words: str, *, repairable: bool = False) -> None:
        super().__init__(words)
        self.repairable = repairable


class TableKind(StrEnum):
    """An adapter's own word for what a table is, for a write through DuckDB's PostgreSQL scanner, which changes a row
    by its place in the one table that stores it (`TargetFacts.kind`, read by `mnemiq.sql.write_targets`)."""

    ORDINARY = "ordinary table"  # stores its rows itself, and no table inherits from it
    PARTITIONED = "partitioned"  # declaratively partitioned, a partition that is itself partitioned included
    INHERITANCE_PARENT = "inheritance parent"  # a table other tables inherit from
    FOREIGN = "foreign table"  # its rows held by another server
    TRIGGER_VIEW = "view with an insert trigger"  # a view an INSTEAD OF INSERT trigger takes rows for
    VIEW = "view"  # any other view, or a materialized view


# The kinds in the order of what a write to them is refused: each is refused every write the kinds before it are
# (`mnemiq.sql.write_targets.REFUSED`, held to this order by a test). Where a name could be any of several relations,
# the latest of their kinds stands.
STRICTNESS = (TableKind.ORDINARY, TableKind.PARTITIONED, TableKind.INHERITANCE_PARENT, TableKind.FOREIGN,
              TableKind.TRIGGER_VIEW, TableKind.VIEW)


@dataclass(frozen=True)
class TargetFacts:
    """An adapter's own word for a table a write through DuckDB's PostgreSQL scanner names (`target_facts`): its `kind`;
    whether it has an INSERT rule (`insert_rule`), which the COPY the scanner adds rows by does not apply, or an UPDATE
    rule (`update_rule`), which PostgreSQL refuses an upsert on; and whether the name matched more than one
    relation, differing only in the case of ASCII letters (`several`), the kind then the strictest of theirs and a
    rule any of theirs."""

    kind: TableKind
    insert_rule: bool = False
    update_rule: bool = False
    several: bool = False


class SourceAdapter(Protocol):
    # The SQL dialect this adapter actually executes. The engine transpiles its plan
    # (written in duckdb) to this before running -- so a SQLite source receives SQLite,
    # not un-transpiled DuckDB (which fails on YEAR/LISTAGG/etc.).
    dialect: str

    def introspect(self) -> list[str]: ...

    def list_columns(self) -> list[tuple[str, str, str]]: ...

    def foreign_keys(self) -> list[tuple[str, str, str, str, str]]: ...

    # (view_name, definition_sql, definition_dialect). The dialect is the SOURCE's, not this
    # adapter's execution dialect -- a DuckDB adapter attached to Postgres fetches Postgres SQL.
    def view_definitions(self) -> list[tuple[str, str, str]]: ...

    # Names this source defines ITSELF, lowercase, builtins excluded. Optional: an adapter that
    # cannot answer omits it, and the caller records "never asked" rather than an empty answer.
    # A failure RAISES, for the reason `view_definitions` does -- swallowing it turns "could not
    # look" into "there are none", which is the distinction FunctionInventory exists to keep.
    def user_functions(self) -> list[str]: ...

    # The other half of the same catalogue: names this source considers its OWN builtins.
    # Declared beside `user_functions` because the two are one question -- their INTERSECTION
    # is what the decider needs, since a call can be reached under a name the query never
    # spells only if that name is a builtin. Declaring it cannot ENFORCE the pairing, and the
    # objection recorded under the flag below applies here too: no adapter but DuckDB's has
    # either method. It is here to be read, not to bind, and what it says is what omitting it
    # costs -- every source holding one macro refuses every query against it. Reached through
    # `hasattr` at the call site. A failure RAISES, and raising is told apart from absence.
    def builtin_functions(self) -> list[str]: ...

    # The subset of `user_functions()` an unqualified call can reach -- on this source's search
    # path. Read through `hasattr`; omitting it means every name counts as reachable, which is
    # conservative and expensive: one macro in one unused schema then condemns the whole source.
    # `user_functions()` stays the FULL list, because a query may qualify and the bare name read
    # off the rendered statement is what catches that. A failure RAISES.
    def reachable_user_functions(self) -> list[str]: ...

    # (table, column, stored expression) for every VIRTUAL column -- one whose expression runs
    # on read, so the statement never names the call. Read through `hasattr`; an adapter that
    # omits it reports nothing and the decider learns nothing, which is where every adapter
    # shipped. The EXPRESSION comes back rather than a verdict: whether it is opaque depends on
    # this source's function inventory, and that judgement belongs in the decider. A failure
    # RAISES, and `opaque_columns` turns that into None -- asked and could not answer -- which
    # the guard REFUSES on. It read a raise as "none exist" for one commit, on the argument that
    # `check_access` still stands over the same column; that is backwards, since `check_access`
    # passes a column the snapshot lists and that is the whole reason the guard exists. Measured
    # on that version: with the method raising, `SELECT leaked FROM vc_t` was approved.
    # DuckDB needs none: a generated column whose expression
    # holds a subquery is refused at bind time, so a macro reachable there cannot read a table.
    def virtual_columns(self) -> list[tuple[str, str, str]]: ...

    # The source's own code a statement runs without naming it, each described in words: on PostgreSQL an operator on
    # the search path, a cast, a domain's check, a type or an operator family that this engine does not trust
    # (`mnemiq.adapters.pg_functions`). Read through `hasattr`, in the call that reads `user_functions`; an adapter
    # that omits it reports none, and any it reports refuses every statement against the source
    # (`FunctionInventory.unnamed_code`). A failure RAISES.
    def unnamed_user_code(self) -> list[str]: ...

    # On PostgreSQL: None where the source runs release 14 or later, whose catalogue holds every column the function
    # inventory reads; else the release it runs, in words. Read through `hasattr`, first, before `user_functions`; a
    # source on an earlier release is refused saying the release it needs (`FunctionInventory.unsupported_release`), and
    # an adapter that omits it is never asked. A failure RAISES.
    def unsupported_release(self) -> str | None: ...

    # What each of the tables named is for a write this adapter sends through DuckDB's PostgreSQL
    # scanner (`TargetFacts`); a table the source does not report is absent. Read through `getattr`
    # by `mnemiq.sql.write_targets`, and only an adapter writing through that scanner has it: one
    # that omits it is asked nothing, since its writes reach the source as written. A failure
    # RAISES, and the write is refused.
    def target_facts(self, tables: Sequence[str]) -> dict[str, TargetFacts]: ...

    # Whether `user_functions()` also answers for a VIEW BODY on this source. Read through
    # `getattr(adapter, ..., False)`, so an adapter that says nothing is taken not to cover them
    # -- forgetting yields the conservative answer. Deliberately NOT declared as a member here:
    # most adapters omit it, and a required member they do not have would make none of them
    # structurally match this Protocol.

    def execute(self, sql: str, timeout_s: float | None = None) -> list[tuple]: ...

    def execute_arrow(self, sql: str, timeout_s: float | None = None) -> pa.Table: ...

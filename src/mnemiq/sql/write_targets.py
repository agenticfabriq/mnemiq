"""A write through DuckDB's PostgreSQL scanner to a table it would not change as the write names, refused.

The scanner changes a row of an attached PostgreSQL table by its `ctid`, the row's place in the one table that stores
it. For an UPDATE it reads the rows the write picks, each with its ctid, then sends PostgreSQL `UPDATE <table> SET ...
FROM <those rows> WHERE <table>.ctid = <a row's ctid>`; for a DELETE, `DELETE FROM <table> WHERE ctid IN (...)`. An
upsert finds the rows holding its keys by a scan of the table; one that updates (ON CONFLICT ... DO UPDATE, INSERT OR
REPLACE) updates them by ctid the same way. Every row a write adds, a plain INSERT's or an upsert's, is sent by COPY.
Each statement names the table the write names, and PostgreSQL applies one naming a partitioned table to every
partition, and one naming a table other tables inherit from to every child as well, where the same ctid names a row in
each. Measured on DuckDB 1.5.4 (its postgres_scanner 8f813f9) and PostgreSQL 16: `UPDATE claim SET amount = amount +
1000 WHERE id = 2`, `claim` partitioned by range, changed row 2 and the row the other partition stores at the same
place, setting both to row 2's new amount, and DuckDB reported one row changed; the DELETE deleted both, and an upsert
updating row 2 updated both. So did each on a table partitioned by list, a sub-partitioned table, a partition that is
itself partitioned, and an inheritance parent with a child.

An upsert's scan reads every partition or child, as a read of the table does. On a partitioned table the keys it finds
are those PostgreSQL's unique key on the table holds, which spans every partition: measured, an upsert that only skips a
row whose key is held (ON CONFLICT ... DO NOTHING, INSERT OR IGNORE) skipped a held key, and added a new key's row to
its partition, as PostgreSQL's own did. A table other tables inherit from keys only its own rows, so there the scan
finds keys PostgreSQL does not: measured, an INSERT of key 4 ON CONFLICT (id) DO NOTHING into such a table added
nothing, where PostgreSQL adds the row, 4 being a child's.

COPY applies no rule. Measured through both paths: a plain INSERT into an inheritance parent whose INSERT rules route
rows to its children kept the rows in the parent, one into a table whose INSERT rule does nothing instead added them,
and one into a table whose INSERT rule also writes an audit table wrote no audit row. PostgreSQL refuses every upsert
on a table with an UPDATE rule, a disabled one too, and on one with an enabled INSERT rule that also writes another
table; where an INSERT rule does nothing instead it refuses no upsert: with no condition on the rule the upsert does
nothing, and with one the upsert runs for the rows outside the condition (measured, each). Through the scanner an
upsert that updates updated the row its key holds, and one with a new key added its row, on a table whose INSERT rule
does nothing instead, on one whose INSERT rule also writes another table and on one whose UPDATE rule does (measured):
rows PostgreSQL changes none of. An UPDATE or a DELETE is sent as a statement of its own, which PostgreSQL applies the
table's rules to: measured correct for rules whose action names the row's NEW or OLD values, for an UPDATE rule that
redirects the update to another table or does nothing instead, and for a DELETE rule that turns the delete into an
UPDATE.

A view has no ctid of its own, and COPY reaches a view only through an INSTEAD OF INSERT trigger. Measured through both
paths: a view that shows none of its table's ctid, and a materialized view, take no write at all (an UPDATE or DELETE
fails as `column "ctid" does not exist`, a plain INSERT as `cannot copy to view`); a view that shows its table's ctid
as a column is written by it, and over a partitioned table its UPDATE and DELETE changed the rows of both partitions,
as above, where over a plain table only the row named; a view an INSTEAD OF INSERT trigger takes rows for took a plain
INSERT as PostgreSQL takes the INSERT. A foreign table's ctid is the one its own server reports for the table behind
it: through postgres_fdw, an UPDATE or DELETE of one over a partitioned table changed the row of each remote partition
at the same place, over a plain table only the row named, and a plain INSERT added what PostgreSQL adds. Whether a
view or foreign table is over a partitioned table is not read here, so it is refused either way.

So, for a write through the scanner (the adapter's `target_facts` says which table each is, and its rules), `REFUSED`
gives the writes refused on each kind, and `RULED` those refused on a table with an INSERT or an UPDATE rule. A plain
INSERT, of VALUES or of a query, into a partitioned table or one others inherit from, with no INSERT rule, is approved:
the scanner sends its rows by COPY to the table named, and PostgreSQL routes each to its partition, or keeps it in the
parent, as it does an INSERT of its own (measured). A write to a partition holding rows of its own, named directly, to
a child table no table inherits from, or to any ordinary table changes no row a sibling stores at the same place
(measured) and is approved, but where it is a foreign table, which takes only a plain INSERT, or a rule refuses it; so
is a write that only reads a table of any kind, and reads are unchanged. Every write asks the source, once per
decision, after every check of the statement itself and before its proof (`decide_write`).

An adapter that does not write through the scanner has no `target_facts` and is asked nothing: PostgreSQL's own driver
(`PostgresAdapter`) sends a write to PostgreSQL, which picks its rows itself.
"""

from __future__ import annotations

import logging
from enum import Enum
from typing import Any

from sqlglot import exp

from mnemiq.adapters.base import TableKind, TargetFacts
from mnemiq.sql.prove import source_did_not_answer
from mnemiq.sql.rls import adds_rows_only, insert_parts_beyond_adding
from mnemiq.sql.verdict import Refusal, RefusalCode

logger = logging.getLogger(__name__)


class Write(Enum):
    """How a write meets the rows of its table."""

    CHANGES = "changes"  # an UPDATE or a DELETE: rows picked by the scanner, changed by ctid
    UPSERT = "upsert"  # an upsert that updates: rows a key holds changed by ctid, the rest added by COPY
    SKIPS = "skips"  # an upsert that only skips a row whose key is held: keys found by a scan, the rest added by COPY
    ADDS = "adds"  # a plain INSERT: its rows sent by COPY to the table named


# The writes refused on each kind of table, read with `adapters.base.STRICTNESS`: each kind there is refused every
# write the kinds before it are.
REFUSED: dict[TableKind, frozenset[Write]] = {
    TableKind.ORDINARY: frozenset(),
    TableKind.PARTITIONED: frozenset({Write.CHANGES, Write.UPSERT}),
    TableKind.INHERITANCE_PARENT: frozenset({Write.CHANGES, Write.UPSERT, Write.SKIPS}),
    TableKind.FOREIGN: frozenset({Write.CHANGES, Write.UPSERT, Write.SKIPS}),
    TableKind.TRIGGER_VIEW: frozenset({Write.CHANGES, Write.UPSERT, Write.SKIPS}),
    TableKind.VIEW: frozenset({Write.CHANGES, Write.UPSERT, Write.SKIPS, Write.ADDS}),
}

# The writes refused on a table with a rule of each event, whatever its kind: with an INSERT rule, every write that adds
# rows, since the COPY that adds them does not apply the rule; with an UPDATE rule, every upsert, which PostgreSQL
# refuses on such a table, as it does on one with an enabled INSERT rule that also writes another table.
RULED: dict[str, frozenset[Write]] = {
    "insert": frozenset({Write.ADDS, Write.SKIPS, Write.UPSERT}),
    "update": frozenset({Write.SKIPS, Write.UPSERT}),
}

# What a write each kind refuses does, in the refusal's words.
_WHY = {
    TableKind.PARTITIONED: ("is a PostgreSQL table with partitions, and this deployment writes it through DuckDB, "
                            "which changes a row of it by the row's place in its partition, a place every partition "
                            "has: an UPDATE, a DELETE or an upsert that updates can change rows of other partitions "
                            "too. Write the partition that holds the rows, where you may."),
    TableKind.INHERITANCE_PARENT: ("is a PostgreSQL table other tables inherit from, and this deployment writes it "
                                   "through DuckDB, which changes a row of it by the row's place in its table, a place "
                                   "every child table has, and finds a key among the children's rows too: an UPDATE, "
                                   "a DELETE or an upsert (ON CONFLICT, INSERT OR REPLACE, INSERT OR IGNORE) can "
                                   "change or skip other rows than it names. Write the child table that holds the "
                                   "rows, where you may."),
    TableKind.FOREIGN: ("is a PostgreSQL foreign table, and this deployment writes it through DuckDB, which changes a "
                        "row of it by the place its own server reports for the row, a place every partition or child "
                        "of the table behind it has: an UPDATE, a DELETE or an upsert (ON CONFLICT, INSERT OR "
                        "REPLACE, INSERT OR IGNORE) may change other rows than it names. Write the table behind it on "
                        "its own server."),
    TableKind.TRIGGER_VIEW: ("is a PostgreSQL view, and this deployment writes it through DuckDB, which changes a row "
                             "by its place in the table storing it, a place a view does not have: an UPDATE, a DELETE "
                             "or an upsert of a view fails at the source or, where the view shows that place, may "
                             "change the rows of every partition or child under it at the same place. Write the table "
                             "under the view, where you may."),
    TableKind.VIEW: ("is a PostgreSQL view, and this deployment writes it through DuckDB, which changes a row by its "
                     "place in the table storing it, a place a view does not have, and adds rows by COPY, which a "
                     "view takes only through an INSTEAD OF INSERT trigger: a write to it fails at the source or, "
                     "where the view shows that place, may change the rows of every partition or child under it at "
                     "the same place. Write the table under the view, where you may."),
}
_WHY_RULED = {
    "insert": ("has an INSERT rule, and this deployment writes it through DuckDB, which adds rows by COPY, and COPY "
               "applies no rule: an INSERT, an upsert or a MERGE can add other rows than PostgreSQL's own INSERT adds. "
               "An UPDATE or a DELETE that its table's kind allows is accepted."),
    "update": ("has an UPDATE rule, and PostgreSQL refuses an upsert or a MERGE on such a table, where through DuckDB one "
               "would run: an upsert (ON CONFLICT, INSERT OR REPLACE, INSERT OR IGNORE) or a MERGE is refused. An UPDATE, "
               "a DELETE or a plain INSERT that its table's kind allows is accepted."),
}


def how_it_meets_rows(ast: exp.Expression) -> Write:
    """`Write.CHANGES` for an UPDATE or a DELETE; `Write.UPSERT` for a MERGE, which the deciders approve none of; for an
    INSERT, `Write.ADDS` where it only adds rows, `Write.SKIPS` where it is an upsert that only skips, and
    `Write.UPSERT` otherwise. Read as an allow-list, so an INSERT holding a part this does not know reads as an upsert
    that updates."""
    if isinstance(ast, exp.Merge):
        return Write.UPSERT
    if not isinstance(ast, exp.Insert):
        return Write.CHANGES  # an UPDATE or a DELETE: `check_write_shape` approves no other root
    if adds_rows_only(ast):
        return Write.ADDS
    return Write.SKIPS if _skips_only(ast) else Write.UPSERT


def _skips_only(ast: exp.Insert) -> bool:
    """Whether INSERT `ast` adds rows and skips one whose key is held, and does nothing else: ON CONFLICT ... DO NOTHING
    (whose action is its own: DO UPDATE's is another, and so is ON DUPLICATE KEY UPDATE's) or INSERT OR IGNORE, with
    no hint, which may do anything, and no other part beyond a plain INSERT's."""
    if ast.find(exp.Hint) is not None:
        return False
    parts = insert_parts_beyond_adding(ast)
    if set(parts) == {"conflict"}:
        conflict = parts["conflict"]
        action = conflict.args.get("action") if isinstance(conflict, exp.OnConflict) else None
        return isinstance(action, exp.Var) and action.name.upper() == "DO NOTHING"
    if set(parts) == {"alternative"}:
        return str(parts["alternative"]).upper() == "IGNORE"
    return False


def _rules_of(facts: TargetFacts) -> list[str]:
    return [event for event, held in (("insert", facts.insert_rule), ("update", facts.update_rule)) if held]


def check_write_target(ast: exp.Expression, target: str, adapter: Any) -> Refusal | None:
    """Refuse write `ast` to `target` (its table, keyed as the grant keys it) where the adapter writes it through
    DuckDB's PostgreSQL scanner and the source says it is a kind of table `REFUSED` refuses that write on, or has a
    rule `RULED` refuses it for; where the source cannot say, refuse too. None where the adapter has no
    `target_facts`, and where neither refuses the write."""
    meets = how_it_meets_rows(ast)
    ask = getattr(adapter, "target_facts", None)
    if ask is None:
        return None
    try:
        facts = ask([target]).get(target)
    except Exception as exc:  # noqa: BLE001 -- any failure: the write is refused, never sent unread
        if source_did_not_answer(adapter, exc):
            logger.warning("The source could not be asked what kind of table a write changes is: %s", exc)
            return Refusal(
                code=RefusalCode.SOURCE_UNAVAILABLE,
                message=(f"The source could not be asked what kind of table {target!r} is, which this write needs to "
                         "know: it did not answer. That is not about the write. Try again, and tell the operator if "
                         "it persists; the server log has the source's error."),
                subject=target, source_detail=str(exc))
        logger.warning("What kind of table %r is could not be read; the write is refused: %s", target, exc)
        return _cannot_tell(target)
    if not isinstance(facts, TargetFacts) or facts.kind not in REFUSED:
        logger.warning("The source reported nothing it can be read as for table %r (%r); the write is refused.",
                       target, facts)
        return _cannot_tell(target)
    if meets in REFUSED[facts.kind]:
        why = _WHY[facts.kind]
    else:
        why = next((_WHY_RULED[event] for event in _rules_of(facts) if meets in RULED[event]), None)
        if why is None:
            return None
    if facts.several:
        # The name matched relations differing only in the case of ASCII letters, and the answer is the strictest
        # of theirs: it says nothing about the table the writer named, and names no relation the writer may hold no
        # grant on.
        return Refusal(
            code=RefusalCode.WRITE_TARGET_UNSUPPORTED,
            message=(f"A relation DuckDB could bind {target!r} to is one this deployment does not write through DuckDB "
                     "as this write names it (a PostgreSQL table with partitions or child tables, a foreign table, a "
                     "view, or a table with a rule), so this write is refused. This is a limit of this deployment, "
                     "not of your grants."),
            subject=target)
    return Refusal(code=RefusalCode.WRITE_TARGET_UNSUPPORTED,
                   message=(f"{target!r} {why} So this write is refused. This is a limit of this deployment, not of "
                            "your grants."),
                   subject=target)


def _cannot_tell(target: str) -> Refusal:
    return Refusal(
        code=RefusalCode.WRITE_TARGET_UNSUPPORTED,
        message=(f"This deployment could not read from the source what kind of table {target!r} is, and through "
                 "DuckDB a write to a PostgreSQL table with partitions or child tables, a view, a foreign table or a "
                 "table with a rule can change other rows than it names, so the write is refused. Try again, and tell "
                 "the operator if it persists; the server log says why."),
        subject=target)

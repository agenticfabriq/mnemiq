from __future__ import annotations

from sqlglot import exp

from mnemiq.sql.authz_guard import oracle_bound, table_held
from mnemiq.sql.identifiers import reference_name
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.qualify import names_one_object, object_key
from mnemiq.sql.scope import (base_tables, bound_tables, candidate_tables, column_tables, insert_columns, insert_target,
                              insert_clause_columns, known_columns)
from mnemiq.sql.verdict import Refusal, RefusalCode


def _is_bare_projection(column: exp.Column) -> bool:
    """A masked column is safe only as a top-level SELECT item (optionally aliased)."""
    parent = column.parent
    if isinstance(parent, exp.Select) and column in parent.expressions:
        return True
    return (
        isinstance(parent, exp.Alias)
        and isinstance(parent.parent, exp.Select)
        and parent in parent.parent.expressions
    )


def check_cls(ast: exp.Expression, policy: AccessPolicy,
              dialect: str | None = None,
              columns: dict[str, set[str]] | None = None) -> Refusal | None:
    """Refuse a query that reads a denied column, or uses a masked column anywhere but a bare
    projection (masking a filtered/aggregated column would silently change the answer).

    `columns` is the schema a derived table's star is read through (M181): the grant's and the
    policy's columns together, from `known_columns`, so `SELECT d.secret FROM (SELECT * FROM
    claim) d` is claim's denied secret and a table the policy does not list cannot take the name
    first (the review gate's case, a star over `wide JOIN claim`); without it, the policy's.

    On Oracle (`dialect`, the engine that runs it) the policy is asked about the column Oracle
    reads, never about a spelling: a name Oracle binds to a column of a base table
    (`authz_guard.oracle_bound`) by that table and the column's stored name, as well as every table
    the shared binding reads it from; any other name, and a join key, by the stored name Oracle looks
    it up by (`identifiers.reference_name`), so a name spelled with a letter Oracle folds onto
    another (`ſſN` for SSN) is the column it reads.
    """
    if not policy.denied and not policy.masked:
        return None
    # resolve columns against every base table the query references (not just visible ones)
    tables = base_tables(ast, dialect)
    referenced = {object_key(t) for t in tables}
    named: set[int] = set()  # columns bound to a CTE's or derived table's own named projection
    schema = columns if columns is not None else known_columns(None, policy)
    resolved = column_tables(ast, dialect, schema, named=named)
    bound = oracle_bound(ast, schema) if (dialect or "").lower() == "oracle" else {}

    # A JOIN KEY is not an `exp.Column`, and it reads the column all the same. Measured with
    # `denied={("claim","ssn")}`: `ON c.ssn = p.ssn` was refused and both `USING (ssn)` and
    # `NATURAL JOIN person` were APPROVED -- a denied column used as a join key, and a masked one
    # filtered through one, where whether rows match leaks the value a row at a time. The same
    # hole `check_opaque_columns` was written around; found there and then looked for here.
    for join in ast.find_all(exp.Join):
        for key in join.args.get("using") or ():
            spelled = key.name if hasattr(key, "name") else str(key)
            name = reference_name(key, dialect) if hasattr(key, "name") else spelled
            # DENY across every candidate table before MASK, the order the column loop below
            # uses. Asking both per table inside one loop made the verdict depend on set
            # iteration order: with one table masking `ssn` and another denying it, the same
            # query returned the repairable `masked_column_in_predicate` in some processes and
            # the unrepairable `unauthorized_column` in others.
            if any(policy.denies(table, name) for table in referenced):
                return Refusal(
                    code=RefusalCode.UNAUTHORIZED_COLUMN,
                    message=f"You may not read the column {spelled!r}.",
                    subject=spelled,
                )
            if any(policy.masks(table, name) for table in referenced):
                return Refusal(
                    code=RefusalCode.MASKED_COLUMN_IN_PREDICATE,
                    message=(
                        f"{spelled!r} is masked for you; joining on it is a filter, so it may "
                        "only be selected."
                    ),
                    subject=spelled,
                )
        if (join.args.get("method") or "").upper() == "NATURAL":
            # It names no column: the keys are whatever the tables share, so any denied or
            # masked column on a referenced table could be one. The repair is an explicit ON.
            for table in sorted(referenced):
                for owner, name in sorted(policy.denied | policy.masked):
                    if owner == table:
                        return Refusal(
                            code=RefusalCode.UNAUTHORIZED_COLUMN,
                            message=(
                                "A NATURAL join reads whatever columns these tables share, and "
                                f"{table!r} has one this identity may not read that way. Join "
                                "with an explicit ON or USING naming the columns."
                            ),
                            subject=table,
                        )

    for column in ast.find_all(exp.Column):
        # Each table the shared binding may read it from, by the name it is looked up by; on Oracle, for a name Oracle
        # binds to a base table's column, that column by its stored name and the table the shared binding bound it to
        # (`bound_tables`): where the two readings differ, both are asked.
        spelled, binding = column.name, bound.get(id(column))
        name = reference_name(column.this, dialect)
        if binding is not None and binding.kind == "column":
            asked = [(table, name) for table in bound_tables(column, resolved, referenced, named)]
            asked.append((binding.table, binding.column))
        else:
            asked = [(table, name) for table in candidate_tables(column, resolved, referenced, named)]
        if any(policy.denies(t, n) for t, n in asked):
            return Refusal(
                code=RefusalCode.UNAUTHORIZED_COLUMN,
                message=f"You may not read the column {spelled!r}.",
                subject=spelled,
            )
        if any(policy.masks(t, n) for t, n in asked) and not _is_bare_projection(column):
            if isinstance(column.parent, exp.Dot):
                # A field of it (M165): the mask replaces the whole value, so no field of the
                # value the caller may not see is readable either.
                message = (f"{spelled!r} is masked for you, so its fields cannot be read either. "
                           "Leave them out.")
            else:
                message = (f"{spelled!r} is masked for you; it may only be selected, not used in a "
                           "filter, join, grouping, ordering, or aggregate.")
            return Refusal(code=RefusalCode.MASKED_COLUMN_IN_PREDICATE, message=message,
                           subject=spelled)
    return None


def check_written_cls(ast: exp.Expression, policy: AccessPolicy, dialect: str | None = None,
                      columns: dict[str, set[str]] | None = None, *,
                      visible=None, registry: dict[str, str] | None = None) -> Refusal | None:
    """`check_cls` of each column an INSERT writes, which names no `exp.Column` (`scope.insert_columns`), and of each
    column its own clauses read of the target (its conflict target, its update, its RETURNING:
    `scope.insert_clause_columns`, bound with `columns`; one bound to no column of the target is refused by the grant's
    check, `authz_guard.check_written_columns`), which `check_cls` reads against the tables the statement reads and a
    plain INSERT's target is not one: held to the deny and the mask as an UPDATE's SET target is, and
    refused in its words, a write being refused a masked column as a denied one (`decide_write._write_cls`). The policy
    is asked about the name as `check_cls` asks it (`reference_name`: on Oracle the stored name Oracle looks it up by),
    and folds its case wider than any engine, so on PostgreSQL an unquoted `Ssn`, which is ssn, is held to ssn's deny.
    An INSERT that writes every column of its table (no list) is refused where the policy denies or masks any column of
    it, in words that name the table, as a NATURAL join over it is. A target the grant (`visible`, where given) does
    not hold as the engine reads its name (`authz_guard.table_held`) is left to the checks of the table, which say
    nothing of its columns."""
    if not policy.denied and not policy.masked:
        return None
    target = insert_target(ast)
    if target is None or (visible is not None and not table_held(target, visible, dialect, registry)):
        return None
    table = object_key(target)
    names = insert_columns(ast)
    if names is None and any(names_one_object(table, [owner]) for owner, _ in policy.denied | policy.masked):
        return Refusal(
            code=RefusalCode.UNAUTHORIZED_COLUMN,
            message=(f"Unless an INSERT lists each column it writes, it writes every column of {table!r}, and "
                     f"{table!r} has one you may not write. List the columns it writes."),
            subject=table,
        )
    schema = columns if columns is not None else known_columns(visible, policy)
    clauses = insert_clause_columns(ast, dialect, schema)
    held = policy.held_columns(table)  # once: each written name is then one lookup, not a pass over the policy
    for name in [*(names or ()), *(column.this for column, bound in clauses if bound)]:
        spelled, asked = name.name, reference_name(name, dialect)
        if asked.lower() in held:
            return Refusal(
                code=RefusalCode.UNAUTHORIZED_COLUMN,
                message=f"You may not read the column {spelled!r}.",
                subject=spelled,
            )
    return None

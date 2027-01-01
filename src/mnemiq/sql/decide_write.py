from __future__ import annotations

import logging

import sqlglot
from sqlglot import exp

from mnemiq.sql.as_sent import (SourceFacts, as_rendered, bound_reads, not_read_back, outside_the_rewrite, read_back,
                                reader_for, sent_as_decided, written_elsewhere)
from mnemiq.sql.deadline import bounded
from mnemiq.authz.grants import GrantSet
from mnemiq.contract import ViewDefinition
from mnemiq.sql.authz_guard import (
    check_access,
    check_opaque_columns,
    check_tables,
    check_unmodelled_calls,
    check_unmodelled_source,
    check_written_columns,
    not_read_as_written,
    table_held,
    written_columns_unread,
    not_read_back_by_oracle,
    renamed_for_oracle,
    unsent_calls,
)
from mnemiq.sql.functions import (
    UnreadableCalls,
    called_in,
    called_names,
    inventory_from,
    opaque_columns,
)
from mnemiq.sql.cls import check_cls, check_written_cls
from mnemiq.sql.date_trunc import oracle_truncations
from mnemiq.sql.dotted import settle
from mnemiq.sql.guard import (LiveColumnsUnavailable, a_table_clause_not_literal, bound_by_position,
                               lacked_by_the_engine, live_columns_for_bare_words, live_written_columns,
                               misgrouped_set_chain, niladic_names, qualify_bound, unnamed_read)
from mnemiq.sql.identifiers import read_names_as_the_server
from mnemiq.sql.lambdas import check_lambdas, check_rendered, check_words
from mnemiq.sql.marks import RefusedText, parse, parse_one, refusal_for
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.prove import prove_governed, source_did_not_answer
from mnemiq.sql.qualify import expand_tables, object_key
from mnemiq.sql.reading import as_duckdb_reads, dotted_map_keys, rendered_for, unprintable
from mnemiq.sql.scope import (KnownColumns, base_tables, check_policy_target, fields_as_members, insert_columns,
                              insert_target, known_columns)
from mnemiq.sql.rls import (apply_row_filters_to_write, as_written, check_filter_targets,
                            check_filtered_insert, unplaceable_policy, with_filters_held)
from mnemiq.sql.verdict import ApprovedWrite, Refusal, RefusalCode
from mnemiq.sql.views import check_views
from mnemiq.sql.write_targets import check_write_target

logger = logging.getLogger(__name__)

_WRITE_ROOTS = (exp.Insert, exp.Update, exp.Delete)


def _has_unscoped_with(ast: exp.Expression) -> bool:
    """Is a WITH attached directly to the write root, rather than inside the query it wraps?

    Asked STRUCTURALLY -- "is any direct child a `With` node" -- and deliberately not by looking
    up an arg by name. The first version read `ast.args["with_"]`, which is this sqlglot's
    spelling; `pyproject.toml` declares `sqlglot>=25` and 25.34.1 spells the same arg `with`, so
    a name-keyed lookup silently returns None across most of the supported range and the floor
    never fires. A guard that finds nothing approves everything.

    This repo has already paid for that lesson once: `views.py` records a whitelist that read
    `args["from"]` where that sqlglot said `from_`, enumerated no sources, and therefore approved
    every shape. Node TYPES are stable across versions in a way arg NAMES are not.

    The CTE spelled inside the statement (`INSERT INTO t (cols) WITH x AS (...) SELECT ...`)
    lives under the projection, not under the root, so it is correctly not matched here: it is
    inside the scope `build_scope` roots at, and every guard already sees it.
    """
    for value in ast.args.values():
        if isinstance(value, exp.With):
            return True
        if isinstance(value, list) and any(isinstance(v, exp.With) for v in value):
            return True
    return False


# A query a leading WITH can move into. A Subquery is only the parentheses around one, so the
# Select or set operation inside it is the node whose names the CTEs bind.
_QUERIES = (exp.Select, exp.SetOperation)


def _own_with(node: exp.Expression) -> tuple[str, exp.With] | None:
    """The WITH attached directly to `node` and the arg holding it, found by node TYPE (see
    `_has_unscoped_with` for why never by arg name). The key comes back so the WITH can be
    re-parked under the same spelling, which every root in one sqlglot version shares."""
    for key, value in node.args.items():
        if isinstance(value, exp.With):
            return key, value
    return None


def _inside(node: exp.Expression, ancestor: exp.Expression) -> bool:
    while node is not None:
        if node is ancestor:
            return True
        node = node.parent
    return False


def _statement_queries(ast: exp.Expression, skip: exp.Expression) -> list[exp.Expression]:
    """The queries directly under a write: each Select or set operation with no other query
    between it and the root -- an INSERT's source, a WHERE or SET subquery, a derived table.
    Nothing inside `skip` (the leading WITH itself) counts."""
    out: list[exp.Expression] = []

    def visit(node: exp.Expression) -> None:
        for child in node.iter_expressions():
            if child is skip:
                continue
            if isinstance(child, _QUERIES):
                out.append(child)
            else:
                visit(child)

    visit(ast)
    return out


def _lower_leading_with(ast: exp.Expression) -> exp.Expression | None:
    """Move an INSERT's leading WITH into the INSERT's source query, or None to refuse.

    M30's remainder. `build_scope` roots at the query a write runs, so CTEs parked on the write
    root are read by no guard (see the UNSCOPED_CTE comment in `check_write_shape`). The same CTEs
    spelled inside that query are read by every guard. So this moves the WITH there, and the
    statement every guard checks is then the statement that runs -- one implementation of the
    scope rules, not a second one taught to look in the root's WITH (M7's lesson).

    Moved only where the move cannot change what the statement means, which is an INSERT's
    source query and nowhere else. That query has no outer scope, so a CTE body moved into it
    binds exactly the names it bound before. A subquery of an UPDATE or DELETE does have one:
    the target row. Measured on DuckDB 1.5.4, a body reading `scratch.amount`, or an unqualified
    `amount` its own tables lack, fails with the WITH leading ("Referenced table/column not
    found") and RUNS once moved, correlated to the row being updated -- and a body correlated
    that way is evaluated per row, not once. Telling those apart needs the schema and the
    engine's binding rules, so a leading WITH on an UPDATE or DELETE stays refused. Also refused:

      * a CTE body that is not a query (`WITH d AS (DELETE ... RETURNING ...)`): no read to
        govern it as.
      * a CTE name used outside the source query -- including the INSERT target itself, which
        DuckDB binds to the table but which this does not assume of every engine.
      * CTEs used by any query besides the source (an ON CONFLICT subquery, a VALUES scalar):
        the move would leave that use bound to a table, or need a copy evaluated once per copy.
      * a source query with its own WITH: merging two lists changes which name a body binds,
        and that is the forward-reference ground M150 found engines disagree on.

    A name is matched case-insensitively and with no schema qualifier. That over-matches a
    quoted identifier, and over-matching only refuses more or moves the WITH somewhere it is
    shadowed and inert. Under-matching is the unsafe direction: a reference the move missed would
    read the table instead of the CTE.
    """
    if not isinstance(ast, exp.Insert):
        return None
    found = _own_with(ast)
    if found is None:
        return None  # a WITH in a list arg, which no supported sqlglot builds
    key, leading = found
    ctes = leading.expressions
    if not ctes or not all(isinstance(cte.this, exp.Query) for cte in ctes):
        return None
    names = {cte.alias.casefold() for cte in ctes}

    def names_a_cte(table: exp.Table) -> bool:
        return (not table.args.get("db") and not table.args.get("catalog")
                and table.name.casefold() in names)

    queries = _statement_queries(ast, leading)
    users = [q for q in queries if any(names_a_cte(t) for t in q.find_all(exp.Table))]
    outside = [t for t in ast.find_all(exp.Table)
               if names_a_cte(t) and not _inside(t, leading)
               and not any(_inside(t, q) for q in queries)]
    source = ast.expression
    while isinstance(source, (exp.Subquery, exp.Paren)):  # INSERT INTO t (SELECT ...)
        source = source.this
    if outside or len(users) != 1 or users[0] is not source:
        return None
    query = source
    if _own_with(query) is not None or key not in type(query).arg_types:
        return None
    query.set(key, leading.pop())
    return ast


def _target_node(ast: exp.Expression) -> exp.Table | None:
    """The table node being written, as a NODE, or None if this engine cannot name exactly one.

    RLS needs the identity, not the name: the target is the one table a write must not wrap in a
    derived table, and the same name can appear elsewhere in the statement as an ordinary read
    that must be.

    None means REFUSE, never "guess". This used to prefer `ast.this`, which for a multi-target DELETE is the whole join
    expression, so `DELETE s FROM t JOIN s` resolved to `t` -- a table the statement only READS,
    and the grant was checked against it. Re-measured 2026-09-03 on sqlglot 30.12.0: `ast.this`
    prints `t JOIN s ON t.id = s.id`, while a bare `find(exp.Table)` returns `s`, the right
    table. So the defect was the `this`-first ordering, not the `find` fallback, which this
    comment previously blamed and which never ran on that shape. The fix is to refuse rather
    than guess: None
    the statement only reads while `s`, the one it deletes from, was never authorized at all.
    sqlglot puts the deleted tables in `args["tables"]` for that shape. DuckDB happens to reject
    the syntax, so the EXPLAIN proof caught it downstream -- an authorization decision rescued by
    a parser error is not a control, and the next dialect need not oblige.
    """
    if ast.args.get("tables"):  # multi-target DELETE: the deleted table is not `this`
        return None
    this = ast.this
    if isinstance(this, exp.Schema):  # INSERT INTO t (cols)
        this = this.this
    return this if isinstance(this, exp.Table) else None


def _target_table(ast: exp.Expression) -> str | None:
    """The target's object-id, spelled the way the snapshot spells one.

    `object_key`, not `.name`. Reading `.name` dropped every qualifier before the write grant was
    checked, so `UPDATE pg.claim` was authorized against a grant on bare `claim` and then executed
    against `pg.claim` -- and the RLS half of this same change already used `object_key`, so one
    change asked the same question two ways. An INSERT is the shape with no backstop: an
    UPDATE/DELETE target is also a base table and `check_access` refuses it when it is not
    visible, but an INSERT target is not a base table and no guard before this one sees it.
    """
    node = _target_node(ast)
    if node is not None and isinstance(ast, exp.Update):
        # A MySQL-style multi-table UPDATE -- `UPDATE a, b SET a.x = 1, b.y = 2` -- parses with
        # `b` hanging off `a`'s OWN `joins`, not in a `tables` arg (that arg is DELETE-only), so
        # the guard above never sees it. Measured before this: APPROVED with target='a' while
        # `b.y` was written and `b` was never checked for a write grant.
        #
        # The presence of `joins` CANNOT be the test, and the review gate blocked the version
        # that used it: sqlglot parses `UPDATE a JOIN b ON ... SET a.x = b.y` identically, and
        # that statement assigns only `a.x` and is perfectly legitimate. What separates them is
        # what the SET clause ASSIGNS to, so that is what this reads.
        assigned, unattributable = set(), False
        for assignment in ast.args.get("expressions") or []:
            lhs = assignment.this if isinstance(assignment, exp.EQ) else assignment
            if isinstance(lhs, exp.Column) and lhs.table:
                assigned.add(lhs.table)
            else:
                # An UNQUALIFIED column, or a row-value `SET (a.x, b.y) = (...)` tuple. Against a
                # single-table UPDATE that is unambiguous. Against a joined one it is not: MySQL
                # resolves a bare `SET x = 1` to whichever joined table owns `x`, so `UPDATE a
                # JOIN b ... SET x = 1` can write `b.x` while this resolves the target as `a`.
                # We cannot attribute it without a schema, so it counts as unattributable rather
                # than as an assignment to the target.
                unattributable = True
        # Refuse when the statement joins and anything is unattributable, when more than one
        # table is assigned, or when the one assigned table is not the resolved target. Each is
        # the same condition: this engine cannot name the single object being written, and an
        # authorization decision must not be made against a guess.
        if len(assigned) > 1 or (assigned and node.alias_or_name not in assigned):
            return None
        if unattributable and node.args.get("joins"):
            return None
    return object_key(node) if node is not None else None


def _names_a_column(node: exp.Expression) -> bool:
    """Whether `node` is a column written as its name: a column reference whose name and each qualifier are names."""
    return isinstance(node, exp.Column) and all(isinstance(part, exp.Identifier) for part in node.parts)


def set_target_not_a_column(ast: exp.Expression, dialect: str | None = None) -> Refusal | None:
    """The refusal of a SET item -- an UPDATE's, an upsert's DO UPDATE SET or ON DUPLICATE KEY UPDATE -- whose left side
    is not a column or a parenthesised list of columns, written as names; else None. Every check of a column written
    reads the column references there, so another left side sets a column no check reads: SQLite takes a quoted string
    as a column's name in that place (measured on 3.50.4: `UPDATE claim SET 'ssn' = 'w' WHERE id = 1`, and an upsert's
    `DO UPDATE SET 'ssn' = 'w'` or `SET ('ssn') = ('w')`, each wrote ssn), while the parse reads a string. Refused by
    shape, before any check, saying nothing of the table: what it sets cannot be told, held or not. The refusal quotes
    the left side as `dialect`, the statement's own, writes it."""
    if isinstance(ast, exp.Update):
        items = ast.args.get("expressions") or []
    elif isinstance(ast, exp.Insert) and isinstance(ast.args.get("conflict"), exp.OnConflict):
        items = ast.args["conflict"].args.get("expressions") or []
    else:
        return None
    for item in items:
        left = item.this if isinstance(item, exp.EQ) else item
        names = (left.expressions if isinstance(left, exp.Tuple)
                 else [left.this] if isinstance(left, exp.Paren) else [left])
        if not isinstance(item, exp.EQ) or not names or not all(_names_a_column(name) for name in names):
            try:
                spelled = left.sql(dialect=dialect)
            except Exception:  # noqa: BLE001 -- quoted for the refusal only
                spelled = left.sql()
            return Refusal(
                code=RefusalCode.UNKNOWN_COLUMN,
                message=(f"The left side of a SET item names the column it sets, or a parenthesised list of them, "
                         f"and `{spelled}` is neither, so which column it sets cannot be checked. Write the column's "
                         "name."),
                subject=spelled,
            )
    return None


def check_write_shape(sql: str, dialect: str = "duckdb", executes_as: str | None = None,
                      columns: dict[str, set[str]] | None = None, *, reread=None) -> exp.Expression | Refusal:
    """One bounded DML statement, or a Refusal. UPDATE/DELETE must be bounded by a WHERE. A
    read no node names (a method call, a COLUMNS inside an expression) is refused here as on the
    read side, before any check runs, for the engine that executes (M192, M193); in a write every
    star and every COLUMNS are, since no check expands them (M195), and so is a column reached by
    position, `#2`, as on the read side (M197; `columns` is the grant's map, as `check_shape`
    takes it). `reread`, where given, is applied to the parse before any check, as `check_shape` applies it."""
    try:
        statements = [as_duckdb_reads(s) for s in parse(sql, read=dialect) if s is not None]  # one tree for the guards and the render: `reading`
    except RefusedText as refused:
        return refusal_for(refused)  # a directive (`marks.DIRECTIVES`), or a value beyond a node's places
    except Exception:
        return Refusal(code=RefusalCode.PARSE_ERROR, message="That is not valid SQL.")
    if len(statements) != 1:
        return Refusal(
            code=RefusalCode.NOT_A_SINGLE_STATEMENT,
            message="Return exactly one statement. Multiple statements are never executed.",
        )
    dotted_key = dotted_map_keys(sql, dialect)
    if dotted_key:
        key = dotted_key[0]
        return Refusal(
            code=RefusalCode.UNMODELLED_CALL,
            message=(f"A MAP literal keyed by a dotted name ({key}) is read by the parser as its last part "
                     "alone, so the engine cannot say what the query reads. Spell the key in parentheses, "
                     f"MAP {{({key}): ...}}, or as MAP([{key}], [...])."),
            subject=key,
        )
    ast = statements[0] if reread is None else reread(statements[0])
    if isinstance(ast, _WRITE_ROOTS) and _has_unscoped_with(ast):
        # A LEADING `WITH` parks its CTEs in the write root's `with_` arg, outside where
        # `build_scope` roots itself -- so `base_tables` returns [] and every guard sees an empty
        # statement. Not "the filter is missing": no guard runs. Measured, each against the plain
        # spelling as a control: a read of a table with NO grant was approved and executed, and so
        # was a reference to a column that does not exist.
        #
        # So an INSERT's WITH is moved into its source query, where every guard reads it and from
        # where it runs (M30). Anywhere a move could change the statement's meaning -- every
        # UPDATE and DELETE among them -- it is declined rather than approved blind;
        # `_lower_leading_with` says why for each shape.
        lowered = _lower_leading_with(ast)
        if lowered is None:
            return Refusal(
                code=RefusalCode.UNSCOPED_CTE,
                message=("Put the WITH inside the query that uses its CTEs, merging it with any "
                         "WITH that query already has, or inline it. A leading WITH is checked "
                         "only on an INSERT whose SELECT is the one query using its CTEs, where "
                         "each CTE is a SELECT and none is named like the target."),
            )
        ast = lowered
    if not isinstance(ast, _WRITE_ROOTS):
        return Refusal(
            code=RefusalCode.NOT_A_WRITE,
            message="Only INSERT, UPDATE, or DELETE is allowed here. DDL is never executed.",
            subject=type(ast).__name__.upper(),
        )
    if isinstance(ast, (exp.Update, exp.Delete)) and ast.args.get("where") is None:
        return Refusal(
            code=RefusalCode.UNBOUNDED_WRITE,
            message="An UPDATE or DELETE must have a WHERE clause; an unbounded mutation is refused.",
        )
    misgrouped = misgrouped_set_chain(ast, executes_as or dialect)
    if misgrouped is not None:
        return misgrouped
    unnamed = unnamed_read(ast, executes_as or dialect, write=True)
    if unnamed is not None:
        return unnamed
    lacked = lacked_by_the_engine(ast, dialect, executes_as or dialect) or a_table_clause_not_literal(ast, dialect)
    if lacked is not None:
        return lacked
    unnamed_target = set_target_not_a_column(ast, dialect)
    if unnamed_target is not None:
        return unnamed_target
    for part in ast.iter_expressions():
        if part is ast.this:
            continue  # the target: an INSERT's alias column list names the columns written
        positional = bound_by_position(part, executes_as or dialect, columns)
        if positional is not None:
            return positional
    return ast


def _write_cls(shaped: exp.Expression, policy: AccessPolicy, visible: dict[str, set[str]],
               target: str, registry: dict[str, str] | None, columns: KnownColumns) -> Refusal | None:
    """`check_cls` for a write, which needs RAW access: a masked column is treated as denied for writes. The columns an
    INSERT writes name no column node, and are held to it as an UPDATE's SET target is (`check_written_cls`)."""
    held = AccessPolicy(denied=policy.denied | policy.masked)
    return (check_cls(shaped, held, target, columns=columns)
            or check_written_cls(shaped, held, target, columns, visible=visible, registry=registry))


def _written_table(shaped: exp.Expression, grants: GrantSet, target: str,
                   registry: dict[str, str] | None) -> str | Refusal:
    """The one table the write writes, where the write grant holds it as the engine reads its name; else the refusal."""
    tgt = _target_table(shaped)
    if tgt is None:
        return Refusal(
            code=RefusalCode.AMBIGUOUS_WRITE_TARGET,
            message="This engine cannot tell which single table this statement writes to.",
        )
    # An INSERT's target is not a base table, so the grant check's test that the engine reads
    # a name as written (M223) has not seen it: on Oracle a write grant on a quoted `sales`
    # approved `INSERT INTO sales`, which writes SALES.
    misread = not_read_as_written(_target_node(shaped), grants.writable, target, registry)
    if misread is not None:
        return misread
    if not grants.allows_write(tgt):
        return Refusal(
            code=RefusalCode.UNAUTHORIZED_WRITE,
            message=f"You may not write to {tgt!r}.",
            subject=tgt,
        )
    return tgt


def _refused_access(shaped: exp.Expression, visible: dict[str, set[str]], grants: GrantSet, policy: AccessPolicy,
                    target: str, registry: dict[str, str] | None, known: KnownColumns) -> Refusal | None:
    """The write as written refused for what it may not read or write, in the order `_checked_write` reaches each: a
    table it reads that the grant does not hold (`check_tables`), a column the policy denies or masks
    (`_write_cls`), and a table the write grant does not hold (`_written_table`). For a refusal reached before those
    checks, so a table or column the request may not read is still the refusal returned."""
    refused = (check_tables(shaped, visible, target, registry)
               or _write_cls(shaped, policy, visible, target, registry, known))
    if refused is not None:
        return refused
    written = _written_table(shaped, grants, target, registry)
    return written if isinstance(written, Refusal) else None


def _renamed_on_oracle(sql: str, dialect: str, sent: str) -> Refusal | None:
    """`renamed_for_oracle` of the write as written (`sql`, in `dialect`) against its rendering for Oracle (`sent`),
    read back by Oracle's parser, refused as the read path words it, as the statement rendered for Oracle. A rendering
    that cannot be read back is refused as on the read path too (`check_access` reads the same one back first)."""
    try:
        received = parse_one(sent, read="oracle")
    except Exception:  # noqa: BLE001 -- what cannot be read back cannot be decided
        return not_read_back_by_oracle()
    renamed = renamed_for_oracle(sql, dialect, sent, received)
    return as_rendered(renamed, "oracle") if renamed is not None else None


def _checked_write(shaped: exp.Expression, sql: str, visible: dict[str, set[str]], grants: GrantSet,
                   policy: AccessPolicy, adapter, dialect: str, target: str,
                   views: dict[str, ViewDefinition] | None, registry: dict[str, str] | None, *,
                   known: KnownColumns, rendered: bool = False, facts: SourceFacts | None = None):
    """Every check that binds the write's names, holds each read to the grant and the policy and the target to the
    write grant, in order, on the tree `check_write_shape` returned: the first refusal, or the table written and what
    the checks read from the source. `decide_write` asks it of the write as written and of the write as rendered for
    the engine (`decide_write_as_rendered`), where `sql` is that rendering (`rendered`: the write as asked, before
    the policy's rewrite; the text that runs is read back separately, `as_sent.outside_the_rewrite`), the words the
    engine binds and the calls it is asked for are read off it, and the source is read again only where `facts`, what
    the first decision read from it, do not answer."""
    lambdas = check_lambdas(shaped, target, known)  # a name inside a lambda, as on the read side
    if lambdas is not None:
        return lambdas
    settled = settle(shaped, target, known)  # as on the read side
    if isinstance(settled, Refusal):
        return check_tables(shaped, visible, target, registry) or check_unmodelled_source(shaped) or settled
    ambiguous = fields_as_members(shaped, target, known, settled)  # M165, M167
    if ambiguous is not None:
        return ambiguous
    # M194/M225: a word that reads as a column, checked against the live table too where present, as on
    # the read path; a source that cannot say which columns it holds refuses.
    try:
        live = facts.live if facts is not None and facts.live else live_columns_for_bare_words(
            shaped, policy, adapter, target, printed=sql if rendered else None)
    except Exception:  # noqa: BLE001 -- the source could not list its columns: fail closed
        return Refusal(code=RefusalCode.AMBIGUOUS_NILADIC_NAME,
                       message="This engine could not confirm which column a name in the statement reads. Try "
                               "again, or name the column with its table.")
    named = niladic_names(shaped, known, dialect, target, live=live,  # M194
                          printed=sql if rendered else None, visible=visible, registry=registry)
    if named is not None:
        return named
    if ambiguous is not None:
        return ambiguous
    # M150, as on the read side: no policy is applied for an engine whose CTE binding it misreads.
    unsupported = check_policy_target(shaped, policy, target)
    if unsupported is not None:
        return unsupported

    refusal = check_access(shaped, visible, target,  # every referenced table readable, cols exist
                           columns=known, registry=registry)
    if refusal is not None:
        return refusal
    # A bare word read as a column, as on the read side; the rendering's words are no words the writer wrote.
    unread = check_words(shaped, target, written=None if rendered else sql, dialect=dialect)
    if unread is not None:
        return unread
    # M65: what `check_access` reads -- `base_tables` -- is empty for a source it cannot model,
    # and an empty list passes. After it, so a source it already refuses keeps its refusal.
    unmodelled = check_unmodelled_source(shaped)
    if unmodelled is not None:
        return unmodelled

    # The read path's M43 fix, on the write path, because the premise is identical and a write
    # is the worse place to lose it: measured before this line existed, `UPDATE claim SET
    # amount = pg_read_file('/etc/passwd') WHERE id = 1` and `INSERT INTO claim (id, amount)
    # SELECT customer_rows(), 1` were both APPROVED with tables=['claim'] -- the same audit lie,
    # and here it persists what it read into a table.
    # The inventory too, or the two paths diverge on the same source: without it this is the
    # allowlist alone, so a macro named `length` or `count_star` could feed an approved UPDATE
    # that stores what it read into a granted table. Both dialects, as on the read path: the
    # guard renders to find the names the source will be asked for, and `target` has already
    # been defaulted to `dialect` at the top of this function.
    # Asked about the names this statement calls, where per-name is sound (M101): reading a
    # whole Oracle dictionary cost 4.8 s a decision at 107,886 synonyms. A statement whose calls
    # cannot be read gets the whole-source answer, so the guard decides it as it always did.
    # On Oracle also each call the write as written writes that its rendering sends under another name, which Oracle
    # would run as written (`unsent_calls`), as on the read path: a write is decided on its rendering's calls. A write
    # Oracle's printer cannot print adds none: it is refused where it is rendered to be sent (`reading.unprintable`).
    try:
        sent = shaped.sql(dialect="oracle") if target.lower() == "oracle" else None
    except (ValueError, sqlglot.errors.SqlglotError):
        sent = None
    if sent is not None and not rendered:
        # A call or a type the write as written names that its rendering writes under another name for Oracle, refused
        # as on the read path, where the statement is rendered for Oracle (`decide._as_oracle_receives`).
        renamed = _renamed_on_oracle(sql, dialect, sent)
        if renamed is not None:
            return renamed
    try:
        also = unsent_calls(sql, dialect, sent) if sent is not None else frozenset()
        called = (called_in(sql) if rendered else called_names(shaped, dialect, target)) | also
    except UnreadableCalls:
        also, called = frozenset(), None
    functions = (facts.inventory_for(called) if facts is not None else None) or inventory_from(adapter, called=called)
    opaque = check_unmodelled_calls(shaped, functions, dialect, target, called=called if rendered else None,
                                    also=also)
    if opaque is not None:
        return opaque

    # And the column form, for the reason above stated once more: a write is the worse place to
    # lose it. `INSERT INTO notes SELECT id, leaked FROM vc_t` stores what the virtual column's
    # expression returned into a table the caller may read forever (M100, the M30 shape).
    computed_columns = facts.computed_columns if facts is not None else opaque_columns(adapter, functions)
    computed = check_opaque_columns(shaped, computed_columns, target,
                                    columns=known)
    if computed is not None:
        return computed

    # The columns an INSERT writes name no column node, so `check_access` never reads them: each is held to the grant
    # here, as an UPDATE's SET target is there, in the same words, and an INSERT with no list to every column, those
    # the source holds now included (a column added after the snapshot is no column the grant lists); then to the deny
    # and the mask with every other column (`_write_cls`).
    written = facts.written if facts is not None else None
    node = insert_target(shaped)
    if (written is None and node is not None and insert_columns(shaped) is None
            and table_held(node, visible, target, registry)):
        try:
            written = live_written_columns(node, adapter, target, registry)
        except Exception as exc:  # noqa: BLE001 -- any failure: the write is refused, never sent unread
            # As `write_targets.check_write_target` reads a fault: an outage where the source did not answer, else
            # that which columns the table holds cannot be told. Logged either way, as there.
            if not isinstance(exc, LiveColumnsUnavailable) and source_did_not_answer(adapter, exc):
                logger.warning("The source could not be asked which columns a table an INSERT writes holds: %s", exc)
                return written_columns_unread(object_key(node), type(exc).__name__)
            logger.warning("Which columns %r holds could not be read; an INSERT writing every column of it is refused: "
                           "%s", object_key(node), exc)
            return written_columns_unread(object_key(node), None)
    unwritable = check_written_columns(shaped, visible, target, columns=known,
                                       registry=registry, live=written)
    if unwritable is not None:
        return unwritable
    write_cls = _write_cls(shaped, policy, visible, target, registry, known)
    if write_cls is not None:
        return write_cls

    tgt = _written_table(shaped, grants, target, registry)
    if isinstance(tgt, Refusal):
        return tgt
    # An INSERT that reads the rows already in a row-filtered table, refused; after the grant check, so a caller who
    # may not write the table is told only that. Here, so the write as rendered is held to it too.
    reads_its_rows = check_filtered_insert(shaped, policy, _target_node(shaped), target)
    if reads_its_rows is not None:
        return reads_its_rows

    # Ordered AFTER the grant check, and that ordering is the finding. Mirroring `decide`
    # (access -> CLS -> views) is wrong on this path: an INSERT's target is not a base table, so
    # `check_access` never covers it, and `check_views` walked it anyway. `INSERT INTO
    # hidden_view ...` then refused UNGOVERNED_VIEW naming the view AND its row-filtered base --
    # three facts about objects the caller holds no grant on, and distinguishable from the
    # plain-target refusal, so a probe rather than one leaked bit.
    #
    # A row filter cannot be applied through a view, so a write that READS one is declined
    # exactly as a read of it is. The rewrite below cannot see through a view either, so without
    # this a filter on the view's base table reached nothing: measured, an INSERT selecting from
    # a governed view was approved and copied every row into an ungoverned table, where a later
    # plain SELECT returns them forever. The read decider has had this floor since M27; the write
    # decider had no `views` parameter at all, so it could not have run it even in principle.
    ungoverned = check_views(shaped, {} if views is None else views, set(policy.row_filters),
                             known=set(policy.policy_schema),
                             granted=set(visible), dialect=target)
    if ungoverned is not None:
        return ungoverned
    return tgt, SourceFacts(live, called, functions, computed_columns, written)


def decide_write_as_rendered(asked: exp.Expression, dialect: str, target: str, visible: dict[str, set[str]],
                             grants: GrantSet, policy: AccessPolicy, *, known: KnownColumns, written: str | None, adapter=None,
                             registry: dict[str, str] | None = None,
                             views: dict[str, ViewDefinition] | None = None, narrowed=(),
                             facts: SourceFacts | None = None) -> Refusal | None:
    """The write as rendered for `target`, decided again, as `decide.decide_as_rendered` decides a read: rendered and
    read back in `target`'s dialect, held to every check `decide_write` holds a write to (`_checked_write`) with the
    same grants, policy and schema, and refused where that decision refuses, where it writes another table than
    `written` (the table the write as written writes), or where it reads what `asked` does not read or what the
    policy's rewrite of `asked` (`narrowed`) does not cover. `facts` are what the decision of `asked` read from the
    source, read again here. The decision made here renders nothing again."""
    columns = known
    try:
        text = read_back(asked, dialect, target)
    except (ValueError, sqlglot.errors.SqlglotError) as exc:
        return unprintable(target, exc, policys=False, tree=asked)
    back = check_write_shape(text, dialect=target, executes_as=target, columns=visible, reread=reader_for(target))
    if isinstance(back, Refusal):
        return as_rendered(back, target)
    checked = _checked_write(back, text, visible, grants, policy, adapter, target, target, views, registry,
                             known=known, rendered=True, facts=facts)
    if isinstance(checked, Refusal):
        return as_rendered(checked, target)
    elsewhere = written_elsewhere(written, checked[0], target)
    if elsewhere is not None:
        return elsewhere
    unplaceable = unplaceable_policy(back, policy, target)
    if unplaceable is not None:
        return as_rendered(unplaceable, target)
    decided, sent = bound_reads(asked, target, columns), bound_reads(back, target, columns)
    if decided is None or sent is None:
        return not_read_back(target)
    return sent_as_decided(decided, sent, target, policy, narrowed, written=written)


@bounded
@read_names_as_the_server
def decide_write(
    sql: str,
    visible: dict[str, set[str]],
    grants: GrantSet,
    *,
    policy: AccessPolicy,
    adapter=None,
    dialect: str = "duckdb",
    target: str | None = None,
    views: dict[str, ViewDefinition] | None = None,
    writes_enabled: bool = False,
    registry: dict[str, str] | None = None,
    types: dict[str, dict[str, str]] | None = None,
) -> ApprovedWrite | Refusal:
    """The deterministic write decider: deployment switch -> shape -> table/column authz ->
    target-writable -> proof.

    `writes_enabled` is the deployment-level switch (`settings.write_enabled`). **It defaults to
    False on purpose.** A security parameter whose default is permissive means any caller that
    forgets it fails open; defaulting to disabled means forgetting fails closed. That is surprising
    for a library API and correct for a decider.

    M3: this switch reached only the adapter (`read_only=not write_enabled`), never a decider. So a
    deployment with writes off still APPROVED the write, executed it, and reported a refusal built
    from whatever the read-only attachment raised -- the database as the control, which is the
    principle this project defines itself against.

    `policy` is **required**, by the same argument one paragraph up. It used to default to `None`
    and become an empty `AccessPolicy` -- a security parameter with a permissive default, in the
    signature whose sibling parameter is documented as fail-closed for exactly that reason. Empty
    is a legitimate value (a deployment with no policy, and `Runtime.write` passes it when there
    is no snapshot), which is precisely why it must be *stated*: "no policy supplied" and "a
    policy that restricts nothing" are the same denial and different facts, and collapsing them is
    M2's finding and the peer lane's M45.

    `registry` is a federation's catalog-to-schema map, None for a single source, as `decide`
    takes it. The grant check reads it to split a held key into its parts (M226): a federated
    write decided as a single source refuses every catalog-qualified table. The approved write is
    expanded with it, row filters' text included, so it runs in the registered schema (M229).

    `types` is each column's declared type by table (`schema.column_types`), as `decide` takes it: read to tell which
    columns of a name may hold fields where a name of the write's queries is qualified (`guard.qualify_bound`); None
    reads every such column as one that may.
    """
    target = target or dialect
    if not writes_enabled:
        # First, before shape or authz: if the deployment does not do writes, nothing about this
        # particular statement matters, and an EXPLAIN against a read-only source is work done to
        # reach a foregone conclusion.
        return Refusal(
            code=RefusalCode.WRITES_DISABLED,
            message=(
                "This deployment has writes disabled, so no write can be approved. This is a "
                "deployment setting, not a limit on your grants."
            ),
            subject=None,
        )
    shaped = check_write_shape(sql, dialect=dialect, executes_as=target, columns=visible)
    if isinstance(shaped, Refusal):
        return shaped
    known = known_columns(visible, policy, registry, types)  # one map for the whole decision, as `decide` makes it
    if target.lower() == "oracle":
        # Each date truncation another dialect writes is made Oracle's TRUNC by the format meaning its unit, or the
        # write refused (`date_trunc`), as a read is where it is rendered for Oracle (`decide._as_oracle_receives`):
        # a write has no tree as Oracle receives it, and is decided and rendered from this one. As on a read, what the
        # write may not read or write is refused first (`_refused_access`).
        untruncatable = oracle_truncations(shaped, sql, dialect)
        if untruncatable is not None:
            return _refused_access(shaped, visible, grants, policy, target, registry, known) or untruncatable
    checked = _checked_write(shaped, sql, visible, grants, policy, adapter, dialect, target, views, registry, known=known)
    if isinstance(checked, Refusal):
        return checked
    tgt, facts = checked
    live = facts.live

    # Provenance is read from the statement as ASKED, before the rewrite touches it -- the same
    # ordering, and the same reason, as the read path. The RLS predicate reads whatever the POLICY
    # names, so reporting the rewritten tree tells the caller which tables their own policy
    # consults; an entitlements table is the standard shape and one no caller is granted (M28).
    #
    # `base_tables`, not `find_all` minus a flat set of CTE aliases (M49). That construct is the
    # one M31 filed and this field kept, because it reads like a log line and is not: it is the
    # ACL `_retrieve_examples` filters on, so a CTE named after a governed table deletes that
    # table from the list and an example whose SQL names it is then shown to a caller who may not
    # read it. Same resolver as the three guards, so the premise cannot drift apart again.
    #
    # The target is unioned in because a PLAIN INSERT does not read it, so `base_tables`
    # correctly omits it while the audit record must still name it. Every other write shape now
    # arrives with the target already in the read set: `_target_reads` models an UPDATE/DELETE
    # target, and an upsert's, as the reads they are. Earlier drafts of this comment claimed the
    # asymmetry ran the other way, then that the target was absent from every resolving shape --
    # both measured false, and the second was describing a defect rather than a design.
    tables = sorted({object_key(t) for t in base_tables(shaped, target)} | {tgt})

    # RLS: the read path's implementation, not a second copy of it. This block used to filter
    # only the table being WRITTEN -- so every table a write READ was ungoverned (M30), and the
    # filter was spliced in without validation (M7). Both are one defect: there were two
    # implementations and the second was wrong. `apply_row_filters_to_write` wraps the reads and
    # keys the target to the rows its filter admits, using the same `_validate_filter` the read
    # decider uses.
    # Codex's review of #111: not where the read list fell back, where the rewrite would filter a
    # CTE named like a filtered table as if it were the table.
    # M50, at the same point as on the read path and for the same reason.
    misplaced = check_filter_targets(policy)
    if misplaced is not None:
        return misplaced
    unplaceable = unplaceable_policy(shaped, policy, target)
    if unplaceable is not None:
        return unplaceable
    # Each bare name of a query in the write read from one source is sent qualified by it, as on the read path
    # (`qualify_bound`).
    unpinned = qualify_bound(shaped, target, known, types)
    if unpinned is not None:
        return unpinned
    asked = shaped.copy()  # M51: the write as asked, before the row-filter rewrite
    reads: list = []  # each read the rewrite puts in, by its pin (`as_sent.outside_the_rewrite`)
    governed, narrowed = apply_row_filters_to_write(
        shaped, policy, visible, _target_node(shaped), dialect, executes_as=target, live=live, reads=reads, known=known)
    if isinstance(governed, Refusal):
        return governed
    shaped = governed
    # The write as rendered for the engine is decided again, and approved only where it reads what this decision
    # approved and writes the table it writes (`decide_write_as_rendered`).
    again = decide_write_as_rendered(asked, dialect, target, visible, grants, policy, known=known, written=tgt,
                                     adapter=adapter, registry=registry, views=views, narrowed=narrowed, facts=facts)
    if again is not None:
        return again
    # Federation: 'catalog.table' -> 'catalog.schema.table', as `decide` does, so the write runs in
    # the schema the registry names. Run as written, DuckDB read `pg.claim` in the catalog's default
    # schema and changed a same-named table there (M229). No-op on a single source.
    expand_tables(shaped, registry or {})
    expand_tables(asked, registry or {})
    # The catalogs of the write as sent: of the governed tree `target_sql` is rendered from, so a catalog the write
    # reads only through a row filter is one of them.
    catalogs = (tuple(sorted({table.catalog for table in shaped.find_all(exp.Table) if table.catalog}))
                if registry else ())

    # The write as asked first, then the governed one: a rewrite the target cannot print where the
    # write prints is the policy's refusal, not the model's (Codex's forty-seventh review of #160).
    # Each rendered for the target from its tree (`rendered_for`); the plan in the dialect it was read in
    # is what a caller is shown, never run.
    asked_plan = asked.sql(dialect=dialect)
    try:
        asked_sql = rendered_for(asked, dialect, target)
    except (ValueError, sqlglot.errors.SqlglotError) as exc:
        return unprintable(target, exc, policys=False, tree=asked)
    try:
        # Each row filter printed as its operator wrote it, never from its parse (M222), as `decide`
        # does, and held in the dialect it is written in: held as DuckDB, Oracle's MINUS raised out
        # of the decider (Codex's ninth review of #193).
        held, written = with_filters_held(shaped, registry, dialect=dialect)
        plan_sql = held.sql(dialect=dialect)
        target_sql = asked_sql if asked_plan == plan_sql else rendered_for(held, dialect, target)
        # Each table the policy narrowed is read through its derived table, the target aside, as on the read side
        # (`as_sent.outside_the_rewrite`).
        outside = outside_the_rewrite(target_sql, target, policy, narrowed, registry, reads=reads,
                                     visible=visible)
        # A lambda the printer writes for the target is held to the rules as on the read side (`lambdas.check_rendered`).
        rendered = outside or check_rendered(target_sql, target, known)
        plan_sql, target_sql = as_written(plan_sql, written, dialect), as_written(target_sql, written, target)
    except (ValueError, sqlglot.errors.SqlglotError) as exc:
        return unprintable(target, exc, policys=True, tree=shaped)
    if rendered is not None:
        return rendered
    # A write the adapter sends through DuckDB's PostgreSQL scanner to a table that would not take it as written (one
    # with partitions or child tables, a view, a foreign table, or a table with an INSERT or UPDATE rule), refused.
    # Asked of the source at the time of the write, as the proof below is, since a table can be partitioned, inherited
    # from, replaced by a view or given a rule after the snapshot was read; and after every check of the statement
    # itself, so a write refused for itself costs no catalogue read.
    unsupported = check_write_target(shaped, tgt, adapter)
    if unsupported is not None:
        return unsupported
    if adapter is not None:
        # the snapshot can be stale, and only the source knows the truth. `prove` picks the proof
        # the source understands -- `EXPLAIN` is not Oracle syntax (see mnemiq.sql.prove).
        # A refusal of what the policy added is the operator's, not the caller's (M158).
        refused = prove_governed(adapter, target_sql, asked_sql)
        if refused is not None:
            return refused

    return ApprovedWrite(plan_sql=plan_sql, target_sql=target_sql, target=tgt, tables=tables,
                         narrowed=narrowed, asked_sql=asked_sql, catalogs=catalogs)

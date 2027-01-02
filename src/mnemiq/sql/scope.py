from __future__ import annotations

import collections
import dataclasses
import re
import threading
from typing import NamedTuple
from dataclasses import dataclass

from sqlglot import exp
from sqlglot.dialects.dialect import Dialect
from sqlglot.errors import OptimizeError
from sqlglot.optimizer.scope import ScopeType, build_scope

from mnemiq.sql.deadline import paused
from mnemiq.sql.identifiers import (column_index, columns_read, columns_read_in, entry_name, reads_column_names,
                                    resolve, resolve_exactly, resolve_identifier, resolve_name, resolve_stored, rules_for)
from mnemiq.sql.qualify import object_key


def _set_op_scopes(scope):
    """A set-operation scope's branch scopes. sqlglot renamed Scope.union_scopes to
    set_operation_scopes in 30.19; read whichever this version has (M228)."""
    return getattr(scope, "set_operation_scopes", None) or getattr(scope, "union_scopes", None) or []


def _unscoped_ctes(ast: exp.Expression, root) -> bool:
    """True when the statement holds CTEs the scope builder will not descend into.

    A write root parks its CTEs in its own WITH arg, OUTSIDE the query `build_scope` roots
    itself at, so `WITH x AS (SELECT ... FROM claim) INSERT INTO t SELECT ... FROM x` yields a
    perfectly healthy `Scope<SELECT ... FROM x>` and the body holding `claim` is never visited.

    That is worse than an outright resolver failure, because it does not look like one. The
    caller gets `[]` -- and `[]` means "nothing here reads a real object", which is what
    `check_access` then acts on: its `if not alias_to_table: return None` early-out is justified
    by the comment *"their sources were checked above"*, and above, nothing was. Ninth instance
    in this codebase of an absence and a failure sharing one value (M2, M6, M34, M45, ...).

    DEFENCE IN DEPTH, and not the live control: `check_write_shape` moves a leading WITH into the
    one query that uses it, or refuses it with UNSCOPED_CTE, so no write reaches here from the
    write decider carrying one (M30). Kept because that is ONE guard's decision while
    `base_tables` is the premise `check_access`, `check_cls` and `apply_row_and_mask` all share,
    and a resolver must not answer `[]` for a statement it never read. Measured with the shape refusal out of the way: these return `['claim', 'scratch',
    'x']` and are refused on `x`. So this floor declines; it does not govern.

    The predicate is STRUCTURAL -- an `exp.With` among the root's own args -- and never an arg
    name. `pyproject` declares `sqlglot>=25`; 25.x spells that arg `with` where 30.x spells it
    `with_`, so a name-keyed lookup returns None across much of the declared range and fails OPEN
    in the one place built to fail closed. The list branch mirrors `_has_unscoped_with`, the guard
    this floors, so the two cannot drift; no 30.12 root puts a `With` in a list arg, so that
    branch is shape parity rather than a reachable case, and no test pins it.
    """
    in_scope = list(root.expression.find_all(exp.With))
    for value in ast.args.values():
        found = [value] if isinstance(value, exp.With) else (
            [v for v in value if isinstance(v, exp.With)] if isinstance(value, list) else [])
        if any(not any(n is f for n in in_scope) for f in found):
            return True
    return False


def _target_reads(ast: exp.Expression) -> list[exp.Table]:
    """Every table a WRITE reads through its own TARGET position; empty when it reads none.

    `build_scope` models the query a statement runs, not the object it mutates, so a write
    target is in no `scope.sources` and every guard built on `base_tables` was blind to it.
    Measured before this: `UPDATE claim SET amount = 0 WHERE ssn = '1' AND id IN (SELECT id FROM
    other)` resolved to ['other'] alone, so a DENIED column on `claim` was checked against
    `other` and the write was approved carrying it -- while the same statement without the
    subquery was refused, because `build_scope` fails there and the `find_all` fallback put the
    target back. The guard was doing its job only when the resolver gave up.

    Which shapes READ their target is the whole question, and it is not the verb:

      UPDATE   yes -- it reads the rows it is about to change
      DELETE   yes -- same, through its WHERE
      INSERT   no -- the target is written and never read
      INSERT ... ON CONFLICT DO UPDATE   YES: the SET clause reads the existing row

    That last row is why this is a predicate and not `isinstance(ast, (Update, Delete))`. An
    upsert is an INSERT by node type and a read of its target in fact, and it was approved
    against a target the caller could not see, whose column was denied.
    """
    if isinstance(ast, (exp.Update, exp.Delete)):
        # A multi-target DELETE puts its targets in `tables` and leaves a JOIN in `this`, so
        # reading `this` alone names ONE of them and drops the rest. `_target_node` in
        # `decide_write` already guards this and refuses AMBIGUOUS_WRITE_TARGET -- but a
        # resolver whose correctness depends on a guard downstream of it is the bug this
        # whole change is about, so it is handled here too. All targets, not a pick.
        targets = ast.args.get("tables")
        nodes = list(targets) if targets else [ast.this]
    elif isinstance(ast, exp.Insert):
        conflict = ast.args.get("conflict")
        if conflict is None or not conflict.args.get("expressions"):
            return []  # no ON CONFLICT, or DO NOTHING: nothing reads the target
        nodes = [ast.this]
    else:
        return []
    out: list[exp.Table] = []
    for node in nodes:
        if isinstance(node, exp.Schema):  # INSERT INTO t (cols)
            node = node.this
        if isinstance(node, exp.Table):
            out.append(node)
    return out


def _root_scope(ast: exp.Expression):
    """The resolved root scope, or None. ONE place builds it, because `base_tables` and
    `scope_resolved` must never disagree about whether resolution succeeded -- that is M7's shape,
    two implementations of one question."""
    try:
        return build_scope(ast)
    except Exception:
        return None


def _bound_root(ast: exp.Expression, dialect: str | None):
    """`_root_scope`, bound as the engine binds it before any consumer reads it
    (`_bind_folded_ctes`); every consumer of the tree starts here."""
    root = _root_scope(ast)
    if root is not None:
        _bind_folded_ctes(root, dialect)
    return root


def _bind_folded_ctes(root, dialect: str | None) -> None:
    """Re-bind, in every scope of the tree, each table reference to the CTE the engine folds
    its name to (`_cte_binding`) and whose scope the tree holds (`_cte_scope`: a CTE above
    the tree, as the join check reads a CTE body on its own, is bound by nothing here), so
    every consumer of the tree reads that CTE's scope as it does for a CTE sqlglot matched
    by spelling: the base-read predicate, the column path, the star expansion and the
    output names alike. sqlglot keys a CTE's scope by its spelling as written and
    matches a reference by that spelling, where DuckDB and Oracle fold both (M202: with
    `w(id, secret)` granted and `claim.secret` withheld, `WITH W AS (SELECT * FROM claim)
    SELECT w.secret FROM w` read the granted base table here and the CTE there). Bound in
    two consumers by hand first, a star over the folded reference (`(SELECT * FROM w) d`, a
    second CTE over it) still expanded from the granted table's columns (the review gate on
    the first commit): the tree is bound once instead. sqlglot computes `selected_sources`
    from `sources` on first access, which no consumer makes before this.

    Every table reference of the scope is re-bound, not only one sqlglot left as a table: a
    reference it matched by spelling to a CTE of an OUTER scope, where a nearer WITH declares
    the name in another case, binds to the nearer one as the engine binds it (Codex's first
    review of #174: `WITH w AS (SELECT * FROM safe) SELECT d.secret FROM (WITH W AS (SELECT *
    FROM claim) SELECT * FROM w) d` read the outer `w` here, claim's secret on DuckDB, hidden,
    denied and masked alike). Where `_cte_binding` names no CTE the binding sqlglot made
    stands, as before."""
    for scope in root.traverse():
        for table in scope.tables:
            name = table.alias_or_name
            if name not in scope.sources:
                continue
            cte = _cte_binding(table, dialect)
            bound = _cte_scope(scope, cte) if cte is not None else None
            if bound is None or scope.sources[name] is bound:
                continue
            if any(node is table for node in bound.expression.walk()):
                continue  # a scope holding the reference itself: a loop no consumer may walk (Codex's second review of #174)
            scope.sources[name] = bound


def scope_resolved(ast: exp.Expression, dialect: str | None = None) -> bool:
    """Did the scope resolve, so that `base_tables` is a resolved answer rather than a fallback?

    When it did not, `base_tables` returns `find_all(exp.Table)` -- CTE aliases included -- which
    OVER-reports. That is the right direction for a guard, because an over-reported name is not in
    `visible` and the query is refused. It is the wrong direction for an audit record, which would
    name an object the query never read. So the record needs to know, and the guard does not.
    """
    ast_root = _bound_root(ast, dialect)
    return (ast_root is not None and not _unscoped_ctes(ast, ast_root)
            and not _scope_missed_a_read(ast, _walked_reads(ast, ast_root, dialect), dialect))


def _defining_identifier(source) -> exp.Expression | None:
    """The identifier that NAMES a local source, with its quoting intact.

    `scope.sources` is keyed by bare text, so the quoting is gone by the time a name is looked up
    there. The defining node still has it, so this walks UP from the source's expression to the
    nearest node that defines a name.

    Upward, not by matching the expression against every CTE: a RECURSIVE CTE's self-reference
    binds to a scope whose expression is one BRANCH of the union while the CTE's own body is the
    whole union, so identity matched nothing, `_engine_shadows` fell through to its fail-open
    answer, and `WITH RECURSIVE "Claim" AS (... UNION ALL SELECT id FROM Claim) SELECT id FROM
    "Claim"` came back Approved with the base table dropped from the read list -- the M79 leak, in
    the one shape a note in this file claimed could not reach that branch.
    """
    node = getattr(source, "expression", None)
    while node is not None:
        if isinstance(node, exp.CTE | exp.Subquery):
            alias = node.args.get("alias")
            if alias is not None:
                return alias
            # An alias-less definer NAMES nothing, so stopping here answers "no definer" for a
            # source that plainly has one. A parenthesised CTE body -- `WITH "Claim" AS ((SELECT
            # ...))` -- wraps the body in exactly that, and one pair of parentheses turned the M79
            # refusal back into an Approved. Keep walking to the node that does name it.
        node = node.parent
    return None


def _engine_shadows(table: exp.Table, source, dialect: str | None) -> bool:
    """Would the EXECUTING engine resolve this reference to that local source?

    sqlglot matches a source by its bare name and the engine does not, so a CTE could hide a base
    table from the grant check that shares nothing with it but spelling. Measured: `WITH "Claim" AS
    (SELECT id FROM policy) SELECT id FROM Claim` was Approved with `tables=['policy']`, while
    `SELECT id FROM Claim` alone is refused `unauthorized_table` -- the CTE's mere presence was
    what unlocked the base table. Postgres folds the unquoted reference to `claim` and preserves
    `"Claim"`, so the two are different objects there and the read was never authorized. (M79.)

    When no defining identifier can be found, this now answers that the engine does NOT shadow --
    so the reference is treated as a real read and has to be found in `visible`. That is the
    opposite of what it did, and the reason is a record rather than a principle: THREE shapes
    reached the old fail-open answer within a day, each time under a note claiming none could.
    A recursive CTE, whose self-reference binds to one BRANCH of the union; a parenthesised body,
    which wraps the query in a `Subquery` that names nothing; and a `VALUES` alias, where the
    source is not reached by walking at all. Each was the M79 leak again, and each was closed by
    teaching the walk one more shape.

    Failing closed retires the class instead of the instance: a source whose definer cannot be
    identified is one this cannot reason about, and the safe answer for a governance guard is to
    check the name rather than to assume it is local.

    Its cost is measured, not assumed, because a guard that refuses legitimate analytics SQL is
    broken rather than safe. The branch is consulted ONLY for a table NODE whose source is not an
    `exp.Table` -- so a derived table, a CTE, a LATERAL or a UNION branch never reaches it unless a
    reference COLLIDES with its name. Thirteen ordinary shapes produce zero hits on sqlglot
    25.34.1, 26.16.4, 28.0.0 and 30.12.0, and the suite is unchanged.

    Four versions are a SAMPLE, not the range: `pyproject.toml` declares `>=25.34.1` with no
    ceiling, so any later release is supported and unmeasured -- and this file already notes that
    scope internals differ across that span. The probe was run by hand against each install and
    nothing in the repo re-runs it; what the tests DO assert is the property the number rests on,
    that ordinary shapes never reach the branch at all.
    """
    alias = _defining_identifier(source)
    if alias is None:
        return False
    return resolve_identifier(alias, dialect) == resolve_name(table, dialect)


def _is_base_read(table: exp.Table, scope, dialect: str | None) -> bool:
    """Is this reference a real read, or does a local source stand in front of it?

    ONE predicate, shared by `base_tables` and `column_tables`, because the two disagreeing inside
    a single statement is the defect rather than a detail of it: with only `base_tables` taught the
    dialect, the audit list named a base table while `check_cls` still believed the qualifier was a
    CTE, and a DENIED column came back Approved on Oracle.
    """
    source = scope.sources.get(table.alias_or_name)
    if isinstance(source, exp.Table):
        return True  # bound as the engine binds, a CTE the name folds to among them (`_bind_folded_ctes`)
    if source is None:
        return False
    if not _engine_shadows(table, source, dialect):
        return True
    # The spellings agree; WHERE the name binds may not. sqlglot binds a RECURSIVE CTE's own
    # name across its whole body, the engine in its recursive part alone (`_cte_in_scope`,
    # DuckDB's rule), so a reference in the anchor, in a UNION ALL branch short of the last or
    # anywhere in an INTERSECT or EXCEPT body reads the base table. Left to sqlglot, the walk
    # missed that read, and the column map's fallback held the name to the statement-wide
    # aliases and known names instead of to the table's grant: the middle branch of three
    # returned claim.secret hidden (the ui lane's replay of #170 at 3e98092).
    return not _cte_in_scope(table, dialect)


def base_tables(ast: exp.Expression, dialect: str | None = None) -> list[exp.Table]:
    """Every `exp.Table` node that reads a real object in the source.

    A CTE alias is reported as a Table by `find_all`, and must not be authorized as a source
    object -- authorizing it would be a category error, and refusing it would break every
    valid WITH clause. But a name is a CTE only *where that CTE is in scope*: a reference
    inside the CTE's own body reads the base table it was named after, and so does one in a
    sibling CTE declared before it.

    M31: three guards each asked only whether the name appeared in a flat set of CTE names --
    `check_access`, `check_cls` and `apply_row_and_mask` -- and so each skipped both halves of
    `WITH t AS (SELECT ... FROM t) SELECT ... FROM t`. Table authorization, column deny/mask
    and row filters fell together, from one blind spot shared three ways. This resolver is
    deliberately the single answer to "is this node a real read", because three copies of a
    scope rule is how they came to disagree in the first place.
    """
    root = _bound_root(ast, dialect)
    if root is None or _unscoped_ctes(ast, root):
        # Unresolvable scopes mean we cannot say which names are local, so every table node
        # is treated as a real read. That over-reports -- a CTE reference will not be in
        # `visible` and the query is refused -- which is the direction to fail in: the
        # alternative, falling back to the flat name set, is exactly the M31 bypass.
        return list(ast.find_all(exp.Table))

    out = _walked_reads(ast, root, dialect)
    missed = _missed_reads(ast, out, dialect)
    if missed:
        # Every table node, as an unresolvable scope gives -- but the reads the walk MISSED first,
        # so a guard refusing at the first name not granted names the table the query hid, not a
        # CTE it defined (review gate on Codex's review of #109: the model was told it may not
        # query `t`, its own CTE).
        return missed + [t for t in ast.find_all(exp.Table) if not any(m is t for m in missed)]
    return out


def _walked_reads(ast: exp.Expression, root, dialect: str | None) -> list[exp.Table]:
    """The real reads the scope walk names, plus any write target the write reads."""
    out: list[exp.Table] = []
    for scope in root.traverse():
        for table in scope.tables:
            if _is_base_read(table, scope, dialect):
                out.append(table)
    # The write target, which no scope names. Added here rather than in each guard so the three
    # of them keep sharing one premise -- the M31 lesson, and the reason M48 sits in this file.
    for target in _target_reads(ast):
        if not any(t is target for t in out):
            out.append(target)
    return out


def _scope_missed_a_read(ast: exp.Expression, walked: list[exp.Table], dialect: str | None) -> bool:
    """Did the scope walk leave out a table the statement reads? ONE predicate for `base_tables`,
    `column_tables` and `scope_resolved`: a resolver that falls back for tables but still trusts
    the same incomplete scope for columns let a denied column through (Codex review of #66:
    `claim.secret` copied into an ungoverned table on the locked sqlglot).

    On a WRITE, a table the walk left out that no CTE could stand in front of is a table the
    scope model MISSED, and an unreported read is one no guard sees: fail toward over-reporting,
    exactly as an unresolvable scope does. Not hypothetical (M121): sqlglot 30.17 began scoping
    UPDATE, its scope lists none of the FROM tables, and `UPDATE s SET a = c.a FROM c` reported
    `s` alone -- so `c` was neither grant-checked nor row-filtered. A name no CTE on an enclosing
    query defines (`_cte_in_scope`) can only be a real read, whatever this sqlglot's scope model
    thinks. The write's own TARGET is excused (an INSERT writes it without reading it; a target
    that is read is in `walked` through `_target_reads`).

    **Reads too, since Codex's review of M65 (#109).** This was writes-only, on the reasoning that
    an under-report on the read path was lineage's to classify and no read-path test failed. But
    the read decider's `check_access` reads the same list: a scalar subquery inside a VALUES that
    sits outside every FROM/JOIN position -- a set-operation branch, a CTE body, a LATERAL body --
    is outside the walk, so `WITH t(x) AS (VALUES ((SELECT ssn FROM customer)) UNION ALL SELECT 1)
    SELECT x FROM t` was APPROVED, measured on DuckDB and Postgres, and returned the ungranted SSN.
    A source whitelist cannot see a VALUES that is not a source. Coverage can: whatever the walk
    missed falls back to every table node. Measured cost on reads: none of 9,687 gold queries
    (BIRD mini-dev in SQLite, Postgres and MySQL, KaggleDBQA, BEAVER, Spider2-lite local).
    """
    return bool(_missed_reads(ast, walked, dialect))


def cte_references(ast: exp.Expression, dialect: str | None = None, *,
                   engine: str | None = None) -> list[exp.Table]:
    """The table nodes that name a CTE in scope where they stand -- what the fallback over-reports
    as reads when the walk missed one. `engine` is whose binding to model when it is not the
    executor's: a view body is bound by its own source engine (Codex's review of #138). None is
    DuckDB's rule, the one every decider needs."""
    bound = cte_bindings(ast, dialect, engine=engine)
    return [table for table in ast.find_all(exp.Table) if id(table) in bound]


def cte_binder(ast: exp.Expression, dialect: str | None = None, *, engine: str | None = None):
    """Whether a table node of `ast` names a CTE in scope where it stands, as `cte_references`
    reports it, for a caller that may ask of a few nodes or of none: the bindings are worked out
    on the first asking (`cte_bindings`). For `ast` while it is not changed."""
    bound: dict[int, exp.CTE] | None = None

    def binds(table: exp.Table) -> bool:
        nonlocal bound
        if bound is None:
            bound = cte_bindings(ast, dialect, engine=engine)
        return id(table) in bound

    return binds


def cte_bindings(ast: exp.Expression, dialect: str | None = None, *,
                 engine: str | None = None) -> dict[int, exp.CTE]:
    """Every table node of `ast` that names a CTE in scope where it stands, by id, with the CTE the
    engine binds it to: `_cte_binding`'s answer for each, worked out in one pass down the tree.
    Asked node by node, each climbing to every WITH above it, 2,000 CTEs were 4,002,000 name
    resolutions, and a UNION of 2,000 branches, which sqlglot nests 2,000 deep whichever side it
    leans to, about 2,000,000 steps up (Codex's fourteenth to sixteenth reviews of #192).

    Each name's CTEs in scope are a stack, the innermost on top. Inside a WITH's own CTE bodies
    the earlier siblings are in scope, each pushed as its body is left, or every sibling at once
    for an engine in `_EVERY_SIBLING`; under RECURSIVE a CTE is in scope in its own recursive part
    (`_in_recursive_part`) unless an earlier sibling has its name; the query holding the WITH has
    all of them. A name a WITH defines twice binds the first, as Oracle runs it. Iterative, since
    such a tree is deeper than Python's recursion limit. The ids are those of `ast`'s nodes, valid
    while the caller holds it."""
    every = (engine or "").lower() in _EVERY_SIBLING
    in_scope: dict[str, list[exp.CTE]] = {}
    bound: dict[int, exp.CTE] = {}
    recursive_parts: dict[int, tuple[exp.Expression, exp.CTE, set[str]]] = {}

    def define(cte: exp.CTE, defined: set[str], pushed: list[str]) -> None:
        name = resolve_name(cte, dialect)
        if name is not None and name not in defined:
            defined.add(name)
            in_scope.setdefault(name, []).append(cte)
            pushed.append(name)

    todo: list = [ast]
    while todo:
        item = todo.pop()
        if isinstance(item, tuple):
            if item[0] == "define":
                define(*item[1:])
            else:
                for name in item[1]:
                    in_scope[name].pop()
            continue
        node = item
        part = recursive_parts.get(id(node))
        if part is not None and part[0] is node:
            _, cte, defined = part
            name = resolve_name(cte, dialect)
            if name is not None and name not in defined:
                in_scope.setdefault(name, []).append(cte)
                todo.append(("pop", [name]))
        if isinstance(node, exp.Table) and not (node.db or node.catalog):
            name = resolve_name(node, dialect)
            if name is not None and in_scope.get(name):
                bound[id(node)] = in_scope[name][-1]
        with_ = next((v for v in node.args.values() if isinstance(v, exp.With)), None)
        if with_ is None:
            todo.extend(node.iter_expressions())
            continue
        defined: set[str] = set()
        pushed: list[str] = []
        order: list = [("define", cte, defined, pushed) for cte in with_.expressions] if every else []
        order += [child for child in with_.iter_expressions() if not isinstance(child, exp.CTE)]
        for cte in with_.expressions:
            body = cte.this
            while isinstance(body, (exp.Subquery, exp.Paren)):
                body = body.this
            if with_.args.get("recursive") and not every and isinstance(body, exp.Union):
                recursive_parts[id(body.right)] = (body.right, cte, defined)
            order.append(cte)
            if not every:
                order.append(("define", cte, defined, pushed))
        order += [child for child in node.iter_expressions() if child is not with_]
        order.append(("pop", pushed))
        todo.extend(reversed(order))
    return bound


def _missed_reads(ast: exp.Expression, walked: list[exp.Table], dialect: str | None) -> list[exp.Table]:
    """The table nodes `_scope_missed_a_read` counts: left out by the walk, not written, and not
    a CTE in scope -- reads the scope model missed."""
    written = _written_targets(ast)
    return [table for table in ast.find_all(exp.Table)
            if not any(t is table for t in walked) and not any(w is table for w in written)
            and not _cte_in_scope(table, dialect)]


# The engines a row or column policy may be decided for (M150). `_cte_in_scope` models DuckDB's
# binding of a name in a WITH unless told another engine's: earlier siblings in scope, the CTE itself only under RECURSIVE, a
# later sibling never. Postgres binds a later sibling under RECURSIVE and SQLite always, so there
# the policy rewrite would wrap a CTE's output as if it were the table -- measured on Postgres 16,
# `[40]` for `[1, 40]`. Oracle is on the list by measurement, not by modelling: it takes a CTE's own name inside it, and a
# later sibling's, for that CTE. Under a row filter such a statement is refused (`rls._taken_by_oracle`). Under a mask
# alone Oracle refuses a forward reference (ORA-32031) and a self-reference the mask's rewrite changed (ORA-32042), and
# answers, as it was written, one the rewrite left alone (mnemiq-internal, 2026-10-14-m150-oracle-forward-cte-binding).
POLICY_TARGETS = frozenset({"duckdb", "oracle"})


def check_policy_target(ast: exp.Expression, policy, target: str | None):
    """Refuse a statement that names a CTE, under a row or column policy, decided for an engine
    outside POLICY_TARGETS. Production always decides as the adapter's own dialect -- duckdb, or
    oracle for an Oracle source -- so this is the precondition made a check: a deployment that ever
    executes model SQL elsewhere under a policy is refused, never answered wrong.

    Only a statement with a WITH: the engines differ in how they bind a CTE's NAME, so a statement
    naming no CTE binds the same everywhere, and refusing it would refuse every governed read on
    such a target for a mismatch it cannot have."""
    from mnemiq.sql.verdict import Refusal, RefusalCode

    if policy is None or policy.empty or (target or "").lower() in POLICY_TARGETS:
        return None
    if ast.find(exp.CTE) is None:
        return None
    return Refusal(
        code=RefusalCode.POLICY_TARGET_UNSUPPORTED,
        message=(
            f"This engine applies row and column policies to a statement with a WITH clause only "
            f"when it executes as one of {', '.join(sorted(POLICY_TARGETS))}, and this source is "
            f"decided as {target!r}. This is a deployment setting, not a limit on your grants."
        ),
        subject=None,
    )


# Engines that bind a name to ANY CTE of the WITH it is read inside: a later sibling, and the CTE
# itself, RECURSIVE or not. Measured on SQLite 3.50, with a table `b` holding 40: `WITH a AS
# (SELECT id FROM b), b AS (SELECT 1 AS id) SELECT id FROM a` read 1, from a subquery nested in
# `a` too, and a self-reference was refused as circular. Not Postgres: it binds a later sibling
# only under RECURSIVE, and `pg_get_viewdef`, where its view bodies come from, writes a RECURSIVE
# WITH in dependency order (measured on 16), which the earlier-siblings rule already reads right.
_EVERY_SIBLING = frozenset({"sqlite"})


def _in_recursive_part(table: exp.Table, cte: exp.CTE | None) -> bool:
    """Whether the reference sits in the recursive part of the CTE's body: the right side of
    the body's top-level UNION, ALL or not. Only a UNION makes a CTE recursive; an INTERSECT or
    EXCEPT body is a plain CTE to the engine, its own name the base table everywhere in it, and
    of three UNION ALL branches only the LAST is the recursive part (DuckDB, measured on the ui
    lane's replay of #170 at 3e98092: `WITH RECURSIVE claim AS (... INTERSECT SELECT id, secret
    FROM claim)` and the middle branch of three each returned the hidden column). A body with
    no UNION has no recursive part."""
    body = cte.this if cte is not None else None
    while isinstance(body, (exp.Subquery, exp.Paren)):
        body = body.this
    if not isinstance(body, exp.Union):
        return False
    node = table.parent
    while node is not None and node is not body:
        if node is body.right:
            return True
        node = node.parent
    return False


def _cte_in_scope(table: exp.Table, dialect: str | None = None,
                  engine: str | None = None) -> bool:
    """Is a CTE of this table's name in scope where the table is read? (`_cte_binding`.)"""
    return _cte_binding(table, dialect, engine) is not None


def _cte_scope(scope, cte: exp.CTE):
    """The sqlglot scope built for `cte`'s body, found from `scope` outward: the scopes sqlglot
    keys by the CTE's spelling as written, which is why a reference the engine folds to it
    was never matched to it (M202). None where no enclosing scope holds it. A RECURSIVE CTE's
    own reference binds to the scope over its body's left operand, one step down (`A UNION
    ALL B UNION ALL C` is `(A UNION ALL B) UNION ALL C`, and the reference binds to the scope
    over `A UNION ALL B`), as sqlglot binds the reference spelled as written: bound to the
    scope over the whole body, which holds the reference, the scope graph looped back on
    itself, and a consumer walking sources with no visited set would never end (the review
    gate on the second commit of #174); taken to the leftmost branch, a three-branch body
    matched nothing nearer and fell back to the whole body (the gate's third round). A
    parenthesised anchor, `((SELECT 1 AS id) UNION ALL ...)`, is read through its
    parentheses, as sqlglot's scope is over the SELECT inside them (Codex's second review of
    #174, where the wrapper matched nothing and the whole body was taken again, and
    `fields_as_members` recursed without end). Never a scope whose expression holds the
    reference itself (`_bind_folded_ctes`)."""
    body = cte.this
    anchor = body.left if isinstance(body, exp.SetOperation) else body
    while isinstance(anchor, (exp.Subquery, exp.Paren)) and isinstance(anchor.this, exp.Expression):
        anchor = anchor.this
    anc = scope
    while anc is not None:
        found = anc.cte_sources.get(cte.alias_or_name)
        if found is not None and (found.expression is body or found.expression is anchor):
            return found
        anc = anc.parent
    return None


def _cte_binding(table: exp.Table, dialect: str | None = None,
                 engine: str | None = None) -> exp.CTE | None:
    """The CTE in scope where the table is read that the engine binds this name to, or None.

    Only a WITH on one of the table's ENCLOSING queries can stand in front of it. A name matched
    anywhere in the statement is not enough: `UPDATE t SET a = (WITH claim AS (...) SELECT a FROM
    claim) FROM claim` declares `claim` inside a scalar subquery, and the outer `FROM claim` is
    the real table -- matched by name, it was skipped, never grant-checked, and the write was
    approved with `claim` ungranted on the locked sqlglot (M122). Inside a WITH's own CTE bodies
    only earlier siblings are visible, plus the CTE itself when the WITH is RECURSIVE (M31's rule,
    DuckDB's) -- unless `engine` is one in `_EVERY_SIBLING`, which binds every CTE of the WITH there,
    the CTE itself included: how a view body is bound when its source engine runs it.
    A qualified reference (`main.claim`) is never a CTE -- a CTE has no schema -- and names are
    resolved by `mnemiq.sql.identifiers`, the shared resolver (M55) -- which `authz_guard`'s and
    `cls`'s own CTE name sets do not use yet, so they may still disagree with this one: matching lowercased bare names excused `FROM
    main.claim` behind a CTE `claim`, and Postgres's `claim` behind `"Claim"`.
    Structural, never by arg name. In doubt the answer is None, which over-reports: a refusal.
    """
    if table.db or table.catalog:
        return None
    name = resolve_name(table, dialect)
    if name is None:
        return None
    child, node, last_cte = table, table.parent, None
    while node is not None:
        if isinstance(node, exp.CTE):
            last_cte = node
        for with_ in (v for v in node.args.values() if isinstance(v, exp.With)):
            names = [(resolve_name(cte, dialect), cte) for cte in with_.expressions]
            if child is with_ and (engine or "").lower() in _EVERY_SIBLING:
                visible = names
            elif child is with_:  # the table sits inside one of this WITH's own CTE bodies
                at = next((i for i, cte in enumerate(with_.expressions) if cte is last_cte), 0)
                # Under RECURSIVE the CTE's own name binds in its RECURSIVE part alone, the
                # right side of its body's UNION (`_in_recursive_part`); in the anchor, in an
                # earlier UNION ALL branch and anywhere in an INTERSECT or EXCEPT body it is the
                # base table (DuckDB, measured: `WITH RECURSIVE claim AS (SELECT ... FROM claim
                # UNION ALL ...)` read the base `claim` in the anchor, and a hidden join key
                # went unread when the whole body was taken as the CTE: Codex's fourth review
                # of #170; the other two shapes, the ui lane's replay at 3e98092).
                itself = names[at:at + 1] if with_.args.get("recursive") and _in_recursive_part(table, last_cte) else []
                visible = names[:at] + itself
            else:
                visible = names
            for visible_name, cte in visible:
                if visible_name == name:
                    return cte
        child, node = node, node.parent
    return None


def _written_targets(ast: exp.Expression) -> list[exp.Table]:
    """The table nodes a write statement writes, located by position: INSERT's `this` (inside the
    column-list Schema when there is one), UPDATE's `this`, DELETE's `this` or its `tables`. Empty
    otherwise -- MERGE included: it reads its target and `_target_reads` does not model it, so its
    target must stay a missed read, and fail closed, rather than be excused."""
    if not isinstance(ast, (exp.Insert, exp.Update, exp.Delete)):
        return []
    found: list[exp.Table] = []
    for node in [ast.this, *(ast.args.get("tables") or [])]:
        if isinstance(node, exp.Schema):
            node = node.this
        if isinstance(node, exp.Table):
            found.append(node)
    return found


def insert_columns(ast: exp.Expression) -> list[exp.Identifier] | None:
    """The names of the columns an INSERT writes a value of its own into, as written, which name no `exp.Column` and
    so meet no rule a column meets: its column list (MySQL's `INSERT ... SET a = 1` parses into one), and the names a
    DuckDB `BY NAME` source gives its outputs, an alias or a column's own name, which DuckDB writes the columns of the
    same names (`_by_name_outputs`). None where it writes every column of its table: with no list it writes by
    position, and a `BY NAME` source with an output that is neither, or a set operation matching its branches by
    name, gives names not read here. `DEFAULT VALUES` writes each column's default, as a column a list leaves out gets
    one, so it writes no value of its own: no names. An upsert's conflict target and its update's SET items, and a
    RETURNING, are columns (`insert_clause_columns`). Not an INSERT: no names."""
    if not isinstance(ast, exp.Insert):
        return []
    names: list[exp.Identifier] | None = None
    if isinstance(ast.this, exp.Schema):
        names = list(ast.this.expressions)
        if not all(isinstance(name, exp.Identifier) for name in names):
            return None  # a list item that is no name: which column it writes is not read here
    if ast.args.get("by_name"):
        outputs = _by_name_outputs(ast.expression)
        if outputs is None:
            return None
        names = [*(names or []), *outputs]
    if names is None and ast.args.get("default"):
        return []
    return names


def table_and_columns_written(ast: exp.Expression) -> tuple[exp.Table | None, list[exp.Identifier] | None]:
    """The table an INSERT or an UPDATE writes (`_written_targets`), and the names of the columns it gives a value: those
    an INSERT writes (`insert_columns`), and those its ON CONFLICT or the UPDATE sets. None for the names where it may
    give every column one: an INSERT that lists none, DEFAULT VALUES, which DuckDB makes the values of, and a SET item
    whose left side is not a column or a list of columns, written as names. None for the table of any other statement,
    a MERGE among them, or of a target that is no table."""
    found = _written_targets(ast) if isinstance(ast, (exp.Insert, exp.Update)) else []
    if not found:
        return None, None
    names = None if ast.args.get("default") else insert_columns(ast)
    holder = ast if isinstance(ast, exp.Update) else ast.args.get("conflict")
    lefts = [item.this.unnest() for item in (holder.expressions if holder is not None else ())]
    sets = [each for left in lefts for each in (left.expressions if isinstance(left, exp.Tuple) else [left])]
    if names is None or not all(isinstance(each, exp.Column) for each in sets):
        return found[0], None
    return found[0], [*names, *(each.this for each in sets)]


def insert_target(ast: exp.Expression) -> exp.Table | None:
    """The table an INSERT writes (`_written_targets`); None for another statement, or a target that is no table."""
    found = _written_targets(ast) if isinstance(ast, exp.Insert) else []
    return found[0] if len(found) == 1 else None


def _within(node: exp.Expression, ancestor: exp.Expression | None) -> bool:
    while node is not None:
        if node is ancestor:
            return True
        node = node.parent
    return False


def insert_clause_query(ast: exp.Expression) -> exp.Expression | None:
    """The first query an INSERT holds in its own clauses -- outside its source query (`ast.expression`): in its
    RETURNING, its ON CONFLICT or its ON DUPLICATE KEY UPDATE -- or None. Such a query reads the row written or met
    through outer references no check binds where the statement reads no table, so the caller refuses it whole
    (measured on PostgreSQL 16: `INSERT ... SELECT 7, 'x' RETURNING (SELECT ssn)` returned the new row's ssn). DuckDB
    takes no query in a RETURNING at all. A VALUES list is a query there too, which sqlglot builds as no `exp.Query`
    where it stands bare in EXISTS, IN or ARRAY (`RETURNING EXISTS (VALUES (1))` on PostgreSQL); MySQL's `VALUES(note)`
    in ON DUPLICATE KEY UPDATE is a call, no VALUES list. Not an INSERT: None."""
    if not isinstance(ast, exp.Insert):
        return None
    return next((query for query in ast.find_all(exp.Query, exp.Values) if not _within(query, ast.expression)), None)


def insert_clause_columns(ast: exp.Expression, dialect: str | None, columns) -> list[tuple[exp.Column, bool]]:
    """Every column an INSERT names in its own clauses -- everything outside its source query (`ast.expression`): its
    conflict target and update (`excluded.x` too), its RETURNING -- each with whether it is bound to the table the INSERT
    writes, as a write's own clauses are bound (`write_clause_tables`). Each reads the row written or the row it meets,
    so each must be a column of the target: one bound to nothing is a name the snapshot does not know or a reference to
    the whole row (`RETURNING claim`, `claim::VARCHAR`), and the caller refuses it. `check_access` binds these columns
    too, but reads none where the statement reads no table, as a source of constants does not (`INSERT ... SELECT 1,
    'x' RETURNING ssn`), and the column policy's check reads them against the tables the statement reads, which a plain
    INSERT's target is not. A column of the source query is the source's, a set operation's ORDER BY among them; a
    query inside the own clauses is refused whole before these are read (`insert_clause_query`); a star is the shape
    check's. A lambda's own parameter is no column node (sqlglot reads it as an Identifier). Not an INSERT, or a
    target that is no one table: none."""
    target = insert_target(ast)
    if target is None:
        return []
    key = object_key(target)
    bound = write_clause_tables(ast, dialect, columns)
    return [(column, bound.get(id(column)) == key) for column in ast.find_all(exp.Column)
            if not _within(column, ast.expression) and not isinstance(column.this, exp.Star)]


# The projections whose output DuckDB may expand into several columns, each under a name of its own, so the alias
# written is not the name written: UNNEST of a STRUCT writes its fields (measured on DuckDB 1.5.4: `INSERT INTO t BY
# NAME SELECT id, UNNEST(s) AS note FROM src` writes width and height, note NULL).
_EXPANDING = tuple(c for c in (getattr(exp, n, None) for n in ("Explode", "ExplodeOuter", "Unnest", "Inline"))
                   if isinstance(c, type))


def _expands(projection: exp.Expression) -> bool:
    """Whether `projection` holds a node that may expand it into several outputs (`_EXPANDING`) outside any query nested
    in it: an UNNEST inside a scalar subquery expands that query's rows, not this projection (measured on DuckDB 1.5.4:
    `INSERT INTO sink BY NAME SELECT (SELECT unnest([7])) AS id` wrote id alone)."""
    return any(isinstance(node, _EXPANDING) for node in projection.walk(
        prune=lambda node: node is not projection and isinstance(node, exp.Query)))


def _by_name_outputs(source: exp.Expression | None) -> list[exp.Identifier] | None:
    """The name each output of a SELECT goes by, as written (an alias, else a column's own name), or None where an
    output has neither, may expand into several (`_EXPANDING`), or the source is no SELECT. A set operation's outputs go by its first branch's names, as
    `_projected_names` reads them, unless it matches its branches by name (`_by_name`), where they are every branch's:
    None (measured on DuckDB 1.5.4: `INSERT INTO t BY NAME (SELECT 7 AS id, 'n' AS note UNION ALL SELECT 6 AS x,
    'm' AS ssn)` writes 'm' to note; with `UNION ALL BY NAME` the second branch's ssn is written)."""
    while isinstance(source, (exp.Subquery, exp.Paren)):
        source = source.this
    if isinstance(source, exp.SetOperation):
        return None if _by_name(source) else _by_name_outputs(source.this)
    if not isinstance(source, exp.Select):
        return None
    names = []
    for projection in source.expressions:
        if _expands(projection):
            return None  # its output may be several columns of names not written here
        if isinstance(projection, exp.Alias) and isinstance(projection.args.get("alias"), exp.Identifier):
            names.append(projection.args["alias"])
        elif isinstance(projection, exp.Column) and isinstance(projection.this, exp.Identifier):
            names.append(projection.this)
        else:
            return None
    return names


def fields_as_members(ast: exp.Expression, dialect: str | None = None,
                      columns: dict[str, set[str]] | None = None, settled: set[int] | frozenset[int] = frozenset()):
    """Rewrite, in place, every column reference that reads a FIELD of another column into a
    field access over that column, so each column rule reads the column (M165).

    sqlglot reads a dotted name left to right as catalog, db, table and column, so
    `c.secret.status` is `Column(this=status, table=secret, db=c)` and `secret.status` is
    `Column(this=status, table=secret)`: the qualifier is the column and the name is its field.
    Every guard then saw a column called `status` qualified by something no scope defines, which
    `check_access` reads as a CTE or subquery and skips, and `check_cls` and the mask rewrite never
    saw `secret` at all. Measured on main `ec0ad7d`: with `secret` a DuckDB STRUCT or JSON column,
    or an Oracle JSON one, `SELECT c.secret.status FROM claim c` was approved and returned the
    field whether `secret` was left out of the grant, denied or masked, as did `secret.status`
    and a WHERE on it -- while `SELECT c.secret` was refused.

    So a reference whose qualifier names no source in its scope or an enclosing one becomes what
    sqlglot's own optimizer makes of it (`qualify_columns` turns such a column into a `Dot`):
    `c.secret.status` -> `Dot(Column(secret, table=c), status)` where `c` is a source, and
    `secret.status` -> `Dot(Column(secret), status)` where it is not. The base column then meets
    every rule a column meets, and a qualifier that names neither a source nor a column is an
    unknown column, refused, where before it was skipped. Renders to the same SQL.

    Names are compared as `dialect`, the engine, resolves them, so `C.id` against `claim c` is the
    source it names on Oracle and DuckDB alike. And on Oracle only the first form is a field:
    Oracle reads one only after a table alias -- `secret.status` and `claim.secret.status` are
    ORA-00904 without one, and `seq.NEXTVAL` is a sequence (all measured on 23) -- so there a
    reference not led by a source is left as written, as it was.

    Scope by scope, the sources each scope selects (a CTE no FROM names is no source there), the
    enclosing scopes' included for a correlated reference, and a write's targets in every scope: `build_scope` models the subqueries of a write, not the write,
    so `UPDATE scratch ... WHERE EXISTS (SELECT 1 FROM claim WHERE claim.id = scratch.id)` gives
    one scope, the subquery's, where `scratch` is no source. A column outside every scope, and
    every column of a statement whose scopes cannot be read, is read against every table, alias,
    CTE and subquery name in the statement, with `excluded` inside an ON CONFLICT clause.

    A reference led by a source with a source named further along it is refused instead, and
    returned, since the names do not settle which one the engine reads it through (Codex's review
    of #162). Both engines read `c.secret.status` as a field of `c.secret` with a source `secret`
    in the query, so leaving it a column of `secret` let a withheld `secret` be read; and DuckDB
    reads `s.claim.id` as schema `s`, table `claim`, with a source aliased `s` in the query, which
    Oracle calls ambiguous (ORA-00918; all measured). Two parts stay the source's column: there
    both engines read `secret.status` as the column of the source `secret`.

    On DuckDB a qualifier naming only an outer source, or a write's target, is refused as well
    when a nearer source has a column of that name (M167). DuckDB binds a qualifier scope by
    scope -- a source of that name, then a column of that name among the scope's sources -- before
    it looks outward, so in `SELECT (SELECT secret.status FROM claim) FROM other secret` it reads
    `claim.secret`, not `other.status` (measured, a write's subquery too); Oracle reads the outer
    source (measured on 23), so there nothing changes. `columns` is what the decider is told each
    table has (`known_columns`), and a subquery's or CTE's columns are its projection: `*` read
    through to every source its scope selects, `t.*` to `t` alone, EXCLUDE and RENAME applied
    (DuckDB folds their names too, measured), and a set operation through each branch. A scope
    whose sources share a name is refused on every engine: sqlglot cannot say which one a
    qualifier there names, and DuckDB runs one (`FROM claim c, (SELECT 1) c`).

    `settled`, where given, holds the `id` of each column whose whole name has been read already (`dotted.settle`).
    """
    # Each name a source can be known by, as written -> as the engine resolves it. A scope keys
    # its sources by the written text, so this is how a key is resolved.
    spelled: dict[str, set[str]] = {}
    for node in [*(a.this for a in ast.find_all(exp.TableAlias)),
                 *(t.this for t in ast.find_all(exp.Table))]:
        if isinstance(node, exp.Identifier) and node.name:
            spelled.setdefault(node.name, set()).add(resolve_identifier(node, dialect))

    def resolved(names) -> set[str]:
        return {r for name in names
                for r in spelled.get(name, {resolve(name, quoted=False, dialect=dialect)})}

    # Every name a statement selects from; a CTE's own name only where some FROM names it.
    every = {resolve_identifier(node, dialect)
             for node in [*(t.this for t in ast.find_all(exp.Table)),
                          *(a.this for a in ast.find_all(exp.TableAlias)
                            if not isinstance(a.parent, exp.CTE))]
             if isinstance(node, exp.Identifier) and node.name}
    upsert = every | {resolve("excluded", quoted=False, dialect=dialect)}
    # A write's FROM and USING items are sources too: sqlglot scopes an UPDATE's joined FROM as a
    # query over the group whose first item is no source of it, so `w.id` in `FROM wide w JOIN
    # other o ON w.id = o.id` read as a field of a column `w`.
    targets = {t.alias_or_name for t in [*_target_reads(ast), *_written_targets(ast),
                                         *(item for head in _write_from_heads(ast) for item in _chain_items(head))]}
    if isinstance(ast, exp.Merge):
        targets |= {node.alias_or_name for node in (ast.this, ast.args.get("using")) if node}
    targets = resolved(targets)
    known = {table: {resolve(name, quoted=False, dialect=dialect) for name in names}
             for table, names in (columns or {}).items()}

    def columns_of(source) -> set[str]:
        if isinstance(source, exp.Table):
            return set(known.get(object_key(source), ()))  # a copy: EXCLUDE edits it per source
        if _set_op_scopes(source):
            return set().union(*(columns_of(branch) for branch in _set_op_scopes(source)))
        found: set[str] = set()
        for select in source.expression.selects:
            star = select if isinstance(select, exp.Star) else (
                select.this if isinstance(select, exp.Column) and isinstance(select.this, exp.Star)
                else None)
            if star is None and isinstance(select, exp.Columns):
                star = exp.Star()  # COLUMNS(...) picks by pattern: read as everything (M169)
            if star is not None:
                # `t.*` is t's columns; `*` and a `t` naming nothing are every source's (M169).
                listed = _selected(source)

                def named(qualifier) -> list[str]:
                    return [name for name in listed
                            if not qualifier or resolved({name}) == resolved({qualifier})]

                picked = named(getattr(select, "table", None)) or list(listed)
                exposed = {name: columns_of(listed[name][1]) for name in picked}
                # An EXCLUDE or RENAME item applies to the source its qualifier names, else to
                # every source (measured: `EXCLUDE (c.secret) FROM claim c, claim k` keeps
                # k.secret, `EXCLUDE (secret)` drops both). REPLACE keeps every name.
                for item in star.args.get("except_") or ():
                    column = item if isinstance(item, exp.Column) else exp.Column(this=item)
                    for name in named(column.table):
                        exposed.get(name, set()).discard(resolve_identifier(column.this, dialect))
                # RENAME items (`old AS new`) all apply to the original names at once, so
                # `RENAME (id AS secret, secret AS s2)` still exposes `secret`; one naming a column
                # the picked source lacks is ignored, so `p.* RENAME (amount AS secret)` over
                # plain p exposes plain's `id` alone (both measured; Codex's reviews of #165).
                for name, columns in exposed.items():
                    renames = [(resolve(item.this.name, quoted=False, dialect=dialect),
                                resolve(item.alias, quoted=False, dialect=dialect))
                               for item in star.args.get("rename") or ()
                               if name in named(item.this.table)]
                    renames = [(old, new) for old, new in renames if old in columns]
                    exposed[name] = ((columns - {old for old, _ in renames})
                                     | {new for _, new in renames})
                found |= set().union(*exposed.values())
            elif (named := _projection_name(select, dialect)):
                found.add(named)
        return found

    binds_nearer = (dialect or "").lower() != "oracle"
    seen: set[int] = set(settled)
    root = _bound_root(ast, dialect)
    if root is not None and not _unscoped_ctes(ast, root):
        scopes = list(root.traverse())
        try:
            # Every source of each FROM, a SEMI or ANTI join's right side too (`_from_items`): a
            # qualifier naming one is the source's, whichever place may see it.
            selected = {id(scope): resolved(_from_items(scope)) for scope in scopes}
            # sqlglot 30.17+ gives an UPDATE/DELETE a parent scope that `root.traverse()` does not
            # yield, so a write's subquery chains up to it; include those parents so the chain walk
            # below does not KeyError. Their sources are the write's, already carried in `targets`,
            # so this adds only what the write scope itself selects (e.g. an UPDATE ... FROM) (M228).
            for scope in scopes:
                parent = scope.parent
                while parent is not None and id(parent) not in selected:
                    selected[id(parent)] = resolved(_from_items(parent))
                    parent = parent.parent
        except OptimizeError:
            # Two sources of one scope go by one name, which DuckDB runs (`FROM claim, claim`), so
            # which one a qualifier reads cannot be told: refused, not read as either.
            return _sources_share_a_name()
        for scope in scopes:
            chain = []
            enclosing = scope
            while enclosing is not None:
                chain.append(enclosing)
                enclosing = enclosing.parent
            levels = [selected[id(level)] for level in chain]
            names = set(targets).union(*levels)
            for column in list(getattr(scope, "columns", ())):
                # Once, in the nearest scope that lists it. sqlglot lists a subquery's external
                # columns in the enclosing scope too, and calls `D.secret` external when the
                # source is `d`, matching the alias as written; read again against the outer
                # sources it became a field of a column `D` (M166).
                if id(column) in seen:
                    continue
                seen.add(id(column))
                refused = (_nearer_column(column, chain, levels, targets, columns_of, dialect)
                           if binds_nearer else None) or _as_member(column, names, dialect)
                if refused is not None:
                    return refused
    for column in list(ast.find_all(exp.Column)):
        if id(column) not in seen:
            in_upsert = column.find_ancestor(exp.OnConflict) is not None
            refused = _as_member(column, upsert if in_upsert else every, dialect)
            if refused is not None:
                return refused
    return None


def _as_member(column: exp.Column, sources: set[str], dialect: str | None):
    if not column.table:
        return None
    parts = [column.args[key] for key in ("catalog", "db", "table") if column.args.get(key)]
    named = [resolve_identifier(part, dialect) in sources for part in parts]
    if named[0] and len(parts) > 1:
        if any(named[1:]):
            return _two_readings(column, parts[named.index(True, 1)].name, dialect)
        base = exp.Column(this=parts[1].copy(), table=parts[0].copy())  # alias.column.field
        fields = parts[2:]
    elif named[-1]:
        return None  # a column of the source its qualifier names
    elif (dialect or "").lower() == "oracle":
        return None  # not a field on Oracle, see `fields_as_members`
    else:
        base = exp.Column(this=parts[0].copy())  # column.field
        fields = parts[1:]
    member: exp.Expression = base
    for field in [*fields, column.this]:
        member = exp.Dot(this=member, expression=field.copy())
    column.replace(member)
    return None


def _nearer_column(column: exp.Column, chain, levels, targets, columns_of, dialect: str | None):
    """A qualifier naming only a source beyond the nearest scope, where a nearer source has a
    column of that name, refused: DuckDB reads it as that column (M167, `fields_as_members`)."""
    if not column.table:
        return None
    lead = column.parts[0]
    name = resolve_identifier(lead, dialect)
    for depth, level in enumerate(levels):
        if name in level:
            nearer = chain[:depth]
            break
    else:
        if name not in targets:
            return None  # names no source: a field of a column, rewritten as one
        nearer = chain  # a write's target, outside every scope `build_scope` models
    for scope in nearer:
        for _, source in _from_items(scope).values():
            if name in columns_of(source):
                from mnemiq.sql.verdict import Refusal, RefusalCode

                return Refusal(
                    code=RefusalCode.UNKNOWN_COLUMN,
                    message=(f"{column.sql(dialect=dialect)!r} can be read two ways here: through "
                             f"the source {lead.name!r} outside this subquery, or as a field of a "
                             f"column {lead.name!r} of a table inside it. Give that source "
                             "another alias, so that it reads one way."),
                    subject=lead.name,
                )
    return None


def _sources_share_a_name():
    from mnemiq.sql.verdict import Refusal, RefusalCode

    return Refusal(
        code=RefusalCode.UNMODELLED_SOURCE,
        message=("Two sources in one FROM go by the same name here, so which one a reference "
                 "reads cannot be told. Give each source its own alias."),
        subject=None,
    )


class KnownColumns(dict):
    """A schema, table key to column names, that also says which tables it lists in full:
    `complete` holds the policy schema's tables, every column of the snapshot's (M181). A table
    listed in full that lacks a name does not have it; one listed from the grant alone may hide
    it. `stored` is each table's names as a catalog stores them, the grant's and the policy
    schema's, without the spelling a deny or a mask gives a name, which may be another spelling
    of a stored one; None where every name listed is one."""

    complete: frozenset[str] = frozenset()
    stored: dict[str, set[str]] | None = None
    schemas: dict[str, str] = {}  # a federation's registry: the schema each catalog's tables are in
    types: dict[str, dict[str, str]] = {}  # each column's declared type, by table, as the snapshot has them


def known_columns(visible, policy=None, registry: dict[str, str] | None = None, types=None) -> KnownColumns:
    """Every column the decider is told a table has: the grant's, and the policy's (M167)."""
    known = KnownColumns({table: set(names) for table, names in (visible or {}).items()})
    known.schemas, known.types = registry or {}, types or (policy.policy_types if policy is not None else {})
    if policy is not None:
        for table, names in (policy.policy_schema or {}).items():
            known.setdefault(table, set()).update(names)
        known.stored = {table: set(names) for table, names in known.items()}
        for table, name in (*policy.denied, *policy.masked):
            known.setdefault(table, set()).add(name)
        known.complete = frozenset(policy.policy_schema or {})
    return known


def _two_readings(column: exp.Column, other: str, dialect: str | None):
    """A reference led by a source with another source named further along it, refused (Codex's
    review of #162): which one the engine reads it through is not settled by the names."""
    from mnemiq.sql.verdict import Refusal, RefusalCode

    return Refusal(
        code=RefusalCode.UNKNOWN_COLUMN,
        message=(f"{column.sql(dialect=dialect)!r} can be read two ways here: as a field of a column of "
                 f"{column.parts[0].name!r}, or through {other!r}, which this query also names. "
                 f"Give {other!r} another alias, so that it reads one way."),
        subject=other,
    )


# What a derived source exposes under a name: ("table", key) binds the column to a base table,
# `_NAMED` says the source's own projection names it (checked in that scope), ("first", key) is
# the fail-closed answer for a name no schema lists under a star (that table's check refuses it
# as unknown), and None says nothing here exposes it, so the next scope out may (M182).
_NAMED = ("named",)


def _star_of(projection: exp.Expression) -> exp.Star | None:
    """The star a projection is, qualified or not, COLUMNS(...) read as one (M169), an alias
    template over it too (`check_shape` refuses that one; here it still expands the sources)."""
    if isinstance(projection, exp.Alias) and isinstance(projection.this, (exp.Columns, exp.Star)):
        projection = projection.this
    if isinstance(projection, exp.Star):
        return projection
    if isinstance(projection, exp.Column) and isinstance(projection.this, exp.Star):
        return projection.this
    if isinstance(projection, exp.Columns):
        return projection.this if isinstance(projection.this, exp.Star) else exp.Star()
    return None


def _columns_pattern(projection: exp.Expression) -> str | None:
    """The regular expression a `COLUMNS('...')` projection picks columns by, else None (a
    `COLUMNS(*)`, a lambda, or no COLUMNS at all)."""
    if isinstance(projection, exp.Alias):
        projection = projection.this
    if isinstance(projection, exp.Columns) and isinstance(projection.this, exp.Literal) \
            and projection.this.is_string:
        return projection.this.this
    return None


_REGEX_LOCK = threading.Lock()
_REGEX_READER = None


def _pattern_picks(pattern: str, candidates) -> bool:
    """Whether DuckDB's `COLUMNS('regex')` picks a column of one of these stored spellings,
    asked of DuckDB's own regular expressions (RE2, through `regexp_matches`, which `COLUMNS`
    uses: a search, case kept; measured: `COLUMNS('i')` picks `id`, `COLUMNS('ID')` nothing),
    never of Python's, which read some patterns differently (the review gate on #167). Any
    error, DuckDB's refusal of the pattern among them, reads as picking, fail-closed. Only a
    stored spelling can be asked: a derived source's output names are known folded alone, so a
    pattern over one keeps the whole-star reading (the gate: a case-folding stand-in can be
    switched off by an inline flag in the pattern)."""
    global _REGEX_READER
    try:
        from mnemiq.duckdb_extensions import connect_duckdb

        with paused(), _REGEX_LOCK:  # a shared reader's wait is not the decider's work (M227)
            if _REGEX_READER is None:
                _REGEX_READER = connect_duckdb(local_only=True)
            for candidate in candidates:
                row = _REGEX_READER.execute("SELECT regexp_matches($1, $2)",
                                            [candidate, pattern]).fetchone()
                if row is not None and row[0]:
                    return True
        return False
    except Exception:  # noqa: BLE001 -- unsure: the pattern may pick it
        return True


def _stored_matches(stored: str, name: str, dialect: str | None) -> bool:
    """Whether a stored column spelling is the one a resolved reference name reads."""
    if rules_for(dialect).quoting_preserves_case:
        return stored == name
    return resolve_stored(stored, dialect) == name or stored == name


def _schema_lists(columns, key: str, column: exp.Column, dialect: str | None, index=None) -> bool:
    """Whether the schema lists table `key` with a column the engine reads the reference's name as
    (`identifiers.columns_read`, the grant check's reading too): the name read as the engine reads
    it, an unquoted one folded and a quoted one as written, against the stored names as the engine
    reads them. On PostgreSQL an unquoted `Ssn` is held by a table with a column ssn and by none
    whose column is `"Ssn"` alone, so it binds where PostgreSQL binds it, in another source of the
    FROM or an enclosing query's where that one has ssn; on Oracle the reading Oracle's binding
    (`oracle_bindings`) makes too. A node that is no name (a star) names no column here.

    A name the engine's rules leave unread (`identifiers.resolve_exactly` is None: on Oracle, a letter it may fold
    another way) cannot be told absent: it is held by a table listing it as the rules keep it, as it was before, so
    it binds no further out on a reading nobody measured; `check_access` refuses it (`_unmeasured_name`).

    On an engine whose rules this package does not hold (`identifiers.reads_column_names`), MySQL among them, the name
    as written against the stored names as they are, whatever node holds it, as before: MySQL parses `c."Amount"` with
    a string where the name stands.

    `index`, where given, is `identifiers.column_index` of `columns[key]`, built once by a caller binding many names
    against the table (`_WriteSources`): each name is then one lookup, to the same answers."""
    if columns is None or key not in columns:
        return False
    if not reads_column_names(dialect):
        return column.name in columns[key]
    if not isinstance(column.this, exp.Identifier):
        return False
    quoted = bool(column.this.args.get("quoted"))
    if index is not None:
        if columns_read_in(column.name, quoted=quoted, index=index, dialect=dialect):
            return True
        # The index's keys are the stored names as `resolve` reads them, quoted: the set the scan below builds.
        return resolve_exactly(column.name, quoted=quoted, dialect=dialect) is None and resolve(
            column.name, quoted=quoted, dialect=dialect) in index
    if columns_read(column.name, quoted=quoted, stored=columns[key], dialect=dialect):
        return True
    return resolve_exactly(column.name, quoted=quoted, dialect=dialect) is None and resolve(
        column.name, quoted=quoted, dialect=dialect) in {resolve(n, quoted=True, dialect=dialect) for n in columns[key]}


def _names_item(item: exp.Expression, name: str, dialect: str | None) -> bool:
    identifier = item.this if isinstance(item, exp.Column) else item
    return resolve_identifier(identifier, dialect) == name


def _item_sources(item: exp.Expression, picked: list[str], dialect: str | None, scope) -> list[str]:
    """The picked sources an EXCLUDE, RENAME or REPLACE item applies to: its qualifier's, else
    every one (measured for EXCLUDE: `EXCLUDE (c.secret) FROM claim c, claim k` keeps k.secret)."""
    qualifier = (resolve_identifier(item.args.get("table"), dialect)
                 if isinstance(item, exp.Column) else None)
    if not qualifier:
        return picked
    return [source for source in picked if _named_by(scope, source, qualifier, dialect)]


def _source_name(scope, source: str, dialect: str | None) -> str | None:
    """The name the source `source` of `scope`'s FROM (`_from_items`) is read by, as the engine
    resolves it: its alias as written, quoted or not, else its table's own name; None for a derived
    table with no alias. sqlglot keys a scope's sources by the text written and drops the quoting,
    and the same text quoted and unquoted is two names on PostgreSQL and Oracle, so the key alone
    cannot say."""
    node = _from_items(scope)[source][0]
    return entry_name(node if isinstance(node, exp.Table) else _from_entry(node), dialect)


def _named_by(scope, source: str, qualifier: str | None, dialect: str | None) -> bool:
    """Whether `qualifier`, resolved, names the selected source `source` of `scope`: by the source's
    own name exactly (`_source_name`), so on PostgreSQL `o` names `claim o` and not `other "O"`,
    and on DuckDB, which folds quoted names, both."""
    return qualifier is not None and _source_name(scope, source, dialect) == qualifier


def goes_by(entry: exp.Expression, qualifier: list[exp.Expression], dialect: str | None, columns,
            base: bool = True) -> bool | None:
    """Whether the FROM entry `entry` goes by the `qualifier` of a name, its parts in order: yes, no, or None where that
    cannot be told. By no part, every one does; by one, the one of that name. More parts are those of a table's own
    name, so only a table read under it has them (`base`: no derived table and no WITH query), never one given an alias
    (measured on DuckDB 1.5 and PostgreSQL 16, which pass over each of these to the table further out; SQLite reads
    `main.t.x` from `claim AS t`). Every part is compared: a federation's table, written `fa.o`, has the schema its
    catalog is registered with (`KnownColumns.schemas`); a map made without them answers None where a name's schema would
    decide, so every check of the statement is given the one map that has them. What nothing says of a table's name cannot
    be told, a part that is a catalog the schema lists tables of aside."""
    if not qualifier:
        return True
    if resolve_identifier(qualifier[-1], dialect) != entry_name(entry, dialect):
        return False
    asked = [resolve_identifier(part, dialect) for part in qualifier[:-1]]
    if not asked:
        return True
    if not base or not isinstance(entry, exp.Table) or (
            entry.args.get("alias") is not None and (dialect or "").lower() != "sqlite"):
        return False
    held = [resolve_identifier(part, dialect) for part in entry.parts[:-1]]
    schemas = {resolve(catalog, quoted=True, dialect=dialect): resolve(schema, quoted=True, dialect=dialect)
               for catalog, schema in getattr(columns, "schemas", {}).items()}
    if len(held) == 1 and held[0] in schemas:
        held.append(schemas[held[0]])
    if len(held) == 2:
        return asked in (held, held[:1], held[1:])
    if asked == held:
        return True
    catalogs = {resolve(key.partition(".")[0], quoted=True, dialect=dialect) for key in columns or () if "." in key}
    told = held and held not in (asked[:1], asked[1:]) and (len(asked) > 1 or asked[0] in catalogs)
    return False if told else None


# The qualifier `_qualifier_in` gives a name written in full that no item of a scope's FROM has: no item goes by it.
_ELSEWHERE = "\0elsewhere"


def _qualifier_in(scope, column: exp.Column, dialect: str | None, columns) -> str | None:
    """The qualifier of `column` as `scope` reads it, resolved; `_ELSEWHERE` where what goes by it in `scope`'s FROM is
    not the table that the name written with a catalog or a schema names (`goes_by`): every engine measured passes
    over such an item, to the table of that name further out."""
    name = resolve_identifier(column.args.get("table"), dialect)
    if column.args.get("db") is None:
        return name
    named = [entry for held, entry, _ in level_sources(scope, dialect) if held == name]
    if not named or any(goes_by(entry, column.parts[:-1], dialect, columns, base_key(scope, entry, dialect) is not None)
                        is not False for entry in named):
        return name
    return _ELSEWHERE


def shared_names(scope, dialect: str | None) -> set[str]:
    """The names two or more sources of `scope` go by, as the engine resolves names: one alias
    written twice (`"O"` and `o` on DuckDB and Oracle, `"o"` and `O` on PostgreSQL). A qualifier
    naming one is ambiguous: DuckDB and Oracle refuse the reference, PostgreSQL the statement
    (measured on DuckDB 1.5, Oracle Free 23 and PostgreSQL 16)."""
    counts: dict[str, int] = {}
    nodes = {id(node): node for node in [*scope.tables, *scope.derived_tables, *scope.udtfs]}
    for node in nodes.values():
        alias = node.args.get("alias")
        name = resolve_identifier(alias if alias is not None and alias.this is not None
                                  else (node.this if isinstance(node, exp.Table) else None), dialect)
        if name is not None:
            counts[name] = counts.get(name, 0) + 1
    return {name for name, count in counts.items() if count > 1}


# The owner `column_tables` reports for a column read through a qualifier more than one source of
# its scope goes by (`shared_names`), or through a star so qualified: no table, a refusal.
# `check_access` refuses it outright, and `candidate_tables` reads it as every referenced table.
AMBIGUOUS_SOURCE = "\0ambiguous-source"
# The owner `column_tables` reports for a column read through a star whose qualifier names no source
# of the star's own scope: no table, a refusal, read by every check as `AMBIGUOUS_SOURCE` is.
UNBOUND_SOURCE = "\0unbound-source"


# The owner `column_tables` reports for a bare name the engine may read two ways, which no qualifier settles: as an
# output alias or a derived source's row of an enclosing query while another reading is in reach, or inside a call
# sqlglot does not model, which may aggregate (`_read_at`, `_read_in_its_own_select`): no table, a refusal.
TWO_READINGS = "\0two-readings"


# The owner `column_tables` reports for a name read where a source of its FROM that holds the bare
# name, or goes by its qualifier, cannot be seen (`_sight`): no table, a refusal. Every engine
# measured binds such a name past that source, to an enclosing query, so which column it reads
# there is the engine's choice, not the source's.
INVISIBLE_SOURCE = "\0invisible-source"


# The owner `column_tables` reports, on PostgreSQL, for a qualified name whose nearest source of its qualifier's name
# (a derived table, a WITH query or a LATERAL over a query) surely does not have the column (`_known_to_lack`):
# PostgreSQL reads a qualified name from the nearest source of that name alone and fails it there (measured on 16),
# so no source has it: no table, a refusal.
NOT_IN_THE_NEAREST = "\0not-in-the-nearest"


# The owner `column_tables` reports for a name that would be read past a source that does not show the column among the
# names this can tell, but has a projection the engine names itself by a name this cannot tell, or an output list this
# cannot enumerate at all (`_may_be_engine_named`): the nearest source of a qualifier's name, or for a bare name a
# source of a query the walk passes. The engine may read the name there, so it is read past that source nowhere: no
# table, a refusal.
UNTOLD_OUTPUT = "\0untold-output"


# Every owner `column_tables` reports for a column it binds to no one table, each a refusal that `check_access` words.
NO_ONE_TABLE = (AMBIGUOUS_SOURCE, UNBOUND_SOURCE, INVISIBLE_SOURCE, TWO_READINGS, NOT_IN_THE_NEAREST, UNTOLD_OUTPUT)


def _known_to_lack(source, column: exp.Column, columns, dialect: str | None) -> bool:
    """Whether a derived table, a WITH query or a LATERAL over a query surely has no column of the name: its output
    names can all be told (`_output_names`, none the engine names itself) and none is it. A VALUES list or a function,
    whose names are not read here, may have it."""
    expression = getattr(source, "expression", None)
    if isinstance(source, exp.Expression) or not isinstance(expression, (exp.Select, exp.SetOperation, exp.Lateral)):
        return False
    names = _output_names(source, columns, dialect, frozenset())
    return names is not None and _ENGINE_NAMED not in names and _UNTOLD not in names \
        and resolve_identifier(column.this, dialect) not in names


def _nearest_alone(dialect: str | None) -> bool:
    """Whether the engine reads a qualified name from the nearest source of its qualifier's name alone, never past it
    to an enclosing one (PostgreSQL, measured on 16; DuckDB, SQLite and Oracle read past it where it lacks the
    column)."""
    return (dialect or "").lower() in ("postgres", "postgresql")


# The owner `column_tables` reports for a column the engine named itself, a duplicate output
# renamed `name_1`: no table, a refusal. `check_access` refuses it outright; no listed column
# can carry it, and a table binding is not fail-closed where some table happens to have a column
# of the generated name (Codex's fifth review of #167: `wide.secret_1`, granted, let `d.secret_1`
# over `(SELECT 'SAFE' AS secret, c.* FROM wide w CROSS JOIN claim c) d` read claim's secret).
GENERATED_NAME = "\0generated-name"
# A projection with no alias, named by the engine itself (`?column?`, a literal's text): the
# name no reference spells, holding the position among a derived output's names.
_ENGINE_NAMED = "\0engine-named"
# A projection whose name the engine gives it is not known here (`_engine_name`): it may be any name.
_UNTOLD = "\0untold"
# Where `column_tables` places a bare name the joins of its scope merge into one column (`_merged_key`): read
# from no one FROM item, so no qualifier names what the engine reads.
MERGED = "\0merged"
# The source of a FROM entry whose name as written another entry of its scope shares (`_exposed_by`).
_ALIKE = object()


def _exposed(source, column: exp.Column, columns, dialect: str | None, trail: list | None = None):
    """What a derived source exposes under a column's name, DuckDB's renaming of duplicate
    output names allowed for. A later column of a name an earlier output already took is
    renamed `name_1`, `name_2`, ... by rules of collision no name-based reading follows exactly
    (measured: `(SELECT 'SAFE' AS secret, * FROM claim) d` exposes claim's secret as `secret_1`;
    an explicit `secret_1` after it is itself renamed; a taken `secret_1` moves the next to
    `secret_2`; Codex's fourth review of #167 and the gate read a withheld column through each).
    So a name of that form is read as the engine's own wherever the derived output carries its
    base name twice (the engine renames only a duplicate), or where the output's names cannot
    be told: `GENERATED_NAME`, which is refused. A name of that form over an output that
    carries the base once or never is an honest column, read directly (the ui lane's replay:
    `end_hour_24` beside one `end_hour` was refused, and nothing was renamed). `trail`, where given, as
    `_exposure` fills it."""
    suffixed = re.fullmatch(r"(.+)_([1-9]\d*)", column.name)
    if suffixed is not None:
        names = _output_names(source, columns, dialect, frozenset())
        base = resolve(suffixed[1], quoted=bool(column.this.args.get("quoted")), dialect=dialect)
        if names is None or names.count(base) > 1 or _ENGINE_NAMED in names or _UNTOLD in names:
            # A projection the engine names itself may twin a column's name (DuckDB names
            # `(secret)` `secret`: the review gate on the fourth commit of #180, where
            # `(SELECT 'SAFE' AS secret, (secret) FROM claim) d` read the hidden column as
            # `d.secret_1`), so a `_N` reference beside one is the engine's own, fail-closed.
            return ("table", GENERATED_NAME)
    name = resolve_identifier(column.this, dialect)
    return _exposure(source, name, column, columns, dialect, frozenset(), trail=trail)


def _projection_name(projection: exp.Expression, dialect: str | None) -> str | None:
    """The name a projection exposes, resolved as the engine resolves it, its quoting kept: on
    Postgres and Oracle `1 AS "SECRET"` exposes `SECRET`, not `secret`, and read folded as if
    unquoted it let `SELECT (SELECT secret FROM (SELECT 1 AS "SECRET") d) FROM claim` pass as
    the alias where Postgres binds `secret` outward, to the hidden claim.secret (measured on
    Postgres 16: the hidden values returned; Codex's fifth review of #178, M209), and refused
    `"SECRET"` referenced as written as unknown. A bare column projection exposes its own name
    the same way. Any other projection exposes no name here: the engine names it itself, and
    not as sqlglot's `alias_or_name` does (`(SELECT 'secret') d` is `secret` to sqlglot,
    `?column?` to Postgres and `'secret'` to DuckDB and SQLite, each of which binds a bare
    `secret` outward past d to the hidden claim.secret, measured; MySQL alone names the
    literal `secret`), so read by that name the walk stopped at d and the hidden column was
    read on three engines (Codex's first review of #180). Unnamed here, the reference binds
    past the source as the engine binds it, and a reference to the engine's own name for such
    a projection (`d.max` on Postgres; `secret` for the literal on MySQL, which alone names it
    so) is not read as the source's: fail-closed, a refusal there. DuckDB names a parenthesised
    column `(secret)` `secret`, so among a derived output's names such a projection may twin a
    column's name, and a `_N` reference beside one is read as the engine's own and refused (the
    gate's second round on the fourth commit). The readers of a
    derived output's names here go through it, the exposure walk, the generated-name rule and
    the member check (a RENAME's names stay folded, DuckDB's syntax, where quoting folds; the
    value check matches projections its own way, #178): read folded by the generated-name rule, `(SELECT
    1 AS "SECRET", 2 AS secret, secret_1 FROM claim) d` carried `secret` twice on Postgres and
    the honest `d.secret_1` was refused; read folded by the member check, a source named
    `secret` beside that `d` was refused as readable two ways (the review gate on the first
    commit).

    Measured since, each engine's own name for a projection with no alias (`_engine_name`) is read as its name where
    it is measured: a parenthesised column is that column's name on DuckDB, SQLite, PostgreSQL and Oracle, so
    `(SELECT (id) FROM line_item) d` exposes `id` as the engine reads `d.id` there."""
    if isinstance(projection, exp.Alias):
        return resolve_identifier(projection.args.get("alias"), dialect)
    return _engine_name(projection, dialect)


# The engines whose names for a projection with no alias are measured (`_engine_name`), each shape on each of them, and
# held to them by a test that runs every shape on every one and reads the name the engine gives it.
_NAMING_MEASURED = frozenset({"duckdb", "sqlite", "postgres", "postgresql", "oracle"})
# The calls whose names are measured: PostgreSQL names each by its function; DuckDB, SQLite and Oracle by a text with
# its parentheses, which no reference without quotes spells.
_NAMED_CALLS = {exp.Count: "count", exp.Max: "max", exp.Min: "min", exp.Sum: "sum", exp.Avg: "avg",
                exp.Coalesce: "coalesce", exp.Lower: "lower", exp.Upper: "upper"}
# A literal, a negation and arithmetic: `?column?` on PostgreSQL; on DuckDB, SQLite and Oracle a text no reference
# without quotes spells (`1`, `'x'`, `(qty + 1)`).
_ARITHMETIC = (exp.Literal, exp.Neg, exp.Add, exp.Sub, exp.Mul, exp.Div)
# A name a reference can write without quotes.
_PLAIN_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_$#]*")


def _engine_name(projection: exp.Expression, dialect: str | None) -> str | None:
    """The name the engine gives a projection with no alias, resolved as it resolves names, for the shapes measured on
    it alone (DuckDB 1.5, SQLite, PostgreSQL 16 and Oracle Free 23):
    - a column, inside any parentheses: that column's name, on each;
    - on DuckDB, a field read off a column path (`s.f`, `t.s.f`, `s.g.h`, which `fields_as_members` makes field
      accesses): the field's name;
    - on PostgreSQL, a cast of a column: the column's name; a CASE with no ELSE, or one PostgreSQL names no name of its
      own (`_postgres_case_name`): `case`; a call of `_NAMED_CALLS`: its function's name; a literal, TRUE, FALSE,
      NULL, a negation or arithmetic: `?column?`;
    - on DuckDB, SQLite and Oracle, a call of `_NAMED_CALLS`, a literal, a negation, arithmetic or a cast, and on
      DuckDB and SQLite a CASE: a text no reference without quotes spells, None. (Oracle names a projection by its text
      with the spaces taken out, so `CASE qty WHEN 1 THEN label END` is the one word `CASEQTYWHEN1THENLABELEND`.)
    Every other shape is `_UNTOLD`, its name not known here, which may be any: a field read off anything but a column
    path, a window, an aggregate with a FILTER, TRIM, a scalar subquery, TRUE or NULL on DuckDB, SQLite and Oracle, a
    cast of anything but a column and a CASE with any other ELSE on PostgreSQL, a CASE on Oracle, any call not listed.
    Each engine names some of these by a name a reference spells, and not the one their text suggests (TRIM is `btrim`
    on PostgreSQL, a cast of a CASE the type's name, a CASE whose ELSE is a column that column's name, TRUE is
    `CAST('t' AS BOOLEAN)` on DuckDB, `(s).f` its text there). On an engine not measured, any projection but a column
    outside parentheses is `_UNTOLD`."""
    engine = (dialect or "").lower()
    measured = engine in _NAMING_MEASURED
    node = projection
    while measured and isinstance(node, exp.Paren):
        node = node.this
    if isinstance(node, exp.Column) and isinstance(node.this, exp.Identifier):
        return resolve_identifier(node.this, dialect)
    if not measured:
        return _UNTOLD
    if engine == "duckdb" and isinstance(node, exp.Dot) and isinstance(node.expression, exp.Identifier):
        path = node.this
        while isinstance(path, exp.Dot):
            path = path.this
        return resolve_identifier(node.expression, dialect) if isinstance(path, exp.Column) \
            and isinstance(path.this, exp.Identifier) else _UNTOLD
    if engine in ("postgres", "postgresql"):
        if isinstance(node, (exp.Cast, exp.TryCast)):
            operand = node.this
            while isinstance(operand, exp.Paren):
                operand = operand.this
            return resolve_identifier(operand.this, dialect) if isinstance(operand, exp.Column) \
                and isinstance(operand.this, exp.Identifier) else _UNTOLD
        if isinstance(node, exp.Case):
            return _postgres_case_name(node)
        if type(node) in _NAMED_CALLS:
            return _NAMED_CALLS[type(node)]
        return "?column?" if isinstance(node, (*_ARITHMETIC, exp.Boolean, exp.Null)) else _UNTOLD
    if type(node) in _NAMED_CALLS or isinstance(node, (*_ARITHMETIC, exp.Cast, exp.TryCast)) \
            or (isinstance(node, exp.Case) and engine != "oracle"):
        return None
    return _UNTOLD


def _postgres_case_name(case: exp.Case) -> str:
    """PostgreSQL's name for a CASE: the name of its ELSE where PostgreSQL gives that ELSE a name of its own (a column,
    a call, a cast of either, a CASE that has one: `ELSE label` is `label`, measured on 16), else `case`. `case` where
    the ELSE is one PostgreSQL names `?column?` (a literal, TRUE, FALSE, NULL, a negation, arithmetic), a CASE named
    `case`, or none; `_UNTOLD` for any other ELSE, whose name this does not follow."""
    default = case.args.get("default")
    while isinstance(default, exp.Paren):
        default = default.this
    if default is None or isinstance(default, (*_ARITHMETIC, exp.Boolean, exp.Null)):
        return "case"
    if isinstance(default, exp.Case) and _postgres_case_name(default) == "case":
        return "case"
    return _UNTOLD


def _may_be_engine_named(source, column: exp.Column, columns, dialect: str | None) -> bool:
    """Whether a derived table, a WITH query or a LATERAL over a query may have a column of `column`'s name that this
    cannot tell, which the engine then reads there: an output list this cannot enumerate (`_output_names` None: a
    COLUMNS pattern, over a derived source or as a lambda, a star over a source whose names are not known, its EXCLUDE
    or RENAME, a recursive reference), a projection whose name the engine gives is not known here (`_UNTOLD`), or one
    the engine names by a text no reference without quotes spells where the name is not one word a reference writes
    without quotes, as such a text may be."""
    expression = getattr(source, "expression", None)
    if isinstance(source, exp.Expression) or not isinstance(expression, (exp.Select, exp.SetOperation, exp.Lateral)):
        return False
    names = _output_names(source, columns, dialect, frozenset())
    if names is None:
        return True
    return _UNTOLD in names or (_ENGINE_NAMED in names
                                and not _PLAIN_NAME.fullmatch(resolve_identifier(column.this, dialect) or ""))


def _past_untold(scope, column: exp.Column, columns, dialect: str | None, seen=None, came_from=None):
    """`UNTOLD_OUTPUT` where a bare name not found among the names this can tell in `scope`'s FROM would be read past
    it, but a source there (of those `seen`, where given; the one the walk comes from aside) may have a column of the
    name that this cannot tell (`_may_be_engine_named`), which the engine then reads; else None."""
    for key, (_, source) in _from_items(scope).items():
        if source is came_from or (seen is not None and key not in seen):
            continue
        if _may_be_engine_named(source, column, columns, dialect):
            return ("table", UNTOLD_OUTPUT)
    return None


def _named_by_the_engine(source, name: str, dialect: str | None, seen: frozenset[int] = frozenset()) -> bool:
    """Whether a derived source, a WITH query or a LATERAL over a query may expose `name` through a projection with no
    alias that the engine names itself (`_engine_name`), not through a name the statement writes (an alias, a column,
    a column list): read through each star into every query under it."""
    expression = getattr(source, "expression", None)
    if expression is None or id(source) in seen:
        return False
    seen = seen | {id(source)}
    listed = _column_list(source, dialect) or ()
    if name in listed:
        return False
    if isinstance(expression, exp.Lateral):
        inner = _lateral_inner(source)
        return inner is not None and _named_by_the_engine(inner, name, dialect, seen)
    if _set_op_scopes(source):
        return _named_by_the_engine(_set_op_scopes(source)[0], name, dialect, seen)
    if not isinstance(expression, exp.Select):
        return False
    for position, projection in enumerate(expression.selects):
        if position < len(listed):
            continue
        if _star_of(projection) is not None:
            if any(_named_by_the_engine(inner, name, dialect, seen) for _, inner in _selected(source).values()
                   if not isinstance(inner, exp.Table)):
                return True
        elif not isinstance(projection, (exp.Alias, exp.Column)) and _projection_name(projection, dialect) == name:
            return True
    return False


def _from_entry(node: exp.Expression) -> exp.Expression:
    """The FROM entry a selected source's node is: sqlglot hands a derived table's query, held in its Subquery, and
    the entry is the nearest Subquery around it with an alias, or the outermost one with none. Never past an alias: a
    derived table first in a parenthesised join sits in the join's alias-less parentheses, which are no entry of it."""
    while node.args.get("alias") is None and isinstance(node.parent, exp.Subquery):
        node = node.parent
    return node


def _in_from_order(scope) -> list[str]:
    """The scope's selected sources in FROM order, as the engine lists a star's columns (M215).
    sqlglot's `selected_sources` lists base tables before derived ones, so a star over `(SELECT *
    FROM h) a JOIN t` was walked t first and `q.doc` bound to t's doc, where DuckDB lists a's
    columns first and reads h's hidden doc, under the complete schema too. A parenthesised join
    group is an alias-less Subquery wrapping the group's first item, which carries the group's
    joins, as the value check reads it. The walk reads the FROM and JOIN nodes sqlglot builds the
    sources from, so it names the same set (measured over groups, LATERAL, VALUES, UNNEST, table
    functions and an alias-less derived table); a source it did not place follows the rest."""
    order: list[str] = []

    def visit(node: exp.Expression) -> None:
        if isinstance(node, exp.Subquery) and not node.alias and isinstance(node.this, (exp.Table, exp.Subquery)):
            visit(node.this)
        else:
            order.append(node.alias_or_name)
        for join in node.args.get("joins") or ():
            visit(join.this)

    select = scope.expression
    if isinstance(select.args.get("from_"), exp.From):
        visit(select.args["from_"].this)
    for join in select.args.get("joins") or ():
        visit(join.this)
    sources = _selected(scope)
    placed = [source for source in dict.fromkeys(order) if source in sources]
    return placed + [source for source in sources if source not in placed]


def _exposure(scope, name: str, column: exp.Column, columns, dialect: str | None,
              seen: frozenset[int], listed: tuple[str, ...] | None = None, trail: list | None = None):
    """What `scope` (a derived table's or CTE's) exposes under `name`, in projection order (M181).

    The first projection that can expose the name settles it, as DuckDB binds the first column
    of a name in projection order (measured: `(SELECT *, 'NAMED' AS secret FROM claim) d` reads
    claim's secret, `(SELECT 'NAMED' AS secret, * FROM claim) d` the literal). A named
    projection settles it in its own scope. A star settles it on the first source under it, in
    FROM order, that the schema lists with the name (DuckDB binds the first source that has it,
    measured on a join of two tables both holding it), unless an EXCLUDE drops it or a RENAME
    moves it away from that source; a RENAME to the name or a REPLACE of it is a named column,
    its own nodes checked. A source before it that may hold the name, one the schema does not
    list or lists from the grant alone without it, settles it first, where that table's check
    refuses it as unknown (M215). A star whose sources are listed with the name nowhere still settles
    it, on a base table under it: the first the schema does not list, which may well have it (a
    partial schema, the eval criterion's or a policy's alone), else the first listed without it,
    where the name is hidden or absent and that table's check refuses it as unknown. Read as
    unexposed instead, the column would bind outward to a table that grants the name (the ui
    lane's edges on M181), and an unlisted table taking the name FIRST let `wide` own `secret`
    over a join with claim and dropped claim's mask (the review gate).

    `trail`, where given, gets the FROM entries under the stars the name was settled through, outermost first, down to
    the base table's own where a base table settles it: the occurrences that supply the name, by this same reading.
    """
    if not hasattr(scope, "expression"):
        return _NAMED  # a table function or another source whose columns are its own
    if id(scope) in seen:
        return None  # a recursive CTE naming itself
    if isinstance(scope.expression, exp.Lateral):
        # A LATERAL source is its query, read as any derived source, under the alias's column
        # list where there is one (the ui lane's replay of #167: `LATERAL (SELECT * FROM claim)
        # l(x, y)` served secret as `l.y`, and `l.secret` through the star went unbound).
        inner = _lateral_inner(scope)
        if inner is None:
            return None
        listed = _column_list(scope, dialect) or listed
        if not isinstance(getattr(inner, "expression", None), (exp.Select, exp.SetOperation)):
            # VALUES or a table function under it: no table behind the list's names.
            if listed and name in listed and inner.expression.find(exp.Table) is None:
                return _NAMED
            return None
        return _exposure(inner, name, column, columns, dialect, seen, listed, trail)
    if listed is None:
        listed = _column_list(scope, dialect)
    if listed and name in listed:
        # The list names the projection at the name's position (the ui lane's replay: `WITH w(n)
        # AS (SELECT 1)` read bare and qualified went unexposed and fell closed outward); a star
        # there is read by position, which `bound_by_position` refuses where it reaches a base
        # table, so nothing is exposed under the name here.
        if _set_op_scopes(scope):
            return _exposure(_set_op_scopes(scope)[0], name, column, columns, dialect, seen, listed)
        index = listed.index(name)
        selects = scope.expression.selects
        if index < len(selects) and _star_of(selects[index]) is None:
            return _NAMED
        return None
    # The positions a list renames expose nothing under their old names: `WITH w(x) AS (SELECT 1
    # AS id FROM wide)` has no `id`, and `w.id` inside a subquery over it binds outward, to an
    # outer source called w (Codex's eighth review of #167: read as the named projection, it let
    # claim's id through under the complete schema). A star among those positions is read by
    # position, which `bound_by_position` refuses where it reaches a base table.
    renamed = len(listed) if listed else 0
    seen = seen | {id(scope)}
    if _set_op_scopes(scope):
        # The branches' names are the first branch's. A star in a branch binds by position,
        # which no name can read: `check_shape` refuses it (M183); here, fail-closed, the first
        # base table under the branches.
        for branch in _set_op_scopes(scope):
            for projection in branch.expression.selects:
                if _star_of(projection) is not None:
                    first = next((object_key(source)
                                  for _, source in _selected(branch).values()
                                  if isinstance(source, exp.Table)), None)
                    return ("first", first) if first else _NAMED
        return _exposure(_set_op_scopes(scope)[0], name, column, columns, dialect, seen)
    selected = _selected(scope)
    for position, projection in enumerate(scope.expression.selects):
        star = _star_of(projection)
        if position < renamed:
            if star is not None:
                return None
            continue
        if star is None:
            if _projection_name(projection, dialect) == name:
                return _NAMED
            continue
        # `COLUMNS('id')` expands only the names its pattern picks, so a later projection of a
        # name it does not pick is read as the engine reads it (Codex's fourteenth review of
        # #167: `(SELECT COLUMNS('id'), 7 AS secret FROM claim) d` read `d.secret` through the
        # expansion and refused the literal on a hidden claim.secret); asked per source below,
        # against the stored spellings the schema lists.
        pattern = _columns_pattern(projection)
        qualifier = (resolve_identifier(projection.args.get("table"), dialect)
                     if isinstance(projection, exp.Column) else None)
        picked = [source for source in _in_from_order(scope)
                  if not qualifier or _named_by(scope, source, qualifier, dialect)]
        if qualifier and not picked:
            # A star whose qualifier names no source of its scope (`LATERAL (SELECT o.*)` over an
            # outer `o`): refused rather than read as exposing nothing.
            return ("table", UNBOUND_SOURCE)
        if qualifier and len(picked) > 1:
            # One alias written twice (`shared_names`): the engine refuses the star as ambiguous,
            # and a name read through it is refused here.
            return ("table", AMBIGUOUS_SOURCE)
        if any(item.alias and resolve(item.alias, quoted=False, dialect=dialect) == name
               for item in star.args.get("replace") or ()):
            # `* REPLACE (id AS secret)`: the name holds the expression's nodes, every source's
            # column of the name replaced by the one (measured over `h JOIN t`, both holding it)
            return _NAMED
        unlisted = listed_without = None
        for source in picked:
            # An earlier source that may hold the name is the engine's first column of it
            # whatever a later one lists (M215): `(SELECT * FROM h JOIN t ON true) q` with h
            # listed from the grant alone without `doc` read `q.doc` as t's, where DuckDB reads
            # h's hidden doc. So a later source settles the name only where no earlier one may.
            earlier = unlisted or listed_without
            excluded = any(_names_item(item, name, dialect)
                           for item in star.args.get("except_") or ()
                           if source in _item_sources(item, picked, dialect, scope))
            renames = [item for item in star.args.get("rename") or ()
                       if source in _item_sources(item.this, picked, dialect, scope)]
            if any(resolve(item.alias, quoted=False, dialect=dialect) == name for item in renames):
                # `RENAME (secret AS s2)`: `s2` is the column node `secret`, checked; after an
                # earlier holder of the name, that holder's (measured: `* RENAME (t.region AS doc)
                # FROM h JOIN t` reads h's doc)
                return ("first", earlier) if earlier else _NAMED
            if excluded or any(_names_item(item.this, name, dialect) for item in renames):
                continue  # dropped, or moved away from this source
            node, inner = selected[source]
            if isinstance(inner, exp.Table) or (
                    isinstance(node, exp.Table) and _is_base_read(node, scope, dialect)):
                key = object_key(inner if isinstance(inner, exp.Table) else node)
                if pattern is not None and columns is not None and key in columns:
                    stored = [n for n in columns[key] if _stored_matches(n, name, dialect)]
                    if stored and not _pattern_picks(pattern, stored):
                        continue  # listed, and the pattern picks none of its spellings
                if _schema_lists(columns, key, column, dialect):
                    if earlier:
                        return ("first", earlier)
                    if trail is not None:
                        trail.append(node)
                    return ("table", key)
                if columns is not None and key in columns:
                    # Listed in full (the policy schema's, every column of the snapshot's) and
                    # lacking the name: the table does not have it, and the engine reads on to a
                    # later projection of that name (`SELECT d.rn FROM (SELECT *, 1 AS rn FROM
                    # claim) d` reads the literal; the ui lane's replay, three statements refused
                    # when this fell closed). Listed from the grant alone: it may hide the name.
                    if key not in getattr(columns, "complete", ()):
                        listed_without = listed_without or key
                else:
                    unlisted = unlisted or key
                continue
            below = [] if trail is not None else None
            found = _exposure(inner, name, column, columns, dialect, seen, trail=below)
            if found is None:
                continue
            if found[0] == "first":
                listed_without = listed_without or found[1]
                continue
            if earlier:
                return ("first", earlier)
            if trail is not None:
                trail.extend([_from_entry(node), *below])
            return found
        if unlisted or listed_without:
            return ("first", unlisted or listed_without)  # the star may expose it: settled here
    return None


class _Names(NamedTuple):
    local: dict        # a base table's name (resolved) -> its key
    by_alias: dict     # every other source's name (resolved) -> the source
    bases: dict        # sqlglot's key for each base table read -> its key, every one
    others: list       # every other source, each once
    shared: set        # the names two or more sources go by (`shared_names`)


def _scope_names(scope, dialect: str | None) -> _Names:
    """What a scope's qualifiers resolve to: `local`, the base tables it reads, by the alias's
    resolved spelling; `by_alias`, every other source it selects from (a CTE's or derived
    table's scope, a table function), the same way. A name two sources go by keeps one of them
    in those maps, so a qualifier is held to `shared` first, and a bare name reads `bases` and
    `others`, which keep every source."""
    # Built from `_is_base_read`, not from `sources` alone: a reference sqlglot bound to a
    # same-named CTE that the ENGINE would not shadow is a base table, and reading `sources`
    # here left it unattributed -- so `check_cls` treated a denied column's qualifier as a CTE
    # and let it through, on the very statement `base_tables` had just called a real read.
    # Keyed by what the alias RESOLVES to, and looked up the same way (M166): `C.secret FROM
    # claim c` is `c.secret` to every engine (quoted `"C"` too, on Oracle), and matched as
    # written it named nothing, which read as a derived table's alias and went unchecked.
    local, bases = {}, {}
    for table in scope.tables:
        if _is_base_read(table, scope, dialect):
            local[resolve_identifier(table.args.get("alias") or table.this, dialect)] = object_key(table)
            bases[table.alias_or_name] = object_key(table)
    by_alias, others = {}, []
    for node in [*scope.tables, *scope.derived_tables, *scope.udtfs]:
        alias = resolve_identifier(
            node.args.get("alias") or (node.this if isinstance(node, exp.Table) else None),
            dialect)
        if alias is None and isinstance(node, exp.Subquery):
            # An unaliased derived table (`FROM (SELECT ...)`, which DuckDB, SQLite and Oracle
            # accept) is a source no qualifier can name; sqlglot keys it by the empty name, and
            # read as no source at all its bare names bound outward (the ui lane's replay of
            # #167: a false refusal from a CTE body, and `SELECT secret FROM (SELECT *, 'SAFE'
            # AS secret FROM claim)` reading claim's secret, which the aliased twin refused).
            alias = ""
        if alias is None or (isinstance(node, exp.Table) and node.alias_or_name in bases):
            continue
        others.append(scope.sources.get(node.alias_or_name))
        if alias not in local:
            by_alias[alias] = scope.sources.get(node.alias_or_name)
    return _Names(local, by_alias, bases, others, shared_names(scope, dialect))


def _column_list(scope, dialect: str | None) -> tuple[str, ...] | None:
    """The column list a CTE's, a LATERAL's or a derived table's alias puts on the scope's
    output, by position (`WITH w(n) AS (...)`, `LATERAL (...) l(x, y)`, `(...) d(x, y)`),
    resolved as the engine resolves names."""
    expression = getattr(scope, "expression", None)
    holder = expression if isinstance(expression, exp.Lateral) else getattr(expression, "parent", None)
    while isinstance(holder, exp.SetOperation) or (
            isinstance(holder, exp.Subquery) and not _alias_columns(holder)):
        # A recursive CTE's anchor, which sqlglot hands a self-reference inside the recursive
        # branch (the ui lane's replay: `WITH RECURSIVE m(a) AS (SELECT 1 UNION ALL SELECT a + 1
        # FROM m WHERE a < 3)` read nowhere else was refused on `a`); a parenthesised body,
        # branch or derived table, which sqlglot wraps in a subquery of its own, the list on the
        # outermost (the replay at cb90806: `WITH w(x) AS ((SELECT 'SAFE' AS secret FROM wide))`
        # kept `secret` exposed; the review gate: `((SELECT 1 AS secret)) d(x)` the same).
        holder = holder.parent
    # A derived table's alias carries a list too (`(SELECT 1 AS secret) d(x)`; Codex's ninth
    # review of #167: left unread, the old name stayed exposed and `d.secret` passed where the
    # engine binds it outward to a hidden column).
    if not isinstance(holder, (exp.CTE, exp.Lateral, exp.Subquery)):
        return None
    alias = holder.args.get("alias")
    listed = alias.args.get("columns") if alias is not None else None
    if not listed:
        return None
    return tuple(resolve_identifier(identifier, dialect) for identifier in listed)


def _alias_columns(holder) -> list:
    alias = holder.args.get("alias")
    return (alias.args.get("columns") or []) if alias is not None else []


def _lateral_inner(scope):
    """The scope of the query under a LATERAL source (sqlglot keys it by an empty name)."""
    subquery = scope.expression.this
    return next((inner for inner in scope.sources.values()
                 if getattr(inner, "expression", None) is not None
                 and inner.expression.parent is subquery), None)


def _output_names(scope, columns, dialect: str | None, seen: frozenset[int]) -> list[str] | None:
    """The names a derived scope's output carries, in order, duplicates kept, or None where a
    source's names cannot be told (a table the schema does not list, a COLUMNS pattern). A star
    expands to each picked source's schema names less its EXCLUDEs and with its RENAMEs; a named
    projection is its alias; a CTE's, a LATERAL's or a derived table's column list renames by
    position."""
    if not hasattr(scope, "expression"):
        return None
    listed = _column_list(scope, dialect)
    if isinstance(scope.expression, exp.Lateral):
        inner = _lateral_inner(scope)
        names = _output_names(inner, columns, dialect, seen) if inner is not None else None
    else:
        names = _projected_names(scope, columns, dialect, seen)
    if names is not None and listed:
        names[:len(listed)] = listed
    return names


def _by_name(node: exp.Expression) -> bool:
    """Whether a set operation, or one among its branches at any depth, matches its branches' columns by name (DuckDB's
    `UNION [ALL] BY NAME`, `INTERSECT` and `EXCEPT BY NAME`; sqlglot reads the standard's CORRESPONDING, which
    PostgreSQL, SQLite and Oracle reject, the same way): its output then carries every branch's names, not the first
    branch's alone, so its names are not told here (`_projected_names`)."""
    while isinstance(node, (exp.Subquery, exp.Paren)) and not node.alias:
        node = node.this
    if not isinstance(node, exp.SetOperation):
        return False
    return bool(node.args.get("by_name")) or _by_name(node.this) or _by_name(node.expression)


def _projected_names(scope, columns, dialect: str | None, seen: frozenset[int]) -> list[str] | None:
    if id(scope) in seen:
        return None
    seen = seen | {id(scope)}
    if _set_op_scopes(scope):
        if _by_name(scope.expression):
            return None  # its names are every branch's, in an order this does not follow
        return _projected_names(_set_op_scopes(scope)[0], columns, dialect, seen)
    names: list[str] = []
    for projection in scope.expression.selects:
        star = _star_of(projection)
        if star is None:
            # A projection with no alias keeps its position under the engine's own name, which
            # no reference spells, so a column list still names it and a `_N` reference beside
            # it is honest (the review gate on the fourth commit: `WITH w(a, end_hour_24) AS
            # (SELECT 1, end_hour_24 FROM t)` was refused as a generated name once the literal's
            # sqlglot name was gone and the output's names were "not to be told").
            names.append(_projection_name(projection, dialect) or _ENGINE_NAMED)
            continue
        pattern = _columns_pattern(projection)
        if pattern is None and (isinstance(projection, exp.Columns) or (
                isinstance(projection, exp.Alias) and isinstance(projection.this, exp.Columns))):
            return None  # a pattern that is no regular expression picks an unknown subset
        qualifier = (resolve_identifier(projection.args.get("table"), dialect)
                     if isinstance(projection, exp.Column) else None)
        sources = _selected(scope)
        picked = [source for source in sources
                  if not qualifier or _named_by(scope, source, qualifier, dialect)]
        if qualifier and not picked:
            return None  # a star whose qualifier names no source of its scope: the names are not known
        for source in picked:
            node, inner = sources[source]
            if isinstance(inner, exp.Table) or (
                    isinstance(node, exp.Table) and _is_base_read(node, scope, dialect)):
                key = object_key(inner if isinstance(inner, exp.Table) else node)
                if columns is None or key not in columns:
                    return None
                folds = not rules_for(dialect).quoting_preserves_case
                stored = list(columns[key])
                if pattern is not None:
                    stored = [n for n in stored if _pattern_picks(pattern, [n])]
                exposed = [resolve_stored(n, dialect) if folds else n for n in stored]
            else:
                exposed = _output_names(inner, columns, dialect, seen)  # a nested list applies
                if exposed is None or pattern is not None:
                    return None  # a pattern over folded names picks an unknown subset
            dropped = {resolve_identifier(item.this if isinstance(item, exp.Column) else item,
                                          dialect)
                       for item in star.args.get("except_") or ()
                       if source in _item_sources(item, picked, dialect, scope)}
            renamed = {resolve(item.this.name, quoted=False, dialect=dialect):
                       resolve(item.alias, quoted=False, dialect=dialect)
                       for item in star.args.get("rename") or ()
                       if source in _item_sources(item.this, picked, dialect, scope)}
            names.extend(renamed.get(n, n) for n in exposed if n not in dropped)
    return names


def _is_group(node: exp.Expression) -> bool:
    """A parenthesised join group: an alias-less Subquery around the group's first item, which
    carries the group's joins (as `_in_from_order` reads it)."""
    return isinstance(node, exp.Subquery) and not node.alias and isinstance(node.this, (exp.Table, exp.Subquery))


def _comma(join: exp.Join) -> bool:
    """A join written as a comma: sqlglot keeps no kind, side, method, ON or USING for it. A JOIN
    with no condition, and Oracle's APPLY, read the same way: a narrower sight, never a wider one."""
    return not any(join.args.get(arg) for arg in ("on", "using", "kind", "side", "method"))


def _chain_items(head: exp.Expression, joins=()) -> list[exp.Expression]:
    """The items of a FROM chain in order, a parenthesised group's items in its place."""
    items: list[exp.Expression] = []
    for node in [head, *(join.this for join in [*(head.args.get("joins") or ()), *joins])]:
        items.extend(_chain_items(node.this) if _is_group(node) else [node])
    return items


def _semi_or_anti(join: exp.Join) -> bool:
    return (join.args.get("kind") or "").upper() in ("SEMI", "ANTI")


class _Sight(NamedTuple):
    """What each position of a FROM sees of it (`_sight`), by the sources' keys."""
    on: dict[int, frozenset[str]]       # id(join) -> what its ON (or USING) sees
    inside: dict[int, frozenset[str]]   # id(item) -> what the inside of a FROM item sees
    hidden: frozenset[str]              # every SEMI or ANTI join's right side
    hidden_items: frozenset[int]        # the same, by node
    keys: frozenset[str]                # every item placed


def _sight(head: exp.Expression | None, joins=(), dialect: str | None = None) -> _Sight:
    """What each position of a FROM sees of it, by the sources' keys (sqlglot's `alias_or_name`), as
    measured on PostgreSQL 16, DuckDB 1.5 and Oracle Free 23. `on[id(join)]`: what its ON sees, the
    items joined up to and including its own since the last comma (DuckDB also sees past the comma,
    the other two do not, so the narrower reading). `inside[id(item)]`: what the inside of a FROM
    item sees. A LATERAL's, an APPLY's, a table function's arguments' and, on DuckDB, a derived
    table's: every item before it, past commas too. A derived table's on PostgreSQL and Oracle, and
    a plain table's own clauses (a TABLESAMPLE argument) on all three: none of them, the name read
    from the enclosing query instead. A parenthesised group's items see the group's alone, which is
    narrower than any engine's reading. A SEMI or ANTI join's right side, a parenthesised group
    there whole, is seen in that join's own ON and USING and nowhere else (measured on DuckDB, the
    one engine of the three with the join): every later position, and every position outside the
    FROM, passes over it (`hidden`). A position in neither map sees the whole FROM but `hidden`. A
    sight narrower than the engine's costs a refusal; a wider one would bind a name to a source the
    engine passes over, to the enclosing query."""
    on_seen: dict[int, frozenset[str]] = {}
    inside_seen: dict[int, frozenset[str]] = {}
    hidden: set[str] = set()
    hidden_items: set[int] = set()
    beside = (dialect or "").lower() == "duckdb"  # a derived table sees the items before it

    def place(item: exp.Expression, before: list[str]) -> list[exp.Expression]:
        if _is_group(item):
            return chain(item.this, ())
        blind = (isinstance(item, exp.Table) and isinstance(item.this, exp.Identifier)) or (
            isinstance(item, exp.Subquery) and not beside)
        inside_seen[id(item)] = frozenset() if blind else frozenset(k for k in before if k not in hidden)
        return [item]

    def chain(first: exp.Expression, more) -> list[exp.Expression]:
        placed = place(first, [])
        group = list(placed)
        for join in [*(first.args.get("joins") or ()), *more]:
            if _comma(join):
                group = []
            items = place(join.this, [item.alias_or_name for item in placed])
            placed += items
            group += items
            if join.args.get("on") is not None or join.args.get("using"):
                # Its own right side included (hidden only below); an earlier SEMI or ANTI join's not.
                on_seen[id(join)] = frozenset(item.alias_or_name for item in group
                                              if item.alias_or_name not in hidden)
            if _semi_or_anti(join):
                hidden.update(item.alias_or_name for item in items)
                hidden_items.update(id(item) for item in items)
        return placed

    placed = chain(head, joins) if head is not None else []
    return _Sight(on_seen, inside_seen, frozenset(hidden), frozenset(hidden_items),
                  frozenset(item.alias_or_name for item in placed))


def _sight_of(query: exp.Expression, dialect: str | None = None) -> _Sight:
    """`_sight` of a SELECT's FROM; nothing narrowed for any other query."""
    from_ = query.args.get("from_") if isinstance(query, exp.Select) else None
    return _sight(from_.this if isinstance(from_, exp.From) else None, query.args.get("joins") or (), dialect)


def _narrowed(node: exp.Expression, stop: exp.Expression, sight: _Sight) -> frozenset[str] | None:
    """The keys of `stop`'s FROM that `node`, inside `stop`, sees from an ON or from inside a FROM
    item (`_sight`); None where it sits in neither."""
    child = node
    while child is not None and child is not stop:
        if id(child) in sight.inside:
            return sight.inside[id(child)]
        parent = child.parent
        if isinstance(parent, exp.Join) and child.arg_key in ("on", "using") and id(parent) in sight.on:
            return sight.on[id(parent)]
        child = parent
    return None


def _seen_from(node: exp.Expression, stop: exp.Expression, sight: _Sight) -> frozenset[str] | None:
    """The keys of `stop`'s FROM that `node`, inside `stop`, sees (`_sight`); None for all of them.
    Elsewhere than an ON or a FROM item's inside, every key but a SEMI or ANTI join's right side."""
    narrowed = _narrowed(node, stop, sight)
    if narrowed is not None:
        return narrowed
    return sight.keys - sight.hidden if sight.hidden else None


def _from_items(scope) -> dict:
    """Every source of a scope's FROM, by sqlglot's key -> (node, source), as `selected_sources` maps
    them and with what it leaves out: a SEMI or ANTI join's right side, which is no source of the
    scope's output and which every position but that join's own ON and USING still passes over
    (`_sight`), so each decision of what a position does not see reads this. Two sources under one
    key raise, as `selected_sources` does."""
    items: dict = {}
    for name, node in scope.references:
        if name in items:
            raise OptimizeError(f"Alias already used: {name}")
        if name in scope.sources:
            items[name] = (node, scope.sources[name])
    return items


def _selected(scope) -> dict:
    """The sources a scope's output reads, as `selected_sources` maps them, less every SEMI or ANTI
    join's right side (`_sight`): a parenthesised group or a derived table there too, which sqlglot
    keeps (measured on DuckDB: `*` lists the left side alone)."""
    hidden = _sight_of(scope.expression).hidden if hasattr(scope, "expression") else frozenset()
    return {key: value for key, value in scope.selected_sources.items() if key not in hidden}


def _holds(key: str, source, column: exp.Column, columns, bases: dict, dialect: str | None) -> bool:
    """Whether the source `key` of a scope may hold the bare name: a base table that lists it, or is
    not listed in full; another source that exposes it at all."""
    table = bases.get(key)
    if table is not None:
        return (_schema_lists(columns, table, column, dialect) or columns is None or table not in columns
                or table not in getattr(columns, "complete", ()))
    return _exposed(source, column, columns, dialect) is not None


def _unseen_holder(scope, seen, column: exp.Column, columns, bases: dict, dialect: str | None,
                   came_from=None) -> bool:
    """Whether a source of `scope` that `seen` leaves out holds the bare name (`_holds`). The source
    the walk comes from is no holder: a LATERAL's or derived table's own output is never what a name
    inside it reads."""
    if seen is None:
        return False
    return any(_holds(key, source, column, columns, bases, dialect)
               for key, (_, source) in _from_items(scope).items()
               if key not in seen and source is not came_from)


def _unseen_qualifier(scope, seen, qualifier: str, dialect: str | None) -> bool:
    """Whether a source of `scope` that `seen` leaves out goes by the qualifier."""
    return seen is not None and any(_named_by(scope, key, qualifier, dialect)
                                    for key in _from_items(scope) if key not in seen)


def _bound_outward(scope, column: exp.Column, columns, dialect: str | None, where: list | None = None):
    """Where the engine binds a `column` whose qualifier its own scope names but whose source exposes nothing
    under the column's name, or that no source of its own scope goes by: the nearest enclosing scope
    naming it, among the scopes the engine reads names from (`_scopes_read`). sqlglot lists such a
    column in no enclosing scope, since the qualifier IS a source of its own, so the walk up is
    made here: `SELECT (SELECT d.secret FROM (SELECT id FROM claim) d) FROM other d` reads
    other's secret on DuckDB (measured), and read as unbound it reached no check. At each scope only
    the sources the inner scope sees from where it sits count (`_sight`): one it does not see that
    goes by the qualifier, the LATERAL the walk comes from among them, is `INVISIBLE_SOURCE`. On
    PostgreSQL, which reads a qualified name from the nearest source of its qualifier's name alone,
    such a source that does not expose the name is `NOT_IN_THE_NEAREST`, never passed for one further
    out; on every engine, one that may have it under a name the engine gives a projection itself, which this cannot
    tell, is `UNTOLD_OUTPUT`. `where`, where given, gets the scope and the key of the FROM item the qualifier is read
    from."""
    for came_from, ancestor, seen in _scopes_read(scope, dialect):
        if not isinstance(ancestor.expression, exp.Query):
            return None  # a write's own scope: its target is bound by `_target_reads`, below
        local, by_alias, _, _, shared = _scope_names(ancestor, dialect)
        qualifier = _qualifier_in(ancestor, column, dialect, columns)
        if qualifier in shared:
            return ("table", AMBIGUOUS_SOURCE)
        if _unseen_qualifier(ancestor, seen, qualifier, dialect):
            return ("table", INVISIBLE_SOURCE)  # the engine passes it over, outward: refused here
        if qualifier in local:
            if where is not None:
                where.append((ancestor, _item_named(ancestor, qualifier, dialect)))
            return ("table", local[qualifier])
        if qualifier in by_alias and by_alias[qualifier] is not came_from:
            found = _exposed(by_alias[qualifier], column, columns, dialect)
            if found is not None:
                if where is not None:
                    where.append((ancestor, _item_named(ancestor, qualifier, dialect)))
                return found
            if _nearest_alone(dialect) and _known_to_lack(by_alias[qualifier], column, columns, dialect):
                return ("table", NOT_IN_THE_NEAREST)
            if _may_be_engine_named(by_alias[qualifier], column, columns, dialect):
                return ("table", UNTOLD_OUTPUT)  # the engine may read it there: not past that source
    return None


def _item_named(scope, qualifier: str, dialect: str | None) -> str | None:
    """The key of the FROM item of `scope` (`_from_items`) that `qualifier`, resolved, names (`_named_by`), or None."""
    return next((key for key in _from_items(scope) if _named_by(scope, key, qualifier, dialect)), None)


# Where a name no FROM nearer than a SELECT has is read as that SELECT's output alias before a column of a query further
# out, measured on DuckDB 1.5, SQLite, PostgreSQL 16 and Oracle Free 23 and held to each engine by
# `tests/test_each_engine_reads_a_name_where_the_guard_reads_it.py` (a column of the SELECT's own FROM is read before
# either, but for a bare ORDER BY item and a bare HAVING name on DuckDB): by the clause of the SELECT the name sits in
# (`authz_guard._clause_of`), whether it is the clause's whole item, and, on DuckDB, whether an aggregate of the SELECT
# holds it, where DuckDB reads none. DuckDB's SELECT list reads an alias of any item, a later one or the item's own
# being its error. An engine not measured reads it for a bare ORDER BY item alone, as every engine measured does.
def _alias_first(engine: str, clause: str, bare: bool, aggregated: bool) -> bool:
    if engine == "duckdb":
        return not aggregated and (clause in ("select", "where", "order", "qualify", "window", "distinct", "having")
                                   or (clause == "group" and bare))
    if engine == "sqlite":
        return clause in ("where", "group", "having", "order", "join")
    if engine in ("postgres", "postgresql"):
        return bare and clause in ("group", "order", "distinct")
    if engine == "oracle":
        return clause in ("having", "order", "qualify") or (clause == "group" and bare)
    return clause == "order" and bare


# The clauses of a SELECT from inside a query of which a name may be read as that SELECT's output alias, measured as
# above (on DuckDB a query in a HAVING reads it as its error; PostgreSQL and Oracle read none). A derived table or a
# LATERAL in its FROM reads none on any engine measured, and on DuckDB a query in an aggregate of the SELECT none.
_ALIAS_REACH = {"duckdb": frozenset({"select", "where", "order", "qualify", "window", "distinct", "having"}),
                "sqlite": frozenset({"where", "group", "having", "order", "join"})}


def _calls_between(node: exp.Expression, top: exp.Expression) -> tuple[bool, bool]:
    """Between `node` and `top` (neither counted): whether an aggregate that is no window function's holds `node`, and
    whether a call that may be one, which sqlglot does not model, does (`authz_guard._windowed`)."""
    from mnemiq.sql.authz_guard import _windowed  # authz_guard imports this module

    aggregate = unknown = False
    probe = node.parent
    while probe is not None and probe is not top:
        if isinstance(probe, exp.Anonymous):
            unknown = True
        elif isinstance(probe, exp.AggFunc) and not _windowed(probe):
            aggregate = True
        probe = probe.parent
    return aggregate, unknown


def _in_an_inner_aggregate(column: exp.Column, node: exp.Expression) -> bool:
    """Whether a call that aggregates, a window, a FILTER or a call sqlglot does not model holds `column` inside the
    query `node`: whether the engine reads it at that query's level or at the level of the query it sits in depends on
    which names that call reads (measured on DuckDB: `(SELECT max(k) FROM other)` reads the enclosing table's `k`, and
    `(SELECT max(k || other.w) FROM other)` the SELECT's alias), which is not modelled here."""
    probe = column.parent
    while probe is not None and probe is not node.parent:
        if isinstance(probe, (exp.AggFunc, exp.Window, exp.WindowSpec, exp.Filter, exp.Anonymous)):
            return True
        probe = probe.parent
    return False


def _alias_read(node: exp.Expression, select: exp.Expression, column: exp.Column, dialect: str | None) -> bool | None:
    """Whether the engine reads the bare `column`, sitting at `node` of `select` (the column itself in its own SELECT,
    or the query it sits in, inside `select`), as an output alias of `select` (`_alias_first`, `_ALIAS_REACH`): True,
    False, or None where this cannot tell (a call sqlglot does not model holds it, which may aggregate; on DuckDB and
    SQLite, an aggregate of a query inside `select`)."""
    from mnemiq.sql.authz_guard import _clause_of  # authz_guard imports this module

    if not isinstance(select, exp.Select):
        return False
    name = resolve_identifier(column.this, dialect)
    if not any(isinstance(projection, exp.Alias) and resolve_identifier(projection.args.get("alias"), dialect) == name
               for projection in select.selects):
        return False
    engine = (dialect or "").lower()
    probe = node
    while probe is not None and probe is not select:
        if isinstance(probe.parent, exp.From) or (isinstance(probe.parent, exp.Join) and probe.arg_key == "this"):
            return False  # a source of its FROM: it reads none of the SELECT's aliases
        probe = probe.parent
    if probe is None:
        return False
    clause, bare = _clause_of(node, dialect)
    aggregate, unknown = _calls_between(node, select)
    duck = engine == "duckdb"
    if node is column:
        if not _alias_first(engine, clause, bare, duck and aggregate):
            return False
        return None if duck and unknown else True
    if clause not in _ALIAS_REACH.get(engine, ()) or (duck and aggregate):
        return False
    return None if unknown or _in_an_inner_aggregate(column, node) else True


def _a_derived_row(scope, column: exp.Column, dialect: str | None, seen=None, came_from=None) -> bool:
    """Whether, on DuckDB, the bare `column` is read as the whole row of a derived source of `scope`'s FROM called by
    its name, which DuckDB reads before a column of a query further out (measured: `(SELECT k FROM (SELECT 7 AS a) k)`
    reads `{'a': 7}`, and so does a query inside it; SQLite, PostgreSQL and Oracle read the enclosing column). A base
    table's row is refused where it is read (`check_shape`). `seen`, where given, holds the keys the name's place sees."""
    if (dialect or "").lower() != "duckdb":
        return False
    name = resolve_identifier(column.this, dialect)
    for key, (node, source) in _from_items(scope).items():
        entry = from_entry(node)
        if (entry_name(entry, dialect) == name and source is not came_from and base_key(scope, entry, dialect) is None
                and (seen is None or key in seen)):
            return True
    return False


def names_given(scope, dialect: str | None, but=None) -> bool:
    """Whether every source of `scope`'s FROM (but `but`) has names the statement itself gives: a derived source or a
    WITH query with no star over a table and no value unnested, never a table or a view, whose columns may come to
    include a name the snapshot does not list (`names_from_a_value`, `_names_from_the_schema`)."""
    for node, source in _from_items(scope).values():
        if source is but:
            continue
        if (base_key(scope, from_entry(node), dialect) is not None or _names_from_the_schema(source, dialect)
                or names_from_a_value(source)):
            return False
    return True


def _read_in_its_own_select(scope, column: exp.Column, columns, dialect: str | None):
    """Where the engine reads a bare name no source of its scope has from the scope's own SELECT: `_NAMED` as an
    output alias of it (`_alias_read`), or as the whole row of a derived source of its FROM (`_a_derived_row`); where
    it cannot be told whether the alias is read and a query around it has the name too, `TWO_READINGS`; else None."""
    read = _alias_read(column, scope.expression, column, dialect)
    if read is None:
        return _NAMED if _bound_outward_listed(scope, column, columns, dialect) is None else ("table", TWO_READINGS)
    if read or _a_derived_row(scope, column, dialect):
        return _NAMED
    return None


def _read_at(ancestor, nearer: list, column: exp.Column, columns, dialect: str | None, surely: bool = True):
    """A name read at an enclosing `ancestor` as its SELECT's alias or a derived source's row: `_NAMED` where it has no
    other reading in reach, else `TWO_READINGS`. Another reading is a column of a query further out of that name, or one
    a source of a nearer scope (`nearer`) or of `ancestor`'s own FROM, which the engine reads before the alias or the
    row, may come to have: any source whose names the statement does not give (`names_given`). Where the alias is not
    surely what the engine reads (`_alias_read` cannot tell), a source further out that may come to have the name is
    another reading too: the engine may read the name there (measured on DuckDB: an aggregate of outer names alone is
    read a query out, `(SELECT max(k))` a column `k` a table around it has gained)."""
    if not all(names_given(scope, dialect) for scope in [*nearer, ancestor]):
        return ("table", TWO_READINGS)
    if _bound_outward_listed(ancestor, column, columns, dialect) is not None \
            or _read_further_out(ancestor, column, columns, dialect, surely):
        return ("table", TWO_READINGS)
    return _NAMED


def _read_further_out(scope, column: exp.Column, columns, dialect: str | None, surely: bool) -> bool:
    """Whether a scope the engine may read the bare `column` from beyond `scope` (`levels_read`: past a derived table
    too, which `_scopes_read` does not bind a bare name through) may have it: a table the schema lists it on, does not
    list in full, or a derived source exposes it; and where the reading at `scope` is not sure (`surely` False), any
    source whose names the statement does not give (`names_given`), and a write's own table."""
    complete = getattr(columns, "complete", ())
    for level, came_from in _levels_from(scope, dialect):
        if isinstance(level.expression, (exp.Update, exp.Delete)):
            return True
        for _, node, source in level_sources(level, dialect):
            if source is came_from:
                continue
            key = base_key(level, node, dialect)
            if key is not None:
                if not surely or columns is None or key not in columns or key not in complete \
                        or _schema_lists(columns, key, column, dialect):
                    return True
            elif (not surely and (_names_from_the_schema(source, dialect) or names_from_a_value(source))) \
                    or _exposed(source, column, columns, dialect) is not None:
                return True
    return False


def _bound_outward_listed(scope, column: exp.Column, columns, dialect: str | None, where: list | None = None):
    """Where the engine binds a bare name no source of its own scope has: the nearest scope it reads
    names from (`_scopes_read`) with a table whose schema lists the name, or another source that
    exposes it, surely (`("first", ...)` is no sure answer); two such sources there are the engine's
    ambiguity, unless a USING or NATURAL join merges them (`MERGED`). A table there listed from the
    grant alone and lacking the name may hide it, and takes it, fail-closed. Only the sources the
    inner scope sees from where it sits count (`_sight`), and one it does not see that may hold the
    name is `INVISIBLE_SOURCE`, the source the walk comes from excepted. None where no scope the
    engine reads has it. `where`, where given, gets the scope and the key of the one source of a
    query's FROM that a base table's binding is read from, or `MERGED`."""
    nearer = [scope]  # the scopes the walk has passed, each read before the next
    column_name = resolve_identifier(column.this, dialect)
    for came_from, ancestor, seen in _scopes_read(scope, dialect):
        if isinstance(ancestor.expression, (exp.Update, exp.Delete)):
            # A query in an UPDATE's or a DELETE's own clauses reads the write's sources: its target and
            # the items of its FROM or USING that its place sees, bound as the write's own clauses are
            # (`_WriteSources`), so a name the target holds is the target's column, and checked there.
            items: list = []
            found = _WriteSources(ancestor.expression, dialect, columns).bind(column, came_from.expression, items)
            if items and where is not None:
                where.append((ancestor, items[0]))
            return found
        if not isinstance(ancestor.expression, exp.Query):
            return None  # an INSERT's own scope: its SELECT does not read the target
        names = _scope_names(ancestor, dialect)
        if _unseen_holder(ancestor, seen, column, columns, names.bases, dialect, came_from):
            # The engine passes it over, outward: refused here. Past this, no source the inner
            # scope does not see may hold the name, so the sources below are the seen ones.
            return ("table", INVISIBLE_SOURCE)
        holders = [name for name, key in names.bases.items() if _schema_lists(columns, key, column, dialect)]
        exposers = _sure_exposers(ancestor, column, columns, dialect, names.bases, seen, came_from)
        merged = None
        if len(holders) + len(exposers) > 1:
            # Two items of that FROM have it (two tables listing it, a derived source or a WITH query exposing it
            # beside one, two references to one WITH query): the engine's ambiguity, unless a USING or NATURAL join
            # of that FROM merges them into the one column the engine reads, which no qualifier names (`MERGED`),
            # read as the column of its first table where it has one (`_merged_key`).
            merged = _merged_key(ancestor.expression, column, dialect, holders or exposers,
                                 exposers if holders else ())
            if merged is None:
                return ("table", AMBIGUOUS_SOURCE)
        item = merged or (holders or exposers or [None])[0]
        if item is not None:
            found = ("table", names.bases[item]) if holders else \
                _exposed(_from_items(ancestor)[item][1], column, columns, dialect)
            if found is _NAMED and any(_named_by_the_engine(_from_items(ancestor)[key][1], column_name, dialect)
                                       for key in (exposers if merged is not None else [item])) \
                    and not all(names_given(passed, dialect) for passed in nearer):
                # A column the engine names itself, read past sources that may come to have the name, which the
                # engine would read first: as for an output alias read there (`_read_at`), refused.
                return ("table", TWO_READINGS)
            if where is not None and found is not _NAMED:
                where.append((ancestor, MERGED if merged is not None else item))
            return found
        untold = _past_untold(ancestor, column, columns, dialect, seen, came_from)
        if untold is not None:
            return untold
        uncertain = next((name for name, key in names.bases.items()
                          if columns is None or key not in columns
                          or key not in getattr(columns, "complete", ())), None)
        if uncertain is not None:
            if where is not None:
                where.append((ancestor, uncertain))
            return ("first", names.bases[uncertain])
        read = _alias_read(came_from.expression, ancestor.expression, column, dialect)
        if read is not False or _a_derived_row(ancestor, column, dialect, seen, came_from):
            # read in the enclosing SELECT itself, or, where `read` cannot tell, maybe further out
            return _read_at(ancestor, nearer, column, columns, dialect, surely=read is not None)
        nearer.append(ancestor)
    return None


def _sure_exposers(scope, column: exp.Column, columns, dialect: str | None, bases: dict, seen=None,
                   came_from=None) -> list[str]:
    """The keys of the FROM items of `scope` other than its base tables that surely expose the bare `column`
    (`_exposed`, a guess from a star over a table not listed in full left out), in FROM order: each item once, two
    references to one WITH query being two items; the source the walk comes from, and one the name's place does not
    see (`seen`), left out."""
    found = []
    for key, (_, source) in _from_items(scope).items():
        if key in bases or source is came_from or (seen is not None and key not in seen):
            continue
        exposed = _exposed(source, column, columns, dialect)
        if exposed is not None and exposed[0] != "first":
            found.append(key)
    return found


def _key_of(scope, source) -> str | None:
    """The key of the FROM item of `scope` whose source is `source` (`_from_items`), or None."""
    return next((key for key, (_, found) in _from_items(scope).items() if found is source), None)


def _scopes_read(scope, dialect: str | None):
    """The enclosing scopes the engine reads a scope's names from, nearest first, each with the scope
    the walk came from and the keys of the enclosing FROM that the scope sees from where it sits
    (`_sight`; None for all of them): outward while the scope correlates (`_correlates`), through a
    LATERAL's own scope to the query around it."""
    current = scope
    while current is not None and _correlates(current, dialect):
        while current.is_set_operation and current.parent is not None:
            current = current.parent
        ancestor = current.parent
        while ancestor is not None and isinstance(ancestor.expression, exp.Lateral):
            current, ancestor = ancestor, ancestor.parent
        if ancestor is None:
            return
        query = ancestor.expression
        yield current, ancestor, _seen_from(current.expression, query, _sight_of(query, dialect))
        current = ancestor


def _renamed_by_star(column: exp.Column) -> exp.Star | None:
    """The star whose RENAME lists this column, the old name of a column of the star's sources."""
    node, star = column, column.find_ancestor(exp.Star)
    while star is not None and node.parent is not star:
        node = node.parent
    return star if star is not None and node.arg_key == "rename" else None


def _star_item_binding(scope, star: exp.Star, column: exp.Column, bases: dict, columns, dialect: str | None):
    """The column a star's RENAME item names: of the qualified star's one source, or of every source
    of an unqualified star; two holding it is refused as ambiguous, since each is read."""
    holder = star.parent if isinstance(star.parent, exp.Column) and star.parent.table else None
    qualifier = resolve_identifier(holder.args.get("table"), dialect) if holder is not None else None
    hits = []
    sources = _selected(scope)
    for source in sources:
        if qualifier is not None and not _named_by(scope, source, qualifier, dialect):
            continue
        key = bases.get(source)
        if key is not None:
            if _schema_lists(columns, key, column, dialect) or columns is None or key not in columns \
                    or key not in getattr(columns, "complete", ()):
                hits.append(("table", key))
            continue
        found = _exposed(sources[source][1], column, columns, dialect)
        if found is not None:
            hits.append(found)
    if len(hits) > 1:
        return ("table", AMBIGUOUS_SOURCE)
    return hits[0] if hits else None


def _merged_key(select: exp.Expression, column: exp.Column, dialect: str | None, holders,
                exposers=()) -> str | None:
    """The source a bare name is read from where joins of `select` merge it, or None where the engine reads
    the name as ambiguous. `holders` and `exposers` are the names (aliases, or a table's own name) of the
    scope's sources that hold the name: the base tables, and the derived sources that expose it. The answer
    is the name of a base table among `holders`, the first of the merged column's, which the caller maps to
    its table.

    A join with a USING key of that name, or a NATURAL join whose inputs (the items joined up to it since
    the last comma, and its own) both have it, merges a holder on each side into one column; a NATURAL join
    merges only the names both of its inputs have, and an input with two holders of the name is the
    engine's ambiguity. Two columns of the name left after the merges are ambiguous on PostgreSQL (measured
    on 16). DuckDB reads the one merged column before a holder outside its join, and refuses two merged
    columns as ambiguous (measured on DuckDB 1.5: `SELECT doc FROM v, t JOIN t AS c USING (doc)` reads the
    merged column; with a second merged column, or beside a NATURAL join whose inputs do not both have the
    name, the name is refused as ambiguous)."""
    name = resolve_identifier(column.this, dialect)
    bases = list(holders)
    holders = [*bases, *exposers]
    units: list[list[str] | None] = []  # the holders the engine reads as one column of the name
    ambiguous = False

    def place(item: exp.Expression) -> list[int]:
        if _is_group(item):
            return chain(item.this, ())
        if item.alias_or_name in holders:
            units.append([item.alias_or_name])
            return [len(units) - 1]
        return []

    def chain(first: exp.Expression, more) -> list[int]:
        nonlocal ambiguous
        group = place(first)
        every = list(group)
        for join in [*(first.args.get("joins") or ()), *more]:
            if _comma(join):
                group = []
            right = place(join.this)
            natural = (join.args.get("method") or "").upper() == "NATURAL"
            using = any(resolve_identifier(key if isinstance(key, exp.Identifier) else key.this, dialect) == name
                        for key in join.args.get("using") or ())
            left = [index for index in group if units[index] is not None]
            if (natural or using) and left and right:
                if len(left) > 1 or len(right) > 1:
                    ambiguous = True  # an input with two columns of the name
                else:
                    units[left[0]] += units[right[0]]
                    units[right[0]] = None
                    right = []
            group += right
            every += right
        return [index for index in every if units[index] is not None]

    from_ = select.args.get("from_") if isinstance(select, exp.Select) else None
    if isinstance(from_, exp.From):
        chain(from_.this, select.args.get("joins") or ())
    columns = [unit for unit in units if unit is not None]
    if ambiguous or not columns:
        return None
    merged = [unit for unit in columns if len(unit) > 1]
    if len(columns) == 1:
        read = columns[0]
    elif (dialect or "").lower() == "duckdb" and len(merged) == 1:
        read = merged[0]
    else:
        return None
    return next((key for key in read if key in bases), None)  # the merged column's base table


def _correlates(scope, dialect: str | None = None) -> bool:
    """Whether a bare or qualified name the scope's own sources do not hold is looked up in the
    enclosing query's sources (`_scopes_read`), as measured on PostgreSQL 16, DuckDB 1.5 and
    Oracle Free 23: yes for a subquery in an expression (a scalar subquery, EXISTS, IN), a LATERAL
    and Oracle's APPLY (whose query sqlglot reads as a subquery too), a branch of a set operation
    that is one of these, and on DuckDB any derived table, which DuckDB reads as a LATERAL (`FROM
    claim c, (SELECT secret FROM wide) l` reads claim's secret there; PostgreSQL and Oracle reject
    the name). No for everything else, where an engine may still look further out: a derived
    table inside a subquery reads the query enclosing that subquery on all three, and a CTE body
    inside one does on PostgreSQL and DuckDB, though neither reads the FROM beside it. A bare name
    only such a lookup reaches is bound to nothing and refused: a retry, never a read. A qualified one
    is bound where sqlglot relists it, in the enclosing query that has the source, among the sources
    its place there sees (`_sight`), and is not counted as bound in its own scope (`bound_here`)."""
    while scope is not None and scope.is_set_operation and scope.parent is not None:
        scope = scope.parent  # a branch reads what the set operation it belongs to reads
    if scope is None:
        return False
    if scope.is_subquery:
        return True
    return bool(scope.is_derived_table) and (dialect or "").lower() == "duckdb"
@dataclass(frozen=True)
class _Exposed:
    """A name a qualifier can read a source by: `aliased` where it is an alias the query gives the source (on Oracle an
    object column's attribute is read only through one), `schema` and `table` an unaliased table's own, as written,
    `position` which FROM entry holds the source (0 the FROM, k + 1 the k-th join), `source` what it reads (the
    base table's node, or the scope of a derived table, a CTE or a LATERAL; None for a pivoted source, whose columns
    no name is bound to), `node` the FROM entry's own node, which occurrence of a source it is, and `select` the
    query whose FROM holds it."""

    name: str
    aliased: bool
    schema: str | None
    table: str | None
    position: int
    source: object = None
    node: object = None
    select: object = None


class _OracleScopes:
    """The sources each name of a statement can see, as Oracle binds a name (measured on Oracle Free 23; a name no
    source it can see has is a function or a package member of that name to Oracle, or no column at all):

    - its own query's sources, all of them; but in a join's ON clause only those of its join group, a JOIN binding
      tighter than a comma, and of those only the ones joined so far;
    - in a correlated expression subquery (scalar, EXISTS, IN) also what the query around it sees where it sits;
    - in a LATERAL or CROSS APPLY also every source before it in its query's FROM, across a comma too, and what that
      query sees from outside;
    - in a derived table only what its query sees from outside (inside a correlated subquery, that subquery's
      outside), never that query's own sources;
    - in a CTE body nothing outside it;
    - in a set operation's branch what the set operation sees.

    `ok` is False where the scopes cannot be built, and then no name is known to see anything; nor does a scope the
    walk did not yield (a write's own, which sqlglot does not model)."""

    def __init__(self, ast: exp.Expression, dialect: str | None) -> None:
        self.dialect = dialect
        root = _bound_root(ast, dialect)
        self.ok = root is not None
        scopes = list(root.traverse()) if root is not None else []
        self.by_expression = {id(scope.expression): scope for scope in scopes}
        self.exposed = {id(scope): _exposed_by(scope, dialect) for scope in scopes}

    def scope_of(self, node: exp.Expression):
        """The nearest scope holding `node`, or None."""
        node = node.parent
        while node is not None:
            scope = self.by_expression.get(id(node))
            if scope is not None:
                return scope
            node = node.parent
        return None

    def reach(self, scope, at: exp.Expression) -> list[list[_Exposed]]:
        """What a name at `at`, in `scope`, can read a source by, nearest first."""
        group = _join_group(at, scope.expression)
        own = [entry for entry in self.exposed.get(id(scope), [])
               if group is None or group[0] <= entry.position <= group[1]]
        return [own, *self.outside(scope)]

    def outside(self, scope) -> list[list[_Exposed]]:
        """What a name in `scope` can read from outside it."""
        parent, kind = scope.parent, scope.scope_type
        if parent is None or kind in (ScopeType.ROOT, ScopeType.CTE):
            return []
        if kind is ScopeType.DERIVED_TABLE:
            return self.outside(parent)
        if kind is ScopeType.UDTF:
            position = _position(scope.expression, parent.expression)
            return [[entry for entry in self.exposed.get(id(parent), []) if entry.position < position],
                    *self.outside(parent)]
        return self.reach(parent, scope.expression)  # an expression subquery, a LATERAL's own query, a branch

    def sees(self, node: exp.Expression) -> list[list[_Exposed]] | None:
        """`reach` for the name `node`, or None where no scope holds it."""
        scope = self.scope_of(node) if self.ok else None
        return None if scope is None else self.reach(scope, node)

    def reads_the_write(self, node: exp.Expression) -> bool:
        """Whether the name `node` reads, past every source it can see (`reach`), the table an UPDATE writes from a
        query in its SET or WHERE, or a DELETE from one in its WHERE: Oracle reads a name there through that table's
        alias, or its name where it has none (measured on Oracle Free 23)."""
        scope = self.scope_of(node) if self.ok else None
        while scope is not None:
            parent, kind = scope.parent, scope.scope_type
            if parent is None or kind in (ScopeType.ROOT, ScopeType.CTE):
                return False
            write = parent.expression
            if isinstance(write, (exp.Update, exp.Delete)):
                place = scope.expression
                while place.parent is not None and place.parent is not write:
                    place = place.parent
                return kind is ScopeType.SUBQUERY and place.parent is write and place.arg_key in (
                    ("expressions", "where") if isinstance(write, exp.Update) else ("where",))
            scope = parent
        return False


def unbound_qualifiers(ast: exp.Expression, dialect: str | None = None) -> set[int]:
    """`id(column node)` for every column whose qualifier, read whole, names no source the column can see, as Oracle
    binds a qualifier (`_OracleScopes`). Where the scopes cannot be built, every qualified column.

    The whole qualifier must name a source. `T.C`: one of those names. `A.B.C`: `A` an alias one of them is given (`B`
    a column, `C` its attribute), or `A.B` a table read with no alias whose own schema and name are `A` and `B`. Longer:
    `A` an alias. A column named by a call (`OTHER.F(x) WITHIN GROUP (...)`) is a call, read with the calls.

    Names are read as the engine reads them (`resolve_identifier`)."""
    columns = [column for column in ast.find_all(exp.Column)
               if column.args.get("table") is not None and column.this.find(exp.Func) is None]
    if not columns:
        return set()
    scopes = _OracleScopes(ast, dialect)
    written = written_name(ast, dialect)
    unbound: set[int] = set()
    for column in columns:
        reach = scopes.sees(column)
        if reach is not None and _names_a_source(column, reach, dialect):
            continue
        if (reach is not None and written is not None and column.args.get("db") is None
                and column.args.get("catalog") is None and resolve_identifier(column.args["table"], dialect) == written
                and scopes.reads_the_write(column)):
            continue  # the written table, read from a query in the write's own SET or WHERE
        unbound.add(id(column))
    return unbound


def written_name(ast: exp.Expression, dialect: str | None) -> str | None:
    """The name an UPDATE's or a DELETE's own table goes by, as the engine reads it: its alias where it has one, else
    its name; None for any other statement."""
    table = ast.this if isinstance(ast, (exp.Update, exp.Delete)) else None
    if not isinstance(table, exp.Table):
        return None
    alias = table.args.get("alias")
    return resolve_identifier(alias.this if alias is not None and alias.this is not None else table.this, dialect)


def bare_names(ast: exp.Expression) -> list[exp.Expression]:
    """Every name with no qualifier Oracle reads as a column or, where no source it can see has the column, as a
    no-argument function of that name: a column named by an identifier alone, and a bare word (a Var) anywhere Oracle
    does not read a keyword, by the one reading of where a word is a keyword (`reading.var_is_a_keyword`: an
    INTERVAL's unit, EXTRACT's part and the other keyword slots), where the call holding it writes it bare for Oracle
    (measured: `TRUNC(created, LEAKFN)` ran the schema's `LEAKFN`)."""
    from mnemiq.sql.reading import var_is_a_keyword

    found: list[exp.Expression] = [column for column in ast.find_all(exp.Column)
                                   if column.args.get("table") is None and isinstance(column.this, exp.Identifier)]
    for var in ast.find_all(exp.Var):
        if not var_is_a_keyword(var, _ORACLE) and re.fullmatch(r"[^\W\d][\w$#]*", var.name) and _written_bare(var):
            found.append(var)
    return found


def _written_bare(var: exp.Var) -> bool:
    """Whether the function holding `var` writes its word bare when rendered for Oracle, not as a literal (sqlglot
    reads `DATE_ADD(x, 1, 'DAY')` back with the unit a word, which Oracle reads as the literal written)."""
    from mnemiq.sql.functions import _LITERALS

    try:
        tokens = Dialect.get_or_raise("oracle").tokenize(var.parent.sql(dialect="oracle"))
    except Exception:
        return True  # cannot tell: read as the word
    return any(token.text.upper() == var.name.upper() and token.token_type not in _LITERALS for token in tokens)


@dataclass(frozen=True)
class OracleBinding:
    """What Oracle reads one name as (`oracle_bindings`).

    `kind` is one of:

    - `column`: a column of a base table, `table` its key and `column` the name as the schema lists it;
    - `output`: a name a derived table, a CTE or a LATERAL exposes, whose own nodes are bound in their own scope,
      `via` the node of the source that exposes it;
    (`source`, of a `column` and an `output`: the FROM entry's node the name is read through, which occurrence of its
    source it is; `through`, the FROM entries from that one down the stars the name is read through, by the reading
    that binds it (`_exposure`), to the one whose own column or projection it reads);
    - `joined`: a column of the sources a USING join on its name joins, or a NATURAL join on the columns they share,
      read unqualified, which Oracle reads as the joined column (measured on Oracle Free 23; qualified, Oracle refuses
      it, ORA-25154 and ORA-25155);
    - `alias`: a select alias Oracle reads there;
    - `answered`: a word in `answered`, unquoted, that no column of a source the name can see has: Oracle's own
      builtin or pseudo-column, which no function a schema defines takes; what the grant makes of it is another
      rule's;
    - `unbound`: no column of a source the name can see, which Oracle runs as a function of that name, or refuses;
    - `missing`: a qualifier naming a source that has no column of that name, which Oracle refuses;
    - `ambiguous`: a column of more than one of the sources nearest the name that have it, or read through a
      qualifier more than one of them goes by, which Oracle refuses;
    - `alike`: read through a source whose name as written another source of its scope shares (`"o"` and `o`), which
      this reading does not tell apart;
    - `unreadable`: read through a source whose own scopes sqlglot cannot read;
    - `generated`: a name the engine makes up for a duplicate output column (`GENERATED_NAME`);
    - `unmodelled`: a pivoted source, whose columns no name is bound to here;
    - `listed`: a name whose spelling as written is a column of a source it can see (`table`, `column`), which Oracle
      reads as another name (unquoted `id` is ID, and a column listed `id` was created quoted);
    - `unmeasured`: a name holding a letter whose fold on Oracle is not measured (`identifiers.resolve_exactly`)."""

    kind: str
    table: str | None = None
    column: str | None = None
    via: exp.Expression | None = dataclasses.field(default=None, compare=False, repr=False)
    source: exp.Expression | None = dataclasses.field(default=None, compare=False, repr=False)
    through: tuple = dataclasses.field(default=(), compare=False, repr=False)


_ORACLE = "oracle"


def oracle_bindings(ast: exp.Expression, columns, answered: frozenset[str],
                    aliases=None) -> dict[int, OracleBinding]:
    """`id(node)` -> what Oracle reads the name as, for every name in `ast` Oracle reads as a column or as a
    no-argument function of that name: each column named by an identifier, qualified or not, and each bare word
    `bare_names` reads where no keyword stands. Bound as Oracle binds a name (`_OracleScopes`, measured on Oracle Free 23),
    over `columns`, every column of every table the decider knows of, the grant's and the hidden ones alike
    (`known_columns`), by Oracle's identifier rule alone: an unquoted name folded as Oracle folds it, a quoted one kept
    as written, and the stored name matched exactly.

    A bare name binds to the nearest of its levels with a source that has it: its own query's sources (a join's ON its
    join group alone), then the query around it as `_OracleScopes` reads that. A qualified name binds to the nearest
    source of its qualifier's name, and to that source's column, or else names a table read with no alias by its
    schema and name; three parts and more after an alias are an object column's attribute, bound to the column.
    `aliases(node)` gives the select aliases Oracle reads a bare name as there, resolved, and whether they are read
    before the columns of a source (a bare ORDER BY item) or only where no column has the name; None reads no alias.
    A word in `answered`, unquoted, binds as `answered` where no column has it: the binding says what Oracle reads,
    and whether the statement may read it is for the decider's other rules. Where the scopes cannot be built,
    or a scope is one the walk does not model, every name is `unbound`."""
    scopes = _OracleScopes(ast, _ORACLE)
    found: dict[int, OracleBinding] = {}
    names = [column for column in ast.find_all(exp.Column) if isinstance(column.this, exp.Identifier)]
    names += [node for node in bare_names(ast) if isinstance(node, exp.Var)]
    for node in names:
        found[id(node)] = _oracle_binding(node, scopes, columns, answered, aliases)
    return found


def _measured(column: exp.Column) -> bool:
    """Whether Oracle's fold of every part of the name is measured (`resolve_exactly`)."""
    parts = [column.args.get(key) for key in ("catalog", "db", "table")] + [column.this]
    return all(resolve_exactly(part.name, quoted=bool(part.args.get("quoted")), dialect=_ORACLE) is not None
               for part in parts if isinstance(part, exp.Identifier))


def _oracle_binding(node: exp.Expression, scopes: _OracleScopes, columns, answered, aliases) -> OracleBinding:
    reach = scopes.sees(node)
    if reach is None:
        return OracleBinding("unbound")
    column = node if isinstance(node, exp.Column) else exp.column(node.name)
    if not _measured(column):
        return OracleBinding("unmeasured")
    parts = [resolve_identifier(column.args[key], _ORACLE) for key in ("catalog", "db", "table")
             if column.args.get(key) is not None]
    if parts:
        return _qualified_binding(column, parts, reach, columns)
    name = resolve_identifier(column.this, _ORACLE)
    read_as, first = aliases(node) if aliases is not None and isinstance(node, exp.Column) else (frozenset(), False)
    if first and name in read_as:
        return OracleBinding("alias")
    for level in reach:
        found = [(entry, hit) for entry in level if (hit := _source_binding(entry, column, columns)) is not None]
        alike = next((hit for _, hit in found if hit.kind == "alike"), None)
        if alike is not None:
            return alike
        if len(found) > 1 and _joined_by_name([entry for entry, _ in found], name):
            return OracleBinding("joined")
        # Two of the level's sources holding the name, two occurrences of one table or two derived tables alike
        # included, is ambiguous to Oracle (measured on Oracle Free 23: ORA-00918).
        if len({id(entry.node) if entry.node is not None else id(entry) for entry, _ in found}) > 1:
            return OracleBinding("ambiguous")
        if found:
            return found[0][1]
    if name in read_as:
        return OracleBinding("alias")
    if not column.this.args.get("quoted") and name in answered:
        return OracleBinding("answered")
    listed = next((found for level in reach for entry in level
                   if (found := _listed_as_written(entry, column, columns)) is not None), None)
    return listed or OracleBinding("unbound")


def _joined_by_name(entries: list[_Exposed], name: str) -> bool:
    """Whether the sources `entries` hold, each with a column of `name` at one level, are those joined on `name`: each
    the right side of a USING join on it, or of a NATURAL join whose left side (its sources from the last comma before
    it) has a column of it too, but for one before them. Measured on Oracle Free 23: a chain of USING or of NATURAL
    joins on the name reads it as one column, a NATURAL join of a table with itself on every column; a third source with
    a column of the name, joined ON or by another key, makes it ambiguous (ORA-00918)."""
    select = entries[0].select  # the query of the level the name is bound in
    if not isinstance(select, exp.Select):
        return False
    joins = select.args.get("joins") or []
    holding = {entry.position for entry in entries}
    joined = set()
    for at, join in enumerate(joins):
        if any(resolve_identifier(key, _ORACLE) == name for key in join.args.get("using") or ()):
            joined.add(at + 1)
        elif (join.args.get("method") or "").upper() == "NATURAL" and at + 1 in holding:
            left = max([0, *(index + 1 for index, earlier in enumerate(joins[:at]) if _is_comma(earlier))])
            if any(left <= position <= at for position in holding):
                joined.add(at + 1)
    return bool(joined) and sum(entry.position not in joined for entry in entries) <= 1


def _qualified_binding(column: exp.Column, parts: list, reach: list[list[_Exposed]], columns) -> OracleBinding:
    named = next(([entry for entry in level if entry.name and entry.name == parts[0]] for level in reach
                  if any(entry.name and entry.name == parts[0] for entry in level)), [])
    if len(named) > 1:
        # One name two sources of the nearest level go by (`o` and `"O"`: one alias written twice), which Oracle
        # refuses a name read through (ORA-00918, measured).
        return OracleBinding("ambiguous")
    nearest = named[0] if named else None
    if len(parts) == 1:
        if nearest is None:
            return OracleBinding("unbound")
        if isinstance(column.parent, exp.Dot) and column.arg_key == "this" and not nearest.aliased:
            return OracleBinding("unbound")  # a field read through no alias: Oracle reads a field only after one
        return _named_binding(nearest, column, columns)
    if nearest is not None and nearest.aliased:
        # An alias, a column of its source, and that column's attributes: bound to the column.
        held = [column.args[key] for key in ("catalog", "db", "table") if column.args.get(key) is not None]
        return _named_binding(nearest, exp.column(held[1].copy()), columns)
    if len(parts) == 2:
        for level in reach:
            for entry in level:
                if not entry.aliased and (entry.schema, entry.table) == (parts[0], parts[1]):
                    return _named_binding(entry, column, columns)
    return OracleBinding("unbound")


def _named_binding(entry: _Exposed, column: exp.Column, columns) -> OracleBinding:
    """The column of `entry`'s source a qualified name reads, by Oracle's reading of the name."""
    return (_source_binding(entry, column, columns) or _listed_as_written(entry, column, columns)
            or OracleBinding("missing"))


def _source_binding(entry: _Exposed, column: exp.Column, columns) -> OracleBinding | None:
    """What `entry`'s source reads a column of `column`'s name as, by Oracle's reading of the name, or None where it
    has none."""
    source = entry.source
    if source is None:
        return OracleBinding("unmodelled")
    if source is _ALIKE:
        return OracleBinding("alike")
    occurrence = entry.node if isinstance(entry.node, exp.Expression) else None
    if isinstance(source, exp.Table):
        key = object_key(source)
        listed = columns.get(key) if columns is not None else None
        name = resolve_identifier(column.this, _ORACLE)
        return (OracleBinding("column", key, name, source=occurrence, through=(occurrence,))
                if listed and name in listed else None)
    trail: list = []
    try:
        exposed = _exposed(source, column, columns, _ORACLE, trail)
    except OptimizeError as exc:
        # sqlglot's "Alias already used": two sources under one key, written alike; any other error of its scopes
        # leaves the source's reading unknown.
        return OracleBinding("alike" if str(exc).startswith("Alias already used") else "unreadable")
    if exposed is None:
        return None
    if exposed == ("table", AMBIGUOUS_SOURCE):
        return OracleBinding("ambiguous")  # a star's qualifier more than one source goes by (`_exposure`)
    if exposed == ("table", UNBOUND_SOURCE):
        return OracleBinding("unbound")  # a star's qualifier no source of its own FROM goes by
    through = (occurrence, *trail)
    if exposed == _NAMED:
        return OracleBinding("output", via=getattr(source, "expression", None), source=occurrence, through=through)
    if exposed == ("table", GENERATED_NAME):
        return OracleBinding("generated")
    return OracleBinding("column", exposed[1], resolve_identifier(column.this, _ORACLE), source=occurrence,
                         through=through if exposed[0] == "table" else ())


def _listed_as_written(entry: _Exposed, column: exp.Column, columns) -> OracleBinding | None:
    """`listed` where `entry` is a base table listing the name as written, which Oracle reads as another."""
    source = entry.source
    if not isinstance(source, exp.Table) or columns is None:
        return None
    key = object_key(source)
    return OracleBinding("listed", key, column.name) if column.name in (columns.get(key) or ()) else None


def _exposed_by(scope, dialect: str | None) -> list[_Exposed]:
    """The names a scope's own sources are known by: a source's alias where it has one (a PIVOT's or UNPIVOT's where it
    is pivoted), else a table's name, with its schema as written. An unaliased derived table has none, and its columns
    are read under the empty name."""
    expression = scope.expression
    found: list[_Exposed] = []
    nodes = [*scope.tables, *scope.derived_tables, *scope.udtfs]
    # sqlglot keys a scope's sources by the name as written: two sources written alike (`"o"` and `o`, two aliases on
    # Oracle) share one key, and the key holds one of them. Neither is read through it.
    written = collections.Counter(node.alias_or_name for node in nodes if node.alias_or_name)
    for node in nodes:
        position = _position(node, expression)
        pivots = node.args.get("pivots") or []
        alias = pivots[-1].args.get("alias") if pivots else node.args.get("alias")
        # The one reading of an item's name (`identifiers.entry_name`), the shared binding's too.
        name = entry_name(node, dialect) if alias is not None and alias.this is not None else None
        source = None if pivots else scope.sources.get(node.alias_or_name)
        if written[node.alias_or_name] > 1:
            source = _ALIKE
        if source is None and not pivots and isinstance(node, exp.Table):
            source = node
        if name:
            found.append(_Exposed(name, True, None, None, position, source, node, expression))
        elif isinstance(node, exp.Table) and not pivots:
            db = node.args.get("db")
            found.append(_Exposed(resolve_identifier(node.this, dialect), False,
                                  resolve_identifier(db, dialect) if db is not None else None,
                                  resolve_identifier(node.this, dialect), position, source, node, expression))
        elif pivots:
            found.append(_Exposed("", True, None, None, position, None, node, expression))
        else:
            found.append(_Exposed("", False, None, None, position, source, node, expression))
    return found


def _position(node: exp.Expression, query: exp.Expression) -> int:
    """Which FROM entry of `query` holds `node`: 0 the FROM, k + 1 the k-th join, and after every join otherwise."""
    joins = query.args.get("joins") or []
    child = node
    while child is not None and child.parent is not query:
        child = child.parent
    if child is None or child.arg_key == "from_":
        return 0
    return next((index + 1 for index, join in enumerate(joins) if join is child), len(joins) + 1)


def _is_comma(join: exp.Join) -> bool:
    """A join written with a comma: no ON, USING, kind, side or method, and no APPLY."""
    if any(join.args.get(key) for key in ("on", "using", "kind", "side", "method")):
        return False
    return not (isinstance(join.this, exp.Lateral) and join.this.args.get("cross_apply") is not None)


def _join_group(node: exp.Expression, query: exp.Expression) -> tuple[int, int] | None:
    """The FROM entries of `query` a name at `node` can read where `node` sits in one of its joins' ON or USING clause:
    that join's group (from the entry after the last comma before it) up to the join's own entry; None elsewhere."""
    child = node
    while child is not None and child is not query:
        parent = child.parent
        if isinstance(parent, exp.Join) and parent.parent is query and child.arg_key in ("on", "using"):
            joins = query.args.get("joins") or []
            last = _position(parent, query)
            first = max([0, *(index + 1 for index, join in enumerate(joins[:last - 1]) if _is_comma(join))])
            return first, last
        child = parent
    return None


def _names_a_source(column: exp.Column, reach: list[list[_Exposed]], dialect: str | None) -> bool:
    parts = [resolve_identifier(column.args[key], dialect) for key in ("catalog", "db", "table")
             if column.args.get(key) is not None]
    nearest = next((entry for level in reach for entry in level if entry.name and entry.name == parts[0]), None)
    if len(parts) == 1:
        return nearest is not None
    if nearest is not None and nearest.aliased:
        return True  # an alias, a column of it, and the column's attributes
    return len(parts) == 2 and any(not entry.aliased and (entry.schema, entry.table) == (parts[0], parts[1])
                                   for level in reach for entry in level)


def column_tables(ast: exp.Expression, dialect: str | None = None,
                  columns: dict[str, set[str]] | None = None,
                  named: set[int] | None = None,
                  bound_here: set[int] | None = None,
                  placed: dict[int, tuple] | None = None,
                  items: dict[int, tuple] | None = None) -> dict[int, str] | None:
    """`id(column node)` -> the base table its qualifier names **in that column's own scope**,
    or **None** when the scopes could not be resolved at all. `named`, when given, collects the
    ids of columns that resolve to a named projection of a derived source or a CTE's or
    LATERAL's column-list name, whose own nodes are checked in that scope: `check_access` lets
    those by and refuses every other column bound to nothing, a bare name allowed only as an alias
    of its own SELECT where the engine reads one (the review gate on #167: a CTE's list names made
    known statement-wide let `WITH w(secret) AS (SELECT 1) SELECT secret FROM claim` read a hidden
    column). `bound_here`, when given, collects the ids of columns of a scope's own query bound by a
    source of that scope, as against one bound a scope out (by the outward walk, or relisted from a
    query inside it). `placed`, when given, gets for each bare column bound to a base table the FROM
    item it is read from, as `(scope, key, own)`: the scope whose FROM holds the item, the item's key
    there (`_from_items`), and the column's own scope; the item is of its own scope, or of the
    enclosing scope the outward walk bound it in; the key is `MERGED` for a bare name the joins of
    its own scope merge (`_merged_key`). `items`, when given, gets for each column and star with a
    written qualifier the FROM item the qualifier is read from, as `(scope, key, own)`: the scope whose
    FROM holds the item, the item's key there, and the column's own scope (None outside every query);
    `(None, target, own)` for a write's own target.

    None and `{}` are different answers and the difference is the finding. An empty map used to
    mean both "resolved, and no column resolves to a base table" and "the resolver failed", so
    a failure was read as the former: `cls` concluded a denied column belonged to no table and
    let it through. That is the same collapse as M2's outage-versus-empty-policy and M34's
    missing-versus-unreadable baseline -- an absence and a failure wearing one value.

    A missing entry within a returned map means "this qualifier names a CTE or a derived table
    whose own projection names the column", or a column no scope settled.

    `columns` is the schema the exposure walk reads, table key to column names: a caller passes
    what it knows (the grant's and the policy's columns together, in `decide`); a table the
    schema does not list, or lists from the grant alone without the name, owns the name where it
    comes before every table under the same star listed with it, since it may hold the name and
    the engine binds the first (M215), and where no table under the star is listed with it. A
    qualifier naming a derived table or CTE is bound
    through what that source EXPOSES under the column's name (M181): the first star reaching a
    base table that has the column binds it to that table, as `SELECT d.secret FROM (SELECT *
    FROM claim) d` reads claim's secret, which a qualifier answered "derived, no table" let
    through hidden, denied or masked; a source exposing nothing under the name leaves the column
    for the next scope out, as the engine binds `SELECT (SELECT d.secret FROM (SELECT id FROM
    claim) d) FROM other d` to other (M182), where an unbound column was read by no check.

    M31 made `base_tables` scope-aware and stopped there. Both consumers went on building ONE
    alias->table dictionary across every scope, so in

        SELECT q.secret FROM inner_t q UNION ALL SELECT q.secret FROM outer_t q

    the second `q` overwrote the first and a denied column was resolved against the permitted
    table. The resolver was right; the map that consumed it was still flat.
    """
    root = _bound_root(ast, dialect)
    if root is None or _unscoped_ctes(ast, root):
        return None
    if _scope_missed_a_read(ast, _walked_reads(ast, root, dialect), dialect):
        return None  # the coverage `base_tables` falls back on is not trusted for columns either

    out: dict[int, str] = {}
    settled: set[int] = set()  # columns a scope has answered for, with a base table or without
    by_query = {id(scope.expression): scope for scope in root.traverse()} if items is not None else {}

    def record_item(column: exp.Expression, scope, key) -> None:
        if items is not None:
            items[id(column)] = (scope, key, by_query.get(id(column.find_ancestor(exp.Select, exp.SetOperation))))

    for scope in root.traverse():
        # The base tables the scope reads, and every other source it selects from (a CTE's or a
        # derived table's), each by its alias's resolved spelling: a qualifier naming one of the
        # latter is answered by what that source exposes under the column's name (`_exposure`).
        local, by_alias, bases, others, shared = _scope_names(scope, dialect)
        # What each position of the scope's FROM sees of it (`_sight`): a name in a join's ON, or
        # inside a FROM item, is bound among the sources it sees, and refused where one it does not
        # see holds the name or goes by the qualifier.
        sight = _sight_of(scope.expression, dialect)
        # sqlglot lists no unqualified HAVING or QUALIFY column in a scope (it reads them all as
        # the query's own names), no ORDER BY or DISTINCT ON column matching one, and of a window only its own
        # ORDER BY columns, where DuckDB reads an output alias for a bare ORDER BY item, or a
        # bare HAVING name outside every call, alone (measured: `HAVING secret > 0` beside `id
        # AS secret` filters by the alias, `ORDER BY secret` sorts by it) and the source column
        # everywhere else: inside any call, aggregate, FILTER or window, or an ORDER BY
        # expression (`HAVING max(secret) = 'x'`, `ORDER BY lower(secret)`, `ORDER BY
        # first_value(secret) OVER (...)`, `HAVING count(*) FILTER (WHERE secret LIKE 'Z%') > 0`,
        # `HAVING arbitrary(secret) ...`, `QUALIFY first_value(secret) OVER (...) ...` all read
        # claim's secret, M189 and the ui lane's replay at cb90806; `HAVING sum(netpaid) > ...`
        # over a CTE exposing netpaid went unvisited here and fell to the flat rule: TPC-DS q23
        # and q24). Those are read with the scope's columns, fail-closed: where the engine reads
        # the alias and this reads the source, the cost is a refusal, never a reading.
        in_having: list = []
        if isinstance(scope.expression, exp.Select):
            # Each output name as the engine reads it, its quoting kept: sqlglot drops from the scope a bare ORDER BY or
            # DISTINCT ON name spelled as an output, but on PostgreSQL `ORDER BY Ssn` beside `note AS "Ssn"` is no read
            # of that output (it is ssn) and reads the column ssn, which is bound here then. On an engine this package
            # has no rules for (`identifiers.reads_column_names`), MySQL among them, an output name is folded as
            # written whatever its quoting, as it was before the engines with rules read it as they do.
            own = {resolve_identifier(projection.args.get("alias"), dialect) if reads_column_names(dialect)
                   else resolve(projection.alias, quoted=False, dialect=dialect)
                   for projection in scope.expression.selects
                   if isinstance(projection, exp.Alias) and projection.alias}
            listed_ids = {id(column) for column in getattr(scope, "columns", ())}

            def reads_the_alias(column: exp.Column, clause) -> bool:
                name = resolve_identifier(column.this, dialect)
                if name not in own:
                    return False
                if isinstance(clause, exp.Order):
                    # The bare alias, parentheses aside: `ORDER BY (secret) DESC` sorts by the
                    # alias as `ORDER BY secret DESC` does (Codex's thirteenth review of #167).
                    ordered = column.parent
                    while isinstance(ordered, exp.Paren):
                        ordered = ordered.parent
                    return isinstance(ordered, exp.Ordered) and ordered.parent is clause
                if isinstance(clause, exp.Distinct):
                    # A DISTINCT ON item reads the alias as a bare ORDER BY item does, parentheses
                    # aside, and the source column inside an expression (`DISTINCT ON (secret ||
                    # '')` beside `id AS secret` deduplicates on claim's secret, measured on DuckDB).
                    item = column.parent
                    while isinstance(item, exp.Paren):
                        item = item.parent
                    return item is clause.args.get("on")
                if isinstance(clause, exp.Having):
                    # In HAVING DuckDB reads the alias through scalar expressions, connectors,
                    # CASE and COALESCE (measured: `HAVING abs(secret) = 1`, `HAVING secret > 0
                    # OR secret = 1` beside `id AS secret` run on the alias; Codex's eleventh
                    # review of #167 and the ui lane's replay at 3f01ef8, where sqlglot's Or
                    # and Case being Funcs refused them) and the source column inside an
                    # aggregate, a FILTER, a window, or a call it does not know (`arbitrary`),
                    # fail-closed; a grouped name is the source too (`GROUP BY id, secret
                    # HAVING lower(secret) = ...`, the review gate on 4fc447f), and is checked
                    # at the GROUP BY, which lists it among the scope's columns. Oracle reads
                    # no alias in HAVING at all. The walk stops at the clause.
                    if dialect != "duckdb":
                        return False
                    node = column.parent
                    while node is not None and node is not clause:
                        if isinstance(node, (exp.AggFunc, exp.Filter, exp.Window, exp.WindowSpec,
                                             exp.Anonymous)):
                            return False
                        node = node.parent
                    return True
                return False

            distinct = scope.expression.args.get("distinct")
            distinct_on = distinct if distinct is not None and distinct.args.get("on") is not None else None
            for clause in (scope.expression.args.get("having"), scope.expression.args.get("order"),
                           scope.expression.args.get("qualify"), distinct_on):
                if clause is None:
                    continue
                in_having += [
                    column for column in clause.find_all(exp.Column)
                    if not column.table and id(column) not in listed_ids
                    and column.find_ancestor(exp.Select) is scope.expression
                    and not reads_the_alias(column, clause)]
        if isinstance(scope.expression, exp.Select):
            # A qualified star is no column sqlglot lists in a scope; its qualifier is bound here, in
            # the star's own FROM by the engine's names, wherever the scope's own query reads it (a
            # projection, `COUNT(c.*)`), and a star whose qualifier names none of it is left unbound,
            # which `check_access` refuses (a star does not read outward). What a star reads is the
            # star rules' to decide (`guard.unnamed_read`, the projection check).
            for star in scope.expression.find_all(exp.Column):
                if not (isinstance(star.this, exp.Star) and star.table
                        and star.find_ancestor(exp.Select) is scope.expression):
                    continue
                qualifier = _qualifier_in(scope, star, dialect, columns)
                if qualifier in shared:
                    out[id(star)] = AMBIGUOUS_SOURCE
                elif _unseen_qualifier(scope, _seen_from(star, scope.expression, sight), qualifier, dialect):
                    out[id(star)] = INVISIBLE_SOURCE  # a SEMI or ANTI join's right side: no source of the star
                elif qualifier in local:
                    out[id(star)] = local[qualifier]
                    record_item(star, scope, _item_named(scope, qualifier, dialect))
                elif qualifier in by_alias and named is not None:
                    named.add(id(star))
                    record_item(star, scope, _item_named(scope, qualifier, dialect))
                settled.add(id(star))
        for column in [*getattr(scope, "columns", ()), *in_having]:
            # Bound once, in the nearest scope that names the qualifier, as every engine binds it
            # (`traverse` yields a scope after the scopes inside it). sqlglot lists a subquery's
            # external columns in the enclosing scope as well, and calls `D.secret` external when
            # the source is `d`, so `SELECT (SELECT D.secret FROM claim d) FROM other D` was bound
            # to `claim` here and then, a scope up, to `other`, whose grant of `secret` approved a
            # read of claim's, deny and mask included (Codex's review of #167).
            if id(column) in settled:
                continue
            qualifier = _qualifier_in(scope, column, dialect, columns)
            if not qualifier:
                # An unqualified column in a scope whose only source is a derived table or CTE
                # reads it as a qualified one would, so both spellings resolve the same way:
                # `SELECT secret FROM (SELECT *, 'NAMED' AS secret FROM claim) d` reads the
                # star's column first, as `d.secret` does (the ui lane's replay of #167). With
                # a base table among the sources, the table that holds it as the schema lists it
                # (below); a name bound to nothing is refused by `check_access` unless it is an
                # alias of its own SELECT where the engine reads one.
                if column.find_ancestor(exp.Select, exp.SetOperation) is not scope.expression:
                    # sqlglot lists an inner scope's external columns in the enclosing scope too
                    # (a RENAME item's column inside a derived table's star among them); a bare
                    # column is bound in the scope whose SELECT holds it, walking outward from
                    # there, not where it is relisted.
                    continue
                renamed = _renamed_by_star(column)
                if renamed is not None:
                    found = _star_item_binding(scope, renamed, column, bases, columns, dialect)
                    if found is not None:
                        settled.add(id(column))
                        if bound_here is not None:
                            bound_here.add(id(column))
                        if found is not _NAMED:
                            out[id(column)] = found[1]
                        elif named is not None:
                            named.add(id(column))
                    continue
                seen = _seen_from(column, scope.expression, sight)
                if _unseen_holder(scope, seen, column, columns, bases, dialect):
                    # A source this position does not see holds the name (a table joined after the
                    # ON, one to the LATERAL's right): the engine passes it over, outward, which this
                    # does not follow. Refused.
                    out[id(column)] = INVISIBLE_SOURCE
                    settled.add(id(column))
                    continue
                # Past this, no source the position does not see may hold the name: those it sees
                # are the only holders below.
                fallback = fallback_at = None
                if bases:
                    # A base table listed with the name binds it, in every scope: the engine
                    # binds a source column before the query's own alias of the same name in
                    # the SELECT list, WHERE and GROUP BY, so `SELECT id AS secret, secret FROM
                    # claim` reads claim's secret, hidden or not (Codex's seventh review of
                    # #167, under the complete schema; `check_access`'s alias allowance passed
                    # it). Checked before any derived source (Codex's fifth review: `FROM wide w
                    # CROSS JOIN (SELECT *, 'SAFE' AS secret FROM claim) d` let a bare `secret`
                    # through on the inner alias), which is harmless since the engine refuses a
                    # name two sources expose as ambiguous. As under a star, a table listed in
                    # full and lacking the name does not have it; one listed from the grant
                    # alone, or not listed, may, and beside a derived source falls closed below
                    # once none exposes the name (the review gate: bound outward instead,
                    # `SELECT (SELECT secret FROM claim c CROSS JOIN (SELECT id AS x FROM wide)
                    # d LIMIT 1) FROM other o` read claim's secret through other's grant). Over
                    # base tables alone, a name no table lists is bound outward where the engine
                    # reads names outward (`_bound_outward_listed`), or to nothing, which
                    # `check_access` allows only as the query's own alias. The deciding paths that
                    # pass the policy decide under its complete schema; the enrichment examples'
                    # validation passes every column of the snapshot and no policy. Deciding from
                    # the grant alone, a table may hide a name it does not list, and such a name
                    # is refused unless it is an alias.
                    listed_with, holders = [], []
                    for source in _from_items(scope):
                        if seen is not None and source not in seen:
                            continue  # unseen, and no holder of the name (above)
                        key = bases.get(source)  # each base table, by sqlglot's own key for it
                        if key is None:
                            continue
                        if _schema_lists(columns, key, column, dialect):
                            listed_with.append(key)
                            holders.append(source)
                        elif others and (columns is None or key not in columns
                                           or key not in getattr(columns, "complete", ())):
                            if fallback is None:
                                fallback, fallback_at = key, source
                    if len(listed_with) == 1:
                        out[id(column)] = listed_with[0]
                        settled.add(id(column))
                        if bound_here is not None:
                            bound_here.add(id(column))
                        if placed is not None:
                            placed[id(column)] = (scope, holders[0], scope)
                        continue
                    if listed_with:
                        # Two base tables listed with the name: the engine refuses the reference
                        # as ambiguous and reads neither. So does this, over every column the tables
                        # hold, hidden ones too: unless the name is a key a USING or NATURAL join of
                        # its FROM merges into the one column the engine reads (`_merged_key`), read as
                        # the column of that merged column's first base table here; every table's key is
                        # held to the grant and the policy by the join-key rules.
                        exposers = [key for key, (_, source) in _from_items(scope).items()
                                    if key not in bases and (seen is None or key in seen)
                                    and _exposed(source, column, columns, dialect) is not None]
                        merged = _merged_key(scope.expression, column, dialect, holders, exposers)
                        out[id(column)] = (listed_with[holders.index(merged)] if merged in holders
                                           else AMBIGUOUS_SOURCE)
                        if placed is not None and merged in holders:
                            placed[id(column)] = (scope, MERGED, scope)
                        settled.add(id(column))
                        if bound_here is not None:
                            bound_here.add(id(column))
                        continue
                    if not others:
                        # Over base tables alone and listed with the name nowhere. Where every
                        # table of the scope is listed in full the name is none of theirs, and the
                        # engine reads it a scope out where it reads names outward, from a source
                        # that has it: bound there (`_bound_outward_listed`). Otherwise, or where no
                        # such source has it, it is bound to nothing, and `check_access` allows it
                        # only as the query's own alias (`SELECT (SELECT id AS k FROM wide GROUP BY
                        # k LIMIT 1) FROM claim`). A scope with no source at all binds outward
                        # below, as the engine does.
                        if all(key in getattr(columns, "complete", ()) for key in bases.values()):
                            where: list = []
                            found = (_read_in_its_own_select(scope, column, columns, dialect)
                                     or _bound_outward_listed(scope, column, columns, dialect, where))
                            if found is not None:
                                settled.add(id(column))
                                if found is not _NAMED:
                                    out[id(column)] = found[1]
                                    if placed is not None and where and where[0][1] is not None:
                                        placed[id(column)] = (*where[0], scope)
                                elif named is not None:
                                    named.add(id(column))
                        continue
                # A bare name in ORDER BY or HAVING that is the query's own alias never reaches
                # here: sqlglot resolves it to the alias before listing the scope's columns, as
                # the engine reads it (measured, a source column of the same name included). In
                # the projection, a WHERE or a GROUP BY the engine reads the source's column
                # whatever an alias is called (DuckDB groups `GROUP BY secret` by the source's
                # secret beside `id AS secret`), so those bind below; a GROUP BY alias the source
                # cannot be shown to lack falls closed, and the complete schema shows it. With
                # several derived sources the engine binds the bare name to the one that exposes
                # it (measured; two exposing it is its own error), read here in FROM order
                # (Codex's fourth review of #167: a second source had switched this binding off).
                found = via = None
                exposers = _sure_exposers(scope, column, columns, dialect, bases, seen)
                if len(exposers) > 1:
                    # Two items of the FROM expose the name (two references to one WITH query among them): the
                    # engine reads it as ambiguous, unless a USING or NATURAL join merges them into one column.
                    merged = _merged_key(scope.expression, column, dialect, exposers)
                    if merged is None:
                        out[id(column)] = AMBIGUOUS_SOURCE
                        settled.add(id(column))
                        continue
                    found = _exposed(_from_items(scope)[merged][1], column, columns, dialect)
                    via = (scope, MERGED)
                for source in others if found is None else ():
                    found = _exposed(source, column, columns, dialect)
                    if found is not None:
                        via = (scope, next((key for key in exposers if _from_items(scope)[key][1] is source),
                                           _key_of(scope, source)))
                        break
                if found is None and fallback is not None:
                    # Also where the name is the query's own projection alias, which the engine
                    # reads laterally in the SELECT list, WHERE and GROUP BY only once no source
                    # has it: from the grant alone the resolver cannot tell whether the table
                    # has the name, and the engine binds the source column first (Codex's sixth
                    # review of #167: `SELECT c.id AS secret, secret FROM claim c CROSS JOIN
                    # (SELECT id AS x FROM wide) d` read claim's hidden secret with claim granted
                    # without it, once the alias was exempted). So `SELECT c.id AS k, k + 1 FROM
                    # claim c CROSS JOIN (SELECT id AS x FROM other) d` is refused from the grant
                    # alone and approved under the complete schema: `build_access_policy`'s
                    # `policy_schema`, every column of the snapshot, which both shipped deciding
                    # paths pass (`visible_schema` alone marks no table complete; a `decide`
                    # with no policy reads from the grant alone, the review gate).
                    found, via = ("first", fallback), (scope, fallback_at)
                if found is not None and bound_here is not None:
                    bound_here.add(id(column))
                if found is None:
                    where = []
                    found = (_past_untold(scope, column, columns, dialect)
                             or _read_in_its_own_select(scope, column, columns, dialect)
                             or _bound_outward_listed(scope, column, columns, dialect, where))
                    via = where[0] if where else None
                if found is None:
                    continue
                settled.add(id(column))
                if found is not _NAMED:
                    out[id(column)] = found[1]
                    if placed is not None and via is not None and via[1] is not None:
                        placed[id(column)] = (*via, scope)
                elif named is not None:
                    named.add(id(column))
                continue
            if qualifier in shared:
                # One alias written twice (`shared_names`): the engine refuses the reference as
                # ambiguous, and so does `check_access`.
                out[id(column)] = AMBIGUOUS_SOURCE
                settled.add(id(column))
                continue
            if _unseen_qualifier(scope, _seen_from(column, scope.expression, sight), qualifier, dialect):
                # The qualifier names a source this position does not see (a table joined after the
                # ON, one to the LATERAL's right): the engine reads it a scope out, which this does
                # not follow. Refused.
                out[id(column)] = INVISIBLE_SOURCE
                settled.add(id(column))
                continue
            # A column of this scope's own query, as against one sqlglot relists here from a query inside it
            # (a derived table's, on PostgreSQL and Oracle bound here a scope out of its own): only the
            # former is bound in its own scope (`bound_here`).
            own_query = column.find_ancestor(exp.Select, exp.SetOperation) is scope.expression
            table = local.get(qualifier)
            if table is not None:
                out[id(column)] = table
                settled.add(id(column))
                if bound_here is not None and own_query:
                    bound_here.add(id(column))
                record_item(column, scope, _item_named(scope, qualifier, dialect))
            elif qualifier in by_alias:
                found = _exposed(by_alias[qualifier], column, columns, dialect)
                where = [(scope, _item_named(scope, qualifier, dialect))] if found is not None else []
                if found is not None and bound_here is not None and own_query:
                    bound_here.add(id(column))
                if found is None and own_query and _nearest_alone(dialect) \
                        and _known_to_lack(by_alias[qualifier], column, columns, dialect):
                    found = ("table", NOT_IN_THE_NEAREST)  # the nearest source of the name lacks it
                if found is None and own_query and _may_be_engine_named(by_alias[qualifier], column, columns, dialect):
                    found = ("table", UNTOLD_OUTPUT)  # the engine may read it there: not past that source
                if found is None:
                    found = _bound_outward(scope, column, columns, dialect, where)
                if found is None:
                    continue  # no scope exposes it: unbound, and `check_access` refuses it
                settled.add(id(column))
                if where:
                    record_item(column, *where[0])
                if found is not _NAMED:
                    out[id(column)] = found[1]
                elif named is not None:
                    named.add(id(column))
            elif column.find_ancestor(exp.Select, exp.SetOperation) is scope.expression:
                # No source of its own scope goes by the qualifier as the engine reads it, so the
                # engine reads it a scope out, from the nearest source that does: `SELECT (SELECT
                # O.secret FROM other "O") FROM claim o` reads claim's on PostgreSQL, where `O` is
                # `o` (measured). sqlglot sorts a column into its scope by the text written, so
                # the walk is made here, by the engine's names; a qualifier no scope names is left
                # unbound, and `check_access` refuses it.
                where = []
                found = _bound_outward(scope, column, columns, dialect, where)
                if found is None:
                    continue
                settled.add(id(column))
                if where:
                    record_item(column, *where[0])
                if found is not _NAMED:
                    out[id(column)] = found[1]
                elif named is not None:
                    named.add(id(column))

    # Columns qualified by the write target resolve to it. `ON CONFLICT DO UPDATE SET amount =
    # scratch.amount + 1` reads `scratch.amount` from a table in no scope, so without this the
    # map has no entry and `check_cls` falls back to the referenced set -- checking a denied
    # column against the wrong table. Only fills entries the scope walk did not settle, so a real
    # source or CTE of the same name keeps its scoped answer.
    for target in _target_reads(ast):
        key = object_key(target)
        known_as = resolve_identifier(target.args.get("alias") or target.this, dialect)
        for column in ast.find_all(exp.Column):
            if (known_as is not None and id(column) not in settled
                    and resolve_identifier(column.args.get("table"), dialect) == known_as
                    and goes_by(target, column.parts[:-1], dialect, columns) is not False):
                out[id(column)] = key
                record_item(column, None, target)
    return out


def levels_read(scope, dialect: str | None):
    """Every enclosing scope whose sources the engine may read a name of `scope` from, nearest first: the
    enclosing query of each scope on the way out that correlates (`_correlates`: a subquery in an expression, a
    LATERAL, on DuckDB a derived table), the walk going on past one that does not, since a derived table or a CTE
    body inside a subquery reads the query around that subquery. A top-level CTE body, and a top-level derived
    table off DuckDB, read none."""
    for ancestor, _ in _levels_from(scope, dialect):
        yield ancestor


def _levels_from(scope, dialect: str | None):
    """`levels_read`, each with the scope the walk came from into it: a derived table's or a LATERAL's own, which is
    no source its own names are read from."""
    current = scope
    while current is not None:
        reads = _correlates(current, dialect)
        while current.is_set_operation and current.parent is not None:
            current = current.parent
        ancestor = current.parent
        while ancestor is not None and isinstance(ancestor.expression, exp.Lateral):
            current, ancestor = ancestor, ancestor.parent
        if ancestor is None:
            return
        if reads:
            yield ancestor, current
        current = ancestor


def sources_seen(scope, dialect: str | None) -> list[tuple[object, list]]:
    """The scope itself and each scope `levels_read` yields, nearest first, each with its sources (`level_sources`)
    but the one the walk came from into it."""
    found = [(scope, level_sources(scope, dialect))]
    for ancestor, came_from in _levels_from(scope, dialect):
        found.append((ancestor, [entry for entry in level_sources(ancestor, dialect) if entry[2] is not came_from]))
    return found


def level_sources(level, dialect: str | None, columns=None) -> list[tuple[str | None, exp.Expression, object]]:
    """Each source a qualifier in `level` (a query's scope, or a write's) can name: `(name, node, source)`, its name
    as the engine resolves it (`entry_name`), its FROM entry (`from_entry`) and what sqlglot reads behind it (a
    table, or a derived source's scope; for a write's own source, the node again)."""
    if isinstance(level.expression, (exp.Update, exp.Delete)):
        writes = _WriteSources(level.expression, dialect, columns)
        return [(writes._name_of(item), item, item) for item in writes.items]
    found = []
    for node, source in _from_items(level).values():
        entry = from_entry(node)
        found.append((entry_name(entry, dialect), entry, source))
    return found


def items_holding(scope, column: exp.Column, columns, dialect: str | None, surely: bool = False) -> int:
    """How many FROM items of `scope` have, or may have, the bare `column` (`_holds`); `surely`, how many a base
    table of which the schema lists it with, or a derived source exposing it, has."""
    bases = _scope_names(scope, dialect).bases
    if not surely:
        return sum(1 for key, (_, source) in _from_items(scope).items()
                   if _holds(key, source, column, columns, bases, dialect))
    count = 0
    for key, (_, source) in _from_items(scope).items():
        table = bases.get(key)
        if table is not None:
            count += _schema_lists(columns, table, column, dialect)
        else:
            found = _exposed(source, column, columns, dialect)
            count += found is not None and found[0] != "first"
    return count


def from_entry(node: exp.Expression) -> exp.Expression:
    """The FROM entry of a node `_from_items` hands: a table as it is, a derived source's query as the aliased
    parentheses around it (`_from_entry`)."""
    return node if isinstance(node, exp.Table) else _from_entry(node)


def base_key(level, node: exp.Expression, dialect: str | None) -> str | None:
    """The table a FROM node of `level` reads, where it reads a base table (`_is_base_read`); else None."""
    if not isinstance(node, exp.Table):
        return None
    if isinstance(level.expression, (exp.Update, exp.Delete)) or _is_base_read(node, level, dialect):
        return object_key(node)
    return None


def _same_table(level, node: exp.Expression, other_level, other: exp.Expression, dialect: str | None) -> bool:
    """Whether two FROM nodes read one base table, its name's parts compared as the engine resolves them."""
    if base_key(level, node, dialect) is None or base_key(other_level, other, dialect) is None:
        return False

    def parts(table: exp.Table) -> tuple:
        return tuple(resolve_identifier(table.args.get(part), dialect) for part in ("catalog", "db", "this"))

    return parts(node) == parts(other)


def names_from_a_value(source) -> bool:
    """Whether a derived source projects `unnest(...)` of a value: on DuckDB a STRUCT's unnest is a column for each of
    its fields (measured), so the names it exposes are the value's type's, not the statement's."""
    expression = getattr(source, "expression", None)
    if not isinstance(expression, exp.Select):
        return False
    return any(isinstance(projection.unalias(), exp.Explode) for projection in expression.selects)


def _names_from_the_schema(source, dialect: str | None) -> bool:
    """Whether a derived source's column names are read from the schema, not from the statement: a star over a
    table under it (`_output_names` cannot tell them without one), a table function, a write's derived source."""
    if not hasattr(source, "expression"):
        return True
    return _output_names(source, None, dialect, frozenset()) is None


# The declared types whose columns a dotted name never reads a field of on DuckDB (measured on 1.5: `q.f` reads the
# field `f` of a STRUCT, MAP, UNION or JSON column `q`, and is an error over a list, a text or a number). Any other
# type, and a column of no recorded type, may be read so.
_NO_FIELDS = re.compile(
    r"\s*(?:VAR)?CHAR|\s*N?VARCHAR2?|\s*BPCHAR|\s*TEXT|\s*STRING|\s*CHARACTER|\s*N?CLOB|\s*UUID|\s*BLOB|\s*BYTEA"
    r"|\s*(?:VAR)?BINARY|\s*BIT|\s*BOOL|\s*(?:U?TINY|U?SMALL|U?BIG|U?HUGE|VAR)?INT|\s*UINTEGER|\s*BIGNUM"
    r"|\s*DECIMAL|\s*NUMERIC|\s*NUMBER|\s*REAL|\s*FLOAT|\s*DOUBLE|\s*BINARY_(?:FLOAT|DOUBLE)|\s*DATE"
    r"|\s*TIME|\s*INTERVAL|\s*ENUM|\s*LONG|\s*RAW",
    re.IGNORECASE)


def _may_hold_fields(types, key: str, name: exp.Column, dialect: str | None) -> bool:
    """Whether a listed column of table `key` read by `name` may hold fields a dotted name reads (`_NO_FIELDS`), by
    its declared type in `types` (table key to column to type); a type not recorded may."""
    declared = None
    for column, kind in ((types or {}).get(key) or {}).items():
        if _schema_lists({key: {column}}, key, name, dialect):
            declared = kind
            break
    if not declared:
        return True
    return not declared.rstrip().endswith("]") and _NO_FIELDS.match(declared) is None


def holds_a_column_named(level, node: exp.Expression, source, name: exp.Identifier, dialect: str | None,
                         columns, types=None) -> bool:
    """Whether the source `node` of `level` has a column called `name` that a dotted name led by `name` may read a
    field of (`_may_hold_fields`): a base table the schema lists with it, as `fields_as_members` reads a nearer
    column of a qualifier's name; a derived source exposing it, or whose names cannot be told; a table function,
    and a write's own derived source, whose names are not read here."""
    probe = exp.Column(this=name.copy())
    key = base_key(level, node, dialect)
    if key is not None:
        return _schema_lists(columns, key, probe, dialect) and _may_hold_fields(types, key, probe, dialect)
    if not hasattr(source, "expression"):
        return isinstance(source, exp.Expression) and not isinstance(source, exp.Table)
    names = _output_names(source, columns, dialect, frozenset())
    return names is None or resolve_identifier(name, dialect) in names


def another_reading(scope, column: exp.Column, dialect: str | None, columns, types=None,
                    beside: bool = False) -> str | None:
    """How the engine may read the qualified `column` of `scope` other than through the nearest source its
    qualifier names, should that source lack the column: "source" through a source of that name in an enclosing
    scope the engine reads (`levels_read`), other than the same base table; "column" as the field of a column of
    that name that may hold fields (`holds_a_column_named`, DuckDB only); or None. A qualifier `q` mnemiq adds must
    name one source alone: on DuckDB 1.5, SQLite and Oracle Free 23 it may reach a source called `q` further out, and
    on DuckDB a field of a column `q` (measured); PostgreSQL 16 reads only the nearest source called `q`, so there is
    none there. Asked only where the nearest source's columns are the schema's word: a base table, or a derived source
    whose names come from the schema (`_names_from_the_schema`). `beside` asks also about the nearest source's own
    scope, every source of it included: DuckDB reads `q.x` as a field of a column `q` there too (measured)."""
    if (dialect or "").lower() in ("postgres", "postgresql"):
        return None
    qualifier = resolve_identifier(column.args.get("table"), dialect)
    duck = (dialect or "").lower() == "duckdb"
    name = column.parts[0]  # DuckDB reads `fa.o.x` as a field of a column `fa`
    levels = sources_seen(scope, dialect)
    for depth, (level, entries) in enumerate(levels):
        found = [(node, source) for named, node, source in entries if named == qualifier]
        if not found:
            continue
        if len(found) > 1:
            return None  # one name two sources go by: refused as ambiguous by the binding
        node, source = found[0]
        if base_key(level, node, dialect) is None and not _names_from_the_schema(source, dialect):
            return None  # its names are the statement's own, read by the engine as the binding reads them
        if beside and duck and any(holds_a_column_named(level, other_node, other, name, dialect, columns, types)
                                   for _, other_node, other in entries):
            return "column"
        for outer, others in levels[depth + 1:]:
            for named, other_node, other in others:
                if named == qualifier and not _same_table(level, node, outer, other_node, dialect):
                    return "source"
                if duck and holds_a_column_named(outer, other_node, other, name, dialect, columns, types):
                    return "column"
        return None
    return None


def _write_from_heads(ast: exp.Expression) -> list[exp.Expression]:
    """The first item of each FROM chain a write reads besides its target: an UPDATE's FROM, each
    item of a DELETE's USING (the joins hang on it, as a parenthesised group's do)."""
    if isinstance(ast, exp.Update):
        from_ = ast.args.get("from_")
        return [from_.this] if isinstance(from_, exp.From) else []
    if isinstance(ast, exp.Delete):
        return list(ast.args.get("using") or [])
    return []


def write_from_items(ast: exp.Expression) -> list[exp.Expression]:
    """The items an UPDATE's FROM or a DELETE's USING reads, a parenthesised group's items in its place."""
    return [item for head in _write_from_heads(ast) for item in _chain_items(head)]


class _WriteSources:
    """The sources an UPDATE's or a DELETE's own clauses read, and the binding of a name among them: its
    target, the tables it joins (a multi-target DELETE names its targets apart, as tables of this FROM),
    the items of an UPDATE's FROM and a DELETE's USING. A join's ON there sees the items joined up to it
    since the last comma, never the target (measured: `UPDATE sink ... FROM wide w JOIN wide x ON
    sink.secret = ...` is an error on PostgreSQL, DuckDB and Oracle alike), as a query's ON does
    (`_sight`). A SEMI or ANTI join's right side there is seen in its own ON alone: the write's own
    clauses pass over it (measured on DuckDB: `UPDATE sink SET note = o.note FROM wide w SEMI JOIN other o
    ON ...` cannot bind `o`)."""

    def __init__(self, ast: exp.Expression, dialect: str | None, columns) -> None:
        self.ast, self.dialect, self.columns = ast, dialect, columns
        self.items: list[exp.Expression] = []
        this = ast.this.this if isinstance(ast.this, exp.Schema) else ast.this
        if isinstance(this, exp.Expression):
            self._add(this)
        heads = _write_from_heads(ast)
        for node in heads:
            self._add(node)
        sights = [_sight(head, dialect=dialect) for head in heads]
        self.sight = _Sight({k: v for one in sights for k, v in one.on.items()},
                            {k: v for one in sights for k, v in one.inside.items()},
                            frozenset().union(*(one.hidden for one in sights)),
                            frozenset().union(*(one.hidden_items for one in sights)),
                            frozenset().union(*(one.keys for one in sights)))
        self.joined = [item for head in heads for item in _chain_items(head)]
        self.complete = getattr(columns, "complete", ())
        self._indexes: dict[str, dict] = {}  # each table's `column_index`, built when a name is first bound against it

    def _index(self, key: str) -> dict | None:
        """`identifiers.column_index` of the table `key` as the schema lists it, built once per binding of the write's
        own clauses, where many names may be bound against one table; None where the schema does not list it."""
        if self.columns is None or key not in self.columns or not reads_column_names(self.dialect):
            return None
        if key not in self._indexes:
            self._indexes[key] = column_index(self.columns[key], self.dialect)
        return self._indexes[key]

    def _add(self, node: exp.Expression) -> None:
        if isinstance(node, exp.Subquery) and not node.alias \
                and not isinstance(node.this, (exp.Select, exp.SetOperation)):
            self._add(node.this)  # parentheses around a join: each of its items
        elif all(node is not item for item in self.items):
            self.items.append(node)
        for join in node.args.get("joins") or ():
            self._add(join.this)

    def _name_of(self, item: exp.Expression) -> str | None:
        alias = item.args.get("alias")
        if alias is not None and alias.this is not None:
            return resolve_identifier(alias, self.dialect)
        return resolve_identifier(item.this, self.dialect) if isinstance(item, exp.Table) else None

    def _holds(self, item: exp.Expression, column: exp.Column) -> str | None:
        """'table' where a table lists the name, 'maybe' where it may hide it, 'named' where a derived
        source projects it, else None."""
        if isinstance(item, exp.Table):
            key = object_key(item)
            if _schema_lists(self.columns, key, column, self.dialect, self._index(key)):
                return "table"
            return ("maybe" if self.columns is None or key not in self.columns or key not in self.complete
                    else None)
        query = item.this if isinstance(item, exp.Subquery) else None
        if isinstance(query, exp.Select):
            name = resolve_identifier(column.this, self.dialect)
            if any(_star_of(p) is not None for p in query.selects):
                return "maybe"  # a star's names are not read here: refused as unbound below
            return "named" if any(_projection_name(p, self.dialect) == name for p in query.selects) else None
        return None

    def bind(self, column: exp.Column, position: exp.Expression, where: list | None = None):
        """Where the write's sources bind `column` read at `position` (the column itself, or the query it
        sits in): `("table", key)`, `("table", AMBIGUOUS_SOURCE)` where two sources go by the qualifier
        or hold the bare name, `("table", INVISIBLE_SOURCE)` where a source the position does not see
        does, `_NAMED` for a derived source's own named projection, None where nothing binds it. A table
        listed from the grant alone may hide any name, and takes a name no source lists, fail-closed.
        `where`, where given, gets the one table a bare name's binding is read from."""
        qualifier = resolve_identifier(column.args.get("table"), self.dialect)
        pool = self.items
        seen = _narrowed(position, self.ast, self.sight)
        if seen is not None or self.sight.hidden_items:
            pool = ([item for item in self.joined if item.alias_or_name in seen] if seen is not None
                    else [item for item in self.items if id(item) not in self.sight.hidden_items])
            unseen = [item for item in self.items if all(item is not other for other in pool)]
            if (any(self._name_of(item) == qualifier for item in unseen) if qualifier
                    else any(self._holds(item, column) is not None for item in unseen)):
                return ("table", INVISIBLE_SOURCE)  # a source the position does not see has it: refused
        if qualifier:
            matches = [item for item in pool if self._name_of(item) == qualifier]
            if len(matches) > 1:
                return ("table", AMBIGUOUS_SOURCE)
            if matches and goes_by(matches[0], column.parts[:-1], self.dialect, self.columns) is False:
                return None  # not the table the name written in full names
            if matches and isinstance(matches[0], exp.Table):
                return ("table", object_key(matches[0]))
            if matches and self._holds(matches[0], column) == "named":
                return _NAMED
            return None
        found = [(item, kind) for item in pool if (kind := self._holds(item, column)) in ("table", "named")]
        if len(found) > 1:
            return ("table", AMBIGUOUS_SOURCE)
        if found:
            if found[0][1] != "table":
                return _NAMED
            if where is not None:
                where.append(found[0][0])
            return ("table", object_key(found[0][0]))
        maybe = next((item for item in pool if self._holds(item, column) == "maybe"
                      and isinstance(item, exp.Table)), None)
        if maybe is not None and where is not None:
            where.append(maybe)
        return ("table", object_key(maybe)) if maybe is not None else None


def write_clause_tables(ast: exp.Expression, dialect: str | None, columns,
                        named: set[int] | None = None) -> dict[int, str]:
    """`id(column)` -> the table a write's own clause reads it from, for every column of a write
    outside any query: its SET, WHERE, RETURNING and ON CONFLICT. `build_scope` models no write's own
    clauses, so they are bound here, by the name the engine reads each by, among the write's sources
    (`_WriteSources`). A SET item's left side, and `excluded` in an ON CONFLICT, are the target's. A
    qualified column binds to the one source its qualifier names, a bare name to the one source that
    holds it, as listed in full; one two sources hold, or one a qualifier two sources go by, is
    `AMBIGUOUS_SOURCE`; a column of a derived source's own named projection is added to `named`; a
    column bound to nothing is left out, which `check_access` refuses."""
    if not isinstance(ast, (exp.Insert, exp.Update, exp.Delete)):
        return {}
    targets = [*_written_targets(ast), *_target_reads(ast)]
    sources = _WriteSources(ast, dialect, columns)
    target = targets[0] if targets else None
    excluded = resolve("excluded", quoted=False, dialect=dialect)
    out: dict[int, str] = {}
    for column in ast.find_all(exp.Column):
        if column.find_ancestor(exp.Select) is not None or isinstance(column.this, exp.Star):
            continue
        assigned = isinstance(column.parent, exp.EQ) and column.arg_key == "this" and (
            column.parent.parent is ast or isinstance(column.parent.parent, exp.OnConflict))
        qualifier = resolve_identifier(column.args.get("table"), dialect)
        if target is not None and ((assigned and not qualifier) or (
                qualifier == excluded and column.find_ancestor(exp.OnConflict) is not None)):
            out[id(column)] = object_key(target)  # an unqualified SET item is the target's column
            continue
        found = sources.bind(column, column)
        if found is _NAMED:
            if named is not None:
                named.add(id(column))
        elif found is not None:
            out[id(column)] = found[1]
    return out


def bound_tables(column: exp.Column, resolved: dict[int, str] | None, referenced: set[str],
                 named: set[int] | frozenset[int] = frozenset()) -> set[str]:
    """`candidate_tables`, but for a column the shared binding bound to one base table, qualified or not, that
    table alone: for a name another binding of the same column also reads (Oracle's, `oracle_bindings`), which the
    policy is asked about beside it, where the two readings differ."""
    table = resolved.get(id(column)) if resolved is not None else None
    if table is not None and table not in NO_ONE_TABLE:
        return {table}
    return candidate_tables(column, resolved, referenced, named)


def candidate_tables(
    column: exp.Column, resolved: dict[int, str] | None, referenced: set[str],
    named: set[int] | frozenset[int] = frozenset(),
) -> set[str]:
    """The base table(s) a column could belong to.

    Lives here, with the other scope resolution, because two guards need the same answer --
    `check_cls` and `check_opaque_columns` -- and the second had its own flat alias map for one
    commit, keyed on the written case, which let `SELECT Q.leaked FROM vc_t Q` through while
    refusing the lowercase spelling. `check_access` resolves columns from `column_tables`
    directly rather than through this, which is a third copy of the same idea and worth knowing
    about before a fourth is written.

    Qualified -> the table its alias names IN ITS OWN SCOPE, which is why this takes a
    per-node map rather than a name->table dictionary: one alias can mean two tables in one
    statement, and a flat map kept whichever was seen last (Codex review, 2026-08-12).

    Unqualified -> every referenced base table, fail-closed. An alias the resolver could not
    place is treated the same way rather than as "no table": unresolvable is not permission.
    """
    if not column.table or resolved is None:
        # `resolved is None` -> the scopes could not be read, so nothing here is known to be a
        # local alias. Every referenced base table is a candidate; an unreadable statement is
        # not an argument for permission.
        return referenced
    table = resolved.get(id(column))
    if table in NO_ONE_TABLE:
        return referenced  # a qualifier two sources go by, a star's that names none, one unseen: any may be read
    if table is not None:
        return {table}
    # A column bound to a CTE's or derived table's own named projection owns no base column: its
    # nodes are checked in that scope. Known from the scoped binding (`column_tables`'s `named`),
    # never from the qualifier's text; anything else is every referenced table, fail-closed.
    return set() if id(column) in named else referenced

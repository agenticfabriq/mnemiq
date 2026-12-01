from __future__ import annotations

import logging
from dataclasses import replace

import sqlglot
from sqlglot import exp

from mnemiq.sql.as_sent import (SourceFacts, as_rendered, bound_reads, not_read_back, outside_the_rewrite, read_back,
                                reader_for, sent_as_decided)
from mnemiq.sql.deadline import bounded
from mnemiq.contract import ViewDefinition
from mnemiq.redact import policy_safe_detail
from mnemiq.sql.functions import (
    UnreadableCalls,
    called_in,
    called_names,
    inventory_from,
    opaque_columns,
)
from mnemiq.sql.authz_guard import (
    check_access,
    check_opaque_columns,
    check_unmodelled_calls,
    check_unmodelled_source,
)
from mnemiq.sql.cls import check_cls
from mnemiq.sql.day_bounds import close_day_bounds
from mnemiq.sql.fanout_check import KeyFacts, check_fanout
from mnemiq.sql.guard import MAX_ROWS, check_shape, live_columns_for_bare_words, niladic_names
from mnemiq.sql.lambdas import check_lambdas, check_rendered, check_words
from mnemiq.sql.lint import lint
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.prove import prove_governed
from mnemiq.sql.qualify import expand_tables, object_key
from mnemiq.sql.lineage import lineage_for
from mnemiq.sql.scope import (base_tables, check_policy_target, fields_as_members, known_columns,
                              scope_resolved)
from mnemiq.sql.reading import rendered_for, unprintable
from mnemiq.sql.rls import (apply_row_and_mask, as_written, check_filter_targets, unplaceable_policy,
                            with_filters_held)
from mnemiq.sql.values_check import check_values, ground_values
from mnemiq.sql.date_units import date_unit_refusal
from mnemiq.sql.views import check_views
from mnemiq.sql.verdict import Approved, Refusal, RefusalCode, Verdict

logger = logging.getLogger(__name__)


def _render_target(tree: exp.Expression, dialect: str, target: str, *, policys: bool = False) -> str | Refusal:
    """The decided tree rendered for the target by its own printer alone (`rendered_for`): one path for the
    executed statement and the one a caller is shown (M51), so the two agree whenever the policy changed nothing. A
    tree the target's printer cannot render is a refusal (`unprintable`), the policy's where `policys`,
    since the statement as asked rendered."""
    try:
        return rendered_for(tree, dialect, target)
    except (ValueError, sqlglot.errors.SqlglotError) as exc:
        return unprintable(target, exc, policys=policys, tree=tree)


def _without_computed(locatable, computed_columns) -> tuple[tuple[str, str], ...] | None:
    """`locatable` less the columns the source computes on read. Only a set of them answers; None or Unanswered (the
    catalogue could not say) leaves nothing to locate, never "nothing is computed" (`opaque_columns`). Compared case
    folded: Oracle's catalogue reports them lower case where the snapshot keeps its upper-case names (Codex's review),
    and dropping a case variant too only names fewer columns."""
    if locatable is None:
        return None
    if not isinstance(computed_columns, frozenset):
        return ()
    computed = {(table.lower(), column.lower()) for table, column in computed_columns}

    def keep(pairs) -> tuple[tuple[str, str], ...]:
        return tuple(pair for pair in pairs if (pair[0].lower(), pair[1].lower()) not in computed)

    return (lambda: keep(locatable())) if callable(locatable) else keep(locatable)


def _checked(shaped: exp.Expression, sql: str, visible: dict[str, set[str]], adapter, dialect: str, target: str,
             policy: AccessPolicy, registry: dict[str, str] | None, views: dict[str, ViewDefinition] | None,
             repair_hints: bool, *, rendered: bool = False, facts: SourceFacts | None = None) -> SourceFacts | Refusal:
    """Every check that binds the statement's names and holds each read to the grant and the policy, in order, on
    the tree `check_shape` returned: the first refusal, or what the checks read from the source. `decide` asks it of
    the statement as written and of the statement as rendered for the engine (`decide_as_rendered`), where `sql` is
    that rendering (`rendered`: the statement as asked, before the policy's rewrite and without the row cap; the text
    that runs is read back separately, `as_sent.outside_the_rewrite`), the words the engine binds and the calls it is
    asked for are read off it, and the source is read again only where `facts`, what the first decision read from
    it, do not answer."""
    # A name inside a lambda the engine binds as a column is held to the column rules below; a name the engine may
    # bind otherwise, or a lambda the target does not run as one, is refused (`lambdas`).
    lambdas = check_lambdas(shaped, target, known_columns(visible, policy))
    if lambdas is not None:
        return lambdas
    # M165: `c.secret.status` reads a field of `secret`, and every check below reads columns, so
    # the reference is made a field access over `secret` before any of them runs.
    ambiguous = fields_as_members(shaped, target, known_columns(visible, policy))
    if ambiguous is not None:
        return ambiguous
    # M194/M225: a bare `current_date` where a table the statement reads has a column so named reads
    # the column through the function's node, which no check below sees. Asked of the live table too,
    # not only the snapshot, where such a word is present (M225); a source that cannot say refuses.
    try:
        live = facts.live if facts is not None and facts.live else live_columns_for_bare_words(
            shaped, policy, adapter, target, printed=sql if rendered else None)
    except Exception as exc:  # noqa: BLE001 -- the source could not list its columns: fail closed
        logger.warning("could not read the live columns to decide a word that reads as one (%s); refused (M225)", exc)
        return Refusal(code=RefusalCode.AMBIGUOUS_NILADIC_NAME,
                       message="This engine could not confirm which column a name in the query reads. Try again, "
                               "or name the column with its table.")
    named = niladic_names(shaped, known_columns(visible, policy), dialect, target, live=live,  # advice in the model's dialect
                          printed=sql if rendered else None)
    if named is not None:
        return named
    # M150: before any policy is applied, refuse an engine whose CTE binding the rewrite misreads.
    unsupported = check_policy_target(shaped, policy, target)
    if unsupported is not None:
        return unsupported

    refusal = check_access(shaped, visible, target, columns=known_columns(visible, policy),
                           registry=registry)
    if refusal is not None:
        # The words only, never the verdict: a date part the writer wrote as another dialect's unit is named as one
        # (`date_units`), where the plain refusal calls it a column no table has.
        return (date_unit_refusal(sql, refusal, dialect) or refusal) if repair_hints else refusal
    # A bare word the parse did not read as a column, where the engine may read one (`lambdas.check_words`).
    unread = check_words(shaped, target, written=None if rendered else sql, dialect=dialect)
    if unread is not None:
        return unread
    # M65: what `check_access` reads -- `base_tables` -- is empty for a source it cannot model,
    # and an empty list passes. After it, so a source it already refuses keeps its refusal.
    unmodelled = check_unmodelled_source(shaped)
    if unmodelled is not None:
        return unmodelled

    # Beside `check_access` because it defends the same premise: that the decider sees every
    # table the query reads. `check_access` walks `exp.Table` nodes, and a function in
    # projection position is not one -- so an opaque call slipped past both it and the RLS
    # rewrite (M43). This does not decide whether such a call is dangerous; it says the query
    # cannot be decided, which is the true thing.
    # One inventory for the whole decision. `lineage_for` reads it too, and asking twice would
    # let the gate and the report disagree about the same source in the same statement.
    # Asked about the names this statement calls, where per-name is sound (M101): reading a
    # whole Oracle dictionary cost 4.8 s a decision at 107,886 synonyms. A statement whose calls
    # cannot be read gets the whole-source answer, so the guard decides it as it always did.
    try:
        called = called_in(sql) if rendered else called_names(shaped, dialect, target)
    except UnreadableCalls:
        called = None
    functions = (facts.inventory_for(called) if facts is not None else None) or inventory_from(adapter, called=called)
    # Both dialects, because `called_names` renders to find what the tree does not carry, and
    # more spellings can only over-refuse. `dialect` is what this was parsed as, `target` what
    # will run it.
    opaque = check_unmodelled_calls(shaped, functions, dialect, target, called=called if rendered else None)
    if opaque is not None:
        return opaque

    # A COLUMN can be the call. A virtual column runs its stored expression on read, so
    # `SELECT id, leaked FROM t` executes a UDF that the statement never names -- measured on
    # Oracle, returning an SSN from an ungranted table while every check above passed it (M100).
    # Third shape of the same thing, after `count(*)` reaching `count_star` and `id + 1`
    # reaching a macro named `+`, and answered the same way: ask the source, do not enumerate.
    computed_columns = facts.computed_columns if facts is not None else opaque_columns(adapter, functions)
    computed = check_opaque_columns(shaped, computed_columns, target, columns=known_columns(visible, policy))
    if computed is not None:
        return computed

    cls = check_cls(shaped, policy, target,  # column deny / mask-in-predicate
                    columns=known_columns(visible, policy))
    if cls is not None:
        return cls

    # A row filter cannot be applied through a view, so a view that reads a filtered table is
    # declined rather than answered past. The floor, deliberately -- see `check_views` (M27).
    ungoverned = check_views(shaped, {} if views is None else views, set(policy.row_filters),
                             known=set(policy.policy_schema),
                             granted=set(visible), dialect=target)
    if ungoverned is not None:
        return ungoverned
    return SourceFacts(live, called, functions, computed_columns)


def decide_as_rendered(asked: exp.Expression, dialect: str, target: str, visible: dict[str, set[str]],
                       policy: AccessPolicy, *, adapter=None, registry: dict[str, str] | None = None,
                       views: dict[str, ViewDefinition] | None = None, max_rows: int = MAX_ROWS,
                       narrowed=(), facts: SourceFacts | None = None) -> Refusal | None:
    """The statement as rendered for `target`, decided again: `asked`, the tree `decide` decided, rendered as the
    statement that runs is rendered and read back in `target`'s dialect (`as_sent.read_back`), then held to every check
    `decide` holds a statement to (`_checked`) with the same grant, policy and schema. Refused where that decision
    refuses, where the rendering does not read back, or where it reads what `asked` does not read or what the policy's
    rewrite of `asked` (`narrowed`) does not cover (`as_sent.sent_as_decided`); None where it reads what was decided.
    `facts` are what the decision of `asked` read from the source, read again here. The decision made here renders
    nothing again."""
    columns = known_columns(visible, policy)
    try:
        text = read_back(asked, dialect, target)
    except (ValueError, sqlglot.errors.SqlglotError) as exc:
        return unprintable(target, exc, policys=False, tree=asked)
    back = check_shape(text, dialect=target, max_rows=max_rows, executes_as=target, columns=columns,
                       reread=reader_for(target))
    if isinstance(back, Refusal):
        return as_rendered(back, target)
    checked = _checked(back, text, visible, adapter, target, target, policy, registry, views, repair_hints=False,
                       rendered=True, facts=facts)
    if isinstance(checked, Refusal):
        return as_rendered(checked, target)
    unplaceable = unplaceable_policy(back, policy, target)
    if unplaceable is not None:
        return as_rendered(unplaceable, target)
    decided, sent = bound_reads(asked, target, columns), bound_reads(back, target, columns)
    if decided is None or sent is None:
        return not_read_back(target)
    return sent_as_decided(decided, sent, target, policy, narrowed)


@bounded
def decide(
    sql: str,
    visible: dict[str, set[str]],
    adapter=None,
    dialect: str = "duckdb",
    target: str = "postgres",
    max_rows: int = MAX_ROWS,
    values=None,
    policy: AccessPolicy | None = None,
    registry: dict[str, str] | None = None,
    views: dict[str, ViewDefinition] | None = None,
    keys: KeyFacts | None = None,
    types: dict[str, dict[str, str]] | None = None,
    gregorian_calendar: bool = False,
    repair_hints: bool = False,
    locatable=None,  # pairs, or a factory of them (`sql.locatable`); `repair_hints` only
) -> Verdict:
    """The deterministic decider: shape, then access, then proof against the real source.

    Order matters. Shape first, because a DROP is a DROP regardless of what it names. Access
    second, because an unauthorized query must never reach the database -- the DB's own
    permission error is not the control: by the time it fires, we have already confirmed to
    the model that the table exists.

    `types` is each column's declared type by table (`schema.column_types`), read to tell a date
    compared with a date column from a text range (`ground_values`, M146) and to find a range
    ending on a bare date against a timestamp column (`close_day_bounds`); None reads every such
    value as text, which declines more and never less, and moves no bound.
    """
    policy = policy or AccessPolicy()
    # M88: `visible` is the schema, and the shape check was guessing about the same names at
    # the same moment -- is a bare `claim_amount` the column or the whole row? Handing it the
    # map two lines before `check_access` gets it turns three findings' worth of fail-closed
    # false refusals into a question with an answer. Every column a table holds, the policy's
    # schema with the grant's (`known_columns`), not the grant's alone: a name two tables hold is
    # the engine's ambiguity whether or not this caller may read both.
    shaped = check_shape(sql, dialect=dialect, max_rows=max_rows, executes_as=target,
                         columns=known_columns(visible, policy))
    if isinstance(shaped, Refusal):
        return shaped
    row_cap = shaped.meta.get("row_cap")  # read now: the rewrites below build new trees
    checked = _checked(shaped, sql, visible, adapter, dialect, target, policy, registry, views, repair_hints)
    if isinstance(checked, Refusal):
        return checked
    live, called, functions, computed_columns = checked

    violation = lint(shaped)
    if violation is not None:
        # silently-wrong SQL: runs fine, wrong answer. Repairable -- the corrector fixes it.
        return Refusal(code=RefusalCode.LOGIC_LINT, message=violation.message)

    # M50: a filter key that names nothing may be the misspelled key of any table this reads, so
    # nothing is approved while one is held. Not at the top: a statement an earlier check refuses
    # keeps that check's more precise reason (a view inventory that failed, a body that will not
    # parse), and those checks name objects, never row values. But BEFORE value grounding, whose
    # refusal lists values from the unfiltered index and withholds only for the filters it is
    # told of -- none, for a dropped key. Placed after it first, and Codex's review of #118
    # measured the leak: a mistyped key listed `east` from rows a correct key withholds.
    misplaced = check_filter_targets(policy)
    if misplaced is not None:
        return misplaced

    if values is not None:
        # a filter literal that does not exist in its column runs fine and answers wrong --
        # another silently-wrong class the corrector fixes, given the real values to pick from.
        # M5: the index is unfiltered and this runs before the RLS rewrite below, so the
        # refusal must know which tables this identity only sees a slice of.
        grounding = check_values(shaped, visible, values, row_filtered=set(policy.row_filters),
                                 masks=policy.masks, dialect=target, hints=repair_hints,
                                 locatable=_without_computed(locatable, computed_columns))
        if grounding is not None:
            return grounding

    if keys is not None:
        # An aggregate over rows a join has multiplied runs fine and answers inflated (M109) --
        # the third silently-wrong class, and the one a literal fix cannot reach, so it goes last.
        # `keys` comes from the snapshot's column profiles; None means the guard is off.
        inflated = check_fanout(shaped, visible, keys, dialect=dialect)
        if inflated is not None:
            return inflated

    # A range ending on a bare date against a timestamp column stops at that day's midnight and
    # drops the rest of the day; it is moved to end before the next day (`close_day_bounds`).
    # After every check that refuses the statement, and before the grounding reads its bounds and
    # the row policy adds a predicate of its own: what runs, what the caller is shown and what a
    # model call reads all carry the moved bound, and no literal of the policy's is ever moved.
    # Placed on columns as the grounding places them, on the target's names. On a copy, adopted
    # whole: a walk that raises moves nothing and costs no decision (None is "not evaluated").
    moved = shaped.copy()
    try:
        day_bounds = close_day_bounds(moved, visible, types, dialect=target)
        shaped = moved
    except Exception:  # an improvement whose absence is the statement as written; logged
        logger.warning("day bounds could not be read; the statement runs as written", exc_info=True)
        day_bounds = None

    # M146: what an empty result rests on, read where `check_values` reads -- the statement as
    # asked, before the row policy's rewrite adds a predicate of its own, the same resolver, the
    # same masks and row-filtered tables -- so the value checked before the run and the one an
    # empty answer rests on after it are placed on one column; the grounding never consults the
    # index on a masked column or a row-filtered table. On every approval: the result is not known
    # yet. A walk that
    # raises costs the empty answer and never the decision: None is "not evaluated", and an empty
    # result then declines as before. Without a value index this is the resolver's first reader.
    try:
        value_grounding = ground_values(shaped, visible, values, masks=policy.masks,
                                        dialect=target, types=types, render_as=dialect,
                                        row_filtered=set(policy.row_filters),
                                        gregorian=gregorian_calendar)
    except Exception:  # an advisory fact whose absence fails closed; logged, never swallowed quietly
        logger.warning("value grounding could not be read; an empty result will be declined",
                       exc_info=True)
        value_grounding = None

    # Provenance is read from the query as ASKED, before either rewrite touches it.
    #
    # It must precede `expand_tables`, which rewrites the identifiers. It must also precede the
    # RLS rewrite, for a reason that only appeared once filters could reach through another
    # table (M28): the injected predicate reads whatever the POLICY names, so reporting the
    # rewritten tree would tell the caller which tables their own policy consults -- an
    # entitlements table being the standard shape, and one no caller is granted. What the
    # engine reads on the policy's behalf is not the caller's lineage. The audit trace is the
    # channel for that, and it is not this one.
    #
    # The same move corrects `columns`: the derived table projects every visible column of a
    # filtered table, so reading it afterwards reported columns the query never mentioned.
    #
    # `base_tables`, not `find_all` minus a flat set of CTE aliases (M49). That construct is the
    # one M31 filed and this field kept, because it reads like a log line and is not: it is the
    # ACL `_retrieve_examples` filters on, so a CTE named after a governed table deletes that
    # table from the list and an example whose SQL names it is then shown to a caller who may not
    # read it. Same resolver as the three guards, so the premise cannot drift apart again.
    tables = sorted({object_key(t) for t in base_tables(shaped, target)})
    # Beside the list, never apart from it (M56): a bare list is worse than no list, because
    # absent reads as "not recorded" and `[]` reads as "nothing was read". Computed where the list
    # is computed, so the two cannot come from different paths and disagree -- M7's shape.
    #
    # `views if views is not None`, NOT `views or {}`. `ViewInventory` subclasses dict, so a source
    # with genuinely no views is FALSY and `or` would swap an inventory that knows it was asked for
    # a bare `{}` that knows nothing -- M52's defect in one operator, inside the artifact built to
    # prevent it.
    # LIVE from the adapter, not the snapshot -- see `inventory_from` for why the two sources
    # differ.
    lineage = lineage_for(shaped, tables, {} if views is None else views,
                          functions=functions, called=called,
                          scope_resolved=scope_resolved(shaped, target))
    columns = sorted({c.name for c in shaped.find_all(exp.Column)})

    narrowed: list = []
    # M51: the statement as asked, kept before any policy rewrite -- what a caller is shown.
    asked = shaped.copy()
    unplaceable = unplaceable_policy(shaped, policy, target)
    if unplaceable is not None:
        return unplaceable
    if not policy.empty:
        shaped, narrowed = apply_row_and_mask(shaped, policy, visible, dialect=dialect,
                                              executes_as=target, live=live)
        if isinstance(shaped, Refusal):
            return shaped
    # The statement as rendered for the engine is decided again, and approved only where it reads what this
    # decision approved (`decide_as_rendered`).
    again = decide_as_rendered(asked, dialect, target, visible, policy, adapter=adapter, registry=registry,
                               views=views, max_rows=max_rows, narrowed=narrowed, facts=checked)
    if again is not None:
        return again

    # Federation: 'catalog.table' -> 'catalog.schema.table' so DuckDB resolves it. No-op single-source.
    expand_tables(shaped, registry or {})
    expand_tables(asked, registry or {})

    # The statement as asked first, then the governed plan: a rewrite the target cannot print where
    # the statement prints is the policy's refusal, not the model's. Each is rendered for the target
    # from its tree; the plan in the dialect it was read in is what a caller is shown, never run.
    asked_plan = asked.sql(dialect=dialect)
    asked_sql = _render_target(asked, dialect, target)
    if isinstance(asked_sql, Refusal):
        return asked_sql
    # Each row filter printed as its operator wrote it, never from its parse (M222): held out of the
    # tree through the print and the re-read, and put back once the statement is text.
    try:
        held, written = with_filters_held(shaped, registry, dialect)
    except ValueError as exc:
        return unprintable(target, exc, policys=True, tree=shaped)
    plan_sql = held.sql(dialect=dialect)
    target_sql = (asked_sql if asked_plan == plan_sql
                  else _render_target(held, dialect, target, policys=True))
    if isinstance(target_sql, Refusal):
        return target_sql
    # The text that runs reads each table the policy narrowed through the policy's own derived table over it, every
    # such read (`as_sent.outside_the_rewrite`).
    outside = outside_the_rewrite(target_sql, target, policy, narrowed, registry)
    if outside is not None:
        return outside
    # The printer writes some calls for the target with a lambda the statement did not hold: the statement that runs
    # is held to the same rules as one that wrote it (`lambdas.check_rendered`).
    rendered = check_rendered(target_sql, target, known_columns(visible, policy))
    if rendered is not None:
        return rendered
    try:
        plan_sql, target_sql = as_written(plan_sql, written, dialect), as_written(target_sql, written, target)
    except ValueError as exc:
        return unprintable(target, exc, policys=True, tree=shaped)

    if adapter is not None:
        # the snapshot can be stale, and only the source knows the truth. `prove` picks the proof
        # the source understands -- `EXPLAIN` is not Oracle syntax (see mnemiq.sql.prove).
        # A refusal of what the policy added is the operator's, not the model's (M158).
        refused = prove_governed(adapter, target_sql, asked_sql)
        if refused is not None:
            # EXPLAIN_FAILED: what the source refused is the policy's rewrite, so its words can
            # quote the policy and the rows it removes, and the model repairs against them. `prove`
            # has logged them whole; under a policy the refusal keeps the error's class only
            # (`policy_safe_detail`). POLICY_REWRITE_REJECTED carries no source words at all;
            # SOURCE_UNAVAILABLE carries the driver's, which name no row, kept to their class too.
            return replace(refused, source_detail=policy_safe_detail(
                refused.source_detail, asked=asked_sql, executed=target_sql, dialect=target))

    return Approved(plan_sql=plan_sql, target_sql=target_sql, tables=tables,
                    lineage=lineage, columns=columns, narrowed=narrowed, row_cap=row_cap,
                    asked_sql=asked_sql, asked_plan=asked_plan, value_grounding=value_grounding,
                    day_bounds=day_bounds)

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from mnemiq.authz.grants import GrantSet
from mnemiq.contract import Snapshot
from mnemiq.sql.identifiers import ascii_lower
from mnemiq.sql.marks import parse_one
from mnemiq.sql.qualify import names_one_object
from mnemiq.sql.reading import as_duckdb_reads

logger = logging.getLogger(__name__)


@dataclass
class AccessPolicy:
    row_filters: dict[str, str] = field(default_factory=dict)
    denied: set[tuple[str, str]] = field(default_factory=set)
    masked: set[tuple[str, str]] = field(default_factory=set)
    # The POLICY AUTHOR's visibility: every table in the snapshot, not the caller's slice of
    # it. A row filter that reaches through another table -- the only way to express
    # child-table tenancy, since `payment` has no `store_id` -- is resolved against this and
    # never against the caller's scope. The policy is what *defines* the caller's boundary, so
    # resolving it through that boundary is circular; and the standard shape, an entitlements
    # table, is one no caller is ever granted (M28). Empty means no subquery filter can be
    # validated, and an unvalidatable filter is refused rather than guessed at. Empty also means
    # the source knows no objects, so under a row filter a view whose body reads a source object
    # is refused UNRESOLVABLE_VIEW (M45): a policy built by hand with `row_filters` must carry the
    # schema its views read.
    policy_schema: dict[str, set[str]] = field(default_factory=dict)
    # Each column's type as the snapshot recorded it, `{object: {column (lower case): type}}`,
    # where it did. A row filter's conversion is refused when it can raise on a row's value
    # (M159), and only the type says when it cannot. A column without one is read as unknown.
    policy_types: dict[str, dict[str, str]] = field(default_factory=dict)
    # The CALLER's tables, the objects it is granted: what a card served to it may name. None means
    # no table scope, for a policy built by hand rather than from a grant set.
    visible: frozenset[str] | None = None
    # M50: row-filter keys that name no object the snapshot holds, even after the case fold.
    # Any of them may be the misspelled key of a table this identity reads -- `public.claim`
    # against a snapshot keyed `claim`, a plural, a catalog the source does not use -- so while
    # this is non-empty every decider refuses rather than read that table unfiltered.
    unknown_filter_targets: frozenset[str] = field(default_factory=frozenset)

    @property
    def empty(self) -> bool:
        return not self.row_filters and not self.denied and not self.masked

    # ONE normalisation of an object id, here, rather than at each enforcement site. Every guard
    # used to compare the SNAPSHOT's spelling against the spelling the QUERY resolved to, with an
    # exact match, so a source keying `CLAIM` against a query saying `claim` slipped all three:
    # measured, a `direct` PII column APPROVED and a row filter APPROVED UNFILTERED, on a plain
    # table read with no view involved. Unquoted identifiers are case-insensitive in all three
    # engines, so those spell the same object.
    #
    # A narrower answer than M50 asks for -- it folds case, not schema qualification -- and
    # deliberately so: the keys STAY as the snapshot wrote them, so `verdict.tables`, refusal
    # subjects and every existing caller keep reporting the source's own names. What changes is
    # only how a lookup is answered.

    # NO CACHE. The first version memoised on `(len(denied), len(masked), len(row_filters))`,
    # which the review gate broke in one line: swap one denied pair for another and the
    # cardinality is unchanged, so `denies` keeps answering about the pair that is gone. No
    # caller mutates these in place today, but they are plain mutable set/dict sitting directly
    # under three authorization methods, and a stale authorization answer is silent and wrong.
    # These sets hold a handful of entries; folding per call costs nothing worth this risk.

    def names(self, table: str) -> bool:
        """Whether a card served to this caller may name `table`. The one lookup here that GRANTS,
        so it folds ASCII letters only, never wider than the engine (M154): with every letter
        folded, a grant on `Ä` let a card show a join to an ungranted `ä`. Oracle, which folds
        `ä` to `Ä`, can only see a join hidden by this, never one shown."""
        return self.visible is None or names_one_object(table, self.visible, fold=ascii_lower)

    def denies(self, table: str, column: str) -> bool:
        return any(names_one_object(table, [t]) and c.lower() == column.lower()
                   for t, c in self.denied)

    def masks(self, table: str, column: str) -> bool:
        return any(names_one_object(table, [t]) and c.lower() == column.lower()
                   for t, c in self.masked)

    def held_columns(self, table: str) -> frozenset[str]:
        """The columns of `table` this policy denies or masks, lowered as `denies` and `masks` compare them: a column is
        denied or masked exactly where its name lowered is in the set. For a caller asking about many columns of one
        table, which folds the policy once rather than once per column; computed per call, as above."""
        return frozenset(c.lower() for t, c in self.denied | self.masked if names_one_object(table, [t]))

    def row_filter_for(self, table: str) -> str | None:
        """Every filter naming this table, whatever its spelling, AND-combined.

        NOT "the exact match, else a folded one". That made the applied policy depend on how the
        CALLER spelled the table: measured, one identity whose `row_filters` held both `claim` and
        `CLAIM` got a different predicate from `FROM claim` than from `FROM CLAIM`. A caller
        choosing its own row policy by changing case is the defect, and picking a winner in any
        order still leaves them choosing.

        AND, not OR, when several DISTINCT spellings match. OR is right for merging one object's
        filters across roles -- more roles mean more visible rows -- and `grants_for` already does
        that, folding as it merges into a single entry. So more than one match here is not more
        roles: it is more SPELLINGS, reaching this second line of defence from a hand-built policy
        or a provider that does not fold.

        And spellings that fold together are not always one object. On Postgres `claim` and
        `"Claim"` are two different tables, so OR-ing let a filter belonging to one WIDEN the
        other: measured, `row_filters={"claim": "tenant = 1", "Claim": "1 = 1"}` produced
        `WHERE (tenant = 1) OR (1 = 1)` on `FROM claim` -- every row, from a policy that restricted
        it. Quoting is gone by the time a name reaches here (`object_key` strips it), so this
        cannot tell the two apart, and the combinator that is safe without knowing is the one that
        shows a row only if EVERY candidate filter allows it.

        """
        matches = [f for t, f in self.row_filters.items() if names_one_object(table, [t])]
        if not matches:
            return None
        if len(matches) == 1:
            return matches[0]
        return " AND ".join(f"({m})" for m in matches)


def _reachable(snapshot: Snapshot, grants: GrantSet) -> set[str]:
    """Objects this caller's query can end up reading: what they are granted, plus the bases
    behind any granted view, transitively.

    Not the same as "granted". A view-only grant carries no grant on the tables behind it, and
    after inlining those are what the query reads -- so scoping dispositions to grants alone
    deleted the policy exactly where it was needed. Scoping to *everything* instead was the
    over-correction: it made `policy.empty` false for every caller in a deployment that had any
    policy at all, so a caller with nothing enforceable was put through a rewrite that could
    refuse them over a view they had every right to read.
    """
    from sqlglot import exp

    from mnemiq.sql.qualify import object_key

    from mnemiq.sql.views import inventory_for

    inventory = inventory_for(snapshot)
    every = {c.object_id for c in snapshot.columns}
    reachable, frontier = set(grants.objects), list(grants.objects)
    if not inventory.available:
        # EVERY filtered table stays reachable, not just the ones the snapshot has columns for.
        # `every` is built from `snapshot.columns`, so a filtered base table whose PROFILING
        # failed is absent from it -- and then the filter is dropped, `check_views` early-outs on
        # `if not filtered`, and the unavailable inventory is never even consulted. Measured: with
        # `claim` profiled the read is REFUSED view_inventory_unavailable; with `claim` missing
        # from the columns it is APPROVED, unfiltered. Two degraded signals cancelling into an
        # approval. Fifth instance of a narrowing here disarming the guard below it, which is why
        # the filter KEYS are now part of the floor rather than something the floor looks up.
        # Same reason as the unparseable body below, and the same answer. We cannot see what any
        # view reads, so we cannot say the policy is irrelevant to this caller.
        #
        # This is load-bearing for M52 and was found by the review gate blocking that commit.
        # Narrowing here empties `row_filters`, and `check_views` early-outs on `if not filtered`
        # BEFORE it can refuse an unavailable inventory -- so the guard added for M52 was bypassed
        # by the very failure it exists for, one file upstream. Measured: a view-only grant plus a
        # failed `discover:views` job returned Approved on `SELECT ... FROM claim_v`, every row of
        # the filtered base table, unfiltered. The docstring above calls a view-only grant the
        # standard shape.
        return every | reachable | set(grants.row_filters)
    bodies = dict(inventory)
    # Folded index, for the reason `_walk` folds its own lookup: this one resolves the SAME
    # question -- which view does this name refer to -- and answered it case-sensitively, so the
    # two disagreed. Measured: a nested body reading `FROM CLAIM_V` under catalog `PG` never
    # descended into `PG.claim_v`, `PG.claim` never became reachable, and its row filter was
    # dropped from the policy. Catalog `pg` worked only because the generated spellings happened
    # to match the key's case; the alias is free-form and nothing normalises it.
    folded_bodies = {k.lower(): v for k, v in bodies.items()}
    while frontier:
        candidate = frontier.pop()
        view = bodies.get(candidate) or folded_bodies.get(candidate.lower())
        if view is None:
            continue
        try:
            parsed = as_duckdb_reads(parse_one(view.definition, read=view.dialect))  # tables alone are read here; one reading everywhere
        except Exception:
            # We cannot see what this view reads, so we cannot say the policy is irrelevant.
            # Returning what we have left the policy EMPTY, which skipped the rewrite entirely
            # and approved the view unfiltered -- `check_views` never got the chance to refuse
            # it. Everything is reachable instead, so the policy stays live and the floor runs.
            # Including the filter keys, for the same reason as the unavailable exit above and
            # by the same rule: a filter KEY names a table the policy explicitly governs, and
            # `every` is built from `snapshot.columns`, so a filtered base table whose PROFILING
            # failed is not in it. The first fix here covered only the unavailable branch and
            # Codex's stop-time review found this one still open — measured, an unparseable body
            # plus failed profiling returned APPROVED where the control with columns present
            # refuses `unresolvable_view`. Two exits, one meaning.
            return every | reachable | set(grants.row_filters)
        # A FEDERATED view's object_id is catalog-qualified but its BODY is not:
        # `merge_snapshots` rewrites `claim_v` -> `pg.claim_v` and leaves `SELECT ... FROM claim`
        # exactly as the source wrote it. So a body table has to be tried in the view's OWN
        # catalog as well, or a filter keyed `pg.claim` is never reached and is dropped from the
        # policy as irrelevant. Measured before this: a view-only grant on `pg.claim_v` with
        # `row_filters={'pg.claim': ...}` yielded `row_filters={}` and APPROVED the read,
        # returning every row of `claim` unfiltered -- while the identical single-source shapes
        # refused. Third time a narrowing here has silently disarmed the guard downstream of it.
        catalog = view.object_id.rsplit(".", 1)[0] if "." in view.object_id else ""
        for table in parsed.find_all(exp.Table):
            # `object_key`, the same spelling the inliner resolves with. A bare `.name` here
            # never reached `pg.base`, so its filter was dropped and the view read unfiltered.
            # Both spellings, for the same reason the floor matches both: a body may write
            # `public.base` where the snapshot's object-id is `base`, and reaching neither
            # dropped the filter before anything could apply it.
            spellings = {object_key(table), table.name}
            if catalog:
                spellings |= {f"{catalog}.{k}" for k in spellings if k}
            # Folded spellings widen what is REACHABLE. They do not by themselves fix a filter
            # keyed in another case -- that comparison is below, and this comment claimed the
            # fix before measuring it.
            spellings |= {k.lower() for k in spellings if k}
            for key in spellings:
                if key and key not in reachable:
                    reachable.add(key)
                    frontier.append(key)
    return reachable


def unknown_filter_targets(snapshot: Snapshot, row_filters) -> frozenset[str]:
    """The row-filter keys that name no object in the snapshot, compared with the case fold (M50).

    Not the same question as reachability. A key naming a real object this identity cannot read
    is DROPPED below, correctly: nothing it could filter is readable. A key naming NO object
    cannot be told apart from a typo for one that is readable, and dropping it read that table
    unfiltered -- measured, `public.claim`, `claims` and `pg.claim` against a snapshot keyed
    `claim` each approved `SELECT id FROM claim` with no predicate and no log line. A table whose
    profiling failed has no columns here either, so a filter on one refuses too: an enrichment
    fault the operator must see, rather than a guess that the key meant it.
    """
    known = {c.object_id for c in snapshot.columns} | {v.object_id for v in snapshot.views}
    folded = {k.lower() for k in known}
    return frozenset(k for k in row_filters if k not in known and k.lower() not in folded)


# (snapshot version, key set) pairs already logged, so a policy that refuses every ask names its
# key once per snapshot rather than twice per question (`build_access_policy` runs for retrieval
# and for the decider), and a swap logs it again under the version it now refuses against. A set
# of pairs, not the last version per key set: two snapshots in use at once (a request in flight
# across a swap) would otherwise flip the memory and log on every call. Cleared past a bound, so
# a long-lived process swapping often cannot grow it without limit; clearing costs one repeat line
# per pair still in use.
_reported: set[tuple[str, frozenset[str]]] = set()
_REPORTED_BOUND = 64


def build_access_policy(snapshot: Snapshot, grants: GrantSet) -> AccessPolicy:
    """Resolve per-column dispositions from pii_level + clearance, and readable row filters."""
    reachable = _reachable(snapshot, grants)
    denied: set[tuple[str, str]] = set()
    masked: set[tuple[str, str]] = set()
    # One folded view of `reachable`, shared by BOTH comparisons below. They ask the same
    # question -- is this object within the policy's reach -- and the column one was left exact
    # while the filter one was folded, in the same function, in the commit that named this exact
    # pattern. Measured: a snapshot keying `Claim` with a view body writing `FROM claim` gave
    # `denied == []` for a column marked `pii_level='direct'`, so a direct-PII column was
    # readable through a granted view. The other direction already worked, which is what made it
    # look finished.
    folded = {r.lower() for r in reachable}
    for c in snapshot.columns:
        if c.object_id not in reachable and c.object_id.lower() not in folded:
            continue  # not reachable even through a view -> nothing here can ever apply
        # Every level the column is read under (M135): raw only where each is cleared, masked
        # where each is cleared or masked, else denied. One level is the old rule exactly.
        levels = c.pii_levels()
        if levels <= grants.pii_clearance:
            continue  # raw
        if levels <= grants.pii_clearance | grants.pii_mask:
            masked.add((c.object_id, c.name))
        else:
            denied.add((c.object_id, c.name))
    # Reachable, not granted -- same reasoning as the dispositions above.
    # Compared case-INSENSITIVELY, for the reason `views._spellings` folds: unquoted identifiers
    # are case-insensitive in all three engines. This narrowing runs FIRST, so a filter it drops
    # over a case mismatch never reaches the guard that would have folded it. Measured: a snapshot
    # keyed `Claim`, a view body writing `FROM claim`, and `row_filters={'Claim': ...}` yielded
    # `row_filters={}` and an APPROVED read of every row -- while handing `check_views` that same
    # filter directly refuses. Fourth instance of a narrowing here disarming the guard below it.
    #
    # A NARROW case fix, deliberately not the object-id normalisation M50 asks for. Normalising
    # ids once at the policy boundary is a design decision with three directions to reconcile,
    # and it does not belong inside a bypass fix.
    row_filters = {t: f for t, f in grants.row_filters.items()
                   if t in reachable or t.lower() in folded}
    policy_schema: dict[str, set[str]] = {}
    policy_types: dict[str, dict[str, str]] = {}
    for c in snapshot.columns:
        policy_schema.setdefault(c.object_id, set()).add(c.name)
        if c.data_type:
            policy_types.setdefault(c.object_id, {})[c.name.lower()] = c.data_type
    unknown = unknown_filter_targets(snapshot, grants.row_filters)
    if unknown and (snapshot.version, unknown) not in _reported:
        if len(_reported) >= _REPORTED_BOUND:
            _reported.clear()
        _reported.add((snapshot.version, unknown))
        logger.warning(
            "row filter keyed %s names no table or view in snapshot %s, so every read for an "
            "identity holding it is refused until the policy names an object the snapshot holds "
            "(a typo, a schema or catalog the snapshot does not use, or a table enrichment did "
            "not record) (M50)",
            ", ".join(repr(k) for k in sorted(unknown)), snapshot.version,
        )
    return AccessPolicy(
        row_filters=row_filters, denied=denied, masked=masked, policy_schema=policy_schema,
        policy_types=policy_types, visible=frozenset(grants.objects), unknown_filter_targets=unknown,
    )

from __future__ import annotations

import hashlib
import logging
from functools import cache

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from mnemiq.config import SourceSpec
from mnemiq.contract import Example, Snapshot
from mnemiq.semantic.withheld import lookup_sources
from mnemiq.sql.identifiers import ascii_lower

logger = logging.getLogger(__name__)


def qualify_object_id(catalog: str, object_id: str) -> str:
    return f"{catalog}.{object_id}"


class FederatedSnapshot(Snapshot):
    """A merged Snapshot whose object_ids are catalog-qualified, carrying the catalog->schema
    registry the decider needs. Internal to the engine -- NEVER serialized to mnemiq-contract."""

    registry: dict[str, str] = {}
    # For each table holding a code list grounded from a lookup table, the tables its source's own snapshot joins those
    # columns to (None where it records no join), qualified (`lookup_sources` of each source's snapshot). What a
    # request whose grants filter a table's rows reads by (`semantic.withheld.filtered_scoped`): a code list carries
    # the labels of the table it joins, read from that table's rows.
    lookups: dict[str, list[str | None]] = {}


def _composite_version(pairs: list[tuple[SourceSpec, Snapshot]]) -> str:
    parts = sorted(f"{spec.catalog}:{snap.source_id}:{snap.version}" for spec, snap in pairs)
    digest = hashlib.sha256("|".join(parts).encode()).hexdigest()[:12]
    return f"fed-{digest}"


@cache  # once in a process: a server merges its members again at every check for a newer snapshot
def _say_left_out(source_id: str, _version: str, catalog: str, which: str) -> None:
    logger.warning("an example of source %s is left out of the federation, its SQL not readable to name its tables after %s: "
                   "%s", source_id, catalog, which)


@cache  # as above
def _say_joined_outside(source_id: str, _version: str, catalog: str, count: int, tables: str) -> None:
    logger.warning("%d example question(s) the model wrote about %s of source %s are left out of the federation as %s: a join "
                   "recorded for the table leads to one the source does not hold, and a federation holds no joins to ask "
                   "a grant by", count, tables, source_id, catalog)


def _sql_named_in(catalog: str, example: Example) -> str | None:
    """`example`'s SQL with each table it reads named as SQL here must name it, after its catalog: bare, the decider
    refuses it, so shown so it would teach the writer SQL that does not run. None where it cannot be read to name them."""
    from mnemiq.sql.scope import base_tables

    try:
        tree = sqlglot.parse_one(example.sql, read="duckdb")  # every source a federation holds is decided in it
    except SqlglotError:
        return None
    for table in base_tables(tree, "duckdb"):
        table.set("db", exp.to_identifier(catalog))
        table.set("catalog", None)
    return tree.sql(dialect="duckdb")


def _owned(catalog: str, example: Example, **named) -> Example:
    return example.model_copy(update={"object_id": qualify_object_id(catalog, example.object_id),
                                      "tables": [qualify_object_id(catalog, t) for t in example.tables], **named})


def _qualified(spec: SourceSpec, snap: Snapshot, example: Example, which: str) -> Example | None:
    """`example`, one a person supplied, as the federation holds it; None, and said, where its SQL cannot be named so."""
    if (sql := _sql_named_in(spec.catalog, example)) is None:
        _say_left_out(snap.source_id, snap.version, spec.catalog, which)
        return None
    return _owned(spec.catalog, example, sql=sql)


def merge_snapshots(pairs: list[tuple[SourceSpec, Snapshot]]) -> FederatedSnapshot:
    """Union N per-source snapshots into one qualified FederatedSnapshot. object_ids (and the
    table refs inside examples) are prefixed with each source's catalog so nothing collides in
    a single shared index."""
    columns, table_facts, examples, corrections, bindings, definitions = [], [], [], [], [], []
    views, jobs = [], []
    lookups: dict[str, list[str | None]] = {}
    fold = ascii_lower  # as `semantic.retrieval.examples_shown` matches a join's tables
    for spec, snap in pairs:
        cat = spec.catalog
        for table, joined in lookup_sources(snap).items():
            lookups[qualify_object_id(cat, table)] = sorted(
                (None if source is None else qualify_object_id(cat, source) for source in joined),
                key=lambda source: (source is None, source or ""))
        for c in snap.columns:
            columns.append(c.model_copy(update={"object_id": qualify_object_id(cat, c.object_id)}))
        for tf in snap.table_facts:
            # `reads` names tables and columns as the source keys them, so they are qualified
            # like the fact's own table: left bare, no dependency resolves in the merged
            # snapshot and every recorded fact is withheld from everyone (review gate, M143).
            table_facts.append(tf.model_copy(update={
                "object_id": qualify_object_id(cat, tf.object_id),
                "reads": {text: [qualify_object_id(cat, dep) for dep in deps]
                          for text, deps in tf.reads.items()},
            }))
        # A certified join can lead to a table this source does not hold, and a card names it. A question the model wrote
        # from such a card takes a grant on that table (`semantic.retrieval.examples_shown`), which the merge, holding no
        # joins, could not ask. So it is left out here, where its joins are.
        here = {fold(held.object_id) for held in (*snap.source_bindings, *snap.columns)}
        joined_outside = {fold(one) for r in snap.relationships for one, other in ((r.from_, r.to), (r.to, r.from_))
                          if fold(other) not in here}
        beyond = [e.object_id for e in snap.examples if not e.source and fold(e.object_id) in joined_outside]
        if beyond:
            _say_joined_outside(snap.source_id, snap.version, cat, len(beyond), ", ".join(sorted(set(beyond))))
        for n, e in enumerate(snap.examples, 1):
            if not e.source and fold(e.object_id) in joined_outside:
                continue
            # One enrichment wrote is merged as it always was: an index built before holds its question and SQL as they
            # were, and shows only what matches them.
            if (merged := _qualified(spec, snap, e, f"a certified one reading {', '.join(e.tables)} (example {n})") if e.source else _owned(cat, e)) is not None:
                examples.append(merged)
        for c in snap.corrections:
            if (merged := _qualified(spec, snap, c, c.correction_id)) is not None:
                corrections.append(merged)
        for sb in snap.source_bindings:
            bindings.append(
                sb.model_copy(update={"object_id": qualify_object_id(cat, sb.object_id)})
            )
        for d in snap.definitions:
            definitions.append(d.model_copy(update={
                "bound_objects": [qualify_object_id(cat, o) for o in d.bound_objects]}))
        # Views and the jobs that produced them. Dropped until now, which had two costs: the M27
        # view floor could not fire on ANY federated deployment, because `snapshot.views` was
        # always empty there; and `inventory_for` then read that empty list as "this source has
        # no views" rather than "nobody asked", so M52's guard was inert too. One source that
        # could not report its views makes the merged inventory unavailable -- the union is only
        # as knowable as its least knowable member.
        for v in snap.views:
            views.append(v.model_copy(update={"object_id": qualify_object_id(cat, v.object_id)}))
        # Re-keyed to the CATALOG, which is what makes discovery coverage checkable. `registry`
        # is keyed by catalog while a job carried `source_id`, and nothing requires spec ids to be
        # distinct -- so two catalogs attached over one source id collapsed to a single discovery
        # entry and `inventory_for` could only compare cardinalities it had no way to correspond.
        # The catalog is unique by construction here, so the two sets now name the same things.
        jobs.extend(j.model_copy(update={"source_id": cat}) for j in snap.jobs)
    return FederatedSnapshot(
        version=_composite_version(pairs),
        source_id="federated",
        created_at=max((snap.created_at for _, snap in pairs), default="t"),
        columns=columns, table_facts=table_facts, examples=examples, corrections=corrections,
        source_bindings=bindings, definitions=definitions, views=views, jobs=jobs,
        registry={spec.catalog: spec.schema for spec, _ in pairs}, lookups=lookups,
    )

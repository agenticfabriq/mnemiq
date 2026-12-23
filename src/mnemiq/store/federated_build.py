from __future__ import annotations

import logging

import duckdb

from mnemiq.config import Settings, SourceSpec, refuse_ambiguous_sources
from mnemiq.contract import Snapshot
from mnemiq.llm.embeddings import Embedder
from mnemiq.semantic.cards import build_cards
from mnemiq.semantic.embedding_width import refuse_if_mismatched
from mnemiq.semantic.federation import merge_snapshots
from mnemiq.semantic.store import build_example_index, build_index
from mnemiq.store.snapshot_store import current_version, load_snapshot

logger = logging.getLogger(__name__)


def build_federated_snapshot(
    con: duckdb.DuckDBPyConnection,
    pairs: list[tuple[SourceSpec, Snapshot]],
    embedder: Embedder,
) -> tuple[int, int]:
    """Merge N per-source snapshots into one qualified snapshot and index it once. Also re-key
    value_index.object_id to the qualified form so value grounding still resolves."""
    named = sorted({spec.id for spec, _snap in pairs} | {snap.source_id for _spec, snap in pairs})
    if "federated" in named:
        # Refused before anything changes: the merged store keeps its copies under that source, so a member of that
        # name would have its own rows taken for copies, and replaced (M458).
        raise ValueError("a source named 'federated' cannot be a member of a federation: the merged store keeps its "
                         "copies under that name; rename the source in the manifest")
    refuse_ambiguous_sources([spec for spec, _snap in pairs])  # as the manifest is, for a caller that built no settings
    if (mismatched := next((spec.id for spec, snap in pairs if spec.id != snap.source_id), None)) is not None:
        # A copy reads its rows by the snapshot's source and records the spec's as its owner: paired apart, one source's
        # values would be another's.
        raise ValueError(f"source {mismatched!r} is paired with a snapshot of another source: pair each source with its "
                         "own snapshot")
    fed = merge_snapshots(pairs)
    # Refuse a width mismatch BEFORE the per-source DELETE below, not after: that DELETE runs
    # and autocommits on its own, one statement per table, so a refusal raised only once
    # build_index/build_example_index reach their OWN width check would already have emptied
    # every per-source card and example. That is precisely the failure this branch removed from
    # the single-source path (see build_index) -- it was only ever fixed one call site lower,
    # never here, where the federated rebuild has its own DELETE ahead of both of them.
    #
    # Gated on there being something to embed, matching build_index/build_example_index's own
    # rule that embedder.dim (a network probe on LLMEmbedder) is never touched for empty input.
    # `build_cards(fed)`, not `fed.columns`: build_cards makes one card per source_bindings entry
    # and falls back to columns only when there are no bindings, so gating on columns alone left
    # a federated snapshot with bindings but no columns skipping this check while build_index
    # still produced cards for it -- reopening the exact data-loss window this fix closes, just
    # one binding shape narrower.
    if build_cards(fed):
        refuse_if_mismatched(con, "semantic_object", embedder.dim)
    if fed.examples:
        refuse_if_mismatched(con, "example", embedder.dim)
    # Clear any stale per-source rows so the federated index is the only live one -- and so the
    # FTS rebuild inside build_index never sees two sources' bare (colliding) object_ids. The
    # tables may not exist yet on a fresh store, in which case there is nothing stale to clear.
    for tbl in ("semantic_object", "example"):
        try:
            con.execute(f"DELETE FROM {tbl} WHERE source_id <> ?", [fed.source_id])
        except duckdb.CatalogException:
            pass
    n = build_index(con, fed, embedder)
    n_ex = build_example_index(con, fed, embedder)
    _federate_value_index(con, pairs)
    return n, n_ex


def _federate_value_index(con, pairs: list[tuple[SourceSpec, Snapshot]]) -> None:
    """Each member's values under the source `federated`, replaced from its current generation, in one transaction (M458).

    Copied, never moved: a member keeps its own rows. Each copy records its owner (`origin_source`, `origin_object`), and
    is replaced by it, whatever the catalogs are called. A member is replaced when it holds the whole generation its
    snapshot names (`_holds_its_generation`), or was enriched through Superset's own connection, which harvests none; any
    other keeps its copies, less every column its snapshot classifies sensitive, and is named, to re-enrich it: never
    wiped unless re-enriched; a kept copy is moved to its owner's current catalog. A copy an older build wrote has no owner
    (nor one an owner without its object): it goes when no member's catalog prefixes it, when one that does classifies
    it sensitive, or when every one that does is replaced, and is never stamped with an owner. Copies leave out every column a snapshot classifies
    sensitive; every deletion comes before any copy."""
    from mnemiq.semantic.values import ensure_value_index, sensitive_columns, value_index_digest
    from mnemiq.superset.settings import SUPERSET_SOURCE_JOB

    ensure_value_index(con)
    empty = value_index_digest([])
    members = {spec.id: (spec, snap) for spec, snap in pairs}
    sensitive = {spec.id: set(sensitive_columns(snap)) for spec, snap in pairs}

    def candidates(object_id: str) -> list[tuple[str, str]]:
        """(member, its object id) for each member whose catalog prefixes `object_id`, followed by a dot."""
        return [(spec.id, object_id[len(spec.catalog) + 1:]) for spec, _snap in pairs
                if object_id.startswith(spec.catalog + ".")]

    con.execute("BEGIN TRANSACTION")
    try:
        held = con.execute("SELECT DISTINCT object_id, column_name, origin_source, origin_object FROM value_index "
                           "WHERE source_id = 'federated'").fetchall()
        owned = {member: False for member in members}
        for object_id, _column, origin, origin_object in held:
            owner = origin if origin_object is not None else None  # an owner without its object is no owner
            for member in ([owner] if owner is not None else [m for m, _o in candidates(object_id)]):
                if member in owned:
                    owned[member] = True
        replaced = set()
        for spec, snap in pairs:
            if any(job.id == SUPERSET_SOURCE_JOB for job in snap.jobs):
                logger.warning("source %r was enriched through Superset, which harvests no values: its federated values "
                               "are removed", spec.id)
                replaced.add(spec.id)
            elif _holds_its_generation(con, snap, has_copies=owned[spec.id], empty=empty):
                replaced.add(spec.id)
            else:
                logger.warning("source %r does not hold the whole of the values its snapshot %s names (an older build "
                               "moved them, or the snapshot predates value digests): its federated values are kept as "
                               "they are, less any column it classifies sensitive; re-enrich it to refresh them",
                               spec.id, snap.version)
        gone, shared = [], 0
        for object_id, column, origin, origin_object in held:
            key = [object_id, column, origin, origin_object]
            if origin is not None and origin_object is not None:
                if origin not in members or origin in replaced or (origin_object, column) in sensitive[origin]:
                    gone.append(key)
                continue
            # No owner (an older build wrote it): never stamped with one, since the catalog that fits it today need not
            # be the one that wrote it (catalogs can be reassigned); it goes once every member it could be is replaced.
            fits = candidates(object_id)
            if not fits or any((obj, column) in sensitive[m] for m, obj in fits) or all(m in replaced for m, _o in fits):
                gone.append(key)
            elif len(fits) > 1:
                shared += 1
        if gone:  # DuckDB's executemany refuses an empty list
            con.executemany("DELETE FROM value_index WHERE source_id = 'federated' AND object_id = ? AND column_name = ? "
                            "AND origin_source IS NOT DISTINCT FROM ? AND origin_object IS NOT DISTINCT FROM ?", gone)
        kept = [[spec.catalog, spec.id, spec.catalog] for spec, _snap in pairs if spec.id not in replaced]
        if kept:
            # A kept copy is read at its owner's catalog now: the manifest may have moved it, and another member taken
            # the old one, whose table the copy would otherwise be read as.
            con.executemany("UPDATE value_index SET object_id = ? || '.' || origin_object WHERE source_id = 'federated' "
                            "AND origin_source = ? AND origin_object IS NOT NULL "
                            "AND object_id <> ? || '.' || origin_object", kept)
        if shared:
            logger.warning("%d federated value column(s) an older build wrote are spelled alike under more than one "
                           "member's catalog and are kept, until each of those members holds its whole generation", shared)
        for spec, snap in pairs:
            if spec.id in replaced and not any(job.id == SUPERSET_SOURCE_JOB for job in snap.jobs):
                _copy_member(con, spec, snap)
                if sensitive[spec.id]:
                    con.executemany("DELETE FROM value_index WHERE source_id = 'federated' AND origin_source = ? "
                                    "AND origin_object = ? AND column_name = ?",
                                    [[spec.id, obj, name] for obj, name in sensitive[spec.id]])
        con.execute("COMMIT")
    except BaseException:
        con.execute("ROLLBACK")
        raise


def _holds_its_generation(con, snap: Snapshot, *, has_copies: bool, empty: str) -> bool:
    """Whether `snap`'s source holds the whole generation its snapshot names, so its copies can be replaced from it.

    With a digest, the rows held for it digest to it: an older build may have moved some of them and left others (it
    skipped ids already starting with the catalog), so their being there is not enough. Without one (a snapshot from
    before digests), nothing can confirm them: copied only where no copies exist to lose."""
    from mnemiq.semantic.values import value_index_digest

    rows = con.execute("SELECT object_id, column_name, value_text FROM value_index "
                       "WHERE source_id = ? AND generation IS NOT DISTINCT FROM ?",
                       [snap.source_id, snap.value_index_digest]).fetchall()
    if snap.value_index_digest is None:
        return bool(rows) and not has_copies
    return value_index_digest(rows) == snap.value_index_digest or (snap.value_index_digest == empty and not rows)


def _copy_member(con, spec: SourceSpec, snap: Snapshot) -> None:
    """`snap`'s generation of its source's rows, as `federated` rows qualified by `spec`'s catalog, each recording its
    owner: the member and its own object id."""
    con.execute(
        "INSERT INTO value_index (source_id, object_id, column_name, value_text, generation, origin_source, "
        "origin_object) SELECT 'federated', ? || '.' || object_id, column_name, value_text, NULL, ?, object_id "
        "FROM value_index WHERE source_id = ? AND generation IS NOT DISTINCT FROM ?",
        [spec.catalog, spec.id, snap.source_id, snap.value_index_digest],
    )


def build_federated(settings: Settings, con, embedder: Embedder) -> tuple[int, int]:
    pairs: list[tuple[SourceSpec, Snapshot]] = []
    for spec in settings.source_specs():
        version = current_version(con, spec.id)
        if version is None:
            raise RuntimeError(f"no snapshot for source {spec.id!r} -- run `mnemiq enrich` first")
        pairs.append((spec, load_snapshot(con, version)))
    return build_federated_snapshot(con, pairs, embedder)

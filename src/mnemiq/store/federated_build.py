from __future__ import annotations

import logging

import duckdb

from mnemiq.config import Settings, SourceSpec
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

    Copied, never moved: a member keeps its own rows, so an unchanged member is copied again by the next build. Each
    `federated` row belongs to the member whose catalog is the longest its object id starts with, followed by a dot (a
    catalog may hold a dot, and `starts_with` reads a catalog's `_` or `%` as itself); a row no member owns (a member
    dropped from the federation) is deleted. Copies are labelled NULL, the merged snapshot's generation (it carries no
    digest). A member enriched through Superset's own connection harvests none, so its rows are deleted; any other
    member with no rows for its generation, other than the empty harvest's, keeps its rows (an older build moved them
    away, or its snapshot predates digests) and is named, to re-enrich it: never wiped unless re-enriched."""
    from mnemiq.semantic.values import ensure_value_index, value_index_digest
    from mnemiq.superset.settings import SUPERSET_SOURCE_JOB

    ensure_value_index(con)
    empty = value_index_digest([])
    catalogs = sorted({spec.catalog for spec, _snap in pairs}, key=len, reverse=True)

    def owner(object_id: str) -> str | None:
        return next((catalog for catalog in catalogs if object_id.startswith(catalog + ".")), None)

    con.execute("BEGIN TRANSACTION")
    try:
        owned: dict[str | None, list[str]] = {}
        for (object_id,) in con.execute(
                "SELECT DISTINCT object_id FROM value_index WHERE source_id = 'federated'").fetchall():
            owned.setdefault(owner(object_id), []).append(object_id)
        _delete_federated(con, owned.pop(None, []))
        copies = []
        for spec, snap in pairs:  # every deletion first, then every copy: two members may spell one id alike
            mine = owned.get(spec.catalog, [])
            if any(job.id == SUPERSET_SOURCE_JOB for job in snap.jobs):
                logger.warning("source %r was enriched through Superset, which harvests no values: its federated values "
                               "are removed", spec.id)
                _delete_federated(con, mine)
                continue
            if not _holds_its_generation(con, snap, has_copies=bool(mine), empty=empty):
                logger.warning("source %r does not hold the whole of the values its snapshot %s names (an older build "
                               "moved them, or the snapshot predates value digests): its federated values are kept as "
                               "they are, less any column it classifies sensitive; re-enrich it to refresh them",
                               spec.id, snap.version)
                _delete_sensitive_copies(con, spec, snap)
                continue
            _delete_federated(con, mine)
            copies.append((spec, snap))
        for spec, snap in copies:
            _copy_member(con, spec, snap)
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


def _delete_sensitive_copies(con, spec: SourceSpec, snap: Snapshot) -> None:
    """The copies of each column `snap` classifies sensitive, under `spec`'s catalog: kept rows never keep those."""
    from mnemiq.semantic.values import sensitive_columns

    columns = sensitive_columns(snap)
    if columns:
        con.executemany("DELETE FROM value_index WHERE source_id = 'federated' AND object_id = ? AND column_name = ?",
                        [[f"{spec.catalog}.{object_id}", name] for object_id, name in columns])


def _delete_federated(con, object_ids: list[str]) -> None:
    if object_ids:
        con.executemany("DELETE FROM value_index WHERE source_id = 'federated' AND object_id = ?",
                        [[object_id] for object_id in object_ids])


def _copy_member(con, spec: SourceSpec, snap: Snapshot) -> None:
    """`snap`'s generation of its source's rows, as `federated` rows qualified by `spec`'s catalog."""
    con.execute(
        "INSERT INTO value_index (source_id, object_id, column_name, value_text, generation) "
        "SELECT 'federated', ? || '.' || object_id, column_name, value_text, NULL FROM value_index "
        "WHERE source_id = ? AND generation IS NOT DISTINCT FROM ?",
        [spec.catalog, snap.source_id, snap.value_index_digest],
    )


def build_federated(settings: Settings, con, embedder: Embedder) -> tuple[int, int]:
    pairs: list[tuple[SourceSpec, Snapshot]] = []
    for spec in settings.source_specs():
        version = current_version(con, spec.id)
        if version is None:
            raise RuntimeError(f"no snapshot for source {spec.id!r} -- run `mnemiq enrich` first")
        pairs.append((spec, load_snapshot(con, version)))
    return build_federated_snapshot(con, pairs, embedder)

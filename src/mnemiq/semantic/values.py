from __future__ import annotations

import copy
import hashlib
import json
import logging
import threading
from typing import NamedTuple

import duckdb

from mnemiq.catalog import is_key_like, is_sensitive_name
from mnemiq.contract import Snapshot
from mnemiq.semantic.textmatch import similarity
from mnemiq.sql.quoting import named
from mnemiq.store.bootstrap import store_cursor

# Personal-data levels the semantic pass assigns -- never indexed; the deterministic first line is
# is_sensitive_name. The levels that keep a column out of the value index. Public because
# `enrichment.certified` gates on the same set when deciding whether an unattested record may lower
# a level (M1), and `enrichment.observed` when deciding which observed values a snapshot keeps --
# one set, so they cannot drift apart.
SENSITIVE_PII = frozenset({"pii", "phi"})

# Longer than this, a value is a document, not a code (M139: BEAVER's nova keeps JSON of up to 2,975
# characters in columns with 18 distinct values). The snapshot and this index keep it whole, because
# grounding and the binder compare real values; only what a prompt shows is cut.
SHOWN_LIMIT = 200


def shown(value: str) -> str:
    """A value as a prompt shows it: whole up to SHOWN_LIMIT characters, past that its start and length.

    The marker says the start is not the value, because the generator is told to copy codes exactly
    and an equality against a cut value matches nothing.
    """
    if len(value) <= SHOWN_LIMIT:
        return value
    return (f"{value[:SHOWN_LIMIT]}...[cut: the first {SHOWN_LIMIT} of {len(value):,} characters, "
            "never compare with it]")

logger = logging.getLogger(__name__)

# Physical column names avoid `column`/`value`, which are reserved words in DuckDB. `generation` is the digest the rows
# were harvested under (`value_index_digest`), NULL for a snapshot without one: a source keeps a generation per digest,
# so each snapshot reads the values it was keyed by (M392).
_DDL = """
CREATE TABLE IF NOT EXISTS value_index (
  source_id     TEXT,
  object_id     TEXT,
  column_name   TEXT,
  value_text    TEXT,
  generation    TEXT,
  origin_source TEXT,
  origin_object TEXT
)
"""
# `origin_source` and `origin_object`: on a federated build's copy (source `federated`), the member source it was copied
# from and that member's own object id, so a copy is replaced, and a sensitive column's copies purged, by its owner,
# whatever the catalogs are or were called (M525). NULL on every other row, and on a copy an older build wrote.
_COLUMNS_ADDED = (("generation", "TEXT"), ("origin_source", "TEXT"), ("origin_object", "TEXT"))


def ensure_value_index(con, *, own_transaction: bool = True) -> None:
    """The table, and on a store from before generations its `generation` column, with each source's rows labelled by
    the digest of its current snapshot where it has one: since #356 enrichment writes a source's rows and its snapshot
    together, so they are that snapshot's. Rows of a source with no snapshot, or whose snapshot has no digest, stay
    NULL, the generation of a snapshot without one.

    No schema change once migrated: the columns are read first. The column and the labels are one transaction: its own,
    or with `own_transaction` False the caller's (an enrich's save), so a failure between them leaves the store as it
    was and the next open migrates it whole. Said by the caller, not probed: a `BEGIN` refused inside a transaction
    aborts it on DuckDB. A caller saving a snapshot runs this before the save: run after, it would label the rows with
    the new snapshot's digest."""
    columns = {name for (name,) in con.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_name = 'value_index' "
        "AND table_schema = current_schema() AND table_catalog = current_database()").fetchall()}
    missing = [(name, kind) for name, kind in _COLUMNS_ADDED if name not in columns]
    if not missing:
        return
    if not columns:
        con.execute(_DDL)
        return
    from mnemiq.store.snapshot_store import current_version, load_snapshot  # here: the store imports this module's types

    own = own_transaction
    if own:
        con.execute("BEGIN TRANSACTION")
    try:
        for name, kind in missing:
            con.execute(f"ALTER TABLE value_index ADD COLUMN {name} {kind}")
        labelled = "generation" not in columns
        for (source_id,) in (con.execute("SELECT DISTINCT source_id FROM value_index").fetchall() if labelled else []):
            version = current_version(con, source_id)
            digest = load_snapshot(con, version).value_index_digest if version is not None else None
            if digest is not None:
                con.execute("UPDATE value_index SET generation = ? WHERE source_id = ?", [digest, source_id])
        if own:
            con.execute("COMMIT")
    except BaseException:
        if own:
            con.execute("ROLLBACK")
        raise


# String types across our adapters: DuckDB VARCHAR, Postgres 'character varying', SQLite TEXT.
# Substring matching stays robust to the exact spelling each source reports.
_STRING_TYPE_TOKENS = ("char", "text", "string", "clob")


def _is_string_type(data_type: str | None) -> bool:
    if not data_type:
        return False
    lowered = data_type.lower()
    return any(token in lowered for token in _STRING_TYPE_TOKENS)


def _qualifies(column, max_distinct: int) -> bool:
    return (
        column.distinct_count is not None
        and 0 < column.distinct_count <= max_distinct
        and _is_string_type(column.data_type)
        and not is_key_like(column.name)
        and not is_sensitive_name(column.name)
        and not column.pii_levels() & SENSITIVE_PII
    )


def clear_value_index(con: duckdb.DuckDBPyConnection, source_id: str) -> None:
    """Remove every value the index holds for `source_id`. What enrichment through Superset does in
    place of building the index, since it harvests no values: none read over a direct connection
    before survive it."""
    # Its own transaction for a migration: the Superset path, which calls this inside one, migrates before opening it.
    ensure_value_index(con)
    con.execute("DELETE FROM value_index WHERE source_id = ?", [source_id])


def build_value_index(
    adapter, snapshot: Snapshot, con: duckdb.DuckDBPyConnection, max_distinct: int = 200
) -> int:
    """Harvest the full distinct-value set of each bounded, non-key, non-PII string column, and write it
    (`harvest_values`, then `write_value_index`). Enrichment does the two apart, so the snapshot's version covers what
    it harvested (`value_index_digest`) before the snapshot is saved. Written as the snapshot's own generation, the one a
    reader bound to it reads."""
    rows = harvest_values(adapter, snapshot, max_distinct)
    if snapshot.value_index_digest is not None and value_index_digest(rows) != snapshot.value_index_digest:
        # Read as the snapshot's generation all the same, as this index was always read: what eval measures is the
        # source as it is now, which is not what the snapshot's version names.
        logger.warning("the values harvested now for source %s (digest %s) are not those snapshot %s was keyed by "
                       "(digest %s): they are read as its generation, so what is measured is the source as it is now",
                       snapshot.source_id, value_index_digest(rows), snapshot.version, snapshot.value_index_digest)
    return write_value_index(con, snapshot.source_id, rows, generation=snapshot.value_index_digest)


def harvestable_columns(snapshot: Snapshot, max_distinct: int = 200) -> set[tuple[str, str]]:
    """(object, column) of each column `harvest_values` reads for `snapshot`: bounded, non-key, non-PII strings."""
    return {(column.object_id, column.name) for column in snapshot.columns if _qualifies(column, max_distinct)}


def harvest_values(adapter, snapshot: Snapshot, max_distinct: int = 200) -> list[tuple[str, str, str]]:
    """The full distinct-value set of each bounded, non-key, non-PII string column, as (object, column, value) rows.

    Only columns whose entire value set we can hold are indexed -- that is what makes a later
    'not found' a genuine signal rather than an artifact of sampling.
    """
    physical = {sb.object_id: sb.source_object for sb in snapshot.source_bindings}
    rows: list[tuple[str, str, str]] = []
    for column in snapshot.columns:
        if not _qualifies(column, max_distinct):
            continue
        table = physical.get(column.object_id, column.object_id)
        try:
            col, from_ = named(adapter, column.name), named(adapter, table)
            values = adapter.execute(
                f'SELECT DISTINCT {col} FROM {from_} '
                f'WHERE {col} IS NOT NULL'
            )
        except Exception:
            continue  # fail-soft: one unreadable column never sinks enrichment
        for (value,) in values:
            rows.append((column.object_id, column.name, str(value)))
    return rows


def write_value_index(con: duckdb.DuckDBPyConnection, source_id: str, rows: list[tuple[str, str, str]],
                      generation: str | None = None) -> int:
    """`rows` as `source_id`'s `generation`, in place of what that generation held; the source's other generations are
    left as they are, for the snapshots that name them (`prune_value_index` keeps the ones still wanted)."""
    ensure_value_index(con)
    con.execute("DELETE FROM value_index WHERE source_id = ? AND generation IS NOT DISTINCT FROM ?",
                [source_id, generation])
    if rows:
        con.executemany(
            "INSERT INTO value_index (source_id, object_id, column_name, value_text, generation) "
            "VALUES (?, ?, ?, ?, ?)",
            [[source_id, *row, generation] for row in rows],
        )
    return len(rows)


class Pruned(NamedTuple):
    """A generation an enrich removed, and the latest snapshot version that named it (None: none still does)."""

    generation: str | None
    version: str | None


class SavedValues(NamedTuple):
    written: int
    pruned: list[Pruned]


def prune_value_index(con, source_id: str) -> list[Pruned]:
    """Remove `source_id`'s generations other than those of its two latest snapshot versions, the owner's "current and
    previous" (M392): a server still serving the previous snapshot reads its own values. Returns what was removed. Only
    the two latest digests are read to decide, and the version naming a removed one only when one is removed: the
    snapshot history grows with every enrich, and its documents stay in the store."""
    digest_of = "json_extract_string(doc, '$.value_index_digest')"
    keep = {d for (d,) in con.execute(
        f"SELECT {digest_of} FROM snapshot WHERE source_id = ? ORDER BY seq DESC LIMIT 2", [source_id]).fetchall()}
    held = [g for (g,) in con.execute("SELECT DISTINCT generation FROM value_index WHERE source_id = ?",
                                      [source_id]).fetchall()]
    pruned = []
    for generation in sorted((g for g in held if g not in keep), key=lambda g: "" if g is None else g):
        con.execute("DELETE FROM value_index WHERE source_id = ? AND generation IS NOT DISTINCT FROM ?",
                    [source_id, generation])
        named = con.execute(f"SELECT version FROM snapshot WHERE source_id = ? AND {digest_of} IS NOT DISTINCT FROM ? "
                            "ORDER BY seq DESC LIMIT 1", [source_id, generation]).fetchone()
        pruned.append(Pruned(generation, named[0] if named else None))
    return pruned


def value_index_digest(rows) -> str:
    """A digest of a harvest's (object, column, value) rows, whatever order they came in. A harvest that found nothing
    has a digest too: an empty index is keyed as such, never as a snapshot from before the digest, whose index (unknown
    to its version) may have held values."""
    lines = sorted(json.dumps([str(field) for field in row]) for row in rows)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]


_EMPTY = value_index_digest([])  # the generation of an attempted harvest that found nothing


def keyed_by_values(snapshot: Snapshot, rows) -> Snapshot:
    """`snapshot` with the digest of the values harvested for it, and its version computed with that digest: a value
    replaced at the source moves the version, as one kept in `coded_values` does."""
    from mnemiq.enrichment.pipeline import content_version  # here: the pipeline imports far more than this module

    keyed = snapshot.model_copy(update={"value_index_digest": value_index_digest(rows)})
    return keyed.model_copy(update={"version": content_version(keyed)})


def sensitive_columns(snapshot: Snapshot) -> list[tuple[str, str]]:
    """(object, column) of each column `snapshot` classifies sensitive, by name or by its personal-data level: the
    columns no value generation may hold."""
    return [(column.object_id, column.name) for column in snapshot.columns
            if is_sensitive_name(column.name) or column.pii_levels() & SENSITIVE_PII]


def save_with_values(con: duckdb.DuckDBPyConnection, snapshot: Snapshot, rows, *, also=lambda: None) -> SavedValues:
    """Save `snapshot`, write `rows` as its generation, and prune the source to its current and previous generations, in
    one transaction (a column it classifies sensitive also leaves the federated copies): a run that stops part way leaves the store as it was, never a snapshot keyed by values the index
    does not hold. `also` is called in that transaction, for what else is saved with them. Every path that saves an enriched snapshot with its values goes through here: `mnemiq enrich`, which
    `scripts/enrich_acme.py` runs."""
    from mnemiq.store.snapshot_store import save_snapshot

    con.execute("BEGIN TRANSACTION")
    try:
        ensure_value_index(con, own_transaction=False)  # before the save: the rows are the current snapshot's
        save_snapshot(con, snapshot)
        written = write_value_index(con, snapshot.source_id, rows, generation=snapshot.value_index_digest)
        pruned = prune_value_index(con, snapshot.source_id)
        # A column this snapshot classifies sensitive leaves every generation, the previous one included, as it left the
        # store's only one before generations: privacy over a previous snapshot's value checks on it.
        sensitive = sensitive_columns(snapshot)
        if sensitive:
            con.executemany("DELETE FROM value_index WHERE source_id = ? AND object_id = ? AND column_name = ?",
                            [[snapshot.source_id, object_id, name] for object_id, name in sensitive])
            if snapshot.source_id != "federated":
                # And the copies a federated build made of them (M525): by owner, whatever catalog they sit under. A
                # copy an older build wrote has no owner (nor one missing either half of one): matched by the column on
                # any catalog, since the source's catalog then is not known now. Privacy first: such a copy of a
                # same-named column of another member's table goes too, until that member is re-enriched.
                con.executemany("DELETE FROM value_index WHERE source_id = 'federated' AND origin_source = ? "
                                "AND origin_object = ? AND column_name = ?",
                                [[snapshot.source_id, object_id, name] for object_id, name in sensitive])
                con.executemany("DELETE FROM value_index WHERE source_id = 'federated' "
                                "AND (origin_source IS NULL OR origin_object IS NULL) "
                                "AND column_name = ? AND ends_with(object_id, '.' || ?)",
                                [[name, object_id] for object_id, name in sensitive])
        also()
        con.execute("COMMIT")
    except BaseException:
        con.execute("ROLLBACK")
        raise
    return SavedValues(written, pruned)


class NoValueIndex:
    """The value index a deployment that harvests no values serves: no column is indexed, so value
    grounding reads every literal as unknown, never as absent, as it does over an empty index."""

    def has(self, object_id: str, column: str) -> bool:
        return False

    def contains(self, object_id: str, column: str, literal: str) -> bool:
        return False

    def nearest(self, object_id: str, column: str, literal: str, k: int = 8) -> list[str]:
        return []

    def values(self, object_id: str, column: str) -> list[str]:
        return []

    def holders(self, literal: str) -> set[tuple[str, str]]:
        return set()


_UNBOUND = object()
_SAID: set[tuple[str | None, str]] = set()
_SAID_LOCK = threading.Lock()


class ValueIndex:
    """Read side of the value index. Resilient to a store built before value grounding: the
    table is ensured on construction, so an un-indexed store simply answers 'not indexed'.

    With `source_id`, the index reads the rows enrichment wrote for that source alone; without
    it, every row it holds. Bound to a generation (`at`), it reads that generation's rows alone, the
    values the snapshot naming it was keyed by; unbound, every generation, as before generations."""

    def __init__(self, con: duckdb.DuckDBPyConnection, source_id: str | None = None) -> None:
        self._con = con
        self._source_id = source_id
        self._generation = _UNBOUND
        with store_cursor(con) as cursor:
            ensure_value_index(cursor)

    @property
    def bound(self) -> bool:
        """Whether this reader is held to one generation."""
        return self._generation is not _UNBOUND

    @property
    def generation(self) -> str | None:
        """The generation this reader is held to; None when bound to the NULL one or unbound (`bound` tells which)."""
        return None if self._generation is _UNBOUND else self._generation

    def at(self, generation: str | None) -> ValueIndex:
        """This reader held to `generation`, a snapshot's `value_index_digest`: a copy, so a reader one request binds
        never becomes another request's. A generation an enrich pruned is said once (`_say_if_pruned`)."""
        twin = copy.copy(self)
        twin._generation = generation
        twin._say_if_pruned()
        return twin

    def copied_to(self, con) -> ValueIndex:
        """This reader's rows copied to `con`, and a reader of them there: for one that outlives the store being open."""
        ensure_value_index(con)
        twin = copy.copy(self)
        twin._con = con
        return twin.holding(self._rows("SELECT object_id, column_name, value_text FROM value_index WHERE TRUE", []))

    def holding(self, rows) -> ValueIndex:
        """This reader, once `rows` are among those it reads: (object, column, value), as `harvest_values` gives them."""
        import pyarrow as pa

        columns = ("object_id", "column_name", "value_text")
        with store_cursor(self._con) as cursor:
            cursor.register("held_values", pa.table({name: pa.array([row[i] for row in rows], pa.string())
                                                     for i, name in enumerate(columns)}))
            cursor.execute("INSERT INTO value_index (source_id, object_id, column_name, value_text, generation) "
                           "SELECT ?, object_id, column_name, value_text, ? FROM held_values",
                           [self._source_id, self.generation])
            cursor.unregister("held_values")
        return self

    def _say_if_pruned(self) -> None:
        """Once per (source, generation) in a process: a bound generation with no rows was pruned, unless it is the empty
        harvest's (an attempted harvest that found nothing) or NULL (a snapshot without a digest: Superset mode, a merged
        federated snapshot, one from before #356), where none is a normal state."""
        generation = self._generation
        if generation is None or generation is _UNBOUND or generation == _EMPTY:
            return
        if self._rows("SELECT 1 FROM value_index WHERE TRUE", [], " LIMIT 1"):
            return
        with _SAID_LOCK:
            if (self._source_id, generation) in _SAID:
                return
            _SAID.add((self._source_id, generation))
        logger.warning("the value generation %s of source %s holds no rows: an enrich since the snapshot naming it was "
                       "pruned it, keeping the current and previous ones, so that snapshot's columns read as not indexed "
                       "(no value check) until `mnemiq build` serves a newer one (and, without a control database, a "
                       "restart)", generation, self._source_id)

    @property
    def source_id(self) -> str | None:
        """The source whose rows this reader is held to, or None for every source's."""
        return self._source_id

    def _rows(self, query: str, params: list, tail: str = "") -> list[tuple]:
        """`query`'s rows, `tail` after its conditions, the rows held to `source_id` where one was given. Read on a store
        cursor of its own (`store_cursor`): requests read the index from worker threads that share its connection."""
        if self._source_id is not None:
            query, params = f"{query} AND source_id = ?", [*params, self._source_id]
        if self._generation is not _UNBOUND:
            query, params = f"{query} AND generation IS NOT DISTINCT FROM ?", [*params, self._generation]
        with store_cursor(self._con) as cursor:
            return cursor.execute(query + tail, params).fetchall()

    def has(self, object_id: str, column: str) -> bool:
        return bool(self._rows("SELECT 1 FROM value_index WHERE object_id = ? AND column_name = ?",
                               [object_id, column], " LIMIT 1"))

    def contains(self, object_id: str, column: str, literal: str) -> bool:
        return bool(self._rows("SELECT 1 FROM value_index WHERE object_id = ? AND column_name = ? AND value_text = ?",
                               [object_id, column, literal], " LIMIT 1"))

    def holders(self, literal: str) -> set[tuple[str, str]]:
        """Every (object, column) the index holds `literal` in, in one query: `repair_hints` asks which columns hold a
        refused value, and one `has` and `contains` per column cost seconds on a wide schema (the final review)."""
        return {(o, c) for o, c in self._rows(
            "SELECT DISTINCT object_id, column_name FROM value_index WHERE value_text = ?", [literal])}

    def _values(self, object_id: str, column: str) -> list[str]:
        return [r[0] for r in self._rows("SELECT value_text FROM value_index WHERE object_id = ? AND column_name = ?",
                                         [object_id, column])]

    def values(self, object_id: str, column: str) -> list[str]:
        """Every value the index holds for the column, sorted; none for a column it does not index."""
        return sorted(self._values(object_id, column))

    def nearest(self, object_id: str, column: str, literal: str, k: int = 8) -> list[str]:
        # Ties broken by the value: `_values` reads in no fixed order, and a stable sort would keep that order for
        # tied values and let it pick which make the cut (M149).
        ranked = sorted(self._values(object_id, column), key=lambda v: (-similarity(literal, v), v))
        return ranked[:k]  # returns all when the column has <= k values

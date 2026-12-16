from __future__ import annotations

import hashlib
import json

import duckdb

from mnemiq.catalog import is_key_like, is_sensitive_name
from mnemiq.contract import Snapshot
from mnemiq.semantic.textmatch import similarity
from mnemiq.store.bootstrap import store_cursor

# Personal-data levels the semantic pass assigns -- never indexed. Mirrors
# enrichment.semantic._SENSITIVE; the deterministic first line is is_sensitive_name.
# The levels that keep a column out of the value index. Public because `enrichment.certified` gates
# on the same set when deciding whether an unattested record may lower a level (M1) -- one set, so
# the trust check and the harvesting gate cannot drift apart.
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

# Physical column names avoid `column`/`value`, which are reserved words in DuckDB.
_DDL = """
CREATE TABLE IF NOT EXISTS value_index (
  source_id   TEXT,
  object_id   TEXT,
  column_name TEXT,
  value_text  TEXT
)
"""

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
    con.execute(_DDL)
    con.execute("DELETE FROM value_index WHERE source_id = ?", [source_id])


def build_value_index(
    adapter, snapshot: Snapshot, con: duckdb.DuckDBPyConnection, max_distinct: int = 200
) -> int:
    """Harvest the full distinct-value set of each bounded, non-key, non-PII string column, and write it
    (`harvest_values`, then `write_value_index`). Enrichment does the two apart, so the snapshot's version covers what
    it harvested (`value_index_digest`) before the snapshot is saved."""
    return write_value_index(con, snapshot.source_id, harvest_values(adapter, snapshot, max_distinct))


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
            values = adapter.execute(
                f'SELECT DISTINCT "{column.name}" FROM "{table}" '
                f'WHERE "{column.name}" IS NOT NULL'
            )
        except Exception:
            continue  # fail-soft: one unreadable column never sinks enrichment
        for (value,) in values:
            rows.append((column.object_id, column.name, str(value)))
    return rows


def write_value_index(con: duckdb.DuckDBPyConnection, source_id: str, rows: list[tuple[str, str, str]]) -> int:
    """`rows` as `source_id`'s value index, in place of what it held.

    One live index per source (delete-then-insert, like save_snapshot): a stale value set is
    worse than a missing one, because at check time it is indistinguishable from a fresh one.
    """
    clear_value_index(con, source_id)
    if rows:
        con.executemany(
            "INSERT INTO value_index (source_id, object_id, column_name, value_text) "
            "VALUES (?, ?, ?, ?)",
            [[source_id, *row] for row in rows],
        )
    return len(rows)


def value_index_digest(rows) -> str:
    """A digest of a harvest's (object, column, value) rows, whatever order they came in. A harvest that found nothing
    has a digest too: an empty index is keyed as such, never as a snapshot from before the digest, whose index (unknown
    to its version) may have held values."""
    lines = sorted(json.dumps([str(field) for field in row]) for row in rows)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]


def keyed_by_values(snapshot: Snapshot, rows) -> Snapshot:
    """`snapshot` with the digest of the values harvested for it, and its version computed with that digest: a value
    replaced at the source moves the version, as one kept in `coded_values` does."""
    from mnemiq.enrichment.pipeline import content_version  # here: the pipeline imports far more than this module

    keyed = snapshot.model_copy(update={"value_index_digest": value_index_digest(rows)})
    return keyed.model_copy(update={"version": content_version(keyed)})


def save_with_values(con: duckdb.DuckDBPyConnection, snapshot: Snapshot, rows) -> int:
    """Save `snapshot` and write `rows` as its source's value index, in one transaction: a run that stops between the
    two leaves the store as it was, never a snapshot keyed by values the index does not hold. Every path that saves an
    enriched snapshot with its values goes through here: `mnemiq enrich`, which `scripts/enrich_acme.py` runs."""
    from mnemiq.store.snapshot_store import save_snapshot

    con.execute("BEGIN TRANSACTION")
    try:
        save_snapshot(con, snapshot)
        written = write_value_index(con, snapshot.source_id, rows)
        con.execute("COMMIT")
    except BaseException:
        con.execute("ROLLBACK")
        raise
    return written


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


class ValueIndex:
    """Read side of the value index. Resilient to a store built before value grounding: the
    table is ensured on construction, so an un-indexed store simply answers 'not indexed'.

    With `source_id`, the index reads the rows enrichment wrote for that source alone; without
    it, every row it holds."""

    def __init__(self, con: duckdb.DuckDBPyConnection, source_id: str | None = None) -> None:
        self._con = con
        self._source_id = source_id
        with store_cursor(con) as cursor:
            cursor.execute(_DDL)

    @property
    def source_id(self) -> str | None:
        """The source whose rows this reader is held to, or None for every source's."""
        return self._source_id

    def _rows(self, query: str, params: list, tail: str = "") -> list[tuple]:
        """`query`'s rows, `tail` after its conditions, the rows held to `source_id` where one was given. Read on a store
        cursor of its own (`store_cursor`): requests read the index from worker threads that share its connection."""
        if self._source_id is not None:
            query, params = f"{query} AND source_id = ?", [*params, self._source_id]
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

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager, suppress

import duckdb

from mnemiq.contract import Snapshot
from mnemiq.llm.embeddings import Embedder
from mnemiq.semantic.cards import build_cards
from mnemiq.semantic.embedding_width import declared_width, refuse_if_mismatched


def _ddl(dim: int) -> str:
    return f"""
CREATE TABLE IF NOT EXISTS semantic_object (
  object_id TEXT,
  source_id TEXT,
  version   TEXT,
  card      TEXT,
  embedding FLOAT[{dim}]
)
"""


def _example_ddl(dim: int) -> str:
    return f"""
CREATE TABLE IF NOT EXISTS example (
  question   TEXT,
  sql        TEXT,
  tables     TEXT,
  object_id  TEXT,
  source_id  TEXT,
  embedding  FLOAT[{dim}]
)
"""


@contextmanager
def _one_transaction(con: duckdb.DuckDBPyConnection) -> Iterator[None]:
    """The statements inside commit together, or leave the store as it was: DuckDB rolls the full-text and vector indexes
    back with the rows. Interrupted at any point, it leaves no transaction open on `con`.
    `con` must have none open already: DuckDB refuses the nested one and abandons the caller's."""
    try:
        con.execute("BEGIN TRANSACTION")
        yield
        con.execute("COMMIT")
    except BaseException:
        with suppress(duckdb.TransactionException):  # none open: it never began, or a commit that failed has ended it
            con.execute("ROLLBACK")
        raise


def _clear_examples(con: duckdb.DuckDBPyConnection, source_id: str, *, sole: bool = False) -> None:
    """Remove `source_id`'s examples, and every other source's too where it is to be the `sole` one."""
    try:
        if sole:
            con.execute("DELETE FROM example")
        else:
            con.execute("DELETE FROM example WHERE source_id = ?", [source_id])
    except duckdb.CatalogException:
        pass  # nothing built yet for any source -- nothing to clear


def _card_rows(con: duckdb.DuckDBPyConnection, snapshot: Snapshot, embedder: Embedder) -> tuple[int, list[list]]:
    """The embedding width and a row for each of the snapshot's cards, embedded, with nothing written; (0, []) for a
    snapshot with no cards.

    Checked for empty input before anything touches `embedder`: on LLMEmbedder, `.dim` itself
    makes an embedding call to probe the endpoint, and a snapshot with nothing new to write
    should never cost a network round trip for that -- the case that matters most in exactly the
    air-gapped deployment this width-from-the-embedder design is for.

    The column is sized from embedder.dim, but only on first create: a store already built keeps
    the width it was built at, so a mismatch is refused here (see refuse_if_mismatched), naming
    the remedy, rather than left to fail on the INSERT.
    """
    cards = build_cards(snapshot)
    if not cards:
        return 0, []
    dim = embedder.dim
    refuse_if_mismatched(con, "semantic_object", dim)
    vectors = embedder.embed([c.text for c in cards])
    return dim, [[c.object_id, snapshot.source_id, snapshot.version, c.text, v]
                 for c, v in zip(cards, vectors, strict=True)]


def _example_rows(con: duckdb.DuckDBPyConnection, snapshot: Snapshot, embedder: Embedder) -> tuple[int, list[list]]:
    """The embedding width and a row for each of the snapshot's examples, its question embedded, as `_card_rows`."""
    if not snapshot.examples:
        return 0, []
    dim = embedder.dim
    refuse_if_mismatched(con, "example", dim)
    vectors = embedder.embed([e.question for e in snapshot.examples])
    return dim, [[e.question, e.sql, json.dumps(e.tables), e.object_id, snapshot.source_id, v]
                 for e, v in zip(snapshot.examples, vectors, strict=True)]


def _replace_cards(con: duckdb.DuckDBPyConnection, source_id: str, dim: int, rows: list[list], *, sole: bool = False) -> None:
    """`source_id`'s cards replaced by `rows`, and both search indexes rebuilt over what the table then holds; run inside
    `_one_transaction`. Other sources' cards are kept, unless it is to be the `sole` one.

    The cards go into a table of their own that takes the old one's place, never into the old one. A vector index built
    in the transaction that deleted rows from its table covers those rows too, and spends its answers on them: rebuilt
    from 400 cards to 2, it found neither. And DuckDB does not promise to recover a vector index whose table had
    uncommitted changes when the process was killed."""
    if declared_width(con, "semantic_object") is not None:
        con.execute("CREATE TABLE semantic_object_next AS SELECT * FROM semantic_object "
                    "WHERE NOT ? AND source_id IS DISTINCT FROM ?", [sole, source_id])
        con.execute("DROP TABLE semantic_object")
        con.execute("ALTER TABLE semantic_object_next RENAME TO semantic_object")
    elif rows:
        con.execute(_ddl(dim))
    else:
        return  # nothing built yet for any source, and nothing to build
    if rows:
        con.executemany(
            "INSERT INTO semantic_object (object_id, source_id, version, card, embedding) "
            "VALUES (?, ?, ?, ?, ?)", rows)

    # FTS indexes a point-in-time copy of the table: build it *after* the rows land, and
    # overwrite the previous one.
    con.execute("PRAGMA create_fts_index('semantic_object', 'object_id', 'card', overwrite=1)")

    # HNSW on a persistent database is gated behind an experimental flag; without it the
    # CREATE INDEX below raises.
    con.execute("SET hnsw_enable_experimental_persistence = true")
    con.execute(
        "CREATE INDEX semantic_object_hnsw ON semantic_object "
        "USING HNSW (embedding) WITH (metric = 'cosine')"
    )


def _replace_examples(con: duckdb.DuckDBPyConnection, source_id: str, dim: int, rows: list[list], *, sole: bool = False) -> None:
    """`source_id`'s examples replaced by `rows`; run inside `_one_transaction`."""
    _clear_examples(con, source_id, sole=sole)
    if not rows:
        return
    con.execute(_example_ddl(dim))
    con.executemany(
        "INSERT INTO example (question, sql, tables, object_id, source_id, embedding) "
        "VALUES (?, ?, ?, ?, ?, ?)", rows)


def build_index(con: duckdb.DuckDBPyConnection, snapshot: Snapshot, embedder: Embedder) -> int:
    """Render, embed and index the snapshot's tables. One live index per source: this source's
    existing rows are cleared whenever a build succeeds, even when the new build is empty, so a
    stale card never outlives the build that was meant to refresh it -- at retrieval time a stale
    card is indistinguishable from a fresh one.

    A build that fails leaves the store as it was. Everything is embedded before anything is
    written, since the embedding endpoint is the likeliest thing to fail, and the rows and both
    search indexes are then replaced in one transaction: the last index keeps answering until the
    new one commits.
    """
    dim, rows = _card_rows(con, snapshot, embedder)
    with _one_transaction(con):
        _replace_cards(con, snapshot.source_id, dim, rows)
    return len(rows)


def clear_example_index(con: duckdb.DuckDBPyConnection, source_id: str) -> None:
    """Remove every example the index holds for `source_id`. Enrichment through Superset clears
    them in place of any build, since it keeps no examples: none read over a direct connection
    before survive it."""
    _clear_examples(con, source_id)


def build_example_index(
    con: duckdb.DuckDBPyConnection, snapshot: Snapshot, embedder: Embedder
) -> int:
    """Embed each validated example's QUESTION into its own index, so retrieval pulls the
    examples most similar to the asked question -- not whatever tables happened to rank.

    Kept out of semantic_object so example text never perturbs table retrieval. Replaced as
    build_index replaces the cards, above: whole, or not at all.
    """
    dim, rows = _example_rows(con, snapshot, embedder)
    with _one_transaction(con):
        _replace_examples(con, snapshot.source_id, dim, rows)
    return len(rows)


def build_indexes(con: duckdb.DuckDBPyConnection, snapshot: Snapshot, embedder: Embedder, *,
                  sole: bool = False) -> tuple[int, int]:
    """`build_index` and `build_example_index` as one build: (cards, examples), both replaced or neither, so a failure
    on the examples leaves no new cards beside the last build's. With `sole`, every other source's rows go in the same
    transaction: a federated index stands in for its members' own, whose bare object ids would collide in the full-text
    index."""
    if snapshot.examples:
        refuse_if_mismatched(con, "example", embedder.dim)  # before every card is embedded, not after
    card_dim, cards = _card_rows(con, snapshot, embedder)
    example_dim, examples = _example_rows(con, snapshot, embedder)
    with _one_transaction(con):
        _replace_cards(con, snapshot.source_id, card_dim, cards, sole=sole)
        _replace_examples(con, snapshot.source_id, example_dim, examples, sole=sole)
    return len(cards), len(examples)


def indexed_version(con: duckdb.DuckDBPyConnection, source_id: str) -> str | None:
    # No embedder here to size a column with, and none needed -- this only reads. Guessing a
    # width to stand the table up on would risk fixing it at the wrong size before build_index
    # ever runs with the real embedder, so a store that hasn't been built yet is just "nothing
    # indexed" rather than a table created on a guess.
    try:
        row = con.execute(
            "SELECT DISTINCT version FROM semantic_object WHERE source_id = ?", [source_id]
        ).fetchone()
    except duckdb.CatalogException:
        return None
    return row[0] if row else None

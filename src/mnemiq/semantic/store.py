from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext, suppress

import duckdb

from mnemiq.contract import Example, Snapshot
from mnemiq.llm.embeddings import Embedder
from mnemiq.semantic.cards import build_cards
from mnemiq.semantic.embedding_width import declared_width, refuse_if_mismatched
from mnemiq.sql.quoting import identifier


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


# Where a snapshot's examples are indexed: a correction apart from the rest, so that whatever reads the examples reads
# none, and a deployment that shows no correction ranks the examples it always did.
_EXAMPLE_TABLES = ("example", "correction")


def _example_ddl(table: str, dim: int) -> str:
    return f"""
CREATE TABLE IF NOT EXISTS {table} (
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
    """The statements inside commit together, or leave the store as it was: DuckDB rolls the full-text index back
    with the rows. Interrupted at any point, it leaves no transaction open on `con`.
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
    for table in _EXAMPLE_TABLES:
        with suppress(duckdb.CatalogException):  # nothing built yet for any source -- nothing to clear
            if sole:
                con.execute(f"DELETE FROM {table}")
            else:
                con.execute(f"DELETE FROM {table} WHERE source_id = ?", [source_id])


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


def _by_table(snapshot: Snapshot) -> dict[str, list[Example]]:
    """The snapshot's examples and corrections by the table each is indexed in, a table with none left out."""
    held = zip(_EXAMPLE_TABLES, (snapshot.examples, snapshot.corrections), strict=True)
    return {table: examples for table, examples in held if examples}


def _example_rows(con: duckdb.DuckDBPyConnection, snapshot: Snapshot, embedder: Embedder
                  ) -> tuple[int, dict[str, list[list]]]:
    """The embedding width and, by the table it goes in, a row for each of the snapshot's examples, its question
    embedded, as `_card_rows`."""
    rows = {}
    for table, examples in _by_table(snapshot).items():
        refuse_if_mismatched(con, table, embedder.dim)
        vectors = embedder.embed([e.question for e in examples])
        rows[table] = [[e.question, e.sql, json.dumps(e.tables), e.object_id, snapshot.source_id, v]
                       for e, v in zip(examples, vectors, strict=True)]
    return embedder.dim if rows else 0, rows


def _replace_cards(con: duckdb.DuckDBPyConnection, source_id: str, dim: int, rows: list[list], *, sole: bool = False) -> None:
    """`source_id`'s cards replaced by `rows`, and the full-text index rebuilt over what the table then holds; run inside
    `_one_transaction`. Other sources' cards are kept, unless it is to be the `sole` one."""
    if declared_width(con, "semantic_object") is not None:
        con.execute("DELETE FROM semantic_object WHERE ? OR source_id = ?", [sole, source_id])
    elif rows:
        con.execute(_ddl(dim))
    else:
        return  # nothing built yet for any source, and nothing to build
    if rows:
        con.executemany(
            "INSERT INTO semantic_object (object_id, source_id, version, card, embedding) "
            "VALUES (?, ?, ?, ?, ?)", rows)

    # FTS indexes a point-in-time copy of the table: build it *after* the rows land, and
    # overwrite the previous one. Its tables go first, one by one: `overwrite` drops their schema whole, which DuckDB
    # 1.5.4 cannot replay from its log once this process has checkpointed them, and a store killed before the next
    # checkpoint then refuses to open.
    for (table,) in con.execute(
            "SELECT table_name FROM duckdb_tables() WHERE schema_name = 'fts_main_semantic_object'").fetchall():
        con.execute(f"DROP TABLE fts_main_semantic_object.{identifier(table, 'duckdb')}")
    con.execute("PRAGMA create_fts_index('semantic_object', 'object_id', 'card', overwrite=1)")


def _replace_examples(con: duckdb.DuckDBPyConnection, source_id: str, dim: int, rows: dict[str, list[list]], *,
                      sole: bool = False) -> int:
    """`source_id`'s examples replaced by `rows`, and how many those are; run inside `_one_transaction`."""
    _clear_examples(con, source_id, sole=sole)
    for table, held in rows.items():
        if held:
            con.execute(_example_ddl(table, dim))
            con.executemany(f"INSERT INTO {table} (question, sql, tables, object_id, source_id, embedding) "
                            "VALUES (?, ?, ?, ?, ?, ?)", held)
    return sum(map(len, rows.values()))


def build_index(con: duckdb.DuckDBPyConnection, snapshot: Snapshot, embedder: Embedder) -> int:
    """Render, embed and index the snapshot's tables. One live index per source: this source's
    existing rows are cleared whenever a build succeeds, even when the new build is empty, so a
    stale card never outlives the build that was meant to refresh it -- at retrieval time a stale
    card is indistinguishable from a fresh one.

    A build that fails leaves the store as it was. Everything is embedded before anything is
    written, since the embedding endpoint is the likeliest thing to fail, and the rows and the
    full-text index are then replaced in one transaction: the last index keeps answering until the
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
        return _replace_examples(con, snapshot.source_id, dim, rows)


def build_indexes(con: duckdb.DuckDBPyConnection, snapshot: Snapshot, embedder: Embedder, *,
                  sole: bool = False, also: Callable[[], object] | None = None,
                  turn: AbstractContextManager | None = None) -> tuple[int, int]:
    """`build_index` and `build_example_index` as one build: (cards, examples), both replaced or neither, so a failure
    on the examples leaves no new cards beside the last build's. With `sole`, every other source's rows go in the same
    transaction: a federated index stands in for its members' own, whose bare object ids would collide in the full-text
    index. `also` writes to the store in it too, so a failure of either leaves neither. `turn` is entered once everything is
    embedded, however long that took, and left once it is all written."""
    for table in _by_table(snapshot):
        refuse_if_mismatched(con, table, embedder.dim)  # before every card is embedded, not after
    card_dim, cards = _card_rows(con, snapshot, embedder)
    example_dim, examples = _example_rows(con, snapshot, embedder)
    with turn or nullcontext(), _one_transaction(con):
        _replace_cards(con, snapshot.source_id, card_dim, cards, sole=sole)
        n_examples = _replace_examples(con, snapshot.source_id, example_dim, examples, sole=sole)
        if also is not None:
            also()
    return len(cards), n_examples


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

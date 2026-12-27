from __future__ import annotations

import functools
from collections.abc import Iterator
from contextlib import contextmanager

import duckdb

from mnemiq.duckdb_extensions import connect_duckdb, load_extension, statement_cursor

def _drop_vector_index(con: duckdb.DuckDBPyConnection) -> None:
    """Drop the vector index an older mnemiq kept over the cards, which nothing searched: a question is ranked against every
    card it may read. While a table holds an index whose extension is not loaded, DuckDB reads the table and then ends the
    whole database at its next checkpoint, so this comes before anything is written. Dropping it needs no extension."""
    if con.execute("SELECT 1 FROM duckdb_indexes() WHERE index_name = 'semantic_object_hnsw'").fetchone():
        con.execute("DROP INDEX semantic_object_hnsw")


def init_store(path: str, *, local_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Open the store with its `fts` extension. Every door in `mnemiq` and `scripts`
    passes `settings.local_only` -- a test holds them to it -- because the default installs by
    download, which MNEMIQ_LOCAL_ONLY forbids (M107)."""
    con = connect_duckdb(path, local_only=local_only)
    try:
        _drop_vector_index(con)
        load_extension(con, "fts", local_only=local_only)
        con.execute(
            "CREATE TABLE IF NOT EXISTS enrichment_version ("
            "  version TEXT PRIMARY KEY, source_id TEXT, created_at TIMESTAMP DEFAULT now())"
        )
    except BaseException:
        # Closed here, not left to whoever holds the failure: an open store stays locked against the process that
        # would repair it.
        con.close()
        raise
    return con


@contextmanager
def store_cursor(con: duckdb.DuckDBPyConnection) -> Iterator[duckdb.DuckDBPyConnection]:
    """A cursor of the store connection `con` for one call, closed after it (`statement_cursor`). Every read of the store
    a request makes runs on one, since the server answers requests on worker threads that share the store's connection.
    `init_store` sets nothing DuckDB keeps per connection, so the cursor reads the store as the connection does; anything
    it comes to set must be set here too."""
    with statement_cursor(con) as cursor:
        yield cursor


def on_a_store_cursor(read):
    """`read(con, ...)`, a read of the store, run on a store cursor of its own (`store_cursor`) in place of `con`."""
    @functools.wraps(read)
    def on_a_cursor(con, *args, **kwargs):
        with store_cursor(con) as cursor:
            return read(cursor, *args, **kwargs)
    return on_a_cursor

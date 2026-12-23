from __future__ import annotations

import functools
from collections.abc import Iterator
from contextlib import contextmanager

import duckdb

from mnemiq.duckdb_extensions import connect_duckdb, load_extension, statement_cursor

# The one setting of LOCAL scope the store sets on its connection, which DuckDB keeps per connection rather than for the
# database: with it on, an HNSW index can be built on a persistent database (`semantic.store.build_index`), and a
# connection without it drops such an index and cannot build it again. Measured on DuckDB 1.5.4, it is the only
# setting in which a serving store's connection and a bare cursor of it differ; the store sets no search path, and
# holds no temporary object, macro of a connection's own or prepared statement. `vss` defines it, so a connection
# without that extension has none to set.
_HNSW_PERSISTENCE = "hnsw_enable_experimental_persistence"


def _set_store_state(con: duckdb.DuckDBPyConnection) -> None:
    """Set the store's own connection state on `con`: the store's connection, or a cursor of it."""
    if con.execute("SELECT 1 FROM duckdb_settings() WHERE name = ?", [_HNSW_PERSISTENCE]).fetchone():
        con.execute(f"SET {_HNSW_PERSISTENCE} = true")


def init_store(path: str, *, local_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Open the store with its `vss` and `fts` extensions. Every door in `mnemiq` and `scripts`
    passes `settings.local_only` -- a test holds them to it -- because the default installs by
    download, which MNEMIQ_LOCAL_ONLY forbids (M107)."""
    con = connect_duckdb(path, local_only=local_only)
    try:
        load_extension(con, "vss", local_only=local_only)
        load_extension(con, "fts", local_only=local_only)
        _set_store_state(con)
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
    """A cursor of the store connection `con` for one call, set up as `init_store` sets up the connection, and closed
    after the call (`statement_cursor`). Every read of the store a request makes runs on one, since the server answers
    requests on worker threads that share the store's connection."""
    with statement_cursor(con) as cursor:
        _set_store_state(cursor)
        yield cursor


def on_a_store_cursor(read):
    """`read(con, ...)`, a read of the store, run on a store cursor of its own (`store_cursor`) in place of `con`."""
    @functools.wraps(read)
    def on_a_cursor(con, *args, **kwargs):
        with store_cursor(con) as cursor:
            return read(cursor, *args, **kwargs)
    return on_a_cursor

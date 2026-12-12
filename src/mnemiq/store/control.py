from __future__ import annotations

from typing import NamedTuple

import duckdb

from mnemiq.store.snapshot_store import current_version, has_snapshot


_CREATE = (
    "CREATE TABLE IF NOT EXISTS mnemiq_version "
    "(source_id TEXT PRIMARY KEY, version TEXT, updated_at TIMESTAMPTZ DEFAULT now())"
)
_UPSERT = (
    "INSERT INTO mnemiq_version (source_id, version) VALUES (%s, %s) "
    "ON CONFLICT (source_id) DO UPDATE SET version = EXCLUDED.version, updated_at = now()"
)


def publish_version(control_dsn: str, source_id: str, version: str) -> None:
    import psycopg

    with psycopg.connect(control_dsn, autocommit=True) as con:
        con.execute(_CREATE)
        con.execute(_UPSERT, (source_id, version))


class ControlUnavailable(RuntimeError):
    """The control database did not answer, so which snapshot is published cannot be read. Its message is fixed: a
    driver's error can name the host and the user, and none of it is the caller's to read. `reason` says which failure
    it was, by the driver error's class and SQLSTATE only, for whoever logs it (a refused request, the watcher once per
    outage) and, as a note, for the traceback of a boot or a command it stops."""

    def __init__(self, reason: str = "") -> None:
        super().__init__("the control database did not answer")
        self.reason = reason or "the control database did not answer"
        if reason:
            self.add_note(reason)


# How long the pointer read waits on its own side: to connect, and for a peer that goes silent. The database's own waits
# (a statement, a lock on the pointer's table) are bounded by the control role's statement_timeout and lock_timeout,
# which this read leaves as the operator set them.
CONTROL_TIMEOUT_S = 5


def _client_limits(control_dsn: str) -> dict:
    """The client's own bounds on the pointer read, as caps: the DSN's shorter connect_timeout or tcp_user_timeout (a
    multi-host DSN's failover depends on it) is kept, a longer or absent one is capped, and keepalive settings the DSN
    names are its own. Keepalives give up on a peer that stops answering while a reply is awaited, and tcp_user_timeout
    on data it never acknowledges."""
    from psycopg.conninfo import conninfo_to_dict

    given = conninfo_to_dict(control_dsn)

    def capped(name: str, cap: int) -> int:
        try:
            value = int(given[name])
        except (KeyError, TypeError, ValueError):
            return cap
        return min(value, cap) if value > 0 else cap

    limits = {"connect_timeout": capped("connect_timeout", CONTROL_TIMEOUT_S),
              "tcp_user_timeout": capped("tcp_user_timeout", CONTROL_TIMEOUT_S * 1000)}
    for name, value in (("keepalives", 1), ("keepalives_idle", 1), ("keepalives_interval", 1), ("keepalives_count", 3)):
        if name not in given:
            limits[name] = value
    return limits


def current_pointer(control_dsn: str, source_id: str) -> str | None:
    import psycopg

    try:
        with psycopg.connect(control_dsn, autocommit=True, **_client_limits(control_dsn)) as con:
            # Plain autocommit statements, no SET and no transaction: they work behind any pooler (PgBouncer's statement
            # pooling refuses a transaction, and its transaction pooling would hand a SET on to the next client), and
            # they keep whatever tighter limits the operator gave the control role.
            con.execute(_CREATE)
            row = con.execute(
                "SELECT version FROM mnemiq_version WHERE source_id = %s", (source_id,)
            ).fetchone()
            return row[0] if row else None
    except psycopg.Error as exc:
        # Which failure it was, for the operator (a permission revoked is not an outage): the driver error's class and
        # SQLSTATE only, never its text or the DSN, which can name the host, the user and more. Carried, not logged
        # here: a watcher polling every 2 s through an outage logs it once, and a refused request logs it as its own.
        raise ControlUnavailable(f"{type(exc).__name__} (SQLSTATE {getattr(exc, 'sqlstate', None) or 'none'})") from None


class Resolved(NamedTuple):
    """The version a replica serves for a source, and the version the shared pointer publishes for it: None with no
    control database or nothing published yet, and another version while this replica does not hold the published one."""

    version: str | None
    published: str | None


def resolve(con: duckdb.DuckDBPyConnection, control_dsn: str | None, source_id: str) -> Resolved:
    """The shared pointer's version if this replica holds it, else its own current one. One read of the pointer."""
    if control_dsn:
        ptr = current_pointer(control_dsn, source_id)
        if ptr is not None and has_snapshot(con, ptr):
            return Resolved(ptr, ptr)
        return Resolved(current_version(con, source_id), ptr)
    return Resolved(current_version(con, source_id), None)


def resolve_version(
    con: duckdb.DuckDBPyConnection, control_dsn: str | None, source_id: str
) -> str | None:
    """Shared pointer if set and locally available, else the local current version (`resolve`)."""
    return resolve(con, control_dsn, source_id).version

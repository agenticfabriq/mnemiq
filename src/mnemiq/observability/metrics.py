from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from mnemiq.contract import DeferralReason


@dataclass
class AnswerRecord:
    deferred: bool
    cached: bool
    total_ms: float
    mode: str | None
    # A source outage used to be recorded as a deferral, so `deferral_rate` -- the number the
    # product claim rests on -- went UP when the database went down (register M6).
    failed: bool = False
    reason_code: DeferralReason | str | None = None
    # The rows stood and their sentence failed. Not an error (the answer is the rows), and counted apart, so a prose
    # model that is down still shows here rather than reading as a clean run.
    prose_failed: bool = False


@dataclass
class Metrics:
    answers: int = 0
    deferrals: int = 0
    errors: int = 0  # was hardcoded 0, so a total outage reported as flawless abstention (M2)
    prose_failures: int = 0
    deferral_rate: float = 0.0
    cache_hit_rate: float = 0.0
    p50_ms: float = 0.0
    p95_ms: float = 0.0


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(q * len(ordered)))
    return ordered[idx]


def aggregate(records: list[AnswerRecord]) -> Metrics:
    if not records:
        return Metrics()
    n = len(records)
    deferrals = sum(1 for r in records if r.deferred and not r.failed)
    errors = sum(1 for r in records if r.failed)
    prose_failures = sum(1 for r in records if r.prose_failed)
    cached = sum(1 for r in records if r.cached)
    latencies = [r.total_ms for r in records]
    # Deferring is a decision; failing is not. The rate is over the requests we actually decided,
    # so an outage can no longer raise it (M6).
    decided = n - errors
    return Metrics(
        answers=n, deferrals=deferrals, errors=errors, prose_failures=prose_failures,
        deferral_rate=(deferrals / decided if decided else 0.0), cache_hit_rate=cached / n,
        p50_ms=_pct(latencies, 0.50), p95_ms=_pct(latencies, 0.95),
    )


class ObservabilitySink(Protocol):
    def record(self, source_id: str, rec: AnswerRecord) -> None: ...

    def recent(self, source_id: str, limit: int) -> list[AnswerRecord]: ...


class NullSink:
    def record(self, source_id: str, rec: AnswerRecord) -> None:
        return None

    def recent(self, source_id: str, limit: int) -> list[AnswerRecord]:
        return []


class PostgresSink:
    """Fail-soft answer log in the control Postgres.

    Reuses a single connection with lazy reconnect, matching PostgresCache.  The DDL
    (CREATE IF NOT EXISTS / ALTER ADD COLUMN IF NOT EXISTS) is idempotent and re-issued
    by ``_ensure`` on every call, same as PostgresCache -- the win is eliminating the
    TCP connect, TLS handshake and auth that the old per-call ``psycopg.connect`` paid
    on every answer.

    ``record()`` and ``recent()`` hold ``_lock`` for the duration of their query.  This
    serialises concurrent answers on the threaded server, which is a deliberate trade-off:
    the INSERT is small and the alternative is a connection per answer.
    """

    _CREATE = (
        "CREATE TABLE IF NOT EXISTS mnemiq_answer_log ("
        "source_id TEXT, deferred BOOLEAN, cached BOOLEAN, total_ms DOUBLE PRECISION, mode TEXT, "
        "failed BOOLEAN DEFAULT FALSE, reason_code TEXT, prose_failed BOOLEAN DEFAULT FALSE, "
        "created_at TIMESTAMPTZ DEFAULT now())"
    )
    # Existing deployments predate the two columns; without this their INSERT would fail and be
    # swallowed by the fail-soft handler below, i.e. observability would silently stop recording.
    _UPGRADE = (
        "ALTER TABLE mnemiq_answer_log "
        "ADD COLUMN IF NOT EXISTS failed BOOLEAN DEFAULT FALSE, "
        "ADD COLUMN IF NOT EXISTS reason_code TEXT, "
        "ADD COLUMN IF NOT EXISTS prose_failed BOOLEAN DEFAULT FALSE, "
        "ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ DEFAULT now()"
    )

    def __init__(self, dsn: str, connect=None) -> None:
        import threading

        if connect is None:
            import psycopg

            def connect():
                return psycopg.connect(dsn, autocommit=True)

        self._connect = connect
        self._con = None
        self._lock = threading.Lock()
        with self._lock:
            self._ensure()

    def close(self) -> None:
        """Closes its connection to the control database, if it has one; a later call opens another. A runtime whose
        build failed after constructing this closes it (`runtime.build_runtime`)."""
        with self._lock:
            self._drop()

    def _drop(self) -> None:
        """The connection closed and forgotten after a failure on it, so a later call opens another: closed, not left to
        finalization, which would hold its database session open until then."""
        con, self._con = self._con, None
        if con is not None:
            try:
                con.close()
            except Exception:
                pass  # a broken connection may not close cleanly; it is forgotten either way

    def _reconnect(self) -> None:
        try:
            self._con = self._connect()
        except Exception:
            self._con = None

    def _ensure(self) -> None:
        if self._con is None:
            self._reconnect()
        if self._con is None:
            return
        try:
            self._con.execute(self._CREATE)
            self._con.execute(self._UPGRADE)
        except Exception:
            self._drop()  # degrade; a later call retries

    def record(self, source_id: str, rec: AnswerRecord) -> None:
        with self._lock:
            self._ensure()
            if self._con is None:
                return  # fail-soft: observability never breaks a request
            try:
                self._con.execute(
                    "INSERT INTO mnemiq_answer_log "
                    "(source_id, deferred, cached, total_ms, mode, failed, reason_code, prose_failed) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                    (source_id, rec.deferred, rec.cached, rec.total_ms, rec.mode, rec.failed,
                     str(rec.reason_code) if rec.reason_code else None, rec.prose_failed),
                )
            except Exception:
                self._drop()  # drop; next call reconnects

    def recent(self, source_id: str, limit: int) -> list[AnswerRecord]:
        with self._lock:
            self._ensure()
            if self._con is None:
                return []
            try:
                rows = self._con.execute(
                    "SELECT deferred, cached, total_ms, mode, failed, reason_code, prose_failed "
                    "FROM mnemiq_answer_log WHERE source_id = %s "
                    "ORDER BY created_at DESC LIMIT %s",
                    (source_id, limit),
                ).fetchall()
                return [AnswerRecord(deferred=r[0], cached=r[1], total_ms=r[2], mode=r[3],
                                     failed=bool(r[4]), reason_code=r[5], prose_failed=bool(r[6]))
                        for r in rows]
            except Exception:
                self._drop()
                return []


"""A replica whose shared pointer names a snapshot it does not hold yet serves its own (`resolve_version`); the runtime
learns that it is behind (`pointer_ahead`), so the metric step stands down until the published row arrives."""

from __future__ import annotations

from mnemiq.contract import Snapshot
from mnemiq.store import control
from mnemiq.store.bootstrap import init_store
from mnemiq.store.snapshot_store import save_snapshot


def _store(tmp_path, *versions: str):
    con = init_store(str(tmp_path / "store.duckdb"))
    for version in versions:
        save_snapshot(con, Snapshot(version=version, source_id="src", created_at="2026-12-06T00:00:00Z"))
    return con


def test_a_pointer_to_a_snapshot_not_held_is_ahead(tmp_path, monkeypatch):
    con = _store(tmp_path, "v1")
    monkeypatch.setattr(control, "current_pointer", lambda dsn, source_id: "v2")
    assert control.pointer_ahead(con, "postgresql://control", "src") is True
    assert control.resolve_version(con, "postgresql://control", "src") == "v1"  # what it serves meanwhile


def test_a_pointer_to_a_held_snapshot_or_none_is_not(tmp_path, monkeypatch):
    con = _store(tmp_path, "v1", "v2")
    monkeypatch.setattr(control, "current_pointer", lambda dsn, source_id: "v2")
    assert control.pointer_ahead(con, "postgresql://control", "src") is False
    monkeypatch.setattr(control, "current_pointer", lambda dsn, source_id: None)
    assert control.pointer_ahead(con, "postgresql://control", "src") is False
    assert control.pointer_ahead(con, None, "src") is False

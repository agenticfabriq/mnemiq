"""The snapshot's version covers the values enrichment harvests into the value index.

A column with more than the coded-values limit of distinct values keeps them only in the value index, outside the
snapshot, so before this a value replaced at the source kept the version, and whatever is keyed by it read the old
values as current. Enrichment now reads the values first, puts their digest on the snapshot (`value_index_digest`),
computes the version with it, saves the snapshot, then writes the rows it digested.

`mnemiq enrich` end to end, as `test_enrich_add_cli` runs it: a SQLite source, the model's descriptions stubbed out."""

from __future__ import annotations

import json
import sqlite3

import pytest

from mnemiq.adapters.sqlite import SQLiteAdapter
from mnemiq.cli import _cmd_enrich
from mnemiq.config import Settings
from mnemiq.contract import Snapshot
from mnemiq.enrichment.pipeline import VERSION_SCHEME, content_version
from mnemiq.semantic.values import value_index_digest
from mnemiq.store.bootstrap import init_store
from mnemiq.store.snapshot_store import current_version, load_snapshot

CITIES = [f"city-{i:02d}" for i in range(30)]  # more than the coded-values limit: kept in the value index alone


@pytest.fixture
def depot(tmp_path, monkeypatch):
    return make_depot(tmp_path, monkeypatch)


def make_depot(tmp_path, monkeypatch):
    """The SQLite depot as a source of `mnemiq enrich`, the model's descriptions stubbed out: its path and settings."""
    path = tmp_path / "depot.sqlite"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE depot (id INTEGER PRIMARY KEY, city TEXT NOT NULL)")
    con.executemany("INSERT INTO depot VALUES (?, ?)", list(enumerate(CITIES)))
    con.commit()
    con.close()
    monkeypatch.setattr("mnemiq.adapters.resolve._adapter_for", lambda *a, **k: SQLiteAdapter(str(path)))
    monkeypatch.setattr("mnemiq.enrichment.semantic.enrich_semantic", lambda snap, enricher, **kwargs: snap)
    manifest = tmp_path / "sources.json"
    manifest.write_text(json.dumps([{"id": "depot", "kind": "sqlite", "target": str(path), "catalog": "depot",
                                     "schema": "main"}]))
    settings = Settings(sources_path=str(manifest), store_path=str(tmp_path / "store.duckdb"),
                        llm_base_url="http://127.0.0.1:9/v1", llm_api_key="x", llm_model="m",
                        enrich_examples=False, enrich_facts=False)
    return path, settings


def _latest(settings: Settings) -> tuple[Snapshot, list[tuple]]:
    con = init_store(settings.store_path)
    try:
        snap = load_snapshot(con, current_version(con, "depot"))
        rows = con.execute("SELECT object_id, column_name, value_text FROM value_index WHERE source_id = 'depot'"
                           ).fetchall()
        return snap, rows
    finally:
        con.close()


def _replace(path, old: str, new: str) -> None:
    con = sqlite3.connect(path)
    con.execute("UPDATE depot SET city = ? WHERE city = ?", (new, old))
    con.commit()
    con.close()


def test_a_value_replaced_at_the_source_moves_the_version(depot):
    """Every count the profile reads stays the same: only the value index sees the change."""
    path, settings = depot
    assert _cmd_enrich(settings) == 0
    before, _ = _latest(settings)
    _replace(path, "city-03", "city-99")
    assert _cmd_enrich(settings) == 0
    after, rows = _latest(settings)
    assert ("depot", "city", "city-99") in rows
    assert after.version != before.version


def test_the_same_values_keep_the_version(depot):
    _path, settings = depot
    assert _cmd_enrich(settings) == 0
    first, _ = _latest(settings)
    assert _cmd_enrich(settings) == 0
    assert _latest(settings)[0].version == first.version


def test_the_snapshot_is_keyed_with_the_digest_of_the_rows_it_wrote_before_it_was_saved(depot):
    _path, settings = depot
    assert _cmd_enrich(settings) == 0
    snap, rows = _latest(settings)
    assert snap.value_index_digest == value_index_digest(rows)
    assert snap.version == content_version(snap)
    assert snap.version_scheme == VERSION_SCHEME


def test_the_digest_does_not_depend_on_the_order_the_values_came_in():
    rows = [("depot", "city", c) for c in CITIES]
    assert value_index_digest(rows) == value_index_digest(list(reversed(rows)))
    assert value_index_digest(rows) != value_index_digest([*rows[:-1], ("depot", "city", "city-99")])


def test_a_snapshot_without_a_digest_keeps_its_version():
    """Enriched before this change: nothing it was keyed by moves."""
    snap = Snapshot(version="v1", source_id="depot", created_at="2026-12-12T00:00:00Z")
    assert content_version(snap) == content_version(snap.model_copy(update={"value_index_digest": None}))
    assert content_version(snap) != content_version(snap.model_copy(update={"value_index_digest": "a1b2c3"}))


def test_a_snapshot_and_its_values_are_saved_together_or_not_at_all(depot, monkeypatch):
    """Enrichment stopping between the two leaves the store as it was: never a snapshot keyed by values the index does
    not hold."""
    import mnemiq.semantic.values as values_module

    path, settings = depot
    assert _cmd_enrich(settings) == 0
    before, rows_before = _latest(settings)
    _replace(path, "city-03", "city-99")

    def failing(con, source_id, rows, generation=None):
        con.execute("DELETE FROM value_index WHERE source_id = ?", [source_id])
        raise RuntimeError("the store stopped while the values were written")

    monkeypatch.setattr(values_module, "write_value_index", failing)
    with pytest.raises(RuntimeError):
        _cmd_enrich(settings)
    after, rows_after = _latest(settings)
    assert after.version == before.version and sorted(rows_after) == sorted(rows_before)


def test_an_attempted_harvest_that_found_nothing_is_keyed_as_such(depot, monkeypatch):
    """Every qualifying read timed out, say: the index is empty, and the version must not match one keyed before the
    digest, whose index held values."""
    import mnemiq.semantic.values as values_module

    _path, settings = depot
    monkeypatch.setattr(values_module, "harvest_values", lambda adapter, snapshot, max_distinct=200: [])
    assert _cmd_enrich(settings) == 0
    snap, rows = _latest(settings)
    assert rows == [] and snap.value_index_digest == value_index_digest([]) is not None
    assert snap.version != content_version(snap.model_copy(update={"value_index_digest": None}))


def test_a_harvest_cut_by_the_time_limit_is_recorded_on_the_snapshot(depot, monkeypatch):
    """The value index's reads come after the profile's; a cut there is the snapshot's record too."""
    from mnemiq.adapters.base import QueryTimedOut

    _path, settings = depot
    settings = settings.model_copy(update={"enrich_statement_timeout_s": 5.0})
    execute = SQLiteAdapter.execute

    def cut_distinct(self, sql, timeout_s=None):
        if sql.lstrip().upper().startswith("SELECT DISTINCT"):
            raise QueryTimedOut("the value read ran out of time")
        return execute(self, sql, timeout_s)

    monkeypatch.setattr(SQLiteAdapter, "execute", cut_distinct)
    assert _cmd_enrich(settings) == 0
    snap, rows = _latest(settings)
    assert rows == []
    assert any(job.id == "enrich:time-limit" for job in snap.jobs)


def test_direct_mode_reads_the_values_of_the_source_it_serves(tmp_path):
    """Two sources enriched into one store, the same table and column in each: a runtime serving one reads its own."""
    import duckdb

    from mnemiq.assembly import build_components
    from mnemiq.semantic.values import write_value_index
    from tests.test_assembly import _settings

    con = duckdb.connect(str(tmp_path / "store.duckdb"))
    write_value_index(con, "depot", [("depot", "city", "Lisbon")])
    write_value_index(con, "other", [("depot", "city", "Oslo")])
    values = build_components(_settings(), type("A", (), {"dialect": "duckdb"})(), con, source_id="depot").values
    assert values.values("depot", "city") == ["Lisbon"]


def test_a_built_runtime_reads_its_own_sources_values(tmp_path):
    """The runtime hands its agents the served source's values, not every source's in the store."""
    from mnemiq.runtime import build_runtime
    from mnemiq.semantic.values import ValueIndex
    from tests.test_definition_codes import _boot

    settings = _boot(tmp_path, [])
    con = ValueIndex(__import__("duckdb").connect(settings.store_path))._con
    con.execute("INSERT INTO value_index (source_id, object_id, column_name, value_text) VALUES ('other', 'orders', 'PLANT_CODE', 'ZZ11')")
    con.close()
    rt = build_runtime(settings)
    assert rt.agent.values.values("orders", "PLANT_CODE") == ["XY98"]

"""In direct mode with a control database, every door reads the snapshot the shared pointer publishes.

`ask` and `search` reload before they read; the schema, the opening screen (`scope`) and the governed write did not,
so a replica answering only those kept serving the snapshot it loaded last: a starter a newer snapshot withdrew stayed
on the opening screen, and a write was decided against the old snapshot's views and column types. Each now reads the
snapshot its reload resolves (`Runtime._reloaded`). Without a control database nothing swaps, and nothing changes."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

import mnemiq.store.control as control
from mnemiq.authz.grants import GrantSet
from mnemiq.contract import IdentityContext
from mnemiq.contract.semantic import Example
from mnemiq.enrichment.pipeline import content_version

STARTER = "How many claims were withdrawn last year?"
REAL_POINTER = control.current_pointer  # the pointer read itself, before any test replaces it
WHO = IdentityContext(tenant_id="t", principal_id="reader", roles=["reader"])


class _ReadsClaims:
    def grants_for(self, identity):
        return GrantSet(frozenset({"claim"}))


def _pointer(monkeypatch, version):
    monkeypatch.setattr(control, "current_pointer", lambda dsn, source_id: version)


def _keyed(snap):
    return snap.model_copy(update={"version": content_version(snap)})


@pytest.fixture
def published(tmp_path: Path, monkeypatch):
    """A direct-mode runtime over a store whose published snapshot offers one starter, and a newer snapshot that
    withdraws it, saved in the store but not yet published."""
    from mnemiq.adapters.duckdb import DuckDBAdapter
    from mnemiq.agent.loop import AgentAnswer
    from mnemiq.config import Settings
    from mnemiq.enrichment.pipeline import enrich_structural
    from mnemiq.llm.embeddings import FakeEmbedder
    from mnemiq.runtime import Runtime, load_current_snapshot
    from mnemiq.semantic.ontology_index import OntologyIndex
    from mnemiq.semantic.store import build_index
    from mnemiq.store.bootstrap import init_store
    from mnemiq.store.snapshot_store import save_snapshot

    path = tmp_path / "claims.duckdb"
    con = duckdb.connect(str(path))
    con.execute("CREATE TABLE claim (id INTEGER, status VARCHAR, filed_on DATE)")
    con.execute("INSERT INTO claim VALUES (1, 'withdrawn', DATE '2025-03-01'), (2, 'open', DATE '2025-04-01')")
    con.close()
    adapter = DuckDBAdapter.duckdb(str(path))
    example = Example(question=STARTER, sql="SELECT count(*) FROM claim WHERE status = 'withdrawn'",
                      tables=["claim"], object_id="claim")
    first = _keyed(enrich_structural(adapter, "claims").model_copy(update={"examples": [example]}))
    newer = _keyed(first.model_copy(update={"examples": []}))
    assert newer.version != first.version
    store = init_store(str(tmp_path / "store.duckdb"))
    embedder = FakeEmbedder()
    build_index(store, first, embedder)
    save_snapshot(store, first)
    save_snapshot(store, newer)
    _pointer(monkeypatch, first.version)
    settings = Settings(llm_base_url=None, llm_api_key=None, llm_model=None, acme_data_dir=None,
                        pg_dsn="postgresql://unused", source_id="claims", store_path=str(tmp_path / "store.duckdb"),
                        control_dsn="postgresql://pointer-unused")
    served, versions = load_current_snapshot(settings, store)

    class _Agent:
        def decline_if_too_long(self, question):
            return None

        def answer(self, packet, snapshot, grants, identity, emit=None):
            return AgentAnswer(answer="A")

    rt = Runtime(con=store, snapshot=served, adapter=adapter, agent=_Agent(), embedder=embedder,
                 authz=_ReadsClaims(), settings=settings, ontology=OntologyIndex(store), loaded_versions=versions)
    return rt, first, newer


def test_the_opening_screen_stops_offering_a_starter_a_published_snapshot_withdrew(published, monkeypatch):
    rt, first, newer = published
    assert STARTER in rt.scope(WHO)["starters"]  # published, and offered
    _pointer(monkeypatch, newer.version)
    assert STARTER not in rt.scope(WHO)["starters"]
    assert rt.snapshot.version == newer.version


def test_a_schema_request_reads_the_published_snapshot(published, monkeypatch):
    rt, first, newer = published
    _pointer(monkeypatch, newer.version)
    rt.schema(WHO)
    assert rt.snapshot.version == newer.version


def test_a_write_is_decided_against_the_published_snapshot(published, monkeypatch):
    rt, first, newer = published
    rt.settings = rt.settings.model_copy(update={"write_enabled": True})  # off, a write is refused before any read
    _pointer(monkeypatch, newer.version)
    rt.write("UPDATE claim SET status = 'open' WHERE id = 1", WHO)  # refused or not, it reads the snapshot first
    assert rt.snapshot.version == newer.version


def test_without_a_control_database_every_door_reads_the_runtime_s_snapshot(published, monkeypatch):
    rt, first, newer = published
    rt.settings = rt.settings.model_copy(update={"control_dsn": None})
    _pointer(monkeypatch, newer.version)
    assert STARTER in rt.scope(WHO)["starters"]
    rt.schema(WHO)
    rt.write("UPDATE claim SET status = 'open' WHERE id = 1", WHO)
    assert rt.snapshot.version == first.version


# The control database not answering: these doors now read it, so its outage must read as one, never as no access.


def test_a_control_outage_is_a_503_on_ask_and_schema_never_an_empty_schema():
    from fastapi.testclient import TestClient

    from mnemiq.runtime import SnapshotUnavailable
    from mnemiq.server.app import build_app

    class _Down:
        def ask(self, *args, **kwargs):
            raise SnapshotUnavailable()

        def scope(self, identity):
            raise SnapshotUnavailable()

    client = TestClient(build_app(_Down(), WHO))
    for response in (client.get("/v1/schema"), client.post("/v1/ask", json={"question": "q"})):
        assert response.status_code == 503
        assert response.json()["detail"] == SnapshotUnavailable.MESSAGE


def test_a_control_outage_refuses_a_write_before_it_is_sent_and_the_schema_says_so(published, monkeypatch):
    import psycopg

    from mnemiq.runtime import SnapshotUnavailable

    rt, first, newer = published
    rt.settings = rt.settings.model_copy(update={"write_enabled": True})
    monkeypatch.setattr(control, "current_pointer", REAL_POINTER)

    def down(*args, **kwargs):
        raise psycopg.OperationalError("connection to the control database failed")

    monkeypatch.setattr(psycopg, "connect", down)
    result = rt.write("UPDATE claim SET status = 'open' WHERE id = 1", WHO)
    assert result.approved is False and result.refusal == SnapshotUnavailable.MESSAGE
    with pytest.raises(SnapshotUnavailable) as raised:
        rt.scope(WHO)
    assert "connection" not in str(raised.value)  # a fixed sentence: nothing of the driver's error reaches the caller


def test_a_deployment_with_writes_off_refuses_before_reading_the_pointer(published, monkeypatch):
    rt, first, newer = published
    assert not rt.settings.write_enabled
    reads = []
    monkeypatch.setattr(control, "current_pointer", lambda dsn, source_id: reads.append(source_id) or newer.version)
    result = rt.write("UPDATE claim SET status = 'open' WHERE id = 1", WHO)
    assert result.approved is False and "disabled" in (result.refusal or "").lower()
    assert reads == []


# Codex's second and third reviews: the sources a reload reads, the order of the snapshot and the grants, a snapshot
# gone, and a stalled pointer.


def test_a_running_server_keeps_the_sources_it_started_with(tmp_path, monkeypatch):
    """The adapter that answers and writes is built once, from the manifest as it was at startup, so every reload
    reads that same list: a manifest edited under a running server (catalogs swapped, a source added with no
    snapshot yet) changes nothing until a restart, which builds a new adapter from it."""
    import json

    from mnemiq.runtime import build_runtime, load_current_snapshot
    from tests.test_definition_codes import _boot

    settings = _boot(tmp_path, [])
    rt = build_runtime(settings)
    started = [(s.id, s.catalog, s.target) for s in rt.settings.source_specs()]
    manifest = json.loads(open(settings.sources_path).read())
    manifest[0]["catalog"] = "elsewhere"
    manifest.append({"id": "added", "kind": "duckdb", "target": str(tmp_path / "added.duckdb"), "catalog": "added",
                     "schema": "main"})
    with open(settings.sources_path, "w") as fh:
        json.dump(manifest, fh)
    assert [(s.id, s.catalog, s.target) for s in rt.settings.source_specs()] == started
    assert [(s.id, s.catalog) for s in rt.settings.model_copy(update={"control_dsn": "x"}).source_specs()] == \
        [(i, c) for i, c, _ in started]  # a copy made later, as a profile or a test makes one, keeps them
    load_current_snapshot(rt.settings, rt.con)  # no source the server did not start with is resolved
    assert [s.id for s in settings.source_specs()] == ["only", "added"]  # the file itself did change


def test_a_snapshot_gone_from_the_store_refuses_a_write_and_is_a_503(published, monkeypatch):
    from fastapi.testclient import TestClient

    import mnemiq.runtime as runtime_module
    from mnemiq.runtime import SnapshotMissing, SnapshotUnavailable
    from mnemiq.server.app import build_app

    rt, first, newer = published
    rt.settings = rt.settings.model_copy(update={"write_enabled": True})

    def gone(settings, con):
        raise SnapshotMissing(f"no snapshot for source 'claims' in {settings.store_path!r}")

    monkeypatch.setattr(runtime_module, "load_current_snapshot", gone)
    result = rt.write("UPDATE claim SET status = 'open' WHERE id = 1", WHO)
    assert result.approved is False and result.refusal == SnapshotUnavailable.MESSAGE  # never the store's path

    class _Gone:
        def scope(self, identity):
            raise SnapshotMissing("no snapshot for source 'claims' in '/srv/store.duckdb'")

    response = TestClient(build_app(_Gone(), WHO)).get("/v1/schema")
    assert response.status_code == 503 and "/srv" not in response.text


def test_the_snapshot_is_resolved_before_the_grants(published, monkeypatch):
    """A request pairs grants and a snapshot that existed together: an operator revokes, then publishes, so the
    snapshot is read first and the grants after it, never grants from before a revocation with a snapshot from after."""
    import mnemiq.runtime as runtime_module

    rt, first, newer = published
    rt.settings = rt.settings.model_copy(update={"write_enabled": True})
    order = []
    load = runtime_module.load_current_snapshot
    monkeypatch.setattr(runtime_module, "load_current_snapshot",
                        lambda settings, con: order.append("snapshot") or load(settings, con))

    class _Recorded(_ReadsClaims):
        def grants_for(self, identity):
            order.append("grants")
            return super().grants_for(identity)

    rt.authz = _Recorded()
    rt.scope(WHO)
    assert order == ["snapshot", "grants"]
    order.clear()
    rt.write("UPDATE claim SET status = 'open' WHERE id = 1", WHO)
    assert order[:2] == ["snapshot", "grants"]


def test_the_pointer_read_bounds_its_own_waits_and_leaves_the_role_s_alone(monkeypatch):
    """The client bounds what it waits for itself: the connection (connect_timeout) and a peer gone silent (TCP
    keepalives and tcp_user_timeout). It sends no SET and opens no transaction: plain autocommit statements work behind
    any pooler (PgBouncer's statement pooling refuses a transaction), and the control role's own statement and lock
    timeouts, which an operator may set tighter, are the ones that bound the database's waits."""
    import psycopg

    executed, opened = [], {}

    class _Cursor:
        def fetchone(self):
            return ("v1",)

    class _Con:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def transaction(self):
            raise AssertionError("the pointer read opens no transaction")

        def execute(self, sql, params=None):
            executed.append(sql)
            return _Cursor()

    def connect(dsn, **kwargs):
        opened.update(kwargs)
        return _Con()

    monkeypatch.setattr(psycopg, "connect", connect)
    assert REAL_POINTER("postgresql://control-unused", "claims") == "v1"
    assert opened.get("autocommit") is True and opened.get("connect_timeout") == control.CONTROL_TIMEOUT_S
    assert opened.get("tcp_user_timeout") == control.CONTROL_TIMEOUT_S * 1000
    assert opened.get("keepalives") == 1 and opened.get("keepalives_idle") and opened.get("keepalives_count")
    assert not [sql for sql in executed if sql.lstrip().upper().startswith("SET")]
    assert any(sql.startswith("SELECT") for sql in executed)


def test_a_snapshot_deleted_between_the_check_and_the_load_is_a_missing_snapshot(published, monkeypatch):
    """`resolve` sees the row, and another writer deletes it before `load_snapshot` reads it: that is a snapshot gone
    from the store, refused as one, never a raw KeyError through the doors."""
    import mnemiq.runtime as runtime_module
    from mnemiq.runtime import SnapshotMissing, SnapshotUnavailable

    rt, first, newer = published
    rt.settings = rt.settings.model_copy(update={"write_enabled": True})
    _pointer(monkeypatch, newer.version)

    def deleted(con, version):
        raise KeyError(f"no snapshot with version {version}")

    monkeypatch.setattr(runtime_module, "load_snapshot", deleted)
    result = rt.write("UPDATE claim SET status = 'open' WHERE id = 1", WHO)
    assert result.approved is False and result.refusal == SnapshotUnavailable.MESSAGE
    with pytest.raises(SnapshotMissing):
        rt.scope(WHO)


def test_a_stored_snapshot_that_will_not_parse_is_refused_and_a_503(published, monkeypatch, caplog):
    """A published row this engine cannot read (an incompatible document) is no snapshot to serve: a refused write and
    a 503, its version and the failing fields in the server's log, never a raw ValidationError through the doors."""
    import logging

    import mnemiq.runtime as runtime_module
    from mnemiq.contract import Snapshot
    from mnemiq.runtime import SnapshotUnavailable

    rt, first, newer = published
    rt.settings = rt.settings.model_copy(update={"write_enabled": True})
    _pointer(monkeypatch, newer.version)

    def unreadable(con, version):
        return Snapshot.model_validate_json('{"version": "%s", "source_id": "claims", "created_at": "t", "columns": null}'
                                            % version)

    monkeypatch.setattr(runtime_module, "load_snapshot", unreadable)
    with caplog.at_level(logging.WARNING, logger="mnemiq.runtime"):
        result = rt.write("UPDATE claim SET status = 'open' WHERE id = 1", WHO)
        with pytest.raises(SnapshotUnavailable):
            rt.scope(WHO)
    assert result.approved is False and result.refusal == SnapshotUnavailable.MESSAGE
    assert any(newer.version in r.getMessage() and "columns" in r.getMessage() for r in caplog.records)


def test_a_control_database_error_is_told_by_its_class_and_sqlstate_never_its_text(published, monkeypatch, caplog):
    """The caller gets one fixed sentence; the operator learns which failure it was (a permission revoked is not an
    outage), by the driver error's class and SQLSTATE, with neither the DSN nor the driver's own text: in the log of the
    request it refuses, and in the traceback of a boot or a command it stops."""
    import logging
    import traceback

    import psycopg
    from psycopg import errors

    from mnemiq.runtime import SnapshotUnavailable

    secret = "postgresql://secret_role:hunter2@control.example/db"

    def refused(dsn, **kwargs):
        raise errors.InsufficientPrivilege("permission denied for table mnemiq_version, user secret_role")

    rt, first, newer = published
    rt.settings = rt.settings.model_copy(update={"control_dsn": secret})
    monkeypatch.setattr(control, "current_pointer", REAL_POINTER)
    monkeypatch.setattr(psycopg, "connect", refused)
    with caplog.at_level(logging.WARNING, logger="mnemiq"), pytest.raises(SnapshotUnavailable) as told:
        rt.scope(WHO)
    said = " ".join(r.getMessage() for r in caplog.records)
    assert "InsufficientPrivilege" in said and "42501" in said and "this request" in said
    with pytest.raises(control.ControlUnavailable) as raw:
        REAL_POINTER(secret, "claims")
    shown = "".join(traceback.format_exception(raw.value))
    assert "InsufficientPrivilege" in shown and "42501" in shown
    for text in (said, str(told.value), shown):
        assert "hunter2" not in text and "secret_role" not in text and "control.example" not in text


def test_a_snapshot_this_engine_cannot_read_names_its_fields_in_a_boot_traceback(published, monkeypatch):
    """At boot no request logs it: the traceback carries the schema path, never a data key."""
    import json
    import traceback

    import mnemiq.runtime as runtime_module
    from mnemiq.contract import Snapshot

    rt, first, newer = published
    _pointer(monkeypatch, newer.version)
    doc = json.loads(newer.model_dump_json(by_alias=True))
    doc["columns"][0]["unique_within"] = {"SENTINEL-PARTITION-7781": None}
    monkeypatch.setattr(runtime_module, "load_snapshot", lambda con, version: Snapshot.model_validate(doc))
    with pytest.raises(runtime_module.SnapshotUnavailable) as raised:
        runtime_module.load_current_snapshot(rt.settings, rt.con)
    shown = "".join(traceback.format_exception(raised.value))
    assert "columns.unique_within" in shown and "SENTINEL-PARTITION-7781" not in shown


def test_a_local_store_that_fails_to_read_is_refused_and_a_503(published, monkeypatch):
    """The store itself failing at the reload (a broken table, memory exhausted) is no snapshot to serve, as the control
    database not answering is: a refused write and a 503, never a raw DuckDB error through the doors."""
    import duckdb as duckdb_module

    import mnemiq.runtime as runtime_module
    from mnemiq.runtime import SnapshotUnavailable

    rt, first, newer = published
    rt.settings = rt.settings.model_copy(update={"write_enabled": True})

    def broken(settings, con):
        raise duckdb_module.BinderException('Referenced column "doc" not found')

    monkeypatch.setattr(runtime_module, "load_current_snapshot", broken)
    result = rt.write("UPDATE claim SET status = 'open' WHERE id = 1", WHO)
    assert result.approved is False and result.refusal == SnapshotUnavailable.MESSAGE
    with pytest.raises(SnapshotUnavailable):
        rt.scope(WHO)


def test_an_unreadable_snapshot_is_logged_by_its_schema_path_never_a_data_key(published, monkeypatch, caplog):
    """`unique_within` is keyed by observed values; a failing entry's location carries its key, which is data. The log
    names the schema's own path (`columns.unique_within`) and stops before any key taken from the source."""
    import json
    import logging

    import mnemiq.runtime as runtime_module
    from mnemiq.contract import Snapshot

    rt, first, newer = published
    _pointer(monkeypatch, newer.version)
    doc = json.loads(newer.model_dump_json(by_alias=True))
    doc["columns"][0]["unique_within"] = {"SENTINEL-PARTITION-7781": None}
    monkeypatch.setattr(runtime_module, "load_snapshot", lambda con, version: Snapshot.model_validate(doc))
    with caplog.at_level(logging.WARNING, logger="mnemiq.runtime"), pytest.raises(Exception):
        rt.scope(WHO)
    said = " ".join(r.getMessage() for r in caplog.records)
    assert "columns.unique_within" in said and "SENTINEL-PARTITION-7781" not in said


def test_a_runtime_built_from_a_copy_naming_other_sources_reads_its_own(tmp_path):
    """The pin belongs to the sources it was read for: a copy of a running server's settings that names another manifest
    (or source id, or connection string) builds a runtime on that manifest, while the first keeps its own."""
    from mnemiq.runtime import build_runtime
    from tests.test_definition_codes import _boot

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    settings_a, settings_b = _boot(tmp_path / "a", []), _boot(tmp_path / "b", [])
    a = build_runtime(settings_a)
    b = build_runtime(a.settings.model_copy(update={"sources_path": settings_b.sources_path,
                                                    "store_path": settings_b.store_path,
                                                    "authz_path": settings_b.authz_path}))
    assert [s.target for s in a.settings.source_specs()] == [s.target for s in settings_a.source_specs()]
    assert [s.target for s in b.settings.source_specs()] == [s.target for s in settings_b.source_specs()]
    assert a.settings.source_specs()[0].target != b.settings.source_specs()[0].target


def test_a_manifest_s_pin_is_keyed_by_the_manifest_alone(tmp_path):
    """With a manifest, the manifest names the sources, so only another manifest path reads another list: a copy that
    changes a setting the manifest ignores (the legacy connection string, the legacy source id) keeps the pin, even
    when the file has been edited since."""
    import json

    from mnemiq.config import Settings

    manifest = tmp_path / "sources.json"
    manifest.write_text(json.dumps([{"id": "one", "kind": "duckdb", "target": "one.duckdb", "catalog": "one",
                                     "schema": "main"}]))
    settings = Settings(llm_base_url=None, llm_api_key=None, llm_model=None, acme_data_dir=None,
                        pg_dsn="postgresql://a", sources_path=str(manifest))
    pinned = settings.pin_sources()
    manifest.write_text(json.dumps([{"id": "two", "kind": "duckdb", "target": "two.duckdb", "catalog": "two",
                                     "schema": "main"}]))
    for update in ({"pg_dsn": "postgresql://b"}, {"source_id": "elsewhere"}):
        assert [s.id for s in pinned.model_copy(update=update).source_specs()] == ["one"]


def test_the_pointer_read_s_limits_are_caps_that_keep_a_dsn_s_shorter_settings(monkeypatch):
    """5 s is a ceiling, never a floor: a control DSN's shorter connect_timeout or tcp_user_timeout (a multi-host DSN's
    failover depends on it) and its own keepalive settings are kept."""
    import psycopg

    opened = {}

    class _Con:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def execute(self, sql, params=None):
            class _Cursor:
                def fetchone(self):
                    return ("v1",)
            return _Cursor()

    def connect(dsn, **kwargs):
        opened.clear()
        opened.update(kwargs)
        return _Con()

    monkeypatch.setattr(psycopg, "connect", connect)
    REAL_POINTER("host=a,b dbname=control connect_timeout=2 tcp_user_timeout=1500 keepalives_idle=7", "claims")
    assert opened["connect_timeout"] == 2 and opened["tcp_user_timeout"] == 1500
    assert "keepalives_idle" not in opened  # the DSN's own value stands
    REAL_POINTER("host=a dbname=control connect_timeout=30", "claims")
    assert opened["connect_timeout"] == control.CONTROL_TIMEOUT_S

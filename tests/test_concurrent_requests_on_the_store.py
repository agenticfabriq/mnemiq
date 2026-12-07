"""Each read of the store a request makes runs on a cursor of its own.

The server answers requests on worker threads that share the store's one DuckDB connection, the one `init_store` opens.
DuckDB documents a connection as used by one thread at a time, and a cursor as the way for several threads to use one
database, so each read of the store a request makes -- retrieval's lexical, semantic and example reads, the value and
ontology indexes, the schema's cards, the snapshot a reload reads -- opens a store cursor (`store_cursor`), set up as
`init_store` sets up the connection, and closes it after the read. Reads run side by side, and a statement in flight
on the connection holds none of them up.
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pytest

from mnemiq.adapters.duckdb import DuckDBAdapter
from mnemiq.authz.grants import GrantSet
from mnemiq.contract import IdentityContext
from mnemiq.llm.embeddings import FakeEmbedder
from tests.concurrency import Held, answered_while_busy, hammer, needs_fifo

PARTS = 8
ROWS_EACH = 40
QUESTION = "which notes and claims are in my part?"


def _rows(part: int) -> list[tuple]:
    """Part `part`'s claims in id order; each label names its part and position."""
    return [(part * ROWS_EACH + k, f"part{part}", f"label-{part}-{k}") for k in range(ROWS_EACH)]


def _who(part: int) -> IdentityContext:
    return IdentityContext(tenant_id="t", principal_id=f"part{part}", roles=["reader"])


class _OnePart:
    """Each identity reads its own part's notes table, and the claims of its own part."""

    def grants_for(self, identity):
        part = identity.principal_id.removeprefix("part")
        return GrantSet(frozenset({"claim", f"notes_{part}"}), row_filters={"claim": f"part = 'part{part}'"})


class _OwnTableOnly:
    """Each identity reads its own part's notes table and nothing else."""

    def grants_for(self, identity):
        return GrantSet(frozenset({f"notes_{identity.principal_id.removeprefix('part')}"}))


@pytest.fixture
def served(tmp_path: Path):
    """A source of claims and one notes table per part, enriched, with a store built as `mnemiq build` builds one:
    the card index, the value index and the snapshot."""
    from mnemiq.enrichment.pipeline import enrich_structural
    from mnemiq.semantic.store import build_index
    from mnemiq.semantic.values import build_value_index
    from mnemiq.store.bootstrap import init_store
    from mnemiq.store.snapshot_store import save_snapshot

    path = tmp_path / "parts.duckdb"
    con = duckdb.connect(str(path))
    con.execute("CREATE TABLE claim (id INTEGER, part VARCHAR, label VARCHAR)")
    con.executemany("INSERT INTO claim VALUES (?, ?, ?)", [r for p in range(PARTS) for r in _rows(p)])
    for part in range(PARTS):
        con.execute(f"CREATE TABLE notes_{part} (id INTEGER, note VARCHAR, claim_id INTEGER)")
        con.execute(f"INSERT INTO notes_{part} VALUES (1, 'note of part {part}', {part * ROWS_EACH})")
    con.close()
    adapter = DuckDBAdapter.duckdb(str(path))
    snapshot = enrich_structural(adapter, "parts")
    store = init_store(str(tmp_path / "store.duckdb"))
    embedder = FakeEmbedder()
    build_index(store, snapshot, embedder)
    build_value_index(adapter, snapshot, store)
    save_snapshot(store, snapshot)
    return adapter, snapshot, store, embedder


def _runtime(served, authz, settings=None):
    """A runtime over `served` as `build_runtime` assembles one, with a scripted model writing one statement."""
    from mnemiq.agent.modes import MODES, build_agent
    from mnemiq.agent.synthesize import FakeSynthesizer
    from mnemiq.generate.generator import FakeGenerator
    from mnemiq.runtime import Runtime
    from mnemiq.semantic.ontology_index import OntologyIndex
    from mnemiq.semantic.values import ValueIndex

    adapter, snapshot, store, embedder = served

    class _NoCache:
        def get(self, key):
            return None

        def put(self, key, value):
            pass

    reply = json.dumps({"sql": "SELECT id, part, label FROM claim ORDER BY id"})
    agent = build_agent(MODES["instant"], generator=FakeGenerator([reply] * 2000),
                        synthesizer=FakeSynthesizer("answered"), adapter=adapter, cache=_NoCache(), corrector=None,
                        values=ValueIndex(store), selector=None, verifier=None)
    return Runtime(con=store, snapshot=snapshot, adapter=adapter, agent=agent, embedder=embedder, authz=authz,
                   settings=settings, ontology=OntologyIndex(store),
                   loaded_versions={snapshot.source_id: snapshot.version})


def _retrieved(served, part: int) -> list[str]:
    from mnemiq.semantic.retrieval import retrieve

    _adapter, snapshot, store, embedder = served
    authz = _OwnTableOnly()
    who = _who(part)
    packet = retrieve(store, QUESTION, who, authz, embedder, k=8, snapshot=snapshot, grants=authz.grants_for(who))
    return [card.object_id for card in packet.cards]


def test_eight_identities_retrieving_at_once_each_get_the_cards_they_get_alone(served):
    """Eight identities, each granted only its own table, retrieve at once: each packet holds the cards it holds when
    retrieved alone, its own table's and no other."""
    alone = {part: _retrieved(served, part) for part in range(PARTS)}
    assert all(alone[part] == [f"notes_{part}"] for part in range(PARTS)), alone
    rounds = 15  # a retrieval reads the index three ways; 120 at once keep the test to seconds
    assert hammer(PARTS, rounds, lambda i, _k: _retrieved(served, i) == alone[i]) == (0, 0, PARTS * rounds)


def _answer(runtime, part: int) -> tuple:
    answer = runtime.ask(QUESTION, _who(part))
    preview = answer.preview
    return (answer.failed, answer.deferred, preview.row_count if preview else None,
            [tuple(row) for row in preview.rows] if preview else None)


def test_eight_identities_asking_at_once_are_answered_as_each_is_alone(served):
    """Through `Runtime.ask` and `Runtime.search`, retrieval and all: eight identities, each granted its own notes and
    a row filter keeping its part's claims, ask and search at once, and each gets what it gets alone."""
    runtime = _runtime(served, _OnePart())
    asked = {part: _answer(runtime, part) for part in range(PARTS)}
    searched = {part: runtime.search(QUESTION, _who(part)).tables for part in range(PARTS)}
    for part in range(PARTS):
        failed, deferred, count, shown = asked[part]
        assert (failed, deferred, count) == (False, False, ROWS_EACH) and shown == _rows(part)[:len(shown)]
        assert set(searched[part]) <= {"claim", f"notes_{part}"} and f"notes_{part}" in searched[part]

    def call(i: int, k: int) -> bool:
        if k % 2:
            return runtime.search(QUESTION, _who(i)).tables == searched[i]
        return _answer(runtime, i) == asked[i]

    assert hammer(PARTS, 10, call) == (0, 0, PARTS * 10)


def _reloading(served, tmp_path: Path, monkeypatch):
    """A runtime whose shared version pointer has moved to a newer snapshot in the store: its next reload swaps."""
    import mnemiq.store.control as control
    from mnemiq.config import Settings
    from mnemiq.store.snapshot_store import save_snapshot

    _adapter, snapshot, store, _embedder = served
    newer = snapshot.model_copy(update={"version": f"{snapshot.version}-next"})
    save_snapshot(store, newer)
    monkeypatch.setattr(control, "current_pointer", lambda dsn, source_id: newer.version)
    settings = Settings(llm_base_url=None, llm_api_key=None, llm_model=None, acme_data_dir=None,
                        pg_dsn="postgresql://unused", source_id=snapshot.source_id,
                        store_path=str(tmp_path / "store.duckdb"), control_dsn="postgresql://pointer-unused")
    return _runtime(served, _OnePart(), settings), newer.version


@needs_fifo
def test_every_read_of_the_store_a_request_makes_answers_while_the_stores_own_connection_is_busy(
        served, tmp_path, monkeypatch):
    """With a statement held in flight on the store's own connection, a request's every read of the store still
    answers, each as it answers alone: retrieval, the value and ontology indexes, an answer, a search, the schema and
    the scope, the prompt-window check's read of the examples, and a reload that swaps the snapshot. None of them runs
    on that connection."""
    from mnemiq.config import Settings
    from mnemiq.llm.window import largest_prompts
    from mnemiq.semantic.ontology_index import OntologyIndex
    from mnemiq.semantic.retrieval import retrieve
    from mnemiq.semantic.values import ValueIndex

    _adapter, snapshot, store, embedder = served
    runtime = _runtime(served, _OnePart())
    reloading, newer = _reloading(served, tmp_path, monkeypatch)
    values, ontology = ValueIndex(store), OntologyIndex(store)
    grants = _OnePart().grants_for(_who(1))

    def reload() -> str:
        reloading.reload_if_stale()
        return reloading.snapshot.version

    calls = {
        "retrieve": lambda: [c.object_id for c in retrieve(store, QUESTION, _who(1), _OnePart(), embedder, k=8,
                                                             snapshot=snapshot, grants=grants).cards],
        "values": lambda: (values.has("claim", "part"), values.contains("claim", "part", "part1")),
        "ontology": lambda: ontology.nearest("scheme", "anything"),
        "ask": lambda: _answer(runtime, 1),
        "search": lambda: runtime.search(QUESTION, _who(1)).tables,
        "schema": lambda: runtime.schema(_who(1)),
        "scope": lambda: runtime.scope(_who(1)),
        "window": lambda: largest_prompts(store, snapshot, Settings(llm_base_url=None, llm_api_key=None,
                                                                    llm_model=None, acme_data_dir=None),
                                          "duckdb", grants),
    }
    expected = {name: call() for name, call in calls.items()}
    calls["reload"], expected["reload"] = reload, newer
    with Held(tmp_path, lambda held: store.execute(held).fetchall()):
        answered_while_busy(calls, expected)


def _state(con) -> tuple:
    settings = {name: value for name, value, _scope in
                con.execute("SELECT name, value, scope FROM duckdb_settings()").fetchall()}
    other = [con.execute(sql).fetchall() for sql in (
        "SELECT current_database(), current_schema(), current_setting('search_path')",
        "SELECT count(*) FROM duckdb_tables() WHERE temporary",
        "SELECT count(*) FROM duckdb_views() WHERE temporary",
        "SELECT count(*) FROM duckdb_functions() WHERE NOT internal",
        "SELECT count(*) FROM duckdb_prepared_statements()",
        "SELECT list(database_name ORDER BY database_name) FROM duckdb_databases()",
        "SELECT list(extension_name ORDER BY extension_name) FROM duckdb_extensions() WHERE loaded")]
    return settings, other


def test_a_store_opens_with_its_own_connection_state_and_its_cursors_carry_it(tmp_path):
    """The connection `init_store` opens holds the store's own state before anything is built, and a store cursor of
    it holds the same."""
    from mnemiq.store.bootstrap import init_store, store_cursor

    store = init_store(str(tmp_path / "fresh.duckdb"))
    assert store.execute("SELECT current_setting('hnsw_enable_experimental_persistence')").fetchone() == (True,)
    with store_cursor(store) as cursor:
        assert _state(cursor) == _state(store)


def test_a_store_cursor_carries_the_stores_own_connection_state(served):
    """Every setting and every other piece of connection state reads the same on a store cursor as on the store's
    connection, the HNSW persistence setting -- the one a bare cursor lacks -- included."""
    from mnemiq.store.bootstrap import store_cursor

    _adapter, _snapshot, store, _embedder = served
    connection = _state(store)
    assert connection[0]["hnsw_enable_experimental_persistence"] == "true"
    bare = store.cursor()
    assert _state(bare)[0]["hnsw_enable_experimental_persistence"] == "false", "a bare cursor lacks it"
    bare.close()
    with store_cursor(store) as cursor:
        assert _state(cursor) == connection


def test_the_card_index_can_be_built_again_on_a_store_cursor(served):
    """On a store cursor the HNSW index is dropped and built again, as on the store's connection; a cursor without the
    connection's state could drop it and not build it again."""
    from mnemiq.store.bootstrap import store_cursor

    _adapter, _snapshot, store, _embedder = served
    with store_cursor(store) as cursor:
        cursor.execute("DROP INDEX IF EXISTS semantic_object_hnsw")
        cursor.execute("CREATE INDEX semantic_object_hnsw ON semantic_object USING HNSW (embedding) "
                       "WITH (metric = 'cosine')")
    assert store.execute("SELECT count(*) FROM duckdb_indexes() WHERE index_name = 'semantic_object_hnsw'").fetchall() \
        == [(1,)]


def test_a_replica_behind_its_pointer_tells_the_agent(served, tmp_path, monkeypatch):
    """The shared pointer names a snapshot this replica does not hold yet: it serves its own, and every answer it gives
    meanwhile is told so (`snapshot_behind`), which stands the metric step down. Once the row is held, it is not."""
    import mnemiq.store.control as control
    from mnemiq.config import Settings

    _adapter, snapshot, _store, _embedder = served
    settings = Settings(llm_base_url=None, llm_api_key=None, llm_model=None, acme_data_dir=None,
                        pg_dsn="postgresql://unused", source_id=snapshot.source_id,
                        store_path=str(tmp_path / "store.duckdb"), control_dsn="postgresql://pointer-unused")
    runtime = _runtime(served, _OnePart(), settings)
    told: list = []
    inner = runtime.agent.answer

    def answer(*args, **kwargs):
        told.append(kwargs.get("snapshot_behind"))
        return inner(*args, **kwargs)

    runtime.agent.answer = answer
    monkeypatch.setattr(control, "current_pointer", lambda dsn, source_id: "published-not-held-here")
    runtime.ask(QUESTION, _who(1))
    assert runtime.snapshot_behind is True and told == [True]
    monkeypatch.setattr(control, "current_pointer", lambda dsn, source_id: snapshot.version)
    runtime.ask(QUESTION, _who(1))
    assert runtime.snapshot_behind is False and not told[-1]

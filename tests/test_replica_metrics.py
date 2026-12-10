"""A replica serves metrics only from the snapshot its shared version pointer publishes, and only from one keyed by a
version that covers them.

A replica whose pointer names a snapshot it does not hold yet serves the one it holds, and a snapshot keyed before
metrics joined the version may hold metrics the published one under the same key does not. Either way the snapshot it
serves has no metrics. A request reads its snapshot once (`Runtime._reloaded`), and the metric step, the writer's
prompt and the verifier all read that one, so none of them sees a metric the replica cannot vouch for, whatever another
request swaps in meanwhile, and an agent needs no new parameter to know."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import duckdb
import pytest

import mnemiq.store.control as control
from mnemiq.agent.loop import AgentAnswer, ResultPreview
from mnemiq.authz.grants import GrantSet
from mnemiq.contract import IdentityContext, MeasureExpr, Metric
from mnemiq.enrichment.pipeline import VERSION_SCHEME, content_version
from mnemiq.runtime import load_current_snapshot
from mnemiq.store.bootstrap import init_store
from mnemiq.store.snapshot_store import load_snapshot, save_snapshot
from tests.metrics.conftest import snapshot

NOT_HELD = "published-not-held-here"
# Distinctive, so a prompt that carries the metric shows it and one that does not cannot by accident.
WITHDRAWN = "SUM(CASE WHEN label = 'withdrawn-marker-7919' THEN 1 ELSE 0 END)"


def _keyed(snap):
    return snap.model_copy(update={"version": content_version(snap)})


def _settings(tmp_path: Path, *, control_dsn: str | None = "postgresql://pointer-unused", source_id: str = "plant",
              **over):
    from mnemiq.config import Settings

    return Settings(llm_base_url=None, llm_api_key=None, llm_model=None, acme_data_dir=None,
                    pg_dsn="postgresql://unused", source_id=source_id, store_path=str(tmp_path / "store.duckdb"),
                    control_dsn=control_dsn, **over)


def _store(tmp_path: Path, *snaps):
    store = init_store(str(tmp_path / "store.duckdb"))
    for snap in snaps:
        save_snapshot(store, snap)
    return store


def _pointer(monkeypatch, version: str | None) -> None:
    monkeypatch.setattr(control, "current_pointer", lambda dsn, source_id: version)


def test_resolve_reads_the_pointer_once_and_says_whether_this_replica_holds_it(tmp_path, monkeypatch):
    held = _keyed(snapshot())
    store = _store(tmp_path, held)
    reads = []
    for published, expected in ((held.version, (held.version, held.version)), (NOT_HELD, (held.version, NOT_HELD)),
                                (None, (held.version, None))):
        monkeypatch.setattr(control, "current_pointer", lambda dsn, sid, p=published: reads.append(sid) or p)
        assert control.resolve(store, "postgresql://pointer-unused", "plant") == expected
    assert reads == ["plant"] * 3
    assert control.resolve(store, None, "plant") == (held.version, None)
    assert reads == ["plant"] * 3  # no control database, no read


def test_a_row_keyed_by_its_content_carries_the_version_scheme(tmp_path):
    keyed = _keyed(snapshot())
    other = snapshot(version="not-what-its-content-hashes-to")
    store = _store(tmp_path, keyed, other)
    assert load_snapshot(store, keyed.version).version_scheme == VERSION_SCHEME
    assert load_snapshot(store, other.version).version_scheme == 1
    # The stamp is bookkeeping: were it content, a stamped row's version would no longer be its content's.
    assert content_version(load_snapshot(store, keyed.version)) == keyed.version
    # A row an earlier engine wrote has no such field, and reads as the scheme before metrics joined the version.
    doc = json.loads(keyed.model_dump_json(by_alias=True))
    doc.pop("version_scheme", None)
    assert type(keyed).model_validate(doc).version_scheme == 1


def test_the_scheme_stamp_is_an_additive_change_to_the_contract():
    from mnemiq.contract.schema import FORMAT_VERSION

    assert tuple(int(part) for part in FORMAT_VERSION.split(".")) >= (1, 10, 0)


def test_a_replica_behind_its_pointer_serves_its_snapshot_without_metrics(tmp_path, monkeypatch):
    held = _keyed(snapshot())
    store = _store(tmp_path, held)
    _pointer(monkeypatch, NOT_HELD)
    served, versions = load_current_snapshot(_settings(tmp_path), store)
    assert served.metrics == []
    assert versions == {"plant": held.version}
    assert served.columns == held.columns and served.dimensions == held.dimensions
    _pointer(monkeypatch, held.version)
    served, _ = load_current_snapshot(_settings(tmp_path), store)
    assert [m.id for m in served.metrics] == [m.id for m in held.metrics]


def test_a_snapshot_keyed_before_metrics_joined_the_version_serves_no_metrics_under_a_pointer(tmp_path, monkeypatch):
    earlier = snapshot(version="keyed-by-an-earlier-engine")
    store = _store(tmp_path, earlier)
    _pointer(monkeypatch, earlier.version)  # published, and held
    served, _ = load_current_snapshot(_settings(tmp_path), store)
    assert served.metrics == []
    # With no control database nothing swaps under a running server and its own store is the only one: kept.
    served, _ = load_current_snapshot(_settings(tmp_path, control_dsn=None), store)
    assert [m.id for m in served.metrics] == [m.id for m in earlier.metrics]


def test_a_source_with_nothing_published_serves_no_metrics(tmp_path, monkeypatch):
    # Two replicas over their own stores would otherwise each offer their own formulas before the first publication.
    held = _keyed(snapshot())
    store = _store(tmp_path, held)
    _pointer(monkeypatch, None)
    served, _ = load_current_snapshot(_settings(tmp_path), store)
    assert served.metrics == []
    assert served.columns == held.columns


def test_each_federated_source_is_judged_on_its_own_before_the_merge(tmp_path, monkeypatch):
    import mnemiq.semantic.federation as federation

    current, behind = _keyed(snapshot(source_id="one")), _keyed(snapshot(source_id="two"))
    store = _store(tmp_path, current, behind)
    monkeypatch.setattr(control, "current_pointer",
                        lambda dsn, sid: current.version if sid == "one" else NOT_HELD)
    manifest = tmp_path / "sources.json"
    manifest.write_text(json.dumps([{"id": "one", "kind": "duckdb", "target": str(tmp_path / "one.duckdb"), "catalog": "one", "schema": "main"},
                                    {"id": "two", "kind": "duckdb", "target": str(tmp_path / "two.duckdb"),
                                     "catalog": "two", "schema": "main"}]))
    merged = []
    monkeypatch.setattr(federation, "merge_snapshots", lambda pairs: merged.extend(pairs) or snapshot())
    load_current_snapshot(_settings(tmp_path, sources_path=str(manifest)), store)
    assert {spec.id: len(snap.metrics) for spec, snap in merged} == {"one": len(current.metrics), "two": 0}


# A running replica, a store over a small source with one metric, and an agent written before any lag state existed.


class _Recording:
    """An agent whose `answer` takes what it always took. It records the metrics the request handed it, in the packet
    (what the step and the writer's prompt read) and in the snapshot."""

    def __init__(self):
        self.seen: list[tuple[list[str], list[str]]] = []

    def decline_if_too_long(self, question):
        return None

    def answer(self, packet, snapshot, grants, identity, emit=None):
        self.seen.append(([m.id for m in packet.metrics], [m.id for m in snapshot.metrics]))
        return AgentAnswer(
            answer="A", trace=SimpleNamespace(asked_sql="SELECT 1", plan_sql="SELECT 1", enrichment_version="v"),
            preview=ResultPreview(columns=["c"], rows=[[1]], row_count=1, truncated=False), cached=True)


class _ReadsClaims:
    def grants_for(self, identity):
        return GrantSet(frozenset({"claim"}))


WHO = IdentityContext(tenant_id="t", principal_id="reader", roles=["reader"])
QUESTION = "how many withdrawn claims are there?"


@pytest.fixture
def replica(tmp_path: Path, monkeypatch):
    """A runtime over a store whose snapshot has one metric on `claim`, published and held: as `mnemiq build` leaves
    a replica, with the pointer patched where `current_pointer` reads it."""
    from mnemiq.adapters.duckdb import DuckDBAdapter
    from mnemiq.enrichment.pipeline import enrich_structural
    from mnemiq.llm.embeddings import FakeEmbedder
    from mnemiq.runtime import Runtime
    from mnemiq.semantic.ontology_index import OntologyIndex
    from mnemiq.semantic.store import build_index

    path = tmp_path / "claims.duckdb"
    con = duckdb.connect(str(path))
    con.execute("CREATE TABLE claim (id INTEGER, label VARCHAR, filed_on DATE)")
    con.execute("INSERT INTO claim VALUES (1, 'withdrawn-marker-7919', DATE '2026-01-01'), (2, 'open', DATE '2026-01-02')")
    con.close()
    adapter = DuckDBAdapter.duckdb(str(path))
    withdrawn = Metric(id="withdrawn_claims", label="Withdrawn claims", status="s", owner="claims", grain="claim",
                       measure=MeasureExpr(expr=WITHDRAWN, source="claim"), time_dimension="filed_on",
                       synonyms=["withdrawn claims"])
    snap = _keyed(enrich_structural(adapter, "claims").model_copy(update={"metrics": [withdrawn]}))
    store = init_store(str(tmp_path / "store.duckdb"))
    embedder = FakeEmbedder()
    build_index(store, snap, embedder)
    save_snapshot(store, snap)
    _pointer(monkeypatch, snap.version)
    settings = _settings(tmp_path, source_id="claims")
    served, versions = load_current_snapshot(settings, store)
    agent = _Recording()
    rt = Runtime(con=store, snapshot=served, adapter=adapter, agent=agent, embedder=embedder, authz=_ReadsClaims(),
                 settings=settings, ontology=OntologyIndex(store), loaded_versions=versions)
    return rt, agent, snap


def test_an_ask_while_behind_hands_the_agent_no_metric(replica, monkeypatch):
    rt, agent, snap = replica
    rt.ask(QUESTION, WHO, mode="instant")
    assert agent.seen[-1] == (["withdrawn_claims"], ["withdrawn_claims"])  # current: the metric reaches the agent
    _pointer(monkeypatch, NOT_HELD)
    rt.ask(QUESTION, WHO, mode="instant")
    assert agent.seen[-1] == ([], [])
    _pointer(monkeypatch, snap.version)  # the row arrived: caught up, with no new version to swap to
    rt.ask(QUESTION, WHO, mode="instant")
    assert agent.seen[-1] == (["withdrawn_claims"], ["withdrawn_claims"])


def test_the_writers_prompt_holds_no_withdrawn_metric_while_behind(replica, monkeypatch):
    from mnemiq.generate.prompts import user_prompt

    rt, _agent, _snap = replica
    packets = []
    monkeypatch.setattr(_Recording, "answer", lambda self, packet, *a, **k: packets.append(packet) or
                        AgentAnswer(answer="A", trace=SimpleNamespace(asked_sql="S", plan_sql="S",
                                                                      enrichment_version="v")))
    rt.ask(QUESTION, WHO, mode="instant")
    assert "withdrawn-marker-7919" in user_prompt(packets[-1])
    _pointer(monkeypatch, NOT_HELD)
    rt.ask(QUESTION, WHO, mode="instant")
    assert "withdrawn-marker-7919" not in user_prompt(packets[-1])


def test_a_request_answers_from_the_snapshot_it_started_with(replica, monkeypatch):
    """Behind when it starts, it keeps the snapshot without metrics even when another request swaps the full one in
    while this one is still retrieving."""
    rt, agent, snap = replica
    _pointer(monkeypatch, NOT_HELD)
    retrieve = rt._retrieve

    def retrieving_while_another_request_swaps(*args, **kwargs):
        _pointer(monkeypatch, snap.version)
        rt.reload_if_stale()
        return retrieve(*args, **kwargs)

    monkeypatch.setattr(rt, "_retrieve", retrieving_while_another_request_swaps)
    rt.ask(QUESTION, WHO, mode="instant")
    assert [m.id for m in rt.snapshot.metrics] == ["withdrawn_claims"]  # the swap happened
    assert agent.seen[-1] == ([], [])


def test_the_log_says_why_metrics_are_withheld_once_per_change(replica, monkeypatch, caplog):
    rt, _agent, snap = replica
    _pointer(monkeypatch, NOT_HELD)
    with caplog.at_level(logging.WARNING, logger="mnemiq.runtime"):
        rt.ask(QUESTION, WHO, mode="instant")
        rt.ask(QUESTION, WHO, mode="instant")
    said = [r.getMessage() for r in caplog.records if "withheld" in r.getMessage()]
    assert len(said) == 1
    assert "'claims'" in said[0] and NOT_HELD in said[0]



def test_a_replacement_without_metrics_under_the_same_version_is_swapped_in(replica, monkeypatch):
    """A row replaced under its version by one with no metrics (keyed before metrics joined the version, so stamped 1)
    is served like any other replacement: the metrics it no longer holds are not kept live."""
    rt, agent, snap = replica
    rt.ask(QUESTION, WHO, mode="instant")
    assert agent.seen[-1] == (["withdrawn_claims"], ["withdrawn_claims"])
    save_snapshot(rt.con, snap.model_copy(update={"metrics": []}))
    rt.ask(QUESTION, WHO, mode="instant")
    assert agent.seen[-1] == ([], [])
    assert rt.snapshot.metrics == []


def test_a_request_answers_from_the_snapshot_it_resolved_when_another_installs_after_it(replica, monkeypatch):
    """Behind when it resolves, it keeps the snapshot without metrics even when another request, which resolved before
    the publication, installs the full one between this request's install and its read."""
    import mnemiq.runtime as runtime_module

    rt, agent, snap = replica
    full = rt.snapshot
    say = runtime_module._say_withheld

    def another_request_installs_late(now, before):
        say(now, before)
        rt.snapshot = full

    monkeypatch.setattr(runtime_module, "_say_withheld", another_request_installs_late)
    _pointer(monkeypatch, NOT_HELD)
    rt.ask(QUESTION, WHO, mode="instant")
    assert rt.snapshot is full  # the late install landed
    assert agent.seen[-1] == ([], [])


def test_requests_share_the_snapshot_installed_while_nothing_changes(replica):
    """While the published version and what is withheld stay the same, every request gets the snapshot installed for
    them, checked when it was installed: never a copy each, and never a row replaced under the version unseen."""
    rt, _agent, _snap = replica
    first = rt._reloaded()
    assert rt._reloaded() is first


def test_metrics_served_again_under_the_same_version_are_measured_against_the_window(replica, monkeypatch):
    """A replica that booted before anything was published measured its prompt without metrics. When the version it
    holds is published, the metrics return with no new version, and the prompt is measured again."""
    import mnemiq.runtime as runtime_module

    rt, _agent, snap = replica
    measured, cut = [], []
    monkeypatch.setattr(runtime_module, "_warn_prompt_window", lambda *a, **k: measured.append(a[2]))
    monkeypatch.setattr(runtime_module, "_warn_cut_meaning", lambda snapshot: cut.append(snapshot))
    _pointer(monkeypatch, None)
    rt.reload_if_stale()
    assert rt.snapshot.metrics == []
    _pointer(monkeypatch, snap.version)
    rt.reload_if_stale()
    # Both advisories that read a metric's text: whether the prompt fits, and whether a formula or filter is cut.
    assert [m.id for m in measured[-1].metrics] == ["withdrawn_claims"]
    assert [m.id for m in cut[-1].metrics] == ["withdrawn_claims"]


def test_a_request_never_pairs_a_snapshot_with_a_state_it_was_not_installed_for(replica, monkeypatch):
    """Installed without metrics, a request resolves that same withheld state while another request, which resolved the
    publication, has written its full snapshot to the runtime but not yet its state: the request still gets the
    snapshot installed for the state it resolved."""
    import mnemiq.runtime as runtime_module

    rt, agent, snap = replica
    full = rt.snapshot
    _pointer(monkeypatch, None)
    withheld = rt._reloaded()
    assert withheld.metrics == []
    load = runtime_module.load_current_snapshot

    def resolving_while_another_request_writes_half_its_install(settings, con):
        resolved = load(settings, con)
        rt.snapshot = full  # the other request's first write; its state is not written yet
        return resolved

    monkeypatch.setattr(runtime_module, "load_current_snapshot", resolving_while_another_request_writes_half_its_install)
    assert rt._reloaded() is withheld


def test_every_install_runs_the_advisories_on_what_it_installs(replica, monkeypatch):
    """A row an earlier engine keyed can be replaced under its key with other content, and the replacement installed
    because only the reason its metrics are withheld changed: the advisories read what it installs, a cut definition
    included."""
    import mnemiq.runtime as runtime_module
    from mnemiq.contract.semantic import Definition

    rt, _agent, snap = replica
    seen = {"views": [], "cut": []}
    monkeypatch.setattr(runtime_module, "_warn_view_inventory", lambda snapshot, *a: seen["views"].append(snapshot))
    monkeypatch.setattr(runtime_module, "_warn_cut_meaning", lambda snapshot: seen["cut"].append(snapshot))
    _pointer(monkeypatch, None)
    rt.reload_if_stale()
    long = Definition(id="withdrawal", term="withdrawal", domain="claims", definition="w" * 2400)
    save_snapshot(rt.con, snap.model_copy(update={"definitions": [long]}))  # under its key, now not its content's
    _pointer(monkeypatch, snap.version)
    installed = rt.reload_if_stale()
    assert installed.definitions == [long] and installed.metrics == []
    assert seen["cut"][-1] is installed and seen["views"][-1] is installed

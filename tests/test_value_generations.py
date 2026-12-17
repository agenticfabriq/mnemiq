"""Each snapshot reads the values it was keyed by: one value generation per digest, the current and previous kept (M392).

`enrich` replaced a source's only value generation, so between `enrich` and `build`, and without a control database until
a restart, the served snapshot's value checks, offers, repair hints and stale-code warning read the next version's
values. Now each generation is stored under its digest (`value_index_digest`), a reader is bound to the served
snapshot's, and an enrich keeps the source's new and previous generations and says which it pruned.

`mnemiq enrich` end to end on the depot of `test_value_index_in_the_version`: a SQLite source, the model stubbed out.
"""
from __future__ import annotations

import logging

import duckdb
import pytest

from mnemiq.cli import _cmd_enrich
from mnemiq.contract import Column, IdentityContext, Snapshot
from mnemiq.semantic.retrieval import ContextPacket
from mnemiq.semantic.values import ValueIndex, value_index_digest
from mnemiq.store.bootstrap import init_store
from mnemiq.store.snapshot_store import current_version, load_snapshot, save_snapshot
from test_value_index_in_the_version import _replace, make_depot

_CITY = ("depot", "city")


@pytest.fixture
def depot(tmp_path, monkeypatch):
    return make_depot(tmp_path, monkeypatch)


def _current(settings) -> Snapshot:
    con = init_store(settings.store_path)
    try:
        return load_snapshot(con, current_version(con, "depot"))
    finally:
        con.close()


def _enrich(settings) -> Snapshot:
    assert _cmd_enrich(settings) == 0
    return _current(settings)


def _reader(settings) -> ValueIndex:
    return ValueIndex(init_store(settings.store_path), source_id="depot")


def test_each_snapshot_reads_the_values_it_was_keyed_by(depot):
    path, settings = depot
    first = _enrich(settings)
    _replace(path, "city-03", "city-99")
    second = _enrich(settings)
    reader = _reader(settings)
    assert reader.at(first.value_index_digest).contains(*_CITY, "city-03")
    assert not reader.at(first.value_index_digest).contains(*_CITY, "city-99")
    assert reader.at(second.value_index_digest).contains(*_CITY, "city-99")
    assert not reader.at(second.value_index_digest).contains(*_CITY, "city-03")


def test_a_third_enrich_prunes_the_first_generation_and_says_so(depot, capsys):
    path, settings = depot
    first = _enrich(settings)
    _replace(path, "city-03", "city-99")
    second = _enrich(settings)
    capsys.readouterr()
    _replace(path, "city-99", "city-98")
    third = _enrich(settings)
    said = capsys.readouterr().out
    reader = _reader(settings)
    assert not reader.at(first.value_index_digest).has(*_CITY)
    assert reader.at(second.value_index_digest).has(*_CITY) and reader.at(third.value_index_digest).has(*_CITY)
    assert first.value_index_digest in said and first.version in said, said


def test_the_same_values_enriched_again_keep_one_generation(depot):
    _path, settings = depot
    first = _enrich(settings)
    again = _enrich(settings)
    assert again.value_index_digest == first.value_index_digest
    con = init_store(settings.store_path)
    generations = con.execute("SELECT DISTINCT generation FROM value_index WHERE source_id = 'depot'").fetchall()
    assert generations == [(first.value_index_digest,)]


def _old_store(tmp_path, digest: str | None) -> duckdb.DuckDBPyConnection:
    """A store as enrichment left it before generations: one source's rows, no `generation` column, and the snapshot
    they were written with."""
    con = duckdb.connect(str(tmp_path / "old.duckdb"))
    con.execute("CREATE TABLE value_index (source_id TEXT, object_id TEXT, column_name TEXT, value_text TEXT)")
    con.execute("INSERT INTO value_index VALUES ('depot', 'depot', 'city', 'city-03')")
    con.close()
    store = init_store(str(tmp_path / "old.duckdb"))
    save_snapshot(store, Snapshot(version="v-old", source_id="depot", created_at="2026-12-01T00:00:00Z",
                                  value_index_digest=digest))
    return store



def test_the_first_enrich_on_a_store_from_before_generations_keeps_the_previous_snapshots_values(tmp_path):
    """The rows are labelled with the snapshot they were written with before the new one is saved: labelled after, they
    took the new snapshot's digest and were overwritten by its harvest, and the previous snapshot read nothing."""
    from mnemiq.semantic.values import keyed_by_values, save_with_values

    store = _old_store(tmp_path, "d-previous")
    rows = [("depot", "city", "city-99")]
    new = keyed_by_values(Snapshot(version="v-new", source_id="depot", created_at="2026-12-16T00:00:00Z"), rows)
    save_with_values(store, new, rows)
    reader = ValueIndex(store, source_id="depot")
    assert reader.at("d-previous").contains(*_CITY, "city-03") and not reader.at("d-previous").contains(*_CITY, "city-99")
    assert reader.at(new.value_index_digest).contains(*_CITY, "city-99")


def test_a_migration_that_fails_part_way_is_completed_on_the_next_open(tmp_path, monkeypatch):
    """The column and the labels are one transaction: a failure between them leaves the store as it was, so the next
    open migrates it whole, never a column whose rows were left unlabelled for good."""
    import mnemiq.store.snapshot_store as snapshot_store

    store = _old_store(tmp_path, "d-current")
    real = snapshot_store.load_snapshot

    def failing(con, version):
        raise RuntimeError("the store stopped mid-migration")

    monkeypatch.setattr(snapshot_store, "load_snapshot", failing)
    with pytest.raises(RuntimeError):
        ValueIndex(store, source_id="depot")
    monkeypatch.setattr(snapshot_store, "load_snapshot", real)
    assert ValueIndex(store, source_id="depot").at("d-current").contains(*_CITY, "city-03")


def test_the_eval_index_says_when_its_harvest_differs_from_the_snapshots(tmp_path, caplog):
    """Eval re-harvests the live source and reads it under the snapshot's generation, as it always read what it harvested;
    a harvest whose digest is not the snapshot's is said, since the values measured are not the ones the snapshot named."""
    from mnemiq.semantic.values import build_value_index

    class _Source:
        dialect = "duckdb"

        def execute(self, sql):
            return [("city-03",)]

    con = init_store(str(tmp_path / "s.duckdb"))
    column = Column(id="depot.city", object_id="depot", name="city", data_type="VARCHAR", distinct_count=1)
    matching = Snapshot(version="v1", source_id="depot", created_at="t", columns=[column],
                        value_index_digest=value_index_digest([("depot", "city", "city-03")]))
    with caplog.at_level(logging.WARNING, logger="mnemiq.semantic.values"):
        build_value_index(_Source(), matching, con)
        assert not caplog.records
        build_value_index(_Source(), matching.model_copy(update={"value_index_digest": "d-other"}), con)
    assert [r for r in caplog.records if "d-other" in r.getMessage()]

def test_a_store_from_before_generations_labels_its_rows_with_the_current_snapshots_digest(tmp_path):
    store = _old_store(tmp_path, "d-current")
    reader = ValueIndex(store, source_id="depot")
    assert reader.at("d-current").contains(*_CITY, "city-03")
    assert not reader.at(None).has(*_CITY)


def test_a_snapshot_without_a_digest_reads_its_unlabelled_rows(tmp_path):
    store = _old_store(tmp_path, None)
    assert ValueIndex(store, source_id="depot").at(None).contains(*_CITY, "city-03")


def test_a_pruned_generation_warns_once_and_an_empty_or_unlabelled_one_never(tmp_path, caplog):
    reader = ValueIndex(init_store(str(tmp_path / "s.duckdb")), source_id="depot")
    with caplog.at_level(logging.WARNING, logger="mnemiq.semantic.values"):
        reader.at("d-pruned").has(*_CITY)
        reader.at("d-pruned").has(*_CITY)
        reader.at(value_index_digest([])).has(*_CITY)
        reader.at(None).has(*_CITY)
    said = [r.getMessage() for r in caplog.records]
    assert len(said) == 1 and "d-pruned" in said[0], said


def test_an_unbound_reader_reads_every_generation_as_before(depot):
    path, settings = depot
    _enrich(settings)
    _replace(path, "city-03", "city-99")
    _enrich(settings)
    reader = _reader(settings)
    assert reader.contains(*_CITY, "city-03") and reader.contains(*_CITY, "city-99")


def test_the_agent_reads_the_generation_of_the_snapshot_it_answers(monkeypatch, tmp_path):
    """The join: a runtime builds its agent once, with an unbound reader, and serves whatever snapshot each request
    gets (a replica swaps under a control database); the decider is handed the reader of that snapshot's generation."""
    from mnemiq.agent.loop import Agent
    from mnemiq.authz.grants import GrantSet
    from mnemiq.cache.store import NullCache
    from mnemiq.contract import DeferralReason
    from mnemiq.generate.plan_query import Deferred

    seen = []

    def plan_query(packet, snapshot, grants, generator, **kwargs):
        seen.append(kwargs["values"])
        return Deferred(reason="stub", code=DeferralReason.UNANSWERABLE)

    monkeypatch.setattr("mnemiq.agent.loop.plan_query", plan_query)
    agent = Agent(generator=None, synthesizer=None, adapter=None, cache=NullCache(),
                  values=ValueIndex(init_store(str(tmp_path / "s.duckdb")), source_id="depot"))
    snapshot = Snapshot(version="v1", source_id="depot", created_at="2026-12-16T00:00:00Z",
                        value_index_digest="d-served", columns=[Column(id="depot.city", object_id="depot", name="city")])
    packet = ContextPacket(question="which cities?", cards=[], grant_fingerprint="g", enrichment_version="v1",
                           withheld=None)
    agent.answer(packet, snapshot, GrantSet(frozenset({"depot"})),
                 IdentityContext(tenant_id="t", principal_id="p", roles=["r"]))
    assert seen and all(getattr(values, "generation", None) == "d-served" for values in seen), seen


def test_a_federated_build_moves_each_members_current_generation_only(tmp_path):
    from mnemiq.store.federated_build import _requalify_value_index
    from mnemiq.config import SourceSpec

    con = init_store(str(tmp_path / "s.duckdb"))
    ValueIndex(con)  # the table, as any reader leaves it
    con.execute("INSERT INTO value_index VALUES ('depot', 'depot', 'city', 'city-03', 'd-previous'), "
                "('depot', 'depot', 'city', 'city-99', 'd-current')")
    member = Snapshot(version="v2", source_id="depot", created_at="t", value_index_digest="d-current")
    spec = SourceSpec(id="depot", kind="sqlite", target="x", catalog="depot", schema="main")
    _requalify_value_index(con, [(spec, member)])
    federated = ValueIndex(con, source_id="federated").at(None)
    assert federated.contains("depot.depot", "city", "city-99")
    assert not federated.contains("depot.depot", "city", "city-03")


def test_the_eval_index_is_written_under_the_snapshots_generation(tmp_path):
    from mnemiq.semantic.values import build_value_index

    class _Source:
        dialect = "duckdb"

        def execute(self, sql):
            return [("city-03",)]

    con = init_store(str(tmp_path / "s.duckdb"))
    snapshot = Snapshot(version="v1", source_id="depot", created_at="t", value_index_digest="d-snap",
                        columns=[Column(id="depot.city", object_id="depot", name="city", data_type="VARCHAR",
                                        distinct_count=1)])
    build_value_index(_Source(), snapshot, con)
    assert ValueIndex(con, source_id="depot").at("d-snap").contains(*_CITY, "city-03")


@pytest.mark.parametrize("published", ["first", "second", "unreadable"])
def test_a_pruned_published_generation_is_named_and_an_unreadable_control_database_changes_nothing(
        depot, capsys, monkeypatch, published):
    from mnemiq.store.control import ControlUnavailable

    path, settings = depot
    settings.control_dsn = "postgresql://control.invalid/mnemiq"
    first = _enrich(settings) if published == "first" else None

    def pointer(_dsn, _source_id):
        if published == "unreadable":
            raise ControlUnavailable("OperationalError (SQLSTATE none)")
        return first.version if published == "first" else _current(settings).version

    monkeypatch.setattr("mnemiq.store.control.current_pointer", pointer)
    if first is None:
        first = _enrich(settings)
    _replace(path, "city-03", "city-99")
    _enrich(settings)
    capsys.readouterr()
    _replace(path, "city-99", "city-98")
    assert _cmd_enrich(settings) == 0
    said = capsys.readouterr().out
    assert not _reader(settings).at(first.value_index_digest).has(*_CITY)  # pruned either way
    if published == "first":
        assert "the published snapshot" in said and first.version in said and "read a pruned generation" in said, said
    elif published == "second":
        assert "the published snapshot" in said and "keeps its values" in said, said
    else:
        assert "the published snapshot" not in said, said

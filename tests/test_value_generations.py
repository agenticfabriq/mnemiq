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


def test_a_federated_build_copies_each_members_current_generation_only(tmp_path):
    from mnemiq.store.federated_build import _federate_value_index
    from mnemiq.config import SourceSpec

    con = init_store(str(tmp_path / "s.duckdb"))
    ValueIndex(con)  # the table, as any reader leaves it
    current = value_index_digest([("depot", "city", "city-99")])  # a whole generation, as an enrich writes one
    con.execute("INSERT INTO value_index (source_id, object_id, column_name, value_text, generation) VALUES "
                "('depot', 'depot', 'city', 'city-03', 'd-previous'), ('depot', 'depot', 'city', 'city-99', ?)", [current])
    member = Snapshot(version="v2", source_id="depot", created_at="t", value_index_digest=current)
    spec = SourceSpec(id="depot", kind="sqlite", target="x", catalog="depot", schema="main")
    _federate_value_index(con, [(spec, member)])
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
    """The published snapshot is pinned to a captured version: the first (pruned by the third enrich, and still without
    values at the fourth, which prunes another) or the second (kept by the third). Unreadable, nothing is said of it."""
    from mnemiq.store.control import ControlUnavailable

    path, settings = depot
    settings.control_dsn = "postgresql://control.invalid/mnemiq"
    pinned = {}

    def pointer(_dsn, _source_id):
        if published == "unreadable":
            raise ControlUnavailable("OperationalError (SQLSTATE none)")
        return pinned[published].version

    monkeypatch.setattr("mnemiq.store.control.current_pointer", pointer)
    pinned["first"] = _enrich(settings)
    _replace(path, "city-03", "city-99")
    pinned["second"] = _enrich(settings)
    capsys.readouterr()
    _replace(path, "city-99", "city-98")
    assert _cmd_enrich(settings) == 0
    third = capsys.readouterr().out
    _replace(path, "city-98", "city-97")
    assert _cmd_enrich(settings) == 0
    fourth = capsys.readouterr().out
    assert not _reader(settings).at(pinned["first"].value_index_digest).has(*_CITY)
    if published == "first":
        for said in (third, fourth):
            assert f"the published snapshot {pinned['first'].version} reads no values" in said, said
            assert "keeps its values" not in said, said
    elif published == "second":
        assert f"the published snapshot {pinned['second'].version} keeps its values" in third, third
        assert f"the published snapshot {pinned['second'].version} reads no values" in fourth, fourth
    else:
        assert "the published snapshot" not in third + fourth, third + fourth


def test_clearing_on_its_own_migrates_whole_or_not_at_all(tmp_path, monkeypatch):
    """`clear_value_index` called outside any transaction owns the migration's: a failure part way leaves the store as it
    was, so another source's rows are labelled when it is retried."""
    import mnemiq.store.snapshot_store as snapshot_store
    from mnemiq.semantic.values import clear_value_index

    store = _old_store(tmp_path, "d-current")
    store.execute("INSERT INTO value_index (source_id, object_id, column_name, value_text) "
                  "VALUES ('other', 'other', 'city', 'Oslo')")
    save_snapshot(store, Snapshot(version="v-other", source_id="other", created_at="2026-12-01T00:00:00Z",
                                  value_index_digest="d-other"))
    real = snapshot_store.load_snapshot

    def failing(con, version):
        raise RuntimeError("the store stopped mid-migration")

    monkeypatch.setattr(snapshot_store, "load_snapshot", failing)
    with pytest.raises(RuntimeError):
        clear_value_index(store, "depot")
    monkeypatch.setattr(snapshot_store, "load_snapshot", real)
    clear_value_index(store, "depot")
    assert ValueIndex(store, source_id="other").at("d-other").contains("other", "city", "Oslo")


def test_a_question_too_long_is_declined_before_any_value_is_read(tmp_path):
    """The decline `Agent.answer` promises a caller that skipped the length check comes first: binding the reader reads
    the store, which may be gone."""
    from mnemiq.agent.loop import Agent
    from mnemiq.authz.grants import GrantSet
    from mnemiq.cache.store import NullCache
    from mnemiq.contract import DeferralReason

    store = init_store(str(tmp_path / "s.duckdb"))
    agent = Agent(generator=None, synthesizer=None, adapter=None, cache=NullCache(),
                  values=ValueIndex(store, source_id="depot"))
    store.close()  # the store is gone: binding the reader would raise
    snapshot = Snapshot(version="v1", source_id="depot", created_at="2026-12-16T00:00:00Z", value_index_digest="d")
    question = "x" * (agent.max_question_chars + 1)
    packet = ContextPacket(question=question, cards=[], grant_fingerprint="g", enrichment_version="v1", withheld=None)
    answer = agent.answer(packet, snapshot, GrantSet(frozenset()), IdentityContext(tenant_id="t", principal_id="p",
                                                                                   roles=["r"]))
    assert answer.reason_code is DeferralReason.QUESTION_TOO_LONG


def test_a_published_snapshot_that_names_no_generation_is_not_said_to_be_pruned(depot, capsys, monkeypatch):
    """A published snapshot without a digest (one enriched through Superset) may hold no values from the start: it reads
    none, which is said, and pruning is named only when this enrich removed its unlabelled rows."""
    path, settings = depot
    settings.control_dsn = "postgresql://control.invalid/mnemiq"
    store = init_store(settings.store_path)
    save_snapshot(store, Snapshot(version="v-superset", source_id="depot", created_at="2026-12-01T00:00:00Z"))
    store.close()
    monkeypatch.setattr("mnemiq.store.control.current_pointer", lambda _dsn, _source_id: "v-superset")
    _enrich(settings)
    _replace(path, "city-03", "city-99")
    _enrich(settings)
    capsys.readouterr()
    _replace(path, "city-99", "city-98")
    assert _cmd_enrich(settings) == 0
    said = capsys.readouterr().out
    assert "the published snapshot v-superset reads no indexed values" in said, said
    assert "was pruned" not in said.split("the published snapshot v-superset", 1)[1], said


def test_a_column_newly_classified_sensitive_leaves_every_generation(tmp_path):
    """A column a snapshot classifies sensitive (a certification, say) is harvested by no generation: its values leave
    the previous generation too, as they left the store's only one before generations. Privacy over the previous
    snapshot's value checks: a server on it reads that column as not indexed."""
    from mnemiq.semantic.values import keyed_by_values, save_with_values

    store = init_store(str(tmp_path / "s.duckdb"))
    open_column = Column(id="depot.city", object_id="depot", name="city", data_type="VARCHAR", distinct_count=1)
    first_rows = [("depot", "city", "city-03"), ("depot", "zone", "z1")]
    first = keyed_by_values(Snapshot(version="v1", source_id="depot", created_at="t", columns=[open_column]), first_rows)
    save_with_values(store, first, first_rows)
    sensitive = open_column.model_copy(update={"pii_level": "pii"})
    second_rows = [("depot", "zone", "z2")]
    second = keyed_by_values(Snapshot(version="v2", source_id="depot", created_at="t", columns=[sensitive]), second_rows)
    save_with_values(store, second, second_rows)
    reader = ValueIndex(store, source_id="depot")
    assert not reader.at(first.value_index_digest).has(*_CITY), "the sensitive column's values left the previous one"
    assert reader.at(first.value_index_digest).contains("depot", "zone", "z1"), "its other values stay"

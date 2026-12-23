"""Measuring a batch of records: the same questions, answered without and with them.

`run_measurement` enriches the source once, with no records, and lays each feed's certified records
on its own copy of that store -- so the two arms differ by the records alone, not by two rounds of
model-written descriptions. It refuses a run whose arms differ by anything but the records the
"with" feed adds, answers every question `repeats` times in each arm, and writes one results file:
per arm, per question, per repeat, the outcome, seconds, tokens and SQL.

Enrichment, the index build, the records fetch and the model are stubbed here; the store is real.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from mnemiq.config import Settings
from mnemiq.contract import Column, EvaluationCase
from mnemiq.contract.records import CertifiedRecord, Provenance, RecordEnvelope
from mnemiq.contract.semantic import Relationship, Snapshot
from mnemiq.enrichment.certified import CertifiedSet
from mnemiq.eval.harness import CaseResult, Outcome
from mnemiq.eval.measurement import MeasurementRefused, run_measurement
from mnemiq.runtime import Usage
from mnemiq.semantic.values import harvest_values, keyed_by_values, save_with_values, value_index_digest
from mnemiq.store.bootstrap import init_store
from mnemiq.store.snapshot_store import current_version, load_snapshot, save_snapshot

WITHOUT = "http://verity.test/api/semantic/records/open"
WITH = "http://verity.test/api/proposals/measurements/m1/records"


def _snapshot() -> Snapshot:
    columns = [Column(id=f"{table}.{name}", object_id=table, name=name, data_type="text")
               for table, names in {"claim": ["claim_id", "policy_id"], "policy": ["policy_id", "region"]}.items()
               for name in names]
    return Snapshot(version="v1", source_id="acme", created_at="2026-12-04T00:00:00Z", columns=columns)


def _relationship(version: str) -> CertifiedRecord:
    return CertifiedRecord(
        envelope=RecordEnvelope(object_type="relationship", object_id="claim_to_policy",
                                version=version, source_system="verity"),
        payload=Relationship(id="claim_to_policy", from_="claim", to="policy", cardinality="many_to_one",
                             join_keys=[{"left": "policy_id", "right": "policy_id"}]),
    )


CASES = [
    EvaluationCase(id="held_out_01", question="How many claims per region?",
                   gold_sql="select p.region, count(*) from claim c join policy p on c.policy_id = p.policy_id group by 1"),
    EvaluationCase(id="held_out_33", question="What is each claimant's credit score?", answerable=False),
]


class FakeRuntime:
    """Answers every question, spending 100 prompt and 10 completion tokens each time, on a profile whose model
    is not the environment's."""

    adapter = object()
    default_profile = "mnemiq-qwen32b"
    router = SimpleNamespace(default="instant")

    def __init__(self, name: str = "", answered: list[str] | None = None) -> None:
        self.calls = 0
        self.name = name
        self.answered = answered if answered is not None else []
        self.profiles = {"mnemiq-qwen32b": SimpleNamespace(
            version="sha256:profile", settings=Settings(llm_model="qwen2.5-coder-32b"))}

    def usage(self, profile: str | None = None) -> Usage:
        return Usage(calls=self.calls, prompt_tokens=100 * self.calls, completion_tokens=10 * self.calls)

    def ask(self, question, identity):
        self.calls += 1
        self.answered.append(self.name)
        return question


class _Source:
    """A source's distinct values by (table, column), read as `harvest_values` reads them."""

    dialect = "duckdb"

    def __init__(self, values: dict[tuple[str, str], list[str]] | None = None) -> None:
        self.values = values or {}

    def execute(self, sql: str):
        for (table, column), values in self.values.items():
            if column in sql and table in sql:
                return [(value,) for value in values]
        return []


class Harness:
    """The stubs a run is given, and what they saw."""

    source = _Source()

    def __init__(self, feeds: dict[str, list[CertifiedRecord]], unreadable: frozenset[str] = frozenset()) -> None:
        self.feeds = feeds
        self.unreadable = unreadable
        self.harvested: list[str] = []  # each arm's store, in the order its values were harvested
        self.harvested_columns: list[list[str]] = []  # the columns each harvest read
        self.seen: list[Settings] = []
        self.answered: list[str] = []  # which arm answered, in the order answers were asked
        self.enriched = 0
        self.built: list[str] = []
        self.runtimes: dict[str, FakeRuntime] = {}
        self.cases_run = 0

    def enrich(self, settings: Settings) -> int:
        self.seen.append(settings)
        self.enriched += 1
        save_snapshot(init_store(settings.store_path), _snapshot())
        return 0

    def build(self, settings: Settings) -> int:
        self.seen.append(settings)
        self.built.append(Path(settings.store_path).name)
        return 0

    def fetch(self, settings: Settings) -> CertifiedSet:
        self.seen.append(settings)
        url = settings.verity_records_url
        return CertifiedSet(records=list(self.feeds[url]), available=url not in self.unreadable)

    def harvest(self, settings: Settings, snapshot: Snapshot):
        self.seen.append(settings)
        self.harvested.append(Path(settings.store_path).stem)
        self.harvested_columns.append(sorted(column.id for column in snapshot.columns))
        rows = harvest_values(self.source, snapshot)
        return {(column.object_id, column.name): ([row for row in rows if row[:2] == (column.object_id, column.name)],
                                                  None) for column in snapshot.columns}

    def runtime(self, settings: Settings) -> FakeRuntime:
        self.seen.append(settings)
        name = Path(settings.store_path).stem
        runtime = FakeRuntime(name, self.answered)
        self.runtimes[name] = runtime
        return runtime

    def run_case(self, case, engine, adapter) -> CaseResult:
        self.cases_run += 1
        engine(case.question)
        if case.answerable:
            return CaseResult(case_id=case.id, outcome=Outcome.CORRECT, sql="select 1", ms=1500.0)
        return CaseResult(case_id=case.id, outcome=Outcome.DEFERRED_CORRECTLY, ms=500.0)

    def run(self, tmp_path: Path, repeats: int = 3, base: Settings | None = None, authz_path: str = "authz.json",
            without_url: str = WITHOUT, with_url: str = WITH):
        return run_measurement(
            base or Settings(), CASES, store_dir=tmp_path, without_url=without_url, with_url=with_url,
            authz_path=authz_path,
            repeats=repeats, source_id="acme", questions_sha256="abc",
            enrich=self.enrich, build=self.build, fetch=self.fetch, harvest=self.harvest, runtime_factory=self.runtime,
            run_case=self.run_case,
        )


def _relationships(store: Path) -> set[str]:
    con = init_store(str(store))
    snapshot = load_snapshot(con, current_version(con, "acme"))
    return {r.id for r in snapshot.relationships}


def _valued_snapshot(region_pii: str | None = None, segment_pii: str | None = "pii") -> Snapshot:
    """`_snapshot`, with `policy.region` and a `policy.segment` whose whole value sets enrichment holds, classified
    `region_pii` and `segment_pii` (by default the segment is one the model took for personal data). Each counts 40
    distinct values: few enough to harvest, too many to be a vocabulary profiling gives codes, so no code the plain
    annotation dropped is owed back when a record clears the column."""
    snapshot = _snapshot()
    for column in snapshot.columns:
        if column.id == "policy.region":
            column.distinct_count, column.pii_level = 40, region_pii
    snapshot.columns.append(Column(id="policy.segment", object_id="policy", name="segment", data_type="text",
                                   distinct_count=40, pii_level=segment_pii))
    return snapshot


class ValuedHarness(Harness):
    """Enrichment that harvests the source's values and saves them with the snapshot they key, as `mnemiq enrich`
    does: the regions of `policy`, classified `region_pii`."""

    def __init__(self, feeds, region_pii: str | None = None, **kwargs) -> None:
        super().__init__(feeds, **kwargs)
        self.source = _Source({("policy", "region"): ["North", "South"], ("policy", "segment"): ["Retail", "Fleet"]})
        self.region_pii = region_pii

    def enrich(self, settings: Settings) -> int:
        self.seen.append(settings)
        self.enriched += 1
        snapshot = _valued_snapshot(self.region_pii)
        rows = harvest_values(self.source, snapshot)
        save_with_values(init_store(settings.store_path), keyed_by_values(snapshot, rows), rows)
        return 0


def _classified(level: str, column_id: str = "policy.region", version: str = "1") -> CertifiedRecord:
    """A certified record stating `column_id`'s personal-data level, by a named certifier: one that lowers a level
    must name who vouched for it, since the level decides whether the column's values are harvested."""
    table, name = column_id.split(".")
    return CertifiedRecord(
        envelope=RecordEnvelope(object_type="column", object_id=column_id, version=version, source_system="verity",
                                provenance=Provenance(status="certified", certifier="data-steward")),
        payload=Column(id=column_id, object_id=table, name=name, data_type="text", pii_level=level),
    )


def _held_values(store: Path) -> tuple[set[tuple[str, str, str]], set[tuple[str, str, str]], str | None]:
    """Every value the store's index holds for the source in any generation, the values of the generation its current
    snapshot is keyed by, and that digest."""
    con = init_store(str(store))
    digest = load_snapshot(con, current_version(con, "acme")).value_index_digest
    held = {tuple(row) for row in con.execute(
        "SELECT object_id, column_name, value_text FROM value_index WHERE source_id = 'acme'").fetchall()}
    current = {tuple(row) for row in con.execute(
        "SELECT object_id, column_name, value_text FROM value_index WHERE source_id = 'acme' "
        "AND generation IS NOT DISTINCT FROM ?", [digest]).fetchall()}
    return held, current, digest


REGIONS = {("policy", "region", "North"), ("policy", "region", "South")}


def test_an_arm_holds_none_of_a_column_its_records_mark_personal(tmp_path):
    """The arms start from a copy of the enriched store, whose value index was harvested under the plain
    classifications. A column the with arm's records mark personal is one `mnemiq enrich` would harvest nothing from:
    so that arm holds none of its values, in any generation, and its snapshot is keyed by what it does hold. The
    without arm, whose records change no classification, holds what enrichment harvested."""
    harness = ValuedHarness({WITHOUT: [], WITH: [_classified("pii")]})
    harness.run(tmp_path)
    _held, without, without_digest = _held_values(tmp_path / "without.duckdb")
    assert without == REGIONS and without_digest == value_index_digest(REGIONS)
    held, current, digest = _held_values(tmp_path / "with.duckdb")
    assert held == set() and current == set() and digest == value_index_digest([])
    assert harness.harvested == []  # nothing the arms hold was read again


def _arm_column(store: Path, column_id: str) -> Column:
    con = init_store(str(store))
    return next(c for c in load_snapshot(con, current_version(con, "acme")).columns if c.id == column_id)


def test_an_arm_holds_no_observed_code_of_a_column_its_records_mark_personal(tmp_path):
    """A column's observed codes are its values too, shown on its card: an arm whose records mark the column personal
    holds none of them in its snapshot, as `mnemiq enrich` would drop them under that record. A code a record states
    is a person's vocabulary, not an observed value, and stays."""
    from mnemiq.contract.values import CodedValue

    stated = CertifiedRecord(
        envelope=RecordEnvelope(object_type="column", object_id="policy.segment", version="1", source_system="verity"),
        payload=Column(id="policy.segment", object_id="policy", name="segment", data_type="text", pii_level="pii",
                       coded_values=[CodedValue(code="R", meaning="Retail")]),
    )
    harness = ValuedHarness({WITHOUT: [], WITH: [_classified("pii"), stated]})
    original = harness.enrich

    def enrich_with_codes(settings):
        original(settings)
        con = init_store(settings.store_path)
        snapshot = load_snapshot(con, current_version(con, "acme"))
        for column in snapshot.columns:
            if column.id == "policy.region":
                column.coded_values = [CodedValue(code="North"), CodedValue(code="South")]
        save_snapshot(con, snapshot.model_copy(update={"version": "v2"}))
        return 0

    harness.enrich = enrich_with_codes
    harness.run(tmp_path)
    assert [c.code for c in _arm_column(tmp_path / "without.duckdb", "policy.region").coded_values] == ["North",
                                                                                                         "South"]
    assert _arm_column(tmp_path / "with.duckdb", "policy.region").coded_values == []
    assert [c.code for c in _arm_column(tmp_path / "with.duckdb", "policy.segment").coded_values] == ["R"]


def test_a_record_lowering_a_level_with_no_certifier_is_refused_rather_than_measured(tmp_path):
    """Enrichment lays an arm's records before the model's classification and the measurement after it, so a record
    lowering a level the model guessed, with no certifier, is kept by one and refused by the other: the measurement
    would misstate it, and refuses the run, naming the column."""
    unattested = CertifiedRecord(
        envelope=RecordEnvelope(object_type="column", object_id="policy.segment", version="1", source_system="verity"),
        payload=Column(id="policy.segment", object_id="policy", name="segment", data_type="text", pii_level="none"),
    )
    harness = ValuedHarness({WITHOUT: [], WITH: [unattested]})
    with pytest.raises(MeasurementRefused, match="policy.segment.*certifier"):
        harness.run(tmp_path)


def test_a_record_clearing_a_vocabulary_column_the_plain_annotation_took_for_personal_is_refused(tmp_path):
    """Profiling gives a small vocabulary its codes, and the model taking the column for personal data drops them; a
    certified record clearing it would keep them in `mnemiq enrich`, which lays it first, but this arm cannot rebuild
    them, their meanings included. Such a run is refused, naming the column, rather than measured; a record that
    states the codes itself is measured."""
    def with_vocabulary(snapshot: Snapshot) -> Snapshot:
        for column in snapshot.columns:
            if column.id == "policy.segment":
                column.distinct_count, column.row_count = 3, 100
        return snapshot

    def harness_for(record):
        harness = ValuedHarness({WITHOUT: [], WITH: [record]})

        def enrich(settings):
            harness.enriched += 1
            snapshot = with_vocabulary(_valued_snapshot())
            rows = harvest_values(harness.source, snapshot)
            save_with_values(init_store(settings.store_path), keyed_by_values(snapshot, rows), rows)
            return 0

        harness.enrich = enrich
        return harness

    with pytest.raises(MeasurementRefused, match="policy.segment.*codes"):
        harness_for(_classified("none", "policy.segment")).run(tmp_path / "cleared")
    from mnemiq.contract.values import CodedValue

    stating = CertifiedRecord(
        envelope=RecordEnvelope(object_type="column", object_id="policy.segment", version="1", source_system="verity",
                                provenance=Provenance(status="certified", certifier="data-steward")),
        payload=Column(id="policy.segment", object_id="policy", name="segment", data_type="text", pii_level="none",
                       coded_values=[CodedValue(code="R", meaning="Retail")]),
    )
    harness_for(stating).run(tmp_path / "stated")
    assert [c.code for c in _arm_column(tmp_path / "stated" / "with.duckdb", "policy.segment").coded_values] == ["R"]


def test_an_unrecognised_level_is_read_as_the_overlay_reads_it_not_as_a_lowering(tmp_path):
    """An attested record stating a level outside the vocabulary is read as the most sensitive, in either order: the
    column is personal in the arm, and nothing is lowered to refuse."""
    harness = ValuedHarness({WITHOUT: [], WITH: [_classified("personal")]})
    harness.run(tmp_path)
    assert _arm_column(tmp_path / "with.duckdb", "policy.region").pii_level == "pii"
    assert _held_values(tmp_path / "with.duckdb")[1] == set()


def test_a_superseded_record_is_not_what_the_arm_is_judged_by(tmp_path):
    """An earlier record lowering the segment's level, then a later one for the same column that states its
    description alone: the overlay lays the last, which states no level, so the model's stands in either order and
    nothing is refused."""
    later = CertifiedRecord(
        envelope=RecordEnvelope(object_type="column", object_id="policy.segment", version="2", source_system="verity"),
        payload=Column(id="policy.segment", object_id="policy", name="segment", data_type="text",
                       description="The policy's market segment."),
    )
    earlier = CertifiedRecord(
        envelope=RecordEnvelope(object_type="column", object_id="policy.segment", version="1", source_system="verity"),
        payload=Column(id="policy.segment", object_id="policy", name="segment", data_type="text", pii_level="none"),
    )
    harness = ValuedHarness({WITHOUT: [], WITH: [earlier, later]})
    harness.run(tmp_path)
    assert _arm_column(tmp_path / "with.duckdb", "policy.segment").pii_level == "pii"


def test_both_arms_read_a_column_they_both_harvest_from_the_one_enrichment(tmp_path):
    """A value the source changes after enrichment, or a read that fails then, is not read by one arm and not the
    other: a column both arms harvest is taken from enrichment's one reading, so the arms differ by the records alone."""
    harness = ValuedHarness({WITHOUT: [], WITH: [_relationship("1")]})
    original = harness.enrich

    def enrich_then_change(settings):
        done = original(settings)
        harness.source.values = {("policy", "region"): ["East"]}  # the source changes after enrichment
        return done

    harness.enrich = enrich_then_change
    harness.run(tmp_path)
    assert _held_values(tmp_path / "without.duckdb")[1] == REGIONS == _held_values(tmp_path / "with.duckdb")[1]
    assert harness.harvested == []


SEGMENTS = {("policy", "segment", "Retail"), ("policy", "segment", "Fleet")}


def test_a_column_an_arms_records_make_harvestable_is_read_from_the_source_for_that_arm_alone(tmp_path):
    """Enrichment took `policy.segment` for personal data, so the plain harvest skipped it; the with arm's records say
    it is not, so `mnemiq enrich` under them would harvest it. That column alone is read, for that arm alone: the
    region both arms harvest comes from enrichment's reading."""
    harness = ValuedHarness({WITHOUT: [], WITH: [_classified("none", "policy.segment")]})
    harness.run(tmp_path)
    assert harness.harvested == ["with"] and harness.harvested_columns == [["policy.segment"]]
    assert _held_values(tmp_path / "without.duckdb")[1] == REGIONS
    _held, current, digest = _held_values(tmp_path / "with.duckdb")
    assert current == REGIONS | SEGMENTS and digest == value_index_digest(REGIONS | SEGMENTS)


def test_a_column_both_arms_records_make_harvestable_is_read_once_for_both(tmp_path):
    """Both feeds vouch that the segment is not personal; only the with feed adds a relationship. The segment is read
    once and both arms hold that reading, so a source that changes between two reads cannot be credited to the
    relationship."""
    harness = ValuedHarness({WITHOUT: [_classified("none", "policy.segment")],
                             WITH: [_classified("none", "policy.segment"), _relationship("1")]})
    original = harness.harvest

    def harvest_then_change(settings, snapshot):
        done = original(settings, snapshot)
        harness.source.values[("policy", "segment")] = ["Changed"]
        return done

    harness.harvest = harvest_then_change
    harness.run(tmp_path)
    assert len(harness.harvested) == 1
    assert _held_values(tmp_path / "without.duckdb")[1] == REGIONS | SEGMENTS == _held_values(tmp_path / "with.duckdb")[1]


def test_a_column_whose_read_the_time_limit_cut_is_recorded_on_the_arm_as_enrichment_records_it(tmp_path):
    """The read of a column the arm's records make harvestable is cut by the enrichment time limit: the arm holds none
    of it, and its snapshot says so with the partial job `mnemiq enrich` saves, as the plain one would."""
    from mnemiq.contract.semantic import Job

    harness = ValuedHarness({WITHOUT: [], WITH: [_classified("none", "policy.segment")]})
    cut = Job(id="enrich:time-limit", source_id="acme", kind="enrich", status="partial", detail="1 statement cut")
    harness.harvest = lambda settings, snapshot: {("policy", "segment"): ([], cut)}
    harness.run(tmp_path)
    con = init_store(str(tmp_path / "with.duckdb"))
    snapshot = load_snapshot(con, current_version(con, "acme"))
    assert [(job.id, job.status, job.detail) for job in snapshot.jobs] == [("enrich:time-limit", "partial",
                                                                             "1 statement cut")]
    assert _held_values(tmp_path / "with.duckdb")[1] == REGIONS


def _cut(detail: str):
    from mnemiq.contract.semantic import Job

    return Job(id="enrich:time-limit", source_id="acme", kind="enrich", status="partial", detail=detail)


def test_a_cut_follows_only_the_column_its_statement_read(tmp_path, monkeypatch):
    """The without arm's records make region and segment harvestable, read through the source enrichment reads; the
    time limit cuts the segment's statement, not the region's. The with arm's records, a newer one marking the segment
    personal again, make the region alone harvestable: it reuses that reading and records no cut."""
    import mnemiq.cli as cli
    from mnemiq.adapters.base import QueryTimedOut
    from mnemiq.enrichment.deadline import EnrichDeadline

    class Source(_Source):
        def execute(self, sql: str, timeout_s=None):
            if "segment" in sql:
                raise QueryTimedOut("canceling statement due to statement timeout")
            return super().execute(sql)

    opened = []

    def enrichment_source(settings):
        opened.append(Path(settings.store_path).stem)
        return None, EnrichDeadline(Source({("policy", "region"): ["North", "South"]}), 600.0)

    monkeypatch.setattr(cli, "_enrichment_source", enrichment_source)
    harness = ValuedHarness({WITHOUT: [_classified("none", "policy.region"), _classified("none", "policy.segment")],
                             WITH: [_classified("none", "policy.region"), _classified("pii", "policy.segment", "2")]},
                            region_pii="pii")
    run_measurement(Settings(), CASES, store_dir=tmp_path, without_url=WITHOUT, with_url=WITH, authz_path="authz.json",
                    repeats=1, source_id="acme", enrich=harness.enrich, build=harness.build, fetch=harness.fetch,
                    runtime_factory=harness.runtime, run_case=harness.run_case)
    assert opened == ["without"]
    jobs = {}
    for arm in ("without", "with"):
        con = init_store(str(tmp_path / f"{arm}.duckdb"))
        jobs[arm] = [(job.id, job.detail) for job in load_snapshot(con, current_version(con, "acme")).jobs]
    assert jobs == {"without": [("enrich:time-limit", "1 statement(s) reached the 600 s limit, reading policy")],
                    "with": []}
    assert _held_values(tmp_path / "with.duckdb")[1] == REGIONS


def test_every_cut_is_recorded_even_where_two_read_alike(tmp_path):
    """Enrichment's own snapshot already records a cut, and the arm's reads of two newly harvestable columns are each
    cut with the same words: all three are recorded, joined as `mnemiq enrich` joins its reads' cuts, none folded into
    another, among the arm's reads or with the snapshot's."""
    harness = ValuedHarness({WITHOUT: [], WITH: [_classified("none", "policy.region"),
                                                 _classified("none", "policy.segment")]}, region_pii="pii")
    original = harness.enrich

    def enrich_with_a_cut(settings):
        original(settings)
        con = init_store(settings.store_path)
        snapshot = load_snapshot(con, current_version(con, "acme"))
        cut = snapshot.model_copy(update={"jobs": [*snapshot.jobs, _cut("1 statement(s) reached the limit")]})
        save_snapshot(con, cut.model_copy(update={"version": "v2"}))
        return 0

    harness.enrich = enrich_with_a_cut
    harness.harvest = lambda settings, snapshot: {(column.object_id, column.name): ([], _cut("1 statement(s) reached "
                                                                                          "the limit"))
                                                  for column in snapshot.columns}
    harness.run(tmp_path)
    con = init_store(str(tmp_path / "with.duckdb"))
    (job,) = [job for job in load_snapshot(con, current_version(con, "acme")).jobs if job.id == "enrich:time-limit"]
    assert job.detail.split("; ") == ["1 statement(s) reached the limit"] * 3


def test_an_arm_takes_the_plain_snapshots_own_generation_alone(tmp_path):
    """The enriched store keeps the previous enrichment's generation beside the current one: an arm takes the values
    of the generation the plain snapshot is keyed by, never the older one's."""
    harness = ValuedHarness({WITHOUT: [], WITH: [_relationship("1")]})
    original = harness.enrich

    def enrich_twice(settings):
        older = _valued_snapshot()
        stale = [("policy", "region", "Gone")]
        save_with_values(init_store(settings.store_path), keyed_by_values(older, stale), stale)
        return original(settings)

    harness.enrich = enrich_twice
    harness.run(tmp_path)
    for arm in ("without", "with"):
        assert _held_values(tmp_path / f"{arm}.duckdb")[1] == REGIONS, arm


def test_an_arm_reads_a_column_its_records_make_harvestable_as_enrichment_reads_its_source(tmp_path, monkeypatch):
    """Unstubbed, that column is read through the source enrichment reads (`cli._enrichment_source`: read-only, every
    statement under the enrichment time limit), with the arm's own settings, and the source is closed after."""
    import mnemiq.cli as cli

    opened = []

    from mnemiq.adapters.base import QueryTimedOut
    from mnemiq.enrichment.deadline import EnrichDeadline

    class Source(_Source):
        """The source enrichment reads, whose read of the region, the first column read, the time limit cuts: the
        segment read after it carries no cut of its own."""

        closed = False

        def execute(self, sql: str, timeout_s=None):
            if "region" in sql:
                raise QueryTimedOut("canceling statement due to statement timeout")
            return super().execute(sql)

        def close(self):
            self.closed = True

    def enrichment_source(settings):
        source = Source({("policy", "segment"): ["Retail", "Fleet"]})
        opened.append((settings, source))
        return None, EnrichDeadline(source, 600.0)  # as `_enrichment_source` wraps it

    monkeypatch.setattr(cli, "_enrichment_source", enrichment_source)
    harness = ValuedHarness({WITHOUT: [], WITH: [_classified("none"), _classified("none", "policy.segment")]},
                            region_pii="pii")
    run_measurement(Settings(), CASES, store_dir=tmp_path, without_url=WITHOUT, with_url=WITH, authz_path="authz.json",
                    repeats=1, source_id="acme", enrich=harness.enrich, build=harness.build, fetch=harness.fetch,
                    runtime_factory=harness.runtime, run_case=harness.run_case)
    (settings, source), = opened
    assert Path(settings.store_path).name == "with.duckdb" and source.closed
    assert _held_values(tmp_path / "with.duckdb")[1] == SEGMENTS
    con = init_store(str(tmp_path / "with.duckdb"))
    (job,) = load_snapshot(con, current_version(con, "acme")).jobs  # the cut, as enrich records it
    assert (job.id, job.status) == ("enrich:time-limit", "partial")
    assert job.detail == "1 statement(s) reached the 600 s limit, reading policy"


def test_a_superset_measurement_keeps_no_values_and_reads_no_source(tmp_path):
    """Enrichment through Superset harvests nothing and keeps nothing: nor does an arm, the values an earlier direct
    run left in the copy included."""
    def refused(settings, snapshot):
        raise AssertionError("a Superset measurement read the source")

    # The with arm's records make the segment harvestable: a Superset arm still reads nothing for it.
    harness = ValuedHarness({WITHOUT: [], WITH: [_classified("none", "policy.segment"), _relationship("1")]})

    def enrich_through_superset(settings):
        harness.enriched += 1
        con = init_store(settings.store_path)
        save_with_values(con, keyed_by_values(_valued_snapshot(), sorted(REGIONS)), sorted(REGIONS))  # a direct run
        save_snapshot(con, _valued_snapshot())  # then Superset's: no digest, the direct run's values still there
        return 0

    harness.enrich, harness.harvest = enrich_through_superset, refused
    harness.run(tmp_path, base=Settings(superset_mcp_url="http://superset.test/mcp"))
    for arm in ("without", "with"):
        held, _current, digest = _held_values(tmp_path / f"{arm}.duckdb")
        assert held == set() and digest is None, arm


def test_a_superset_arm_whose_values_cannot_be_cleared_saves_nothing(tmp_path, monkeypatch):
    """Its snapshot and the clearing are one transaction: a clear that fails leaves the copy as it was copied."""
    import mnemiq.eval.measurement as measurement

    cleared, real_clear = [], measurement.clear_value_index

    def failing_for_the_with_arm(con, source_id):
        cleared.append(source_id)
        if len(cleared) == 2:  # the with arm, whose relationship gives its snapshot a version of its own
            raise RuntimeError("the value index could not be cleared")
        return real_clear(con, source_id)

    monkeypatch.setattr(measurement, "clear_value_index", failing_for_the_with_arm)
    harness = ValuedHarness({WITHOUT: [], WITH: [_relationship("1")]})
    with pytest.raises(RuntimeError, match="could not be cleared"):
        harness.run(tmp_path, base=Settings(superset_mcp_url="http://superset.test/mcp"))
    enriched, arm = (init_store(str(tmp_path / f"{name}.duckdb")) for name in ("enriched", "with"))
    assert current_version(arm, "acme") == current_version(enriched, "acme")


def test_both_arms_answer_from_one_enrichment(tmp_path):
    harness = Harness({WITHOUT: [], WITH: [_relationship("sha256:new")]})
    harness.run(tmp_path)
    assert harness.enriched == 1
    assert sorted(harness.built) == ["with.duckdb", "without.duckdb"]
    assert _relationships(tmp_path / "without.duckdb") == set()
    assert _relationships(tmp_path / "with.duckdb") == {"claim_to_policy"}


def test_the_with_arm_differs_by_exactly_the_feeds_extra_records(tmp_path):
    run = Harness({WITHOUT: [], WITH: [_relationship("sha256:new")]}).run(tmp_path).to_json()
    without = {tuple(ref) for ref in run["arms"]["without"]["certified_refs"]}
    with_ = {tuple(ref) for ref in run["arms"]["with"]["certified_refs"]}
    assert with_ - without == {("relationship", "claim_to_policy", "sha256:new")}
    assert without - with_ == set()


def test_a_with_feed_that_adds_nothing_is_refused(tmp_path):
    # A feed that could not be read answers what `/open` answers, fail-soft; measured, the batch
    # would read as having no effect.
    same = [_relationship("sha256:certified")]
    with pytest.raises(MeasurementRefused, match="adds nothing"):
        Harness({WITHOUT: same, WITH: same}).run(tmp_path)


def test_each_case_is_answered_repeats_times_per_arm(tmp_path):
    harness = Harness({WITHOUT: [], WITH: [_relationship("sha256:new")]})
    run = harness.run(tmp_path, repeats=3).to_json()
    assert harness.cases_run == len(CASES) * 3 * 2
    for arm in ("without", "with"):
        assert [len(case["repeats"]) for case in run["arms"][arm]["cases"]] == [3, 3]


def test_seconds_and_tokens_are_recorded_per_answer(tmp_path):
    run = Harness({WITHOUT: [], WITH: [_relationship("sha256:new")]}).run(tmp_path).to_json()
    answered, declined = run["arms"]["with"]["cases"]
    assert answered["repeats"][0] == {"outcome": "correct", "seconds": 1.5, "prompt_tokens": 100,
                                      "completion_tokens": 10, "sql": "select 1"}
    # Each answer's own tokens, not the runtime's running total.
    assert [r["prompt_tokens"] for r in answered["repeats"] + declined["repeats"]] == [100] * 6
    assert declined["repeats"][0]["sql"] is None
    assert declined["repeats"][0]["outcome"] == "deferred_correctly"


def test_the_results_file_has_its_shape(tmp_path):
    run = Harness({WITHOUT: [], WITH: [_relationship("sha256:new")]}).run(tmp_path).to_json()
    assert run["version"] == 1
    assert run["repeats"] == 3
    assert run["questions_sha256"] == "abc"
    assert set(run) >= {"model", "profile", "mode", "dialect", "engine_commit", "arms"}
    assert run["arms"]["without"]["records_url"] == WITHOUT
    assert run["arms"]["with"]["records_url"] == WITH
    assert [case["case_id"] for case in run["arms"]["without"]["cases"]] == ["held_out_01", "held_out_33"]
    assert [case["answerable"] for case in run["arms"]["with"]["cases"]] == [True, False]


def test_an_unreadable_feed_is_refused(tmp_path):
    # A "without" feed that could not be read serves nothing; measured, the whole certified corpus
    # would count as the batch's records, and the run would measure losing it.
    harness = Harness({WITHOUT: [], WITH: [_relationship("sha256:certified"), _relationship("sha256:new")]},
                      unreadable=frozenset({WITHOUT}))
    with pytest.raises(MeasurementRefused, match="could not be read"):
        harness.run(tmp_path)


def test_a_feed_url_is_recorded_and_refused_without_its_credentials(tmp_path):
    # Each arm still reads its feed at the URL as given; the record, and a refusal naming a feed, show it without its
    # user, password or key.
    without = "http://reader:pw-feed@verity.test/api/semantic/records/open"
    with_ = "http://verity.test/api/proposals/measurements/m1/records?token=token-feed"
    harness = Harness({without: [], with_: [_relationship("sha256:new")]})
    run = harness.run(tmp_path / "read", without_url=without, with_url=with_).to_json()
    assert run["arms"]["without"]["records_url"] == WITHOUT
    assert run["arms"]["with"]["records_url"] == WITH
    assert "pw-feed" not in json.dumps(run) and "token-feed" not in json.dumps(run)
    assert {s.verity_records_url for s in harness.seen} >= {without, with_}
    unreadable = Harness({without: [], with_: [_relationship("sha256:new")]}, unreadable=frozenset({without}))
    with pytest.raises(MeasurementRefused, match="could not be read") as refused:
        unreadable.run(tmp_path / "refused", without_url=without, with_url=with_)
    assert WITHOUT in str(refused.value) and "pw-feed" not in str(refused.value)


def test_a_padded_feed_url_is_recorded_and_refused_as_the_url_setting_it_is(tmp_path):
    # A stray space before the scheme: read as a DSN, ` http` is no web scheme, and the user before its `@` was kept.
    without = " http://tok-user-feed@verity.test/api/semantic/records/open "
    harness = Harness({without: [], WITH: [_relationship("sha256:new")]})
    run = harness.run(tmp_path / "read", without_url=without, with_url=WITH).to_json()
    assert run["arms"]["without"]["records_url"] == WITHOUT and "tok-user-feed" not in json.dumps(run)
    unreadable = Harness({without: [], WITH: [_relationship("sha256:new")]}, unreadable=frozenset({without}))
    with pytest.raises(MeasurementRefused, match="could not be read") as refused:
        unreadable.run(tmp_path / "refused", without_url=without, with_url=WITH)
    assert WITHOUT in str(refused.value) and "tok-user-feed" not in str(refused.value)


def test_each_arm_uses_its_own_store_and_no_deployment_state(tmp_path):
    # A deployment's control database holds the version pointer the runtime answers from and the
    # shared cache; its log and suggestion paths are outside the run. None of them may reach an arm.
    elsewhere = tmp_path / "deployment"
    base = Settings(control_dsn="postgresql://deployment.test/control",
                    answer_log_path=str(elsewhere / "answers.jsonl"),
                    binding_suggestions_path=str(elsewhere / "suggestions.json"))
    harness = Harness({WITHOUT: [], WITH: [_relationship("sha256:new")]})
    harness.run(tmp_path / "run", base=base)
    assert harness.seen
    for settings in harness.seen:
        assert settings.control_dsn is None
        assert settings.answer_log_path is None
        assert settings.binding_suggestions_path is None
        assert Path(settings.store_path).parent == tmp_path / "run"


def test_the_run_names_the_profile_model_and_mode_that_answered(tmp_path):
    # The environment's model is not the one that answered: the profile's is.
    run = Harness({WITHOUT: [], WITH: [_relationship("sha256:new")]}).run(
        tmp_path, base=Settings(llm_model="environment-model")).to_json()
    assert run["model"] == "qwen2.5-coder-32b"
    assert run["profile"] == "mnemiq-qwen32b"
    assert run["profile_version"] == "sha256:profile"
    assert run["mode"] == "instant"


def test_a_run_with_no_access_policy_is_refused(tmp_path):
    # With none, every answer is refused in both arms, and the batch would read as needed by no question.
    with pytest.raises(MeasurementRefused, match="access policy"):
        Harness({WITHOUT: [], WITH: [_relationship("sha256:new")]}).run(tmp_path, authz_path="")


def test_the_arms_take_turns(tmp_path):
    # A model server warms up and caches: an arm that always answered second would look faster.
    harness = Harness({WITHOUT: [], WITH: [_relationship("sha256:new")]})
    harness.run(tmp_path, repeats=3)
    pairs = [tuple(harness.answered[i:i + 2]) for i in range(0, len(harness.answered), 2)]
    assert len(pairs) == len(CASES) * 3
    assert all(sorted(pair) == ["with", "without"] for pair in pairs)
    assert [pair[0] for pair in pairs[:2]] == ["without", "with"]
    assert sum(pair[0] == "with" for pair in pairs) == len(pairs) // 2


def test_arms_on_different_models_are_refused(tmp_path):
    class TwoModels(Harness):
        def runtime(self, settings):
            runtime = super().runtime(settings)
            if Path(settings.store_path).stem == "with":
                runtime.profiles = {"mnemiq-qwen32b": SimpleNamespace(
                    version="sha256:profile", settings=Settings(llm_model="another-model"))}
            return runtime

    with pytest.raises(MeasurementRefused, match="different profiles, models or modes"):
        TwoModels({WITHOUT: [], WITH: [_relationship("sha256:new")]}).run(tmp_path)

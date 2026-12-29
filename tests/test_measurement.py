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
from mnemiq.contract import Column, EvaluationCase, Example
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


def _model(levels: dict[str, str | None]) -> dict[str, str]:
    """What the model answers for `policy`: each named column's personal-data level (none where it says None)."""
    return {"policy": json.dumps({"columns": [
        {"name": name, "description": f"The policy's {name}.",
         "semantic_type": "identifier" if name.endswith("_id") else "code", "pii_level": level or "none"}
        for name, level in levels.items()]})}


def _enrich_as_enrich_does(settings: Settings, recorder, profile: Snapshot, replies: dict[str, str], source,
                           dictionary=None, metrics=None, model=None, concurrency: int = 1) -> Snapshot:
    """The plain enrichment, as `mnemiq enrich` runs it with no record: the profile handed to the recorder, the records
    (none) laid, the model's answers (`replies`, or `model`'s) recorded, the dictionary's last word, its values harvested
    and saved."""
    from mnemiq.cli import _lay_records_and_annotate
    from mnemiq.enrichment.enricher import FakeEnricher

    recorder.profiled(profile, metrics=metrics, dictionary=dictionary, dialect="duckdb")
    plain = _lay_records_and_annotate(profile, CertifiedSet(records=[], available=True), metrics=metrics,
                                      dictionary=dictionary, dialect="duckdb",
                                      enricher_for=lambda: recorder.recording(model or FakeEnricher(replies)),
                                      retriever_for=lambda laid: None, concurrency=concurrency)
    rows = harvest_values(source, plain)
    plain = keyed_by_values(plain, rows)
    save_with_values(init_store(settings.store_path), plain, rows)
    return plain


class Harness:
    """The stubs a run is given, and what they saw. Its enrichment profiles `_snapshot` and the model says nothing."""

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
        self.replies: dict[str, str] = {}
        self.dictionary = None
        self.metrics = None
        self.model = None  # the model enrichment asks, when not one answering `replies`
        self.concurrency = 1

    def profile(self) -> Snapshot:
        return _snapshot()

    def enrich(self, settings: Settings, recorder) -> int:
        self.seen.append(settings)
        self.enriched += 1
        _enrich_as_enrich_does(settings, recorder, self.profile(), self.replies, self.source, self.dictionary,
                               self.metrics, self.model, self.concurrency)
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


def _profile(segment_codes: list | None = None) -> Snapshot:
    """`_snapshot` as profiled, before any record or the model: `policy.region` and a `policy.segment` whose whole value
    sets enrichment holds (40 distinct each), the segment with `segment_codes` its profile observed."""
    snapshot = _snapshot()
    for column in snapshot.columns:
        if column.id == "policy.region":
            column.distinct_count = 40
    snapshot.columns.append(Column(id="policy.segment", object_id="policy", name="segment", data_type="text",
                                   distinct_count=40, coded_values=list(segment_codes or [])))
    return snapshot


class ValuedHarness(Harness):
    """Enrichment over `_profile`, its values the source's regions and segments, the model classifying the region
    `region_pii` and the segment `segment_pii` (by default the segment is one it takes for personal data)."""

    def __init__(self, feeds, region_pii: str | None = None, segment_pii: str | None = "pii", segment_codes=None,
                 **kwargs) -> None:
        super().__init__(feeds, **kwargs)
        self.source = _Source({("policy", "region"): ["North", "South"], ("policy", "segment"): ["Retail", "Fleet"]})
        self.replies = _model({"policy_id": None, "region": region_pii, "segment": segment_pii})
        self.segment_codes = segment_codes

    def profile(self) -> Snapshot:
        return _profile(self.segment_codes)


def _classified(level: str, column_id: str = "policy.region", version: str = "1", *, attested: bool = True,
                **stated) -> CertifiedRecord:
    """A certified record stating `column_id`'s personal-data level (and `stated`), by a named certifier unless not
    `attested`."""
    table, name = column_id.split(".")
    provenance = Provenance(status="certified", certifier="data-steward") if attested else None
    payload = {"id": column_id, "object_id": table, "name": name, "data_type": "text", "pii_level": level, **stated}
    return CertifiedRecord(
        envelope=RecordEnvelope(object_type="column", object_id=column_id, version=version, source_system="verity",
                                provenance=provenance),
        payload=Column(**payload),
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


def _arm_snapshot(store: Path) -> Snapshot:
    con = init_store(str(store))
    return load_snapshot(con, current_version(con, "acme"))


def _arm_column(store: Path, column_id: str) -> Column:
    return next(c for c in _arm_snapshot(store).columns if c.id == column_id)


REGIONS = {("policy", "region", "North"), ("policy", "region", "South")}
SEGMENTS = {("policy", "segment", "Retail"), ("policy", "segment", "Fleet")}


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


def _as_enrichment_builds_it(harness: ValuedHarness, records: list[CertifiedRecord]) -> Snapshot:
    """What `mnemiq enrich` builds from the same profile under `records`, the model answering as it did: the records
    laid first, then the model, then the dictionary."""
    from mnemiq.cli import _lay_records_and_annotate
    from mnemiq.enrichment.enricher import FakeEnricher

    return _lay_records_and_annotate(harness.profile(), CertifiedSet(records=records, available=True), metrics=None,
                                     dictionary=harness.dictionary, dialect="duckdb",
                                     enricher_for=lambda: FakeEnricher(harness.replies), retriever_for=lambda laid: None,
                                     concurrency=1)


def _meaning(snapshot: Snapshot) -> dict[str, tuple]:
    """Each column's level, type and codes (each with its meaning and where the meaning came from)."""
    return {column.id: (column.pii_level, column.semantic_type,
                        [(code.code, code.meaning, code.source) for code in column.coded_values])
            for column in snapshot.columns}


def _clearing_a_vocabulary():
    from mnemiq.contract.values import CodedValue

    return {"segment_codes": [CodedValue(code="R", meaning="Retail", source="lookup"),
                              CodedValue(code="F", meaning="Fleet", source="lookup")]}


@pytest.mark.parametrize("records,harness_kwargs", [
    # an unattested record lowering a level the model would guess: enrichment lays it first, so it stands
    ([_classified("none", "policy.segment", attested=False)], {}),
    # an unrecognised level, unattested, where the model says phi: laid first, it reads as pii and stands
    ([_classified("personal", "policy.segment", attested=False)], {"segment_pii": "phi"}),
    # clearing a column whose profiled codes (and their lookup meanings) the model's classification would drop
    ([_classified("none", "policy.segment")], _clearing_a_vocabulary()),
], ids=["unattested-lowering", "unrecognised-level", "cleared-vocabulary"])
def test_an_arm_is_what_enrichment_builds_under_its_records(tmp_path, records, harness_kwargs):
    """The arm is built as `mnemiq enrich` builds a snapshot under its records, from the profile, the records laid
    before the model and the model's answers replayed: its levels, types, codes and their meanings are enrichment's,
    whichever way laying the records after the model would have read them."""
    harness = ValuedHarness({WITHOUT: [], WITH: records}, **harness_kwargs)
    harness.run(tmp_path)
    assert _meaning(_arm_snapshot(tmp_path / "with.duckdb")) == _meaning(_as_enrichment_builds_it(harness, records))


def test_an_arms_codes_take_the_dictionarys_last_word_as_enrichment_does(tmp_path):
    """A record states a code's meaning and the operator's dictionary another: enrichment applies the dictionary after
    the records and the model, so the arm's meaning is the dictionary's, as enrichment's is."""
    from mnemiq.contract.values import CodedValue
    from mnemiq.enrichment.dictionary import ColumnEntry, DataDictionary

    harness = ValuedHarness({WITHOUT: [], WITH: [_classified("none", "policy.segment",
                                                             coded_values=[CodedValue(code="R", meaning="Retail")])]})
    harness.dictionary = DataDictionary(columns={"policy.segment": ColumnEntry(codes={"R": "Residential"})})
    harness.run(tmp_path)
    (code,) = _arm_column(tmp_path / "with.duckdb", "policy.segment").coded_values
    assert (code.code, code.meaning) == ("R", "Residential")
    assert _meaning(_arm_snapshot(tmp_path / "with.duckdb")) == _meaning(
        _as_enrichment_builds_it(harness, harness.feeds[WITH]))


def test_an_arm_holds_no_observed_code_of_a_column_its_records_mark_personal(tmp_path):
    """A column's observed codes are its values too, shown on its card: an arm whose records mark the column personal
    holds none of them, as enrichment drops them under that record. A code a record states is a person's vocabulary,
    not an observed value, and stays."""
    from mnemiq.contract.values import CodedValue

    harness = ValuedHarness({WITHOUT: [], WITH: [
        _classified("pii", "policy.segment"),
    ]}, segment_pii=None, segment_codes=[CodedValue(code="R"), CodedValue(code="F")])
    harness.run(tmp_path)
    assert [c.code for c in _arm_column(tmp_path / "without.duckdb", "policy.segment").coded_values] == ["R", "F"]
    assert _arm_column(tmp_path / "with.duckdb", "policy.segment").coded_values == []


def test_both_arms_read_a_column_they_both_harvest_from_the_one_enrichment(tmp_path):
    """A value the source changes after enrichment, or a read that fails then, is not read by one arm and not the
    other: a column both arms harvest is taken from enrichment's one reading, so the arms differ by the records alone."""
    harness = ValuedHarness({WITHOUT: [], WITH: [_relationship("1")]})
    original = harness.enrich

    def enrich_then_change(settings, recorder):
        done = original(settings, recorder)
        harness.source.values = {("policy", "region"): ["East"]}  # the source changes after enrichment
        return done

    harness.enrich = enrich_then_change
    harness.run(tmp_path)
    assert _held_values(tmp_path / "without.duckdb")[1] == REGIONS == _held_values(tmp_path / "with.duckdb")[1]
    assert harness.harvested == []


def test_a_column_an_arms_records_make_harvestable_is_read_from_the_source_for_that_arm_alone(tmp_path):
    """The model took `policy.segment` for personal data, so the plain harvest skipped it; the with arm's records say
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


def _cut(detail: str):
    from mnemiq.contract.semantic import Job

    return Job(id="enrich:time-limit", source_id="acme", kind="enrich", status="partial", detail=detail)


def test_a_column_whose_read_the_time_limit_cut_is_recorded_on_the_arm_as_enrichment_records_it(tmp_path):
    """The read of a column the arm's records make harvestable is cut by the enrichment time limit: the arm holds none
    of it, and its snapshot says so with the partial job `mnemiq enrich` saves, as the plain one would."""
    harness = ValuedHarness({WITHOUT: [], WITH: [_classified("none", "policy.segment")]})
    harness.harvest = lambda settings, snapshot: {("policy", "segment"): ([], _cut("1 statement cut"))}
    harness.run(tmp_path)
    jobs = [(job.id, job.status, job.detail) for job in _arm_snapshot(tmp_path / "with.duckdb").jobs
            if job.id == "enrich:time-limit"]
    assert jobs == [("enrich:time-limit", "partial", "1 statement cut")]
    assert _held_values(tmp_path / "with.duckdb")[1] == REGIONS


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
    jobs = {arm: [(job.id, job.detail) for job in _arm_snapshot(tmp_path / f"{arm}.duckdb").jobs
                  if job.id == "enrich:time-limit"] for arm in ("without", "with")}
    assert jobs == {"without": [("enrich:time-limit", "1 statement(s) reached the 600 s limit, reading policy")],
                    "with": []}
    assert _held_values(tmp_path / "with.duckdb")[1] == REGIONS


def test_every_cut_is_recorded_even_where_two_read_alike(tmp_path):
    """Enrichment's own snapshot records a cut, which each arm carries (its reads are the arm's too), and the arm's
    reads of two newly harvestable columns are each cut with the same words: all three are recorded, joined as
    `mnemiq enrich` joins its reads' cuts, none folded into another."""
    harness = ValuedHarness({WITHOUT: [], WITH: [_classified("none", "policy.region"),
                                                 _classified("none", "policy.segment")]}, region_pii="pii")
    original = harness.enrich

    def enrich_with_a_cut(settings, recorder):
        original(settings, recorder)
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
    (job,) = [job for job in _arm_snapshot(tmp_path / "with.duckdb").jobs if job.id == "enrich:time-limit"]
    assert job.detail.split("; ") == ["1 statement(s) reached the limit"] * 3
    (plain,) = [job for job in _arm_snapshot(tmp_path / "without.duckdb").jobs if job.id == "enrich:time-limit"]
    assert plain.detail == "1 statement(s) reached the limit"  # an arm with no read of its own carries the plain cut


def test_an_arm_takes_the_plain_snapshots_own_generation_alone(tmp_path):
    """The enriched store keeps the previous enrichment's generation beside the current one: an arm takes the values
    of the generation the plain snapshot is keyed by, never the older one's."""
    harness = ValuedHarness({WITHOUT: [], WITH: [_relationship("1")]})
    original = harness.enrich

    def enrich_twice(settings, recorder):
        older = _profile()
        stale = [("policy", "region", "Gone")]
        save_with_values(init_store(settings.store_path), keyed_by_values(older, stale), stale)
        return original(settings, recorder)

    harness.enrich = enrich_twice
    harness.run(tmp_path)
    for arm in ("without", "with"):
        assert _held_values(tmp_path / f"{arm}.duckdb")[1] == REGIONS, arm


def test_an_arm_reads_a_column_its_records_make_harvestable_as_enrichment_reads_its_source(tmp_path, monkeypatch):
    """Unstubbed, that column is read through the source enrichment reads (`cli._enrichment_source`: read-only, every
    statement under the enrichment time limit), with the arm's own settings, and the source is closed after."""
    import mnemiq.cli as cli
    from mnemiq.adapters.base import QueryTimedOut
    from mnemiq.enrichment.deadline import EnrichDeadline

    opened = []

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
    (job,) = [job for job in _arm_snapshot(tmp_path / "with.duckdb").jobs if job.id == "enrich:time-limit"]
    assert job.status == "partial" and job.detail == "1 statement(s) reached the 600 s limit, reading policy"


def test_a_superset_measurement_keeps_no_values_and_reads_no_source(tmp_path):
    """Enrichment through Superset harvests nothing and keeps nothing: nor does an arm, the values an earlier direct
    run left in the copy included, though its records make a column harvestable."""
    def refused(settings, snapshot):
        raise AssertionError("a Superset measurement read the source")

    harness = ValuedHarness({WITHOUT: [], WITH: [_classified("none", "policy.segment"), _relationship("1")]})

    def enrich_through_superset(settings, recorder):
        from mnemiq.cli import _lay_records_and_annotate
        from mnemiq.enrichment.enricher import FakeEnricher

        harness.enriched += 1
        con = init_store(settings.store_path)
        save_with_values(con, keyed_by_values(_profile(), sorted(REGIONS)), sorted(REGIONS))  # a direct run's values
        recorder.profiled(_profile(), metrics=None, dictionary=None, dialect="postgres")
        plain = _lay_records_and_annotate(_profile(), CertifiedSet(records=[], available=True), metrics=None,
                                          dictionary=None, dialect="postgres",
                                          enricher_for=lambda: recorder.recording(FakeEnricher(harness.replies)),
                                          retriever_for=lambda laid: None, concurrency=1)
        save_snapshot(con, plain)  # then Superset's: no digest, the direct run's values still there
        return 0

    harness.enrich, harness.harvest = enrich_through_superset, refused
    harness.run(tmp_path, base=Settings(superset_mcp_url="http://superset.test/mcp"))
    for arm in ("without", "with"):
        held, _current, digest = _held_values(tmp_path / f"{arm}.duckdb")
        assert held == set() and digest is None, arm


def test_a_superset_arm_carries_what_the_time_limit_cut_in_enrichments_reads(tmp_path):
    """Through Superset too, enrichment's reads are each arm's: a cut the plain snapshot records, each arm records."""
    harness = ValuedHarness({WITHOUT: [], WITH: [_relationship("1")]})
    original = harness.enrich

    def enrich_with_a_cut(settings, recorder):
        original(settings, recorder)
        con = init_store(settings.store_path)
        plain = load_snapshot(con, current_version(con, "acme"))
        save_snapshot(con, plain.model_copy(update={"version": "v2", "jobs": [*plain.jobs, _cut("1 statement cut")]}))
        return 0

    harness.enrich = enrich_with_a_cut
    harness.run(tmp_path, base=Settings(superset_mcp_url="http://superset.test/mcp"))
    for arm in ("without", "with"):
        jobs = [(job.id, job.detail) for job in _arm_snapshot(tmp_path / f"{arm}.duckdb").jobs
                if job.id == "enrich:time-limit"]
        assert jobs == [("enrich:time-limit", "1 statement cut")], arm


def test_the_recorder_keeps_the_profile_as_it_was_handed():
    """`mnemiq enrich` goes on with the snapshot it handed over: the profile the arms are built from is the one handed."""
    from mnemiq.eval.measurement import EnrichRecorder

    recorder, profile = EnrichRecorder(), _profile()
    recorder.profiled(profile, metrics=None, dictionary=None, dialect="duckdb")
    profile.columns[0].pii_level = "pii"
    assert recorder.profile.columns[0].pii_level is None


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


@pytest.mark.parametrize("phase", ["enrich_facts", "enrich_examples"])
def test_a_measurement_with_a_model_phase_it_cannot_replay_is_refused(tmp_path, phase):
    """Each arm replays the model's column annotation; table facts and examples it does not replay (examples also read
    the source), so a run with either on is refused before anything is enriched."""
    harness = ValuedHarness({WITHOUT: [], WITH: [_relationship("1")]})
    with pytest.raises(MeasurementRefused, match=phase.split("_")[1]):
        harness.run(tmp_path, base=Settings(**{phase: True}))
    assert harness.enriched == 0


def _semantic_jobs(store: Path) -> dict[str, tuple[str, str | None]]:
    return {job.id: (job.status, job.detail) for job in _arm_snapshot(store).jobs if job.kind == "semantic"}


class _Failing:
    """A model whose every call fails."""

    def annotate(self, table, facts, grounding=""):
        raise RuntimeError("the endpoint is down")


class _Pooled:
    """A model asked through `annotate_tables`, as `LLMEnricher` is at a concurrency above 1: answering `replies`, or
    failing as a pool."""

    def __init__(self, replies: dict[str, str] | None) -> None:
        from mnemiq.enrichment.enricher import FakeEnricher

        self._fake = FakeEnricher(replies or {})
        self._fails = replies is None

    def annotate(self, table, facts, grounding=""):
        raise AssertionError("asked per table where it answers as a pool")

    def annotate_tables(self, requests, concurrency=1):
        if self._fails:
            raise TimeoutError("the pool stopped")
        return [self._fake.annotate(table, facts, grounding) for table, facts, grounding in requests]


class _PerTable:
    """A model with no `annotate_tables`, asked per table whatever the concurrency."""

    def __init__(self, replies: dict[str, str]) -> None:
        from mnemiq.enrichment.enricher import FakeEnricher

        self._fake = FakeEnricher(replies)

    def annotate(self, table, facts, grounding=""):
        return self._fake.annotate(table, facts, grounding)


@pytest.mark.parametrize("model,concurrency,region", [
    (lambda replies: _Failing(), 1, None),
    (lambda replies: _Pooled(replies), 2, "pii"),
    (lambda replies: _Pooled(None), 2, None),
    (lambda replies: _PerTable(replies), 2, "pii"),
], ids=["per-table-call-fails", "pool-answers", "pool-fails", "no-pool-at-concurrency-2"])
def test_an_arm_takes_each_tables_answer_as_enrichment_took_it(tmp_path, model, concurrency, region):
    """However enrichment asked the model, each table through its own call or every table through one pool, and
    whether the call answered or failed, the arm takes that answer: the levels the model gave, or the failed call's
    job, as the plain enrichment saved them."""
    harness = ValuedHarness({WITHOUT: [], WITH: [_relationship("1")]}, region_pii="pii")
    harness.model, harness.concurrency = model(harness.replies), concurrency
    harness.run(tmp_path)
    plain = _semantic_jobs(tmp_path / "enriched.duckdb")
    for arm in ("without", "with"):
        assert _semantic_jobs(tmp_path / f"{arm}.duckdb") == plain, arm
        assert _arm_column(tmp_path / f"{arm}.duckdb", "policy.region").pii_level == region, arm
    if region is None:
        assert {status for status, _detail in plain.values()} == {"failed"}


def test_a_metrics_file_that_cannot_apply_under_an_arms_records_is_refused(tmp_path):
    """Enrichment under the with feed would fail: its certified relationship is one the metrics file also defines, and
    the file may not replace it. The arm is refused, saying so, rather than built some other way."""
    from mnemiq.enrichment.metrics_file import ImportedSemantics

    harness = ValuedHarness({WITHOUT: [], WITH: [_relationship("1")]})
    harness.metrics = ImportedSemantics(metrics=(), dimensions=(), relationships=(_relationship("1").payload,))
    with pytest.raises(MeasurementRefused, match="with: the metrics file does not apply under its records: "
                                                 "relationship 'claim_to_policy' is already in the snapshot"):
        harness.run(tmp_path)


def test_an_arm_is_refused_where_enrichment_recorded_no_answer_for_a_table(tmp_path):
    """A table the recorded run holds no answer for would read, rebuilt, as a call that failed: refused instead."""
    from mnemiq.enrichment.enricher import FakeEnricher

    harness = ValuedHarness({WITHOUT: [], WITH: [_relationship("1")]})
    harness.model = FakeEnricher(harness.replies)

    def enrich_unrecorded(settings, recorder):
        recorder.recording = lambda enricher: enricher  # the model asked, its answers never kept
        return Harness.enrich(harness, settings, recorder)

    harness.enrich = enrich_unrecorded
    with pytest.raises(MeasurementRefused, match="without: enrichment recorded no answer from the model for claim, "
                                                 "policy"):
        harness.run(tmp_path)


def test_a_measurement_whose_enrichment_recorded_no_profile_is_refused(tmp_path):
    harness = ValuedHarness({WITHOUT: [], WITH: [_relationship("1")]})

    def enrich_unrecorded(settings, recorder):
        save_snapshot(init_store(settings.store_path), _snapshot())
        return 0

    harness.enrich = enrich_unrecorded
    with pytest.raises(MeasurementRefused, match="enrich recorded no profile"):
        harness.run(tmp_path)


def test_enrich_hands_a_recorder_its_profile_and_the_models_answers(tmp_path, monkeypatch):
    """Through `mnemiq enrich` itself: the recorder is handed the snapshot as profiled and grounded, before any record
    or the model, and each table's annotation as the model gave it; replayed, the annotation is the same."""
    import duckdb

    import mnemiq.enrichment.enricher as enricher_module
    from mnemiq.cli import _cmd_enrich
    from mnemiq.eval.measurement import EnrichRecorder

    source = tmp_path / "src.duckdb"
    duckdb.connect(str(source)).execute("CREATE TABLE policy (policy_id INTEGER, region TEXT); "
                                        "INSERT INTO policy VALUES (1, 'North'), (2, 'South')").close()
    manifest = tmp_path / "sources.json"
    manifest.write_text(json.dumps([{"id": "acme", "kind": "duckdb", "target": str(source), "catalog": "src",
                                     "schema": "main"}]))
    replies = _model({"policy_id": None, "region": "pii"})
    monkeypatch.setattr(enricher_module, "LLMEnricher", lambda client: enricher_module.FakeEnricher(replies))
    recorder = EnrichRecorder()
    # The model is the fake above: the client is built and never called.
    settings = Settings(sources_path=str(manifest), store_path=str(tmp_path / "store.duckdb"), llm_window_check=False,
                        llm_base_url="http://127.0.0.1:9/v1", llm_api_key="x", llm_model="m")
    assert _cmd_enrich(settings, recorder=recorder) == 0
    region = next(c for c in recorder.profile.columns if c.id == "policy.region")
    assert region.pii_level is None and region.description is None  # before the model
    (table, answer), = recorder.answers.items()
    assert table == "policy" and {c.name: c.pii_level for c in answer.columns} == {"policy_id": "none", "region": "pii"}
    assert recorder.replay().annotate("policy", [], "") is answer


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


@pytest.mark.parametrize("arm", [WITHOUT, WITH])
def test_a_feed_that_certifies_an_example_is_refused(tmp_path, arm):
    # Enrichment runs one against the source as it lays it. An arm is built with none, so one would measure as no effect.
    example = CertifiedRecord(
        envelope=RecordEnvelope(object_type="example", object_id="claims", version="1", source_system="verity"),
        payload=Example(question="How many claims?", sql="SELECT count(*) FROM claim", tables=["claim"], object_id="claim"))
    feeds = {WITHOUT: [], WITH: [_relationship("sha256:new")]}
    feeds[arm] = [*feeds[arm], example]
    with pytest.raises(MeasurementRefused, match="1 example.s., claims"):
        Harness(feeds).run(tmp_path)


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

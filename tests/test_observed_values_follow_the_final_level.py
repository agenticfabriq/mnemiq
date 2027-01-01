"""What a snapshot keeps of the values enrichment read follows each column's final level.

Profiling and grounding read values before anything has said which columns are personal: a column's codes, the
partitions of a two-valued one, and the names a label column, a sibling or a lookup table's, gives another column's
codes. The certified records, the operator's metrics and the model classify the columns after. So what was read is
settled once every level is known, in one run and under `--add`, where a kept table's columns can be classified later.

The sources are SQLite, read by the real profiling and grounding; the model is scripted: the columns it is given are
personal, every other is not.
"""

from __future__ import annotations

import json
import sqlite3

import pytest

from mnemiq.adapters.sqlite import SQLiteAdapter
from mnemiq.authz.grants import GrantSet
from mnemiq.cli import _cmd_enrich, _lay_records_and_annotate
from mnemiq.config import Settings
from mnemiq.contract import CodedValue
from mnemiq.contract.records import CertifiedRecord
from mnemiq.enrichment.certified import CertifiedSet, apply_certified_set
from mnemiq.enrichment.dictionary import ColumnEntry, DataDictionary
from mnemiq.enrichment.grounding import ground_codes
from mnemiq.enrichment.pipeline import content_version, enrich_structural
from mnemiq.enrichment.proposals import ColumnAnnotation, TableAnnotation
from mnemiq.enrichment.semantic import enrich_semantic
from mnemiq.semantic.cards import build_cards
from mnemiq.semantic.withheld import filtered_scoped
from mnemiq.sql.policy import build_access_policy
from mnemiq.store.bootstrap import init_store
from mnemiq.store.snapshot_store import current_version, load_snapshot, save_snapshot

PEOPLE = ("Ada Example", "Bo Example")

# A claim's handler, named beside it: `handler` holds a code, `handler_name` who that is.
SIBLING = """
CREATE TABLE claim (id INTEGER PRIMARY KEY, handler TEXT, handler_name TEXT);
INSERT INTO claim VALUES (1, 'H1', 'Ada Example'), (2, 'H2', 'Bo Example'), (3, 'H1', 'Ada Example'),
                         (4, 'H2', 'Bo Example'), (5, 'H1', 'Ada Example');
"""
# The same, the names in a table of their own that `claim.handler_id` points to.
LOOKUP = """
CREATE TABLE handler (handler_id INTEGER PRIMARY KEY, name TEXT);
CREATE TABLE claim (id INTEGER PRIMARY KEY, handler_id INTEGER REFERENCES handler(handler_id));
INSERT INTO handler VALUES (1, 'Ada Example'), (2, 'Bo Example');
INSERT INTO claim VALUES (1, 1), (2, 2), (3, 1), (4, 2), (5, 1);
"""
# Two results per visit number, one of each value, so either value's rows hold `visit_no` once; and a date most rows
# leave empty.
VISIT = """
CREATE TABLE visit (id INTEGER PRIMARY KEY, visit_no INTEGER, result TEXT, ended DATE);
INSERT INTO visit VALUES (1, 1, 'Positive', NULL), (2, 1, 'Negative', '2026-01-02'), (3, 2, 'Positive', NULL),
                         (4, 2, 'Negative', '2026-01-03'), (5, 3, 'Positive', NULL), (6, 3, 'Negative', '2026-01-04');
"""


class _Model:
    """The model's part, scripted: `personal` columns are personal, `silent` ones get no answer, every other is not
    personal."""

    def __init__(self, *personal: str, silent: tuple[str, ...] = ()):
        self.personal, self.silent = personal, silent

    def annotate(self, table, facts, grounding=""):
        return TableAnnotation(table=table, columns=[
            ColumnAnnotation(name=f.name, description=f"what {f.name} holds", semantic_type="code",
                             pii_level="pii" if f"{table}.{f.name}" in self.personal else "none")
            for f in facts if f"{table}.{f.name}" not in self.silent])


def _source(tmp_path, script: str) -> SQLiteAdapter:
    path = tmp_path / "acme.sqlite"
    con = sqlite3.connect(path)
    con.executescript(script)
    con.commit()
    con.close()
    return SQLiteAdapter(str(path))


def _profiled(tmp_path, script: str):
    adapter = _source(tmp_path, script)
    return ground_codes(adapter, enrich_structural(adapter, "acme"))


def _column(snapshot, column_id: str):
    return next(c for c in snapshot.columns if c.id == column_id)


def _codes(snapshot, column_id: str) -> list[tuple]:
    return sorted((v.code, v.meaning, v.source, v.read_from) for v in _column(snapshot, column_id).coded_values)


def _held(snapshot, words=PEOPLE) -> list[str]:
    """Which of `words` the snapshot, as it is stored, holds anywhere."""
    stored = snapshot.model_dump_json(by_alias=True)
    return [word for word in words if word in stored]


def _record(object_type: str, object_id: str, payload: dict) -> CertifiedRecord:
    return CertifiedRecord.model_validate({
        "envelope": {"object_type": object_type, "object_id": object_id, "version": "h1", "source_system": "verity",
                     "provenance": {"status": "certified", "certifier": "steward@acme.example"}},
        "payload": payload})


def _personal_dimension(table: str, column: str) -> CertifiedRecord:
    """A certified dimension over `column` that is personal: the column itself keeps the level it has."""
    return _record("dimension", f"{column}_dim", {"id": f"{column}_dim", "label": column, "source": table,
                                                  "expr": column, "pii_level": "pii"})


# --- a name read from a label column -------------------------------------------------------------------------------


def test_a_name_read_from_a_sibling_the_model_finds_personal_is_dropped_and_its_code_stays(tmp_path):
    profiled = _profiled(tmp_path, SIBLING)
    assert _codes(profiled, "claim.handler") == [("H1", "Ada Example", "correlated", "claim.handler_name"),
                                                 ("H2", "Bo Example", "correlated", "claim.handler_name")], "the control"

    out = enrich_semantic(profiled, _Model("claim.handler_name"))
    # The codes are the column's own values, and it is not personal.
    assert _codes(out, "claim.handler") == [("H1", None, None, None), ("H2", None, None, None)]
    assert _held(out) == []
    assert out.version == content_version(out)
    uncleared = build_access_policy(out, GrantSet(frozenset({"claim"})))
    assert not [card for card in build_cards(out, policy=uncleared) if any(name in card.text for name in PEOPLE)]


def test_a_name_read_from_a_lookup_table_goes_with_the_key_it_was_read_for(tmp_path):
    # Profiling never reads a key's values: the only reason `claim.handler_id` holds any is the names it was given.
    profiled = _profiled(tmp_path, LOOKUP)
    assert _codes(profiled, "claim.handler_id") == [("1", "Ada Example", "lookup", "handler.name"),
                                                    ("2", "Bo Example", "lookup", "handler.name")], "the control"

    out = enrich_semantic(profiled, _Model("handler.name"))
    assert _codes(out, "claim.handler_id") == []
    assert _held(out) == []


@pytest.mark.parametrize("script,coded,label", [(SIBLING, "claim.handler", "claim.handler_name"),
                                                (LOOKUP, "claim.handler_id", "handler.name")], ids=["sibling", "lookup"])
def test_a_name_read_from_a_column_that_is_not_personal_stays(tmp_path, script, coded, label):
    profiled = _profiled(tmp_path, script)
    out = enrich_semantic(profiled, _Model())
    assert _codes(out, coded) == _codes(profiled, coded)
    assert {read_from for *_, read_from in _codes(out, coded)} == {label}


@pytest.mark.parametrize("script,coded,label", [(SIBLING, "claim.handler", "claim.handler_name"),
                                                (LOOKUP, "claim.handler_id", "handler.name")], ids=["sibling", "lookup"])
def test_a_label_only_its_certified_dimension_makes_personal_gives_no_names(tmp_path, script, coded, label):
    laid, stated = apply_certified_set(_profiled(tmp_path, script),
                                       CertifiedSet([_personal_dimension(*label.split("."))]))
    out = enrich_semantic(laid, _Model(), protected=stated)
    assert _column(out, label).pii_level == "none", "the control: its own level says nothing"
    assert not [meaning for _code, meaning, *_ in _codes(out, coded) if meaning]
    assert _held(out) == []


@pytest.mark.parametrize("script,coded,label", [(SIBLING, "claim.handler", "claim.handler_name"),
                                                (LOOKUP, "claim.handler_id", "handler.name")], ids=["sibling", "lookup"])
def test_a_label_nothing_classified_is_read_as_the_access_policy_reads_it(tmp_path, script, coded, label):
    # The model gave no answer for it: only someone cleared for every level reads it, and no name read from it stays.
    profiled = _profiled(tmp_path, script)
    out = enrich_semantic(profiled, _Model(silent=(label,)))
    assert _column(out, label).pii_level is None, "the control"
    table, name = label.split(".")
    assert (table, name) in build_access_policy(out, GrantSet(frozenset({table}))).denied
    assert [meaning for _code, meaning, *_ in _codes(profiled, coded) if meaning], "the control: names were read"
    assert not [meaning for _code, meaning, *_ in _codes(out, coded) if meaning]


def test_another_personal_label_beside_the_one_read_costs_nothing(tmp_path):
    # `customer_name` looks like a label too, but no code decides it, so nothing was read from it.
    out = enrich_semantic(_profiled(tmp_path, """
        CREATE TABLE claim (id INTEGER PRIMARY KEY, status TEXT, status_name TEXT, customer_name TEXT);
        INSERT INTO claim VALUES (1, 'A', 'Active', 'Ada Example'), (2, 'A', 'Active', 'Bo Example'),
                                 (3, 'B', 'Blocked', 'Ada Example'), (4, 'B', 'Blocked', 'Bo Example');
    """), _Model("claim.customer_name"))
    assert _codes(out, "claim.status") == [("A", "Active", "correlated", "claim.status_name"),
                                           ("B", "Blocked", "correlated", "claim.status_name")]


def _without_read_from(snapshot):
    """`snapshot` as an engine that did not record the label column stored it."""
    return snapshot.model_copy(update={"columns": [
        c.model_copy(update={"coded_values": [v.model_copy(update={"read_from": None}) for v in c.coded_values]})
        for c in snapshot.columns]}, deep=True)


@pytest.mark.parametrize("script,coded,label", [(SIBLING, "claim.handler", "claim.handler_name"),
                                                (LOOKUP, "claim.handler_id", "handler.name")], ids=["sibling", "lookup"])
def test_a_name_that_does_not_say_where_it_was_read_is_judged_by_every_column_it_could_be_from(
        tmp_path, script, coded, label):
    older = _without_read_from(_profiled(tmp_path, script))
    assert _held(older) == list(PEOPLE), "the control"
    assert _held(enrich_semantic(older, _Model(label)), PEOPLE) == []
    assert [meaning for _code, meaning, *_ in _codes(enrich_semantic(older, _Model()), coded)] == list(PEOPLE)


def test_such_a_name_is_dropped_where_any_column_it_could_be_from_is_personal(tmp_path):
    older = _without_read_from(_profiled(tmp_path, """
        CREATE TABLE claim (id INTEGER PRIMARY KEY, handler TEXT, desk_label TEXT, handler_name TEXT);
        INSERT INTO claim VALUES (1, 'H1', 'North', 'Ada Example'), (2, 'H2', 'South', 'Bo Example'),
                                 (3, 'H1', 'East', 'Ada Example'), (4, 'H2', 'West', 'Bo Example');
    """))
    assert _held(older) == list(PEOPLE), "the control"
    assert _held(enrich_semantic(older, _Model("claim.handler_name"))) == []


def test_a_name_whose_lookup_is_recorded_nowhere_is_dropped(tmp_path):
    # Which table it came from cannot be told, so nor can whether it is personal.
    older = _without_read_from(_profiled(tmp_path, LOOKUP)).model_copy(update={"relationships": []})
    assert _codes(enrich_semantic(older, _Model()), "claim.handler_id") == []


def test_a_name_read_from_a_column_the_snapshot_no_longer_has_is_dropped(tmp_path):
    profiled = _profiled(tmp_path, SIBLING)
    gone = profiled.model_copy(update={"columns": [c for c in profiled.columns if c.id != "claim.handler_name"]})
    assert _held(enrich_semantic(gone, _Model())) == []


# --- the operator's dictionary -------------------------------------------------------------------------------------


def _annotated(profiled, model, *, dictionary=None):
    return _lay_records_and_annotate(profiled, CertifiedSet([]), metrics=None, dictionary=dictionary, dialect="sqlite",
                                     enricher_for=lambda: model, retriever_for=lambda laid: None, concurrency=1)


@pytest.mark.parametrize("script,coded,label,code,other", [
    (SIBLING, "claim.handler", "claim.handler_name", "H1", [("H2", None, None, None)]),
    (LOOKUP, "claim.handler_id", "handler.name", "1", []),
], ids=["sibling", "lookup"])
def test_a_meaning_the_operator_gives_a_code_stays_whatever_its_label_is(tmp_path, script, coded, label, code, other):
    dictionary = DataDictionary(columns={coded: ColumnEntry(codes={code: "North desk"})})
    out = _annotated(_profiled(tmp_path, script), _Model(label), dictionary=dictionary)
    assert _codes(out, coded) == [(code, "North desk", "dictionary", None), *other]
    assert _held(out) == []
    assert out.version == content_version(out)


def test_a_benchmark_builds_its_snapshot_so_too(tmp_path, monkeypatch):
    from mnemiq.eval import bird_runner

    _source(tmp_path, LOOKUP)
    dictionary = tmp_path / "dictionary.json"
    dictionary.write_text(json.dumps({"columns": {"claim.handler_id": {"codes": {"1": "North desk"}}}}))
    monkeypatch.setattr(bird_runner, "LLMClient", lambda settings: None)
    monkeypatch.setattr(bird_runner, "LLMEnricher", lambda client: _Model("handler.name"))
    settings = Settings(llm_model="m", dictionary_path=str(dictionary), enrich_facts=False, enrich_examples=False)
    out = bird_runner.enrich_bird_db(str(tmp_path), "acme", settings,
                                     db_path_fn=lambda root, db: str(tmp_path / f"{db}.sqlite"))
    assert _codes(out, "claim.handler_id") == [("1", "North desk", "dictionary", None)]
    assert _held(out) == []


def test_the_insurance_benchmark_builds_its_snapshot_so_too(tmp_path, monkeypatch):
    from mnemiq.eval import run

    class Built(Exception):
        """Stops the run once its snapshot is made: the rest needs a model."""

    def built(snapshot, *_args, **_kwargs):
        raise Built(snapshot)

    adapter = _source(tmp_path, LOOKUP)
    dictionary = tmp_path / "dictionary.json"
    dictionary.write_text(json.dumps({"columns": {"claim.handler_id": {"codes": {"1": "North desk"}}}}))
    monkeypatch.setattr(run, "DuckDBPostgresAdapter", lambda dsn, **_kwargs: adapter)
    monkeypatch.setattr(run, "LLMClient", lambda settings: None)
    monkeypatch.setattr(run, "LLMEnricher", lambda client: _Model("handler.name"))
    monkeypatch.setattr(run, "build_engine", built)
    with pytest.raises(Built) as stopped:
        run.run_acme(Settings(pg_dsn="postgresql://127.0.0.1:9/acme", dictionary_path=str(dictionary)))
    snapshot, = stopped.value.args
    assert _codes(snapshot, "claim.handler_id") == [("1", "North desk", "dictionary", None)]
    assert _held(snapshot) == []


def test_a_benchmark_the_model_does_not_annotate_keeps_no_name_a_record_makes_personal(tmp_path, monkeypatch):
    from mnemiq.eval import bird_runner

    _source(tmp_path, LOOKUP)
    record = _record("column", "handler.name", {"id": "handler.name", "object_id": "handler", "name": "name",
                                                "pii_level": "pii"})
    monkeypatch.setattr("mnemiq.enrichment.certified.fetch_certified_records", lambda settings: CertifiedSet([record]))
    cache = tmp_path / "cache"
    settings = Settings(llm_model="m", enrich_facts=False, enrich_examples=False)
    out = bird_runner.enrich_bird_db(str(tmp_path), "acme", settings, cache_dir=str(cache), semantic=False,
                                     db_path_fn=lambda root, db: str(tmp_path / f"{db}.sqlite"))
    assert _column(out, "handler.name").pii_level == "pii", "the control"
    assert _held(out) == []
    assert out.version == content_version(out)
    assert not [name for path in cache.iterdir() for name in PEOPLE if name in path.read_text()]


# --- a personal column's own values --------------------------------------------------------------------------------


def test_a_column_the_model_finds_personal_keeps_no_partition_naming_a_value(tmp_path):
    profiled = _profiled(tmp_path, VISIT)
    assert set(_column(profiled, "visit.result").unique_within) == {"='Positive'", "='Negative'"}, "the control"

    out = enrich_semantic(profiled, _Model("visit.result"))
    result = _column(out, "visit.result")
    assert (result.coded_values, result.unique_within) == ([], None)
    assert _held(out, ("Positive", "Negative")) == []
    assert _column(enrich_semantic(profiled, _Model()), "visit.result").unique_within == (
        _column(profiled, "visit.result").unique_within), "one that is not personal keeps them"


def test_a_personal_column_keeps_the_partition_of_its_empty_rows(tmp_path):
    # `IS NULL` names no value, and it is what proves a history unique on its open rows.
    profiled = _profiled(tmp_path, VISIT)
    within = _column(profiled, "visit.ended").unique_within
    assert within == {"IS NULL": ["visit_no"]}, "the control"
    assert _column(enrich_semantic(profiled, _Model("visit.ended")), "visit.ended").unique_within == within


@pytest.mark.parametrize("model", [_Model(), _Model(silent=("visit.result",)),
                                   _Model(silent=tuple(f"visit.{c}" for c in ("id", "visit_no", "result", "ended")))],
                         ids=["answered", "the column skipped", "the table failed"])
def test_a_column_only_its_certified_dimension_makes_personal_keeps_no_value(tmp_path, model):
    laid, stated = apply_certified_set(_profiled(tmp_path, VISIT), CertifiedSet([_personal_dimension("visit", "result")]))
    out = enrich_semantic(laid, model, protected=stated)
    result = _column(out, "visit.result")
    assert result.pii_level != "pii" and result.dimension_pii_levels == ["pii"], "the control: the dimension alone says so"
    assert (result.coded_values, result.unique_within) == ([], None)
    assert _held(out, ("Positive", "Negative")) == []


def test_codes_a_record_states_stay_on_a_personal_column_and_its_partitions_go(tmp_path):
    # A person wrote the codes down as a vocabulary; the partitions were read from the rows.
    record = _record("column", "visit.result", {
        "id": "visit.result", "object_id": "visit", "name": "result", "pii_level": "phi",
        "coded_values": [{"code": "Positive", "meaning": "Detected"}]})
    laid, stated = apply_certified_set(_profiled(tmp_path, VISIT), CertifiedSet([record]))
    out = enrich_semantic(laid, _Model(), protected=stated)
    result = _column(out, "visit.result")
    assert [(v.code, v.meaning, v.source) for v in result.coded_values] == [("Positive", "Detected", "certified")]
    assert "coded_values" in result.certified_fields
    assert result.unique_within is None


# --- `mnemiq enrich --add` -----------------------------------------------------------------------------------------


@pytest.fixture
def enriched(tmp_path, monkeypatch):
    """Runs `mnemiq enrich` over a source, and `--add` after it, with a scripted model and certified records."""
    said = {"model": _Model(), "records": [], "source": SQLiteAdapter}
    monkeypatch.setattr("mnemiq.adapters.resolve._adapter_for",
                        lambda *a, **k: said["source"](str(tmp_path / "acme.sqlite")))
    monkeypatch.setattr("mnemiq.enrichment.enricher.LLMEnricher", lambda client: said["model"])
    monkeypatch.setattr("mnemiq.enrichment.certified.fetch_certified_records",
                        lambda settings: CertifiedSet(said["records"], available=True))
    store = str(tmp_path / "store.duckdb")

    def run(tables: list[str], *, add: bool = False, model=None, records=(), between=None, dictionary=None,
            source=SQLiteAdapter):
        said.update(model=model or _Model(), records=list(records), source=source)
        manifest = tmp_path / "sources.json"
        manifest.write_text(json.dumps([{"id": "acme", "kind": "sqlite", "target": str(tmp_path / "acme.sqlite"),
                                         "catalog": "acme", "schema": "main", "tables": tables}]))
        settings = Settings(sources_path=str(manifest), store_path=store, llm_base_url="http://127.0.0.1:9/v1",
                            llm_api_key="x", llm_model="m", enrich_examples=False, enrich_facts=False,
                            dictionary_path=dictionary)
        if between is not None:  # what the store holds, changed before this run reads it
            con = init_store(store)
            try:
                changed = between(load_snapshot(con, current_version(con, "acme")))
                changed.version = content_version(changed)
                save_snapshot(con, changed)
            finally:
                con.close()
        assert _cmd_enrich(settings, add=add) == 0
        con = init_store(store)
        try:
            return load_snapshot(con, current_version(con, "acme"))
        finally:
            con.close()

    return run


def test_names_read_across_a_join_only_the_union_sees_are_judged_too(tmp_path, enriched):
    _source(tmp_path, LOOKUP)
    enriched(["handler"], model=_Model("handler.name"))
    snapshot = enriched(["claim"], add=True)
    assert _column(snapshot, "handler.name").pii_level == "pii", "the control: kept from the first run"
    assert _codes(snapshot, "claim.handler_id") == []
    assert _held(snapshot) == []


def test_such_a_name_from_a_column_that_is_not_personal_says_where_it_was_read(tmp_path, enriched):
    _source(tmp_path, LOOKUP)
    enriched(["handler"])
    assert _codes(enriched(["claim"], add=True), "claim.handler_id") == [
        ("1", "Ada Example", "lookup", "handler.name"), ("2", "Bo Example", "lookup", "handler.name")]


OTHER = "CREATE TABLE region (id INTEGER PRIMARY KEY, zone TEXT); INSERT INTO region VALUES (1, 'N'), (2, 'S'), (3, 'N');"


@pytest.mark.parametrize("recorded", [True, False], ids=["as stored now", "as an older engine stored it"])
@pytest.mark.parametrize("script,tables,coded,label", [
    (SIBLING, ["claim"], "claim.handler", "claim.handler_name"),
    (LOOKUP, ["claim", "handler"], "claim.handler_id", "handler.name"),
], ids=["sibling", "lookup"])
def test_a_kept_tables_names_go_when_their_column_is_certified_personal_later(
        tmp_path, enriched, script, tables, coded, label, recorded):
    _source(tmp_path, script + OTHER)
    first = enriched(tables)
    assert _held(first) == list(PEOPLE), "the control: nothing said they were personal yet"
    after = enriched(["region"], add=True, records=[_personal_dimension(*label.split("."))],
                     between=None if recorded else _without_read_from)
    assert _held(after) == []
    assert not [meaning for _code, meaning, *_ in _codes(after, coded) if meaning]


def test_a_kept_columns_own_values_go_when_it_is_certified_personal_later(tmp_path, enriched):
    _source(tmp_path, VISIT + OTHER)
    first = enriched(["visit"])
    assert _held(first, ("Positive", "Negative")) == ["Positive", "Negative"], "the control"
    after = enriched(["region"], add=True, records=[_personal_dimension("visit", "result")])
    assert _held(after, ("Positive", "Negative")) == []
    assert _column(after, "visit.result").unique_within is None


def test_codes_a_record_states_stay_on_a_kept_personal_column_while_the_record_stands(tmp_path, enriched):
    _source(tmp_path, VISIT + OTHER)
    record = _record("column", "visit.result", {
        "id": "visit.result", "object_id": "visit", "name": "result", "pii_level": "pii",
        "coded_values": [{"code": "Positive", "meaning": "Detected"}]})
    enriched(["visit"], records=[record])
    kept = _column(enriched(["region"], add=True, records=[record]), "visit.result")
    assert [(v.code, v.meaning) for v in kept.coded_values] == [("Positive", "Detected")]
    assert "coded_values" in kept.certified_fields

    # The record withdrawn, nothing states the codes any more, and the column is personal still.
    after = _column(enriched(["region"], add=True), "visit.result")
    assert after.pii_level == "pii" and after.coded_values == []
    assert "coded_values" not in after.certified_fields, "what a record stated is not what is left"


def test_a_meaning_the_operator_gives_a_code_read_across_subsets_stays(tmp_path, enriched):
    _source(tmp_path, LOOKUP)
    dictionary = tmp_path / "dictionary.json"
    dictionary.write_text(json.dumps({"columns": {"claim.handler_id": {"codes": {"1": "North desk"}}}}))
    enriched(["handler"], model=_Model("handler.name"))
    after = enriched(["claim"], add=True, dictionary=str(dictionary))
    assert _codes(after, "claim.handler_id") == [("1", "North desk", "dictionary", None)]


def test_a_meaning_the_operator_gives_a_kept_tables_code_later_stays(tmp_path, enriched):
    # The first run took the code out with its personal name; the operator has said since what it means.
    _source(tmp_path, LOOKUP + OTHER)
    assert _codes(enriched(["claim", "handler"], model=_Model("handler.name")), "claim.handler_id") == [], "the control"
    dictionary = tmp_path / "dictionary.json"
    dictionary.write_text(json.dumps({"columns": {"claim.handler_id": {"codes": {"1": "North desk"}}}}))
    after = enriched(["region"], add=True, dictionary=str(dictionary))
    assert _codes(after, "claim.handler_id") == [("1", "North desk", "dictionary", None)]
    one_run = enriched(["claim", "handler", "region"], model=_Model("handler.name"), dictionary=str(dictionary))
    assert _codes(one_run, "claim.handler_id") == _codes(after, "claim.handler_id")


# A key that names a row of two tables, a person's and a desk's.
TWO_PARENTS = """
CREATE TABLE staff (id INTEGER PRIMARY KEY, name TEXT);
CREATE TABLE desk (id INTEGER PRIMARY KEY, title TEXT);
CREATE TABLE claim (id INTEGER PRIMARY KEY, owner INTEGER{keys});
INSERT INTO staff VALUES (1, 'Ada Example'), (2, 'Bo Example');
INSERT INTO desk VALUES (1, 'North'), (2, 'South');
INSERT INTO claim VALUES (1, 1), (2, 2), (3, 1), (4, 2), (5, 1);
"""
_TO_STAFF, _TO_DESK = ", FOREIGN KEY (owner) REFERENCES staff(id)", ", FOREIGN KEY (owner) REFERENCES desk(id)"


@pytest.mark.parametrize("keys", [_TO_STAFF + _TO_DESK, _TO_DESK + _TO_STAFF], ids=["staff first", "desk first"])
@pytest.mark.parametrize("first,second", [(["claim", "staff"], ["desk"]), (["claim", "desk"], ["staff"]),
                                          (["staff", "desk"], ["claim"])], ids=["desk after", "staff after", "claim after"])
@pytest.mark.parametrize("personal", [(), ("staff.name",)], ids=["open", "personal"])
def test_a_key_of_two_tables_is_named_as_one_run_names_it(tmp_path, enriched, keys, first, second, personal):
    _source(tmp_path, TWO_PARENTS.format(keys=keys))
    enriched(first, model=_Model(*personal))
    added = _codes(enriched(second, add=True, model=_Model(*personal)), "claim.owner")
    assert added == _codes(enriched([*first, *second], model=_Model(*personal)), "claim.owner")


@pytest.mark.parametrize("recorded", [True, False], ids=["as stored now", "as an older engine stored it"])
def test_a_kept_name_goes_with_the_join_it_was_read_across(tmp_path, enriched, recorded):
    # Which of its parents a name came from cannot be told once that join is gone, so it is read again.
    _source(tmp_path, TWO_PARENTS.format(keys=_TO_STAFF + _TO_DESK) + OTHER)
    assert _held(enriched(["claim", "staff", "desk"])) == list(PEOPLE), "the control: `staff` names it, not `desk`"
    (tmp_path / "acme.sqlite").unlink()
    _source(tmp_path, TWO_PARENTS.format(keys=_TO_DESK) + OTHER)
    after = enriched(["region"], add=True, records=[_personal_dimension("staff", "name")],
                     between=None if recorded else _without_read_from)
    assert _held(after) == []
    assert _codes(after, "claim.owner") == [("1", "North", "lookup", "desk.title"), ("2", "South", "lookup", "desk.title")]


def test_a_kept_name_goes_with_the_only_join_it_could_be_read_across(tmp_path, enriched):
    # Its label is open: one run over the source as it is now would not name the code, so neither does this one.
    _source(tmp_path, TWO_PARENTS.format(keys=_TO_DESK) + OTHER)
    assert _codes(enriched(["claim", "desk"]), "claim.owner") == [
        ("1", "North", "lookup", "desk.title"), ("2", "South", "lookup", "desk.title")], "the control"
    (tmp_path / "acme.sqlite").unlink()
    _source(tmp_path, TWO_PARENTS.format(keys="") + OTHER)
    assert _codes(enriched(["region"], add=True), "claim.owner") == []


@pytest.mark.parametrize("personal", [(), ("handler.name",)], ids=["open", "personal"])
@pytest.mark.parametrize("first,second", [(["claim"], ["handler"]), (["handler"], ["claim"]),
                                          (["claim", "handler"], ["region"])],
                         ids=["lookup after", "claim after", "neither"])
def test_a_join_only_the_key_s_name_tells_names_codes_as_one_run_does(tmp_path, enriched, first, second, personal):
    _source(tmp_path, LOOKUP.replace(" REFERENCES handler(handler_id)", "") + OTHER)
    enriched(first, model=_Model(*personal))
    added = _codes(enriched(second, add=True, model=_Model(*personal)), "claim.handler_id")
    assert added == _codes(enriched([*first, *second], model=_Model(*personal)), "claim.handler_id")
    assert added == ([] if personal else [("1", "Ada Example", "lookup", "handler.name"),
                                          ("2", "Bo Example", "lookup", "handler.name")])


def _unanswering(sent: str):
    """A source that does not answer a statement holding `sent`."""

    class Unanswering(SQLiteAdapter):
        def execute(self, sql, timeout_s=None):
            if sent in sql:
                raise RuntimeError("no answer")
            return super().execute(sql, timeout_s)

    return Unanswering


_NamesUnread = _unanswering("SELECT DISTINCT u.")  # what names a key's codes across a join
_UNDECLARED = LOOKUP.replace(" REFERENCES handler(handler_id)", "")
_DECLARED_OR_NOT = pytest.mark.parametrize("script", [LOOKUP, _UNDECLARED], ids=["declared", "told by its name"])


@_DECLARED_OR_NOT
def test_a_kept_name_stays_where_the_source_does_not_answer_for_it(tmp_path, enriched, script):
    _source(tmp_path, script + OTHER)
    named = _codes(enriched(["claim", "handler"]), "claim.handler_id")
    assert [meaning for _code, meaning, *_ in named] == list(PEOPLE), "the control"
    after = enriched(["region"], add=True, source=_NamesUnread)
    assert _codes(after, "claim.handler_id") == named
    # Its join is recorded still, which is what says whose rows the names are from under a row filter.
    filtered = GrantSet(frozenset({"claim", "handler"}), row_filters={"handler": "handler_id = 2"})
    assert _held(filtered_scoped(after, filtered, shown=True)) == []


@_DECLARED_OR_NOT
@pytest.mark.parametrize("recorded", [True, False], ids=["as stored now", "as an older engine stored it"])
def test_such_a_name_is_still_judged_by_its_column(tmp_path, enriched, script, recorded):
    _source(tmp_path, script + OTHER)
    enriched(["claim", "handler"])
    after = enriched(["region"], add=True, records=[_personal_dimension("handler", "name")], source=_NamesUnread,
                     between=None if recorded else _without_read_from)
    assert _held(after) == []


def test_so_does_a_meaning_the_operator_gave(tmp_path, enriched):
    _source(tmp_path, LOOKUP + OTHER)
    dictionary = tmp_path / "dictionary.json"
    dictionary.write_text(json.dumps({"columns": {"claim.handler_id": {"codes": {"1": "North desk"}}}}))
    enriched(["claim", "handler"], model=_Model("handler.name"), dictionary=str(dictionary))
    after = enriched(["region"], add=True, source=_NamesUnread, dictionary=str(dictionary))
    assert _codes(after, "claim.handler_id") == [("1", "North desk", "dictionary", None)]


def test_a_kept_name_stays_where_only_another_of_its_joins_is_answered(tmp_path, enriched):
    _source(tmp_path, TWO_PARENTS.format(keys=_TO_STAFF + _TO_DESK) + OTHER)
    con = sqlite3.connect(tmp_path / "acme.sqlite")
    con.executescript("INSERT INTO desk VALUES (3, 'East'); INSERT INTO claim VALUES (6, 3);")
    named = _codes(enriched(["claim", "staff", "desk"]), "claim.owner")
    assert [meaning for _code, meaning, *_ in named] == list(PEOPLE), "the control: `staff` names it, not `desk`"
    assert _codes(enriched(["region"], add=True, source=_unanswering('JOIN "staff" u')), "claim.owner") == named

    # And where the join that names it is the one answered, its names are read again, beside a meaning the operator gave.
    dictionary = tmp_path / "dictionary.json"
    dictionary.write_text(json.dumps({"columns": {"claim.owner": {"codes": {"1": "Desk one"}}}}))
    enriched(["region"], add=True, dictionary=str(dictionary))
    con.executescript("UPDATE staff SET name = 'Cy Example' WHERE id = 2;")
    con.close()
    after = enriched(["region"], add=True, source=_unanswering('JOIN "desk" u'), dictionary=str(dictionary))
    assert _codes(after, "claim.owner") == [("1", "Desk one", "dictionary", None),
                                            ("2", "Cy Example", "lookup", "staff.name")]


@pytest.mark.parametrize("keys", [_TO_DESK, ""], ids=["another join left", "none left"])
def test_a_name_whose_join_is_gone_goes_unanswered_or_not(tmp_path, enriched, keys):
    # What a request with a row filter on `staff` is shown is worked out from the joins recorded (`lookup_sources`), so
    # no name outlives its own.
    _source(tmp_path, TWO_PARENTS.format(keys=_TO_STAFF + _TO_DESK) + OTHER)
    assert _held(enriched(["claim", "staff", "desk"])) == list(PEOPLE), "the control"
    (tmp_path / "acme.sqlite").unlink()
    _source(tmp_path, TWO_PARENTS.format(keys=keys) + OTHER)
    after = enriched(["region"], add=True, source=_NamesUnread)
    assert _codes(after, "claim.owner") == []
    assert _held(after) == []


def test_a_join_that_could_not_be_checked_takes_its_names_and_no_others(tmp_path, enriched):
    # The merged snapshot records no such join, and says one went unchecked; the declared one is recorded and answered.
    _source(tmp_path, _UNDECLARED + TWO_PARENTS.format(keys=_TO_DESK).replace("claim", "ticket"))
    first = enriched(["claim", "handler", "ticket", "desk", "staff"])
    after = enriched(["staff"], add=True, source=_unanswering("NOT EXISTS"))
    assert next(j.status for j in after.jobs if j.id == "infer:relationships") == "partial", "the control"
    assert _codes(after, "claim.handler_id") == []
    assert _codes(after, "ticket.owner") == _codes(first, "ticket.owner") != []


def test_a_key_keeps_no_identifier_where_its_names_go_unread(tmp_path, enriched):
    # A run that sees no key there reads its values as codes; nothing has named them, so there is no name to keep.
    _source(tmp_path, TWO_PARENTS.format(keys=_TO_DESK))
    assert [code for code, *_ in _codes(enriched(["claim"]), "claim.owner")] == ["1", "2"], "the control"
    assert _codes(enriched(["desk"], add=True, source=_NamesUnread), "claim.owner") == []


def test_a_key_named_across_its_join_is_not_marked_as_a_record_stated_it(tmp_path, enriched):
    _source(tmp_path, LOOKUP + OTHER)
    record = _record("column", "claim.handler_id", {
        "id": "claim.handler_id", "object_id": "claim", "name": "handler_id",
        "coded_values": [{"code": "1", "meaning": "North desk"}]})
    stated = _column(enriched(["claim", "handler"], records=[record]), "claim.handler_id")
    assert [v.source for v in stated.coded_values] == ["certified"] and stated.certified_fields == ["coded_values"]
    kept = _column(enriched(["region"], add=True, records=[record]), "claim.handler_id")
    assert (kept.coded_values, kept.certified_fields) == (stated.coded_values, stated.certified_fields)

    after = _column(enriched(["region"], add=True), "claim.handler_id")
    assert {v.source for v in after.coded_values} == {"lookup"}, "the record withdrawn, the lookup names it"
    assert after.certified_fields == []


def test_a_lookup_name_stays_only_beside_the_join_it_was_read_across(tmp_path, enriched):
    # A record laid under the id of the join the source declares, to another table: the join the names were read across
    # is recorded no more, and it is what says whose rows they are from (`lookup_sources`).
    _source(tmp_path, TWO_PARENTS.format(keys=_TO_STAFF) + OTHER)
    first = enriched(["claim", "staff", "desk"])
    assert _held(first) == list(PEOPLE), "the control"
    joined, = first.relationships
    replacing = _record("relationship", joined.id, {
        "id": joined.id, "from": "claim", "to": "desk", "cardinality": "many_to_one",
        "join_keys": [{"left": "owner", "right": "id"}]})
    after = enriched(["region"], add=True, records=[replacing])
    assert [(r.from_, r.to) for r in after.relationships] == [("claim", "desk")], "the control"
    assert _codes(after, "claim.owner") == []
    assert _held(after) == []


@pytest.mark.parametrize("handlers,named", [(25, 25), (26, 0)], ids=["as many as a vocabulary has", "one more"])
def test_a_kept_key_grown_past_a_vocabulary_names_no_codes(tmp_path, enriched, handlers, named):
    # The kept profile still counts the two values it had.
    adapter = _source(tmp_path, LOOKUP + OTHER)
    assert len(_codes(enriched(["claim", "handler"]), "claim.handler_id")) == 2, "the control"
    con = sqlite3.connect(tmp_path / "acme.sqlite")
    con.executemany("INSERT INTO handler VALUES (?, ?)", [(n, f"Handler {n}") for n in range(3, handlers + 1)])
    con.executemany("INSERT INTO claim VALUES (?, ?)", [(n + 10, n) for n in range(3, handlers + 1)])
    con.commit()
    con.close()
    assert adapter.execute("SELECT count(DISTINCT handler_id) FROM claim") == [(handlers,)], "the control"
    added = _codes(enriched(["region"], add=True), "claim.handler_id")
    assert len(added) == named
    assert added == _codes(enriched(["claim", "handler", "region"]), "claim.handler_id")


def test_a_meaning_the_operator_gives_no_more_gives_way_to_the_lookups(tmp_path, enriched):
    _source(tmp_path, LOOKUP + OTHER)
    dictionary = tmp_path / "dictionary.json"
    dictionary.write_text(json.dumps({"columns": {"claim.handler_id": {"codes": {"1": "North desk"}}}}))
    first = enriched(["claim", "handler"], dictionary=str(dictionary))
    assert ("1", "North desk", "dictionary", None) in _codes(first, "claim.handler_id"), "the control"
    after = enriched(["region"], add=True)
    assert [meaning for _code, meaning, *_ in _codes(after, "claim.handler_id")] == list(PEOPLE)


def test_the_model_is_sent_no_value_that_what_is_known_already_takes_out(tmp_path, enriched):
    # A record says `handler` is personal, and another gives `owner` a join to other titles than its codes were named by.
    _source(tmp_path, """
        CREATE TABLE desk (tenant INTEGER, id INTEGER, title TEXT, PRIMARY KEY (tenant, id));
        CREATE TABLE room (id INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE claim (n INTEGER PRIMARY KEY, handler TEXT, tenant INTEGER, owner INTEGER,
                            FOREIGN KEY (tenant, owner) REFERENCES desk(tenant, id));
        INSERT INTO desk VALUES (1, 1, 'North');
        INSERT INTO room VALUES (1, 'Blue');
        INSERT INTO claim VALUES (1, 'H1', 1, 1), (2, 'H2', 1, 1), (3, 'H1', 1, 1), (4, 'H2', 1, 1);
    """)
    asked: dict[str, list[str]] = {}

    class Model(_Model):
        def annotate(self, table, facts, grounding=""):
            asked.update({f"{table}.{fact.name}": fact.codes for fact in facts})
            return super().annotate(table, facts, grounding)

    tables = ["claim", "desk", "room"]
    enriched(tables, model=Model())
    assert (asked["claim.handler"], asked["claim.owner"]) == (["H1", "H2"], ["1"]), "the control"
    to_room = _record("relationship", "claim-room", {
        "id": "claim-room", "from": "claim", "to": "room", "cardinality": "many_to_one",
        "join_keys": [{"left": "owner", "right": "id"}]})
    out = enriched(tables, model=Model(), records=[_personal_dimension("claim", "handler"), to_room])
    assert _codes(out, "claim.handler") == [] == _codes(out, "claim.owner")
    assert (asked["claim.handler"], asked["claim.owner"]) == ([], [])


@pytest.mark.parametrize("batches", [[["claim", "desk", "region"]], [["claim", "desk"], ["region"]]],
                         ids=["one run", "--add"])
def test_the_dictionary_names_a_key_column_no_lookup_can_and_the_model_is_sent_no_other_code(tmp_path, enriched, batches):
    # Desk 1 is another desk for each tenant, so the lookup names no owner: the codes reach the dictionary all the same.
    _source(tmp_path, OTHER + """
        CREATE TABLE desk (tenant INTEGER, id INTEGER, title TEXT, PRIMARY KEY (tenant, id));
        CREATE TABLE claim (n INTEGER PRIMARY KEY, tenant INTEGER, owner INTEGER,
                            FOREIGN KEY (tenant, owner) REFERENCES desk(tenant, id));
        INSERT INTO desk VALUES (1, 1, 'North'), (1, 2, 'South'), (2, 1, 'Zebra'), (2, 2, 'Yak');
        INSERT INTO claim VALUES (1, 1, 1), (2, 1, 2), (3, 2, 1), (4, 2, 2);
    """)
    dictionary = tmp_path / "dictionary.json"
    dictionary.write_text(json.dumps({"columns": {"claim.owner": {"codes": {"1": "First desk"}}}}))
    asked: dict[str, list[str]] = {}

    class Model(_Model):
        def annotate(self, table, facts, grounding=""):
            asked.update({f"{table}.{fact.name}": fact.codes for fact in facts})
            return super().annotate(table, facts, grounding)

    for n, tables in enumerate(batches):
        out = enriched(tables, add=n > 0, dictionary=str(dictionary), model=Model())
    assert (asked["claim.owner"], asked["claim.tenant"]) == (["1"], []), "a key's values are read only to be named"
    assert _codes(out, "claim.owner") == [("1", "First desk", "dictionary", None)]
    assert _codes(out, "claim.tenant") == []
    assert _held(out, ("North", "South", "Zebra", "Yak")) == []


def test_a_name_an_older_engine_stored_is_not_judged_by_a_join_laid_since(tmp_path, enriched):
    # `staff` named it, and the source has dropped that join; a record joins the column to `desk`, whose label is open.
    _source(tmp_path, TWO_PARENTS.format(keys=_TO_STAFF) + OTHER)
    assert _held(enriched(["claim", "staff", "desk"])) == list(PEOPLE), "the control"
    (tmp_path / "acme.sqlite").unlink()
    _source(tmp_path, TWO_PARENTS.format(keys="") + OTHER)
    to_desk = _record("relationship", "claim-desk", {
        "id": "claim-desk", "from": "claim", "to": "desk", "cardinality": "many_to_one",
        "join_keys": [{"left": "owner", "right": "id"}]})
    after = enriched(["region"], add=True, records=[to_desk], between=_without_read_from)
    assert [(r.from_, r.to) for r in after.relationships] == [("claim", "desk")], "the control"
    assert _held(after) == []


@pytest.mark.parametrize("codes", [{"1": "Desk one"}, {"1": "Desk one", "2": "Desk two"}], ids=["one code", "each code"])
def test_a_column_that_is_a_key_no_more_loses_the_names_read_for_it_and_no_others(tmp_path, enriched, codes):
    # Its name does not say it is a key, so its values are codes now, and the operator still says what they mean.
    _source(tmp_path, TWO_PARENTS.format(keys=_TO_STAFF) + OTHER)
    dictionary = tmp_path / "dictionary.json"
    dictionary.write_text(json.dumps({"columns": {"claim.owner": {"codes": codes}}}))
    first = enriched(["claim", "staff"], dictionary=str(dictionary))
    assert len(_codes(first, "claim.owner")) == 2, "the control"
    (tmp_path / "acme.sqlite").unlink()
    _source(tmp_path, TWO_PARENTS.format(keys="") + OTHER)
    after = enriched(["region"], add=True, dictionary=str(dictionary))
    assert _codes(after, "claim.owner") == [(code, meaning, "dictionary", None) for code, meaning in codes.items()]


@pytest.mark.parametrize("stated", ["the operator", "a record"])
def test_what_was_stated_of_a_key_goes_with_its_join_once_nothing_states_it(tmp_path, enriched, stated):
    # Neither the join nor the statement is there any more, and a key's values are never read: one run gives no codes.
    script = LOOKUP.replace("handler_id INTEGER REFERENCES", "boss_id INTEGER REFERENCES") + OTHER
    _source(tmp_path, script)
    dictionary = tmp_path / "dictionary.json"
    dictionary.write_text(json.dumps({"columns": {"claim.boss_id": {"codes": {"1": "North desk", "2": "South desk"}}}}))
    record = _record("column", "claim.boss_id", {"id": "claim.boss_id", "object_id": "claim", "name": "boss_id",
                                                 "coded_values": [{"code": "1", "meaning": "North desk"}]})
    first = enriched(["claim", "handler"], **({"dictionary": str(dictionary)} if stated == "the operator"
                                              else {"records": [record]}))
    assert {v.source for v in _column(first, "claim.boss_id").coded_values} == {
        "dictionary" if stated == "the operator" else "certified"}, "the control"
    (tmp_path / "acme.sqlite").unlink()
    _source(tmp_path, script.replace(" REFERENCES handler(handler_id)", ""))
    after = _column(enriched(["region"], add=True), "claim.boss_id")
    one_run = _column(enriched(["claim", "handler", "region"]), "claim.boss_id")
    assert after.coded_values == one_run.coded_values == []
    assert not after.certified_fields and not one_run.certified_fields


def test_a_declared_key_keeps_no_identifier_where_its_join_is_not_recorded(tmp_path):
    from mnemiq.enrichment.accumulate import ground_across_subsets

    named = _profiled(tmp_path, TWO_PARENTS.format(keys=_TO_DESK))
    _column(named, "claim.owner").coded_values = [CodedValue(code="1"), CodedValue(code="2")]  # read by `claim` alone
    after = ground_across_subsets(SQLiteAdapter(str(tmp_path / "acme.sqlite")),
                                  named.model_copy(update={"relationships": []}))
    assert _codes(after, "claim.owner") == []


@pytest.mark.parametrize("answer", ["none", "an error"])
def test_a_recorded_join_makes_its_column_a_key_whatever_the_source_says_next(tmp_path, answer):
    from mnemiq.enrichment.accumulate import ground_across_subsets

    class KeysReadOnce(SQLiteAdapter):
        """The joins are recorded already; asked for its declared keys again, the source gives none."""

        def foreign_keys(self):
            if answer == "an error":
                raise RuntimeError("no answer")
            return []

    named = _profiled(tmp_path, TWO_PARENTS.format(keys=_TO_DESK))
    codes = _codes(named, "claim.owner")
    assert [meaning for _code, meaning, *_ in codes] == ["North", "South"], "the control"
    owner = _column(named, "claim.owner")  # as a run that saw `claim` alone read it
    owner.coded_values = [CodedValue(code="1"), CodedValue(code="2")]
    after = ground_across_subsets(KeysReadOnce(str(tmp_path / "acme.sqlite")), named)
    assert _codes(after, "claim.owner") == codes


@pytest.mark.parametrize("laid_again", [True, False], ids=["the dictionary laid again", "no dictionary now"])
def test_the_operators_meanings_stay_where_only_another_join_is_answered(tmp_path, enriched, laid_again):
    # `staff` names both codes, `desk` one of them.
    _source(tmp_path, TWO_PARENTS.format(keys=_TO_STAFF + _TO_DESK).replace(", (2, 'South')", "") + OTHER)
    dictionary = tmp_path / "dictionary.json"
    dictionary.write_text(json.dumps({"columns": {"claim.owner": {"codes": {"1": "Desk one", "2": "Desk two"}}}}))
    given = [("1", "Desk one", "dictionary", None), ("2", "Desk two", "dictionary", None)]
    assert _codes(enriched(["claim", "staff", "desk"], dictionary=str(dictionary)), "claim.owner") == given
    after = enriched(["region"], add=True, source=_unanswering('JOIN "staff" u'),
                     dictionary=str(dictionary) if laid_again else None)
    assert _codes(after, "claim.owner") == given


# --- the contract --------------------------------------------------------------------------------------------------


def test_where_a_name_was_read_is_an_additive_change_to_the_contract(tmp_path):
    from mnemiq.contract.schema import FORMAT_VERSION

    assert tuple(int(part) for part in FORMAT_VERSION.split(".")) >= (1, 13, 0)
    assert CodedValue.model_validate({"code": "H1", "meaning": "x", "source": "lookup"}).read_from is None
    # A snapshot stored without it keeps its version.
    older = _without_read_from(_profiled(tmp_path, SIBLING))
    assert "read_from" not in older.model_dump_json(exclude_defaults=True)

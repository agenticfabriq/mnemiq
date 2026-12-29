"""What a person supplies as an example, a correction approved here or a certified record, is held to the check a
question's own SQL is before a snapshot holds it, and is laid as that check read it."""

import sqlite3

import pytest

from mnemiq.adapters.sqlite import SQLiteAdapter
from mnemiq.authz.grants import GrantSet
from mnemiq.contract import CertifiedRecord, Example, Provenance, RecordEnvelope
from mnemiq.enrichment.certified import apply_certified
from mnemiq.enrichment.pipeline import content_version, enrich_structural
from mnemiq.feedback.check import check_correction
from mnemiq.feedback.corrections import Correction
from mnemiq.feedback.lay import lay_certified, lay_corrections, left_out, still_approved
from mnemiq.semantic.starters import compose_starters
from mnemiq.sql.policy import build_access_policy

ACME = """
CREATE TABLE person (person_id INTEGER PRIMARY KEY, name TEXT, city TEXT);
CREATE TABLE claim (claim_id INTEGER PRIMARY KEY, person_id INTEGER REFERENCES person(person_id), amount INTEGER);
INSERT INTO person VALUES (1, 'Ada Example', 'Paris'), (2, 'Bo Example', 'Lima');
INSERT INTO claim VALUES (1, 1, 10), (2, 1, 20), (3, 2, 30);
"""
WRITTEN_BY_ENRICHMENT = Example(question="How many claims?", sql="SELECT count(*) FROM claim", tables=["claim"],
                                object_id="claim")


@pytest.fixture(scope="module")
def acme(tmp_path_factory):
    """The source's snapshot, holding one example enrichment wrote, and the check of a statement against it."""
    path = tmp_path_factory.mktemp("acme") / "acme.sqlite"
    con = sqlite3.connect(path)
    con.executescript(ACME)
    con.commit()
    con.close()
    adapter = SQLiteAdapter(str(path))
    snapshot = enrich_structural(adapter, "acme").model_copy(update={"examples": [WRITTEN_BY_ENRICHMENT]})
    snapshot.version = content_version(snapshot)
    return snapshot, lambda sql: check_correction(sql, snapshot, adapter)


def _correction(id_, question, sql, **fields) -> Correction:
    return Correction(**{"id": id_, "source_id": "acme", "question": question, "sql": sql, "state": "approved",
                         "by": "ada", "at": "2026-12-28T00:00:00+00:00", **fields})


def _record(id_, question, sql, tables=("claim",), **payload) -> CertifiedRecord:
    return CertifiedRecord(
        envelope=RecordEnvelope(object_type="example", object_id=id_, version=f"{id_}-v1", source_system="records",
                                provenance=Provenance(status="certified", certifier="bo")),
        payload=Example(question=question, sql=sql, tables=list(tables), object_id=tables[0], **payload))


TOTAL = _correction("fb-1", "How much was claimed?", "select SUM(amount) from claim")
BY_CITY = "SELECT p.city, sum(c.amount) AS claimed FROM claim c JOIN person p ON c.person_id = p.person_id GROUP BY p.city"


def test_an_approved_correction_is_laid_as_the_check_read_it(acme):
    snapshot, check = acme
    laid = lay_corrections(snapshot, check, [TOTAL, _correction("fb-2", "Claimed by city?", BY_CITY)])
    assert laid.examples == [WRITTEN_BY_ENRICHMENT], "enrichment's own stay, and a correction is not one of them"
    total, by_city = laid.corrections
    assert (total.question, total.correction_id) == (TOTAL.question, "fb-1")
    assert total.sql == "SELECT SUM(amount) FROM claim", "the plan, without the limit the engine puts on an answer"
    assert (total.tables, total.object_id) == (["claim"], "claim")
    assert sorted(by_city.tables) == ["claim", "person"] and by_city.object_id in by_city.tables
    assert laid.version == content_version(laid) != snapshot.version
    assert left_out(laid) == []


@pytest.mark.parametrize("state", ["waiting", "retired"])
def test_one_not_approved_is_not(acme, state):
    snapshot, check = acme
    assert lay_corrections(snapshot, check, [TOTAL.model_copy(update={"state": state})]) == snapshot


def test_nor_one_of_another_source(acme):
    snapshot, check = acme
    assert lay_corrections(snapshot, check, [TOTAL.model_copy(update={"source_id": "other"})]) == snapshot


@pytest.mark.parametrize("sql,why", [
    ("SELECT colour FROM claim", "a column the snapshot does not hold"), ("DELETE FROM claim", "not one SELECT"),
    ("SELECT sum(amount) FROM nowhere", "a table the snapshot does not hold, or not so spelled"),
    ("SELECT sum(amount) FROM Claim", "a table the snapshot does not hold, or not so spelled"),
    ("SELECT amount FROM claim WHERE amount > 99", "no row"),
    ("SELECT 1 AS one", "reads no table"),
], ids=["a column the source has no more", "a write", "a table it has not", "a table spelled otherwise", "no row", "no table"])
def test_one_that_fails_the_check_is_left_out_and_says_why(acme, sql, why):
    snapshot, check = acme
    laid = lay_corrections(snapshot, check, [_correction("fb-9", "Why?", sql), TOTAL])
    assert [one.correction_id for one in laid.corrections] == ["fb-1"], "and the others are laid"
    (what, said), = left_out(laid)
    assert what == "correction fb-9" and why in said and said


def test_laying_again_is_laying_once_and_a_retired_one_goes(acme):
    snapshot, check = acme
    failing = _correction("fb-9", "Why?", "SELECT colour FROM claim")
    once = lay_corrections(snapshot, check, [TOTAL, failing])
    assert lay_corrections(once, check, [TOTAL, failing]) == once
    assert lay_corrections(once, check, [one.model_copy(update={"state": "retired"}) for one in (TOTAL, failing)]) == snapshot


def test_two_approved_answers_to_one_question_are_neither_laid(acme):
    # Two people's approvals, brought together by a merge of the file: the writer would be told two things.
    snapshot, check = acme
    other = _correction("fb-3", "how much was  claimed", "SELECT max(amount) FROM claim")
    laid = lay_corrections(snapshot, check, [TOTAL, other])
    assert laid.corrections == []
    assert [(what, "retire" in why) for what, why in left_out(laid)] == [("correction fb-1", True), ("correction fb-3", True)]


def test_a_certified_example_is_laid_with_the_tables_its_sql_reads(acme):
    snapshot, check = acme
    laid = lay_certified(snapshot, check, [_record("names", "Who claims?", "SELECT name FROM person", tables=("claim",))])
    one = laid.examples[-1]
    assert (one.source, one.tables, one.object_id) == ("certified", ["person"], "person")
    assert [(ref.object_type, ref.object_id, ref.version_hash) for ref in laid.certified_refs] == [
        ("example", "names", "names-v1")]
    grants = GrantSet(frozenset({"claim"}))
    assert "Who claims?" not in compose_starters(laid, grants, build_access_policy(laid, grants))


def test_a_certified_example_that_fails_the_check_is_left_out_and_no_reference_names_it(acme):
    snapshot, check = acme
    laid = lay_certified(snapshot, check, [_record("gone", "By colour?", "SELECT colour FROM claim")])
    assert laid.examples == [WRITTEN_BY_ENRICHMENT] and laid.certified_refs == []
    (what, why), = left_out(laid)
    assert what == "certified example gone" and "a column the snapshot does not hold" in why


def test_a_record_does_not_say_whose_example_it_is(acme):
    snapshot, check = acme
    says_nothing = _record("total", "How much?", "SELECT sum(amount) FROM claim", source=None)
    assert lay_certified(snapshot, check, [says_nothing]).examples[-1].source == "certified"


def test_certified_examples_laid_again_are_held_once_and_a_withdrawn_one_goes(acme):
    snapshot, check = acme
    record = _record("total", "How much?", "select sum(amount) from claim")
    once = lay_certified(snapshot, check, [record])
    assert lay_certified(once, check, [record]) == once
    assert lay_certified(once, check, []) == snapshot


def test_neither_laying_takes_out_what_the_other_laid(acme):
    snapshot, check = acme
    record = _record("cities", "Which cities?", "SELECT city FROM person")
    both = lay_corrections(lay_certified(snapshot, check, [record]), check, [TOTAL])
    assert [e.source for e in both.examples] == [None, "certified"] and [c.correction_id for c in both.corrections] == ["fb-1"]
    assert lay_certified(both, check, [record]) == both
    assert lay_certified(both, check, []).corrections == both.corrections
    assert lay_corrections(both, check, []).examples == both.examples


def test_a_question_a_certified_example_answers_is_not_a_corrections(acme):
    snapshot, check = acme
    certified = lay_certified(snapshot, check, [_record("total", "how much was claimed", "SELECT sum(amount) FROM claim")])
    laid = lay_corrections(certified, check, [TOTAL])
    assert laid.corrections == [] and laid.examples == certified.examples
    (what, why), = left_out(laid)
    assert what == "correction fb-1" and "certified" in why


def test_laying_the_records_alone_lays_no_example(acme):
    """What is laid unchecked holds none: a builder that forgets the check shows no certified example, never one whose
    tables are as somebody stated them."""
    snapshot, _check = acme
    laid = apply_certified(snapshot, [_record("names", "Who claims?", "SELECT name FROM person")])
    assert laid.examples == [WRITTEN_BY_ENRICHMENT] and laid.certified_refs == []


def test_a_snapshot_without_the_new_fields_keeps_its_version_and_the_format_says_they_exist(acme):
    from mnemiq.contract.schema import FORMAT_VERSION

    snapshot, _check = acme
    dumped = snapshot.model_dump(mode="json", by_alias=True)
    for example in dumped["examples"]:
        del example["source"]
    del dumped["corrections"]
    assert content_version(type(snapshot).model_validate(dumped)) == snapshot.version
    assert tuple(int(part) for part in FORMAT_VERSION.split(".")) >= (1, 14, 0)


def test_what_is_saved_holds_no_correction_retired_or_changed_since_it_was_checked(acme):
    """Between the check and the save, however long that is. One approved since waits for the next laying."""
    snapshot, check = acme
    cities = _correction("fb-2", "Claimed by city?", BY_CITY)
    before = [TOTAL, cities]
    laid = lay_corrections(snapshot, check, before)
    assert still_approved(laid, before, before) == laid
    kept = still_approved(laid, before, [TOTAL.model_copy(update={"state": "retired"}), cities, _correction("fb-3", "New?", BY_CITY)])
    assert [c.correction_id for c in kept.corrections] == ["fb-2"] and kept.version == content_version(kept) != laid.version
    mended = cities.model_copy(update={"sql": BY_CITY + " ORDER BY 1"})
    kept = still_approved(laid, before, [TOTAL, mended])
    assert kept.corrections == laid.corrections[:1] and [what for what, _why in left_out(kept)] == ["correction fb-2"]
    annotated = [TOTAL.model_copy(update={"note": "gross"}), cities]
    assert still_approved(laid, before, annotated) == laid, "a note is not what was checked"
    assert still_approved(laid, before, []).corrections == []
    elsewhere = still_approved(laid, before, [TOTAL.model_copy(update={"source_id": "other"}), cities])
    assert [c.correction_id for c in elsewhere.corrections] == ["fb-2"]
    rival = _correction("fb-4", "how much was  claimed", "SELECT max(amount) FROM claim")
    kept = still_approved(laid, before, [TOTAL, cities, rival])
    assert [c.correction_id for c in kept.corrections] == ["fb-2"], "two answers to one question are neither laid"
    assert [(what, "fb-4" in why) for what, why in left_out(kept)] == [("correction fb-1", True)]

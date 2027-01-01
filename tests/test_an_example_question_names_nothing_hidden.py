"""An example question is shown only to someone who may read what it could name.

A snapshot's examples are questions with the SQL that answers each, and two things show them: the opening screen offers a
few to click, and the prompt that writes SQL carries those most like the question asked. Either way a question is prose,
and can name a column, say what it means or quote what a card said of it.

So a question whose SQL reads a column someone does not read raw is shown to them in neither place, whoever wrote it. One
the model wrote is held to more: it was written from its table's whole card, and nothing records what its words name, so
it is shown only to someone who may read everything that card was made of. One a person certified, and a correction a
person approved, had its words chosen by somebody, and is held to its SQL.
"""

from __future__ import annotations

import json
import re
import sqlite3

import pytest

from mnemiq.authz.grants import GrantSet
from mnemiq.cli import _cmd_build, _cmd_enrich
from mnemiq.config import Settings
from mnemiq.contract import (
    ApprovedCorrection, Column, Example, IdentityContext, JoinKey, Relationship, Snapshot, SourceBinding)
from mnemiq.contract.semantic import CertifiedRef, Job
from mnemiq.llm.embeddings import FakeEmbedder
from mnemiq.runtime import build_runtime
from mnemiq.semantic.retrieval import retrieve
from mnemiq.semantic.starters import compose_starters
from mnemiq.semantic.store import build_indexes
from mnemiq.sql.policy import build_access_policy
from mnemiq.store.bootstrap import init_store
from mnemiq.superset.grants import FixedGrants
from tests.sweep.stub_model import StubModel

WHO = IdentityContext(tenant_id="t", principal_id="p")
TABLES = ("patient", "ward", "visit", "claim")
LEVELS = {"patient.diagnosis": "phi", "claim.holder": "pii"}


def _column(table: str, name: str, **more) -> Column:
    return Column(id=f"{table}.{name}", object_id=table, name=name, data_type="text",
                  **{"pii_level": LEVELS.get(f"{table}.{name}", "none"), **more})


def _joins(a: str, left: str, b: str, right: str) -> Relationship:
    return Relationship(id=f"{a}.{left}->{b}.{right}", from_=a, to=b, cardinality="many_to_one",
                        join_keys=[JoinKey(left=left, right=right)])


# A patient is in a ward and has visits: `patient` joins out to `ward`, and `visit` joins in to `patient`.
RELATIONSHIPS = [_joins("patient", "ward_id", "ward", "id"), _joins("visit", "patient_id", "patient", "id")]
COLUMNS = [_column(t, n) for t, names in {
    "patient": ("id", "diagnosis", "city", "ward_id"), "ward": ("id", "name"), "visit": ("id", "patient_id", "day"),
    "claim": ("id", "holder", "amount")}.items() for n in names]


def _snapshot(*examples: Example, columns=COLUMNS, relationships=RELATIONSHIPS, **more) -> Snapshot:
    bindings = [SourceBinding(id=t, source_id="s", object_id=t, source_object=t, binding_type="table") for t in TABLES]
    return Snapshot(version="v1", source_id="s", created_at="t", **{
        "columns": list(columns), "relationships": list(relationships), "source_bindings": bindings,
        "examples": [e for e in examples if not isinstance(e, ApprovedCorrection)],
        "corrections": [e for e in examples if isinstance(e, ApprovedCorrection)], **more})


def _example(question: str, sql: str, tables=("patient",), owner: str | None = None, source=None) -> Example:
    of = {"question": question, "sql": sql, "tables": list(tables), "object_id": owner or tables[0]}
    return ApprovedCorrection(correction_id="fb-1", **of) if source == "correction" else Example(source=source, **of)


def _grants(*tables, cleared=(), masked=()) -> GrantSet:
    return GrantSet(frozenset(tables or TABLES), pii_clearance=frozenset(cleared), pii_mask=frozenset(masked))


EMBEDDER = FakeEmbedder(dim=8)  # short vectors: which question is most alike is not asked here, and long ones take seconds


def _indexed(snapshot: Snapshot):
    """A store holding `snapshot`'s index, built for nobody in particular as `mnemiq build` builds it."""
    con = init_store(":memory:")
    build_indexes(con, snapshot, EMBEDDER)
    return con


def _shown(snapshot: Snapshot, grants: GrantSet) -> tuple[set[str], set[str]]:
    """The questions of `snapshot`'s own that the opening screen offers, and that the prompt carries."""
    con = _indexed(snapshot)
    packet = retrieve(con, "anything", WHO, FixedGrants(grants), EMBEDDER, k=50, snapshot=snapshot,
                      columns=snapshot.columns, withheld=None, corrections_min_similarity=-1.0)
    own = {e.question for e in (*snapshot.examples, *snapshot.corrections)}
    offered = compose_starters(snapshot, grants, build_access_policy(snapshot, grants), limit=50)
    return own & set(offered), {e.question for e in (*packet.examples, *packet.corrections)}


READS = _example("How many patients have each diagnosis?", "SELECT diagnosis, COUNT(*) AS n FROM patient GROUP BY diagnosis")
NAMES = _example("How many patients are there, whatever their diagnosis?", "SELECT COUNT(*) AS n FROM patient")
WARDS = _example("How many wards are there?", "SELECT COUNT(*) AS n FROM ward", ["ward"])


def _as(example: Example, source: str) -> Example:
    return _example(example.question, example.sql, example.tables, example.object_id, source)


# --- its SQL ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("source", [None, "certified", "correction"])
@pytest.mark.parametrize("who", [_grants(), _grants(masked=["phi"]), _grants(cleared=["pii"])],
                         ids=["no clearance", "masked", "another clearance"])
def test_a_question_whose_sql_reads_a_hidden_column_is_shown_nowhere(who, source):
    assert _shown(_snapshot(_as(READS, source)), who) == (set(), set())


@pytest.mark.parametrize("source", [None, "certified", "correction"])
def test_it_is_shown_to_someone_who_reads_the_column(source):
    offered, carried = _shown(_snapshot(_as(READS, source)), _grants(cleared=["phi"]))
    assert carried == {READS.question}
    assert offered == (set() if source == "correction" else {READS.question}), "a correction is never an opening question"


def test_sql_no_parser_reads_is_offered_to_nobody_something_is_hidden_from():
    odd = _example("What does this ask?", "SELECT ((( FROM patient", source="certified")
    assert _shown(_snapshot(odd), _grants()) == (set(), set())
    assert _shown(_snapshot(odd), _grants(cleared=["pii", "phi"]))[0] == {odd.question}


# --- its words, where the model wrote them ---------------------------------------------------------------------------


def test_a_question_the_model_wrote_about_a_table_with_a_hidden_column_is_shown_nowhere():
    for who in (_grants(), _grants(masked=["phi"]), _grants("patient", "ward", "visit")):
        assert _shown(_snapshot(NAMES), who) == (set(), set())
    assert _shown(_snapshot(NAMES), _grants("patient", "ward", "visit", cleared=["phi"])) == ({NAMES.question},) * 2


@pytest.mark.parametrize("source", ["certified", "correction"])
def test_one_whose_words_a_person_chose_is_held_to_its_sql(source):
    offered, carried = _shown(_snapshot(_as(NAMES, source)), _grants())
    assert carried == {NAMES.question} and offered == (set() if source == "correction" else {NAMES.question})


def test_beside_a_question_of_the_models_a_certified_one_keeps_its_own_rule():
    """One snapshot holds both, about one table: the words of each are judged by who wrote them."""
    certified = _example("Is anyone's diagnosis missing?", "SELECT COUNT(*) AS n FROM patient", source="certified")
    assert _shown(_snapshot(NAMES, certified), _grants()) == ({certified.question},) * 2
    assert _shown(_snapshot(NAMES, certified), _grants(cleared=["phi"])) == ({certified.question, NAMES.question},) * 2


@pytest.mark.parametrize("source", [None, "certified"])
def test_the_table_a_question_is_kept_under_has_to_be_granted_in_both_places(source):
    kept = _example("How many wards are there?", "SELECT COUNT(*) AS n FROM ward", ["ward"], owner="claim", source=source)
    who = _grants("patient", "ward", "visit", cleared=["pii", "phi"])
    assert _shown(_snapshot(kept), who) == (set(), set())


def test_a_question_about_a_table_with_nothing_hidden_is_shown_beside_one_with():
    assert _shown(_snapshot(WARDS, READS, NAMES), _grants()) == ({WARDS.question},) * 2


@pytest.mark.parametrize("example", [NAMES, WARDS], ids=["it joins out to", "it is joined from"])
def test_every_table_joined_to_its_own_has_to_be_granted(example):
    """`patient` and `ward` are joined: a question written about either can name the other."""
    for missing in ("patient", "ward"):
        who = _grants(*(t for t in TABLES if t != missing), cleared=["pii", "phi"])
        assert _shown(_snapshot(example), who) == (set(), set()), missing
    assert _shown(_snapshot(example), _grants("patient", "ward", "visit", cleared=["phi"])) == ({example.question},) * 2


def test_the_columns_of_a_join_have_to_be_read_raw():
    """Its table's card names both sides of each join it lists, so a hidden key on the other side can be named."""
    columns = [c.model_copy(update={"pii_level": "pii"}) if c.id == "ward.id" else c for c in COLUMNS]
    city = _example("How many patients live in each city?", "SELECT city, COUNT(*) AS n FROM patient GROUP BY city")
    assert _shown(_snapshot(city, columns=columns), _grants(cleared=["phi"])) == (set(), set())
    assert _shown(_snapshot(city, columns=columns), _grants(cleared=["pii", "phi"])) == ({city.question},) * 2
    other = [c.model_copy(update={"pii_level": "pii"}) if c.id == "ward.name" else c for c in COLUMNS]
    assert _shown(_snapshot(city, columns=other), _grants(cleared=["phi"])) == ({city.question},) * 2, "no key of it"


@pytest.mark.parametrize("spelled", ["WARD", "Ward"])
def test_a_join_laid_by_hand_is_read_whatever_case_it_spells(spelled):
    joins = [_joins("PATIENT", "WARD_ID", spelled, "ID")]
    assert _shown(_snapshot(NAMES, relationships=joins), _grants("patient", "visit", cleared=["phi"])) == (set(), set())
    hidden = [c.model_copy(update={"pii_level": "pii"}) if c.id == "ward.id" else c for c in COLUMNS]
    assert _shown(_snapshot(NAMES, relationships=joins, columns=hidden), _grants(cleared=["phi"])) == (set(), set())
    assert _shown(_snapshot(NAMES, relationships=joins), _grants("patient", "ward", cleared=["phi"])) == ({NAMES.question},) * 2


def test_a_join_to_a_table_the_snapshot_does_not_hold_cannot_be_read_as_granted():
    joins = [*RELATIONSHIPS, _joins("patient", "id", "gone", "patient_id")]
    who = _grants(*TABLES, cleared=["phi"])
    assert _shown(_snapshot(NAMES, relationships=joins), who) == (set(), set())


def test_a_join_to_a_table_outside_the_snapshot_is_asked_of_everybody():
    """A certified join can lead to another source's table. Its name is on the card, and someone granted every table here
    and cleared for every column may not be granted that one: their own card leaves the join out."""
    joins = [*RELATIONSHIPS, _joins("patient", "id", "gone", "patient_id")]
    everything = _grants(cleared=["pii", "phi"])
    assert _shown(_snapshot(NAMES, WARDS, relationships=joins), everything) == ({WARDS.question},) * 2
    granted = _grants(*TABLES, "gone", cleared=["pii", "phi"])
    assert _shown(_snapshot(NAMES, WARDS, relationships=joins), granted) == ({NAMES.question, WARDS.question},) * 2
    # Nobody here knows the level of the column it joins by, so that takes someone from whom nothing here is withheld.
    partly = _grants(*TABLES, "gone", cleared=["phi"])
    assert _shown(_snapshot(NAMES, WARDS, relationships=joins), partly) == ({WARDS.question},) * 2
    # A comment elsewhere is still shown to someone from whom nothing in the snapshot is withheld.
    columns = [c.model_copy(update={"comment": "x"}) if c.id == "ward.name" else c for c in COLUMNS]
    assert _shown(_snapshot(WARDS, relationships=joins, columns=columns), everything) == ({WARDS.question},) * 2


@pytest.mark.parametrize("why", ["the joins could not be read", "certified examples are unmarked", "sources are merged"])
def test_a_join_outside_is_asked_where_the_other_joins_are_not_known(why):
    """A certified join is laid after the pass that reads joins, so one can be there though that pass failed."""
    more = {"the joins could not be read": {"jobs": [Job(id="infer:relationships", source_id="s", kind="join", status="failed")]},
            "certified examples are unmarked": {"certified_refs": [CertifiedRef(object_type="example", object_id="x", version_hash="h")]},
            "sources are merged": {}}[why]
    snapshot = _snapshot(NAMES, WARDS, relationships=[*RELATIONSHIPS, _joins("patient", "id", "gone", "patient_id")], **more)
    tables = list(TABLES)
    if why == "sources are merged":
        snapshot, tables = _merged(snapshot), [f"cat.{t}" for t in TABLES]
    assert _shown(snapshot, _grants(*tables, cleared=["pii", "phi"])) == ({WARDS.question},) * 2


@pytest.mark.parametrize("join", [_joins("patient", "id", "gone", "patient_id"), _joins("gone", "patient_id", "patient", "id"),
                                  _joins("PATIENT", "ID", "gone", "patient_id")], ids=["out", "in", "spelled in another case"])
def test_a_merge_leaves_out_the_models_questions_of_a_join_outside_and_says_so(join, caplog):
    """Whoever asks, since the merge cannot say which table it was; a certified one stays, as its words were chosen."""
    from mnemiq.semantic import federation

    federation._say_joined_outside.cache_clear()
    certified = _example("Certified?", "SELECT COUNT(*) AS n FROM patient", source="certified")
    with caplog.at_level("WARNING"):
        merged = _merged(_snapshot(NAMES, WARDS, certified, relationships=[*RELATIONSHIPS, join]))
    assert {e.question for e in merged.examples} == {WARDS.question, certified.question}
    (said,) = [r.getMessage() for r in caplog.records if "left out" in r.getMessage()]
    assert "1 example question(s)" in said and "patient" in said
    caplog.clear()
    assert len(_merged(_snapshot(NAMES, WARDS, certified)).examples) == 3, "the control: joins inside the source"
    assert not [r for r in caplog.records if "left out" in r.getMessage()]


def test_a_table_known_by_its_binding_alone_counts_as_one_there_is():
    """Its columns may not have been read. Its comment and its name are held all the same, and another table's comment can
    name it, so someone not granted it is not someone from whom nothing is withheld."""
    snapshot = _snapshot(WARDS)
    bindings = [*(b.model_copy(update={"comment": "See audit."}) if b.object_id == "ward" else b for b in snapshot.source_bindings),
                SourceBinding(id="audit", source_id="s", object_id="audit", source_object="audit", binding_type="table")]
    snapshot = snapshot.model_copy(update={"source_bindings": bindings})
    assert _shown(snapshot, _grants(cleared=["pii", "phi"])) == (set(), set())
    assert _shown(snapshot, _grants(*TABLES, "audit", cleared=["pii", "phi"])) == ({WARDS.question},) * 2


@pytest.mark.parametrize("source", [None, "certified", "correction"])
def test_the_prompt_asks_the_snapshot_which_columns_are_hidden(source):
    """A caller that hands retrieval the snapshot and not its columns again is not one with no hidden column."""
    snapshot = _snapshot(_as(READS, source))
    packet = retrieve(_indexed(snapshot), "anything", WHO, FixedGrants(_grants()), EMBEDDER, k=50,
                      snapshot=snapshot, withheld=None, corrections_min_similarity=-1.0)
    assert (packet.examples, packet.corrections) == ([], [])


def test_sql_already_judged_for_someone_is_not_parsed_again():
    """The opening screen looks past every question it may not offer, so on a large snapshot it reads the SQL of many.
    The answer is the SQL's and the hidden columns' alone."""
    from mnemiq.semantic.retrieval import _reads_only_raw

    many = [_example(f"How many have each diagnosis ({i})?", f"SELECT diagnosis, {i} AS n FROM patient", source="certified")
            for i in range(50)]
    snapshot, who = _snapshot(*many), _grants()
    policy = build_access_policy(snapshot, who)
    assert compose_starters(snapshot, who, policy) == []
    before = _reads_only_raw.cache_info().misses
    assert compose_starters(snapshot, _grants(), policy) == [] and _reads_only_raw.cache_info().misses == before
    assert compose_starters(snapshot, _grants(cleared=["phi"]), policy, limit=1) == [many[0].question], "asked per person"


def test_a_join_by_a_column_the_snapshot_does_not_hold_cannot_be_read_as_readable():
    joins = [_joins("patient", "ward_id", "ward", "code")]
    assert _shown(_snapshot(NAMES, relationships=joins), _grants(cleared=["phi"])) == (set(), set())
    assert _shown(_snapshot(NAMES, relationships=joins), _grants(cleared=["pii", "phi"])) == ({NAMES.question},) * 2


def test_the_table_it_was_written_from_counts_though_its_sql_reads_another():
    """Written from `patient`'s card, answered from `ward` alone: its words are still `patient`'s."""
    other = _example("How many wards take patients, whatever their diagnosis?", "SELECT COUNT(*) AS n FROM ward", ["ward"],
                     owner="patient")
    assert _shown(_snapshot(other), _grants()) == (set(), set())
    assert _shown(_snapshot(other), _grants("ward", cleared=["phi"])) == (set(), set())
    assert _shown(_snapshot(other), _grants(cleared=["phi"])) == ({other.question},) * 2


def test_a_table_its_sql_reads_has_to_be_readable_whole_too():
    both = _example("What was claimed in each ward?", "SELECT SUM(c.amount) AS n FROM ward w JOIN claim c ON c.id = w.id",
                    ["ward", "claim"])
    assert _shown(_snapshot(both), _grants(cleared=["phi"])) == (set(), set()), "`claim.holder` is hidden"
    assert _shown(_snapshot(both), _grants(cleared=["pii", "phi"])) == ({both.question},) * 2


@pytest.mark.parametrize("where", ["its table", "a column of it"])
def test_a_database_comment_on_its_table_can_name_anything(where):
    """The card it was written from carried the comment, and a comment can name any table or column there is. So it is
    shown only to someone from whom nothing in the snapshot is withheld, as the comment itself is."""
    snapshot = _snapshot(WARDS)
    if where == "its table":
        bindings = [b.model_copy(update={"comment": "See claim.holder."}) if b.object_id == "ward" else b
                    for b in snapshot.source_bindings]
        snapshot = snapshot.model_copy(update={"source_bindings": bindings})
    else:
        snapshot = snapshot.model_copy(update={"columns": [
            c.model_copy(update={"comment": "As claim.holder."}) if c.id == "ward.name" else c for c in COLUMNS]})
    everything = _grants(cleared=["pii", "phi"])
    for who in (_grants(cleared=["phi"]), _grants("patient", "ward", "visit", cleared=["pii", "phi"])):
        assert _shown(snapshot, who) == (set(), set())
    assert _shown(snapshot, everything) == ({WARDS.question},) * 2
    elsewhere = _snapshot(WARDS, columns=[
        c.model_copy(update={"comment": "As patient.diagnosis."}) if c.id == "claim.amount" else c for c in COLUMNS])
    assert _shown(elsewhere, _grants()) == ({WARDS.question},) * 2, "a comment its card did not carry says nothing"


# --- snapshots that cannot say what it was written from --------------------------------------------------------------


def _merged(snapshot: Snapshot) -> Snapshot:
    from mnemiq.config import SourceSpec
    from mnemiq.semantic.federation import merge_snapshots

    return merge_snapshots([(SourceSpec(id="s", kind="sqlite", target="s.db", catalog="cat", schema="main"), snapshot)])


def test_a_merged_snapshot_holds_no_joins_so_something_hidden_hides_it():
    merged = _merged(_snapshot(WARDS, _as(NAMES, "certified")))
    tables = [f"cat.{t}" for t in TABLES]
    certified = next(e.question for e in merged.examples if e.source)
    assert _shown(merged, _grants(*tables)) == ({certified},) * 2
    assert _shown(merged, _grants(*tables, cleared=["pii", "phi"])) == ({certified, WARDS.question},) * 2


def test_joins_that_could_not_be_read_are_not_joins_there_are_none_of():
    """The pass that reads the joins can fail, and the snapshot then holds none (`infer:relationships`, failed)."""
    failed = Job(id="infer:relationships", source_id="s", kind="join", status="failed")
    snapshot = _snapshot(WARDS, relationships=[], jobs=[failed])
    assert _shown(snapshot, _grants()) == (set(), set())
    assert _shown(snapshot, _grants(cleared=["pii", "phi"])) == ({WARDS.question},) * 2
    read = _snapshot(WARDS, relationships=[], jobs=[failed.model_copy(update={"status": "done"})])
    assert _shown(read, _grants()) == ({WARDS.question},) * 2


def test_a_row_filter_that_takes_out_every_certified_question_leaves_the_models_as_they_were():
    """What a request is shown of a snapshot leaves out an example reading a filtered table. With no certified one left,
    the snapshot must not read as one from before certified examples were marked."""
    from mnemiq.semantic.withheld import filtered_scoped

    claims = _example("How many claims are there?", "SELECT COUNT(*) AS n FROM claim", ["claim"], source="certified")
    snapshot = _snapshot(WARDS, claims, certified_refs=[CertifiedRef(object_type="example", object_id="x", version_hash="h")],
                         jobs=[Job(id="discover:views", source_id="s", kind="discover", status="done")])
    who = GrantSet(frozenset(TABLES), row_filters={"claim": "id > 0"})
    assert _shown(filtered_scoped(snapshot, who, shown=True), who) == ({WARDS.question},) * 2


def test_certified_questions_laid_before_any_was_marked_are_held_as_the_models():
    """An engine from before `Example.source` laid certified examples beside the model's with nothing to tell them apart,
    and the tables they state are not what was checked."""
    old = _snapshot(WARDS, certified_refs=[CertifiedRef(object_type="example", object_id="x", version_hash="h")])
    assert _shown(old, _grants()) == (set(), set())
    assert _shown(old, _grants(cleared=["pii", "phi"])) == ({WARDS.question},) * 2


# --- what is left ----------------------------------------------------------------------------------------------------


def test_the_opening_screen_fills_up_from_what_may_be_shown():
    """Withheld questions take no place: one after them is offered, and the screen composes its own where none is left."""
    third = _example("Which ward is first?", "SELECT MIN(name) AS n FROM ward", ["ward"])
    snapshot = _snapshot(READS, NAMES, WARDS, WARDS, third)
    who = _grants()
    policy = build_access_policy(snapshot, who)
    assert compose_starters(snapshot, who, policy, limit=2) == [WARDS.question, third.question]
    amounts = [c.model_copy(update={"semantic_type": "amount"}) if c.id == "claim.amount" else c for c in COLUMNS]
    left = _snapshot(READS, NAMES, columns=amounts)
    assert compose_starters(left, who, build_access_policy(left, who)) == ["What is the total amount in claim?"]


def test_withheld_questions_take_no_place_in_the_prompt_either():
    """Left out before the examples are cut to the most alike, so the one that may be shown is found behind them."""
    many = [_example(f"How many patients are there, whatever their diagnosis ({i})?", "SELECT COUNT(*) AS n FROM patient")
            for i in range(12)]  # more than the nine the cut keeps
    snapshot = _snapshot(*many, WARDS)
    packet = retrieve(_indexed(snapshot), many[0].question, WHO, FixedGrants(_grants()), EMBEDDER, k=3, snapshot=snapshot,
                      columns=snapshot.columns, withheld=None)
    assert [e.question for e in packet.examples] == [WARDS.question]


# --- from the command to the screen and the prompt --------------------------------------------------------------------


@pytest.mark.parametrize("wrote", [READS, NAMES], ids=["its SQL", "its words"])
def test_from_enrichment_to_what_a_clerk_is_shown(tmp_path, monkeypatch, wrote):
    import os

    for name in [n for n in os.environ if n.startswith("MNEMIQ_")]:
        monkeypatch.delenv(name)
    source = tmp_path / "clinic.sqlite"
    con = sqlite3.connect(source)
    con.executescript("""
        CREATE TABLE patient (id INTEGER PRIMARY KEY, diagnosis TEXT, city TEXT);
        INSERT INTO patient VALUES (1, 'asthma', 'Oslo'), (2, 'diabetes', 'Bergen'), (3, 'asthma', 'Oslo');
    """)
    con.commit()
    con.close()
    (tmp_path / "sources.json").write_text(json.dumps([{"id": "clinic", "kind": "sqlite", "target": str(source),
                                                        "catalog": "clinic", "schema": "main"}]))
    (tmp_path / "authz.json").write_text(json.dumps({"roles": {
        "clerk": ["patient"], "doctor": {"read": ["patient"], "pii_clearance": ["phi"]}}}))

    def rule(request):
        asked = "\n".join(str(m.get("content")) for m in request["messages"])
        if "Document these columns" in asked:
            return json.dumps({"columns": [
                {"name": n, "description": f"about {n}", "pii_level": "phi" if n == "diagnosis" else "none"}
                for n in re.findall(r"^- (\S+) \(type=", asked, re.MULTILINE)]})
        if "(question, SQL) pairs" in asked:
            return json.dumps({"examples": [{"question": wrote.question, "sql": wrote.sql}]})
        return None

    with StubModel(rule, sql="SELECT COUNT(*) AS n FROM patient") as stub:
        settings = Settings(sources_path=str(tmp_path / "sources.json"), store_path=str(tmp_path / "store.duckdb"),
                            authz_path=str(tmp_path / "authz.json"), llm_base_url=stub.url, llm_api_key="k",
                            llm_model="stub-model", embed_base_url=stub.url, embed_api_key="k",
                            embed_model="stub-embedder", enrich_examples=True, enrich_facts=False)
        assert _cmd_enrich(settings) == 0 and _cmd_build(settings) == 0
        runtime = build_runtime(settings)
        for role, sees in (("clerk", False), ("doctor", True)):
            who = IdentityContext(tenant_id="t", principal_id=role, roles=[role])
            assert (wrote.question in runtime.scope(who)["starters"]) is sees, role
            before = len(stub.requests)
            assert not runtime.ask("How many patients are there?", who).deferred
            carried = json.dumps(stub.requests[before:])
            assert (wrote.question in carried) is sees, role

"""The writer is shown the corrections approved for closely related questions, only where a deployment says how alike is
close, and only to someone whose access already shows them what the correction names."""

import dataclasses
import math

import pytest

from mnemiq.authz.grants import GrantSet
from mnemiq.config import Settings
from mnemiq.contract import ApprovedCorrection, Column, Example, IdentityContext, Snapshot
from mnemiq.generate.prompts import system_prompt, user_prompt, writer_user_prompt
from mnemiq.llm.window import largest_prompts
from mnemiq.semantic.retrieval import MAX_CORRECTIONS, retrieve
from mnemiq.semantic.store import build_indexes, clear_example_index
from mnemiq.store.bootstrap import init_store
from mnemiq.superset.grants import FixedGrants

ASKED = "How much was claimed?"
WHO = IdentityContext(tenant_id="acme", principal_id="ada")


class Alike:
    """An embedder whose questions are as alike to `ASKED` as `alike` says, and everything else not at all."""

    dim = 3

    def __init__(self, alike: dict[str, float]) -> None:
        self._alike = alike | {ASKED: 1.0}

    def embed(self, texts):
        of = [self._alike.get(text, 0.0) for text in texts]
        return [[s, math.sqrt(1 - s * s), 0.0] if s else [0.0, 0.0, 1.0] for s in of]


def _column(table, name, **fields):
    return Column(id=f"{table}.{name}", object_id=table, name=name, data_type="VARCHAR", **fields)


def _of(question, sql="SELECT sum(amount) FROM claim", tables=("claim",), source="correction", id_="fb-1"):
    of = {"question": question, "sql": sql, "tables": list(tables), "object_id": tables[0]}
    return ApprovedCorrection(correction_id=id_, **of) if source == "correction" else Example(source=source, **of)


def _snapshot(*held, version="v1"):
    corrections = [one for one in held if isinstance(one, ApprovedCorrection)]
    return Snapshot(version=version, source_id="acme", created_at="t", corrections=corrections,
                    examples=[one for one in held if one not in corrections], columns=[
        _column("claim", "amount"), _column("claim", "person_id"), _column("person", "person_id"),
        _column("person", "name", pii_level="pii")])


def _shown(snapshot, alike, at_least, *, grants=None, indexed=None, **more):
    con, embedder = init_store(":memory:"), Alike(alike)
    build_indexes(con, indexed or snapshot, embedder)
    grants = grants or GrantSet(frozenset({"claim", "person"}), pii_clearance=frozenset({"pii"}))
    return retrieve(con, ASKED, WHO, FixedGrants(grants), embedder, snapshot=snapshot, columns=snapshot.columns,
                    corrections_min_similarity=at_least, **{"withheld": None, **more})


CLOSE, FAR = "What was claimed in all?", "Who claimed?"
ALIKE = {CLOSE: 0.9, FAR: 0.5}


def test_none_is_shown_until_a_deployment_says_how_alike_is_close():
    snapshot = _snapshot(_of(CLOSE), _of("How many claims?", source=None), _of("Total?", source="certified"))
    packet = _shown(snapshot, ALIKE, None)
    assert packet.corrections == []
    assert {e.source for e in packet.examples} == {None}, "what a packet carries says no more than it did"
    assert {e.question for e in packet.examples} == {"How many claims?", "Total?"}, "and it is never one of the examples"
    assert CLOSE not in user_prompt(packet)


def test_one_at_least_as_alike_as_that_is_shown_and_a_further_one_is_not():
    snapshot = _snapshot(_of(FAR, id_="fb-2"), _of(CLOSE))
    assert [e.question for e in _shown(snapshot, ALIKE, 0.75).corrections] == [CLOSE]
    assert [e.question for e in _shown(snapshot, ALIKE, 0.5).corrections] == [CLOSE, FAR], "nearest first, the cut-off in"
    assert _shown(snapshot, ALIKE, 0.95).corrections == []


def test_the_nearest_five_are_shown():
    alike = {f"Q{n}?": 0.99 - n / 100 for n in range(8)}
    snapshot = _snapshot(*(_of(question, id_=question) for question in reversed(alike)))
    assert MAX_CORRECTIONS == 5
    assert [e.question for e in _shown(snapshot, alike, 0.75, k=2).corrections] == ["Q0?", "Q1?", "Q2?", "Q3?", "Q4?"]


def test_one_a_person_may_read_is_found_however_many_nearer_ones_they_may_not():
    nearer = [_of(f"N{n}?", sql=f"SELECT name FROM person WHERE name = 'n{n}'", tables=("person",), id_=f"fb-n{n}") for n in range(40)]
    alike = {one.question: 0.99 for one in nearer} | ALIKE
    uncleared = GrantSet(frozenset({"claim", "person"}))
    assert [c.question for c in _shown(_snapshot(*nearer, _of(CLOSE)), alike, 0.75, grants=uncleared).corrections] == [CLOSE]


BY_NAME = _of(CLOSE, sql="SELECT sum(amount) FROM claim JOIN person USING (person_id) WHERE name = 'Ada Example'",
              tables=("claim", "person"))


@pytest.mark.parametrize("grants,seen", [
    (GrantSet(frozenset({"claim", "person"}), pii_clearance=frozenset({"pii"})), True),
    (GrantSet(frozenset({"claim", "person"})), False),
    (GrantSet(frozenset({"claim"}), pii_clearance=frozenset({"pii"})), False),
], ids=["who reads all it does", "who does not read the personal column", "who is not granted one of its tables"])
def test_only_who_may_read_all_that_it_does_is_shown_one(grants, seen):
    packet = _shown(_snapshot(BY_NAME), ALIKE, 0.75, grants=grants)
    assert bool(packet.corrections) is seen
    assert ("Ada Example" in user_prompt(packet)) is seen


def test_nor_who_is_kept_from_some_rows_of_a_table_it_reads():
    assert _shown(_snapshot(BY_NAME), ALIKE, 0.75, withheld=lambda table: table == "person").corrections == []


def test_the_snapshot_a_request_is_shown_holds_none_that_reads_a_table_withheld_from_it():
    from mnemiq.semantic.withheld import withhold

    total = _of(CLOSE, id_="fb-2")
    shown = withhold(_snapshot(BY_NAME, total), lambda table: table != "person", harvested=True, shown=True)
    assert shown.corrections == [total]


def test_one_the_served_snapshot_no_longer_holds_is_not_shown_from_the_index():
    kept, retired = _of(CLOSE), _of("And in all?", id_="fb-2")
    alike = ALIKE | {retired.question: 0.95}
    served, indexed = _snapshot(kept, version="v2"), _snapshot(kept, retired)
    assert [e.question for e in _shown(served, alike, 0.75, indexed=indexed).corrections] == [CLOSE]


def test_nor_one_retired_that_an_example_still_held_repeats():
    # Word for word: the older index would show it as one a person approves.
    written = _of(CLOSE, source=None)
    packet = _shown(_snapshot(written, version="v2"), ALIKE, 0.75, indexed=_snapshot(written, _of(CLOSE)))
    assert packet.corrections == [] and [e.question for e in packet.examples] == [CLOSE]


def test_a_store_indexed_before_there_were_corrections_shows_none(caplog):
    con, snapshot, embedder = init_store(":memory:"), _snapshot(_of(CLOSE)), Alike(ALIKE)
    build_indexes(con, snapshot, embedder)
    con.execute("DROP TABLE correction")
    grants = FixedGrants(GrantSet(frozenset({"claim"})))
    packet = retrieve(con, ASKED, WHO, grants, embedder, snapshot=snapshot, columns=snapshot.columns, withheld=None,
                      corrections_min_similarity=0.75)
    assert packet.corrections == [] and packet.cards and caplog.text == ""


def _indexed(con) -> dict[str, list[str]]:
    held = {}
    for table in ("example", "correction"):
        with_questions = con.execute("SELECT 1 FROM duckdb_tables() WHERE table_name = ?", [table]).fetchone()
        held[table] = sorted(q for (q,) in con.execute(f"SELECT question FROM {table}").fetchall()) if with_questions else []
    return held


def test_corrections_are_indexed_apart_and_go_with_the_rest():
    con, embedder = init_store(":memory:"), Alike(ALIKE)
    both = _snapshot(_of(CLOSE), _of("How many claims?", source=None))
    assert build_indexes(con, both, embedder) == (2, 2)
    assert _indexed(con) == {"example": ["How many claims?"], "correction": [CLOSE]}
    build_indexes(con, _snapshot(_of(FAR), version="v2"), embedder)
    assert _indexed(con) == {"example": [], "correction": [FAR]}
    clear_example_index(con, "acme")
    assert _indexed(con) == {"example": [], "correction": []}
    build_indexes(con, both, embedder)
    build_indexes(con, both.model_copy(update={"source_id": "federated", "examples": [], "corrections": []}), embedder, sole=True)
    assert _indexed(con) == {"example": [], "correction": []}, "a federated index stands in for its members'"


# -- the prompt -------------------------------------------------------------------------------------------------------

def _packet():
    return _shown(_snapshot(_of(CLOSE), _of("How many claims?", sql="SELECT count(*) FROM claim", source=None)), ALIKE, 0.75)


@pytest.mark.parametrize("layout", ["question_first", "question_last"])
def test_the_writer_reads_them_in_a_section_that_says_whose_they_are_and_what_wins(layout):
    from mnemiq.contract import Definition

    packet = dataclasses.replace(_packet(), definitions=[
        Definition(id="d", term="claimed", domain="ops", definition="Gross of recoveries.", bound_objects=["claim"])])
    text = writer_user_prompt(packet, layout)
    heading = ("CORRECTIONS (queries a person here approved for closely related questions -- adapt, don't copy blindly; the "
               "definitions and measures above win where they differ):")
    at = [text.index(part) for part in ("Gross of recoveries.", heading, f"Q: {CLOSE}\nSQL: SELECT sum(amount) FROM claim",
                                        "WORKED EXAMPLES", "TABLES:")]
    assert at == sorted(at)


def test_with_none_to_show_the_prompt_is_what_it_was():
    packet = _packet()
    without = dataclasses.replace(packet, corrections=[])
    assert "CORRECTIONS" not in user_prompt(without)
    assert "CORRECTIONS" not in system_prompt(dialect="duckdb")


def test_the_judge_is_not_shown_them():
    from mnemiq.generate.prompts import meaning_sections

    assert not any("CORRECTIONS" in line or CLOSE in line for line in meaning_sections(_packet()))


# -- a question being graded ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("case_id,question,left", [
    ("fb-1", "Another wording?", ["fb-2"]), ("bird-7", "what was  claimed in ALL", ["fb-2"]),
    (None, CLOSE, ["fb-2"]), ("bird-7", ASKED, ["fb-1", "fb-2"]),
], ids=["its own case's", "its own question's", "asked by no case", "another question's stays"])
def test_the_correction_that_holds_its_answer_is_left_out(case_id, question, left):
    from mnemiq.semantic.retrieval import without_its_own_correction

    # An example enrichment or a record supplied is no one's answer to a case: this one asks a corrected question and stays.
    snapshot = _snapshot(_of(CLOSE), _of(FAR, id_="fb-2"), _of(CLOSE, source="certified"))
    kept = without_its_own_correction(snapshot, case_id, question)
    assert [c.correction_id for c in kept.corrections] == left and kept.examples == snapshot.examples
    assert kept.version == snapshot.version


# -- the longest prompt -----------------------------------------------------------------------------------------------

def _settings(**fields):
    return Settings(**{"llm_base_url": "http://127.0.0.1:9/v1", "llm_api_key": "k", "llm_model": "m", "retrieval_k": 2, **fields})


@pytest.mark.parametrize("cleared,longest", [(frozenset({"pii"}), 5), (frozenset(), 0)])
def test_the_longest_prompt_counts_the_five_that_add_the_most(cleared, longest):
    long = [_of(f"Q{n}?", sql=f"SELECT sum(amount) AS {'x' * 40} FROM claim JOIN person ON name = 'n{n}'",
                tables=("claim", "person"), id_=f"fb-{n}") for n in range(7)]
    snapshot = _snapshot(*long, _of("Short?", sql="SELECT 1 FROM claim"))
    con = init_store(":memory:")
    build_indexes(con, snapshot, Alike({}))
    grants = GrantSet(frozenset({"claim", "person"}), pii_clearance=cleared)
    _system, bound, real, _cards = largest_prompts(con, snapshot, _settings(corrections_min_similarity=0.75), "duckdb", grants)
    for text in (bound, real):
        assert text.count("x" * 40) == longest and ("Short?" in text) is (longest == 0)
    _system, bound, _real, _cards = largest_prompts(con, snapshot, _settings(), "duckdb", grants)
    assert "CORRECTIONS" not in bound


def test_the_longest_prompt_holds_no_correction_but_the_served_snapshots():
    """The count sends the prompt to the endpoint. The store keeps every source's under one table, and its index can be an
    earlier snapshot's: another source's correction, or one since retired, over a table of the same name is not sent."""
    con, embedder = init_store(":memory:"), Alike({})
    other = _snapshot(_of("Theirs?", sql="SELECT 'another source' FROM claim")).model_copy(update={"source_id": "other"})
    build_indexes(con, other, embedder)
    build_indexes(con, _snapshot(_of("Kept?"), _of("Retired?", sql="SELECT 'retired' FROM claim", id_="fb-2"),
                                 _of("Theirs too?", sql="SELECT 'an example gone' FROM claim", source=None)), embedder)
    grants = GrantSet(frozenset({"claim", "person"}), pii_clearance=frozenset({"pii"}))
    for text in largest_prompts(con, _snapshot(_of("Kept?"), version="v2"), _settings(corrections_min_similarity=0.75),
                                "duckdb", grants)[1:3]:
        assert "Q: Kept?" in text
        assert not [gone for gone in ("another source", "retired", "an example gone") if gone in text]


# -- the setting ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("value", [0, -0.5, 1.5, "close"])
def test_a_cut_off_no_two_questions_can_have_is_refused(value):
    with pytest.raises(ValueError, match="corrections_min_similarity"):
        _settings(corrections_min_similarity=value)


def test_a_blank_one_is_unset(monkeypatch):
    # `.env.example` renders an unset default blank, and a sourced copy sets the variable to "".
    monkeypatch.setenv("MNEMIQ_CORRECTIONS_MIN_SIMILARITY", "")
    assert Settings().corrections_min_similarity is None


def test_a_profile_that_shows_none_keeps_its_version(monkeypatch):
    from mnemiq.generate import prompts
    from mnemiq.profiles import profile_version, resolved_view

    off, on = _settings(), _settings(corrections_min_similarity=0.75)
    assert "corrections_min_similarity" not in resolved_view(off, "duckdb")["settings"]
    versions = [profile_version(one, "duckdb") for one in (off, on, _settings(corrections_min_similarity=0.64))]
    assert len(set(versions)) == 3
    monkeypatch.setattr(prompts, "CORRECTIONS_HEADING", "SOMETHING ELSE:")
    assert profile_version(off, "duckdb") == versions[0] and profile_version(on, "duckdb") != versions[1]


def test_superset_mode_refuses_it():
    # That mode shows the model no example: set, it would run nowhere and read as having no effect.
    from mnemiq.profiles import ProfileFileError, load_profiles

    superset = {"superset_mcp_url": "http://127.0.0.1:9/mcp", "superset_database_id": 1}
    assert load_profiles(_settings(**superset))
    with pytest.raises(ProfileFileError, match="corrections_min_similarity.*Superset"):
        load_profiles(_settings(**superset, corrections_min_similarity=0.75))


def test_a_starter_never_sets_it(tmp_path):
    # The number belongs to the deployment's embedder, and a starter to a chat model's build.
    from mnemiq.profiles import _NOT_IN_A_STARTER

    assert "corrections_min_similarity" in _NOT_IN_A_STARTER

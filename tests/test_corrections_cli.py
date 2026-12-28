"""`mnemiq feedback` and `mnemiq corrections`, run as a person runs them, over a source and the snapshot enrich saved."""

import json
import sqlite3

import pytest

from mnemiq.adapters.sqlite import SQLiteAdapter
from mnemiq.cli import build_parser, main
from mnemiq.enrichment.pipeline import content_version, enrich_structural
from mnemiq.eval.golden import load_cases
from mnemiq.feedback.corrections import load_corrections, save_corrections
from mnemiq.store.bootstrap import init_store
from mnemiq.store.snapshot_store import save_snapshot

ACME = """
CREATE TABLE person (person_id INTEGER PRIMARY KEY, name TEXT, city TEXT);
CREATE TABLE claim (claim_id INTEGER PRIMARY KEY, person_id INTEGER REFERENCES person(person_id), amount INTEGER);
INSERT INTO person VALUES (1, 'Ada Example', 'Paris'), (2, 'Bo Example', 'Lima');
INSERT INTO claim VALUES (1, 1, 10), (2, 1, 20), (3, 2, 30);
"""
TOTAL = ("How much was claimed?", "SELECT sum(amount) FROM claim")


@pytest.fixture
def acme(tmp_path, monkeypatch):
    """A deployment reading one SQLite source, enriched; `run` gives what a command returned and printed."""
    source, store = tmp_path / "acme.sqlite", tmp_path / "kept" / "store.duckdb"
    store.parent.mkdir()
    con = sqlite3.connect(source)
    con.executescript(ACME)
    con.commit()
    con.close()
    manifest = tmp_path / "sources.json"
    manifest.write_text(json.dumps([{"id": "acme-claims", "kind": "sqlite", "target": str(source), "catalog": "acme",
                                     "schema": "main"}]))
    snapshot = enrich_structural(SQLiteAdapter(str(source)), "acme-claims")
    snapshot = snapshot.model_copy(update={"columns": [
        c.model_copy(update={"pii_level": "pii"}) if c.id == "person.name" else c for c in snapshot.columns]})
    snapshot.version = content_version(snapshot)
    con = init_store(str(store))
    save_snapshot(con, snapshot)
    con.close()
    monkeypatch.chdir(tmp_path)
    for name, value in {"MNEMIQ_SOURCES_PATH": manifest, "MNEMIQ_STORE_PATH": store, "MNEMIQ_PRINCIPAL": "ada"}.items():
        monkeypatch.setenv(name, str(value))
    return tmp_path


@pytest.fixture
def run(acme, capsys):
    def command(*words: str) -> tuple[int, str]:
        code = main(list(words))
        printed = capsys.readouterr()
        return code, printed.out + printed.err

    return command


def _held(acme):
    return load_corrections(str(acme / "kept" / "corrections.json"))


def _feedback(run, question=TOTAL[0], sql=TOTAL[1], *more):
    return run("feedback", "--question", question, "--sql", sql, *more)


def test_feedback_saves_a_correction_that_passes_as_waiting_and_says_it_is_not_shown(acme, run):
    code, said = _feedback(run, *TOTAL, "--note", "gross")
    assert code == 0
    one, = _held(acme)
    assert (one.question, one.sql) == TOTAL
    assert (one.state, one.by, one.note, one.source_id, one.approved_by) == ("waiting", "ada", "gross", "acme-claims", None)
    assert one.id in said and "not shown to the model" in said
    case, = load_cases(str(acme / "kept" / "eval-cases.json"))
    assert (case.id, case.question, case.gold_sql, case.db_id) == (one.id, *TOTAL, "acme-claims")


def test_the_same_feedback_twice_adds_nothing(acme, run):
    _feedback(run)
    code, said = _feedback(run)
    assert code == 0 and "already saved" in said
    assert len(_held(acme)) == 1 and len(load_cases(str(acme / "kept" / "eval-cases.json"))) == 1


def test_feedback_the_engine_refuses_is_not_saved_and_says_why(acme, run):
    code, said = _feedback(run, "By colour?", "SELECT colour FROM claim")
    assert code == 1 and "not saved" in said and "colour" in said
    assert _held(acme) == [] and not (acme / "kept" / "eval-cases.json").exists()


def test_the_eval_case_goes_where_it_is_sent(acme, run):
    assert _feedback(run, *TOTAL, "--golden", str(acme / "evals" / "mine.json"))[0] == 0
    assert len(load_cases(str(acme / "evals" / "mine.json"))) == 1


def test_a_correction_is_approved_by_name_and_retired(acme, run):
    _feedback(run)
    id_ = _held(acme)[0].id
    code, said = run("corrections", "approve", id_, "--by", "bo")
    assert code == 0 and "not shown to the model" in said
    one, = _held(acme)
    assert (one.state, one.by, one.approved_by) == ("approved", "ada", "bo") and one.approved_at
    assert run("corrections", "approve", id_)[1].startswith(f"{id_} is already approved, by bo")
    assert run("corrections", "retire", id_)[0] == 0
    assert (_held(acme)[0].state, _held(acme)[0].approved_by) == ("retired", None)


def test_the_person_who_wrote_it_may_approve_it(acme, run):
    _feedback(run)
    assert run("corrections", "approve", _held(acme)[0].id)[0] == 0
    assert (_held(acme)[0].by, _held(acme)[0].approved_by) == ("ada", "ada")


@pytest.mark.parametrize("words", [("feedback", "--question", TOTAL[0], "--sql", TOTAL[1]), ("corrections", "approve", "fb-1")])
def test_nobody_named_is_refused(acme, run, monkeypatch, words):
    monkeypatch.delenv("MNEMIQ_PRINCIPAL")
    code, said = run(*words)
    assert code == 1 and "--by" in said
    assert _held(acme) == []


def test_a_second_answer_to_an_approved_question_waits_until_the_first_is_retired(acme, run):
    _feedback(run)
    first = _held(acme)[0].id
    run("corrections", "approve", first)
    code, said = _feedback(run, "how much was claimed", "SELECT sum(amount) FROM claim WHERE amount > 10")
    assert code == 0 and first in said, "saved, and what it is at odds with is named"
    second = _held(acme)[1].id
    code, said = run("corrections", "approve", second)
    assert code == 1 and first in said
    run("corrections", "retire", first)
    assert run("corrections", "approve", second)[0] == 0
    assert [c.state for c in _held(acme)] == ["retired", "approved"]


def test_one_that_names_a_persons_value_asks_to_be_read_first(acme, run):
    code, said = _feedback(run, "How much did Ada claim?",
                           "SELECT sum(amount) FROM claim JOIN person USING (person_id) WHERE name = 'Ada Example'")
    assert code == 0 and "--yes" in said
    id_ = _held(acme)[0].id
    code, said = run("corrections", "approve", id_)
    assert code == 1 and "--yes" in said and _held(acme)[0].state == "waiting"
    assert run("corrections", "approve", id_, "--yes")[0] == 0


def test_approving_checks_again(acme, run):
    _feedback(run)
    con = sqlite3.connect(acme / "acme.sqlite")
    con.executescript("ALTER TABLE claim RENAME COLUMN amount TO gross;")
    con.close()
    code, said = run("corrections", "approve", _held(acme)[0].id)
    assert code == 1 and "not approved" in said and _held(acme)[0].state == "waiting"


def test_the_list_says_who_and_when_and_with_check_what_holds(acme, run):
    assert "no corrections" in run("corrections", "list")[1]
    _feedback(run)
    _feedback(run, "How many people?", "SELECT count(*) FROM person", "--note", "all cities")
    path = str(acme / "kept" / "corrections.json")
    broken = _held(acme)[0].model_copy(update={"id": "fb-old", "sql": "SELECT colour FROM claim", "question": "By colour?"})
    save_corrections(path, [*_held(acme), broken, broken.model_copy(update={"id": "fb-else", "source_id": "other"}),
                            broken.model_copy(update={"id": "fb-gone", "state": "retired"})])
    run("corrections", "approve", _held(acme)[0].id)
    code, said = run("corrections", "list")
    assert code == 0 and said.count("by ada") == 6 and "note: all cities" in said and "FAILS" not in said
    code, said = run("corrections", "list", "--check")
    assert code == 0 and said.count("passes, reading") == 2 and said.count("FAILS") == 1
    assert "not checked: this deployment reads acme-claims" in said


def test_one_kept_for_another_source_is_not_approved_here(acme, run):
    _feedback(run)
    path = str(acme / "kept" / "corrections.json")
    save_corrections(path, [_held(acme)[0].model_copy(update={"source_id": "other"})])
    code, said = run("corrections", "approve", _held(acme)[0].id)
    assert code == 1 and "other" in said and "acme-claims" in said and _held(acme)[0].state == "waiting"


def test_superset_mode_keeps_none(acme, run, monkeypatch):
    from mnemiq.config import Settings

    monkeypatch.setattr(Settings, "superset_mode", property(lambda self: True))
    code, said = _feedback(run)
    assert code == 1 and "Superset mode" in said
    assert _held(acme) == [] and not (acme / "kept" / "eval-cases.json").exists()


def test_a_file_that_cannot_be_used_is_said_and_left_alone(acme, run):
    path = acme / "kept" / "corrections.json"
    path.write_text("{")
    for words in (("corrections", "list"), ("corrections", "retire", "fb-1"),
                  ("feedback", "--question", TOTAL[0], "--sql", TOTAL[1])):
        code, said = run(*words)
        assert code == 1 and "cannot be read" in said
    assert path.read_text() == "{" and not (acme / "kept" / "eval-cases.json").exists()


def test_an_id_that_is_not_there_is_said(acme, run):
    code, said = run("corrections", "retire", "fb-nothing")
    assert code == 1 and "fb-nothing" in said and "corrections list" in said


def test_a_source_not_yet_enriched_is_said(acme, run, monkeypatch):
    monkeypatch.setenv("MNEMIQ_STORE_PATH", str(acme / "new" / "store.duckdb"))
    (acme / "new").mkdir()
    code, said = _feedback(run)
    assert code == 1 and "mnemiq enrich" in said and not (acme / "new" / "corrections.json").exists()


def test_the_options_that_are_gone_are_refused():
    for option in ("--tables", "--examples"):
        with pytest.raises(SystemExit):
            build_parser().parse_args(["feedback", "--question", "q", "--sql", "s", option, "x"])

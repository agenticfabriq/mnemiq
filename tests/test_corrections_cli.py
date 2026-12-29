"""`mnemiq feedback` and `mnemiq corrections`, run as a person runs them, over a source and the snapshot enrich saved."""

import json
import os
import sqlite3
import subprocess
import sys

import pytest

from mnemiq.adapters.sqlite import SQLiteAdapter
from mnemiq.cli import build_parser, main
from mnemiq.enrichment.pipeline import content_version, enrich_structural
from mnemiq.eval.golden import load_cases
from mnemiq.feedback.corrections import Correction, load_corrections, save_corrections
from mnemiq.llm.embeddings import FakeEmbedder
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


def test_feedback_saves_a_correction_that_passes_as_waiting_and_says_when_it_is_shown(acme, run):
    code, said = _feedback(run, *TOTAL, "--note", "gross")
    assert code == 0
    one, = _held(acme)
    assert (one.question, one.sql) == TOTAL
    assert (one.state, one.by, one.note, one.source_id, one.approved_by) == ("waiting", "ada", "gross", "acme-claims", None)
    assert one.id in said and "off unless you set it" in said
    case, = load_cases(str(acme / "kept" / "eval-cases.json"))
    assert (case.id, case.question, case.db_id) == (one.id, TOTAL[0], "acme-claims")
    assert SQLiteAdapter(str(acme / "acme.sqlite")).execute(case.gold_sql) == [(60,)]


def test_the_eval_case_holds_the_sql_that_was_run_not_the_one_typed(acme, run, monkeypatch):
    # A day compared with a time is read as the whole day, as in a question, and the eval runs its SQL as it is.
    import duckdb

    from mnemiq.adapters.duckdb import DuckDBAdapter

    source, store = str(acme / "acme.duckdb"), str(acme / "kept" / "store.duckdb")
    con = duckdb.connect(source)
    con.execute("CREATE TABLE claim (id INTEGER, opened TIMESTAMP); INSERT INTO claim VALUES (1, '2025-03-04 14:00')")
    con.close()
    (acme / "sources.json").write_text(json.dumps([{"id": "acme-claims", "kind": "duckdb", "target": source,
                                                    "catalog": "acme", "schema": "main"}]))
    con = init_store(store)
    save_snapshot(con, enrich_structural(DuckDBAdapter.duckdb(source), "acme-claims"))
    con.close()
    typed = "SELECT id FROM claim WHERE opened = '2025-03-04'"
    assert _feedback(run, "What was opened on 4 March 2025?", typed)[0] == 0
    case, = load_cases(str(acme / "kept" / "eval-cases.json"))
    assert DuckDBAdapter.duckdb(source).execute(typed) == [], "the control"
    assert DuckDBAdapter.duckdb(source).execute(case.gold_sql) == [(1,)]
    assert _held(acme)[0].sql == typed and case.id == _held(acme)[0].id


@pytest.mark.parametrize("limit,rows", [("", 1_503), (" LIMIT 1200", 1_200), (" LIMIT 7", 7)],
                         ids=["none written", "one over the engine's", "one under it"])
def test_nor_the_limit_the_engine_puts_on_every_answer(acme, run, limit, rows):
    # An eval says it cannot grade an answer longer than that. Cut to it, the case would call a right answer wrong.
    con = sqlite3.connect(acme / "acme.sqlite")
    con.executemany("INSERT INTO claim VALUES (?, 1, 1)", [(n,) for n in range(10, 1_510)])
    con.commit()
    con.close()
    assert _feedback(run, "Which claims are there?", f"SELECT claim_id FROM claim{limit}")[0] == 0
    case, = load_cases(str(acme / "kept" / "eval-cases.json"))
    assert len(SQLiteAdapter(str(acme / "acme.sqlite")).execute(case.gold_sql)) == rows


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
    assert code == 0 and "mnemiq corrections apply" in said and "off unless you set it" in said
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


@pytest.fixture
def meanwhile(monkeypatch):
    """Has someone else change the file while the SQL is checked, which can take as long as the SQL does."""
    from mnemiq.feedback import commands

    def during_the_check(change):
        real = commands.check_correction

        def check(*args, **kwargs):
            monkeypatch.setattr(commands, "check_correction", real)
            change()
            return real(*args, **kwargs)

        monkeypatch.setattr(commands, "check_correction", check)

    return during_the_check


def test_what_someone_else_saved_meanwhile_is_kept(acme, run, meanwhile):
    meanwhile(lambda: main(["feedback", "--question", "How many people?", "--sql", "SELECT count(*) FROM person"]))
    assert _feedback(run)[0] == 0
    assert [c.question for c in _held(acme)] == ["How many people?", TOTAL[0]]


def test_another_command_runs_while_the_sql_of_this_one_does(acme, run, meanwhile):
    # A process of its own: DuckDB lets one process have the store open, and within one it would share it.
    ran = []
    other = [sys.executable, "-m", "mnemiq.cli", "feedback", "--question", "How many people?", "--sql",
             "SELECT count(*) FROM person"]
    meanwhile(lambda: ran.append(subprocess.run(other, capture_output=True, text=True, timeout=60)))
    assert _feedback(run)[0] == 0
    assert ran[0].returncode == 0, ran[0].stderr[-600:]
    assert [c.question for c in _held(acme)] == ["How many people?", TOTAL[0]]
    assert len(load_cases(str(acme / "kept" / "eval-cases.json"))) == 2


def test_a_store_another_process_has_open_is_said(acme, run):
    held = subprocess.Popen([sys.executable, "-c", "import duckdb, sys; c = duckdb.connect(sys.argv[1]); print('open', "
                             "flush=True); sys.stdin.read()", str(acme / "kept" / "store.duckdb")],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert held.stdout.readline() == "open\n"
        code, said = _feedback(run)
    finally:
        held.communicate("")
    assert code == 1 and "store.duckdb" in said and "another" in said and "Traceback" not in said
    assert _held(acme) == []


def test_a_store_that_does_not_open_for_another_reason_says_which(acme, run, monkeypatch):
    import duckdb

    def unreachable(*_args, **_kwargs):
        raise duckdb.IOException("Failed to download extension \"fts\" at URL \"http://extensions.example/blocks\"")

    monkeypatch.setattr("mnemiq.store.bootstrap.init_store", unreachable)
    code, said = _feedback(run)
    assert code == 1 and "Failed to download extension" in said and "another process" not in said


@pytest.mark.parametrize("words,kept", [
    (("feedback", "--question", TOTAL[0], "--sql", TOTAL[1]), ["waiting", "waiting"]),
    (("corrections", "approve", "fb-mine"), ["approved", "waiting"]),
    (("corrections", "retire", "fb-mine"), ["retired", "waiting"]),
], ids=["feedback", "approve", "retire"])
def test_what_is_saved_until_the_moment_it_is_this_ones_turn_is_kept(acme, run, monkeypatch, words, kept):
    import fcntl

    path = str(acme / "kept" / "corrections.json")
    mine = Correction(id="fb-mine", source_id="acme-claims", question="How many people?", sql="SELECT count(*) FROM person",
                      by="ada", at="2026-12-28T16:00:00+00:00")
    if words[0] == "corrections":
        save_corrections(path, [mine])
    real, waited = fcntl.flock, []

    def turn(lock, how):
        if not waited:
            waited.append(True)
            save_corrections(path, [*load_corrections(path), mine.model_copy(update={"id": "fb-other", "question": "Else?"})])
        return real(lock, how)

    monkeypatch.setattr(fcntl, "flock", turn)
    assert run(*words)[0] == 0
    assert waited and sorted(c.state for c in _held(acme)) == sorted(kept)
    assert "fb-other" in {c.id for c in _held(acme)}


def test_one_retired_meanwhile_is_not_approved(acme, run, meanwhile):
    _feedback(run)
    id_ = _held(acme)[0].id
    meanwhile(lambda: main(["corrections", "retire", id_]))
    code, said = run("corrections", "approve", id_)
    assert code == 1 and "changed" in said and _held(acme)[0].state == "retired"


def test_nor_beside_another_answer_approved_meanwhile(acme, run, meanwhile):
    _feedback(run)
    _feedback(run, TOTAL[0], "SELECT sum(amount) FROM claim WHERE amount > 0")
    first, second = (c.id for c in _held(acme))
    meanwhile(lambda: main(["corrections", "approve", first]))
    code, said = run("corrections", "approve", second)
    assert code == 1 and first in said
    assert [c.state for c in _held(acme)] == ["approved", "waiting"]


def test_a_file_that_cannot_be_written_is_said(acme, run, monkeypatch):
    from mnemiq.feedback import corrections

    def full(*_args):
        raise OSError("No space left on device")

    monkeypatch.setattr(corrections.os, "replace", full)
    code, said = _feedback(run)
    assert code == 1 and "could not be changed" in said and "No space left on device" in said and "Traceback" not in said
    assert not (acme / "kept" / "eval-cases.json").exists()


def test_an_eval_file_that_cannot_be_read_is_left_as_it_is_and_the_correction_kept(acme, run):
    golden = acme / "kept" / "eval-cases.json"
    golden.write_text("{")
    code, said = _feedback(run)
    assert code == 1 and "is saved, and its eval case is not" in said
    assert len(_held(acme)) == 1 and golden.read_text() == "{"


def test_a_misspelled_value_is_refused_from_the_values_the_snapshot_was_saved_with(acme, run):
    from mnemiq.semantic.values import harvest_values, keyed_by_values, save_with_values
    from mnemiq.store.snapshot_store import current_version, load_snapshot

    con = init_store(str(acme / "kept" / "store.duckdb"))
    snapshot = load_snapshot(con, current_version(con, "acme-claims"))
    rows = harvest_values(SQLiteAdapter(str(acme / "acme.sqlite")), snapshot)
    save_with_values(con, keyed_by_values(snapshot, rows), rows)
    con.close()
    code, said = _feedback(run, "How many in Paris?", "SELECT count(*) FROM person WHERE city = 'Pariss'")
    assert code == 1 and "city" in said and _held(acme) == []
    assert _feedback(run, "How many in Paris?", "SELECT count(*) FROM person WHERE city = 'Paris'")[0] == 0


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


def test_two_approved_answers_a_merge_brought_together_are_listed_as_that(acme, run):
    path = str(acme / "kept" / "corrections.json")
    one = Correction(id="fb-a", source_id="acme-claims", question=TOTAL[0], sql=TOTAL[1], by="ada", state="approved",
                     at="2026-12-28T16:00:00+00:00", approved_by="bo", approved_at="2026-12-28T17:00:00+00:00")
    save_corrections(path, [one, one.model_copy(update={"id": "fb-b", "sql": "SELECT 1", "question": "how much was claimed"})])
    code, said = run("corrections", "list")
    assert code == 0 and said.count("AT ODDS") == 2
    con = sqlite3.connect(acme / "acme.sqlite")
    con.executescript("ALTER TABLE claim RENAME COLUMN amount TO gross;")
    con.close()
    code, said = run("corrections", "list", "--check")
    assert code == 0 and said.count("AT ODDS") == 2 and said.count("FAILS") == 1, "both, and what else is said of one"
    code, said = run("corrections", "approve", "fb-a")
    assert code == 1 and "fb-b" in said


def test_retiring_says_that_the_eval_case_stays(acme, run):
    _feedback(run)
    assert "eval case" in run("corrections", "retire", _held(acme)[0].id)[1]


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


def test_the_eval_command_refuses_a_case_of_a_source_it_does_not_read(acme, run, monkeypatch):
    _feedback(run)
    golden = str(acme / "kept" / "eval-cases.json")
    monkeypatch.setenv("MNEMIQ_PG_DSN", "host=127.0.0.1 port=9 dbname=nowhere")
    code, said = run("eval", "--golden", golden)
    assert code == 1 and "acme-claims" in said and _held(acme)[0].id in said
    assert "MNEMIQ_SOURCE_ID" in said and "mnemiq sweep" in said


# -- `mnemiq corrections apply` ---------------------------------------------------------------------------------------

def _store(acme):
    return init_store(str(acme / "kept" / "store.duckdb"))


def _saved(acme):
    from mnemiq.store.snapshot_store import current_version, load_snapshot

    con = _store(acme)
    try:
        return load_snapshot(con, current_version(con, "acme-claims"))
    finally:
        con.close()


def _save(acme, snapshot) -> None:
    con = _store(acme)
    save_snapshot(con, snapshot.model_copy(update={"version": content_version(snapshot)}))
    con.close()


@pytest.fixture
def embedder(monkeypatch):
    """The embedder `mnemiq build` indexes by, answering here: no other model is called."""
    monkeypatch.setattr("mnemiq.llm.embeddings.LLMEmbedder", lambda settings: FakeEmbedder())


def test_apply_puts_the_approved_ones_in_the_latest_snapshot_and_its_index(acme, run, embedder):
    from mnemiq.semantic.store import indexed_version

    before = _saved(acme)
    _feedback(run)
    _feedback(run, "How many people?", "SELECT count(*) FROM person")
    mine = _held(acme)[0].id
    run("corrections", "approve", mine)
    code, said = run("corrections", "apply")
    assert code == 0 and "1 approved correction" in said
    after = _saved(acme)
    assert [(c.correction_id, c.question) for c in after.corrections] == [(mine, TOTAL[0])] and after.examples == []
    assert after.version != before.version and after.columns == before.columns
    assert after.value_index_digest == before.value_index_digest, "the values it was saved with are still its own"
    con = _store(acme)
    assert indexed_version(con, "acme-claims") == after.version
    con.close()


def test_apply_twice_is_applying_once_and_a_retired_one_leaves(acme, run, embedder):
    before = _saved(acme)
    _feedback(run)
    mine = _held(acme)[0].id
    run("corrections", "approve", mine)
    run("corrections", "apply")
    once = _saved(acme)
    assert run("corrections", "apply")[0] == 0 and _saved(acme) == once
    run("corrections", "retire", mine)
    code, said = run("corrections", "apply")
    assert code == 0 and "0 approved correction" in said
    assert _saved(acme).corrections == [] and _saved(acme).version == before.version


def test_apply_says_what_no_longer_passes_and_leaves_it_out(acme, run, embedder):
    _feedback(run)
    mine = _held(acme)[0].id
    run("corrections", "approve", mine)
    con = sqlite3.connect(acme / "acme.sqlite")
    con.executescript("ALTER TABLE claim RENAME COLUMN amount TO gross;")
    con.close()
    code, said = run("corrections", "apply")
    assert code == 0 and f"correction {mine} is left out" in said and _saved(acme).corrections == []
    assert _held(acme)[0].state == "approved", "a renamed column is a reason to mend it, not to lose it"


@pytest.fixture
def laid(acme, run, embedder):
    """A deployment whose snapshot holds one approved correction."""
    _feedback(run)
    run("corrections", "approve", _held(acme)[0].id)
    run("corrections", "apply")
    held = _saved(acme)
    assert held.corrections
    return held


@pytest.fixture
def locked(acme):
    """The source as another process holds it: SQLite answers no one else, and DuckDB says the statement was refused."""
    held = subprocess.Popen([sys.executable, "-c", "import sqlite3, sys; c = sqlite3.connect(sys.argv[1]); "
                             "c.execute('BEGIN EXCLUSIVE'); print('held', flush=True); sys.stdin.read()",
                             str(acme / "acme.sqlite")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert held.stdout.readline() == "held\n"
    yield
    held.communicate("")


def test_a_source_that_answers_nothing_takes_no_correction_out(acme, run, laid, locked):
    code, said = run("corrections", "apply")
    assert code == 1 and "nothing applied: the source does not answer. Run it again" in said
    assert _saved(acme) == laid


def test_nor_one_that_is_no_database(acme, run, laid):
    (acme / "acme.sqlite").write_bytes(b"no database" * 1_000)
    code, said = run("corrections", "apply")
    assert code == 1 and "nothing applied: the source does not answer" in said
    assert _saved(acme) == laid


def test_nor_a_statement_somebody_stopped(acme, run, laid, monkeypatch):
    from mnemiq.execute.runner import QueryCancelledError
    from mnemiq.feedback import check

    def stopped(*_args, **_kwargs):
        raise QueryCancelledError("The query was cancelled.")

    monkeypatch.setattr(check, "run", stopped)
    code, said = run("corrections", "apply")
    assert code == 1 and "nothing applied: The query was cancelled. Run it again" in said
    assert _saved(acme) == laid


def test_a_correction_whose_table_is_gone_is_left_out_all_the_same(acme, run, laid):
    con = sqlite3.connect(acme / "acme.sqlite")
    con.executescript("DROP TABLE claim;")
    con.close()
    code, said = run("corrections", "apply")
    assert code == 0 and "is left out" in said and _saved(acme).corrections == [], "the source answers for its other table"


def test_a_source_whose_tables_are_all_gone_is_sent_to_enrich(acme, run, laid):
    con = sqlite3.connect(acme / "acme.sqlite")
    con.executescript("DROP TABLE claim; DROP TABLE person;")
    con.close()
    code, said = run("corrections", "apply")
    assert code == 1 and "nothing applied" in said and "`mnemiq enrich` if its tables are gone" in said
    assert _saved(acme) == laid


def test_nor_a_source_that_could_not_be_asked(acme, run, laid, monkeypatch):
    from mnemiq.feedback import check
    from mnemiq.sql.verdict import Refusal, RefusalCode

    refusal = Refusal(code=RefusalCode.SOURCE_UNAVAILABLE, message="The source could not be reached.")
    monkeypatch.setattr(check, "decide_with_snapshot", lambda *_args, **_kwargs: refusal)
    code, said = run("corrections", "apply")
    assert code == 1 and "nothing applied: The source could not be reached. Run it again" in said
    assert _saved(acme) == laid


def test_apply_with_nowhere_to_embed_changes_nothing(acme, run, monkeypatch):
    for name in ("MNEMIQ_LLM_BASE_URL", "MNEMIQ_LLM_API_KEY", "MNEMIQ_EMBED_BASE_URL", "MNEMIQ_EMBED_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    before = _saved(acme)
    _feedback(run)
    run("corrections", "approve", _held(acme)[0].id)
    code, said = run("corrections", "apply")
    assert code == 1 and "embed" in said.lower() and "Traceback" not in said
    assert _saved(acme) == before


def test_an_embedder_that_is_down_leaves_the_snapshot_and_its_index(acme, run, monkeypatch):
    # A snapshot saved beside the last one's index would be served by the next restart, of an `apply` that failed.
    from mnemiq.semantic.store import indexed_version

    class Down:
        dim = 1536

        def embed(self, texts):
            raise RuntimeError("the endpoint is down")

    _feedback(run)
    run("corrections", "approve", _held(acme)[0].id)
    with monkeypatch.context() as up:
        up.setattr("mnemiq.llm.embeddings.LLMEmbedder", lambda settings: FakeEmbedder())
        main(["build"])
    before = _saved(acme)
    monkeypatch.setattr("mnemiq.llm.embeddings.LLMEmbedder", lambda settings: Down())
    with pytest.raises(RuntimeError, match="down"):
        main(["corrections", "apply"])
    con = _store(acme)
    assert indexed_version(con, "acme-claims") == before.version
    con.close()
    assert _saved(acme) == before


@pytest.mark.parametrize("module,writes", [("mnemiq.semantic.store", "_replace_examples"),
                                           ("mnemiq.store.snapshot_store", "save_snapshot")], ids=["index", "snapshot"])
def test_nor_is_either_written_without_the_other(acme, run, embedder, monkeypatch, module, writes):
    import importlib

    from mnemiq.semantic.store import indexed_version

    main(["build"])
    _feedback(run)
    run("corrections", "approve", _held(acme)[0].id)
    before, real = _saved(acme), getattr(importlib.import_module(module), writes)

    def fails(*args, **kwargs):
        real(*args, **kwargs)
        raise OSError("No space left on device")

    with monkeypatch.context() as full:
        full.setattr(f"{module}.{writes}", fails)
        code, said = run("corrections", "apply")
        assert code == 1 and "nothing applied: No space left on device" in said and "corrections file" not in said
    con = _store(acme)
    assert indexed_version(con, "acme-claims") == before.version
    con.close()
    assert _saved(acme) == before


def test_what_fails_after_the_two_are_saved_is_said_to_be_left_to_build(acme, run, embedder, monkeypatch):
    # The control database, say, which is told of the snapshot last. The snapshot and its index are there by then.
    _feedback(run)
    run("corrections", "approve", _held(acme)[0].id)
    monkeypatch.setenv("MNEMIQ_CONTROL_DSN", "postgresql://127.0.0.1:9/control")

    def unreachable(*_args):
        raise ConnectionError("no route to 127.0.0.1 as control-user")

    monkeypatch.setattr("mnemiq.store.control.publish_version", unreachable)
    for _again in range(2):  # nothing is new to save the second time, and the replicas have still not been told
        code, said = run("corrections", "apply")
        saved = _saved(acme)
        assert code == 1 and [c.correction_id for c in saved.corrections] == [_held(acme)[0].id]
        assert f"snapshot {saved.version} is saved with its index" in said and "run `mnemiq build`" in said
        assert "nothing applied" not in said and "control-user" not in said


def test_while_the_replicas_are_told_the_file_is_free_and_the_store_is_not(acme, run, embedder, monkeypatch):
    # A control database can take its time, and whoever retires a correction does not wait for it. Whoever would save a newer
    # snapshot is refused until then, by `apply` and by `build`: told of the two the other way round, the replicas would go
    # back.
    _feedback(run)
    mine = _held(acme)[0].id
    run("corrections", "approve", mine)
    monkeypatch.setenv("MNEMIQ_CONTROL_DSN", "postgresql://127.0.0.1:9/control")
    ran = []

    def meanwhile(*_args):
        for words in (["corrections", "retire", mine], ["corrections", "apply"]):
            ran.append(subprocess.run([sys.executable, "-m", "mnemiq.cli", *words], capture_output=True, text=True, timeout=60))

    monkeypatch.setattr("mnemiq.store.control.publish_version", meanwhile)
    assert run("corrections", "apply")[0] == 0
    retired, applied = ran
    assert retired.returncode == 0 and _held(acme)[0].state == "retired", retired.stderr[-600:]
    assert applied.returncode == 1 and "another process has the store" in applied.stderr, applied.stderr[-600:]
    ran.clear()
    assert run("build")[0] == 0
    assert ran[1].returncode == 1 and "another process has the store" in ran[1].stderr, ran[1].stderr[-600:]


def test_a_store_replaced_meanwhile_is_a_sentence(acme, run, embedder, meanwhile):
    _feedback(run)
    run("corrections", "approve", _held(acme)[0].id)
    meanwhile(lambda: (acme / "kept" / "store.duckdb").unlink())
    code, said = run("corrections", "apply")
    assert code == 1 and "nothing applied: the store holds no snapshot" in said and "`mnemiq enrich`" in said


@pytest.mark.parametrize("words", [("retire",), ("approve", "--yes")])
def test_no_command_changes_the_file_between_its_last_reading_and_the_save(acme, run, embedder, monkeypatch, words):
    # `apply` holds the file while the snapshot is written: whoever changes it waits, and `apply` run after sees it.
    import threading

    from mnemiq.semantic import store

    _feedback(run)
    mine = _held(acme)[0].id
    if words[0] == "retire":
        run("corrections", "approve", mine)
    other, seen, real = [], [], store._replace_cards

    def writing(*args, **kwargs):
        other.append(threading.Thread(target=main, args=(["corrections", words[0], mine, *words[1:]],)))
        other[0].start()
        other[0].join(timeout=1.5)
        seen.append(_held(acme)[0].state)
        return real(*args, **kwargs)

    monkeypatch.setattr(store, "_replace_cards", writing)
    before = _held(acme)[0].state
    assert main(["corrections", "apply"]) == 0
    other[0].join(timeout=60)
    assert seen == [before]


def test_apply_reads_a_file_it_may_not_lock(acme, run, embedder, monkeypatch):
    folder = acme / "read-only"
    folder.mkdir()
    _feedback(run)
    run("corrections", "approve", _held(acme)[0].id)
    (folder / "corrections.json").write_bytes((acme / "kept" / "corrections.json").read_bytes())
    monkeypatch.setenv("MNEMIQ_CORRECTIONS_PATH", str(folder / "corrections.json"))
    folder.chmod(0o555)
    try:
        code, said = run("corrections", "apply")
    finally:
        folder.chmod(0o755)
    assert code == 0 and "1 approved correction" in said, said


def test_but_not_one_whose_lock_is_something_else(acme, run, laid):
    # A lock that could be made and was not is no sign that nobody changes the file.
    lock, other = acme / "kept" / "corrections.json.lock", acme / "kept" / "other.txt"
    lock.unlink(missing_ok=True)
    other.write_text("not a lock")
    lock.hardlink_to(other)
    code, said = run("corrections", "apply")
    assert code == 1 and "nothing applied" in said and "not a lock" in said and _saved(acme) == laid


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file whatever its mode")
def test_nor_one_whose_lock_is_there_and_may_not_be_read(acme, run, laid):
    # Whoever changes the file takes it: read past it, the file could be changed before the snapshot is saved.
    lock = acme / "kept" / "corrections.json.lock"
    assert lock.exists(), "the control: every command that changed the file left one"
    lock.chmod(0)
    try:
        code, said = run("corrections", "apply")
    finally:
        lock.chmod(0o600)
    assert code == 1 and "nothing applied" in said and "corrections.json.lock" in said and _saved(acme) == laid


@pytest.mark.parametrize("there", [True, False])
def test_on_a_file_system_mounted_to_read_the_lock_is_taken_where_there_is_one(acme, run, laid, monkeypatch, there):
    """Another machine changes the file through a mount it may write, and its lock is seen here. NFS gives an exclusive lock
    only on a file open for writing, which none is here: a reader asks for a shared one."""
    import errno
    import fcntl

    from mnemiq.feedback import corrections

    whole = fcntl.flock

    def on_nfs(lock, how):
        if how & fcntl.LOCK_EX and lock in opened:
            raise OSError(errno.EBADF, "Bad file descriptor")
        return whole(lock, how)

    monkeypatch.setattr(fcntl, "flock", on_nfs)

    lock = acme / "kept" / "corrections.json.lock"
    if not there:
        lock.unlink()
    real, opened = corrections.os.open, []

    def mounted(path, flags, *mode):
        if str(path).endswith(".lock"):
            if flags & corrections.os.O_CREAT:
                raise OSError(errno.EROFS, "Read-only file system", str(path))
            opened.append(real(path, flags, *mode))
            return opened[-1]
        return real(path, flags, *mode)

    monkeypatch.setattr(corrections.os, "open", mounted)
    assert run("corrections", "apply")[0] == 0
    assert bool(opened) is there and _saved(acme).corrections == laid.corrections


def test_nor_is_one_retired_while_the_index_was_embedded_laid(acme, run, monkeypatch):
    _feedback(run)
    mine = _held(acme)[0].id
    run("corrections", "approve", mine)
    before = _saved(acme)

    class Slow(FakeEmbedder):
        def embed(self, texts):
            if _held(acme)[0].state == "approved":
                main(["corrections", "retire", mine])  # neither waits for the other: the file is not held yet
            return super().embed(texts)

    monkeypatch.setattr("mnemiq.llm.embeddings.LLMEmbedder", lambda settings: Slow())
    code, said = run("corrections", "apply")
    assert code == 1 and "changed" in said and _saved(acme) == before


def test_apply_lays_the_file_as_it_is_once_the_sql_has_run(acme, run, embedder, meanwhile):
    _feedback(run)
    mine = _held(acme)[0].id
    run("corrections", "approve", mine)
    meanwhile(lambda: main(["corrections", "retire", mine]))
    code, said = run("corrections", "apply")
    assert code == 1 and "changed" in said and _saved(acme).corrections == []


def test_nor_over_a_snapshot_saved_meanwhile(acme, run, embedder, meanwhile):
    def enriched_again():
        _save(acme, _saved(acme).model_copy(update={"ontology_version": "later"}))

    _feedback(run)
    run("corrections", "approve", _held(acme)[0].id)
    meanwhile(enriched_again)
    code, said = run("corrections", "apply")
    assert code == 1 and "newer snapshot" in said
    assert _saved(acme).ontology_version == "later" and _saved(acme).corrections == []


def test_nor_over_one_that_says_the_same_and_was_made_since(acme, run, embedder, meanwhile):
    """Its version is of what it says: when it was made and which records it is from are not in it, and would be put back."""
    _feedback(run)
    run("corrections", "approve", _held(acme)[0].id)
    meanwhile(lambda: _save(acme, _saved(acme).model_copy(update={"created_at": "2027-01-01T00:00:00+00:00"})))
    code, said = run("corrections", "apply")
    assert code == 1 and "newer snapshot" in said
    assert _saved(acme).created_at == "2027-01-01T00:00:00+00:00" and _saved(acme).corrections == []


def test_a_snapshot_made_before_certified_examples_were_marked_is_sent_to_enrich(acme, run, embedder):
    from mnemiq.contract import Example
    from mnemiq.contract.semantic import CertifiedRef

    _feedback(run)
    run("corrections", "approve", _held(acme)[0].id)
    _save(acme, _saved(acme).model_copy(update={
        "examples": [Example(question="Who?", sql="SELECT name FROM person", tables=["claim"], object_id="claim")],
        "certified_refs": [CertifiedRef(object_type="example", object_id="who", version_hash="1")]}))
    before = _saved(acme)
    code, said = run("corrections", "apply")
    assert code == 1 and "run `mnemiq enrich` first" in said and _saved(acme) == before


def test_a_correction_that_failed_for_a_moment_is_asked_again(acme, run, laid, monkeypatch):
    """The source answers by the time it is asked for one row, so the failure says nothing of the SQL until it is run again."""
    from mnemiq.execute.runner import ExecutionError
    from mnemiq.feedback import check

    real, ran = check.run, []

    def once(adapter, sql, **how):
        ran.append(sql)
        if len(ran) == 1:
            raise ExecutionError("The source rejected this query.")
        return real(adapter, sql, **how)

    monkeypatch.setattr(check, "run", once)
    code, said = run("corrections", "apply")
    assert code == 0 and "left out" not in said and _saved(acme).corrections == laid.corrections and len(ran) == 3


def test_what_is_left_out_is_said_without_what_the_sql_or_the_data_holds(acme, run, embedder):
    """A run's log and the snapshot are read by more than who may read the correction. `list --check` says it whole."""
    from mnemiq.semantic.values import harvest_values, keyed_by_values, save_with_values

    con = _store(acme)
    snapshot = _saved(acme)
    rows = harvest_values(SQLiteAdapter(str(acme / "acme.sqlite")), snapshot)
    save_with_values(con, keyed_by_values(snapshot, rows), rows)
    con.close()
    mine = Correction(id="fb-1", source_id="acme-claims", question="How many in Oslo?", state="approved", by="ada",
                      sql="SELECT count(*) FROM person WHERE city = 'Osloo'", at="2026-12-28T16:00:00+00:00")
    save_corrections(str(acme / "kept" / "corrections.json"), [mine])
    code, said = run("corrections", "apply")
    assert code == 0 and "fb-1 is left out: it filters on a value its column does not hold" in said
    assert "`mnemiq corrections list --check` says more" in said
    kept = _saved(acme).model_dump_json()
    assert not [held for held in ("Osloo", "Paris", "Lima", "How many in") if held in said or held in kept]
    assert "Osloo" in run("corrections", "list", "--check")[1]


def test_nor_does_a_log_quote_it_in_the_sources_words(acme, run, laid, caplog):
    """What a source says of a statement it refuses quotes the statement, and the engine logs it for whoever asked. Laying is
    asked by a run, whose log is read by more than who may read the correction."""
    mine = _held(acme)[0]
    save_corrections(str(acme / "kept" / "corrections.json"), [mine.model_copy(update={
        "sql": "SELECT sum(amount) FROM claim WHERE amount > 0 AND 'Ada Example' <> ''"})])
    con = sqlite3.connect(acme / "acme.sqlite")
    con.executescript("ALTER TABLE claim RENAME COLUMN amount TO gross;")
    con.close()
    caplog.clear()
    code, said = run("corrections", "apply")
    assert code == 0 and "is left out" in said and "Ada Example" not in caplog.text + said
    run("corrections", "list", "--check")
    assert "Ada Example" in caplog.text, "the control: whoever asks of it by name is told what the source said"


def test_a_check_with_no_words_of_its_own_is_named_by_its_code(acme, run, laid):
    mine = _held(acme)[0]
    save_corrections(str(acme / "kept" / "corrections.json"), [mine.model_copy(update={
        "sql": "SELECT x FROM (VALUES ('Ada Example')) AS t(x)"})])
    code, said = run("corrections", "apply")
    assert code == 0 and "it does not pass a check a question's own SQL does (unmodelled_source)" in said, said


def test_apply_leaves_the_certified_examples(acme, run, embedder):
    from mnemiq.contract import Example

    certified = Example(question="How many people?", sql="SELECT COUNT(*) FROM person", tables=["person"],
                        object_id="person", source="certified")
    _save(acme, _saved(acme).model_copy(update={"examples": [certified]}))
    assert run("corrections", "apply")[0] == 0
    assert _saved(acme).examples == [certified]


# -- a federation -----------------------------------------------------------------------------------------------------

@pytest.fixture
def federation(acme, run, embedder, monkeypatch):
    """The deployment with a second source, built, and one approved correction of the first not yet laid; `held` gives all
    that a build and `apply` write."""
    from mnemiq.semantic.values import harvest_values, keyed_by_values, save_with_values

    second = acme / "shops.sqlite"
    con = sqlite3.connect(second)
    con.executescript("CREATE TABLE shop (shop_id INTEGER PRIMARY KEY, city TEXT); INSERT INTO shop VALUES (1, 'Rome'), (2, 'Oslo');")
    con.close()
    manifest = json.loads((acme / "sources.json").read_text())
    (acme / "sources.json").write_text(json.dumps([*manifest, {
        "id": "shops", "kind": "sqlite", "target": str(second), "catalog": "shops", "schema": "main"}]))
    monkeypatch.setenv("MNEMIQ_SOURCE_ID", "acme-claims")
    con = _store(acme)
    for path, snapshot in ((acme / "acme.sqlite", _saved(acme)), (second, enrich_structural(SQLiteAdapter(str(second)), "shops"))):
        rows = harvest_values(SQLiteAdapter(str(path)), snapshot)
        save_with_values(con, keyed_by_values(snapshot, rows), rows)
    con.close()
    main(["build"])
    _feedback(run)
    assert run("corrections", "approve", _held(acme)[0].id)[0] == 0

    def held():
        con = _store(acme)
        try:
            return (_saved(acme), sorted(con.execute("SELECT object_id, version FROM semantic_object").fetchall()),
                    sorted(con.execute("SELECT object_id, column_name, value_text FROM value_index "
                                       "WHERE source_id = 'federated'").fetchall()))
        finally:
            con.close()

    return held


def test_apply_in_a_federation_lays_it_and_makes_the_one_index(acme, run, federation):
    _snapshot, cards, values = federation()
    code, said = run("corrections", "apply")
    assert code == 0 and "1 approved correction" in said, said
    after = federation()
    assert [c.question for c in after[0].corrections] == [TOTAL[0]] and after[2] == values and after[1] != cards
    con = _store(acme)
    assert con.execute("SELECT sql, tables, source_id FROM correction").fetchall() == [
        ("SELECT SUM(amount) FROM acme.claim", '["acme.claim"]', "federated")]
    con.close()


def test_a_value_copy_that_fails_leaves_the_snapshot_the_index_and_the_values(run, federation, monkeypatch):
    # The values another source's new enrichment wrote are copied last: a snapshot and index saved without them would mix.
    from mnemiq.store import federated_build

    before = federation()
    real = federated_build._copy_member

    def fails(*args):
        real(*args)
        raise OSError("No space left on device")

    monkeypatch.setattr(federated_build, "_copy_member", fails)
    code, said = run("corrections", "apply")
    assert code == 1 and "nothing applied: No space left on device" in said
    assert federation() == before


def test_another_sources_unmarked_certified_examples_stop_it(acme, run, federation):
    from mnemiq.contract import Example
    from mnemiq.contract.semantic import CertifiedRef
    from mnemiq.store.snapshot_store import current_version, load_snapshot

    con = _store(acme)
    shops = load_snapshot(con, current_version(con, "shops")).model_copy(update={
        "examples": [Example(question="Where?", sql="SELECT city FROM shop", tables=["shop"], object_id="shop")],
        "certified_refs": [CertifiedRef(object_type="example", object_id="where", version_hash="1")]})
    save_snapshot(con, shops.model_copy(update={"version": content_version(shops)}))
    con.close()
    before = federation()
    code, said = run("corrections", "apply")
    assert code == 1 and "shops" in said and "run `mnemiq enrich` first" in said
    assert federation() == before

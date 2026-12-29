"""`mnemiq enrich` saves at its end, after hours of model calls, and DuckDB lets one process have a store open: a server has
it for as long as it runs. What was made is saved once the store is free, or kept in a file until it can be.

The source and the model are the stubs of `test_enrich_add_cli`; whatever holds the store is a process of its own, since
within one process DuckDB would share it."""

import os
import stat
import subprocess
import sys
import threading
import time
from contextlib import contextmanager

import duckdb
import pytest

from mnemiq.cli import _cmd_enrich, main
from mnemiq.enrichment import saving
from mnemiq.feedback.corrections import Correction, corrections_path, save_corrections
from mnemiq.store.bootstrap import init_store
from mnemiq.store.snapshot_store import current_version, load_snapshot, save_snapshot
from tests.test_enrich_add_cli import _latest, shop  # noqa: F401 -- a fixture

HOLD = "import duckdb, sys; c = duckdb.connect(sys.argv[1]); print('held', flush=True); sys.stdin.read()"


@contextmanager
def held(settings):
    """The store as a running server has it. Gives the process; leaving, or its `release()`, frees the store."""
    init_store(settings.store_path).close()
    process = subprocess.Popen([sys.executable, "-c", HOLD, settings.store_path], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, text=True)
    assert process.stdout.readline() == "held\n"
    process.release = lambda: process.poll() is None and process.communicate("")
    try:
        yield process
    finally:
        process.release()


@pytest.fixture(autouse=True)
def _soon(monkeypatch):
    monkeypatch.setattr(saving, "WAIT_S", 1.0)
    monkeypatch.setattr(saving, "EVERY_S", 0.05)


@pytest.fixture
def deployment(shop, monkeypatch):  # noqa: F811
    """The settings of a run over both tables, `enrich --finish` reading the same ones; and the runs of the model."""
    _path, settings, runs = shop
    whole = settings(["orders", "customers"])
    for name in ("sources_path", "store_path", "llm_base_url", "llm_api_key", "llm_model"):
        monkeypatch.setenv(f"MNEMIQ_{name.upper()}", str(getattr(whole, name)))
    return whole, runs


def _kept(settings) -> list[str]:
    folder = os.path.dirname(settings.store_path)
    return [os.path.join(folder, name) for name in os.listdir(folder) if name.endswith(".unsaved.json")]


def _held_by(settings) -> dict:
    """All a run writes to the store: its snapshot, less when it was made, and the values it was saved with."""
    con = init_store(settings.store_path)
    try:
        snapshot = load_snapshot(con, current_version(con, "shop"))
        return {"snapshot": snapshot.model_copy(update={"created_at": ""}), "values": sorted(con.execute(
            "SELECT source_id, object_id, column_name, value_text, generation FROM value_index").fetchall())}
    finally:
        con.close()


def test_with_the_store_free_nothing_is_said_and_nothing_kept(deployment, capsys):
    settings, _runs = deployment
    assert _cmd_enrich(settings) == 0
    said = capsys.readouterr()
    assert "open" not in said.err and "unsaved" not in said.out + said.err and _kept(settings) == []


def test_a_store_a_server_has_open_is_said_before_anything_is_read_and_the_run_goes_on(deployment, capsys, monkeypatch):
    settings, _runs = deployment
    with held(settings) as server:
        real = saving.open_when_free
        monkeypatch.setattr(saving, "open_when_free", lambda *args: server.release() and real(*args))
        assert _cmd_enrich(settings) == 0
        first = capsys.readouterr().err.splitlines()[0]
    assert f"process {server.pid} has the store {settings.store_path} open" in first and "--finish" in first
    assert _latest(settings).columns and _kept(settings) == []


def test_a_store_freed_while_it_waits_is_saved_to(deployment, capsys):
    settings, _runs = deployment
    with held(settings) as build:
        threading.Timer(0.4, build.release).start()
        assert _cmd_enrich(settings) == 0
    said = capsys.readouterr().err
    assert said.count("waiting") == 1 and str(build.pid) in said
    assert _latest(settings).columns and _kept(settings) == []


def test_a_run_that_cannot_be_saved_is_kept_and_finished_without_the_model(deployment, capsys, tmp_path):
    settings, runs = deployment
    with held(settings) as server:
        assert _cmd_enrich(settings) == 1
        said = capsys.readouterr().err
    kept, = _kept(settings)
    assert said.rstrip().splitlines()[-1].endswith(f"mnemiq enrich --finish {kept}") and str(server.pid) in said
    assert stat.S_IMODE(os.stat(kept).st_mode) == 0o600, "it holds values of the source"
    asked = len(runs)
    assert main(["enrich", "--finish", kept]) == 0
    assert len(runs) == asked and _kept(settings) == [], "no model call, and the file is gone once it is saved"
    assert "snapshot" in capsys.readouterr().out
    finished = _held_by(settings)
    # As a run that met no one would have left it. The stub writes which run it is into each description.
    runs.clear()
    alone = settings.model_copy(update={"store_path": str(tmp_path / "alone" / "store.duckdb")})
    os.mkdir(tmp_path / "alone")
    assert _cmd_enrich(alone) == 0
    assert finished == _held_by(alone) and finished["values"]


@pytest.mark.parametrize("fault", [duckdb.IOException("No space left on device"), OSError("No space left on device")])
def test_so_is_one_whose_save_fails_for_another_reason(deployment, capsys, monkeypatch, fault):
    settings, _runs = deployment

    def full(*_args, **_kwargs):
        raise fault

    with monkeypatch.context() as disk:
        disk.setattr("mnemiq.semantic.values.save_with_values", full)
        assert _cmd_enrich(settings) == 1
    said = capsys.readouterr().err
    kept, = _kept(settings)
    assert "No space left on device" in said and f"--finish {kept}" in said
    assert main(["enrich", "--finish", kept]) == 0 and _latest(settings).columns


@pytest.mark.parametrize("stop", [KeyboardInterrupt, AssertionError])
def test_and_one_stopped_while_it_waits_or_by_a_fault_of_ours(deployment, capsys, monkeypatch, stop):
    settings, _runs = deployment

    def stopped(*_args):
        raise stop

    with monkeypatch.context() as waiting:
        waiting.setattr(saving, "open_when_free", stopped)
        with pytest.raises(stop):
            _cmd_enrich(settings)
    assert f"--finish {_kept(settings)[0]}" in capsys.readouterr().err


def test_where_the_stores_folder_takes_no_file_it_is_kept_elsewhere(deployment, capsys, monkeypatch, tmp_path):
    settings, _runs = deployment
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.setattr(saving.tempfile, "gettempdir", lambda: str(elsewhere))
    real = saving._write

    def only_there(folder, *args):
        if folder != str(elsewhere):
            raise OSError("Read-only file system")
        return real(folder, *args)

    monkeypatch.setattr(saving, "_write", only_there)
    with held(settings):
        assert _cmd_enrich(settings) == 1
    kept, = elsewhere.iterdir()
    assert f"--finish {kept}" in capsys.readouterr().err
    assert main(["enrich", "--finish", str(kept)]) == 0


@pytest.mark.parametrize("store", ["missing/store.duckdb", "not-a-store.duckdb"])
def test_a_store_that_will_never_open_costs_no_model_call(deployment, capsys, tmp_path, store):
    settings, runs = deployment
    (tmp_path / "not-a-store.duckdb").write_bytes(b"something else entirely" * 1_000)
    assert _cmd_enrich(settings.model_copy(update={"store_path": str(tmp_path / store)})) == 1
    said = capsys.readouterr().err
    assert runs == [] and store in said and "Traceback" not in said


def test_add_over_a_store_in_use_is_a_sentence_and_costs_no_model_call(deployment, capsys):
    settings, runs = deployment
    assert _cmd_enrich(settings) == 0
    runs.clear()
    with held(settings) as server:
        assert _cmd_enrich(settings, add=True) == 1
    said = capsys.readouterr().err
    assert runs == [] and f"process {server.pid}" in said and "--add" in said


# -- finishing one ----------------------------------------------------------------------------------------------------

@pytest.fixture
def unsaved(deployment, capsys):
    """A run that could not be saved: the settings, and the file it is in."""
    settings, _runs = deployment
    _corrected(settings, "approved")
    with held(settings):
        assert _cmd_enrich(settings) == 1
    capsys.readouterr()
    return settings, _kept(settings)[0]


def _corrected(settings, state) -> None:
    save_corrections(corrections_path(settings), [Correction(
        id="fb-1", source_id="shop", question="How many orders?", sql="SELECT count(*) FROM orders", state=state, by="ada",
        at="2026-12-29T00:00:00+00:00")])


def test_a_correction_retired_since_is_not_brought_back(unsaved):
    settings, kept = unsaved
    _corrected(settings, "retired")
    assert main(["enrich", "--finish", kept]) == 0
    assert _latest(settings).corrections == []


def test_one_still_approved_is_saved_with_it(unsaved):
    settings, kept = unsaved
    assert main(["enrich", "--finish", kept]) == 0
    assert [c.correction_id for c in _latest(settings).corrections] == ["fb-1"]


def test_a_store_still_in_use_leaves_the_file(unsaved, capsys):
    settings, kept = unsaved
    with held(settings) as server:
        assert main(["enrich", "--finish", kept]) == 1
    said = capsys.readouterr().err
    assert str(server.pid) in said and "nothing saved" in said and _kept(settings) == [kept]


def test_a_snapshot_made_since_is_not_replaced_by_an_older_one(unsaved, capsys):
    settings, kept = unsaved
    con = init_store(settings.store_path)
    newer = saving.load(kept).snapshot.model_copy(update={"created_at": "2999-01-01T00:00:00+00:00", "version": "newer"})
    save_snapshot(con, newer)
    con.close()
    assert main(["enrich", "--finish", kept]) == 1
    assert "2999-01-01" in capsys.readouterr().err
    assert _latest(settings).version == "newer" and _kept(settings) == [kept]


@pytest.mark.parametrize("change,said", [
    (lambda text: text[:-9], "cannot be read"), (lambda text: text.replace('"format":1', '"format":2'), "cannot be read"),
    (lambda text: text.replace('"source_id":"shop"', '"source_id":"elsewhere"'), "elsewhere"),
], ids=["not whole", "another format", "another source"])
def test_a_file_that_is_not_this_deployments_is_refused(unsaved, capsys, change, said):
    settings, kept = unsaved
    with open(kept, encoding="utf-8") as fh:
        changed = change(fh.read())
    with open(kept, "w", encoding="utf-8") as fh:
        fh.write(changed)
    assert main(["enrich", "--finish", kept]) == 1
    err = capsys.readouterr().err
    assert said in err and "Traceback" not in err and _kept(settings) == [kept]


def test_nor_is_a_direct_runs_finished_in_superset_mode(unsaved, monkeypatch, capsys):
    settings, kept = unsaved
    run = saving.load(kept)
    superset = settings.model_copy(update={"superset_mcp_url": "http://127.0.0.1:9/mcp", "superset_database_id": 1})
    assert "Superset" in saving.not_this_deployments(superset, run)
    assert saving.not_this_deployments(settings, run) is None


@pytest.mark.parametrize("also", ["--add", "--for-superset"])
def test_finishing_takes_no_other_choice(also, capsys):
    with pytest.raises(SystemExit):
        main(["enrich", "--finish", "x.unsaved.json", also])
    assert "--finish" in capsys.readouterr().err


def test_a_run_through_superset_leaves_no_value_a_direct_one_did(deployment):
    # None harvested, and none left from a direct run, whether it is saved at once or finished later.
    settings, _runs = deployment
    assert _cmd_enrich(settings) == 0
    run = saving.Unsaved(snapshot=_latest(settings), values=None, corrections=[], ontology=None)
    con = saving.open_when_free(settings)
    saved = saving.save(con, settings, run)
    assert con.execute("SELECT count(*) FROM value_index WHERE source_id = 'shop'").fetchone() == (0,)
    assert saved.values == 0 and saved.snapshot.version == run.snapshot.version
    con.close()


def test_the_concepts_a_run_was_bound_to_are_saved_with_it(deployment):
    from mnemiq.contract import CodeScheme
    from mnemiq.ontology.records import OntologyRecords

    settings, _runs = deployment
    assert _cmd_enrich(settings) == 0
    snapshot = _latest(settings)
    snapshot.columns[0].code_scheme = CodeScheme(id="urn:s", label="S")
    records = OntologyRecords.model_validate({"schemes": [{"id": "urn:s", "label": "S", "concepts": [
        {"id": "urn:s:a", "notation": "A", "pref_label": "Active"}]}]})
    run = saving.Unsaved(snapshot=snapshot, values=[], corrections=[], ontology=records)
    kept = saving.keep(settings, run)
    assert saving.load(kept) == run
    con = saving.open_when_free(settings)
    assert saving.save(con, settings, saving.load(kept)).concepts == 1
    assert con.execute("SELECT notation, label FROM ontology_concept").fetchall() == [("A", "Active")]
    con.close()


def test_waiting_ends(deployment):
    settings, _runs = deployment
    with held(settings) as server:
        began = time.monotonic()
        with pytest.raises(saving.StoreInUse, match=str(server.pid)):
            saving.open_when_free(settings)
        assert 0.9 <= time.monotonic() - began < 10

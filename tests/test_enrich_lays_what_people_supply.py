"""`mnemiq enrich` lays the corrections approved here, and the certified examples, in the snapshot it saves. The model is a
stub, and the source SQLite through `SQLiteAdapter`, as in `test_enrich_add_cli`."""

import pytest

from mnemiq.adapters.sqlite import SQLiteAdapter
from mnemiq.cli import _cmd_enrich
from mnemiq.contract import CertifiedRecord, Example, Provenance, RecordEnvelope
from mnemiq.enrichment.certified import CertifiedSet
from mnemiq.feedback.corrections import Correction, corrections_path, load_corrections, save_corrections
from mnemiq.feedback.lay import left_out
from tests.test_enrich_add_cli import _latest, shop  # noqa: F401 -- a fixture

BY_REGION = ("Orders by region?", "SELECT c.region, count(*) AS n FROM orders o JOIN customers c "
                                  "ON o.customer_id = c.customer_id GROUP BY c.region")


def _keep(settings, *corrections) -> None:
    save_corrections(corrections_path(settings), [
        Correction(**{"id": id_, "source_id": "shop", "question": question, "sql": sql, "state": state, "by": "ada",
                      "at": "2026-12-28T00:00:00+00:00"}) for id_, question, sql, state in corrections])


def _laid(settings) -> list[tuple[str, str]]:
    return [(c.correction_id, c.question) for c in _latest(settings).corrections]


def _certify(monkeypatch, *records) -> None:
    monkeypatch.setattr("mnemiq.enrichment.certified.fetch_certified_records", lambda settings: CertifiedSet([
        CertifiedRecord(envelope=RecordEnvelope(object_type="example", object_id=id_, version="v1", source_system="records",
                                                provenance=Provenance(status="certified")),
                        payload=Example(question=question, sql=sql, tables=[table], object_id=table))
        for id_, question, sql, table in records]))


def test_enrich_lays_the_approved_ones_and_names_what_it_leaves_out(shop, capsys):  # noqa: F811
    _path, settings, _runs = shop
    whole = settings(["orders", "customers"])
    _keep(whole, ("fb-1", *BY_REGION, "approved"), ("fb-2", "How many orders?", "SELECT count(*) FROM orders", "waiting"),
          ("fb-3", "By colour?", "SELECT colour FROM orders", "approved"))
    assert _cmd_enrich(whole) == 0
    assert _laid(whole) == [("fb-1", BY_REGION[0])] and _latest(whole).examples == []
    said = capsys.readouterr()
    assert "1 approved correction(s) laid" in said.out
    assert "correction fb-3 is left out: it names a column the snapshot does not hold" in said.err
    assert "fb-2" not in said.err and "colour" not in said.err


def test_with_none_kept_enrich_says_nothing_of_them(shop, capsys):  # noqa: F811
    _path, settings, _runs = shop
    assert _cmd_enrich(settings(["orders"])) == 0
    said = capsys.readouterr()
    assert "correction" not in said.out + said.err


def test_a_value_its_column_does_not_hold_is_found_as_a_question_finds_it(shop, capsys):  # noqa: F811
    _path, settings, _runs = shop
    whole = settings(["orders"])
    _keep(whole, ("fb-1", "How many are open?", "SELECT count(*) AS n FROM orders WHERE status = 'Open'", "approved"))
    assert _cmd_enrich(whole) == 0
    said = capsys.readouterr().err
    assert _laid(whole) == [] and "a value its column does not hold" in said, "a count over no row is still a row"
    assert "Open" not in said and "Active" not in said, "nor does it say which, or what the column does hold"


def test_a_file_that_cannot_be_read_costs_no_model_call(shop, capsys):  # noqa: F811
    _path, settings, runs = shop
    whole = settings(["orders"])
    with open(corrections_path(whole), "w") as fh:
        fh.write("{")
    assert _cmd_enrich(whole) == 1
    assert "enrich failed" in capsys.readouterr().err and runs == []


def _while_the_model_writes(monkeypatch, act) -> None:
    monkeypatch.setattr("mnemiq.enrichment.semantic.enrich_semantic", lambda snap, enricher, **kwargs: act() or snap)


def test_one_retired_while_the_model_wrote_is_not_laid(shop, monkeypatch):  # noqa: F811
    _path, settings, _runs = shop
    whole = settings(["orders", "customers"])
    _keep(whole, ("fb-1", *BY_REGION, "approved"))
    _while_the_model_writes(monkeypatch, lambda: _keep(whole, ("fb-1", *BY_REGION, "retired")))
    assert _cmd_enrich(whole) == 0
    assert _laid(whole) == []


def test_a_file_broken_while_the_model_wrote_lays_none_and_the_run_is_kept(shop, monkeypatch, capsys):  # noqa: F811
    _path, settings, _runs = shop
    whole = settings(["orders", "customers"])
    _keep(whole, ("fb-1", *BY_REGION, "approved"))

    def broken():
        with open(corrections_path(whole), "w") as fh:
            fh.write("{")

    _while_the_model_writes(monkeypatch, broken)
    assert _cmd_enrich(whole) == 0
    assert _laid(whole) == [] and "no correction is laid" in capsys.readouterr().err


def test_add_lays_them_over_the_merged_tables_once(shop, capsys):  # noqa: F811
    _path, settings, _runs = shop
    first, second = settings(["orders"]), None
    _keep(first, ("fb-1", *BY_REGION, "approved"), ("fb-2", "How many orders?", "SELECT count(*) FROM orders", "approved"))
    assert _cmd_enrich(first) == 0
    assert [id_ for id_, _q in _laid(first)] == ["fb-2"], "the join reads a table no run has seen"
    assert "fb-1" in capsys.readouterr().err
    second = settings(["customers"])
    for _again in range(2):
        assert _cmd_enrich(second, add=True) == 0
        assert [id_ for id_, _q in _laid(second)] == ["fb-1", "fb-2"]
        assert "left out" not in capsys.readouterr().err
    held = load_corrections(corrections_path(second))
    save_corrections(corrections_path(second), [one.model_copy(update={"state": "retired"}) for one in held])
    assert _cmd_enrich(second, add=True) == 0
    assert _laid(second) == []


def test_a_certified_example_is_laid_by_what_its_sql_reads(shop, monkeypatch, capsys):  # noqa: F811
    _path, settings, _runs = shop
    whole = settings(["orders", "customers"])
    _certify(monkeypatch, ("regions", "Which regions?", "SELECT region FROM customers", "orders"),
             ("colours", "By colour?", "SELECT colour FROM orders", "orders"))
    for add in (False, True, True):
        assert _cmd_enrich(whole, add=add) == 0
        one, = _latest(whole).examples
        assert (one.source, one.question, one.tables) == ("certified", "Which regions?", ["customers"])
        assert "certified example colours is left out" in capsys.readouterr().err


def test_the_benchmarks_lay_a_certified_example_so_too(shop, monkeypatch, capsys):  # noqa: F811
    from mnemiq.config import Settings
    from mnemiq.eval import bird_runner, run

    path, _settings, _runs = shop
    _certify(monkeypatch, ("regions", "Which regions?", "SELECT region FROM customers", "orders"),
             ("open", "How many are open?", "SELECT count(*) AS n FROM orders WHERE status = 'Open'", "orders"))
    bird = bird_runner.enrich_bird_db("", "shop", Settings(llm_model="m"), semantic=False, db_path_fn=lambda *_a: str(path))
    assert "certified example open is left out" in capsys.readouterr().err

    class Built(Exception):
        """Stops the run once its snapshot is made: the rest needs a model."""

    def built(snapshot, *_args, **_kwargs):
        raise Built(snapshot)

    monkeypatch.setattr(run, "DuckDBPostgresAdapter", lambda dsn, **_kwargs: SQLiteAdapter(str(path)))
    monkeypatch.setattr(run, "LLMClient", lambda settings: None)
    monkeypatch.setattr(run, "enrich_semantic", lambda snapshot, enricher, protected: snapshot)
    monkeypatch.setattr(run, "build_engine", built)
    with pytest.raises(Built) as stopped:
        run.run_acme(Settings(pg_dsn="postgresql://127.0.0.1:9/acme", source_id="acme"))
    for snapshot in (bird, *stopped.value.args):
        assert [(e.source, e.tables) for e in snapshot.examples] == [("certified", ["customers"])]
        assert [what for what, _why in left_out(snapshot)] == ["certified example open"], "by the values, as enrich finds it"
    assert "certified example open is left out" in capsys.readouterr().err


def test_a_benchmark_uses_no_snapshot_cached_before_its_certified_examples_were_checked(shop, monkeypatch, tmp_path,  # noqa: F811
                                                                                        capsys):
    import hashlib

    from mnemiq.config import Settings
    from mnemiq.eval import bird_runner

    path, _settings, _runs = shop
    _certify(monkeypatch, ("open", "How many are open?", "SELECT count(*) AS n FROM orders WHERE status = 'Open'", "orders"))
    cache = tmp_path / "cache"

    def built():
        return bird_runner.enrich_bird_db("", "shop", Settings(llm_model="m"), cache_dir=str(cache), semantic=False,
                                          db_path_fn=lambda *_a: str(path))

    assert built().examples == [] and "open is left out" in capsys.readouterr().err
    assert built().examples == [] and "open is left out" in capsys.readouterr().err, "and said of a cached one too"
    held, = cache.iterdir()
    assert hashlib.sha256(b"v1").hexdigest()[:6] not in held.name, "the key of the records alone, as it was"


def test_the_phase_that_writes_examples_leaves_the_certified_ones(shop, monkeypatch):  # noqa: F811
    from mnemiq.enrichment.examples import FakeExampleGenerator

    _path, settings, _runs = shop
    whole = settings(["orders"]).model_copy(update={"enrich_examples": True})
    _certify(monkeypatch, ("all", "How many orders?", "SELECT count(*) AS n FROM orders", "orders"))
    monkeypatch.setattr("mnemiq.enrichment.examples.LLMExampleGenerator", lambda client: FakeExampleGenerator(
        {"orders": [{"question": "Orders by status?", "sql": "SELECT status, count(*) AS n FROM orders GROUP BY status"}]}))
    assert _cmd_enrich(whole) == 0
    assert [(e.source, e.question) for e in _latest(whole).examples] == [
        (None, "Orders by status?"), ("certified", "How many orders?")]


def test_a_correction_cut_short_is_not_counted_as_enrichments_own_statement(shop, monkeypatch, capsys):  # noqa: F811
    from mnemiq.execute.runner import ExecutionError

    _path, settings, _runs = shop
    whole = settings(["orders"])
    _keep(whole, ("fb-1", "How many orders?", "SELECT count(*) FROM orders", "approved"))

    def cut(adapter, sql, **kwargs):
        adapter.timed_out.append(("orders",))
        raise ExecutionError("it took too long")

    monkeypatch.setattr("mnemiq.feedback.check.run", cut)
    assert _cmd_enrich(whole) == 0
    said = capsys.readouterr().err
    assert "correction fb-1 is left out: it took too long" in said and "s limit" not in said
    assert not [job for job in _latest(whole).jobs if job.id == "enrich:time-limit"]


@pytest.mark.parametrize("state,moves", [("approved", True), ("waiting", False)])
def test_the_version_moves_only_with_what_is_laid(shop, monkeypatch, state, moves):  # noqa: F811
    _path, settings, _runs = shop
    whole = settings(["orders"])
    _while_the_model_writes(monkeypatch, lambda: None)
    assert _cmd_enrich(whole) == 0
    before = _latest(whole).version
    _keep(whole, ("fb-1", "How many orders?", "SELECT count(*) FROM orders", state))
    assert _cmd_enrich(whole) == 0
    assert (_latest(whole).version != before) is moves


@pytest.fixture
def while_it_is_checked(monkeypatch):
    """Has somebody act while enrichment checks a correction, which can take as long as its SQL does."""
    from mnemiq.feedback import commands

    def meanwhile(act):
        real = commands.check_correction
        monkeypatch.setattr(commands, "check_correction", lambda *args, **kwargs: act() or real(*args, **kwargs))

    return meanwhile


def test_one_retired_while_enrichment_checked_it_is_not_saved(shop, while_it_is_checked, capsys):  # noqa: F811
    # It would come back: `mnemiq corrections apply`, run by whoever retired it, has gone by then.
    _path, settings, _runs = shop
    whole = settings(["orders", "customers"])
    other = ("fb-2", "How many orders?", "SELECT count(*) FROM orders", "approved")
    _keep(whole, ("fb-1", *BY_REGION, "approved"), other)
    while_it_is_checked(lambda: _keep(whole, ("fb-1", *BY_REGION, "retired"), other))
    assert _cmd_enrich(whole) == 0
    assert _laid(whole) == [("fb-2", "How many orders?")]
    assert "1 approved correction(s) laid" in capsys.readouterr().out


def test_nor_is_any_where_the_file_can_no_longer_be_read(shop, while_it_is_checked, capsys):  # noqa: F811
    _path, settings, _runs = shop
    whole = settings(["orders", "customers"])
    _keep(whole, ("fb-1", *BY_REGION, "approved"))

    def broken():
        with open(corrections_path(whole), "w") as fh:
            fh.write("{")

    while_it_is_checked(broken)
    assert _cmd_enrich(whole) == 0, "hours of enrichment are not lost for it"
    assert _laid(whole) == [] and "no correction is laid" in capsys.readouterr().err


def test_a_file_this_account_may_only_read_is_laid_all_the_same(shop, tmp_path, capsys):  # noqa: F811
    # A checkout or a mount MNEMIQ_CORRECTIONS_PATH names: no lock can be made beside it, and no command of this account
    # changes it.
    _path, settings, _runs = shop
    folder = tmp_path / "read-only"
    folder.mkdir()
    whole = settings(["orders", "customers"]).model_copy(update={"corrections_path": str(folder / "corrections.json")})
    _keep(whole, ("fb-1", *BY_REGION, "approved"))
    folder.chmod(0o555)
    try:
        assert not (folder / "corrections.json.lock").exists(), "the control"
        assert _cmd_enrich(whole) == 0
    finally:
        folder.chmod(0o755)
    assert _laid(whole) == [("fb-1", BY_REGION[0])] and "no correction is laid" not in capsys.readouterr().err


def test_one_whose_sql_was_mended_meanwhile_is_named(shop, while_it_is_checked, capsys):  # noqa: F811
    _path, settings, _runs = shop
    whole = settings(["orders", "customers"])
    _keep(whole, ("fb-1", *BY_REGION, "approved"))
    while_it_is_checked(lambda: _keep(whole, ("fb-1", BY_REGION[0], BY_REGION[1] + " ORDER BY 1", "approved")))
    assert _cmd_enrich(whole) == 0
    assert _laid(whole) == []
    assert "correction fb-1 is left out: it was changed while it was checked" in capsys.readouterr().err


def test_and_the_file_is_held_until_the_snapshot_is_saved(shop, monkeypatch):  # noqa: F811
    import threading

    from mnemiq.cli import main
    from mnemiq.semantic import values

    _path, settings, _runs = shop
    whole = settings(["orders", "customers"])
    _keep(whole, ("fb-1", *BY_REGION, "approved"))
    for name, value in (("SOURCES_PATH", whole.sources_path), ("STORE_PATH", whole.store_path)):
        monkeypatch.setenv(f"MNEMIQ_{name}", value)
    other, seen, real = [], [], values.save_with_values

    def saving(*args, **kwargs):
        other.append(threading.Thread(target=main, args=(["corrections", "retire", "fb-1"],)))
        other[0].start()
        other[0].join(timeout=1.5)
        seen.append(load_corrections(corrections_path(whole))[0].state)
        return real(*args, **kwargs)

    monkeypatch.setattr(values, "save_with_values", saving)
    assert _cmd_enrich(whole) == 0
    other[0].join(timeout=60)
    assert seen == ["approved"] and load_corrections(corrections_path(whole))[0].state == "retired"

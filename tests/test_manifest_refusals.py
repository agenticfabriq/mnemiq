"""A sources manifest the engine cannot read as written is refused with a sentence, before anything is written.

The federated store names each member's objects `<catalog>.<object>`, so two sources whose catalogs could be read as
each other (the same name in any case, or one nested in another) would share names; a source id named twice, or
`federated`, would have one member's rows taken for another's. Each is refused where the manifest is read
(`ManifestError`, a `ValueError` like the manifest's other refusals), and each command says so in a sentence and exits
with its refusal code, never a traceback.
"""
from __future__ import annotations

import json

import pytest

from mnemiq.config import ManifestError, Settings


def _manifest(tmp_path, entries: list[dict]) -> str:
    path = tmp_path / "sources.json"
    path.write_text(json.dumps(entries))
    return str(path)


def _entry(source_id: str, catalog, kind: str = "sqlite") -> dict:
    return {"id": source_id, "kind": kind, "target": "x", "catalog": catalog, "schema": "main"}


def test_one_source_without_a_catalog_is_read_as_before(tmp_path):
    """The adapter names a lone source's catalog `src`: no federation, nothing for it to be read as."""
    (spec,) = Settings(sources_path=_manifest(tmp_path, [_entry("a", None)])).source_specs()
    assert spec.id == "a" and spec.catalog is None


@pytest.mark.parametrize("catalogs", [("Sales", "sales"), ("P", "p.b"), ("p", None), ("\u039f\u03a3", "\u039f\u03a3.B"),
                                      ("sales", " sales"), ("p", 3), ("stra\u00dfe", "STRASSE")])
def test_a_federation_whose_catalogs_could_be_read_as_each_other_or_is_missing_one_is_refused(tmp_path, catalogs):
    entries = [_entry("a", catalogs[0]), _entry("b", catalogs[1])]
    with pytest.raises(ManifestError, match="catalog"):
        Settings(sources_path=_manifest(tmp_path, entries)).source_specs()


def test_the_manifests_other_refusals_are_manifest_errors_too(tmp_path):
    entry = {**_entry("a", "p"), "profiling": "exact"}
    with pytest.raises(ManifestError, match="unknown key"):
        Settings(sources_path=_manifest(tmp_path, [entry])).source_specs()


def test_a_manifest_that_is_not_json_or_lacks_a_key_is_a_manifest_error(tmp_path):
    path = tmp_path / "sources.json"
    path.write_text("[{")
    with pytest.raises(ManifestError, match="JSON"):
        Settings(sources_path=str(path)).source_specs()
    path.write_text(json.dumps([{"id": "a", "kind": "sqlite"}]))
    with pytest.raises(ManifestError, match="target"):
        Settings(sources_path=str(path)).source_specs()


def test_the_build_refuses_a_snapshot_paired_with_another_sources_spec_before_anything_changes(tmp_path):
    from mnemiq.config import SourceSpec
    from mnemiq.contract import Snapshot
    from mnemiq.semantic.values import ValueIndex, value_index_digest, write_value_index
    from mnemiq.store.bootstrap import init_store
    from mnemiq.store.federated_build import build_federated_snapshot

    con = init_store(str(tmp_path / "s.duckdb"))
    rows = [("T", "city", "Oslo")]
    write_value_index(con, "a", rows, generation=value_index_digest(rows))
    a = Snapshot(version="a1", source_id="a", created_at="t", value_index_digest=value_index_digest(rows))
    specs = [SourceSpec(id=sid, kind="sqlite", target="x", catalog=sid, schema="main") for sid in ("a", "b")]
    with pytest.raises(ValueError, match="'b'"):
        build_federated_snapshot(con, [(specs[0], a), (specs[1], a)], object())
    assert ValueIndex(con, source_id="federated").values("a.T", "city") == []


def test_mnemiq_build_reads_the_manifest_once_before_it_opens_the_store(tmp_path, monkeypatch):
    import mnemiq.store.bootstrap as bootstrap
    from mnemiq.cli import _cmd_build

    def opened(*args, **kwargs):
        raise AssertionError("the store was opened before the manifest was read")

    monkeypatch.setattr(bootstrap, "init_store", opened)
    settings = Settings(sources_path=_manifest(tmp_path, [_entry("a", "p"), _entry("b", "P")]),
                        store_path=str(tmp_path / "store.duckdb"))
    with pytest.raises(ManifestError):
        _cmd_build(settings)


@pytest.mark.parametrize("command", ["build", "refresh", "enrich"])
def test_each_command_refuses_an_ambiguous_manifest_in_a_sentence(tmp_path, monkeypatch, capsys, command):
    from mnemiq.cli import main

    monkeypatch.setenv("MNEMIQ_SOURCES_PATH", _manifest(tmp_path, [_entry("a", "p"), _entry("b", "p.b")]))
    monkeypatch.setenv("MNEMIQ_STORE_PATH", str(tmp_path / "store.duckdb"))
    monkeypatch.setenv("MNEMIQ_SOURCE_ID", "a")
    assert main([command]) == 2
    err = capsys.readouterr().err
    assert "catalog 'p.b' starts with catalog 'p'" in err and "Traceback" not in err, err


def test_the_oracle_copy_refuses_an_ambiguous_manifest_with_its_refusal_code(tmp_path, monkeypatch, capsys):
    import scripts.copy_oracle_to_duckdb as copy  # as its own tests import it

    path = _manifest(tmp_path, [_entry("a", "plant", "oracle"), _entry("b", "PLANT", "oracle")])
    assert copy.main(["--sources", path, "--out", str(tmp_path / "copy.duckdb")]) == copy.REFUSED
    err = capsys.readouterr().err
    assert "catalog" in err and "Traceback" not in err, err


def test_catalogs_alike_under_either_folding_are_refused():
    """DuckDB folds an attach name's ASCII letters alone, so `\u00c4` and `\u00e4` are two catalogs to it, but the
    federated adapter's column inventory folds them in full and would read them as one: refused, as the conservative
    reading of the two."""
    from mnemiq.config import SourceSpec, refuse_ambiguous_sources

    specs = [SourceSpec(id=sid, kind="sqlite", target="x", catalog=catalog, schema="main")
             for sid, catalog in (("a", "\u00c4"), ("b", "\u00e4"))]
    with pytest.raises(ManifestError, match="catalog"):
        refuse_ambiguous_sources(specs)


@pytest.mark.parametrize("content", ["[]", b"\xff\xfe not text"])
def test_an_empty_or_undecodable_manifest_is_a_manifest_error(tmp_path, content):
    path = tmp_path / "sources.json"
    path.write_bytes(content.encode() if isinstance(content, str) else content)
    with pytest.raises(ManifestError):
        Settings(sources_path=str(path)).source_specs()


def test_an_unreadable_manifest_is_a_manifest_error_that_shows_no_contents(tmp_path):
    with pytest.raises(ManifestError, match="cannot be read"):
        Settings(sources_path=str(tmp_path)).source_specs()  # a directory


def test_a_federation_built_from_catalogs_ascii_folding_alone_would_nest_is_refused_before_anything_changes(tmp_path):
    from mnemiq.config import SourceSpec
    from mnemiq.contract import Snapshot
    from mnemiq.semantic.values import ValueIndex
    from mnemiq.store.bootstrap import init_store
    from mnemiq.store.federated_build import build_federated_snapshot

    con = init_store(str(tmp_path / "s.duckdb"))
    pairs = [(SourceSpec(id=sid, kind="sqlite", target="x", catalog=catalog, schema="main"),
              Snapshot(version=f"{sid}1", source_id=sid, created_at="t"))
             for sid, catalog in (("a", "\u039f\u03a3"), ("b", "\u039f\u03a3.B"))]
    with pytest.raises(ValueError, match="catalog"):
        build_federated_snapshot(con, pairs, object())
    assert ValueIndex(con, source_id="federated").values("\u039f\u03a3.B.T", "city") == []


def test_settings_pinned_once_are_never_read_again(tmp_path, monkeypatch):
    """`cli.main` pins the sources once, before any preflight; pinning those settings again keeps that reading, so a
    command such as `build` never reads the manifest a second time, where an edit could change it part way."""
    import mnemiq.config as config

    path = _manifest(tmp_path, [_entry("a", "p"), _entry("b", "q")])
    reads, real = [], config.json.load

    def counting(fh, *args, **kwargs):
        reads.append(fh.name)
        return real(fh, *args, **kwargs)

    monkeypatch.setattr(config.json, "load", counting)
    pinned = Settings(sources_path=path).pin_sources()
    again = pinned.pin_sources()
    again.source_specs()
    again.assert_local_only()
    assert reads == [path]


@pytest.mark.parametrize("command", [["metrics"], ["check-search", "--questions", "questions.json"]])
def test_every_command_refuses_a_manifest_it_cannot_read_before_it_opens_anything(tmp_path, monkeypatch, capsys,
                                                                                   command):
    import mnemiq.store.bootstrap as bootstrap
    from mnemiq.cli import main

    monkeypatch.setattr(bootstrap, "init_store", lambda *a, **k: pytest.fail("the store was opened"))
    monkeypatch.setenv("MNEMIQ_SOURCES_PATH", _manifest(tmp_path, [{}]))
    monkeypatch.setenv("MNEMIQ_STORE_PATH", str(tmp_path / "store.duckdb"))
    # Every path a command could write is the test's own: refused or not, it never writes into the checkout.
    assert main([part.replace("{tmp}", str(tmp_path)) for part in command]) == 2
    err = capsys.readouterr().err
    assert "lacks" in err and "Traceback" not in err, err


def test_the_measurement_keeps_an_earlier_runs_stores_when_the_manifest_is_refused(tmp_path):
    from mnemiq.eval.measurement import run_measurement

    store_dir = tmp_path / "run"
    store_dir.mkdir()
    kept = [store_dir / "enriched.duckdb", store_dir / "with-verity-watermark.json"]
    for path in kept:
        path.write_text("an earlier run")
    base = Settings(sources_path=_manifest(tmp_path, [_entry("a", "p"), _entry("b", "P")]))
    with pytest.raises(ManifestError):
        run_measurement(base, [], store_dir=store_dir, without_url="x", with_url="y", authz_path="authz.json")
    assert all(path.read_text() == "an earlier run" for path in kept)


def test_the_ablation_keeps_an_earlier_runs_stores_when_the_manifest_is_refused(tmp_path):
    from mnemiq.eval.ablation import run_ablation

    store_dir = tmp_path / "run"
    store_dir.mkdir()
    kept = store_dir / "bare.duckdb"
    kept.write_text("an earlier run")
    base = Settings(sources_path=_manifest(tmp_path, [_entry("a", "p"), _entry("b", "p.b")]))
    with pytest.raises(ManifestError):
        run_ablation(base, [], store_dir=store_dir, records_url="x", traces_url=None, authz_path="authz.json")
    assert kept.read_text() == "an earlier run"


@pytest.mark.parametrize("script", ["measure_proposals", "part2_ablation"])
def test_the_eval_scripts_refuse_a_manifest_in_a_sentence(monkeypatch, capsys, script):
    import importlib

    module = importlib.import_module(f"scripts.{script}")

    def refused():
        raise ManifestError("catalog 'P' is given to more than one source")

    monkeypatch.setattr(module, "_main", refused)
    assert module.main() == 2
    err = capsys.readouterr().err
    assert "catalog 'P'" in err and "Traceback" not in err, err


def test_the_mcp_server_tells_its_client_a_manifest_is_refused_without_its_details():
    from test_mcp_startup import _tool_error_from

    text = _tool_error_from(ManifestError("/srv/secret-layout/sources.json: catalog 'P' is given twice"))
    assert "manifest" in text and "secret-layout" not in text, text


def test_feedback_reads_no_source_and_runs_without_a_readable_manifest(tmp_path, monkeypatch):
    from mnemiq.cli import main

    monkeypatch.setenv("MNEMIQ_SOURCES_PATH", str(tmp_path / "missing.json"))
    golden, examples = tmp_path / "golden.json", tmp_path / "examples.json"
    golden.write_text("[]")
    assert main(["feedback", "--question", "q", "--sql", "SELECT 1", "--golden", str(golden),
                 "--examples", str(examples)]) == 0
    assert examples.exists()


def test_the_stdio_server_starts_without_a_readable_manifest_and_says_so_on_the_first_call(tmp_path, monkeypatch):
    """Its runtime is built at the first tool call, where a refused manifest is a setup failure the client is told of;
    the server itself starts, so a client can list its tools and retry once the operator repairs the file."""
    import mnemiq.cli as cli

    started = []
    monkeypatch.setattr(cli, "_cmd_serve", lambda settings: started.append(settings) or 0)
    monkeypatch.setenv("MNEMIQ_SOURCES_PATH", str(tmp_path / "missing.json"))
    assert cli.main(["serve"]) == 0 and len(started) == 1


@pytest.mark.parametrize("lacking", [(), ("schema",)])
def test_a_malformed_source_id_is_never_printed(tmp_path, lacking):
    entry = {"id": {"secret": "SENTINEL-VALUE"}, "kind": "sqlite", "target": "x", "catalog": "p", "schema": "main"}
    path = tmp_path / "sources.json"
    path.write_text(json.dumps([{k: v for k, v in entry.items() if k not in lacking}]))
    with pytest.raises(ManifestError) as refused:
        Settings(sources_path=str(path)).source_specs()
    assert "SENTINEL" not in str(refused.value) and "entry 1" in str(refused.value)


def test_a_wrongly_typed_field_of_a_lone_source_is_refused(tmp_path):
    entry = {**_entry("a", "p"), "target": 5}
    with pytest.raises(ManifestError, match="'target'"):
        Settings(sources_path=_manifest(tmp_path, [entry])).source_specs()


def test_a_federation_member_without_a_schema_is_refused_and_a_lone_source_keeps_its_default(tmp_path):
    lone = {**_entry("a", "p"), "schema": None}
    assert Settings(sources_path=_manifest(tmp_path, [lone])).source_specs()[0].schema is None
    with pytest.raises(ManifestError, match="schema"):
        Settings(sources_path=_manifest(tmp_path, [lone, _entry("b", "q")])).source_specs()


def test_a_lone_sources_catalog_with_spaces_is_refused(tmp_path):
    with pytest.raises(ManifestError, match="space"):
        Settings(sources_path=_manifest(tmp_path, [_entry("a", " sales ")])).source_specs()


def test_metrics_and_check_search_pass_a_manifest_refusal_up(tmp_path, monkeypatch):
    """Their broad handlers would read it as an unknown source (metrics) or a failed check (check-search)."""
    import argparse

    import mnemiq.cli as cli
    import mnemiq.runtime as runtime

    def refused(*args, **kwargs):
        raise ManifestError("catalog 'P' is given to more than one source")

    monkeypatch.setattr(runtime, "load_current_snapshot", refused)
    monkeypatch.setattr(cli, "build_runtime", refused)
    settings = Settings(store_path=str(tmp_path / "store.duckdb"))
    with pytest.raises(ManifestError):
        cli._cmd_metrics(settings)
    with pytest.raises(ManifestError):
        cli._cmd_check_search(settings, argparse.Namespace(questions="q.json", names=False, out=None))


def test_the_measurement_and_the_ablation_read_the_manifest_once_for_every_arm(tmp_path, monkeypatch):
    import mnemiq.config as config
    import mnemiq.eval.ablation as ablation
    from mnemiq.eval.measurement import run_measurement

    path = _manifest(tmp_path, [_entry("a", "p")])
    reads, real = [], config.json.load

    def counting(fh, *args, **kwargs):
        reads.append(fh.name)
        return real(fh, *args, **kwargs)

    monkeypatch.setattr(config.json, "load", counting)

    class Stop(Exception):
        pass

    def enrich(settings):
        settings.source_specs()
        raise Stop

    with pytest.raises(Stop):
        run_measurement(Settings(sources_path=path), [], store_dir=tmp_path / "m", without_url="x", with_url="y",
                        authz_path="authz.json", enrich=enrich)
    assert reads == [path], reads
    reads.clear()

    def arm(name, settings, *args, **kwargs):
        settings.source_specs()
        raise Stop

    monkeypatch.setattr(ablation, "run_arm", arm)
    with pytest.raises(Stop):
        ablation.run_ablation(Settings(sources_path=path), [], store_dir=tmp_path / "a", records_url="x",
                              traces_url=None, authz_path="authz.json")
    assert reads == [path], reads


def test_the_acme_eval_builds_its_adapters_from_its_dsn_and_runs_without_a_readable_manifest(tmp_path, monkeypatch):
    import mnemiq.eval.run as run
    from mnemiq.cli import main

    ran = []
    monkeypatch.setattr(run, "run_acme", lambda settings, **kwargs: ran.append(kwargs) or 0)
    monkeypatch.setenv("MNEMIQ_SOURCES_PATH", str(tmp_path / "missing.json"))
    assert main(["eval", "--golden", str(tmp_path / "golden.json")]) == 0 and len(ran) == 1

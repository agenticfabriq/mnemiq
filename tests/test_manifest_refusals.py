"""A sources manifest the engine cannot read as written is refused with a sentence, before anything is written.

The federated store names each member's objects `<catalog>.<object>`, so two sources whose catalogs could be read as
each other (the same name in any case) would share names, and a catalog that is not a plain name is not the name it is
attached by; a source id named twice, or `federated`, would have one member's rows taken for another's. Each is refused where the manifest is read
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
    assert "catalog 'p.b' is not a plain name" in err and "Traceback" not in err, err


def test_the_oracle_copy_refuses_an_ambiguous_manifest_with_its_refusal_code(tmp_path, monkeypatch, capsys):
    import scripts.copy_oracle_to_duckdb as copy  # as its own tests import it

    path = _manifest(tmp_path, [_entry("a", "plant", "oracle"), _entry("b", "PLANT", "oracle")])
    assert copy.main(["--sources", path, "--out", str(tmp_path / "copy.duckdb")]) == copy.REFUSED
    err = capsys.readouterr().err
    assert "catalog" in err and "Traceback" not in err, err


def test_catalogs_that_differ_only_in_a_non_ascii_letters_case_are_refused():
    """DuckDB folds an attach name's ASCII letters alone, so `\u00c4` and `\u00e4` would be two catalogs to it, and one
    to the federated adapter's column inventory, which folds in full: refused as names that are not plain."""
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


def test_a_federation_built_from_catalogs_that_are_not_plain_names_is_refused_before_anything_changes(tmp_path):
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


@pytest.mark.parametrize("catalog", [" sales ", '"Sales"', "p.b", "plant-2", "caf\u00e9", "cafe\u0301", "\u039f\u03a3",
                                     "select", "memory"])
def test_a_catalog_duckdb_would_not_attach_by_that_plain_name_is_refused_for_a_lone_source_too(tmp_path, catalog):
    """The adapters write a catalog into ATTACH unquoted, so only a plain ASCII name is read as written: a quoted,
    dotted or spaced spelling is parsed into another name, two normalization forms of one word attach as two, and a
    reserved word or a name DuckDB keeps for itself does not attach at all."""
    with pytest.raises(ManifestError, match="catalog"):
        Settings(sources_path=_manifest(tmp_path, [_entry("a", catalog)])).source_specs()


def test_a_plain_catalog_name_is_accepted():
    from mnemiq.config import SourceSpec, refuse_ambiguous_sources

    specs = [SourceSpec(id=sid, kind="sqlite", target="x", catalog=catalog, schema="main")
             for sid, catalog in (("a", "Sales_2"), ("b", "_plant"))]
    assert refuse_ambiguous_sources(specs) == specs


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


def test_the_acme_eval_builds_its_adapters_from_its_dsn_and_runs_without_a_readable_manifest(tmp_path, monkeypatch):
    import mnemiq.eval.run as run
    from mnemiq.cli import main

    ran = []
    monkeypatch.setattr(run, "run_acme", lambda settings, **kwargs: ran.append(kwargs) or 0)
    monkeypatch.setenv("MNEMIQ_SOURCES_PATH", str(tmp_path / "missing.json"))
    assert main(["eval", "--golden", str(tmp_path / "golden.json")]) == 0 and len(ran) == 1


@pytest.mark.parametrize("field,value", [("tables", {"secret": "SENTINEL-VALUE"}),
                                         ("profile", {"secret": "SENTINEL-VALUE"}),
                                         ("exact_tables", {"secret": "SENTINEL-VALUE"})])
def test_a_malformed_optional_field_is_named_by_place_and_never_printed(tmp_path, field, value):
    entry = {**_entry("a", "p", "oracle"), field: value}
    if field == "exact_tables":
        entry["profile"] = "statistics"
    with pytest.raises(ManifestError) as refused:
        Settings(sources_path=_manifest(tmp_path, [entry])).source_specs()
    assert "SENTINEL" not in str(refused.value) and "entry 1" in str(refused.value) and field in str(refused.value)


def test_the_oracle_copy_refuses_a_source_without_a_schema_with_its_refusal_code(tmp_path, monkeypatch, capsys):
    import scripts.copy_oracle_to_duckdb as copy

    monkeypatch.setenv("MNEMIQ_ORACLE_USER", "reader")
    monkeypatch.setenv("MNEMIQ_ORACLE_PASSWORD", "unused")
    entry = {**_entry("a", None, "oracle"), "schema": None}
    out = tmp_path / "copy.duckdb"
    assert copy.main(["--sources", _manifest(tmp_path, [entry]), "--out", str(out)]) == copy.REFUSED
    err = capsys.readouterr().err
    assert "schema" in err and "Traceback" not in err, err
    assert not out.exists()


def test_local_only_checks_no_source_scanner_for_a_command_that_reads_no_source(tmp_path, monkeypatch):
    import mnemiq.duckdb_extensions as extensions

    checked = []
    monkeypatch.setattr(extensions, "check_extensions", lambda names: checked.append(sorted(names)) or sorted(names))
    settings = Settings(sources_path=_manifest(tmp_path, [_entry("a", "p")]), local_only=True, llm_base_url=None,
                        embed_base_url=None, verify_base_url=None)
    settings.assert_local_only(sources=False)
    settings.assert_local_only()
    assert "sqlite" not in checked[0] and "sqlite" in checked[1], checked


@pytest.mark.parametrize("command,checks", [(["feedback", "--question", "q", "--sql", "SELECT 1"], (False, True)),
                                            (["eval"], (False, True)), (["serve"], (False, False)),
                                            (["metrics"], (True, True))])
def test_main_checks_source_scanners_only_for_a_command_that_reads_sources(monkeypatch, command, checks):
    """(sources, extensions): a server leaves every extension to the build of its runtime."""
    import mnemiq.cli as cli

    seen = []

    def preflight(self, *, also=(), sources=True, extensions=True):
        seen.append((sources, extensions))
        raise RuntimeError("stopped after the preflight")

    monkeypatch.setattr(Settings, "assert_local_only", preflight)
    monkeypatch.setattr(Settings, "pin_sources", lambda self: self)
    assert cli.main(command) == 2 and seen == [checks]


def _mcp_told(server) -> str:
    import anyio

    from mnemiq.mcp.server import _mcp_classes

    _, tool_error = _mcp_classes()

    async def call():
        await server.call_tool("get_schema", {})

    try:
        anyio.run(call)
    except tool_error as exc:
        return str(exc)
    raise AssertionError("the call succeeded")


def test_the_stdio_server_tells_a_client_its_manifest_is_refused_and_reads_it_again_once_repaired(tmp_path,
                                                                                                    monkeypatch):
    """Through the factory `serve` itself hands the server: a refused manifest is told at the call, and the next call
    reads the repaired file (here a deployment with no snapshot yet, which is told as that)."""
    import mnemiq.mcp.server as mcp_server

    real, servers = mcp_server.build_mcp, []

    class _Started:
        def __init__(self, server):
            self.server = server

        def run(self):
            servers.append(self.server)

    monkeypatch.setattr(mcp_server, "build_mcp", lambda runtime, identity, **kw: _Started(real(runtime, identity, **kw)))
    path = tmp_path / "sources.json"
    path.write_text("[]")
    mcp_server.serve(Settings(sources_path=str(path), store_path=str(tmp_path / "store.duckdb")))
    (server,) = servers
    assert "sources manifest is refused" in _mcp_told(server)
    _manifest(tmp_path, [_entry("a", "p")])
    assert "no snapshot" in _mcp_told(server)


def test_an_mcp_caller_without_the_tools_scope_is_refused_before_the_runtime_is_built():
    from mnemiq.mcp.server import _mcp_classes, build_mcp

    _, tool_error = _mcp_classes()
    built = []

    def who(scope):
        raise tool_error(f"this token lacks the {scope} scope")

    told = _mcp_told(build_mcp(lambda: built.append(1) or object(), who))
    assert "lacks the db.read scope" in told and built == []


def test_a_failed_runtime_build_closes_the_store_it_opened(tmp_path):
    """While its failure is held (here by pytest, as a server's log or a retry would hold it), the store is free for
    the `mnemiq enrich` or `mnemiq build` that repairs it."""
    import subprocess
    import sys

    from mnemiq.runtime import SnapshotMissing, build_runtime

    store = tmp_path / "store.duckdb"
    with pytest.raises(SnapshotMissing) as failed:
        build_runtime(Settings(store_path=str(store)))
    opened = subprocess.run([sys.executable, "-c", "import duckdb, sys; duckdb.connect(sys.argv[1]).close()",
                             str(store)], capture_output=True, text=True)
    assert failed.value is not None and opened.returncode == 0, opened.stderr


def test_a_deferred_runtime_keeps_no_frame_of_a_failed_build():
    import weakref

    from mnemiq.server.app import DeferredRuntime

    held = []

    class Opened:
        pass

    def build():
        opened = Opened()
        held.append(weakref.ref(opened))
        raise ManifestError("refused")

    deferred = DeferredRuntime(None, build)
    try:
        deferred.get()
    except ManifestError:
        pass
    assert held[0]() is None


def test_a_local_only_runtime_checks_the_extensions_of_its_own_reading_before_it_opens_the_store(tmp_path,
                                                                                                monkeypatch):
    import mnemiq.duckdb_extensions as extensions
    from mnemiq.duckdb_extensions import ExtensionsNotReady
    from mnemiq.runtime import build_runtime

    checked = []

    def check(names):
        checked.append(sorted(names))
        raise ExtensionsNotReady("not ready")

    monkeypatch.setattr(extensions, "check_extensions", check)
    store = tmp_path / "store.duckdb"
    with pytest.raises(ExtensionsNotReady):
        build_runtime(Settings(store_path=str(store), sources_path=_manifest(tmp_path, [_entry("a", "p")]),
                               local_only=True))
    assert checked and "sqlite" in checked[0] and not store.exists()


def test_the_measurement_reads_the_manifest_once_though_it_changes_after_the_first_arm(tmp_path):
    from mnemiq.eval.measurement import MeasurementRefused, run_measurement

    path = _manifest(tmp_path, [_entry("a", "p")])
    seen = []

    def enrich(settings):
        seen.append(settings.source_specs()[0].id)
        _manifest(tmp_path, [_entry("b", "p")])  # edited while the run is under way
        return 0

    with pytest.raises(MeasurementRefused, match="'a'"):  # the arms after enrich still read source 'a'
        run_measurement(Settings(sources_path=path), [], store_dir=tmp_path / "m", without_url="x", with_url="y",
                        authz_path="authz.json", enrich=enrich)
    assert seen == ["a"]


def test_the_ablation_reads_the_manifest_once_though_it_changes_after_the_first_arm(tmp_path, monkeypatch):
    import mnemiq.eval.ablation as ablation

    path = _manifest(tmp_path, [_entry("a", "p")])
    seen = []

    class Stop(Exception):
        pass

    def arm(name, settings, cases):
        seen.append(settings.source_specs()[0].id)
        if len(seen) == 2:
            raise Stop
        _manifest(tmp_path, [_entry("b", "p")])  # edited between the arms
        return object()

    monkeypatch.setattr(ablation, "run_arm", arm)
    with pytest.raises(Stop):
        ablation.run_ablation(Settings(sources_path=path), [], store_dir=tmp_path / "a", records_url="x",
                              traces_url=None, authz_path="authz.json")
    assert seen == ["a", "a"]


def test_one_catalog_given_to_two_sources_in_any_case_is_named_as_that():
    """DuckDB would refuse the second attach too, but as a name it cannot attach: the sentence says what is wrong."""
    from mnemiq.config import SourceSpec, refuse_ambiguous_sources

    specs = [SourceSpec(id=sid, kind="sqlite", target="x", catalog=catalog, schema="main")
             for sid, catalog in (("a", "Sales"), ("b", "sales"))]
    with pytest.raises(ManifestError, match="more than one source"):
        refuse_ambiguous_sources(specs)

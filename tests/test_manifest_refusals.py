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


def test_feedback_checks_its_sql_against_the_source_so_a_refused_manifest_refuses_it(tmp_path, monkeypatch, capsys):
    from mnemiq.cli import main

    monkeypatch.setenv("MNEMIQ_SOURCES_PATH", str(tmp_path / "missing.json"))
    monkeypatch.setenv("MNEMIQ_STORE_PATH", str(tmp_path / "store.duckdb"))
    golden = tmp_path / "golden.json"
    assert main(["feedback", "--question", "q", "--sql", "SELECT 1", "--by", "ada", "--golden", str(golden)]) == 2
    assert "missing.json" in capsys.readouterr().err
    assert not golden.exists() and not (tmp_path / "corrections.json").exists()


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
    from mnemiq.duckdb_extensions import STORE_EXTENSIONS

    assert checked == [sorted(STORE_EXTENSIONS), sorted([*STORE_EXTENSIONS, "sqlite"])], checked


@pytest.mark.parametrize("command,checks", [(["feedback", "--question", "q", "--sql", "SELECT 1"], (True, True)),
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


@pytest.mark.parametrize("tool,arguments,scope", [("get_schema", {}, "db.read"),
                                                 ("db_read", {"question": "q"}, "db.read"),
                                                 ("db_write", {"sql": "UPDATE t SET x = 1"}, "db.write")])
def test_an_mcp_caller_without_the_tools_scope_is_refused_before_the_runtime_is_built(tool, arguments, scope):
    import anyio

    from mnemiq.mcp.server import _mcp_classes, build_mcp

    _, tool_error = _mcp_classes()
    built = []

    def who(needed):
        raise tool_error(f"this token lacks the {needed} scope")

    server = build_mcp(lambda: built.append(1) or object(), who)

    async def call():
        await server.call_tool(tool, arguments)

    with pytest.raises(tool_error, match=f"lacks the {scope} scope"):
        anyio.run(call)
    assert built == []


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


def test_a_deferred_runtime_keeps_no_frame_of_a_failed_build_nor_of_the_failure_it_was_raised_from():
    import weakref

    from mnemiq.server.app import DeferredRuntime

    held = []

    class Opened:
        pass

    def inner():
        opened = Opened()
        held.append(weakref.ref(opened))
        raise OSError("the store could not be read")

    def build():
        opened = Opened()
        held.append(weakref.ref(opened))
        try:
            inner()
        except OSError as exc:
            raise ManifestError("refused") from exc

    deferred = DeferredRuntime(None, build)
    try:
        deferred.get()
    except ManifestError:
        pass
    assert [ref() for ref in held] == [None, None]


def test_a_deferred_runtime_keeps_no_frame_of_a_caller_it_refused(monkeypatch):
    """Each caller is raised a failure of its own: the one kept never travels, so it holds no caller (a Superset
    caller's frame holds its delegated token), on the first failure or on one repeated during the wait."""
    import weakref

    import mnemiq.server.app as server_app

    def refused():
        raise ManifestError("refused")

    monkeypatch.setattr(server_app, "_RETRY_AFTER_S", 3600)
    deferred = server_app.DeferredRuntime(None, refused)
    held = []

    class Caller:
        pass

    def ask():
        caller = Caller()
        held.append(weakref.ref(caller))
        try:
            deferred.get()
        except Exception:  # the failure itself, then mnemiq's own repeat of it
            pass

    ask()  # the build fails
    ask()  # the failure, repeated within the wait
    assert [ref() for ref in held] == [None, None]


def test_a_deferred_runtime_repeats_a_failure_as_the_mcp_message_its_first_caller_was_told():
    from mnemiq.adapters.resolve import SourceUnconfigured
    from mnemiq.mcp.server import _client_message
    from mnemiq.runtime import SnapshotMissing
    from mnemiq.server.app import DeferredRuntime

    def build():
        try:
            raise SourceUnconfigured("no target for source 'a'")
        except SourceUnconfigured as exc:
            raise SnapshotMissing("cannot open the source") from exc

    deferred = DeferredRuntime(None, build)
    told = []
    for _ in range(2):
        try:
            deferred.get()
        except Exception as exc:  # the failure itself, then mnemiq's own repeat of it
            told.append(_client_message(exc))
    assert len(told) == 2 and all("source is not configured" in message for message in told), told


def test_init_store_closes_the_store_when_it_cannot_finish_opening_it(tmp_path, monkeypatch):
    import subprocess
    import sys

    import mnemiq.store.bootstrap as bootstrap

    def unloadable(con, name, *, local_only):
        raise OSError(f"{name} will not load")

    monkeypatch.setattr(bootstrap, "load_extension", unloadable)
    store = tmp_path / "store.duckdb"
    with pytest.raises(OSError) as failed:
        bootstrap.init_store(str(store))
    opened = subprocess.run([sys.executable, "-c", "import duckdb, sys; duckdb.connect(sys.argv[1]).close()",
                             str(store)], capture_output=True, text=True)
    assert failed.value is not None and opened.returncode == 0, opened.stderr


class _Closing:
    """A connection's owner as `build_runtime` constructs one, counting its closes."""

    closed: list[str] = []

    def __init__(self, *args, **kwargs):
        pass

    def close(self):
        _Closing.closed.append(type(self).__name__)


class _Cache(_Closing):
    def get(self, key):
        return None

    def set(self, key, value, ttl_s=None):
        pass


class _Sink(_Closing):
    def record(self, source_id, rec):
        pass


def _late_build(tmp_path, monkeypatch, *, fail: bool):
    import mnemiq.cache.postgres as cache_module
    import mnemiq.observability.metrics as metrics_module
    import mnemiq.runtime as runtime_module
    from mnemiq.adapters.duckdb import DuckDBAdapter
    from tests.test_definition_codes import _boot
    from tests.test_direct_doors_reload import _pointer

    _Closing.closed = []
    real_close = DuckDBAdapter.close
    monkeypatch.setattr(DuckDBAdapter, "close", lambda self: (_Closing.closed.append("adapter"), real_close(self)))
    monkeypatch.setattr(cache_module, "PostgresCache", type("PostgresCache", (_Cache,), {}))
    monkeypatch.setattr(metrics_module, "PostgresSink", type("PostgresSink", (_Sink,), {}))
    _pointer(monkeypatch, "v1")
    if fail:
        def late(*args, **kwargs):
            raise RuntimeError("a late step of the build failed")

        monkeypatch.setattr(runtime_module, "_warn_stale_codes", late)
    settings = _boot(tmp_path, []).model_copy(update={"control_dsn": "postgresql://unused"})
    return runtime_module.build_runtime, settings


def test_a_runtime_build_that_fails_late_closes_each_connection_it_opened_once(tmp_path, monkeypatch):
    build_runtime, settings = _late_build(tmp_path, monkeypatch, fail=True)
    with pytest.raises(RuntimeError, match="late step") as failed:
        build_runtime(settings)
    assert failed.value is not None and sorted(_Closing.closed) == ["PostgresCache", "PostgresSink", "adapter"]


def test_a_runtime_build_that_succeeds_keeps_every_connection_it_opened(tmp_path, monkeypatch):
    build_runtime, settings = _late_build(tmp_path, monkeypatch, fail=False)
    runtime = build_runtime(settings)
    assert _Closing.closed == [] and runtime.con.execute("SELECT 1").fetchone() == (1,)


def test_a_superset_runtime_checks_the_stores_extensions_and_no_source_scanner_under_local_only(tmp_path, monkeypatch):
    """Superset mode opens no source of its own (its statements run through Superset), so the scanner of the source
    `source_specs` would name is never loaded, and a deployment without it is not held unready for it."""
    import mnemiq.duckdb_extensions as extensions
    from mnemiq.duckdb_extensions import STORE_EXTENSIONS, ExtensionsNotReady
    from mnemiq.runtime import build_runtime

    checked = []

    def check(names):
        checked.append(sorted(names))
        raise ExtensionsNotReady("not ready")

    monkeypatch.setattr(extensions, "check_extensions", check)
    with pytest.raises(ExtensionsNotReady):
        build_runtime(Settings(store_path=str(tmp_path / "store.duckdb"), local_only=True,
                               superset_mcp_url="http://127.0.0.1:9/mcp"))
    assert checked == [sorted(STORE_EXTENSIONS)]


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
    from mnemiq.duckdb_extensions import STORE_EXTENSIONS

    assert checked == [sorted([*STORE_EXTENSIONS, "sqlite"])] and not store.exists()


def test_the_measurement_reads_the_manifest_once_though_it_changes_after_the_first_arm(tmp_path):
    from mnemiq.eval.measurement import MeasurementRefused, run_measurement

    path = _manifest(tmp_path, [_entry("a", "p")])
    seen = []

    def enrich(settings, recorder):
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


def test_each_source_adapter_closes_its_duckdb_connection(tmp_path):
    import duckdb

    from mnemiq.adapters.federated import FederatedAdapter
    from mnemiq.adapters.resolve import adapter_for
    from mnemiq.config import SourceSpec

    import sqlite3

    lone = tmp_path / "lone.duckdb"
    duckdb.connect(str(lone)).execute("CREATE TABLE t (x INTEGER)").close()
    members = []
    for name in ("a", "b"):
        path = tmp_path / f"{name}.sqlite"
        sqlite3.connect(path).execute("CREATE TABLE t (x INTEGER)").connection.commit()
        members.append(SourceSpec(id=name, kind="sqlite", target=str(path), catalog=name, schema="main"))
    single = SourceSpec(id="lone", kind="duckdb", target=str(lone), catalog="src", schema="main")
    for adapter in (adapter_for(single, Settings()), FederatedAdapter(members)):
        adapter.close()
        with pytest.raises(duckdb.ConnectionException):
            adapter._con.execute("SELECT 1")


def test_the_control_databases_cache_and_answer_log_close_their_connections():
    from mnemiq.cache.postgres import PostgresCache
    from mnemiq.observability.metrics import PostgresSink

    class Connection:
        closed = False

        def execute(self, *args, **kwargs):
            return self

        def close(self):
            self.closed = True

    for owner in (PostgresCache, PostgresSink):
        connection = Connection()
        opened = owner("postgresql://unused", connect=lambda: connection)
        opened.close()
        assert connection.closed and opened._con is None, owner.__name__


def test_each_source_adapter_closes_its_connection_when_it_cannot_finish_opening(tmp_path, monkeypatch):
    """Past a successful ATTACH: a schema that is not there (the lone DuckDB source), a second member DuckDB will not
    attach (a federation). The connection is closed while the failure is still held."""
    import sqlite3

    import duckdb

    import mnemiq.adapters.duckdb as duckdb_module
    import mnemiq.adapters.federated as federated_module
    from mnemiq.adapters.federated import FederatedAdapter
    from mnemiq.adapters.resolve import adapter_for
    from mnemiq.config import SourceSpec

    opened = []
    for module in (duckdb_module, federated_module):
        real = module.connect_duckdb
        monkeypatch.setattr(module, "connect_duckdb",
                            lambda *a, _real=real, **k: opened.append(_real(*a, **k)) or opened[-1])
    lone = tmp_path / "lone.duckdb"
    duckdb.connect(str(lone)).execute("CREATE TABLE t (x INTEGER)").close()
    member = tmp_path / "a.sqlite"
    sqlite3.connect(member).execute("CREATE TABLE t (x INTEGER)").connection.commit()
    attempts = [
        lambda: adapter_for(SourceSpec(id="lone", kind="duckdb", target=str(lone), catalog="src", schema="nowhere"),
                            Settings()),
        # constructed directly, past the manifest's refusal: DuckDB will not attach a second catalog `a`
        lambda: FederatedAdapter([SourceSpec(id="a", kind="sqlite", target=str(member), catalog="a", schema="main"),
                                  SourceSpec(id="b", kind="sqlite", target=str(member), catalog="a",
                                             schema="main")]),
    ]
    for attempt in attempts:
        before = len(opened)
        with pytest.raises(Exception) as failed:
            attempt()
        assert len(opened) == before + 1, "each attempt opens a connection of its own before it fails"
        with pytest.raises(duckdb.ConnectionException):
            opened[-1].execute("SELECT 1")
        assert failed.value is not None


def test_the_control_databases_cache_and_answer_log_close_a_connection_whose_setup_failed():
    """Fail-soft as before (a later call connects again), with the connection that failed its setup closed rather
    than dropped: CREATE for both, the answer log's ALTER too."""
    from mnemiq.cache.postgres import PostgresCache
    from mnemiq.observability.metrics import PostgresSink

    class Connection:
        def __init__(self, failing):
            self.failing, self.closed = failing, False

        def execute(self, sql, *args, **kwargs):
            if any(word in sql for word in self.failing):
                raise RuntimeError("permission denied")
            return self

        def fetchone(self):
            return None

        def fetchall(self):
            return []

        def close(self):
            self.closed = True

    for owner, failing in ((PostgresCache, ("CREATE",)), (PostgresSink, ("CREATE",)), (PostgresSink, ("ALTER",))):
        made = []

        def connect(failing=failing):
            made.append(Connection(failing if not made else ()))
            return made[-1]

        opened = owner("postgresql://unused", connect=connect)
        assert made[0].closed and opened._con is None, (owner.__name__, failing)
        opened.get("k") if owner is PostgresCache else opened.recent("s", 1)
        assert len(made) == 2 and opened._con is made[1], (owner.__name__, failing)


def test_a_runtime_build_whose_answer_log_cannot_be_made_closes_the_cache_made_before_it(tmp_path, monkeypatch):
    import mnemiq.observability.metrics as metrics_module

    build_runtime, settings = _late_build(tmp_path, monkeypatch, fail=False)

    class Refused(_Sink):
        def __init__(self, *args, **kwargs):
            raise RuntimeError("the answer log could not be made")

    monkeypatch.setattr(metrics_module, "PostgresSink", Refused)
    with pytest.raises(RuntimeError, match="answer log"):
        build_runtime(settings)
    assert sorted(_Closing.closed) == ["PostgresCache", "adapter"]


@pytest.mark.parametrize("raised", ["undecodable", "unvalidated"])
def test_a_deferred_runtime_tells_the_first_caller_its_failure_and_later_ones_its_words(monkeypatch, raised):
    """The first caller gets the failure itself; one during the wait mnemiq's own failure carrying its kind and words
    (an undecodable profile file's `UnicodeDecodeError`, whose details are not its arguments; a pydantic
    `ValidationError`, which is not made from its arguments). The build runs once."""
    import pydantic

    import mnemiq.server.app as server_app

    class Shape(pydantic.BaseModel):
        n: int

    raised_by_build, runs = [], []

    def build():
        runs.append(1)
        try:
            if raised == "undecodable":
                b"\xff".decode("utf-8")
            Shape(n="many")
        except Exception as exc:
            raised_by_build.append(exc)
            raise

    monkeypatch.setattr(server_app, "_RETRY_AFTER_S", 3600)
    deferred = server_app.DeferredRuntime(None, build)
    with pytest.raises(Exception) as first:
        deferred.get()
    assert first.value is raised_by_build[0]
    from mnemiq.setup_failures import RuntimeBuildFailed

    with pytest.raises(RuntimeBuildFailed) as again:
        deferred.get()
    assert str(raised_by_build[0]) in str(again.value) and type(raised_by_build[0]).__name__ in str(again.value)
    assert runs == [1]


@pytest.mark.parametrize("shape", ["unprintable", "cyclic"])
def test_a_failure_that_cannot_be_described_still_waits_its_turn(monkeypatch, shape):
    """A failure whose words cannot be read, or whose cause is itself, is still kept and waited out: the first caller
    gets it as it was raised, and the next does not start the build again."""
    import mnemiq.server.app as server_app

    class Unprintable(Exception):
        def __str__(self):
            raise RuntimeError("no words")

    raised_by_build, runs = [], []

    def build():
        runs.append(1)
        failure = Unprintable() if shape == "unprintable" else ValueError("its own cause")
        if shape == "cyclic":
            failure.__cause__ = failure
        raised_by_build.append(failure)
        raise failure

    monkeypatch.setattr(server_app, "_RETRY_AFTER_S", 3600)
    deferred = server_app.DeferredRuntime(None, build)
    with pytest.raises(Exception) as first:
        deferred.get()
    assert first.value is raised_by_build[0]
    from mnemiq.setup_failures import RuntimeBuildFailed

    with pytest.raises(RuntimeBuildFailed):
        deferred.get()
    assert runs == [1]


def test_a_deferred_runtime_keeps_no_frame_of_a_failure_grouped_in_its_build():
    import weakref

    from mnemiq.server.app import DeferredRuntime

    held = []

    class Opened:
        pass

    def child():
        opened = Opened()
        held.append(weakref.ref(opened))
        raise OSError("one source could not be read")

    def build():
        try:
            child()
        except OSError as exc:
            raise ExceptionGroup("the sources could not be read", [exc]) from None

    deferred = DeferredRuntime(None, build)
    try:
        deferred.get()
    except ExceptionGroup:
        pass
    assert held[0]() is None


@pytest.mark.parametrize("owner_name,call,failing", [("PostgresCache", "get", "SELECT"),
                                                     ("PostgresCache", "put", "INSERT"),
                                                     ("PostgresSink", "record", "INSERT"),
                                                     ("PostgresSink", "recent", "SELECT")])
def test_the_control_databases_cache_and_answer_log_close_a_connection_a_call_failed_on(owner_name, call, failing):
    from mnemiq.cache.postgres import PostgresCache
    from mnemiq.observability.metrics import AnswerRecord, PostgresSink

    class Connection:
        closed = False

        def execute(self, sql, *args, **kwargs):
            if sql.lstrip().upper().startswith(failing):
                raise RuntimeError("the connection was lost")
            return self

        def fetchone(self):
            return None

        def fetchall(self):
            return []

        def close(self):
            self.closed = True

    connection = Connection()
    owner = {"PostgresCache": PostgresCache, "PostgresSink": PostgresSink}[owner_name]
    opened = owner("postgresql://unused", connect=lambda: connection)
    arguments = {"get": ("k",), "put": ("k", b"v"), "record": ("s", AnswerRecord(deferred=False, cached=False,
                                                                                  total_ms=1.0, mode="instant")),
                 "recent": ("s", 1)}[call]
    getattr(opened, call)(*arguments)
    assert connection.closed and opened._con is None


@pytest.mark.parametrize("failure,told", [
    ("mode", "MNEMIQ_MODE names no mode"),
    ("profile", "you may pick: ['default']"),
    ("source", "source is not configured"),
    ("manifest", "sources manifest is refused"),
])
def test_an_mcp_caller_is_told_a_failed_build_alike_on_its_first_call_and_during_the_wait(monkeypatch, failure, told):
    """Through the server's own handler, with the factory a deferred HTTP server hands it: the first call gets the
    failure itself, a later one during the wait mnemiq's repeat of it, and both are told the same instruction."""
    import mnemiq.server.app as server_app
    from mnemiq.adapters.resolve import SourceUnconfigured
    from mnemiq.agent.route import UnknownMode
    from mnemiq.contract import IdentityContext
    from mnemiq.mcp.server import build_mcp
    from mnemiq.profiles import UnknownProfile
    from mnemiq.runtime import SnapshotMissing

    runs = []

    def build():
        runs.append(1)
        if failure == "mode":
            raise UnknownMode("MNEMIQ_MODE='fastest' names no mode")
        if failure == "profile":
            raise UnknownProfile(["default"])
        if failure == "source":
            try:
                raise SourceUnconfigured("no target for source 'a'")
            except SourceUnconfigured as exc:
                raise SnapshotMissing("cannot open the source") from exc
        raise ManifestError("catalog 'P' is given twice")

    monkeypatch.setattr(server_app, "_RETRY_AFTER_S", 3600)
    deferred = server_app.DeferredRuntime(None, build)
    server = build_mcp(deferred.get, IdentityContext(principal_id="p", tenant_id="t"))
    first, during = _mcp_told(server), _mcp_told(server)
    assert told in first and first == during and runs == [1], (first, during)

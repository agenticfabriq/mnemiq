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


@pytest.mark.parametrize("catalogs", [("Sales", "sales"), ("P", "p.b"), ("p", None)])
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

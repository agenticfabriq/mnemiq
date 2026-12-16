"""`scripts/enrich_acme.py` enriches the way `mnemiq enrich` does, by running it.

The script once ran the structural and semantic passes itself and, with the value index keyed into the snapshot's
version, harvested values too: without the certified records that keep a sensitive column's values out of the index,
without the refusal that keeps a source read as unreadable or empty from replacing the last snapshot and its values,
and without the statement bound on its reads. Each is the enrich command's, so the script hands its source to that
command rather than repeat any of them.
"""
from __future__ import annotations

import importlib.util
import pathlib

import pytest

import mnemiq.cli

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "enrich_acme.py"


def _script():
    spec = importlib.util.spec_from_file_location("enrich_acme_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def calls(monkeypatch) -> list[list[str]]:
    seen: list[list[str]] = []

    def enrich(argv=None):
        seen.append(list(argv or []))
        return 7

    monkeypatch.setattr(mnemiq.cli, "main", enrich)
    return seen


def test_the_script_runs_the_enrich_command_and_returns_its_exit(monkeypatch, calls):
    monkeypatch.setenv("MNEMIQ_PG_DSN", "postgresql://reader@127.0.0.1:9/acme")
    assert _script().main() == 7
    assert calls == [["enrich"]]


def test_without_a_postgres_url_the_script_says_so_and_runs_nothing(monkeypatch, calls, capsys):
    monkeypatch.setenv("MNEMIQ_PG_DSN", "")
    assert _script().main() == 1
    assert calls == []
    assert "MNEMIQ_PG_DSN" in capsys.readouterr().err

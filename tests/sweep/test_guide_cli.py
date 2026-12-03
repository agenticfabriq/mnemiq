"""`mnemiq sweep guide`: the one sweep action whose `--config` is optional. It writes the page and prints its path;
a sweep the report refuses, or a page it cannot write, exits 1 with the reason and no traceback. It reads no model, no
endpoint and no source, so it needs no key variable."""

from __future__ import annotations

import json
import os
from pathlib import Path

from mnemiq.cli import main
from mnemiq.sweep.config import load_config

from .conftest import KEY_ENV, finished_search, write_config
from .test_report import sweep_with_rows


def test_guide_writes_a_page_with_no_config(tmp_path, capsys):
    out = tmp_path / "guide.html"
    assert main(["sweep", "guide", "--out", str(out)]) == 0
    assert capsys.readouterr().out.strip() == str(out)
    page = out.read_text(encoding="utf-8")
    assert "<h1>mnemiq settings guide</h1>" in page and 'id="starters"' in page and 'id="sweep"' not in page


def test_guide_reads_a_finished_sweep(tmp_path, monkeypatch, capsys, stub_model):
    finished_search(tmp_path, monkeypatch, stub_model)
    config = str(tmp_path / "sweep.toml")
    assert main(["sweep", "report", "--config", config, "--round", "screen"]) == 0
    (row,) = [line for line in capsys.readouterr().out.splitlines() if line.startswith("| guided_sql=true |")]
    printed_p = row.rstrip(" |").rsplit("| ", 1)[1]   # the row's last cell: run 1's one-sided p
    out = tmp_path / "guide.html"
    assert main(["sweep", "guide", "--config", config, "--dataset", "the tiny set", "--out", str(out)]) == 0
    page = out.read_text(encoding="utf-8")
    assert "The sweep <code>tiny</code>" in page and "the tiny set" in page and ">finished<" in page
    assert "Measured on its own in the sweep" in page and f'<td class="n">{printed_p}</td>' in page
    assert str(tmp_path) not in page


def test_guide_refuses_a_sweep_run_under_another_config(tmp_path, capsys, stub_model):
    cfg = load_config(write_config(tmp_path, model=stub_model(gold=True)))
    Path(cfg.sweep.out).mkdir(parents=True)
    (Path(cfg.sweep.out) / "sweep.json").write_text(json.dumps({"fingerprint": "another config's"}))
    out = tmp_path / "guide.html"
    assert main(["sweep", "guide", "--config", str(tmp_path / "sweep.toml"), "--out", str(out)]) == 1
    said = capsys.readouterr()
    assert "run under another config" in said.err and "Traceback" not in said.err and not out.exists()


def test_guide_refuses_an_unwritable_out(tmp_path, capsys):
    out = tmp_path / "missing" / "guide.html"
    assert main(["sweep", "guide", "--out", str(out)]) == 1
    said = capsys.readouterr().err
    assert said.startswith(f"cannot write {out}: ") and "Traceback" not in said


def test_guide_needs_no_key_variable(tmp_path, monkeypatch):
    cfg = sweep_with_rows(tmp_path, arms={"writer_rules=none": dict(only=4, other=0)})
    for name in [n for n in os.environ if n.endswith("_KEY") or n.startswith("MNEMIQ_") or n == KEY_ENV]:
        monkeypatch.delenv(name)
    assert main(["sweep", "guide", "--out", str(tmp_path / "plain.html")]) == 0
    assert main(["sweep", "guide", "--config", str(tmp_path / "sweep.toml"), "--out", str(tmp_path / "s.html")]) == 0
    assert cfg.models["m"].api_key_env == KEY_ENV and KEY_ENV not in os.environ


def test_guide_refuses_a_dataset_label_without_a_sweep(tmp_path, capsys):
    out = tmp_path / "guide.html"
    assert main(["sweep", "guide", "--dataset", "the tiny set", "--out", str(out)]) == 1
    assert "needs --config" in capsys.readouterr().err and not out.exists()

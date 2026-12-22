"""Where a control's SQL runs: on its source's own executor unless the control says `executor = "engine"` (M299).

A control is another system's SQL, written for the database itself. Run on mnemiq's DuckDB executor, SQL written for
SQLite meets DuckDB's rules and is failed, or graded differently, for its dialect alone.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import duckdb
import pytest

from mnemiq.adapters.resolve import adapter_for
from mnemiq.adapters.sqlite import SQLiteAdapter
from mnemiq.config import SourceSpec
from mnemiq.sweep import report
from mnemiq.sweep.config import Control, SweepConfigError, load_config
from mnemiq.sweep.report import grade_control

from .conftest import answers_file, tiny_files, two_deployments, write_config

# Each runs on SQLite and returns its case's gold rows; DuckDB refuses each.
SQLITE_ONLY = [
    {"id": "book-count", "sql": "SELECT COUNT(*) AS books FROM `books`"},                          # backtick quoting
    {"id": "open-loans", "sql": "SELECT SUM(IIF(returned = 0, 1, 0)) AS open_loans FROM loans"},   # IIF
    {"id": "newest-book", "sql": "SELECT title FROM (SELECT title, MAX(published_year) FROM books)"},  # a bare column
]
POSTGRES = {"id": "library", "kind": "postgres", "target": "postgresql://nobody@127.0.0.1:1/none", "catalog": "src",
            "schema": "public"}


def _answers(tmp_path: Path, answers: list[dict], name: str = "control-answers.json") -> str:
    path = tmp_path / name
    path.write_text(json.dumps(answers))
    return str(path)


def _control(answers: str, executor: str | None) -> list[dict]:
    control = {"name": "other", "answers": answers}
    if executor is not None:
        control["executor"] = executor
    return [control]


def _graded(cfg) -> list[tuple[str, str | None]]:
    return [(row["outcome"], row["error_kind"]) for row in grade_control(cfg, cfg.control[0])]


@pytest.mark.parametrize("executor, expected", [
    (None, [("correct", None)] * 3),
    ("native", [("correct", None)] * 3),
    ("engine", [("error", "answer")] * 3),
])
def test_sqlite_written_sql_is_graded_on_sqlite_itself(tmp_path, executor, expected):
    cfg = load_config(write_config(tmp_path, control=_control(_answers(tmp_path, SQLITE_ONLY), executor)))
    assert _graded(cfg) == expected


def test_a_control_runs_natively_unless_it_says_engine(tmp_path):
    answers = _answers(tmp_path, SQLITE_ONLY)
    assert load_config(write_config(tmp_path, control=_control(answers, None))).control[0].executor == "native"
    assert load_config(write_config(tmp_path, control=_control(answers, "engine"))).control[0].executor == "engine"


def test_an_unknown_executor_is_refused(tmp_path):
    with pytest.raises(SweepConfigError, match=r"executor(.|\n)*'native'"):  # refused as a value, naming the choices
        load_config(write_config(tmp_path, control=_control(_answers(tmp_path, SQLITE_ONLY), "duckdb")))


@pytest.mark.parametrize("kinds, executor, expected", [
    (["sqlite"], "native", "sqlite"),
    (["duckdb"], "native", "deployment"),
    (["oracle"], "native", "deployment"),
    (["postgres"], "native", SweepConfigError),
    (["sqlite", "sqlite"], "native", SweepConfigError),
    (["sqlite"], "engine", "deployment"),
    (["postgres"], "engine", "deployment"),
    (["sqlite", "sqlite"], "engine", "deployment"),
])
def test_where_a_controls_sql_runs_for_each_kind_of_source(tmp_path, kinds, executor, expected):
    from mnemiq.sweep.report import control_runs_on

    control = Control.model_validate({"name": "other", "answers": _answers(tmp_path, SQLITE_ONLY),
                                      "executor": executor})
    settings = SimpleNamespace(source_specs=lambda: [
        SourceSpec(id=f"s{i}", kind=kind, target=f"target-{i}", catalog=f"c{i}", schema="main")
        for i, kind in enumerate(kinds)])
    where = "the deployment for 'lib'"
    if expected is SweepConfigError:
        with pytest.raises(SweepConfigError) as refused:
            control_runs_on(control, settings, where)
        said = str(refused.value)
        assert 'executor = "engine"' in said and where in said and "'other'" in said
    else:
        assert control_runs_on(control, settings, where) == expected


def test_a_native_control_on_postgres_is_refused_before_any_source_opens(tmp_path, monkeypatch):
    d = tiny_files(tmp_path)
    d.sources.write_text(json.dumps([POSTGRES]))
    cfg = load_config(write_config(tmp_path, deployment=d,
                                   control=_control(str(answers_file(tmp_path, gold_for=6)), None)))
    monkeypatch.setattr("mnemiq.sweep.report.source_adapter", lambda *a, **k: pytest.fail("a source was opened"))
    with pytest.raises(SweepConfigError, match="postgres"):
        grade_control(cfg, cfg.control[0])


def test_an_engine_control_on_postgres_is_graded_on_the_deployments_adapter(tmp_path, monkeypatch):
    d = tiny_files(tmp_path)
    d.sources.write_text(json.dumps([POSTGRES]))
    cfg = load_config(write_config(tmp_path, deployment=d,
                                   control=_control(str(answers_file(tmp_path, gold_for=6)), "engine")))
    tiny = SourceSpec(id="library", kind="sqlite", target=str(d.source), catalog="src", schema="main")
    monkeypatch.setattr("mnemiq.sweep.report.source_adapter",
                        lambda settings, read_only: adapter_for(tiny, read_only=read_only))
    assert _graded(cfg) == [("correct", None)] * 6


def test_a_native_control_over_two_sources_is_refused_and_an_engine_one_is_graded(tmp_path):
    d = tiny_files(tmp_path)
    copy = d.root / "library-copy.sqlite"
    shutil.copy(d.source, copy)
    d.sources.write_text(json.dumps([
        {"id": "library", "kind": "sqlite", "target": str(d.source), "catalog": "src", "schema": "main"},
        {"id": "copy", "kind": "sqlite", "target": str(copy), "catalog": "src2", "schema": "main"}]))
    answers = str(answers_file(tmp_path, gold_for=6))
    native = load_config(write_config(tmp_path, deployment=d, control=_control(answers, None)))
    with pytest.raises(SweepConfigError, match="more than one source"):
        grade_control(native, native.control[0])
    engine = load_config(write_config(tmp_path, deployment=d, control=_control(answers, "engine")))
    assert len(grade_control(engine, engine.control[0])) == 6


def test_a_duckdb_source_grades_the_same_either_way(tmp_path):
    d = tiny_files(tmp_path)
    copy = d.root / "library.duckdb"
    con = duckdb.connect(str(copy))
    con.execute(f"ATTACH '{d.source}' AS s (TYPE SQLITE, READ_ONLY)")
    for table in ("authors", "books", "loans"):
        con.execute(f"CREATE TABLE {table} AS SELECT * FROM s.{table}")
    con.close()
    d.sources.write_text(json.dumps([{"id": "library", "kind": "duckdb", "target": str(copy), "catalog": "src",
                                      "schema": "main"}]))
    answers = str(answers_file(tmp_path, gold_for=4, wrong_for=2))
    graded = {executor: _graded(load_config(write_config(tmp_path, deployment=d, control=_control(answers, executor))))
              for executor in (None, "engine")}
    assert graded[None] == graded["engine"] == [("correct", None)] * 4 + [("wrong", None)] * 2


def test_a_refusal_on_any_deployment_comes_before_any_grading(tmp_path, stub_model, monkeypatch):
    dataset = two_deployments(tmp_path, stub_model)
    # lib-b gets a manifest of its own: the two env files share one otherwise, and editing that one would make both
    # deployments Postgres, refusing the first answer at once whether or not the refusal comes before any grading.
    postgres = tmp_path / "deployment" / "sources-postgres.json"
    postgres.write_text(json.dumps([POSTGRES]))
    env = Path(dataset["deployments"]["lib-b"])
    lines = [f"MNEMIQ_SOURCES_PATH='{postgres}'" if line.startswith("MNEMIQ_SOURCES_PATH=") else line
             for line in env.read_text().splitlines()]
    assert f"MNEMIQ_SOURCES_PATH='{postgres}'" in lines
    env.write_text("\n".join(lines) + "\n")
    answers = _answers(tmp_path, [  # book-count reads lib-a (SQLite), canadian-authors lib-b (Postgres)
        {"id": "book-count", "sql": "SELECT COUNT(*) AS books FROM books"},
        {"id": "canadian-authors", "sql": "SELECT COUNT(*) AS authors FROM authors WHERE country = 'Canada'"}])
    cfg = load_config(write_config(tmp_path, model=stub_model, dataset=dataset, control=_control(answers, None)))
    monkeypatch.setattr("mnemiq.sweep.report.run_case", lambda *a, **k: pytest.fail("an answer was graded"))
    monkeypatch.setattr("mnemiq.sweep.report.source_adapter", lambda *a, **k: pytest.fail("a source was opened"))
    with pytest.raises(SweepConfigError, match="lib-b"):
        grade_control(cfg, cfg.control[0])


def test_every_adapter_opened_for_a_control_is_closed_when_grading_fails(tmp_path, monkeypatch):
    opened: list[SQLiteAdapter] = []

    class Recorded(SQLiteAdapter):
        def __init__(self, path: str) -> None:
            super().__init__(path)
            opened.append(self)

    monkeypatch.setattr("mnemiq.sweep.report.SQLiteAdapter", Recorded)
    graded = report.run_case
    calls: list[int] = []

    def run_case(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("grading broke")
        return graded(*args, **kwargs)

    monkeypatch.setattr("mnemiq.sweep.report.run_case", run_case)
    cfg = load_config(write_config(tmp_path, control=_control(_answers(tmp_path, SQLITE_ONLY), None)))
    with pytest.raises(RuntimeError, match="grading broke"):
        grade_control(cfg, cfg.control[0])
    assert len(opened) == 1
    with pytest.raises(sqlite3.ProgrammingError):  # the control's own connection is closed
        opened[0]._con.execute("SELECT 1")


@pytest.mark.parametrize("manifest", [None, "not json", "[{}]"])
def test_a_native_control_whose_manifest_cannot_be_read_is_refused_in_a_sentence(tmp_path, manifest):
    d = tiny_files(tmp_path)
    if manifest is None:
        d.sources.unlink()
    else:
        d.sources.write_text(manifest)
    cfg = load_config(write_config(tmp_path, deployment=d,
                                   control=_control(str(answers_file(tmp_path, gold_for=2)), None)))
    with pytest.raises(SweepConfigError, match="cannot be opened to grade the control 'other'"):
        grade_control(cfg, cfg.control[0])


def test_grading_reads_each_deployments_manifest_once(tmp_path, monkeypatch):
    """The executor, the gold's adapter and the control's file come from one reading of the deployment's manifest: read
    again, an edit between the reads could grade the gold and the control against different files, or escape the
    refusal the first reading is made under."""
    import mnemiq.config as config

    cfg = load_config(write_config(tmp_path, control=_control(_answers(tmp_path, SQLITE_ONLY), None)))
    reads, real = [], config.json.load

    def counting(fh, *args, **kwargs):
        reads.append(fh.name)
        return real(fh, *args, **kwargs)

    monkeypatch.setattr(config.json, "load", counting)
    grade_control(cfg, cfg.control[0])
    assert reads and len(reads) == len(set(reads)), reads


def test_a_deployment_manifest_refused_while_grading_is_said_as_the_sweeps_refusal(tmp_path, monkeypatch):
    from mnemiq.config import ManifestError, Settings

    cfg = load_config(write_config(tmp_path, control=_control(_answers(tmp_path, SQLITE_ONLY), None)))

    def refused(self):
        raise ManifestError("catalog 'P' is given to more than one source")

    monkeypatch.setattr(Settings, "pin_sources", refused)
    with pytest.raises(SweepConfigError, match="catalog 'P'"):
        grade_control(cfg, cfg.control[0])

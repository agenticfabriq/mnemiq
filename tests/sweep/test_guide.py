"""The sweep guide's data: every setting the reference explains, with the engine's types and limits and the values worth
trying; the shipped starters' evidence; a finished sweep's screen, read as `mnemiq sweep report` reads it. Every number
in it is copied from evidence or a sweep's records, or printed by the report's own code, and it reads no source."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mnemiq.agent.modes import MODES
from mnemiq.cli import main
from mnemiq.config import ModeSettings
from mnemiq.profiles import PROFILE_SETTINGS
from mnemiq.settings_reference import NO_TECHNIQUE, reference_text
from mnemiq.sweep import guide
from mnemiq.sweep.config import load_config, sweep_record
from mnemiq.sweep.report import kept_values, printed_p, report
from mnemiq.profiles import SCREEN_SUFFIX
from mnemiq.sweep.starters import read_evidence

from .conftest import (
    KEY_ENV, STARTER_NAME, STUB_KEY, finished_search, start_refused_in_instant, start_that_differs,
    starter_with_evidence, tiny_dataset, write_config,
)
from .test_report import sweep_with_rows
from .test_screen_evidence import evidence as screen_evidence_doc

SHIPPED = "qwen2.5-coder-32b-instruct-awq"
COUNTED = ("right", "wrong", "declined", "made_up")


def _by_name(data: dict) -> dict[str, dict]:
    return {setting["name"]: setting for setting in data["settings"]}


def _numbers(value) -> list:
    """Every number in a structure, booleans aside."""
    if isinstance(value, dict):
        return [n for each in value.values() for n in _numbers(each)]
    if isinstance(value, list):
        return [n for each in value for n in _numbers(each)]
    return [value] if isinstance(value, (int, float)) and not isinstance(value, bool) else []


def test_every_profile_and_mode_setting_appears_once_under_its_technique():
    settings = guide.settings(reference_text(), [])
    names = [setting.name for setting in settings]
    assert len(names) == len(set(names))
    assert set(names) == PROFILE_SETTINGS | set(ModeSettings.model_fields)
    card = next(s for s in settings if s.name == "card_style")
    assert card.scope == "profile" and card.defaults == {"profile": '`"cards"`', **dict.fromkeys(MODES, "unset")}
    assert all(not s.offered for s in settings if s.technique == NO_TECHNIQUE)
    assert {s.technique for s in settings} - {NO_TECHNIQUE} <= set(guide.techniques(reference_text()))


def test_bounds_and_kinds_come_from_the_engines_fields():
    by = {s.name: s for s in guide.settings(reference_text(), [])}
    assert (by["retrieval_k"].kind, by["retrieval_k"].bounds) == ("int", {"ge": 1})
    assert (by["budget_s"].kind, by["budget_s"].bounds) == ("float", {"gt": 0})
    assert (by["llm_seed"].kind, by["llm_seed"].bounds) == ("int", {})
    assert (by["short_vote"].kind, by["short_vote"].choices) == ("choice", ["decline", "fallback", "reask"])
    assert by["corrector"].kind == "bool" and by["corrector"].scope == "mode"
    assert by["retrieval_k"].literals == ["16", "36"] and by["retrieval_k"].offered


def test_each_literal_knows_which_starts_it_equals():
    by = {s.name: s for s in guide.settings(reference_text(), [SHIPPED])}
    # corrector is off in instant and on in thinking by default: `false` is no arm in instant, `true` none in thinking
    assert by["corrector"].equals_start["defaults"]["instant"] == ["false"]
    assert by["corrector"].equals_start["defaults"]["thinking"] == ["true"]
    # the shipped starter sets the question last, which the engine leaves unset, and three attempts in instant
    assert by["prompt_layout"].equals_start["defaults"]["profile"] == []
    assert by["prompt_layout"].equals_start[SHIPPED]["profile"] == ['"question_last"']
    assert by["max_attempts"].equals_start["defaults"]["instant"] == ["1"]
    assert by["max_attempts"].equals_start[SHIPPED]["instant"] == ["3"]


def test_with_no_starters_and_no_sweep_there_is_no_measured_number(tmp_path):
    empty = tmp_path / "no-starters"
    empty.mkdir()
    data = guide.guide_data(folder=empty)
    assert data["starters"] == [] and data["sweep"] is None and data["starts"] == ["defaults"]
    assert _numbers(data["starters"]) == []


def test_the_shipped_starters_numbers_are_its_evidences():
    (shipped,) = [s for s in guide.starter_results() if s["name"] == SHIPPED]
    evidence = read_evidence(SHIPPED)
    assert shipped["made_up_measured"] is False and shipped["modes_measured"] == ["instant", "thinking"]
    assert "deep" in shipped["unmeasured_modes"] and "deep" not in shipped["check"]
    assert shipped["held_unset"] == evidence.held_unset
    assert shipped["dataset"]["questions"] == evidence.dataset.questions == 444
    for mode, runs in evidence.check.items():
        for run, shown in zip(runs, shipped["check"][mode], strict=True):
            for side in ("start", "defaults"):
                counts = getattr(run, side)
                assert "made_up" not in shown[side]   # not measured: no question to make an answer up for
                assert {k: shown[side][k] for k in ("right", "wrong", "declined", "cases")} == {
                    "right": counts.right, "wrong": counts.wrong, "declined": counts.declined, "cases": counts.cases}
    # every mode's changes, so a section edited after the check (and its digest with it) cannot pass unseen
    assert shipped["changes"] == {"profile": {"prompt_layout": '`"question_last"`'}, "instant": {"max_attempts": "`3`"},
                                  "thinking": {}, "deep": {}}


def test_a_starter_without_check_results_shows_conditions_only(tmp_path, monkeypatch):
    folder = starter_with_evidence(tmp_path, monkeypatch, check=None, safe_by="search_from_defaults",
                                   search={"split": {"tuning": {"cases": 20, "answerable": 14},
                                                     "held_out": {"cases": 6, "answerable": 3}},
                                           "compared": {"instant": 4}, "picks": {"instant": "a"},
                                           "confirmed": None, "held_out": None})
    (only,) = guide.starter_results(folder)
    assert only["check"] is None and only["dataset"]["name"] == "fixture-questions"
    assert _numbers(only["check"]) == []


def test_a_sweeps_screen_arms_match_the_report(tmp_path, capsys):
    cfg = sweep_with_rows(tmp_path, arms={"writer_rules=none": dict(only=4, other=0),
                                          "guided_sql=true": dict(only=4, other=0, more_wrong=1)})
    _, records = report(cfg, "screen", repeats=1, controls=False)
    data = guide.sweep_results(cfg, "the tiny set")
    (group,) = data["groups"]
    assert (group["model"], group["mode"]) == ("m", "instant") and data["dataset"] == "the tiny set"
    arms = {arm["setting"]: arm for arm in group["arms"]}
    assert set(arms) == {"writer_rules", "guided_sql"}
    assert (arms["writer_rules"]["kept"], arms["guided_sql"]["kept"]) == (True, False)
    assert [run["pair"] for run in arms["writer_rules"]["runs"]] == [{"only": 4, "other": 0, "p": "0.0625"}]
    assert data["starts"] == {"m": "the engine's defaults"} and data["strategy"] == "screen-then-grid"
    for record in records:
        if record["arm"] == "start":
            assert [{k: run[k] for k in COUNTED} for run in record["runs"]] == [
                {k: run[k] for k in COUNTED} for run in group["start"]["runs"]]
            continue
        arm = arms[next(iter(record["changes"]))]
        assert [{k: run[k] for k in COUNTED} for run in record["runs"]] == [
            {k: run[k] for k in COUNTED} for run in arm["runs"]]
    # the p on the page is the string the report prints in that arm's row
    assert main(["sweep", "report", "--config", str(tmp_path / "sweep.toml"), "--round", "screen"]) == 0
    printed = capsys.readouterr().out
    for arm in group["arms"]:
        (line,) = [line for line in printed.splitlines() if line.startswith(f"| {arm['label']} |")]
        assert f"| {arm['runs'][0]['pair']['p']} |" in line


def test_a_sweeps_arms_are_kept_apart_by_model_and_mode(tmp_path):
    cfg = sweep_with_rows(tmp_path, arms={"writer_rules=none": dict(only=4, other=0)})
    _, records = report(cfg, "screen", repeats=1, controls=False)
    other = [record | {"model": "m2", "mode": "thinking",
                       "runs": [run | {"right": run["right"] + 100} for run in record["runs"]]} for record in records]
    groups = guide.screen_results(records + other, kept_values(cfg, records))
    assert [(g["model"], g["mode"]) for g in groups] == [("m", "instant"), ("m2", "thinking")]
    first, second = (g["arms"][0]["runs"][0]["right"] for g in groups)
    assert second == first + 100 and groups[1]["arms"][0]["kept"] is False   # nothing was kept for m2 in thinking


def test_a_sweep_page_names_no_endpoint_or_path(tmp_path, monkeypatch):
    monkeypatch.setenv(KEY_ENV, STUB_KEY)
    cfg = sweep_with_rows(tmp_path, arms={"writer_rules=none": dict(only=4, other=0)})
    said = json.dumps(guide.sweep_results(cfg, None))
    assert "http" not in said and str(tmp_path) not in said and STUB_KEY not in said and KEY_ENV not in said
    assert json.loads(said)["models"] == {"m": "stub-model"}


@pytest.mark.parametrize("model, shown", [
    ("/srv/models/qwen-32b", "qwen-32b"), ("~/models/qwen-32b", "qwen-32b"), ("../private/customer/model", "model"),
    ("./models/weights", "weights"), ("models/customer/weights", "weights"), ("models\\customer\\weights", "weights"),
    ("C:\\models\\qwen", "qwen"), ("Qwen/Qwen2.5-Coder-32B-Instruct-AWQ", "Qwen2.5-Coder-32B-Instruct-AWQ"),
    ("stub-model", "stub-model"),
])
def test_a_model_id_shows_its_last_part_only(model, shown):
    # an id can be a path to the weights, relative or not, and the page may be sent on
    assert guide.public_model_id(model) == shown


def test_an_unfinished_sweep_is_partial(tmp_path):
    cfg = sweep_with_rows(tmp_path, arms={"writer_rules=none": dict(only=4, other=0)})
    assert guide.sweep_results(cfg, None)["partial"] is True   # rows, but no sweep.json says it finished


def test_a_finished_sweep_is_not_partial(tmp_path, monkeypatch, stub_model):
    cfg = finished_search(tmp_path, monkeypatch, stub_model)
    assert sweep_record(cfg)["finished"] is True
    data = guide.sweep_results(cfg, None)
    assert data["partial"] is False and data["note"] is None and data["repeats"] == 1
    (group,) = data["groups"]
    assert [arm["setting"] for arm in group["arms"]] == ["guided_sql"] and group["arms"][0]["kept"] is True


def test_before_auto_decides_the_sweep_is_read_at_one_run_with_the_reports_note(tmp_path):
    cfg = load_config(write_config(tmp_path))
    data = guide.sweep_results(cfg, None)
    assert data["repeats"] == 1 and data["note"] == guide.ONE_RUN_NOTE and data["partial"] is True
    assert data["groups"] == []


def test_reading_a_sweep_opens_no_source(tmp_path, monkeypatch):
    questions = json.loads(Path(tiny_dataset(tmp_path, cases=14, answerable=12)["questions"]).read_text())
    answers = tmp_path / "other-answers.json"
    answers.write_text(json.dumps([{"id": case["id"], "declined": True} for case in questions]))
    control = [{"name": "other", "answers": str(answers)}]
    cfg = sweep_with_rows(tmp_path, arms={"writer_rules=none": dict(only=4, other=0)}, control=control)
    monkeypatch.setattr("mnemiq.sweep.report.source_adapter", lambda *a, **k: pytest.fail("a source was opened"))
    assert guide.sweep_results(cfg, None)["groups"][0]["arms"]


def test_a_kept_mode_setting_reads_kept(tmp_path):
    # a mode setting's arm names its change with its mode (instant.corrector), as the screen's kept values do
    cfg = sweep_with_rows(tmp_path, arms={"corrector=true": dict(only=4, other=0)})
    (arm,) = guide.sweep_results(cfg, None)["groups"][0]["arms"]
    assert (arm["setting"], arm["value"], arm["kept"]) == ("corrector", True, True)


def test_each_runs_pair_is_read_against_that_run(tmp_path):
    cfg = sweep_with_rows(tmp_path, arms={"writer_rules=none": dict(only=4, other=0)})
    _, records = report(cfg, "screen", repeats=1, controls=False)
    arm = next(r for r in records if r["arm"] != "start")
    two = arm["runs"][0] | {"run": 2}
    later = [r if r is not arm else r | {"runs": [r["runs"][0], two], "pairs": [r["pairs"][0] | {"run": 2}]}
             for r in records]   # the start has no run 1 pair here: only run 2 was paired
    (group,) = guide.screen_results(later, kept_values(cfg, records))
    assert [run["pair"] for run in group["arms"][0]["runs"]] == [None, {"only": 4, "other": 0, "p": "0.0625"}]


def test_a_sweep_names_each_models_start_never_its_file(tmp_path, monkeypatch):
    for name in "abc":
        (tmp_path / name).mkdir()
    profile = load_config(write_config(tmp_path / "a", start=start_that_differs(tmp_path / "a")))
    assert guide.start_description(profile, "m").startswith("the profile ") and "/" not in guide.start_description(
        profile, "m")
    starter_with_evidence(tmp_path / "b", monkeypatch)
    starter = load_config(write_config(tmp_path / "b", start={"starter": STARTER_NAME}))
    assert guide.start_description(starter, "m") == f"the starter {STARTER_NAME}"
    assert guide.start_description(load_config(write_config(tmp_path / "c")), "m") == "the engine's defaults"


def test_the_sweeps_note_is_the_guides_own_words(tmp_path, stub_model):
    cfg_path = write_config(tmp_path, model=stub_model(gold=True), arms_in_screen=1,
                            start=start_refused_in_instant(tmp_path))   # the engine refuses the start: no count decided
    assert main(["sweep", "run", "--config", str(cfg_path)]) == 0
    data = guide.sweep_results(load_config(cfg_path), None)
    assert data["note"] == guide.ONE_RUN_NOTE
    said = json.dumps(data)
    assert "min_agreement" not in said and str(tmp_path) not in said


# --- screen evidence: each setting's effect as a published screen measured it ---------------------------------------


def _screen_folder(tmp_path, monkeypatch, *docs: dict) -> Path:
    """A starters folder of the test's own holding each screen file `docs` gives, named by its build."""
    from tests.starter_fixtures import starter_folder

    folder = starter_folder(tmp_path, monkeypatch, {})
    for doc in docs:
        (folder / f"{doc['build']}{SCREEN_SUFFIX}").write_text(json.dumps(doc, indent=2))
    return folder


def _screen_doc(**changes) -> dict:
    doc = screen_evidence_doc()
    for key, value in changes.items():
        doc[key] = value
    return doc


def test_screen_evidence_rows_are_the_files(tmp_path, monkeypatch):
    folder = _screen_folder(tmp_path, monkeypatch, _screen_doc())
    (screen,) = guide.guide_data(folder=folder)["screens"]
    (group,) = screen["groups"]
    (arm,) = group["arms"]
    assert (group["model"], group["mode"], arm["setting"], arm["value"], arm["kept"]) == (
        "fixture-2.5-build", "instant", "retrieval_k", 36, True)
    stored = screen_evidence_doc()["measured"]["instant"]["arms"][0]
    for run, kept in zip(arm["runs"], stored["runs"], strict=True):
        assert {k: run[k] for k in ("right", "wrong", "declined", "cases")} == {
            k: kept[k] for k in ("right", "wrong", "declined", "cases")}
        assert run["pair"]["p"] == printed_p({"only": 4, "other": 1}, one_sided=True)
    assert group["refused"] == [{"setting": "judge", "change": "instant.judge", "value": "true"}]


def test_an_earlier_engine_is_said(tmp_path, monkeypatch):
    folder = _screen_folder(tmp_path, monkeypatch, _screen_doc())
    assert guide.guide_data(folder=folder)["screens"][0]["conditions"]["same_engine"] is False
    monkeypatch.setattr(guide, "engine_build", lambda *a, **k: {"source_sha": "d" * 64, "commit": None})
    assert guide.guide_data(folder=folder)["screens"][0]["conditions"]["same_engine"] is True


def test_an_arm_invalid_in_a_run_is_not_shown(tmp_path, monkeypatch):
    doc = screen_evidence_doc()
    doc["measured"]["instant"]["arms"][0]["valid"] = False
    folder = _screen_folder(tmp_path, monkeypatch, doc)
    assert guide.guide_data(folder=folder)["screens"][0]["groups"][0]["arms"] == []


def test_a_setting_the_engine_lost_is_counted_not_shown(tmp_path, monkeypatch):
    doc = screen_evidence_doc()
    doc["measured"]["instant"]["arms"][0]["change"] = "retired_setting"
    folder = _screen_folder(tmp_path, monkeypatch, doc)
    (screen,) = guide.guide_data(folder=folder)["screens"]
    assert screen["lost"] == 1 and screen["groups"][0]["arms"] == []


def test_two_builds_are_kept_apart(tmp_path, monkeypatch):
    other = screen_evidence_doc()
    other["build"] = "another-build"
    other["measured"]["instant"]["arms"][0]["runs"][0]["right"] = 11
    folder = _screen_folder(tmp_path, monkeypatch, screen_evidence_doc(), other)
    screens = guide.guide_data(folder=folder)["screens"]
    assert [s["build"] for s in screens] == ["another-build", "fixture-2.5-build"]
    assert [s["groups"][0]["arms"][0]["runs"][0]["right"] for s in screens] == [11, 13]

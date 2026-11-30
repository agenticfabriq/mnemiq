"""Check mode with `[search] check_defaults = false`: only each model's start runs, with no defaults arm, so a
comparison of several starts is not doubled. Nothing that reads the defaults arm may then read the sweep as if it had
one: `propose` and starter publishing refuse, and `plan` and `report` say no defaults arm runs."""
from __future__ import annotations

import pytest

from mnemiq.cli import main
from mnemiq.sweep.arms import check_arms
from mnemiq.sweep.config import SweepConfigError, fingerprint, fingerprint_body, load_config
from mnemiq.sweep.plan import render

from .conftest import (
    CONFIG_BUILD, STUB_WINDOW, answers_file, one_model, out, start_that_differs, starter_folder, tiny_deployment,
    write_config,
)

NO_DEFAULTS = {"strategy": "check", "check_defaults": False}


def test_check_without_defaults_runs_only_the_start(tmp_path):
    cfg = load_config(write_config(tmp_path, search=NO_DEFAULTS, start=start_that_differs(tmp_path)))
    assert [arm.profile_id for arm in check_arms(cfg)] == ["start"]


def test_check_with_defaults_is_unchanged(tmp_path):
    cfg = load_config(write_config(tmp_path, search={"strategy": "check"}, start=start_that_differs(tmp_path)))
    assert [arm.profile_id for arm in check_arms(cfg)] == ["start", "defaults"]


@pytest.mark.parametrize("strategy", ["screen-then-grid", "grid"])
def test_check_defaults_off_is_refused_outside_check_mode(tmp_path, strategy):
    with pytest.raises(SweepConfigError, match="check_defaults = false leaves out check mode's defaults arm"):
        load_config(write_config(tmp_path, search={"strategy": strategy, "check_defaults": False}))


def test_a_start_equal_to_the_defaults_is_allowed_with_no_defaults_arm(tmp_path):
    # With a defaults arm the two would be one profile, which is refused; with none there is nothing to compare.
    with pytest.raises(SweepConfigError, match="identical profiles"):
        load_config(write_config(tmp_path, search={"strategy": "check"}))
    cfg = load_config(write_config(tmp_path, search=NO_DEFAULTS))
    assert [arm.profile_id for arm in check_arms(cfg)] == ["start"]


def test_the_setting_enters_the_fingerprint_only_when_off(tmp_path, stub_model):
    # A config that leaves it out fingerprints as it did before the setting existed, so no earlier sweep is orphaned.
    on = load_config(write_config(tmp_path, model=stub_model(), search={"strategy": "check"},
                                  start=start_that_differs(tmp_path)))
    assert "check_defaults" not in fingerprint_body(on)["config"]["search"]
    off = on.model_copy(update={"search": on.search.model_copy(update={"check_defaults": False})})
    assert fingerprint_body(off)["config"]["search"]["check_defaults"] is False
    assert fingerprint(off) != fingerprint(on)


def test_plan_says_no_defaults_arm_runs(tmp_path):
    text = render(load_config(write_config(tmp_path, search=NO_DEFAULTS, start=start_that_differs(tmp_path))))
    assert "no defaults arm" in text
    assert "the start against the engine's defaults" not in text


def test_a_check_without_defaults_runs_reports_and_refuses_to_propose(tmp_path, monkeypatch, stub_model, capsys):
    starter_folder(tmp_path, monkeypatch, {})
    model = stub_model(gold=True)
    cfg_path = write_config(tmp_path, deployment=tiny_deployment(tmp_path, model), search=NO_DEFAULTS,
                            start=start_that_differs(tmp_path),
                            models=one_model(model, build=CONFIG_BUILD, llm_context_window=STUB_WINDOW))
    assert main(["sweep", "run", "--config", str(cfg_path)]) == 0
    arms = sorted(path.name for path in (out(load_config(cfg_path)) / "m" / "check" / "instant").iterdir())
    assert arms == ["start"]
    capsys.readouterr()

    assert main(["sweep", "report", "--config", str(cfg_path)]) == 0
    said = capsys.readouterr().out
    assert "| start |" in said and "no defaults arm ran" in said

    assert main(["sweep", "propose", "--config", str(cfg_path)]) == 1
    assert "check_defaults" in capsys.readouterr().err
    assert not (out(load_config(cfg_path)) / "proposal").exists()

    assert main(["sweep", "starter", "--config", str(cfg_path), "--model", "m", "--dataset", "the tiny set"]) == 1
    assert "check_defaults" in capsys.readouterr().err


def test_without_defaults_a_control_is_still_compared_with_the_start(tmp_path, stub_model, capsys):
    # A control is read against the start whatever check mode runs, so the report says no arm is compared with it,
    # never that nothing is.
    model = stub_model(gold=True)
    cfg_path = write_config(tmp_path, deployment=tiny_deployment(tmp_path, model), search=NO_DEFAULTS,
                            start=start_that_differs(tmp_path), models=one_model(model),
                            control=[{"name": "current", "answers": str(answers_file(tmp_path, gold_for=2))}])
    assert main(["sweep", "run", "--config", str(cfg_path)]) == 0
    capsys.readouterr()
    assert main(["sweep", "report", "--config", str(cfg_path)]) == 0
    said = capsys.readouterr().out
    assert "| control: current |" in said
    assert "no defaults arm ran, so no arm is compared with the start" in said
    assert "nothing here is compared" not in said
    plan = render(load_config(cfg_path))
    assert "no defaults arm runs, so no arm is compared with it" in plan

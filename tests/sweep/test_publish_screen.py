"""`publish_screen`: a search's screen, written into the starters folder as `<build>.screen.json`, read through the
report's own code. Every refusal comes before any evidence is written, set up as the starter's tests set up the same
refusal; the file holds the screen's numbers and nothing the records do not hold."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from mnemiq import profiles
from mnemiq.sweep.config import SweepConfigError, fingerprint, load_config
from mnemiq.sweep.report import kept_values, report, report_repeats
from mnemiq.sweep.run import OUT_LOCK, ROWS, _sole
from mnemiq.sweep.screen_evidence import publish_screen, read_screen_evidence, screen_record
from mnemiq.sweep.starters import publish_starter
from mnemiq.sweep.stats import mcnemar_p_one_sided

from .conftest import CONFIG_BUILD, KEY_ENV, STUB_KEY, finished_search, one_model, out, rewrite
from mnemiq.sweep.run import INVALID
from mnemiq.sweep.arms import screen_arms
from mnemiq.sweep.screen_evidence import _ended
from mnemiq.sweep.starters import EVIDENCE_SUFFIX
from .test_report import sweep_with_rows

BUILD = "model-2.5-awq"   # the build `CONFIG_BUILD` states, as `build_name` names it


def _shipped(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.iterdir())


def test_the_file_is_the_screen_as_the_report_reads_it(tmp_path, monkeypatch, stub_model):
    cfg = finished_search(tmp_path, monkeypatch, stub_model)
    path = publish_screen(cfg, "m", "the tiny set")
    assert path == profiles.starters_folder() / f"{BUILD}.screen.json"
    evidence = read_screen_evidence(BUILD)
    repeats, _ = report_repeats(cfg)
    _, records = report(cfg, "screen", repeats=repeats, controls=False)
    (start,) = [r for r in records if r["arm"] == "start"]
    (arm,) = [r for r in records if r["arm"] != "start"]
    instant = evidence.measured["instant"]
    assert [run.model_dump() for run in instant.start] == [
        {key: run[key] for key in instant.start[0].model_dump()} for run in start["runs"]]
    (shown,) = instant.arms
    assert (shown.change, shown.value, shown.valid) == ("guided_sql", "true", arm["valid"])
    assert [run.model_dump() for run in shown.runs] == [{key: run[key] for key in shown.runs[0].model_dump()}
                                                        for run in arm["runs"]]
    assert [pair.model_dump() for pair in shown.pairs] == [
        {key: pair[key] for key in ("run", "only", "other", "more_wrong", "more_made_up")} for pair in arm["pairs"]]
    assert shown.kept == (True in kept_values(cfg, records)[("m", "instant")].get("guided_sql", []))
    assert instant.start_values["guided_sql"] == "false"
    assert evidence.rule.repeats == repeats and evidence.fingerprint == fingerprint(cfg) and evidence.start == "defaults"
    text = path.read_text()
    assert "http" not in text and str(tmp_path) not in text and STUB_KEY not in text and KEY_ENV not in text


def test_kept_follows_from_the_stored_values(tmp_path, monkeypatch, stub_model):
    cfg = finished_search(tmp_path, monkeypatch, stub_model)
    publish_screen(cfg, "m", "the tiny set")
    evidence = read_screen_evidence(BUILD)
    rule = evidence.rule
    for mode in evidence.measured.values():
        start_valid = all(run.valid for run in mode.start)
        for arm in mode.arms:
            ours = (start_valid and arm.valid and len(arm.pairs) == len(arm.runs) and all(
                pair.only > pair.other and mcnemar_p_one_sided(pair.only, pair.other) < rule.screen_alpha
                and pair.more_wrong <= rule.max_more_wrong and pair.more_made_up <= rule.max_more_made_up
                for pair in arm.pairs))
            assert arm.kept == ours, arm.change


def _not_ended(tmp_path, monkeypatch, stub_model):
    """A finished search made to look as if its screen arm's first run were still running: its rows gone, no invalid
    mark, and the record no longer saying the sweep finished."""
    cfg = finished_search(tmp_path, monkeypatch, stub_model)
    record = out(cfg) / "sweep.json"
    state = json.loads(record.read_text())
    state["finished"] = False
    record.write_text(json.dumps(state))
    (rows,) = [path for path in (out(cfg) / "m" / "screen").rglob(ROWS)
               if path.parent.parent.name != "start" and "run-1" in path.parts]
    rows.unlink()
    return cfg


def _nothing_ran(tmp_path, monkeypatch, stub_model):
    cfg = finished_search(tmp_path, monkeypatch, stub_model)
    return load_config(rewrite(cfg, sweep={"name": "tiny", "out": str(tmp_path / "never-ran")}))


REFUSALS = {
    "a label that could hold a path": (lambda t, m, s: finished_search(t, m, s), {"dataset": "a/b"},
                                       "is not a label"),
    "a model the sweep did not run": (lambda t, m, s: finished_search(t, m, s), {"model": "other"},
                                      "is not one this sweep ran"),
    "no sweep ran in the out folder": (_nothing_ran, {}, "holds no sweep .* before publishing its screen"),
    "a config edited after the run": (lambda t, m, s: load_config(rewrite(finished_search(t, m, s),
                                                                          search={"screen_alpha": 0.2})), {},
                                      "run under another config"),
    "a start other than the defaults": (lambda t, m, s: finished_search(t, m, s, start=True), {},
                                        "started from the engine's defaults"),
    "a strategy with no screen": (lambda t, m, s: finished_search(t, m, s, search={"strategy": "grid"}), {},
                                  "has no screen"),
    "harm bounds that are not 0": (lambda t, m, s: finished_search(t, m, s, propose={"max_more_wrong": 1}), {},
                                   "bounds"),
    "a screen not ended": (_not_ended, {}, "has not ended"),
    "a build not read whole": (lambda t, m, s: finished_search(t, m, s, reports_build=False), {}, "not read"),
    "a server that may not be published": (
        lambda t, m, s: finished_search(t, m, s, server={"owned_by": "customer_acme_prod"}), {}, r"^server "),
}


@pytest.mark.parametrize("why", REFUSALS)
def test_publish_screen_refuses(tmp_path, monkeypatch, stub_model, why):
    make, args, match = REFUSALS[why]
    cfg = make(tmp_path, monkeypatch, stub_model)
    folder = profiles.starters_folder()
    with pytest.raises(SweepConfigError, match=match):
        publish_screen(cfg, args.get("model", "m"), args.get("dataset", "the tiny set"))
    assert _shipped(folder) == []          # not even the publisher's lock


def test_an_unset_key_is_refused(tmp_path, monkeypatch, stub_model):
    cfg = finished_search(tmp_path, monkeypatch, stub_model)
    monkeypatch.delenv(KEY_ENV)
    with pytest.raises(SweepConfigError, match=KEY_ENV):
        publish_screen(cfg, "m", "the tiny set")
    assert _shipped(profiles.starters_folder()) == []


def test_publishing_needs_a_checkout(tmp_path, monkeypatch, stub_model):
    cfg = finished_search(tmp_path, monkeypatch, stub_model)
    monkeypatch.setattr("mnemiq.sweep.screen_evidence.engine_commit", lambda *a, **k: None)
    with pytest.raises(SweepConfigError, match="run it from a checkout"):
        publish_screen(cfg, "m", "the tiny set")
    assert _shipped(profiles.starters_folder()) == []


def test_publishing_on_another_engine_is_refused(tmp_path, monkeypatch, stub_model):
    cfg = finished_search(tmp_path, monkeypatch, stub_model)
    monkeypatch.setattr("mnemiq.sweep.screen_evidence.engine_build",
                        lambda *a, **k: {"commit": "abc1234", "source_sha": "e" * 64})
    with pytest.raises(SweepConfigError, match="publish from a checkout at the sweep's commit"):
        publish_screen(cfg, "m", "the tiny set")
    assert _shipped(profiles.starters_folder()) == []


def test_publishing_holds_the_out_folder_lock(tmp_path, monkeypatch, stub_model):
    cfg = finished_search(tmp_path, monkeypatch, stub_model)
    with _sole(out(cfg) / OUT_LOCK, RuntimeError("held by the test")):
        with pytest.raises(SweepConfigError, match=re.escape(f"{out(cfg)} is in use by a run or a proposal")):
            publish_screen(cfg, "m", "the tiny set")
    assert _shipped(profiles.starters_folder()) == []


def test_a_held_publish_lock_refuses_a_second_publisher(tmp_path, monkeypatch, stub_model):
    cfg = finished_search(tmp_path, monkeypatch, stub_model)
    folder = profiles.starters_folder()
    with _sole(folder / ".publish.lock", RuntimeError("held by another publisher")):
        with pytest.raises(SweepConfigError, match=re.escape(f"{folder} is in use by another publisher")):
            publish_screen(cfg, "m", "the tiny set")
    assert _shipped(folder) == [".publish.lock"]


def _state_with_no_room(cfg, mode: str) -> dict:
    state = json.loads((out(cfg) / "sweep.json").read_text())
    state.setdefault("room", {}).setdefault("m", {})[mode] = {"stopped": "no room"}
    return state


def _screen_records(cfg) -> list[dict]:
    repeats, _ = report_repeats(cfg)
    return report(cfg, "screen", repeats=repeats, controls=False)[1]


def test_an_unmeasured_mode_beside_a_measured_one(tmp_path, monkeypatch, stub_model):
    cfg = finished_search(tmp_path, monkeypatch, stub_model)
    records = _screen_records(cfg)
    thinking = [r | {"mode": "thinking"} for r in records]
    evidence = screen_record(cfg, "m", "the tiny set", state=_state_with_no_room(cfg, "thinking"),
                             records=records + thinking, refused={}, modes=["instant", "thinking"])
    assert evidence.modes_measured == ["instant"] and evidence.unmeasured_modes == {"thinking": "no_room"}


def test_every_mode_unmeasured_is_refused(tmp_path, monkeypatch, stub_model):
    cfg = finished_search(tmp_path, monkeypatch, stub_model)
    with pytest.raises(SweepConfigError, match="no mode"):
        screen_record(cfg, "m", "the tiny set", state=_state_with_no_room(cfg, "instant"),
                      records=_screen_records(cfg), refused={})


def test_a_refused_value_is_recorded_without_its_reason(tmp_path, monkeypatch, stub_model):
    cfg = finished_search(tmp_path, monkeypatch, stub_model)
    state = json.loads((out(cfg) / "sweep.json").read_text())
    evidence = screen_record(cfg, "m", "the tiny set", state=state, records=_screen_records(cfg),
                             refused={"instant": [("instant.judge", True)]})
    instant = evidence.measured["instant"]
    assert [r.model_dump() for r in instant.refused] == [{"change": "instant.judge", "value": "true"}]
    assert instant.start_values["instant.judge"] == "false"


def test_an_unset_start_value_is_written_as_unset(tmp_path, monkeypatch, stub_model):
    cfg = finished_search(tmp_path, monkeypatch, stub_model)
    state = json.loads((out(cfg) / "sweep.json").read_text())
    evidence = screen_record(cfg, "m", "the tiny set", state=state, records=_screen_records(cfg),
                             refused={"instant": [("llm_seed", 1)]})
    assert evidence.measured["instant"].start_values["llm_seed"] == "unset"


def test_publishing_again_replaces_the_file(tmp_path, monkeypatch, stub_model):
    cfg = finished_search(tmp_path, monkeypatch, stub_model)
    first = publish_screen(cfg, "m", "the tiny set").read_text()
    again = publish_screen(cfg, "m", "the tiny set again")
    assert again.read_text() != first and read_screen_evidence(BUILD).dataset.name == "the tiny set again"
    assert _shipped(profiles.starters_folder()) == [".publish.lock", f"{BUILD}.screen.json"]


def test_a_hidden_copy_a_killed_screen_publish_left_is_cleared(tmp_path, monkeypatch, stub_model):
    cfg = finished_search(tmp_path, monkeypatch, stub_model)
    folder = profiles.starters_folder()
    left = folder / f".{BUILD}.screen.json.{'0' * 32}.tmp"
    left.write_text("{}")
    publish_screen(cfg, "m", "the tiny set")
    assert not left.exists()


def test_a_kept_mode_setting_is_kept_in_the_file(tmp_path):
    # a mode setting's change is named with its mode (instant.corrector), as the screen's kept values are keyed
    cfg = sweep_with_rows(tmp_path, arms={"corrector=true": dict(only=4, other=0)},
                          models=one_model(None, build=CONFIG_BUILD))
    state = {"fingerprint": "a" * 64, "engine_build": {"commit": None, "source_sha": "b" * 64},
             "servers": {"m": {"server": "vllm", "server_version": "0.9.0.1", "context_window": 28672}}}
    evidence = screen_record(cfg, "m", "the tiny set", state=state, records=_screen_records(cfg), refused={})
    (arm,) = evidence.measured["instant"].arms
    assert (arm.change, arm.value, arm.kept) == ("instant.corrector", "true", True)
    assert evidence.measured["instant"].start_values == {"instant.corrector": "false"}


def test_a_file_a_starter_points_to_is_not_replaced(tmp_path, monkeypatch, stub_model):
    cfg = finished_search(tmp_path, monkeypatch, stub_model)
    first = publish_screen(cfg, "m", "the tiny set").read_bytes()
    publish_starter(cfg, "m", "the tiny set")
    with pytest.raises(SweepConfigError, match=f"starter '{BUILD}' points to {BUILD}.screen.json"):
        publish_screen(cfg, "m", "the tiny set, again")
    assert (profiles.starters_folder() / f"{BUILD}.screen.json").read_bytes() == first


def test_publish_screen_command_writes_and_prints_the_path(tmp_path, monkeypatch, stub_model, capsys):
    from mnemiq.cli import main

    finished_search(tmp_path, monkeypatch, stub_model)
    capsys.readouterr()   # the search's own run output
    assert main(["sweep", "publish-screen", "--config", str(tmp_path / "sweep.toml"), "--model", "m",
                 "--dataset", "the tiny set"]) == 0
    path = profiles.starters_folder() / f"{BUILD}.screen.json"
    assert capsys.readouterr().out.strip() == str(path) and read_screen_evidence(BUILD).dataset.name == "the tiny set"


def test_publish_screen_command_refuses_with_no_traceback(tmp_path, monkeypatch, stub_model, capsys):
    from mnemiq.cli import main

    finished_search(tmp_path, monkeypatch, stub_model, start=True)
    assert main(["sweep", "publish-screen", "--config", str(tmp_path / "sweep.toml"), "--model", "m",
                 "--dataset", "the tiny set"]) == 1
    said = capsys.readouterr().err
    assert "started from the engine's defaults" in said and "Traceback" not in said
    assert _shipped(profiles.starters_folder()) == []


# --- after the final review ----------------------------------------------------------------------------------------


def test_a_starter_whose_evidence_no_longer_reads_still_blocks_replacing_its_screen(tmp_path, monkeypatch, stub_model):
    cfg = finished_search(tmp_path, monkeypatch, stub_model)
    first = publish_screen(cfg, "m", "the tiny set").read_bytes()
    publish_starter(cfg, "m", "the tiny set")
    starter = profiles.starters_folder() / f"{BUILD}.toml"
    starter.write_text(starter.read_text() + "\n# edited by hand\n")   # its evidence's sha256 no longer matches
    with pytest.raises(SweepConfigError, match=f"starter '{BUILD}' points to {BUILD}.screen.json"):
        publish_screen(cfg, "m", "the tiny set, again")
    assert (profiles.starters_folder() / f"{BUILD}.screen.json").read_bytes() == first


def test_a_starter_evidence_that_cannot_be_parsed_blocks_publishing(tmp_path, monkeypatch, stub_model):
    cfg = finished_search(tmp_path, monkeypatch, stub_model)
    folder = profiles.starters_folder()
    (folder / "other-build.toml").write_text("")
    (folder / f"other-build{EVIDENCE_SUFFIX}").write_text("{ not json")
    with pytest.raises(SweepConfigError, match="cannot tell whether the starter 'other-build' points to"):
        publish_screen(cfg, "m", "the tiny set")
    assert not (folder / f"{BUILD}.screen.json").exists()


def test_a_screen_whose_runs_are_not_decided_is_refused(tmp_path, monkeypatch, stub_model):
    cfg = finished_search(tmp_path, monkeypatch, stub_model, until="screen")
    monkeypatch.setattr("mnemiq.sweep.screen_evidence.report_repeats", lambda cfg: (1, "not decided"))
    with pytest.raises(SweepConfigError, match="has not decided how many runs each arm owes"):
        publish_screen(cfg, "m", "the tiny set")
    assert _shipped(profiles.starters_folder()) == []


def test_a_screen_that_has_ended_publishes_before_the_later_rounds(tmp_path, monkeypatch, stub_model):
    cfg = finished_search(tmp_path, monkeypatch, stub_model, until="screen")
    assert not json.loads((out(cfg) / "sweep.json").read_text()).get("finished")
    publish_screen(cfg, "m", "the tiny set")
    assert [arm.change for arm in read_screen_evidence(BUILD).measured["instant"].arms] == ["guided_sql"]


def test_a_run_marked_invalid_counts_as_ended(tmp_path, monkeypatch, stub_model):
    cfg = finished_search(tmp_path, monkeypatch, stub_model, until="screen")
    (rows,) = [path for path in (out(cfg) / "m" / "screen").rglob(ROWS)
               if path.parent.parent.name != "start" and "run-1" in path.parts]
    rows.unlink()
    (rows.parent / INVALID).write_text(json.dumps({"why": "the test"}))
    publish_screen(cfg, "m", "the tiny set")
    (arm,) = read_screen_evidence(BUILD).measured["instant"].arms
    assert arm.valid is False


def test_a_mode_with_no_room_does_not_hold_the_screen_open(tmp_path, monkeypatch, stub_model):
    cfg = finished_search(tmp_path, monkeypatch, stub_model, until="screen")
    (rows,) = [path for path in (out(cfg) / "m" / "screen").rglob(ROWS)
               if path.parent.parent.name != "start" and "run-1" in path.parts]
    rows.unlink()   # would hold instant's screen open, but instant ran out of room
    state = _state_with_no_room(cfg, "instant")
    state["finished"] = False
    planned = {"instant": [arm for arm in screen_arms(cfg) if arm.mode == "instant"]}
    assert _ended(cfg, "m", state, 1, planned) == []
    assert _ended(cfg, "m", {k: v for k, v in state.items() if k != "room"}, 1, planned) == ["instant"]


def test_publishing_never_builds_a_grid(tmp_path, monkeypatch, stub_model):
    cfg = finished_search(tmp_path, monkeypatch, stub_model)
    monkeypatch.setattr("mnemiq.sweep.plan.grid_arms", lambda *a, **k: pytest.fail("publishing built a grid"))
    publish_screen(cfg, "m", "the tiny set")

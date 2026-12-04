"""`plan`: what a sweep will run and cost, and the gain it could show, said before anything runs."""

from __future__ import annotations

import pytest

from mnemiq.sweep.config import load_config
from mnemiq.sweep.plan import LOAD_WAIT_S, estimate, render

from .conftest import KEY_ENV, UNREACHABLE, live_postgres_env, tiny_dataset, tiny_files, write_config


def test_the_plan_says_when_a_set_is_too_small_to_search(tmp_path):
    cfg = load_config(write_config(tmp_path, dataset=tiny_dataset(tmp_path, cases=15, answerable=11), arms_in_screen=10))
    assert "check mode" in render(cfg)


def test_the_plan_shows_the_gain_the_room_and_the_copies(tmp_path):
    cfg = load_config(write_config(tmp_path, dataset=tiny_dataset(tmp_path, cases=26, answerable=17), arms_in_screen=10))
    text = render(cfg)
    assert "9 more right" in text and "at most 12" in text and "store copy" in text


def test_the_plan_flags_a_live_source(tmp_path):
    cfg = load_config(write_config(tmp_path, deployment=live_postgres_env(tmp_path)))
    assert "source not pinned" in render(cfg)


def test_the_cost_counts_each_round(tmp_path):
    # 26 cases, 17 answerable: 5 + 2 held out, 19 to tune on. The screen is the start and 2 arms; the start runs twice
    # either way, since that is how a sweep learns whether runs repeat.
    cfg = load_config(write_config(tmp_path, dataset=tiny_dataset(tmp_path, cases=26, answerable=17), arms_in_screen=2,
                                   search={"seconds_per_question": 36.0}, machine={"parallel": 2}))
    est = estimate(cfg)
    screen_one, screen_two = (2 + 2) * 19, 3 * 2 * 19
    timing = 2 * 19  # the start and one finalist, once each, alone
    confirm_one = 2 * 7  # the assembled profile and the start, on the held-out part
    assert est.case_runs == {1: screen_one + timing + confirm_one, 2: screen_two + timing + 2 * confirm_one}
    # The timing round first waits, at most LOAD_WAIT_S, for the machine's load to fall.
    assert est.hours == {1: pytest.approx(((screen_one + confirm_one) / 2 + timing) * 36 / 3600 + LOAD_WAIT_S / 3600),
                         2: pytest.approx(((screen_two + 2 * confirm_one) / 2 + timing) * 36 / 3600
                                          + LOAD_WAIT_S / 3600)}
    assert "waiting up to 5 minutes" in render(cfg)


def test_dollars_wait_for_measured_tokens(tmp_path):
    cfg = load_config(write_config(
        tmp_path, dataset=tiny_dataset(tmp_path, cases=26, answerable=17), arms_in_screen=2,
        models={"m": {"llm_model": "stub-model", "llm_base_url": UNREACHABLE, "api_key_env": KEY_ENV,
                      "price_in_per_mtok": 2.0, "price_out_per_mtok": 8.0}}))
    assert estimate(cfg).dollars is None and "unknown until the first questions run" in render(cfg)
    est = estimate(cfg, tokens={"m": (1000.0, 100.0)})
    per_case = (1000 * 2.0 + 100 * 8.0) / 1_000_000
    assert est.dollars == {runs: pytest.approx(count * per_case) for runs, count in est.case_runs.items()}


def test_a_value_the_engine_refuses_is_never_kept_for_the_grid(tmp_path):
    space = {"writer_rules": ["none"], "instant": {"min_agreement": [0.6]}}  # instant has one candidate
    est = estimate(load_config(write_config(tmp_path, space=space)))
    assert [arm.label for arm, _ in est.refused] == ["instant.min_agreement=0.6"]
    assert est.arms["grid"] == 0 and est.compared == {("m", "instant"): 1}
    # with no screen, each combination is put to the engine on its own
    grid = estimate(load_config(write_config(tmp_path, space=space, search={"strategy": "grid"})))
    assert [arm.label for arm in grid.rounds[("m", "instant")]["grid"]] == ["start", "writer_rules=none"]
    assert len(grid.refused) == 2


def test_when_the_engine_refuses_the_start_nothing_runs(tmp_path, monkeypatch):
    cfg = load_config(write_config(tmp_path, arms_in_screen=2))
    monkeypatch.delenv(KEY_ENV)
    est = estimate(cfg)
    assert est.case_runs == {1: 0, 2: 0} and [arm.label for arm, _ in est.refused] == ["start"]
    assert "nothing runs" in render(cfg) and KEY_ENV in render(cfg)


def test_the_plan_says_why_nothing_is_compared_with_the_start(tmp_path, monkeypatch):
    def why(cfg) -> str:
        (line,) = [line for line in render(cfg).splitlines() if "nothing is compared" in line]
        return line

    assert why(load_config(write_config(tmp_path))).endswith("the space has no value to try")
    one_refused = load_config(write_config(tmp_path, space={"instant": {"min_agreement": [0.6]}}))
    assert "the engine refuses every arm" in why(one_refused)
    two_modes = load_config(write_config(tmp_path, modes=["instant", "thinking"],
                                         space={"instant": {"min_agreement": [0.6]}}))
    assert [line.strip() for line in render(two_modes).splitlines() if "nothing is compared" in line] == [
        "m, instant: nothing is compared with the start: the engine refuses every arm (see skipped)",
        "m, thinking: nothing is compared with the start: the space has no value to try"]
    cfg = load_config(write_config(tmp_path, arms_in_screen=2))
    monkeypatch.delenv(KEY_ENV)
    assert "the engine refuses the start" in why(cfg) and "no value to try" not in render(cfg)


def test_check_mode_has_no_timing_and_no_confirm_round(tmp_path):
    # A start profile that changes a setting gives the defaults arm changes, which a search would time and confirm.
    start = tmp_path / "start.toml"
    start.write_text('default = "tuned"\n[profiles.tuned]\nretrieval_k = 12\n')
    cfg = load_config(write_config(tmp_path, start={"profile_file": str(start)}, search={"strategy": "check"}))
    est = estimate(cfg)
    assert est.arms == {"check": 2}
    assert est.case_runs == {1: (2 + 1) * 8, 2: 2 * 2 * 8}  # every question; the start twice in the first round
    rounds = [line.strip() for line in render(cfg).splitlines()]  # the store's path holds this test's name
    assert not [line for line in rounds if line.startswith(("timing:", "confirm,"))]


def test_the_plan_says_why_a_mode_compares_nothing_when_another_does(tmp_path):
    cfg = load_config(write_config(tmp_path, modes=["instant", "thinking"], space={"thinking": {"corrector": [False]}}))
    lines = [line.strip() for line in render(cfg).splitlines()]
    assert "m, instant: nothing is compared with the start: the space has no value to try" in lines
    assert [line for line in lines if line.startswith("m, thinking: ")]


def test_the_plan_warns_when_a_judge_that_stops_answering_would_never_stop_an_arm(tmp_path):
    d = tiny_files(tmp_path)
    d.env.write_text(d.env.read_text() + "MNEMIQ_VERIFY_FAIL_CLOSED='0'\n")

    def warned(folder=tmp_path, **sections) -> list[str]:
        return [line for line in render(load_config(write_config(folder, **sections))).splitlines()
                if "fails open" in line]

    (line,) = warned(deployment=d, modes=["thinking"])   # thinking calls the judge
    assert "MNEMIQ_VERIFY_FAIL_CLOSED" in line and "never stops an arm" in line and "not valid" in line
    assert not warned(deployment=d, modes=["instant"])   # instant never calls it
    closed = tmp_path / "closed"
    closed.mkdir()
    assert not warned(closed, modes=["thinking"])        # the engine's default fails closed


def _priced_model(**judge) -> dict:
    return {"llm_model": "stub-model", "llm_base_url": UNREACHABLE, "api_key_env": KEY_ENV,
            "price_in_per_mtok": 2.0, "price_out_per_mtok": 8.0, **judge}


def test_a_judge_on_another_endpoint_leaves_dollars_unknown_where_a_mode_calls_it(tmp_path):
    # Measured tokens cannot be split between the writer and the judge, so the judge's would be priced as the writer's.
    tokens = {"m": (1000.0, 100.0)}
    elsewhere = _priced_model(verify_base_url="http://127.0.0.1:9/judge/v1", verify_api_key_env=KEY_ENV)
    for sections in ({"models": {"m": elsewhere}, "modes": ["thinking"]},
                     {"models": {"m": _priced_model()}, "judge": {"verify_model": "a-judge-model"}, "modes": ["deep"]},
                     {"models": {"m": elsewhere}, "modes": ["instant"], "space": {"instant": {"verify": ["full"]}}}):
        cfg = load_config(write_config(tmp_path, search={"budget_dollars": 5.0}, **sections))
        assert estimate(cfg, tokens=tokens).dollars is None, sections
        lines = render(cfg, tokens=tokens).splitlines()
        assert any("dollars: unknown" in line and "the judge's price is not known" in line for line in lines)
        budget = next(line for line in lines if line.strip().startswith("budget:"))
        assert "the judge's price is not known" in budget and "fits" not in budget


def test_a_mode_that_never_calls_the_judge_is_priced(tmp_path):
    tokens = {"m": (1000.0, 100.0)}
    elsewhere = _priced_model(verify_base_url="http://127.0.0.1:9/judge/v1", verify_api_key_env=KEY_ENV)
    est = estimate(load_config(write_config(tmp_path, models={"m": elsewhere}, modes=["instant"])), tokens=tokens)
    per_case = (1000 * 2.0 + 100 * 8.0) / 1_000_000
    assert est.dollars == {runs: pytest.approx(count * per_case) for runs, count in est.case_runs.items()}


def test_the_space_can_try_an_empty_result_again(tmp_path):
    cfg = load_config(write_config(tmp_path, modes=["instant"],
                                   space={"instant": {"empty_retries": [1], "retry_answered_empties": [True]}}))
    text = render(cfg)
    assert "instant.empty_retries=1" in text, text


# --- a wide space's grid is counted, never built ----------------------------------------------------------------

# Nine settings with one value each beside the start: 2**9 - 1 - 9 = 502 grid combinations, past the limit.
WIDE = {"assertive_sql": [True], "guided_sql": [True], "verify_grounding": [True], "verify_sanity": [False],
        "writer_rules": ["none"], "prompt_layout": ["question_last"], "writer_reasoning": ["before_sql"],
        "writer_temperature": [0.0], "llm_seed": [1]}


def test_a_wide_spaces_grid_is_counted_not_built(tmp_path, monkeypatch):
    from mnemiq.sweep import plan

    cfg = load_config(write_config(tmp_path, space=WIDE))
    monkeypatch.setattr(plan, "grid_arms", lambda *a, **k: pytest.fail("the worst-case grid was built"))
    est = estimate(cfg)
    assert est.rounds[("m", "instant")]["grid"] == [] and est.unbuilt_grid == {("m", "instant"): 502}
    assert len(est.rounds[("m", "instant")]["screen"]) == 10   # the start and the nine values, each checked


def test_the_plan_says_the_grid_is_left_out_of_its_hours(tmp_path):
    cfg = load_config(write_config(tmp_path, space=WIDE, search={"seconds_per_question": 10.0}))
    said = render(cfg)
    assert "grid: up to 502 arms if the screen kept every value it tries" in said
    assert f"more than the {256} the plan builds and checks" in said and "leave the grid out" in said


def test_the_grid_is_counted_as_grid_arms_would_build_it(tmp_path):
    from collections import Counter

    from mnemiq.sweep.arms import grid_arms, grid_counts, screen_arms
    from mnemiq.sweep.plan import _tried

    # Defaults: retrieval_k 24, assertive_sql false, card_style cards, so every value here is a change.
    space = {"retrieval_k": [16, 36], "assertive_sql": [True], "card_style": ["ddl", "bare"]}
    cfg = load_config(write_config(tmp_path, space=space))
    # The start's own value and a repeat, as a kept list can hold them: neither is a change.
    kept = {("m", "instant"): _tried([arm for arm in screen_arms(cfg) if arm.changes]) | {"retrieval_k": [16, 24, 36, 16]}}
    built = Counter(arm.round for arm in grid_arms(cfg, kept))
    assert grid_counts(cfg, kept) == dict(built) == {"screen": 5, "grid": 3 * 2 * 3 - 1 - 5}


def test_a_small_spaces_grid_is_still_built_and_checked(tmp_path):
    cfg = load_config(write_config(tmp_path, space={"retrieval_k": [16, 36], "assertive_sql": [True]}))
    est = estimate(cfg)
    assert len(est.rounds[("m", "instant")]["grid"]) == 2 and est.unbuilt_grid == {}


def test_a_grid_strategy_past_the_limit_is_refused(tmp_path):
    from mnemiq.sweep.config import SweepConfigError

    cfg = load_config(write_config(tmp_path, space=WIDE, search={"strategy": "grid"}))
    with pytest.raises(SweepConfigError, match="511 combinations"):   # the grid strategy runs the single changes too
        estimate(cfg)


def test_a_run_starts_without_building_the_worst_case_grid(tmp_path, monkeypatch, stub_model):
    from mnemiq.sweep import plan
    from mnemiq.sweep.run import run

    cfg = load_config(write_config(tmp_path, model=stub_model(gold=True), space=WIDE))
    monkeypatch.setattr(plan, "grid_arms", lambda *a, **k: pytest.fail("the worst-case grid was built"))
    run(cfg, smoke=1)   # the first round's arms on one question: startup plans every round


def test_the_doc_states_the_grid_limit():
    from pathlib import Path

    from mnemiq.sweep.arms import GRID_LIMIT

    text = (Path(__file__).resolve().parents[2] / "docs" / "sweeps.md").read_text()
    rounds = text[text.index("## The rounds"):text.index("## What a sweep can show")]
    assert f"more than {GRID_LIMIT} combinations" in rounds and f"more than {GRID_LIMIT}," in rounds

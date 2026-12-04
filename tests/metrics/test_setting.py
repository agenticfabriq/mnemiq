"""`metric_step` is off in every mode unless a profile turns it on, and it reaches the agent a mode builds."""

from __future__ import annotations

from mnemiq.agent.modes import MODES, build_agent, modes_for
from mnemiq.config import Settings

BASE = {"llm_base_url": "http://127.0.0.1:9/v1", "llm_api_key": "k", "llm_model": "m"}


def _agent(mode):
    return build_agent(mode, generator=None, synthesizer=None, adapter=None, cache=None, corrector=None, values=None,
                       selector=None)


def test_it_is_off_in_every_mode():
    assert not any(mode.metric_step for mode in MODES.values())
    assert not any(_agent(mode).metric_step_on for mode in modes_for(Settings(**BASE)).values())


def test_a_profile_turns_it_on_in_its_mode_only():
    modes = modes_for(Settings(**BASE, mode_settings={"thinking": {"metric_step": True}}))
    assert {name: _agent(mode).metric_step_on for name, mode in modes.items()} == {
        "instant": False, "thinking": True, "deep": False}


def test_a_sweep_space_refuses_the_metric_steps_endpoint(tmp_path):
    # Where the step is served is the deployment's, as the judge's is: never a value a sweep tries. The sweep's own
    # model entries name no metric endpoint, so its arms run the step on the writer's.
    import pytest

    from mnemiq.sweep.config import load_config
    from tests.sweep.conftest import write_config

    for name in ("metric_model", "metric_base_url"):
        with pytest.raises(Exception, match="where a model is served"):
            load_config(write_config(tmp_path, space={name: ["x"]}))

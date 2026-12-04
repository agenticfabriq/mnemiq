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

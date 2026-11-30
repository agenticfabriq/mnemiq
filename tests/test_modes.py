import dataclasses

import pytest

from mnemiq.agent.loop import Agent
from mnemiq.agent.modes import DEFAULT_MODE, MODES, build_agent


def test_registry_has_exactly_the_three_modes():
    assert sorted(MODES) == ["deep", "instant", "thinking"]
    assert DEFAULT_MODE == "thinking"
    assert all(name == m.name for name, m in MODES.items())


def test_thinking_is_todays_product_bundle():
    # These are build_runtime's pre-plan-18 knob values; `thinking` now ALSO carries the
    # sanity verify net (verifier-productionization) -- a deliberate, documented safety add.
    m = MODES["thinking"]
    assert (m.candidates, m.corrector, m.judge, m.min_agreement) == (1, True, False, None)
    assert (m.budget_s, m.max_attempts) == (120.0, 3)


def test_instant_strips_the_repair_machinery():
    m = MODES["instant"]
    assert (m.candidates, m.corrector, m.judge, m.min_agreement) == (1, False, False, None)
    assert (m.budget_s, m.max_attempts) == (30.0, 1)


def test_deep_is_the_parked_multi_candidate_machinery():
    m = MODES["deep"]
    assert (m.candidates, m.corrector, m.judge, m.min_agreement) == (5, True, True, 0.6)
    assert (m.budget_s, m.max_attempts) == (300.0, 3)


def test_mode_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        MODES["instant"].candidates = 9


def test_build_agent_wires_knobs_per_mode():
    gen, syn, ad, cache, corr, vals, sel = (object() for _ in range(7))

    deep = build_agent(MODES["deep"], generator=gen, synthesizer=syn, adapter=ad,
                       cache=cache, corrector=corr, values=vals, selector=sel)
    assert isinstance(deep, Agent)
    assert deep.candidates == 5 and deep.corrector is corr and deep.selector is sel
    assert deep.min_agreement == 0.6
    assert (deep.budget.wall_clock_s, deep.budget.max_attempts) == (300.0, 3)

    instant = build_agent(MODES["instant"], generator=gen, synthesizer=syn, adapter=ad,
                          cache=cache, corrector=corr, values=vals, selector=sel)
    assert instant.corrector is None and instant.selector is None
    assert instant.budget.max_attempts == 1
    assert instant.values is vals  # value grounding stays wired in EVERY mode


def test_modes_carry_verify_levels():
    # Sanity (the free deterministic net) everywhere. The LLM judge in `thinking` and `deep`
    # but NOT `instant`, whose contract is "cheapest, no retries" -- a mode that buys an LLM
    # call per answer is not that mode any more. `thinking` is the default, so a fresh install
    # is judged; the measured trade is in the table's own comment.
    assert MODES["instant"].verify == "sanity"
    assert MODES["thinking"].verify == "full"
    assert MODES["deep"].verify == "full"


def test_build_agent_wires_verifier():
    sentinel = object()
    agent = build_agent(
        MODES["deep"], generator=None, synthesizer=None, adapter=None,
        cache=None, corrector=None, values=None, selector=None, verifier=sentinel,
    )
    assert agent.verifier is sentinel


def test_build_agent_verifier_defaults_none():
    agent = build_agent(
        MODES["instant"], generator=None, synthesizer=None, adapter=None,
        cache=None, corrector=None, values=None, selector=None,
    )
    assert agent.verifier is None


def test_no_mode_gives_repair_hints():
    assert {m.repair_hints for m in MODES.values()} == {False}


def test_an_agent_with_several_candidates_refuses_repair_hints_however_it_is_built():
    """`modes_for` refuses the setting on deep, and so does the agent itself: built through `build_agent` from a
    replaced mode, or directly, a multi-candidate agent would leave the hints off on its vote path and score a profile
    that sets them as "no effect"."""
    gen, syn, ad, cache, corr, vals, sel = (object() for _ in range(7))
    with pytest.raises(ValueError, match="repair_hints"):
        build_agent(dataclasses.replace(MODES["deep"], repair_hints=True), generator=gen, synthesizer=syn,
                    adapter=ad, cache=cache, corrector=corr, values=vals, selector=sel)
    with pytest.raises(ValueError, match="repair_hints"):
        Agent(generator=gen, synthesizer=syn, adapter=ad, cache=cache, candidates=5, repair_hints=True)
    assert Agent(generator=gen, synthesizer=syn, adapter=ad, cache=cache, candidates=1, repair_hints=True).repair_hints


def test_no_mode_changes_what_a_short_vote_does():
    assert {m.short_vote for m in MODES.values()} == {"decline"}


def test_the_agent_receives_its_modes_short_vote():
    gen, syn, ad, cache, corr, vals, sel = (object() for _ in range(7))
    for value in ("decline", "fallback", "reask"):
        agent = build_agent(dataclasses.replace(MODES["deep"], short_vote=value), generator=gen, synthesizer=syn,
                            adapter=ad, cache=cache, corrector=corr, values=vals, selector=sel)
        assert agent.short_vote == value


def test_an_agent_with_one_candidate_refuses_a_short_vote_setting_however_it_is_built():
    """`modes_for` refuses it on a one-candidate mode, and so does the agent: with no vote nothing can come up short,
    so a profile setting it would score as "no effect"."""
    gen, syn, ad, cache = (object() for _ in range(4))
    with pytest.raises(ValueError, match="short_vote"):
        Agent(generator=gen, synthesizer=syn, adapter=ad, cache=cache, candidates=1, short_vote="fallback")
    with pytest.raises(ValueError, match="short_vote"):
        Agent(generator=gen, synthesizer=syn, adapter=ad, cache=cache, candidates=5, short_vote="retry")
    assert Agent(generator=gen, synthesizer=syn, adapter=ad, cache=cache, candidates=1).short_vote == "decline"

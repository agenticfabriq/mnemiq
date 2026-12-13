"""The answer-more example profile loads as written and runs the values that were measured, and no others.

Its counts are labelled on the file, so a value added, dropped or moved to another mode would leave the label describing
a profile nobody runs. The example offers it beside a default that names the 32B starter; the answer-more profile names
no parent, as it was measured over the deployment's own settings.
"""
from __future__ import annotations

import pathlib

from mnemiq.agent.modes import modes_for
from mnemiq.config import Settings
from mnemiq.profiles import PROFILE_SETTINGS, load_profiles

EXAMPLE = pathlib.Path(__file__).resolve().parents[1] / "examples" / "profiles" / "qwen32b-answer-more.toml"


def _profiles():
    settings = Settings(acme_data_dir=None, llm_base_url="http://localhost:8000/v1", llm_api_key="local-key",
                        llm_model="qwen2.5-coder-32b", profiles_path=str(EXAMPLE))
    return settings, *load_profiles(settings)


def test_the_example_loads_with_the_starter_as_its_default():
    _settings, profiles, default = _profiles()
    assert default == "qwen32b"
    assert sorted(profiles) == ["answer-more", "qwen32b"]
    assert profiles["answer-more"].roles == frozenset({"*"})


def test_answer_more_runs_the_measured_values_over_the_deployments_own():
    base, profiles, _default = _profiles()
    measured = profiles["answer-more"].settings
    assert (measured.prompt_layout, measured.retrieval_k, measured.verify_threshold, measured.writer_reasoning) == (
        "question_last", 36, 0.7, "before_sql")
    assert {f for f in PROFILE_SETTINGS if getattr(measured, f) != getattr(base, f)} == {
        "prompt_layout", "retrieval_k", "verify_threshold", "writer_reasoning"}
    instant, base_instant = modes_for(measured)["instant"], modes_for(base)["instant"]
    assert (instant.max_attempts, instant.candidates) == (3, 5)
    # Nothing else moved: every other instant value, and every thinking and deep value, is the deployment's.
    changed = {k for k, v in vars(instant).items() if vars(base_instant)[k] != v}
    assert changed == {"max_attempts", "candidates"}
    for mode in ("thinking", "deep"):
        assert vars(modes_for(measured)[mode]) == vars(modes_for(base)[mode])

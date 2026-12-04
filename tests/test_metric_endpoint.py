"""The metric step may run on its own endpoint and model, as the verifier's judge may: unset, it runs on the chat model;
set, on a client of its own whose usage is counted, and a profile that moves it brings its own key."""

from __future__ import annotations

import pytest

from mnemiq.config import Settings
from mnemiq.profiles import ProfileFileError, load_profiles

CHAT = {"llm_base_url": "http://127.0.0.1:9/v1", "llm_api_key": "chat-key", "llm_model": "writer-model"}


def test_the_endpoint_defaults_to_chat():
    assert Settings(**CHAT).metric_endpoint() == ("http://127.0.0.1:9/v1", "chat-key")
    moved = Settings(**CHAT, metric_base_url="http://127.0.0.1:8/v1", metric_api_key="step-key")
    assert moved.metric_endpoint() == ("http://127.0.0.1:8/v1", "step-key")


def test_a_remote_metric_url_is_checked_like_the_verifier_url():
    offenders = Settings(**CHAT, local_only=True, metric_base_url="https://models.example.com/v1").local_only_offenders()
    assert any(offender.startswith("metric_base_url=") for offender in offenders)
    with pytest.raises(Exception, match="metric_base_url"):
        Settings(**CHAT, local_only=True, metric_base_url="https://models.example.com/v1").assert_local_only()


def _profile(tmp_path, monkeypatch, extra: str):
    monkeypatch.setenv("TEST_STEP_KEY", "step-key")
    path = tmp_path / "profiles.toml"
    path.write_text(f'default = "p"\n\n[profiles.p]\nllm_model = "writer-model"\n{extra}\n'
                    '[profiles.p.instant]\nmetric_step = true\n')
    return Settings(**CHAT, profiles_path=str(path))


def test_a_profile_moving_the_endpoint_without_a_key_of_its_own_is_refused(tmp_path, monkeypatch):
    with pytest.raises(ProfileFileError, match="metric_api_key_env"):
        load_profiles(_profile(tmp_path, monkeypatch, 'metric_base_url = "http://127.0.0.1:8/v1"\n'))


def test_a_profile_moving_the_endpoint_with_its_key_resolves(tmp_path, monkeypatch):
    settings = _profile(tmp_path, monkeypatch, 'metric_base_url = "http://127.0.0.1:8/v1"\nmetric_model = "json-model"\n'
                                               'metric_api_key_env = "TEST_STEP_KEY"\n')
    profiles, _ = load_profiles(settings)
    (profile,) = profiles.values()
    assert profile.settings.metric_endpoint() == ("http://127.0.0.1:8/v1", "step-key")
    assert profile.settings.metric_model == "json-model"


def test_the_step_gets_its_own_client_where_its_model_is_set(tmp_path, monkeypatch):
    from mnemiq.metrics.step import LLMMetricStep
    from mnemiq.runtime import _build_metric_step

    shared = object()
    assert _build_metric_step(Settings(**CHAT), client=shared)._client is shared
    own = _build_metric_step(Settings(**CHAT, metric_model="json-model"), client=shared)
    assert isinstance(own, LLMMetricStep) and own._client is not shared
    assert own._client._model == "json-model"

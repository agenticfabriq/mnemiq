"""LLMClient construction. `complete()`'s behaviour (token params, reasoning budget, retries)
has no dedicated suite yet -- these tests cover only what fix round 1 item 6b touched: whether
the underlying OpenAI client is built to follow redirects."""

from mnemiq.config import Settings


def _captured_openai_kwargs(monkeypatch, settings) -> dict:
    from mnemiq.llm import client as mod

    captured: dict = {}

    def fake_openai(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(mod, "OpenAI", fake_openai)
    mod.LLMClient(settings)
    return captured


def test_llm_client_disables_redirects_when_local_only(monkeypatch):
    # Same gap as LLMEmbedder (see test_embeddings.py): the OpenAI SDK's own _DefaultHttpxClient
    # sets follow_redirects=True, so a compliant local endpoint that later 302s to a public host
    # would be followed there silently -- boot's assert_local_only checks the CONFIGURED
    # base_url once, not where a live response's Location header points on every later call.
    settings = Settings(llm_base_url="http://127.0.0.1:8000/v1", llm_api_key="k", local_only=True)
    kwargs = _captured_openai_kwargs(monkeypatch, settings)
    http_client = kwargs.get("http_client")
    assert http_client is not None
    assert http_client.follow_redirects is False


def test_llm_client_keeps_default_redirects_when_not_local_only(monkeypatch):
    # local_only defaults False: a hosted deployment keeps the provider client's own defaults, redirects followed. It is
    # handed the provider client's own default class (`DefaultHttpxClient`) rather than none, so each request, a
    # redirect hop included, is read against a call's deadline (`_held_request`, M533). Same environment
    # leak as test_the_check_is_off_unless_asked_for (tests/test_local_only.py) applies here too:
    # `Settings(...)` with no explicit `local_only=` still reads a real MNEMIQ_LOCAL_ONLY from
    # the environment, so this failed under `MNEMIQ_LOCAL_ONLY=1 pytest` until this delenv was
    # added -- caught by the review gate on the round that introduced this test.
    monkeypatch.delenv("MNEMIQ_LOCAL_ONLY", raising=False)
    settings = Settings(llm_base_url="http://127.0.0.1:8000/v1", llm_api_key="k")
    kwargs = _captured_openai_kwargs(monkeypatch, settings)
    from openai import DefaultHttpxClient

    from mnemiq.llm.client import _held_request

    client = kwargs.get("http_client")
    assert isinstance(client, DefaultHttpxClient) and client.follow_redirects is True
    assert client.event_hooks["request"] == [_held_request]

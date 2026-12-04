"""The metric step: one structured call that either picks offered metrics and fills their slots, or says none fits.
A reply that cannot be read, or a model that does not answer, is an outcome too, never an exception: the question then
takes the writer path."""

from __future__ import annotations

import json

from mnemiq.llm.client import ModelUnavailable
from mnemiq.metrics.offer import build_offer
from mnemiq.metrics.request import MetricRequest, StepReply
from mnemiq.metrics.step import METRIC_STEP_PROMPT, FakeMetricStep, LLMMetricStep, StepOutcome
from tests.metrics.conftest import EVERYONE, Values, packet, snapshot


def _offer():
    s = snapshot()
    return build_offer(packet(s), s, EVERYONE, Values())


class _Client:
    def __init__(self, reply: str | Exception):
        self.reply, self.calls = reply, []

    def complete(self, system, user, max_tokens=512, extra_body=None, temperature=None):
        self.calls.append({"system": system, "user": user, "extra_body": extra_body, "temperature": temperature})
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def _proposed(reply) -> tuple[StepOutcome, _Client]:
    client = _Client(reply)
    return LLMMetricStep(client).propose("defect rate by station?", _offer()), client


def test_a_none_reply_is_none_fits():
    outcome, _ = _proposed(json.dumps({"answer": "none"}))
    assert outcome == StepOutcome(request=None, reason="none_fits")


def test_a_malformed_reply_is_malformed():
    for reply in ("not json", json.dumps({"answer": "metric"}), json.dumps({"answer": "maybe"})):
        outcome, _ = _proposed(reply)
        assert outcome == StepOutcome(request=None, reason="malformed"), reply


def test_a_model_that_does_not_answer_is_model_unavailable():
    outcome, _ = _proposed(ModelUnavailable("down"))
    assert outcome == StepOutcome(request=None, reason="model_unavailable")


def test_a_metric_reply_is_its_request():
    request = {"metrics": ["defect_rate"], "by": [{"dimension": "station"}]}
    outcome, _ = _proposed(json.dumps({"answer": "metric", "request": request}))
    assert outcome == StepOutcome(request=MetricRequest(**request), reason=None)


def test_the_offer_reaches_the_prompt():
    _, client = _proposed(json.dumps({"answer": "none"}))
    (call,) = client.calls
    user = call["user"]
    for expected in ("defect rate by station?", "defect_rate", "불량률", "reject rate", "%", "inspected_on", "station",
                     "batch_code", "검사대3"):
        assert expected in user, expected
    assert call["system"] == METRIC_STEP_PROMPT


def test_the_call_asks_for_the_reply_schema_at_temperature_zero():
    _, client = _proposed(json.dumps({"answer": "none"}))
    (call,) = client.calls
    assert call["extra_body"] == {"response_format": {"type": "json_schema", "json_schema": {
        "name": "metric_request", "schema": StepReply.model_json_schema()}}}
    assert call["temperature"] == 0


def test_the_fake_replays_its_replies():
    fake = FakeMetricStep([json.dumps({"answer": "none"})])
    assert fake.propose("q", _offer()).reason == "none_fits" and fake.questions == ["q"]


def test_the_prompt_says_when_to_decline():
    for rule in ("a dimension the offer does not list", "a period other than", "a date the question does not state"):
        assert rule in METRIC_STEP_PROMPT, rule

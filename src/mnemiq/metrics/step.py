"""The metric step: one structured model call that picks offered metrics and fills their slots, or says none fits.

It writes no SQL. Its reply is held to `StepReply`'s schema (the server's structured output where it has one), read,
and either becomes a request for `check_request` or an outcome with a reason: none fits, malformed, or the model did
not answer. None of them raises: each sends the question to the writer path, which answers as it does today.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from pydantic import ValidationError

from mnemiq.generate.prompts import NAME_LIMIT, sanitize
from mnemiq.llm.client import ModelUnavailable
from mnemiq.metrics.offer import Offer
from mnemiq.metrics.request import MetricRequest, StepReply

STEP_MAX_TOKENS = 1024
# Values shown per dimension. The check accepts any value the engine holds; the prompt shows the first of them.
VALUES_SHOWN = 50
DESCRIPTION_LIMIT = 300

METRIC_STEP_PROMPT = """You decide whether governed metrics answer a question, and if they do, which slots the answer needs.
You are given the question and the metrics this person may use, each with its dimensions. Answer with JSON only, in the
schema you are given.

Answer {"answer": "none"} when no offered metric answers the question as it is asked: when it asks for rows, a list or
the details of one thing rather than a measure; when it needs a metric that is not offered; when it breaks down or
filters by a dimension the offer does not list for that metric; when it names a period other than the ones below (the
last 30 days, a quarter, a fiscal year); when a dated range needs a date the question does not state (you are not told
today's date); or when you are not sure. Answering the metric's total for a question that asked for a breakdown is
wrong.

Otherwise answer {"answer": "metric", "request": {...}}, where the request holds:
- "metrics": the ids of the offered metrics the question asks for.
- "window", only when the question names a period, on the metric's time column: {"start": "YYYY-MM-DD", "end":
  "YYYY-MM-DD"} for a range or one day (start and end the same day), {"end": "YYYY-MM-DD"} for "as of" a date, or
  {"relative": "today"} and likewise "yesterday", "this_week", "last_week", "this_month", "last_month", "this_year",
  "last_year".
- "filters": [{"dimension": "<id>", "op": "=", "values": ["<value>"]}], or "op": "in" with several values, for what
  the question restricts to. Use only the metric's dimensions; where a dimension lists values, use one of them exactly.
- "by": [{"dimension": "<id>"}] for each breakdown the question asks for ("by station", "per lot"). For a breakdown over
  time, use the metric's time column as the dimension, with "grain": "day", "week", "month", "quarter" or "year".
- "order" and "limit", only for a top or bottom N question: {"metric": "<id>", "direction": "desc"} and N.

Use only the ids and values the offer shows. Never invent a metric, a dimension or a value."""

_RESPONSE_FORMAT = {"response_format": {"type": "json_schema", "json_schema": {
    "name": "metric_request", "schema": StepReply.model_json_schema()}}}


@dataclass(frozen=True)
class StepOutcome:
    request: MetricRequest | None
    reason: str | None  # none_fits, malformed or model_unavailable when there is no request


class MetricStep(Protocol):
    def propose(self, question: str, offer: Offer) -> StepOutcome: ...


def user_text(question: str, offer: Offer) -> str:
    """The step's user message: the question, then each offered metric with what the request may name."""
    lines = [f"QUESTION: {question}", "", "METRICS:"]
    for offered in offer.metrics:
        metric = offered.metric
        lines.append(f"- id: {sanitize(metric.id, limit=NAME_LIMIT)} ({offered.provenance})")
        lines.append(f"  label: {sanitize(metric.label, limit=NAME_LIMIT)}")
        if metric.synonyms:
            lines.append("  also called: " + ", ".join(sanitize(s, limit=NAME_LIMIT) for s in metric.synonyms))
        if metric.unit:
            lines.append(f"  unit: {sanitize(metric.unit, limit=NAME_LIMIT)}")
        if metric.description:
            lines.append(f"  meaning: {sanitize(metric.description, limit=DESCRIPTION_LIMIT)}")
        lines.append(f"  time column: {sanitize(offered.time_dimension, limit=NAME_LIMIT)}")
        lines.append("  dimensions:" if offered.dimensions else "  dimensions: none")
        for dimension in offered.dimensions:
            line = (f"    - {sanitize(dimension.dimension.id, limit=NAME_LIMIT)}"
                    f" ({sanitize(dimension.dimension.label, limit=NAME_LIMIT)})")
            if dimension.values:
                shown = ", ".join(sanitize(v, limit=NAME_LIMIT) for v in dimension.values[:VALUES_SHOWN])
                more = len(dimension.values) - VALUES_SHOWN
                line += f": values {shown}" + (f", and {more} more" if more > 0 else "")
            lines.append(line)
    return "\n".join(lines)


def _read(raw: str) -> StepOutcome:
    # A model may fence its JSON; the object is read from its first brace to its last.
    start, end = raw.find("{"), raw.rfind("}")
    try:
        reply = StepReply.model_validate_json(raw[start:end + 1] if start >= 0 and end > start else raw)
    except (ValidationError, ValueError):
        return StepOutcome(request=None, reason="malformed")
    if reply.answer == "none":
        return StepOutcome(request=None, reason="none_fits")
    return StepOutcome(request=reply.request, reason=None)


class LLMMetricStep:
    """The step on a model client (`LLMClient` or one that answers `complete` alike)."""

    def __init__(self, client, max_tokens: int = STEP_MAX_TOKENS) -> None:
        self._client = client
        self._max_tokens = max_tokens

    @property
    def client(self):
        """The model client the step calls, so its usage can be counted with the profile's."""
        return self._client

    def propose(self, question: str, offer: Offer) -> StepOutcome:
        try:
            raw = self._client.complete(METRIC_STEP_PROMPT, user_text(question, offer), max_tokens=self._max_tokens,
                                        extra_body=_RESPONSE_FORMAT, temperature=0)
        except ModelUnavailable:
            return StepOutcome(request=None, reason="model_unavailable")
        return _read(raw)


@dataclass
class FakeMetricStep:
    """Replays `replies`, one per call (the last one again once they run out), and records each question."""

    replies: Sequence[str]
    questions: list[str] = field(default_factory=list)

    def propose(self, question: str, offer: Offer) -> StepOutcome:
        index = min(len(self.questions), len(self.replies) - 1)
        self.questions.append(question)
        return _read(self.replies[index])

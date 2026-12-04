"""The request the metric step returns, and the allow-list it must pass before any SQL is built.

The request names metrics and slots: a time window, filters, a breakdown, an order and a limit. Its shape is checked by
the models; what it may name is checked by `check_request` against the offer, and only what the offer holds passes.
Anything else declines, with a reason, and the question takes the writer path.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mnemiq.metrics.offer import Offer, OfferedMetric

Relative = Literal["today", "yesterday", "this_week", "last_week", "this_month", "last_month", "this_year",
                   "last_year"]
Grain = Literal["day", "week", "month", "quarter", "year"]


class Window(BaseModel):
    """A dated range (`start` and `end`, both days included), an as-of (`end` alone), or a `relative` period, read
    against the source's own current date when the SQL runs."""

    model_config = ConfigDict(extra="forbid")
    start: date | None = None
    end: date | None = None
    relative: Relative | None = None

    @model_validator(mode="after")
    def _one_kind(self) -> Window:
        if self.relative is not None:
            if self.start is not None or self.end is not None:
                raise ValueError("a window is relative or dated, not both")
        elif self.end is None:
            raise ValueError("a dated window needs its end: a range, or an as-of")
        elif self.start is not None and self.start > self.end:
            raise ValueError("a window's start is after its end")
        return self


class Filter(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dimension: str
    op: Literal["=", "in"]
    values: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def _one_for_equals(self) -> Filter:
        if self.op == "=" and len(self.values) != 1:
            raise ValueError("'=' takes one value; 'in' takes several")
        return self


class By(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dimension: str  # a dimension's id, or the metric's time column
    grain: Grain | None = None


class Order(BaseModel):
    model_config = ConfigDict(extra="forbid")
    metric: str
    direction: Literal["asc", "desc"]


class MetricRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    metrics: list[str] = Field(min_length=1)
    window: Window | None = None
    filters: list[Filter] = Field(default_factory=list)
    by: list[By] = Field(default_factory=list)
    order: Order | None = None
    limit: int | None = Field(default=None, ge=1, le=1000)


class StepReply(BaseModel):
    """What the step's model answers: a request, or that no offered metric answers the question."""

    model_config = ConfigDict(extra="forbid")
    answer: Literal["metric", "none"]
    request: MetricRequest | None = None

    @model_validator(mode="after")
    def _request_with_metric(self) -> StepReply:
        if (self.answer == "metric") != (self.request is not None):
            raise ValueError("a 'metric' answer carries a request, and a 'none' answer carries none")
        return self


@dataclass(frozen=True)
class CheckedRequest:
    request: MetricRequest
    metrics: tuple[OfferedMetric, ...]  # in the request's order


@dataclass(frozen=True)
class Decline:
    reason: str


def check_request(request: MetricRequest, offer: Offer) -> CheckedRequest | Decline:
    offered = {m.metric.id: m for m in offer.metrics}
    if any(metric_id not in offered for metric_id in request.metrics):
        return Decline("unknown_metric")
    if len(set(request.metrics)) != len(request.metrics):
        return Decline("repeated_metric")
    chosen = tuple(offered[metric_id] for metric_id in request.metrics)
    first = chosen[0].metric
    if any(m.metric.measure.source != first.measure.source for m in chosen):
        return Decline("different_base")
    if any(m.metric.filter != first.filter for m in chosen):
        return Decline("different_filter")
    if any(m.time_dimension != chosen[0].time_dimension for m in chosen):
        return Decline("different_time_dimension")
    time_column = chosen[0].time_dimension
    # A dimension every requested metric declares, as offered to this identity.
    shared = set.intersection(*({d.dimension.id for d in m.dimensions} for m in chosen))
    known = {d.dimension.id: d.values for d in chosen[0].dimensions}

    by_names = [b.dimension for b in request.by]
    if any(n > 1 for n in Counter(by_names).values()):
        return Decline("repeated_dimension")
    for by in request.by:
        if by.dimension == time_column:
            continue
        if by.dimension not in shared:
            return Decline("not_a_dimension")
        if by.grain is not None:
            return Decline("grain_not_on_time")
    for condition in request.filters:
        if condition.dimension not in shared:
            return Decline("not_a_dimension")
        if known[condition.dimension] and not set(condition.values) <= set(known[condition.dimension]):
            return Decline("unknown_value")
    if request.order is not None and request.order.metric not in request.metrics:
        return Decline("order_not_requested")
    if request.limit is not None and request.order is None:
        return Decline("limit_without_order")  # a top N with no order is any N
    return CheckedRequest(request=request, metrics=chosen)

"""The request the metric step returns, and the allow-list it must pass before any SQL is built: every metric one that
was offered, every dimension one each requested metric declares, the metrics sharing a base table, a filter and a time
column, a grain only on time, an order only by a requested metric, and a value only one the engine knows, where it
knows any. Anything else is declined, with a reason, to the writer path."""

from __future__ import annotations

from datetime import date

import pytest
from pydantic import ValidationError

from mnemiq.metrics.offer import build_offer
from mnemiq.metrics.request import CheckedRequest, Decline, MetricRequest, StepReply, Window, check_request
from tests.metrics.conftest import EVERYONE, Values, metric, packet, snapshot


def _offer(**snap):
    s = snapshot(**snap)
    return build_offer(packet(s), s, EVERYONE, Values())


def _check(**request):
    return check_request(MetricRequest(**({"metrics": ["defect_rate"]} | request)), _offer())


def test_a_request_within_the_offer_is_checked():
    checked = _check(metrics=["defect_rate", "defective_count"], window={"start": "2026-10-01", "end": "2026-10-09"},
                     filters=[{"dimension": "station", "op": "in", "values": ["S1", "검사대3"]}],
                     by=[{"dimension": "batch_code"}, {"dimension": "inspected_on", "grain": "week"}],
                     order={"metric": "defect_rate", "direction": "desc"}, limit=10)
    assert isinstance(checked, CheckedRequest)
    assert [m.metric.id for m in checked.metrics] == ["defect_rate", "defective_count"]


@pytest.mark.parametrize("request_, reason", [
    ({"metrics": ["profit"]}, "unknown_metric"),
    ({"metrics": ["defect_rate", "defect_rate"]}, "repeated_metric"),
    ({"metrics": ["defect_rate", "production_qty"]}, "different_base"),
    ({"metrics": ["defect_rate", "inspection_count"]}, "different_filter"),
    ({"filters": [{"dimension": "shift", "op": "=", "values": ["A"]}]}, "not_a_dimension"),
    ({"by": [{"dimension": "inspector"}]}, "not_a_dimension"),
    ({"by": [{"dimension": "station", "grain": "month"}]}, "grain_not_on_time"),
    ({"by": [{"dimension": "station"}, {"dimension": "station"}]}, "repeated_dimension"),
    ({"order": {"metric": "defective_count", "direction": "desc"}}, "order_not_requested"),
    ({"filters": [{"dimension": "station", "op": "=", "values": ["S9"]}]}, "unknown_value"),
])
def test_each_decline(request_, reason):
    assert _check(**request_) == Decline(reason=reason)


def test_two_metrics_with_different_time_columns_are_declined():
    offer = _offer(metrics=[metric("a"), metric("b", time_dimension="inspection_id")], certified=())
    assert check_request(MetricRequest(metrics=["a", "b"]), offer) == Decline(reason="different_time_dimension")


def test_a_dimension_one_requested_metric_lacks_is_declined():
    offer = _offer(metrics=[metric("a"), metric("b", compatible_dimensions=["grade"])], certified=())
    request = MetricRequest(metrics=["a", "b"], by=[{"dimension": "station"}])
    assert check_request(request, offer) == Decline(reason="not_a_dimension")


def test_a_value_is_free_where_the_engine_knows_none():
    assert isinstance(_check(filters=[{"dimension": "lot_code", "op": "=", "values": ["L-0001"]}]), CheckedRequest)


def test_a_time_breakdown_needs_no_dimension_record():
    assert isinstance(_check(by=[{"dimension": "inspected_on", "grain": "day"}]), CheckedRequest)


# --- the request's own shape ------------------------------------------------------------------------------------


def test_a_window_is_a_range_an_as_of_or_relative():
    assert Window(start="2026-10-01", end="2026-10-09").end == date(2026, 10, 9)
    assert Window(end="2026-10-09").start is None
    assert Window(relative="this_week").relative == "this_week"


@pytest.mark.parametrize("window", [
    {"relative": "this_week", "end": "2026-10-09"}, {"start": "2026-10-01"}, {},
    {"start": "2026-10-09", "end": "2026-10-01"}, {"relative": "next_week"},
])
def test_a_window_out_of_shape_is_refused(window):
    with pytest.raises(ValidationError):
        Window(**window)


@pytest.mark.parametrize("request_", [
    {"metrics": []}, {"metrics": ["a"], "limit": 0}, {"metrics": ["a"], "limit": 1001},
    {"metrics": ["a"], "filters": [{"dimension": "d", "op": "=", "values": []}]},
    {"metrics": ["a"], "filters": [{"dimension": "d", "op": "=", "values": ["x", "y"]}]},
    {"metrics": ["a"], "filters": [{"dimension": "d", "op": "like", "values": ["x"]}]},
    {"metrics": ["a"], "extra": 1},
])
def test_a_request_out_of_shape_is_refused(request_):
    with pytest.raises(ValidationError):
        MetricRequest(**request_)


def test_a_reply_is_a_request_or_none():
    assert StepReply(answer="none").request is None
    assert StepReply(answer="metric", request={"metrics": ["a"]}).request.metrics == ["a"]
    with pytest.raises(ValidationError):
        StepReply(answer="metric")
    with pytest.raises(ValidationError):
        StepReply(answer="none", request={"metrics": ["a"]})


def test_a_limit_needs_an_order():
    assert _check(by=[{"dimension": "station"}], limit=3) == Decline(reason="limit_without_order")

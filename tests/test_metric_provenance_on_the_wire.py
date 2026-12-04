"""Every surface that shows an answer says which metric it was computed from and whether that metric is certified or
imported, and, where a metric was in reach but the writer answered, why."""

from __future__ import annotations

from mnemiq.agent.loop import AgentAnswer
from mnemiq.contract import IdentityContext
from mnemiq.mcp.server import _db_read
from mnemiq.metrics.offer import MetricUse
from mnemiq.server.openai_compat import render
from mnemiq.server.serialize import answer_payload

IDENTITY = IdentityContext(tenant_id="t", principal_id="u", roles=["analyst"])
USED = (MetricUse(id="defect_rate", provenance="certified"), MetricUse(id="defective_count", provenance="imported"))


def _answer(**over) -> AgentAnswer:
    return AgentAnswer(**({"answer": "Station S1 had a 20% defect rate."} | over))


def test_the_payload_names_each_metric_and_its_provenance():
    payload = answer_payload(_answer(metrics=USED))
    assert payload["metrics"] == [{"id": "defect_rate", "provenance": "certified"},
                                  {"id": "defective_count", "provenance": "imported"}]
    assert payload["metric_fallback"] is None


def test_the_payload_says_why_the_writer_answered():
    payload = answer_payload(_answer(metric_fallback="none_fits"))
    assert payload["metrics"] == [] and payload["metric_fallback"] == "none_fits"


def test_the_openai_text_says_which_metric_it_used():
    text = render(answer_payload(_answer(metrics=USED)), "run-1")
    assert "Computed from the metric defect_rate (certified)." in text
    assert "Computed from the metric defective_count (imported)." in text


def test_the_openai_text_says_nothing_of_metrics_when_none_was_used():
    assert "Computed from the metric" not in render(answer_payload(_answer()), "run-1")


def test_the_mcp_read_names_each_metric():
    class _Runtime:
        def ask(self, question, identity, mode=None, profile=None):
            return _answer(metrics=USED, metric_fallback=None)

    read = _db_read(_Runtime(), IDENTITY, "defect rate by station?")
    assert read["metrics"] == [{"id": "defect_rate", "provenance": "certified"},
                               {"id": "defective_count", "provenance": "imported"}]
    assert read["metric_fallback"] is None

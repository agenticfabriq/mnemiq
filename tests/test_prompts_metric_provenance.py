"""The writer's prompt says where a metric came from: a certified metric under the certified heading, exactly as before,
an imported one under its own, never the other's. A metric's own row filter is shown with it, and a metric whose filter
or time column the identity may not read raw is not shown at all, to the writer, the judge or the window."""

from __future__ import annotations

from mnemiq.authz.grants import GrantSet
from mnemiq.contract import Column, MeasureExpr, Metric
from mnemiq.generate.prompts import MEASURE_LIMIT, cut_meaning, meaning_sections
from mnemiq.semantic.measures import select_metrics
from mnemiq.semantic.retrieval import ContextPacket

CERTIFIED_HEADING = "CERTIFIED MEASURES (the authoritative way to compute these -- follow the expression exactly):"
IMPORTED_HEADING = "IMPORTED MEASURES (defined by this deployment, not certified -- follow the expression exactly):"


def _metric(metric_id: str = "defect_rate", **over) -> Metric:
    fields = {"id": metric_id, "label": "Defect rate", "status": "s", "owner": "o", "grain": "inspection",
              "measure": MeasureExpr(expr="AVG(defective)", source="inspection"), "time_dimension": "inspected_on"}
    return Metric(**(fields | over))


def _packet(metrics, certified=frozenset()) -> ContextPacket:
    return ContextPacket(question="q", cards=[], grant_fingerprint="g", enrichment_version=None, metrics=list(metrics),
                         certified_metrics=frozenset(certified), withheld=None)


def test_an_imported_metric_is_never_listed_as_certified():
    text = "\n".join(meaning_sections(_packet([_metric()])))
    assert IMPORTED_HEADING in text and CERTIFIED_HEADING not in text
    assert text.index("- Defect rate (defect_rate) over inspection: AVG(defective)") > text.index(IMPORTED_HEADING)


def test_a_certified_metric_line_is_unchanged():
    lines = meaning_sections(_packet([_metric()], certified={"defect_rate"}))
    assert lines[-3:] == ["", CERTIFIED_HEADING, "- Defect rate (defect_rate) over inspection: AVG(defective)"]


def test_certified_and_imported_metrics_each_go_under_their_own_heading():
    lines = meaning_sections(_packet([_metric("a"), _metric("b")], certified={"a"}))
    certified_at, imported_at = lines.index(CERTIFIED_HEADING), lines.index(IMPORTED_HEADING)
    assert lines[certified_at + 1].startswith("- Defect rate (a)") and lines[imported_at + 1].startswith("- Defect rate (b)")


def test_a_metric_filter_is_shown_after_its_expression():
    lines = meaning_sections(_packet([_metric(filter="station_id IS NOT NULL")], certified={"defect_rate"}))
    assert lines[-1] == "- Defect rate (defect_rate) over inspection: AVG(defective) where station_id IS NOT NULL"


def test_the_judge_sees_the_same_headings():
    from mnemiq.verify.verifier import _judge_schema

    schema = _judge_schema(_packet([_metric("a"), _metric("b")], certified={"a"}))
    assert CERTIFIED_HEADING in schema and IMPORTED_HEADING in schema
    assert schema.index("(b)") > schema.index(IMPORTED_HEADING) > schema.index("(a)")


def test_cut_meaning_measures_a_filter_at_the_renderers_limit():
    said = cut_meaning(_packet([_metric(filter="x = 1 AND " * (MEASURE_LIMIT // 10 + 5) + "y = 2")]))
    assert any("measure 'defect_rate''s filter" in sentence for sentence in said)


# --- who may see a metric: the expression, the filter and the time column, each read raw -------------------------

COLUMNS = [Column(id="inspection.defective", object_id="inspection", name="defective"),
           Column(id="inspection.inspected_on", object_id="inspection", name="inspected_on"),
           Column(id="inspection.station_id", object_id="inspection", name="station_id"),
           Column(id="inspection.inspector", object_id="inspection", name="inspector", pii_level="phi")]
UNCLEARED = GrantSet(frozenset({"inspection"}))
CLEARED = GrantSet(frozenset({"inspection"}), pii_clearance=frozenset({"phi"}))


def test_a_metric_whose_filter_reads_a_masked_column_is_not_selected():
    metric = _metric(filter="inspector <> 'nobody'")
    assert select_metrics(["inspection"], [metric], UNCLEARED, columns=COLUMNS) == []
    assert select_metrics(["inspection"], [metric], CLEARED, columns=COLUMNS) == [metric]


def test_the_writer_keeps_a_metric_whatever_its_time_column():
    # The writer's line never shows the time column, so it gates nothing there: a certified metric whose time column
    # is masked, or on another table, keeps today's line. The metric step's offer reads it raw (tests/metrics).
    for metric in (_metric(time_dimension="inspector"), _metric(time_dimension="d.day")):
        assert select_metrics(["inspection"], [metric], UNCLEARED, columns=COLUMNS) == [metric]


def test_a_metric_reading_only_plain_columns_is_still_selected():
    metric = _metric(filter="station_id IS NOT NULL")
    assert select_metrics(["inspection"], [metric], UNCLEARED, columns=COLUMNS) == [metric]


# --- final review: an imported dimension is never shown as certified -----------------------------------------------

CERTIFIED_DIMENSIONS = "CERTIFIED DIMENSIONS (the agreed way to slice these tables):"


def _dim(dim_id: str):
    from mnemiq.contract.semantic import Dimension

    return Dimension(id=dim_id, label=dim_id.title(), source="station", expr="station_name")


def test_an_imported_dimension_is_never_listed_as_certified():
    packet = ContextPacket(question="q", cards=[], grant_fingerprint="g", enrichment_version=None,
                           dimensions=[_dim("a"), _dim("b")], certified_dimensions=frozenset({"a"}), withheld=None)
    lines = meaning_sections(packet)
    certified_at = lines.index(CERTIFIED_DIMENSIONS)
    imported_at = next(i for i, line in enumerate(lines) if line.startswith("IMPORTED DIMENSIONS"))
    assert "(a)" in lines[certified_at + 1] or "A" in lines[certified_at + 1]
    assert imported_at > certified_at and "B" in lines[imported_at + 1]

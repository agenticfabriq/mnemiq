"""A synthetic plant for the metric tests: inspections of lots of batches at stations. Plain functions, not fixtures,
so every test file builds exactly what it reads."""

from __future__ import annotations

from mnemiq.authz.grants import GrantSet
from mnemiq.contract import Column, MeasureExpr, Metric, Snapshot
from mnemiq.contract.semantic import CertifiedRef, Dimension, Relationship
from mnemiq.semantic.retrieval import ContextPacket

TABLES = {
    "inspection": {"inspection_id": "integer", "lot_id": "integer", "station_id": "integer", "grade_code": "text",
                   "inspected_on": "date", "inspector": "text"},
    "lot": {"lot_id": "integer", "batch_id": "integer", "lot_code": "text", "qty": "integer", "made_on": "date"},
    "batch": {"batch_id": "integer", "batch_code": "text"},
    "station": {"station_id": "integer", "station_name": "text"},
}
PERSONAL = {("inspection", "inspector")}


def columns() -> list[Column]:
    return [Column(id=f"{t}.{c}", object_id=t, name=c, data_type=kind,
                   pii_level="phi" if (t, c) in PERSONAL else None)
            for t, cols in TABLES.items() for c, kind in cols.items()]


def metric(metric_id: str, source: str = "inspection", expr: str = "COUNT(*)", **over) -> Metric:
    fields = {"id": metric_id, "label": metric_id.replace("_", " ").title(), "status": "s", "owner": "quality",
              "grain": source, "measure": MeasureExpr(expr=expr, source=source),
              "time_dimension": "inspected_on" if source == "inspection" else "made_on",
              "compatible_dimensions": ["station", "lot_code", "batch_code", "grade"]}
    return Metric(**(fields | over))


METRICS = [
    metric("defect_rate", expr="AVG(CASE WHEN grade_code <> 'G0' THEN 1.0 ELSE 0.0 END)",
           filter="station_id IS NOT NULL", synonyms=["불량률", "reject rate"], unit="%",
           upstream_access_rules=False),  # certified, and Verity says it carries no rules this engine cannot enforce
    metric("defective_count", expr="SUM(CASE WHEN grade_code <> 'G0' THEN 1 ELSE 0 END)",
           filter="station_id IS NOT NULL"),
    metric("inspection_count", expr="COUNT(*)"),
    metric("production_qty", source="lot", expr="SUM(qty)", compatible_dimensions=["batch_code", "lot_code"]),
]
DIMENSIONS = [
    Dimension(id="station", label="Station", source="station", expr="station_name"),
    Dimension(id="lot_code", label="Lot", source="lot", expr="lot_code"),
    Dimension(id="batch_code", label="Batch", source="batch", expr="batch_code"),
    Dimension(id="grade", label="Grade", source="inspection", expr="grade_code"),
    Dimension(id="inspector", label="Inspector", source="inspection", expr="inspector", pii_level="phi"),
]
RELATIONSHIPS = [
    Relationship(id="inspection_lot", from_="inspection", to="lot", cardinality="many_to_one",
                 join_keys=[{"left": "lot_id", "right": "lot_id"}]),
    Relationship(id="lot_batch", from_="lot", to="batch", cardinality="many_to_one",
                 join_keys=[{"left": "batch_id", "right": "batch_id"}]),
    Relationship(id="inspection_station", from_="inspection", to="station", cardinality="many_to_one",
                 join_keys=[{"left": "station_id", "right": "station_id"}]),
]


def snapshot(metrics=None, certified=("defect_rate",), **over) -> Snapshot:
    fields = {"version": "v1", "source_id": "plant", "created_at": "2026-12-04T00:00:00Z", "columns": columns(),
              "metrics": METRICS if metrics is None else metrics, "dimensions": DIMENSIONS,
              "relationships": RELATIONSHIPS,
              "certified_refs": [CertifiedRef(object_type="metric", object_id=m, version_hash="a" * 64)
                                 for m in certified]}
    return Snapshot(**(fields | over))


def packet(snap: Snapshot, metrics=None, question: str = "q") -> ContextPacket:
    """A packet as `retrieve` leaves it: the metrics `select_metrics` kept, the snapshot's certified ids."""
    from mnemiq.semantic.measures import certified_metric_ids

    return ContextPacket(question=question, cards=[], grant_fingerprint="g", enrichment_version=None,
                         metrics=list(snap.metrics if metrics is None else metrics),
                         certified_metrics=certified_metric_ids(snap), withheld=None)


EVERYONE = GrantSet(frozenset(TABLES), pii_clearance=frozenset({"phi"}))
NO_BATCH = GrantSet(frozenset(TABLES) - {"batch"})
UNCLEARED = GrantSet(frozenset(TABLES))


class Values:
    """A value index holding the codes of a few columns."""

    def __init__(self, held: dict[tuple[str, str], list[str]] | None = None):
        self.held = held if held is not None else {("station", "station_name"): ["S1", "S2", "검사대3"],
                                                   ("inspection", "grade_code"): ["G0", "G1", "G2"]}

    def values(self, object_id: str, column: str) -> list[str]:
        return sorted(self.held.get((object_id, column), []))

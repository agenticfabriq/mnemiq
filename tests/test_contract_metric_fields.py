"""A metric's own words and rules travel with it: synonyms, a unit, a description, the row condition every use of it
applies, and a marker for rules enforced upstream that mnemiq cannot enforce. Whether a metric is certified is read
from the snapshot's certified references, never from a field a file could set."""

from __future__ import annotations

from mnemiq.contract.schema import FORMAT_VERSION
from mnemiq.contract.semantic import CertifiedRef, Metric, Snapshot
from mnemiq.semantic.measures import certified_metric_ids

# A metric as Verity sends it today: the eight fields of the open contract before 1.9.0.
OLD_METRIC = {
    "id": "defect_rate", "label": "Defect rate", "status": "certified", "owner": "quality", "grain": "inspection",
    "measure": {"expr": "AVG(CASE WHEN grade_code <> 'G0' THEN 1.0 ELSE 0.0 END)", "source": "inspection"},
    "time_dimension": "inspected_on", "compatible_dimensions": ["station"],
}


def _metric(metric_id: str) -> Metric:
    return Metric.model_validate(OLD_METRIC | {"id": metric_id})


def _snapshot(**kw) -> Snapshot:
    return Snapshot(version="v1", source_id="src", created_at="2026-12-04T00:00:00Z", **kw)


def _ref(object_type: str, object_id: str) -> CertifiedRef:
    return CertifiedRef(object_type=object_type, object_id=object_id, version_hash="a" * 64)


def test_a_metric_record_without_the_new_fields_still_reads():
    m = Metric.model_validate(OLD_METRIC)
    # The marker is None until Verity says: a certified metric is offered only where it says False (fail closed).
    assert (m.synonyms, m.unit, m.description, m.filter, m.upstream_access_rules) == ([], None, None, None, None)


def test_the_new_fields_round_trip():
    m = Metric.model_validate(OLD_METRIC | {
        "synonyms": ["불량률", "defect rate"], "unit": "%", "description": "Share of inspected units graded defective",
        "filter": "grade_code <> 'G0'", "upstream_access_rules": True})
    assert Metric.model_validate_json(m.model_dump_json()) == m
    assert m.synonyms == ["불량률", "defect rate"] and m.upstream_access_rules is True


def test_provenance_is_certified_only_with_a_certified_ref():
    snapshot = _snapshot(metrics=[_metric("a"), _metric("b")],
                         certified_refs=[_ref("metric", "a"), _ref("dimension", "b")])
    assert certified_metric_ids(snapshot) == frozenset({"a"})


def test_a_snapshot_with_no_refs_certifies_nothing():
    assert certified_metric_ids(_snapshot(metrics=[_metric("a")])) == frozenset()


def test_the_schema_is_at_least_1_9_0():
    assert tuple(int(part) for part in FORMAT_VERSION.split(".")) >= (1, 9, 0)

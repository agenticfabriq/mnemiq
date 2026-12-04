"""An operator's metrics file: the metrics, dimensions and relationships a deployment defines itself, read at enrich and
refused whole when it names anything the snapshot cannot resolve. A metric from it is imported, never certified: no
certified reference is ever stamped for it."""

from __future__ import annotations

import json

import pytest

from mnemiq.contract import Column, Snapshot
from mnemiq.contract.semantic import CertifiedRef, Dimension, Metric, Relationship
from mnemiq.enrichment.metrics_file import (
    ImportedSemantics, MetricsFileError, apply_metrics_file, load_metrics_file,
)
from mnemiq.semantic.measures import certified_metric_ids

COLUMNS = {
    "inspection": ["inspection_id", "lot_id", "station_id", "grade_code", "inspected_on"],
    "lot": ["lot_id", "batch_id", "lot_code", "qty"],
    "batch": ["batch_id", "batch_code"],
    "station": ["station_id", "station_name"],
}


def _snapshot(**kw) -> Snapshot:
    columns = [Column(id=f"{t}.{c}", object_id=t, name=c) for t, names in COLUMNS.items() for c in names]
    return Snapshot(version="v1", source_id="src", created_at="2026-12-04T00:00:00Z", columns=columns, **kw)


def _metric(**over) -> dict:
    return {"id": "defect_rate", "label": "Defect rate", "status": "imported", "owner": "quality", "grain": "inspection",
            "measure": {"expr": "AVG(CASE WHEN grade_code <> 'G0' THEN 1.0 ELSE 0.0 END)", "source": "inspection"},
            "time_dimension": "inspected_on", "compatible_dimensions": ["station"],
            "filter": "station_id IS NOT NULL"} | over


def _dimension(**over) -> dict:
    return {"id": "station", "label": "Station", "source": "station", "expr": "station_name"} | over


def _relationship(**over) -> dict:
    return {"id": "inspection_station", "from": "inspection", "to": "station", "cardinality": "many_to_one",
            "join_keys": [{"left": "station_id", "right": "station_id"}]} | over


def _file(tmp_path, metrics=None, dimensions=None, relationships=None, **top):
    doc = {"version": 1, "metrics": [_metric()] if metrics is None else metrics,
           "dimensions": [_dimension()] if dimensions is None else dimensions,
           "relationships": [_relationship()] if relationships is None else relationships} | top
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(doc, ensure_ascii=False))
    return path


def _applied(tmp_path, snapshot=None, **parts) -> Snapshot:
    return apply_metrics_file(snapshot or _snapshot(), load_metrics_file(_file(tmp_path, **parts)), dialect="duckdb")


def test_an_applied_file_adds_metrics_with_no_certified_ref(tmp_path):
    snapshot = _applied(tmp_path)
    assert [m.id for m in snapshot.metrics] == ["defect_rate"]
    assert [d.id for d in snapshot.dimensions] == ["station"] and [r.id for r in snapshot.relationships] == [
        "inspection_station"]
    assert certified_metric_ids(snapshot) == frozenset() and snapshot.certified_refs == []


def test_load_returns_the_files_parts(tmp_path):
    loaded = load_metrics_file(_file(tmp_path))
    assert isinstance(loaded, ImportedSemantics)
    assert (len(loaded.metrics), len(loaded.dimensions), len(loaded.relationships)) == (1, 1, 1)


def _refused(tmp_path, match: str, snapshot=None, **parts):
    with pytest.raises(MetricsFileError, match=match):
        _applied(tmp_path, snapshot=snapshot, **parts)


def test_an_unreadable_file_is_refused(tmp_path):
    with pytest.raises(MetricsFileError, match="cannot be read"):
        load_metrics_file(tmp_path / "missing.json")


def test_a_file_out_of_shape_is_refused_naming_where_only(tmp_path):
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps({"version": 1, "metrics": [{"id": "m", "secret_value": "s3cr3t"}]}))
    with pytest.raises(MetricsFileError) as refused:
        load_metrics_file(path)
    assert "metrics" in str(refused.value) and "s3cr3t" not in str(refused.value)


def test_a_repeated_id_in_the_file_is_refused(tmp_path):
    _refused(tmp_path, "metric 'defect_rate'.*more than once", metrics=[_metric(), _metric()])


def test_an_id_the_snapshot_already_holds_is_refused(tmp_path):
    held = _snapshot(metrics=[Metric.model_validate(_metric())],
                     certified_refs=[CertifiedRef(object_type="metric", object_id="defect_rate", version_hash="a" * 64)])
    _refused(tmp_path, "metric 'defect_rate'.*already", snapshot=held)


def test_a_dimension_id_the_snapshot_already_holds_is_refused(tmp_path):
    _refused(tmp_path, "dimension 'station'.*already",
             snapshot=_snapshot(dimensions=[Dimension.model_validate(_dimension())]))


def test_a_relationship_id_the_snapshot_already_holds_is_refused(tmp_path):
    _refused(tmp_path, "relationship 'inspection_station'.*already",
             snapshot=_snapshot(relationships=[Relationship.model_validate(_relationship())]))


def test_a_metric_over_an_unknown_table_is_refused(tmp_path):
    _refused(tmp_path, "metric 'defect_rate'.*table 'nowhere'",
             metrics=[_metric(measure={"expr": "COUNT(*)", "source": "nowhere"})])


def test_a_metric_reading_a_column_its_table_lacks_is_refused(tmp_path):
    _refused(tmp_path, "metric 'defect_rate'.*expression.*qty",
             metrics=[_metric(measure={"expr": "SUM(qty)", "source": "inspection"})])


def test_a_metric_reading_another_table_is_refused(tmp_path):
    _refused(tmp_path, "metric 'defect_rate'.*expression.*outside",
             metrics=[_metric(measure={"expr": "SUM(lot.qty)", "source": "inspection"})])


def test_a_filter_reading_a_column_its_table_lacks_is_refused(tmp_path):
    _refused(tmp_path, "metric 'defect_rate'.*filter.*batch_code", metrics=[_metric(filter="batch_code = 'B1'")])


def test_a_time_dimension_its_table_lacks_is_refused(tmp_path):
    _refused(tmp_path, "metric 'defect_rate'.*time dimension.*created_on",
             metrics=[_metric(time_dimension="created_on")])


def test_a_compatible_dimension_named_nowhere_is_refused(tmp_path):
    _refused(tmp_path, "metric 'defect_rate'.*dimension 'shift'",
             metrics=[_metric(compatible_dimensions=["station", "shift"])])


def test_a_compatible_dimension_the_snapshot_holds_is_accepted(tmp_path):
    held = _snapshot(dimensions=[Dimension.model_validate(_dimension(id="lot_code", source="lot", expr="lot_code"))])
    snapshot = _applied(tmp_path, snapshot=held, metrics=[_metric(compatible_dimensions=["station", "lot_code"])])
    assert [m.compatible_dimensions for m in snapshot.metrics] == [["station", "lot_code"]]


def test_a_dimension_reading_a_column_its_table_lacks_is_refused(tmp_path):
    _refused(tmp_path, "dimension 'station'.*station_code", dimensions=[_dimension(expr="station_code")])


def test_a_relationship_over_an_unknown_table_is_refused(tmp_path):
    _refused(tmp_path, "relationship 'inspection_station'.*table 'nowhere'", relationships=[_relationship(to="nowhere")])


def test_a_relationship_key_its_table_lacks_is_refused(tmp_path):
    _refused(tmp_path, "relationship 'inspection_station'.*key.*station_code",
             relationships=[_relationship(join_keys=[{"left": "station_id", "right": "station_code"}])])


def test_a_relationship_with_no_keys_is_refused(tmp_path):
    _refused(tmp_path, "relationship 'inspection_station'.*no join keys", relationships=[_relationship(join_keys=[])])


def test_a_refused_file_changes_nothing(tmp_path):
    snapshot = _snapshot()
    with pytest.raises(MetricsFileError):
        apply_metrics_file(snapshot, load_metrics_file(_file(tmp_path, metrics=[_metric(time_dimension="x")])),
                           dialect="duckdb")
    assert snapshot.metrics == [] and snapshot.dimensions == [] and snapshot.relationships == []


def test_korean_synonyms_and_labels_survive(tmp_path):
    snapshot = _applied(tmp_path, metrics=[_metric(label="불량률", synonyms=["불량률", "defect rate"])])
    assert snapshot.metrics[0].label == "불량률" and snapshot.metrics[0].synonyms == ["불량률", "defect rate"]


def test_a_count_of_rows_reads_no_column(tmp_path):
    snapshot = _applied(tmp_path, metrics=[_metric(measure={"expr": "COUNT(*)", "source": "inspection"})])
    assert snapshot.metrics[0].measure.expr == "COUNT(*)"


def test_an_expression_that_does_not_parse_is_refused(tmp_path):
    _refused(tmp_path, "metric 'defect_rate'.*cannot be read as duckdb SQL",
             metrics=[_metric(measure={"expr": "SUM(qty", "source": "inspection"})])


# --- final review (Codex): an imported personal dimension protects its columns, as a certified one does ------------


def test_an_imported_personal_dimension_makes_its_column_require_the_clearance(tmp_path):
    snapshot = _applied(tmp_path, dimensions=[_dimension(), _dimension(id="grader", source="inspection",
                                                                        expr="grade_code", pii_level="phi")])
    (column,) = [c for c in snapshot.columns if c.object_id == "inspection" and c.name == "grade_code"]
    assert "phi" in column.dimension_pii_levels


def test_an_unknown_personal_level_is_refused(tmp_path):
    _refused(tmp_path, "dimension 'grader'.*level", dimensions=[
        _dimension(), _dimension(id="grader", source="inspection", expr="grade_code", pii_level="secret")])


# --- final review: what the engine could never use is refused, not silently kept ------------------------------------


def test_a_table_spelled_in_another_case_is_refused(tmp_path):
    _refused(tmp_path, "metric 'defect_rate'.*'Inspection'.*'inspection'",
             metrics=[_metric(measure={"expr": "COUNT(*)", "source": "Inspection"})])


def test_a_cardinality_outside_the_closed_set_is_refused(tmp_path):
    _refused(tmp_path, "relationship 'inspection_station'.*cardinality", relationships=[_relationship(cardinality="many-to-one")])


def test_a_measure_with_no_aggregate_is_refused(tmp_path):
    _refused(tmp_path, "metric 'defect_rate'.*no aggregate", metrics=[_metric(measure={"expr": "grade_code", "source": "inspection"})])


def test_an_expression_with_a_subquery_is_refused(tmp_path):
    _refused(tmp_path, "metric 'defect_rate'.*subquery",
             metrics=[_metric(filter="inspection_id = (SELECT MIN(inspection_id) FROM inspection)")])

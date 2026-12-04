"""What the metric step is offered for one question and one identity: the metrics in the question's context, each with
the dimensions it may be filtered or broken down by, wherever they live, as long as the identity may read every table
on the way and the dimension itself."""

from __future__ import annotations

from mnemiq.metrics.offer import build_offer
from tests.metrics.conftest import EVERYONE, NO_BATCH, UNCLEARED, Values, metric, packet, snapshot


def _offered(offer, metric_id: str):
    return next(m for m in offer.metrics if m.metric.id == metric_id)


def _dimension_ids(offered) -> list[str]:
    return [d.dimension.id for d in offered.dimensions]


def test_no_metric_in_the_packet_offers_nothing():
    snap = snapshot()
    assert build_offer(packet(snap, metrics=[]), snap, EVERYONE, Values()) is None


def test_each_metric_comes_with_its_dimensions_and_their_paths():
    snap = snapshot()
    offer = build_offer(packet(snap), snap, EVERYONE, Values())
    rate = _offered(offer, "defect_rate")
    assert _dimension_ids(rate) == ["station", "lot_code", "batch_code", "grade"]
    paths = {d.dimension.id: [r.id for r in d.path] for d in rate.dimensions}
    assert paths == {"station": ["inspection_station"], "lot_code": ["inspection_lot"],
                     "batch_code": ["inspection_lot", "lot_batch"], "grade": []}
    assert rate.time_dimension == "inspected_on"


def test_a_dimension_through_the_lineage_is_offered_when_its_table_was_not_retrieved():
    # The packet carries no card at all: the dimension's table is reached through the snapshot's relationships.
    snap = snapshot()
    offer = build_offer(packet(snap), snap, EVERYONE, Values())
    assert "batch_code" in _dimension_ids(_offered(offer, "defect_rate"))


def test_a_dimension_whose_path_crosses_an_ungranted_table_is_not_offered():
    snap = snapshot()
    offer = build_offer(packet(snap), snap, NO_BATCH, Values())
    assert _dimension_ids(_offered(offer, "defect_rate")) == ["station", "lot_code", "grade"]


def test_a_personal_dimension_needs_its_clearance():
    snap = snapshot(metrics=[metric("inspection_count", compatible_dimensions=["inspector", "grade"])])
    assert _dimension_ids(_offered(build_offer(packet(snap), snap, UNCLEARED, Values()), "inspection_count")) == ["grade"]
    assert _dimension_ids(_offered(build_offer(packet(snap), snap, EVERYONE, Values()), "inspection_count")) == [
        "inspector", "grade"]


def test_a_metric_with_upstream_access_rules_is_never_offered():
    snap = snapshot(metrics=[metric("ruled", upstream_access_rules=True), metric("plain")], certified=("ruled",))
    offer = build_offer(packet(snap), snap, EVERYONE, Values())
    assert [m.metric.id for m in offer.metrics] == ["plain"]


def test_only_upstream_ruled_metrics_offer_nothing():
    snap = snapshot(metrics=[metric("ruled", upstream_access_rules=True)], certified=("ruled",))
    assert build_offer(packet(snap), snap, EVERYONE, Values()) is None


def test_provenance_follows_the_certified_refs():
    snap = snapshot()
    offer = build_offer(packet(snap), snap, EVERYONE, Values())
    assert {m.metric.id: m.provenance for m in offer.metrics} == {
        "defect_rate": "certified", "defective_count": "imported", "inspection_count": "imported",
        "production_qty": "imported"}


def test_a_dimension_over_one_column_carries_its_known_values():
    snap = snapshot()
    rate = _offered(build_offer(packet(snap), snap, EVERYONE, Values()), "defect_rate")
    values = {d.dimension.id: d.values for d in rate.dimensions}
    assert values["station"] == ("S1", "S2", "검사대3") and values["grade"] == ("G0", "G1", "G2")
    assert values["lot_code"] == ()


def test_a_compatible_dimension_the_snapshot_lacks_is_left_out():
    snap = snapshot(metrics=[metric("inspection_count", compatible_dimensions=["grade", "nowhere"])])
    assert _dimension_ids(_offered(build_offer(packet(snap), snap, EVERYONE, Values()), "inspection_count")) == ["grade"]


# --- final review (Codex): harvested values follow the engine's own rule for them ----------------------------------


def test_a_row_filtered_identity_is_offered_no_harvested_values():
    # The harvest read every row; a row filter keeps some from this identity, so none of its values are shown
    # (`values_shown`), as Superset mode already decides.
    from mnemiq.authz.grants import GrantSet
    from tests.metrics.conftest import TABLES

    snap = snapshot()
    filtered = GrantSet(frozenset(TABLES), row_filters={"station": "station_id = 1"})
    rate = _offered(build_offer(packet(snap), snap, filtered, Values()), "defect_rate")
    assert {d.dimension.id: d.values for d in rate.dimensions}["station"] == ()


def test_withheld_values_are_never_offered():
    from mnemiq.authz.grants import GrantSet
    from tests.metrics.conftest import TABLES

    snap = snapshot()
    withheld = GrantSet(frozenset(TABLES), values_withheld=frozenset({"inspection"}))
    rate = _offered(build_offer(packet(snap), snap, withheld, Values()), "defect_rate")
    assert {d.dimension.id: d.values for d in rate.dimensions}["grade"] == ()


# --- final review: the upstream marker fails closed; the time column and join keys are read raw ---------------------


def test_a_certified_metric_with_no_upstream_marker_is_not_offered():
    snap = snapshot(metrics=[metric("unmarked"), metric("cleared", upstream_access_rules=False),
                             metric("mine")], certified=("unmarked", "cleared"))
    assert [m.metric.id for m in build_offer(packet(snap), snap, EVERYONE, Values()).metrics] == ["cleared", "mine"]


def test_a_metric_whose_time_column_is_masked_or_foreign_is_not_offered():
    snap = snapshot(metrics=[metric("masked", time_dimension="inspector"), metric("foreign", time_dimension="lot.made_on"),
                             metric("plain")], certified=())
    assert [m.metric.id for m in build_offer(packet(snap), snap, UNCLEARED, Values()).metrics] == ["plain"]


def test_a_dimension_joined_on_a_personal_key_needs_its_clearance():
    from tests.metrics.conftest import RELATIONSHIPS, columns

    personal_key = [c.model_copy(update={"pii_level": "phi"}) if (c.object_id, c.name) == ("inspection", "lot_id")
                    else c for c in columns()]
    snap = snapshot(columns=personal_key, relationships=RELATIONSHIPS)
    rate = _offered(build_offer(packet(snap), snap, UNCLEARED, Values()), "defect_rate")
    assert "lot_code" not in _dimension_ids(rate) and "batch_code" not in _dimension_ids(rate)

"""A certified relationship's join keys are columns of their own tables.

mnemiq reads a join key as a column of its side's table: `left` of `from`, `right` of `to`. A
certified relationship whose key is not one -- spelled with its table, or naming a column the table
does not hold -- would otherwise be applied and misread: a join line naming a column that does not
exist, a governed metric's join on it, a deny check that never matches. It is refused instead, as
the operator's metrics file refuses one, and nothing records it as applied.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

from mnemiq.contract import Column
from mnemiq.contract.records import CertifiedRecord, RecordEnvelope
from mnemiq.contract.semantic import Relationship, Snapshot
from mnemiq.enrichment.certified import _parse, apply_certified
from mnemiq.metrics.compile import compile_request
from mnemiq.metrics.offer import build_offer
from mnemiq.metrics.request import CheckedRequest, MetricRequest, check_request
from mnemiq.semantic.cards import build_cards
from tests.metrics.conftest import EVERYONE, RELATIONSHIPS, Values, packet, snapshot

# Verity's /open payload for two certified relationships, copied byte for byte from the fixture
# Verity's own contract test reads, so the two ends read one payload. A change on either side
# changes this hash.
VERITY_OPEN = Path(__file__).parent / "fixtures" / "verity_open_relationships.json"
VERITY_OPEN_SHA256 = "ce3d6c41a584c6e87e3287580624c5fbcd8705227f069b02e0dea3fd0c30d80d"


def _record(left: str, right: str) -> CertifiedRecord:
    return CertifiedRecord(
        envelope=RecordEnvelope(object_type="relationship", object_id="inspection_station",
                                version="sha256:" + "b" * 64, source_system="verity"),
        payload=Relationship(id="inspection_station", from_="inspection", to="station",
                             cardinality="many_to_one", join_keys=[{"left": left, "right": right}]),
    )


def _plant_without_the_station_join() -> Snapshot:
    return snapshot(relationships=[r for r in RELATIONSHIPS if r.id != "inspection_station"])


def test_a_certified_key_that_is_not_a_column_is_refused(caplog):
    with caplog.at_level(logging.WARNING):
        snap = apply_certified(_plant_without_the_station_join(),
                               [_record("inspection.station_id", "station.station_id")])
    assert "inspection_station" not in {r.id for r in snap.relationships}
    assert ("relationship", "inspection_station") not in {
        (ref.object_type, ref.object_id) for ref in snap.certified_refs}
    assert "its key 'inspection.station_id' is not a column of table 'inspection'" in caplog.text


def test_a_refused_relationship_is_listed_with_the_records_that_could_not_be_read():
    snap = apply_certified(_plant_without_the_station_join(),
                           [_record("inspection.station_id", "station.station_id")])
    refused = [job for job in snap.jobs if job.id == "certified:relationship_key_refused"]
    assert len(refused) == 1
    assert refused[0].status == "refused"
    assert refused[0].checkpoints == ["inspection_station"]


def test_a_relationship_between_tables_this_source_lacks_is_not_refused():
    # Another source's join: its tables are not this snapshot's, so its keys are not this check's to read.
    elsewhere = CertifiedRecord(
        envelope=RecordEnvelope(object_type="relationship", object_id="ledger_to_account",
                                version="sha256:" + "c" * 64, source_system="verity"),
        payload=Relationship(id="ledger_to_account", from_="ledger", to="account",
                             cardinality="many_to_one", join_keys=[{"left": "account_id", "right": "account_id"}]),
    )
    snap = apply_certified(_plant_without_the_station_join(), [elsewhere])
    assert "ledger_to_account" in {r.id for r in snap.relationships}
    assert not [job for job in snap.jobs if job.id == "certified:relationship_key_refused"]


def test_a_certified_key_on_the_right_is_checked_too(caplog):
    with caplog.at_level(logging.WARNING):
        snap = apply_certified(_plant_without_the_station_join(),
                               [_record("station_id", "station.station_id")])
    assert "inspection_station" not in {r.id for r in snap.relationships}
    assert "its key 'station.station_id' is not a column of table 'station'" in caplog.text


def test_a_certified_key_that_is_a_column_is_applied():
    snap = apply_certified(_plant_without_the_station_join(), [_record("station_id", "station_id")])
    assert "inspection_station" in {r.id for r in snap.relationships}
    assert ("relationship", "inspection_station") in {
        (ref.object_type, ref.object_id) for ref in snap.certified_refs}


def test_verity_open_relationships_reach_the_join_line():
    raw = VERITY_OPEN.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == VERITY_OPEN_SHA256, "re-copy Verity's fixture, byte for byte"
    records, unreadable = _parse(json.loads(raw))
    assert unreadable == ()
    columns = [Column(id=f"{table}.{name}", object_id=table, name=name, data_type="text")
               for table, names in {"claim": ["claim_id", "policy_id", "status"],
                                    "policy": ["policy_id", "region"],
                                    "claim_amount": ["claim_id", "amount_cents"]}.items()
               for name in names]
    snap = apply_certified(Snapshot(version="v1", source_id="acme", created_at="2026-12-04T00:00:00Z",
                                    columns=columns), records)
    assert {r.id for r in snap.relationships} == {"claim_amount_to_claim", "usage.rel.claim.policy.52149cf8"}
    cards = {card.object_id: card.text for card in build_cards(snap)}
    assert "- joins policy (many_to_one: policy_id = policy_id)" in cards["claim"]
    assert "- joins claim (many_to_one: claim_id = claim_id)" in cards["claim_amount"]


def test_a_certified_relationship_joins_a_governed_metric():
    snap = apply_certified(_plant_without_the_station_join(), [_record("station_id", "station_id")])
    checked = check_request(MetricRequest(metrics=["defect_rate"], by=[{"dimension": "station"}]),
                            build_offer(packet(snap), snap, EVERYONE, Values()))
    assert isinstance(checked, CheckedRequest), checked
    sql = compile_request(checked, snap.columns, "duckdb")
    assert "JOIN station AS t1 ON t0.station_id = t1.station_id" in sql, sql

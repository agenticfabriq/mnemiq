"""A column's business names: the names a company's own data dictionary gives it, in any language.

They are meaning a person wrote, so only a certified record lays them, and only when it states them: a record that
says nothing about names leaves the column's alone, as it does every other field it is silent on (M42). Records are
built from wire dicts, through `CertifiedRecord.model_validate`, because which keys a record carried is what decides.
"""

from __future__ import annotations

from mnemiq.contract import Column, Snapshot
from mnemiq.contract.records import CertifiedRecord
from mnemiq.enrichment.certified import apply_certified

_COLUMN_ID = "claims.claim_amount"


def _snapshot(**column) -> Snapshot:
    return Snapshot(version="v1", source_id="acme_insurance", created_at="t", columns=[
        Column(id=_COLUMN_ID, object_id="claims", name="claim_amount", data_type="numeric",
               description="local", **column)])


def _column_record(**payload) -> CertifiedRecord:
    return CertifiedRecord.model_validate({
        "envelope": {"object_type": "column", "object_id": payload["id"], "version": "h1",
                     "source_system": "verity",
                     "provenance": {"status": "certified", "certifier": "steward@acme.example"}},
        "payload": payload,
    })


def _column_of(snapshot: Snapshot, column_id: str) -> Column:
    return next(column for column in snapshot.columns if column.id == column_id)


def test_a_certified_column_record_lays_its_names_and_says_so():
    record = _column_record(id=_COLUMN_ID, object_id="claims", name="claim_amount", names=["청구액"],
                            description="Amount claimed")
    out = apply_certified(_snapshot(), [record])
    col = _column_of(out, _COLUMN_ID)
    assert col.names == ["청구액"]
    assert "names" in col.certified_fields and "description" in col.certified_fields
    # The snapshot names the record among those it applied, as it does every certified record.
    assert ("column", record.envelope.object_id) in {(ref.object_type, ref.object_id) for ref in out.certified_refs}


def test_a_record_that_states_no_names_leaves_the_columns():
    record = _column_record(id=_COLUMN_ID, object_id="claims", name="claim_amount", description="Amount claimed")
    out = apply_certified(_snapshot(names=["x"]), [record])
    assert _column_of(out, _COLUMN_ID).names == ["x"]
    assert "names" not in _column_of(out, _COLUMN_ID).certified_fields

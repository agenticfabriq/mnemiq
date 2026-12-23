"""A certified column record is the authority for the fields it states, and enrichment writes the rest.

A data dictionary states a column's description and business names, and seldom its `pii_level`. Each field a record
states is the record's, whatever the model answers for it; each field it leaves unstated is the model's, as on a column
with no record. So a record of a column's names alone leaves the model's `pii_level`, and the mask or denial
`build_access_policy` reads from that level, as they are without the record.

Records are built from wire dicts (`CertifiedRecord.model_validate`), because which keys a record carried is what
decides, and laid as the enrich command lays them: `apply_certified_set`, then `enrich_semantic` with what it returns.
"""

from __future__ import annotations

import json

import pytest

from mnemiq.authz.grants import GrantSet
from mnemiq.contract import CodedValue, Column, Snapshot
from mnemiq.contract.records import CertifiedRecord
from mnemiq.enrichment.certified import CertifiedSet, apply_certified_set
from mnemiq.enrichment.enricher import FakeEnricher
from mnemiq.enrichment.semantic import enrich_semantic
from mnemiq.sql.policy import build_access_policy

_CLAIMANT = "claims.claimant_name"
_MODEL = {"description": "The person who made the claim.", "semantic_type": "name", "pii_level": "pii"}

_UNCLEARED = GrantSet(frozenset({"claims"}))
_MASKED = GrantSet(frozenset({"claims"}), pii_mask=frozenset({"pii"}))


def _reply(**claimant) -> str:
    """What the model answers for the claims table: by default, the claimant's name is personal."""
    return json.dumps({"columns": [
        {"name": "claimant_name", **(_MODEL | claimant)},
        {"name": "claim_amount", "description": "The amount claimed.", "semantic_type": "amount", "pii_level": "none"},
    ]})


def _snapshot(**claimant) -> Snapshot:
    return Snapshot(version="v1", source_id="acme_insurance", created_at="2026-12-10T00:00:00Z", columns=[
        Column(id=_CLAIMANT, object_id="claims", name="claimant_name", data_type="text", **claimant),
        Column(id="claims.claim_amount", object_id="claims", name="claim_amount", data_type="numeric"),
    ])


def _record(column_id: str = _CLAIMANT, *, attested: bool = True, **stated) -> CertifiedRecord:
    table, name = column_id.split(".")
    provenance = {"status": "certified", **({"certifier": "steward@acme.example"} if attested else {})}
    return CertifiedRecord.model_validate({
        "envelope": {"object_type": "column", "object_id": column_id, "version": "h1", "source_system": "verity",
                     "provenance": provenance},
        "payload": {"id": column_id, "object_id": table, "name": name, **stated},
    })


def _enriched(*records: CertifiedRecord, reply: str | None = None, **claimant) -> Snapshot:
    laid, protected = apply_certified_set(_snapshot(**claimant), CertifiedSet(list(records)))
    return enrich_semantic(laid, FakeEnricher({"claims": reply or _reply()}), protected=protected)


def _claimant(snapshot: Snapshot) -> Column:
    return next(column for column in snapshot.columns if column.id == _CLAIMANT)


@pytest.mark.parametrize("stated", [{"names": ["청구인 성명", "Claimant name"]},
                                    {"description": "The claimant's full legal name."}],
                         ids=["names", "description"])
def test_a_record_silent_on_the_level_leaves_the_access_policy_as_without_it(stated):
    without, with_record = _enriched(), _enriched(_record(**stated))
    assert _claimant(without).pii_level == _claimant(with_record).pii_level == "pii"
    for grants in (_UNCLEARED, _MASKED):
        before, after = build_access_policy(without, grants), build_access_policy(with_record, grants)
        assert (after.denied, after.masked) == (before.denied, before.masked)
    assert build_access_policy(with_record, _UNCLEARED).denied == {("claims", "claimant_name")}
    assert build_access_policy(with_record, _MASKED).masked == {("claims", "claimant_name")}

    claimant = _claimant(with_record)
    for field, value in _MODEL.items():
        assert getattr(claimant, field) == stated.get(field, value), field
    # What the record stated is still its own, and still named as a person's.
    for field, value in stated.items():
        assert getattr(claimant, field) == value
    assert claimant.certified_fields == sorted(stated)


def test_a_field_the_record_states_is_kept_against_the_models_answer():
    claimant = _claimant(_enriched(_record(pii_level="none", description="Certified: who filed the claim.")))
    assert claimant.pii_level == "none"                              # the model answered pii
    assert claimant.description == "Certified: who filed the claim."  # the model wrote its own
    assert claimant.semantic_type == "name"                          # stated by no one: the model's
    assert claimant.certified_fields == ["description", "pii_level"]


def test_a_stated_level_not_laid_as_stated_is_not_the_models_to_lower():
    """A record that states a level the overlay does not lay as stated still states one: an unattested record may not
    lower a sensitive level, so the column keeps the one it had, and an unrecognised level reads as the most sensitive.
    Either level is what the record's statement left, and a model answering `none` lowers neither."""
    reply = _reply(pii_level="none")
    refused = _claimant(_enriched(_record(attested=False, pii_level="none"), reply=reply, pii_level="pii"))
    assert refused.pii_level == "pii"
    unrecognised = _claimant(_enriched(_record(pii_level="personal"), reply=reply))
    assert unrecognised.pii_level == "pii"
    assert build_access_policy(_enriched(_record(pii_level="personal"), reply=reply), _UNCLEARED).denied == {
        ("claims", "claimant_name")}


def test_observed_codes_follow_the_level_the_column_is_left_with_and_stated_codes_stay():
    """Values a column was seen to hold are dropped where its level is personal: the level it is left with, whoever
    stated it. Codes a record states are a person's vocabulary, not observed values, and stay."""
    observed = [CodedValue(code="KIM"), CodedValue(code="LEE")]
    certified_personal = _claimant(_enriched(_record(pii_level="pii"), reply=_reply(pii_level="none"),
                                             coded_values=observed))
    assert certified_personal.pii_level == "pii" and certified_personal.coded_values == []

    certified_codes = _claimant(_enriched(_record(coded_values=[{"code": "A", "meaning": "Active"}])))
    assert certified_codes.pii_level == "pii"  # the model's: the record is silent on the level
    assert [(c.code, c.meaning) for c in certified_codes.coded_values] == [("A", "Active")]


def test_the_job_asks_for_a_description_on_every_column_no_record_describes():
    """"N of M columns described" counts what the model was asked to describe: a column a record describes is not
    asked, and one whose record states only its names is asked as any other."""
    snapshot = Snapshot(version="v1", source_id="acme_insurance", created_at="2026-12-10T00:00:00Z", columns=[
        Column(id=f"claims.{name}", object_id="claims", name=name, data_type="text")
        for name in ("described", "named", "plain")])
    records = [_record("claims.described", description="Certified."), _record("claims.named", names=["명칭"])]
    laid, protected = apply_certified_set(snapshot, CertifiedSet(records))
    # The model describes two of the three and skips the one whose record states only its names.
    reply = json.dumps({"columns": [{"name": "described", "description": "The model's."},
                                    {"name": "plain", "description": "The model's."}]})
    job = next(j for j in enrich_semantic(laid, FakeEnricher({"claims": reply}), protected=protected).jobs
               if j.id == "semantic:claims")
    assert job.status == "done" and job.detail == "1 of 2 columns described"


def _job(snapshot: Snapshot):
    return next(job for job in snapshot.jobs if job.id == "semantic:claims")


def test_a_column_whose_record_states_its_description_is_still_owed_its_level():
    """The record states the claimant's description and nothing else, and the model answers for the amount only: the
    claimant's level was the model's to give and did not come. The job is partial and names the column, and `enrich`
    says so, as it does for a column with no record the model skipped."""
    from mnemiq.enrichment.semantic import semantic_warnings

    reply = json.dumps({"columns": [{"name": "claim_amount", "description": "The amount claimed.",
                                     "semantic_type": "amount", "pii_level": "none"}]})
    out = _enriched(_record(description="The claimant's full legal name."), reply=reply)
    assert _claimant(out).pii_level is None
    job = _job(out)
    assert job.status == "done" and job.detail and "claimant_name" in job.detail, job.detail
    (line,) = semantic_warnings(out)
    assert "claimant_name" in line


def test_a_column_whose_record_states_every_field_the_model_writes_is_owed_nothing():
    from mnemiq.enrichment.semantic import semantic_warnings

    reply = json.dumps({"columns": [{"name": "claim_amount", "description": "The amount claimed.",
                                     "semantic_type": "amount", "pii_level": "none"}]})
    out = _enriched(_record(description="The claimant's full legal name.", semantic_type="name", pii_level="pii"),
                    reply=reply)
    assert _job(out).detail is None and semantic_warnings(out) == []


def test_a_column_the_model_skips_keeps_no_observed_code_its_level_drops():
    """The model answered for the table but skipped the claimant: its level is the record's alone, personal, so its
    observed values are personal data and are dropped as an answered column's are. Codes a record states stay."""
    observed = [CodedValue(code="KIM"), CodedValue(code="LEE")]
    skipped = json.dumps({"columns": [{"name": "claim_amount", "description": "The amount claimed.",
                                       "semantic_type": "amount", "pii_level": "none"}]})
    personal = _claimant(_enriched(_record(pii_level="pii"), reply=skipped, coded_values=observed))
    assert personal.pii_level == "pii" and personal.coded_values == []
    stated = _claimant(_enriched(_record(pii_level="pii", coded_values=[{"code": "A", "meaning": "Active"}]),
                                 reply=skipped, coded_values=observed))
    assert [code.code for code in stated.coded_values] == ["A"]

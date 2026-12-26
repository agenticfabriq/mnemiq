"""A certified record names its object twice, in its envelope (`object_id`) and, where its type's payload carries an
id, in its payload (`id`), and the two must agree: compared exactly.

The record cache keeps one record per type and envelope id, while the overlay lays a record by its payload: a column
on the column its payload names, its stated fields kept from the model and its level trusted by who attested it, by
that id; and a certified reference, which tells a certified metric or dimension from an imported one, names the id it
was laid under. A record whose two ids differed was laid as one object and stood in another's place: it could replace
the payload column's own record, or, in the cache, the envelope object's (a personal dimension's included, whose level
its columns are read under), and the model then rewrote a certified level, type and description (the level gates value
harvesting and raw reads); its attestation could let an unattested record lower another column's level; and its
reference could read an operator's metric as certified.

Which object such a record certifies cannot be told, so no reading of it is safe. The certified set holding one is
refused whole, as the pull reads it and before anything it served is merged into the record cache: the run stops,
naming each such record by its type and two ids, and nothing certified is laid. Where the cache holds a readable record
under the same type and envelope id, the record is recorded after it, so a run that cannot reach Verity is refused too.
A record whose ids agree is laid as before.

The pull holds the records it is served to one more rule. Verity serves the version of a record it certifies now: where
this engine cannot read that version, and holds a readable one under the same type and envelope id, in the record cache
or earlier in the same pull, laying the readable one would stand a superseded certification in the current one's place,
and dropping both would leave the record's columns to the model. So that set is refused too, whether or not the pull
completes; where the record cache holds the readable version, the other is recorded in it after the readable one, its
watermark as it was, so a run that cannot reach Verity is refused too. A record this engine cannot read and holds no
readable version of is dropped and named, and the rest laid; it repairs no cached record whose ids differ. A record
whose type and envelope id cannot be read fails its page. Each type and envelope id lays one record, its latest, on
every path.

A version so recorded gives way to the latest refused under its type and envelope id, of either kind. One pull of a
record cache runs at a time, so no pull writes over what another recorded. A record the engine cannot read is logged by
its type and envelope id and the place and kind of each error, never by what it gives.

Records are served as Verity's `/open` serves them (a column's `id` is `<table>.<column>`, its `object_id` the table)
and laid as the enrich command lays them: `fetch_certified_records`, `apply_certified_set`, then `enrich_semantic`.
"""

from __future__ import annotations

import io
import json
import logging
import os
import subprocess
import sys
import threading
import urllib.error
from contextlib import contextmanager

import pytest
from pydantic import ValidationError

from mnemiq import verity_http
from mnemiq.config import Settings
from mnemiq.contract import Column, Metric, RecordEnvelope, Snapshot
from mnemiq.contract.records import CertifiedRecord
from mnemiq.enrichment.certified import CertifiedSet, apply_certified_set, fetch_certified_records
from mnemiq.enrichment.enricher import FakeEnricher
from mnemiq.enrichment.semantic import enrich_semantic
from mnemiq.semantic.measures import certified_metric_ids

# Root reads and writes any file and directory whatever its mode, so a case that denies this account a file or a
# directory by its mode cannot be made as root.
_AS_ROOT = pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores the modes this denies by")

_ENVELOPE = "claims.adjuster_name"   # the column a mismatched record's envelope names
_PAYLOAD = "claims.claimant_name"    # the column its payload names
_CERTIFIED = "Certified: the legal name of the person who filed the claim."
_MODEL_SAYS = "The model's reading of the column."
_COLUMNS = ("adjuster_name", "claimant_name", "claim_amount")
# What the model answers for every column: nothing personal, a plain type, its own description.
_REPLY = json.dumps({"columns": [{"name": name, "description": _MODEL_SAYS, "semantic_type": "text",
                                  "pii_level": "none"} for name in _COLUMNS]})


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _serve(monkeypatch, *pages) -> list[str]:
    """Verity answering one page per request, in order; an exception in `pages` is raised for that request. Answers
    the URLs asked for, as they are asked."""
    remaining = list(pages)
    asked: list[str] = []

    def fake_urlopen(request, timeout=0):
        asked.append(request.full_url)
        page = remaining.pop(0) if remaining else {"records": [], "next_cursor": None}
        if isinstance(page, Exception):
            raise page
        return _Resp(json.dumps(page).encode())

    monkeypatch.setattr(verity_http, "urlopen", fake_urlopen)
    return asked


def _page(records: list[dict], watermark: str) -> dict:
    return {"records": records, "watermark": watermark, "next_cursor": None}


def _settings(tmp_path) -> Settings:
    return Settings(verity_records_url="https://v/api/semantic/records/open",
                    verity_watermark_path=str(tmp_path / "verity-watermark.json"))


def _wire(column_id: str, *, envelope_id: str | None = None, attested: bool = True, **stated) -> dict:
    """A column record as `/open` serves it, naming `envelope_id` in its envelope where given."""
    table, name = column_id.split(".")
    provenance = {"status": "certified", "certified_at": "2026-12-22T00:00:00Z",
                  **({"certifier": "steward@acme.example"} if attested else {})}
    return {
        "envelope": {"object_type": "column", "object_id": envelope_id or column_id,
                     "version": f"sha256:{envelope_id or column_id}:{column_id}", "source_system": "authored",
                     "provenance": provenance},
        "payload": {"id": column_id, "object_id": table, "name": name, **stated},
    }


def _record(object_type: str, payload: dict, *, envelope_id: str | None = None) -> dict:
    """A record of `object_type` as `/open` serves it, attested, naming `envelope_id` in its envelope where given."""
    object_id = envelope_id or payload["id"]
    return {"envelope": {"object_type": object_type, "object_id": object_id,
                         "version": f"sha256:{object_id}:{payload['id']}", "source_system": "authored",
                         "provenance": {"status": "certified", "certifier": "steward@acme.example"}},
            "payload": payload}


def _dimension(dimension_id: str, expr: str, **stated) -> dict:
    return {"id": dimension_id, "label": dimension_id, "source": "claims", "expr": expr, **stated}


def _metric(metric_id: str, status: str = "certified") -> dict:
    return {"id": metric_id, "label": metric_id, "status": status, "owner": "claims", "grain": "claim",
            "measure": {"expr": "sum(claim_amount)", "source": "claims"}, "time_dimension": "claim_amount"}


def _snapshot(*, metrics: tuple[Metric, ...] = (), **levels) -> Snapshot:
    """The claims table as profiled, each column at the level `levels` gives it by name, or none, with `metrics`."""
    return Snapshot(version="v1", source_id="acme_insurance", created_at="2026-12-22T00:00:00Z", columns=[
        Column(id=f"claims.{name}", object_id="claims", name=name, data_type="text", pii_level=levels.get(name))
        for name in _COLUMNS], metrics=list(metrics))


def _enriched(certified: CertifiedSet, *, metrics: tuple[Metric, ...] = (), **levels) -> Snapshot:
    laid, protected = apply_certified_set(_snapshot(metrics=metrics, **levels), certified)
    return enrich_semantic(laid, FakeEnricher({"claims": _REPLY}), protected=protected)


def _outcome(tmp_path, monkeypatch, served: list[dict], *, cached: list[dict] | None = None,
             metrics: tuple[Metric, ...] = (), **levels):
    """What enrichment makes of the set Verity serves (after an earlier pull of `cached`, where given): the enriched
    snapshot, or the exception the pull raised instead."""
    settings = _settings(tmp_path)
    earlier = [_page(cached, "t1")] if cached is not None else []
    _serve(monkeypatch, *earlier, _page(served, "t2"))
    if cached is not None:
        fetch_certified_records(settings)
    try:
        certified = fetch_certified_records(settings)
    except Exception as refused:  # noqa: BLE001 -- whether, and how, the set is refused is what the tests assert
        return refused
    return _enriched(certified, metrics=metrics, **levels)


def _column(snapshot: Snapshot, column_id: str) -> Column:
    return next(column for column in snapshot.columns if column.id == column_id)


def _meaning(snapshot: Snapshot, column_id: str) -> tuple:
    column = _column(snapshot, column_id)
    return column.pii_level, column.semantic_type, column.description


def _assert_refused(outcome, *records: tuple[str, str, str], cache: str | None = None,
                    unreadable: tuple[tuple[str, str], ...] = ()) -> None:
    """`outcome` is the refusal of a set holding `records`, each `(object_type, envelope_id, payload_id)`, and the
    versions `unreadable` names, each `(object_type, envelope_id)`, that this engine cannot read of a record it holds
    readable: named as read from `cache` where given, and as served otherwise."""
    from mnemiq.enrichment.certified import CertifiedSetRefused

    assert isinstance(outcome, CertifiedSetRefused), f"the set was not refused: {type(outcome).__name__}"
    assert outcome.records == tuple(sorted(records))
    assert getattr(outcome, "unreadable", ()) == tuple(sorted(unreadable))
    if records:
        # True of every such record, two equal ids that are not strings included.
        assert f"holds {len(records)} record(s) whose envelope and payload ids are not one string" in str(outcome)
    else:
        assert "envelope and payload ids" not in str(outcome)
    for object_type, envelope_id, payload_id in records:
        assert f"{object_type} record: envelope {envelope_id!r} and payload {payload_id!r}" in str(outcome)
    if unreadable:
        assert (f"{len(unreadable)} record(s) in a version this engine cannot read, under a type and envelope id it "
                "holds a readable version of") in str(outcome)
        remedy = "Correct a record where it is produced if it is still served there" if cache else \
            "Correct the record where it is produced"
        assert f"{remedy}, or run an engine that reads its version," in str(outcome)
    for object_type, envelope_id in unreadable:
        assert f"{object_type} record {envelope_id!r}" in str(outcome)
    assert outcome.cache == cache
    named = [f"({cache!r}, the verity_watermark_path setting)",
             "when its delta serves the record corrected under the same type and envelope id, and nothing after it "
             "under them, and completes",
             "a full pull completes without serving such a record",
             "a delta that serves the correction and then fails leaves the record to that full pull",
             "A pull that serves such a record refuses the set as served", "Deleting the file clears the cache now"]
    assert all(clause in str(outcome) for clause in named) if cache else "local record cache" not in str(outcome)


# --- what such a record did, and does now ----------------------------------------------------------------------------
# Each asserts what a laid set would have to keep, where the set was laid, and then that it was refused: so the
# engine that laid such a record fails on the column it left below its certification.


@pytest.mark.parametrize("envelope_id", [_ENVELOPE, _PAYLOAD.upper()],
                         ids=["another-column", "the-same-column-in-another-case"])
def test_a_record_naming_another_column_cannot_undo_its_payload_columns_certification(tmp_path, monkeypatch,
                                                                                       envelope_id):
    """The payload column's own record certifies it `phi`, typed and described. A second record names another column in
    its envelope, or the payload column spelled in another case, and the payload column in its payload, stating only
    business names. Laid, the second stood in the first's place on the payload column, which kept none of what was
    certified, and the model rewrote all three. The ids are compared exactly: the overlay lays by the payload's id as
    written and the cache keeps the envelope's, so a case variant splits the record as surely as another name."""
    outcome = _outcome(tmp_path, monkeypatch, [
        _wire(_PAYLOAD, pii_level="phi", semantic_type="person_name", description=_CERTIFIED),
        _wire(_PAYLOAD, envelope_id=envelope_id, names=["청구인 성명"]),
    ])
    if isinstance(outcome, Snapshot):
        assert _meaning(outcome, _PAYLOAD) == ("phi", "person_name", _CERTIFIED)
    _assert_refused(outcome, ("column", envelope_id, _PAYLOAD))


def test_a_record_naming_a_column_in_its_envelope_lends_that_column_no_attestation(tmp_path, monkeypatch):
    """The envelope column is personal as profiled, and its own record, which no one attested, says it is not: such a
    record may not lower it. A second record, attested, names that column in its envelope and another in its payload.
    Its attestation was read as the envelope column's, so the unattested record lowered a personal column to none."""
    outcome = _outcome(tmp_path, monkeypatch, [
        _wire(_ENVELOPE, attested=False, pii_level="none"),
        _wire(_PAYLOAD, envelope_id=_ENVELOPE, description=_CERTIFIED),
    ], adjuster_name="pii")
    if isinstance(outcome, Snapshot):
        assert _column(outcome, _ENVELOPE).pii_level == "pii"
    _assert_refused(outcome, ("column", _ENVELOPE, _PAYLOAD))


def test_a_delta_record_naming_another_column_does_not_take_the_place_of_its_envelope_columns_record(
        tmp_path, monkeypatch):
    """The earlier pull cached the envelope column's own record: `phi`, typed and described. A delta then serves a
    record naming that column in its envelope and another in its payload. The record cache keeps one record per type
    and envelope id, so the delta's replaced the envelope column's, and the model rewrote what had been certified of
    it."""
    outcome = _outcome(tmp_path, monkeypatch,
                       cached=[_wire(_ENVELOPE, pii_level="phi", semantic_type="person_name", description=_CERTIFIED)],
                       served=[_wire(_PAYLOAD, envelope_id=_ENVELOPE, names=["청구인 성명"])])
    if isinstance(outcome, Snapshot):
        assert _meaning(outcome, _ENVELOPE) == ("phi", "person_name", _CERTIFIED)
    _assert_refused(outcome, ("column", _ENVELOPE, _PAYLOAD))


def test_a_delta_dimension_record_naming_another_dimension_does_not_unclassify_a_personal_column(
        tmp_path, monkeypatch):
    """The earlier pull cached a personal dimension over the claimant's name, `phi`: reading that column raw takes a
    `phi` clearance, and its values stay out of the value index. A delta then serves a dimension record naming that
    dimension in its envelope and another, over another column, in its payload. It replaced the personal dimension in
    the cache, and the claimant's name was read under no level at all."""
    outcome = _outcome(tmp_path, monkeypatch,
                       cached=[_record("dimension", _dimension("claimant_dim", "claimant_name", pii_level="phi"))],
                       served=[_record("dimension", _dimension("amount_dim", "claim_amount"),
                                       envelope_id="claimant_dim")])
    if isinstance(outcome, Snapshot):
        assert _column(outcome, _PAYLOAD).pii_levels() == frozenset({"phi"})
    _assert_refused(outcome, ("dimension", "claimant_dim", "amount_dim"))


def test_a_metric_record_naming_another_metric_does_not_read_an_imported_metric_as_certified(tmp_path, monkeypatch):
    """The operator imports a metric of their own, `claim_volume`, which nothing certified. A certified record lays a
    metric `unvetted_volume` and names `claim_volume` in its envelope. Its reference named the envelope's id, so the
    operator's metric read as certified and the one laid did not."""
    imported = Metric.model_validate(_metric("claim_volume", status="imported"))
    outcome = _outcome(tmp_path, monkeypatch, [_record("metric", _metric("unvetted_volume"),
                                                       envelope_id="claim_volume")], metrics=(imported,))
    if isinstance(outcome, Snapshot):
        assert "claim_volume" not in certified_metric_ids(outcome)
    _assert_refused(outcome, ("metric", "claim_volume", "unvetted_volume"))


# --- the contract ----------------------------------------------------------------------------------------------------


def _differing(exc: ValidationError) -> list[tuple[str, str, str]]:
    from mnemiq.contract.records import RecordIdsDiffer

    raised = [(detail.get("ctx") or {}).get("error") for detail in exc.errors()]
    return [(error.object_type, error.envelope_id, error.payload_id) for error in raised
            if isinstance(error, RecordIdsDiffer)]


@pytest.mark.parametrize("shape", ["as-served", "built-from-its-types"])
def test_the_contract_refuses_a_column_record_whose_envelope_and_payload_name_different_columns(shape):
    """Read from the wire or built from its types: the record is refused as one whose ids differ, so the pull can tell
    it from a record it cannot read. (A record that is wrong in some other way too: every type, below.)"""
    with pytest.raises(ValidationError) as refused:
        if shape == "built-from-its-types":
            CertifiedRecord(envelope=RecordEnvelope(object_type="column", object_id=_ENVELOPE, version="v1",
                                                    source_system="authored"),
                            payload=Column(id=_PAYLOAD, object_id="claims", name="claimant_name"))
        else:
            CertifiedRecord.model_validate(_wire(_PAYLOAD, envelope_id=_ENVELOPE))
    assert _differing(refused.value) == [("column", _ENVELOPE, _PAYLOAD)]


# A payload of each type that carries an id, as `/open` serves one, its id `payload`.
_PAYLOADS = {
    "column": {"id": "claims.claimant_name", "object_id": "claims", "name": "claimant_name"},
    "definition": {"id": "payload", "term": "claimant", "domain": "claims", "definition": "Who filed the claim."},
    "metric": _metric("payload"),
    "dimension": _dimension("payload", "claimant_name", pii_level="phi"),
    "relationship": {"id": "payload", "from": "claims", "to": "claims", "cardinality": "many_to_one",
                     "join_keys": [{"left": "claim_amount", "right": "claim_amount"}]},
    "concept_scheme": {"id": "payload", "label": "Claim status", "concepts": [{"id": "payload:open",
                                                                               "notation": "O", "pref_label": "Open"}]},
}


# For each such type, a field its payload's type will not read: the record is wrong besides its ids.
_MALFORMED = {"column": {"pii_level": ["phi"]}, "definition": {"definition": ["Who filed the claim."]},
              "metric": {"label": ["payload"]}, "dimension": {"pii_level": ["phi"]},
              "relationship": {"cardinality": ["many_to_one"]}, "concept_scheme": {"label": ["Claim status"]}}


def test_every_type_whose_payload_carries_an_id_is_held_to_it():
    """The cases below cover each such type, so a type that gains an id gains a case."""
    from mnemiq.contract.records import PAYLOAD_ID_TYPES

    assert set(_PAYLOADS) == set(_MALFORMED) == PAYLOAD_ID_TYPES


@pytest.mark.parametrize("object_type", sorted(_PAYLOADS))
def test_a_record_of_any_type_wrong_besides_its_ids_is_refused_as_one_whose_ids_differ(object_type, tmp_path,
                                                                                      monkeypatch):
    """The ids are read before the payload is, so a record whose payload is wrong in some other way too is refused as
    one whose ids differ, and refuses the set, rather than being dropped as unreadable."""
    payload = {**_PAYLOADS[object_type], **_MALFORMED[object_type]}
    other = f"other.{payload['id']}"
    with pytest.raises(ValidationError) as unreadable:
        CertifiedRecord.model_validate(_record(object_type, payload))
    assert _differing(unreadable.value) == [], "with its ids agreeing, the record is only unreadable"
    with pytest.raises(ValidationError) as refused:
        CertifiedRecord.model_validate(_record(object_type, payload, envelope_id=other))
    assert _differing(refused.value) == [(object_type, other, payload["id"])]

    _serve(monkeypatch, _page([_record(object_type, payload, envelope_id=other)], "t1"))
    _assert_refused(_outcome_of(fetch_certified_records, _settings(tmp_path)), (object_type, other, payload["id"]))


@pytest.mark.parametrize("object_type", sorted(_PAYLOADS))
def test_a_record_of_any_type_whose_ids_differ_is_refused_by_the_contract_and_the_pull(object_type, tmp_path,
                                                                                      monkeypatch):
    payload = _PAYLOADS[object_type]
    other = f"other.{payload['id']}"
    with pytest.raises(ValidationError) as refused:
        CertifiedRecord.model_validate(_record(object_type, payload, envelope_id=other))
    assert _differing(refused.value) == [(object_type, other, payload["id"])]

    agreeing = CertifiedRecord.model_validate(_record(object_type, payload))
    assert (agreeing.envelope.object_id, agreeing.payload.id) == (payload["id"], payload["id"])

    _serve(monkeypatch, _page([_record(object_type, payload, envelope_id=other)], "t1"))
    _assert_refused(_outcome_of(fetch_certified_records, _settings(tmp_path)), (object_type, other, payload["id"]))
    assert _sidecar(tmp_path) is None, "the refused set was cached"


def test_a_column_record_as_verity_serves_it_is_read_as_before():
    """The record Verity's own contract test has `/open` serve for an approved dictionary column: the envelope names the
    column as its payload does, `<table>.<column>`."""
    record = CertifiedRecord.model_validate({
        "envelope": {"object_type": "column", "object_id": "claim.status", "version": "sha256:1",
                     "source_system": "authored",
                     "provenance": {"status": "certified", "certifier": "steward@acme.example",
                                    "evidence_ref": "document.import_1/dictionary_claim_md#L1-L10"}},
        "payload": {"id": "claim.status", "object_id": "claim", "name": "status",
                    "description": "Where the claim is in its life.", "names": ["청구상태"]},
    })
    assert (record.envelope.object_id, record.payload.id) == ("claim.status", "claim.status")
    assert record.payload.model_fields_set == {"id", "object_id", "name", "description", "names"}


# --- the pull ----------------------------------------------------------------------------------------------------------


def _sidecar(tmp_path) -> bytes | None:
    path = tmp_path / "verity-watermark.json"
    return path.read_bytes() if path.exists() else None


def test_a_full_pull_holding_such_a_record_is_refused_and_caches_nothing(tmp_path, monkeypatch):
    _serve(monkeypatch, _page([_wire(_ENVELOPE, pii_level="phi"), _wire(_PAYLOAD, envelope_id=_ENVELOPE)], "t1"))
    _assert_refused(_outcome_of(fetch_certified_records, _settings(tmp_path)), ("column", _ENVELOPE, _PAYLOAD))
    assert _sidecar(tmp_path) is None, "the refused set was cached"


def test_a_refused_delta_records_such_a_record_and_the_corrected_set_lands_after_the_one_full_pull(tmp_path,
                                                                                                   monkeypatch):
    """Refused before it is merged, a delta caches nothing of what it served but such a record, recorded after the
    envelope column's own, which the cache holds readable under the same type and envelope id, with the watermark as it
    was, so the next pull asks again from the same watermark. The producer corrects the record, withdrawing it and
    certifying the payload column's own: the next delta serves that, and nothing under the envelope column's identity,
    so the one full pull is made for the cached record whose ids differ, and the corrected set it serves is laid and
    replaces the cache."""
    settings = _settings(tmp_path)
    own = _wire(_ENVELOPE, pii_level="phi", semantic_type="person_name", description=_CERTIFIED)
    corrected = _wire(_PAYLOAD, names=["청구인 성명"])
    asked = _serve(monkeypatch, _page([own], "t1"), _page([_wire(_PAYLOAD, envelope_id=_ENVELOPE)], "t2"),
                   _page([corrected], "t3"), _page([own, corrected], "t4"))
    fetch_certified_records(settings)
    cached = _sidecar(tmp_path)
    _assert_refused(_outcome_of(fetch_certified_records, settings), ("column", _ENVELOPE, _PAYLOAD))
    _recorded(tmp_path, settings, cached, _wire(_PAYLOAD, envelope_id=_ENVELOPE))

    certified = fetch_certified_records(settings)
    assert ["since=t1" in url for url in asked] == [False, True, True, False], "the delta, then the one full pull"
    assert sorted((r.envelope.object_id, r.payload.id) for r in certified.records) == [
        (_ENVELOPE, _ENVELOPE), (_PAYLOAD, _PAYLOAD)]
    enriched = _enriched(certified)
    assert _meaning(enriched, _ENVELOPE) == ("phi", "person_name", _CERTIFIED)
    assert _column(enriched, _PAYLOAD).names == ["청구인 성명"]


def _cache_holding(settings, *records: dict, hours_ago: float = 0) -> None:
    """A record cache written `hours_ago` (an engine before this check, for a record whose ids differ), holding
    `records`, its watermark `t1`."""
    from datetime import datetime, timedelta, timezone

    from mnemiq.enrichment.certified import _write_cache

    synced_at = (datetime.now(timezone.utc) - timedelta(hours=hours_ago)).isoformat()
    _write_cache(settings.verity_watermark_path, settings.verity_records_url, list(records), watermark="t1",
                 synced_at=synced_at)


def test_a_cached_set_holding_such_a_record_is_refused_rather_than_served(tmp_path, monkeypatch):
    """A cache an engine wrote before this check may hold such a record. When the delta and then the one full pull
    both fail, the cached set is what would be served, and it is refused as a pulled one is, saying the record is the
    cache's and how the cache clears. No third request is made."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _wire(_PAYLOAD, envelope_id=_ENVELOPE, pii_level="phi"))
    cached = _sidecar(tmp_path)
    asked = _serve(monkeypatch, urllib.error.URLError("verity is down"), urllib.error.URLError("verity is down"))
    _assert_refused(_outcome_of(fetch_certified_records, settings), ("column", _ENVELOPE, _PAYLOAD),
                    cache=settings.verity_watermark_path)
    assert ["since=t1" in url for url in asked] == [True, False], "one delta, then one full pull, and no more"
    assert _sidecar(tmp_path) == cached


def test_a_cached_record_no_delta_can_withdraw_is_replaced_by_one_full_pull(tmp_path, monkeypatch):
    """The producer corrected the record by withdrawing it and certifying the column's own. A delta replaces a cached
    record it serves under the same type and envelope id, but a withdrawal is invisible to one: within the re-sync
    window every delta pull would merge onto the cached record and be refused. So the pull asks once more, in full,
    and lays what that serves, replacing the cache."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _wire(_PAYLOAD, envelope_id=_ENVELOPE, pii_level="phi"))
    asked = _serve(monkeypatch, _page([], "t2"), _page([_wire(_PAYLOAD, pii_level="phi")], "t3"))
    certified = fetch_certified_records(settings)
    assert ["since=t1" in url for url in asked] == [True, False], "one delta, then one full pull"
    assert [(r.envelope.object_id, r.payload.id) for r in certified.records] == [(_PAYLOAD, _PAYLOAD)]
    assert _column(_enriched(certified), _PAYLOAD).pii_level == "phi"
    assert [r["envelope"]["object_id"] for r in json.loads(_sidecar(tmp_path))["sources"][
        settings.verity_records_url]["records"]] == [_PAYLOAD], "the cache was not replaced"


def test_a_cached_record_the_full_pull_cannot_replace_is_refused_as_the_caches(tmp_path, monkeypatch):
    """The delta is read and the full pull then fails: the record is still the cache's, and refused saying so."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _wire(_PAYLOAD, envelope_id=_ENVELOPE, pii_level="phi"))
    _serve(monkeypatch, _page([], "t2"), urllib.error.URLError("verity is down"))
    _assert_refused(_outcome_of(fetch_certified_records, settings), ("column", _ENVELOPE, _PAYLOAD),
                    cache=settings.verity_watermark_path)


def test_a_cached_record_the_full_pull_still_serves_is_refused_as_served(tmp_path, monkeypatch):
    """Where the full pull still serves the record, it is Verity's, and refused as one the pull served."""
    settings = _settings(tmp_path)
    mismatched = _wire(_PAYLOAD, envelope_id=_ENVELOPE, pii_level="phi")
    _cache_holding(settings, mismatched)
    cached = _sidecar(tmp_path)
    asked = _serve(monkeypatch, _page([], "t2"), _page([mismatched], "t3"))
    _assert_refused(_outcome_of(fetch_certified_records, settings), ("column", _ENVELOPE, _PAYLOAD))
    assert len(asked) == 2, "one delta, then one full pull, and no more"
    assert _sidecar(tmp_path) == cached


def test_a_set_with_such_a_record_served_and_another_only_cached_is_refused_without_a_full_pull(tmp_path, monkeypatch):
    """One such record is the cache's alone, and the delta serves another: Verity serves one now, so no full pull could
    lay the set. It is refused after the one request, naming both, and the cache is left as it was."""
    settings = _settings(tmp_path)
    cached_only = _wire(_PAYLOAD, envelope_id=_ENVELOPE, pii_level="phi")
    served = _wire("claims.claim_amount", envelope_id="claims.policy_ref")
    _cache_holding(settings, cached_only)
    cached = _sidecar(tmp_path)
    asked = _serve(monkeypatch, _page([served], "t2"), _page([], "t3"))
    _assert_refused(_outcome_of(fetch_certified_records, settings), ("column", _ENVELOPE, _PAYLOAD),
                    ("column", "claims.policy_ref", "claims.claim_amount"))
    assert len(asked) == 1 and "since=t1" in asked[0], "a full pull was made"
    assert _sidecar(tmp_path) == cached


def test_the_refusal_names_every_such_record_by_its_ids_and_quotes_nothing_they_state(tmp_path, monkeypatch, caplog):
    """Read to the end before it is refused, so every such record is named at once, by its two ids, sorted. A record can
    state a column's codes, which are its values; neither they nor its description reach the message or the log."""
    other = ("column", "claims.claim_amount", "claims.adjuster_name")
    stated = {"description": "Certified: KIM-0193 is the claimant on file.",
              "coded_values": [{"code": "KIM-0193", "meaning": "Kim Minji"}]}
    _serve(monkeypatch, _page([
        _wire(_PAYLOAD, envelope_id=_ENVELOPE, **stated),
        _wire("claims.claimant_name"),
        _wire(other[2], envelope_id=other[1], **stated),
        _record("dimension", _dimension("amount_dim", "claim_amount", pii_level="pii"), envelope_id="claimant_dim"),
        {"envelope": {"object_type": "column", "object_id": "claims.unreadable", "version": "v1",
                      "source_system": "authored"}, "payload": {"id": "claims.unreadable"}},
    ], "t1"))
    outcome = _outcome_of(fetch_certified_records, _settings(tmp_path))
    _assert_refused(outcome, ("column", _ENVELOPE, _PAYLOAD), other, ("dimension", "claimant_dim", "amount_dim"))
    for value in ("KIM-0193", "Kim Minji", stated["description"]):
        assert value not in str(outcome) and value not in caplog.text


def _outcome_of(fetch, settings):
    try:
        return fetch(settings)
    except Exception as refused:  # noqa: BLE001 -- as `_outcome`
        return refused


# --- the pull's edge paths -------------------------------------------------------------------------------------------
# Each read as a claim against the pull: what it served that it must not lay, and what it must not take for a page.


def _own() -> dict:
    """The envelope column's own record, its ids agreeing: phi, typed and described."""
    return _wire(_ENVELOPE, pii_level="phi", semantic_type="person_name", description=_CERTIFIED)


def test_a_pull_that_served_such_a_record_and_then_failed_is_refused_not_served_from_the_cache(tmp_path, monkeypatch):
    """The delta's first page serves a record whose ids differ, and its second page fails. The pull is incomplete, and
    an incomplete pull serves the cache; but Verity has served such a record, so the set is refused, as a served one,
    and the record is recorded after the cached one, its watermark as it was."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _own())
    cached = _sidecar(tmp_path)
    _serve(monkeypatch, {"records": [_wire(_PAYLOAD, envelope_id=_ENVELOPE)], "watermark": "t2", "next_cursor": "c2"},
           urllib.error.URLError("verity is down"))
    _assert_refused(_outcome_of(fetch_certified_records, settings), ("column", _ENVELOPE, _PAYLOAD))
    _recorded(tmp_path, settings, cached, _wire(_PAYLOAD, envelope_id=_ENVELOPE))


def test_a_delta_serving_such_a_record_and_then_another_under_its_identity_is_refused(tmp_path, monkeypatch):
    """The delta serves a record whose ids differ and then, under the same type and envelope id, one whose ids agree.
    The cache keeps the last record for an identity, so the first would be merged away unread and the watermark would
    pass it; every record a delta serves is read first, so the set is refused, the record whose ids differ is recorded
    after the cached one, and the cache keeps its watermark."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _own())
    cached = _sidecar(tmp_path)
    _serve(monkeypatch, _page([_wire(_PAYLOAD, envelope_id=_ENVELOPE), _own()], "t2"))
    _assert_refused(_outcome_of(fetch_certified_records, settings), ("column", _ENVELOPE, _PAYLOAD))
    _recorded(tmp_path, settings, cached, _wire(_PAYLOAD, envelope_id=_ENVELOPE))


def test_a_delta_serving_a_cached_records_correction_under_its_identity_repairs_it(tmp_path, monkeypatch):
    """The cache holds a record whose ids differ, and the delta serves the correction under its type and envelope id.
    The delta replaces it, so the set holds no such record and is laid, after the one request."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _wire(_PAYLOAD, envelope_id=_ENVELOPE, pii_level="phi"))
    asked = _serve(monkeypatch, _page([_own()], "t2"))
    certified = fetch_certified_records(settings)
    assert len(asked) == 1
    assert [(r.envelope.object_id, r.payload.id) for r in certified.records] == [(_ENVELOPE, _ENVELOPE)]
    assert _meaning(_enriched(certified), _ENVELOPE) == ("phi", "person_name", _CERTIFIED)


# A JSON answer that is not a page of records: no `records`, or one that is not a list, or not an object at all.
_NOT_A_PAGE = {"an-error-object": {"status": "error"}, "records-null": {"records": None, "next_cursor": None},
               "records-a-string": {"records": "none", "next_cursor": None}, "a-list": []}


@pytest.mark.parametrize("answer", list(_NOT_A_PAGE.values()), ids=list(_NOT_A_PAGE))
def test_an_answer_with_no_list_of_records_does_not_empty_the_cache_on_the_one_full_pull(tmp_path, monkeypatch,
                                                                                         answer):
    """The cache holds a record whose ids differ, and the one full pull is answered with something that is not a page
    of records. Taken for a complete empty page, it would replace the cache with nothing and lay nothing certified; it
    is a page that failed, so the cache is kept and its record refused, naming the cache."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _wire(_PAYLOAD, envelope_id=_ENVELOPE, pii_level="phi"), _wire("claims.claim_amount"))
    cached = _sidecar(tmp_path)
    _serve(monkeypatch, _page([], "t2"), answer)
    outcome = _outcome_of(fetch_certified_records, settings)
    assert _sidecar(tmp_path) == cached, "the cache was replaced"
    _assert_refused(outcome, ("column", _ENVELOPE, _PAYLOAD), cache=settings.verity_watermark_path)


@pytest.mark.parametrize("answer", list(_NOT_A_PAGE.values()), ids=list(_NOT_A_PAGE))
def test_an_answer_with_no_list_of_records_does_not_empty_the_cache_on_a_full_re_sync(tmp_path, monkeypatch, answer):
    """No record's ids differ here. The re-sync window has passed, so the pull is a full one, and it is answered with
    something that is not a page of records: the pull is incomplete, and the cached set is served and kept."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _own(), hours_ago=25)
    cached = _sidecar(tmp_path)
    _serve(monkeypatch, answer)
    certified = fetch_certified_records(settings)
    assert _sidecar(tmp_path) == cached, "the cache was replaced"
    assert certified.available and [r.envelope.object_id for r in certified.records] == [_ENVELOPE]


@pytest.mark.parametrize("answer", list(_NOT_A_PAGE.values()), ids=list(_NOT_A_PAGE))
def test_an_answer_with_no_list_of_records_is_no_corpus_on_a_first_pull(tmp_path, monkeypatch, answer):
    """With nothing cached, such an answer leaves the deployment with no corpus it read: unavailable, nothing cached."""
    settings = _settings(tmp_path)
    _serve(monkeypatch, answer)
    certified = fetch_certified_records(settings)
    assert not certified.available and certified.records == []
    assert _sidecar(tmp_path) is None


def test_a_failed_delta_with_a_record_of_the_cache_alone_asks_once_in_full(tmp_path, monkeypatch):
    """The cache holds a record whose ids differ, and the delta fails. A failed delta shows nothing Verity serves now,
    so the one full pull is made, as after a delta that completed; it serves the corrected set, which is laid and
    replaces the cache."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _wire(_PAYLOAD, envelope_id=_ENVELOPE, pii_level="phi"))
    asked = _serve(monkeypatch, urllib.error.URLError("verity is down"), _page([_own()], "t3"))
    certified = fetch_certified_records(settings)
    assert ["since=t1" in url for url in asked] == [True, False], "one delta, then one full pull"
    assert [(r.envelope.object_id, r.payload.id) for r in certified.records] == [(_ENVELOPE, _ENVELOPE)]
    assert [r["envelope"]["object_id"] for r in json.loads(_sidecar(tmp_path))["sources"][
        settings.verity_records_url]["records"]] == [_ENVELOPE]


# A payload id present beside a string envelope id that is not the same string: a number, or a container whose contents
# a refusal must not quote; an envelope id that is not a string beside a string payload id; and two equal ids that are
# not strings. Each with the two ids as the refusal names them.
_NOT_THE_SAME_STRING = {
    "payload-id-a-number": (_PAYLOAD, 7, (_PAYLOAD, "<int 7>")),
    "payload-id-a-mapping": (_PAYLOAD, {"code": "KIM-0193"}, (_PAYLOAD, "<dict>")),
    "payload-id-a-list": (_PAYLOAD, ["KIM-0193"], (_PAYLOAD, "<list>")),
    "envelope-id-a-number": (7, _PAYLOAD, ("<int 7>", _PAYLOAD)),
    "both-ids-the-same-number": (7, 7, ("<int 7>", "<int 7>")),
    # An id key present with a null value is present: null is not a string.
    "payload-id-null": (_PAYLOAD, None, (_PAYLOAD, "<NoneType>")),
    "envelope-id-null": (None, _PAYLOAD, ("<NoneType>", _PAYLOAD)),
    "both-ids-null": (None, None, ("<NoneType>", "<NoneType>")),
}


@pytest.mark.parametrize("case", list(_NOT_THE_SAME_STRING.values()), ids=list(_NOT_THE_SAME_STRING))
def test_two_ids_that_are_not_the_same_string_refuse_the_set(tmp_path, monkeypatch, caplog, case):
    """Present in both places and not one string, the ids differ, whatever else they are: the set is refused, not the
    record dropped as unreadable while the rest is laid and the raw record cached. A non-string id is named by its type,
    a number with its value, a container never by its contents."""
    envelope_id, payload_id, names = case
    record = _wire(_PAYLOAD, pii_level="phi")
    record["envelope"]["object_id"], record["payload"]["id"] = envelope_id, payload_id
    _serve(monkeypatch, _page([record, _own()], "t1"))
    outcome = _outcome_of(fetch_certified_records, _settings(tmp_path))
    _assert_refused(outcome, ("column", *names))
    assert _sidecar(tmp_path) is None, "the set was cached"
    assert "KIM-0193" not in str(outcome) and "KIM-0193" not in caplog.text


@pytest.mark.parametrize("envelope_id", [{"code": "KIM-0193"}, ["KIM-0193"]], ids=["a-mapping", "a-list"])
def test_a_delta_serving_a_record_whose_envelope_id_is_a_container_is_refused_as_served(tmp_path, monkeypatch, caplog,
                                                                                       envelope_id):
    """The delta serves a record whose envelope id is a container, beside a string payload id: its ids are not one
    string, so the set is refused as served, before the delta's records are merged onto the cache, after the one
    request. The cache is left as it was, and the id is named by its type, never its contents."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _own())
    cached = _sidecar(tmp_path)
    record = _wire(_PAYLOAD, pii_level="phi")
    record["envelope"]["object_id"] = envelope_id
    asked = _serve(monkeypatch, _page([record], "t2"))
    outcome = _outcome_of(fetch_certified_records, settings)
    _assert_refused(outcome, ("column", f"<{type(envelope_id).__name__}>", _PAYLOAD))
    assert len(asked) == 1 and "since=t1" in asked[0], "not refused after the one delta request"
    assert _sidecar(tmp_path) == cached, "the refused delta was cached"
    assert "KIM-0193" not in str(outcome) and "KIM-0193" not in caplog.text


def test_a_delta_that_serves_a_cached_records_correction_and_then_fails_leaves_it_to_the_one_full_pull(tmp_path,
                                                                                                     monkeypatch):
    """The cache holds a record whose ids differ; the delta's first page serves its correction under its type and
    envelope id, and its second page fails. An incomplete delta replaces nothing, so the record is still the cache's,
    and the one full pull is made: it serves the corrected set, which is laid and replaces the cache."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _wire(_PAYLOAD, envelope_id=_ENVELOPE, pii_level="phi"))
    asked = _serve(monkeypatch, {"records": [_own()], "watermark": "t2", "next_cursor": "c2"},
                   urllib.error.URLError("verity is down"), _page([_own()], "t3"))
    certified = fetch_certified_records(settings)
    assert ["since=t1" in url for url in asked] == [True, True, False], "the delta's two pages, then one full pull"
    assert [(r.envelope.object_id, r.payload.id) for r in certified.records] == [(_ENVELOPE, _ENVELOPE)]
    assert [r["envelope"]["object_id"] for r in json.loads(_sidecar(tmp_path))["sources"][
        settings.verity_records_url]["records"]] == [_ENVELOPE]


@pytest.mark.parametrize("absent", ["payload-id", "envelope-id"])
def test_an_id_key_that_is_absent_is_not_two_ids_that_differ(tmp_path, monkeypatch, absent):
    """One of the two ids missing altogether is not two ids that differ, and refuses nothing. Without its payload id the
    record cannot be read, so it is dropped and named as unreadable, and the rest of the set is laid, as before. Without
    its envelope id, its type and envelope id cannot be read, so its page is a page that failed (below), and a first
    pull has no corpus."""
    record = _wire(_PAYLOAD, pii_level="phi")
    if absent == "payload-id":
        del record["payload"]["id"]
    else:
        del record["envelope"]["object_id"]
    _serve(monkeypatch, _page([record, _own()], "t1"))
    certified = _outcome_of(fetch_certified_records, _settings(tmp_path))
    assert isinstance(certified, CertifiedSet), f"the pull raised {type(certified).__name__}"
    if absent == "payload-id":
        assert certified.available and [r.payload.id for r in certified.records] == [_ENVELOPE]
        assert len(certified.skipped) == 1
    else:
        assert not certified.available and certified.records == [] and _sidecar(tmp_path) is None


# A continuation that is neither a string nor absent, null or empty: what a malformed answer could carry.
_NOT_A_CONTINUATION = {"a-list": [], "a-mapping": {}, "false": False, "zero": 0}


@pytest.mark.parametrize("continuation", list(_NOT_A_CONTINUATION.values()), ids=list(_NOT_A_CONTINUATION))
def test_a_continuation_that_is_not_a_string_is_a_page_that_failed(tmp_path, monkeypatch, continuation):
    """The re-sync window has passed, so the pull is a full one, and its page carries a `next_cursor` that is not a
    string. Taken for the last page, it would replace the cache with what the page held; it is a page that failed, so
    the cached set is served and kept."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _own(), hours_ago=25)
    cached = _sidecar(tmp_path)
    _serve(monkeypatch, {"records": [], "watermark": "t2", "next_cursor": continuation})
    certified = fetch_certified_records(settings)
    assert _sidecar(tmp_path) == cached, "the cache was replaced"
    assert certified.available and [r.envelope.object_id for r in certified.records] == [_ENVELOPE]


@pytest.mark.parametrize("continuation", list(_NOT_A_CONTINUATION.values()), ids=list(_NOT_A_CONTINUATION))
def test_a_page_whose_continuation_is_not_a_string_is_still_read_for_ids(tmp_path, monkeypatch, continuation):
    """The page failed, and the records it served are still read for their ids: one whose ids differ refuses the set,
    and is recorded after the cached record under its type and envelope id."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _own())
    cached = _sidecar(tmp_path)
    _serve(monkeypatch, {"records": [_wire(_PAYLOAD, envelope_id=_ENVELOPE)], "watermark": "t2",
                         "next_cursor": continuation})
    _assert_refused(_outcome_of(fetch_certified_records, settings), ("column", _ENVELOPE, _PAYLOAD))
    _recorded(tmp_path, settings, cached, _wire(_PAYLOAD, envelope_id=_ENVELOPE))


@pytest.mark.parametrize("last", [{"next_cursor": None}, {}, {"next_cursor": ""}], ids=["null", "absent", "empty"])
def test_a_last_page_ends_the_pull_and_a_string_continues_it(tmp_path, monkeypatch, last):
    """Verity pages with `next_cursor` the next offset, as a string, and ends with it null; a page without one, or with
    an empty one, ends the pull too. The first page here is empty and continues; the last is read and the set laid."""
    settings = _settings(tmp_path)
    asked = _serve(monkeypatch, {"records": [], "watermark": None, "next_cursor": "500"},
                   {"records": [_own(), _wire(_PAYLOAD)], "watermark": "t1", **last})
    certified = fetch_certified_records(settings)
    assert len(asked) == 2 and "cursor=500" in asked[1]
    assert certified.available and sorted(r.payload.id for r in certified.records) == [_ENVELOPE, _PAYLOAD]
    assert len(_cached_entry(tmp_path, settings)["records"]) == 2


def test_an_empty_delta_lays_the_cached_set(tmp_path, monkeypatch):
    """A delta Verity answers with nothing new, as it does: the cached set is laid, after the one request."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _own())
    asked = _serve(monkeypatch, {"status": "ok", "records": [], "watermark": None, "next_cursor": None})
    certified = fetch_certified_records(settings)
    assert len(asked) == 1 and "since=t1" in asked[0]
    assert certified.available and [r.envelope.object_id for r in certified.records] == [_ENVELOPE]


# A records URL carrying a parameter the pull sets itself, as Verity reads a query: `&`-separated, escapes decoded.
_PRESET = {"since": "since=t0", "cursor": "cursor=500", "since-empty-after-another": "tenant=acme&since=",
           "since-escaped": "%73ince=t0"}


@pytest.mark.parametrize("query", list(_PRESET.values()), ids=list(_PRESET))
def test_a_records_url_carrying_since_or_cursor_is_refused_before_the_cache_is_read(tmp_path, monkeypatch, caplog,
                                                                                     query):
    """The pull sets `since` and `cursor` itself: a full pull sends neither, and a delta sends its watermark. One
    already in the records URL would be sent on every page, so the one full pull made for a record of the cache alone
    could be answered as a delta and replace the cache with it. The URL is refused, naming the setting, before anything
    is asked or the cache read or written: nothing certified, and the cache as it was."""
    settings = Settings(verity_records_url=f"https://v/api/semantic/records/open?{query}",
                        verity_watermark_path=str(tmp_path / "verity-watermark.json"))
    _cache_holding(settings, _wire(_PAYLOAD, envelope_id=_ENVELOPE, pii_level="phi"), _wire("claims.claim_amount"))
    cached = _sidecar(tmp_path)
    asked = _serve(monkeypatch, _page([], "t2"), _page([], "t3"))
    certified = _outcome_of(fetch_certified_records, settings)
    assert asked == [], "the pull asked Verity"
    assert isinstance(certified, CertifiedSet) and not certified.available and certified.records == []
    assert _sidecar(tmp_path) == cached
    assert "verity_records_url" in caplog.text and "`since` and `cursor`" in caplog.text
    assert "no certified set" in caplog.text and "local-only" not in caplog.text, "the warning misstates what follows"


def test_a_records_url_with_other_parameters_is_pulled_with_them(tmp_path, monkeypatch):
    """Other query parameters are the operator's, and every page carries them beside the pull's own."""
    settings = Settings(verity_records_url="https://v/api/semantic/records/open?tenant=acme&cursor_style=offset",
                        verity_watermark_path=str(tmp_path / "verity-watermark.json"))
    asked = _serve(monkeypatch, _page([_own()], "t1"), _page([], "t2"))
    fetch_certified_records(settings)
    certified = fetch_certified_records(settings)
    assert [r.envelope.object_id for r in certified.records] == [_ENVELOPE]
    assert all("tenant=acme&cursor_style=offset" in url for url in asked) and "since=" not in asked[0]
    assert "since=t1" in asked[1]


def test_a_cached_record_whose_ids_differ_beside_another_under_its_identity_asks_once_in_full(tmp_path, monkeypatch):
    """A cache an earlier engine wrote can hold two records under one type and envelope id, here such a record and then
    the envelope column's own. The merge keeps one record per identity, so the first would be dropped unread; it is read
    before the merge, and as the delta served nothing in its place, the one full pull is made and replaces the cache."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _wire(_PAYLOAD, envelope_id=_ENVELOPE, pii_level="phi"), _own())
    asked = _serve(monkeypatch, _page([], "t2"), _page([_own()], "t3"))
    certified = fetch_certified_records(settings)
    assert ["since=t1" in url for url in asked] == [True, False], "one delta, then one full pull"
    assert [(r.envelope.object_id, r.payload.id) for r in certified.records] == [(_ENVELOPE, _ENVELOPE)]
    assert [r["envelope"]["object_id"] for r in _cached_entry(tmp_path, settings)["records"]] == [_ENVELOPE]


def test_a_delta_serving_a_record_in_the_place_of_a_cached_one_whose_ids_differ_repairs_it(tmp_path, monkeypatch):
    """The same cache, and the delta serves the correction under its type and envelope id: it takes the place of both
    cached records, so the set is laid after the one request."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _wire(_PAYLOAD, envelope_id=_ENVELOPE, pii_level="phi"), _own())
    asked = _serve(monkeypatch, _page([_own()], "t2"))
    certified = fetch_certified_records(settings)
    assert len(asked) == 1
    assert [(r.envelope.object_id, r.payload.id) for r in certified.records] == [(_ENVELOPE, _ENVELOPE)]


@pytest.mark.parametrize("completes", [True, False], ids=["the-delta-completes", "the-delta-then-fails"])
def test_a_delta_serving_such_a_record_is_refused_naming_those_the_cache_holds(tmp_path, monkeypatch, completes):
    """The cache holds such a record beside another under its identity, and the delta serves another such record,
    whether or not it then completes: refused as served, naming the cache's too, the cache left as it was."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _wire(_PAYLOAD, envelope_id=_ENVELOPE, pii_level="phi"), _own())
    cached = _sidecar(tmp_path)
    served = _wire("claims.claim_amount", envelope_id="claims.policy_ref")
    pages = ([_page([served], "t2")] if completes else
             [{"records": [served], "watermark": "t2", "next_cursor": "c2"}, urllib.error.URLError("verity is down")])
    asked = _serve(monkeypatch, *pages)
    _assert_refused(_outcome_of(fetch_certified_records, settings), ("column", _ENVELOPE, _PAYLOAD),
                    ("column", "claims.policy_ref", "claims.claim_amount"))
    assert len(asked) == len(pages) and _sidecar(tmp_path) == cached


# --- a record the pull cannot read -----------------------------------------------------------------------------------
# A record whose type and envelope id can be read, and which cannot be read otherwise, is dropped and named as
# unreadable, and the rest of the set is laid, where this engine holds no readable version of it: none in the record
# cache under its type and envelope id, and none earlier in the pull (below, where it does). It repairs no cached record
# whose ids differ. A record whose type and envelope id cannot be read cannot be matched to any record it would replace
# or withdraw, so the page holding it is a page that failed. Reading either for its ids must not stop the pull.


def _cached_entry(tmp_path, settings) -> dict:
    return json.loads(_sidecar(tmp_path))["sources"][settings.verity_records_url]


def _cache_entry_at(directory, settings) -> dict:
    """The record cache's entry for the records URL, its file in `directory`."""
    return json.loads((directory / "verity-watermark.json").read_text())["sources"][settings.verity_records_url]


def _type_unreadable() -> dict:
    """The envelope column's own record, its type given as a list: a record whose type cannot be read."""
    record = _own()
    record["envelope"]["object_type"] = ["column"]
    return record


def _unreadable_as(shape: str, record: dict) -> dict:
    """`record` as a producer could serve a version of it that this engine cannot read, under its own type and envelope
    id: a level given as a list, no payload id, or a payload that is not an object."""
    record = json.loads(json.dumps(record))
    if shape == "a-level-that-is-a-list":
        record["payload"]["pii_level"] = [record["payload"]["pii_level"]]
    elif shape == "no-payload-id":
        del record["payload"]["id"]
    else:
        record["payload"] = json.dumps(record["payload"])
    return record


_UNREADABLE = ("a-level-that-is-a-list", "no-payload-id", "a-payload-that-is-not-an-object")


@pytest.mark.parametrize("shape", _UNREADABLE)
def test_an_unreadable_record_a_delta_serves_in_the_place_of_a_cached_one_whose_ids_differ_is_no_repair(
        tmp_path, monkeypatch, shape):
    """The cache holds a record whose ids differ, and the delta completes, serving under its type and envelope id a
    record that cannot be read. Taken for the cached record's repair, it took its place, was dropped as unreadable and
    passed by the watermark, and the envelope column was read under no certified level at all. A cached record whose ids
    differ is repaired only by the delta's last record under its identity reading with agreeing ids, so the one full
    pull is made, before the cache is written, and what it serves is laid and replaces the cache."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _wire(_PAYLOAD, envelope_id=_ENVELOPE, pii_level="phi"))
    asked = _serve(monkeypatch, _page([_unreadable_as(shape, _own())], "t2"), _page([_own()], "t3"))
    certified = fetch_certified_records(settings)
    assert ["since=t1" in url for url in asked] == [True, False], "one delta, then one full pull"
    assert _meaning(_enriched(certified), _ENVELOPE) == ("phi", "person_name", _CERTIFIED)
    entry = _cached_entry(tmp_path, settings)
    assert ([r["envelope"]["object_id"] for r in entry["records"]], entry["watermark"]) == ([_ENVELOPE], "t3")


@pytest.mark.parametrize("order", ["an-unreadable-one-then-the-correction", "the-correction-then-an-unreadable-one"])
def test_a_cached_record_whose_ids_differ_is_repaired_by_a_correction_and_refused_by_an_unreadable_version_after_it(
        tmp_path, monkeypatch, order):
    """The delta serves the cached record's correction and a version that cannot be read, under the same type and
    envelope id. Served after the unreadable one, the correction is the delta's last record under them, and repairs the
    record after the one request. Served before it, the correction is a readable version the pull holds, and the version
    after it is the one Verity certifies now, which this engine cannot read: the set is refused as served, after the one
    request, naming it and the cache's record whose ids differ, and the cache is left as it was."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _wire(_PAYLOAD, envelope_id=_ENVELOPE, pii_level="phi"))
    cached = _sidecar(tmp_path)
    unreadable = _unreadable_as("no-payload-id", _own())
    served = [unreadable, _own()] if order.startswith("an-unreadable") else [_own(), unreadable]
    asked = _serve(monkeypatch, _page(served, "t2"), _page([_own()], "t3"))
    outcome = _outcome_of(fetch_certified_records, settings)
    assert len(asked) == 1
    if order.startswith("an-unreadable"):
        assert _meaning(_enriched(outcome), _ENVELOPE) == ("phi", "person_name", _CERTIFIED)
    else:
        _assert_refused(outcome, ("column", _ENVELOPE, _PAYLOAD), unreadable=[("column", _ENVELOPE)])
        assert _sidecar(tmp_path) == cached


def test_an_unreadable_record_in_the_place_of_a_cached_one_whose_ids_differ_then_a_failed_full_pull_is_refused(
        tmp_path, monkeypatch):
    """The delta serves an unreadable record in the place of the cached record whose ids differ, and the one full pull
    fails: the record is still the cache's, and the set is refused naming the cache, which is left as it was, its
    watermark included."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _wire(_PAYLOAD, envelope_id=_ENVELOPE, pii_level="phi"))
    cached = _sidecar(tmp_path)
    _serve(monkeypatch, _page([_unreadable_as("no-payload-id", _own())], "t2"), urllib.error.URLError("verity is down"))
    _assert_refused(_outcome_of(fetch_certified_records, settings), ("column", _ENVELOPE, _PAYLOAD),
                    cache=settings.verity_watermark_path)
    assert _sidecar(tmp_path) == cached


def test_the_full_pull_serving_the_unreadable_record_again_lays_the_rest_and_names_it(tmp_path, monkeypatch):
    """The one full pull is read as any full pull is. Where it serves the unreadable record again, this engine holds no
    readable version of it (the cache's record whose ids differ is none, and can never be laid), so the record is
    dropped and named as unreadable, the rest of the set is laid, and the full pull replaces the cache."""
    settings = _settings(tmp_path)
    other = _wire(_PAYLOAD, pii_level="pii")
    _cache_holding(settings, _wire(_PAYLOAD, envelope_id=_ENVELOPE, pii_level="phi"))
    unreadable = _unreadable_as("no-payload-id", _own())
    asked = _serve(monkeypatch, _page([unreadable], "t2"), _page([unreadable, other], "t3"))
    certified = fetch_certified_records(settings)
    assert len(asked) == 2
    assert [r.payload.id for r in certified.records] == [_PAYLOAD]
    assert certified.skipped == (f"column:{_ENVELOPE}",)
    assert _cached_entry(tmp_path, settings)["watermark"] == "t3"


@pytest.mark.parametrize("served", ["a-readable-version", "and-a-record-it-cannot-read-and-holds-nowhere"])
def test_a_full_re_sync_still_withdraws_each_cached_record_it_does_not_serve(tmp_path, monkeypatch, served):
    """The full re-sync serves one of the three cached records, readable, and here beside it a record of another
    column that cannot be read and of which no readable version is held, which is dropped and named: the other two
    cached records are withdrawn, as before."""
    settings = _settings(tmp_path)
    other = _wire(_PAYLOAD, pii_level="pii")
    _cache_holding(settings, _own(), other, _wire("claims.claim_amount", pii_level="none"), hours_ago=25)
    held_nowhere = _unreadable_as("a-level-that-is-a-list", _wire("claims.policy_ref", pii_level="phi"))
    answer = [other] if served == "a-readable-version" else [other, held_nowhere]
    _serve(monkeypatch, _page(answer, "t9"))
    certified = fetch_certified_records(settings)
    assert [r.payload.id for r in certified.records] == [_PAYLOAD]
    assert certified.skipped == (() if served == "a-readable-version" else ("column:claims.policy_ref",))
    assert _cached_entry(tmp_path, settings)["records"] == answer


def test_a_delta_serving_a_readable_version_of_a_cached_record_replaces_it(tmp_path, monkeypatch):
    """A version that can be read takes the cached record's place, as before, and the record cache holds the records,
    their watermark and the time of the last full pull, and nothing else."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _own())
    newer = _wire(_ENVELOPE, pii_level="pii", description="Recertified.")
    _serve(monkeypatch, _page([newer], "t2"))
    certified = fetch_certified_records(settings)
    assert _meaning(_enriched(certified), _ENVELOPE)[::2] == ("pii", "Recertified.")
    assert certified.skipped == () and _cached_entry(tmp_path, settings)["records"] == [newer]
    assert sorted(_cached_entry(tmp_path, settings)) == ["records", "synced_at", "watermark"]


def test_an_unreadable_record_under_an_identity_the_cache_holds_nothing_readable_under_is_dropped_and_cached(
        tmp_path, monkeypatch, caplog):
    """With no readable version of it held, in the record cache or earlier in the pull, an unreadable record is dropped
    and named, the rest of the set laid, and the record cached as served, as before; the run says its column keeps the
    model's reading."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _own())
    unreadable = _unreadable_as("a-level-that-is-a-list", _wire(_PAYLOAD, pii_level="phi"))
    _serve(monkeypatch, _page([unreadable], "t2"))
    certified = fetch_certified_records(settings)
    assert [r.payload.id for r in certified.records] == [_ENVELOPE]
    assert certified.skipped == (f"column:{_PAYLOAD}",)
    _enriched(certified)
    assert "locally guessed" in caplog.text
    assert _cached_entry(tmp_path, settings)["records"] == [_own(), unreadable]


def _no_envelope_id() -> dict:
    record = _own()
    del record["envelope"]["object_id"]
    return record


# A served record whose type and envelope id cannot be read as two strings.
_UNIDENTIFIED = {
    "null": lambda: None,
    "a-string": lambda: "column claims.adjuster_name",
    "no-envelope": lambda: {"payload": _own()["payload"]},
    "an-envelope-that-is-a-string": lambda: {"envelope": "column", "payload": _own()["payload"]},
    "a-type-that-is-a-list": _type_unreadable,
    "no-envelope-id": _no_envelope_id,
}


@pytest.mark.parametrize("where", ["first", "after-a-readable-record"])
@pytest.mark.parametrize("pull", ["a-first-pull", "a-full-re-sync", "a-delta"])
@pytest.mark.parametrize("shape", list(_UNIDENTIFIED))
def test_a_page_holding_a_record_whose_type_and_envelope_id_cannot_be_read_is_a_page_that_failed(
        tmp_path, monkeypatch, caplog, shape, pull, where):
    """Such a record cannot be matched to any cached record it would replace or withdraw. Read as a page, a full
    re-sync answered with nothing else replaced the cache with nothing readable and called the set available, and a
    delta merged it under an identity of its own, or stopped the pull with a traceback. So the page fails: the pull is
    incomplete, the cache is served and kept as it was, its watermark included, and a first pull has no corpus. It is
    named by its count, never its contents."""
    settings = _settings(tmp_path)
    unidentified = _UNIDENTIFIED[shape]()
    # Wherever on the page the record sits: after a readable one, a page read by its first record alone would pass.
    served = [unidentified, _wire(_PAYLOAD)] if where == "first" else [_wire(_PAYLOAD), unidentified]
    if pull == "a-first-pull":
        answer = _page(served, "t1")
    elif pull == "a-full-re-sync":
        _cache_holding(settings, _own(), hours_ago=25)
        answer = {"records": [unidentified] if where == "first" else served, "next_cursor": None}
    else:
        _cache_holding(settings, _own())
        answer = _page(served, "t2")
    cached = _sidecar(tmp_path)
    asked = _serve(monkeypatch, answer)
    certified = _outcome_of(fetch_certified_records, settings)
    assert isinstance(certified, CertifiedSet), f"the pull raised {type(certified).__name__}"
    assert _sidecar(tmp_path) == cached, "the cache was written"
    if pull == "a-first-pull":
        assert not certified.available and certified.records == []
    else:
        assert certified.available and [r.payload.id for r in certified.records] == [_ENVELOPE]
    assert len(asked) == 1
    assert "1 record(s) whose type and envelope id cannot be read" in caplog.text
    assert "adjuster" not in caplog.text and _CERTIFIED not in caplog.text


# --- a version this engine cannot read of a record it holds readable -------------------------------------------------
# Verity serves the version of a record it certifies now. Where this engine cannot read it, and holds a readable version
# under the same type and envelope id, in the record cache or earlier in the same pull, laying the readable one would
# stand a superseded certification in the current one's place, its attestation free to lower a column's level, and
# dropping both would leave the record's columns to the model. So the set is refused, as served, whether or not the pull
# completes, and nothing is laid. Where the record cache holds the readable version, the version that cannot be read is
# recorded in it after the readable one, its watermark and the time of its last full pull as they were: the next pull
# asks again from there, and a run that cannot reach Verity reads the cache as one an earlier engine wrote that way.


def _x(level: str, **stated) -> dict:
    """The envelope column's own record at `level`, attested, typed and described."""
    return _wire(_ENVELOPE, pii_level=level, semantic_type="person_name", description=_CERTIFIED, **stated)


def _without_name(record: dict) -> dict:
    """A version of `record` this engine cannot read: its payload names no column."""
    record = json.loads(json.dumps(record))
    del record["payload"]["name"]
    return record


def _recorded(tmp_path, settings, cached: bytes, *versions: dict) -> None:
    """The record cache holds what it held before the refused pull (`cached`, its bytes then) and, after it, `versions`,
    the versions that refused the set, with its watermark and the time of its last full pull as they were."""
    before = json.loads(cached)["sources"][settings.verity_records_url]
    after = _cached_entry(tmp_path, settings)
    assert after["records"] == [*before["records"], *versions], "the version was not recorded after the readable one"
    assert (after["watermark"], after["synced_at"]) == (before["watermark"], before["synced_at"])


@pytest.mark.parametrize("shape", _UNREADABLE)
def test_a_delta_serving_a_version_it_cannot_read_of_a_cached_column_record_is_refused(tmp_path, monkeypatch, caplog,
                                                                                      shape):
    """The cache holds the column's record, `phi`, typed and described, and a delta serves a version of it that cannot
    be read. Taken in the cached record's place, it was dropped and the column read under the model's level; kept in
    its place, the cached record stood for a version it is not. The set is refused after the one request, naming the
    record by its type and envelope id and quoting nothing it states, and the version is recorded in the cache after
    the cached one, its watermark as it was."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _own(), _wire(_PAYLOAD, pii_level="pii"))
    cached = _sidecar(tmp_path)
    asked = _serve(monkeypatch, _page([_unreadable_as(shape, _own())], "t2"))
    outcome = _outcome_of(fetch_certified_records, settings)
    _assert_refused(outcome, unreadable=[("column", _ENVELOPE)])
    assert len(asked) == 1
    _recorded(tmp_path, settings, cached, _unreadable_as(shape, _own()))
    assert _CERTIFIED not in str(outcome) and _CERTIFIED not in caplog.text


@pytest.mark.parametrize("shape", _UNREADABLE)
def test_a_delta_serving_a_version_it_cannot_read_of_a_cached_personal_dimension_is_refused(tmp_path, monkeypatch,
                                                                                           shape):
    """The earlier pull cached a personal dimension over the claimant's name, `phi`, and a delta serves a version of it
    that cannot be read. Taken in its place, it was dropped, and the claimant's name was read under no level at all.
    The set is refused, and the version is recorded in the cache after the cached one."""
    settings = _settings(tmp_path)
    personal = _record("dimension", _dimension("claimant_dim", "claimant_name", pii_level="phi"))
    _serve(monkeypatch, _page([personal], "t1"), _page([_unreadable_as(shape, personal)], "t2"))
    fetch_certified_records(settings)
    cached = _sidecar(tmp_path)
    _assert_refused(_outcome_of(fetch_certified_records, settings), unreadable=[("dimension", "claimant_dim")])
    _recorded(tmp_path, settings, cached, _unreadable_as(shape, personal))


@pytest.mark.parametrize("shape", _UNREADABLE)
def test_a_full_re_sync_serving_a_version_it_cannot_read_of_a_cached_record_is_refused(tmp_path, monkeypatch, shape):
    """A full pull replaces the cache and withdraws each identity it does not serve. This one it serves, in a version
    that cannot be read: the set is refused, the cache is not replaced, and the version is recorded in it after the
    cached one, its watermark and the time of its last full pull as they were."""
    settings = _settings(tmp_path)
    other = _wire(_PAYLOAD, pii_level="pii")
    _cache_holding(settings, _own(), other, hours_ago=25)
    cached = _sidecar(tmp_path)
    asked = _serve(monkeypatch, _page([other, _unreadable_as(shape, _own())], "t9"))
    _assert_refused(_outcome_of(fetch_certified_records, settings), unreadable=[("column", _ENVELOPE)])
    assert len(asked) == 1 and "since=" not in asked[0]
    _recorded(tmp_path, settings, cached, _unreadable_as(shape, _own()))


def test_the_one_full_pull_serving_a_version_it_cannot_read_of_a_cached_record_is_refused(tmp_path, monkeypatch):
    """The cache holds a record whose ids differ and, beside it, the payload column's own readable record. The delta
    serves nothing, so the one full pull is made, and it serves the correction and a version of the other record that
    cannot be read. Read as any full pull, the set is refused as served, and the version is recorded in the cache after
    the other record's."""
    settings = _settings(tmp_path)
    other = _wire(_PAYLOAD, pii_level="pii")
    _cache_holding(settings, _wire(_PAYLOAD, envelope_id=_ENVELOPE, pii_level="phi"), other)
    cached = _sidecar(tmp_path)
    asked = _serve(monkeypatch, _page([], "t2"), _page([_own(), _without_name(other)], "t3"))
    _assert_refused(_outcome_of(fetch_certified_records, settings), unreadable=[("column", _PAYLOAD)])
    assert ["since=t1" in url for url in asked] == [True, False], "one delta, then one full pull"
    _recorded(tmp_path, settings, cached, _without_name(other))


_LEVELS = {"none": "none", "the-other-personal-level": "pii", "the-same-level": "phi",
           "a-level-it-does-not-recognise": "personal"}


@pytest.mark.parametrize("pull", ["a-delta", "a-full-re-sync"])
@pytest.mark.parametrize("cached", list(_LEVELS.values()), ids=list(_LEVELS))
def test_a_version_it_cannot_read_is_refused_whatever_level_the_cached_record_states(tmp_path, monkeypatch, cached,
                                                                                     pull):
    """The cache holds the column's attested record at `cached`, and Verity's next version of it, `phi`, cannot be read
    (it names no column). Laid in its place, the cached record's superseded attestation lowered a column read as `phi`
    to `none`, or moved it to `pii`, which a `pii`-cleared identity reads raw; where it raised or kept the level, it
    still stood for a version it is not. Whatever level it states, the set is refused after the one request, and the
    version is recorded in the cache after the cached one."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _x(cached), hours_ago=25 if pull == "a-full-re-sync" else 0)
    cached_bytes = _sidecar(tmp_path)
    asked = _serve(monkeypatch, _page([_without_name(_x("phi"))], "t2"))
    _assert_refused(_outcome_of(fetch_certified_records, settings), unreadable=[("column", _ENVELOPE)])
    assert ["since=t1" in url for url in asked] == [pull == "a-delta"]
    _recorded(tmp_path, settings, cached_bytes, _without_name(_x("phi")))


def test_a_version_it_cannot_read_refuses_the_set_whatever_the_pull_serves_after_it(tmp_path, monkeypatch):
    """The cache holds the column's record, and a delta serves a version of it that cannot be read and then, under the
    same type and envelope id, a readable one. Each version is read as it is served, so the set is refused, as one
    holding a record whose ids differ is whatever the pull serves after it: a pull that had stopped after the first
    would have to be refused, and Verity serves one version of a record in an answer. The version that cannot be read is
    recorded in the cache after the cached one."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _x("none"))
    cached = _sidecar(tmp_path)
    asked = _serve(monkeypatch, _page([_without_name(_x("phi")), _x("pii")], "t2"))
    _assert_refused(_outcome_of(fetch_certified_records, settings), unreadable=[("column", _ENVELOPE)])
    assert len(asked) == 1
    _recorded(tmp_path, settings, cached, _without_name(_x("phi")))


@pytest.mark.parametrize("pull", ["a-delta", "a-full-re-sync"])
def test_a_pull_that_served_a_version_it_cannot_read_and_then_failed_is_refused(tmp_path, monkeypatch, pull):
    """The pull's first page serves a version of the cached record that cannot be read, and its second page fails. An
    incomplete pull serves the cache, whose record, attested `none`, would then stand for a version it is not, on a
    column read as `phi`. Verity has served that version, so the set is refused as served, and the version is recorded
    in the cache after the cached one, its watermark as it was."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _x("none"), hours_ago=25 if pull == "a-full-re-sync" else 0)
    cached = _sidecar(tmp_path)
    asked = _serve(monkeypatch, {"records": [_without_name(_x("phi"))], "watermark": "t2", "next_cursor": "c2"},
                   urllib.error.URLError("verity is down"))
    _assert_refused(_outcome_of(fetch_certified_records, settings), unreadable=[("column", _ENVELOPE)])
    assert len(asked) == 2
    _recorded(tmp_path, settings, cached, _without_name(_x("phi")))


@pytest.mark.parametrize("pull", ["a-delta", "a-full-re-sync"])
def test_after_such_a_refusal_a_run_that_cannot_reach_verity_is_refused_too(tmp_path, monkeypatch, pull):
    """The cache holds the column's record, attested `none`, over a column read as `phi`, and a pull serves a version of
    it that cannot be read: refused. With the readable version alone in the cache, the next run, if it could not reach
    Verity, served the cache and laid `none` over `phi`. The version that cannot be read is recorded after it, the
    watermark and the time of the last full pull as they were, so that run reads the cache as one an earlier engine
    wrote that way: where a delta was due it asks once in full, and it is refused naming the cache, laying nothing."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _x("none"), hours_ago=25 if pull == "a-full-re-sync" else 0)
    cached = _sidecar(tmp_path)
    unreadable = _without_name(_x("phi"))
    asked = _serve(monkeypatch, _page([unreadable], "t2"), urllib.error.URLError("verity is down"),
                   urllib.error.URLError("verity is down"))
    _assert_refused(_outcome_of(fetch_certified_records, settings), unreadable=[("column", _ENVELOPE)])
    _recorded(tmp_path, settings, cached, unreadable)
    recorded = _sidecar(tmp_path)
    _assert_refused(_outcome_of(fetch_certified_records, settings), unreadable=[("column", _ENVELOPE)],
                    cache=settings.verity_watermark_path)
    assert _sidecar(tmp_path) == recorded
    assert ["since=t1" in url for url in asked] == ([True, True, False] if pull == "a-delta" else [False, False])


@pytest.mark.parametrize("next_run", ["a-readable-correction", "the-version-it-cannot-read-again"])
def test_after_such_a_refusal_a_reachable_run_is_repaired_or_refused_again(tmp_path, monkeypatch, next_run):
    """After the refusal the next run reaches Verity, asking from the same watermark. Served a readable version under the
    identity, it lays it and caches it alone, and the watermark moves on; served the version that cannot be read again,
    it is refused again, and the cache holds that version once."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _x("none"))
    cached = _sidecar(tmp_path)
    unreadable = _without_name(_x("phi"))
    correction = next_run == "a-readable-correction"
    asked = _serve(monkeypatch, _page([unreadable], "t2"), _page([_x("pii") if correction else unreadable], "t3"))
    _assert_refused(_outcome_of(fetch_certified_records, settings), unreadable=[("column", _ENVELOPE)])
    _recorded(tmp_path, settings, cached, unreadable)
    if correction:
        certified = fetch_certified_records(settings)
        assert _column(apply_certified_set(_snapshot(adjuster_name="phi"), certified)[0], _ENVELOPE).pii_level == "pii"
        entry = _cached_entry(tmp_path, settings)
        assert (entry["records"], entry["watermark"]) == ([_x("pii")], "t3")
    else:
        _assert_refused(_outcome_of(fetch_certified_records, settings), unreadable=[("column", _ENVELOPE)])
        _recorded(tmp_path, settings, cached, unreadable)
    assert ["since=t1" in url for url in asked] == [True, True]


@pytest.mark.parametrize("kind", ["a-version-it-cannot-read", "a-record-whose-ids-differ"])
def test_a_refusal_whose_version_cannot_be_recorded_says_so(tmp_path, monkeypatch, caplog, kind):
    """The record cache cannot be written when the refusal records the version that refused the set, one it cannot read
    or one whose ids differ: the set is refused all the same, the cache is as it was, and the run says that version is
    not recorded, naming it."""
    from mnemiq.enrichment import certified as module

    settings = _settings(tmp_path)
    _cache_holding(settings, _x("none"))
    cached = _sidecar(tmp_path)
    writes = []

    def unwritable(path, data):
        writes.append(path)
        raise OSError("no space left on device")

    monkeypatch.setattr(module, "_store", unwritable)
    unreadable = kind == "a-version-it-cannot-read"
    _serve(monkeypatch, _page([_without_name(_x("phi")) if unreadable else _x_differing()], "t2"))
    outcome = _outcome_of(fetch_certified_records, settings)
    if unreadable:
        _assert_refused(outcome, unreadable=[("column", _ENVELOPE)])
    else:
        _assert_refused(outcome, ("column", _ENVELOPE, _PAYLOAD))
    assert writes == [settings.verity_watermark_path] and _sidecar(tmp_path) == cached
    assert "is not recorded" in caplog.text and f"column:{_ENVELOPE}" in caplog.text
    assert "it is left as it was" in caplog.text and "next sync is a full pull" not in caplog.text


@pytest.mark.parametrize("order", ["one-it-cannot-read-then-one-whose-ids-differ",
                                   "one-whose-ids-differ-then-one-it-cannot-read"])
def test_a_refusal_records_the_last_version_served_under_the_identity_that_cannot_be_laid(tmp_path, monkeypatch,
                                                                                          order):
    """The delta serves, under the cached record's type and envelope id, a version that cannot be read and a record
    whose ids differ. The set is refused, naming both, and the last of the two served is recorded after the cached one,
    once: either refuses the cache, so a run that cannot reach Verity is refused too."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _x("none"))
    cached = _sidecar(tmp_path)
    unreadable, differing = _without_name(_x("phi")), _wire(_PAYLOAD, envelope_id=_ENVELOPE, pii_level="phi")
    served = [unreadable, differing] if order.startswith("one-it-cannot-read") else [differing, unreadable]
    _serve(monkeypatch, _page(served, "t2"))
    _assert_refused(_outcome_of(fetch_certified_records, settings), ("column", _ENVELOPE, _PAYLOAD),
                    unreadable=[("column", _ENVELOPE)])
    _recorded(tmp_path, settings, cached, served[-1])


@pytest.mark.parametrize("resolved_by", ["a-readable-version", "a-full-pull-that-no-longer-serves-it"])
def test_the_set_is_refused_each_run_until_a_readable_version_or_a_withdrawal_and_the_watermark_waits(
        tmp_path, monkeypatch, resolved_by):
    """A refused pull leaves the watermark where it was, so the next delta asks from there, is served the version that
    cannot be read again, and is refused again; the cache records that version once, after the readable one, and is
    never written with the readable version alone and its watermark past the other. A readable version (here attested
    `none`, which may lower the column as any readable attested record may), or a full pull that no longer serves the
    identity, is laid, and the watermark moves on."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _x("none"), _wire(_PAYLOAD, pii_level="pii"))
    cached = _sidecar(tmp_path)
    unreadable = _without_name(_x("phi"))
    resolution = (_page([_x("none")], "t5") if resolved_by == "a-readable-version"
                  else _page([_wire(_PAYLOAD, pii_level="pii")], "t5"))
    asked = _serve(monkeypatch, _page([unreadable], "t2"), _page([unreadable], "t2"), resolution, _page([], "t6"))
    for run in range(2):
        _assert_refused(_outcome_of(fetch_certified_records, settings), unreadable=[("column", _ENVELOPE)])
        _recorded(tmp_path, settings, cached, unreadable)
    # A full pull is made where the re-sync window is no window at all.
    full = settings.model_copy(update={"verity_full_resync_after_secs": 0})
    certified = fetch_certified_records(full if resolved_by.startswith("a-full") else settings)
    assert _cached_entry(tmp_path, settings)["watermark"] == "t5"
    laid, _protected = apply_certified_set(_snapshot(adjuster_name="phi"), certified)
    if resolved_by == "a-readable-version":
        assert _column(laid, _ENVELOPE).pii_level == "none"
    else:
        assert [r.payload.id for r in certified.records] == [_PAYLOAD]
    fetch_certified_records(settings)
    assert ["since=t1" in url for url in asked[:2]] == [True, True] and "since=t5" in asked[3]


_SERVED_TWICE = {
    "a-first-pull": lambda: [_page([_own(), _without_name(_own()), _wire(_PAYLOAD, pii_level="pii")], "t1")],
    "a-first-pull-across-two-pages": lambda: [{"records": [_own()], "watermark": "t1", "next_cursor": "500"},
                                              _page([_without_name(_own()), _wire(_PAYLOAD, pii_level="pii")], "t1")],
    "a-first-pull-with-a-readable-version-after-it": lambda: [_page([_own(), _without_name(_own()), _x("pii")], "t1")],
    "a-full-re-sync": lambda: [_page([_own(), _without_name(_own()), _wire(_PAYLOAD, pii_level="pii")], "t1")],
    "a-delta": lambda: [_page([_own(), _without_name(_own())], "t2")],
    "a-delta-over-a-cached-version": lambda: [_page([_x("pii"), _without_name(_x("phi"))], "t2")],
}


@pytest.mark.parametrize("pull", list(_SERVED_TWICE))
def test_a_pull_serving_a_readable_version_and_then_one_it_cannot_read_is_refused(tmp_path, monkeypatch, pull):
    """The pull serves the column's readable record and after it, under the same type and envelope id, a version that
    cannot be read: Verity's later version, as a recertification between two pages can serve it. Laid as served, the
    readable one was laid and both cached, and the next empty delta's merge kept the last, so the column lost its level
    with nothing changed at Verity; laid alone, the readable one stood for a later version it is not. The set is
    refused, whether or not a readable version follows. Nothing the pull served is cached where the cache held no
    readable version of it; where it did (over a cached version), the version that cannot be read is recorded after
    it."""
    settings = _settings(tmp_path)
    if pull == "a-full-re-sync":
        _cache_holding(settings, _wire(_PAYLOAD, pii_level="pii"), hours_ago=25)
    elif pull == "a-delta":
        _cache_holding(settings, _wire(_PAYLOAD, pii_level="pii"))
    elif pull == "a-delta-over-a-cached-version":
        _cache_holding(settings, _x("none"))
    cached = _sidecar(tmp_path)
    _serve(monkeypatch, *_SERVED_TWICE[pull]())
    _assert_refused(_outcome_of(fetch_certified_records, settings), unreadable=[("column", _ENVELOPE)])
    if pull == "a-delta-over-a-cached-version":
        _recorded(tmp_path, settings, cached, _without_name(_x("phi")))
    else:
        assert _sidecar(tmp_path) == cached


# A cache an earlier engine wrote from a full pull that served a readable version and then one it cannot read: what the
# delta, and then the one full pull, are answered, and what follows.
_EARLIER_CACHE = {
    "an-empty-delta-then-the-readable-version": lambda: ([_page([], "t2"), _page([_own()], "t3")], "laid"),
    "a-failed-delta-then-the-readable-version":
        lambda: ([urllib.error.URLError("verity is down"), _page([_own()], "t3")], "laid"),
    "an-empty-delta-then-a-full-pull-that-no-longer-serves-it":
        lambda: ([_page([], "t2"), _page([_wire(_PAYLOAD, pii_level="pii")], "t3")], "withdrawn"),
    "an-empty-delta-then-the-version-it-cannot-read-again":
        lambda: ([_page([], "t2"), _page([_without_name(_own())], "t3")], "refused as served"),
    "an-empty-delta-then-a-failed-full-pull":
        lambda: ([_page([], "t2"), urllib.error.URLError("verity is down")], "refused naming the cache"),
    "a-failed-delta-then-a-failed-full-pull":
        lambda: ([urllib.error.URLError("verity is down")] * 2, "refused naming the cache"),
}


@pytest.mark.parametrize("case", list(_EARLIER_CACHE))
def test_a_cache_holding_a_version_it_cannot_read_after_a_readable_one_asks_once_in_full(tmp_path, monkeypatch, case):
    """A cache an earlier engine wrote from a full pull can hold the column's readable record and after it a version
    that cannot be read. The merge kept the last, so the next empty delta lost the column's level; laid alone, the
    readable one stood for a later version it is not. It is read as the cache's record whose ids differ is: a delta that
    serves nothing under its type and envelope id, or that fails, makes the one full pull, read as any full pull. Laid
    where it serves a readable version, or no longer serves the identity, and the cache replaced; refused as served
    where it serves the version that cannot be read; refused naming the cache, which is left as it was, where it
    fails."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _own(), _without_name(_own()))
    cached = _sidecar(tmp_path)
    pages, then = _EARLIER_CACHE[case]()
    asked = _serve(monkeypatch, *pages)
    outcome = _outcome_of(fetch_certified_records, settings)
    assert ["since=t1" in url for url in asked] == [True, False], "one delta, then one full pull"
    if then == "laid":
        assert _meaning(_enriched(outcome), _ENVELOPE) == ("phi", "person_name", _CERTIFIED)
        assert _cached_entry(tmp_path, settings)["records"] == [_own()]
    elif then == "withdrawn":
        assert [r.payload.id for r in outcome.records] == [_PAYLOAD]
        assert _cached_entry(tmp_path, settings)["records"] == [_wire(_PAYLOAD, pii_level="pii")]
    else:
        _assert_refused(outcome, unreadable=[("column", _ENVELOPE)],
                        cache=settings.verity_watermark_path if then == "refused naming the cache" else None)
        assert _sidecar(tmp_path) == cached


@pytest.mark.parametrize("served", ["a-readable-version", "the-version-it-cannot-read-again"])
def test_a_delta_serving_a_version_under_such_a_cached_identity_replaces_it_or_is_refused(tmp_path, monkeypatch,
                                                                                         served):
    """The same cache, and the delta serves a version under that type and envelope id. A readable one takes the place
    of both cached records after the one request, as a correction does a cached record's whose ids differ; one that
    cannot be read, where the cache holds a readable version, refuses the set as served, and is recorded after the
    readable one in the place of the version the cache held that cannot be read: the latest refused."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _own(), _without_name(_own()))
    before = _cached_entry(tmp_path, settings)
    newer = _x("pii")
    asked = _serve(monkeypatch, _page([newer if served == "a-readable-version" else _without_name(newer)], "t2"))
    outcome = _outcome_of(fetch_certified_records, settings)
    assert len(asked) == 1
    if served == "a-readable-version":
        assert _column(_enriched(outcome), _ENVELOPE).pii_level == "pii"
        assert _cached_entry(tmp_path, settings)["records"] == [newer]
    else:
        _assert_refused(outcome, unreadable=[("column", _ENVELOPE)])
        after = _cached_entry(tmp_path, settings)
        assert after["records"] == [_own(), _without_name(newer)], "the latest refused version was not recorded"
        assert (after["watermark"], after["synced_at"]) == (before["watermark"], before["synced_at"])


def test_a_full_re_sync_that_fails_over_such_a_cache_is_refused_naming_it(tmp_path, monkeypatch):
    """The re-sync window has passed, so the pull is a full one, and it fails: the cache it would serve holds the
    version that cannot be read after the readable one, so the set is refused naming the cache, which is left as it
    was. No other full pull is made."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _own(), _without_name(_own()), hours_ago=25)
    cached = _sidecar(tmp_path)
    asked = _serve(monkeypatch, urllib.error.URLError("verity is down"))
    _assert_refused(_outcome_of(fetch_certified_records, settings), unreadable=[("column", _ENVELOPE)],
                    cache=settings.verity_watermark_path)
    assert len(asked) == 1 and _sidecar(tmp_path) == cached


# --- a record whose ids differ, served under a readable cached record's type and envelope id --------------------------
# Verity serving such a record under the type and envelope id of a readable record the cache holds is serving its current
# version of that object, and the set is refused. The record is recorded in the cache after the readable one, with its
# watermark and the time of its last full pull as they were, so the cache is read as one holding such a record: a run
# that cannot reach Verity is refused naming it rather than laying the readable one, and the next pull asks again from
# the same watermark.


def _x_differing() -> dict:
    """Verity's next version of the envelope column's record, naming another column in its payload: `phi`, typed."""
    return _wire(_PAYLOAD, envelope_id=_ENVELOPE, pii_level="phi", semantic_type="person_name")


_PULLS_REFUSED = {"a-delta": 0, "a-full-re-sync": 25, "a-delta-whose-later-page-fails": 0}


@pytest.mark.parametrize("pull", list(_PULLS_REFUSED))
def test_after_a_refusal_for_ids_that_differ_a_run_that_cannot_reach_verity_is_refused_too(tmp_path, monkeypatch,
                                                                                         pull):
    """The cache holds the column's record, attested `none`, over a column read as `phi`, and a pull serves under its
    type and envelope id a record whose ids differ: refused. With nothing recorded, the next run, if it could not reach
    Verity, served the cache and laid `none` over `phi`. The record is recorded after the cached one, the watermark and
    the time of the last full pull as they were, so that run is refused naming the cache and lays nothing: where a delta
    was due, after the one full pull."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _x("none"), hours_ago=_PULLS_REFUSED[pull])
    cached = _sidecar(tmp_path)
    down = urllib.error.URLError("verity is down")
    refused = ([{"records": [_x_differing()], "watermark": "t2", "next_cursor": "c2"}, down]
               if pull == "a-delta-whose-later-page-fails" else [_page([_x_differing()], "t2")])
    asked = _serve(monkeypatch, *refused, down, down)
    _assert_refused(_outcome_of(fetch_certified_records, settings), ("column", _ENVELOPE, _PAYLOAD))
    _recorded(tmp_path, settings, cached, _x_differing())
    recorded = _sidecar(tmp_path)
    _assert_refused(_outcome_of(fetch_certified_records, settings), ("column", _ENVELOPE, _PAYLOAD),
                    cache=settings.verity_watermark_path)
    assert _sidecar(tmp_path) == recorded
    requests = {"a-delta": [True, True, False], "a-full-re-sync": [False, False],
                "a-delta-whose-later-page-fails": [True, True, True, False]}
    assert ["since=t1" in url for url in asked] == requests[pull]


@pytest.mark.parametrize("next_run", ["the-correction", "the-record-again"])
def test_after_a_refusal_for_ids_that_differ_a_reachable_run_is_repaired_in_one_request_or_refused_again(
        tmp_path, monkeypatch, next_run):
    """After the refusal the next run reaches Verity, asking from the same watermark. Served the record corrected under
    its type and envelope id, it lays it and caches it alone after the one request, and the watermark moves on; served
    the record whose ids differ again, it is refused again, and the cache holds that record once."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _x("none"))
    cached = _sidecar(tmp_path)
    correction = next_run == "the-correction"
    asked = _serve(monkeypatch, _page([_x_differing()], "t2"), _page([_x("pii") if correction else _x_differing()], "t3"))
    _assert_refused(_outcome_of(fetch_certified_records, settings), ("column", _ENVELOPE, _PAYLOAD))
    _recorded(tmp_path, settings, cached, _x_differing())
    if correction:
        certified = fetch_certified_records(settings)
        assert _column(apply_certified_set(_snapshot(adjuster_name="phi"), certified)[0], _ENVELOPE).pii_level == "pii"
        entry = _cached_entry(tmp_path, settings)
        assert (entry["records"], entry["watermark"]) == ([_x("pii")], "t3")
    else:
        _assert_refused(_outcome_of(fetch_certified_records, settings), ("column", _ENVELOPE, _PAYLOAD))
        _recorded(tmp_path, settings, cached, _x_differing())
    assert ["since=t1" in url for url in asked] == [True, True]


def test_a_record_whose_ids_differ_under_an_identity_the_cache_holds_nothing_readable_under_is_not_recorded(
        tmp_path, monkeypatch):
    """The cache holds the payload column's own record and nothing under the envelope column's type and envelope id: the
    set is refused, and nothing is recorded, as the cache holds no record a run could lay in the place of the one
    served."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _wire(_PAYLOAD, pii_level="pii"))
    cached = _sidecar(tmp_path)
    _serve(monkeypatch, _page([_x_differing()], "t2"))
    _assert_refused(_outcome_of(fetch_certified_records, settings), ("column", _ENVELOPE, _PAYLOAD))
    assert _sidecar(tmp_path) == cached


# --- the latest version refused ----------------------------------------------------------------------------------------
# Where the record cache already records a refused version under the type and envelope id of a readable record, and a
# later pull is refused for another, of either kind, the later takes the earlier's place after the readable one: the
# cache holds the version Verity served last, so an engine that comes to read the earlier version cannot lay it, when
# it cannot reach Verity, in the place of the later one the set was refused for.


def _refused_version(kind: str) -> dict:
    """A version of the envelope column's record that refuses the set: one this engine cannot read, or one whose ids
    differ."""
    return {"one-it-cannot-read": lambda: _without_name(_x("phi")),
            "another-it-cannot-read": lambda: _without_name(_x("pii")),
            "one-whose-ids-differ": _x_differing,
            "another-whose-ids-differ": lambda: _wire("claims.claim_amount", envelope_id=_ENVELOPE, pii_level="phi"),
            }[kind]()


def _assert_refused_for(outcome, *versions: dict, cache: str | None = None) -> None:
    """`outcome` is the refusal for `versions` of the envelope column's record, as `_refused_version` makes them."""
    differing = [("column", _ENVELOPE, version["payload"]["id"]) for version in versions
                 if version["payload"]["id"] != _ENVELOPE]
    unreadable = [("column", _ENVELOPE)] if len(differing) < len(versions) else []
    _assert_refused(outcome, *differing, cache=cache, unreadable=unreadable)


_LATER = [("one-it-cannot-read", "one-whose-ids-differ"), ("one-whose-ids-differ", "one-it-cannot-read"),
          ("one-it-cannot-read", "another-it-cannot-read"), ("one-whose-ids-differ", "another-whose-ids-differ")]


@pytest.mark.parametrize("first, then", _LATER, ids=[f"{first}-then-{then}" for first, then in _LATER])
def test_a_later_refused_version_takes_the_place_of_the_one_recorded(tmp_path, monkeypatch, first, then):
    """The cache holds the column's record, attested `none`, over a column read as `phi`. A delta serves a version that
    refuses the set, recorded after the cached one; the next delta, asking from the same watermark, serves another.
    Where the cache recorded the first already, the second was not recorded, so an engine that comes to read the first
    would lay it, when it cannot reach Verity, in the place of the version Verity serves now. The second takes the
    first's place after the readable record, the watermark and the time of the last full pull as they were, and a run
    that cannot reach Verity is refused naming the cache, for the second."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _x("none"))
    cached = _sidecar(tmp_path)
    down = urllib.error.URLError("verity is down")
    asked = _serve(monkeypatch, _page([_refused_version(first)], "t2"), _page([_refused_version(then)], "t3"),
                   down, down)
    _assert_refused_for(_outcome_of(fetch_certified_records, settings), _refused_version(first))
    _recorded(tmp_path, settings, cached, _refused_version(first))
    # Named with it, a record whose ids differ the cache held.
    named = [_refused_version(then), *([_refused_version(first)] if first.endswith("ids-differ") else [])]
    _assert_refused_for(_outcome_of(fetch_certified_records, settings), *named)
    _recorded(tmp_path, settings, cached, _refused_version(then))
    _assert_refused_for(_outcome_of(fetch_certified_records, settings), _refused_version(then),
                        cache=settings.verity_watermark_path)
    assert ["since=t1" in url for url in asked] == [True, True, True, False]


@pytest.mark.parametrize("kind", ["one-it-cannot-read", "one-whose-ids-differ"])
def test_a_refusal_for_the_version_the_cache_records_writes_nothing(tmp_path, monkeypatch, kind):
    """Refused again for the version the cache records after the readable one, the pull writes nothing: the cache holds
    that version as it would be recorded."""
    from mnemiq.enrichment import certified as module

    settings = _settings(tmp_path)
    _cache_holding(settings, _x("none"))
    cached = _sidecar(tmp_path)
    _serve(monkeypatch, _page([_refused_version(kind)], "t2"), _page([_refused_version(kind)], "t3"))
    _assert_refused_for(_outcome_of(fetch_certified_records, settings), _refused_version(kind))
    _recorded(tmp_path, settings, cached, _refused_version(kind))
    recorded, writes, store = _sidecar(tmp_path), [], module._store
    monkeypatch.setattr(module, "_store", lambda path, data: (writes.append(path), store(path, data)))
    _assert_refused_for(_outcome_of(fetch_certified_records, settings), _refused_version(kind))
    assert writes == [] and _sidecar(tmp_path) == recorded


_JSON_TYPES = [(1, True), (True, 1), (1, 1.0)]


@pytest.mark.parametrize("first, then", _JSON_TYPES, ids=["a-number-then-true", "true-then-a-number",
                                                          "an-integer-then-a-float"])
def test_a_version_that_differs_only_in_a_json_type_takes_the_place_of_the_one_recorded(tmp_path, monkeypatch, first,
                                                                                        then):
    """The version recorded after the readable one and the version served next are the same record but for one value,
    of another JSON type: 1, true, 1.0. Python reads them as equal, so the cache was taken to hold the version already
    and was not written; they are different versions, so the later takes the earlier's place, as for any other."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _x("none"))

    def typed(value) -> dict:
        version = _without_name(_x("phi"))
        version["envelope"]["version"] = value
        return version

    _serve(monkeypatch, _page([typed(first)], "t2"), _page([typed(then)], "t3"))
    for value in (first, then):
        _assert_refused(_outcome_of(fetch_certified_records, settings), unreadable=[("column", _ENVELOPE)])
        assert json.dumps(_cached_entry(tmp_path, settings)["records"], sort_keys=True) == json.dumps(
            [_x("none"), typed(value)], sort_keys=True), "the version served last is not the one recorded"


@pytest.mark.parametrize("kind", ["one-it-cannot-read", "one-whose-ids-differ"])
def test_a_refusal_recorded_over_a_cache_with_no_full_pull_time_leaves_the_next_run_a_full_pull(tmp_path, monkeypatch,
                                                                                                 kind):
    """The record cache holds a readable record and a watermark, and no time of a last full pull, so the pull is a full
    one; it is refused, and records the version after the readable one. Recorded with the time of a full pull the cache
    never had, the next run asked a delta, and a record Verity had withdrawn stayed laid for a re-sync window; the
    recording keeps that time absent, so the next run pulls in full, and its completed full pull sets it."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _x("none"))
    sidecar = json.loads(_sidecar(tmp_path))
    del sidecar["sources"][settings.verity_records_url]["synced_at"]
    (tmp_path / "verity-watermark.json").write_text(json.dumps(sidecar))
    asked = _serve(monkeypatch, _page([_refused_version(kind)], "t2"), _page([_x("pii")], "t3"))
    _assert_refused_for(_outcome_of(fetch_certified_records, settings), _refused_version(kind))
    entry = _cached_entry(tmp_path, settings)
    assert entry["records"] == [_x("none"), _refused_version(kind)] and entry["watermark"] == "t1"
    assert entry.get("synced_at") is None, "the refusal's recording set the time of a full pull"
    certified = fetch_certified_records(settings)
    assert ["since=" in url for url in asked] == [False, False], "the run after the refusal asked a delta"
    assert [r.payload.pii_level for r in certified.records] == ["pii"]
    assert _cached_entry(tmp_path, settings)["synced_at"], "the completed full pull did not set its time"


def test_a_refusal_over_many_cached_records_reads_each_a_bounded_number_of_times(tmp_path, monkeypatch):
    """A delta serves, for each of a thousand records the cache holds readable, a version this engine cannot read: the
    set is refused and every version recorded after the readable ones, the readable records' order kept. Recording read
    the whole cache again for each identity, a million readings of a record's type and envelope id under the lock every
    other pull of the cache waits on; each record is now read a bounded number of times."""
    from mnemiq.enrichment import certified as module

    count = 1000
    readable = [_wire(f"claims.column_{n:04}", pii_level="none") for n in range(count)]
    unreadable = [_without_name(record) for record in readable]
    settings = _settings(tmp_path)
    _cache_holding(settings, *readable)
    _serve(monkeypatch, _page(unreadable, "t2"))
    readings, identity = [], module._identity
    monkeypatch.setattr(module, "_identity", lambda item: (readings.append(1), identity(item))[1])
    outcome = _outcome_of(fetch_certified_records, settings)
    assert isinstance(outcome, module.CertifiedSetRefused) and len(outcome.unreadable) == count
    assert len(readings) < 20 * count, f"{len(readings)} readings of a type and envelope id for {count} records"
    assert _cached_entry(tmp_path, settings)["records"] == [*readable, *unreadable]


# --- what the log says of a record it cannot read --------------------------------------------------------------------
# A record the engine cannot read is named in the log by its type and envelope id, and each error in it by its place and
# kind, never by what the record gives: the exception's text quotes the values, a column's codes among them, and a
# version the record cache records is read again on every run that cannot reach Verity.

_SENTINEL = "KIM-0193-sentinel"   # a value a record gives, which no log may hold


def _level_a_list(record: dict) -> dict:
    """A version of `record` this engine cannot read: its level given as a list holding the sentinel."""
    record = json.loads(json.dumps(record))
    record["payload"]["pii_level"] = [_SENTINEL]
    return record


def _table_facts(object_id, **payload) -> dict:
    """A table_facts record of the claims table, under the envelope id `object_id`."""
    return {"envelope": {"object_type": "table_facts", "object_id": object_id, "version": "sha256:claims",
                         "source_system": "authored", "provenance": {"status": "certified",
                                                                     "certifier": "steward@acme.example"}},
            "payload": {"object_id": "claims", **payload}}


def _typed_as_a_list() -> dict:
    """A table_facts record whose type is a list holding the sentinel, as an earlier engine could cache it."""
    record = _table_facts("claims")
    record["envelope"]["object_type"] = [_SENTINEL]
    return record


_DOWN = urllib.error.URLError("verity is down")
# What the record cache holds first (None: nothing), what Verity answers, run by run, and what the log names.
_LOGGED = {
    "a-record-dropped-from-a-pull": lambda: (
        None, [[_page([_level_a_list(_own()), _wire(_PAYLOAD, pii_level="pii")], "t1")]],
        f"column:{_ENVELOPE}: pii_level: string_type"),
    "a-version-recorded-then-read-on-each-outage": lambda: (
        [_x("none")], [[_page([_level_a_list(_x("phi"))], "t2")], [_DOWN, _DOWN], [_DOWN, _DOWN]],
        f"column:{_ENVELOPE}: pii_level: string_type"),
    "a-key-the-record-chose": lambda: (
        None, [[_page([_table_facts("claims", canonical_measures={_SENTINEL: 5})], "t1")]],
        "table_facts:claims: canonical_measures.<key>: string_type"),
    "a-cached-envelope-id-that-is-a-container": lambda: (
        [_table_facts({"code": _SENTINEL})], [[_DOWN]], "table_facts:<dict>: envelope.object_id: string_type"),
    "a-cached-type-that-is-a-list": lambda: ([_typed_as_a_list()], [[_DOWN]], "<list>:claims: TypeError"),
}


@pytest.mark.parametrize("case", list(_LOGGED))
def test_a_record_it_cannot_read_is_logged_by_its_identity_and_each_errors_place_never_by_what_it_gives(
        tmp_path, monkeypatch, caplog, case):
    """The record gives the sentinel where the engine cannot read it: a level given as a list, a key of a mapping, an
    envelope id or a type a page could not carry, which only a cache an earlier engine wrote holds. Dropped from a pull
    or read from the cache on a run that cannot reach Verity, it is named by its type and envelope id, a type or id
    that is not a string by its kind, and each error by its place and kind; no logger, at any level, says the
    sentinel, run after run."""
    caplog.set_level(logging.DEBUG)
    settings = _settings(tmp_path)
    cached, runs, named = _LOGGED[case]()
    if cached is not None:
        _cache_holding(settings, *cached)
    _serve(monkeypatch, *[answer for run in runs for answer in run])
    for _run in runs:
        outcome = _outcome_of(fetch_certified_records, settings)
        if isinstance(outcome, CertifiedSet):
            apply_certified_set(_snapshot(), outcome)
            assert _SENTINEL not in "".join(outcome.skipped)
        else:
            assert _SENTINEL not in str(outcome)
    assert caplog.records and not [record for record in caplog.records if _SENTINEL in record.getMessage()], \
        "a log holds what the record gives"
    assert f"skipping unreadable certified record {named}" in caplog.text


# --- one pull of a record cache at a time ----------------------------------------------------------------------------
# A pull writes what it computed from the record cache as it read it before asking Verity, so of two pulls of one cache
# interleaved, the one that wrote last undid the other's write: a version a refusal recorded was lost, and a run that
# then could not reach Verity laid the readable record. Each pull holds a lock on a file beside the cache from before it
# reads the cache until it ends, the one full pull included, and a second pull waits for it.


class _Said(logging.Handler):
    """`event` set when a record logged holds `words`, and the level of each such record in `levels`, kept before the
    event is set."""

    def __init__(self, words: str) -> None:
        super().__init__(logging.DEBUG)
        self.words, self.event, self.levels = words, threading.Event(), []

    def emit(self, record: logging.LogRecord) -> None:
        if self.words in record.getMessage():
            self.levels.append(record.levelname)
            self.event.set()


@contextmanager
def _waiting():
    """A handler whose event is set when a pull says, at the level a deployment logs by default, that it waits for
    another pull of its record cache; the caller sets it, too, when the pull it watches ends, so that a pull that never
    waits is not waited for."""
    from mnemiq.enrichment import certified as module

    handler = _Said("waiting for it to end")
    module.logger.addHandler(handler)
    try:
        yield handler
    finally:
        module.logger.removeHandler(handler)


def _pull_in_a_thread(settings, outcome: dict, name: str, *, then: threading.Event | None = None) -> threading.Thread:
    """A pull run in a thread called `name`, its set or refusal put in `outcome[name]`, and `then` set when it ends."""
    def pull():
        try:
            outcome[name] = _outcome_of(fetch_certified_records, settings)
        finally:
            if then is not None:
                then.set()

    thread = threading.Thread(target=pull, name=name, daemon=True)
    thread.start()
    return thread


def test_two_pulls_of_one_record_cache_run_one_after_the_other_so_a_recorded_refusal_survives(tmp_path, monkeypatch):
    """The cache holds the column's record, attested `none`, over a column read as `phi`. The first pull reads it and
    asks for a delta; while it waits for the answer, a second pull starts, and is served a version that cannot be read.
    Unlocked, the second was refused and recorded the version after the readable one; the first was then answered
    with nothing, and wrote the readable record alone with its watermark, so the version was lost and a run that could
    not reach Verity laid `none` over `phi`. The second now waits for the first, reads the cache as the first left it,
    asks from the first's watermark, is refused and records the version; that run is refused naming the cache."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _x("none"))
    answering, answer = threading.Event(), threading.Event()
    asked: list[tuple[str, str]] = []

    def fake_urlopen(request, timeout=0):
        name = threading.current_thread().name
        asked.append((name, request.full_url))
        if name == "first":
            answering.set()
            assert answer.wait(30), "the first pull was never answered"
            return _Resp(json.dumps(_page([], "t2")).encode())
        if name == "second":
            return _Resp(json.dumps(_page([_without_name(_x("phi"))], "t3")).encode())
        raise urllib.error.URLError("verity is down")

    monkeypatch.setattr(verity_http, "urlopen", fake_urlopen)
    outcome: dict = {}
    with _waiting() as waiting:
        first = _pull_in_a_thread(settings, outcome, "first")
        assert answering.wait(30)
        second = _pull_in_a_thread(settings, outcome, "second", then=waiting.event)
        assert waiting.event.wait(30)
        answer.set()
        first.join(30)
        second.join(30)
    assert not first.is_alive() and not second.is_alive()
    assert isinstance(outcome["first"], CertifiedSet) and [r.payload.id for r in outcome["first"].records] == [_ENVELOPE]
    _assert_refused(outcome["second"], unreadable=[("column", _ENVELOPE)])
    entry = _cached_entry(tmp_path, settings)
    assert entry["records"] == [_x("none"), _without_name(_x("phi"))], "the version the refusal recorded was lost"
    _assert_refused(_outcome_of(fetch_certified_records, settings), unreadable=[("column", _ENVELOPE)],
                    cache=settings.verity_watermark_path)
    assert entry["watermark"] == "t2" and [(name, "since=t1" in url, "since=t2" in url) for name, url in asked] == [
        ("first", True, False), ("second", False, True), ("MainThread", False, True), ("MainThread", False, False)]


# Holds the lock on the file named, as a pull in another process does, until a line arrives.
_HOLD = ("import fcntl, sys\nlock = open(sys.argv[1], 'a')\nfcntl.flock(lock, fcntl.LOCK_EX)\nprint('held', flush=True)\n"
         "sys.stdin.readline()\n")


def test_a_pull_waits_while_another_process_holds_the_record_caches_lock(tmp_path, monkeypatch):
    """Another process holds the lock on the file beside the record cache, `<the cache>.lock`, as a pull there does. The
    pull waits, saying so in a warning and asking Verity nothing, until that process lets it go, then pulls and lays the
    set."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _own())
    holder = subprocess.Popen([sys.executable, "-c", _HOLD, f"{settings.verity_watermark_path}.lock"],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        asked = _serve(monkeypatch, _page([], "t2"))
        outcome: dict = {}
        with _waiting() as waiting:
            pull = _pull_in_a_thread(settings, outcome, "pull", then=waiting.event)
            assert waiting.event.wait(30)
            # Given the time to go on, a pull that said it waits and did not would have asked Verity and ended by now.
            pull.join(2)
            assert pull.is_alive() and asked == [], "the pull asked Verity while another process held the lock"
            assert waiting.levels == ["WARNING"]
            holder.stdin.write("\n")
            holder.stdin.flush()
            assert holder.wait(30) == 0
            pull.join(30)
        assert not pull.is_alive() and len(asked) == 1
        assert [r.envelope.object_id for r in outcome["pull"].records] == [_ENVELOPE]
    finally:
        if holder.poll() is None:
            holder.kill()


def test_the_one_full_pull_is_made_under_the_lock_its_pull_holds_and_does_not_wait_on_it(tmp_path, monkeypatch):
    """The cache holds a record whose ids differ, and the delta serves nothing: the one full pull is made, re-entering
    the pull. Each request is made under the lock the pull took, which another opening of the lock file cannot take,
    and the one full pull does not wait on it: the pull ends, laying what the full pull serves."""
    import fcntl

    settings = _settings(tmp_path)
    _cache_holding(settings, _wire(_PAYLOAD, envelope_id=_ENVELOPE, pii_level="phi"))
    pages, held = [_page([], "t2"), _page([_wire(_PAYLOAD, pii_level="phi")], "t3")], []

    def fake_urlopen(request, timeout=0):
        with open(f"{settings.verity_watermark_path}.lock", "a") as other:
            try:
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                held.append(True)
            else:
                held.append(False)
        return _Resp(json.dumps(pages.pop(0)).encode())

    monkeypatch.setattr(verity_http, "urlopen", fake_urlopen)
    outcome: dict = {}
    pull = _pull_in_a_thread(settings, outcome, "pull")
    pull.join(30)
    assert not pull.is_alive(), "the one full pull waited on the lock its own pull holds"
    assert held == [True, True], "a request was made without the lock held"
    assert [(r.envelope.object_id, r.payload.id) for r in outcome["pull"].records] == [(_PAYLOAD, _PAYLOAD)]


@pytest.mark.parametrize("cause", [pytest.param("the-lock-file-cannot-be-read", marks=_AS_ROOT),
                                   "the-file-system-cannot-lock-it"])
def test_a_pull_whose_record_cache_cannot_be_locked_is_not_made(tmp_path, monkeypatch, caplog, cause):
    """Where the lock cannot be taken, and the pull could write beside the cache, a pull made without the lock could
    write over another's, so none is made: Verity is not asked, the cache is as it was, and the run has no certified
    set, saying why. The lock file cannot be opened where this account cannot read it (another account's, made private
    to it)."""
    import errno
    import fcntl
    import os

    settings = _settings(tmp_path)
    _cache_holding(settings, _own())
    cached = _sidecar(tmp_path)
    lock = tmp_path / "verity-watermark.json.lock"
    if cause == "the-lock-file-cannot-be-read":
        lock.touch()
        lock.chmod(0o000)
    else:
        def cannot_lock(handle, operation):
            raise OSError(errno.ENOLCK, os.strerror(errno.ENOLCK))

        monkeypatch.setattr(fcntl, "flock", cannot_lock)
    asked = _serve(monkeypatch, _page([], "t2"))
    try:
        certified = _outcome_of(fetch_certified_records, settings)
    finally:
        if lock.exists():
            lock.chmod(0o644)
    assert isinstance(certified, CertifiedSet) and not certified.available and certified.records == []
    assert asked == [] and _sidecar(tmp_path) == cached
    assert f"the record cache {settings.verity_watermark_path!r} could not be locked" in caplog.text
    assert "no certified set" in caplog.text and "local-only" not in caplog.text, "the warning misstates what follows"


def test_a_lock_file_this_account_cannot_append_to_is_still_taken(tmp_path, monkeypatch):
    """The lock file beside the record cache is there, and this account cannot append to it (another account made it,
    in a store both write). A lock is taken on a file opened only for reading, so the pull takes it, holding off any
    other pull of the cache, rather than being refused for good."""
    import fcntl

    settings = _settings(tmp_path)
    _cache_holding(settings, _own())
    lock = tmp_path / "verity-watermark.json.lock"
    lock.touch()
    lock.chmod(0o444)
    held = []

    def fake_urlopen(request, timeout=0):
        with open(lock) as other:
            try:
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                held.append(True)
            else:
                held.append(False)
        return _Resp(json.dumps(_page([], "t2")).encode())

    monkeypatch.setattr(verity_http, "urlopen", fake_urlopen)
    try:
        certified = fetch_certified_records(settings)
    finally:
        lock.chmod(0o644)
    assert certified.available and [r.envelope.object_id for r in certified.records] == [_ENVELOPE]
    assert held == [True], "the pull ran without the lock"


def test_a_lock_file_this_account_can_write_is_locked_open_for_writing(tmp_path, monkeypatch):
    """An NFS client takes a flock as a lock over the whole file, which it grants exclusive only on a file open for
    writing. So where this account can write the lock file, the pull opens it for writing: under that rule, emulated
    here, its lock is taken and the pull made."""
    import errno
    import fcntl
    import os

    settings = _settings(tmp_path)
    _cache_holding(settings, _own())
    flock = fcntl.flock

    def as_nfs_does(fd, operation):
        if operation & fcntl.LOCK_EX and fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE == os.O_RDONLY:
            raise OSError(errno.EBADF, os.strerror(errno.EBADF))
        return flock(fd, operation)

    monkeypatch.setattr(fcntl, "flock", as_nfs_does)
    _serve(monkeypatch, _page([], "t2"))
    certified = fetch_certified_records(settings)
    assert certified.available and [r.envelope.object_id for r in certified.records] == [_ENVELOPE]


def test_a_pull_interrupted_while_it_waits_for_the_lock_leaves_it_free(tmp_path, monkeypatch):
    """A pull waiting for the record cache's lock is interrupted (KeyboardInterrupt, here as the lock is granted, so the
    descriptor holds it): the interruption reaches the caller, the lock file's descriptor is closed, and the lock with
    it, so the next pull in the process takes the lock and is made, rather than waiting on a descriptor nobody holds."""
    import fcntl

    settings = _settings(tmp_path)
    _cache_holding(settings, _own())
    lock = str(tmp_path / "verity-watermark.json.lock")
    opened, closed, flock, real_open, real_close = [], [], fcntl.flock, os.open, os.close

    def tracked_open(path, flags, *args):
        fd = real_open(path, flags, *args)
        if str(path) == lock:
            opened.append(fd)
        return fd

    def tracked_close(fd):
        closed.append(fd)
        return real_close(fd)

    def granted_then_interrupted(fd, operation):
        if operation & fcntl.LOCK_NB:
            raise BlockingIOError("held")
        flock(fd, operation)
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "open", tracked_open)
    monkeypatch.setattr(os, "close", tracked_close)
    monkeypatch.setattr(fcntl, "flock", granted_then_interrupted)
    with pytest.raises(KeyboardInterrupt):
        fetch_certified_records(settings)
    assert len(opened) == 1 and opened[0] in closed, "the lock file's descriptor was left open"
    monkeypatch.setattr(fcntl, "flock", flock)
    asked = _serve(monkeypatch, _page([], "t2"))
    outcome: dict = {}
    pull = _pull_in_a_thread(settings, outcome, "next")
    pull.join(30)
    assert not pull.is_alive(), "the next pull waited on a lock the interrupted one left held"
    assert len(asked) == 1 and [r.envelope.object_id for r in outcome["next"].records] == [_ENVELOPE]


def test_a_lock_file_on_a_file_system_mounted_read_only_is_still_taken(tmp_path, monkeypatch):
    """The lock file is there, on a file system mounted read-only, so it cannot be opened for writing (EROFS, emulated
    here). It is opened for reading and the lock taken, as for a lock file another account made: the pull is made, and
    holds off any other pull of the cache, rather than going on without the lock."""
    import errno
    import fcntl
    import os

    settings = _settings(tmp_path)
    _cache_holding(settings, _own())
    lock = tmp_path / "verity-watermark.json.lock"
    lock.touch()
    opened = os.open

    def read_only_mount(path, flags, *args):
        if str(path) == str(lock) and flags & os.O_ACCMODE != os.O_RDONLY:
            raise OSError(errno.EROFS, os.strerror(errno.EROFS), str(path))
        return opened(path, flags, *args)

    held = []

    def fake_urlopen(request, timeout=0):
        with open(lock) as other:
            try:
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                held.append(True)
            else:
                held.append(False)
        return _Resp(json.dumps(_page([], "t2")).encode())

    monkeypatch.setattr(os, "open", read_only_mount)
    monkeypatch.setattr(verity_http, "urlopen", fake_urlopen)
    certified = fetch_certified_records(settings)
    assert certified.available and [r.envelope.object_id for r in certified.records] == [_ENVELOPE]
    assert held == [True], "the pull ran without the lock"


@pytest.mark.parametrize("directory", ["missing", "read-only"])
def test_a_pull_that_cannot_write_beside_the_record_cache_goes_on_without_its_lock(tmp_path, monkeypatch, directory):
    """The record cache's directory is missing, or read-only with the cache in it: the lock file cannot be made beside
    the cache, nor the cache written, so the pull writes nothing over another's. It goes on without the lock, as an
    engine before it did: with the directory missing, it pulls and lays the set and caches nothing; with it read-only
    and Verity out of reach, it lays the cache's set. The next pull, in the same thread, the directory there and
    writable, takes the lock and writes the cache."""
    where = tmp_path / directory
    settings = Settings(verity_records_url="https://v/api/semantic/records/open",
                        verity_watermark_path=str(where / "verity-watermark.json"))
    if directory == "missing":
        asked = _serve(monkeypatch, _page([_own()], "t1"))
        certified = fetch_certified_records(settings)
        assert len(asked) == 1 and not where.exists()
    else:
        where.mkdir()
        _cache_holding(settings, _own())
        asked = _serve(monkeypatch, urllib.error.URLError("verity is down"))
        where.chmod(0o555)
        try:
            certified = fetch_certified_records(settings)
        finally:
            where.chmod(0o755)
        assert len(asked) == 1 and "since=t1" in asked[0]
    assert certified.available and [r.envelope.object_id for r in certified.records] == [_ENVELOPE]
    where.mkdir(exist_ok=True)
    _serve(monkeypatch, _page([_x("pii")], "t2"))
    fetch_certified_records(settings)
    assert _cache_entry_at(where, settings)["records"][-1] == _x("pii"), "the next pull wrote nothing"
    assert (where / "verity-watermark.json.lock").exists()


@_AS_ROOT
@pytest.mark.parametrize("served", ["a-delta-laid", "a-refusal"])
def test_a_pull_without_its_lock_writes_nothing_though_the_directory_becomes_writable(tmp_path, monkeypatch, caplog,
                                                                                    served):
    """The record cache's directory is read-only when the pull begins, so the pull goes on without the lock, and while
    it waits on Verity the directory becomes writable. A write now could replace what a pull holding the lock wrote, a
    refused version it recorded included, so the pull writes nothing: it lays what it was served, or is refused, and the
    cache is as it was, the run saying it is not written."""
    where = tmp_path / "read-only"
    where.mkdir()
    settings = Settings(verity_records_url="https://v/api/semantic/records/open",
                        verity_watermark_path=str(where / "verity-watermark.json"))
    _cache_holding(settings, _x("none"))
    cached = (where / "verity-watermark.json").read_bytes()

    def fake_urlopen(request, timeout=0):
        where.chmod(0o755)
        version = _x("pii") if served == "a-delta-laid" else _without_name(_x("phi"))
        return _Resp(json.dumps(_page([version], "t2")).encode())

    monkeypatch.setattr(verity_http, "urlopen", fake_urlopen)
    where.chmod(0o555)
    try:
        outcome = _outcome_of(fetch_certified_records, settings)
    finally:
        where.chmod(0o755)
    if served == "a-delta-laid":
        assert [r.payload.pii_level for r in outcome.records] == ["pii"]
    else:
        _assert_refused(outcome, unreadable=[("column", _ENVELOPE)])
        assert outcome.__context__ is None, "the refusal reads as raised while handling the lock's failure"
        assert "is not recorded" in caplog.text
    assert (where / "verity-watermark.json").read_bytes() == cached, "the pull without its lock wrote the cache"
    assert [path.name for path in where.iterdir()] == ["verity-watermark.json"]
    assert "not written: its directory could not be written when the pull began" in caplog.text


@pytest.mark.parametrize("deployment", ["no-records-url", "no-record-cache-path"])
def test_a_pull_with_no_record_cache_to_read_takes_no_lock(tmp_path, monkeypatch, deployment):
    """No records URL, or no path for the record cache: nothing is read or written beside a cache, so no lock is
    taken, and no lock file made."""
    from types import SimpleNamespace

    monkeypatch.chdir(tmp_path)
    if deployment == "no-records-url":
        certified = fetch_certified_records(Settings(store_path=str(tmp_path / "mnemiq.duckdb")))
        assert certified.available and certified.records == []
    else:
        _serve(monkeypatch, _page([_own()], "t1"))
        certified = fetch_certified_records(SimpleNamespace(verity_records_url="https://v/api/semantic/records/open"))
        assert [r.envelope.object_id for r in certified.records] == [_ENVELOPE]
    assert list(tmp_path.iterdir()) == []


# --- one record for each type and envelope id ------------------------------------------------------------------------


def _claimant_dimension(column: str) -> dict:
    """A version of the personal dimension `claimant_dim`, `phi`, reading `column`."""
    return _record("dimension", _dimension("claimant_dim", column, pii_level="phi"))


@pytest.mark.parametrize("path", ["a-full-pull", "a-full-pull-across-two-pages", "a-delta",
                                  "a-cache-an-earlier-engine-wrote"])
def test_one_record_is_laid_for_each_type_and_envelope_id_on_every_path(tmp_path, monkeypatch, path):
    """A personal dimension's expression changes from the claimant's name to the claim amount, and both versions are
    served in one pull (a recertification between two pages can serve both), or held in a cache an earlier engine wrote
    from such a pull. Laid as served, a full pull laid both, so both columns took the dimension's clearance, where the
    next empty delta's merge kept the later alone, and an outage laid the cache's both again: which column needs the
    clearance changed with nothing changed at Verity. One record is laid for each type and envelope id, the latest, on
    every path: the pull, an empty delta and an outage lay the same snapshot, and only the claim amount takes the
    clearance."""
    settings = _settings(tmp_path)
    earlier, later = _claimant_dimension("claimant_name"), _claimant_dimension("claim_amount")
    if path == "a-full-pull":
        first = [_page([earlier, later], "t1")]
    elif path == "a-full-pull-across-two-pages":
        first = [{"records": [earlier], "watermark": "t1", "next_cursor": "500"}, _page([later], "t1")]
    elif path == "a-delta":
        _cache_holding(settings, _claimant_dimension("adjuster_name"))
        first = [_page([earlier, later], "t2")]
    else:
        _cache_holding(settings, earlier, later)
        first = [urllib.error.URLError("verity is down")]
    _serve(monkeypatch, *first, _page([], "t9"), urllib.error.URLError("verity is down"))
    laid = []
    for _run in ("the-pull", "an-empty-delta", "an-outage"):
        snapshot, _protected = apply_certified_set(_snapshot(), fetch_certified_records(settings))
        laid.append(json.loads(snapshot.model_dump_json()))
        if _run == "the-pull" and path.startswith("a-full-pull"):
            assert _cached_entry(tmp_path, settings)["records"] == [later]
    assert laid[0] == laid[1] == laid[2]
    snapshot = Snapshot.model_validate(laid[0])
    assert [dimension.id for dimension in snapshot.dimensions] == ["claimant_dim"]
    assert _column(snapshot, "claims.claim_amount").pii_levels() == frozenset({"phi"})
    assert _column(snapshot, _PAYLOAD).pii_levels() == frozenset()


@pytest.mark.parametrize("mark", [[["column", _ENVELOPE]], 7, "column:claims.adjuster_name",
                                  [7, ["column"], ["column", 7], {"column": 1}]],
                         ids=["a-list-of-types-and-ids", "a-number", "a-string", "a-list-of-other-things"])
def test_a_cache_entry_key_this_engine_does_not_write_is_ignored(tmp_path, monkeypatch, mark):
    """A record cache entry carrying a key this engine does not write, whatever its shape, is read without error and
    the key ignored: the cached records are laid as any are, nothing is reported of them, and the next write of the
    cache leaves the key out."""
    settings = _settings(tmp_path)
    _cache_holding(settings, _x("phi"))
    data = json.loads(_sidecar(tmp_path))
    data["sources"][settings.verity_records_url]["kept_in_place"] = mark
    (tmp_path / "verity-watermark.json").write_text(json.dumps(data))
    _serve(monkeypatch, _page([], "t2"))
    certified = fetch_certified_records(settings)
    assert certified.available and certified.skipped == ()
    laid, _protected = apply_certified_set(_snapshot(), certified)
    assert _column(laid, _ENVELOPE).pii_level == "phi" and laid.jobs == []
    assert sorted(_cached_entry(tmp_path, settings)) == ["records", "synced_at", "watermark"]


# --- the overlay -------------------------------------------------------------------------------------------------------


def _laid(apply):
    """What `apply` returns, or the exception it raised instead."""
    try:
        return apply()
    except Exception as refused:  # noqa: BLE001 -- as `_outcome`
        return refused


def _unchecked(object_type: str, envelope_id: str, payload, *, attested: bool = True) -> CertifiedRecord:
    """A record built without the contract's check, as a caller handing records to the overlay could build one."""
    provenance = {"status": "certified", **({"certifier": "steward@acme.example"} if attested else {})}
    return CertifiedRecord.model_construct(
        envelope=RecordEnvelope(object_type=object_type, object_id=envelope_id, version="v1",
                                source_system="authored", provenance=provenance), payload=payload)


def test_the_overlay_refuses_a_column_record_whose_ids_differ_however_it_was_built():
    """A record that reached the overlay some other way than the pull, built without the contract's check: the overlay
    holds the records it is handed to the rule again and refuses the set whole. Were it laid, it would have to be laid,
    kept from the model and trusted for its level on its payload's column alone: the envelope column's own record,
    unattested, still could not lower that column, and the model could not rewrite what the other record certified."""
    unattested = CertifiedRecord.model_validate(_wire(_ENVELOPE, attested=False, pii_level="none"))
    unchecked = _unchecked("column", _ENVELOPE,
                           Column.model_validate(_wire(_PAYLOAD, pii_level="phi", description=_CERTIFIED)["payload"]))
    outcome = _laid(lambda: _enriched(CertifiedSet([unattested, unchecked]), adjuster_name="pii"))
    if isinstance(outcome, Snapshot):
        assert _column(outcome, _ENVELOPE).pii_level == "pii"
        assert _meaning(outcome, _PAYLOAD)[::2] == ("phi", _CERTIFIED)
    _assert_refused(outcome, ("column", _ENVELOPE, _PAYLOAD))


def test_the_overlay_refuses_a_metric_record_whose_ids_differ_however_it_was_built():
    """A metric record built without the contract's check, naming the operator's own metric in its envelope and another
    in its payload: refused whole. Were it laid, its reference would have to name the metric laid, so that only it read
    as certified."""
    imported = Metric.model_validate(_metric("claim_volume", status="imported"))
    unchecked = _unchecked("metric", "claim_volume", Metric.model_validate(_metric("unvetted_volume")))
    outcome = _laid(lambda: apply_certified_set(_snapshot(metrics=(imported,)), CertifiedSet([unchecked])))
    if isinstance(outcome, tuple):
        laid, _protected = outcome
        assert certified_metric_ids(laid) == frozenset({"unvetted_volume"})
        assert [(r.object_type, r.object_id) for r in laid.certified_refs] == [("metric", "unvetted_volume")]
    _assert_refused(outcome, ("metric", "claim_volume", "unvetted_volume"))


def test_the_overlay_refuses_a_record_changed_after_it_was_read():
    """A record read through the contract, then changed so that its payload names another column: refused whole."""
    record = CertifiedRecord.model_validate(_wire(_PAYLOAD, pii_level="phi"))
    record.payload.id = _ENVELOPE
    _assert_refused(_laid(lambda: apply_certified_set(_snapshot(), CertifiedSet([record]))),
                    ("column", _PAYLOAD, _ENVELOPE))


def test_the_concept_schemes_are_not_read_from_a_set_holding_such_a_record():
    """`certified_concept_schemes` reads a set before the overlay lays it (the enrich command binds them first), so it
    holds the records it is handed to the rule too, and refuses the set rather than reading a scheme from it."""
    from mnemiq.contract.concepts import ConceptScheme
    from mnemiq.enrichment.certified import certified_concept_schemes

    scheme = _unchecked("concept_scheme", "status_scheme", ConceptScheme.model_validate(_PAYLOADS["concept_scheme"]))
    _assert_refused(_laid(lambda: certified_concept_schemes([scheme])),
                    ("concept_scheme", "status_scheme", _PAYLOADS["concept_scheme"]["id"]))

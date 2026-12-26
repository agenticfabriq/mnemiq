from __future__ import annotations

from typing import Union

from pydantic import BaseModel, model_validator

from mnemiq.contract.semantic import (
    Column,
    Definition,
    Dimension,
    Example,
    Metric,
    Relationship,
    TableFacts,
)
from mnemiq.contract.concepts import ConceptScheme


class Provenance(BaseModel):
    """A portable trust marker: who vouched for a record and when. Optional -- unset on the
    local/open path, filled by the governed producer. Deliberately holds no governance
    machinery; `evidence_ref` is an opaque pointer, never the evidence content."""
    status: str                        # "certified" | "imported"
    certifier: str | None = None
    certified_at: str | None = None
    evidence_ref: str | None = None


class RecordEnvelope(BaseModel):
    """The thin wrapper around a per-object payload. `version` is a content hash of the payload
    (supplied by the producer); `provenance` is None until a governed producer sets it."""
    object_type: str
    object_id: str
    version: str
    source_system: str
    provenance: Provenance | None = None


PAYLOAD_TYPES: dict[str, type] = {
    "column": Column,
    "definition": Definition,
    "metric": Metric,
    "dimension": Dimension,
    "relationship": Relationship,
    "concept_scheme": ConceptScheme,
    "table_facts": TableFacts,
    "example": Example,
}

_Payload = Union[
    Column, Definition, Metric, Dimension, Relationship, ConceptScheme, TableFacts, Example
]


# The object types whose payload carries its own `id`: a record of one names its object twice, in its envelope's
# `object_id` and in its payload's `id`, and the two must agree (`_refuse_differing_ids`). Read off the payload types,
# so a type that gains an id is held to it.
PAYLOAD_ID_TYPES = frozenset(object_type for object_type, payload_type in PAYLOAD_TYPES.items()
                             if "id" in payload_type.model_fields)


def ids_agree(envelope_id, payload_id) -> bool:
    """Whether a record's envelope id and payload id are one string, compared exactly. The rule every check of it
    reads: the contract's validators, and the overlay's check of the records it is handed."""
    return isinstance(envelope_id, str) and isinstance(payload_id, str) and envelope_id == payload_id


def shown_id(value) -> str:
    """An id as a refusal names it: a string as it is; any other value by its type, a number with its value, and a
    container never by its contents, which a record could fill with a column's values."""
    if isinstance(value, str):
        return value
    if isinstance(value, (bool, int, float)):
        return f"<{type(value).__name__} {value!r}>"
    return f"<{type(value).__name__}>"


class RecordIdsDiffer(ValueError):
    """A record whose envelope and payload name different objects, refused by the contract with its type and two ids
    (as `shown_id` shows them). Raised in a validator, so it reaches a caller inside pydantic's `ValidationError`, as the
    `error` of the `value_error` it reports; the pull reads it there (`enrichment.certified._parse`) and refuses the
    whole set holding such a record. Named by its ids only: a record can state a column's codes, which are its values."""

    def __init__(self, object_type: str, envelope_id, payload_id) -> None:
        self.object_type, self.envelope_id, self.payload_id = object_type, shown_id(envelope_id), shown_id(payload_id)
        super().__init__(f"a {object_type} record names {self.envelope_id!r} in its envelope and "
                         f"{self.payload_id!r} in its payload")


def _refuse_differing_ids(object_type: str, envelope_id, payload_id) -> None:
    """A record whose payload carries an id names its object twice, as its envelope's `object_id` and its payload's
    `id`; the two must be one string, compared exactly (`ids_agree`). The record cache keeps one record per type and
    envelope id, while the overlay lays a record by its payload, and keeps a column record's fields from the model and
    trusts its level by its payload's id: a record whose ids differ would be laid as one object and stand in another's
    place, and which of the two it certifies cannot be told."""
    if not ids_agree(envelope_id, payload_id):
        raise RecordIdsDiffer(object_type, envelope_id, payload_id)


class CertifiedRecord(BaseModel):
    """One certifiable object plus its envelope. `object_type` in the envelope discriminates the
    payload; the payload is a reused domain type, never a parallel record type."""
    # The docstring above is the published schema's description. A record of a type whose payload carries an id names
    # one object in its envelope and its payload (`_refuse_differing_ids`), which both validators below check.
    envelope: RecordEnvelope
    payload: _Payload

    @model_validator(mode="before")
    @classmethod
    def _coerce_payload(cls, data):
        # Resolve the payload to the exact type named by object_type, so a round-trip is
        # unambiguous rather than left to union guessing.
        if isinstance(data, dict) and isinstance(data.get("payload"), dict):
            envelope = data.get("envelope") or {}
            object_type = envelope.get("object_type")
            payload_type = PAYLOAD_TYPES.get(object_type)
            if payload_type is None:
                raise ValueError(f"unknown object_type: {object_type!r}")
            # Read before the payload is: a record whose ids differ is refused as that, whatever else is wrong with it.
            # Two ids present and not one string differ, whatever their types, null included: an id is present where
            # its key is. A missing one leaves an unreadable record.
            if object_type in PAYLOAD_ID_TYPES and "object_id" in envelope and "id" in data["payload"]:
                _refuse_differing_ids(object_type, envelope["object_id"], data["payload"]["id"])
            data = dict(data)
            data["payload"] = payload_type.model_validate(data["payload"])
        return data

    @model_validator(mode="after")
    def _payload_matches_object_type(self):
        expected = PAYLOAD_TYPES.get(self.envelope.object_type)
        if expected is None:
            raise ValueError(f"unknown object_type: {self.envelope.object_type!r}")
        if not isinstance(self.payload, expected):
            raise ValueError(
                f"payload {type(self.payload).__name__} does not match "
                f"object_type {self.envelope.object_type!r}"
            )
        if self.envelope.object_type in PAYLOAD_ID_TYPES:
            _refuse_differing_ids(self.envelope.object_type, self.envelope.object_id, self.payload.id)
        return self

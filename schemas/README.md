# The open contract

`mnemiq-contract.schema.json` is the JSON Schema of the open contract, written from the engine's own types
(`mnemiq.contract.write_schema`): the snapshot, the trace, the identity context, the ontology records and the
certified record. `format_version` is its version.

## Certified records

A certified record is one object and its envelope: `envelope.object_type` names the payload's type, and
`envelope.object_id` is the record's id.

Where the payload's type carries its own `id` (`column`, `definition`, `metric`, `dimension`, `relationship`,
`concept_scheme`), the envelope's `object_id` and the payload's `id` must be the same string, compared exactly, case
included. The engine keeps a record by its type and envelope id and lays it by its payload's id, so a record whose
two ids differ cannot be told to be of either object. A certified set holding such a record is refused whole:
enrichment names each such record by its type and two ids and lays nothing of the set.

The rule covers the types whose payload carries an `id`; a `table_facts` or `example` payload carries none.

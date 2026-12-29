"""The questions and SQL people supplied, laid into a snapshot as its examples: the corrections approved here, and the
certified `example` records. The one way either gets in, each through the check a correction is given."""

from __future__ import annotations

from collections.abc import Callable, Iterable

from mnemiq.contract import CertifiedRecord, Example, Job, Snapshot
from mnemiq.contract.semantic import CertifiedRef
from mnemiq.enrichment.pipeline import content_version
from mnemiq.feedback.check import Checked, Failed
from mnemiq.feedback.corrections import Correction, at_odds, same_question

CORRECTION, CERTIFIED = "correction", "certified"
_REFUSED = {CORRECTION: "correction_refused", CERTIFIED: "certified_example_refused"}

Check = Callable[[str], Checked | Failed]


def lay_corrections(snapshot: Snapshot, check: Check, corrections: Iterable[Correction]) -> Snapshot:
    """`snapshot` holding the approved ones of `corrections` that are of its source and pass `check`, and no other: one
    laid before and since retired goes. Each is laid as the plan the check approved and the tables that reads, never as
    typed. One left out has a job saying why (`left_out`).

    Laid after the certified examples: a question one of those answers is theirs."""
    held = list(corrections)
    mine = [one for one in held if one.state == "approved" and one.source_id == snapshot.source_id]
    others = [example for example in snapshot.examples if example.source != CORRECTION]
    certified = [example.question for example in others if example.source == CERTIFIED]

    def laid(one: Correction) -> Example | str:
        if any(same_question(one.question, question) for question in certified):
            return "a certified example answers this question"
        if other := at_odds(one, held):
            return f"{', '.join(other)} is approved for this question too: retire one of them"
        return _example(one.question, check(one.sql), source=CORRECTION, correction_id=one.id)

    return _with(snapshot, others, CORRECTION, [(one.id, laid(one)) for one in mine])


def lay_certified(snapshot: Snapshot, check: Check, records: Iterable[CertifiedRecord]) -> Snapshot:
    """`snapshot` holding the certified `example` records among `records` that pass `check`, in place of any it held.
    The tables a record states are not believed: who may see its SQL is decided by what that reads."""
    given = {record.envelope.object_id: record for record in records if record.envelope.object_type == "example"}
    others = [example for example in snapshot.examples if example.source != CERTIFIED]
    laid = [(id_, _example(record.payload.question, check(record.payload.sql), source=CERTIFIED))
            for id_, record in given.items()]
    held = {id_ for id_, example in laid if isinstance(example, Example)}
    refs = [ref for ref in snapshot.certified_refs if ref.object_type != "example"]
    refs += [CertifiedRef(object_type="example", object_id=id_, version_hash=given[id_].envelope.version)
             for id_ in held]
    refs.sort(key=lambda ref: (ref.object_type, ref.object_id))
    return _with(snapshot.model_copy(update={"certified_refs": refs}), others, CERTIFIED, laid)


def corrections_in(snapshot: Snapshot) -> int:
    return sum(example.source == CORRECTION for example in snapshot.examples)


def left_out(snapshot: Snapshot) -> list[tuple[str, str]]:
    """(what, why) for each correction or certified example `snapshot` was to hold and does not."""
    named = {_REFUSED[CORRECTION]: "correction", _REFUSED[CERTIFIED]: "certified example"}
    return [(f"{named[job.kind]} {job.checkpoints[0]}", job.detail or "") for job in snapshot.jobs if job.kind in named]


def unmarked_certified(snapshot: Snapshot) -> bool:
    """Whether an engine from before examples said whose they are laid certified ones in `snapshot`: which are theirs
    cannot be told, and the tables they state are not what the check read."""
    return (any(ref.object_type == "example" for ref in snapshot.certified_refs)
            and not any(example.source == CERTIFIED for example in snapshot.examples))


def _example(question: str, checked: Checked | Failed, **whose) -> Example | str:
    if isinstance(checked, Failed):
        return checked.brief or checked.reason
    if not checked.tables:
        return "it reads no table, so nothing says who may see it"
    return Example(question=question, sql=checked.gold, tables=checked.tables, object_id=checked.tables[0], **whose)


def _with(snapshot: Snapshot, others: list[Example], source: str, laid: list[tuple[str, Example | str]]) -> Snapshot:
    kind = _REFUSED[source]
    refused = [Job(id=f"{kind}:{id_}", source_id=snapshot.source_id, kind=kind, status="refused", detail=why,
                   checkpoints=[id_]) for id_, why in laid if isinstance(why, str)]
    made = snapshot.model_copy(update={
        "examples": [*others, *(example for _id, example in laid if isinstance(example, Example))],
        "jobs": [*(job for job in snapshot.jobs if job.kind != kind), *refused]})
    return made.model_copy(update={"version": content_version(made)})

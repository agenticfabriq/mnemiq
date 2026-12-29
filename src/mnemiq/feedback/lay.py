"""The questions and SQL people supplied, laid into a snapshot: the corrections approved here, and the certified `example`
records among its examples. The one way either gets in, each through the check a correction is given."""

from __future__ import annotations

from collections.abc import Callable, Iterable

from mnemiq.contract import ApprovedCorrection, CertifiedRecord, Example, Job, Snapshot
from mnemiq.contract.semantic import CertifiedRef
from mnemiq.enrichment.pipeline import content_version
from mnemiq.feedback.check import Checked, Failed
from mnemiq.feedback.corrections import Correction, at_odds, same_question

CERTIFIED = "certified"
_CORRECTION_REFUSED, _CERTIFIED_REFUSED = "correction_refused", "certified_example_refused"

Check = Callable[[str], Checked | Failed]


def lay_corrections(snapshot: Snapshot, check: Check, corrections: Iterable[Correction]) -> Snapshot:
    """`snapshot` holding the approved ones of `corrections` that are of its source and pass `check`, and no other: one
    laid before and since retired goes. Each is laid as the plan the check approved and the tables that reads, never as
    typed. One left out has a job saying why (`left_out`).

    Laid after the certified examples: a question one of those answers is theirs."""
    held = list(corrections)
    certified = [example.question for example in snapshot.examples if example.source == CERTIFIED]

    def laid(one: Correction) -> ApprovedCorrection | str:
        if any(same_question(one.question, question) for question in certified):
            return "a certified example answers this question"
        if other := at_odds(one, held):
            return _rivals(other)
        checked = _laid(one.question, check(one.sql))
        return checked if isinstance(checked, str) else ApprovedCorrection(correction_id=one.id, **checked)

    found = [(one.id, laid(one)) for one in held if one.state == "approved" and one.source_id == snapshot.source_id]
    return _versioned(snapshot, _CORRECTION_REFUSED, found,
                      corrections=[one for _id, one in found if not isinstance(one, str)])


def still_approved(snapshot: Snapshot, before: Iterable[Correction], now: Iterable[Correction]) -> Snapshot:
    """`snapshot`, laid from the corrections `before`, without any the file as it is `now` does not hold approved with the
    question and SQL that were checked, of its source and at odds with none. One changed since, or since given a rival, has
    a job saying so; one retired since was meant to go. Nothing is run, so one approved since is not laid."""
    now = list(now)

    def approved(corrections: Iterable[Correction]) -> dict[str, Correction]:
        return {one.id: one for one in corrections if one.state == "approved" and one.source_id == snapshot.source_id}

    was, is_ = approved(before), approved(now)
    why = {}
    for id_ in [one.correction_id for one in snapshot.corrections]:
        one = is_.get(id_)
        if one is None:
            why[id_] = None
        elif (one.question, one.sql) != (was[id_].question, was[id_].sql):
            why[id_] = "it was changed while it was checked: run `mnemiq corrections apply`"
        elif other := at_odds(one, now):
            why[id_] = _rivals(other)
    if not (gone := set(why)):
        return snapshot
    changed = [_refusal(snapshot, _CORRECTION_REFUSED, id_, said) for id_, said in why.items() if said]
    left = snapshot.model_copy(update={"corrections": [c for c in snapshot.corrections if c.correction_id not in gone],
                                       "jobs": [*snapshot.jobs, *changed]})
    return left.model_copy(update={"version": content_version(left)})


def lay_certified(snapshot: Snapshot, check: Check, records: Iterable[CertifiedRecord]) -> Snapshot:
    """`snapshot` holding the certified `example` records among `records` that pass `check`, in place of any it held.
    The tables a record states are not believed: who may see its SQL is decided by what that reads."""
    given = {record.envelope.object_id: record for record in records if record.envelope.object_type == "example"}
    found: list[tuple[str, Example | str]] = []
    for id_, record in given.items():
        checked = _laid(record.payload.question, check(record.payload.sql))
        found.append((id_, checked if isinstance(checked, str) else Example(source=CERTIFIED, **checked)))
    refs = [ref for ref in snapshot.certified_refs if ref.object_type != "example"]
    refs += [CertifiedRef(object_type="example", object_id=id_, version_hash=given[id_].envelope.version)
             for id_, one in found if isinstance(one, Example)]
    refs.sort(key=lambda ref: (ref.object_type, ref.object_id))
    return _versioned(snapshot, _CERTIFIED_REFUSED, found, certified_refs=refs, examples=[
        *(example for example in snapshot.examples if example.source != CERTIFIED),
        *(one for _id, one in found if isinstance(one, Example))])


def left_out(snapshot: Snapshot) -> list[tuple[str, str]]:
    """(what, why) for each correction or certified example `snapshot` was to hold and does not."""
    named = {_CORRECTION_REFUSED: "correction", _CERTIFIED_REFUSED: "certified example"}
    return [(f"{named[job.kind]} {job.checkpoints[0]}", job.detail or "") for job in snapshot.jobs if job.kind in named]


def unmarked_certified(snapshot: Snapshot) -> bool:
    """Whether an engine from before examples said whose they are laid certified ones in `snapshot`: which are theirs
    cannot be told, and the tables they state are not what the check read."""
    return (any(ref.object_type == "example" for ref in snapshot.certified_refs)
            and not any(example.source == CERTIFIED for example in snapshot.examples))


def _laid(question: str, checked: Checked | Failed) -> dict | str:
    if isinstance(checked, Failed):
        return checked.brief or checked.reason
    if not checked.tables:
        return "it reads no table, so nothing says who may see it"
    return {"question": question, "sql": checked.gold, "tables": checked.tables, "object_id": checked.tables[0]}


def _versioned(snapshot: Snapshot, kind: str, found: list[tuple[str, Example | str]], **laid) -> Snapshot:
    refused = [_refusal(snapshot, kind, id_, why) for id_, why in found if isinstance(why, str)]
    made = snapshot.model_copy(update={**laid, "jobs": [*(job for job in snapshot.jobs if job.kind != kind), *refused]})
    return made.model_copy(update={"version": content_version(made)})


def _rivals(other: list[str]) -> str:
    return f"{', '.join(other)} is approved for this question too: retire one of them"


def _refusal(snapshot: Snapshot, kind: str, id_: str, why: str) -> Job:
    return Job(id=f"{kind}:{id_}", source_id=snapshot.source_id, kind=kind, status="refused", detail=why, checkpoints=[id_])

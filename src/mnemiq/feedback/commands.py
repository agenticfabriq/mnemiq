"""`mnemiq feedback` and `mnemiq corrections`: a person's answer to a question the engine got wrong or declined, checked,
kept, and approved or retired. Nothing here shows a correction to a model."""

from __future__ import annotations

import os
import sys
from datetime import UTC, datetime

from mnemiq.feedback.capture import capture_fix, case_id
from mnemiq.feedback.check import Checked, Failed, check_correction
from mnemiq.feedback.corrections import (
    Correction, CorrectionsError, at_odds, corrections_path, load_corrections, save_corrections,
)

_NOT_SHOWN = "It is not shown to the model: this version keeps corrections and does not serve them."


def feedback(settings, args) -> int:
    return _said(_feedback, settings, args)


def corrections(settings, args) -> int:
    return _said({"list": _list, "approve": _approve, "retire": _retire}[args.corrections_command], settings, args)


def _said(command, settings, args) -> int:
    try:
        return command(settings, args)
    except CorrectionsError as exc:
        print(str(exc), file=sys.stderr)
        return 1


def _feedback(settings, args) -> int:
    by, path = _who(settings, args), corrections_path(settings)
    held = load_corrections(path)  # before the source is read: a file that cannot be used costs nothing
    source_id, snapshot, adapter = _source(settings)
    checked = check_correction(args.sql, snapshot, adapter)
    if isinstance(checked, Failed):
        raise CorrectionsError(f"not saved: {checked.reason}")
    mine = Correction(id=case_id(args.question, args.sql, source_id), source_id=source_id, question=args.question,
                      sql=args.sql, by=by, at=_now(), note=args.note)
    before = next((c for c in held if c.id == mine.id), None)
    if before is None:
        save_corrections(path, [*held, mine])
        print(f"saved {mine.id} as waiting -> {path}")
    else:
        print(f"{mine.id} is already saved, {before.state} -> {path}")
    golden = args.golden or os.path.join(os.path.dirname(path) or ".", "eval-cases.json")
    try:
        capture_fix(args.question, args.sql, source_id, golden)
        print(f"kept as an eval case -> {golden}")
    except (OSError, ValueError) as exc:
        raise CorrectionsError(f"the correction is saved, and its eval case is not: {golden}: {exc}") from exc
    if other := at_odds(mine, held):
        print(f"{', '.join(other)} is approved and answers this question another way: retire it before approving this one")
    if checked.personal:
        print("It compares a personal column with a value: approving it will ask for --yes")
    print(f"To approve it: mnemiq corrections approve {mine.id}\n{_NOT_SHOWN}")
    return 0


def _list(settings, args) -> int:
    path = corrections_path(settings)
    held = load_corrections(path)
    if not held:
        print(f"no corrections in {path}")
        return 0
    source_id = snapshot = adapter = None
    if args.check:
        source_id, snapshot, adapter = _source(settings)
    for one in held:
        approved = f", approved by {one.approved_by} {_day(one.approved_at)}" if one.approved_by else ""
        print(f"{one.id}  {one.state:<8}  {one.source_id}  by {one.by} {_day(one.at)}{approved}  {one.question}")
        if one.note:
            print(f"    note: {one.note}")
        if args.check and one.state != "retired":
            if one.source_id != source_id:
                print(f"    not checked: this deployment reads {source_id}")
            elif isinstance(checked := check_correction(one.sql, snapshot, adapter), Failed):
                print(f"    FAILS: {checked.reason}")
            elif other := at_odds(one, held):
                print(f"    AT ODDS with {', '.join(other)}, which answers its question another way")
            else:
                print(f"    passes, reading {', '.join(checked.tables)}")
    return 0


def _approve(settings, args) -> int:
    by, path = _who(settings, args), corrections_path(settings)
    held = load_corrections(path)
    mine = _find(held, args.id, path)
    if mine.state == "approved":
        print(f"{mine.id} is already approved, by {mine.approved_by}")
        return 0
    source_id, snapshot, adapter = _source(settings)
    if mine.source_id != source_id:
        raise CorrectionsError(f"not approved: {mine.id} is for source {mine.source_id}, and this deployment reads {source_id}")
    checked: Checked | Failed = check_correction(mine.sql, snapshot, adapter)
    if isinstance(checked, Failed):
        raise CorrectionsError(f"not approved: {checked.reason}")
    if other := at_odds(mine, held):
        raise CorrectionsError(f"not approved: {', '.join(other)} is approved and answers this question another way. "
                               f"Retire it first: mnemiq corrections retire {other[0]}")
    if checked.personal and not args.yes:
        raise CorrectionsError("not approved: it compares a personal column with a value, and its question may name the "
                               "person. Read both, then pass --yes")
    _replace(path, held, mine.model_copy(update={"state": "approved", "approved_by": by, "approved_at": _now()}))
    print(f"approved {mine.id}, reading {', '.join(checked.tables)}\n{_NOT_SHOWN}")
    return 0


def _retire(settings, args) -> int:
    path = corrections_path(settings)
    held = load_corrections(path)
    mine = _find(held, args.id, path)
    if mine.state == "retired":
        print(f"{mine.id} is already retired")
        return 0
    _replace(path, held, mine.model_copy(update={"state": "retired", "approved_by": None, "approved_at": None}))
    print(f"retired {mine.id}")
    return 0


def _who(settings, args) -> str:
    by = (args.by or settings.principal or "").strip()
    if not by:
        raise CorrectionsError("say who you are with --by, or set MNEMIQ_PRINCIPAL: the file records who wrote and who "
                               "approved each correction")
    return by


def _source(settings):
    """The source this deployment reads: its id, its latest snapshot, and the adapter `mnemiq enrich` reads it through."""
    from mnemiq.adapters.resolve import SourceUnconfigured, UnknownSourceKind
    from mnemiq.cli import _enrichment_source
    from mnemiq.store.bootstrap import init_store
    from mnemiq.store.snapshot_store import current_version, load_snapshot

    if settings.superset_mode:
        raise CorrectionsError("corrections are not kept in Superset mode, which shows the model no example: a "
                               "correction's SQL can hold a value read outside Superset's own row rules")
    try:
        spec, adapter = _enrichment_source(settings)
    except (SourceUnconfigured, UnknownSourceKind) as exc:
        raise CorrectionsError(str(exc)) from exc
    con = init_store(settings.store_path, local_only=settings.local_only)
    try:
        version = current_version(con, spec.id)
        if version is None:
            raise CorrectionsError(f"no snapshot for {spec.id!r}: run `mnemiq enrich` first, so the correction can be "
                                   "checked")
        return spec.id, load_snapshot(con, version), adapter
    finally:
        con.close()


def _find(held: list[Correction], id_: str, path: str) -> Correction:
    found = next((c for c in held if c.id == id_), None)
    if found is None:
        raise CorrectionsError(f"no correction {id_} in {path}: `mnemiq corrections list` names them")
    return found


def _replace(path: str, held: list[Correction], one: Correction) -> None:
    save_corrections(path, [one if c.id == one.id else c for c in held])


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _day(at: str | None) -> str:
    return (at or "")[:10]

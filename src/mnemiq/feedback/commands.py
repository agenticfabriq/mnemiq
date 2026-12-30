"""`mnemiq feedback` and `mnemiq corrections`: a person's answer to a question the engine got wrong or declined, checked,
kept, approved or retired, and laid in the snapshot answers are written from."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
from functools import cache, partial
from typing import NamedTuple

from mnemiq.contract import Snapshot
from mnemiq.feedback.capture import capture_fix, case_id
from mnemiq.feedback.check import Checked, Failed, check_correction, source_answers, unquoted
from mnemiq.feedback.corrections import (
    Correction, CorrectionsError, at_odds, changing, corrections_path, kept_as_it_is, load_corrections, save_corrections,
)
from mnemiq.feedback.lay import (
    Check, lay_certified, lay_corrections, left_out, still_approved, unmarked_certified,
)

_OFF = "The model is shown corrections only where `corrections_min_similarity` is set, and it is off unless you set it."


def feedback(settings, args) -> int:
    return _said(_feedback, settings, args)


def corrections(settings, args) -> int:
    return _said({"list": _list, "approve": _approve, "retire": _retire, "apply": _apply}[args.corrections_command],
                 settings, args)


def _said(command, settings, args) -> int:
    try:
        return command(settings, args)
    except CorrectionsError as exc:
        print(str(exc), file=sys.stderr)
        return 1


@contextmanager
def _changing(path: str) -> Iterator[list[Correction]]:
    try:
        with changing(path) as held:
            yield held
    except OSError as exc:  # the folder is not writable, or the disk is full
        raise CorrectionsError(f"the corrections file {path} could not be changed: {exc}") from exc


def _feedback(settings, args) -> int:
    by, path = _who(settings, args), corrections_path(settings)
    load_corrections(path)  # before the source is read: a file that cannot be used costs nothing
    read = _source(settings)
    source_id, checked = read.id, read.check(args.sql)
    if isinstance(checked, Failed):
        raise CorrectionsError(f"not saved: {checked.reason}")
    mine = Correction(id=case_id(args.question, args.sql, source_id), source_id=source_id, question=args.question,
                      sql=args.sql, by=by, at=_now(), note=args.note)
    golden = args.golden or os.path.join(os.path.dirname(path) or ".", "eval-cases.json")
    with _changing(path) as held:  # read again: the check can take as long as the SQL does
        before = next((c for c in held if c.id == mine.id), None)
        if before is None:
            save_corrections(path, [*held, mine])
    try:
        capture_fix(mine.id, args.question, checked.gold, source_id, golden, like=path)
    except (OSError, ValueError) as exc:
        raise CorrectionsError(f"{mine.id} is saved, and its eval case is not: {golden}: {exc}") from exc
    print(f"saved {mine.id} as waiting -> {path}" if before is None else
          f"{mine.id} is already saved, {before.state} -> {path}")
    print(f"kept as an eval case -> {golden}")
    if other := at_odds(mine, held):
        print(f"{', '.join(other)} is approved and answers this question another way: retire it before approving this one")
    if checked.personal:
        print("It reads a personal column and holds a written value, so it may name a person: approving it will ask for "
              "--yes")
    print(f"To approve it: mnemiq corrections approve {mine.id}\n{_OFF}")
    return 0


def _list(settings, args) -> int:
    path = corrections_path(settings)
    held = load_corrections(path)
    if not held:
        print(f"no corrections in {path}")
        return 0
    if not args.check:
        _print(held, lambda one: _odds(one, held) if one.state == "approved" else [])
        return 0
    read = _source(settings)
    _print(held, partial(_standing, held=held, source_id=read.id, check=read.check))
    return 0


def _print(held: list[Correction], standing: Callable[[Correction], list[str]]) -> None:
    for one in held:
        approved = f", approved by {one.approved_by} {_day(one.approved_at)}" if one.approved_by else ""
        print(f"{one.id}  {one.state:<8}  {one.source_id}  by {one.by} {_day(one.at)}{approved}  {one.question}")
        for line in ([f"note: {one.note}"] if one.note else []) + standing(one):
            print(f"    {line}")


def _standing(one: Correction, held: list[Correction], source_id: str, check) -> list[str]:
    """What `--check` says of a correction; nothing of a retired one."""
    if one.state == "retired":
        return []
    odds = _odds(one, held)
    if one.source_id != source_id:
        return [f"not checked: this deployment reads {source_id}", *odds]
    checked = check(one.sql)
    if isinstance(checked, Failed):
        return [f"FAILS: {checked.reason}", *odds]
    return odds or [f"passes, reading {', '.join(checked.tables)}"]


def _odds(one: Correction, held: list[Correction]) -> list[str]:
    other = at_odds(one, held)
    return [f"AT ODDS with {', '.join(other)}, which answers its question another way"] if other else []


def _approve(settings, args) -> int:
    by, path = _who(settings, args), corrections_path(settings)
    held = load_corrections(path)
    mine = _find(held, args.id, path)
    if mine.state == "approved":
        if other := at_odds(mine, held):  # two people's approvals, brought together by a merge of the file
            raise CorrectionsError(f"{mine.id} is already approved, and so is {', '.join(other)}, which answers its question "
                                   "another way. Retire one of them")
        print(f"{mine.id} is already approved, by {mine.approved_by}")
        return 0
    read = _source(settings)
    if mine.source_id != read.id:
        raise CorrectionsError(f"not approved: {mine.id} is for source {mine.source_id}, and this deployment reads "
                               f"{read.id}")
    checked = read.check(mine.sql)
    if isinstance(checked, Failed):
        raise CorrectionsError(f"not approved: {checked.reason}")
    if checked.personal and not args.yes:
        raise CorrectionsError("not approved: it reads a personal column and holds a written value, so it or its question "
                               "may name a person. Read both, then pass --yes")
    with _changing(path) as held:  # read again: what was checked is what is approved, beside what is approved by now
        if _find(held, args.id, path) != mine:
            raise CorrectionsError(f"not approved: {mine.id} was changed while it was checked. Look at it again: mnemiq "
                                   "corrections list")
        if other := at_odds(mine, held):
            raise CorrectionsError(f"not approved: {', '.join(other)} is approved and answers this question another way. "
                                   f"Retire it first: mnemiq corrections retire {other[0]}")
        _replace(path, held, mine.model_copy(update={"state": "approved", "approved_by": by, "approved_at": _now()}))
    print(f"approved {mine.id}, reading {', '.join(checked.tables)}\nTo lay it in the snapshot: mnemiq corrections apply "
          f"(`mnemiq enrich` does too)\n{_OFF}")
    return 0


def _retire(settings, args) -> int:
    path = corrections_path(settings)
    with _changing(path) as held:
        mine = _find(held, args.id, path)
        if mine.state != "retired":
            _replace(path, held, mine.model_copy(update={"state": "retired", "approved_by": None, "approved_at": None}))
    print(f"{mine.id} is already retired" if mine.state == "retired" else
          f"retired {mine.id}\nIf it was laid in the snapshot, it stays there until: mnemiq corrections apply\nIts eval case "
          "stays where `mnemiq feedback` put it: take it out if its SQL is wrong")
    return 0


def _apply(settings, args) -> int:
    import duckdb

    from mnemiq.cli import index_latest, publish
    from mnemiq.llm.embeddings import LLMEmbedder
    from mnemiq.store.snapshot_store import current_version, load_snapshot

    path = corrections_path(settings)
    held = load_corrections(path)
    source_id, snapshot, check, answers = _source(settings)
    try:
        LLMEmbedder(settings)  # asked before the source is: with nowhere to embed, its index could not be made
    except RuntimeError as exc:
        raise CorrectionsError(str(exc)) from exc
    laid = lay_corrections(snapshot, partial(_settled, check=check, answers=answers), held)
    with _store(settings) as con:
        latest = current_version(con, source_id)
        if latest is None:
            raise CorrectionsError(f"nothing applied: the store holds no snapshot of {source_id!r} any more: run `mnemiq enrich`")
        if load_snapshot(con, latest) != snapshot:
            raise CorrectionsError("nothing applied: a newer snapshot was saved while the SQL was checked. Run it again")
        # Each source's, since the one index of a federation is made from them all.
        earlier = [spec.id for spec in settings.source_specs() if (version := current_version(con, spec.id)) is not None
                   and unmarked_certified(load_snapshot(con, version))]
        if earlier:
            raise CorrectionsError(f"nothing applied: the snapshot of {', '.join(earlier)} is an earlier version's, and does not "
                                   "say which of its examples are certified: run `mnemiq enrich` first")
        try:
            if (versions := index_latest(settings, con, saving=laid, turn=_unchanged(path, held))) is None:
                raise CorrectionsError("nothing applied")  # another source of the federation, which it said
        except (OSError, duckdb.Error) as exc:
            raise CorrectionsError(f"nothing applied: {exc}") from exc
        print(f"{len(laid.corrections)} approved correction(s) laid in snapshot {laid.version}")
        say_left_out(laid)
        try:  # the file is free by now, and the store is not, as in `mnemiq build`: the replicas are told in the order saved
            publish(settings, versions)
        except Exception as exc:
            raise CorrectionsError(f"snapshot {laid.version} is saved with its index, and the replicas were not told of it "
                                   f"({type(exc).__name__}): run `mnemiq build`") from exc
    print(_OFF)
    return 0


@contextmanager
def _unchanged(path: str, held: list[Correction]) -> Iterator[None]:
    """The corrections file, still as it was `held` and kept so until the block ends. An OSError of its lock is said by
    the caller, as one of the store is."""
    with kept_as_it_is(path) as now:
        if now != held:
            raise CorrectionsError(f"nothing applied: {path} was changed since it was read. Run it again")
        yield


@contextmanager
def as_it_may_be_saved(settings, snapshot: Snapshot, *, checked: list[Correction]) -> Iterator[Snapshot]:
    """`snapshot`, as enrichment made it from the corrections it `checked`, without any retired or changed since, and the
    file kept as it is until the block that saves it ends. With none where the file can be read no more: enrichment took
    hours, and the corrections can be laid after it."""
    if not snapshot.corrections:
        yield snapshot
        return
    with ExitStack() as turn:
        try:
            now = turn.enter_context(kept_as_it_is(corrections_path(settings)))
        except (OSError, CorrectionsError) as exc:
            print(f"WARNING: no correction is laid: {exc}. Once it is mended, run `mnemiq corrections apply`", file=sys.stderr)
            now = []
        yield still_approved(snapshot, checked, now)


def _settled(sql: str, *, check: Check, answers: Callable[[], bool]) -> Checked | Failed:
    """What is true of `sql` rather than of the moment it was asked, or nothing is applied: one left out for an outage would
    take a good correction out of the snapshot."""
    with unquoted():
        checked = check(sql)
    if isinstance(checked, Failed) and not checked.unanswered:
        if not answers():
            raise CorrectionsError("nothing applied: the source does not answer. Run it again once it does, or `mnemiq enrich` "
                                   "if its tables are gone")
        with unquoted():
            checked = check(sql)  # it answers now, and may not have then
    if isinstance(checked, Failed) and checked.unanswered:
        raise CorrectionsError(f"nothing applied: {checked.reason.rstrip('.')}. Run it again once the source answers")
    return checked


def supplied(settings, snapshot, adapter, *, records, corrections, harvested):
    """`snapshot`, about to be saved or used by whoever made it, holding what people supplied as examples: the certified
    ones among `records` and the approved ones among `corrections`, each checked through `adapter` and against the values
    `harvested` gives, read only where there is one to check. In Superset mode, which shows the model no example, none
    is: what is run there runs as the service user."""
    from mnemiq.duckdb_extensions import connect_duckdb
    from mnemiq.semantic.values import ValueIndex

    @cache
    def values():
        return ValueIndex(connect_duckdb(local_only=settings.local_only), source_id=snapshot.source_id).holding(harvested())

    def check(sql: str) -> Checked | Failed:
        if settings.superset_mode:
            return Failed("Superset mode shows the model no example")
        with unquoted():
            return check_correction(sql, snapshot, adapter, values=values())

    recorded = getattr(adapter, "timed_out", [])
    cut = len(recorded)
    laid = lay_corrections(lay_certified(snapshot, check, records), check, corrections)
    del recorded[cut:]  # each says so itself (`left_out`), under the answer's time limit and not enrichment's
    return laid


def say_left_out(snapshot: Snapshot) -> None:
    out = left_out(snapshot)
    for what, why in out:
        print(f"WARNING: {what} is left out: {why}", file=sys.stderr)
    if any(what.startswith("correction ") for what, _why in out):
        print("`mnemiq corrections list --check` says more of each correction", file=sys.stderr)


def _who(settings, args) -> str:
    by = (args.by or settings.principal or "").strip()
    if not by:
        raise CorrectionsError("say who you are with --by, or set MNEMIQ_PRINCIPAL: the file records who wrote and who "
                               "approved each correction")
    return by


class _Source(NamedTuple):
    """What a command reads: the source's id, its latest snapshot, the check of a statement against that snapshot and the
    values it was saved with, and whether the source answers at all, each through the adapter `mnemiq enrich` reads the
    source by."""

    id: str
    snapshot: Snapshot
    check: Check
    answers: Callable[[], bool]


def _source(settings) -> _Source:
    """The store is closed by the time this returns: one process has it open at a time, and an `enrich` may want it while
    a person's SQL runs."""
    from mnemiq.adapters import place
    from mnemiq.adapters.resolve import SourceUnconfigured, UnknownSourceKind
    from mnemiq.cli import _enrichment_source
    from mnemiq.duckdb_extensions import connect_duckdb
    from mnemiq.semantic.values import ValueIndex
    from mnemiq.store.snapshot_store import current_version, load_snapshot

    if settings.superset_mode:
        raise CorrectionsError("corrections are not kept in Superset mode, which shows the model no example: a "
                               "correction's SQL can hold a value read outside Superset's own row rules")
    try:
        spec, adapter = _enrichment_source(settings)
    except (SourceUnconfigured, UnknownSourceKind) as exc:
        raise CorrectionsError(str(exc)) from exc
    with _store(settings) as con:
        version = current_version(con, spec.id)
        if version is None:
            raise CorrectionsError(f"no snapshot for {spec.id!r}: run `mnemiq enrich` first, so the correction can be "
                                   "checked")
        snapshot = load_snapshot(con, version)
        if (why := place.elsewhere(settings, spec, snapshot.made_from, place.connected(adapter, [spec], settings)[spec.id])) is not None:
            raise CorrectionsError(why)
        values = ValueIndex(con, source_id=snapshot.source_id).at(snapshot.value_index_digest).copied_to(
            connect_duckdb(local_only=settings.local_only))
    return _Source(spec.id, snapshot, lambda sql: check_correction(sql, snapshot, adapter, values=values),
                   lambda: source_answers(snapshot, adapter))


@contextmanager
def _store(settings):
    """The deployment's store, open for as long as the block runs."""
    import duckdb

    from mnemiq.store.bootstrap import init_store

    try:
        con = init_store(settings.store_path, local_only=settings.local_only)
    except duckdb.IOException as exc:
        if "Could not set lock on file" in str(exc):
            raise CorrectionsError(f"another process has the store {settings.store_path} open: try again once the "
                                   "`enrich`, `build` or server using it has ended") from exc
        raise CorrectionsError(f"the store {settings.store_path} could not be opened: {exc}") from exc
    try:
        yield con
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

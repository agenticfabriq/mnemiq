"""Saving what `mnemiq enrich` made. It is hours of model calls, saved at their end into a store one process may have open
at a time, which a running server has for as long as it runs. So a finished run is in a file before anything else is done
with it, waits for the store, and is saved from that file by `mnemiq enrich --finish`, with nothing read or asked again,
where it could not be."""

from __future__ import annotations

import os
import re
import shlex
import sys
import tempfile
import time
from contextlib import suppress
from datetime import datetime
from typing import Literal, NamedTuple

import duckdb
from pydantic import BaseModel, ConfigDict, ValidationError

from mnemiq.contract import Snapshot
from mnemiq.feedback.corrections import Correction
from mnemiq.ontology.records import OntologyRecords

WAIT_S = 600.0  # a `build` or an `apply` is done by then; a server is not
EVERY_S = 2.0
_SUFFIX = ".unsaved.json"


class StoreInUse(RuntimeError):
    """Another process has the store open. The message names it."""


class NotSaved(ValueError):
    """Why nothing is saved, in a sentence for the operator."""


class Superseded(NotSaved):
    """The store holds a snapshot this run may not replace, so it will not be saved later either."""


class Unsaved(BaseModel):
    """All a run writes to the store, as it is kept while it cannot be."""

    model_config = ConfigDict(extra="forbid")

    format: Literal[1] = 1
    snapshot: Snapshot
    values: list[tuple[str, str, str]] | None  # as `harvest_values` gives them; None through Superset, which harvests none
    # Those checked as the snapshot's were laid: one retired since is not saved with it. None for a run that lays none.
    corrections: list[Correction] | None
    ontology: OntologyRecords | None
    added_to: str | None = None  # under --add, when the snapshot it was merged with was made


class Saved(NamedTuple):
    snapshot: Snapshot
    values: int
    pruned: list
    concepts: int
    not_laid: list[str]  # the corrections approved since the run read them


def store_warning(settings) -> str | None:
    """What to say of the store before a run that will save to it: that another process has it open, which it may not by
    the end. Raises `NotSaved` for one that will never open, before the run costs anything."""
    path = settings.store_path
    folder = os.path.dirname(path) or "."
    if not os.path.exists(path):
        if path != ":memory:" and not (os.path.isdir(folder) and os.access(folder, os.W_OK)):
            raise NotSaved(f"the store {path} cannot be made: {folder} is not a folder this account can write to")
        return None
    from mnemiq.store.bootstrap import init_store

    try:
        init_store(path, local_only=settings.local_only).close()  # as the save will, so what would fail it fails here
    except duckdb.Error as exc:
        if (holder := _held_by(exc, path)) is None:
            raise NotSaved(f"the store {path} could not be opened: {exc}") from exc
        return holder
    return None


def save_or_keep(settings, run: Unsaved):
    """`run` saved: (the store, open, what was saved). Kept in a file before the store is waited for, so that nothing which
    ends this process loses it, a signal included; the file is removed once it is saved. Raises `NotSaved`, saying why and
    how to finish it, where the store does not take it."""
    con, saved, kept = _saved_in_time(settings, run, None)
    if kept is not None:
        _remove(kept)
    return con, saved


def open_store(settings):
    """The store, open. Raises `StoreInUse` where another process has it."""
    from mnemiq.store.bootstrap import init_store

    try:
        return init_store(settings.store_path, local_only=settings.local_only)
    except duckdb.IOException as exc:
        if (holder := _held_by(exc, settings.store_path)) is None:
            raise
        raise StoreInUse(holder) from exc


def save(con, settings, run: Unsaved) -> Saved:
    """`run` saved in the store `con`, as it may be by now (`as_it_may_be_saved`)."""
    from mnemiq.feedback.commands import as_it_may_be_saved
    from mnemiq.semantic.ontology_index import build_ontology_index
    from mnemiq.semantic.store import clear_example_index
    from mnemiq.semantic.values import clear_value_index, ensure_value_index, keyed_by_values, save_with_values
    from mnemiq.store.snapshot_store import save_snapshot

    concepts = 0

    def index_concepts() -> None:  # so that ask-time reads the store and not the records file
        nonlocal concepts
        if run.ontology is not None:
            concepts = build_ontology_index(run.ontology, snapshot, con)

    with as_it_may_be_saved(settings, run.snapshot, checked=run.corrections or []) as snapshot:
        if run.values is None:
            ensure_value_index(con)  # a store from before value generations is migrated before the transaction below
            # One transaction: no snapshot saved beside values or examples a direct run left.
            con.execute("BEGIN TRANSACTION")
            try:
                save_snapshot(con, snapshot)
                clear_value_index(con, snapshot.source_id)  # none harvested, and none left from a direct run
                # Nor any few-shot example a direct build left, whose SQL can carry the literals it read.
                clear_example_index(con, snapshot.source_id)
                index_concepts()
                con.execute("COMMIT")
            except BaseException:
                con.execute("ROLLBACK")
                raise
            written, pruned = 0, []
        else:
            snapshot = keyed_by_values(snapshot, run.values)
            # The rows the version was keyed by.
            written, pruned = save_with_values(con, snapshot, run.values, also=index_concepts)
    return Saved(snapshot, written, pruned, concepts, _approved_since(settings, run))


def keep(settings, run: Unsaved, spare: str | None = None) -> tuple[str | None, OSError | None]:
    """The file `run` is in, and why it is not one beside the store, or None. Where that folder takes none it is in the
    system's temporary folder, `spare` from an earlier try, or in no file at all. Read by this account alone: it holds
    values of the source, as the store does."""
    folder, name = os.path.split(settings.store_path)
    held = run.model_dump_json(by_alias=True)
    try:
        beside = _write(folder or ".", name, held)
    except OSError as exc:
        if spare is None:
            with suppress(OSError):
                spare = _write(tempfile.gettempdir(), name, held)
        return spare, exc
    if spare is not None:
        _remove(spare)
    return beside, None


def how_to_finish(path: str) -> str:
    return f"mnemiq enrich --finish {shlex.quote(path)}"


def load(path: str) -> Unsaved:
    try:
        with open(path, encoding="utf-8") as fh:
            return Unsaved.model_validate_json(fh.read())
    except ValidationError as exc:
        first = exc.errors(include_input=False, include_url=False)[0]
        where = ".".join(str(part) for part in first["loc"]) or "the file"
        raise NotSaved(f"{path} cannot be read as a run that was not saved: {where}: {first['msg']}") from exc
    except (OSError, ValueError) as exc:
        raise NotSaved(f"{path} cannot be read: {exc}") from exc


def finish(settings, path: str):
    """The run in the file at `path` saved, and the file removed: (the store, open, what was saved)."""
    run = load(path)
    if why := not_this_deployments(settings, run):
        raise NotSaved(why)
    con, saved, _kept = _saved_in_time(settings, run, path)
    _remove(path)
    return con, saved


def not_this_deployments(settings, run: Unsaved) -> str | None:
    """Why `run` is not one this deployment may save, or None."""
    if (run.values is None) != settings.superset_mode:
        made, reads = ("through Superset", "a source directly") if run.values is None else ("directly", "through Superset")
        return f"it was enriched {made}, and this deployment enriches {reads}"
    from mnemiq.adapters.resolve import source_spec

    if (mine := source_spec(settings)).id != run.snapshot.source_id:
        return f"it is of source {run.snapshot.source_id!r}, and this deployment enriches {mine.id!r}"
    if settings.superset_mode:
        from mnemiq.runtime import superset_source_refusal

        return superset_source_refusal(run.snapshot, settings)  # another Superset database or schema may have the same id
    from mnemiq.adapters import place

    return place.elsewhere(settings, mine, run.snapshot.made_from)


def _saved_in_time(settings, run: Unsaved, finishing: str | None):
    """`run` saved, and the file it is in: `finishing`, or one made here. One wait, `WAIT_S` at most, for all that may be
    missing: the store, while another process has it, and room for the file. A file that is beside the store outlasts this
    process, so then only the store is waited for."""
    until, said = time.monotonic() + WAIT_S, None
    kept, no_room, pause = finishing, None, 0.0
    while True:
        try:
            time.sleep(pause)  # here, since it is where a run is likeliest to be stopped
            if kept is None or no_room is not None:
                kept, no_room = keep(settings, run, kept)
            return *_opened_and_saved(settings, run, lasting=finishing is not None), kept
        except NotSaved as exc:  # by a rule, which no wait changes
            raise type(exc)(f"{exc}. The run is " + (f"in {kept}" if kept else "in no file, and lost")) from exc
        except (StoreInUse, duckdb.Error, OSError) as exc:
            in_use = isinstance(exc, StoreInUse)
            if time.monotonic() >= until or not (in_use or no_room):
                raise NotSaved(_unsaved(exc, kept, no_room)) from exc
            if said != (in_use, kept):
                said = in_use, kept
                print(f"{exc}: waiting up to {WAIT_S / 60:g} minutes. " + _where(kept, no_room), file=sys.stderr)
        except BaseException as exc:  # stopped, or a fault of ours
            print(f"the snapshot could not be saved: {_unsaved(exc, kept, no_room)}", file=sys.stderr)
            raise
        pause = EVERY_S


def _opened_and_saved(settings, run: Unsaved, *, lasting: bool):
    con = open_store(settings)
    try:
        if lasting and con.execute("SELECT path FROM duckdb_databases() WHERE database_name = current_database()"
                                   ).fetchone()[0] is None:
            raise NotSaved(f"the store {settings.store_path} is in memory and keeps nothing once this command ends: set "
                           "MNEMIQ_STORE_PATH to a file")
        if why := _made_since(con, run):
            raise Superseded(why)
        return con, save(con, settings, run)
    except BaseException:
        con.close()
        raise


def _where(kept: str | None, no_room: OSError | None) -> str:
    if no_room is None:
        return f"The finished run is in {kept} meanwhile"
    if kept is None:
        return f"The finished run is in no file ({no_room}): make room beside the store, for stopping this command loses it"
    return (f"There is no room beside the store for the finished run ({no_room}): make some, or copy it from {kept}, which a "
            "container loses as it ends")


def _unsaved(exc: BaseException, kept: str | None, no_room: OSError | None) -> str:
    said = f"{str(exc) or type(exc).__name__}. "
    if kept is None:
        return f"{said}Nor is it in a file{f' ({no_room})' if no_room else ''}: the run is lost"
    where = "" if no_room is None else " in the system's temporary folder, which a container loses as it ends"
    return f"{said}The run is kept{where}: once the store can be opened, run\n  {how_to_finish(kept)}"


def _remove(path: str) -> None:
    """A file no longer needed, its run saved or in another, so a failure is a warning."""
    try:
        os.unlink(path)
    except OSError as exc:
        print(f"WARNING: {path} is no longer needed and could not be removed: {exc}. It holds values of the source: delete it",
              file=sys.stderr)


def _approved_since(settings, run: Unsaved) -> list[str]:
    """The corrections approved since `run` read them: each is checked before it is laid, which only `corrections apply`
    or another enrichment does."""
    if run.corrections is None:
        return []
    from mnemiq.feedback.corrections import CorrectionsError, corrections_path, load_corrections

    try:
        now = load_corrections(corrections_path(settings))
    except (OSError, CorrectionsError) as exc:
        if not run.snapshot.corrections:  # else said as they were read again to be saved
            print(f"WARNING: whether a correction was approved since this run is not known: {exc}", file=sys.stderr)
        return []
    read = {one.id for one in run.corrections if one.state == "approved"}
    return [one.id for one in now
            if one.state == "approved" and one.source_id == run.snapshot.source_id and one.id not in read]


def _write(folder: str, name: str, held: str) -> str:
    handle, path = tempfile.mkstemp(prefix=f"{name}.", suffix=_SUFFIX, dir=folder)
    try:
        with open(handle, "w", encoding="utf-8") as fh:
            fh.write(held)
    except BaseException:
        os.unlink(path)
        raise
    return os.path.abspath(path)


def _held_by(exc: Exception, path: str) -> str | None:
    """Which process has the store at `path` open, where `exc` says that one does."""
    if "Could not set lock on file" not in str(exc):
        return None
    named = re.search(r"\(PID (\d+)\)", str(exc))
    return f"{f'process {named[1]}' if named else 'another process'} has the store {path} open"


def _made_since(con, run: Unsaved) -> str | None:
    """Why the store's latest snapshot of the source is not replaced with `run`'s, or None. One made since is not; nor the
    one this very run saved already, which `corrections apply` may have changed, leaving when it was made. A run of --add
    holds the other tables as they were in the snapshot it was merged with, so it replaces no other. A time that cannot be
    read refuses nothing: the run would have nowhere to go."""
    from mnemiq.store.snapshot_store import current_made_at

    mine = run.snapshot
    if (latest := current_made_at(con, mine.source_id)) is None:
        return None
    there = f"the store holds a snapshot of {mine.source_id!r} made on {latest}"
    try:
        if datetime.fromisoformat(latest) >= datetime.fromisoformat(mine.created_at):
            return f"{there}, and this one, made on {mine.created_at}, is not newer"
    except (TypeError, ValueError):
        pass
    if run.added_to is not None and run.added_to != latest:
        return f"{there}, and this run added its tables to the one made on {run.added_to}: run `mnemiq enrich --add` again"
    return None

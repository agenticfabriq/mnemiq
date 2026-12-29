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


class Unsaved(BaseModel):
    """All a run writes to the store, as it is kept while it cannot be."""

    model_config = ConfigDict(extra="forbid")

    format: Literal[1] = 1
    snapshot: Snapshot
    values: list[tuple[str, str, str]] | None  # as `harvest_values` gives them; None through Superset, which harvests none
    # Those checked as the snapshot's were laid: one retired since is not saved with it. None for a run that lays none.
    corrections: list[Correction] | None
    ontology: OntologyRecords | None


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
    ends this process loses it, a signal included; the file is removed once it is saved. Raises `NotSaved`, saying how to
    finish it, where the store does not take it."""
    try:
        kept = keep(settings, run)
    except OSError as exc:
        print(f"WARNING: the finished run could not be put in a file before it is saved: {exc}", file=sys.stderr)
        kept = None
    try:
        con, saved = _opened_and_saved(settings, run, kept)
    except BaseException as exc:
        said = f"the snapshot could not be saved: {str(exc) or type(exc).__name__}. "
        kept = kept or _kept_once_there_is_room(settings, run, said)
        said += f"The run is kept: once the store can be opened, run\n  {how_to_finish(kept)}"
        if isinstance(exc, (StoreInUse, duckdb.Error, OSError)):
            raise NotSaved(said) from exc
        print(said, file=sys.stderr)  # stopped, or a fault of ours
        raise
    if kept is not None:
        _remove(kept)
    return con, saved


def open_when_free(settings, kept: str | None):
    """The store, open; waited for, `WAIT_S` at most, while another process has it. The run is in the file `kept`."""
    from mnemiq.store.bootstrap import init_store

    until, said = time.monotonic() + WAIT_S, False
    while True:
        try:
            return init_store(settings.store_path, local_only=settings.local_only)
        except duckdb.IOException as exc:
            if (holder := _held_by(exc, settings.store_path)) is None:
                raise
            if time.monotonic() >= until:
                raise StoreInUse(holder) from exc
            if not said:
                print(f"{holder}: waiting up to {WAIT_S / 60:g} minutes for it"
                      + (f". The finished run is in {kept} meanwhile" if kept else ""), file=sys.stderr)
                said = True
        time.sleep(EVERY_S)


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


def keep(settings, run: Unsaved) -> str:
    """`run` in a file beside the store, or in the system's temporary folder where that takes none, and its path. Read by
    this account alone: it holds values of the source, as the store does."""
    path, held = settings.store_path, run.model_dump_json(by_alias=True)
    try:
        return _write(os.path.dirname(path) or ".", os.path.basename(path), held)
    except OSError:
        return _write(tempfile.gettempdir(), os.path.basename(path), held)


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
    if settings.store_path == ":memory:":
        raise NotSaved("the store is :memory:, which keeps nothing once this command ends: set MNEMIQ_STORE_PATH to a file")
    run = load(path)
    if why := not_this_deployments(settings, run):
        raise NotSaved(why)
    done = _opened_and_saved(settings, run, path, unless=_made_since)
    _remove(path)
    return done


def not_this_deployments(settings, run: Unsaved) -> str | None:
    """Why `run` is not one this deployment may save, or None."""
    if (run.values is None) != settings.superset_mode:
        made, reads = ("through Superset", "a source directly") if run.values is None else ("directly", "through Superset")
        return f"it was enriched {made}, and this deployment enriches {reads}"
    from mnemiq.adapters.resolve import source_spec

    if (mine := source_spec(settings).id) != run.snapshot.source_id:
        return f"it is of source {run.snapshot.source_id!r}, and this deployment enriches {mine!r}"
    if settings.superset_mode:
        from mnemiq.runtime import superset_source_refusal

        return superset_source_refusal(run.snapshot, settings)  # another Superset database or schema may have the same id
    return None


def _opened_and_saved(settings, run: Unsaved, kept: str | None, unless=lambda con, snapshot: None):
    con = open_when_free(settings, kept)
    try:
        if why := unless(con, run.snapshot):
            raise NotSaved(why)
        return con, save(con, settings, run)
    except BaseException:
        con.close()
        raise


def _kept_once_there_is_room(settings, run: Unsaved, said: str) -> str:
    """The file `run` is in, tried for `WAIT_S`: a full disk takes neither the store's rows nor a file, and by now this
    process alone has the run."""
    until, asked = time.monotonic() + WAIT_S, False
    while True:
        try:
            return keep(settings, run)
        except OSError as exc:
            if time.monotonic() >= until:
                raise NotSaved(f"{said}Nor could it be kept in a file: {exc}. The run is lost") from exc
            if not asked:
                print(f"{said}Nor can it be kept in a file: {exc}. Make room for it: it is tried for {WAIT_S / 60:g} "
                      "minutes, and stopping this command loses the run", file=sys.stderr)
                asked = True
        time.sleep(EVERY_S)


def _remove(path: str) -> None:
    """The file of a run that is saved by now, so a failure is a warning."""
    try:
        os.unlink(path)
    except OSError as exc:
        print(f"WARNING: the run is saved, and {path} could not be removed: {exc}. It holds values of the source: delete it",
              file=sys.stderr)


def _approved_since(settings, run: Unsaved) -> list[str]:
    """The corrections approved since `run` read them: each is checked before it is laid, which only `corrections apply`
    or another enrichment does. None where the file cannot be read, which is said as the snapshot's are."""
    if run.corrections is None:
        return []
    from mnemiq.feedback.corrections import CorrectionsError, corrections_path, load_corrections

    try:
        now = load_corrections(corrections_path(settings))
    except (OSError, CorrectionsError):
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


def _made_since(con, snapshot: Snapshot) -> str | None:
    """Why the store's latest snapshot of the source is not replaced with `snapshot`, or None: it was made since, or is this
    very run, saved already, which `corrections apply` may have changed and leaves the time of."""
    from mnemiq.store.snapshot_store import current_version, load_snapshot

    version = current_version(con, snapshot.source_id)
    if version is None:
        return None
    latest = load_snapshot(con, version).created_at
    try:
        older = datetime.fromisoformat(latest) < datetime.fromisoformat(snapshot.created_at)
    except (TypeError, ValueError):  # no time, or two that cannot be compared
        older = False
    return None if older else (f"the store holds a snapshot of {snapshot.source_id!r} made on {latest}, and this one, made on "
                               f"{snapshot.created_at}, is not newer")

"""Saving what `mnemiq enrich` made. It is hours of model calls, saved at their end into a store one process may have open
at a time, which a running server has for as long as it runs. So a run waits for the store, and one that cannot be saved is
kept in a file `mnemiq enrich --finish` saves it from, with nothing read or asked again."""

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
    corrections: list[Correction]  # those checked as the snapshot's were laid: one retired since is not saved with it
    ontology: OntologyRecords | None


class Saved(NamedTuple):
    snapshot: Snapshot
    values: int
    pruned: list
    concepts: int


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


def open_when_free(settings):
    """The store, open; waited for, `WAIT_S` at most, while another process has it."""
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
                print(f"{holder}: waiting up to {WAIT_S / 60:g} minutes for it", file=sys.stderr)
                said = True
        time.sleep(EVERY_S)


def save(con, settings, run: Unsaved) -> Saved:
    """`run` saved in the store `con`, as it may be by now (`as_it_may_be_saved`)."""
    from mnemiq.feedback.commands import as_it_may_be_saved
    from mnemiq.semantic.ontology_index import build_ontology_index
    from mnemiq.semantic.store import clear_example_index
    from mnemiq.semantic.values import clear_value_index, ensure_value_index, keyed_by_values, save_with_values
    from mnemiq.store.snapshot_store import save_snapshot

    with as_it_may_be_saved(settings, run.snapshot, checked=run.corrections) as snapshot:
        if run.values is None:
            ensure_value_index(con)  # a store from before value generations is migrated before the transaction below
            # One transaction: no snapshot saved beside values or examples a direct run left.
            con.execute("BEGIN TRANSACTION")
            try:
                save_snapshot(con, snapshot)
                clear_value_index(con, snapshot.source_id)  # none harvested, and none left from a direct run
                # Nor any few-shot example a direct build left, whose SQL can carry the literals it read.
                clear_example_index(con, snapshot.source_id)
                con.execute("COMMIT")
            except BaseException:
                con.execute("ROLLBACK")
                raise
            written, pruned = 0, []
        else:
            snapshot = keyed_by_values(snapshot, run.values)
            written, pruned = save_with_values(con, snapshot, run.values)  # the rows the version was keyed by
    # Persisted beside the value index, so ask-time reads the store and not the records file.
    concepts = 0 if run.ontology is None else build_ontology_index(run.ontology, snapshot, con)
    return Saved(snapshot, written, pruned, concepts)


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
    run = load(path)
    if why := not_this_deployments(settings, run):
        raise NotSaved(why)
    con = open_when_free(settings)
    try:
        if newer := _made_since(con, run.snapshot):
            raise NotSaved(f"the store holds a snapshot of {run.snapshot.source_id!r} made since, on {newer}, and this one is of "
                           f"{run.snapshot.created_at}")
        saved = save(con, settings, run)
    except BaseException:
        con.close()
        raise
    os.unlink(path)
    return con, saved


def not_this_deployments(settings, run: Unsaved) -> str | None:
    """Why `run` is not one this deployment may save, or None."""
    if (run.values is None) != settings.superset_mode:
        made, reads = ("through Superset", "a source directly") if run.values is None else ("directly", "through Superset")
        return f"it was enriched {made}, and this deployment enriches {reads}"
    from mnemiq.adapters.resolve import source_spec

    if (mine := source_spec(settings).id) != run.snapshot.source_id:
        return f"it is of source {run.snapshot.source_id!r}, and this deployment enriches {mine!r}"
    return None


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
    """When the latest snapshot in the store of `snapshot`'s source was made, where that is after it was."""
    from mnemiq.store.snapshot_store import current_version, load_snapshot

    version = current_version(con, snapshot.source_id)
    latest = None if version is None else load_snapshot(con, version).created_at
    try:
        return latest if latest and datetime.fromisoformat(latest) > datetime.fromisoformat(snapshot.created_at) else None
    except (TypeError, ValueError):  # one of them says no time that can be compared
        return None

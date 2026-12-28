"""The corrections a deployment keeps: a question the engine got wrong or declined, and the SQL a person says answers it.

They live in one JSON file on the deployment (`MNEMIQ_CORRECTIONS_PATH`, else beside the store), as the operator's
dictionary and metrics files do, so they can be read, reviewed and kept in version control. `mnemiq feedback` writes one
as waiting; a person approves or retires it with `mnemiq corrections`. Each says who wrote it and who approved it.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError

_VERSION = 1


class CorrectionsError(ValueError):
    """The corrections file cannot be used as written. The message is a sentence for the operator."""


class Correction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    source_id: str
    question: str
    sql: str  # as the person wrote it
    state: Literal["waiting", "approved", "retired"] = "waiting"
    by: str
    at: str  # UTC, ISO 8601
    approved_by: str | None = None
    approved_at: str | None = None
    note: str | None = None


class _File(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal[1]
    corrections: list[Correction] = Field(default_factory=list)


def corrections_path(settings) -> str:
    """Where this deployment's corrections are: the setting, else `corrections.json` beside the store."""
    if settings.corrections_path:
        return settings.corrections_path
    return os.path.join(os.path.dirname(settings.store_path) or ".", "corrections.json")


def load_corrections(path: str) -> list[Correction]:
    """The corrections in the file at `path`; none where there is no file. Refused whole where any of it cannot be read
    as written: a correction skipped without a word would look like one nobody made."""
    try:
        with open(path, encoding="utf-8") as fh:
            held = _File.model_validate(json.load(fh)).corrections
    except FileNotFoundError:
        return []
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(part) for part in first["loc"]) or "the file"
        raise CorrectionsError(f"the corrections file {path} cannot be used: {where}: {first['msg']}") from exc
    except (OSError, ValueError) as exc:  # json.JSONDecodeError and UnicodeDecodeError are ValueErrors
        raise CorrectionsError(f"the corrections file {path} cannot be read: {exc}") from exc
    repeated = sorted(id_ for id_, n in Counter(c.id for c in held).items() if n > 1)
    if repeated:
        raise CorrectionsError(f"the corrections file {path} holds {', '.join(repeated)} more than once")
    return held


@contextmanager
def changing(path: str) -> Iterator[list[Correction]]:
    """The corrections at `path`, held for one change: read once no other command is changing them, so what
    `save_corrections` then writes leaves out nothing saved meanwhile. The lock is a file beside it, freed as it closes."""
    import fcntl  # POSIX, as the sweep's locks are

    path = os.path.realpath(path)  # one file has one lock, whichever way it is reached
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lock = _lock_file(path)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield load_corrections(path)
    finally:
        os.close(lock)


def _lock_file(path: str) -> int:
    """The lock file beside `path`, open: made for whoever may change the corrections, and enough to be read by one of
    them, which is all a local file system asks for a lock."""
    beside = f"{path}.lock"
    try:
        lock = os.open(beside, os.O_RDWR | os.O_CREAT, 0o666)
    except PermissionError:
        return os.open(beside, os.O_RDONLY)
    with suppress(OSError):  # no corrections yet, or another account's lock file
        _open_to_the_same(lock, path)
    return lock


def _open_to_the_same(handle: int, path: str) -> None:
    """Gives the open file the group and the mode of the one at `path`."""
    there = os.stat(path)
    if os.fstat(handle).st_gid != there.st_gid:
        os.fchown(handle, -1, there.st_gid)
    os.fchmod(handle, there.st_mode & 0o777)


def save_corrections(path: str, corrections: list[Correction]) -> None:
    write_whole(path, {"version": _VERSION, "corrections": [c.model_dump(exclude_none=True) for c in corrections]})


def write_whole(path: str, held) -> None:
    """Writes `held` as the JSON file at `path`, or the one it links to: beside it first and then in its place, so one cut
    short never replaces a good one. A file already there keeps its group and who may read it, or is left as it is where
    this account cannot give a file to that group; a new one is made as any other."""
    path = os.path.realpath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    beside = f"{path}.{uuid4().hex}.writing"
    try:
        with open(beside, "x", encoding="utf-8") as fh:
            if os.path.exists(path):
                _open_to_the_same(fh.fileno(), path)  # while it is empty
            fh.write(json.dumps(held, indent=2, ensure_ascii=False) + "\n")
        os.replace(beside, path)
    except BaseException:
        with suppress(FileNotFoundError):
            os.unlink(beside)
        raise


def same_question(a: str, b: str) -> bool:
    """Whether two questions are one, their case, spacing and closing punctuation apart."""
    return _plain(a) == _plain(b)


def at_odds(correction: Correction, corrections: list[Correction]) -> list[str]:
    """The ids of the approved corrections of its source that answer its question another way: shown together, they
    would tell the writer two things."""
    return [other.id for other in corrections
            if other.id != correction.id and other.state == "approved" and other.source_id == correction.source_id
            and same_question(other.question, correction.question)]


def _plain(question: str) -> str:
    return " ".join(question.casefold().split()).rstrip(" ?.!")

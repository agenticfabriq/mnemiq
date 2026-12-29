"""The corrections a deployment keeps: a question the engine got wrong or declined, and the SQL a person says answers it.

They live in one JSON file on the deployment (`MNEMIQ_CORRECTIONS_PATH`, else beside the store), as the operator's
dictionary and metrics files do, so they can be read, reviewed and kept in version control. `mnemiq feedback` writes one
as waiting; a person approves or retires it with `mnemiq corrections`. Each says who wrote it and who approved it.
"""

from __future__ import annotations

import errno
import json
import os
import stat
from collections import Counter
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, suppress
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError

_VERSION = 1


class CorrectionsError(ValueError):
    """The corrections file cannot be used as written. The message is a sentence for the operator."""


class NoLock(OSError):
    """There is no lock beside the corrections file, and this account may make none."""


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
    `save_corrections` then writes leaves out nothing saved meanwhile."""
    with one_at_a_time(path):
        yield load_corrections(path)


@contextmanager
def kept_as_it_is(path: str) -> Iterator[list[Correction]]:
    """The corrections at `path`, for one who reads them and changes nothing: no command changes them until this is done.
    Where this account may make no lock beside the file and none is there, as in a checkout or a mount it may only read,
    they are as read now: every command that has ever changed the file left one."""
    with ExitStack() as turn:
        with suppress(NoLock):
            turn.enter_context(one_at_a_time(path, reading=True))
        yield load_corrections(path)


@contextmanager
def one_at_a_time(path: str, *, like: str | None = None, reading: bool = False) -> Iterator[None]:
    """A turn at the file at `path`, whichever way it is reached, for whoever may read it, or `like` where there is none
    yet. The lock is a file beside it, freed as it closes. Those `reading` have their turn together: a shared lock, which
    NFS gives on a file open to be read, as the lock is on a file system mounted so."""
    import fcntl  # POSIX, as the sweep's locks are

    path = os.path.realpath(path)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
    except OSError as denied:
        if (refused := _no_lock(denied)) is denied:
            raise
        raise refused from denied
    lock = _lock_file(path, path if like is None or os.path.exists(path) else like)
    try:
        fcntl.flock(lock, fcntl.LOCK_SH if reading else fcntl.LOCK_EX)
        yield
    finally:
        os.close(lock)


def _no_lock(denied: OSError) -> OSError:
    """`denied` as `NoLock` where it says this account may not write there, and itself where it says anything else."""
    return NoLock(denied.errno, denied.strerror, denied.filename) if denied.errno in (errno.EACCES, errno.EPERM, errno.EROFS) else denied


def _lock_file(path: str, example: str) -> int:
    """The lock file beside `path`, open: made for whoever may change the file `example`, and enough to be read by one of
    them, which is all a local file system asks for a lock. One that is a link to another file is refused: it would be
    given those readers."""
    beside = f"{path}.lock"
    try:
        lock = os.open(beside, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o666)
    except OSError as denied:
        if not isinstance(refused := _no_lock(denied), NoLock):
            raise
        try:
            lock = os.open(beside, os.O_RDONLY | os.O_NOFOLLOW)
        except FileNotFoundError:
            raise refused from denied
    held = os.fstat(lock)
    if not stat.S_ISREG(held.st_mode) or held.st_nlink != 1:
        os.close(lock)
        raise OSError(f"{beside} is another file, not a lock")
    with suppress(OSError):  # no such file yet, or a group this account cannot give a file to
        os.fchown(lock, -1, os.stat(example).st_gid)
    with suppress(OSError):  # no such file yet, or another account's lock file
        os.fchmod(lock, os.stat(example).st_mode & 0o777)
    return lock


def save_corrections(path: str, corrections: list[Correction]) -> None:
    write_whole(path, {"version": _VERSION, "corrections": [c.model_dump(exclude_none=True) for c in corrections]})


def write_whole(path: str, held, *, like: str | None = None) -> None:
    """Writes `held` as the JSON file at `path`, or the one it links to: beside it first and then in its place, so one cut
    short never replaces a good one. A file already there keeps its group and who may read it, or is left as it is where
    this account cannot give a file to that group; a new one is given those of `like`, or not made where it cannot be, or
    is made as any other where there is no `like`."""
    path = os.path.realpath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    beside = f"{path}.{uuid4().hex}.writing"
    example = os.stat(path) if os.path.exists(path) else os.stat(like) if like is not None else None
    handle = os.open(beside, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666 if example is None else 0o600)
    try:
        with open(handle, "w", encoding="utf-8") as fh:
            if example is not None:
                if os.fstat(handle).st_gid != example.st_gid:
                    os.fchown(handle, -1, example.st_gid)
                os.fchmod(handle, example.st_mode & 0o777)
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

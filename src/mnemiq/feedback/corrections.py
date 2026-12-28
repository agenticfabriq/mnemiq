"""The corrections a deployment keeps: a question the engine got wrong or declined, and the SQL a person says answers it.

They live in one JSON file on the deployment (`MNEMIQ_CORRECTIONS_PATH`, else beside the store), as the operator's
dictionary and metrics files do, so they can be read, reviewed and kept in version control. `mnemiq feedback` writes one
as waiting; a person approves or retires it with `mnemiq corrections`. Each says who wrote it and who approved it.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections import Counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

_VERSION = 1


class CorrectionsError(ValueError):
    """The corrections file cannot be used as written. The message is a sentence for the operator."""


class Correction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    source_id: str
    question: str
    sql: str  # as the person wrote it: what is served is the plan the check approved, made again for each snapshot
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


def save_corrections(path: str, corrections: list[Correction]) -> None:
    """Writes the file whole, beside itself first and then in its place, so one cut short never replaces a good one."""
    folder = os.path.dirname(path) or "."
    os.makedirs(folder, exist_ok=True)
    text = json.dumps({"version": _VERSION, "corrections": [c.model_dump(exclude_none=True) for c in corrections]},
                      indent=2, ensure_ascii=False) + "\n"
    handle, beside = tempfile.mkstemp(prefix=".corrections-", suffix=".json", dir=folder)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as fh:
            fh.write(text)
        if os.path.exists(path):
            os.chmod(beside, os.stat(path).st_mode & 0o777)  # `mkstemp` gives the owner alone, which would lock others out
        os.replace(beside, path)
    except BaseException:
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

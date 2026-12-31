from __future__ import annotations

import json
import re

from pydantic import BaseModel, Field

# The pii_level vocabulary is owned by the contract, beside the field it validates; imported
# here (and re-exported for prompts.py) so the enrichment prompt and the authz clearance check
# read one set (M40).
from mnemiq.contract import PII_LEVELS

SEMANTIC_TYPES: tuple[str, ...] = (
    "identifier",
    "code",
    "name",
    "address",
    "email",
    "phone",
    "date",
    "timestamp",
    "amount",
    "count",
    "ratio",
    "boolean",
    "free_text",
    "other",
)

_MAX_DESCRIPTION = 400
_MAX_MEANING = 200

_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


class ColumnAnnotation(BaseModel):
    name: str
    description: str | None = None
    semantic_type: str | None = None
    pii_level: str | None = None
    code_meanings: dict[str, str] = Field(default_factory=dict)


class TableAnnotation(BaseModel):
    table: str
    columns: list[ColumnAnnotation] = Field(default_factory=list)
    # Why a call, or a chunk of a wide table, produced nothing (M112): the job records it, so a
    # table left undescribed says why instead of passing as a success.
    failures: list[str] = Field(default_factory=list)


# The causes that mean "the reply did not fit its budget": a reply cut off mid-JSON, and the empty
# string a reasoning model returns when its thinking spent the whole cap. The enricher halves a
# chunk on either.
CUT_OFF = "the reply stopped before its JSON closed"
EMPTY = "the reply was empty"


def diagnose_reply(raw: str, allowed: dict[str, set[str]]) -> str:
    """Why a reply yielded no annotated column -- for the job, never shown to the model."""
    text = (raw or "").strip()
    if not text:
        return EMPTY
    if "{" not in text:
        return f"the reply held no JSON ({len(text):,} characters)"
    if not _extract_json(text):
        if text.count("{") > text.count("}"):
            return (f"{CUT_OFF} ({len(text):,} characters; the reply budget is the likely cut)")
        return f"the reply's JSON did not parse ({len(text):,} characters)"
    if not isinstance(_extract_json(text).get("columns"), list):
        return "the reply's JSON carried no columns list"
    return f"the reply described none of the {len(allowed)} column(s) asked about"


def _extract_json(raw: str) -> dict:
    """Models fence their JSON and chat around it. Take the outermost object, or nothing."""
    match = _JSON_OBJECT.search(raw or "")
    if not match:
        return {}
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _clean_text(value: object, limit: int) -> str | None:
    if not isinstance(value, str):
        return None  # null means "I don't know" -- keep it that way, never stringify it
    text = " ".join(value.split())[:limit].strip()
    return text or None


def _in_vocabulary(value: object, vocabulary: tuple[str, ...]) -> str | None:
    return value if isinstance(value, str) and value in vocabulary else None


def _pii_level(value: object) -> str | None:
    """The level a reply states, whatever its case: "PHI" is an answer, and dropped it would read as none was given."""
    return _in_vocabulary(value.strip().lower() if isinstance(value, str) else value, PII_LEVELS)


def parse_annotation(raw: str, table: str, allowed: dict[str, set[str]]) -> TableAnnotation:
    """Screen a model proposal into an annotation. Never raises; drops what it cannot verify.

    `allowed` maps each column we asked about to the codes we actually observed. The model
    may only annotate those columns, and may only explain those codes -- so a hallucination
    (or a successful prompt injection) is inert by construction rather than by good behavior.
    """
    payload = _extract_json(raw)
    proposed = payload.get("columns")
    if not isinstance(proposed, list):
        return TableAnnotation(table=table)

    columns: list[ColumnAnnotation] = []
    seen: set[str] = set()
    for item in proposed:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if not isinstance(name, str) or name not in allowed or name in seen:
            continue  # a column we never asked about does not exist (a list is not a name)
        seen.add(name)

        raw_meanings = item.get("code_meanings")
        meanings: dict[str, str] = {}
        if isinstance(raw_meanings, dict):
            for code, meaning in raw_meanings.items():
                if code not in allowed[name]:
                    continue  # a code we never observed is not a code
                text = _clean_text(meaning, _MAX_MEANING)
                if text is not None:
                    meanings[code] = text

        columns.append(
            ColumnAnnotation(
                name=name,
                description=_clean_text(item.get("description"), _MAX_DESCRIPTION),
                semantic_type=_in_vocabulary(item.get("semantic_type"), SEMANTIC_TYPES),
                pii_level=_pii_level(item.get("pii_level")),
                code_meanings=meanings,
            )
        )
    return TableAnnotation(table=table, columns=columns)

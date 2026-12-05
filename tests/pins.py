"""A statement as sent, read without the pins the access policy's derived tables read their tables by
(`rls._pin`): for tests whose subject is what a rewrite reads, not the pin it reads it by."""
from __future__ import annotations

import re

_PINNED_KEY = re.compile(r"\(\s*mnemiq_source(?:_\d+)?\.(\w+)\s*\)", re.IGNORECASE)
_PIN = re.compile(r"\s+AS\s+mnemiq_source(?:_\d+)?\b|\bmnemiq_source(?:_\d+)?\.|\s+mnemiq_source(?:_\d+)?\b(?!\.)",
                  re.IGNORECASE)


def unpinned(text: str) -> str:
    """`text` with each pin removed: as an alias, as a qualifier, and around a MAP literal's qualified key."""
    return _PIN.sub("", _PINNED_KEY.sub(r"\1", text))

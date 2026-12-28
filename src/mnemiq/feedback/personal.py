"""Whether a correction's SQL may name a person, and so its question too: whoever approves it is then asked to read both.

It may where it names a personal column anywhere and holds a written value anywhere. Which of its values meets which of
its columns is not asked: SQL has more ways for the two to meet than are worth following, and one missed is a name nobody
was asked about, while a wrong yes is a person asked once more.
"""

from __future__ import annotations

import string

from sqlglot import exp

_WRITTEN = (exp.Literal, exp.National, exp.RawString, exp.UnicodeString, exp.ByteString, exp.HexString, exp.BitString)
# What is written with nothing else in it only holds other text apart.
_SEPARATORS = frozenset(string.punctuation + string.whitespace)
# Directly in one of these, a written number is a count or a position.
_COUNTS = (exp.Limit, exp.Offset, exp.Fetch, exp.Ordered, exp.Group)


def may_name_a_person(tree: exp.Expression, personal: set[str]) -> bool:
    """`personal`: the names, casefolded, of the personal columns of the tables `tree` reads."""
    return bool(personal) and _reads_one(tree, personal) and any(
        set(value.name) - _SEPARATORS
        and not (isinstance(value.parent, _COUNTS) and isinstance(value, exp.Literal) and not value.is_string)
        for value in tree.find_all(*_WRITTEN))


def _reads_one(tree: exp.Expression, personal: set[str]) -> bool:
    """Whether a personal column is named, or a table is read in a way that need not name one: its columns given other
    names by position, or matched with another's by whatever names they share."""
    return (any(name.name.casefold() in personal for name in tree.find_all(exp.Identifier))
            or any(table.args.get("alias") is not None and table.args["alias"].columns for table in tree.find_all(exp.Table))
            or any((join.args.get("method") or "").upper() == "NATURAL" for join in tree.find_all(exp.Join)))

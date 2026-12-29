"""Whether a correction's SQL may name a person, and so its question too: whoever approves it is then asked to read both.

It may where it names a personal column anywhere and holds a written value anywhere. Which of its values meets which of
its columns is not asked: SQL has more ways for the two to meet than are worth following, and one missed is a name nobody
was asked about, while a wrong yes is a person asked once more.
"""

from __future__ import annotations

import sqlglot
from sqlglot import exp
from sqlglot.tokens import TokenType

_TEXT = frozenset({TokenType.STRING, TokenType.NATIONAL_STRING, TokenType.RAW_STRING, TokenType.NATIONAL_RAW_STRING,
                   TokenType.HEREDOC_STRING, TokenType.UNICODE_STRING, TokenType.BYTE_STRING, TokenType.HEX_STRING,
                   TokenType.BIT_STRING})
# Directly in one of these, a written number is a count or a position.
_COUNTS = (exp.Limit, exp.Offset, exp.Fetch, exp.Ordered, exp.Group)


def may_name_a_person(sql: str, dialect: str, personal: set[str]) -> bool:
    """`personal`: the names, casefolded, of the personal columns of the tables `sql`, one statement, reads."""
    if not personal:
        return False
    tree = sqlglot.parse_one(sql, read=dialect)
    return _reads_one(tree, personal) and (
        # Text by the words of the statement, since a parse keeps some of it, a JSON path's, as something else.
        any(token.token_type in _TEXT for token in sqlglot.tokenize(sql, read=dialect))
        or any(not number.is_string and not isinstance(number.parent, _COUNTS) for number in tree.find_all(exp.Literal)))


def _reads_one(tree: exp.Expression, personal: set[str]) -> bool:
    """Whether a personal column is named, or a table is read in a way that need not name one: its columns given other
    names by position, or matched with another's by whatever names they share."""
    return (any(name.name.casefold() in personal for name in tree.find_all(exp.Identifier))
            or any(table.args.get("alias") is not None and table.args["alias"].columns for table in tree.find_all(exp.Table))
            or any((join.args.get("method") or "").upper() == "NATURAL" for join in tree.find_all(exp.Join)))

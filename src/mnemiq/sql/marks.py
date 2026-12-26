"""What mnemiq keeps on a parsed tree, and what no text may set there.

Beside its arguments, sqlglot keeps values on a node in `node.meta`: where the parse found the node in its text
(`start`, `end`, `line`, `col`), a few values its own parser sets on some kinds of node (`PARSER_VALUES`), and whatever
text holding its metadata marker, `exp.SQLGLOT_META`, asks for. Its parser reads one other directive from a comment,
`exp.SQLGLOT_ANONYMOUS`, which builds a call as one of no known meaning (`DIRECTIVES`). mnemiq keeps marks of its own on
the same nodes, and reads the parser's places to splice text and to tell where a word stands. So:

- `parse` and `parse_one` raise `RefusedText` for a text holding a directive anywhere, in a comment, a quoted name or a
  literal, before the dialect's tokenizer reads it; and, after the parser has read it, for a parse any node of which
  holds one in its comments or in a text argument. Only then, and only where no node holds one, do they raise
  `RefusedValue`, a `RefusedText`, for a parse holding a value on a node beyond its places, as non-bool ints, other
  than a value the parser was measured to set on that kind of node, or a call's name on any call (`PARSER_VALUES`),
  whatever put it there. A statement, its rendering read back, a row filter, a view's body, stored function text and
  SQL Superset holds are parsed here; so is a type read again from its rendering (`build_type`). A read or a write
  refused so is refused with `refusal_for`'s refusal: a request to remove the text, or, for a value alone, a
  statement mnemiq cannot read as written.
- A mark of mnemiq's is a value of a type no parser builds (`mark`, `marked`): one set any other way, under the same
  key or not, is never read as a mark.
- A place is read only where both offsets are ints (`placed`); compared with a text, or spliced into it, only where it
  is the place of a token of that text spelling the node's name (`token_places`), and never for a name inside a type,
  which sqlglot may have read from another text (a quoted type's), so it stands nowhere in this one. A name inside a
  type has a place of its own reading (`placed_in_a_type`), for a caller that only asks whether a token of the text
  is held as a type's name, and never splices it. Such a caller asks only of a name whose place the parse of that
  text set from its own tokens (`own_names`), since a name read from another text can stand at a token's very
  offsets, spelling it.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.dialects.dialect import Dialect, DialectType
from sqlglot.errors import ParseError, SqlglotError

from mnemiq.sql.verdict import Refusal, RefusalCode

COMMENT_REFUSED = ("This statement holds text that is not accepted, in a comment, a quoted name or a literal. Remove it "
                   "and write the statement again.")
CANNOT_READ = "mnemiq cannot read this statement as written. Write it another way."

# The directives sqlglot's parser reads from a comment, found in 30.29's source where it matches a comment's text: the
# metadata marker, read into a node's values (`Expression.add_comments`), and the directive after a call to build it as
# a call of no known meaning (`Parser._parse_function_call`). Its tokenizer's reading of an optimizer hint (`/*+`) is
# the engine's own syntax, and is accepted.
DIRECTIVES = (exp.SQLGLOT_META, exp.SQLGLOT_ANONYMOUS)

# The release of sqlglot the values below were measured on, the one pyproject allows: another release can set other
# values, or name its kinds of node otherwise.
MEASURED_ON = (30, 29)

# The values sqlglot's own parser sets on a node beyond its places, by the kinds of node it sets each on, with the one
# value it sets or the type of the values it sets: measured at parse time at sqlglot 30.29, in each dialect an engine
# name stands for (`identifiers.engine_name`), over every string of the tests and every statement of the guard
# harnesses, and over generated text: every binary and unary kind of expression as an index and as what is indexed;
# set operations and grouped queries as an index; every name a dialect's parser builds a call from (the unit suite runs
# the generator on DuckDB, PostgreSQL, Oracle and SQLite). A kind is the family sqlglot's own code sets the value on:
# - `nonnull`: typing an index to apply a dialect's index offset (DuckDB, PostgreSQL, ClickHouse, Trino, Presto), or a
#   call's builder typing its argument (Oracle's TRUNC), puts it on a literal and on what the type annotator types
#   over literals: a binary or unary expression, an alias, IGNORE or RESPECT NULLS, a column of a non-null type.
# - `final`: simplifying such an index puts it on a grouped query's grouping, its HAVING, and a projection of any kind
#   that holds the group key; the value is accepted on any node but those `_NEVER_ON` names.
# - `query_type`: typing such an index puts it on a query (DuckDB).
# - `top` on the limit of a `SELECT TOP` (Oracle, Snowflake, T-SQL, Redshift); BigQuery's `quoted_table` and
#   `quoted_column` on a name quoted whole.
# - On BigQuery and ClickHouse, the name a call was written with on what the parser built from that name: any call,
#   and a few operators (MOD, DIV and LIKE among them).
# A value on any other kind of node, or any other value, is refused until it is measured and listed here.
_ANNOTATED = (exp.Literal, exp.Column, exp.Binary, exp.Unary, exp.Alias, exp.IgnoreNulls, exp.RespectNulls)
_QUERY_TYPED = (exp.Except, exp.Intersect, exp.Select, exp.Subquery, exp.Union)
_BUILT_FROM_A_NAME = {
    "bigquery_name": (exp.Func, exp.Escape, exp.Glob, exp.IntDiv, exp.Like, exp.Mod, exp.ScopeResolution),
    "clickhouse_name": (exp.Func, exp.Escape, exp.Glob, exp.ILike, exp.Like, exp.Mod, exp.Not, exp.ScopeResolution),
}
PARSER_VALUES = {
    **{(kind, "nonnull"): True for kind in _ANNOTATED},
    (exp.Expression, "final"): True,
    **{(kind, "query_type"): exp.DataType for kind in _QUERY_TYPED},
    **{(kind, key): str for key, kinds in _BUILT_FROM_A_NAME.items() for kind in kinds},
    (exp.Limit, "top"): True,
    (exp.Table, "quoted_table"): True,
    (exp.Column, "quoted_column"): True,
}
# A name and a query: neither typing nor simplifying an index puts `nonnull` or `final` on them, and two of the places
# where the values of a comment the parser drops come to stand are of these kinds (a name under a dot; a query, whose
# last projection's comment it overwrites). A dropped comment's values can stand elsewhere too, on a kind these families
# cover (a field of a STRUCT, which the parser rebuilds as a property when it is named, leaves them on its value: a
# literal, a column, a cast, a subquery, a call): `final` is accepted there, and `nonnull` on a literal or a column, as
# the parser's own. mnemiq reads its own marks only by type; sqlglot reads these two only when it simplifies, as it does
# at parse (applying an index offset) and at print (PostgreSQL's date arithmetic, a LIMIT or OFFSET where the dialect
# wants a literal), and simplifying folds only the statement's own expressions.
_NEVER_ON = {"nonnull": (exp.Identifier, exp.Select), "final": (exp.Identifier, exp.Select)}


class RefusedText(ParseError):
    """A text holding a directive sqlglot's parser reads from a comment (`DIRECTIVES`), or one whose parse holds one on
    a node, or (`RefusedValue`) holds a value on a node beyond its places that `PARSER_VALUES` does not list for that
    kind of node: never parsed, or its parse never returned."""


class RefusedValue(RefusedText):
    """A parse holding a directive on no node, but a value on a node beyond its places that `PARSER_VALUES` does not
    list for that kind of node."""


def _directed(text: str) -> bool:
    """Whether `text` holds a directive sqlglot's parser reads from a comment (`DIRECTIVES`)."""
    return any(directive in text for directive in DIRECTIVES)


def _tokens(sql: str, dialect: Dialect) -> list:
    """`sql`'s tokens as `dialect`'s parser reads them, or `RefusedText` where the text holds a directive (`DIRECTIVES`)
    anywhere, before any of it is read."""
    if _directed(sql):
        raise RefusedText("the text holds a directive sqlglot's parser reads")
    return dialect.tokenize(sql)


def _listed(node: exp.Expression, key: str, value: object) -> bool:
    """Whether `PARSER_VALUES` lists `value` under `key` for `node`'s kind: the one value, or a value of the type;
    never on a kind `_NEVER_ON` names for `key`."""
    if isinstance(node, _NEVER_ON.get(key, ())):
        return False
    for (kind, listed_key), listed in PARSER_VALUES.items():
        if listed_key == key and isinstance(node, kind):
            return isinstance(value, listed) if isinstance(listed, type) else value is listed
    return False


def _parsers_own(node: exp.Expression, meta: dict) -> bool:
    """Whether `meta`, `node`'s values, holds nothing but places, as ints that are not bools, and values `PARSER_VALUES`
    lists for `node`'s kind."""
    for key, value in meta.items():
        if key in exp.POSITION_META_KEYS:
            if type(value) is not int:
                return False
        elif not _listed(node, key, value):
            return False
    return True


def _holds_the_marker(node: exp.Expression) -> bool:
    """Whether a comment of `node`, or a text argument of it, holds a directive (`DIRECTIVES`)."""
    if any(_directed(comment) for comment in node.comments or ()):
        return True
    for value in node.args.values():
        for item in value if isinstance(value, list) else (value,):
            if isinstance(item, str) and _directed(item):
                return True
    return False


def _checked(trees: list) -> list:
    """`trees`, or `RefusedText` where a node of one holds a directive (`_holds_the_marker`), and else `RefusedValue`
    where a node holds a value `_parsers_own` does not accept: every node of every tree is read for a directive before
    any node's values are, so a parse holding one is refused for it whichever node the walk reaches first."""
    nodes = [node for tree in trees if isinstance(tree, exp.Expression) for node in tree.walk()]
    if any(_holds_the_marker(node) for node in nodes):
        raise RefusedText("the parse holds a directive sqlglot's parser reads")
    for node in nodes:
        if node._meta and not _parsers_own(node, node._meta):
            raise RefusedValue("the parse holds a value beyond the node's places")
    return trees


def parse(sql: str, read: DialectType = None, dialect: DialectType = None, **opts) -> list[exp.Expression | None]:
    """`sqlglot.parse`, from the tokens `_tokens` returns, its trees checked (`_checked`)."""
    reader = Dialect.get_or_raise(read or dialect)
    return _checked(reader.parser(**opts).parse(_tokens(sql, reader), sql))


def parse_one(sql: str, read: DialectType = None, dialect: DialectType = None, into=None, **opts) -> exp.Expression:
    """`sqlglot.parse_one`, from the tokens `_tokens` returns, its trees checked (`_checked`)."""
    reader = Dialect.get_or_raise(read or dialect)
    tokens = _tokens(sql, reader)
    parser = reader.parser(**opts)
    result = _checked(parser.parse_into(into, tokens, sql) if into else parser.parse(tokens, sql))
    if not result or result[0] is None:
        raise ParseError(f"No expression was parsed from '{sql}'")
    return exp.Block(expressions=result) if len(result) > 1 else result[0]


def build_type(text: str, dialect: DialectType) -> exp.DataType:
    """`exp.DataType.build(text, dialect=dialect)`, refused (`RefusedText`) as `parse` refuses a text and its parse:
    where `text` holds a directive, or the type built holds one or a value `PARSER_VALUES` does not list."""
    if _directed(text):
        raise RefusedText("the text holds a directive sqlglot's parser reads")
    return _checked([exp.DataType.build(text, dialect=dialect)])[0]


def refusal_for(error: RefusedText) -> Refusal:
    """The refusal of a read or a write `parse` refuses with `error`: as a statement mnemiq cannot read as written where
    its parse holds a value alone (`RefusedValue`), else with a request to remove the text holding a directive
    (`DIRECTIVES`). Neither names a mechanism; the statement without the directive is decided as any other."""
    return Refusal(code=RefusalCode.PARSE_ERROR,
                   message=CANNOT_READ if isinstance(error, RefusedValue) else COMMENT_REFUSED)


@dataclass(frozen=True)
class _Mark:
    """A value mnemiq set on a node. No parser builds one."""

    value: object


def mark(node: exp.Expression, key: str, value: object) -> None:
    """Keep `value` on `node` under `key`, as a mark of mnemiq's."""
    node.meta[key] = _Mark(value)


def marked(node: object, key: str, default: object = None) -> object:
    """The value mnemiq marked `node` with under `key` (`mark`), else `default`: a value set any other way is none."""
    if not isinstance(node, exp.Expression):
        return default
    held = node.meta_get(key)
    return held.value if isinstance(held, _Mark) else default


def is_marked(node: object, key: str) -> bool:
    """Whether mnemiq marked `node` under `key`."""
    return isinstance(node, exp.Expression) and isinstance(node.meta_get(key), _Mark)


def carry(source: exp.Expression, target: exp.Expression, key: str) -> None:
    """Mark `target` under `key` as `source` is, where it is; else take any value under `key` off `target`."""
    if is_marked(source, key):
        target.meta[key] = source.meta[key]
    else:
        unmark(target, key)


def unmark(node: exp.Expression, key: str) -> None:
    """Take whatever `node` holds under `key` off it."""
    node.meta.pop(key, None)


def placed(node: object, places: dict | None = None) -> tuple[int, int] | None:
    """Where the parse of a text found `node`: the offsets of its first and last character, as the parser set them
    from the node's token; None where either is absent or is not an int (a bool is none). Given `places`, the tokens of
    a text (`token_places`), None too unless they are a token's of that text, spelling the node's name where the node
    is a name, and for any node inside a type: a name sqlglot read from another text, a quoted type's, carries offsets
    into that one."""
    if not isinstance(node, exp.Expression):
        return None
    if places is not None and node.find_ancestor(exp.DataType) is not None:
        return None
    start, end = node.meta_get("start"), node.meta_get("end")
    if type(start) is not int or type(end) is not int:
        return None
    if places is not None and ((start, end) not in places
                               or isinstance(node, exp.Identifier) and places[(start, end)] != node.name):
        return None
    return start, end


def placed_in_a_type(node: object, places: dict[tuple[int, int], str]) -> tuple[int, int] | None:
    """Where the parse of a text found `node`, a name inside a type: as `placed` reads a place, both offsets ints and
    the place of a token of that text (`token_places`) spelling the name; None for any other node. `placed` reads no
    name inside a type, since sqlglot reads a type from another text too (a quoted name's, or a VECTOR's string
    modifier), whose names carry offsets into that text: such a name may meet a token of this one spelling it, at its
    very offsets, so a caller asks this only of a name `own_names` gives. Read only to ask whether a token is held as a
    type's name (`superset.executed._typed_name`); never spliced."""
    if not isinstance(node, exp.Identifier) or node.find_ancestor(exp.DataType) is None:
        return None
    start, end = node.meta_get("start"), node.meta_get("end")
    if type(start) is not int or type(end) is not int or places.get((start, end)) != node.name:
        return None
    return start, end


# The spaces `own_names` reads a text again behind: a name the parse placed from the text's own tokens is found again
# that many characters on, and one it read from another text, whose offsets are into that text, where it was.
_SHIFT = 8


def own_names(text: str, tree: exp.Expression, dialect: DialectType) -> list[exp.Identifier]:
    """The names of `tree`, the parse of `text` in `dialect` (`parse`), whose places that parse set from `text`'s own
    tokens: `text` read again behind `_SHIFT` spaces parses node for node as `tree` does, each node of one kind and each
    name spelled and quoted alike, and finds each of these names `_SHIFT` characters on, both offsets ints there as
    here. sqlglot reads some names from another text, the text of a quoted name or of a literal it reads a type from (a
    VECTOR's element type, from its string modifier), and places them by offsets into that text: the second reading
    finds such a name where it was, so it is not among these, wherever its offsets stand. None of `tree`'s names, where
    the second reading does not parse node for node as `tree`, or does not parse: no place can be told to be the
    text's own."""
    try:
        again = [read for read in parse(" " * _SHIFT + text, read=dialect) if read is not None]
    except SqlglotError:
        return []
    if len(again) != 1:
        return []
    first, second = list(tree.walk()), list(again[0].walk())
    if len(first) != len(second):
        return []
    own = []
    for node, read in zip(first, second, strict=True):
        if type(node) is not type(read):
            return []
        if not isinstance(node, exp.Identifier):
            continue
        if node.this != read.this or bool(node.args.get("quoted")) != bool(read.args.get("quoted")):
            return []
        start, end = node.meta_get("start"), node.meta_get("end")
        if type(start) is int and type(end) is int and (read.meta_get("start"), read.meta_get("end")) == (
                start + _SHIFT, end + _SHIFT):
            own.append(node)
    return own


@functools.cache
def _reading_hints_as_comments(tokenizer: type) -> type:
    """`tokenizer`, a dialect's, reading the opening of an optimizer hint (`/*+`) as a comment's (`/*`), so a comment
    opened so keeps its "+" wherever it stands. In a dialect that does not nest comments (Oracle; PostgreSQL has no
    `/*+` of its own), every other token is read as `tokenizer` reads it; where comments nest, a comment inside a hint
    may be read otherwise."""
    keywords = {key: kind for key, kind in tokenizer.KEYWORDS.items() if key != tokenizer.HINT_START}
    return type(f"{tokenizer.__name__}ReadingHintsAsComments", (tokenizer,), {"KEYWORDS": keywords})


def hints(sql: str, dialect: DialectType) -> list[str]:
    """The text of each comment `sql` writes that opens with "+" (`/*+ ... */`, `--+`), wherever it stands: the form
    of an optimizer hint, which an engine may read as one (Oracle after the keyword that takes one, PostgreSQL's hint
    extensions). Read by `dialect`'s tokenizer, but with a hint's opening read as a comment's
    (`_reading_hints_as_comments`): the tokenizer itself reads a hint only after SELECT, INSERT, UPDATE or DELETE, and
    keeps a comment it opens anywhere else (after DISTINCT, before SELECT, a second one after a hint) without its "+".
    Read from the tokens, never from a node."""
    reader = Dialect.get_or_raise(dialect)
    tokens = _reading_hints_as_comments(reader.tokenizer_class)(dialect=reader).tokenize(sql)
    return [comment for token in tokens for comment in token.comments if comment.startswith("+")]


def token_places(sql: str, dialect: DialectType) -> dict[tuple[int, int], str]:
    """The offsets of the first and last character of each token of `sql`, as `dialect`'s tokenizer reads it, and the
    token's text: where a node of `sql`'s parse may stand (`placed`)."""
    return {(token.start, token.end): token.text for token in sqlglot.tokenize(sql, read=dialect)}

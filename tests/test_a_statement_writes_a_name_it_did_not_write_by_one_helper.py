"""A name mnemiq did not write -- a table, column or schema a source's catalogue reported -- is written into a
statement mnemiq builds by `mnemiq.sql.quoting.identifier`, and by nothing else.

The helper's own cases: every dialect an adapter executes reads what it writes as that one name, whatever the name
holds, and a name the dialect cannot hold is refused. Then a guard over mnemiq's source: no statement is built by
putting a value between quote characters itself.

The guard reads each module's syntax tree, not its text. It reads every text the module builds: an f-string, each `+` of
a chain holding text, and a `%` or `str.format` applied to a template it can read -- a literal; a name or attribute the
module assigns one to; or an item (`[...]` or `.get`) of a dict literal the module assigns to a name, a class attribute
in its class body included, or fills by key through a name, the dict read through that name or an attribute ending in it
(`self._Q["rows"]` for a class's `_Q = {...}`) -- in each text the template can be, each value where the template's own
conversion puts it (a `*` width and a field in a spec take one too). In that text it finds each value written inside a
pair of quotes (`"` or `'`; a quote doubled inside the pair is written in it) or right beside a quote, and flags it
where the text holds a statement's word in either case (SELECT, FROM, WHERE, JOIN, PRAGMA, SET, ...) or is a name
written on its own -- words, dots, quotes and values and nothing else, as `"{t}"`, `p."{c}"`, `"{schema}"."{table}"` --
to be put into a statement later. Three values pass, none of which can end the quotes it stands in: a module constant
(an upper-case name the module binds only by assignments at its top level, each to a value made of literals and other
constants) unless written through a spec read at run time, and, written as they are with no conversion or format spec, a
call of `int(...)` and, in one of the reviewed `QUOTING_HELPERS` only, a call of `.replace(q, q + q)` with no count, for
that same quote: anywhere else a statement binds the value or calls one of them. Prose holds those words too: outside a
pair, a `'` after a word or a value and before a possessive's or a contraction's ending (`{table}'s rows`) is an
apostrophe, not a quote, but for one after a SQL string's prefix (`E's`); and the places whose text is prose, a model's
prompt or a name compared rather than sent are named in `NOT_A_STATEMENT`, by module, function, value and the text
around it. It does not read a value written with no quote beside it, a quote held in a variable, nor a template it
cannot read (an argument, what a call returns, a template another module binds, an item of a dict assigned to an
attribute, `self._Q = {...}`, or filled by key through one, `self._Q[k] = ...`): the tests that a catalogue name is
written as a name hold those statements by what they send. `test_the_guard_flags_*` and `test_the_guard_passes_*` hold
it to both directions on small sources of their own.
"""

from __future__ import annotations

import ast
import itertools
import re
import sqlite3
import string
from collections import Counter
from pathlib import Path

import duckdb
import pytest
import sqlglot
from sqlglot import exp

from mnemiq.sql.quoting import DIALECTS, UnwritableName, identifier

NAMES = ['plain', 'Mixed Case', 'x"; SET GLOBAL threads = 3; SELECT 1 FROM "x', "x';--", 'a"b', '""', 'semi;colon',
         'dash--dash', 'c/*o*/m', 'line\nbreak', 'tab\there', 'ünïcödé', 'Ω"', "x' OR '1'='1", '`back`tick`']


@pytest.mark.parametrize("dialect", sorted(DIALECTS))
def test_an_ordinary_name_is_written_as_before(dialect):
    """The form every statement used, so a name holding no double quote reaches the source exactly as it did."""
    assert identifier("claim_status", dialect) == '"claim_status"'
    assert identifier("Mixed Case", dialect) == '"Mixed Case"'


@pytest.mark.parametrize("dialect", sorted(DIALECTS - {"oracle"}))
def test_a_double_quote_is_written_twice(dialect):
    assert identifier('a"b', dialect) == '"a""b"'
    assert identifier('"', dialect) == '""""'


@pytest.mark.parametrize(("engine", "name"), [*(("duckdb", n) for n in NAMES), *(("sqlite", n) for n in [*NAMES, ""])])
def test_the_engine_reads_what_is_written_as_the_one_name(engine, name):
    """A table and a column named `name`, made and read through statements built with the helper alone: one statement
    runs, reading that table and that column."""
    con = duckdb.connect() if engine == "duckdb" else sqlite3.connect(":memory:")
    table, column = identifier(name, engine), identifier(name, engine)
    con.execute(f"CREATE TABLE {table} ({column} INTEGER)")
    con.execute(f"INSERT INTO {table} VALUES (7)")
    cursor = con.execute(f"SELECT {column} FROM {table} WHERE {column} IS NOT NULL")
    assert cursor.fetchall() == [(7,)]
    assert cursor.description[0][0] == name


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("target", ["postgres", "sqlite", "mysql"])
def test_a_statement_written_in_duckdb_and_transpiled_keeps_the_one_name(target, name):
    """Profiling writes some statements in DuckDB's dialect and has sqlglot transpile them to the source's: the name
    survives as one identifier, and the statement as one statement."""
    written = f"SELECT {identifier(name, 'duckdb')} FROM {identifier(name, 'duckdb')} LIMIT 3"
    (sent,) = sqlglot.transpile(written, read="duckdb", write=target)
    (tree,) = sqlglot.parse(sent, read=target)
    assert [i.name for i in tree.find_all(exp.Identifier)] == [name, name]


@pytest.mark.parametrize("dialect", sorted(DIALECTS))
def test_a_name_holding_nul_is_refused(dialect):
    with pytest.raises(UnwritableName):
        identifier("nul\x00inside", dialect)


@pytest.mark.parametrize("dialect", sorted(DIALECTS - {"sqlite"}))
def test_an_empty_name_is_refused_where_the_dialect_holds_none(dialect):
    """SQLite holds and reads an empty name (`test_the_engine_reads_what_is_written_as_the_one_name`); DuckDB and
    PostgreSQL refuse a zero-length quoted name, and Oracle and MySQL hold none."""
    with pytest.raises(UnwritableName):
        identifier("", dialect)
    assert identifier("", "sqlite") == '""'


def test_a_double_quote_is_refused_on_oracle():
    """Oracle stores no double quote in a name and reads none doubled inside a quoted one."""
    with pytest.raises(UnwritableName):
        identifier('a"b', "oracle")
    assert identifier("a;--b /*c*/", "oracle") == '"a;--b /*c*/"'


def test_a_dialect_with_no_known_way_is_refused():
    with pytest.raises(UnwritableName):
        identifier("t", "bigquery")


def test_a_refusal_is_a_value_error():
    """The callers' own handling of a statement that failed catches it: it is never a new kind of failure to them."""
    assert issubclass(UnwritableName, ValueError)


# The guard.

# A word that makes text a statement, in either case. Prose holds them too ("from", "set", "join"): prose that names a
# value in quotes is told apart by the apostrophe rule of `_quoted`, or named in `NOT_A_STATEMENT`.
_SQL = re.compile(r"\b(SELECT|DISTINCT|FROM|WHERE|JOIN|PRAGMA|ALTER|ATTACH|DETACH|USE|INSERT|UPDATE|DELETE|COPY|CREATE|DROP|"
                  r"SET|GROUP BY|ORDER BY|DESCRIBE|SUMMARIZE|EXPLAIN|CALL)\b", re.IGNORECASE)
_QUOTES = ('"', "'")
_VALUE = "\0"  # where a value stands, in the text the rules read
# Text that is a name written on its own, to be put into a statement later: words, dots, quotes and values, nothing
# else -- `"{t}"`, `p."{c}"`, `{alias}."{c}"`, `"{schema}"."{table}"`, `'{schema}.{table}'`.
_ONE_NAME = re.compile(r"[\w.\"'\0]*")
# What follows prose's apostrophe: a possessive's or a contraction's ending, and no more of the word.
_APOSTROPHE = re.compile(r"(?:s|t|d|m|ll|re|ve)(?!\w)")
# A word that makes the quote after it open a SQL string (`E'...'`, `N'...'`, `X'...'`, `B'...'`), not an apostrophe.
_STRING_PREFIX = re.compile(r"[EeNnXxBb]")
# One conversion of a `%` template, `%%` included.
_PERCENT = re.compile(r"%(?:\((?P<key>[^)]*)\))?(?P<flags>[#0 +-]*)(?P<width>\*|\d+)?(?P<dot>\.(?P<precision>\*|\d*))?"
                      r"[hlL]?(?P<kind>[diouxXeEfFgGcrsa%])")


def _constant(node: ast.AST) -> str | None:
    """The text a quote argument of `.replace` gives: a literal, `chr(n)`, or either repeated by `* 2`."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "chr" and len(node.args) == 1
            and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, int)):
        return chr(node.args[0].value)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult) and isinstance(node.right, ast.Constant):
        inner = _constant(node.left)
        return inner * node.right.value if inner is not None and isinstance(node.right.value, int) else None
    return None


def _literal(node: ast.AST, constants: set[str]) -> bool:
    """A value made of literals and of `constants` alone."""
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.Name):
        return node.id in constants
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return all(_literal(item, constants) for item in node.elts)
    if isinstance(node, ast.BinOp):
        return _literal(node.left, constants) and _literal(node.right, constants)
    if isinstance(node, ast.JoinedStr):
        return all(isinstance(part, ast.Constant) or (_literal(part.value, constants) and (
            part.format_spec is None or _literal(part.format_spec, constants))) for part in node.values)
    return False


def _binds(node: ast.AST) -> tuple[str, ...]:
    """The names `node` binds: an assignment's or a loop's target, an argument, an import, a definition, a handler's."""
    if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
        return (node.id,)
    if isinstance(node, ast.arg):
        return (node.arg,)
    if isinstance(node, ast.alias):
        return ((node.asname or node.name).split(".")[0],)
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return (node.name,)
    if isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
        return (node.name,)
    return ()


def _module_constants(tree: ast.Module) -> frozenset[str]:
    """The module's constants: each upper-case name it binds only by assignments at its top level, each to a value made
    of literals and of other constants -- bound nowhere else, not in a function, a loop, an import or as an argument.
    Read to a fixed point, so a name made of one that is bound elsewhere too is no constant either."""
    values: dict[str, list[ast.AST]] = {}
    own: set[int] = set()
    for statement in tree.body:
        if isinstance(statement, ast.Assign):
            targets, value = statement.targets, statement.value
        elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
            targets, value = [statement.target], statement.value
        else:
            continue
        for target in targets:
            if isinstance(target, ast.Name):
                values.setdefault(target.id, []).append(value)
                own.add(id(target))
    elsewhere = {name for node in ast.walk(tree) if id(node) not in own for name in _binds(node)}
    constants = {name for name in values if name.lstrip("_").isupper() and name not in elsewhere}
    while True:
        kept = {name for name in constants if all(_literal(value, constants) for value in values[name])}
        if kept == constants:
            return frozenset(constants)
        constants = kept


class _Formatted:
    """A value written through a conversion or a format spec (`{x!r}`, `{x:c}`, `%.3s`), which can make of a number a
    quote, or cut a doubled quote in two; `dynamic` where the spec itself is read at run time (`{x:{spec}}`, `%*s`),
    which can make any text of a constant."""

    def __init__(self, value: ast.AST, dynamic: bool = False) -> None:
        self.value = value
        self.dynamic = dynamic


def _written_safely(item: object, quote: str, constants: frozenset[str], helper: bool) -> bool:
    """A value whose text cannot end the quotes it stands in: one of the module's `constants`, unless written through
    a spec read at run time; and, written as it is (no `_Formatted`), a call of `int(...)`, or, in one of the
    `QUOTING_HELPERS` (`helper`), a call of `.replace(quote, quote + quote)` with no count, which doubles every
    `quote`."""
    value = item.value if isinstance(item, _Formatted) else item
    if isinstance(value, ast.Name):
        return value.id in constants and not (isinstance(item, _Formatted) and item.dynamic)
    if isinstance(item, _Formatted):
        return False
    if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "int":
        return True
    return (helper and isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
            and value.func.attr == "replace" and len(value.args) == 2 and not value.keywords
            and _constant(value.args[0]) == quote and _constant(value.args[1]) == quote * 2)


def _bound_texts(tree: ast.Module) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """The str literals the module assigns to each name or attribute, in any scope, and the str values of the dict
    literals it assigns to each name (or sets in one by key through its name): the templates a `%` or a `.format` may be
    applied to by name. A dict assigned to an attribute (`self._Q = {...}`), or filled by key through one, is not
    collected."""
    texts: dict[str, list[str]] = {}
    tables: dict[str, list[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        text = value.value if isinstance(value, ast.Constant) and isinstance(value.value, str) else None
        for target in targets:
            if isinstance(target, (ast.Name, ast.Attribute)) and text is not None:
                texts.setdefault(target.id if isinstance(target, ast.Name) else target.attr, []).append(text)
            elif isinstance(target, ast.Name) and isinstance(value, ast.Dict):
                tables.setdefault(target.id, []).extend(
                    item.value for item in value.values
                    if isinstance(item, ast.Constant) and isinstance(item.value, str))
            elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name) and text is not None:
                tables.setdefault(target.value.id, []).append(text)
    return texts, tables


def _templates(node: ast.AST, texts: dict[str, list[str]], tables: dict[str, list[str]]) -> list[str]:
    """The texts `node`, the template of a `%` or a `.format`, can be: a str literal; a name or attribute the module
    assigns str literals to; an item (`[...]` or `.get(...)`) of a dict literal the module assigns to a name, or
    fills by key through one, the dict read through that name or an attribute ending in it (`self._Q[...]` for a
    class's `_Q = {...}`). A template read any other way (an argument, what a call returns, what another module
    binds, an item of a dict assigned to an attribute, `self._Q = {...}`, or filled by key through one) is not read."""
    if isinstance(node, ast.Constant):
        return [node.value] if isinstance(node.value, str) else []
    if isinstance(node, (ast.Name, ast.Attribute)):
        return texts.get(_bound_name(node), [])
    if isinstance(node, ast.Subscript) and isinstance(node.value, (ast.Name, ast.Attribute)):
        return tables.get(_bound_name(node.value), [])
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get"
            and isinstance(node.func.value, (ast.Name, ast.Attribute))):
        return (tables.get(_bound_name(node.func.value), [])
                + [t for d in node.args[1:2] for t in _templates(d, texts, tables)])
    return []


def _bound_name(node: ast.Name | ast.Attribute) -> str:
    """The name a template or a dict of them is looked up by: a name's own, an attribute's last (`self._Q` as `_Q`)."""
    return node.id if isinstance(node, ast.Name) else node.attr


def _f_string(node: ast.JoinedStr) -> list:
    """An f-string as text and values, in order: a value with a conversion or a format spec as `_Formatted`."""
    return [part.value if isinstance(part, ast.Constant)
            else part.value if part.conversion == -1 and part.format_spec is None
            else _Formatted(part.value, dynamic=part.format_spec is not None and any(
                isinstance(spec, ast.FormattedValue) for spec in part.format_spec.values))
            for part in node.values]


def _concatenated(node: ast.AST) -> list:
    """A `+` chain as text and values, in order: a str literal is text, an f-string its own text and values, and any
    other operand a value."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _concatenated(node.left) + _concatenated(node.right)
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    return _f_string(node) if isinstance(node, ast.JoinedStr) else [node]


def _percent(template: str, node: ast.BinOp) -> list:
    """`template % ...` as text and values: each conversion the item of a tuple or dict literal it takes (a `*` width
    or precision taking one before it), or else the whole right operand -- every conversion, where an item is
    starred; one with flags, a width, a precision or a kind other than `s`, `d`, `i`, `u` as `_Formatted`."""
    given = node.right
    items = given.elts if isinstance(given, ast.Tuple) else None
    if items is not None and any(isinstance(item, ast.Starred) for item in items):
        items = None  # no position past a starred item can be told: each conversion reads the whole operand
    keyed = ({key.value: value for key, value in zip(given.keys, given.values) if isinstance(key, ast.Constant)}
             if isinstance(given, ast.Dict) else {})
    parts: list = []
    at = taken = 0
    for found in _PERCENT.finditer(template):
        parts.append(template[at:found.start()])
        at = found.end()
        if found["kind"] == "%":
            parts.append("%")
            continue
        stars = (found["width"] == "*") + (found["precision"] == "*")
        if found["key"] is not None:
            value = keyed.get(found["key"], given)
        else:
            taken += stars
            value = items[taken] if items is not None and taken < len(items) else given
            taken += 1
        plain = not (found["flags"] or found["width"] or found["dot"]) and found["kind"] in "sdiu"
        parts.append(value if plain else _Formatted(value, dynamic=stars > 0))
    parts.append(template[at:])
    return parts


def _format(template: str, call: ast.Call) -> list:
    """`template.format(...)` as text and values: each field the argument it names, or else the whole call -- every
    field by position where an argument is starred; one with a conversion or a spec as `_Formatted`."""
    try:
        fields = list(string.Formatter().parse(template))
    except ValueError:  # not a template `str.format` reads: it raises before it writes anything
        return [template]
    keywords = {keyword.arg: keyword.value for keyword in call.keywords if keyword.arg}
    starred = any(isinstance(arg, ast.Starred) for arg in call.args)  # no position past it can be told
    parts: list = []
    taken = 0
    for text, field, spec, conversion in fields:
        parts.append(text)
        if field is None:
            continue
        name = re.match(r"[^.\[]*", field).group(0)
        if not name:
            name, taken = str(taken), taken + 1
        try:  # a field in the spec numbered by position (`{:{}}`, `{:{[0]}}`, `{:{.n}}`) takes the next argument too
            nested = [inner for _, inner, _, _ in string.Formatter().parse(spec or "") if inner is not None]
        except ValueError:
            nested = []
        taken += sum(1 for inner in nested if not re.match(r"[^.\[]*", inner).group(0))
        given = (call.args[int(name)] if int(name) < len(call.args) and not starred else call) if name.isdigit() \
            else keywords.get(name, call)
        given = call if isinstance(given, ast.Starred) else given
        parts.append(given if conversion is None and not spec else _Formatted(given, dynamic=bool(nested)))
    return parts


def _texts_built(tree: ast.AST):
    """Each text the module builds, as (node, text and values, the template's text or None): an f-string; each `+` of
    a chain holding text, the chain from it down; a `%` or a `.format` applied to a template `_templates` reads, once
    for each text it can be."""
    texts, tables = _bound_texts(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            yield node, _f_string(node), None
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            parts = _concatenated(node)
            if any(isinstance(part, str) for part in parts):
                yield node, parts, None
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
            for template in _templates(node.left, texts, tables):
                yield node, _percent(template, node), template
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "format":
            for template in _templates(node.func.value, texts, tables):
                yield node, _format(template, node), template


def _quoted(parts: list):
    """Each value `parts` writes inside quotes, or right beside a quote, with that quote. A quote opens a pair and the
    same quote closes it, one doubled inside it being written in it. Outside a pair, a `'` after a word or a value and
    before the ending of a possessive or a contraction (`{table}'s rows`) is prose's apostrophe, not a quote -- but for
    one after a SQL string's prefix (`E's`)."""
    seq = [item for part in parts for item in (part if isinstance(part, str) else (part,))]

    def text_after(i: int) -> str:
        return "".join(itertools.takewhile(lambda item: isinstance(item, str), seq[i + 1:]))

    def apostrophe(i: int) -> bool:
        if seq[i] != "'" or _APOSTROPHE.match(text_after(i)) is None:
            return False
        word = "".join(itertools.takewhile(lambda item: isinstance(item, str) and re.fullmatch(r"\w", item),
                                           reversed(seq[:i])))
        after_value = not word and i > 0 and not isinstance(seq[i - 1], str)
        return after_value or (bool(word) and not _STRING_PREFIX.fullmatch(word))

    pair, i = None, 0
    while i < len(seq):
        item = seq[i]
        if not isinstance(item, str):
            before = seq[i - 1] if i else None
            after = seq[i + 1] if i + 1 < len(seq) else None
            if pair is not None:
                yield item, pair
            elif isinstance(before, str) and before in _QUOTES:
                yield item, before
            elif isinstance(after, str) and after in _QUOTES and not apostrophe(i + 1):
                yield item, after
        elif pair is None:
            if item in _QUOTES and not apostrophe(i):
                pair = item
        elif item == pair:
            if seq[i + 1:i + 2] == [pair]:
                i += 1
            else:
                pair = None
        i += 1


# The places in mnemiq whose text the guard reads and which write no statement, each by module, outermost enclosing
# function (`<module>` at module level), the value as `_written` names it and the text `_around` it, with what it
# writes. `test_each_place_the_guard_lets_pass_is_still_there` holds each to exactly one value the guard reads.
NOT_A_STATEMENT = {
    ("adapters/oracle.py", "<module>", "t", "'{}'"):
        "_SHARED_NAMESPACE: string literals of a constant tuple of object types",
    ("config.py", "_manifest_profile", "k", '"{}"'): "an error message listing the manifest's keys",
    ("enrichment/examples.py", "_example_system_prompt", "dialect", 'guage>", "sql": "<a {} SELECT>"}]}'):
        "the reply's JSON shape, in a model's prompt",
    ("enrichment/prompts.py", "levels_system_prompt", "levels", 'i_level": "<one of: {}, or null>"\n    }\n  '):
        "the reply's JSON shape, in a model's prompt",
    ("enrichment/prompts.py", "system_prompt", "levels", 'i_level": "<one of: {}, or null>",\n      "'):
        "the reply's JSON shape, in a model's prompt",
    ("enrichment/prompts.py", "system_prompt", "types", 'ic_type": "<one of: {}, or null>",\n      "'):
        "the reply's JSON shape, in a model's prompt",
    ("generate/prompts.py", "system_prompt", "declare_key", 'n": "<one sentence>"{}}\n{}'):
        "the reply's JSON shape, in a model's prompt",
    ("sql/authz_guard.py", "renamed_for_oracle", "kind", '"{}"'): "a refusal's advice, a type spelled as written",
    ("sql/authz_guard.py", "renamed_for_oracle", "text", '"{}"'): "a refusal's advice, a call spelled as written",
    ("sql/functions.py", "oracle_called_part", "text", '"{}"'): "a called name's key; a double quote is refused before",
    ("sql/marks.py", "parse_one", "sql", "on was parsed from '{}'"):
        "an error message, worded as sqlglot's own for text that parses to nothing",
    ("sql/rls.py", "_a_word_read_as_a_column", "word", '"{}"'): "a log message",
    ("sweep/arms.py", "_toml", "''.join(...)", '"{}"'):
        "a TOML basic string, its quotes and backslashes escaped for TOML",
    ("sweep/guide_page.py", "_takes", "choice", '"{}"'): "prose on the sweep guide page",
}


# The functions allowed to double a quote themselves, by `.replace(q, q + q)`, each reviewed for the dialect whose name
# or string literal it writes, with why that doubling is the whole escape there. Anywhere else a statement binds the
# value or calls one of these. `test_each_quoting_helper_named_still_doubles` holds each to a doubled value it writes.
QUOTING_HELPERS = {
    ("sql/quoting.py", "identifier"):
        "the name helper: a quoted name in DuckDB, PostgreSQL, SQLite, Oracle and MySQL with ANSI_QUOTES reads no "
        "escape but the doubled quote; NUL, an empty name and Oracle's double quote are refused before",
    ("adapters/pg_scanner.py", "attach_literal"):
        "a DuckDB string literal, which reads no backslash escape: the doubled quote is its whole escape",
    ("adapters/pg_keys.py", "quoted"):
        "a PostgreSQL string literal: it refuses a backslash itself, the one character a server reads as an escape "
        "there (with standard_conforming_strings off), so the doubled quote is the whole escape for every text",
    ("adapters/oracle.py", "_name_resolve"):
        "a stored name as the quoted name NAME_RESOLVE reads, sent as a bound argument, so it is in no statement's "
        "text; and Oracle holds no name with a double quote in it (sql/quoting.py), so nothing is doubled",
    ("sql/reading.py", "_spelled"): "a name spelled quoted in a refusal's advice, which is read, not run",
    ("eval/mysql_source.py", "_attach_sql"): "the configured DSN as the DuckDB string literal ATTACH takes",
    ("eval/mysql_source.py", "_passthrough"): "a statement as the DuckDB string literal mysql_query takes",
    ("eval/mysql_source.py", "_lit"):
        "the configured database name as a MySQL string literal, in this eval-only source's information_schema reads: "
        "it refuses a backslash itself, the one character MySQL reads as an escape there, so the doubled quote is the "
        "whole escape for every name",
}


def _written(value: ast.AST) -> str:
    """A value as `NOT_A_STATEMENT` names it: as written, but a call by what it calls (`''.join(...)`)."""
    return f"{ast.unparse(value.func)}(...)" if isinstance(value, ast.Call) else ast.unparse(value)


def _around(parts: list, item: object) -> str:
    """The text either side of `item` in `parts`, up to 20 characters each way, any other value as `{}`: what pins a
    place of `NOT_A_STATEMENT` to the one text it names."""
    at = next(i for i, part in enumerate(parts) if part is item)

    def text(side: list) -> str:
        return "".join(part if isinstance(part, str) else "{}" for part in side)

    return text(parts[:at])[-20:] + "{}" + text(parts[at + 1:])[:20]


def _enclosing(tree: ast.AST) -> dict[int, str]:
    """Each node's outermost enclosing function's name, by node id (a nested helper counts as its function's own);
    absent at module level."""
    out: dict[int, str] = {}
    for function in ast.walk(tree):  # breadth first: an outer function is reached before any it holds
        if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for node in ast.walk(function):
                out.setdefault(id(node), function.name)
    return out


def _reads(source: str, path: str, helpers: dict | None = None):
    """Each value `source` writes inside or beside quotes, in text that holds a statement's word or is a name written
    on its own, and not written safely (a doubled quote passing only in `helpers`, `QUOTING_HELPERS` unless given): as
    its place (module, function, value as `_written` names it, the text `_around` it), and a line naming it."""
    helpers = QUOTING_HELPERS if helpers is None else helpers
    tree = ast.parse(source, path)
    enclosing = _enclosing(tree)
    constants = _module_constants(tree)
    flagged: set[tuple[int, str | None]] = set()  # a value once per template: an f-string or chain read in a longer
    for node, parts, template in _texts_built(tree):  # chain is the same text, read once
        text = "".join(part if isinstance(part, str) else _VALUE for part in parts)
        if not (_SQL.search(text) or _ONE_NAME.fullmatch(text)):
            continue
        for item, quote in _quoted(parts):
            value = item.value if isinstance(item, _Formatted) else item
            function = enclosing.get(id(value), "<module>")
            if (id(value), template) in flagged or _written_safely(item, quote, constants, (path, function) in helpers):
                continue
            flagged.add((id(value), template))
            place = (path, function, _written(value), _around(parts, item))
            yield place, f"{path}:{node.lineno}: {quote}{{{ast.unparse(value)}}}{quote}"


def violations(source: str, path: str = "<source>") -> list[str]:
    """Each value `_reads` finds in `source`, outside `NOT_A_STATEMENT`."""
    return [line for place, line in _reads(source, path) if place not in NOT_A_STATEMENT]


def scan(root: Path, helpers: dict | None = None) -> list[tuple[tuple[str, str, str, str], str]]:
    """`_reads` over each module under `root`."""
    return [read for module in sorted(root.rglob("*.py"))
            for read in _reads(module.read_text(), str(module.relative_to(root)), helpers)]


def _imported_root() -> Path:
    """The source of the mnemiq this run imports: the code under test, wherever it was imported from."""
    import mnemiq

    root = Path(mnemiq.__file__).resolve().parent
    assert len(list(root.rglob("*.py"))) > 100, "the guard reads mnemiq's own source"
    return root


def test_no_statement_mnemiq_builds_puts_a_name_between_quotes_itself():
    """Each failure names its place as `NOT_A_STATEMENT` would: a place that writes no statement is named by adding
    that key, with what it writes."""
    found = [f"{line}\n    place: {place!r}" for place, line in scan(_imported_root()) if place not in NOT_A_STATEMENT]
    assert found == [], "\n".join(found)


def test_each_place_the_guard_lets_pass_is_still_there():
    """An entry of `NOT_A_STATEMENT` whose value is gone would let a new one there pass unread, and one that matched
    two would let the second pass: each still names exactly one value the guard reads."""
    read = Counter(place for place, _ in scan(_imported_root()))
    assert {place: read[place] for place in NOT_A_STATEMENT} == dict.fromkeys(NOT_A_STATEMENT, 1)


def test_each_quoting_helper_named_still_doubles():
    """An entry of `QUOTING_HELPERS` whose doubling is gone would let a new one there pass unread: each still writes a
    value doubled by `.replace` that the guard reads."""
    doubled = {place[:2] for place, _ in scan(_imported_root(), helpers={}) if place[2].endswith(".replace(...)")}
    assert set(QUOTING_HELPERS) - doubled == set()


@pytest.mark.parametrize("source", [
    # A value between quotes in a statement, however the statement is spelled.
    '''sql = f'SELECT count(*) FROM "{table}"' ''',
    '''sql = f'SELECT "{c}", count(*) FROM t GROUP BY 1' ''',
    '''sql = (f'SELECT a FROM t '\n       f'WHERE "{col.name}" IS NOT NULL')''',
    '''sql = f"SELECT * FROM v WHERE schema_name = '{schema}'"''',
    '''sql = f'PRAGMA foreign_key_list("{table}")' ''',
    '''sql = f'ALTER SESSION SET CURRENT_SCHEMA = "{self.schema}"' ''',
    '''sql = f"SELECT '{named}' AS missing" ''',
    '''sql = f'select count(*) from "{table}"' ''',  # in lower case
    '''sql = f'SELECT * FROM "{schema}{table}"' ''',  # two values in one quoted name
    '''sql = f"SELECT 1 FROM t WHERE table_name = '{schema}.{table}'"''',  # two values in one quoted literal
    '''sql = f"SELECT * FROM t WHERE name LIKE '%{part}%'"''',  # inside the quotes, beside neither
    '''head = f'SELECT * FROM "{table}' ''',  # a quote on one side only
    '''tail = f'{table}" WHERE n > 1' ''',
    '''sql = f"SELECT * FROM t WHERE owner = '{name}'s'"''',  # inside quotes, a `'` closes them
    # A name written on its own, to be put into a statement later.
    '''col, table = f'"{column}"', f'"{name}"' ''',
    '''left = f'p."{col.name}"' ''',
    '''col = f'{alias}."{column}"' ''',
    '''name = f'"{schema}"."{table}"' ''',
    '''name = f"'{schema}.{table}'" ''',
    # By `+`.
    '''sql = 'SELECT count(*) FROM "' + table + '"' ''',
    '''sql = 'SELECT * FROM "' + schema + '"."' + table + '"' ''',
    '''sql = "SELECT " + f'"{c}"' + " FROM t" ''',
    '''code, label, from_ = '"' + c + '"', named(adapter, d), named(adapter, table)''',
    # By a template, written out or held in a name.
    '''sql = 'SELECT * FROM "%s"' % table''',
    '''sql = "SELECT * FROM t WHERE name = '%(name)s'" % values''',
    '''sql = 'select * from "%s" where n > %d' % (table, n)''',
    '''col, from_ = named(adapter, column), '"%s"' % table''',
    '''sql = 'SELECT "{}" FROM t'.format(column)''',
    '''sql = 'SELECT "{0}" FROM "{1}"'.format(column, table)''',
    '''TEMPLATE = 'SELECT * FROM "{t}"'\nsql = TEMPLATE.format(t=table)''',
    '''TEMPLATE = 'SELECT * FROM "%s"'\nsql = TEMPLATE % table''',
    '''_COUNTS = {"rows": 'SELECT count(*) FROM "{}"'}\nsql = _COUNTS[kind].format(table)''',
    '''class Reader:\n    _READ = 'SELECT * FROM "{t}"'\n\n'''
    '''    def read(self, t):\n        return self._READ.format(t=t)''',
    # A value not written safely.
    '''sql = f'SELECT "{name.replace(chr(39), chr(39) * 2)}" FROM t' ''',  # doubles the other quote
    '''sql = f'SELECT * FROM "{named(adapter, table)}"' ''',  # the helper's name quoted again
    '''T = table.name\nsql = f'SELECT * FROM "{T}"' ''',  # upper case, bound to no literal
    '''def read(table):\n    TABLE = table\n    return f'SELECT * FROM "{TABLE}"' ''',  # upper case, a local
    '''TABLE = "t"\n\ndef read(table):\n    TABLE = table\n    return f'SELECT * FROM "{TABLE}"' ''',
    '''from mnemiq.somewhere import TABLE\nsql = f'SELECT * FROM "{TABLE}"' ''',  # not bound to a literal here
    '''SOURCE = "s"\nSOURCE = read_name()\nTABLE = SOURCE\nsql = f'SELECT * FROM "{TABLE}"' ''',  # of a rebound name
    '''sql = f'SELECT "{int(code):c}" FROM t' ''',  # a number written as a character
    '''sql = 'SELECT "%c" FROM t' % int(code)''',
    '''sql = f'SELECT "{name.replace(chr(34), chr(34) * 2):.9}" FROM t' ''',  # a doubled quote cut by a precision
    '''sql = 'SELECT "%*s" FROM t' % (int(width), name)''',  # a `*` width takes the item before the value
    '''sql = 'SELECT {:{}.0f}, "{}" FROM t'.format(5.0, int(width), name)''',  # so does a field in a spec
    '''sql = 'SELECT * FROM "{1}"'.format(*parts, int(n))''',  # no position past a starred argument can be told
    '''WIDTHS = (3,)\nsql = 'SELECT {:{[0]}}, "{}" FROM t'.format(1, WIDTHS, name)''',  # an indexed field too
    '''SPEC = 3\nsql = 'SELECT {:{.real}}, "{}" FROM t'.format(1, SPEC, name)''',  # and an attribute's
    '''sql = 'SELECT %.d, "%s" FROM t' % (int(n), name)''',  # an empty precision takes no item
    '''CODE = "c"\nsql = f'SELECT "{CODE:{spec}}" FROM t' ''',  # a constant through a spec read at run time
    '''sql = f'SELECT "{name.replace(chr(34), chr(34) * 2, count=limit)}" FROM t' ''',  # not every quote doubled
    '''sql = f"SELECT E's: {name}.'"''',  # a SQL string's prefix, not an apostrophe
    '''label = ('"' + name + '"') + ' AS label' ''',  # a name on its own inside a longer chain
    '''sql = 'SELECT %s, "%s", %s FROM t' % (*parts, int(n))''',  # no position past a starred item can be told
    # A dict of templates reached through an attribute.
    '''class R:\n    _Q = {"rows": 'SELECT count(*) FROM "{}"'}\n\n'''
    '''    def read(self, t):\n        return self._Q["rows"].format(t)''',
    '''class R:\n    _Q = {"rows": 'SELECT count(*) FROM "{}"'}\n\n'''
    '''    def read(self, t):\n        return self._Q.get("rows").format(t)''',
    '''class R:\n    _Q = {"rows": 'SELECT count(*) FROM "%s"'}\n\nsql = R._Q["rows"] % t''',
    # A quote doubled in place, outside the reviewed `QUOTING_HELPERS`: a statement binds the value or calls one.
    '''sql = f"SELECT * FROM t WHERE table_name = '{name.replace(chr(39), chr(39) * 2)}'"''',
    '''sql = f'SELECT "{(name or "f").replace(chr(34), chr(34) * 2)}" FROM t' ''',
    '''sql = f"ATTACH '{dsn.replace("'", "''")}' AS src" ''',
    '''name = '"' + name.replace('"', '""') + '"' ''',
    '''sql = "SELECT * FROM t WHERE a = " + "'" + text.replace("'", "''") + "'" ''',
])
def test_the_guard_flags_a_value_put_between_quotes_in_sql(source):
    assert violations(source), source


@pytest.mark.parametrize(("doubled", "passes"), [
    ('''"'" + name.replace("'", "''") + "'"''', True),
    ('''f"'{name.replace(chr(39), chr(39) * 2)}'"''', True),
    ('''f"'{name.replace(chr(34), chr(34) * 2)}'"''', False),  # the other quote
    ('''f"'{name.replace(chr(39), chr(39) * 2):.9}'"''', False),  # cut by a precision
    ('''f"'{name.replace(chr(39), chr(39) * 2, 1)}'"''', False),  # not every quote doubled
    ('''f"'{name.replace(chr(39), chr(39) * 2, count=limit)}'"''', False),
])
def test_a_quoting_helper_passes_only_a_whole_doubling(doubled, passes):
    """In one of the `QUOTING_HELPERS` a value doubled by `.replace` passes where every quote it stands in is doubled,
    and the same code anywhere else is flagged."""
    source = f"def quoted(name):\n    return {doubled}\n"
    assert (violations(source, "adapters/pg_keys.py") == []) is passes
    assert violations(source, "adapters/elsewhere.py")


def test_a_place_named_lets_only_its_own_text_pass():
    """`NOT_A_STATEMENT` names a place by the text around its value, so a statement beside it that writes the same
    value in the same function is flagged."""
    source = ("def parse_one(sql):\n"
              "    probe = f'SELECT count(*) FROM \"{sql}\"'\n"
              "    raise ValueError(f\"No expression was parsed from '{sql}'\")\n")
    assert violations(source, "sql/marks.py") == ['sql/marks.py:2: "{sql}"']


@pytest.mark.parametrize("templates", [("'\"{}\"'", "'SELECT \"{}\" FROM t'"), ("'SELECT \"{}\" FROM t'", "'\"{}\"'")])
def test_a_value_is_read_in_each_template_it_can_be_written_in(templates):
    """One `.format` whose template can be either text: the value is read in each, and the one that is a statement is
    flagged whichever the guard reads first, though the other is a place `NOT_A_STATEMENT` names."""
    first, second = templates
    source = (f"def _manifest_profile(k, flag):\n    T = {first}\n    if flag:\n        T = {second}\n"
              "    return T.format(k)\n")
    assert violations(source, "config.py") == ['config.py:5: "{k}"']


@pytest.mark.parametrize("source", [
    '''sql = f'SELECT count(*) FROM {named(adapter, table)}' ''',
    '''BUILDING = "building"\nsql = f"SELECT * FROM t WHERE status = '{BUILDING}'"''',
    '''_BODY = "^SELECT" + " [0-9]+$"\n\ndef read():\n    return f"CAST('{_BODY}' AS text)" ''',
    '''sql = f"CALL mysql_execute('kill', 'KILL QUERY {int(run_id)}')"''',
    '''sql = "SELECT * FROM t WHERE code = '%d'" % int(code)''',
    '''_PAD = "x"\n_WIDE = _PAD * 3\nsql = f"SELECT '{_WIDE:>9}' AS pad"''',  # a constant, formatted or not
    '''_GET = "SELECT payload FROM {t} WHERE cache_key = %s"\nsql = _GET.format(t=table)''',
    '''sql = f"SELECT {column} FROM {table}" ''',
    '''sql = "SELECT " + ", ".join(named(adapter, c) for c in columns) + " FROM t" ''',
    '''message = f'"{key}" must be a non-empty list of table names' ''',
    '''message = f"the setting '{name}' is not one this engine reads" ''',
    '''message = f"mnemiq cannot read how this join meets {table}'s rows" ''',
    '''message = f"this server answers in {serving}'s SQL, set once as it booted" ''',
    '''share, said = done % 7, "%d%% done" % share''',
    '''html = f'<a href="#{anchor}">{title}</a>' ''',
])
def test_the_guard_passes_what_writes_no_name_itself(source):
    assert violations(source) == [], source

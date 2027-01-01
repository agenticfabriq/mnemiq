"""What the columns of an answer are called, where the caller gave no name.

DuckDB, SQLite and Oracle head an unnamed expression by its text, and the text is the one that runs: a table the decider
reads through a derived table of its own, or by an alias of its own, is written so in the heading. Such an expression
is given what its caller wrote as its name: the expression as it was read, printed again, so spacing, the case of a
function's name and a literal's form can differ from the caller's own text, and where the engine has a longest name it
can be cut, and numbered (`_taken_by`). PostgreSQL heads it by a short name of its
own (`max`, `exists`) and a VALUES list by its place (`col0`), and both stay; so does every heading the decider's names
are not in."""
from __future__ import annotations

from sqlglot import exp

from mnemiq.sql.marks import mark, marked

_WORDS = "mnemiq_heading"
_OWN = "mnemiq_"  # how every name the decider gives begins
# The longest name an engine takes for an output column, and how it counts it: Oracle in bytes, MySQL in characters (its
# manual's limit for a column's alias).
_LONGEST = {"oracle": (128, lambda name: len(name.encode())), "mysql": (256, len)}


def _own_names(node: exp.Expression) -> set[str]:
    return {name.name.lower() for name in node.find_all(exp.Identifier) if name.name.lower().startswith(_OWN)}


def _lists(tree: exp.Expression):
    """The select lists whose names something can read: the statement's own, each arm of a set operation (one BY NAME
    matches them), a WITH query's and a derived table's, read through a star, `COLUMNS('..')` or a whole row."""
    for select in tree.find_all(exp.Select):
        query = select
        while isinstance(query.parent, (exp.SetOperation, exp.Subquery)) and query.arg_key in ("this", "expression"):
            query = query.parent
        if query.parent is None or isinstance(query.parent, (exp.CTE, exp.From, exp.Join, exp.Lateral)):
            yield select


def _unnamed(projection: exp.Expression) -> bool:
    """Whether an engine heads `projection` by its text: not one with a name, a column, a field of one written as a path
    (`o.holder.n`, which DuckDB heads by its last part, and `(o.holder).n` by its text; measured on 1.5), a star, or a
    `COLUMNS(..)`, which DuckDB heads by each column it matches. (It heads a few expressions holding one by their text;
    the shape check refuses a `COLUMNS(..)` inside an expression, so none comes here.)"""
    item = projection.unnest()
    while isinstance(item, exp.Dot):
        item = item.this
    if isinstance(item, (exp.Alias, exp.Aliases, exp.Column, exp.Star)):
        return False
    return not any(found.find_ancestor(exp.Query) is projection.find_ancestor(exp.Query)
                   for found in projection.find_all(exp.Columns))


def keep_words(tree: exp.Expression, dialect: str) -> None:
    """Keep on each unnamed expression of `tree`, the statement as it was read, its words, printed from it, and the
    names in it."""
    for select in _lists(tree):
        for projection in select.expressions:
            if _unnamed(projection):
                words = projection.sql(dialect=dialect, comments=False, normalize_functions="lower")
                mark(projection, _WORDS, (words, _own_names(projection)))


def name_by_words(tree: exp.Expression, engine: str) -> None:
    """Name each unnamed expression of `tree`, the statement as it is sent, by its caller's words (`keep_words`) where
    the decider has put a name of its own into it; by its place where its words were not kept."""
    engine = engine.lower()
    if engine in ("postgres", "postgresql"):
        return
    for select in list(_lists(tree)):
        taken = {projection.alias for projection in select.expressions}
        for place, projection in enumerate(select.expressions, 1):
            words, names = marked(projection, _WORDS, (f"column {place}", set()))
            if not _unnamed(projection) or _own_names(projection) <= names:
                continue
            name = exp.to_identifier(_taken_by(engine, words, taken), quoted=True)
            taken.add(name.name)
            # As a parser builds it: `exp.alias_` would name a subquery itself, which does not read back so.
            named = exp.Alias(alias=name)
            projection.replace(named)
            named.set("this", projection)


def _taken_by(engine: str, words: str, taken: set[str]) -> str:
    """`words` as a name `engine` takes. Where it has a longest one: with a single quote for each double one, ended in
    `...` where it is cut, and numbered where `taken` holds it, since two that differ past the cut would be one."""
    if engine not in _LONGEST:
        return words
    longest, size = _LONGEST[engine]
    words, number, name = words.replace('"', "'"), 1, None
    while name is None or name in taken:
        end = f" {number}" if number > 1 else ""
        name, number = words + end, number + 1
        if size(name) > longest:
            kept = words[:longest - len(end) - 3]
            while size(kept) + len(end) + 3 > longest:
                kept = kept[:-1]
            name = f"{kept}...{end}"
    return name

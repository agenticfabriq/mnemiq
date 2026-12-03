"""The names inside a lambda and on either side of a JSON arrow, the names by the slot they fill, and the bare words
the parse leaves, as the deciders accept them.

Where a lambda runs:
- DuckDB runs lambdas (`list_transform`, `list_filter` and the other calls that take one).
- PostgreSQL has none: a one-parameter `list_filter` (`array_filter`, `filter`) is accepted there, and runs as a
  subquery over the list; any other lambda is refused there.
- Oracle and every other engine: every lambda is refused.
- `reduce(...)` is refused on every engine.

What is refused, on every engine:
- a name standing for a value that is neither a column nor a reference to an enclosing lambda's own parameter, and a
  bare word in a call's argument that the engine may read as a column where it is no keyword that engine reads
  there (the third argument of `time_bucket` / `date_bin`, a unit written bare where the engine takes a value);
- a lambda whose body holds a query, and a JSON arrow whose right side holds one;
- a lambda in a statement with a FROM item that has no alias (a subquery, a VALUES list, a table function);
- a lambda whose parameter has the name of a table, an alias or a CTE of the statement, or of a FROM item the
  engine names itself (`unnamed_subquery`, `unnamed_subquery2`, ...).

A dotted field of the parameter (`x.f`) is approved on DuckDB only where no source of the statement has, or may
have, a column of the parameter's name and no part of the path names a source; read with brackets (`x['f']`) or in
parentheses (`(x).f`) it is approved. On PostgreSQL each reference to the parameter is spelled as declared and a
field is read as `(x).f`, never `x.f`. Every other name inside a lambda is a column, checked as any column is.

The statement as rendered for the engine that runs it is held to the same rules (`check_rendered`): a lambda the
printer writes for a call the statement holds meets them as one the statement wrote.
"""
from __future__ import annotations

import re

import sqlglot
from sqlglot import exp
from sqlglot.tokens import TokenType

from mnemiq.sql.identifiers import engine_name, resolve_identifier
from mnemiq.sql.marks import parse_one
from mnemiq.sql.qualify import object_key
from mnemiq.sql.reading import UNIT_CALLS, arrow_read_as_a_lambda, as_duckdb_reads, names_a_value, var_is_a_keyword
from mnemiq.sql.scope import _chain_items, base_tables, write_from_items
from mnemiq.sql.verdict import Refusal, RefusalCode

_ANY = None  # a source of the statement may have a column of any name
# The names DuckDB gives a FROM item written without an alias (measured on 1.5: `unnamed_subquery`, then
# `unnamed_subquery2`, `unnamed_subquery3`, ... at each FROM; a table function is named after itself).
_ENGINE_NAMED = re.compile(r"unnamed_subquery\d*")
# A JSON arrow, `->` or `->>`, and the calls written for one.
_ARROWS = (exp.JSONExtract, exp.JSONExtractScalar, exp.JSONBExtract, exp.JSONBExtractScalar)


def check_lambdas(ast: exp.Expression, engine: str | None, columns) -> Refusal | None:
    """The refusal for a name standing for a value that is neither a column nor a lambda's parameter, for a query on
    the right of a JSON arrow, or for a lambda `engine` does not run as one or whose names it may read otherwise
    than as the lambda's own parameter; None where none holds. `columns` is the schema the
    deciders know (`known_columns`): a table it does not list in full may have a column of any name."""
    if ast.find(exp.Reduce) is not None:
        return Refusal(code=RefusalCode.UNMODELLED_CALL, message="reduce(...) is not accepted here.", subject="reduce")
    for arrow in ast.find_all(*_ARROWS):
        if isinstance(arrow.expression, exp.Expression) and arrow.expression.find(exp.Query) is not None:
            return Refusal(code=RefusalCode.UNMODELLED_CALL,
                           message=("The right side of a JSON arrow cannot hold a query here. Compute the query "
                                    "outside the arrow."),
                           subject="->")
    lambdas = [lam for lam in ast.find_all(exp.Lambda) if not arrow_read_as_a_lambda(lam)]
    unchecked = _unchecked_value(ast)
    if unchecked is not None:
        return unchecked
    if not lambdas:
        return None
    name = (engine or "").lower()
    for lam in lambdas:
        refused = _not_run_as_a_lambda(lam, name, engine) or _holds_a_query(lam)
        if refused is not None:
            return refused
    sources = _source_names(ast)
    for lam in lambdas:
        for param in lam.expressions:
            if _a_source(param.name, sources):
                return _named_like_a_source(param.name)
    unaliased = next(_unaliased_items(ast), None)
    if unaliased is not None:
        return _beside_an_unaliased_item(unaliased)
    supplied: set[str] | None | bool = False  # worked out on the first dotted field
    for lam in lambdas:
        for ref, declared in _references(lam):
            if name != "duckdb" and resolve_identifier(ref, engine) != resolve_identifier(declared, engine):
                return _spelled_otherwise(declared, ref, engine)
            if not (isinstance(ref.parent, exp.Dot) and ref.parent.this is ref):
                continue
            path = _path(ref)
            if name != "duckdb":
                return _no_field_on(path, engine)
            if any(not isinstance(step, exp.Identifier) or _a_source(step.name, sources) for step in path[1:]):
                return _path_names_a_source(path)
            if supplied is False:
                supplied = _names_a_source_may_supply(ast, engine, columns)
            if supplied is _ANY:
                return _source_columns_unlisted(path)
            if ref.name.casefold() in supplied:
                return _named_like_a_column(path)
    return None


def check_rendered(text: str, engine: str | None, columns) -> Refusal | None:
    """`check_lambdas` asked of the statement as rendered for `engine`, read back in its dialect: the printer writes
    some calls with a lambda the statement did not hold. A rendering that holds no lambda and no arrow is not read
    back; one that does and does not read back is refused."""
    if "->" not in text and "lambda" not in text.lower():
        return None
    try:
        tree = as_duckdb_reads(parse_one(text, read=engine))
    except sqlglot.errors.SqlglotError:
        return Refusal(code=RefusalCode.UNMODELLED_CALL,
                       message=(f"The statement as rendered for {engine_name(engine)} cannot be read back to check "
                                "the lambdas and arrows it holds; write it without them."),
                       subject="lambda")
    refused = check_lambdas(tree, engine, columns)
    if refused is None:
        return None
    return Refusal(code=refused.code,
                   message=f"The statement as rendered for {engine_name(engine)} is refused: {refused.message}",
                   subject=refused.subject)


def _unchecked_value(ast: exp.Expression) -> Refusal | None:
    """A name standing for a value (`reading.names_a_value`) that is neither a column nor a reference to an enclosing
    lambda's own parameter, refused; a bind placeholder's name (as a printer writes `:id` for PostgreSQL) refused as
    one."""
    for ident in ast.find_all(exp.Identifier):
        if names_a_value(ident) and _declaring_lambda(ident) is None and isinstance(
                ident.parent, (exp.Placeholder, exp.Parameter)):
            return Refusal(
                code=RefusalCode.UNKNOWN_COLUMN,
                message=(f"A bind placeholder ({ident.name!r}) is not accepted: the statement runs with no value bound "
                         "to it. Write the value itself."),
                subject=ident.name,
            )
        if names_a_value(ident) and _declaring_lambda(ident) is None:
            return Refusal(
                code=RefusalCode.UNKNOWN_COLUMN,
                message=(f"{ident.name!r} stands here for a value that is neither a column nor a lambda's parameter. "
                         "Name the column with its table, or the parameter as declared."),
                subject=ident.name,
            )
    return None


def check_words(ast: exp.Expression, engine: str | None, written: str | None = None,
                dialect: str | None = None) -> Refusal | None:
    """A bare word the parse left as a Var where `engine` may read it as a column (`reading.var_is_a_keyword`),
    refused. The deciders ask it after the column checks, so a statement those refuse keeps their reason. A word the
    statement `written` in `dialect` holds only as a string is refused as one: the call it stands in is printed with
    it bare."""
    for var in ast.find_all(exp.Var):
        if not var_is_a_keyword(var, engine):
            holder = var.parent.sql(dialect=engine) if var.parent is not None else var.name
            shown = engine_name(engine)
            if _written_as_a_string(var.name, written, dialect):
                message = (f"{var.name!r} is written as a string, and the call it stands in is printed for {shown} "
                           f"with it as a bare word, `{holder[:80]}`, which {shown} may read as a column. Write a "
                           "time zone with AT TIME ZONE '...', and an origin or an offset as a typed literal "
                           "(TIMESTAMP '...', INTERVAL '...').")
            elif var.arg_key == "unit" and type(var.parent) in UNIT_CALLS:
                message = (f"{var.name!r} is not accepted where it stands in `{holder[:80]}`: that call is not written "
                           f"for {shown} in a form that reads its unit as one, and {shown} may read the word as a "
                           f"column. Write the date or time arithmetic in a form {shown} has, such as an INTERVAL.")
            else:
                message = (f"{var.name!r} is not accepted where it stands in `{holder[:80]}`: {shown} may read it there "
                           "as a column. Name a column with its table, and write a unit, a time zone, an origin or an "
                           "offset as a typed literal (TIMESTAMP '...', INTERVAL '...').")
            return Refusal(code=RefusalCode.UNKNOWN_COLUMN, message=message, subject=var.name)
    return None


_STRINGS = (TokenType.STRING, TokenType.NATIONAL_STRING, TokenType.RAW_STRING)


def _written_as_a_string(word: str, written: str | None, dialect: str | None) -> bool:
    """Whether the statement `written` holds `word` as a string and nowhere as a word of its own."""
    if not written:
        return False
    try:
        tokens = sqlglot.Dialect.get_or_raise(dialect).tokenize(written)
    except (ValueError, sqlglot.errors.SqlglotError):
        return False
    strings = {token.text for token in tokens if token.token_type in _STRINGS}
    words = {token.text.casefold() for token in tokens if token.token_type not in _STRINGS}
    return word in strings and word.casefold() not in words


def _declaring_lambda(ident: exp.Identifier) -> exp.Lambda | None:
    """The nearest enclosing lambda that declares the Identifier's spelling, or None."""
    holder = ident.find_ancestor(exp.Lambda)
    while holder is not None:
        if not arrow_read_as_a_lambda(holder) and any(p.name == ident.name for p in holder.expressions):
            return holder
        holder = holder.find_ancestor(exp.Lambda)
    return None


def _not_run_as_a_lambda(lam: exp.Lambda, name: str, engine: str | None) -> Refusal | None:
    if name == "duckdb":
        return None
    if name in ("postgres", "postgresql") and isinstance(lam.parent, exp.ArrayFilter) \
            and lam is lam.parent.args.get("expression") and len(lam.expressions) == 1 \
            and isinstance(lam.expressions[0], exp.Identifier):
        return None
    if name in ("postgres", "postgresql"):
        message = ("PostgreSQL has no lambda: only a list_filter (array_filter, filter) whose lambda takes one "
                   "parameter runs there, as a subquery over the list. Write the rest without a lambda.")
    else:
        message = f"A lambda (x -> ...) is not supported on {engine_name(engine)}; write the expression without one."
    return Refusal(code=RefusalCode.UNMODELLED_CALL, message=message, subject="lambda")


def _holds_a_query(lam: exp.Lambda) -> Refusal | None:
    """A query inside a lambda's body, refused on every engine."""
    if isinstance(lam.this, exp.Expression) and lam.this.find(exp.Query) is not None:
        return Refusal(code=RefusalCode.UNMODELLED_CALL,
                       message="A lambda's body cannot hold a query here. Compute the query outside the lambda.",
                       subject="lambda")
    return None


def _source_names(ast: exp.Expression) -> set[str]:
    """Every name a source of the statement goes by, case-folded in every letter: each table's name and alias,
    each derived table's and table function's alias, each CTE's name, and `excluded` in an upsert. A wider set
    only refuses more."""
    names = {table.name.casefold() for table in ast.find_all(exp.Table) if table.name}
    names |= {alias.name.casefold() for alias in ast.find_all(exp.TableAlias) if alias.name}
    if isinstance(ast, exp.Insert) and ast.args.get("conflict") is not None:
        names.add("excluded")
    return names


def _a_source(name: str, sources: set[str]) -> bool:
    """Whether `name` is one a source of the statement goes by, or one the engine names a FROM item by."""
    folded = name.casefold()
    return folded in sources or _ENGINE_NAMED.fullmatch(folded) is not None


def _unaliased_items(ast: exp.Expression):
    """Each FROM item of the statement, a write's own FROM or USING included, that is neither a table nor written
    with an alias: a subquery, a VALUES list, a table function, an UNNEST, a LATERAL. The engine names such an item
    itself."""
    heads = []
    for from_ in ast.find_all(exp.From):
        parent = from_.parent
        heads.append((from_.this, parent.args.get("joins") or () if isinstance(parent, exp.Select) else ()))
    items = [item for head, joins in heads if isinstance(head, exp.Expression) for item in _chain_items(head, joins)]
    items += write_from_items(ast)
    for item in items:
        if isinstance(item, exp.Table) and isinstance(item.this, exp.Identifier):
            continue
        if not item.alias:
            yield item


def _references(lam: exp.Lambda):
    """Each Identifier of the lambda's body that stands for a value and names this lambda's parameter, with the
    parameter it names: the nearest enclosing lambda declaring its spelling is this one."""
    for node in lam.this.walk() if isinstance(lam.this, exp.Expression) else ():
        if isinstance(node, exp.Identifier) and names_a_value(node) and _declaring_lambda(node) is lam:
            yield node, next(p for p in lam.expressions if p.name == node.name)


def _path(ref: exp.Identifier) -> list[exp.Expression]:
    """The parameter and the fields a chain of dots reads from it: `x.a.b` is [x, a, b]."""
    path: list[exp.Expression] = [ref]
    node = ref
    while isinstance(node.parent, exp.Dot) and node.parent.this is node:
        node = node.parent
        path.append(node.expression)
    return path


def _names_a_source_may_supply(ast: exp.Expression, engine: str | None, columns) -> set[str] | None:
    """The column names a source of the statement has or exposes, case-folded in every letter, or `_ANY` where
    one may have any: each column of each table read, as `columns` lists it in full; each alias and each column
    list, the names a query or CTE projects besides its tables' own; a table the schema does not list in full, or
    a FROM item that is none of a table, a query or a VALUES with a column list, may have any name."""
    complete = getattr(columns, "complete", ())
    names: set[str] = set()
    for table in base_tables(ast, engine):
        key = object_key(table)
        if columns is None or key not in columns or key not in complete:
            return _ANY
        names |= {column.casefold() for column in columns[key]}
    for node in ast.find_all(exp.From, exp.Join):
        item = node.this
        if isinstance(item, exp.Table) and isinstance(item.this, exp.Identifier):
            continue
        if isinstance(item, exp.Subquery) or (isinstance(item, exp.Values) and item.alias_column_names):
            continue
        return _ANY
    names |= {alias.alias.casefold() for alias in ast.find_all(exp.Alias) if alias.alias}
    names |= {part.name.casefold() for alias in ast.find_all(exp.TableAlias) for part in alias.columns}
    return names


def _written(path: list[exp.Expression]) -> str:
    return ".".join(step.sql(dialect="duckdb") for step in path)


def _named_like_a_source(param: str) -> Refusal:
    return Refusal(
        code=RefusalCode.UNKNOWN_COLUMN,
        message=(f"The lambda's parameter {param!r} has the name of a table, an alias or a CTE of this statement, "
                 "or of a FROM item the engine names itself, so a name inside the lambda would not say which one "
                 "it means. Rename the lambda's parameter."),
        subject=param,
    )


def _beside_an_unaliased_item(item: exp.Expression) -> Refusal:
    return Refusal(
        code=RefusalCode.UNKNOWN_COLUMN,
        message=("A lambda is accepted only where every FROM item has a name: give each subquery, VALUES list and "
                 "table function in the FROM an alias (AS name)."),
        subject=item.sql(dialect="duckdb")[:80],
    )


def _path_names_a_source(path: list[exp.Expression]) -> Refusal:
    param = path[0].name
    return Refusal(
        code=RefusalCode.UNKNOWN_COLUMN,
        message=(f"`{_written(path)}` reads a field of the lambda's parameter {param!r} with a dot, and a part of it "
                 "is the name of a table, an alias or a CTE of this statement. Read the field with brackets: "
                 f"{param}['field']."),
        subject=param,
    )


def _named_like_a_column(path: list[exp.Expression]) -> Refusal:
    param = path[0].name
    return Refusal(
        code=RefusalCode.UNKNOWN_COLUMN,
        message=(f"`{_written(path)}` reads a field of the lambda's parameter {param!r} with a dot, and {param!r} is "
                 "also the name of a column of this statement's sources. Rename the lambda's parameter, or read the "
                 f"field with brackets: {param}['field']."),
        subject=param,
    )


def _source_columns_unlisted(path: list[exp.Expression]) -> Refusal:
    param = path[0].name
    return Refusal(
        code=RefusalCode.UNKNOWN_COLUMN,
        message=(f"`{_written(path)}` reads a field of the lambda's parameter {param!r} with a dot, and the columns of "
                 f"a source of this statement cannot be listed, so one of them may be named {param!r}. Read the "
                 f"field with brackets: {param}['field']."),
        subject=param,
    )


def _no_field_on(path: list[exp.Expression], engine: str | None) -> Refusal:
    param = path[0].name
    return Refusal(
        code=RefusalCode.UNKNOWN_COLUMN,
        message=(f"On {engine_name(engine)} `{_written(path)}` inside a lambda names a table, not a field of the "
                 f"lambda's parameter. Read the field as ({param}).field."),
        subject=param,
    )


def _spelled_otherwise(declared: exp.Expression, ref: exp.Identifier, engine: str | None) -> Refusal:
    return Refusal(
        code=RefusalCode.UNKNOWN_COLUMN,
        message=(f"The lambda's parameter is declared as {declared.sql(dialect=engine)} and written as "
                 f"{ref.sql(dialect=engine)}, which {engine_name(engine)} reads as another name. Spell each "
                 "reference to the parameter as it is declared."),
        subject=ref.name,
    )

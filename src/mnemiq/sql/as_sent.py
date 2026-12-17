"""The statement as sent: rendered for the engine that runs it, read back in that engine's dialect, and decided again.

The deciders approve a statement only where:
- the statement as rendered for its engine (`read_back`), without its row cap and before any policy is applied, read
  in the engine's dialect, is approved by the same checks with the same grant, policy and schema, and reads no table
  and no column the statement as written does not read (`sent_as_decided`); a rendering that does not read back is
  refused. PostgreSQL's rendering of a one-parameter list_filter, a subquery over the list, is read back as that
  list_filter (`list_filters_read_back`) and held to the lambda rules as the statement as written was;
- in the text that runs, the policy's rewrite rendered for the engine, every read of a table the rewrite narrowed is
  the rewrite's own derived table over it, or the write's own target (`outside_the_rewrite`): a read the rendering
  adds is refused, whatever else in the statement reads the same table.
"""
from __future__ import annotations

import re
from dataclasses import replace
from typing import NamedTuple

import sqlglot
from sqlglot import exp

from mnemiq.sql.identifiers import columns_read, engine_name, resolve_identifier
from mnemiq.sql.marks import parse_one, placed, token_places
from mnemiq.sql.qualify import engine_parts, expand_tables, names_one_object, object_key, stored_key, stored_parts
from mnemiq.sql.reading import rendered_for
from mnemiq.sql.rls import _FILTERED_KEYS, _FILTERED_ROWS, _PLACEHOLDER, _ROW_KEYS, OFFSET_FENCED, PIN_NAME
from mnemiq.sql.scope import base_tables, column_tables, write_clause_tables
from mnemiq.sql.verdict import Refusal, RefusalCode

_UNREAD = (RefusalCode.PARSE_ERROR, RefusalCode.NOT_A_SINGLE_STATEMENT)


class SourceFacts(NamedTuple):
    """What the checks of the statement as written read from the source: the live columns of its tables where a word
    needed them, the names it calls, the source's function inventory for them, the columns it computes on read, and
    the columns the table an INSERT writes every column of holds now (`guard.live_written_columns`). The decision of
    the statement as rendered reads them again rather than asking the source again; it asks again for the function
    inventory only where the rendering calls a name the source was not asked about, and for the live columns, or the
    written table's, only where none were read."""

    live: dict | None
    called: frozenset[str] | None
    functions: object
    computed_columns: object
    written: tuple[str, ...] | None = None

    def inventory_for(self, called: frozenset[str] | None):
        """The function inventory asked about `called`, where it answers for them; else None (ask again)."""
        if self.called is None or (called is not None and called <= self.called):
            return self.functions
        return None


def read_back(tree: exp.Expression, dialect: str, engine: str) -> str:
    """`tree` rendered for `engine` as the deciders render what runs (`rendered_for`), without the row cap: a count,
    which reads nothing, and which sqlglot cannot read back after GROUP BY ROLLUP, CUBE or GROUPING SETS. Raises as
    `rendered_for` raises."""
    if isinstance(tree, exp.Query) and tree.args.get("limit") is not None:
        tree = tree.copy()
        tree.set("limit", None)
    return rendered_for(tree, dialect, engine)


def reader_for(engine: str | None):
    """How the statement as rendered for `engine` is read back before it is decided again: PostgreSQL's rendering of
    a list_filter as that list_filter (`list_filters_read_back`); every other rendering as parsed."""
    return list_filters_read_back if (engine or "").lower() in ("postgres", "postgresql") else None


def as_rendered(refusal: Refusal, engine: str | None) -> Refusal:
    """The refusal of the statement as rendered for `engine`, decided again, as the statement's own."""
    if refusal.code in _UNREAD:
        return not_read_back(engine)
    return replace(refusal, message=f"The statement as rendered for {engine_name(engine)} is refused: "
                                    f"{refusal.message}")


def not_read_back(engine: str | None) -> Refusal:
    return Refusal(code=RefusalCode.UNMODELLED_CALL,
                   message=(f"The statement as rendered for {engine_name(engine)} cannot be read back to be checked; "
                            "write it with plainer calls."),
                   subject=None)


def written_elsewhere(decided: str | None, sent: str | None, engine: str | None) -> Refusal | None:
    """The refusal of a write whose rendering, decided again, writes another table than the write as written."""
    if decided == sent:
        return None
    return Refusal(code=RefusalCode.AMBIGUOUS_WRITE_TARGET,
                   message=(f"The statement as rendered for {engine_name(engine)} writes `{sent}`, where the statement "
                            f"as written writes `{decided}`. Write the statement another way."),
                   subject=sent)


def bound_reads(ast: exp.Expression, engine: str | None, columns) -> frozenset | None:
    """What `ast` reads as `engine` binds it: (table, None) for each base table read, and (table, column) for each
    column a base table supplies, the column by the engine's identity (`*` for a star over the table); a USING key or
    a NATURAL join's columns from every base table read; (None, `*`) for a projection's bare star. A column bound to
    a derived table's or a CTE's own projection is read where that projection is. None where the scopes cannot be
    read. `columns` is the schema the deciders bind with (`known_columns`)."""
    resolved = column_tables(ast, engine, columns)
    if resolved is None and ast.find(exp.Select) is not None:
        return None
    writing = isinstance(ast, (exp.Insert, exp.Update, exp.Delete))
    written_by = write_clause_tables(ast, engine, columns) if writing else {}
    tables = {object_key(table) for table in base_tables(ast, engine)}
    reads: set[tuple[str | None, str | None]] = {(table, None) for table in tables}
    for column in ast.find_all(exp.Column):
        if writing and column.find_ancestor(exp.Select) is None:
            table = written_by.get(id(column))
        else:
            table = resolved.get(id(column)) if resolved is not None else None
        if not isinstance(table, str) or table.startswith("\0"):
            continue
        reads.add((table, "*" if isinstance(column.this, exp.Star) else resolve_identifier(column.this, engine)))
    for join in ast.find_all(exp.Join):
        keys = {resolve_identifier(key, engine) if isinstance(key, exp.Identifier) else str(key)
                for key in join.args.get("using") or ()}
        if (join.args.get("method") or "").upper() == "NATURAL":
            keys.add("*")
        reads |= {(table, key) for table in tables for key in keys}
    if any(isinstance(star.parent, exp.Select) for star in ast.find_all(exp.Star)):
        reads.add((None, "*"))
    return frozenset(reads)


def sent_as_decided(decided: frozenset, sent: frozenset, engine: str | None, policy, narrowed,
                    written: str | None = None) -> Refusal | None:
    """The refusal of the statement as rendered for `engine` where it reads what the statement as written does not
    (`sent` beyond `decided`, as `bound_reads` lists them), or reads a table with a row filter or a masked column of
    a table the policy's rewrite of the statement as written did not narrow (`narrowed`, the objects it narrowed, by
    name: each read of a narrowed table in the text that runs is asked about by `outside_the_rewrite`). A write's own
    target, `written`, is held to the policy as the write decider holds it (an INSERT's target is not filtered; an
    UPDATE's or a DELETE's is keyed to the rows its filter admits, on PostgreSQL, and refused elsewhere; a masked
    column of it is not written), not here."""
    shown = engine_name(engine)
    for table, column in sorted(sent - decided, key=_order):
        return Refusal(code=RefusalCode.UNMODELLED_CALL,
                       message=(f"The statement as rendered for {shown} reads {_named(table, column)}, which the "
                                "statement as written does not read. Write the statement so that it names what it "
                                "reads itself."),
                       subject=_named(table, column).strip("`"))
    covered = [one.object for one in narrowed]
    for table, column in sorted(sent, key=_order):
        if table is None or (written is not None and names_one_object(table, [written])):
            continue
        protected = policy.row_filter_for(table) is not None if column is None else policy.masks(table, column)
        if protected and not names_one_object(table, covered):
            return Refusal(code=RefusalCode.UNMODELLED_CALL,
                           message=(f"The statement as rendered for {shown} reads {_named(table, column)}, which the "
                                    "access policy's rewrite of the statement as written does not cover. Write the "
                                    "statement so that it names what it reads itself."),
                           subject=_named(table, column).strip("`"))
    return None


def outside_the_rewrite(text: str, engine: str | None, policy, narrowed,
                        registry: dict[str, str] | None = None, reads: list | None = None,
                        visible: dict[str, set[str]] | None = None) -> Refusal | None:
    """The refusal of `text`, the policy's rewrite of a statement rendered for `engine` (the text that runs, a row
    filter held as its placeholder), where it reads a table the rewrite narrowed (`narrowed`) other than through the
    rewrite's own derived table over it: one whose query reads that table alone, projects its columns by name with
    each masked column as NULL, and is filtered by the table's row filter where it has one. A write's own target is
    the write decider's to govern, and is not asked about. None where every such read is the rewrite's.

    With `reads`, the reads the rewrite put in (`rls.PinnedRead`, one for each derived table and for a keyed write's
    filtered copy), each is found once in the text, by its pin, reading exactly the table it was made over -- the
    same catalog, schema and name as the engine reads them (`qualify.engine_parts`, after a federation's
    `qualify.expand_tables`), and ONLY where the statement wrote it -- and in the rewrite's own shape. A pin found
    twice, one not found, and any other read of a narrowed table (by a pin the rewrite did not make, or none) are
    refused.

    Without `reads`, each read whose name is a narrowed table's in any case is asked about, and the derived table
    over it is the rewrite's only where the engine reads its table as that one, part by part (`qualify.engine_parts`
    against `qualify.stored_parts`): on PostgreSQL the bare word `Claim` is the table claim, never `"Claim"`.

    With `visible`, the grant (each table's columns as stored), each column a derived table or filtered copy projects
    from its table must be read by the engine as one the grant lists for that table (`identifiers.columns_read`): on
    PostgreSQL the bare word `Secret` is the column secret, never the column `"Secret"`."""
    names: dict[str, list[tuple[str, tuple[str, ...]]]] = {}
    for one in narrowed:
        names.setdefault(one.object.lower(), []).append((one.object, stored_parts(one.object, registry, engine)))
        catalog, dot, rest = one.object.partition(".")
        if dot and registry and catalog in registry:
            # A federation's table as it is sent, `catalog.schema.table` (`qualify.expand_tables`).
            names.setdefault(f"{catalog}.{registry[catalog]}.{rest}".lower(), []).append(
                (one.object, tuple(stored_key(part, engine) for part in (catalog, registry[catalog], rest))))
    if not names and not reads:
        return None
    try:
        tree = parse_one(text, read=engine)
    except sqlglot.errors.SqlglotError:
        return not_read_back(engine)
    written = _write_target(tree)
    # Each token of the text, by its place: an OFFSET fence is read from the text as written (`_an_offset_fence`).
    tokens = sorted(token_places(text, engine).items())
    if reads is not None:
        return _pinned_reads_refusal(tree, written, tokens, engine, policy, names, reads, registry, visible)
    for table in base_tables(tree, engine):
        held = names.get(object_key(table).lower())
        if held is None or table is written:
            continue
        read = engine_parts(table, engine)
        governed = next((name for name, parts in held if read is not None and parts == read), None)
        if governed is not None and _the_rewrites(table, governed, policy, engine, tokens,
                                                  _granted(visible, governed)):
            continue
        return _read_outside(governed or held[0][0], engine)
    return None


def _read_outside(governed: str, engine: str | None) -> Refusal:
    return Refusal(code=RefusalCode.UNMODELLED_CALL,
                   message=(f"The statement as rendered for {engine_name(engine)} reads `{governed}` other than "
                            "through the access policy's rewrite of it. Write the statement so that it names what it "
                            "reads itself."),
                   subject=governed)


def _pinned_reads_refusal(tree, written, tokens, engine, policy, names, reads, registry,
                          visible=None) -> Refusal | None:
    """`outside_the_rewrite` with the rewrite's own reads: each pin once, over its own table, in the rewrite's shape."""
    expected = {}
    for one in reads:
        source = one.source.copy()
        expand_tables(source, registry or {})
        expected[one.pin.lower()] = (one, engine_parts(source, engine), bool(one.source.args.get("only")))
    seen: set[str] = set()
    for table in base_tables(tree, engine):
        if table is written:
            continue
        pin = _pin_of(table)
        if pin not in expected:
            # The statement's own read (its alias may look like a pin: the rewrite's pins are names it does not use),
            # or a read of a narrowed table not by one of the rewrite's pins.
            held = names.get(object_key(table).lower())
            if held:
                return _read_outside(held[0][0], engine)
            continue
        if pin in seen:
            return _read_outside(expected[pin][0].object, engine)
        seen.add(pin)
        one, parts, only = expected[pin]
        if (parts is None or engine_parts(table, engine) != parts or bool(table.args.get("only")) != only
                or not _the_rewrites(table, one.object, policy, engine, tokens, _granted(visible, one.object))):
            return _read_outside(one.object, engine)
    missing = [one for pin, (one, _, _) in expected.items() if pin not in seen]
    return _read_outside(missing[0].object, engine) if missing else None


def _granted(visible: dict[str, set[str]] | None, governed: str) -> set[str] | None:
    """The columns the grant lists for the narrowed table `governed`, or None where the caller passed no grant."""
    return None if visible is None else set(visible.get(governed, ()))


def _pin_of(table: exp.Table) -> str | None:
    """The pin `table` is read by, folded, where its alias is one (`rls.PIN_NAME`, unquoted); else None."""
    alias = table.args.get("alias")
    pin = alias.this if alias is not None and not alias.columns else None
    if isinstance(pin, exp.Identifier) and not pin.quoted and PIN_NAME.fullmatch(pin.name):
        return pin.name.lower()
    return None


def _write_target(tree: exp.Expression) -> exp.Table | None:
    if not isinstance(tree, (exp.Insert, exp.Update, exp.Delete)):
        return None
    target = tree.this.this if isinstance(tree.this, exp.Schema) else tree.this
    return target if isinstance(target, exp.Table) else None


def _the_rewrites(table: exp.Table, governed: str, policy, engine: str | None = None,
                  tokens: list | None = None, columns: set[str] | None = None) -> bool:
    """Whether `table` is read by the policy's derived table over it (`rls._derived_table`, as printed), or by the
    filtered copy a keyed UPDATE or DELETE reads (`rls._keyed_to_the_filtered_rows`): the same query, as the first of
    the write's two MATERIALIZED WITH queries (`_the_filtered_copy`), projecting the engine's row identity first. On
    Oracle the derived table reads the table exactly as the statement wrote it (`rls._as_written_on_oracle`), so the
    table may carry the statement's own AS OF or SAMPLE clause, of literals alone as every table clause is (`guard`'s
    `a_table_clause_not_literal`); and a table read for its rows alone projects the constant `1 AS MNEMIQ_ROW` (or
    `MNEMIQ_ROW_<n>`, `rls._rows_only`) as its one column. Each reads its table by its pin (`rls._pin`, an unquoted
    `mnemiq_source` or `mnemiq_source_<n>`) and projects each column, the keyed copy's row identity too, qualified by
    it; or unaliased, each projected bare. On PostgreSQL and DuckDB the derived table of a table with a row filter
    ends in `OFFSET 0`, written so in the text (`tokens`, `_an_offset_fence`; `rls.OFFSET_FENCED`), and is not the
    rewrite's without it; on Oracle it holds `ROWNUM > 0` beside its filter (`_a_fence`), and on no other engine. No
    other clause, alias or projection."""
    source = table.parent
    select = source.parent if isinstance(source, exp.From) else None
    keyed = _the_filtered_copy(select, engine)
    if not isinstance(select, exp.Select) or not (isinstance(select.parent, exp.Subquery) or keyed):
        return False
    fenced = ((engine or "").lower() in OFFSET_FENCED and not keyed
              and policy.row_filter_for(governed) is not None)
    if fenced and not _an_offset_fence(select.args.get("offset"), tokens):
        return False
    oracle = (engine or "").lower() == "oracle"
    kept = ("this", "db", "catalog", "only", *(_ORACLE_TABLE_CLAUSES if oracle else ()))
    alias = table.args.get("alias")
    pin = None
    if alias is not None:
        pin = alias.this if not alias.columns else None
        if not (isinstance(pin, exp.Identifier) and not pin.quoted and PIN_NAME.fullmatch(pin.name)):
            return False
    if any(_held(value) for key, value in table.args.items() if key not in kept and key != "alias"):
        return False
    if oracle and not all(_literals_only(table.args.get(key)) for key in _ORACLE_TABLE_CLAUSES):
        return False
    if any(_held(value) for key, value in select.args.items()
           if key not in _FILTER_CLAUSES and not (fenced and key == "offset")):
        return False
    rows_only = oracle and len(select.expressions) == 1 and _rows_only_constant(select.expressions[0])
    identity = list(_ROW_KEYS[engine.lower()]) if keyed else []
    for position, projection in enumerate(select.expressions):
        if position < len(identity):
            system, copied = identity[position]
            if not (isinstance(projection, exp.Alias) and projection.alias == copied
                    and isinstance(projection.this, exp.Column) and projection.this.name == system
                    and _read_by(projection.this, pin)):
                return False
            continue
        if rows_only or (isinstance(projection, exp.Alias) and isinstance(projection.this, exp.Null)):
            continue
        if not (isinstance(projection, exp.Column) and isinstance(projection.this, exp.Identifier)
                and _read_by(projection, pin)) or policy.masks(governed, projection.name):
            return False
        if columns is not None and not _a_listed_column(projection.this, columns, engine):
            return False
    where = select.args.get("where")
    conjuncts = _conjuncts(where.this) if isinstance(where, exp.Where) else []
    held = [c for c in conjuncts if isinstance(c, exp.Column) and not c.table and _PLACEHOLDER.fullmatch(c.name)]
    if any(c not in held and not (oracle and _a_fence(c)) for c in conjuncts):
        return False
    # On Oracle a filtered table's derived table holds its fence, exactly once: without it Oracle may evaluate the
    # statement's own conditions on rows the filter removes.
    if oracle and policy.row_filter_for(governed) is not None and sum(map(_a_fence, conjuncts)) != 1:
        return False
    return bool(held) or policy.row_filter_for(governed) is None


def _a_listed_column(identifier: exp.Identifier, columns: set[str], engine: str | None) -> bool:
    """Whether the engine reads `identifier` as exactly one column of `columns`, each as stored (`columns_read`)."""
    return len(columns_read(identifier.name, quoted=bool(identifier.args.get("quoted")), stored=columns,
                            dialect=engine)) == 1


def _read_by(column: exp.Column, pin: exp.Identifier | None) -> bool:
    """Whether `column` is qualified by `pin` alone, or, with no pin, is bare."""
    if pin is None:
        return not column.args.get("table")
    return (column.text("table").lower() == pin.name.lower() and not column.args.get("db")
            and not column.args.get("catalog"))


# The clauses of a table reference the Oracle policy's derived table keeps as the statement wrote them: AS OF and SAMPLE.
_ORACLE_TABLE_CLAUSES = ("version", "sample")
# The constant the Oracle policy's derived table projects for a table read for its rows alone (`rls.ROWS_ONLY`).
_ROWS_ONLY_NAME = re.compile(r"MNEMIQ_ROW(_[1-9]\d*)?")


def _literals_only(value) -> bool:
    """Whether a table clause holds literals alone, as the shape check holds every table clause (`guard`)."""
    from mnemiq.sql.guard import _a_clause_literal  # guard reads this module's peers

    if value is None:
        return True
    return all(_a_clause_literal(node) for part in (value if isinstance(value, list) else [value])
               for node in part.walk())


def _rows_only_constant(projection: exp.Expression) -> bool:
    """`1 AS MNEMIQ_ROW` (or `MNEMIQ_ROW_<n>`), unquoted, as the Oracle policy's derived table writes it."""
    return (isinstance(projection, exp.Alias) and isinstance(projection.this, exp.Literal)
            and not projection.this.is_string and projection.this.name == "1"
            and isinstance(projection.args.get("alias"), exp.Identifier)
            and not projection.args["alias"].quoted and _ROWS_ONLY_NAME.fullmatch(projection.alias) is not None)


def _the_filtered_copy(select, engine: str | None) -> bool:
    """Whether `select` is the query of a keyed write's filtered copy on `engine` (`rls._keyed_to_the_filtered_rows`),
    on an engine with a row identity to key it by (`rls._ROW_KEYS`): the first of exactly two MATERIALIZED WITH
    queries leading an UPDATE or DELETE, `rls._FILTERED_ROWS`, and then `rls._FILTERED_KEYS`, whose FROM is that copy
    alone, by its bare name (a table of that name in a schema or catalog is not the copy; a read in its condition is
    held to the policy's derived table like any other)."""
    cte = select.parent if isinstance(select, exp.Select) else None
    with_ = cte.parent if isinstance(cte, exp.CTE) else None
    if (engine or "").lower() not in _ROW_KEYS or not isinstance(with_, exp.With) or with_.args.get("recursive") \
            or not isinstance(with_.parent, (exp.Update, exp.Delete)) or len(with_.expressions) != 2:
        return False
    copy, keys = with_.expressions
    if copy is not cte or copy.alias != _FILTERED_ROWS or keys.alias != _FILTERED_KEYS:
        return False
    if not (copy.args.get("materialized") and keys.args.get("materialized") and isinstance(keys.this, exp.Select)):
        return False
    source = keys.this.args.get("from_") or keys.this.args.get("from")
    return (isinstance(source, exp.From) and isinstance(source.this, exp.Table) and source.this.name == _FILTERED_ROWS
            and not source.this.args.get("db") and not source.this.args.get("catalog")
            and not keys.this.args.get("joins"))


def _conjuncts(node: exp.Expression) -> list[exp.Expression]:
    while isinstance(node, exp.Paren):
        node = node.this
    if isinstance(node, exp.And):
        return _conjuncts(node.this) + _conjuncts(node.expression)
    return [node]


def _a_fence(node: exp.Expression) -> bool:
    """`ROWNUM > 0`, ROWNUM unquoted (quoted it is a column of that name), which the rewrite adds after a row filter
    on an engine whose optimizer must not reach past it."""
    return (isinstance(node, exp.GT) and isinstance(node.this, exp.Column) and node.this.name.upper() == "ROWNUM"
            and isinstance(node.this.this, exp.Identifier) and not node.this.this.args.get("quoted")
            and not node.this.table and isinstance(node.expression, exp.Literal) and not node.expression.is_string
            and node.expression.name == "0")


def _an_offset_fence(node, tokens: list | None) -> bool:
    """`OFFSET 0`, the number zero alone, which the rewrite ends a filtered derived table with on PostgreSQL and
    DuckDB: so in the parse, and so in the text, `tokens` (each token's place and text, in order), where the zero
    follows `OFFSET` and the derived table's closing parenthesis follows the zero. The parse reads `OFFSET 0 ROWS` as
    `OFFSET 0`; the text tells them apart. False without the text."""
    if not (isinstance(node, exp.Offset) and not any(_held(value) for key, value in node.args.items()
                                                     if key != "expression")
            and isinstance(node.expression, exp.Literal) and not node.expression.is_string
            and node.expression.name == "0") or not tokens:
        return False
    place = placed(node.expression)
    at = None if place is None else next((i for i, (where, _) in enumerate(tokens) if where == place), None)
    return (at is not None and 0 < at < len(tokens) - 1 and tokens[at][1] == "0"
            and tokens[at - 1][1].upper() == "OFFSET" and tokens[at + 1][1] == ")")


def _order(pair) -> tuple[str, str]:
    return (pair[0] or "", pair[1] or "")


def _named(table: str | None, column: str | None) -> str:
    if table is None:
        return "`*`"
    return f"`{table}`" if column is None else f"`{table}.{column}`"


# The alias PostgreSQL's printer gives the UNNEST of a list_filter it writes as a subquery: `_t0`, `_t1`, ...
_RENDERED_ALIAS = re.compile(r"_t\d+")
_FILTER_CLAUSES = frozenset({"expressions", "from", "from_", "where"})


def list_filters_read_back(tree: exp.Expression) -> exp.Expression:
    """`tree`, read as PostgreSQL, with each subquery of the shape PostgreSQL's printer writes for a one-parameter
    list_filter, `ARRAY(SELECT x FROM UNNEST(list) AS _tN(x) WHERE body)`, read back as `list_filter(list, x ->
    body)`: the parameter is the name the UNNEST's alias declares, each unqualified reference to it in the body (as
    PostgreSQL reads names) the parameter, every other name in the body a column as before. Innermost first. A
    subquery holding anything else (another clause, column, source or alias, a reference through the alias) stays a
    read through an UNNEST. Changed in place and returned."""
    for node in reversed(list(tree.find_all(exp.Array))):
        found = _list_filter_rendered(node)
        if found is not None:
            listed, param, body = found
            node.replace(exp.ArrayFilter(this=listed, expression=exp.Lambda(this=body, expressions=[param])))
    return tree


def _held(value) -> bool:
    return bool(value) if isinstance(value, (list, bool)) else value is not None


def _list_filter_rendered(node: exp.Array):
    """(list, parameter, body) where `node` is the printer's list_filter subquery, else None."""
    if len(node.expressions) != 1 or not isinstance(node.expressions[0], exp.Select):
        return None
    select = node.expressions[0]
    if any(_held(value) for key, value in select.args.items() if key not in _FILTER_CLAUSES):
        return None
    source = select.args.get("from_") or select.args.get("from")
    unnest = source.this if isinstance(source, exp.From) else None
    where = select.args.get("where")
    if not isinstance(unnest, exp.Unnest) or not isinstance(where, exp.Where) or len(unnest.expressions) != 1:
        return None
    if any(_held(value) for key, value in unnest.args.items() if key not in ("expressions", "alias")):
        return None
    alias = unnest.args.get("alias")
    if not (isinstance(alias, exp.TableAlias) and isinstance(alias.this, exp.Identifier) and not alias.this.quoted
            and _RENDERED_ALIAS.fullmatch(alias.this.name) and len(alias.columns) == 1
            and isinstance(alias.columns[0], exp.Identifier)):
        return None
    param = alias.columns[0]
    declared = resolve_identifier(param, "postgres")
    projected = select.expressions
    if not (len(projected) == 1 and isinstance(projected[0], exp.Column) and _bare(projected[0])
            and resolve_identifier(projected[0].this, "postgres") == declared):
        return None
    aliased = resolve_identifier(alias.this, "postgres")
    body = where.this.copy()
    for column in list(body.find_all(exp.Column)):
        if column.table and resolve_identifier(column.args.get("table"), "postgres") == aliased:
            return None
        if _bare(column) and resolve_identifier(column.this, "postgres") == aliased:
            return None
    for column in list(body.find_all(exp.Column)):
        if not _bare(column) or resolve_identifier(column.this, "postgres") != declared or _shadowed(column, declared):
            continue
        if column is body:
            body = column.this.copy()
        else:
            column.replace(column.this.copy())
    return unnest.expressions[0].copy(), param.copy(), body


def _bare(column: exp.Column) -> bool:
    return isinstance(column.this, exp.Identifier) and not any(
        column.args.get(key) is not None for key in ("table", "db", "catalog"))


def _shadowed(node: exp.Expression, declared: str | None) -> bool:
    """Whether a lambda read back inside the body declares the name again."""
    holder = node.find_ancestor(exp.Lambda)
    while holder is not None:
        if any(isinstance(p, exp.Identifier) and resolve_identifier(p, "postgres") == declared
               for p in holder.expressions):
            return True
        holder = holder.find_ancestor(exp.Lambda)
    return False

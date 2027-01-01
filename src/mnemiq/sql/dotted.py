"""What DuckDB reads a dotted name as.

`a.b.c` is a column of a table written with its catalog or its schema, a field of a column, or a table's whole row:
DuckDB splits it where the sources in reach let it, and the parser by position. Here the flat parts are read against
every source the name can see, and the tree is written by the reading DuckDB makes; a name that can be read two ways is
refused, with the advice to write the column by an alias of its source.

A reading is a split and a source: the parts before the column are its qualifier (none, a name, a schema or a catalog
and a table, all three), the next is the column and the rest are its fields. Each of the three, whether the source goes
by the qualifier, has the column, and holds fields in it where any are left, is answered yes, no or cannot tell. A
reading with no `no` is possible, and one of three `yes` is certain. DuckDB reads the name from the nearest query all of
it can be read in, so the nearest with a possible reading decides: where it has one, and that one is certain, is the
only one in reach, or reads the same column as each further out. What counts less there: a column a table may have that
the policy's schema does not list in full, and an output alias of the SELECT, beside a source that goes by a longer
qualifier, or for an alias by any, and has the column (DuckDB reads the longest that fits, whatever its fields, and a
column before an alias; measured on 1.5). A name is refused too where a source in reach goes by its first part and it is
read by that part as a schema or a catalog, its own table among them (`claim.claim.id`), or by a part after its column.

A name of two parts whose first names a source in reach that may have the second is left to the binding of every
qualified name (`scope.column_tables`), and to its rule for a nearer column of that name (`scope.fields_as_members`)."""
from __future__ import annotations

from typing import NamedTuple

from sqlglot import exp
from sqlglot.errors import OptimizeError

from mnemiq.sql.identifiers import column_index, resolve, resolve_identifier
from mnemiq.sql.qualify import object_key
from mnemiq.sql.reading import is_lambda_parameter
from mnemiq.sql.scope import (_ENGINE_NAMED, _NO_FIELDS, _PLAIN_NAME, _UNTOLD, _alias_columns, _bound_root, _output_names,
                              _projection_name, _schema_lists, _sources_share_a_name, _star_of, _unscoped_ctes,
                              _written_targets, _WriteSources, base_key, base_tables, goes_by, sources_seen)
from mnemiq.sql.verdict import Refusal, RefusalCode

_DUCKDB = "duckdb"


class _Source(NamedTuple):
    """One source a name can see: its FROM entry, the table it reads (None for a derived one), what its names are read
    from, and the name it goes by where that is not the entry's own (`excluded`). A SELECT's output aliases are one too,
    which goes by no qualifier: `aliases`, and no entry."""
    entry: exp.Expression | None
    key: str | None = None
    scope: object = None
    named: str | None = None
    aliases: frozenset[str] = frozenset()


class _Reading(NamedTuple):
    split: int
    key: str | None
    column: str | None
    possible: bool  # False for one whose column is there, but surely holds no fields
    certain: bool
    placed: bool  # the source goes by the qualifier and has the column, its fields aside
    weak: int  # the least split of a placed reading beside which this one does not count; 9 where it always does


def settle(ast: exp.Expression, dialect: str | None, columns) -> set[int] | Refusal:
    """Write each dotted name of `ast` by the one reading DuckDB makes of it, in place, and answer the `id` of each
    column so settled, which no other check splits again; a Refusal where the reading cannot be told, or is a table's
    whole row. `columns` is the schema the deciders bind with (`known_columns`), its `types` and `schemas` among it. On
    every other engine nothing is settled here."""
    if (dialect or "").lower() != _DUCKDB:
        return set()
    names = [(column, *found) for column in ast.find_all(exp.Column)
             if len((found := _flat(column))[1]) > 1 and not is_lambda_parameter(found[1][0])]
    if not names:
        return set()
    root = _bound_root(ast, dialect)
    scoped = root is not None and not _unscoped_ctes(ast, root)
    if (not scoped and ast.find(exp.Select) is not None) or any(
            object_key(table) not in columns for table in [*base_tables(ast, dialect), *_written_targets(ast)]):
        return set()  # refused, whatever its names are: its scopes cannot be read, or the grant holds no such table
    reader = _Reader(ast, {id(scope.expression): scope for scope in root.traverse()} if scoped else {}, columns)
    settled: set[int] = set()
    for column, top, parts, star in names:
        plain = len(parts) == 2 and star is None
        query = top.find_ancestor(exp.Select, exp.SetOperation)
        if query is not None and id(query) not in reader.owners:
            if plain:
                continue
            return _more_than_one(top, parts[0])  # in a query whose sources cannot be told
        try:
            sources = reader.levels(top, query)
            rows = reader.rows(sources, parts, star)
            levels = [reader.readings(level, parts, star, rows) for level in sources]
        except OptimizeError:
            return _sources_share_a_name()
        if plain and any(reading.split == 1 for level in levels for reading in level):
            continue  # a column of a source in reach that its first part names, bound as every such name is
        near = next((at for at, level in enumerate(levels) if any(reading.possible for reading in level)), None)
        if near is None:
            continue  # no source in reach has it: refused where names are bound
        level = [reading for reading in levels[near] if reading.possible]
        read = max(level, key=lambda reading: (reading.placed, reading.split))  # the longest that fits
        beside = [other for other in level if other is not read and not (read.placed and read.split >= other.weak)]
        further = [other for level in levels[near + 1:] for other in level if other.possible]
        # What the binding would read instead: a column of the name that holds no fields, nearer or beside; or a source in
        # reach that the column, or a field before the last, is also the name of, or the table's schema or catalog, where
        # the name begins with it.
        fields = parts[:1] * (read.split > 1) + (parts[read.split:] if star is not None else parts[read.split:-1])
        taken = any(not other.possible and other.split == read.split for level in levels[:near + 1] for other in level)
        named = next((part for part in fields if any(
            reader.goes_by(source, [part]) for level in sources for source in level)), None)
        if beside or taken or named is not None or read.split == len(parts) or not (read.certain or all(
                read.key is not None and other[:3] == read[:3] for other in further)):
            longest = max(reading.split for found in levels for reading in found)
            return _more_than_one(top, named if named is not None else parts[min(longest, len(parts) - 1)])
        if read.split == 2 and (star is not None or len(parts) > 3):
            return Refusal(
                code=RefusalCode.UNKNOWN_COLUMN,
                message=(f"{top.sql(dialect=dialect)!r} reads a field by its table's name with one part before it, which "
                         "is not read here. Give the table an alias and write the field by it (`alias.column.field`)."),
                subject=parts[2].name,
            )
        as_parsed = star is None and read.split == len(column.parts) - 1
        settled.add(id(column if as_parsed else _written(top, parts, read.split, star)))
    return settled


def _more_than_one(top: exp.Expression, shared: exp.Expression) -> Refusal:
    """The refusal of the name at `top`, whose part `shared` may be a column, or the name of something else."""
    return Refusal(
        code=RefusalCode.UNKNOWN_COLUMN,
        message=(f"{top.sql(dialect=_DUCKDB)!r} can be read two ways here, or more: as a column of a table written with "
                 "its schema, as a field of a column, or as a whole row. Give its source an alias that no other source "
                 "and no column has, and write it by that alias (`alias.column`, `alias.column.field`)."),
        subject=shared.name,
    )


def _flat(column: exp.Column) -> tuple[exp.Expression, list[exp.Expression], exp.Expression | None]:
    """The whole dotted name `column` begins: its outermost node, its parts in order, and the star over its fields that
    follows them, if one does."""
    top, parts = column, list(column.parts)
    if isinstance(column.this, exp.Star):
        return top, parts[:-1], column.this
    while isinstance(top.parent, exp.Dot) and top.arg_key == "this" and isinstance(top.parent.expression, exp.Identifier):
        top = top.parent
        parts.append(top.expression)
    after = top.parent.expression if isinstance(top.parent, exp.Dot) and top.arg_key == "this" else None
    return top, parts, after if isinstance(after, exp.Star) else None


def _written(top: exp.Expression, parts: list[exp.Expression], split: int, star) -> exp.Column:
    """`top` replaced by the column at `split`, its qualifier before it and a field access for each part after it; the
    column's node. Renders as the same words."""
    before = dict(zip(("table", "db", "catalog"), (part.copy() for part in reversed(parts[:split])), strict=False))
    column = member = exp.Column(this=parts[split].copy(), **before)
    fields = [*parts[split + 1:], *([star] if isinstance(top, exp.Column) and top.this is star else [])]
    for field in fields:
        member = exp.Dot(this=member, expression=field.copy())
    top.replace(member)
    return column


class _Reader:
    """The sources each name of a statement can see, and what each answers of a name."""

    def __init__(self, ast: exp.Expression, owners: dict, columns) -> None:
        self.ast, self.owners, self.columns = ast, owners, columns
        self._levels: dict[tuple, list[list[_Source]]] = {}
        self._indexes: dict[str, dict] = {}
        self._outputs: dict[int, list | None] = {}

    def levels(self, top: exp.Expression, query: exp.Expression | None) -> list[list[_Source]]:
        """The sources the name at `top`, in `query`, can see, nearest query first, a write's own last: its table, each
        item of its FROM or USING, and in an ON CONFLICT the row inserted too. An INSERT's own query does not see the
        table it writes."""
        writing = isinstance(self.ast, (exp.Insert, exp.Update, exp.Delete)) and not (
            isinstance(self.ast, exp.Insert) and _inside(top, self.ast.expression))
        conflict = writing and top.find_ancestor(exp.OnConflict) is not None
        at = (id(query), writing, conflict)
        if at in self._levels:
            return self._levels[at]
        levels = []
        for scope, entries in sources_seen(self.owners[id(query)], _DUCKDB) if query is not None else ():
            if isinstance(scope.expression, exp.Query):
                selects = scope.expression.expressions if isinstance(scope.expression, exp.Select) else []
                named = frozenset(resolve_identifier(projection.args.get("alias"), _DUCKDB) for projection in selects
                                  if isinstance(projection, exp.Alias))
                levels.append([_Source(entry, base_key(scope, entry, _DUCKDB), source) for _, entry, source in entries]
                              + [_Source(None, aliases=named)])
        if writing:
            sources = [_Source(item, object_key(item) if isinstance(item, exp.Table) else None)
                       for item in _WriteSources(self.ast, _DUCKDB, self.columns).items]
            levels.append(sources + [source._replace(named="excluded") for source in sources if conflict])
        self._levels[at] = levels
        return levels

    def rows(self, levels: list[list[_Source]], parts: list[exp.Expression], star) -> bool:
        """Whether the name may be a table's whole row, by the table's name with the schema before it: of two parts only
        where the first names no source in reach."""
        return star is None and len(parts) < 4 and (len(parts) > 2 or not any(
            self.goes_by(source, parts[:1]) for level in levels for source in level))

    def readings(self, level: list[_Source], parts: list[exp.Expression], star, rows: bool) -> list[_Reading]:
        """Each reading of the name by a source of `level` that goes by its qualifier and has its column, or may; a
        table's whole row among them where `rows`."""
        found = []
        for source in level:
            for split in range(min(4, len(parts))):
                goes = self.goes_by(source, parts[:split])
                has = goes if goes is False else self._has(source, parts[split])
                if has is False:
                    continue
                fields = star is not None or split + 1 < len(parts)
                holds = self._holds_fields(source, parts[split]) if fields else True
                weak = 0 if source.entry is None else split + 1 if has is None and source.key is not None else 9
                found.append(_Reading(split, source.key, resolve_identifier(parts[split], _DUCKDB), holds is not False,
                                      None not in (goes, has, holds), None not in (goes, has), weak))
            if rows and source.key is not None and self.goes_by(source, parts) is not False:
                found.append(_Reading(len(parts), source.key, None, True, False, False, 9))
        return found

    def goes_by(self, source: _Source, qualifier: list[exp.Expression]) -> bool | None:
        if source.entry is None:
            return not qualifier
        if source.named is not None and qualifier:
            return len(qualifier) == 1 and resolve_identifier(qualifier[0], _DUCKDB) == source.named
        return goes_by(source.entry, qualifier, _DUCKDB, self.columns, base=source.key is not None)

    def _has(self, source: _Source, name: exp.Expression) -> bool | None:
        """Whether the source has a column of the name. A table lists its columns in full only where the policy's schema
        does (`KnownColumns.complete`): one the grant alone lists may have any other."""
        wanted = resolve_identifier(name, _DUCKDB)
        if source.entry is None:
            return wanted in source.aliases
        if source.key is not None:
            if source.key not in self._indexes:
                self._indexes[source.key] = column_index(self.columns.get(source.key) or (), _DUCKDB)
            if _schema_lists(self.columns, source.key, exp.Column(this=name.copy()), _DUCKDB, self._indexes[source.key]):
                return True
            return False if source.key in self.columns.complete else None
        names = self._names(source)
        if names is not None and wanted in names:
            return True
        told = names is not None and _UNTOLD not in names and (_ENGINE_NAMED not in names or _PLAIN_NAME.fullmatch(wanted))
        return False if told else None

    def _names(self, source: _Source) -> list | None:
        """The names a derived source's columns have, None where they cannot be told: a write's own derived source's are
        read off its projections."""
        if id(source.entry) not in self._outputs:
            names, query = None, source.entry.this if isinstance(source.entry, exp.Subquery) else None
            if source.scope is not None:
                names = None if isinstance(source.scope, exp.Expression) \
                    else _output_names(source.scope, self.columns, _DUCKDB, frozenset())
            elif isinstance(query, exp.Query) and all(_star_of(projection) is None for projection in query.selects):
                names = [_projection_name(projection, _DUCKDB) for projection in query.selects]
                names += [resolve_identifier(part, _DUCKDB) for part in _alias_columns(source.entry)]
            self._outputs[id(source.entry)] = names
        return self._outputs[id(source.entry)]

    def _holds_fields(self, source: _Source, name: exp.Expression) -> bool | None:
        """Whether the source's column of the name holds fields a dotted name reads, by its declared type: a list, a
        number or a text holds none (measured on DuckDB 1.5); a column with no type on record, a derived source's among
        them, cannot be told."""
        wanted = resolve_identifier(name, _DUCKDB)
        declared = next((kind for column, kind in (self.columns.types.get(source.key) or {}).items()
                         if resolve(column, quoted=True, dialect=_DUCKDB) == wanted), None)
        if not declared:
            return None
        return not declared.rstrip().endswith("]") and _NO_FIELDS.match(declared) is None


def _inside(node: exp.Expression | None, top: exp.Expression | None) -> bool:
    while node is not None and node is not top:
        node = node.parent
    return node is not None

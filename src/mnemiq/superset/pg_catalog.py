"""The catalogue of a Postgres database behind Superset: its tables, columns, foreign keys, views, functions, virtual
columns, and the operators, casts, domain checks, types and operator families it runs that are not trusted, and how it
folds an unquoted name, read from `pg_catalog` through statements Superset runs. The function inventory's statements are
the direct adapter's too, in the schema Superset sets the search path to (`mnemiq.adapters.pg_functions`).

Superset refuses, on a Postgres database, a statement that reads `information_schema` or calls `current_schema()` or
`current_setting()` (`DISALLOWED_SQL_TABLES` and `DISALLOWED_SQL_FUNCTIONS` in `superset/config.py`). So every answer
here comes from `pg_catalog`, and the schema is written into each statement as a string literal and compared with the
schema's name as Postgres stores it, case and all, as Superset's own search path names it (`get_prequeries` in
`superset/db_engine_specs/postgres.py` quotes it).

Each statement is read a page at a time, because Superset's MCP service cuts a response past the size it allows, or
sends an error in its place, and `execute_sql` carries each row twice, so a few hundred catalogue rows can reach that
size. A page cut or refused as too large is asked for again at half the size, down to a single row; a row too large on
its own raises. A statement that fails raises too, whatever the page: a catalogue that could not be read is never
answered as an empty one.

Each page after the first continues from the last row read, by the values of the key the statement is ordered by,
rather than from an offset. Every page is a statement of its own, run afresh, so the catalogue can change between two
of them: a row dropped ahead of the last one read would make an offset skip a row still there, and a row added there
would make it repeat one. Continuing from the last row, neither happens.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from mnemiq.adapters.pg import NAME_FOLD_COLUMN, NAME_FOLD_SQL, folds_ascii_only
from mnemiq.adapters.pg_functions import (
    CONFIGURED_SCHEMA, RELEASE_COLUMNS_MISSING, function_statements, holds_the_bootstrap_superusers_privileges)
from mnemiq.adapters.pg_keys import (
    DECLARED_KEYS, EQ, GT, SCHEMA_PLACEHOLDER, CatalogueStatement, pg_catalog_operator, quoted)
from mnemiq.superset.payload import ResultAsSent, ResultCut, SupersetQueryFailed

# The rows asked for in a statement's first page.
PAGE_ROWS = 500

# The relations Postgres's own `information_schema.tables` lists: tables, partitioned tables, views and foreign tables.
# Every function, operator and type each statement here names is `pg_catalog`'s, named so (`mnemiq.adapters.pg_keys`).
_LISTED = "(" + " OR ".join(f"c.relkind {EQ} '{kind}'" for kind in "rpvf") + ")"
_IN_SCHEMA = (f"FROM pg_catalog.pg_class AS c JOIN pg_catalog.pg_namespace AS n ON n.oid {EQ} c.relnamespace "
              f"WHERE n.nspname {EQ} {SCHEMA_PLACEHOLDER}")


# Each catalogue method's statement.
CATALOGUE_SQL: dict[str, CatalogueStatement] = {
    "tables": CatalogueStatement(f"SELECT c.relname AS table_name {_IN_SCHEMA} AND {_LISTED}", ("c.relname",), (0,)),
    # A column's number is unique in its table, and is the order its columns come in.
    "columns": CatalogueStatement(
        "SELECT c.relname AS table_name, a.attname AS column_name, "
        "pg_catalog.format_type(a.atttypid, a.atttypmod) AS data_type, a.attnum AS column_number "
        f"FROM pg_catalog.pg_attribute AS a JOIN pg_catalog.pg_class AS c ON c.oid {EQ} a.attrelid "
        f"JOIN pg_catalog.pg_namespace AS n ON n.oid {EQ} c.relnamespace "
        f"WHERE n.nspname {EQ} {SCHEMA_PLACEHOLDER} AND {_LISTED} AND a.attnum {GT} 0 AND NOT a.attisdropped",
        ("c.relname", "a.attnum"), (0, 3)),
    # The declared keys, read by the statement the direct Postgres adapter runs too (`mnemiq.adapters.pg_keys`).
    "foreign_keys": DECLARED_KEYS,
    "views": CatalogueStatement(
        f"SELECT c.relname AS view_name, pg_catalog.pg_get_viewdef(c.oid, true) AS definition {_IN_SCHEMA} "
        f"AND c.relkind {EQ} 'v'",
        ("c.relname",), (0,)),
    # The function inventory, the code no call names that is not trusted included, read as the direct adapter
    # reads it, but in the configured schema: an unqualified name reaches it alone, beside `pg_catalog`, and a
    # statement's tables are read in it. Superset refuses a statement reading `pg_roles`, so a superuser is a role
    # holding the bootstrap superuser's privileges, a role a superuser made a member of it inheriting them included.
    **function_statements(reached=CONFIGURED_SCHEMA, read=CONFIGURED_SCHEMA,
                          superuser=holds_the_bootstrap_superusers_privileges),
    # The catalogue columns PostgreSQL 14 added that the server lacks: Superset refuses a statement asking the server's
    # release itself (`current_setting`, `version`, `pg_settings`).
    "unsupported_release": RELEASE_COLUMNS_MISSING,
}

# The dialect of a view's definition: Postgres's own SQL, as `pg_get_viewdef` writes it.
VIEW_DIALECT = "postgres"

# The characters a value a page continues from is never written with as itself, each written as `chr(<code>)` instead:
# a backslash, which escapes the character after it in a literal where a server has `standard_conforming_strings` off
# (see `schema_literal` in `mnemiq.adapters.pg_keys`), and an opening brace, which starts each of the template markers
# Superset reads, `{{`, `{%` and `{#`.
_BY_CODE = re.compile(r"([\\{])")
# `pg_catalog`'s text concatenation, which joins the parts `_text` writes.
_CONCATENATED = pg_catalog_operator("||")


class PostgresCatalogue:
    """The catalogue of `schema` in the Postgres database `rows` reads, in the shapes and order `SourceAdapter` gives
    them. `rows` runs one statement and returns its rows as the database has them now, never from a cache, raising
    `ResultCut` when the answer was too large to arrive whole; `as_sent` runs one the same way and returns its result as
    Superset sent it (`payload.read_execute_as_sent`), for the one read held to its values as sent."""

    def __init__(self, rows: Callable[[str], list[tuple]], schema: str, *,
                 as_sent: Callable[[str], ResultAsSent] | None = None) -> None:
        self._rows = rows
        self._schema = schema
        self._as_sent = as_sent

    def statement(self, method: str, after: tuple | None = None) -> str:
        """`method`'s statement as it is sent, before its page size: the configured schema in place as a literal, then,
        for a page after the first, only the rows after `after`, the values of the ordering key in the last row read;
        and in the order of that key.

        The rows after are those whose key, compared as a row where it has more than one expression, is greater than
        `after`: Postgres compares a row column by column, each by the same comparison its ORDER BY sorts with, so the
        two agree on which rows come after. `pg_catalog`'s `>`, named so, as every operator here is. The schema goes in
        first, so a value holding the placeholder stays as it is."""
        statement = CATALOGUE_SQL[method]
        sql = statement.in_schema(self._schema)
        if after is not None:
            sql += f" AND {_row(statement.key)} {GT} {_row(tuple(_key_value(value) for value in after))}"
        return f"{sql} ORDER BY {', '.join(statement.key)}"

    def tables(self) -> list[str]:
        return [table for (table,) in self._read("tables")]

    def columns(self) -> list[tuple[str, str, str]]:
        return [(table, column, data_type) for table, column, data_type, _ in self._read("columns")]

    def foreign_keys(self) -> list[tuple[str, str, str, str, str]]:
        return [(from_table, from_column, to_table, to_column, constraint)
                for from_table, from_column, to_table, to_column, constraint, _ in self._read("foreign_keys")]

    def views(self) -> list[tuple[str, str, str]]:
        return [(view, definition, VIEW_DIALECT) for view, definition in self._read("views")]

    def unsupported_release(self) -> str | None:
        """None where the database's catalogue holds the columns PostgreSQL 14 added that the inventory reads, as on
        every release from 14 on; else the release in words, naming the columns it lacks."""
        missing = [column for (column,) in self._read("unsupported_release")]
        return f"a PostgreSQL release older than 14 (it has no {' or '.join(missing)})" if missing else None

    def user_functions(self) -> list[str]:
        return [name for (name,) in self._read("user_functions")]

    def builtin_functions(self) -> list[str]:
        return [name for (name,) in self._read("builtin_functions")]

    def reachable_user_functions(self) -> list[str]:
        return [name for (name,) in self._read("reachable_user_functions")]

    def virtual_columns(self) -> list[tuple[str, str, str]]:
        return [(table, column, expression) for table, column, expression, _ in self._read("virtual_columns")]

    def unnamed_user_code(self) -> list[str]:
        return [description for description, _, _ in self._read("unnamed_user_code")]

    def folds_names_ascii_only(self) -> bool:
        """Whether the database folds only the ASCII letters of an unquoted name: its encoding's widest character takes
        more than one byte (`adapters.pg.NAME_FOLD_SQL`, one row, read whole). Read from `as_sent`, the result as
        Superset sent it, before a column's declared type converts a value (an `int64` column's 4.5 would read as 4):
        the one column the statement names, in one row holding it alone, the count of rows Superset reports for every
        result (`row_count`) saying one, and a whole number as sent (`adapters.pg.folds_ascii_only`). Raises
        `SupersetQueryFailed` for any other answer, which says nothing about the fold, and where there is no `as_sent`
        to read."""
        if self._as_sent is None:
            raise SupersetQueryFailed("the catalogue has no answer as Superset sent it to read the encoding's width "
                                      "from")
        sent = self._as_sent(NAME_FOLD_SQL)
        columns, rows = sent.columns, sent.rows
        if ([column.get("name") if isinstance(column, dict) else None for column in columns] != [NAME_FOLD_COLUMN]
                or len(rows) != 1 or not isinstance(rows[0], dict) or list(rows[0]) != [NAME_FOLD_COLUMN]
                or type(sent.row_count) is not int or sent.row_count != len(rows)):
            raise SupersetQueryFailed("the server's encoding width came back in another shape than one row holding "
                                      f"one value named {NAME_FOLD_COLUMN}")
        try:
            return folds_ascii_only([(rows[0][NAME_FOLD_COLUMN],)])
        except ValueError as exc:
            raise SupersetQueryFailed(str(exc)) from exc

    def _read(self, method: str) -> list[tuple]:
        """Every row of `method`'s statement, a page at a time, until a page holds fewer rows than it asked for.

        Each page after the first continues from the last row read, whatever its size, so a row is neither skipped nor
        repeated, even where the catalogue changed between pages. A cut page is asked for again from the same row with
        half as many rows, and the read goes on at that size until as many rows as the cut page asked for have been
        read; then it goes back to that page's size, through each level of halving in turn, so one wide row does not
        make every later page small. A single row that is still cut raises `ResultCut`."""
        key_columns = CATALOGUE_SQL[method].key_columns
        rows: list[tuple] = []
        size = PAGE_ROWS
        # For each page that was cut and not yet read through, innermost last: its size, and how many rows will have
        # been read once its rows have.
        windows: list[tuple[int, int]] = []
        while True:
            after = tuple(rows[-1][column] for column in key_columns) if rows else None
            try:
                page = self._rows(f"{self.statement(method, after)} LIMIT {size}")
            except ResultCut:
                if size == 1:
                    raise
                windows.append((size, len(rows) + size))
                size //= 2
                continue
            rows.extend(page)
            if len(page) < size:
                return rows
            while windows and len(rows) >= windows[-1][1]:
                size, _ = windows.pop()


def _row(items: tuple[str, ...]) -> str:
    """`items` as one SQL value: the item itself when there is one, else a row of them."""
    return items[0] if len(items) == 1 else f"({', '.join(items)})"


def _key_value(value) -> str:
    """One value of the ordering key in the last row read, as SQL: an integer as itself, and text as `_text` writes it.
    Any other value raises, since the next page could not be asked for after it, and a read that stopped there would
    answer with part of the catalogue as all of it."""
    if type(value) is int:  # `type`, since a bool is an int too
        return str(value)
    if isinstance(value, str):
        return _text(value)
    raise SupersetQueryFailed(f"a catalogue row's ordering value is a {type(value).__name__}, not text or an integer, "
                              "so the rows after it cannot be asked for")


def _text(text: str) -> str:
    """`text` as a Postgres string expression that holds neither a backslash nor an opening brace: each of those as
    `pg_catalog.chr(<code>)`, each run of text between them as a literal, its quotes doubled, joined by `pg_catalog`'s
    `||` in parentheses. A name in the catalogue can hold either, which a literal cannot carry here (`_BY_CODE`)."""
    parts = [f"pg_catalog.chr({ord(part)})" if _BY_CODE.fullmatch(part) else quoted(part)
             for part in _BY_CODE.split(text) if part]
    if len(parts) <= 1:
        return parts[0] if parts else "''"
    return "(" + f" {_CONCATENATED} ".join(parts) + ")"

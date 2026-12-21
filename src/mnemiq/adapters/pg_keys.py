"""The one statement that reads a Postgres schema's declared foreign keys, and the type and rendering it shares with the
other statements that read a Postgres catalogue.

Both ways mnemiq reads a Postgres source run it: the direct adapter, whole, through DuckDB's `postgres_query`
(`DuckDBAdapter.foreign_keys`), and the Superset catalogue, a page at a time, through Superset's `execute_sql`
(`mnemiq.superset.pg_catalog`). It reads `pg_catalog`, not `information_schema`: Superset refuses a statement on a
Postgres database that reads `information_schema`, and `information_schema.constraint_column_usage` carries no position
in the key, so a composite key's columns could only be paired with every target column rather than each with its own.

Every statement mnemiq sends to read a Postgres catalogue names each function, operator and type it uses with its
schema, `pg_catalog` (`pg_catalog_operator`), so that none is resolved on the session's search path, where a role could
put an exact match of its own: measured on PostgreSQL 16, an ordinary role's `public.generate_subscripts(smallint[],
integer)` answering no row took this statement's `generate_subscripts(con.conkey, 1)` from `pg_catalog`'s
`generate_subscripts(anyarray, integer)`, and both ways of reading keys then found none. Left as written: what
PostgreSQL resolves through an operator class (`ORDER BY`, `DISTINCT`), which only a superuser makes; array
subscripts; and `AND`, `OR`, `NOT`, `IS`, `EXISTS` and keyword types (`bigint`, `integer`), which no search path
resolves.

And each comparison there, and each call of a builtin taking types of its own, gives that builtin its own argument
types, so it is an exact match: a value of another type is cast to the builtin's where pg_cast holds that cast
(`oid_constant`, `CAST(p.proname AS pg_catalog.text)`), a literal standing where the builtin takes no text is cast too
(`CAST(NULL AS integer)`), and an oid is written as text by its type's own output function
(`pg_catalog.textin(pg_catalog.oidout(...))`), pg_cast holding no cast from oid to text for a CAST to run but one a
superuser makes. PostgreSQL resolves `OPERATOR(pg_catalog.>=)` among `pg_catalog`'s operators an exact match of the
argument types first, and a superuser can add one there: measured on PostgreSQL 16, a superuser's `pg_catalog.>= (oid,
integer)` answering false took `p.oid >= 16384` from the builtin's `>= (oid, oid)`, and the inventory then listed
nothing made after `initdb`.

Nothing here imports `mnemiq.superset`, so the direct path reads keys without it.
"""

from __future__ import annotations

from typing import NamedTuple

# Where the configured schema goes in a statement, as a string literal.
SCHEMA_PLACEHOLDER = ":schema"


def pg_catalog_operator(symbol: str) -> str:
    """`pg_catalog`'s operator `symbol`, as a statement names it so that no search path resolves it."""
    return f"OPERATOR(pg_catalog.{symbol})"


EQ, NE, GT = pg_catalog_operator("="), pg_catalog_operator("<>"), pg_catalog_operator(">")


def oid_constant(value: int) -> str:
    """The oid `value`, as a statement compares a catalogue's oid column with it: of type oid, so the comparison is an
    exact match of `pg_catalog`'s operator over two oids. An integer literal is of type integer, and no builtin compares
    an oid with an integer."""
    return f"CAST({value} AS pg_catalog.oid)"


class CatalogueStatement(NamedTuple):
    """A catalogue method's statement. `select` is the statement before its order and its page, with the configured
    schema as `SCHEMA_PLACEHOLDER` and a WHERE clause that only ANDs its conditions together, so one more can follow.
    `key` is the expressions its rows are ordered by, which no two of its rows share, so that a page can continue from
    the last row read; `key_columns` is where each of their values is in a row. A value of the key that the method does
    not return is selected after the columns it does."""

    select: str
    key: tuple[str, ...]
    key_columns: tuple[int, ...]

    def in_schema(self, schema: str) -> str:
        """`select` with `schema` in place of the placeholder, as `schema_literal` writes it."""
        return self.select.replace(SCHEMA_PLACEHOLDER, schema_literal(schema))

    def whole(self, schema: str) -> str:
        """The statement that reads every row at once: in `schema`, and in the order of its key."""
        return f"{self.in_schema(schema)} ORDER BY {', '.join(self.key)}"


# One row for each column pair of each constraint, the pairs in the constraint's own order: `conkey` and `confkey`
# read at each position `generate_subscripts` gives. Not `unnest(conkey, confkey) WITH ORDINALITY AS k(...)`:
# Superset runs a statement as its SQL parser writes it back, and that drops the ordinality column's name from such
# an alias in a join, so the statement would fail. Only a key whose referenced table is in the configured schema
# too is read: a table here is named by its name alone, so a key to another schema's table would attach to one of
# the same name here. And only the key as declared (`conparentid = 0`): under it Postgres keeps a row of its own
# for each partition of a partitioned table the key is on or (from Postgres 12) references, each naming that
# partition in place of the table. The order is a key: a table's name is unique in its schema, a declared key's
# name on its table, and a position in its key.
DECLARED_KEYS = CatalogueStatement(
    "SELECT src.relname AS from_table, src_col.attname AS from_column, dst.relname AS to_table, "
    "dst_col.attname AS to_column, con.conname AS constraint_name, k.key_position AS key_position "
    "FROM pg_catalog.pg_constraint AS con "
    f"JOIN pg_catalog.pg_class AS src ON src.oid {EQ} con.conrelid "
    f"JOIN pg_catalog.pg_namespace AS n ON n.oid {EQ} src.relnamespace "
    f"JOIN pg_catalog.pg_class AS dst ON dst.oid {EQ} con.confrelid "
    "CROSS JOIN LATERAL pg_catalog.generate_subscripts(con.conkey, 1) AS k(key_position) "
    f"JOIN pg_catalog.pg_attribute AS src_col ON src_col.attrelid {EQ} con.conrelid "
    f"AND src_col.attnum {EQ} con.conkey[k.key_position] "
    f"JOIN pg_catalog.pg_attribute AS dst_col ON dst_col.attrelid {EQ} con.confrelid "
    f"AND dst_col.attnum {EQ} con.confkey[k.key_position] "
    f"WHERE con.contype {EQ} 'f' AND n.nspname {EQ} {SCHEMA_PLACEHOLDER} AND dst.relnamespace {EQ} src.relnamespace "
    f"AND con.conparentid {EQ} {oid_constant(0)}",
    ("src.relname", "k.key_position", "con.conname"), (0, 5, 4))


def quoted(text: str) -> str:
    """`text` as a Postgres string literal, each `'` in it doubled: the literal's whole escape, on every server.

    A backslash is refused, whoever calls. Where a server has `standard_conforming_strings` off, a backslash in a
    literal escapes the character after it, so a doubled quote would not be the whole escape there; and the escape
    string that reads the same either way, `E'...'`, does not survive Superset, which runs a statement as its SQL parser
    writes it back, and that writes the escape string's doubled backslashes as single ones. A caller with text that can
    hold one writes it otherwise, as the Superset catalogue's `_text` writes it as `pg_catalog.chr(92)`."""
    if "\\" in text:
        raise ValueError("a backslash cannot be written in a Postgres string literal here: a server with "
                         "standard_conforming_strings off reads it as an escape")
    return "'" + text.replace("'", "''") + "'"


def schema_literal(text: str) -> str:
    """`text`, a schema or table name, as a Postgres string literal: as `quoted` writes it, refusing a backslash."""
    return quoted(text)

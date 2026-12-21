"""How a statement mnemiq writes itself spells a name it did not write: a table, column or schema a source's catalogue
reported, or one a configuration gave.

Enrichment, value harvesting and the code binder read a source by statements they build from the names its catalogue
lists, and send them past the deciders, which only see statements a caller or a model wrote. So such a name must reach
the source as the one name it is, whatever characters it holds: a double quote, a semicolon, a comment marker, a line
break. `identifier` is the one way to write it, for every dialect an adapter executes.

Each of them takes a name inside double quotes, with a double quote in the name written twice: DuckDB, PostgreSQL,
SQLite, Oracle, and MySQL with `ANSI_QUOTES` on, which the eval-only MySQL source requires. The quoted form is also the
one these statements always used, so a name holding no double quote is written exactly as before.

A name a dialect cannot hold is refused (`UnwritableName`) rather than written: one holding NUL, which none of them
stores; an empty name everywhere but SQLite, which holds and reads one (DuckDB and PostgreSQL refuse a zero-length
quoted name, measured); and on Oracle one holding a double quote, which Oracle neither stores nor reads doubled inside
a quoted name. A refusal raises where the statement would be built, before anything is sent. Refusing a name a
catalogue reported costs only what the name belongs to: a column is recorded as failed and its table kept, a table is
left out of the model with its profile recorded as failed, and a join check, grounding pair, value harvest or probe
built from the name is not made.
"""

from __future__ import annotations

__all__ = ["DIALECTS", "UnwritableName", "identifier", "named"]

# The dialects whose quoted identifier is a name in double quotes with each double quote in it doubled.
DIALECTS = frozenset({"duckdb", "postgres", "sqlite", "oracle", "mysql"})


class UnwritableName(ValueError):
    """A name that `identifier` will not write in a dialect: one the dialect cannot hold, or a dialect it has no way
    of writing a name for. Nothing is sent."""


def identifier(name: str, dialect: str) -> str:
    """`name` as a quoted identifier of `dialect`, read by that dialect as this one name and nothing more: inside
    double quotes, each double quote in it doubled. Raises `UnwritableName` for a name `dialect` cannot hold (holding
    NUL, empty but on SQLite, or on Oracle holding a double quote) and for a dialect not in `DIALECTS`."""
    if dialect not in DIALECTS:
        raise UnwritableName(f"mnemiq has no way to write a name in the {dialect!r} dialect")
    if not isinstance(name, str) or (not name and dialect != "sqlite"):
        raise UnwritableName(f"an empty name cannot be written as an identifier in {dialect}: {name!r}")
    if "\x00" in name:
        raise UnwritableName(f"a name holding NUL cannot be written as an identifier: {name!r}")
    if dialect == "oracle" and '"' in name:
        raise UnwritableName(f"Oracle cannot hold a name with a double quote in it: {name!r}")
    return '"' + name.replace('"', '""') + '"'


def named(adapter, name: str) -> str:
    """`name`, a table or column a source's catalogue reported, as an identifier of the dialect `adapter` executes (its
    `dialect`; DuckDB's where it declares none, as enrichment reads it): written by `identifier`, so it raises
    `UnwritableName` for a name that dialect cannot hold, before anything is sent."""
    return identifier(name, getattr(adapter, "dialect", "duckdb"))

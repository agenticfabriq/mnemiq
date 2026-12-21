"""One small source written twice: once under plain names, once with every table and column named with characters a
statement could misread -- a double quote, a semicolon, a comment marker, a line break, a character past ASCII. The
tests that a catalogue name is written as a name (`test_a_catalogue_name_is_written_as_a_name*.py`) enrich both and
hold the second to what the first gave, name for name.

The data is the same in both, and each name keeps what enrichment reads off a name -- a key's `_id` ending and the table
its stem names, a label's `label` or `name`, a scheme's word -- so any difference between the two is a statement that
did not read the name it was given; and a statement the source refuses fails the reading outright (`Source.refused`),
even where a fallback would have recovered the same facts. Every statement enrichment and value harvesting build from a
name is reached: the counts, the column-by-column fallback (`Source` refuses the batched count of one table), the row
count of a table whose columns cannot be aggregated and of a key that cannot be (`Source` declares BLOB and BYTEA so),
the top values, the partition counts (a flag and a nullable end date), the join checks, both groundings, the code
binder's probe and the value harvest.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Iterable

COUNTRIES = ("US", "GB", "FR", "DE", "IT", "ES", "PT", "NL", "BE", "LU", "IE", "DK", "SE", "NO", "FI", "IS", "PL", "CZ",
             "SK", "HU", "AT", "CH", "GR", "TR", "CY", "MT", "SI", "HR", "RO", "BG")
STATUS = {"A": "Active", "B": "Blocked", "C": "Closed"}
COLOURS = ("Red", "Green", "Blue", "Black", "White")

# Each table's columns, by logical name, with a kind the DDL turns into each engine's type.
SCHEMA: dict[str, list[tuple[str, str]]] = {
    "colour": [("colour_id", "int"), ("colour_name", "text")],
    "item": [("item_id", "int"), ("colour_id", "int"), ("status", "text"), ("status_label", "text"),
             ("is_current", "int"), ("valid_to", "date"), ("account", "int"), ("country", "text"), ("note", "text")],
    "doc": [("doc_id", "blob"), ("body", "blob")],
    "doc_link": [("link_id", "int"), ("doc_id", "blob")],
    "fallback": [("fragile", "int"), ("qty", "int"), ("remark", "text")],
}

PLAIN_TABLES = {t: t for t in SCHEMA}
PLAIN_COLUMNS = {c: c for cols in SCHEMA.values() for c, _ in cols}

# The same names, each holding what a statement could misread. A key keeps its `_id` and the table its stem names; a
# label keeps `label` or `_name`; the country column keeps its word; no name gains a word enrichment reads.
HOSTILE_TABLES = {
    "colour": 'co"lour; --x',
    "item": 'it"em /*;*/\nrows',
    "doc": 'dö"c',
    "doc_link": 'dö"c;link--',
    "fallback": 'fall"back;',
}
HOSTILE_COLUMNS = {
    "colour_id": 'co"lour; --x_id',
    "colour_name": 'col"our;--_name',
    "item_id": 'ït"em_id',
    "status": 'sta"tus;--',
    "status_label": 'sta"tus /*label*/',
    "is_current": 'is"cur\nrent',
    "valid_to": 'valid";to',
    "account": 'acc"ount',
    "country": 'country"; --',
    "note": 'ü\nnote*/',
    "doc_id": 'dö"c_id',
    "body": 'bo"dy',
    "link_id": 'li"nk_id',
    # No double quote here: `Source` finds this name in a statement as written before and after the quoting change.
    "fragile": "fragile;--/*",
    "qty": 'qty"x',
    "remark": 'rem"ark\n',
}

# Oracle holds no double quote in a name: the same names with each one taken out, the rest of what they hold kept.
ORACLE_TABLES = {t: name.replace('"', "") for t, name in HOSTILE_TABLES.items()}
ORACLE_COLUMNS = {c: name.replace('"', "") for c, name in HOSTILE_COLUMNS.items()}

TYPES = {
    "duckdb": {"int": "INTEGER", "text": "VARCHAR", "date": "DATE", "blob": "BLOB"},
    "sqlite": {"int": "INTEGER", "text": "TEXT", "date": "DATE", "blob": "BLOB"},
    "postgres": {"int": "integer", "text": "text", "date": "date", "blob": "bytea"},
}


def quoted(name: str) -> str:
    """The test's own spelling of a name in DDL, independent of the code under test."""
    return '"' + name.replace('"', '""') + '"'


def rows() -> dict[str, list[tuple]]:
    """Each table's rows, by logical name, in its columns' order."""
    item = []
    for i in range(1, 61):
        status = "ABC"[i % 3]
        current = i <= 30
        item.append((i, i % 5 + 1, status, STATUS[status], 1 if current else 0,
                     None if current else dt.date(2020, 1, 1) + dt.timedelta(days=i),
                     i if current else i - 30, COUNTRIES[i % 30], f"n{i % 7}"))
    return {
        "colour": [(i + 1, name) for i, name in enumerate(COLOURS)],
        "item": item,
        "doc": [(bytes([1]), b"a"), (bytes([2]), b"b"), (bytes([3]), b"c")],
        "doc_link": [(1, bytes([1])), (2, bytes([1])), (3, bytes([2])), (4, bytes([3]))],
        "fallback": [(i, i % 3, f"x{i % 2}") for i in range(1, 11)],
    }


def ddl(dialect: str, tables: dict[str, str], columns: dict[str, str], *, keys: bool = False,
        schema: str | None = None) -> list[str]:
    """The CREATE TABLE statements for the source under `tables` and `columns`, in `dialect`'s types. With `keys`, the
    colour table's id is its primary key and the item table declares its foreign key to it."""
    where = f"{quoted(schema)}." if schema else ""
    out = []
    for table, cols in SCHEMA.items():
        parts = []
        for col, kind in cols:
            part = f"{quoted(columns[col])} {TYPES[dialect][kind]}"
            if keys and table == "colour" and col == "colour_id":
                part += " PRIMARY KEY"
            if keys and table == "item" and col == "colour_id":
                part += f" REFERENCES {where}{quoted(tables['colour'])} ({quoted(columns['colour_id'])})"
            parts.append(part)
        out.append(f"CREATE TABLE {where}{quoted(tables[table])} ({', '.join(parts)})")
    return out


def inserts(tables: dict[str, str], columns: dict[str, str], marker: str = "?",
            schema: str | None = None, *, dates_as_text: bool = False) -> Iterable[tuple[str, list[tuple]]]:
    """(statement, rows) for each table, its values given as parameters written `marker`; with `dates_as_text`, a date
    as its ISO text, which is how SQLite stores one."""
    where = f"{quoted(schema)}." if schema else ""
    for table, data in rows().items():
        names = ", ".join(quoted(columns[c]) for c, _ in SCHEMA[table])
        places = ", ".join(marker for _ in SCHEMA[table])
        if dates_as_text:
            data = [tuple(v.isoformat() if isinstance(v, dt.date) else v for v in row) for row in data]
        yield f"INSERT INTO {where}{quoted(tables[table])} ({names}) VALUES ({places})", data


def records():
    """A code scheme the country column's values draw from, named so the binder reads the column as naming it."""
    from mnemiq.ontology.records import Concept, ConceptScheme, OntologyRecords

    scheme = ConceptScheme(id="country", label="Country", concepts=[
        Concept(id=f"country:{code}", notation=code, pref_label=f"Country {code}") for code in COUNTRIES])
    return OntologyRecords(version="v1", schemes=[scheme])


class Source:
    """`inner` as enrichment reads it here: declaring BLOB and BYTEA columns unaggregatable, as an adapter may
    (`profiling._unaggregatable`), and refusing the fallback table's batched count, so profiling counts that table
    column by column. Everything else is `inner`'s. Each statement `inner` itself refuses is kept in `refused`, with
    its error: profiling's column-by-column fallback, and a caller that tolerates a failure, would otherwise hide a
    statement a name broke. The refusal above is this class's own, raised before anything is sent, and is not kept."""

    unaggregatable_types = frozenset({"BLOB", "BYTEA"})

    def __init__(self, inner, fragile: str) -> None:
        self._inner = inner
        self._fragile = fragile
        self.refused: list[tuple[str, str]] = []

    def __getattr__(self, name: str):
        return getattr(self._inner, name)

    def execute(self, sql: str, timeout_s: float | None = None) -> list[tuple]:
        if self._fragile in sql and sql.count("(DISTINCT ") > 1:
            raise RuntimeError("the fallback table's batched count is refused here")
        try:
            return self._inner.execute(sql) if timeout_s is None else self._inner.execute(sql, timeout_s)
        except Exception as exc:
            self.refused.append((sql, str(exc)))
            raise


def enrich(adapter, columns: dict[str, str], source_id: str = "names"):
    """The snapshot and the harvested values of `adapter`'s source, read by mnemiq's own entry points: the structural
    pass, code grounding with the scheme of `records` (the binder, correlated and lookup), and the value harvest; none
    of the statements they send refused by the source (`Source.refused`)."""
    from mnemiq.enrichment.grounding import ground_codes
    from mnemiq.enrichment.pipeline import enrich_structural
    from mnemiq.semantic.values import harvest_values

    source = Source(adapter, columns["fragile"])
    snapshot = enrich_structural(source, source_id)
    snapshot = ground_codes(source, snapshot, dictionary=None, ontology=records())
    harvested = harvest_values(source, snapshot)
    assert source.refused == [], source.refused
    return snapshot, harvested


def facts(snapshot, harvested, tables: dict[str, str], columns: dict[str, str]) -> dict[str, list]:
    """What enrichment found, each name read back to its logical name: a name it cannot read back is kept as it is,
    so it differs from the plain source's. A column's codes are compared as a set: a lookup's codes come in the order
    its `SELECT DISTINCT` returns them, which DuckDB does not fix."""
    table = {physical: logical for logical, physical in tables.items()}
    column = {physical: logical for logical, physical in columns.items()}

    def job(name: str) -> str:
        head, _, rest = name.partition(":")
        return f"{head}:{table.get(rest, rest)}" if rest else name

    return {
        "columns": sorted(
            (table.get(c.object_id, c.object_id), column.get(c.name, c.name), c.data_type, c.row_count,
             c.distinct_count, c.null_count, tuple(sorted((v.code, v.meaning, v.source) for v in c.coded_values)),
             None if c.unique_within is None else
             tuple(sorted((label, tuple(column.get(n, n) for n in names)) for label, names in c.unique_within.items())),
             c.code_scheme.id if c.code_scheme else None)
            for c in snapshot.columns),
        "relationships": sorted(
            (table.get(r.from_, r.from_), table.get(r.to, r.to), r.cardinality,
             tuple((column.get(k.left, k.left), column.get(k.right, k.right)) for k in r.join_keys))
            for r in snapshot.relationships),
        "jobs": sorted((job(j.id), j.kind, j.status, j.detail) for j in snapshot.jobs),
        "values": sorted((table.get(o, o), column.get(c, c), v) for o, c, v in harvested),
    }


def made(execute: Callable[[str, list | None], object], dialect: str, tables: dict[str, str],
         columns: dict[str, str], *, keys: bool = False, marker: str = "?", schema: str | None = None) -> None:
    """The source made through `execute(statement, rows)`, rows None for DDL."""
    for statement in ddl(dialect, tables, columns, keys=keys, schema=schema):
        execute(statement, None)
    for statement, data in inserts(tables, columns, marker, schema=schema, dates_as_text=dialect == "sqlite"):
        execute(statement, data)

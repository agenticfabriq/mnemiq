"""Which PostgreSQL columns a statement sent through DuckDB's PostgreSQL scanner may read, by the type of each column
the scanner projects.

The scanner reads each column a scan takes in a COPY of the table, `COPY (SELECT "id", "c" FROM ...)`, and a column of a
type it has no reading of its own it reads as text, through a cast PostgreSQL resolves on the server: `"c"::VARCHAR`, or
`"c"::VARCHAR[]` for an array of such a type (DuckDB 1.5.4). PostgreSQL looks a cast up from the column's type with
every domain stripped (`find_coercion_pathway`), from an array's element the same way, and runs the function a cast
there names; the owner of a type can make a cast from it. Measured on PostgreSQL 16, the column types DuckDB 1.5.4 reads
through such a cast and an ordinary role can own are a domain over its enum, composite, range or array, its range and
multirange, and an array of its domain or range. The types an ordinary role can make that DuckDB reads as they are -- an
enum, a composite and an array of either, each named as `plainly_named` asks and holding a label or an attribute -- it
reads with no cast, as it does `integer`, `text` and the other built-in types it knows; an ordinary role cannot make a
base type, nor give its types input or output functions of its own.

So a column passes only where nothing PostgreSQL could resolve for it runs code this engine does not trust: where
DuckDB reads it with no cast -- its live type an enum, a composite or an array of either, or a built-in type DuckDB
reads as it is (`NATIVE_BUILTINS`) or an array of one whose arrays it reads so too (`NATIVE_ARRAY_ELEMENTS`), the type
named as `plainly_named` asks and, an enum or a composite, holding a label or an attribute not dropped
(`_HOLDS_A_LABEL`, `_HOLDS_AN_ATTRIBUTE`), and DuckDB's record of the column (read once, at attach, and kept) that
type's reading, so that by that record the scanner sends the column as it is (or, a column whose record DuckDB kept from
a type it cast, through no cast, the column of the type cast to, or PostgreSQL's own from a text type to varchar) --
whoever owns its type; or where every type a cast from it is looked up on (`_REACHED`), and every type the scanner casts
to (`CAST_TARGETS`), belongs to a trusted role (`trusted_role`) -- the owner of either type of a cast can make it -- and
the conversion PostgreSQL resolves for the cast to each type the scanner casts to, varchar and varchar[] both, whatever
DuckDB's record of the column or its live type (`_CONV`, `functions_run`), runs no function a later object made that
this engine does not trust (`mnemiq.adapters.pg_functions`): the cast's, or, where PostgreSQL converts the column by its
text, the output function of a type it is made of (`_CONVERTED`). It is decided by who owns those types, read per
statement from the live catalogue, rather than by which casts exist when it is read, since a cast needs no more than its
types' owner to make. An enum, composite or listed built-in column, plainly named, whose record says otherwise is read
only once DuckDB has read the source's catalogue again (`DuckDBAdapter`'s check), whoever owns it; one not plainly
named, or holding no label or attribute, is decided as a column read through a cast; everything else is refused. A
column read through a cast whose record is not text (`recorded_as_text`) has the catalogue read again too.

The record says otherwise too where the type kept its oid and changed: a numeric its digits (`numeric_reading`), an enum
its labels, a composite its fields (`made_of_statement`, `made_reason`). DuckDB reads a value by its record alone, so by
an old one it gives a numeric as another number and a composite's fields under each other's names, with no error.

The statements here convert no value to another type through a cast PostgreSQL did not make with the cluster: they run
before anything is decided, and a cast a role makes between two types PostgreSQL holds none for would run in them (an
oid is read as a number). The statements bounding the check's reads by the call's time (`time_limit_statement`,
`TIME_LIMIT_RESTORED`) are `SET` commands of a number computed here, or of the setting's default, and read nothing.

Every function, operator and type the statements here name is named with `pg_catalog` (`mnemiq.adapters.pg_keys`).
Nothing here touches DuckDB: `mnemiq.adapters.duckdb` reads the plan and sends the statements.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

from mnemiq.adapters.pg_functions import FIRST_NORMAL_OID, made_later, untrusted_among
from mnemiq.adapters.pg_keys import EQ, GT, NE, oid_constant, quoted
from mnemiq.adapters.pg_locks import RELATION_FACTS, Name, Relation

# The fixed oid of `array_subscript_handler`, the subscript handler of every array type PostgreSQL makes for a type (14
# on); a type holding an element of its own otherwise, `point` or `name`, has another.
ARRAY_SUBSCRIPT_HANDLER = 6179
# The types DuckDB's scanner casts a column to on the server (DuckDB 1.5.4): `varchar` and `varchar[]`, the only casts
# its COPY of a table writes of a column, `"c"::VARCHAR` and `"c"::VARCHAR[]` (its one other, `'...'::BYTEA`, it writes
# of a literal, in a filter it sends the source only with filter pushdown on, which `mnemiq.adapters.duckdb` turns off).
# Fixed oids, PostgreSQL's own. A cast from a type of a column's chain to any other type is no cast the scanner's COPY
# resolves.
CAST_TARGETS = {"varchar": 1043, "varchar[]": 1015}
_CAST_TARGET_OIDS = frozenset(CAST_TARGETS.values())

# The built-in types DuckDB 1.5.4 reads with no cast, by oid (PostgreSQL's own, fixed), and how it records a column of
# each (`duckdb_columns().data_type`): measured on PostgreSQL 16, its COPY sends such a column as it is, `"c"`. A numeric
# column is recorded as `numeric_reading` says: the entry here is how a composite's field of one is, whatever its
# digits. Most other built-in types -- `name`, `inet`, `cidr`, `macaddr`, `money`, `bit`, `varbit`,
# `xml`, the range types, `tsvector`, the `reg` types among them -- it reads through a cast, to the type it records the
# column as: VARCHAR, or VARCHAR[] for an array; a built-in type not listed is checked as one read through a cast. A
# type is listed only where nothing a role can make changes what PostgreSQL runs for what DuckDB sends. Where DuckDB
# records a listed type as it records a column it reads through a cast, a record it kept from a type it cast, the
# column's type since made the listed one, has it send that cast still: so the listed type is the type cast to
# (`varchar`, and `varchar[]` among the arrays), or PostgreSQL holds a cast of its own from it to that type, made by
# initdb, which DROP CAST refuses and CREATE CAST cannot make a second of (`text`, `bpchar` and `"char"` to varchar).
# `json` and `jsonb`, and the arrays of `text` and of `bpchar`, DuckDB reads with no cast too and records exactly as a
# column it reads through a cast, and PostgreSQL holds no cast of its own from them to varchar or varchar[]: they are
# left out, and a column of one is decided as a column read through a cast. A test pins the lists to DuckDB and to that
# rule on a server (`test_duckdb_reads_with_no_cast_exactly_the_built_in_types_the_check_reads_as_they_are`).
NATIVE_BUILTINS: dict[int, str] = {
    16: "BOOLEAN", 21: "SMALLINT", 23: "INTEGER", 20: "BIGINT", 700: "FLOAT", 701: "DOUBLE",
    1700: "DOUBLE", 25: "VARCHAR", 1043: "VARCHAR", 1042: "VARCHAR", 18: "VARCHAR",
    17: "BLOB", 1082: "DATE", 1083: "TIME", 1266: "TIME WITH TIME ZONE", 1114: "TIMESTAMP",
    1184: "TIMESTAMP WITH TIME ZONE", 1186: "INTERVAL", 2950: "UUID", 26: "UINTEGER",
    600: "STRUCT(x DOUBLE, y DOUBLE)",
}
# Those whose arrays DuckDB 1.5.4 reads with no cast too, by the same rule (measured as above): each recorded as its
# element is, with a `[]` for each level.
NATIVE_ARRAY_ELEMENTS = frozenset({
    16, 21, 23, 20, 700, 701, 1700, 1043, 17, 1082, 1083, 1114, 1184, 1186, 2950, 1266, 26, 600})
NUMERIC = 1700
# How DuckDB 1.5.4 records a field of a composite of each built-in type it reads there: those above, a numeric whatever
# its digits, json, jsonb and the geometric types. (An array of one is a list of it, however many levels it has.)
FIELD_READINGS = NATIVE_BUILTINS | {114: "VARCHAR", 3802: "VARCHAR"} | dict.fromkeys(
    (601, 602, 603, 604, 628, 718), "DOUBLE[]")
_NATIVE = "builtin:"  # how `column_facts_statement` marks a built-in column DuckDB may read with no cast

# The roles this engine trusts as the owner of a type: each superuser that no role other than a superuser is a member
# of, directly or through other roles, whatever the membership's options -- a member that holds a superuser's
# privileges, or can take them on, can make a cast from that superuser's type (measured on PostgreSQL 16, once a
# superuser granted the owning role to an ordinary role, its CREATE CAST from the type succeeded). `pg_roles` and
# `pg_auth_members` are readable by every role.
TRUSTED_ROLES = (
    "trusted_superusers(oid) AS (SELECT r.oid FROM pg_catalog.pg_roles AS r WHERE r.rolsuper), "
    "superuser_members(owner, member) AS ("
    "SELECT s.oid, m.member FROM trusted_superusers AS s "
    f"JOIN pg_catalog.pg_auth_members AS m ON m.roleid {EQ} s.oid "
    "UNION SELECT h.owner, m.member FROM superuser_members AS h "
    f"JOIN pg_catalog.pg_auth_members AS m ON m.roleid {EQ} h.member), "
    "trusted_roles(oid) AS MATERIALIZED (SELECT s.oid FROM trusted_superusers AS s WHERE NOT EXISTS ("
    f"SELECT 1 FROM superuser_members AS h JOIN pg_catalog.pg_roles AS x ON x.oid {EQ} h.member "
    f"WHERE h.owner {EQ} s.oid AND NOT x.rolsuper))")


def trusted_role(role: str) -> str:
    """Whether the role `role` (an expression giving a role's oid) is one `TRUSTED_ROLES` lists, as SQL."""
    return f"EXISTS (SELECT 1 FROM trusted_roles AS tr WHERE tr.oid {EQ} {role})"


# The relation kinds DuckDB's scanner lists, and so may scan: a table, view, materialized view, foreign table or
# partitioned table.
SCANNED_KINDS = "(" + " OR ".join(f"c.relkind {EQ} '{kind}'" for kind in "rvmfp") + ")"
# What a cast from a column's type is looked up on, as a recursive common table expression over `cols` (rel, num, typ):
# `reached`, each type met from the column's own by stripping a domain to its base, an array (or any type holding an
# element) to its element, a range to its subtype, and a multirange to its range. A domain is passed through, never
# read itself: PostgreSQL ignores a cast from one. The types left are read for their owner and the casts from them.
def _reached(name: str, fields: bool) -> str:
    """The recursive common table expression `name`(rel, num, typ) over `cols`; with `fields`, each composite's field
    types too."""
    composite = (f" UNION ALL SELECT a.atttypid FROM pg_catalog.pg_attribute AS a WHERE ty.typtype {EQ} 'c' "
                 f"AND a.attrelid {EQ} ty.typrelid AND a.attnum {GT} 0 AND NOT a.attisdropped") if fields else ""
    return (
        f"{name}(rel, num, typ) AS (SELECT cols.rel, cols.num, cols.typ FROM cols "
        f"UNION SELECT r.rel, r.num, nxt.typ FROM {name} AS r "
        f"JOIN pg_catalog.pg_type AS ty ON ty.oid {EQ} r.typ CROSS JOIN LATERAL ("
        f"SELECT ty.typbasetype WHERE ty.typtype {EQ} 'd' "
        f"UNION ALL SELECT ty.typelem WHERE ty.typelem {NE} {oid_constant(0)} "
        f"UNION ALL SELECT rg.rngsubtype FROM pg_catalog.pg_range AS rg WHERE rg.rngtypid {EQ} ty.oid "
        f"UNION ALL SELECT rg.rngtypid FROM pg_catalog.pg_range AS rg WHERE rg.rngmultitypid {EQ} ty.oid"
        f"{composite}) AS nxt(typ))")


_REACHED = _reached("reached", fields=False)
# What a conversion PostgreSQL makes to text in place of a cast runs, where there is no cast (`CoerceViaIO`): the output
# function of the column's type, which runs each type it is made of's in turn -- an array's element's, a range's
# subtype's, a composite's fields' -- as `converted`, over `cols` as `reached` is and through a composite's fields. The
# input function of the type converted to is `varchar`'s, PostgreSQL's own, which ALTER TYPE cannot change.
_CONVERTED = _reached("converted", fields=True)


def _oid_listed(column: str, oids) -> str:
    return "(" + " OR ".join(f"{column} {EQ} {oid_constant(oid)}" for oid in sorted(oids)) + ")"


def _true_array(ty: str) -> str:
    """Whether the type `ty` (an alias of `pg_type`) is an array PostgreSQL converts element by element, as SQL: one
    with an element whose subscript handler is `array_subscript_handler` (`IsTrueArrayType`)."""
    return (f"{ty}.typelem {NE} {oid_constant(0)} "
            f"AND CAST({ty}.typsubscript AS pg_catalog.oid) {EQ} {oid_constant(ARRAY_SUBSCRIPT_HANDLER)}")


# What PostgreSQL resolves for the cast DuckDB sends a column (`find_coercion_pathway`), for each type the scanner
# casts to, as a recursive common table expression over `cols` (rel, num, typ): `conv`(rel, num, top, tgt, src), from
# the column's type and the type cast to (`top`), each domain of `src` stripped to its base, and, where no cast leads
# from an array to an array, their elements, which PostgreSQL then converts one by one. The rows left at the end of
# each walk, `src` no domain and no such array pair, are the conversions PostgreSQL makes: by the cast from `src` to
# `tgt` where there is one, else by `src`'s text (`CoerceViaIO`); none where `src` is `tgt`. PostgreSQL converts by
# text to varchar from any type, but to varchar[] only from a type of its string category, refusing the cast otherwise
# and running nothing; such a row is taken as a conversion by text all the same, which can refuse a read it need not.
_CONV = (
    "conv(rel, num, top, tgt, src) AS (SELECT cols.rel, cols.num, tg.oid, tg.oid, cols.typ FROM cols CROSS JOIN ("
    "VALUES " + ", ".join(f"({oid_constant(oid)})" for oid in CAST_TARGETS.values()) + ") AS tg(oid) "
    "UNION SELECT c.rel, c.num, c.top, nxt.tgt, nxt.src FROM conv AS c "
    f"JOIN pg_catalog.pg_type AS st ON st.oid {EQ} c.src CROSS JOIN LATERAL ("
    f"SELECT c.tgt, st.typbasetype WHERE st.typtype {EQ} 'd' "
    f"UNION ALL SELECT tt.typelem, st.typelem FROM pg_catalog.pg_type AS tt WHERE tt.oid {EQ} c.tgt "
    f"AND st.typtype {NE} 'd' AND c.src {NE} c.tgt AND {_true_array('st')} AND {_true_array('tt')} "
    "AND NOT EXISTS (SELECT 1 FROM pg_catalog.pg_cast AS k "
    f"WHERE k.castsource {EQ} c.src AND k.casttarget {EQ} c.tgt)) AS nxt(tgt, src)), "
    "made(rel, num, top, cast_oid, method, fn) AS (SELECT c.rel, c.num, c.top, k.oid, k.castmethod, k.castfunc "
    f"FROM conv AS c JOIN pg_catalog.pg_type AS st ON st.oid {EQ} c.src "
    f"JOIN pg_catalog.pg_type AS tt ON tt.oid {EQ} c.tgt "
    f"LEFT JOIN pg_catalog.pg_cast AS k ON k.castsource {EQ} c.src AND k.casttarget {EQ} c.tgt "
    f"WHERE st.typtype {NE} 'd' AND c.src {NE} c.tgt "
    f"AND NOT (k.oid IS NULL AND {_true_array('st')} AND {_true_array('tt')}))")


def _of_the_element(column: str) -> str:
    """The `pg_type` column `column` of the element type where a type `t` is an array (`el`), else of the type itself,
    as SQL: the type a column's labels or attributes are those of."""
    return f"CASE WHEN el.oid IS NULL THEN t.{column} ELSE el.{column} END"


# Whether that type holds a label, an enum's (`pg_enum`), or an attribute not dropped, a composite's, as SQL. An enum or
# a composite holding none is not taken as a type DuckDB reads with no cast (`column_facts_statement`): a column of one
# is decided as a column read through a cast.
_HOLDS_A_LABEL = (f"EXISTS (SELECT 1 FROM pg_catalog.pg_enum AS en WHERE en.enumtypid {EQ} {_of_the_element('oid')})")
_HOLDS_AN_ATTRIBUTE = (f"EXISTS (SELECT 1 FROM pg_catalog.pg_attribute AS fa "
                       f"WHERE fa.attrelid {EQ} {_of_the_element('typrelid')} AND fa.attnum {GT} 0 "
                       "AND NOT fa.attisdropped)")


_RELATION = ", ".join(name for name, _ in RELATION_FACTS)


def _of(alias: str) -> str:
    """`_RELATION`'s columns read of `alias`, as SQL."""
    return ", ".join(f"{alias}.{name} AS {name}" for name, _ in RELATION_FACTS)


def column_facts_statement(tables: Sequence[str]) -> str:
    """The statement reading, for every column of each relation DuckDB's scanner may read, in any schema, whose name
    is one of `tables` -- or, where one of them holds a line break, any name holding one, as DuckDB's plan cannot give
    such a name whole (`mnemiq.adapters.pg_scanner._lines`) -- its schema, its table and its name, then what `ColumnFacts`
    holds: one row for each function made later that the conversion PostgreSQL resolves for its cast to each type the
    scanner casts to runs (`_CONV`), with that type, or one row with none; and last, in each row, the column's own type
    and what `pg_locks.Relation` holds of its table. A relation of a name asked is found
    through PostgreSQL's index of relation names, each name a constant of type name; the scan of every relation for a
    line break is sent only where it is needed, since the planner's guess at what it finds made the whole statement
    costly enough to be compiled (JIT), 300 ms and more on a catalogue of 2,000 tables. Names are given as `quoted`
    writes them, so one holding a backslash raises `ValueError`."""
    if not tables:
        raise ValueError("no table to read")
    names = ", ".join(f"(CAST({quoted(table)} AS pg_catalog.name))" for table in tables)
    relation = ("SELECT c.oid, CAST(ns.nspname AS pg_catalog.text), CAST(c.relname AS pg_catalog.text), "
                + ", ".join(expression for _, expression in RELATION_FACTS) + " FROM {} "
                f"JOIN pg_catalog.pg_namespace AS ns ON ns.oid {EQ} c.relnamespace WHERE {SCANNED_KINDS}").format
    key = "{0}.rel {1} {2}.rel AND {0}.num {1} {2}.num".format
    return (
        f"WITH RECURSIVE {TRUSTED_ROLES}, "
        f"asked(name) AS (VALUES {names}), "
        f"rels(oid, sch, tab, {_RELATION}) AS ("
        + relation(f"asked JOIN pg_catalog.pg_class AS c ON c.relname {EQ} asked.name")
        + ("" if not any("\n" in table for table in tables) else " UNION " + relation("pg_catalog.pg_class AS c")
           + f" AND pg_catalog.strpos(CAST(c.relname AS pg_catalog.text), pg_catalog.chr(10)) {GT} 0")
        + "), "
        f"cols(rel, num, typ, mod, sch, tab, col, {_RELATION}) AS (SELECT att.attrelid, att.attnum, att.atttypid, "
        f"att.atttypmod, rels.sch, rels.tab, CAST(att.attname AS pg_catalog.text), {_of('rels')} FROM rels "
        f"JOIN pg_catalog.pg_attribute AS att ON att.attrelid {EQ} rels.oid "
        f"WHERE att.attnum {GT} 0 AND NOT att.attisdropped), "
        f"{_REACHED}, {_CONVERTED}, "
        "chain(rel, num, typ, owner) AS (SELECT r.rel, r.num, ty.oid, ty.typowner FROM reached AS r "
        f"JOIN pg_catalog.pg_type AS ty ON ty.oid {EQ} r.typ WHERE ty.typtype {NE} 'd'), "
        # Whether every type the scanner casts to belongs to a trusted role: its owner may make a cast to it too.
        "targets(trusted) AS (SELECT NOT EXISTS (SELECT 1 FROM pg_catalog.pg_type AS tt "
        f"WHERE {_oid_listed('tt.oid', CAST_TARGETS.values())} AND NOT {trusted_role('tt.typowner')})), "
        f"{_CONV}, "
        # The functions each conversion runs that a later object made: a cast's, and where PostgreSQL converts the
        # column by its text, the output function of each type it is made of, by the type cast to.
        "casts(rel, num, top, fn) AS (SELECT m.rel, m.num, m.top, m.fn FROM made AS m "
        f"WHERE m.method {EQ} 'f' AND {made_later('m.cast_oid')} "
        "UNION SELECT m.rel, m.num, m.top, CAST(ty.typoutput AS pg_catalog.oid) FROM made AS m "
        f"JOIN converted AS cv ON cv.rel {EQ} m.rel AND cv.num {EQ} m.num "
        f"JOIN pg_catalog.pg_type AS ty ON ty.oid {EQ} cv.typ "
        f"WHERE (m.cast_oid IS NULL OR m.method {EQ} 'i') AND {made_later('CAST(ty.typoutput AS pg_catalog.oid)')}) "
        "SELECT cols.sch AS schema_name, cols.tab AS table_name, cols.col AS column_name, "
        f"CASE WHEN (t.typtype {EQ} 'e' OR el.typtype {EQ} 'e') AND {_HOLDS_A_LABEL} "
        "THEN CAST('enum' AS pg_catalog.text) "
        f"WHEN (t.typtype {EQ} 'c' OR el.typtype {EQ} 'c') AND {_HOLDS_AN_ATTRIBUTE} "
        "THEN CAST('composite' AS pg_catalog.text) END AS uncast, "
        # A built-in type's oid read as the number it is: converted to text here, it would run a cast whoever can act
        # as the owner of its type and of text may make, PostgreSQL holding none of its own from an oid or a bigint.
        f"CASE WHEN {_oid_listed('t.oid', NATIVE_BUILTINS)} THEN CAST(t.oid AS bigint) "
        f"WHEN {_oid_listed('el.oid', NATIVE_ARRAY_ELEMENTS)} THEN CAST(el.oid AS bigint) END AS native_type, "
        # What of its type can change under one oid: a numeric's digits, and what the type of this oid is made of.
        f"cols.mod AS type_modifier, CAST({_of_the_element('oid')} AS bigint) AS type_oid, "
        "el.oid IS NOT NULL AS of_an_array, "
        # The names `plainly_named` reads: the type's, and an array's element's.
        "CAST(t.typname AS pg_catalog.text) AS type_name, CAST(el.typname AS pg_catalog.text) AS element_name, "
        "(SELECT tg.trusted FROM targets AS tg) AND NOT EXISTS (SELECT 1 FROM chain AS ch "
        f"WHERE {key('ch', EQ, 'cols')} AND NOT {trusted_role('ch.owner')}) AS owners_trusted, "
        "CAST(k.top AS bigint) AS cast_target, CAST(k.fn AS bigint) AS cast_function, "
        # The column's own type, and what the relation is to the call's locks (`pg_locks.Relation`).
        f"CAST(cols.typ AS bigint) AS column_type, {_of('cols')} "
        f"FROM cols JOIN pg_catalog.pg_type AS t ON t.oid {EQ} cols.typ "
        f"LEFT JOIN pg_catalog.pg_type AS el ON t.typtype {EQ} 'b' AND el.oid {EQ} t.typelem "
        f"AND CAST(t.typsubscript AS pg_catalog.oid) {EQ} {oid_constant(ARRAY_SUBSCRIPT_HANDLER)} "
        f"LEFT JOIN casts AS k ON {key('k', EQ, 'cols')}")


def untrusted_functions_statement(functions: Iterable[int]) -> str:
    """The statement listing which of `functions`, each run by a cast from a column's chain, this engine does not
    trust: `unnamed_user_code`'s walk, its superuser test `trusted_role`."""
    return untrusted_among(sorted(set(functions)), trusted_role, before=TRUSTED_ROLES)


@dataclass(frozen=True)
class ColumnFacts:
    """What the live catalogue says of one column a scan projects (`column_facts_statement`).

    `found`: the column is in the source's table; `uncast`: its type is one DuckDB may read with no cast, `enum` or
    `composite`, or a built-in type of `NATIVE_BUILTINS` (`builtin:` and its oid), or an array of an enum, a composite
    or a built-in type of `NATIVE_ARRAY_ELEMENTS` (`of_an_array`), named as `plainly_named` asks, and an enum holding
    a label or a composite holding an attribute not dropped, else None;
    `owners_trusted`: every type of its chain, and every type the scanner casts to (`CAST_TARGETS`), belongs to a
    trusted role; `cast_functions`: each function made later that the conversion PostgreSQL resolves for a cast of the
    column to one of the types the scanner casts to runs, with that type, as (the type's oid, the function's oid) -- a
    cast's, or, where PostgreSQL converts the column by its text in place of a cast, the output function of a type it
    is made of, listed for the conversion to varchar[] too where PostgreSQL would refuse that cast and run nothing
    (`_CONV`); `modifier`: its type modifier, which holds a numeric's digits; `made_as`: the oid of its type, or of
    the type it is an array of, where that is an enum or a composite or a later object made it; `type_name`: its type's
    name, by which DuckDB finds what it is made of."""

    found: bool
    uncast: str | None = None
    of_an_array: bool = False
    owners_trusted: bool = False
    cast_functions: frozenset[tuple[int, int]] = frozenset()
    modifier: int = -1
    made_as: int | None = None
    type_name: str | None = None


def plainly_named(type_name: str, element_name: str | None) -> bool:
    """Whether a column whose type DuckDB may read with no cast is taken as one (`ColumnFacts.uncast`), by the names of
    its types (`pg_type.typname`): a type that is no array, `element_name` None, where its name begins with no `_`; an
    array where its name is exactly `_` and its element type's name, which begins with no `_`. Any other such column
    is decided as one read through a cast is: by the owners of its types and the conversions to both types the scanner
    casts to (`refusal_reason`)."""
    if element_name is None:
        return not type_name.startswith("_")
    return type_name == "_" + element_name and not element_name.startswith("_")


def facts_from_rows(rows: Iterable[tuple]) -> dict[tuple[str, str, str], ColumnFacts]:
    """Each column `column_facts_statement`'s `rows` answer for, by (schema, table, column), a built-in type's mark made
    here of the oid the source gives as a number (`_NATIVE`), and no mark at all where the type is not named as
    `plainly_named` asks. A column they do not answer for is not in the source: `ColumnFacts(found=False)`."""
    seen: dict[tuple[str, str, str], dict] = {}
    functions: dict[tuple[str, str, str], set[tuple[int, int]]] = {}
    for (schema, table, column, uncast, native, modifier, type_oid, of_an_array, type_name, element_name,
         owners_trusted, target, function, *_) in rows:
        key = (schema, table, column)
        mark = f"{_NATIVE}{int(native)}" if native is not None and uncast is None else uncast
        if mark is not None and not plainly_named(type_name, element_name):
            mark = None
        named = mark in ("enum", "composite") or type_oid >= FIRST_NORMAL_OID
        seen[key] = dict(uncast=mark, of_an_array=bool(of_an_array), owners_trusted=bool(owners_trusted),
                         modifier=modifier, made_as=type_oid if named else None, type_name=type_name)
        if function is not None:
            functions.setdefault(key, set()).add((int(target), int(function)))
    return {key: ColumnFacts(found=True, cast_functions=frozenset(sorted(functions.get(key, ()))), **facts)
            for key, facts in seen.items()}


def relations_of(rows: Iterable[tuple]) -> dict[Name, Relation]:
    """Each relation `column_facts_statement`'s or `pg_locks.relations_statement`'s `rows` are of, by its schema and
    name, as the last columns of each row have it. A schema the role may not use is one the source says it may not:
    nothing else, no answer included, reads as that."""
    found = {}
    for row in rows:
        oid, kind, may_select, may_use, *has = row[-len(RELATION_FACTS):]
        found[row[0], row[1]] = Relation(int(oid), kind, may_select is True, may_use is not False, *(each is True for each in has))
    return found


def types_of(rows: Iterable[tuple]) -> dict[tuple[str, str, str], int]:
    """The oid of the type of each column `column_facts_statement`'s `rows` are of, by (schema, table, column)."""
    return {(row[0], row[1], row[2]): int(row[-len(RELATION_FACTS) - 1]) for row in rows}


def digits_of(rows: Iterable[tuple]) -> dict[tuple[str, str, str], str]:
    """The type of each numeric column, or column of an array of them, `column_facts_statement`'s `rows` are of, by
    (schema, table, column), as a statement on the source writes it, its precision and its scale with it."""
    return {(schema, table, column): "pg_catalog.numeric" + (
                f"({modifier - 4 >> 16 & 0xFFFF}, {((modifier - 4 & 0x7FF) ^ 0x400) - 0x400})" if modifier >= 0 else ""
            ) + ("[]" if of_an_array else "")
            for schema, table, column, _, _, modifier, type_oid, of_an_array, *_ in rows if type_oid == NUMERIC}


# Why a column is not read (`refusal_reason`).
READ = None
STALE = "stale"  # DuckDB's record of the column is not the source's
UNTOLD = "untold"  # DuckDB's record of it says of a field only that it is text (`made_reason`)
UNTRUSTED_OWNER = "untrusted owner"
UNTRUSTED_CAST = "untrusted cast"
UNHELD_DIGITS = "digits DuckDB holds no decimal of"
TOO_DEEP = "types within types past what is compared"
DEEPEST = 100  # how many types within one another `made_reason` compares: it calls itself for each


def numeric_reading(modifier: int) -> str | None:
    """How DuckDB 1.5.4 records a numeric of the type modifier `modifier`, by which it reads what PostgreSQL sends: a
    DOUBLE for one of no digits or of a precision past 38, else a DECIMAL of its digits; None where it has no decimal
    that holds them, a scale below 0, past 38, or past 18 where the precision is not, and where it writes some of their
    values out as others. By the record it then makes, it reads a value as another number, or fails (measured on
    PostgreSQL 16).

    It writes a decimal out by the power of ten of its scale, cut to the unsigned integer it stores the decimal in: 16
    bits to a precision of 4, 32 to one of 9. Cut to no more than a value the decimal holds, as for `numeric(4,12)` and
    `numeric(9,14)`, it gives that value as another; cut to 0, as for `numeric(3,16)`, it is no power to write one by.
    (Measured: every value of a precision to 4, and past it those about each power of ten and each multiple of the power
    cut.)"""
    precision, scale = (modifier - 4) >> 16, (modifier - 4) & 0x7FF  # 11 bits, in which a scale below 0 is past 1,000
    if modifier < 0 or precision > 38:
        return "DOUBLE"
    if scale > (18 if precision <= 18 else 38):
        return None
    power = 10 ** scale % 2 ** (16 if precision <= 4 else 32 if precision <= 9 else 128)
    return f"DECIMAL({precision},{scale})" if power >= 10 ** min(precision, scale) else None


def unplannable(duckdb_type: str) -> bool:
    """Whether DuckDB cannot plan every statement over a column it records as `duckdb_type` (DuckDB 1.5.4, on x86-64): a
    decimal, or a list of one, whose scale is past the last power of ten it holds for the precision, or whose power is 0
    once cut to 16 bits. `numeric_reading` gives none of these. The record's digits are read, not the source's, whose
    scale below 0 DuckDB records as another one: a numeric(4,-238) as a DECIMAL(4,18)."""
    digits = re.match(r"DECIMAL\((\d+),(\d+)\)", duckdb_type)
    precision, scale = map(int, digits.groups()) if digits else (0, 0)
    return scale > (18 if precision <= 18 else 38) or precision <= 4 and scale > 15


def reads_uncast(duckdb_type: str, uncast: str, of_an_array: bool, modifier: int = -1) -> bool:
    """Whether DuckDB's record of a column, its type as DuckDB writes it (`duckdb_columns().data_type`), is the reading
    DuckDB gives a column of the live type `uncast` (`enum`, `composite` or a built-in type of `NATIVE_BUILTINS`, or,
    where `of_an_array`, an array of one the facts mark so) without a cast: an ENUM, a STRUCT, the built-in type's own
    reading, a numeric's by its type modifier `modifier` (`numeric_reading`), or a list of one, of as many levels as an
    array has."""
    levels = 0
    while duckdb_type.endswith("[]"):
        duckdb_type, levels = duckdb_type[:-2], levels + 1
    if uncast.startswith(_NATIVE):
        oid = int(uncast[len(_NATIVE):])
        reads = duckdb_type == (numeric_reading(modifier) if oid == NUMERIC else NATIVE_BUILTINS[oid])
    else:
        reads = duckdb_type.startswith({"enum": "ENUM(", "composite": "STRUCT("}[uncast])
    return reads and (levels > 0) == of_an_array


def recorded_as_text(duckdb_type: str, facts: ColumnFacts) -> bool:
    """Whether DuckDB's record of a column is the one it makes of a type it does not know, which it has PostgreSQL cast:
    text, or a list of it for an array. It knows some types this module does not list as read with no cast by their
    names, whoever made them, and records a column of one as that: a geometric one, or a domain named as a type of its
    own."""
    return reads_uncast(duckdb_type, f"{_NATIVE}{CAST_TARGETS['varchar']}", facts.of_an_array)


def made_of_statement(types: Iterable[int]) -> str:
    """The statement reading what each enum and composite of `types` (oids) is made of, and each enum, composite and
    domain met in them in turn: as `Part` holds it, a row for each label, each field and a domain's base type, with the
    type's oid first and in the type's order."""
    text = "CAST({} AS pg_catalog.text)".format
    asked = ", ".join(f"({oid_constant(0)}, 0, {oid_constant(oid)})" for oid in sorted(set(types)))
    return (
        f"WITH RECURSIVE cols(rel, num, typ) AS (VALUES {asked}), {_CONVERTED} "
        f"SELECT CAST(ty.oid AS bigint) AS made, f.name AS part_name, CAST({_of_the_element('oid')} AS bigint) AS "
        f"part_type, el.oid IS NOT NULL AS of_an_array, {text('t.typname')} AS type_name, "
        # The types of PostgreSQL's string category, xml and refcursor are sent as their text.
        f"{_of_the_element('typcategory')} {EQ} 'S' OR {_oid_listed(_of_the_element('oid'), (142, 1790))} AS textual, "
        "CAST(ty.typnamespace AS bigint) AS namespace "
        f"FROM converted AS cv JOIN pg_catalog.pg_type AS ty ON ty.oid {EQ} cv.typ CROSS JOIN LATERAL ("
        f"SELECT CAST(a.attnum AS real), {text('a.attname')}, a.atttypid FROM pg_catalog.pg_attribute AS a "
        f"WHERE ty.typtype {EQ} 'c' AND a.attrelid {EQ} ty.typrelid AND a.attnum {GT} 0 AND NOT a.attisdropped "
        f"UNION ALL SELECT en.enumsortorder, {text('en.enumlabel')}, CAST(NULL AS pg_catalog.oid) "
        f"FROM pg_catalog.pg_enum AS en WHERE en.enumtypid {EQ} ty.oid "
        f"UNION ALL SELECT CAST(0 AS real), {text('NULL')}, ty.typbasetype WHERE ty.typtype {EQ} 'd'"
        f") AS f(num, name, typ) LEFT JOIN pg_catalog.pg_type AS t ON t.oid {EQ} f.typ "
        f"LEFT JOIN pg_catalog.pg_type AS el ON el.oid {EQ} t.typelem AND {_true_array('t')} ORDER BY ty.oid, f.num")


class Part(NamedTuple):
    """What an enum, a composite or a domain is made of (`made_of_statement`): a label of the first by its `name`, a
    field of the second by its name and its type, or the type the third is over, with no name. `typ` is the type's oid,
    or its element's where it is an array (`of_an_array`); `type_name`: its name, by which DuckDB finds what it records
    of it; `textual`: PostgreSQL sends a value of it as its text; `namespace`: the oid of the schema of the type it is a
    part of: DuckDB reads the types of one schema after another's, and records text for one it has not found yet."""

    name: str | None
    typ: int | None
    of_an_array: bool | None = False
    type_name: str | None = None
    textual: bool | None = False
    namespace: int | None = None


def made_reason(recorded, facts: ColumnFacts, made: Mapping[int, Sequence[Part]]) -> str | None:
    """How DuckDB's record `recorded` (a `duckdb.sqltypes.DuckDBPyType`) of a column of an enum or a composite, or an
    array of one, or of a column recorded as either, stands to the type as it is on the source (`made`, by oid): None
    where it is the one DuckDB makes of it, or reads a value of it alike -- an enum's labels in their order, a
    composite's fields in theirs, each field's type with it --; `UNTOLD` where it differs only in fields recorded as text
    and nothing more, as DuckDB records one of a type it has not found or does not know, whoever made it, while the
    names, the order and the number of the fields are the source's; `TOO_DEEP` where it agrees to `DEEPEST` types within
    one another, an array and its element being one, and goes on; else `STALE`, as for a column recorded as text itself,
    which DuckDB has PostgreSQL cast."""
    while facts.of_an_array and recorded.id == "list":
        recorded = recorded.child
    return STALE if recorded.id == "varchar" else _part_reason(recorded, Part("", facts.made_as), made, {}, 1)


def _part_reason(recorded, part: Part, made: Mapping[int, Sequence[Part]], known: dict, depth: int) -> str | None:
    """`made_reason` of `part`, the type `depth` types down, by its record. `known` holds each record met of a part and
    the answer given for it, so a type met at many places is compared at one. DuckDB compares two records it made of one
    type at once; the text of a record is as long as its places are many."""
    answers = known.setdefault(part[1:], [])
    for record, reason in answers:
        if record == recorded:
            return reason
    reason = TOO_DEEP if depth > DEEPEST else _compared(
        recorded, part, made, lambda kind, each: _part_reason(kind, each, made, known, depth + 1))
    answers.append((recorded, reason))
    return reason


def _compared(recorded, part: Part, made: Mapping[int, Sequence[Part]], within) -> str | None:
    """`_part_reason` of `part`, each type `within` it compared by the function given."""
    if part.of_an_array and recorded.id == "list":
        recorded, part = recorded.child, part._replace(of_an_array=False)
    if part.typ in FIELD_READINGS and not part.of_an_array:
        return READ if str(recorded) == FIELD_READINGS[part.typ] else STALE
    if recorded.id == "varchar":
        return READ if part.textual and not part.of_an_array else UNTOLD
    parts = () if part.of_an_array else made.get(part.typ, ())
    names, an_enum = [each.name for each in parts], bool(parts) and parts[0].typ is None
    if names == [None]:  # a domain, sent as the type it is over
        return within(recorded, parts[0])
    if recorded.id != ("enum" if an_enum else "struct"):
        return STALE
    if an_enum:
        return READ if recorded.children[0][1] == names else STALE
    if [name for name, _ in recorded.children] != names:
        return STALE
    fields = {within(kind, each) for (_, kind), each in zip(recorded.children, parts, strict=True)}
    return next((reason for reason in (STALE, TOO_DEEP, UNTOLD) if reason in fields), READ)


def all_made_of(typ: int | None, made: Mapping[int, Sequence[Part]]) -> tuple:
    """All `made` says of the type `typ` and of every type met in it, each once however often it is met, as one value
    to compare."""
    met: dict[int, tuple[Part, ...]] = {}
    ahead = [typ]
    while ahead:
        typ = ahead.pop()
        if typ in made and typ not in met:
            met[typ] = tuple(made[typ])
            ahead += [part.typ for part in made[typ]]
    return tuple(met.items())


def functions_run(facts: ColumnFacts) -> frozenset[int]:
    """The functions of `facts.cast_functions` the conversion of the column to either type the scanner casts to runs
    (`CAST_TARGETS`): both are counted for every column these decide (`refusal_reason`), whatever DuckDB's record of it
    or its live type, so a decision rests on neither of them giving the one DuckDB sends."""
    return frozenset(function for target, function in facts.cast_functions if target in _CAST_TARGET_OIDS)


def _read_again_if_not_uncast(facts: ColumnFacts) -> bool:
    """Whether a column whose record is not its uncast reading is DuckDB's record not being the source's: an enum, a
    composite or a built-in type of `NATIVE_BUILTINS` (or an array of one), each of which DuckDB records as that reading
    when it reads the catalogue (a test pins the built-in types' readings to DuckDB on a server,
    `test_duckdb_reads_with_no_cast_exactly_the_built_in_types_the_check_reads_as_they_are`)."""
    return facts.uncast is not None


def refusal_reason(facts: ColumnFacts, duckdb_type: str, untrusted_functions: frozenset[int]) -> str | None:
    """None where the column may be read through DuckDB; else why not: `STALE` where DuckDB's record of it is not the
    source's for what is read -- the column gone, or an enum, a composite or a built-in type DuckDB reads with no cast
    recorded as another reading, a numeric's by other digits among them, whoever owns it --, `UNHELD_DIGITS` for a
    numeric of digits DuckDB has no reading for (`numeric_reading`), whatever its record of it, and `UNTRUSTED_OWNER` or
    `UNTRUSTED_CAST` where DuckDB may read it through a cast PostgreSQL could resolve to code this engine does not
    trust. What a column of an enum or a composite, or one recorded as either, is made of is compared by `made_reason`.
    A column DuckDB reads with no cast, its record agreeing, is read whoever owns its types: PostgreSQL resolves no cast
    for it; or, where DuckDB kept its record from a type it cast and sends that cast still, none either, the column of
    the type cast to, or a cast of its own, made by initdb, from the column's text type to varchar (`NATIVE_BUILTINS`).
    Any other column is decided by the conversions to both types the scanner casts to (`functions_run`).
    `untrusted_functions` are those of the functions they run this engine does not trust."""
    if not facts.found:
        return STALE
    if facts.uncast == f"{_NATIVE}{NUMERIC}" and numeric_reading(facts.modifier) is None:
        return UNHELD_DIGITS
    if facts.uncast is not None and reads_uncast(duckdb_type, facts.uncast, facts.of_an_array, facts.modifier):
        return READ  # sent as it is, or through no cast or PostgreSQL's own: nothing of a role's
    if _read_again_if_not_uncast(facts):
        return STALE
    if facts.owners_trusted and not functions_run(facts) & untrusted_functions:
        return READ  # whatever DuckDB sends, PostgreSQL resolves nothing of a role's
    return UNTRUSTED_OWNER if not facts.owners_trusted else UNTRUSTED_CAST


def unplannable_now(facts: ColumnFacts) -> bool:
    """Whether the column, as it is on the source, is a numeric DuckDB holds no decimal of and would record, reading the
    catalogue again, with digits it cannot plan over (`unplannable`): each of the two in 8 bits."""
    return (facts.uncast == f"{_NATIVE}{NUMERIC}" and numeric_reading(facts.modifier) is None
            and unplannable(f"DECIMAL({(facts.modifier - 4) >> 16},{(facts.modifier - 4) & 0xFF})"))


def needs_function_read(facts: ColumnFacts, duckdb_type: str) -> bool:
    """Whether `refusal_reason` for this column turns on which of the functions its conversion runs are trusted."""
    if not facts.found or not facts.owners_trusted or not functions_run(facts):
        return False
    if facts.uncast is not None and reads_uncast(duckdb_type, facts.uncast, facts.of_an_array):
        return False
    return not _read_again_if_not_uncast(facts)


# The largest statement timeout PostgreSQL takes, in milliseconds (an integer setting): about 24.8 days.
LONGEST_STATEMENT_TIMEOUT = 2_147_483_647


def time_limit_statement(milliseconds: int, own_ms: int | None) -> str:
    """The statement that has the source end each later statement of the transaction once it has run `milliseconds`,
    or at `own_ms`, the statement timeout the source was attached under, where that is sooner (0 or None: none known;
    `mnemiq.adapters.duckdb` keeps it): `SET LOCAL`, local to the transaction, of a number computed here, so the
    statement reads nothing on the source. A bound past the longest PostgreSQL takes is that longest
    (`LONGEST_STATEMENT_TIMEOUT`), which it would otherwise refuse. The check sends it before each of its reads of the
    source's catalogue, and the source ends each statement DuckDB sends for that read once it has run that long."""
    if milliseconds < 1:
        raise ValueError("a bound of no time")
    bound = min(int(milliseconds), LONGEST_STATEMENT_TIMEOUT)
    if own_ms:
        bound = min(bound, int(own_ms))
    return f"SET LOCAL statement_timeout = {bound}"


# The statement that gives the transaction's later statements the source's own limit for the connection back: the value
# the connection began with (`DEFAULT`), local to the transaction, which it reads nothing on the source to find.
TIME_LIMIT_RESTORED = "SET LOCAL statement_timeout TO DEFAULT"

"""The check of a statement on an attached PostgreSQL source, without a server: the rule a column is read by
(`mnemiq.adapters.pg_projection`), and how the columns are read from DuckDB's own plan and what the check refuses
before it reads anything (`mnemiq.adapters.duckdb.check_projections`). Its cases on a server are
`tests/test_a_postgresql_column_duckdb_casts_runs_no_role_code.py`'s."""

from __future__ import annotations

import json
import re
import threading
import time
import types

import duckdb
import pytest

import mnemiq.adapters.duckdb as duckdb_module
from mnemiq.adapters import pg_projection
from mnemiq.adapters.pg_projection import STALE, UNTRUSTED_CAST, UNTRUSTED_OWNER, ColumnFacts
from mnemiq.adapters.base import NoConnectionInTime, QueryTimedOut
from mnemiq.execute.runner import StatementWithheld


@pytest.mark.parametrize(("recorded", "uncast", "array", "reads"), [
    ("ENUM('a', 'b')", "enum", False, True), ("ENUM('a', 'b')[]", "enum", True, True),
    ("ENUM('a[]')[][]", "enum", True, True), ("STRUCT(a INTEGER, b VARCHAR)", "composite", False, True),
    ("STRUCT(a INTEGER[])[]", "composite", True, True), ("VARCHAR", "enum", False, False),
    ("VARCHAR[]", "enum", True, False), ("ENUM('a')", "enum", True, False), ("ENUM('a')[]", "enum", False, False),
    ("STRUCT(a INTEGER)", "enum", False, False), ("ENUM('a')", "composite", False, False),
    ("INTEGER", "enum", False, False)])
def test_duckdbs_record_reads_uncast_only_as_the_live_types_own_reading(recorded, uncast, array, reads):
    assert pg_projection.reads_uncast(recorded, uncast, array) is reads


@pytest.mark.parametrize(("recorded", "oid", "array", "reads"), [
    ("INTEGER", 23, False, True), ("INTEGER[]", 23, True, True), ("INTEGER[][]", 23, True, True),
    ("VARCHAR", 25, False, True), ("DOUBLE", 1700, False, True), ("DECIMAL(10,2)", 1700, False, True),
    ("DECIMAL(10,2)[]", 1700, True, True), ("TIMESTAMP WITH TIME ZONE", 1184, False, True),
    ("STRUCT(x DOUBLE, y DOUBLE)", 600, False, True), ("UINTEGER", 26, False, True),
    ("VARCHAR", 23, False, False), ("INTEGER", 23, True, False), ("INTEGER[]", 23, False, False),
    ("BIGINT", 23, False, False), ("VARCHAR", 1700, False, False), ("TIMESTAMP", 1184, False, False)])
def test_duckdbs_record_of_a_built_in_column_reads_uncast_only_as_duckdb_reads_its_type(recorded, oid, array, reads):
    """The built-in types DuckDB 1.5.4 reads with no cast, as it records them (pinned against DuckDB on a server by
    `test_duckdb_reads_with_no_cast_exactly_the_built_in_types_the_check_reads_as_they_are`)."""
    assert pg_projection.reads_uncast(recorded, f"builtin:{oid}", array) is reads


TRUSTED = ColumnFacts(found=True, owners_trusted=True)
ROLES = ColumnFacts(found=True, owners_trusted=False)
VARCHAR, VARCHAR_ARRAY = (pg_projection.CAST_TARGETS[name] for name in ("varchar", "varchar[]"))
BYTEA = 17  # a type the scanner casts no column to


def _casts(*functions: int, to: int = VARCHAR) -> frozenset[tuple[int, int]]:
    """Cast functions as `ColumnFacts` holds them: each with the type the scanner casts to whose conversion runs it."""
    return frozenset((to, function) for function in functions)


@pytest.mark.parametrize(("facts", "recorded", "untrusted", "reason"), [
    (TRUSTED, "VARCHAR", frozenset(), None),  # a built-in type, or a superuser's: whatever DuckDB sends
    (ROLES, "VARCHAR", frozenset(), UNTRUSTED_OWNER),  # a domain over a role's enum, its range, ...
    (ColumnFacts(found=True, uncast="enum", owners_trusted=False), "ENUM('a')", frozenset(), None),
    (ColumnFacts(found=True, uncast="enum", of_an_array=True, owners_trusted=False), "ENUM('a')[]", frozenset(), None),
    (ColumnFacts(found=True, uncast="composite", owners_trusted=False), "STRUCT(a INTEGER)", frozenset(), None),
    # DuckDB's record of the column is not the live type's reading: DuckDB would send a cast PostgreSQL resolves
    (ColumnFacts(found=True, uncast="enum", owners_trusted=False), "VARCHAR", frozenset(), STALE),
    (ColumnFacts(found=True, uncast="enum", owners_trusted=True, cast_functions=_casts(7)), "VARCHAR",
     frozenset({7}), STALE),
    (ColumnFacts(found=True, uncast="enum", owners_trusted=True), "VARCHAR", frozenset(), STALE),
    (ColumnFacts(found=True, uncast="composite", owners_trusted=True), "VARCHAR", frozenset(), STALE),
    # a built-in type DuckDB reads with no cast, its record agreeing: read whoever can act as its type's owner
    (ColumnFacts(found=True, uncast="builtin:23", owners_trusted=False), "INTEGER", frozenset(), None),
    (ColumnFacts(found=True, uncast="builtin:1700", owners_trusted=False), "DECIMAL(10,2)", frozenset(), None),
    (ColumnFacts(found=True, uncast="builtin:1043", of_an_array=True, owners_trusted=False), "VARCHAR[]", frozenset(),
     None),
    # its record another reading: DuckDB's record is not the source's, whoever owns the type
    (ColumnFacts(found=True, uncast="builtin:23", owners_trusted=False), "VARCHAR", frozenset(), STALE),
    (ColumnFacts(found=True, uncast="builtin:23", owners_trusted=True), "VARCHAR", frozenset(), STALE),
    (ColumnFacts(found=True, uncast="builtin:23", owners_trusted=True), "BIGINT", frozenset(), STALE),
    (ColumnFacts(found=True, uncast="builtin:23", of_an_array=True, owners_trusted=True), "VARCHAR[]", frozenset(),
     STALE),
    (ColumnFacts(found=True, uncast="builtin:1043", owners_trusted=True), "ENUM('a')", frozenset(), STALE),
    (ColumnFacts(found=False), "VARCHAR", frozenset(), STALE),
    (ColumnFacts(found=True, owners_trusted=True, cast_functions=_casts(7, 8)), "VARCHAR", frozenset({8}),
     UNTRUSTED_CAST),
    (ColumnFacts(found=True, owners_trusted=True, cast_functions=_casts(7)), "VARCHAR", frozenset({8}), None),
    # read with no cast, a later cast from its type runs nothing
    (ColumnFacts(found=True, uncast="enum", owners_trusted=True, cast_functions=_casts(7)), "ENUM('a')",
     frozenset({7}), None),
    # a cast to a type the scanner casts no column to decides nothing; one to either type it casts to decides,
    # whatever the type of DuckDB's record of the column and whether its live type is an array. So a cast to the type
    # DuckDB would not cast the column to by its record, nor by the live type as PostgreSQL tells an array, refuses it
    # too.
    (ColumnFacts(found=True, owners_trusted=True, cast_functions=_casts(7, to=BYTEA)), "VARCHAR", frozenset({7}), None),
    (ColumnFacts(found=True, owners_trusted=True, cast_functions=_casts(7, to=VARCHAR_ARRAY)), "VARCHAR",
     frozenset({7}), UNTRUSTED_CAST),
    (ColumnFacts(found=True, of_an_array=True, owners_trusted=True, cast_functions=_casts(7)), "VARCHAR[]",
     frozenset({7}), UNTRUSTED_CAST),
    (ColumnFacts(found=True, owners_trusted=True, cast_functions=_casts(7)), "VARCHAR[]", frozenset({7}),
     UNTRUSTED_CAST),
    (ColumnFacts(found=True, of_an_array=True, owners_trusted=True, cast_functions=_casts(7, to=VARCHAR_ARRAY)),
     "VARCHAR", frozenset({7}), UNTRUSTED_CAST),
    (ColumnFacts(found=True, of_an_array=True, owners_trusted=True, cast_functions=_casts(7, to=BYTEA)), "VARCHAR",
     frozenset({7}), None),
    (ColumnFacts(found=True, owners_trusted=True, cast_functions=_casts(7, to=VARCHAR_ARRAY)), "VARCHAR[]",
     frozenset({7}), UNTRUSTED_CAST),
    (ColumnFacts(found=True, owners_trusted=True, cast_functions=_casts(7, to=VARCHAR_ARRAY)), "VARCHAR[][]",
     frozenset({7}), UNTRUSTED_CAST),
    # a record of no type the scanner casts to: each type it casts to decides, and no other
    (ColumnFacts(found=True, owners_trusted=True, cast_functions=_casts(7, to=BYTEA)), "INTEGER", frozenset({7}), None),
    (ColumnFacts(found=True, owners_trusted=True, cast_functions=_casts(7)), "INTEGER", frozenset({7}),
     UNTRUSTED_CAST),
    (ColumnFacts(found=True, owners_trusted=True, cast_functions=_casts(7, to=VARCHAR_ARRAY)), "BLOB",
     frozenset({7}), UNTRUSTED_CAST),
])
def test_a_column_is_read_only_where_no_cast_postgresql_resolves_runs_a_roles_code(facts, recorded, untrusted, reason):
    assert pg_projection.refusal_reason(facts, recorded, untrusted) == reason


@pytest.mark.parametrize("recorded", ["VARCHAR", "VARCHAR[]", "VARCHAR[][]", "INTEGER", "BLOB", "ENUM('VARCHAR')",
                                      "STRUCT(a VARCHAR)"])
@pytest.mark.parametrize("array", [False, True], ids=["not an array", "an array"])
def test_a_cast_to_either_type_the_scanner_casts_to_decides_a_column_whatever_duckdbs_record_of_it(recorded, array):
    """DuckDB 1.5.4 casts a column it reads through a cast to varchar or varchar[], the type of its record of the
    column (pinned against DuckDB on a server by `test_duckdb_reads_with_no_cast_exactly_the_built_in_types_the_check_
    reads_as_they_are`): a function of a cast to either is read and decides, whatever DuckDB's record and the live
    type's array-ness; a cast to a type the scanner casts no column to decides nothing."""
    for target in (VARCHAR, VARCHAR_ARRAY):
        facts = ColumnFacts(found=True, of_an_array=array, owners_trusted=True, cast_functions=_casts(7, to=target))
        assert pg_projection.functions_run(facts) == frozenset({7})
        assert pg_projection.needs_function_read(facts, recorded)
        assert pg_projection.refusal_reason(facts, recorded, frozenset({7})) == UNTRUSTED_CAST
        assert pg_projection.refusal_reason(facts, recorded, frozenset()) is None
    facts = ColumnFacts(found=True, of_an_array=array, owners_trusted=True, cast_functions=_casts(7, to=BYTEA))
    assert pg_projection.functions_run(facts) == frozenset()
    assert not pg_projection.needs_function_read(facts, recorded)
    assert pg_projection.refusal_reason(facts, recorded, frozenset({7})) is None


def test_the_functions_a_cast_runs_are_read_only_where_they_decide_the_read():
    cast = _casts(7)
    assert pg_projection.needs_function_read(ColumnFacts(found=True, owners_trusted=True, cast_functions=cast),
                                             "VARCHAR")
    # a cast to varchar of an array DuckDB records as VARCHAR[]: weighed, as a cast to either type is
    assert pg_projection.needs_function_read(
        ColumnFacts(found=True, of_an_array=True, owners_trusted=True, cast_functions=cast), "VARCHAR[]")
    assert pg_projection.needs_function_read(ColumnFacts(found=True, owners_trusted=True, cast_functions=cast),
                                             "VARCHAR[]")
    assert not pg_projection.needs_function_read(
        ColumnFacts(found=True, owners_trusted=True, cast_functions=_casts(7, to=BYTEA)), "VARCHAR")
    assert not pg_projection.needs_function_read(ColumnFacts(found=True, owners_trusted=False, cast_functions=cast),
                                                 "VARCHAR")
    assert not pg_projection.needs_function_read(TRUSTED, "VARCHAR")
    assert not pg_projection.needs_function_read(
        ColumnFacts(found=True, uncast="enum", owners_trusted=True, cast_functions=cast), "ENUM('a')")
    assert not pg_projection.needs_function_read(
        ColumnFacts(found=True, uncast="builtin:23", owners_trusted=True, cast_functions=cast), "VARCHAR")


def test_each_column_is_keyed_by_where_it_is_and_one_the_source_does_not_answer_for_is_absent():
    rows = [("public", "t", "a", None, None, False, "d_mood", None, True, None, None),
            ("public", "t", "a", None, None, False, "d_mood", None, True, VARCHAR, 17),
            ("public", "t", "a", None, None, False, "d_mood", None, True, BYTEA, 18),
            ("other", "t", "a", "enum", None, True, "_mood", "mood", False, None, None),
            ("other", "t", "n", None, 23, False, "int4", None, False, None, None),
            ("other", "t", "m", None, 1043, True, "_varchar", "varchar", False, None, None)]
    facts = pg_projection.facts_from_rows(rows)
    assert facts == {
        ("public", "t", "a"): ColumnFacts(found=True, owners_trusted=True,
                                          cast_functions=frozenset({(VARCHAR, 17), (BYTEA, 18)})),
        ("other", "t", "a"): ColumnFacts(found=True, uncast="enum", of_an_array=True),
        # a built-in type's mark, made of its oid as the source gives it, a number
        ("other", "t", "n"): ColumnFacts(found=True, uncast="builtin:23"),
        ("other", "t", "m"): ColumnFacts(found=True, uncast="builtin:1043", of_an_array=True)}
    assert ("public", "t", "b") not in facts


@pytest.mark.parametrize(("type_name", "element_name", "plain"), [
    ("zz", None, True), ("mood", None, True), ("x_", None, True), ("int4", None, True),
    ("_zz", None, False), ("__x", None, False), ("_", None, False),
    ("_zz", "zz", True), ("_int4", "int4", True), ("_x_", "x_", True),
    ("_zz_1", "zz", False), ("zz", "zz", False), ("__zz", "zz", False), ("_zzz", "zz", False), ("_z", "zz", False),
    ("__zz", "_zz", False), ("___x", "__x", False)])
def test_a_column_duckdb_may_read_with_no_cast_is_taken_as_one_only_where_its_types_are_plainly_named(
        type_name, element_name, plain):
    """A type that is no array, where its name begins with no underscore; an array, where its name is an underscore and
    its element's, and its element's begins with none."""
    assert pg_projection.plainly_named(type_name, element_name) is plain


@pytest.mark.parametrize(("type_name", "element_name", "uncast", "native"), [
    ("_zz", None, "enum", None), ("_zc", None, "composite", None), ("_zz_1", "zz", "enum", None),
    ("_zc_1", "zc", "composite", None), ("__zz", "_zz", "enum", None), ("_tr", None, "composite", None)])
def test_a_column_whose_types_are_not_plainly_named_is_decided_as_one_read_through_a_cast(type_name, element_name,
                                                                                          uncast, native):
    """Its mark of a type DuckDB may read with no cast is dropped from its facts, so `refusal_reason` reads it by the
    owners of its types and the conversions to both types the scanner casts to: a role's refused, whatever DuckDB's
    record of it, with no reading of the catalogue again; a trusted one read where no conversion runs a function this
    engine does not trust."""
    array = element_name is not None
    rows = [("public", "t", "c", uncast, native, array, type_name, element_name, False, VARCHAR_ARRAY, 7),
            ("public", "t", "s", uncast, native, array, type_name, element_name, True, VARCHAR, 7)]
    facts = pg_projection.facts_from_rows(rows)
    role, trusted = facts[("public", "t", "c")], facts[("public", "t", "s")]
    assert role == ColumnFacts(found=True, of_an_array=array, cast_functions=_casts(7, to=VARCHAR_ARRAY))
    reading = "ENUM('a')" if uncast == "enum" else "STRUCT(a INTEGER)"
    for recorded in (reading, reading + "[]", "VARCHAR", "VARCHAR[]"):
        assert pg_projection.refusal_reason(role, recorded, frozenset()) == UNTRUSTED_OWNER, recorded
        assert pg_projection.refusal_reason(trusted, recorded, frozenset({7})) == UNTRUSTED_CAST, recorded
        assert pg_projection.refusal_reason(trusted, recorded, frozenset()) is None, recorded
    # plainly named, the same column is read as DuckDB's record of it reads it
    plain = pg_projection.facts_from_rows([("public", "t", "c", uncast, native, array, "zz" if not array else "_zz",
                                            "zz" if array else None, False, None, None)])[("public", "t", "c")]
    assert pg_projection.refusal_reason(plain, reading + ("[]" if array else ""), frozenset()) is None
    assert pg_projection.refusal_reason(plain, "VARCHAR[]", frozenset()) == STALE


def test_the_built_in_types_read_with_no_cast_are_plainly_named():
    """PostgreSQL's own names for the built-in types the check reads as DuckDB reads them with no cast, and for their
    arrays, are plain: the rule on names refuses none of them (`plainly_named`)."""
    names = {16: "bool", 21: "int2", 23: "int4", 20: "int8", 700: "float4", 701: "float8", 1700: "numeric", 25: "text",
             1043: "varchar", 1042: "bpchar", 18: "char", 17: "bytea", 1082: "date", 1083: "time", 1266: "timetz",
             1114: "timestamp", 1184: "timestamptz", 1186: "interval", 2950: "uuid", 26: "oid", 600: "point"}
    assert set(names) == set(pg_projection.NATIVE_BUILTINS)
    for oid, name in names.items():
        assert pg_projection.plainly_named(name, None), name
        if oid in pg_projection.NATIVE_ARRAY_ELEMENTS:
            assert pg_projection.plainly_named("_" + name, name), name


def test_a_name_a_literal_cannot_hold_here_is_refused_before_anything_is_read():
    with pytest.raises(ValueError):
        pg_projection.column_facts_statement(["t\\x"])
    with pytest.raises(ValueError):
        pg_projection.column_facts_statement([])


class _Planned:
    """A cursor's stand-in answering EXPLAIN (FORMAT JSON) with `rows`, and recording every statement."""

    def __init__(self, rows):
        self.rows, self.sql = rows, []

    def execute(self, sql, *args):
        self.sql.append(sql)
        return self

    def fetchall(self):
        return self.rows


def _plan(*nodes):
    return [("physical_plan", json.dumps(list(nodes)))]


def _node(name, children=(), **info):
    return {"name": name, "children": list(children), "extra_info": info}


@pytest.mark.parametrize(("recorded", "projected", "read"), [
    (["id", "vc", "c"], ["vc", "id"], ["id", "vc"]),
    (["id", "vc"], ["vc", "nope"], None),
    (["id", "c"], ["c.a", "id"], ["id", "c"]),  # a composite's field: the COPY reads the whole column
    (["id", "c", "c.a"], ["c.a"], ["c", "c.a"]),  # a column named so too: both read
    (["id", 'rem"ark\n', "x"], ['rem"ark', "x"], ['rem"ark\n', "x"]),  # a line break lost among several
    (["a\nb", "a", "b"], ["a", "b"], ["a\nb", "a", "b"]),  # the plan's lines could stand for either
    (["a\nb"], ["a", "b"], ["a\nb"]),
    (["a\nb"], ["a"], None),  # a line of a name alone is no column of the table
    (["a"], ["a", "b"], None),
    # a field of a composite column whose name holds a line break: DuckDB writes `x<LF>y.a`, read as lines x, y.a
    (["x\ny", "d"], ["x", "y.a", "d"], ["x\ny", "d"]),
    (["x\n", "id"], ["x", ".a", "id"], ["x\n", "id"]),  # one ending in a line break: the field's line starts with "."
    (["c", "b"], ["c.a", "z", "b"], ["c", "b"]),  # a field whose name holds a line break: z is its second line
    (["x", "q"], ["x", "y.a"], None),  # no column of the table can stand for y.a
])
def test_a_scans_columns_are_every_recorded_column_the_plans_lines_could_stand_for(recorded, projected, read):
    """DuckDB's plan joins a scan's columns with line breaks and gives a value of several lines as a list, so a name
    holding a line break cannot be told apart from two; and it projects a composite's field as `column.field`."""
    found = duckdb_module._projected({column: "VARCHAR" for column in recorded}, projected)
    assert (sorted(found) if found is not None else None) == (sorted(read) if read is not None else None)


def test_the_plans_scans_are_read_with_every_projected_column_from_any_depth():
    plan = _plan(_node("HASH_JOIN", [
        _node("POSTGRES_SCAN", Table="tv", Projections="id"),
        _node("FILTER", [_node("POSTGRES_SCAN", Table='we"ird, t', Projections=["a, b", 'x"y'])]),
        _node("UNGROUPED_AGGREGATE", [_node("POSTGRES_SCAN", Table="big", Projections="")])]))
    cursor = _Planned(plan)
    assert duckdb_module.projected_scans(cursor, "SELECT 1") == [
        ("tv", ("id",)), ('we"ird, t', ("a, b", 'x"y')), ("big", ())]
    # A table name of more than one line, as the plan gives it, a list of its lines, joined again.
    lines = _plan(_node("POSTGRES_SCAN", Table=['it"em /*;*/', "rows"], Projections=["id", 'rem"ark']))
    assert duckdb_module.projected_scans(_Planned(lines), "SELECT 1") == [('it"em /*;*/\nrows', ("id", 'rem"ark'))]
    assert cursor.sql == ["EXPLAIN (FORMAT JSON) SELECT 1"]
    write = _plan(_node("PG_UPDATE", [_node("POSTGRES_SCAN", Table="tv", Projections=["vc", "id"])]))
    assert duckdb_module.projected_scans(_Planned(write), "UPDATE") == [("tv", ("vc", "id"))]
    # A query `postgres_query` sends as written, which both deciders refuse, and the cache's reset read no table.
    for node in ("POSTGRES_QUERY", "PG_CLEAR_CACHE", "PG_INSERT", "PG_DELETE"):
        assert duckdb_module.projected_scans(_Planned(_plan(_node(node, Projections="one"))), "SELECT 1") == []


@pytest.mark.parametrize("rows", [
    _plan(_node("PROJECTION", [_node("POSTGRES_EXECUTE")])),
    _plan(_node("PG_SOMETHING_NEW")),
    _plan(_node("POSTGRES_SCAN", Projections="id")),
    _plan(_node("POSTGRES_SCAN", Table="tv", Projections=[1])),
    _plan(_node("PROJECTION", [_node("POSTGRES_SCAN", Table="tv")])),
    [("logical_opt", json.dumps([_node("POSTGRES_SCAN", Table="tv")]))],
    _plan(_node("POSTGRES_SCAN", Table="tv", Projections="id")) * 2,
], ids=["another of the scanner's nodes", "an unknown node of the scanner's",
        "a scan naming no table", "a scan whose columns are not names",
        "a scan whose columns the plan does not give", "no physical plan", "two physical plans"])
def test_a_plan_the_check_cannot_read_refuses_the_statement(rows):
    with pytest.raises(duckdb.PermissionException, match="does not send this statement"):
        duckdb_module.projected_scans(_Planned(rows), "SELECT 1")


class _Catalogued:
    """A cursor's stand-in for the whole check on one attached catalog, `src`: DuckDB's plan of a scan of `t`
    projecting `c`; the source's live catalogue holding a `t` in two schemas, `public.t.c` a column of a trusted type
    and `other.t.c` one of a role's; and DuckDB's record describing `public.t` and, until DuckDB has read the source's
    catalogue again `described_after` times, not `other.t`. Every statement is recorded."""

    FACTS = [("public", "t", "c", None, None, False, "d_int", None, True, None, None),
             ("other", "t", "c", None, None, False, "d_mood", None, False, None, None)]

    def __init__(self, described_after: int | None):
        self.sql, self.rows, self.described_after = [], [], described_after

    def execute(self, sql, *args):
        self.sql.append(sql)
        cleared = self.sql.count(duckdb_module._READ_CATALOGUE_AGAIN)
        if sql.startswith("EXPLAIN (FORMAT JSON) "):
            self.rows = _plan(_node("POSTGRES_SCAN", Table="t", Projections="c"))
        elif sql == duckdb_module._POSTGRES_CATALOGS:
            self.rows = [("src",)]
        elif sql.startswith("SELECT * FROM postgres_query("):
            self.rows = self.FACTS
        elif sql == 'DESCRIBE "src"."public"."t"' or (
                sql == 'DESCRIBE "src"."other"."t"' and self.described_after is not None
                and cleared >= self.described_after):
            self.rows = [("c", "VARCHAR", "YES", None, None, None)]
        elif sql.startswith("DESCRIBE "):
            raise duckdb.CatalogException(f"Catalog Error: Table with name t does not exist! ({sql})")
        else:
            self.rows = []
        return self

    def fetchall(self):
        return self.rows


@pytest.mark.parametrize("described_after", [None, 1], ids=["never described", "described once read again"])
def test_a_relation_of_the_scans_name_duckdb_cannot_describe_is_read_again_and_otherwise_refused(described_after):
    """The plan names a scan's table alone, so each relation of that name the source holds is one the scan could read.
    One DuckDB's catalog cannot describe as it is asked is not passed over, leaving the other to decide the read: DuckDB
    reads the source's catalogue again, and the statement is checked again -- refused by the relation's column once
    DuckDB describes it, and as not DuckDB's record where it still does not."""
    cursor = _Catalogued(described_after)
    (statement,) = duckdb.connect().extract_statements("SELECT c FROM t")
    with pytest.raises(duckdb.PermissionException) as refused:
        duckdb_module.check_projections(cursor, statement)
    assert cursor.sql.count(duckdb_module._READ_CATALOGUE_AGAIN) == 1, cursor.sql
    if described_after is None:
        assert 'the source\'s table "src"."other"."t" is not read through DuckDB' in str(refused.value)
    else:
        assert 'column "c" of "src"."other"."t"' in str(refused.value) and "role" in str(refused.value)


class _Timed:
    """A cursor's stand-in for the whole check on the attached catalogs `catalogs`, each holding a table `t` whose
    column `c` is of a trusted type, the source's own record of it `live` (an enum, or a type DuckDB reads through a
    cast) and DuckDB's record VARCHAR until DuckDB has read the source's catalogue again, then `again`. Every statement
    is recorded."""

    def __init__(self, catalogs: list[str], live: str | None = None, again: str = "VARCHAR"):
        self.sql, self.rows, self.catalogs, self.live, self.again = [], [], catalogs, live, again

    def execute(self, sql, *args):
        self.sql.append(sql)
        if sql.startswith("EXPLAIN (FORMAT JSON) "):
            self.rows = _plan(_node("POSTGRES_SCAN", Table="t", Projections="c"))
        elif sql == duckdb_module._POSTGRES_CATALOGS:
            self.rows = [(catalog,) for catalog in self.catalogs]
        elif sql == duckdb_module._RECORDED_NAMES:
            self.rows = [(self.catalogs[0], "t")]
        elif sql.startswith("SELECT * FROM postgres_query("):
            self.rows = [("public", "t", "c", self.live, None, False, "mood" if self.live else "inet", None, True,
                          None, None)]
        elif sql.startswith("DESCRIBE "):
            cleared = duckdb_module._READ_CATALOGUE_AGAIN in self.sql
            self.rows = [("c", self.again if cleared else "VARCHAR", "YES", None, None, None)]
        else:
            self.rows = []
        return self

    def fetchall(self):
        return self.rows


_BOUND = re.compile(r"CALL postgres_execute\('(\w+)', \$\w+\$(.*)\$\w+\$\)", re.DOTALL)


def _sent_to_sources(cursor: _Timed) -> list[tuple[str, str]]:
    """Each statement the check sent to an attached source, in order: (its catalog, "bound <ms>" for the statement
    bounding the source's later statements, "restored" for the one giving them the source's own limit back, or "read"
    for a read of the catalogue)."""
    sent = []
    for sql in cursor.sql:
        bound = _BOUND.fullmatch(sql)
        if bound:
            catalog, statement = bound.groups()
            if statement == pg_projection.TIME_LIMIT_RESTORED:
                sent.append((catalog, "restored"))
            else:
                ms = int(re.fullmatch(r"SET LOCAL statement_timeout = (\d+)", statement).group(1))
                assert statement == pg_projection.time_limit_statement(ms, None), statement
                sent.append((catalog, f"bound {ms}"))
        elif sql.startswith("SELECT * FROM postgres_query("):
            sent.append((re.match(r"SELECT \* FROM postgres_query\('(\w+)'", sql).group(1), "read"))
    return sent


def test_each_read_of_the_catalogue_is_bounded_on_the_source_by_the_calls_time_left_and_the_bound_lifted_after():
    """With a time limit, each read of the check's on a source is sent right after a statement bounding the source's
    later statements at what is left of the call's time, and the source's own limit is given back right after the
    read, so the statement it checks is sent under it. Without one, nothing bounds the reads but the source's own
    limit."""
    (statement,) = duckdb.connect().extract_statements("SELECT c FROM t")
    cursor = _Timed(["src"])
    duckdb_module.check_projections(duckdb_module._Bounded(cursor, time.monotonic() + 10), statement)
    sent = _sent_to_sources(cursor)
    assert [what.split()[0] for _, what in sent] == ["bound", "read", "restored"], sent
    assert all(catalog == "src" for catalog, _ in sent)
    assert 9000 < int(sent[0][1].split()[1]) <= 10000, sent
    untimed = _Timed(["src"])
    duckdb_module.check_projections(duckdb_module._Bounded(untimed, None), statement)
    assert _sent_to_sources(untimed) == [("src", "read")]
    # More time left than PostgreSQL's statement timeout can hold: bounded at the largest it takes.
    long = _Timed(["src"])
    duckdb_module.check_projections(duckdb_module._Bounded(long, time.monotonic() + 10 ** 8), statement)
    assert _sent_to_sources(long)[0] == ("src", "bound 2147483647"), _sent_to_sources(long)


@pytest.mark.parametrize(("limits", "bound"), [({"src": 1000}, 1000), ({"src": 30000}, None), ({"src": 0}, None),
                                               ({"src": None}, None), ({}, None), ({"other": 1000}, None)],
                         ids=["its own sooner", "its own later", "none of its own", "its own not known",
                              "not attached here", "another catalog's sooner"])
def test_each_reads_bound_is_capped_by_the_limit_its_catalog_was_attached_under(limits, bound):
    """The bound on a read of a catalog's catalogue is what is left of the call's time, 10 s here, or the statement
    timeout attaching that catalog showed (`_source_limits`) where that is sooner; one not known caps nothing."""
    (statement,) = duckdb.connect().extract_statements("SELECT c FROM t")
    cursor = _Timed(["src"])
    duckdb_module.check_projections(duckdb_module._Bounded(cursor, time.monotonic() + 10, None, limits), statement)
    sent = _sent_to_sources(cursor)
    assert [what.split()[0] for _, what in sent] == ["bound", "read", "restored"], sent
    left = int(sent[0][1].split()[1])
    assert left == bound if bound is not None else 9000 < left <= 10000, sent


class _Slow(_Timed):
    """`_Timed`, with `clock` (the time `time.monotonic()` gives) moved on by `took` seconds as each statement bounding
    a read is sent, the first only, or each."""

    def __init__(self, clock: list[float], took: float, each: bool = False):
        super().__init__(["src"])
        self.clock, self.took, self.each = clock, took, each

    def execute(self, sql, *args):
        if _BOUND.fullmatch(sql) and _BOUND.fullmatch(sql).group(2) != pg_projection.TIME_LIMIT_RESTORED and (
                self.each or not any(_BOUND.fullmatch(s) for s in self.sql)):
            self.clock[0] += self.took
        return super().execute(sql, *args)


@pytest.mark.parametrize(("took", "each", "sent"), [
    (0.05, False, ["bound 2000", "read", "restored"]),
    (1.5, False, ["bound 2000", "bound 500", "read", "restored"]),
    (0.5, True, ["bound 2000", "bound 1500", "read", "restored"]),
    (2.5, False, ["bound 2000"])], ids=["back at once", "back late", "back late twice", "back after the call's time"])
def test_the_time_a_reads_bound_takes_to_send_counts_against_the_read(monkeypatch, took, each, sent):
    """A call with 2 s left: where the statement bounding a read comes back late, the read is bounded by what is left
    once it came back, sent again so, and only while the call's time has not run out; one back at once is sent once."""
    clock = [100.0]
    monkeypatch.setattr(duckdb_module, "time", types.SimpleNamespace(monotonic=lambda: clock[0]))
    (statement,) = duckdb.connect().extract_statements("SELECT c FROM t")
    cursor = _Slow(clock, took, each)
    try:
        duckdb_module.check_projections(duckdb_module._Bounded(cursor, 102.0), statement)
    except duckdb.InterruptException:
        assert sent == ["bound 2000"], sent  # the call's time ran out while its bound was sent: nothing more sent
    assert [what for _, what in _sent_to_sources(cursor)] == sent, cursor.sql


def test_a_bound_covers_its_read_alone_so_duckdbs_own_reads_of_the_catalogue_run_under_none():
    """A column of an enum DuckDB recorded as another type: the check has DuckDB read the source's catalogue again, and
    reads the facts again after. Each of the check's reads is bounded and the bound lifted right after it, nothing sent
    between, so DuckDB's own reads of the catalogue -- in its plan, and in its record of each attached catalog -- run
    under no bound of the check's."""
    (statement,) = duckdb.connect().extract_statements("SELECT c FROM t")
    cursor = _Timed(["fa", "fb"], live="enum", again="ENUM('a', 'b')")
    duckdb_module.check_projections(duckdb_module._Bounded(cursor, time.monotonic() + 10), statement)
    sent = [(catalog, what.split()[0]) for catalog, what in _sent_to_sources(cursor)]
    assert sent == [("fa", "bound"), ("fa", "read"), ("fa", "restored")] * 2, sent
    bounds = [i for i, sql in enumerate(cursor.sql)
              if _BOUND.fullmatch(sql) and _BOUND.fullmatch(sql).group(2) != pg_projection.TIME_LIMIT_RESTORED]
    assert len(bounds) == 2, cursor.sql
    for i in bounds:  # the bound, its read, the bound lifted: nothing between
        assert cursor.sql[i + 1].startswith("SELECT * FROM postgres_query("), cursor.sql
        assert _BOUND.fullmatch(cursor.sql[i + 2]).group(2) == pg_projection.TIME_LIMIT_RESTORED, cursor.sql


@pytest.mark.parametrize(("text", "runs"), [
    ("EXPLAIN SELECT 1", False), ("EXPLAIN (FORMAT JSON) SELECT x FROM t", False),
    ('EXPLAIN SELECT "analyze" FROM t', False), ("EXPLAIN ANALYZE SELECT 1", True), ("explain analyse SELECT 1", True),
    ("EXPLAIN (ANALYZE, FORMAT JSON) SELECT 1", True), ("EXPLAIN (FORMAT JSON, ANALYZE) SELECT 1", True),
    ("EXPLAIN /* c */ ANALYZE SELECT 1", True), ("EXPLAIN ANALYZE\n-- c\nSELECT 1", True),
    # text of more than one byte a character before it: DuckDB's tokenizer gives each token's offset in bytes
    ("EXPLAIN /* \u00e9 */ ANALYZE SELECT 1", True),
    ("EXPLAIN /* \u00e9\u00e9\u00e9\u00e9 */ (FORMAT JSON, ANALYZE) SELECT 1", True),
    ("EXPLAIN SELECT '\u00e9', xanalyze FROM t", False),
    # an option named by a quoted name, which DuckDB folds to lower case as it does a bare one
    ('EXPLAIN ("analyze") SELECT x FROM t', True), ('EXPLAIN ("Analyze") SELECT x FROM t', True),
    ('EXPLAIN ("ANALYZE" true) SELECT x FROM t', True), ('EXPLAIN ("ANALYZE" false) SELECT x FROM t', True),
    ('EXPLAIN (format json, "analyze") SELECT x FROM t', True),
    ('EXPLAIN ("format" json, "analyze") SELECT x FROM t', True),
    ('EXPLAIN /* \u00e9 */ ("analyze")(SELECT x FROM t)', True),
    # a quoted name in the query explained, after its options or in a query written in parentheses, is a name
    ('EXPLAIN (FORMAT JSON) SELECT "analyze" FROM t', False), ('EXPLAIN (SELECT "analyze" FROM t)', False),
    ('EXPLAIN ((SELECT "analyze" FROM t))', False), ('EXPLAIN (FROM t SELECT "analyze")', False),
    ('EXPLAIN (FORMAT JSON) (SELECT "analyze" FROM t)', False)])
def test_an_explain_is_let_through_only_where_it_plans_alone(text, runs):
    """Each spelling's `runs` is DuckDB's own: it answers an EXPLAIN that runs what it explains with an analyzed
    plan."""
    explaining = duckdb.connect()
    explaining.execute('CREATE TABLE t (x INTEGER, "analyze" INTEGER, xanalyze INTEGER)')
    assert {key for key, _ in explaining.execute(text).fetchall()} == {"analyzed_plan" if runs else "physical_plan"}
    assert duckdb_module._explains_by_running(text) is runs
    (statement,) = duckdb.connect().extract_statements(text)
    if runs:
        with pytest.raises(duckdb.PermissionException, match="EXPLAIN ANALYZE"):
            duckdb_module.check_projections(_Planned([]), statement)
    else:
        cursor = _Planned([])
        duckdb_module.check_projections(cursor, statement)
        assert cursor.sql == []  # nothing planned, nothing read


QUERY_WORDS = ["DESCRIBE", "FROM", "PIVOT", "SELECT", "SHOW", "SUMMARIZE", "TABLE", "UNPIVOT", "WITH"]


@pytest.mark.parametrize("word", QUERY_WORDS)
def test_a_word_a_query_in_parentheses_begins_with_is_no_explain_option(word):
    """The parenthesized group after EXPLAIN is read as the query it explains, not as its options, where it begins with
    one of these words, each of which DuckDB reserves: none can name an option."""
    assert sorted(duckdb_module._QUERY_WORDS) == QUERY_WORDS
    with pytest.raises(duckdb.ParserException, match="syntax error"):
        duckdb.connect().extract_statements(f"EXPLAIN ({word}) SELECT 1")
    with pytest.raises(duckdb.ParserException, match="syntax error"):
        duckdb.connect().extract_statements(f'EXPLAIN ({word}, "analyze") SELECT 1')


def test_a_part_of_a_statement_duckdbs_parser_gives_no_text_is_refused_before_it_is_planned():
    """A PIVOT that names no values is two statements to DuckDB's parser, neither with text of its own, and planning
    the first runs the query that finds the values: refused before anything is planned."""
    statements = duckdb.connect().extract_statements("PIVOT t ON vc USING count(*)")
    assert [s.query for s in statements] == ["", ""]
    cursor = _Planned([])
    with pytest.raises(duckdb.PermissionException, match="no text of its own"):
        duckdb_module.check_projections(cursor, statements[0])
    assert cursor.sql == []


def test_the_refusal_reads_as_the_source_refusing_the_statement_never_as_it_not_answering():
    from mnemiq.execute.runner import ExecutionError, SourceUnavailableError, run

    class _Refusing:
        def execute_arrow(self, sql, timeout_s=None):
            raise duckdb_module._not_read('column "c" of "src"."public"."t" is not read')

        def source_unavailable(self, exc):
            return duckdb_module.unavailable_fault(exc)

    with pytest.raises(ExecutionError) as raised:
        run(_Refusing(), "SELECT c FROM t")
    assert not isinstance(raised.value, SourceUnavailableError)
    assert raised.value.message == "The source rejected this query." and '"c"' in raised.value.source_detail


# ---- the catalogue lock -----------------------------------------------------------------------------------------------

def _holding(lock, exclusive: bool, waiting=None):
    """A thread taking `lock` shared or exclusive (with `waiting`, the call's bound on its wait; none by default) and
    holding it until told: (the thread, set once it holds it, set to give it back, what its wait raised)."""
    held, give, raised = threading.Event(), threading.Event(), []

    def run() -> None:
        try:
            lock.acquire(exclusive, waiting or duckdb_module._Waiting(None, None))
        except BaseException as exc:  # noqa: BLE001 -- each outcome is asserted on by the case
            raised.append(exc)
            return
        held.set()
        give.wait(10)
        lock.release(exclusive)

    thread = threading.Thread(target=run)
    thread.start()
    return thread, held, give, raised


def _until(condition, within_s: float = 5.0) -> bool:
    deadline = time.monotonic() + within_s
    while not condition():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.005)
    return True


def test_a_read_of_the_record_again_waits_for_every_call_between_its_check_and_its_statement():
    lock = duckdb_module._CatalogueLock()
    first, first_held, first_gives, _ = _holding(lock, exclusive=False)
    second, second_held, second_gives, _ = _holding(lock, exclusive=False)
    assert first_held.wait(5) and second_held.wait(5)  # calls hold it shared at once
    again, again_held, again_gives, _ = _holding(lock, exclusive=True)
    assert _until(lambda: lock.waiting() == 1)
    assert not again_held.wait(0.3)  # the read again waits for both
    first_gives.set()
    first.join(5)
    assert not again_held.wait(0.3)
    second_gives.set()
    assert again_held.wait(5)
    again_gives.set()
    for thread in (second, again):
        thread.join(5)


def test_a_call_waits_while_the_record_is_read_again():
    lock = duckdb_module._CatalogueLock()
    again, again_held, again_gives, _ = _holding(lock, exclusive=True)
    assert again_held.wait(5)
    call, call_held, call_gives, _ = _holding(lock, exclusive=False)
    assert not call_held.wait(0.3)
    other, other_held, other_gives, _ = _holding(lock, exclusive=True)
    assert not other_held.wait(0.3)  # one read again at a time
    again_gives.set()
    assert _until(lambda: call_held.is_set() or other_held.is_set())
    assert not (call_held.is_set() and other_held.is_set())
    call_gives.set()
    other_gives.set()
    assert call_held.wait(5) and other_held.wait(5)
    for thread in (again, call, other):
        thread.join(5)


def test_a_call_asking_after_a_read_again_began_waiting_waits_for_it():
    """Writer preference: a call that asks for the lock shared while a read again waits for it goes after that read,
    though only calls holding it shared hold it, so a stream of calls does not keep the record from being read again."""
    lock = duckdb_module._CatalogueLock()
    order: list[str] = []
    first, first_held, first_gives, _ = _holding(lock, exclusive=False)
    assert first_held.wait(5)
    again, again_held, again_gives, _ = _holding(lock, exclusive=True)
    assert _until(lambda: lock.waiting() == 1)
    later, later_held, later_gives, _ = _holding(lock, exclusive=False)
    assert not later_held.wait(0.3)  # held back by the waiting read again
    first_gives.set()
    assert again_held.wait(5)
    order.append("read again")
    assert not later_held.wait(0.3)
    again_gives.set()
    assert later_held.wait(5)
    order.append("later call")
    later_gives.set()
    for thread in (first, again, later):
        thread.join(5)
    assert order == ["read again", "later call"]


@pytest.mark.parametrize("exclusive", [False, True], ids=["a call", "a read again"])
@pytest.mark.parametrize("bound", ["the call's time", "the turn's budget"])
def test_a_call_whose_time_or_budget_runs_out_while_it_waits_is_withheld_holding_nothing(exclusive, bound):
    """A wait for the lock ends as the call's time or its turn's budget does: answered as the source not answering in
    time, its statement never sent, or as the turn's withholding, and the call holds nothing; a read again that gave up
    waiting no longer holds back the calls behind it."""
    lock = duckdb_module._CatalogueLock()
    holder, held, gives, _ = _holding(lock, exclusive=not exclusive)
    assert held.wait(5)
    spent_at = time.monotonic() + 0.3
    waiting = (duckdb_module._Waiting(spent_at, None) if bound == "the call's time"
               else duckdb_module._Waiting(None, lambda: time.monotonic() >= spent_at))
    started = time.monotonic()
    waiter, waiter_held, _, raised = _holding(lock, exclusive, waiting)
    waiter.join(5)
    assert not waiter_held.is_set() and 0.25 < time.monotonic() - started < 10
    expected = NoConnectionInTime if bound == "the call's time" else StatementWithheld
    assert len(raised) == 1 and isinstance(raised[0], expected), raised
    assert lock.waiting() == 0
    if exclusive:  # a call asking now holds it shared beside the holder at once
        call, call_held, call_gives, _ = _holding(lock, exclusive=False)
        assert call_held.wait(1)
        call_gives.set()
        call.join(5)
    gives.set()
    holder.join(5)
    again, again_held, again_gives, _ = _holding(lock, exclusive=True)
    assert again_held.wait(5)  # nothing left held
    again_gives.set()
    again.join(5)


def test_a_thread_holding_the_lock_takes_it_again_and_never_waits_on_itself():
    lock = duckdb_module._CatalogueLock()
    waiting = duckdb_module._Waiting(None, None)
    lock.acquire(False, waiting)
    again, again_held, again_gives, _ = _holding(lock, exclusive=True)
    assert _until(lambda: lock.waiting() == 1)
    lock.acquire(False, waiting)  # shared again, though a read again waits: no deadlock on its own hold
    with pytest.raises(duckdb.PermissionException, match="mnemiq does not send"):
        lock.acquire(True, waiting)  # exclusive while it holds it shared: refused, never left waiting
    lock.release(False)
    assert not again_held.wait(0.3)
    lock.release(False)
    assert again_held.wait(5)
    again_gives.set()
    again.join(5)
    lock.acquire(True, waiting)
    lock.acquire(True, waiting)
    lock.acquire(False, waiting)
    for exclusive in (False, True, True):
        lock.release(exclusive)
    other, other_held, other_gives, _ = _holding(lock, exclusive=True)
    assert other_held.wait(5)
    other_gives.set()
    other.join(5)


def test_each_duckdb_database_has_one_catalogue_lock():
    con, other = duckdb.connect(), duckdb.connect()
    assert duckdb_module._catalogue_lock(con) is duckdb_module._catalogue_lock(con)
    assert duckdb_module._catalogue_lock(con) is not duckdb_module._catalogue_lock(other)


class _Locked:
    """A cursor's stand-in for a call's check and statement on one attached catalog `src`, holding a table `t` whose
    column `c` is of a trusted type, DuckDB's record of it stale until the catalogue is read again where `stale`. Every
    statement is recorded with how this thread held `lock` as it was sent; `plan` names the nodes of every plan."""

    def __init__(self, lock, *, stale: bool = False, plan=("POSTGRES_SCAN",)):
        self.lock, self.stale, self.plan = lock, stale, plan
        self.sql, self.rows = [], []

    def held(self) -> str | None:
        me = threading.get_ident()
        return "exclusive" if self.lock._owner == me else "shared" if self.lock._shared.get(me) else None

    def extract_statements(self, sql):
        return duckdb.connect().extract_statements(sql)

    def execute(self, sql, *args):
        self.sql.append((sql, self.held()))
        if sql.startswith("EXPLAIN (FORMAT JSON) "):
            self.rows = _plan(*(_node(name, Table="t", Projections="c") if name == "POSTGRES_SCAN" else _node(name)
                                for name in self.plan))
        elif sql == duckdb_module._POSTGRES_CATALOGS:
            self.rows = [("src",)]
        elif sql.startswith("SELECT * FROM postgres_query("):
            self.rows = [("public", "t", "c", "enum", None, False, "mood", None, True, None, None)]
        elif sql.startswith("DESCRIBE "):
            cleared = any(sent == duckdb_module._READ_CATALOGUE_AGAIN for sent, _ in self.sql)
            self.rows = [("c", "VARCHAR" if self.stale and not cleared else "ENUM('a')", "YES", None, None, None)]
        else:
            self.rows = []
        return self

    def fetchall(self):
        return self.rows


def _sent_as(cursor: _Locked, statement: str) -> list[str | None]:
    return [held for sql, held in cursor.sql if sql == statement]


@pytest.mark.parametrize(("sql", "held"), [
    ("SELECT c FROM t", "shared"), ("UPDATE t SET c = 'a'", "shared"), ("DELETE FROM t", "shared"),
    ("INSERT INTO t SELECT * FROM t", "shared"), ("EXPLAIN SELECT c FROM t", "shared"),
    ("CALL pg_clear_cache()", "exclusive"), ("ALTER TABLE t ADD COLUMN d int", "exclusive"),
    ("DROP TABLE t", "exclusive"), ("CREATE TABLE u (a int)", "exclusive"), ("PRAGMA version", "shared"),
    ("SET threads = 2", "exclusive"), ("COPY (SELECT c FROM t) TO 'f'", "exclusive")])
def test_a_statement_is_checked_and_sent_holding_the_lock_shared_only_where_it_reads_or_writes_rows(sql, held):
    """Every other statement -- a CALL (`pg_clear_cache` among them), a DDL statement, a SET -- is checked and sent
    holding the lock exclusive: alone. Its check is read from the plan as every statement's is."""
    lock = duckdb_module._CatalogueLock()
    cursor = _Locked(lock, plan=())
    duckdb_module._send(cursor, sql, True, None, lock=lock)
    assert _sent_as(cursor, sql) == [held], cursor.sql
    assert all(how == held for _, how in cursor.sql), cursor.sql  # the check's statements too
    assert lock._owner is None and not lock._shared


def test_a_read_whose_plan_calls_pg_clear_cache_is_checked_again_from_its_start_holding_the_lock_alone():
    lock = duckdb_module._CatalogueLock()
    cursor = _Locked(lock, plan=("POSTGRES_SCAN", "PG_CLEAR_CACHE"))
    sql = "SELECT c FROM t, pg_clear_cache()"
    duckdb_module._send(cursor, sql, True, None, lock=lock)
    plans = [how for statement, how in cursor.sql if statement.startswith("EXPLAIN (FORMAT JSON) ")]
    assert plans == ["shared", "exclusive"], cursor.sql  # planned again once held alone
    assert _sent_as(cursor, sql) == ["exclusive"]


def test_a_call_that_must_have_the_record_read_again_gives_up_its_hold_and_checks_again_from_the_start():
    """The call holds the lock shared through its check; DuckDB's record stale, it gives up its hold, has the record
    read again holding the lock alone, and takes it shared again to check the statement from its plan on and send it --
    never waiting on its own hold. A call that finds the record stale after another call read it again since its hold
    began reads it again no more."""
    lock = duckdb_module._CatalogueLock()
    cursor = _Locked(lock, stale=True)
    duckdb_module._send(cursor, "SELECT c FROM t", True, None, lock=lock)
    again = [i for i, (sql, _) in enumerate(cursor.sql) if sql == duckdb_module._READ_CATALOGUE_AGAIN]
    assert len(again) == 1 and cursor.sql[again[0]][1] == "exclusive", cursor.sql
    assert [how for sql, how in cursor.sql[:again[0]]] == ["shared"] * again[0]
    after = cursor.sql[again[0] + 1:]
    assert after[0][0].startswith("EXPLAIN (FORMAT JSON) ") and all(how == "shared" for _, how in after), after
    assert _sent_as(cursor, "SELECT c FROM t") == ["shared"] and lock.generation == 1

    # A call whose hold began before another call had the record read again sends no read again of its own: the
    # record it found stale has been read again since.
    lock = duckdb_module._CatalogueLock()
    cursor = _Locked(lock)
    with duckdb_module._Hold(lock, duckdb_module._Waiting(None, None), exclusive=False) as hold:
        lock.generation += 1  # as another call's read again since this hold began leaves it
        hold.read_again(cursor)
        assert cursor.sql == [] and cursor.held() == "shared"
        hold.read_again(cursor)  # none since: sent, holding the lock alone
        assert cursor.sql == [(duckdb_module._READ_CATALOGUE_AGAIN, "exclusive")] and lock.generation == 2
    assert lock._owner is None and not lock._shared


def test_a_statement_waiting_for_the_lock_past_its_time_is_not_sent():
    lock = duckdb_module._CatalogueLock()
    holder, held, gives, _ = _holding(lock, exclusive=True)
    assert held.wait(5)
    cursor = _Locked(lock)
    with pytest.raises(NoConnectionInTime):
        duckdb_module._send(cursor, "SELECT c FROM t", True, None, time.monotonic() + 0.2, lock=lock)
    assert cursor.sql == []  # neither the check nor the statement sent
    gives.set()
    holder.join(5)


@pytest.mark.parametrize("timeout_s", [0.3, None], ids=["its own time limit", "no time limit of its own"])
def test_a_call_that_waits_for_the_lock_until_it_may_wait_no_longer_is_answered_as_the_source_not_answering(timeout_s):
    """Through the bounded call: one with a time limit of its own waits for the lock no longer than that, and one
    without no longer than the statement time limit, as it waits to be let in (`Admission`); either then raises
    `NoConnectionInTime`, as a call let in too late does, and never reads as its statement timing out, which it never
    started."""
    con = duckdb.connect()
    lock = duckdb_module._catalogue_lock(con)
    holder, held, gives, _ = _holding(lock, exclusive=True)
    assert held.wait(5)
    started = time.monotonic()
    try:
        with pytest.raises(NoConnectionInTime):
            duckdb_module.execute_rows_bounded(con, "SELECT 1", timeout_s, admission=duckdb_module.Admission(2, 0.3),
                                               checked=True)
        assert time.monotonic() - started < 5
    finally:
        gives.set()
        holder.join(5)
    assert duckdb_module.execute_rows_bounded(con, "SELECT 1", timeout_s, admission=duckdb_module.Admission(2, 0.3),
                                              checked=True) == [(1,)]


class _Turn:
    """A turn's send check (`before_send`) and its `peek`: withholding once `spent`; each send it lets through
    recorded."""

    def __init__(self, spent: bool):
        self.spent, self.sends = spent, 0

    def __call__(self) -> None:
        if self.spent:
            raise StatementWithheld()
        self.sends += 1

    def peek(self) -> bool:
        return self.spent


def test_a_turn_whose_budget_is_spent_sends_none_of_the_checks_reads_and_the_check_records_no_send():
    """The turn's check is read without recording a send before each statement the check sends (its `peek`), so a
    statement the turn withholds sends the source none of the check's reads either; its own check, which records the
    send, is read once, right before the statement, as before."""
    lock = duckdb_module._CatalogueLock()
    spent = _Turn(spent=True)
    cursor = _Locked(lock)
    with pytest.raises(StatementWithheld):
        duckdb_module._send(cursor, "SELECT c FROM t", True, spent, lock=lock)
    assert cursor.sql == [] and spent.sends == 0
    turn = _Turn(spent=False)
    cursor = _Locked(lock)
    duckdb_module._send(cursor, "SELECT c FROM t", True, turn, lock=lock)
    assert turn.sends == 1 and cursor.sql[-1] == ("SELECT c FROM t", "shared")


@pytest.mark.parametrize(("held_s", "answer"), [(0.7, NoConnectionInTime), (0.05, QueryTimedOut)],
                         ids=["held most of the call's time", "held a moment"])
def test_a_call_cut_off_after_waiting_most_of_its_time_for_the_lock_is_answered_as_the_source_not_answering(
        held_s, answer):
    """A call let in at once that waits most of its time for its database's catalogue lock, then has its statement cut
    off at its limit, had too little time left to show anything of the statement's cost: answered as the source not
    answering in time, as one that waited that long to be let in is (`_WAITED_MOST`), never told its query was too
    slow. One that waited a moment and ran out of time on its statement's own work is told so."""
    con = duckdb.connect()
    lock = duckdb_module._catalogue_lock(con)
    holder, held, gives, _ = _holding(lock, exclusive=True)
    assert held.wait(5)
    threading.Timer(held_s, gives.set).start()
    try:
        with pytest.raises(answer):
            duckdb_module.execute_rows_bounded(con, "SELECT sum(i * i) FROM range(100000000000) AS t(i)", 1.0,
                                               admission=duckdb_module.Admission(2, 30), checked=True)
    finally:
        gives.set()
        holder.join(5)


def test_a_call_with_no_time_limit_of_its_own_waits_for_the_lock_no_longer_than_the_statement_time_limit_in_all():
    """Its waits for the lock add up to the bound, not the time since its hold was first asked for: what the check does
    between two waits is no wait."""
    turn = threading.Condition()
    waiting = duckdb_module._Waiting(None, None, 0.3)
    time.sleep(0.4)  # not waiting for the lock: none of the bound spent
    started = time.monotonic()
    with turn, pytest.raises(NoConnectionInTime, match="0.3s it may wait"):
        while True:
            waiting.wait(turn)  # waits, unnotified, until the bound is reached
    assert 0.25 < time.monotonic() - started and 0.25 < waiting.waited[0] < 5


class _WakesLate:
    """The catalogue lock's condition, standing in: each wait on it moves `clock` (the time `time.monotonic()` gives)
    on by `slept` seconds and wakes with the lock free, as a call holding it alone that gave it back while the waiter
    slept on leaves it."""

    def __init__(self, lock, clock: list[float], slept: float):
        self.lock, self.clock, self.slept = lock, clock, slept

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def wait(self, timeout=None) -> bool:
        self.clock[0] += self.slept
        self.lock._owner, self.lock._depth = None, 0
        return True

    def notify_all(self) -> None:
        pass


@pytest.mark.parametrize("sql", ["SELECT c FROM t", "INSERT INTO t SELECT * FROM t", "CALL pg_clear_cache()"])
@pytest.mark.parametrize("bound", ["the call's time", "the statement time limit"])
def test_a_call_that_wakes_past_what_it_may_wait_is_not_let_in_though_the_lock_came_free(monkeypatch, sql, bound):
    """A call waiting for the lock, held alone by another, wakes 2 s later to find it free, past what it may wait: its
    time, 1 s, or, with no time limit of its own, the statement time limit, 1 s: it is answered as the source not
    answering, holding nothing, and nothing of it is sent, whether it asked for the lock shared or alone."""
    clock = [100.0]
    monkeypatch.setattr(duckdb_module, "time", types.SimpleNamespace(monotonic=lambda: clock[0]))
    lock = duckdb_module._CatalogueLock()
    lock._owner, lock._depth = -1, 1  # another thread's hold, alone
    lock._turn = _WakesLate(lock, clock, 2.0)
    cursor = _Locked(lock, plan=())
    with pytest.raises(NoConnectionInTime):
        if bound == "the call's time":
            duckdb_module._send(cursor, sql, True, None, 101.0, lock=lock)
        else:
            duckdb_module._send(cursor, sql, True, None, lock=lock, wait_s=1.0)
    assert cursor.sql == [] and lock._owner is None and not lock._shared and lock._writers == 0

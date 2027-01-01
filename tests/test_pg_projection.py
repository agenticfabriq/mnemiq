"""The check of a statement on an attached PostgreSQL source, without a server: the rule a column is read by
(`mnemiq.adapters.pg_projection`), and how the columns are read from DuckDB's own plan and what the check refuses
before it reads anything (`mnemiq.adapters.duckdb.check_projections`). Its cases on a server are
`tests/test_a_postgresql_column_duckdb_casts_runs_no_role_code.py`'s."""

from __future__ import annotations

import contextlib
import json
import re
import threading
import time
import types
from contextlib import contextmanager

import duckdb
import pytest

import mnemiq.adapters.duckdb as duckdb_module
from mnemiq.adapters import call_locks, pg_projection
from mnemiq.adapters.pg_projection import (STALE, TOO_DEEP, UNHELD_DIGITS, UNTOLD, UNTRUSTED_CAST, UNTRUSTED_OWNER,
                                           ColumnFacts, Part)
from mnemiq.adapters.base import NoConnectionInTime, QueryTimedOut, SourceNotReached
from mnemiq.authz.grants import GrantSet
from mnemiq.execute.runner import StatementWithheld
from mnemiq.sql.decide_write import decide_write
from mnemiq.sql.marks import parse_one
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.qualify import object_key
from mnemiq.sql.scope import table_and_columns_written
from mnemiq.sql.verdict import ApprovedWrite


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
    ("VARCHAR", 25, False, True), ("DOUBLE", 1700, False, True), ("DOUBLE[]", 1700, True, True),
    ("DECIMAL(10,2)", 1700, False, False), ("TIMESTAMP WITH TIME ZONE", 1184, False, True),
    ("STRUCT(x DOUBLE, y DOUBLE)", 600, False, True), ("UINTEGER", 26, False, True),
    ("VARCHAR", 23, False, False), ("INTEGER", 23, True, False), ("INTEGER[]", 23, False, False),
    ("BIGINT", 23, False, False), ("VARCHAR", 1700, False, False), ("TIMESTAMP", 1184, False, False)])
def test_duckdbs_record_of_a_built_in_column_reads_uncast_only_as_duckdb_reads_its_type(recorded, oid, array, reads):
    """The built-in types DuckDB 1.5.4 reads with no cast, as it records them (pinned against DuckDB on a server by
    `test_duckdb_reads_with_no_cast_exactly_the_built_in_types_the_check_reads_as_they_are`)."""
    assert pg_projection.reads_uncast(recorded, f"builtin:{oid}", array) is reads


@pytest.mark.parametrize(("recorded", "array", "text"), [
    ("VARCHAR", False, True), ("VARCHAR[]", True, True), ("VARCHAR[][]", True, True), ("VARCHAR[]", False, False),
    ("VARCHAR", True, False), ("DECIMAL(10,2)", False, False), ("DOUBLE[]", False, False), ("DECIMAL(10,2)[]", True, False),
    ("ENUM('VARCHAR')", False, False)])
def test_a_record_is_text_only_where_it_says_so_for_as_many_levels_as_the_type_has(recorded, array, text):
    facts = ColumnFacts(found=True, of_an_array=array)
    assert pg_projection.recorded_as_text(recorded, facts) is text


@pytest.mark.parametrize(("digits", "recorded"), [
    ((10, 2), "DECIMAL(10,2)"), ((1, 0), "DECIMAL(1,0)"), ((2, 5), "DECIMAL(2,5)"), ((18, 18), "DECIMAL(18,18)"),
    ((19, 19), "DECIMAL(19,19)"), ((19, 38), "DECIMAL(19,38)"), ((38, 0), "DECIMAL(38,0)"),
    ((38, 38), "DECIMAL(38,38)"), ((39, 0), "DOUBLE"), ((39, -2), "DOUBLE"), ((39, 39), "DOUBLE"),
    ((1000, 1000), "DOUBLE"), ((1000, -1000), "DOUBLE"), ((18, 19), None), ((10, 38), None), ((38, 39), None),
    ((38, 256), None), ((3, 1000), None), ((38, -1), None), ((18, -1), None), ((3, -1000), None),
    ((38, 2), "DECIMAL(38,2)"), ((39, 2), "DOUBLE"), ((300, 256), "DOUBLE"), ((3, -2), None), ((4, 18), None),
    ((4, 19), None), ((18, 38), None), ((19, 39), None), ((38, -1000), None), (None, "DOUBLE")])
def test_a_numeric_is_recorded_by_the_digits_its_type_modifier_holds(digits, recorded):
    """Read by that record alone, a column and an array; and one of digits DuckDB has no decimal for by none, which no
    reading of the catalogue again would mend."""
    modifier = -1 if digits is None else ((digits[0] << 16) | (digits[1] & 0x7FF)) + 4  # as PostgreSQL makes it
    assert pg_projection.numeric_reading(modifier) == recorded
    for array in (False, True):
        facts, levels = ColumnFacts(found=True, uncast="builtin:1700", of_an_array=array, modifier=modifier), "[]" * array
        for record in ("DOUBLE", "DECIMAL(10,2)", "DECIMAL(10,3)", "DECIMAL(38,0)", recorded or "VARCHAR"):
            expected = UNHELD_DIGITS if recorded is None else None if record == recorded else STALE
            assert pg_projection.refusal_reason(facts, record + levels, frozenset()) == expected, (record, array)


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
    (ColumnFacts(found=True, uncast="builtin:1700", owners_trusted=False), "DOUBLE", frozenset(), None),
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
    rows = [("public", "t", "a", None, None, -1, 90, False, "d_mood", None, True, None, None),
            ("public", "t", "a", None, None, -1, 90, False, "d_mood", None, True, VARCHAR, 17),
            ("public", "t", "a", None, None, -1, 90, False, "d_mood", None, True, BYTEA, 18),
            ("other", "t", "a", "enum", None, -1, 70, True, "_mood", "mood", False, None, None),
            ("other", "t", "n", None, 23, -1, 23, False, "int4", None, False, None, None),
            ("other", "t", "m", None, 1043, 14, 1043, True, "_varchar", "varchar", False, None, None),
            ("other", "t", "d", None, 1700, 655366, 1700, False, "numeric", None, False, None, None),
            ("other", "t", "k", "composite", None, -1, 71, False, "pair", None, False, None, None),
            ("other", "t", "l", "enum", None, -1, 72, False, "point", None, False, None, None),
            ("other", "t", "r", None, None, -1, 16384, True, "_r", "r", False, None, None),
            ("other", "t", "i", None, None, -1, 16383, False, "inet", None, False, None, None)]
    facts = pg_projection.facts_from_rows(rows)
    assert facts == {
        ("public", "t", "a"): ColumnFacts(
            found=True, owners_trusted=True, cast_functions=frozenset({(VARCHAR, 17), (BYTEA, 18)}), type_name="d_mood"),
        ("other", "t", "a"): ColumnFacts(
            found=True, uncast="enum", of_an_array=True, made_as=70, type_name="_mood"),
        # a built-in type's mark, made of its oid as the source gives it, a number
        ("other", "t", "n"): ColumnFacts(found=True, uncast="builtin:23", type_name="int4"),
        ("other", "t", "m"): ColumnFacts(
            found=True, uncast="builtin:1043", of_an_array=True, modifier=14, type_name="_varchar"),
        ("other", "t", "d"): ColumnFacts(found=True, uncast="builtin:1700", modifier=655366, type_name="numeric"),
        ("other", "t", "k"): ColumnFacts(found=True, uncast="composite", made_as=71, type_name="pair"),
        ("other", "t", "l"): ColumnFacts(found=True, uncast="enum", made_as=72, type_name="point"),
        # a type a later object made is known by its oid too
        ("other", "t", "r"): ColumnFacts(found=True, of_an_array=True, made_as=16384, type_name="_r"),
        ("other", "t", "i"): ColumnFacts(found=True, type_name="inet")}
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
    rows = [("public", "t", "c", uncast, native, -1, 70, array, type_name, element_name, False, VARCHAR_ARRAY, 7),
            ("public", "t", "s", uncast, native, -1, 70, array, type_name, element_name, True, VARCHAR, 7)]
    facts = pg_projection.facts_from_rows(rows)
    role, trusted = facts[("public", "t", "c")], facts[("public", "t", "s")]
    assert role == ColumnFacts(
        found=True, of_an_array=array, cast_functions=_casts(7, to=VARCHAR_ARRAY), type_name=type_name)
    reading = "ENUM('a')" if uncast == "enum" else "STRUCT(a INTEGER)"
    for recorded in (reading, reading + "[]", "VARCHAR", "VARCHAR[]"):
        assert pg_projection.refusal_reason(role, recorded, frozenset()) == UNTRUSTED_OWNER, recorded
        assert pg_projection.refusal_reason(trusted, recorded, frozenset({7})) == UNTRUSTED_CAST, recorded
        assert pg_projection.refusal_reason(trusted, recorded, frozenset()) is None, recorded
    # plainly named, the same column is read as DuckDB's record of it reads it
    plain = pg_projection.facts_from_rows([("public", "t", "c", uncast, native, -1, 70, array, "zz" if not array else "_zz",
                                            "zz" if array else None, False, None, None)])[("public", "t", "c")]
    assert pg_projection.refusal_reason(plain, reading + ("[]" if array else ""), frozenset()) is None
    assert pg_projection.refusal_reason(plain, "VARCHAR[]", frozenset()) == STALE


def test_the_same_facts_are_written_alike_in_whatever_order_the_source_gives_them():
    """What is known of a type's record is kept by how its facts are written (`_Stale.pair`)."""
    rows = [("public", "t", "c", None, None, -1, 20000, False, "own", None, True, VARCHAR, oid) for oid in (16400, 16406)]
    assert len({repr({(VARCHAR, oid) for *_, oid in order}) for order in (rows, rows[::-1])}) == 2  # a set of them is not
    assert len({repr(pg_projection.facts_from_rows(order)) for order in (rows, rows[::-1])}) == 1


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


# What types are made of, by oid: 70 an enum, 71 a composite of a text, an integer, an array of 70, a numeric and a
# point, 72 of 71 and an array of it, 73 a domain over an integer, 74 of an integer and an inet, 75 of a name, 76 of a
# 73, 77 of a range and an array of it, 78 of the array, 80 of 79, an enum of no label, 81 a domain over
# 70, 82 of an integer and an 81, 83 of a 74, 84 a domain over 74, 85 of an 84, 86 of an int2vector,
# 87 of an array of text, 88 of a 70 named as DuckDB names an enum's labels.
MADE = {
    70: [Part("low", None), Part("high", None)],
    71: [Part("a", 25), Part("b", 23), Part("m", 70, True), Part("n", 1700), Part("p", 600)],
    72: [Part("i", 71), Part("is", 71, True)], 73: [Part(None, 23)],
    74: [Part("a", 23), Part("i", 869)], 75: [Part("n", 19, textual=True)], 76: [Part("d", 73)],
    77: [Part("w", 90), Part("ws", 90, True)], 78: [Part("ws", 90, True)], 80: [Part("e", 79)], 81: [Part(None, 70)],
    82: [Part("a", 23), Part("d", 81)], 83: [Part("c", 74)], 84: [Part(None, 74)], 85: [Part("d", 84)],
    86: [Part("a", 23), Part("v", 21, True)], 87: [Part("ts", 25, True, textual=True)], 88: [Part("values", 70)]}


@pytest.mark.parametrize(("oid", "recorded", "reason"), [
    (70, "ENUM('low', 'high')", None), (70, "ENUM('high', 'low')", STALE), (70, "ENUM('low')", STALE),
    (71, "STRUCT(a VARCHAR, b INTEGER, m ENUM('low', 'high')[], n DOUBLE, p STRUCT(x DOUBLE, y DOUBLE))", None),
    (71, "STRUCT(b VARCHAR, a INTEGER, m ENUM('low', 'high')[], n DOUBLE, p STRUCT(x DOUBLE, y DOUBLE))", STALE),
    (71, "STRUCT(a VARCHAR, b BIGINT, m ENUM('low', 'high')[], n DOUBLE, p STRUCT(x DOUBLE, y DOUBLE))", STALE),
    (71, "STRUCT(a VARCHAR, b INTEGER, m ENUM('low')[], n DOUBLE, p STRUCT(x DOUBLE, y DOUBLE))", STALE),
    (71, "STRUCT(a VARCHAR, b INTEGER, m ENUM('low', 'high'), n DOUBLE, p STRUCT(x DOUBLE, y DOUBLE))", STALE),
    (71, "STRUCT(a VARCHAR, b INTEGER, m ENUM('low', 'high')[], n DOUBLE)", STALE),
    (71, "STRUCT(a VARCHAR, b INTEGER, m ENUM('low', 'high')[], n DOUBLE, p DOUBLE[])", STALE),
    (71, "ENUM('low', 'high')", STALE), (70, "STRUCT(low VARCHAR, high VARCHAR)", STALE),
    (72, "STRUCT(i STRUCT(a INTEGER), \"is\" STRUCT(a INTEGER)[])", STALE),
    (72, "STRUCT(i INTEGER, \"is\" INTEGER[])", STALE),
    # a field recorded as text: as it is sent, or as DuckDB records what it does not know or find, the rest compared still
    (75, "STRUCT(n VARCHAR)", None), (75, "STRUCT(n INTEGER)", STALE), (76, "STRUCT(d INTEGER)", None),
    (82, "STRUCT(a INTEGER, d ENUM('low', 'high'))", None), (72, "STRUCT(i VARCHAR, \"is\" VARCHAR[])", UNTOLD),
    (74, "STRUCT(a INTEGER, i VARCHAR)", UNTOLD), (74, "STRUCT(i INTEGER, a VARCHAR)", STALE),
    (74, "STRUCT(a INTEGER, i INTEGER)", STALE), (74, "STRUCT(a VARCHAR, i VARCHAR)", STALE),
    (71, "STRUCT(a VARCHAR, b INTEGER, m VARCHAR, n DOUBLE, p STRUCT(x DOUBLE, y DOUBLE))", UNTOLD),
    (71, "STRUCT(a VARCHAR, b INTEGER, m VARCHAR, n DOUBLE, p VARCHAR)", STALE),
    (76, "STRUCT(d VARCHAR)", UNTOLD), (76, "STRUCT(d BIGINT)", STALE), (80, "STRUCT(e VARCHAR)", UNTOLD),
    (80, "STRUCT(e ENUM('low'))", STALE), (82, "STRUCT(a INTEGER, d ENUM('low'))", STALE),
    (82, "STRUCT(a INTEGER, d VARCHAR)", UNTOLD), (82, "STRUCT(a INTEGER, d DATE)", STALE),
    (83, "STRUCT(c STRUCT(a INTEGER))", STALE), (83, "STRUCT(c STRUCT(a INTEGER, i VARCHAR))", UNTOLD),
    (85, "STRUCT(d STRUCT(a INTEGER, i VARCHAR))", UNTOLD), (86, "STRUCT(a INTEGER, v VARCHAR)", UNTOLD),
    (86, "STRUCT(a INTEGER, v SMALLINT[])", None),
    # as a column recorded as text itself, which is read through a cast, and of a type of no parts made later
    (70, "VARCHAR", STALE), (72, "VARCHAR", STALE),
    (77, "STRUCT(w VARCHAR, ws VARCHAR)", UNTOLD), (77, "STRUCT(w VARCHAR)", STALE),
    (78, "STRUCT(ws VARCHAR[])", UNTOLD), (78, "STRUCT(ws VARCHAR)", UNTOLD), (87, "STRUCT(ts VARCHAR[])", None),
    (87, "STRUCT(ts VARCHAR)", UNTOLD), (88, "ENUM('low', 'high')", STALE), (88, "STRUCT(values ENUM('low', 'high'))", None)])
def test_a_record_of_an_enum_or_a_composite_is_compared_by_all_the_type_is_made_of(oid, recorded, reason):
    record = duckdb.sqltype(recorded)
    for listed in (record, duckdb.list_type(record), duckdb.list_type(duckdb.list_type(record))):
        facts = ColumnFacts(found=True, made_as=oid, of_an_array=listed is not record)
        assert pg_projection.made_reason(listed, facts, MADE) == reason


class _Asked(dict):
    """What types are made of, counting how often it is asked."""

    asked = 0

    def get(self, *args):
        self.asked += 1
        return super().get(*args)

    def __getitem__(self, key):
        self.asked += 1
        return super().__getitem__(key)


def test_a_type_met_at_many_places_is_compared_once():
    """A type whose two fields are of one whose two fields are of one, and so on: 2 ** 14 places in the record."""
    made = _Asked({i: [Part("a", i + 1), Part("b", i + 1)] for i in range(20000, 20014)} | {20014: [Part("n", 23)]})
    record, wrong = duckdb.struct_type({"n": "INTEGER"}), duckdb.struct_type({"n": "BIGINT"})
    for _ in range(14):
        record, wrong = duckdb.struct_type({"a": record, "b": record}), duckdb.struct_type({"a": record, "b": wrong})
    facts = ColumnFacts(found=True, made_as=20000)
    assert pg_projection.made_reason(record, facts, made) is None and made.asked == 15
    assert pg_projection.made_reason(wrong, facts, made) == STALE and made.asked <= 15 + 2 * 15


class _Record:
    """DuckDB's record of a composite, which fails once its text is asked for, as long as its places are many, or its
    fields a tenth time."""

    id = "struct"

    def __init__(self, **children) -> None:
        self._children, self._asked = list(children.items()), 0

    @property
    def children(self) -> list:
        self._asked += 1
        assert self._asked < 10, "the record was gone through again"
        return self._children

    def __str__(self) -> str:
        raise AssertionError("the record was written out")


def test_a_record_of_as_many_places_as_no_text_holds_is_compared():
    """2 ** 60 places, of a type at each of 60 levels."""
    made = _Asked({i: [Part("a", i + 1), Part("b", i + 1)] for i in range(20000, 20060)} | {20060: [Part("n", 23)]})
    record = _Record(n=duckdb.sqltypes.INTEGER)
    for _ in range(60):
        record = _Record(a=record, b=record)
    assert pg_projection.made_reason(record, ColumnFacts(found=True, made_as=20000), made) is None and made.asked == 61


@pytest.mark.parametrize("arrays", [False, True])
def test_types_within_one_another_are_compared_to_a_depth(arrays):
    """An array of a type is no further type: a composite holding an array of a composite is two."""
    made = {i: [Part("v", i + 1, arrays)] for i in range(20000, 20200)} | {20200: [Part("v", 23)]}
    records = [duckdb.struct_type({"v": "INTEGER"})]
    while len(records) < 201:
        records.append(duckdb.struct_type({"v": duckdb.list_type(records[-1]) if arrays else records[-1]}))
    for levels, reason in ((1, None), (99, None), (100, TOO_DEEP), (200, TOO_DEEP)):
        facts = ColumnFacts(found=True, made_as=20201 - levels)
        assert pg_projection.made_reason(records[levels - 1], facts, made) == reason, levels
        assert pg_projection.made_reason(records[levels], facts, made) == (STALE if levels < 100 else TOO_DEEP), levels
    both = made | {20301: [Part("deep", 20001), Part("n", 23)]}  # and a field that is not the source's settles it
    record = duckdb.struct_type({"deep": records[199], "n": "BIGINT"})
    assert pg_projection.made_reason(record, ColumnFacts(found=True, made_as=20301), both) == STALE


def test_a_numeric_is_held_where_the_power_of_ten_cut_to_its_integer_is_past_its_values():
    """The kinds of a scale DuckDB's decimal has that are not held are these, each of a scale past its precision."""
    kinds = [(p, s) for p in range(1, 39) for s in range(0, (18 if p <= 18 else 38) + 1)]
    reads = {(p, s): pg_projection.numeric_reading((p << 16 | s) + 4) for p, s in kinds}
    assert [kind for kind in kinds if reads[kind] is None] == [
        (p, s) for p in (1, 2, 3) for s in (16, 17, 18)] + [(4, 12), (4, 16), (4, 17), (4, 18), (9, 14)]
    assert all(read in (None, f"DECIMAL({p},{s})") for (p, s), read in reads.items())


def test_a_type_recorded_as_an_enum_or_a_composite_is_compared_by_what_it_is_made_of():
    """A domain over a composite, one over an integer, a range, which is made of nothing, and a domain over an array of
    the composite. An array's record is a list, and a list the record of no composite."""
    made = {20000: [Part(None, 20001)], 20001: [Part("x", 23)], 20002: [Part(None, 23)], 20004: [Part(None, 20001, True)]}
    record = duckdb.struct_type({"x": "INTEGER"})
    for oid, alone, listed in ((20000, None, STALE), (20002, STALE, STALE), (20003, STALE, STALE), (20004, STALE, None)):
        facts = ColumnFacts(found=True, made_as=oid)
        assert pg_projection.made_reason(record, facts, made) == alone, oid
        assert pg_projection.made_reason(duckdb.list_type(record), facts, made) == listed, oid
        an_array = ColumnFacts(found=True, made_as=oid, of_an_array=True)
        assert pg_projection.made_reason(duckdb.list_type(record), an_array, made) == alone, oid
    assert pg_projection.made_reason(duckdb.sqltype("ENUM('x')"), ColumnFacts(found=True, made_as=20000), made) == STALE


def test_a_type_met_at_many_places_is_taken_once_into_what_it_is_known_by():
    """A type whose two fields are of one whose two fields are of one, and so on, 12 levels of it."""
    made = _Asked({i: [Part("a", i + 1), Part("b", i + 1, True)] for i in range(20000, 20012)} | {20012: [Part("n", 23)]})
    assert len(pg_projection.all_made_of(20000, made)) == 13 and made.asked == 2 * 13


def test_a_type_is_known_by_all_it_is_made_of_at_every_level():
    """A label of an enum, two composites down, by a field recorded as text among them."""
    assert pg_projection.all_made_of(72, MADE) != pg_projection.all_made_of(72, MADE | {70: [Part("low", None)]})
    assert pg_projection.all_made_of(85, MADE) != pg_projection.all_made_of(85, MADE | {74: [Part("a", 23)]})
    assert pg_projection.all_made_of(72, MADE) == pg_projection.all_made_of(72, MADE | {74: [Part("a", 23)]})


@pytest.mark.parametrize(("oid", "name"), [(601, "lseg"), (602, "path"), (603, "box"), (604, "polygon"), (628, "line"),
                                           (718, "circle")])
def test_a_field_of_a_geometric_type_is_read_by_a_record_of_its_numbers_alone(oid, name):
    """Of a composite's geometric field and one of an array of it, DuckDB 1.5.4 records a list of numbers, and a list of
    those: by any other record the column is read again."""
    made = {70: [Part("g", oid, type_name=name), Part("gs", oid, True, type_name=f"_{name}")]}
    for recorded, reason in (("STRUCT(g DOUBLE[], gs DOUBLE[][])", None), ("STRUCT(g DOUBLE, gs DOUBLE[][])", STALE),
                             ("STRUCT(g STRUCT(x DOUBLE, y DOUBLE), gs DOUBLE[][])", STALE),
                             ("STRUCT(g DOUBLE[], gs DOUBLE[])", STALE)):
        facts = ColumnFacts(found=True, made_as=70)
        assert pg_projection.made_reason(duckdb.sqltype(recorded), facts, made) == reason, recorded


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
    for node in ("PG_CLEAR_CACHE", "PG_INSERT", "PG_DELETE"):  # none reads a table itself
        assert duckdb_module.projected_scans(_Planned(_plan(_node(node, Projections="one"))), "SELECT 1") == []


@pytest.mark.parametrize("node", ["POSTGRES_QUERY", "CREATE_VIEW", "CREATE_MACRO"])
def test_a_plan_that_reads_the_source_where_its_scans_do_not_show_it_is_refused(node):
    """A query `postgres_query` sends as written, and one kept in a view or a macro of DuckDB's for a later statement."""
    with pytest.raises(duckdb.PermissionException):
        duckdb_module.projected_scans(_Planned(_plan(_node("FILTER", [_node(node, Projections="one")]))), "SELECT 1")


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

    FACTS = [("public", "t", "c", None, None, -1, 90, False, "d_int", None, True, None, None),
             ("other", "t", "c", None, None, -1, 91, False, "d_mood", None, False, None, None)]

    def __init__(self, described_after: int | None):
        self.sql, self.rows, self.described_after = [], [], described_after

    def execute(self, sql, *args):
        self.sql.append(sql)
        cleared = self.sql.count(duckdb_module._READ_CATALOGUE_AGAIN)
        if sql.startswith("EXPLAIN (FORMAT JSON) "):
            self.rows = _plan(_node("POSTGRES_SCAN", Table="t", Projections="c"))
        elif sql == duckdb_module._POSTGRES_CATALOGS:
            self.rows = [("src",)]
        elif sql == "SELECT system.main.current_setting('search_path')":
            self.rows = [("src.public",)]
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
    column `c` is of a trusted type, the source's own record of it `live` (a built-in type's oid, or a type DuckDB reads
    through a cast) and DuckDB's record VARCHAR until DuckDB has read the source's catalogue again, then `again`. Every
    statement is recorded."""

    def __init__(self, catalogs: list[str], live: int | None = None, again: str = "VARCHAR"):
        self.sql, self.rows, self.catalogs, self.live, self.again = [], [], catalogs, live, again

    def execute(self, sql, *args):
        self.sql.append(sql)
        if sql.startswith("EXPLAIN (FORMAT JSON) "):
            self.rows = _plan(_node("POSTGRES_SCAN", Table="t", Projections="c"))
        elif sql == duckdb_module._POSTGRES_CATALOGS:
            self.rows = [(catalog,) for catalog in self.catalogs]
        elif sql == duckdb_module._RECORDED_NAMES:
            self.rows = [(self.catalogs[0], "t", "public")]
        elif sql.startswith("SELECT * FROM postgres_query("):
            self.rows = [("public", "t", "c", None, self.live, -1, self.live or 869, False,
                          "int4" if self.live else "inet", None, True, None, None)]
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
    # A table of no such digits, by the name the statement gives it: DuckDB's whole record is not read for them.
    assert "DESCRIBE SELECT * FROM t" in untimed.sql and duckdb_module._RECORDED_DECIMALS not in untimed.sql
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
    """A column of an integer DuckDB recorded as another type: the check has DuckDB read the source's catalogue again,
    and reads the facts again after. Each of the check's reads is bounded and the bound lifted right after it, nothing
    sent between, so DuckDB's own reads of the catalogue -- in its plan, and in its record of each attached catalog --
    run under no bound of the check's."""
    (statement,) = duckdb.connect().extract_statements("SELECT c FROM t")
    cursor = _Timed(["fa", "fb"], live=23, again="INTEGER")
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
    ('EXPLAIN (FORMAT JSON) (SELECT "analyze" FROM t)', False), ("EXPLAIN (VALUES (1))", False),
    ("EXPLAIN (VALUES (1)) UNION ALL (SELECT 2)", False), ("EXPLAIN ( /* c */ values (1)) UNION SELECT 2", False),
    ("EXPLAIN (FORMAT JSON) (VALUES (1))", False), ("EXPLAIN (SELECT x FROM t) UNION ALL (SELECT 2)", False),
    ("EXPLAIN (WITH y AS (TABLE t) SELECT * FROM y) UNION ALL (TABLE t)", False), ("EXPLAIN ((SELECT 1)) LIMIT 1", False)])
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
        cursor = _Planned(_plan(_node("DUMMY_SCAN")))
        duckdb_module.check_projections(cursor, statement)
        off, plan, on = cursor.sql  # planned once, DuckDB's optimiser off for it, and nothing read
        assert (off, on) == ("PRAGMA disable_optimizer", "PRAGMA enable_optimizer")
        assert {key for key, _ in explaining.execute(plan).fetchall()} == {"physical_plan"}  # what the EXPLAIN explains
        assert text.endswith(plan.removeprefix("EXPLAIN (FORMAT JSON) "))


QUERY_WORDS = ["DESC", "DESCRIBE", "FROM", "PIVOT", "PIVOT_LONGER", "PIVOT_WIDER", "SELECT", "SHOW", "SUMMARIZE", "TABLE",
               "UNPIVOT", "VALUES", "WITH"]


@pytest.mark.parametrize("word", QUERY_WORDS)
def test_a_word_a_query_in_parentheses_begins_with_is_no_explain_option(word):
    """The parenthesized group after EXPLAIN is read as the query it explains, not as its options, where it begins with
    one of these words, each of which DuckDB reserves, or takes for no option."""
    assert sorted(duckdb_module._QUERY_WORDS) == QUERY_WORDS
    error, why = ((duckdb.NotImplementedException, "Unimplemented explain type: values") if word == "VALUES" else
                  (duckdb.ParserException, "syntax error"))
    with pytest.raises(error, match=why):
        duckdb.connect().extract_statements(f"EXPLAIN ({word}) SELECT 1")
    with pytest.raises(error, match=why):
        duckdb.connect().extract_statements(f'EXPLAIN ({word}, "analyze") SELECT 1')


def test_the_words_a_query_in_parentheses_begins_with_are_all_there():
    """Of every keyword of DuckDB's, those one of these can follow in parentheses, as DuckDB's parser reads them."""
    con, begins = duckdb.connect(), set()
    for word, in con.execute("SELECT DISTINCT upper(keyword_name) FROM duckdb_keywords()").fetchall():
        for rest in ("t", "(1)", "1", "t ON x", "t ON x INTO NAME n VALUE v", "x AS (SELECT 1) SELECT 1", "INTO t VALUES (1)",
                     "FROM t", "t SET x = 1", "TABLES", "t USING count(*)", "* FROM t", ""):
            with contextlib.suppress(duckdb.Error):
                begins |= {word} if con.extract_statements(f"EXPLAIN ({word} {rest})") else set()
    assert sorted(begins) == QUERY_WORDS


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
            self.rows = [("public", "t", "c", None, 23, -1, 23, False, "int4", None, True, None, None)]
        elif sql.startswith("DESCRIBE "):
            cleared = any(sent == duckdb_module._READ_CATALOGUE_AGAIN for sent, _ in self.sql)
            self.rows = [("c", "VARCHAR" if self.stale and not cleared else "INTEGER", "YES", None, None, None)]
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
    assert plans == ["shared"] * 2 + ["exclusive"] * 2, cursor.sql  # planned again once held alone, twice each time
    assert _sent_as(cursor, sql) == ["exclusive"]


def test_what_is_known_of_the_record_is_forgotten_after_each_statement_of_a_string_that_may_have_changed_it():
    """The string is one hold of the lock, so what it is known by does not wait for the hold's end."""
    lock, known = duckdb_module._CatalogueLock(), []

    class _Asked(_Locked):
        def execute(self, sql, *args):
            if sql.startswith("EXPLAIN (FORMAT JSON) "):  # the check of a statement begins; it learns it
                known.append(lock.record_held)
                lock.record_held = True
            return super().execute(sql, *args)

    duckdb_module._send(_Asked(lock, plan=()), "SELECT 1; CALL pg_clear_cache(); SELECT 2", True, None, lock=lock)
    # of the two plans of each check, the first begins it; each held exclusive: any of them may have changed it
    assert known == [False, True] * 3, known
    assert lock.record_held is False
    cursor = _Locked(lock)
    with duckdb_module._Hold(lock, duckdb_module._Waiting(None, None), exclusive=True) as hold:
        lock.record_held = True
        hold.read_again(cursor)
        assert lock.record_held is False


def test_a_later_statement_whose_plan_calls_pg_clear_cache_waits_for_no_other_call():
    """Its call holds what the statements before it read (`_Locks`): it holds the lock alone where no other call holds it,
    and is refused at once where one does."""
    lock = duckdb_module._CatalogueLock()
    cursor = _Locked(lock, plan=("POSTGRES_SCAN", "PG_CLEAR_CACHE"))
    locks = call_locks._Locks(duckdb.connect(), cursor, (), lock, duckdb_module._Waiting(None, None))
    locks.statement(duckdb.StatementType.SELECT, later=True)
    (statement,) = duckdb.connect().extract_statements("SELECT c FROM t, pg_clear_cache()")

    def check() -> None:
        with duckdb_module._Hold(lock, duckdb_module._Waiting(None, None), exclusive=False) as hold:
            duckdb_module.check_projections(duckdb_module._Bounded(cursor, None, None, {}, locks), statement, hold)

    with pytest.raises(duckdb_module._CheckAgain):
        check()
    holder, held, gives, _ = _holding(lock, exclusive=False)
    assert held.wait(5)
    started = time.monotonic()
    with pytest.raises(duckdb.PermissionException, match="may be sent again"):
        check()
    assert time.monotonic() - started < 1
    gives.set()
    holder.join(5)
    assert lock._owner is None and not lock._shared


def test_a_call_that_runs_out_of_time_as_it_begins_again_is_answered_as_the_source_not_answering():
    class _NeverGiven:
        """A call's locks that are not to be had, its time running out as its transaction begins again."""

        gave_way = False

        def statement(self, kind, later) -> None:
            pass

        def ready(self, cursor, text) -> None:
            raise call_locks._BeginAgain()

        def give_back(self) -> None:
            raise duckdb.InterruptException("INTERRUPT Error: Interrupted!")

        def ran_out(self, exc) -> NoConnectionInTime:
            return NoConnectionInTime("until its time ran out")

    lock = duckdb_module._CatalogueLock()
    with pytest.raises(NoConnectionInTime, match="until its time ran out"):
        duckdb_module._send(_Locked(lock), "SELECT c FROM t", True, None, lock=lock, locks=_NeverGiven())


@pytest.mark.parametrize("sql", ["CREATE VIEW made AS SELECT 1 AS id", "CREATE TEMP VIEW made AS SELECT 1 AS id",
                                 "CREATE OR REPLACE MACRO made(x) AS x + 1", "CREATE MACRO made() AS TABLE SELECT 1 AS id"])
def test_no_view_or_macro_is_made_that_a_later_statement_could_read_by(sql):
    con, admission = duckdb.connect(), duckdb_module.Admission(1, 5)
    with pytest.raises(duckdb.PermissionException):
        duckdb_module.execute_rows_bounded(con, sql, 5, (), admission, checked=True)
    assert con.execute("SELECT count(*) FROM duckdb_functions() WHERE NOT internal").fetchone() == (0,)
    assert con.execute("SELECT count(*) FROM duckdb_views() WHERE NOT internal").fetchone() == (0,)


def test_a_string_of_statements_is_one_hold_of_the_lock_exclusive_where_one_of_them_has_to_be():
    for sql, held in (("SELECT c FROM t; SELECT c FROM t", "shared"),
                      ("SELECT c FROM t; CALL pg_clear_cache(); SELECT c FROM t", "exclusive")):
        lock, taken = duckdb_module._CatalogueLock(), []
        acquire = lock.acquire
        lock.acquire = lambda exclusive, waiting, take=acquire, to=taken: (to.append(exclusive), take(exclusive, waiting))
        cursor = _Locked(lock, plan=())
        duckdb_module._send(cursor, sql, True, None, lock=lock)
        assert taken == [held == "exclusive"] and all(how == held for _, how in cursor.sql), (taken, cursor.sql)
        assert lock._owner is None and not lock._shared


def test_a_call_that_must_have_the_record_read_again_gives_up_its_hold_and_checks_again_from_the_start():
    """The call holds the lock shared through its check; DuckDB's record stale, it gives up its hold -- never waiting
    on its own --, has the record read again holding the lock alone, and holds it alone until it has checked the
    statement again from its plan on, so the record it checks is the one DuckDB made for it; the statement it sends
    holding it shared. A call that finds the record stale after another call read it again since its hold began looks at
    that record first."""
    lock = duckdb_module._CatalogueLock()
    cursor = _Locked(lock, stale=True)
    duckdb_module._send(cursor, "SELECT c FROM t", True, None, lock=lock)
    again = [i for i, (sql, _) in enumerate(cursor.sql) if sql == duckdb_module._READ_CATALOGUE_AGAIN]
    assert len(again) == 1 and cursor.sql[again[0]][1] == "exclusive", cursor.sql
    assert [how for sql, how in cursor.sql[:again[0]]] == ["shared"] * again[0]
    after = cursor.sql[again[0] + 1:]
    # from its first plan on, DuckDB's optimiser off for it
    assert [sql for sql, _ in after[:3]] == ["PRAGMA disable_optimizer", "EXPLAIN (FORMAT JSON) SELECT c FROM t",
                                             "PRAGMA enable_optimizer"], after
    assert after[-1] == ("SELECT c FROM t", "shared"), after
    assert len(after) > 3 and all(how == "exclusive" for _, how in after[:-1]), after
    assert lock.generation == 1 and lock._owner is None and not lock._shared

    # A call whose hold began before another call had the record read again sends no read again of its own: the
    # record it found stale has been read again since.
    lock = duckdb_module._CatalogueLock()
    cursor = _Locked(lock)
    with duckdb_module._Hold(lock, duckdb_module._Waiting(None, None), exclusive=False) as hold:
        lock.generation += 1  # as another call's read again since this hold began leaves it
        assert hold.read_again(cursor) is True  # that call's record, which no other changes from here on
        assert cursor.sql == [] and cursor.held() == "exclusive"
        assert hold.read_again(cursor) is False  # its own: sent, holding the lock alone
        assert hold.read_again(cursor) is False
        assert cursor.sql == [(duckdb_module._READ_CATALOGUE_AGAIN, "exclusive")] * 2 and lock.generation == 3
        assert cursor.held() == "exclusive"
    assert lock._owner is None and not lock._shared


def test_a_hold_made_exclusive_for_the_check_is_shared_again_once_it_is_done_with_no_call_between():
    lock = duckdb_module._CatalogueLock()
    cursor = _Locked(lock)
    within = duckdb_module._Waiting(time.monotonic() + 2, None)
    with duckdb_module._Hold(lock, within, exclusive=False) as hold:
        hold.checked()  # nothing read again: held shared throughout
        assert cursor.held() == "shared"
        hold.read_again(cursor)
        another, another_held, another_gives, _ = _holding(lock, exclusive=True)
        assert _until(lambda: lock.waiting() == 1)
        hold.checked()
        assert cursor.held() == "shared" and lock._owner is None and not another_held.wait(0.3)
        hold.checked()
        assert cursor.held() == "shared"
    assert another_held.wait(5) and not lock._shared
    another_gives.set()
    another.join(5)
    # a statement that must run alone, by its type or by its plan, does so though its check read the catalogue again
    for exclusive in (True, False):
        with duckdb_module._Hold(lock, within, exclusive=exclusive) as hold:
            hold.read_again(cursor)
            if not exclusive:
                hold.exclusive_now()
            hold.checked()
            assert cursor.held() == "exclusive"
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


def test_a_calls_setup_and_mnemiqs_own_reads_of_a_catalogue_hold_the_lock():
    """Either can be what DuckDB reads the source's catalogue for. A call holds it through its setup alone, each of its
    statements taking a hold of its own; mnemiq's own reads, which take none, throughout."""
    con = duckdb.connect()
    lock, me = duckdb_module._catalogue_lock(con), threading.get_ident()
    admission, waiting = duckdb_module.Admission(1, 0.2), duckdb_module._Waiting(None, None, 0.2)
    with duckdb_module.admitted_cursor(con, ("SELECT 1",), admission):
        assert lock._shared == {me: 1}
    with duckdb_module.admitted_cursor(con, ("SELECT 1",), admission, None, waiting):
        assert not lock._shared
    for given in (None, waiting):
        with pytest.raises(duckdb.BinderException), duckdb_module.admitted_cursor(
                con, ("SELECT no_such_column",), admission, None, given):
            pass
        assert not lock._shared
    # nothing is sent while the catalogue is read again, and the wait for it ends
    holder, held, gives, _ = _holding(lock, exclusive=True)
    assert held.wait(5)
    try:
        for given in (None, waiting):
            with pytest.raises(NoConnectionInTime), duckdb_module.admitted_cursor(
                    con, ("SELECT no_such_column",), admission, None, given):
                pass
        started = time.monotonic()
        with pytest.raises(NoConnectionInTime):  # within the call's own limit
            duckdb_module.execute_rows_bounded(con, "SELECT 1", 0.3, ("SELECT no_such_column",),
                                               duckdb_module.Admission(1, 30))
        with pytest.raises(StatementWithheld):  # and while its turn does not withhold it
            duckdb_module.execute_rows_bounded(con, "SELECT 1", None, (), duckdb_module.Admission(1, 30), _Turn(spent=True))
        assert time.monotonic() - started < 5
    finally:
        gives.set()
        holder.join(5)


# What a write writes, by its text: its table, and the columns it gives a value, None where it may give every one one.
WRITES = {
    "INSERT INTO fa.t (id, n) VALUES (1, 2)": ["id", "n"],
    "INSERT INTO fa.t (id) SELECT n FROM fb.s": ["id"],
    "INSERT INTO fa.t VALUES (1, 2, 3)": None,
    "INSERT INTO fa.t SELECT id, n, n FROM fb.s": None,
    "INSERT INTO fa.t BY NAME SELECT 1 AS id, n AS k FROM fb.s": ["id", "k"],
    'INSERT INTO fa.t (id, /* and k */ "n") VALUES (1, 2)': ["id", "n"],
    "INSERT INTO fa.t (id, n) VALUES (1, 2) ON CONFLICT DO NOTHING": ["id", "n"],
    "INSERT INTO fa.t (id, n) VALUES (1, 2) ON CONFLICT (id) DO UPDATE SET k = excluded.n": ["id", "n", "k"],
    "INSERT INTO fa.t VALUES (1, 2, 3) ON CONFLICT (id) DO UPDATE SET k = 4": None,
    "UPDATE fa.t SET n = 5 WHERE id = 1": ["n"],
    "UPDATE fa.t SET (n, k) = (5, id) WHERE id = 1": ["n", "k"],
    "UPDATE fa.t AS x SET k = x.n WHERE x.id = 1": ["k"],
    "UPDATE fa.t SET (n) = 5 WHERE id = 1": ["n"],
    "UPDATE fa.t SET k = s.n FROM fb.s AS s WHERE s.id = 1 AND t.id = s.id": ["k"],
}


@pytest.mark.parametrize("sql", list(WRITES))
def test_the_table_and_the_columns_a_write_writes_are_read_as_the_write_decision_reads_them(sql):
    """Of the statement the decision approves and of the one it has the adapter send: each names the target the decision
    does, in a catalog it hands on with the write."""
    visible = {"fa.t": {"id", "n", "k"}, "fb.s": {"id", "n"}}
    decided = decide_write(sql, visible, GrantSet(frozenset(visible), writable=frozenset({"fa.t"})),
                           policy=AccessPolicy(policy_schema=visible), writes_enabled=True,
                           registry={"fa": "public", "fb": "public"})
    assert isinstance(decided, ApprovedWrite), decided
    for text in (sql, decided.target_sql):
        target, names = table_and_columns_written(parse_one(text, read="duckdb"))
        assert object_key(target) in ("fa.t", "fa.public.t") and decided.target == "fa.t" and "fa" in decided.catalogs, text
        assert (names if names is None else [name.name for name in names]) == WRITES[sql], text


@pytest.mark.parametrize(("sql", "table"), [
    ("INSERT INTO t DEFAULT VALUES", "t"), ("UPDATE t SET k = 1, 'n' = 5", "t"), ("UPDATE t SET (k, 'n') = (1, 5)", "t"),
    ("INSERT INTO t (id) VALUES (1) ON CONFLICT (id) DO UPDATE SET 'n' = 5", "t"),
    ("MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN UPDATE SET k = 1", None), ("SELECT id FROM t", None),
    ("DELETE FROM t WHERE id = 1", None)])
def test_a_write_whose_columns_are_not_told_may_give_every_one_a_value(sql, table):
    target, names = table_and_columns_written(parse_one(sql, read="duckdb"))
    assert (target and target.name) == table and names is None


@pytest.mark.parametrize(("sql", "gives"), [
    ("INSERT INTO t (id, n) VALUES (1, 2)", True), ("INSERT INTO t (id, N) VALUES (1, 2)", True),
    ('INSERT INTO "T" (id, "N") VALUES (1, 2)', True), ("INSERT INTO t VALUES (1, 2)", True),
    ("INSERT INTO t (id) VALUES (1)", False), ('INSERT INTO t (id, "n.n", "n""") VALUES (1, 2, 3)', False),
    ("INSERT INTO own.t (n) VALUES (1)", True), ("INSERT INTO src.t (n) VALUES (1)", True),
    ("INSERT INTO SRC.Own.t (n) VALUES (1)", True), ("INSERT INTO other.t (n) VALUES (1)", False),
    ("INSERT INTO src.other.t (n) VALUES (1)", False), ("INSERT INTO other.own.t (n) VALUES (1)", False),
    ("INSERT INTO tt (n) VALUES (1)", False), ("MERGE INTO tt USING s ON tt.id = s.id WHEN MATCHED THEN DELETE", True),
    ("INSERT INTO t (id) VALUES (1) /* sqlglot.meta x=1 */", True), ("INSERT INTO t (id) VALUES (", True)])
def test_a_write_gives_a_column_a_value_where_its_text_names_the_table_and_the_column_or_does_not_tell(sql, gives):
    """The column n of src.own.t, by a call that is in the schema own; DuckDB tells no two names apart by their case. The
    text mnemiq does not read may give any column one."""
    with duckdb.connect() as con:
        con.execute("ATTACH ':memory:' AS src; CREATE SCHEMA src.own; USE src.own")
        assert duckdb_module._gives_a_value(con, *duckdb_module._told(sql), "src", "own", "t", "n") is gives
        con.execute("USE memory")
        told = duckdb_module._told("INSERT INTO t (n) VALUES (1)")
        assert duckdb_module._gives_a_value(con, *told, "src", "own", "t", "n") is False


def test_a_call_begins_its_transaction_again_only_where_its_setup_may_have_had_a_record_made(monkeypatch):
    """Once for each setup from when a call last held the lock alone, as one that drops the record does; and where that
    failed, the next call does. A ROLLBACK that fails is of a transaction the source has ended."""
    sent, failing, statement_cursor = [], {}, duckdb_module.statement_cursor

    class Told:
        def __init__(self, cursor) -> None:
            self._cursor = cursor

        def execute(self, sql):
            sent.append(sql)
            result = self._cursor.execute(sql)
            if sql in failing:
                raise failing.pop(sql)
            return result

    @contextmanager
    def called(*args, **more):
        with statement_cursor(*args, **more) as cursor:
            yield Told(cursor)

    def setting_up(con, admission, *setup: str) -> list[str]:
        sent.clear()
        with duckdb_module.admitted_cursor(con, setup, admission):
            pass
        return list(sent)

    monkeypatch.setattr(duckdb_module, "statement_cursor", called)
    con, pooled = duckdb.connect(), duckdb_module.Admission(1, 30)
    again = ["SELECT 1", "SELECT 2", "ROLLBACK", "BEGIN", "SELECT 1", "SELECT 2"]
    failing["BEGIN"] = duckdb.OperationalError("server closed the connection unexpectedly")
    with pytest.raises(SourceNotReached, match="none of its statements was sent"):
        setting_up(con, pooled, "SELECT 1", "SELECT 2")
    failing["ROLLBACK"] = duckdb.Error("server closed the connection unexpectedly")
    assert setting_up(con, pooled, "SELECT 1", "SELECT 2") == again
    assert setting_up(con, pooled, "SELECT 1", "SELECT 2") == ["SELECT 1", "SELECT 2"]
    assert setting_up(con, pooled, "SELECT 2") == ["SELECT 2"]
    assert setting_up(con, pooled, "SELECT 1", "SELECT 3") == ["SELECT 1", "SELECT 3", "ROLLBACK", "BEGIN",
                                                               "SELECT 1", "SELECT 3"]
    assert setting_up(con, pooled) == []
    with duckdb_module._Hold(duckdb_module._catalogue_lock(con), duckdb_module._Waiting(None), exclusive=True):
        pass
    assert setting_up(con, pooled, "SELECT 1", "SELECT 2") == again
    assert setting_up(duckdb.connect(), duckdb_module.UNBOUNDED, "SELECT 1") == ["SELECT 1"]  # no transaction of its own


def test_what_a_calls_setup_sets_holds_once_its_transaction_begins_again():
    con = duckdb.connect()
    con.execute("ATTACH ':memory:' AS src; CREATE SCHEMA src.public; SET search_path = 'src.public'")
    for setup, held in ((("USE src.public",), ("src", "public", "src.public")),
                        (("USE src.public", "RESET search_path"), ("memory", "main", ""))):
        with duckdb_module.admitted_cursor(con, setup, duckdb_module.Admission(1, 30)) as cursor:
            assert cursor.execute("SELECT current_database(), current_schema(), current_setting('search_path')"
                                  ).fetchall() == [held]


def test_a_wait_for_the_lock_in_a_calls_setup_counts_once_towards_its_limit():
    """A call cut off at its limit that waited under half of it is answered as its statement timing out."""
    con = duckdb.connect()
    holder, held, gives, _ = _holding(duckdb_module._catalogue_lock(con), exclusive=True)
    assert held.wait(5)
    threading.Timer(0.9, gives.set).start()
    with pytest.raises(QueryTimedOut):
        duckdb_module.execute_rows_bounded(con, "SELECT count(*) FROM range(1000000) a, range(1000000) b", 3,
                                           ("SELECT 1",), duckdb_module.Admission(1, 30), checked=True)
    holder.join(5)


@pytest.mark.parametrize("before", ["its statement", "it starts again"])
def test_a_call_with_no_limit_of_its_own_waits_for_the_lock_no_longer_than_the_statement_time_limit_in_all(
        monkeypatch, before):
    """It waits for one call before its setup and for another before its statement, or before it starts again, the
    source not having answered about the table it writes: for each within that limit, and for both past it."""
    con = duckdb.connect()
    lock, others = duckdb_module._catalogue_lock(con), []

    def another() -> None:
        others.append(_holding(lock, exclusive=True))
        threading.Timer(1.6, others[-1][2].set).start()

    def between() -> None:  # asked for while the call holds the lock, so had before the call has it again
        another()
        assert _until(lambda: lock.waiting() == 1)

    def setup():
        yield "SELECT 1"
        between()

    def unanswered(cursor, statement, hold, targets) -> None:
        if targets:
            between()
            raise duckdb_module._TargetUnread("src")

    if before == "it starts again":
        monkeypatch.setattr(duckdb_module, "check_projections", unanswered)
    another()
    assert others[0][1].wait(5)
    with pytest.raises(NoConnectionInTime):
        duckdb_module.execute_rows_bounded(
            con, "SELECT 1", None, setup() if before == "its statement" else ("SELECT 1",),
            duckdb_module.Admission(1, 2), checked=True, targets=("src",))
    assert others[1][1].is_set()
    for holder, *_ in others:
        holder.join(5)


def test_a_call_that_starts_again_has_what_is_left_of_its_time_limit(monkeypatch):
    """Not the whole of it again: the source took its time not to answer about the table the call writes."""
    limits: list[float] = []

    def unanswered(cursor, statement, hold, targets) -> None:
        limits.append(cursor._waiting.deadline - time.monotonic())
        if targets:
            time.sleep(0.2)
            raise duckdb_module._TargetUnread("src")

    monkeypatch.setattr(duckdb_module, "check_projections", unanswered)
    assert duckdb_module.execute_rows_bounded(duckdb.connect(), "SELECT 1", 30, (), duckdb_module.Admission(1, 30),
                                              checked=True, targets=("src",)) == [(1,)]
    assert len(limits) == 2 and limits[0] <= 30 and 0 < limits[1] <= limits[0] - 0.2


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

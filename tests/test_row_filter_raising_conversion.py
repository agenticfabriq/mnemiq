"""M159: a row filter whose conversion can raise on a row's value is refused before it runs.

A row filter runs over every row of its table, the ones it removes included. `CAST(region AS
INTEGER) > 0` over a hidden row holding 'north' failed every question on the table, and the error
quoted the hidden value. The owner's decision (2026-10-15): reject raising conversions, type-aware
where the snapshot knows the column's type, the refusal naming the engine's non-raising form --
TRY_CAST in DuckDB, DEFAULT NULL ON CONVERSION ERROR in Oracle. Two more spellings of the class are
measured here and refused the same way: DuckDB's JSON readers (text read as JSON, quoted on failure),
and a comparison that converts a text column implicitly (`region = 7`).

Not covered, and not convergent by listing spellings: an implicit conversion of an EXPRESSION over a
text column (`UPPER(region) > 0`, `coalesce(region, '0') = 7`, `region + 0 > 0`), one the snapshot
cannot type (a column with no recorded type), and a raising expression that is not a conversion
(`error()`, and whatever else an engine raises on data). #154's redaction is what bounds those: the
model reads the error class only.
"""

from __future__ import annotations

import logging
import os
import sqlite3

import duckdb
import pytest
import sqlglot

from mnemiq.authz.grants import GrantSet
from mnemiq.contract import Column, Snapshot
from mnemiq.sql.decide import decide
from mnemiq.sql.decide_write import decide_write
from mnemiq.sql.policy import build_access_policy
from mnemiq.sql.schema import visible_schema
from mnemiq.sql.verdict import Approved, Refusal, RefusalCode
from tests.stored_names import as_stored, stored
from tests.pins import unpinned

TYPES = {("claim", "id"): "INTEGER", ("claim", "region"): "VARCHAR", ("claim", "amount"): "INTEGER",
         ("claim", "big"): "BIGINT", ("claim", "attrs"): "JSON", ("claim", "d"): "DATE",
         ("entitlement", "id"): "INTEGER", ("entitlement", "who"): "VARCHAR"}


def _snapshot(types=TYPES, oracle=False):
    if oracle:
        types = {k: {"VARCHAR": "VARCHAR2(30)", "INTEGER": "NUMBER", "BIGINT": "NUMBER",
                     "JSON": "VARCHAR2(4000)", "DATE": "DATE"}[v] for k, v in types.items()}
        types = {(stored(t, "oracle"), stored(c, "oracle")): ty for (t, c), ty in types.items()}  # as stored
    return Snapshot(version="v1", source_id="s", created_at="2026-10-15T00:00:00Z",
                    columns=[Column(id=f"{t}.{c}", object_id=t, name=c, data_type=ty)
                             for (t, c), ty in types.items()])


_NAMES = ("id", "region", "amount", "big", "attrs", "d", "who", "entitlement")


def _decide(row_filter, engine="duckdb", snapshot=None):
    snapshot = snapshot or _snapshot(oracle=engine == "oracle")
    claim = stored("claim", engine)
    row_filter = as_stored(row_filter, engine, *_NAMES) if engine == "oracle" else row_filter  # as stored
    grants = GrantSet(frozenset({claim}), row_filters={claim: row_filter})
    return decide(f"SELECT id FROM {claim}", visible_schema(snapshot, grants), dialect=engine,
                  target=engine, policy=build_access_policy(snapshot, grants))


# --- the premise, measured ------------------------------------------------------------------------

def test_a_raising_filter_reads_the_rows_it_removes_and_quotes_them_on_duckdb():
    con = duckdb.connect()
    con.execute("CREATE TABLE claim(id INT, region VARCHAR); "
                "INSERT INTO claim VALUES (1, '7'), (2, 'north')")
    for raising, safe in (("CAST(region AS INTEGER) > 0", "TRY_CAST(region AS INTEGER) > 0"),
                          ("region = 7", "TRY_CAST(region AS INTEGER) = 7"),
                          ("json_extract_string(region, '$.a') IS NULL",
                           "json_extract_string(TRY_CAST(region AS JSON), '$.a') IS NULL")):
        with pytest.raises(duckdb.Error, match="north"):
            con.execute(f"SELECT id FROM claim WHERE {raising}").fetchall()
        assert con.execute(f"SELECT id FROM claim WHERE {safe}").fetchall()  # runs, NULL for 'north'


def test_codex_s_three_shapes_raise_on_the_hidden_row_and_their_advised_forms_run():
    # Codex's review of #160: each was approved, and each raised on the hidden row when run.
    con = duckdb.connect()
    con.execute("CREATE TABLE claim(id INT, region VARCHAR, attrs JSON); "
                "INSERT INTO claim VALUES (1, '7', '{\"a\": 1}'), (2, 'north', '{\"a\": \"north\"}')")
    for raising, safe in (("(region) = 7", "TRY_CAST(region AS INTEGER) = 7"),
                          ("json_extract_string(TRY_CAST(region AS VARCHAR), '$.a') IS NULL",
                           "json_extract_string(TRY_CAST(region AS JSON), '$.a') IS NULL"),
                          ("json_transform_strict(attrs, '{\"a\":\"INTEGER\"}') IS NOT NULL",
                           "json_transform(attrs, '{\"a\":\"INTEGER\"}') IS NOT NULL")):
        with pytest.raises(duckdb.Error, match="north|Malformed JSON"):
            con.execute(f"SELECT id FROM claim WHERE {raising}").fetchall()
        assert con.execute(f"SELECT id FROM claim WHERE {safe}").fetchall()
        assert isinstance(_decide(raising), Refusal), raising
        assert isinstance(_decide(safe), Approved), safe


RAISING_TYPED_FORMS = [
    # Codex's second review of #160: a typed value `_known_type` did not see, so the comparison
    # was approved, and DuckDB converted the text column to it row by row, quoting the row.
    "region = INTERVAL '1 day'",
    "region = (SELECT id FROM entitlement)",
    "region = (SELECT id AS r FROM entitlement)",
    "region = (SELECT e.id FROM entitlement e WHERE e.who = 'r')",
    "region = (SELECT 7)",
    "region = ['a']", "region = {'a': 1}", "region = (1, 2)", "region = ROW(1, 2)",
    "region = CASE WHEN id > 0 THEN 7 END",
    "region = CASE WHEN id > 0 THEN 7 ELSE 8.5 END",
    "region = CASE WHEN id > 0 THEN 7 ELSE 'b' END",  # a text literal takes the number's type
    "region = CASE WHEN id > 0 THEN attrs END",
    "region = COALESCE(id, 7)", "region = COALESCE(NULL, 7)", "region = IFNULL(id, 7)",
    "region = IF(id > 0, 7, 8)",
    "region = NULLIF(id, 7)",
    "NULLIF(region, 7) IS NULL",  # NULLIF compares as `=` does, inside the function
    "region = -id",
    "COALESCE(region, 'x') = 7",  # a text-typed value over the column, converted as it is
    "region = (SELECT max(id) FROM entitlement)",
    "region = (SELECT count(*) FROM entitlement)",
    # A constant on a branch is read only on the rows that take it (the review gate): the
    # hidden row takes this one, and 'x' is not JSON.
    "json_extract_string(CASE WHEN region = 'north' THEN 'x' ELSE attrs END, '$.a') IS NOT NULL",
    "json_extract_string(CASE WHEN region = 'north' THEN 'x' || '' ELSE attrs END, '$.a') IS NOT NULL",
    "json_extract_string(coalesce(attrs, 'x'), '$.a') IS NOT NULL",
    # A lone surrogate escape: Python's reader takes it, DuckDB's refuses it (the review gate).
    "json_extract_string(coalesce(attrs, '\"\\ud800\"'), '$.a') IS NOT NULL",
    # Codex's third review: a literal-only inner CASE is text, so the outer one stays text and
    # reads region; and a duplicate key must not hide the first value's bad escape.
    "CASE WHEN id > 0 THEN region ELSE CASE WHEN id = 0 THEN '0' ELSE '1' END END = 7",
    "COALESCE(region, CASE WHEN id = 0 THEN '0' END) = 7",
    "json_extract_string(coalesce(attrs, '{\"a\":\"\\ud800\",\"a\":1}'), '$.a') IS NOT NULL",
    # A literal the row chooses by a column is read on the rows that choose it (the review
    # gate): this one fails on the rows with id > 0, quoting the literal.
    "CASE WHEN id > 0 THEN 'x' ELSE CAST(1 AS VARCHAR) END = 7",
    # Codex's fourth review: a parenthesised NULL or literal is still one; and a JSON branch
    # makes the whole value JSON, every other branch converted to it on the rows that take it,
    # with no JSON reader around.
    "region = COALESCE((NULL), 7)",
    "region = CASE WHEN id = 1 THEN 7 ELSE (NULL) END",
    "region = CASE WHEN id = 1 THEN 7 ELSE ('b') END",
    "COALESCE(CASE WHEN id = 2 THEN 'x' END, attrs) = '{}'",
    "COALESCE(attrs, CASE WHEN id = 3 THEN 'x' END) IS NOT NULL",
    "COALESCE(attrs, 'x') IS NOT NULL",
    "COALESCE(attrs, region) IS NOT NULL",
    "CASE WHEN id = 2 THEN region ELSE attrs END IS NOT NULL",
    "IF(id = 2, 'x', attrs) IS NOT NULL",
    "region = COALESCE(attrs, '{}')",  # region converted to JSON
    # Codex's fifth review: a text literal beside a typed branch takes that type and is
    # converted on the rows that take it; 'north' is no number, date, boolean or interval.
    "CASE WHEN id = 1 THEN 7 ELSE 'north' END = 7",
    "CASE WHEN id = 1 THEN d ELSE 'north' END = DATE '2000-01-01'",
    "CASE WHEN id = 1 THEN TRUE ELSE 'x' END",
    "CASE WHEN id = 1 THEN INTERVAL '1 day' ELSE 'x' END = INTERVAL '1 day'",
    "IF(id = 1, 7, 'north') = 7",
    # The review gate: a literal Python's parsers take and DuckDB's casts refuse, an integer out
    # of range, Unicode digits, a basic ISO date, `nan` to a DECIMAL branch.
    "CASE WHEN id = 2 THEN 7 ELSE '99999999999' END = 7",
    "CASE WHEN id = 1 THEN big ELSE '99999999999999999999' END = 1",
    "CASE WHEN id = 1 THEN id ELSE '٣' END = 7",
    "CASE WHEN id = 1 THEN d ELSE '20000102' END = d",
    "CASE WHEN id = 1 THEN 1.5 ELSE 'nan' END = 1",
    # Codex's sixth review: INT32's bound, a DECIMAL's precision, a basic ISO date.
    "CASE WHEN id = 1 THEN id ELSE '2147483648' END = 1",
    "CASE WHEN id = 1 THEN CAST(1 AS DECIMAL(4,2)) ELSE '1000' END = 1",
    "CASE WHEN id = 1 THEN d ELSE '20200101' END = DATE '2020-01-01'",
    # The review gate: arithmetic typed as DuckDB types it (INTEGER, not DOUBLE), and a subquery
    # branch typed by the reader here rather than run on the validator's connection.
    "CASE WHEN id = 1 THEN id + 1 ELSE 'nan' END = 2",
    "CASE WHEN id = 1 THEN id + 1 ELSE '3000000000' END = 2",
    "CASE WHEN id = 1 THEN (SELECT 7 FROM entitlement LIMIT 1) ELSE 'north' END = 7",
    "CASE WHEN id = 1 THEN (SELECT id + 1 FROM entitlement LIMIT 1) ELSE 'nan' END = 7",
    # Codex's seventh review: a nested CASE of integers and a counted subquery were typed DOUBLE
    # by the reader here, where DuckDB types them INTEGER and BIGINT, and 'nan' converts to a
    # DOUBLE alone; a list and a struct likewise took no literal.
    "CASE WHEN id = 1 THEN CASE WHEN id > 0 THEN 1 ELSE 2 END ELSE 'nan' END IS NOT NULL",
    "CASE WHEN id = 1 THEN CASE WHEN id > 0 THEN 1.5 ELSE 2 END ELSE 'nan' END IS NOT NULL",
    "COALESCE(CASE WHEN id > 5 THEN 1 END, 'nan') IS NOT NULL",
    "CASE WHEN id = 1 THEN (SELECT count(*) FROM entitlement) ELSE 'nan' END IS NOT NULL",
    "CASE WHEN id = 1 THEN (SELECT sum(id) FROM entitlement) ELSE 'nan' END IS NOT NULL",
    "CASE WHEN id = 1 THEN [1, 2] ELSE 'nan' END IS NOT NULL",
    "CASE WHEN id = 1 THEN {'a': 1} ELSE 'nan' END IS NOT NULL",
    # Codex's eighth review: a JSON element or field makes the branches' unified type hold JSON
    # there, and a text element or field of another branch is parsed to it on the rows that
    # take the branch; a comparison of such containers converts on every row.
    "CASE WHEN id = 1 THEN [attrs] ELSE [region] END IS NOT NULL",
    "CASE WHEN id = 1 THEN {'a': attrs} ELSE {'a': region} END IS NOT NULL",
    "CASE WHEN id = 1 THEN [[attrs]] ELSE [[region]] END IS NOT NULL",
    "CASE WHEN id = 1 THEN [attrs] ELSE ['x'] END IS NOT NULL",
    "CASE WHEN id = 1 THEN [attrs] ELSE [lower(region)] END IS NOT NULL",
    "[attrs] = [region]",
    "{'a': attrs} = {'a': region}",
    # The review gate on 3070774: a MAP is a container too, keyed by what its keys evaluate to;
    # and TRY_CAST to a container gives a container of NULLs where an element does not convert,
    # so a text literal beside a container branch is refused.
    "CASE WHEN id = 1 THEN MAP {'a': attrs} ELSE MAP {'a': region} END IS NOT NULL",
    "MAP {'a': attrs} = MAP {'a': region}",
    "CASE WHEN id = 1 THEN MAP {attrs: 1} ELSE MAP {region: 1} END IS NOT NULL",
    "CASE WHEN id = 1 THEN MAP {id: 1} ELSE '{north=1}' END IS NOT NULL",
    "CASE WHEN id = 1 THEN MAP(['a'], [id]) ELSE '{a=north}' END IS NOT NULL",
    "CASE WHEN id = 1 THEN [id] ELSE '[north]' END IS NOT NULL",
    # Codex's ninth review: a list's elements and a map's values are unified as branches are.
    "[attrs, region][2] IS NOT NULL",
    "{'a': [attrs, region]} IS NOT NULL",
    "MAP(['a', 'b'], [attrs, region]) IS NOT NULL",
    "MAP {'a': attrs, 'b': region} IS NOT NULL",
    "MAP {attrs: 1, region: 2} IS NOT NULL",
    # The review gate on 3d52790: the list spelled as a call, and a map literal subscripted at
    # once, are the same shapes.
    "array_value(attrs, region)[2] IS NOT NULL",
    "list_value(attrs, region)[2] IS NOT NULL",
    "list_pack(attrs, region)[2] IS NOT NULL",
    "MAP {'a': attrs, 'b': region}['b'] IS NOT NULL",
    # The review gate on 2e09098: the call spelling on a branch or across a comparison is a
    # list, typed by DuckDB as one.
    "array_value(attrs) = array_value(region)",
    "CASE WHEN id = 1 THEN list_pack(attrs) ELSE list_pack(region) END IS NOT NULL",
    # Codex's tenth review: a value read out of a container keeps the container's element
    # type, and a list search unifies the element type with what it searches for.
    "COALESCE([attrs][1], region) IS NOT NULL",
    "COALESCE(({'a': attrs}).a, region) IS NOT NULL",
    "list_contains([attrs], region)",
    "array_position([attrs], region) > 0",
    "list_has_any([attrs], [region])",
    "array_contains([attrs], region)",
    "list_position([attrs], region) > 0",
    "list_has_all([attrs], [region])",
    "array_has_all([attrs], [region])",
    # The review gate on e12b82d: two more spellings, and a list the reader cannot type.
    "contains([attrs], region)",
    "[region] <@ [attrs]",
    "list_contains(list_distinct([attrs]), region)",
    # Codex's eleventh review: a map looked up by a key converts the key to the map's key type.
    "element_at(MAP(['{}'::JSON], [1]), region) = [1]",
    "map_extract_value(MAP(['{}'::JSON], [1]), region) = 1",
    "MAP(['{}'::JSON], [1])[region] = 1",
    "map_extract(MAP(['{}'::JSON], [1]), region) = [1]",
    # The review gate on cd17747: a subscripted map literal, and map_contains.
    "MAP {'{}'::JSON: 1}[region] = 1",
    "map_contains(MAP(['{}'::JSON], [1]), region)",
    # Codex's twelfth review: a container accessor's value is typed as the container's.
    "map_values(MAP(['a'], [attrs])) = map_values(MAP(['a'], [region]))",
    "map_keys(MAP([COALESCE(attrs, '{}'::JSON)], [1])) = map_keys(MAP([region], [1]))",
    "list_extract([attrs], 1) = region",
    "struct_extract({'a': attrs}, 'a') = region",
    "list_distinct([attrs]) = [region]",
    "COALESCE(list_extract([attrs], 1), region) IS NOT NULL",
    # Codex's thirteenth review: a row value built by a call, and the gate's array_reverse.
    "row(attrs) = row(region)",
    "struct_pack(a := attrs) = struct_pack(a := region)",
    "array_reverse([attrs]) = array_reverse([region])",
    # The review gate: an unnamed struct at any depth.
    "[row(attrs)] = [row(region)]",
    "row(row(attrs)) = row(row(region))",
    # Codex's fourteenth review: an ENUM field keeps its labels, which its cast target needs.
    "{'a': attrs, 'b': CAST('x' AS ENUM('x'))} = {'a': region, 'b': CAST('x' AS ENUM('x'))}",
    "[{'a': attrs, 'b': CAST('x' AS ENUM('x'))}] = [{'a': region, 'b': CAST('x' AS ENUM('x'))}]",
]
SAFE_TYPED_FORMS = [
    # JSON on every branch, or text on every branch, cannot fail on a row (the medium finding).
    "json_extract_string((attrs), '$.a') IS NOT NULL",
    # A native typed value beside a JSON branch is serialised, not parsed (Codex's fifth review).
    "COALESCE(attrs, 0) IS NOT NULL", "COALESCE(attrs, 1.5) IS NOT NULL", "COALESCE(attrs, []) IS NOT NULL",
    "COALESCE(attrs, TRUE) IS NOT NULL", "COALESCE(attrs, DATE '2000-01-01') IS NOT NULL",
    "COALESCE(attrs, {'a': 1}) IS NOT NULL", "COALESCE(attrs, id) IS NOT NULL", "COALESCE(attrs, d) IS NOT NULL",
    "COALESCE(attrs, (SELECT attrs FROM claim WHERE id = 1)) IS NOT NULL",
    "json_contains(COALESCE(attrs, []), '1')",
    # A text literal that converts to the typed branch's type, as DuckDB converts it.
    "CASE WHEN id = 1 THEN 7 ELSE '8' END = 7",
    "CASE WHEN id = 1 THEN d ELSE '2000-01-02' END = DATE '2000-01-01'",
    "CASE WHEN id = 1 THEN 1.5 ELSE '2.5' END = 1",
    "CASE WHEN id = 1 THEN 7 ELSE ' 8 ' END = 7",
    "CASE WHEN id = 1 THEN 7 ELSE '1e3' END = 7",  # DuckDB reads it as an integer, Python does not
    "json_extract_string(coalesce(attrs, '{}'::JSON), '$.a') IS NOT NULL",
    "json_extract_string(coalesce(attrs, '{}'), '$.a') IS NOT NULL",  # a literal that is JSON
    "json_extract_string(coalesce(attrs, 'NaN'), '$.a') IS NOT NULL",  # JSON to DuckDB, measured
    "json_extract_string(coalesce(attrs, '[1,]'), '$[0]') = '1'",  # DuckDB's grammar, not Python's
    "json_extract_string(coalesce(attrs, '-NaN'), '$.a') IS NOT NULL",
    "COALESCE(attrs, '{}') IS NOT NULL",  # JSON beside a JSON literal, no reader needed
    "json_extract_string(CASE WHEN id > 0 THEN attrs END, '$.a') IS NOT NULL",
    "json_extract_string(CASE WHEN id > 0 THEN '{\"a\": 1}'::JSON ELSE attrs END, '$.a') IS NOT NULL",
    "json_extract_string(IF(id > 0, attrs, NULL), '$.a') IS NOT NULL",
    "json_extract_string(coalesce(attrs, TRY_CAST(region AS JSON)), '$.a') IS NOT NULL",
    "region = CASE WHEN id > 0 THEN 'a' ELSE 'b' END",
    "region = COALESCE(region, 'x')",
    "region = (SELECT who FROM entitlement)",
    "region = (SELECT max(who) FROM entitlement)",
    "region = (SELECT '7')",
    "region = CAST(id AS VARCHAR)",
    # A nested branched value is typed as DuckDB types it (Codex's seventh review), a literal
    # beside a branch the validator cannot type is written as a cast, a list literal that is
    # one, and a text branch beside a call keeps a literal as text.
    "CASE WHEN id = 1 THEN CASE WHEN id > 0 THEN 1.5 ELSE 2 END ELSE '3' END = 1",
    "CASE WHEN id = 1 THEN (SELECT avg(id) FROM entitlement) ELSE CAST('7' AS DOUBLE) END = 7",
    "CASE WHEN id = 1 THEN lower(region) ELSE CAST('x' AS VARCHAR) END = 'x'",
    "CASE WHEN id = 1 THEN region WHEN id = 3 THEN lower(region) ELSE 'x' END = 'x'",
    # A container of JSON beside one of a native type, or of JSON already, is serialised or
    # taken as it is (Codex's eighth review).
    "CASE WHEN id = 1 THEN [attrs] ELSE [TRY_CAST(region AS JSON)] END IS NOT NULL",
    "CASE WHEN id = 1 THEN [attrs] ELSE [id] END IS NOT NULL",
    "CASE WHEN id = 1 THEN {'a': attrs} ELSE {'a': 1} END IS NOT NULL",
    "[attrs] = [TRY_CAST(region AS JSON)]",
    "CASE WHEN id = 1 THEN MAP {'a': attrs} ELSE MAP {'a': 1} END IS NOT NULL",
    "CASE WHEN id = 1 THEN MAP {id: 1} ELSE MAP {id: 2} END IS NOT NULL",
    "list_contains([attrs], TRY_CAST(region AS JSON))",
    "list_contains([region], 'x')",
    "contains(region, 'x')",
    "contains(lower(region), 'x')",
    "contains(attrs, 'x')",  # the string search over a JSON column (the review gate)
    "contains(region, lower('X'))",
    "list_contains([region], lower(region))",
    "element_at(MAP(['{}'::JSON], [1]), TRY_CAST(region AS JSON)) = [1]",
    "element_at(MAP([region], [1]), 'x') = [1]",
    "MAP([region], [1])['x'] = 1",
    "MAP {'a': 1}[region] = 1",
    "map_contains(MAP(['a'], [1]), region)",
    "map_values(MAP(['a'], [region])) = ['x']",
    "row(region) = row('x')",
    "row(row(region)) = row(row('x'))",  # a nested unnamed struct, read in DuckDB's grammar
    "{'a': region, 'b': CAST('x' AS ENUM('x'))} = {'a': 'y', 'b': CAST('x' AS ENUM('x'))}",
    "row(d, region) = row(d, 'x')",
    "list_extract([region], 1) = 'x'",
    # Typed now, so no longer refused as a list or a map the reader cannot type.
    "list_contains(list_distinct([region]), 'x')",
    "map_extract_value(map_from_entries([('a', 1)]), region) = 1",
    "[attrs][1] IS NOT NULL",
    "COALESCE([attrs][1], attrs) IS NOT NULL",
    "CASE WHEN id = 1 THEN {'a': attrs, 'b': 1.5} ELSE {'a': attrs, 'b': 10.25} END IS NOT NULL",
    "CASE WHEN id = 1 THEN {'a': attrs, 'b': region} ELSE {'b': region, 'a': attrs} END IS NOT NULL",
    "CASE WHEN id = 1 THEN [id] ELSE CAST('[2]' AS INTEGER[]) END IS NOT NULL",
    "[attrs, 1][1] IS NOT NULL",
    "[attrs, TRY_CAST(region AS JSON)][2] IS NOT NULL",
    "[region, 'x'] IS NOT NULL",
]


def test_codex_s_second_review_forms_raise_on_the_hidden_row_and_the_safe_ones_run():
    con = duckdb.connect()
    # The third row's NULL attrs is what makes a COALESCE read its other branch.
    con.execute("CREATE TABLE claim(id INT, region VARCHAR, attrs JSON, d DATE, big BIGINT); "
                "INSERT INTO claim VALUES (1, '7', '{\"a\": 1}', DATE '2000-01-01', 1), "
                "(2, 'north', '{\"a\": \"north\"}', DATE '2000-01-02', 2), (3, 'south', NULL, NULL, 3); "
                "CREATE TABLE entitlement(id INT, who VARCHAR); INSERT INTO entitlement VALUES (7, 'r')")
    for raising in RAISING_TYPED_FORMS:
        # The list, struct and row forms quote the first row's value rather than the hidden one.
        # A conversion that fails on a row: quoting the row's value, or the literal the row chose.
        with pytest.raises(duckdb.Error, match="Conversion Error|Malformed JSON"):
            con.execute(f"SELECT id FROM claim WHERE {raising}").fetchall()
    for safe in SAFE_TYPED_FORMS:
        con.execute(f"SELECT id FROM claim WHERE {safe}").fetchall()


@pytest.mark.parametrize("row_filter", RAISING_TYPED_FORMS)
def test_a_typed_value_the_checker_did_not_see_is_now_refused(row_filter):
    verdict = _decide(row_filter)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, verdict


@pytest.mark.parametrize("row_filter", SAFE_TYPED_FORMS)
def test_json_or_text_on_every_branch_is_kept(row_filter):
    assert isinstance(_decide(row_filter), Approved), row_filter


@pytest.mark.parametrize("row_filter", [
    # A text column beside a number is a bind fault on no row's value, the proof's to report, so
    # it is read as text and not refused here; a reader over a text column on one branch is.
    "region = CASE WHEN id > 0 THEN 7 ELSE region END",
    "region = COALESCE(region, 7)",
    "region = CASE WHEN id > 0 THEN 7 ELSE CASE WHEN id = 0 THEN '0' ELSE '1' END END",
])
def test_a_text_column_mixed_with_a_number_fails_at_bind_and_is_not_this_class(row_filter):
    con = duckdb.connect()
    con.execute("CREATE TABLE claim(id INT, region VARCHAR); INSERT INTO claim VALUES (2, 'north')")
    with pytest.raises(duckdb.BinderException, match="Cannot mix"):
        con.execute(f"SELECT id FROM claim WHERE {row_filter}").fetchall()
    assert isinstance(_decide(row_filter), Approved), row_filter


@pytest.mark.parametrize("literal", [
    "[1,]", "-NaN", "NaN", '"\\ud800"', '{"a":"\\ud800","a":1}', "{}", "x", "", " {} ",
    '{"a":1} x', "'quoted'", "[1,,2]", "{a:1}", "01", "1.", ".5", "+1", "true", "nul",
])
def test_a_json_literal_is_read_as_duckdb_s_reader_reads_it(literal):
    """`_json_text` is DuckDB's own `json_valid`, so the two cannot drift; the differential is
    against the reader that fails on the row. Python's grammar refuses `[1,]` and `-NaN`, which
    DuckDB reads, and takes the lone surrogate, which DuckDB refuses."""
    from mnemiq.sql.rls import _json_text

    con = duckdb.connect()
    try:
        con.execute("SELECT json_extract_string($1::VARCHAR, '$')", [literal]).fetchone()
        reads = True
    except duckdb.Error:
        reads = False
    assert _json_text(literal) is reads, (literal, reads)


def test_the_validator_types_a_policy_without_running_it(monkeypatch):
    """What the validator hands DuckDB while deciding is read off the door itself (the review
    gate on #160: a time bound could not tell a run from a fast one): a trillion-row table
    function on a branch is the filter validator's refusal and never sent; a call reading a file
    is never sent; what is sent types literals and typed NULLs alone."""
    from mnemiq.sql import rls

    sent = []
    real = rls._duckdb

    def spy(sql, params=()):
        sent.append(sql)
        return real(sql, params)

    monkeypatch.setattr(rls, "_duckdb", spy)
    # A subquery's pure projection is typed with its column a typed NULL; its FROM is never sent.
    verdict = _decide("CASE WHEN id = 1 THEN (SELECT id + 1 FROM entitlement LIMIT 1) "
                      "ELSE 'nan' END = 7")
    assert isinstance(verdict, Refusal), verdict  # 'nan' converts to no integer
    # A table function on a branch is the filter validator's refusal before any typing.
    verdict = _decide("CASE WHEN id = 1 THEN (SELECT count(*) FROM range(1000000000000)) "
                      "ELSE 'x' END = 1")
    assert isinstance(verdict, Refusal), verdict
    # A subquery inside arithmetic is not a pure expression, so the literal's target type
    # cannot be told: refused, and the subquery's FROM is never sent.
    verdict = _decide("CASE WHEN id = 1 THEN (SELECT id FROM entitlement LIMIT 1) + 1 "
                      "ELSE 'x' END = 7")
    assert isinstance(verdict, Refusal), verdict
    # A call's type is unknown here, so a literal beside it is refused (Codex's seventh review:
    # the reader's guess is not taken instead); the call is never sent.
    verdict = _decide("CASE WHEN id = 1 THEN length(read_text('/nonexistent/never-read')) "
                      "ELSE 'x' END = 1")
    assert isinstance(verdict, Refusal), verdict
    assert sent, "DuckDB was asked for the literals' casts"
    for sql in sent:
        assert "entitlement" not in sql and "range(" not in sql and "read_text" not in sql, sql
        assert " FROM " not in sql, sql
        assert sql.startswith("SELECT typeof(") or sql.startswith("SELECT TRY_CAST("), sql


def test_a_literal_beside_a_branch_the_validator_cannot_type_is_refused_though_it_may_run():
    # Codex's seventh review of #160: the type reader guessed DOUBLE for an aggregate and a nested
    # CASE, and the guess let 'nan' through to an INTEGER. The validator now types a branch only
    # as DuckDB does, without running anything, so a call or an aggregate beside a text literal
    # leaves the literal's target unknown, and the filter is refused although these two run.
    con = duckdb.connect()
    con.execute("CREATE TABLE claim(id INT, region VARCHAR); INSERT INTO claim VALUES (1, 'x'), (2, 'north'); "
                "CREATE TABLE entitlement(id INT, who VARCHAR); INSERT INTO entitlement VALUES (7, 'r')")
    for runs in ("CASE WHEN id = 1 THEN (SELECT avg(id) FROM entitlement) ELSE 'nan' END IS NOT NULL",
                 "CASE WHEN id = 1 THEN lower(region) ELSE 'x' END = 'x'",
                 # TRY_CAST to a container cannot tell a converting literal from one that does
                 # not (the review gate), so a literal beside a container branch is refused too.
                 "CASE WHEN id = 1 THEN [1, 2] ELSE '[3]' END IS NOT NULL",
                 # A map a call the reader does not know returns cannot be typed, and may hold
                 # JSON (the review gate); a map-only lookup of one is refused.
                 "map_extract_value(map_from_entries(list_zip(['a'], [1])), region) = 1"):
        con.execute(f"SELECT id FROM claim WHERE {runs}").fetchall()
        verdict = _decide(runs)
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, runs
    # A filtered list is typed by DuckDB from the list walked (round 47: Codex's thirty-ninth
    # review), VARCHAR[] and MAP(VARCHAR, INTEGER) here, so the search over it and the lookup
    # in it are read and run; refused before as a list or a map a call the reader did not
    # know returns.
    for runs in ("list_contains(list_filter([region], x -> x IS NOT NULL), 'x')",
                 "map_extract_value(map_from_entries(list_filter([('a', 1)], x -> true)), region) = 1"):
        con.execute(f"SELECT id FROM claim WHERE {runs}").fetchall()
        assert isinstance(_decide(runs), Approved), runs


def test_a_union_whose_members_pair_text_with_json_is_refused_wherever_it_sits():
    """Codex's fifteenth review of #160 ran `CASE WHEN id = 1 THEN u1 ELSE u2 END` over a
    UNION(a JSON) and a UNION(a VARCHAR) and it ran. The sixteenth round's draft exempted a
    UNION on a branch, and the commit gate refuted it: the same pair inside a struct raises, and
    so does a list search. Measured (DuckDB 1.5.4): two UNION types unify by the operator and
    the operand order, COALESCE and a list keeping the first operand's type and CASE and IF the
    last's, so `u1 ELSE u2` is UNION(a VARCHAR) and runs, `s ELSE t` over STRUCT(x UNION(a
    VARCHAR)) and STRUCT(x UNION(a JSON)) is the JSON one and parses; the walk's COALESCE probe
    answers for COALESCE alone. A UNION beside JSON is refused wherever it sits, the operator
    that keeps the text member a false refusal, accepted and documented."""
    con = duckdb.connect()
    con.execute("CREATE TABLE claim(id INT, u1 UNION(a JSON), u2 UNION(a VARCHAR), "
                "s STRUCT(x UNION(a VARCHAR)), t STRUCT(x UNION(a JSON))); "
                "INSERT INTO claim VALUES (1, union_value(a := '{}'::JSON), union_value(a := 'x'), "
                "{'x': union_value(a := 'x')}, {'x': union_value(a := '{}'::JSON)}), "
                "(2, union_value(a := '{}'::JSON), union_value(a := 'north'), "
                "{'x': union_value(a := 'north')}, {'x': union_value(a := '{}'::JSON)})")
    types = {("claim", "id"): "INTEGER", ("claim", "u1"): "UNION(a JSON)", ("claim", "u2"): "UNION(a VARCHAR)",
             ("claim", "s"): "STRUCT(x UNION(a VARCHAR))", ("claim", "t"): "STRUCT(x UNION(a JSON))"}
    branched = "CASE WHEN id = 1 THEN u1 ELSE u2 END IS NOT NULL"
    assert con.execute(f"SELECT id FROM claim WHERE {branched}").fetchall() == [(1,), (2,)]
    unified = con.execute("SELECT typeof(CASE WHEN id = 1 THEN u1 ELSE u2 END) FROM claim").fetchall()
    assert unified == [("UNION(a VARCHAR)",)] * 2, unified
    raising = ("CASE WHEN id = 1 THEN s ELSE t END IS NOT NULL", "list_contains([u1], u2)", "u1 = u2", "[u1] = [u2]")
    for row_filter in raising:
        with pytest.raises(duckdb.Error, match="Malformed JSON"):
            con.execute(f"SELECT id FROM claim WHERE {row_filter}").fetchall()
    for row_filter in (branched, *raising):
        verdict = _decide(row_filter, snapshot=_snapshot(types))
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, (row_filter, verdict)


def test_a_doubled_quote_in_a_member_name_is_read_and_an_unreadable_declared_type_is_refused():
    """Codex's sixteenth review of #160: `_split_label` took the doubled quote in `UNION("a""b"
    JSON)` for the closing one, the declared type failed to parse, the failure read as an
    unknown value's type, and `u1 = u2` and `list_contains([u1], u2)` were approved where DuckDB
    parses the text member. The name is read as DuckDB spells it in DESCRIBE, rebuilt with its
    quote doubled, and a declared type the reader cannot parse is refused outright."""
    from mnemiq.sql.rls import _castable, _parse_type

    con = duckdb.connect()
    con.execute('CREATE TABLE claim(id INT, u1 UNION("a""b" JSON), u2 UNION("a""b" VARCHAR), '
                's STRUCT("a""b" JSON), t STRUCT("a""b" VARCHAR)); '
                'INSERT INTO claim VALUES (1, union_value("a""b" := \'{}\'::JSON), union_value("a""b" := \'north\'), '
                '{\'a"b\': \'{}\'::JSON}, {\'a"b\': \'north\'})')
    declared = {name: kind for name, kind, *_ in con.execute("DESCRIBE claim").fetchall()}
    assert declared["u1"] == 'UNION("a""b" JSON)', declared
    for kind in (declared["u1"], declared["s"]):
        parsed = _parse_type(kind)
        assert parsed[1][0][0] == 'a"b', parsed
        assert _castable(parsed) == kind, (kind, _castable(parsed))
    types = {("claim", "id"): "INTEGER", **{("claim", name): kind for name, kind in declared.items() if name != "id"}}
    # The CASE keeps the last branch's type (the sixteenth round), so the JSON struct goes last.
    for raising in ("u1 = u2", "list_contains([u1], u2)", "CASE WHEN id = 1 THEN t ELSE s END IS NOT NULL"):
        with pytest.raises(duckdb.Error, match="Malformed JSON"):
            con.execute(f"SELECT id FROM claim WHERE {raising}").fetchall()
        verdict = _decide(raising, snapshot=_snapshot(types))
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, (raising, verdict)
    # DuckDB quotes a keyword used as a type name: `typeof([])` is `"NULL"[]`, read and rebuilt
    # as spelled, so `COALESCE(attrs, [])` stays approved under the refusal below.
    assert con.execute("SELECT typeof([])").fetchall() == [('"NULL"[]',)]
    assert _parse_type('"NULL"[]') == ("array", ("leaf", '"NULL"', ""))
    assert _castable(_parse_type('"NULL"[]')) == '"NULL"[]'
    # An unnamed field whose type is a quoted keyword (the review gate on the seventeenth round
    # and Codex's seventeenth review): `row(NULL, id)` is STRUCT("NULL", INTEGER), a valid filter.
    assert con.execute("SELECT typeof(row(NULL, 1)), typeof(row(1, []))").fetchall() == [('STRUCT("NULL", INTEGER)', 'STRUCT(INTEGER, "NULL"[])')]
    assert _parse_type('STRUCT("NULL", INTEGER)') == ("struct", [(None, ("leaf", '"NULL"', "")), (None, ("leaf", "INTEGER", ""))])
    assert _parse_type('STRUCT(INTEGER, "NULL"[])') == ("struct", [(None, ("leaf", "INTEGER", "")), (None, ("array", ("leaf", '"NULL"', "")))])
    for valid in ("row(NULL, id) = row(NULL, 1)", "list_contains([row(NULL, id)], row(NULL, 1))",
                  "CASE WHEN id = 1 THEN row(id, []) ELSE row(1, [2]) END IS NOT NULL",
                  # Codex's eighteenth review: the list search's element typed by sqlglot, not DuckDB
                  "list_contains([row(id, [])], row(id, []))", "list_position([row(id, [])], row(1, [])) = 1"):
        assert con.execute(f"SELECT id FROM claim WHERE {valid}").fetchall() == [(1,)], valid
        assert isinstance(_decide(valid, snapshot=_snapshot(types)), Approved), valid
    # A declared type the reader cannot parse at all is refused, not read as an unknown value
    # (asked of the readers directly: a snapshot type sqlglot cannot parse never reaches them).
    from mnemiq.sql.rls import _UNREADABLE, _duckdb_type, _json_inside_a_container, _untypable
    import sqlglot

    u1, u2 = (sqlglot.parse_one(name, read="duckdb") for name in ("u1", "u2"))
    unreadable = lambda column: "UNION(a JSON" if column.name == "u1" else declared["u2"]  # noqa: E731
    assert _duckdb_type(u1, unreadable) is _UNREADABLE
    assert _json_inside_a_container([u1, u2], unreadable) is True
    assert _untypable(u1, unreadable, "duckdb") is True  # a list search over it is refused too
    assert _untypable(u2, unreadable, "duckdb") is False


@pytest.mark.parametrize("row_filter", [
    "list_contains([region], to_json(id))",
    "region = to_json(id)",
    "CASE WHEN id = 1 THEN region ELSE to_json(id) END IS NOT NULL",
    "[to_json(id)] = [region]",
    "CASE WHEN id = 1 THEN [region] ELSE [to_json(id)] END IS NOT NULL",
    "region IN (to_json(id))",
    "list_contains([region], json_object('a', id))",
    "list_contains([region], json_extract(attrs, '$.a'))",
    "[region] = [json_array(id)]",
    # DuckDB's `->` inside a call's arguments or beside an operator is its JSON extract, which
    # sqlglot reads as a lambda: refused as a statement the reader cannot see as DuckDB runs it.
    "list_contains([region], attrs -> '$.a')",
    "region = attrs -> '$.a'",
    "list_has_any([region], [attrs -> '$.a'])",
    # The review gate on the twentieth round: calls that take no lambda, returners the list had
    # missed, and an extract over a list of paths, which is JSON[] and not JSON.
    "list_contains([region], list_any_value(attrs -> ['$.a']))",
    "list_contains([region], array_to_json([id]))",
    "[region] = json_extract(attrs, ['$.a'])",
    "[[region]] = [json_extract(attrs, ['$.a'])]",
    "[region] = json_extract(attrs, ['$.a']::VARCHAR[])",  # a list of paths not spelled as a list
    # Codex's twenty-second review: the json extension's aggregate macros carry no return type
    # in the catalogue, and a text extract loses its type before an implicit conversion.
    "region = (SELECT json_group_array(id) FROM claim)",
    "list_contains([region], (SELECT json_group_structure(attrs) FROM claim))",
    "[region] = [(SELECT json_group_array(id) FROM claim)]",  # the subquery inside a list (the gate)
    # A scalar subquery inside a typed call goes with the call (the gate on the twenty-fourth round).
    "region = to_json((SELECT id FROM claim LIMIT 1))",
    "[region] = [to_json((SELECT id FROM claim LIMIT 1))]",
    "region = json_array((SELECT lower(region) FROM claim LIMIT 1))",
    "[region] = [json_array((SELECT lower(region) FROM claim LIMIT 1))]",
    # A scalar subquery projecting a bare column (the gate on the twenty-fourth round).
    "[region] = [(SELECT attrs FROM claim LIMIT 1)]",
    "[region] = [(SELECT c.attrs FROM claim c LIMIT 1)]",
    "list_contains([region], (SELECT attrs FROM claim LIMIT 1))",
    # Codex's twenty-third review: a set operation's subquery, and a correlated bare column.
    "COALESCE((SELECT attrs FROM claim UNION ALL SELECT attrs FROM claim LIMIT 1), region) IS NOT NULL",
    "[region] = [(SELECT attrs FROM claim UNION SELECT attrs FROM claim LIMIT 1)]",
    # Codex's twenty-fourth review: the branches converted to the unified type, a set query under
    # IN, a quantified comparison, and parenthesised branches.
    "(SELECT attrs FROM claim UNION ALL SELECT region FROM claim LIMIT 1) IS NOT NULL",
    "region IN (SELECT attrs FROM claim UNION ALL SELECT attrs FROM claim)",
    "region = ANY(SELECT attrs FROM claim)",
    "region = ALL(SELECT attrs FROM claim)",  # ALL and SOME wrap a bare SELECT in sqlglot (the gate)
    "region <> ALL(SELECT attrs FROM claim)",
    "region = SOME(SELECT attrs FROM claim)",
    "region = ((SELECT attrs FROM claim WHERE id = 2 LIMIT 1) UNION ALL (SELECT attrs FROM claim LIMIT 0))",
    # Codex's twenty-fifth review: a set operation wider than one column, read per position.
    "EXISTS (SELECT attrs, id FROM claim UNION ALL SELECT region, id FROM claim)",
    "EXISTS (SELECT attrs, id FROM claim INTERSECT SELECT region, id FROM claim)",
    "EXISTS (SELECT attrs, id FROM claim EXCEPT SELECT region, id FROM claim)",
    "EXISTS (VALUES (attrs), (region))",  # a VALUES list's rows unify as branches do (the gate)
])
def test_a_call_returning_json_beside_text_is_read_as_json(row_filter):
    """Codex's nineteenth review of #160: `to_json(id)` was of unknown type, and unknown beside
    text was approved, where DuckDB unifies the text to JSON and parses it on the row. A call
    DuckDB answers with JSON is typed by name, so nothing runs; `[to_json(id)]` is a typed NULL
    to the container probe."""
    con = duckdb.connect()
    con.execute("CREATE TABLE claim(id INT, region VARCHAR, attrs JSON); "
                "INSERT INTO claim VALUES (1, 'north', NULL), (2, 'south', '{\"a\": 1}'::JSON)")
    with pytest.raises(duckdb.Error, match="Malformed JSON"):
        con.execute(f"SELECT id FROM claim WHERE {row_filter}").fetchall()
    verdict = _decide(row_filter)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, (row_filter, verdict)


def test_a_correlated_column_in_a_sourceless_subquery_keeps_its_type():
    """Codex's twenty-third review of #160: `(SELECT region) = 7` was approved, the column
    unknown in a SELECT with no sources, where DuckDB converts the text to a number on the row."""
    con = duckdb.connect()
    con.execute("CREATE TABLE claim(id INT, region VARCHAR, attrs JSON); INSERT INTO claim VALUES (1, 'north', NULL)")
    for raising in ("(SELECT region) = 7", "region = 7", "(SELECT (SELECT region)) = 7"):
        with pytest.raises(duckdb.Error, match="Could not convert"):
            con.execute(f"SELECT id FROM claim WHERE {raising}").fetchall()
        verdict = _decide(raising)
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, (raising, verdict)
    # A VALUES list is a query too (Codex's twenty-fifth review): `region = (VALUES (1))` converts.
    with pytest.raises(duckdb.Error, match="Could not convert"):
        con.execute("SELECT id FROM claim WHERE region = (VALUES (1))").fetchall()
    verdict = _decide("region = (VALUES (1))")
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, verdict
    assert isinstance(_decide("region = (VALUES ('north'))"), Approved)
    running = "(SELECT region) = 'north'"
    assert con.execute(f"SELECT id FROM claim WHERE {running}").fetchall() == [(1,)]
    assert isinstance(_decide(running), Approved)
    # A SELECT with a FROM keeps its own sources (the review gate): a derived column is not the
    # outer base column of the same name, so the cast over the derived text is still refused and
    # the derived number beside a number is still approved.
    derived_text = "(SELECT CAST(id AS BIGINT) FROM (SELECT region AS id FROM claim) LIMIT 1) IS NOT NULL"
    with pytest.raises(duckdb.Error, match="Could not convert"):
        con.execute(f"SELECT id FROM claim WHERE {derived_text}").fetchall()
    assert isinstance(_decide(derived_text), Refusal)
    derived_number = "(SELECT region FROM (SELECT 7 AS region)) = 7"
    assert con.execute(f"SELECT id FROM claim WHERE {derived_number}").fetchall() == [(1,)]
    assert isinstance(_decide(derived_number), Approved)
    # A set operation's branches are unified as DuckDB unifies them, not read as the first's.
    # Each a text value beside a number, refused as `region = 7` is; the engine raises on the
    # rows it reaches (the reversed order and the sourceless branch happen to reach '1' and no
    # row here, and are refused on the type alone, as the bare comparison is).
    for mixed, raises in (("(SELECT id FROM claim UNION ALL SELECT region FROM claim ORDER BY 1 DESC LIMIT 1) = 7", True),
                          ("(SELECT region FROM claim UNION ALL SELECT id FROM claim ORDER BY 1 LIMIT 1) = 7", False),
                          # a correlated column inside a set operation's branch keeps its SELECT's
                          # tree (the gate on the twenty-seventh round: a wrapper built around the
                          # live node cut the branch off from the filter's SELECT)
                          ("EXISTS (SELECT 1 FROM claim UNION ALL SELECT 1 WHERE region = 7)", True),
                          ("EXISTS (SELECT 1 UNION ALL SELECT (SELECT region) = 7)", False)):
        if raises:
            with pytest.raises(duckdb.Error, match="Could not convert"):
                con.execute(f"SELECT id FROM claim WHERE {mixed}").fetchall()
        else:
            con.execute(f"SELECT id FROM claim WHERE {mixed}").fetchall()
        verdict = _decide(mixed)
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, (mixed, verdict)
    for running in ("region IN (SELECT region FROM claim)", "region = ANY(SELECT region FROM claim)"):
        assert con.execute(f"SELECT id FROM claim WHERE {running}").fetchall() == [(1,)]
        assert isinstance(_decide(running), Approved), running


def test_a_text_extract_is_typed_text_so_a_conversion_beside_it_is_read():
    """Codex's twenty-second review of #160: `(attrs ->> '$.a') = 7` was approved, the extract
    being of unknown type, and DuckDB converts the extracted text to a number on the row."""
    con = duckdb.connect()
    con.execute("CREATE TABLE claim(id INT, region VARCHAR, attrs JSON); "
                "INSERT INTO claim VALUES (1, 'north', '{\"a\": \"hidden\"}'::JSON)")
    for raising in ("(attrs ->> '$.a') = 7", "json_extract_string(attrs, '$.a') = 7",
                    "json_extract_path_text(attrs, '$.a') = 1"):
        with pytest.raises(duckdb.Error, match="Could not convert"):
            con.execute(f"SELECT id FROM claim WHERE {raising}").fetchall()
        verdict = _decide(raising)
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, (raising, verdict)
    for running in ("(attrs ->> '$.a') = 'x'", "json_extract_string(attrs, ['$.a']) = ['x']"):
        assert con.execute(f"SELECT id FROM claim WHERE {running}").fetchall() == []
        assert isinstance(_decide(running), Approved), running


def test_a_call_returning_text_beside_text_is_not_refused_for_being_unknown():
    """The residual, by design: a call of unknown type beside text is not refused, since that
    would refuse `lower(region) = 'x'`; a source-defined function returning JSON stays unknown."""
    con = duckdb.connect()
    con.execute("CREATE TABLE claim(id INT, region VARCHAR, attrs JSON); "
                "INSERT INTO claim VALUES (1, 'north', '{\"a\": 1}'::JSON)")
    for row_filter in ("list_contains([region], lower(region))", "[region] = [lower(region)]",
                       "lower(region) = 'north'", "list_contains([region], json_extract_string(attrs, '$.a'))",
                       "list_transform([region], x -> upper(x))[1] = 'NORTH'",  # a lambda DuckDB takes
                       "list_filter([region], x -> x = 'north')[1] = 'north'",
                       "array_apply([region], x -> upper(x))[1] = 'NORTH'",  # the catalogue's list, not a typed one
                       "list_sort([region])[1] = region",  # takes no lambda, reads the column
                       "json_value(attrs, '$.a') = region"):  # returns VARCHAR: the catalogue, not the json_ prefix
        assert con.execute(f"SELECT id FROM claim WHERE {row_filter}").fetchall() is not None
        assert isinstance(_decide(row_filter), Approved), row_filter
    # The typed lists stand in where the catalogue cannot be asked; on this engine they are it.
    from mnemiq.sql.reading import LAMBDA_TAKERS_KNOWN, lambda_takers
    from mnemiq.sql.rls import _JSON_MACROS, _JSON_RETURNERS_KNOWN, _json_returners

    assert _json_returners() == _JSON_RETURNERS_KNOWN | _JSON_MACROS  # the macros carry no catalogue type
    # Where the catalogue cannot be asked, the typed list stands in, the macros with it.
    import mnemiq.sql.rls as rls_module

    def no_catalogue(sql, params=()):
        raise RuntimeError("no catalogue")

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(rls_module, "_JSON_RETURNERS", None)
        patched.setattr(rls_module, "_duckdb_rows", no_catalogue)
        assert _json_returners() == _JSON_RETURNERS_KNOWN | _JSON_MACROS
    assert rls_module._JSON_RETURNERS == _JSON_RETURNERS_KNOWN | _JSON_MACROS  # the live reader again
    assert lambda_takers() == LAMBDA_TAKERS_KNOWN
    # Residuals the gate named (pre-existing): a lambda DuckDB takes is not read for JSON
    # unification inside its body, `list_transform([region], x -> x = to_json(id))[1]`, where
    # `x` is the list's element and the reader does not type a lambda's parameter; and
    # `json_transform` or `from_json` beside text, whose type is the structure they are asked
    # for (typed JSON they would pass beside a JSON value where they return text).
    # The nineteenth round's tightening of the two-list search, both ways (the review gate): a
    # list literal holding a call of unknown type is refused, and the JSON one it closes raises.
    with pytest.raises(duckdb.Error, match="Malformed JSON"):
        con.execute("SELECT id FROM claim WHERE [json_extract(attrs, '$.a')] && [region]").fetchall()
    assert con.execute("SELECT id FROM claim WHERE list_has_any([lower(region)], ['x'])").fetchall() == []
    for two_lists in ("[json_extract(attrs, '$.a')] && [region]", "list_has_any([lower(region)], ['x'])"):
        verdict = _decide(two_lists)
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, (two_lists, verdict)


def test_duckdb_s_types_are_read_in_duckdb_s_own_grammar():
    """The container reading parses DuckDB's type strings itself (the review gate on #160:
    sqlglot's DataType reads a nested unnamed struct as a struct literal). An unnamed struct's
    fields are named by position for the cast, at any depth; an unnamed field of a multi-word
    type is a type, not a name; a type name may hold digits; the other text spellings are
    text."""
    from mnemiq.sql.rls import _TEXT, _castable, _duckdb_type, _parse_type, _text_becomes_json

    assert _castable(_parse_type("STRUCT(JSON)")) == 'STRUCT("f1" JSON)'
    assert _castable(_parse_type("STRUCT(STRUCT(JSON))[]")) == 'STRUCT("f1" STRUCT("f1" JSON))[]'
    assert _castable(_parse_type("STRUCT(TIMESTAMP WITH TIME ZONE, JSON)")) == (
        'STRUCT("f1" TIMESTAMP WITH TIME ZONE, "f2" JSON)')
    assert _castable(_parse_type('STRUCT("a b" INTEGER, c TIMESTAMP WITH TIME ZONE)')) == (
        'STRUCT("a b" INTEGER, "c" TIMESTAMP WITH TIME ZONE)')
    assert _parse_type("INT128") == ("leaf", "INT128", "")
    assert _parse_type("MAP(VARCHAR, DECIMAL(2,1))") == ("map", ("leaf", "VARCHAR", ""), ("leaf", "DECIMAL", "(2,1)"))
    assert _castable(_parse_type("STRUCT(a JSON, b ENUM('x', 'y'))")) == "STRUCT(\"a\" JSON, \"b\" ENUM('x', 'y'))"
    assert _text_becomes_json(_parse_type("STRUCT(VARCHAR)[]"), _parse_type("STRUCT(JSON)[]"))
    assert not _text_becomes_json(_parse_type("INTEGER[]"), _parse_type("JSON[]"))
    # A column the snapshot types in a text spelling other than VARCHAR (a cast's target is
    # rendered VARCHAR or TEXT by sqlglot, so only the snapshot's word reaches the names).
    column = sqlglot.parse_one("region", read="duckdb")
    for spelling in ("NVARCHAR", "NCHAR", "NAME", "VARCHAR"):
        assert _duckdb_type(column, lambda c, spelling=spelling: spelling) is _TEXT, spelling
    assert _duckdb_type(sqlglot.parse_one("CAST(id AS INT128)", read="duckdb"), lambda column: "INTEGER") == "INT128"


def test_a_container_mix_whose_unification_cannot_be_asked_is_refused(monkeypatch):
    """The unification is DuckDB's answer; where it cannot be had (a cast target the reader
    here rebuilt wrongly, which an ENUM without its labels was, Codex's fourteenth review of
    #160), the mix is refused rather than read as a bind fault on no row's value."""
    from mnemiq.sql import rls

    real = rls._duckdb

    def failing(sql, params=()):
        if "COALESCE(" in sql:
            raise RuntimeError("no unification today")
        return real(sql, params)

    monkeypatch.setattr(rls, "_duckdb", failing)
    verdict = _decide("[attrs] = [id]")  # serialised, and approved when the engine can be asked
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, verdict


def test_the_branched_literal_advice_is_duckdb_s_alone(caplog):
    # The operator's log names the cast a text literal on a branch should be written as; on
    # Oracle the branched refusal is NVL's conversion, and the DuckDB advice does not apply
    # (the review gate on b725c67).
    import logging

    with caplog.at_level(logging.WARNING, logger="mnemiq.sql.rls"):
        duck = _decide("CASE WHEN id = 1 THEN 7 ELSE 'north' END = 7")
        assert isinstance(duck, Refusal), duck
        assert "CAST('...' AS type)" in caplog.text
        caplog.clear()
        oracle = _decide("NVL(id, region) IS NOT NULL", engine="oracle")  # the NVL is the node
        assert isinstance(oracle, Refusal), oracle
        assert "can raise on a row's value" in caplog.text
        assert "CAST('...' AS type)" not in caplog.text


def test_a_literal_on_a_branch_never_taken_is_still_refused_where_it_cannot_convert():
    # `COALESCE(NULL, 7, 'x')` never reads 'x' and runs on DuckDB; the checker does not evaluate
    # which branch a row takes, so a literal that cannot convert to the branches' type is refused.
    con = duckdb.connect()
    con.execute("CREATE TABLE claim(id INT, region VARCHAR); INSERT INTO claim VALUES (2, 'north')")
    assert con.execute("SELECT id FROM claim WHERE COALESCE(NULL, 7, 'x') = 7").fetchall() == [(2,)]
    assert isinstance(_decide("COALESCE(NULL, 7, 'x') = 7"), Refusal)
    assert isinstance(_decide("COALESCE(NULL, 7, '8') = 7"), Approved)


def test_a_literal_the_row_chooses_by_a_column_is_refused_without_evaluating_it():
    """`'0'` and `'1'` convert, so this runs on DuckDB; the checker does not evaluate literals,
    so it is refused like the `'x'` form, and the operator writes the literals as numbers."""
    con = duckdb.connect()
    con.execute("CREATE TABLE claim(id INT, region VARCHAR); INSERT INTO claim VALUES (2, 'north')")
    assert con.execute("SELECT id FROM claim WHERE CASE WHEN id > 0 THEN '0' ELSE '1' END = 7"
                       ).fetchall() == []
    assert isinstance(_decide("CASE WHEN id > 0 THEN '0' ELSE '1' END = 7"), Refusal)
    assert isinstance(_decide("CASE WHEN id > 0 THEN 0 ELSE 1 END = 7"), Approved)
    assert isinstance(_decide("CASE WHEN 1 = 1 THEN '0' ELSE '1' END = 7"), Approved), "no column"


def test_a_reader_over_a_branch_that_can_be_text_is_refused():
    for row_filter in ("json_extract_string(CASE WHEN id > 0 THEN attrs ELSE region END, '$.a') IS NOT NULL",
                       "json_extract_string(coalesce(region, '{}'), '$.a') IS NOT NULL"):
        assert isinstance(_decide(row_filter), Refusal), row_filter


# Each JSON reader's arguments where it takes more than the text; the rest take the text alone.
_JSON_ARGS = {"json_extract": "region, '$.a'", "json_extract_string": "region, '$.a'",
              "json_extract_path": "region, '$.a'", "json_extract_path_text": "region, '$.a'",
              "json_value": "region, '$.a'", "json_exists": "region, '$.a'",
              "json_contains": "region, '1'", "json_merge_patch": "region, '{}'",
              "from_json": "region, '\"INTEGER\"'",
              "from_json_strict": "region, '\"INTEGER\"'", "json_transform": "region, '\"INTEGER\"'",
              "json_transform_strict": "region, '\"INTEGER\"'"}


def test_every_duckdb_json_reader_that_quotes_malformed_text_is_refused():
    """Re-measured from `duckdb_functions()` each run, so a reader DuckDB adds fails here."""
    con = duckdb.connect()
    con.execute("CREATE TABLE claim(id INT, region VARCHAR); "
                "INSERT INTO claim VALUES (1, '{\"a\": 1}'), (2, 'north')")
    names = [r[0] for r in con.execute(
        "SELECT DISTINCT function_name FROM duckdb_functions() "
        "WHERE function_type IN ('scalar', 'macro') "  # `json` itself is a macro
        "AND (function_name ILIKE 'json%' OR function_name ILIKE 'from_json%') ORDER BY 1").fetchall()]
    quoting = []
    for name in names:
        call = f"{name}({_JSON_ARGS.get(name, 'region')})"
        try:
            con.execute(f"SELECT id FROM claim WHERE ({call}) IS NOT NULL").fetchall()
        except duckdb.Error as e:
            if "north" in str(e):
                quoting.append(call)
    assert len(quoting) >= 19, quoting  # control: 19 in 1.5.4 at these arguments
    admitted = [c for c in quoting if not isinstance(_decide(f"({c}) IS NOT NULL"), Refusal)]
    assert admitted == [], admitted


@pytest.mark.parametrize("row_filter,raises", [
    ("(VALUES (attrs) UNION ALL SELECT region LIMIT 1) IS NOT NULL", True),
    ("(SELECT region UNION ALL VALUES (attrs) LIMIT 1) IS NOT NULL", True),
    ("(VALUES (attrs) UNION ALL VALUES (region) LIMIT 1) IS NOT NULL", True),
    ("region IN (SELECT 1 UNION ALL VALUES (attrs))", True),
    ("EXISTS (VALUES (attrs) UNION ALL SELECT region)", False),  # runs here; refused as on 30.12
])
def test_a_values_operand_is_typed_by_its_rows(row_filter, raises):
    """sqlglot 30.29 writes a VALUES standing as a set-operation operand as `SELECT * FROM (VALUES
    ...) AS _values`, and the typer read the parser's star in place of the row, so a filter whose
    branches unify JSON with text was approved and raised on the row, quoting it (Codex's review of
    the port, M228). The reading unwraps it, and the operand is typed by its rows as on 30.12."""
    con = duckdb.connect()
    con.execute("CREATE TABLE claim (id INT, region VARCHAR, attrs JSON); "
                "INSERT INTO claim VALUES (1, 'north', '{\"a\": 1}')")
    if raises:
        with pytest.raises(duckdb.ConversionException, match="Malformed JSON"):
            con.execute(f"SELECT id FROM claim WHERE {row_filter}").fetchall()
    verdict = _decide(row_filter)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, verdict


def test_a_reader_sqlglot_gives_a_node_of_its_own_is_refused_like_its_untyped_spelling():
    """sqlglot 30.29 parses `from_json` as `exp.FromJson`, where 30.12 left it `Anonymous`, and the
    reader check named its readers on `Anonymous` alone, so the promoted call was approved and a
    malformed row's text could reach the error (M228). A reader is named by the call the engine
    makes, whatever node sqlglot gives it."""
    assert isinstance(_decide("from_json(region, '\"INTEGER\"') IS NOT NULL"), Refusal)
    from sqlglot import exp

    from mnemiq.sql.rls import _call_args, _call_name

    def args(node):
        return [a.sql() for a in _call_args(node)]

    untyped = exp.Anonymous(this="from_json", expressions=[exp.column("region"),
                                                          exp.Literal.string('"INTEGER"')])
    assert (_call_name(untyped), args(untyped)) == ("from_json", ["region", "'\"INTEGER\"'"])
    if hasattr(exp, "FromJson"):  # the node of its own, on a sqlglot that has one
        typed = exp.FromJson(this=exp.column("region"), expression=exp.Literal.string('"INTEGER"'))
        assert (_call_name(typed), args(typed)) == ("from_json", ["region", "'\"INTEGER\"'"])
    assert _call_name(exp.column("region")) is None  # not a call


# --- refused --------------------------------------------------------------------------------------

@pytest.mark.parametrize("engine,row_filter", [
    ("duckdb", "CAST(region AS INTEGER) > 0"),
    ("duckdb", "region::INTEGER > 0"),
    ("duckdb", "CAST(UPPER(region) AS INTEGER) > 0"),     # an expression's type is unknown
    ("duckdb", "CAST(region || '' AS INTEGER) > 0"),      # Codex's second #153 reproduction
    ("duckdb", "CAST(big AS INTEGER) > 0"),               # narrowing can overflow
    ("duckdb", "strptime(region, '%Y') > TIMESTAMP '2000-01-01'"),
    ("duckdb", "json_extract_string(region, '$.a') = '1'"),
    ("duckdb", "region->>'$.a' = '1'"),
    ("duckdb", "from_json(region, '\"INTEGER\"') > 0"),
    ("duckdb", "id IN (SELECT id FROM entitlement WHERE CAST(who AS INTEGER) > 0)"),
    ("duckdb", "json(region) IS NOT NULL"),
    ("duckdb", "json_value(region, '$.a') = '1'"),
    ("duckdb", "json_contains('[1]', region)"),         # its second argument is parsed too
    ("duckdb", "json_merge_patch('{}', region) IS NOT NULL"),
    ("duckdb", "region = 7"),                             # converted implicitly, row by row
    ("duckdb", "region = (7)"),
    ("duckdb", "(region) = 7"),                           # the column in parentheses (Codex, #160)
    ("duckdb", "7 = ((region))"),
    ("duckdb", "(region) IN (1, 2)"),
    # TRY_CAST to text is text again, which the reader parses (Codex, #160)
    ("duckdb", "json_extract_string(TRY_CAST(region AS VARCHAR), '$.a') = '1'"),
    # The strict transforms raise on a well-formed value that does not fit (Codex, #160)
    ("duckdb", "json_transform_strict(attrs, '{\"a\":\"INTEGER\"}') IS NOT NULL"),
    ("duckdb", "from_json_strict(attrs, '{\"a\":\"INTEGER\"}') IS NOT NULL"),
    ("duckdb", "json_transform_strict(TRY_CAST(region AS JSON), '{\"a\":\"INTEGER\"}') IS NOT NULL"),
    ("duckdb", "region = TRUE"),
    ("oracle", "region = DATE '2000-01-01'"),             # an implicit TO_DATE
    ("duckdb", "region IN (1, 2)"),
    ("duckdb", "id = region"),
    ("duckdb", "region IN (SELECT id FROM entitlement)"),
    ("oracle", "region > 0"),                             # an implicit TO_NUMBER
    ("oracle", "CAST(region AS NUMBER) > 0"),
    ("oracle", "TO_NUMBER(region) > 0"),
    ("oracle", "TO_DATE(region, 'YYYY') > DATE '2000-01-01'"),
    ("oracle", "TO_BINARY_DOUBLE(region) > 0"),
    # sqlglot reads this as TO_DATE and drops the DEFAULT clause, so it would RUN as raising:
    ("oracle", "CAST(region AS DATE DEFAULT NULL ON CONVERSION ERROR, 'YYYY') > DATE '2000-01-01'"),
    # NVL takes its first argument's type, and the comparison converts that text row by row
    # (ORA-01722 on the hidden row, measured; the gate's advisory on #160).
    ("oracle", "NVL(region, id) = 7"),
    ("oracle", "region = NVL(id, 7)"),
    ("oracle", "region = (SELECT 7 FROM ENTITLEMENT)"),  # as Oracle stores the unquoted name
    # NVL and NVL2 convert their other argument to the leading one's type, row by row: ORA-01722
    # on a row whose id is NULL (measured); COALESCE and CASE refuse the mix at parse instead.
    ("oracle", "NVL(id, region) IS NOT NULL"),
    ("oracle", "region = NVL(id, region)"),
    ("oracle", "NVL2(id, id, region) IS NOT NULL"),
    ("oracle", "region = NVL2(id, id, 7)"),                  # typed by its second argument
])
def test_a_conversion_that_can_raise_is_refused_naming_the_engine_s_safe_form(engine, row_filter,
                                                                               caplog):
    with caplog.at_level(logging.WARNING):
        verdict = _decide(row_filter, engine)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, verdict
    assert not verdict.repairable
    safe = {"duckdb": "TRY_CAST(value AS type)",
            "oracle": "DEFAULT NULL ON CONVERSION ERROR"}[engine]
    assert safe in verdict.message
    written = as_stored(row_filter, engine, *_NAMES) if engine == "oracle" else row_filter  # as `_decide` writes it
    assert written.split(" ")[0] not in verdict.message, "the policy's text is the operator's"
    assert "(M159)" in caplog.text, "the operator's log names the conversion"


def test_a_column_the_snapshot_does_not_type_is_unknown_and_refused():
    untyped = {k: None for k in TYPES}
    snapshot = Snapshot(version="v1", source_id="s", created_at="2026-10-15T00:00:00Z",
                        columns=[Column(id=f"{t}.{c}", object_id=t, name=c) for t, c in untyped])
    assert isinstance(_decide("CAST(id AS BIGINT) > 0", snapshot=snapshot), Refusal)
    assert isinstance(_decide("CAST(id AS BIGINT) > 0"), Approved), "control: typed INTEGER"


# --- kept -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("engine,row_filter", [
    ("duckdb", "TRY_CAST(region AS INTEGER) > 0"),
    ("duckdb", "CAST(id AS BIGINT) > 0"),                 # widening
    ("duckdb", "CAST(id AS INTEGER) > 0"),                # the same type
    ("duckdb", "CAST(amount AS VARCHAR) = '10'"),         # every integer renders as text
    ("duckdb", "id = CAST('7' AS INTEGER)"),              # a constant cannot fail on a row
    ("duckdb", "json_extract_string(attrs, '$.a') = '1'"),  # typed JSON already
    ("duckdb", "json_extract_string(TRY_CAST(region AS JSON), '$.a') = '1'"),
    ("duckdb", "json_transform(attrs, '{\"a\":\"INTEGER\"}') IS NOT NULL"),  # NULL where strict raises
    ("duckdb", "json_transform_strict('{\"a\":1}', '{\"a\":\"INTEGER\"}') IS NOT NULL"),  # a constant
    ("duckdb", "id IN (SELECT id FROM entitlement WHERE who = 'r')"),
    ("duckdb", "region = '7'"),
    ("duckdb", "(region) = '7'"),                         # parentheses change no type
    ("duckdb", "(id) = 7"),
    ("duckdb", "id IN (1, 2)"),
    ("duckdb", "amount = id"),
    ("oracle", "CAST(region AS NUMBER DEFAULT NULL ON CONVERSION ERROR) > 0"),
    ("oracle", "TO_NUMBER(region DEFAULT NULL ON CONVERSION ERROR) > 0"),
    ("oracle", "CAST(region AS DATE DEFAULT NULL ON CONVERSION ERROR) > DATE '2000-01-01'"),
    ("oracle", "NVL(region, id) IS NOT NULL"),                # text leads: id renders as text
])
def test_a_conversion_that_cannot_raise_is_kept(engine, row_filter):
    assert isinstance(_decide(row_filter, engine), Approved), row_filter


def test_a_write_under_a_raising_filter_is_refused_too():
    snapshot = _snapshot()
    grants = GrantSet(frozenset({"claim"}), writable=frozenset({"claim"}),
                      row_filters={"claim": "CAST(region AS INTEGER) > 0"})
    verdict = decide_write("DELETE FROM claim WHERE id = 1", visible_schema(snapshot, grants),
                           grants, policy=build_access_policy(snapshot, grants), dialect="duckdb",
                           target="duckdb", writes_enabled=True)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, verdict


def test_through_the_agent_the_hidden_value_reaches_no_one(tmp_path):
    """The finding's own door: 3 model calls, and the repair prompt carried the hidden value."""
    from mnemiq.adapters.duckdb import DuckDBAdapter
    from mnemiq.agent.loop import Agent
    from mnemiq.agent.synthesize import FakeSynthesizer
    from mnemiq.cache.store import L1Cache, TwoTierCache
    from mnemiq.contract import DeferralReason, IdentityContext
    from mnemiq.generate.generator import FakeGenerator
    from mnemiq.semantic.retrieval import ContextPacket, RetrievedCard

    path = str(tmp_path / "s.duckdb")
    con = duckdb.connect(path)
    con.execute("CREATE TABLE claim(id INT, region VARCHAR, amount INT, big BIGINT, attrs JSON);"
                "CREATE TABLE entitlement(id INT, who VARCHAR);"
                "INSERT INTO claim VALUES (1, '7', 10, 1, NULL), (2, 'secret_hidden_value', 20, 2, NULL)")
    con.close()
    grants = GrantSet(frozenset({"claim"}), row_filters={"claim": "CAST(region AS INTEGER) > 0"})
    generator = FakeGenerator(['{"sql": "SELECT id FROM claim", "reason": "ok"}'] * 3)
    agent = Agent(generator=generator, synthesizer=FakeSynthesizer("x"),
                  adapter=DuckDBAdapter.duckdb(path), cache=TwoTierCache(L1Cache()))
    packet = ContextPacket(question="which claims?", grant_fingerprint=grants.fingerprint,
                           enrichment_version="v1",
                           cards=[RetrievedCard(object_id="claim", card="TABLE claim", score=1.0)], withheld=None)
    answer = agent.answer(packet, _snapshot(), grants,
                          IdentityContext(tenant_id="t", principal_id="u", roles=["r"]))
    assert len(generator.calls) == 1, generator.calls
    assert answer.deferred and answer.reason_code is DeferralReason.UNGOVERNABLE, answer
    assert "secret_hidden_value" not in answer.answer


# --- Oracle, live: the advised forms run over a bad hidden row ------------------------------------

DSN = os.environ.get("MNEMIQ_ORACLE_TEST_DSN")


@pytest.mark.integration
@pytest.mark.skipif(not DSN, reason="set MNEMIQ_ORACLE_TEST_DSN to run against Oracle")
def test_on_oracle_the_advised_forms_run_where_the_raising_one_fails():
    oracledb = pytest.importorskip("oracledb")
    con = oracledb.connect(user=os.environ.get("MNEMIQ_ORACLE_TEST_USER", "appuser"),
                           password=os.environ.get("MNEMIQ_ORACLE_TEST_PASSWORD", "apppw"), dsn=DSN)
    cur = con.cursor()
    # Every visible column, since the policy's derived table projects them all.
    data = ("(SELECT 1 AS id, '7' AS region, 10 AS amount, 1 AS big, NULL AS attrs, "
            "DATE '2000-01-01' AS d FROM dual "
            "UNION ALL SELECT 2, 'north', 20, 2, NULL, NULL FROM dual "
            "UNION ALL SELECT NULL, 'south', 30, 3, NULL, NULL FROM dual) claim")  # NULL id: NVL reads region
    try:
        # (as run here, as decided): the snapshot knows entitlement, the database knows dual.
        for raising, decided in (("CAST(region AS NUMBER) > 0", None), ("region > 0", None),
                                 ("NVL(region, id) = 7", None), ("region = NVL(id, 7)", None),
                                 ("NVL(id, region) IS NOT NULL", None), ("region = NVL(id, region)", None),
                                 ("NVL2(id, id, region) IS NOT NULL", None),
                                 ("region = NVL2(id, id, 7)", None),
                                 ("region = (SELECT 7 FROM dual)", "region = (SELECT 7 FROM ENTITLEMENT)")):
            with pytest.raises(oracledb.DatabaseError, match="ORA-01722"):
                cur.execute(f"SELECT id FROM {data} WHERE {raising}").fetchall()
            verdict = _decide(decided or raising, "oracle")
            assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, (
                raising, verdict)
        for safe in ("CAST(region AS NUMBER DEFAULT NULL ON CONVERSION ERROR) > 0",
                     "TO_NUMBER(region DEFAULT NULL ON CONVERSION ERROR) > 0"):
            verdict = _decide(safe, "oracle")
            assert isinstance(verdict, Approved), (safe, verdict)
            sql = verdict.target_sql.replace("FROM CLAIM", f"FROM {data}")  # as Oracle stores it (M223)
            assert cur.execute(sql).fetchall() == [(1,)], sql
    finally:
        con.close()


# --- an extract's path decides its shape (Codex's twenty-sixth review of #160) -------------------

@pytest.mark.parametrize("row_filter", [
    "json_extract_string(attrs, region) = 7",
    "attrs ->> region = 7",
    "json_extract_string(attrs, CAST(region AS VARCHAR)) = 7",
])
def test_a_text_column_as_the_path_makes_the_extract_one_text_value_converted_on_the_row(row_filter):
    # Typed as a list for any path but one string literal, the extract beside a number read as
    # a list beside a number and was approved, where DuckDB extracts one text value through a
    # VARCHAR path and converts it on the row (measured, the hidden value in the error).
    con = duckdb.connect()
    con.execute("CREATE TABLE claim(id INT, region VARCHAR, attrs JSON); "
                "INSERT INTO claim VALUES (1, '$.a', '{\"a\": \"north\"}'), (2, '$.a', '{\"a\": \"7\"}')")
    with pytest.raises(duckdb.ConversionException, match="north"):
        con.execute(f"SELECT id FROM claim WHERE {row_filter}").fetchall()
    verdict = _decide(row_filter)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, verdict
    assert "TRY_CAST(value AS type)" in verdict.message
    for safe in ("json_extract_string(attrs, region) = 'x'", "json_extract_string(attrs, region) IS NOT NULL"):
        assert con.execute(f"SELECT id FROM claim WHERE {safe}").fetchall() is not None
        assert isinstance(_decide(safe), Approved), safe


@pytest.mark.parametrize("row_filter", [
    "json_extract_string(attrs, lower(region)) = 'x'",
    "json_extract_string(attrs, [region]) = 'x'",
])
def test_a_path_whose_shape_the_reader_cannot_tell_is_refused_naming_the_path(row_filter):
    # A call, or a list of anything but string literals: scalar or list is the engine's call,
    # and either reading approves a conversion the other refuses, so neither is taken.
    verdict = _decide(row_filter)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, verdict
    assert "one string literal, a list of string literals, or a text column" in verdict.message
    # Beside a number the comparison's own refusal comes first, the walk being top-down: its
    # advice is the conversion's, not the path's.
    beside_a_number = _decide(row_filter.replace("= 'x'", "= 7"))
    assert isinstance(beside_a_number, Refusal) and beside_a_number.code is RefusalCode.INVALID_ROW_FILTER
    assert "TRY_CAST(value AS type)" in beside_a_number.message
    # A list of string literals keeps the list reading: refused beside a list of text, as before.
    assert isinstance(_decide("[json_extract(attrs, ['$.a'])] = [region]"), Refusal)
    assert isinstance(_decide("list_contains([region], json_extract_string(attrs, ['$.a']))"), Approved)


def test_a_nested_extract_is_typed_from_the_original_node():
    # The review gate on the thirtieth round: the nested-call loop typed the tree COPY's call,
    # whose column path no resolver knows, so a list-typed column path read as no shape and
    # the extract fell to the scalar leaf. Typed from the original, the list stays a list.
    # (DuckDB binds a list-typed column path as an error, so the difference is in the type
    # alone; pinned at the typing function.)
    from sqlglot import exp, parse_one
    from mnemiq.sql.rls import _pure_type

    def typed(sql):
        # Known by identity, as the resolver knows a statement's columns: a copy's are unknown.
        value = parse_one(sql, read="duckdb")
        known = {id(c): "VARCHAR[]" if c.name == "paths" else TYPES.get(("claim", c.name))
                 for c in value.find_all(exp.Column)}
        return _pure_type(value, lambda column: known.get(id(column)))

    assert typed("[json_extract_string(attrs, paths)]") == "VARCHAR[][]"
    assert typed("[json_extract_string(attrs, '$.a')]") == "VARCHAR[]"
    assert typed("json_extract_string(attrs, paths)") == "VARCHAR[]"


# --- text beside a typed container inside a container (Codex's twenty-seventh review of #160) ---

@pytest.mark.parametrize("row_filter", [
    "[json_extract_string(attrs, ['$.a'])] = [region]",
    "[json_extract_path_text(attrs, ['$.a'])] = [region]",
    "[region] = [[id]]",
    "{'a': region} = {'a': [id]}",
    "{'a': region, 'b': 1} = {'b': 1, 'a': [id]}",   # fields paired by name (the review gate)
    "{'b': 1, 'a': region} = {'a': [id], 'b': 1}",
    "{'A': region} = {'a': [id]}",                    # names folded as DuckDB folds them
    "[TRY_CAST([id] AS UNION(a INTEGER[]))] = [TRY_CAST(region AS UNION(a VARCHAR))]",  # Codex's 28th
    "[union_value(a := [id])] = [union_value(a := region)]",                          # Codex's 29th
    "[union_extract(TRY_CAST(region AS UNION(a VARCHAR)), 'a')] = [[id]]",
    "TRY_CAST([id] AS UNION(a INTEGER[])) = TRY_CAST(region AS UNION(a VARCHAR))",
])
def test_text_beside_a_typed_container_inside_a_container_is_cast_on_the_row(row_filter):
    # VARCHAR[][] beside VARCHAR[]: DuckDB casts the text element to a list, and the hidden
    # row's text is no list (measured, its value in the error); a row whose text parses as a
    # list runs. The container check looked for JSON alone and approved it.
    con = duckdb.connect()
    con.execute("CREATE TABLE claim(id INT, region VARCHAR, attrs JSON); INSERT INTO claim VALUES (1, 'north', '{\"a\": \"7\"}')")
    with pytest.raises(duckdb.ConversionException, match="north"):
        con.execute(f"SELECT id FROM claim WHERE {row_filter}").fetchall()
    con.execute("DELETE FROM claim; INSERT INTO claim VALUES (1, '[7]', '{\"a\": \"7\"}')")
    con.execute(f"SELECT id FROM claim WHERE {row_filter}").fetchall()
    verdict = _decide(row_filter)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, verdict


@pytest.mark.parametrize("row_filter", [
    "[region] = [['x']]",        # a literal container is coerced to the text (measured)
    "[['x']] = [region]",
    "[region] = [{'a': 1}]",
    "[[region]] = [[['x']]]",
    "[region] = [7]",            # a number inside a container is serialised, not the text parsed
    "{'a': region} = {'a': 7}",
    "['x'] = [[id]]",            # a literal text cast to a list fails on no row's value
    "{'A': region} = {'a': region}",   # names folded (Codex's twenty-eighth review: refused before)
    "{'A': attrs} = {'a': attrs}",
    "[TRY_CAST(region AS UNION(a VARCHAR))] = [TRY_CAST(region AS UNION(a VARCHAR))]",
    "[union_value(a := region)] = [union_value(a := region)]",
    "[union_extract(TRY_CAST(region AS UNION(a VARCHAR)), 'a')] = ['x']",
])
def test_a_literal_container_or_a_number_beside_text_inside_a_container_runs(row_filter):
    con = duckdb.connect()
    con.execute("CREATE TABLE claim(id INT, region VARCHAR, attrs JSON); INSERT INTO claim VALUES (1, 'north', '{\"a\": \"7\"}')")
    try:
        con.execute(f"SELECT id FROM claim WHERE {row_filter}").fetchall()
    except duckdb.ConversionException as error:
        assert "north" not in str(error)  # a literal's failure, on no row's value
    assert isinstance(_decide(row_filter), Approved), row_filter


def test_a_union_extract_at_the_top_level_is_typed_from_its_argument():
    # The extract of a NULL stand-in is typed NULL by DuckDB, so the member is read off the
    # argument's own type: beside a number the text member converts on the row (measured).
    con = duckdb.connect()
    con.execute("CREATE TABLE claim(id INT, region VARCHAR); INSERT INTO claim VALUES (1, 'north')")
    raising = "union_extract(TRY_CAST(region AS UNION(a VARCHAR)), 'a') = 7"
    with pytest.raises(duckdb.ConversionException, match="north"):
        con.execute(f"SELECT id FROM claim WHERE {raising}").fetchall()
    verdict = _decide(raising)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, verdict
    assert isinstance(_decide("union_extract(union_value(a := region), 'a') = 7"), Refusal)
    running = "union_extract(TRY_CAST(region AS UNION(a VARCHAR)), 'a') = 'x'"
    con.execute(f"SELECT id FROM claim WHERE {running}").fetchall()
    assert isinstance(_decide(running), Approved)


_TYPED_PART_RUNS = [
    "list_append([[lower(region)]], TRY_CAST([region] AS VARCHAR[])) = [[region], [region]]",  # Codex's 37th
    "list_prepend(TRY_CAST([region] AS VARCHAR[]), [[lower(region)]]) = [[region], [region]]",
    "list_append([[lower(region)]], tags) = [[region], [region]]",
    "list_prepend(tags, [[lower(region)]]) = [[region], [region]]",
    "list_append(tags, lower(region)) = [region, region]",
    "list_concat([[lower(region)]], [tags]) = [[region], [region]]",
    "list_concat([lower(region)], tags) = [region, region]",
    "list_concat([[lower(region)]], TRY_CAST([[region]] AS VARCHAR[][])) = [[region], [region]]",  # a concatenated typed list is a list of the result's type
    "list_slice(tags, 1, 1) = [region]",
    "list_slice(TRY_CAST([region] AS VARCHAR[]), 1, 1) = [region]",
    "list_slice(tags, 1, length(lower(region))) = [region]",   # the slice unknown by its index, its list typed
    "list_slice(TRY_CAST([region] AS VARCHAR[]), 1, length(lower(region))) = [region]",
    "list_transform([lower(region)], x -> tags) = [[region]]",
    "list_append([{'a': lower(region)}], TRY_CAST(region AS STRUCT(a VARCHAR))) = [{'a': region}, {'a': region}]",
    # a lambda's parameter is the element of the list walked, typed by DuckDB (Codex's 39th)
    "list_transform([attrs], x -> x) = [attrs]",
    "list_transform([tags], x -> x) = [tags]",
    "list_transform([attrs], x -> CAST(x AS JSON)) = [attrs]",
    "list_transform(tags, (x, i) -> i) = [1]",
    "list_filter(tags, x -> true) = tags",                       # a filtered list is the list's type
    "list_filter(tags, x -> x = 'north') = tags",
    "list_transform([lower(region)], x -> x) = [region]",      # the parameter bound to a text element
    "list_filter([lower(region)], x -> true) = [region]",
    "list_transform(tags, x -> lower(x)) = tags",
    # the body's own comparisons read the parameter typed (the gate on round 47)
    "list_filter([attrs], x -> x = attrs) = [attrs]",
    "list_filter(tags, x -> x = region) = tags",
    "list_filter(tags, x -> x = 'a') = tags",
    "list_transform(tags, (x, i) -> i = 1) = [true]",
    "attrs = '{\"a\": 1}'",                                      # a literal JSON converts
    # a part of the parameter, typed as DuckDB types the part of a typed NULL (the gate)
    "list_filter([[attrs]], x -> x[1] = attrs) = [[attrs]]",
    "list_filter([{'k': tags}], x -> x.k = tags) = [{'k': tags}]",
    "list_filter([{'k': region}], x -> x['k'] = 'north') = [{'k': region}]",
    "list_reduce([attrs], (acc, x) -> x) = attrs",                # reduce binds the element second
    "list_reduce(tags, (acc, x) -> CASE WHEN x = region THEN x ELSE acc END) = region",   # the element compared in the body: text beside text; bound as the index, a number beside a text column
    "list_reduce(tags, (acc, x, i) -> acc || x || i::VARCHAR) = 'northnorth1'",
    # a text parameter reads the row, and is no constant and no literal (the gate's third round)
    "list_filter(tags, x -> TRY_CAST(x AS INT) = 1) = tags",
    "list_filter([id], x -> x = 1) = [id]",
    "list_filter(tags, x -> x = 'north') = tags",
    # a parameter captured from an outer lambda, through the inner one (Codex's fortieth review)
    "list_transform([attrs], x -> list_transform(tags, y -> x = attrs)) IS NOT NULL",
    "list_transform(tags, x -> list_transform(tags, y -> x = y)) IS NOT NULL",
    "list_transform([attrs], x -> list_transform(tags, x -> x = region)) IS NOT NULL",   # the inner x shadows: text
    "list_reduce(tags, (acc, x) -> acc || x, 'z') = 'znorth'",    # the accumulator typed from the initial value (the gate)
    "list_reduce(tags, (acc, x) -> acc || x, region) = 'northnorth'",   # a text initial, the accumulator text (round 48)
    "list_reduce(tags, (acc, x) -> CASE WHEN acc = 'z' THEN acc ELSE acc END, lower(region)) IS NOT NULL",   # an untyped text initial, by its shape
    # the literal rule's operators: LIKE reads JSON as text and runs, and a literal JSON parses
    "attrs LIKE 'a'",
    "attrs = '\"a\"'",
    "attrs IN ('{}')",
]
_TYPED_PART_RAISES = [
    "list_transform([[lower(region)]], x -> region) = [[region]]",   # a typed text against a list
    # a parameter spelled in another case than declared: DuckDB binds it to the parameter here
    # (the inner X shadows the outer x, JSON against text, and the row raises) and to a column
    # of the folded name in a SELECT list where one is in scope, so the filter is no predicate
    # (Codex's forty-first review; the review gate on round 50)
    "list_transform(tags, x -> list_transform([attrs], X -> x = region)) IS NOT NULL",
    "list_transform([attrs], x -> list_transform(tags, y -> X = 'z')) IS NOT NULL",
    "list_transform([[attrs]], x -> list_transform(tags, y -> X[1] = region)) IS NOT NULL",
    "list_transform([{'k': attrs}], x -> list_transform(tags, y -> X.k = region)) IS NOT NULL",
    "list_transform([lower(region)], x -> TRY_CAST(x AS VARCHAR)) = [[region]]",
    "list_transform([lower(region)], x -> id) = [[id]]",            # a typed number too (the gate)
    "list_transform([lower(region)], x -> {'a': id}) = [[region]]",  # and a typed struct
    "list_append([lower(region)], attrs) = [region, region]",       # a JSON part: the text sibling parsed on the row
    "list_append([[lower(region)]], [attrs]) = [[region], [region]]",
    "list_concat([lower(region)], [attrs]) = [region, region]",
    "list_concat([lower(region)], TRY_CAST(region AS JSON[])) = [region, region]",
    "list_append([lower(region)], TRY_CAST(region AS JSON)) = [region, region]",
    "list_append([lower(region)], attrs->'$.a') = [region, region]",
    # a lambda's parameter bound to a JSON element meets text (Codex's 39th: approved, raising)
    "list_transform([attrs], x -> x) = [region]",
    "{'a': list_transform([attrs], x -> x)} = {'a': [region]}",
    "list_transform([attrs], x -> x) = list_transform([region], x -> x)",
    "list_transform([attrs, lower(region)], x -> x) = [attrs]",   # the list walked raises by itself
    "list_transform([lower(region)], x -> x) = [attrs]",          # a text element where JSON is
    "list_filter([lower(region)], x -> true) = [attrs]",
    "list_filter(tags, x -> true) = [attrs]",
    "list_transform([TRY_CAST(lower(region) AS JSON)], x -> x) = [region]",   # the parameter bound to a JSON element of a list the reader cannot type
    "list_filter([TRY_CAST(lower(region) AS JSON)], x -> true) = [region]",
    # the body's own comparisons, the parameter a JSON element (the gate on round 47)
    "list_filter([attrs], x -> x = region) = [attrs]",
    "list_filter([attrs], x -> x = 'a') = [attrs]",
    "list_transform([attrs], x -> x = region) = [true]",
    "len(list_filter([attrs], x -> x = region)) = 1",
    "attrs = 'a'",                                              # a literal no JSON parses, beside JSON (the gate)
    # a part of the parameter (the gate's second round)
    "list_filter([[attrs]], x -> x[1] = region) = [[attrs]]",
    "list_filter([{'k': attrs}], x -> x.k = region) = [{'k': attrs}]",
    "list_filter([{'k': attrs}], x -> x['k'] = 'a') = [{'k': attrs}]",
    "list_transform([[attrs]], x -> x[1] = region) = [true]",
    "list_reduce([attrs], (acc, x) -> x) = region",
    # a text parameter beside a number is converted on the row (the gate's third round)
    "list_filter(tags, x -> x = id) = tags",
    "list_filter(tags, x -> id = x) = tags",
    "list_filter(tags, x -> x = 1) = tags",
    "list_filter(tags, x -> x::INT = 1) = tags",
    "list_filter([region], x -> x = id) = [region]",
    "list_transform(tags, x -> x = id) = [true]",
    "len(list_filter(tags, x -> x = id)) = 1",
    "list_filter([[attrs]], x -> x = [region]) = [[attrs]]",     # the parameter no literal side to exempt
    # a parameter captured from an outer lambda, its parts and containers inside the inner one
    # (Codex's fortieth review: the free-parameter probe read the nearest lambda alone)
    "list_transform([[attrs]], x -> list_transform(tags, y -> x[1] = region)) IS NOT NULL",
    "list_transform([{'k': attrs}], x -> list_transform(tags, y -> x.k = region)) IS NOT NULL",
    "list_transform([attrs], x -> list_transform(tags, y -> [x] = [y])) IS NOT NULL",
    "list_filter([tags], x -> x = [attrs]) = [tags]",
    # the accumulator typed from the initial value, and a parameter over a JSON-holding list the
    # reader cannot type (the gate's round on the fourth draft)
    "list_reduce(tags, (acc, x) -> CASE WHEN acc = 'z' THEN acc ELSE acc END, attrs) = attrs",
    "list_reduce(tags, (acc, x) -> CASE WHEN acc = id THEN acc ELSE acc END, region) IS NOT NULL",   # a text initial beside a number (round 48)
    "list_reduce(tags, (acc, x) -> CASE WHEN acc = 1 THEN acc ELSE acc END, region) IS NOT NULL",
    "list_reduce(tags, (acc, x) -> CASE WHEN acc = 'z' THEN acc ELSE acc END, TRY_CAST(lower(region) AS JSON)) IS NOT NULL",   # an untyped JSON initial, by its shape
    "list_filter([TRY_CAST(lower(region) AS JSON)], x -> x = 'zz') IS NOT NULL",
    "list_filter([TRY_CAST(lower(region) AS JSON)], x -> x = region) IS NOT NULL",
    # the literal rule's operators, each a conversion of the literal to JSON
    "attrs <> 'a'",
    "attrs > 'a'",
    "attrs IN ('a')",
    "'a' = attrs",
]


def _typed_part_world():
    con = duckdb.connect()
    con.execute("CREATE TABLE claim(id INT, region VARCHAR, attrs JSON, tags VARCHAR[]); "
                "INSERT INTO claim VALUES (1, 'north', '{\"a\": 1}', ['north'])")
    return con, _snapshot({**TYPES, ("claim", "tags"): "VARCHAR[]"})


@pytest.mark.parametrize("row_filter", _TYPED_PART_RUNS)
def test_a_typed_part_of_an_unknown_value_meets_its_slot_by_type(row_filter):
    # Codex's thirty-seventh review: a list the reader can type, appended to an unknown list,
    # was walked as an untyped part and refused where it meets the element's list type, though
    # a list against a list runs. A typed part (a column, a cast, a pure value) meets its slot
    # by type: a slice over a typed list and a concatenated typed list are lists of the
    # result's type, a lambda returning a typed list too.
    con, snapshot = _typed_part_world()
    con.execute(f"SELECT id FROM claim WHERE {row_filter}").fetchall()
    assert isinstance(_decide(row_filter, snapshot=snapshot), Approved), row_filter


@pytest.mark.parametrize("row_filter", _TYPED_PART_RAISES)
def test_a_typed_part_meeting_a_container_or_holding_json_is_refused(row_filter):
    # By shape, a typed leaf against a list slot is the cast on the row (`x -> region` returns
    # VARCHAR, `x -> id` INTEGER, where a list is compared: the gate's round, the number
    # approved by a walk that flagged text alone). A part whose type holds JSON makes the unknown's own
    # type JSON, and an untyped sibling's text is parsed as JSON on the row: approved before
    # this round and raising, measured while fixing the review's finding.
    con, snapshot = _typed_part_world()
    with pytest.raises(duckdb.ConversionException):
        con.execute(f"SELECT id FROM claim WHERE {row_filter}").fetchall()
    verdict = _decide(row_filter, snapshot=snapshot)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, verdict


def test_a_parameter_spelled_in_another_case_is_no_predicate():
    # The review gate on round 50, measured on DuckDB 1.5.4: in a SELECT list a parameter
    # spelled in another case than declared binds to a column of the folded name where one is in
    # scope (`list_transform(tags, X -> x)` reads the column `x`), so a filter reading one through
    # a subquery's projection was an oracle on a hidden column; in a WHERE it binds the
    # parameter. Refused whichever way DuckDB would bind it; spelled as declared, it runs.
    from mnemiq.sql.rls import _validate_filter
    schema = {"claim": {"id"}}
    oracle = "(SELECT list_transform(['q'], X -> x) FROM claim LIMIT 1) = ['SECRET']"
    assert _validate_filter(oracle, {"id"}, "duckdb", schema) is None
    assert _validate_filter("(SELECT list_transform(['q'], x -> x) FROM claim LIMIT 1) = ['SECRET']", {"id"}, "duckdb", schema) is not None
    con, snapshot = _typed_part_world()
    for row_filter in ("list_transform(tags, X -> x = region) IS NOT NULL",
                       "list_transform(tags, x -> list_transform([attrs], X -> x)) IS NOT NULL",   # a body that is the bare name (the gate)
                       "list_transform([attrs], x -> list_transform(tags, X -> x = region)) IS NOT NULL",
                       "list_transform([attrs], x -> list_transform(tags, y -> X = attrs)) IS NOT NULL"):
        con.execute(f"SELECT id FROM claim WHERE {row_filter}").fetchall()   # DuckDB binds the parameter in a WHERE
        verdict = _decide(row_filter, snapshot=snapshot)
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, (row_filter, verdict)
    assert isinstance(_decide("list_transform(tags, X -> X = region) IS NOT NULL", snapshot=snapshot), Approved)
    # a struct field or key spelled like a parameter in another case names no parameter
    # (Codex's forty-second review): DuckDB runs these, and the parameters are spelled as declared
    for row_filter in ("list_transform([{X: tags}], x -> list_transform(x.X, y -> y = region)) = [[true]]",
                       "list_transform([{X: tags}], x -> list_transform(x.x, y -> y = region)) = [[true]]",
                       "list_transform(tags, x -> {X: x}.X = region) = [true]"):   # the key inside the body (the gate)
        assert con.execute(f"SELECT id FROM claim WHERE {row_filter}").fetchall() == [(1,)], row_filter
        assert isinstance(_decide(row_filter, snapshot=snapshot), Approved), row_filter


_PART_RULES_RUN = [
    "{'a': lower(region), 'b': attrs} = {'a': 'x', 'b': attrs}",   # a struct's fields never unify with each other (the gate on round 45)
    "row(lower(region), attrs) = row('x', attrs)",
    "(lower(region), attrs) = ('x', attrs)",
    "MAP {lower(region): attrs} = MAP {'x': attrs}",              # nor a map's keys with its values
    "map_from_entries([(lower(region), attrs)]) = map_from_entries([('x', attrs)])",
    "list_append([{'a': lower(region), 'b': attrs}], {'a': 'x', 'b': attrs}) = [{'a': 'x', 'b': attrs}]",
    "list_concat([{'a': lower(region)}], [{'b': attrs}]) = [{'a': 'x', 'b': attrs}]",   # a field the other lacks reads NULL
    "[{'a': lower(region)}, {'b': attrs}] = [{'a': 'x', 'b': attrs}]",
    "list_append([id], attrs) = [1, 2]",                      # a JSON part beside a number is serialised
    "[TRY_CAST(region AS INTEGER)] = [region]",              # the typed side serialised beside text
    "[TRY_CAST(region AS BOOLEAN)] = [region]",
    "[TRY_CAST(region AS BLOB)] = [region]",
    "list_transform([lower(region)], x -> TRY_CAST(region AS DATE)) = [region]",
    "{'a': region} = {'b': [id]}",                            # a field the other side lacks reads NULL (Codex's 38th)
    "[{'a': region}] = [{'b': [id]}]",
    "list_transform([lower(region)], x -> TRY_CAST({'a': region} AS STRUCT(a VARCHAR))) = [{'b': region}]",
    "list_transform([lower(region)], x -> TRY_CAST({'a': region} AS STRUCT(a VARCHAR))) = [{'b': [id]}]",
    "list_filter([{'a': lower(region), 'b': attrs}], x -> true) = [{'a': region, 'b': attrs}]",   # a filtered list is its list's shape (round 47)
]
_PART_RULES_RAISE = [
    "[{'a': lower(region)}, {'a': attrs}] = [{'a': 'x'}]",    # a list unifies its items field-wise (the gate on round 45)
    "list_append([{'a': lower(region)}], {'a': attrs}) = [{'a': 'x'}]",
    "[[lower(region)], [attrs]] = [['x']]",
    "array_value({'a': lower(region)}, {'a': attrs}) = [{'a': 'x'}]",   # the call-form constructor unifies its items too
    "list_append([{'b': 1}, {'a': lower(region)}], {'a': attrs}) = [{'a': attrs}]",   # the items' unified shape, not the first's, meets the element
    "[attrs, 1, lower(region)] = [attrs, '1', 'x']",          # JSON wins the leaf, the text parsed
    "lower(region) = attrs",                                  # an unknown beside JSON: text where JSON is, at the top
    "[lower(region)] = [attrs]",
    "{'a': lower(region)} = {'a': attrs}",                    # and by field name
    "list_append([id], attrs) = [region, region]",            # a JSON part where the slot holds text
    "MAP {1: lower(region), 2: attrs} = MAP {1: 'x', 2: attrs}",   # a map's values with the values
    "MAP {lower(region): 1, attrs: 2} = MAP {'x': 1, attrs: 2}",   # and its keys with the keys
    "[row(lower(region), 1), row(attrs, 2)] = [row('x', 1)]",
    "list_append([row(lower(region))], row(attrs)) = [row(lower(region))]",   # a row's parts by position (the gate on round 46)
    "list_concat([row(lower(region))], [row(attrs)]) = [row(lower(region))]",
    "list_append([lower(region)], attrs) = ['north', '{}']",  # a JSON part beside text raises by itself (Codex's 38th)
    "list_append([region], attrs) = ['x']",
    "list_append([lower(region)], attrs) = list_append([region], attrs)",
    "list_append([lower(region)], TRY_CAST(region AS JSON)) = ['x']",
    "[TRY_CAST(region AS BIT)] = [region]",                  # a leaf DuckDB converts text to (Codex's 38th)
    "[TRY_CAST(region AS UUID)] = [region]",
    "[TRY_CAST(region AS VARINT)] = [region]",
    "list_transform([lower(region)], x -> TRY_CAST(region AS BIT)) = [region]",
    "{'a': region, 'c': 1} = {'b': 1, 'a': [id]}",            # the fields both sides name still pair
    "list_transform([lower(region)], x -> TRY_CAST({'a': region, 'c': 1} AS STRUCT(a VARCHAR, c INTEGER))) = [{'b': 1, 'a': [id]}]",
]


@pytest.mark.parametrize("row_filter", _PART_RULES_RUN)
def test_a_part_meets_its_slot_as_duckdb_unifies_them(row_filter):
    # Codex's thirty-eighth review: a struct field the other side lacks is filled with NULL,
    # not a shape mismatch; a number, a date or a boolean beside text inside a container is
    # serialised; a JSON part beside a number too.
    con, snapshot = _typed_part_world()
    con.execute(f"SELECT id FROM claim WHERE {row_filter}").fetchall()
    assert isinstance(_decide(row_filter, snapshot=snapshot), Approved), row_filter


@pytest.mark.parametrize("row_filter", _PART_RULES_RAISE)
def test_a_part_duckdb_converts_on_the_row_is_refused(row_filter):
    # The same review: a JSON part beside a text or untyped part makes the builder's own type
    # JSON and the text is parsed on the row, whatever the value is compared to (a literal
    # list, another unknown); a text leaf beside a BIT, UUID or VARINT leaf inside a
    # container is cast to it on the row, asked of DuckDB with no data; the struct fields
    # both sides name still pair by name.
    con, snapshot = _typed_part_world()
    with pytest.raises(duckdb.ConversionException):
        con.execute(f"SELECT id FROM claim WHERE {row_filter}").fetchall()
    verdict = _decide(row_filter, snapshot=snapshot)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, verdict


@pytest.mark.parametrize("row_filter", [
    "[union_extract(union_value(a := region), 'a' || '')] = [[id]]",
    "[union_extract(union_value(a := region), CAST('a' AS VARCHAR))] = [[id]]",
])
def test_a_union_extract_with_a_non_literal_tag_is_refused_naming_the_tag(row_filter):
    # Codex's thirtieth review: a constant tag the engine resolves and the reader cannot left
    # the whole container unknown, and the comparison, which casts the text to a list on the
    # row, was approved (measured: raises quoting the hidden row's value).
    con = duckdb.connect()
    con.execute("CREATE TABLE claim(id INT, region VARCHAR); INSERT INTO claim VALUES (1, 'north')")
    with pytest.raises(duckdb.ConversionException, match="north"):
        con.execute(f"SELECT id FROM claim WHERE {row_filter}").fetchall()
    verdict = _decide(row_filter)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, verdict
    # Inside a container the comparison's own refusal comes first (an unknown value beside a
    # typed list, the thirty-seventh round); beside a number the tag's advice shows.
    top = _decide("union_extract(union_value(a := region), 'a' || '') = 7")
    assert isinstance(top, Refusal) and "tag as one string literal" in top.message, top


@pytest.mark.parametrize("row_filter", [
    "[struct_insert({'a': id}, b := region)] = [{'a': id, 'b': [id]}]",
    "list_transform([region], x -> x) = [[id]]",
    "[lower(region)] = [[id]]",
    "{'a': lower(region)} = {'a': [id]}",
    "lower(region) = [id]",    # at the top level the same: the untyped value meets a list
    "lower(region) = ['x']",   # and a literal list too: at the top level the text is cast to it (the gate)
    "MAP {1: lower(region)} = MAP {1: [id]}",   # a map's value and a row's field walked too (Codex's 32nd)
    "MAP {lower(region): 1} = MAP {[id]: 1}",
    "row(lower(region)) = row([id])",
    "list_pack(lower(region)) = [[id]]",              # the call-form list constructors walked (Codex's 34th)
    "list_append([region], lower(region)) = [[id], [id]]",   # the list-building calls walked (Codex's 35th)
    "list_append([[region]], [lower(region)]) = [[[id]]]",   # an appended list is one element (Codex's 36th)
    "list_prepend([lower(region)], [[region]]) = [[[id]]]",
    "list_transform([region], x -> lower(x)) = [[id]]",
    "list_transform([[id]], x -> lower(region)) = [[id]]",   # the lambda's body alone meets the list
    "list_concat([region], [lower(region)]) = [[id]]",
    "MAP([1], [lower(region)]) = MAP([1], [[id]])",   # the call-form constructors walked too (Codex's 33rd)
    "MAP([lower(region)], [1]) = MAP([[id]], [1])",
    "map_from_entries([(1, lower(region))]) = map_from_entries([(1, [id])])",
    "MAP(list_distinct([lower(region)]), [1]) = MAP([[id]], [1])",   # a keys argument that is no literal (the gate)
    "map_from_entries([{'key': lower(region), 'value': 1}]) = map_from_entries([{'key': [id], 'value': 1}])",  # a struct entry
    "map_from_entries([struct_pack(key := lower(region), value := 1)]) = map_from_entries([{'key': [id], 'value': 1}])",  # an entry the walk cannot read
])
def test_an_unknown_value_beside_a_typed_container_is_refused(row_filter):
    # Codex's thirty-first review: a call the reader cannot type was dropped from the container
    # comparison and the rest read as safe, where the engine casts the text it holds to the
    # container's shape on the row (measured, the hidden value in the error).
    con = duckdb.connect()
    con.execute("CREATE TABLE claim(id INT, region VARCHAR); INSERT INTO claim VALUES (1, 'north')")
    with pytest.raises(duckdb.ConversionException, match="north"):
        con.execute(f"SELECT id FROM claim WHERE {row_filter}").fetchall()
    verdict = _decide(row_filter)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, verdict
    # Where the untyped part meets text, or the container is literals alone, unknown stays
    # approved by design.
    for running in ("[region] = [lower(region)]", "[lower(region)] = ['x']", "lower(region) = 'x'",
                    "MAP {1: lower(region)} = MAP {1: region}", "row(lower(region)) = row(region)",
                    "(lower(region), 1) = (region, 1)",
                    "array_value(lower(region)) = [region]", "list_pack(lower(region)) = [region]",
                    "list_append([region], lower(region)) = [region, region]", "list_prepend(lower(region), [region]) = [region, region]",
                    "list_concat([region], [lower(region)]) = [region, region]", "array_slice([lower(region)], 1, 1) = [region]",
                    "list_slice([lower(region)], 1, 1) = [region]", "list_transform([region], x -> lower(x)) = [region]",
                    "list_slice(list_slice([lower(region)], 1, 1), 1, 1) = [region]",
                    "list_append([[region]], [lower(region)]) = [[region], [region]]",
                    "list_prepend([lower(region)], [[region]]) = [[region], [region]]",
                    "array_prepend([lower(region)], [[region]]) = [[region], [region]]",
                    "list_transform([[id]], x -> lower(region)) = [region]",   # the input list says nothing of the output
                    "MAP([1], [lower(region)]) = MAP([1], [region])",
                    "map_from_entries([(1, lower(region))]) = map_from_entries([(1, region)])",
                    "map_from_entries([{'key': lower(region), 'value': 1}]) = map_from_entries([{'key': region, 'value': 1}])"):
        con.execute(f"SELECT id FROM claim WHERE {running}").fetchall()
        assert isinstance(_decide(running), Approved), running


def test_a_map_lookup_is_typed_from_stand_ins():
    # `element_at` joins the pure calls (the thirty-eighth round): DuckDB types it from NULL
    # stand-ins as a LIST of the map's value type, so the suite's map-lookup filters beside a
    # literal list stay typed rather than unknown, which the bare-unknown rule would refuse.
    from sqlglot import exp, parse_one
    from mnemiq.sql.rls import _pure_type

    def typed(sql):
        value = parse_one(sql, read="duckdb")
        known = {id(c): TYPES.get(("claim", c.name)) for c in value.find_all(exp.Column)}
        return _pure_type(value, lambda column: known.get(id(column)))

    assert typed("element_at(MAP(['a'], [id]), 'a')") == "INTEGER[]"
    assert typed("element_at(MAP([region], [1]), 'x')") == "INTEGER[]"
    assert isinstance(_decide("element_at(MAP([region], [1]), 'x') = [1]"), Approved)


def test_a_map_entry_the_walk_cannot_read_is_the_cast():
    # An entry that is neither a two-part row nor a struct is read as the cast, fail-closed
    # (the gate on the fortieth round: an empty walk passed it as safe). The engine rejects a
    # three-part entry at bind time, so no row premise; the refusal is the rule's own.
    verdict = _decide("map_from_entries([(1, lower(region), 2)]) = map_from_entries([(1, [id])])")
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, verdict


@pytest.mark.parametrize("row_filter", ["array_slice(lower(region), 1, 1) = [[id]]", "list_slice(lower(region), 1, 1) = [[id]]",
                                        "array_slice(lower(region), 1, 1) = ['x']", "list_slice(lower(region), 1, 2) = ['x']",
                                        "list_slice(list_slice(lower(region), 1, 3), 1, 2) = [[id]]",   # through any depth
                                        "list_slice(list_slice(lower(region), 1, 3), 1, 2) = ['x']"])
def test_a_slice_over_text_is_text_and_meets_a_list_as_the_cast(row_filter):
    # The gate on the forty-second round: a slice over text slices the text and is text, so
    # beside a list of lists the engine casts the sliced piece on the row (its first letter in
    # the error here); read as a list it would have passed. Any first argument that is no list
    # syntax is the cast.
    con = duckdb.connect()
    con.execute("CREATE TABLE claim(id INT, region VARCHAR); INSERT INTO claim VALUES (1, 'north')")
    with pytest.raises(duckdb.ConversionException, match="VARCHAR with value 'n"):  # 'n' or 'no', the slice
        con.execute(f"SELECT id FROM claim WHERE {row_filter}").fetchall()
    verdict = _decide(row_filter)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, verdict


def test_a_map_literals_bare_key_is_read_and_installed_as_the_engine_reads_it():
    # Codex's forty-third review of #160: DuckDB reads a MAP literal's bare key as an expression,
    # the lambda's parameter here, and sqlglot wrote it back as the text 'X', so the filter
    # installed kept the row the filter written removed. Read as the column it is, the key is a
    # parameter spelled in another case, no predicate (the case guard); a key spelled as the
    # engine reads it is installed as written, the same rows as the text where the plain
    # rendering gave others; and a key naming no column of the table is held to the table,
    # where it reached the engine before.
    types = {**TYPES, ("claim", "tags"): "VARCHAR[]", ("claim", "X"): "VARCHAR"}
    con = duckdb.connect()
    con.execute("CREATE TABLE claim(id INT, region VARCHAR, amount INT, big BIGINT, attrs JSON, d DATE, tags VARCHAR[], \"X\" VARCHAR); "
                "INSERT INTO claim VALUES (1, 'north', 1, 1, '{\"a\": 1}', DATE '2026-01-01', ['north'], 'qx')")
    reversed_ = "list_transform(tags, x -> MAP {X: x}[x] IS NULL) = [true]"
    assert con.execute(f"SELECT id FROM claim WHERE {reversed_}").fetchall() == []
    plain = sqlglot.parse_one(reversed_, read="duckdb").sql(dialect="duckdb")
    plain_rows = con.execute(f"SELECT id FROM claim WHERE {plain}").fetchall()
    # sqlglot 30.12 wrote the key back as the text, which keeps the row; 30.29 keeps it bare, the
    # same rows as written (M228). Either way the verdicts below must hold.
    assert ("MAP {'X': x}" in plain, plain_rows) in [(True, [(1,)]), (False, [])], plain
    verdict = _decide(reversed_, snapshot=_snapshot(types))
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, verdict
    for row_filter in ("list_transform(tags, x -> MAP {x: 1}[x] = 1) = [true]",   # the key is the parameter
                       "list_transform(['south'], \"x.region\" -> MAP {\"x.region\": 1}[region] IS NULL) = [true]",   # quoted, the parameter still (Codex's forty-sixth)
                       "list_transform([1], x -> list_transform(tags, y -> MAP {x: 1}[1] = 1)) = [[true]]",   # bound outside the body typed
                       "MAP {region: 1}[region] = 1",                                # the key is a column
                       "MAP {\"X\": 1}['qx'] = 1",                                   # quoted, a column still
                       "MAP {'X': 1}['X'] = 1",                                      # a string, as written
                       "{X: 1}.X = 1"):                                              # a struct's key is a name
        rows = con.execute(f"SELECT id FROM claim WHERE {row_filter}").fetchall()
        assert rows == [(1,)], row_filter
        verdict = _decide(row_filter, snapshot=_snapshot(types))
        assert isinstance(verdict, Approved), (row_filter, verdict)
        assert con.execute(verdict.target_sql).fetchall() == rows, verdict.target_sql
    with pytest.raises(duckdb.Error):
        con.execute("SELECT id FROM claim WHERE MAP {nowhere: 1} IS NOT NULL")
    verdict = _decide("MAP {nowhere: 1} IS NOT NULL", snapshot=_snapshot(types))
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, verdict


def test_a_map_keyed_by_a_lambdas_parameter_is_typed_by_the_parameter():
    # Found by the mutation run on round 54: a MAP literal keyed by a JSON-typed parameter and
    # looked up with text converts the text on the row (`MAP {x: 1}[region]` under `x -> ...`
    # over `[attrs]`, Malformed JSON on the hidden row), and the key, a parameter the pure typer
    # could not type, left the map untyped and the lookup approved, before round 53 as after it
    # (the function form, `MAP([x], [1])[region]`, was refused). The parameter's type stands in
    # for the key, as for any reference bound outside the value probed; the text-keyed twin and
    # the key bound inside the value run and are approved.
    con = duckdb.connect()
    con.execute("CREATE TABLE claim(id INT, region VARCHAR, attrs JSON, tags VARCHAR[]); "
                "INSERT INTO claim VALUES (1, 'north', '{\"a\": 1}', ['north'])")
    types = {**TYPES, ("claim", "tags"): "VARCHAR[]"}
    for raising in ("list_transform([attrs], x -> MAP {x: 1}[region]) = [1]",
                    "list_transform([attrs], x -> list_transform(tags, y -> MAP {x: 1}[y] = 1)) = [[true]]",
                    "list_transform([attrs], x -> element_at(MAP {x: 1}, region)) = [[1]]",
                    "list_transform([region], x -> json_extract_string(MAP {x: 1}::VARCHAR, '$.a')) = ['y']"):   # the key reads the row
        with pytest.raises(duckdb.Error, match="Malformed JSON"):
            con.execute(f"SELECT id FROM claim WHERE {raising}").fetchall()
        verdict = _decide(raising, snapshot=_snapshot(types))
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, (raising, verdict)
    for safe in ("list_transform(tags, x -> MAP {x: 1}[region]) = [1]",
                 "list_transform([attrs], x -> MAP {x: 1}[x]) = [1]"):
        assert con.execute(f"SELECT id FROM claim WHERE {safe}").fetchall() == [(1,)], safe
        assert isinstance(_decide(safe, snapshot=_snapshot(types)), Approved), safe


def test_a_row_filter_the_target_cannot_print_is_the_policys_refusal():
    # Codex's forty-seventh review of #160: a MAP literal keyed by a column in a row filter printed
    # for Postgres or Oracle raised out of `decide` for every statement on the table. The statement
    # as asked prints, so the refusal is the policy's, never the model's to repair; on DuckDB the
    # filter installs.
    types = {**TYPES, ("claim", "tags"): "VARCHAR[]"}
    grants = GrantSet(frozenset({"claim"}), row_filters={"claim": "MAP {region: 1}[region] = 1"})
    for engine in ("postgres", "oracle"):
        claim = stored("claim", engine)
        snapshot = _snapshot({(stored(t, engine), stored(c, engine)): ty for (t, c), ty in types.items()})
        held = GrantSet(frozenset({claim}), row_filters={claim: grants.row_filters["claim"]})
        verdict = decide(f"SELECT id FROM {claim}", visible_schema(snapshot, held), dialect="duckdb",
                        target=engine, policy=build_access_policy(snapshot, held))
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.POLICY_TARGET_UNSUPPORTED, (engine, verdict)
        assert not verdict.repairable
    verdict = decide("SELECT id FROM claim", visible_schema(_snapshot(types), grants), dialect="duckdb",
                    target="duckdb", policy=build_access_policy(_snapshot(types), grants))
    assert isinstance(verdict, Approved) and "MAP {region: 1}" in unpinned(verdict.target_sql), verdict
    # the write path the same: the write as asked prints, its governed rewrite does not (the review
    # gate on round 61). Postgres alone: on Oracle `apply_row_filters_to_write` refuses every UPDATE or
    # DELETE of a row-filtered table before the render step, with this same code (the gate on round 62)
    writable = GrantSet(frozenset({"claim"}), writable=frozenset({"claim"}), row_filters={"claim": "MAP {region: 1}[region] = 1"})
    verdict = decide_write("UPDATE claim SET region = 'x' WHERE id = 1", visible_schema(_snapshot(types), writable), writable,
                           policy=build_access_policy(_snapshot(types), writable), dialect="duckdb", target="postgres",
                           writes_enabled=True)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.POLICY_TARGET_UNSUPPORTED, verdict
    assert "policy" in verdict.message and not verdict.repairable, verdict


def test_a_text_value_in_a_boolean_position_is_a_raising_conversion():
    # Codex's fifty-first review of #160: DuckDB converts a value to BOOLEAN where a boolean is
    # consumed, and text that is no boolean's spelling raises on the row, so `region IS TRUE` over
    # 'north' failed every read and write of the table while both deciders approved it; the
    # validator's enumerated comparisons never saw the sides of AND and OR, NOT's operand, IS TRUE,
    # a CASE or IF condition, a simple CASE's operand beside a boolean WHEN value, or any WHERE,
    # HAVING or ON the filter holds (the review gate on round 69: a subquery's WHERE, an aggregate's
    # FILTER, a HAVING, a join's ON). A number converts, TRY_CAST gives NULL, a text literal reads no
    # row, and a value the reader cannot type is not counted, as nowhere else.
    con = duckdb.connect()
    con.execute("CREATE TABLE claim(id INT, region VARCHAR, amount INT, big BIGINT, attrs JSON, d DATE); "
                "INSERT INTO claim VALUES (1, 'north', 1, 1, '{\"a\": 1}', DATE '2026-01-01')")
    for raising in ("region IS TRUE", "region IS FALSE", "region AND true", "region OR id = 1", "NOT region", "region",
                    "CASE WHEN region THEN true ELSE false END", "IF(region, true, false)", "amount > 0 AND region",
                    "(region) IS TRUE", "NOT (region)", "CASE region WHEN true THEN true ELSE false END",
                    "CASE region WHEN (1 = 1) THEN true ELSE false END", "CASE region WHEN id > 0 THEN true ELSE false END",
                    "id IN (SELECT id FROM claim WHERE region)", "EXISTS (SELECT 1 FROM claim AS c WHERE c.region)",
                    "(SELECT count(*) FILTER (WHERE region) FROM claim) > 0",
                    "id IN (SELECT id FROM claim GROUP BY id, region HAVING region)",
                    "id IN (SELECT c.id FROM claim AS c JOIN claim AS d ON c.region)"):
        with pytest.raises(duckdb.Error, match="Could not convert string"):
            con.execute(f"SELECT id FROM claim WHERE {raising}").fetchall()
        verdict = _decide(raising)
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, (raising, verdict)
    grants = GrantSet(frozenset({"claim"}), writable=frozenset({"claim"}), row_filters={"claim": "region IS TRUE"})
    verdict = decide_write("DELETE FROM claim WHERE id = 1", visible_schema(_snapshot(), grants), grants,
                           policy=build_access_policy(_snapshot(), grants), dialect="duckdb", target="duckdb", writes_enabled=True)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, verdict
    for safe, rows in (("id IS TRUE", [(1,)]), ("id AND true", [(1,)]), ("TRY_CAST(region AS BOOLEAN) IS TRUE", []),
                       ("(region = 'north') IS TRUE", [(1,)]), ("region IS NULL", []), ("NOT region IS NULL", [(1,)]),
                       ("CASE WHEN id > 0 THEN region END = 'north'", [(1,)]), ("'true' AND id = 1", [(1,)]),
                       ("'yes' AND id = 1", [(1,)]), ("id IN (SELECT id FROM claim WHERE id IS TRUE)", [(1,)])):
        assert con.execute(f"SELECT id FROM claim WHERE {safe}").fetchall() == rows, safe
        assert isinstance(_decide(safe), Approved), safe
    # a text constant that is no boolean's spelling raises too, on the operator's own text and no row's
    # value: a boolean position counts no literal, as the comparisons count none (`'north' = id` is
    # approved the same); the failure is the text's, not the data's, and over an empty table the
    # statement runs, so nothing here promises it is caught at install (a literal on a branched value
    # is counted, where the branch's type converts it: M159's `COALESCE(attrs, 'x')`)
    for constant in ("'north' AND id = 1", "CAST('north' AS VARCHAR) AND id = 1"):
        with pytest.raises(duckdb.Error, match="Could not convert string"):
            con.execute(f"SELECT id FROM claim WHERE {constant}").fetchall()
        assert isinstance(_decide(constant), Approved), constant
    # a value the reader cannot type is not counted, as nowhere else: `upper(region)` raises and passes
    with pytest.raises(duckdb.Error, match="Could not convert string"):
        con.execute("SELECT id FROM claim WHERE upper(region) IS TRUE").fetchall()
    assert isinstance(_decide("upper(region) IS TRUE"), Approved)


def test_a_list_filters_lambda_result_is_a_boolean_position_and_a_simple_cases_arm_is_not():
    # Codex's fifty-second review of #160: `list_filter(tags, x -> x)` converts each text element to
    # BOOLEAN and raises on 'north', and the boolean positions of round 69 never saw a lambda's result;
    # and a simple CASE's arms are IF nodes to the parser, so round 70's IF rule read a text WHEN value
    # as a condition and refused `CASE region WHEN region THEN ...`, which compares and runs.
    con = duckdb.connect()
    con.execute("CREATE TABLE claim(id INT, region VARCHAR, amount INT, big BIGINT, attrs JSON, d DATE, tags VARCHAR[]); "
                "INSERT INTO claim VALUES (1, 'north', 1, 1, '{\"a\": 1}', DATE '2026-01-01', ['north'])")
    types = {**TYPES, ("claim", "tags"): "VARCHAR[]"}
    for raising in ("list_filter(tags, x -> x) = tags", "filter(tags, x -> x) = tags", "array_filter(tags, x -> x) = tags",
                    # a boolean operand converts each text WHEN value (the review gate on round 73)
                    "CASE true WHEN region THEN true ELSE false END", "CASE id = 1 WHEN region THEN true ELSE false END",
                    # an IF as the operand or the ELSE result is a condition under the CASE (Codex's fifty-third review)
                    "CASE IF(region, true, false) WHEN true THEN true ELSE false END",
                    "CASE id WHEN 2 THEN true ELSE IF(region, true, false) END"):
        with pytest.raises(duckdb.Error, match="Could not convert string"):
            con.execute(f"SELECT id FROM claim WHERE {raising}").fetchall()
        verdict = _decide(raising, snapshot=_snapshot(types))
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, (raising, verdict)
    for safe, rows in (("list_filter(tags, x -> TRY_CAST(x AS BOOLEAN)) = tags", []), ("list_filter(tags, x -> x = 'north') = tags", [(1,)]),
                       ("list_filter([id], x -> x) = [id]", [(1,)]), ("CASE region WHEN region THEN true ELSE false END", [(1,)]),
                       ("CASE 'north' WHEN region THEN true ELSE false END", [(1,)])):
        assert con.execute(f"SELECT id FROM claim WHERE {safe}").fetchall() == rows, safe
        assert isinstance(_decide(safe, snapshot=_snapshot(types)), Approved), safe


def test_a_rendering_that_loses_a_try_cast_is_refused():
    # M217 (Codex's forty-ninth review of #160): sqlglot writes `TRY_CAST(region AS INT)` as `CAST` for
    # Postgres, MySQL and SQLite with no warning, so a row filter validated as a non-raising
    # conversion ran as a raising one there, and on SQLite, whose CAST gives 0 for text it cannot
    # read, admitted the row the filter excluded. The rendering is re-read in the target's dialect,
    # and a lost TRY_CAST is the render step's refusal: the policy's where the filter brought it, the
    # statement's where the statement did. DuckDB keeps it and runs it as written.
    lite = sqlite3.connect(":memory:")
    lite.executescript("CREATE TABLE claim (id INTEGER, region TEXT); INSERT INTO claim VALUES (1, 'north')")
    assert lite.execute("SELECT id FROM claim WHERE CAST(region AS INTEGER) IS NOT NULL").fetchall() == [(1,)]  # the drift admits the row
    con = duckdb.connect()
    con.execute("CREATE TABLE claim (id INTEGER, region VARCHAR); INSERT INTO claim VALUES (1, 'north')")
    assert con.execute("SELECT id FROM claim WHERE TRY_CAST(region AS INT) IS NOT NULL").fetchall() == []
    types = {**TYPES, ("claim", "tags"): "VARCHAR[]"}
    grants = GrantSet(frozenset({"claim"}), row_filters={"claim": "TRY_CAST(region AS INT) IS NOT NULL"})
    for engine in ("postgres", "mysql", "sqlite"):
        verdict = decide("SELECT id FROM claim", visible_schema(_snapshot(types), grants), dialect="duckdb",
                        target=engine, policy=build_access_policy(_snapshot(types), grants))
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.POLICY_TARGET_UNSUPPORTED, (engine, verdict)
        verdict = decide("SELECT TRY_CAST(region AS INT) AS r FROM claim", visible_schema(_snapshot(types), GrantSet(frozenset({"claim"}))),
                        dialect="duckdb", target=engine)
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNPRINTABLE_FOR_TARGET and "TRY_CAST" in verdict.message, (engine, verdict)
        # the row-cap fallback renders the same way (sqlglot cannot parse the cap after ROLLUP)
        verdict = decide("SELECT TRY_CAST(region AS INT) AS r, count(*) AS n FROM claim GROUP BY ROLLUP (region)",
                        visible_schema(_snapshot(types), GrantSet(frozenset({"claim"}))), dialect="duckdb", target=engine)
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNPRINTABLE_FOR_TARGET, (engine, verdict)
    verdict = decide("SELECT id FROM claim", visible_schema(_snapshot(types), grants), dialect="duckdb",
                    target="duckdb", policy=build_access_policy(_snapshot(types), grants))
    assert isinstance(verdict, Approved) and "TRY_CAST(region AS INT)" in unpinned(verdict.target_sql), verdict
    # and the capped ROLLUP twin stays approved on DuckDB: the check re-reads the uncapped render, the
    # capped one being the text sqlglot cannot parse (the review gate on round 68)
    verdict = decide("SELECT TRY_CAST(region AS INT) AS r, count(*) AS n FROM claim GROUP BY ROLLUP (region)",
                    visible_schema(_snapshot(types), GrantSet(frozenset({"claim"}))), dialect="duckdb", target="duckdb")
    assert isinstance(verdict, Approved) and "TRY_CAST" in verdict.target_sql and "ROLLUP" in verdict.target_sql, verdict


def test_a_raising_filter_the_target_cannot_print_is_still_refused_not_raised():
    # Codex's forty-eighth review of #160: `CAST(MAP {region: 1}[region] AS INT) = 1` is a raising
    # conversion, and the refusal's log line printed the filter for the engine, which raised for
    # Postgres and Oracle before the refusal was built, so the one policy failed every read and
    # write of its table. The log prints what it can; the refusal is the validator's on DuckDB, and
    # decided as DuckDB for another engine the filter is not applied at all (M218): refused either
    # way, never raised.
    types = {**TYPES, ("claim", "tags"): "VARCHAR[]"}
    grants = GrantSet(frozenset({"claim"}), writable=frozenset({"claim"}),
                      row_filters={"claim": "CAST(MAP {region: 1}[region] AS INT) = 1"})
    for engine in ("duckdb", "postgres", "oracle", "mysql", "sqlite"):
        code = RefusalCode.INVALID_ROW_FILTER if engine == "duckdb" else RefusalCode.POLICY_TARGET_UNSUPPORTED
        claim = stored("claim", engine)
        snapshot = _snapshot({(stored(t, engine), stored(c, engine)): ty for (t, c), ty in types.items()})
        held = GrantSet(frozenset({claim}), writable=frozenset({claim}),
                        row_filters={claim: grants.row_filters["claim"]})
        verdict = decide(f"SELECT id FROM {claim}", visible_schema(snapshot, held), dialect="duckdb",
                        target=engine, policy=build_access_policy(snapshot, held))
        assert isinstance(verdict, Refusal) and verdict.code is code, (engine, verdict)
        id_ = stored("id", engine)
        verdict = decide_write(f"INSERT INTO {claim} ({id_}) SELECT {id_} FROM {claim}", visible_schema(snapshot, held), held,
                               policy=build_access_policy(snapshot, held), dialect="duckdb", target=engine,
                               writes_enabled=True)
        assert isinstance(verdict, Refusal) and verdict.code is code, (engine, verdict)


def test_a_dotted_map_key_in_a_row_filter_is_no_predicate():
    # Codex's forty-fourth review of #160: `list_transform([{region: 'south'}], x -> MAP {x.region:
    # 1}[region] IS NULL) = [false]` removes every row (the key is the element's field, 'south', and
    # the lookup finds nothing), and installed as `MAP {region: 1}` it kept every row, the parser
    # having read the key as its last part alone. The text's tokens say so, and the filter is no
    # predicate; the spelling sqlglot keeps, `(x.region)`, is installed to the text's rows.
    con = duckdb.connect()
    con.execute("CREATE TABLE claim(id INT, region VARCHAR, amount INT, big BIGINT, attrs JSON, d DATE, tags VARCHAR[]); "
                "INSERT INTO claim VALUES (1, 'north', 1, 1, '{\"a\": 1}', DATE '2026-01-01', ['north'])")
    types = {**TYPES, ("claim", "tags"): "VARCHAR[]"}
    for dotted in ("list_transform([{region: 'south'}], x -> MAP {x.region: 1}[region] IS NULL) = [false]",
                   "list_transform([{region: 'south'}], \u00e9 -> MAP {\u00e9.region: 1}[region] IS NULL) = [false]"):  # Codex's forty-fifth
        assert con.execute(f"SELECT id FROM claim WHERE {dotted}").fetchall() == [], dotted
        verdict = _decide(dotted, snapshot=_snapshot(types))
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, (dotted, verdict)
    kept = "list_transform([{region: 'south'}], x -> MAP {(x.region): 1}[region] IS NULL) = [false]"
    assert con.execute(f"SELECT id FROM claim WHERE {kept}").fetchall() == []
    verdict = _decide(kept, snapshot=_snapshot(types))
    assert isinstance(verdict, Approved), verdict
    assert con.execute(verdict.target_sql).fetchall() == []

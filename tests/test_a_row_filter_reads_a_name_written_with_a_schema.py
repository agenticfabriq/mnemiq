"""In a federation, a row filter may write a column with its table's catalog, its schema, or both. The filter that runs
reads the table DuckDB reads from the filter's own words; a name no table of its queries has refuses the filter, as the
policy's, and the log says which name."""
from __future__ import annotations

import itertools
import re

import duckdb
import pytest

from mnemiq.authz.grants import GrantSet
from mnemiq.sql.decide import decide
from mnemiq.sql.decide_write import decide_write
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.rls import raising_conversion
from mnemiq.sql.verdict import Approved, ApprovedWrite, Refusal, RefusalCode

SCHEMA = {f"{catalog}.{table}": {"id", "x"} for catalog in ("fa", "fb") for table in ("o", "t")}
REGISTRIES = [{"fa": "main", "fb": "main"}, {"fa": "main", "fb": "public"}, {"fa": "main", "fb": "fa"}, {"fa": "fb", "fb": "fa"}]
NAMES = ["o", "fa.o", "fb.o", "main.o", "public.o", "fa.main.o", "fb.public.o", "fb.fa.o", "fa.fb.o"]
AROUND = [("fa.o", "fb.o"), ("fb.o", "fa.o")]


def _sources(registry, numbers="VARCHAR", other="VARCHAR"):
    con = duckdb.connect()
    con.execute("ATTACH ':memory:' AS fa; ATTACH ':memory:' AS fb")
    for (catalog, schema), kind in zip(registry.items(), (numbers, other), strict=True):
        con.execute(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}")
        value = "7" if kind == "INTEGER" else f"'{catalog}'"
        for table in ("o", "t"):
            con.execute(f"CREATE TABLE {catalog}.{schema}.{table} (id INTEGER, x {kind})")
            con.execute(f"INSERT INTO {catalog}.{schema}.{table} VALUES (1, {value})")
    return con


def _in_full(sql, registry):
    """`sql` with each table of a FROM written with its schema, as DuckDB needs it."""
    return re.sub(r"\bFROM (fa|fb)\.([ot])\b", lambda found: f"FROM {found[1]}.{registry[found[1]]}.{found[2]}", sql)


def _filtered(registry, text, **policy):
    return decide("SELECT id FROM fa.t", SCHEMA, None, dialect="duckdb", target="duckdb", registry=registry,
                  policy=AccessPolicy(policy_schema=SCHEMA, row_filters={"fa.t": text}, **policy))


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("registry", REGISTRIES, ids=lambda registry: "-".join(registry.values()))
def test_a_filter_s_names_are_read_as_its_words_are(registry, name, caplog):
    con = _sources(registry)
    for (outer, near), value in itertools.product(AROUND, ("fa", "fb")):
        text = f"EXISTS (SELECT 1 FROM {outer} WHERE EXISTS (SELECT 1 FROM {near} WHERE {name}.x = '{value}'))"
        caplog.clear()
        verdict = _filtered(registry, text)
        try:
            rows = con.execute(_in_full(f"SELECT id FROM fa.t WHERE {text}", registry)).fetchall()
        except duckdb.BinderException:
            assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, (text, verdict)
            assert verdict.message == "The row-access policy for 'fa.t' is not a valid predicate."
            assert f"{name}.x" in caplog.text
            continue
        assert isinstance(verdict, Approved), (text, verdict)
        assert con.execute(verdict.target_sql).fetchall() == rows, (text, verdict.target_sql)
    con.close()


@pytest.mark.parametrize("registry, name", [(REGISTRIES[0], "fa.o"), (REGISTRIES[1], "public.o"), (REGISTRIES[2], "fa.o")],
                         ids=["main-main", "main-public", "main-fa"])
def test_a_conversion_in_a_filter_is_held_to_the_type_of_the_column_it_reads(registry, name):
    """A conversion that can fail on a row refuses the filter, and one that cannot is kept: by the type of the column
    the name reads, whichever source of the two holds the numbers."""
    kept = 0
    for (outer, near), numbers in itertools.product(AROUND, ("fa", "fb")):
        kinds = [("INTEGER" if catalog == numbers else "VARCHAR") for catalog in ("fa", "fb")]
        types = {f"{catalog}.{table}": {"id": "INTEGER", "x": kind} for catalog, kind in zip(("fa", "fb"), kinds, strict=True)
                 for table in ("o", "t")}
        con = _sources(registry, *kinds)
        text = f"EXISTS (SELECT 1 FROM {outer} WHERE EXISTS (SELECT 1 FROM {near} WHERE CAST({name}.x AS BIGINT) > 0))"
        verdict = _filtered(registry, text, policy_types=types)
        try:
            rows = con.execute(_in_full(f"SELECT id FROM fa.t WHERE {text}", registry)).fetchall()
        except duckdb.ConversionException:
            assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, (text, verdict)
            continue
        assert isinstance(verdict, Approved) and con.execute(verdict.target_sql).fetchall() == rows == [(1,)], verdict
        kept += 1
        con.close()
    assert kept == 2


def test_a_write_reads_a_filtered_table_so():
    registry = REGISTRIES[2]
    con = _sources(registry)
    text = "EXISTS (SELECT 1 FROM fa.o WHERE EXISTS (SELECT 1 FROM fb.o WHERE fa.o.x = 'fb'))"  # DuckDB reads fb.fa.o
    verdict = decide_write("INSERT INTO fb.t (id, x) SELECT id, x FROM fa.t", SCHEMA,
                           GrantSet(frozenset(SCHEMA), writable=frozenset({"fb.t"})), dialect="duckdb", target="duckdb",
                           policy=AccessPolicy(policy_schema=SCHEMA, row_filters={"fa.t": text}), registry=registry,
                           writes_enabled=True)
    assert isinstance(verdict, ApprovedWrite), verdict
    con.execute(verdict.target_sql)
    assert con.execute("SELECT x FROM fb.fa.t ORDER BY x").fetchall() == [("fa",), ("fb",)]
    con.close()


@pytest.mark.parametrize("text, code", [
    ("EXISTS (SELECT 1 FROM fa.o WHERE fa.o.x = 'fa')", RefusalCode.POLICY_TARGET_UNSUPPORTED),
    ("EXISTS (SELECT 1 FROM fa.o WHERE fb.fa.o.x = 'fa')", RefusalCode.INVALID_ROW_FILTER),
    ("EXISTS (SELECT 1 FROM fb.o WHERE EXISTS (SELECT 1 FROM fa.o WHERE CAST(public.o.x AS BIGINT) > 0))",
     RefusalCode.INVALID_ROW_FILTER),
])
def test_a_filtered_table_a_write_changes_holds_its_filter_to_the_same_names(text, code):
    types = {"fa.o": {"id": "INTEGER", "x": "INTEGER"}, "fb.o": {"id": "INTEGER", "x": "VARCHAR"}}
    verdict = decide_write("DELETE FROM fa.t WHERE id = 1", SCHEMA, GrantSet(frozenset(SCHEMA), writable=frozenset(SCHEMA)),
                           policy=AccessPolicy(policy_schema=SCHEMA, policy_types=types, row_filters={"fa.t": text}),
                           dialect="duckdb", target="duckdb", registry=REGISTRIES[1], writes_enabled=True)
    assert isinstance(verdict, Refusal) and verdict.code is code, verdict


def test_a_name_no_table_of_a_star_holds_is_the_filtered_row_s():
    """The policy's schema lists each table in full, so a name a derived star's table lacks is read from the row."""
    con = duckdb.connect()
    con.execute("CREATE TABLE claim (id INTEGER, region VARCHAR); INSERT INTO claim VALUES (1, 'west'), (2, 'east')")
    con.execute("CREATE TABLE memo (id INTEGER); INSERT INTO memo VALUES (1)")
    schema = {"claim": {"id", "region"}, "memo": {"id"}}
    text = "EXISTS (SELECT 1 FROM (SELECT * FROM memo) m WHERE region = 'west')"
    verdict = decide("SELECT id FROM claim", {"claim": {"id", "region"}}, None, dialect="duckdb", target="duckdb",
                     policy=AccessPolicy(policy_schema=schema, row_filters={"claim": text}))
    assert isinstance(verdict, Approved), verdict
    assert con.execute(verdict.target_sql).fetchall() == [(1,)] == con.execute(f"SELECT id FROM claim WHERE {text}").fetchall()
    con.close()


@pytest.mark.parametrize("text, name, why", [
    ("EXISTS (SELECT 1 FROM fa.o WHERE nope = 1)", "nope", "cannot be tied to one column"),
    ("EXISTS (SELECT 1 FROM fa.o WHERE fa.o.nope = 1)", "fa.o.nope", "cannot be tied to one column"),
    ("t.x = 'fa'", "t.x", "cannot be tied to one column"),
    ("EXISTS (SELECT 1 FROM fa.o WHERE fa.o.id = t.id)", "t.id", "cannot be tied to one column"),
    ("EXISTS (SELECT 1 FROM (SELECT id + 1 AS k FROM fa.o) m WHERE m.k = 1)", "m.k", "cannot be tied to one column"),
    ("EXISTS (SELECT 1 FROM fa.o a, fb.o b WHERE nope = 1)", "nope", "cannot be tied to one column"),
    ("nope = 1", "nope", "cannot be tied to one column"),
    ("EXISTS (SELECT 1 FROM fa.nosuch WHERE fa.nosuch.id = 1)", "fa.nosuch", "is no table of the policy's schema"),
    ('EXISTS (SELECT 1 FROM "fa.o" WHERE id = 1)', '"fa.o"', "is no table of the policy's schema")],
    ids=["a bare name", "a table's", "the filtered table's by its name", "the same in a subquery", "a computed one",
         "a bare name beside two tables", "a misspelled column of its own", "a table", "a table's whole name in quotes"])
def test_the_log_says_which_name_refuses_a_filter_and_why(text, name, why, caplog):
    """And no way to write it instead: one that runs can mean another thing."""
    verdict = _filtered(REGISTRIES[0], text)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, verdict
    assert name not in verdict.message and text not in caplog.text and "write" not in caplog.text
    assert f"the row filter for 'fa.t' reads {name}, which {why}" in caplog.text


@pytest.mark.parametrize("text", [
    "EXISTS (SELECT 1 FROM fa.o JOIN fb.o ON fa.o.id = fb.o.id)", "EXISTS (SELECT 1 FROM fa.o, fb.o WHERE fa.o.x = 'fa')",
    "id IN (SELECT fa.o.id FROM fa.o JOIN fb.o USING (id))", "EXISTS (SELECT 1 FROM fa.o o JOIN fb.o o ON true WHERE id = 1)",
    "EXISTS (SELECT 1 FROM fa.o a WHERE EXISTS (SELECT 1 FROM fb.o, fa.o WHERE a.id = 1 AND fb.o.id = 1))",
    "CAST((SELECT fa.o.x FROM fa.o, fb.o LIMIT 1) AS BIGINT) > 0",
    "EXISTS (SELECT 1 FROM (SELECT 1 AS k FROM fa.o, fb.o) q, fa.o z WHERE id = 1 AND z.x = 5)",
    "EXISTS (SELECT 1 FROM (SELECT 1 AS k FROM fa.o, fb.o) q, fa.o z WHERE id = 1)"])
@pytest.mark.parametrize("sql", ["SELECT id FROM fa.t", "DELETE FROM fa.t WHERE id = 1", "INSERT INTO fb.t SELECT id, x FROM fa.t"])
def test_two_sources_of_one_name_in_one_from_refuse_a_filter(sql, text, caplog):
    """As in a statement: which of the two a name reads cannot be told, by its full name either. In every reading of the
    filter's text: a type that cannot be told from it refuses the filter too."""
    policy = AccessPolicy(policy_schema=SCHEMA, row_filters={"fa.t": text},
                          policy_types={table: {"id": "INTEGER", "x": "VARCHAR"} for table in SCHEMA})
    asked = {"dialect": "duckdb", "target": "duckdb", "policy": policy, "registry": REGISTRIES[0]}
    verdict = (decide(sql, SCHEMA, None, **asked) if sql.startswith("SELECT") else
               decide_write(sql, SCHEMA, GrantSet(frozenset(SCHEMA), writable=frozenset(SCHEMA)), writes_enabled=True, **asked))
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, verdict
    assert verdict.message == "The row-access policy for 'fa.t' is not a valid predicate."
    assert "the row filter for 'fa.t' has two sources in one FROM that go by the same name" in caplog.text


def test_a_filter_whose_names_cannot_be_bound_is_one_that_can_fail():
    """The check of its conversions answers so by itself, whatever was validated before."""
    text = "EXISTS (SELECT 1 FROM (SELECT 1 AS k FROM fa.o, fb.o) q, fa.o z WHERE id = 1)"
    policy = AccessPolicy(policy_schema=SCHEMA, policy_types={table: {"id": "INTEGER", "x": "VARCHAR"} for table in SCHEMA})
    assert raising_conversion(text, "fa.t", "duckdb", policy, schemas=REGISTRIES[0]) is not None
    assert raising_conversion(text.replace("fa.o, fb.o", "fa.o a, fb.o b"), "fa.t", "duckdb", policy,
                              schemas=REGISTRIES[0]) is None


def test_two_tables_of_one_name_in_one_from_are_read_by_an_alias_each():
    con = _sources(REGISTRIES[0])
    verdict = _filtered(REGISTRIES[0], "id IN (SELECT a.id FROM fa.o a JOIN fb.o b ON a.id = b.id WHERE b.x = 'fb')")
    assert isinstance(verdict, Approved) and con.execute(verdict.target_sql).fetchall() == [(1,)], verdict
    con.close()

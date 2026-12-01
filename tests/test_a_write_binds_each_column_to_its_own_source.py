"""A write's own clauses bind each column to its own source: the target, or a table its FROM (an
UPDATE) or USING (a DELETE) reads, by the name the engine reads each by. A column of a table the write
reads is checked as a read: hidden or denied, refused; masked, refused, as a write refuses a masked
column it reads. A bare name two sources hold is refused as ambiguous.

`other.secret` is the withheld column; the target `sink` has a granted column of the same name.
"""
from __future__ import annotations

import duckdb
import pytest

from mnemiq.authz.grants import GrantSet
from mnemiq.sql.decide_write import decide_write
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.verdict import ApprovedWrite, Refusal, RefusalCode

FULL = {"sink": {"id", "note", "secret"}, "other": {"id", "note", "secret"}}
ENGINES = ["duckdb", "postgres"]


def _write(sql, engine, variant):
    visible = {table: set(names) for table, names in FULL.items()}
    kinds = {}
    if variant == "hidden":
        visible["other"].discard("secret")
    elif variant in ("denied", "masked"):
        kinds[variant] = {("other", "secret")}
    return decide_write(sql, visible, GrantSet(frozenset(visible), writable=frozenset({"sink"})),
                        policy=AccessPolicy(**kinds, policy_schema=FULL), dialect=engine, target=engine,
                        writes_enabled=True)


@pytest.fixture
def con():
    con = duckdb.connect()
    con.execute("CREATE TABLE sink (id INT, note VARCHAR, secret VARCHAR); INSERT INTO sink VALUES (1, 'SINK', 'S')")
    con.execute("CREATE TABLE other (id INT, note VARCHAR, secret VARCHAR); "
                "INSERT INTO other VALUES (1, 'OTHER-NOTE', 'OTHER-SECRET')")
    return con


READS_OF_ANOTHER_TABLE = [
    "UPDATE sink SET note = o.secret FROM other o WHERE o.id = sink.id",
    "UPDATE sink SET note = 'x' FROM other o WHERE o.id = sink.id AND o.secret = 'OTHER-SECRET'",
    "DELETE FROM sink USING other o WHERE o.id = sink.id AND o.secret LIKE 'OTHER%'",
]


@pytest.mark.parametrize("variant", ["hidden", "denied", "masked"])
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("sql", READS_OF_ANOTHER_TABLE)
def test_a_write_reading_a_withheld_column_of_another_table_is_refused(sql, engine, variant):
    verdict = _write(sql, engine, variant)
    expected = RefusalCode.UNKNOWN_COLUMN if variant == "hidden" else RefusalCode.UNAUTHORIZED_COLUMN
    assert isinstance(verdict, Refusal) and verdict.code is expected, verdict


@pytest.mark.parametrize("engine", ENGINES)
def test_a_bare_name_two_sources_of_a_write_hold_is_refused(engine):
    verdict = _write("UPDATE sink SET note = secret FROM other o WHERE o.id = sink.id", engine, "none")
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict


@pytest.mark.parametrize("variant", ["none", "hidden", "denied", "masked"])
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("sql,after", [
    ("UPDATE sink SET note = o.note FROM other o WHERE o.id = sink.id", "OTHER-NOTE"),
    ("UPDATE sink SET note = secret WHERE id = 1", "S"),
    ("UPDATE sink SET note = 'x' WHERE id = 1", "x"),
])
def test_a_write_reading_granted_columns_is_approved(con, sql, after, engine, variant):
    verdict = _write(sql, engine, variant)
    assert isinstance(verdict, ApprovedWrite), verdict
    if engine == "duckdb":
        con.execute(verdict.target_sql)
        assert con.execute("SELECT note FROM sink").fetchall() == [(after,)]

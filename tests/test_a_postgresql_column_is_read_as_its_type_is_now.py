"""A column of an attached PostgreSQL source is read as its type is when it is read, not as DuckDB recorded it earlier.

DuckDB reads the source's catalogue once and keeps what it read. A numeric's bytes hold no scale of its column: DuckDB
reads them by the digits it recorded, so where a table's owner has changed those since, it gives another number and says
nothing. The check compares them, and has DuckDB read the catalogue again where they are not the source's.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path

import duckdb
import pytest

from mnemiq.adapters.duckdb import DuckDBAdapter
from mnemiq.adapters.federated import FederatedAdapter
from mnemiq.config import SourceSpec


@pytest.fixture(scope="module")
def database() -> Iterator[str]:
    import psycopg
    from psycopg import sql
    from psycopg.conninfo import make_conninfo

    from tests.pg_server import server_dsn

    server, name = server_dsn(), f"mnemiq_types_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(server, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        try:
            yield make_conninfo(server, dbname=name)
        finally:
            admin.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name)))


@pytest.fixture
def source(database):
    import psycopg

    with psycopg.connect(database, autocommit=True) as con:
        con.execute("DROP SCHEMA public CASCADE")
        con.execute("CREATE SCHEMA public")
        yield con


def _adapter(dsn: str, federated: bool):
    if not federated:
        return DuckDBAdapter.postgres(dsn, statement_timeout_s=30)
    return FederatedAdapter([SourceSpec(id=c, kind="postgres", target=dsn, catalog=c, schema="public")
                             for c in ("src", "other")])


def _recorded(adapter, table: str) -> list[str]:
    """The type DuckDB's record has of each column of the source's `table`."""
    return [kind for (kind,) in adapter._con.cursor().execute(
        "SELECT data_type FROM duckdb_columns() WHERE database_name = 'src' AND table_name = ? ORDER BY column_index",
        [table]).fetchall()]


def _read_after(source, dsn: str, federated: bool, change: str) -> tuple[list[tuple], list[str], list[str], list[tuple]]:
    """`t` read by an adapter that read it before `change`, DuckDB's record of it before that read and after, and `t` read
    by a new adapter."""
    adapter = _adapter(dsn, federated)
    adapter.execute("SELECT v FROM src.public.t")
    source.execute(change)
    before = _recorded(adapter, "t")
    read = adapter.execute("SELECT v FROM src.public.t")
    return read, before, _recorded(adapter, "t"), _adapter(dsn, federated).execute("SELECT v FROM src.public.t")


DIGITS = {  # the column's type, the type it is changed to, its value then, and DuckDB's type for each
    "more of them": ("numeric(4,1)", "numeric(12,6)", "2.123456", "DECIMAL(4,1)", "DECIMAL(12,6)"),
    "fewer": ("numeric(12,6)", "numeric(4,1)", "2.5", "DECIMAL(12,6)", "DECIMAL(4,1)"),
    "the scale alone": ("numeric(10,2)", "numeric(10,4)", "2.1234", "DECIMAL(10,2)", "DECIMAL(10,4)"),
    "the width alone": ("numeric(10,2)", "numeric(20,2)", "123456789012.25", "DECIMAL(10,2)", "DECIMAL(20,2)"),
    "none declared any more": ("numeric(4,1)", "numeric", "2.123456", "DECIMAL(4,1)", "DOUBLE"),
    "declared now": ("numeric", "numeric(4,1)", "2.5", "DOUBLE", "DECIMAL(4,1)"),
    "more than DuckDB's own": ("numeric(38,2)", "numeric(39,3)", "2.125", "DECIMAL(38,2)", "DOUBLE"),
}


@pytest.mark.parametrize("array", [False, True], ids=["a column", "an array"])
@pytest.mark.parametrize("federated", [False, True], ids=["single", "federated"])
@pytest.mark.parametrize("digits", DIGITS)
def test_a_numeric_is_read_by_the_digits_it_has_now(source, database, digits, federated, array):
    was, now, value, had, has = DIGITS[digits]
    level, using = ("[]", f"ARRAY[{value}]") if array else ("", value)
    source.execute(f"CREATE TABLE t (v {was}{level})")
    source.execute(f"INSERT INTO t VALUES ({'ARRAY[1.5]' if array else '1.5'})")
    read, before, after, new = _read_after(source, database, federated, f"ALTER TABLE t ALTER v TYPE {now}{level} USING {using}")
    assert before == [had + level], "DuckDB's record is of the digits before"
    number = float(value) if has == "DOUBLE" else Decimal(value)
    assert read == new == [([number] if array else number,)] and after == [has + level]


@pytest.mark.parametrize(("kind", "value"), [("numeric(38,10)", "1.5"), ("numeric(39,10)", "1.5"),
                                             ("numeric(1000,0)", "2"), ("numeric(1,0)", "2"),
                                             ("numeric(39,-2)", "100"), ("numeric(300,256)", "1.5")])
def test_a_numeric_is_read_whatever_its_digits(source, database, kind, value):
    """DuckDB's record of each is its digits as the source has them, so none is refused as one that is not the source's."""
    source.execute(f"CREATE TABLE t (v {kind}, w {kind}[])")
    source.execute(f"INSERT INTO t VALUES ({value}, ARRAY[{value}])")
    (v, w), = _adapter(database, False).execute("SELECT v, w FROM t")
    assert w == [v] and Decimal(str(v)) == Decimal(value)


@pytest.mark.parametrize("array", ["", "[]"], ids=["a column", "an array"])
@pytest.mark.parametrize(("kind", "value"), [("numeric(38,-2)", "100"), ("numeric(4,19)", "0"), ("numeric(18,38)", "0"),
                                             ("numeric(19,39)", "0"), ("numeric(38,255)", "0"), ("numeric(38,256)", "0"),
                                             ("numeric(2,300)", "1e-300")])
def test_a_numeric_of_a_scale_duckdb_does_not_read_is_refused_and_the_next_statement_is_answered(source, database, kind,
                                                                                                 value, array):
    """Of up to 38 digits, a scale below 0 or above 38, and of up to 18 digits one above 18."""
    source.execute(f"CREATE TABLE t (id int, v {kind}{array})")
    source.execute(f"INSERT INTO t VALUES (1, {f'ARRAY[{value}]' if array else value})")
    adapter = _adapter(database, False)
    with pytest.raises(duckdb.PermissionException, match="DuckDB holds no decimal of its precision"):
        adapter.execute("SELECT v FROM t")
    assert adapter.execute("SELECT id FROM t") == [(1,)]


def test_the_ci_job_with_a_postgresql_server_runs_this_module():
    workflow = (Path(__file__).resolve().parents[1] / ".github/workflows/postgres-keys.yml").read_text()
    assert f"tests/{Path(__file__).name}" in workflow

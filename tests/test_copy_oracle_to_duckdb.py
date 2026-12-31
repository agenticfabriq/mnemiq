"""`scripts/copy_oracle_to_duckdb.py`: Oracle tables into one DuckDB file to enrich, read-only, disk estimate first.

Enriching on a DuckDB copy and serving the store on Oracle is the route a large schema can afford, and nothing made the
copy: a design partner would have written one by hand, and lost the names' case, the comments and the declared keys on
the way. These tests drive the script against a fake connection, whose `fetch_df_batches` yields Arrow tables and whose
cursor answers the dictionary queries from canned rows, so no Oracle is needed. What they pin: nothing is read past
`--max-gb` or past a name DuckDB cannot keep apart; a table a stopped copy left behind is never one a resume skips as
done; each table is read in its own read-only transaction; comments and keys arrive where the DuckDB adapter reads them.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re

import duckdb
import pyarrow as pa
import pytest

import scripts.copy_oracle_to_duckdb as copy
from mnemiq.adapters.duckdb import DuckDBAdapter
from mnemiq.config import SourceSpec
from scripts.copy_oracle_to_duckdb import (
    Estimate,
    comment_statements,
    copy_table,
    declared_key_rows,
    estimate,
    main,
    select_tables,
    source_entry,
)
from tests.test_duckdb_s_own_catalogue_is_named_in_full import RELATIONS, not_in_full

_ORDERS = pa.schema([("ID", pa.int64()), ("Status", pa.large_string())])
_CUSTOMER = pa.schema([("ID", pa.int64()), ("NAME", pa.large_string())])


def _batch(schema: pa.Schema, ids: range) -> pa.Table:
    return pa.table({schema.names[0]: list(ids), schema.names[1]: [f"v{i}" for i in ids]}, schema=schema)


# The words Oracle refuses as a bind variable's name (ORA-01745), measured on Oracle Database 23.26
# Free by binding each of the SQL Language Reference's reserved words: all but COLUMN_VALUE and
# NESTED_TABLE_ID. The fake refuses them too, so a statement the server would refuse fails here.
_REFUSED_BIND_NAMES = frozenset("""
    ACCESS ADD ALL ALTER AND ANY AS ASC AUDIT BETWEEN BY CHAR CHECK CLUSTER COLUMN COMMENT COMPRESS
    CONNECT CREATE CURRENT DATE DECIMAL DEFAULT DELETE DESC DISTINCT DROP ELSE EXCLUSIVE EXISTS FILE
    FLOAT FOR FROM GRANT GROUP HAVING IDENTIFIED IMMEDIATE IN INCREMENT INDEX INITIAL INSERT INTEGER
    INTERSECT INTO IS LEVEL LIKE LOCK LONG MAXEXTENTS MINUS MLSLABEL MODE MODIFY NOAUDIT NOCOMPRESS
    NOT NOWAIT NULL NUMBER OF OFFLINE ON ONLINE OPTION OR ORDER PCTFREE PRIOR PUBLIC RAW RENAME
    RESOURCE REVOKE ROW ROWID ROWNUM ROWS SELECT SESSION SET SHARE SIZE SMALLINT START SUCCESSFUL
    SYNONYM SYSDATE TABLE THEN TO TRIGGER UID UNION UNIQUE UPDATE USER VALIDATE VALUES VARCHAR
    VARCHAR2 VIEW WHENEVER WHERE WITH""".split())


def _bind_names(sql: str) -> set[str]:
    return {name.upper() for name in re.findall(r":([A-Za-z_][A-Za-z0-9_$#]*)", re.sub(r"'[^']*'", "", sql))}


class _Cursor:
    def __init__(self, fake: "_Oracle") -> None:
        self._fake = fake
        self._rows: list[tuple] = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql: str, parameters=None, **binds):
        refused = _bind_names(sql) & _REFUSED_BIND_NAMES
        assert not refused, f"ORA-01745: invalid host/bind variable name {sorted(refused)} in {sql!r}"
        self._fake.log.append(sql)
        if self._fake.on_query is not None and "from all_tables" in sql.lower():
            hook, self._fake.on_query = self._fake.on_query, None
            hook()
        low = " ".join(sql.lower().split())
        if low.startswith("set transaction"):
            self._rows = []
        elif "sys_context" in low:
            self._rows = [self._fake.database]
        elif "from dual" in low:
            self._rows = [(self._fake.user,)]
        elif "from all_tables" in low:
            self._rows = list(self._fake.stats)
        elif "data_precision" in low:
            self._rows = list(self._fake.declared[parameters["table_name"]])
        elif "from all_tab_columns" in low:
            self._rows = [(t, c) for t, schema in self._fake.schemas.items() for c in schema.names]
        elif "from all_tab_comments" in low:
            self._rows = list(self._fake.table_comments.items())
        elif "from all_col_comments" in low:
            self._rows = [(t, c, text) for (t, c), text in self._fake.column_comments.items()]
        elif "from all_constraints" in low:
            self._rows = list(self._fake.keys)
        elif "from user_lobs" in low:
            self._rows = list(self._fake.lobs)
        else:
            raise AssertionError(f"the fake does not answer {sql!r}")

    def fetchall(self):
        return self._rows


def _declared_like(schema: pa.Schema) -> list[tuple]:
    """`ALL_TAB_COLUMNS` rows (name, type, precision, scale) a column of the driver's default type could come from."""
    rows = []
    for field in schema:
        if pa.types.is_integer(field.type):
            rows.append((field.name, "NUMBER", 10, 0))
        elif pa.types.is_floating(field.type):
            rows.append((field.name, "NUMBER", None, None))
        elif pa.types.is_timestamp(field.type):
            rows.append((field.name, "DATE", None, None))
        else:
            rows.append((field.name, "VARCHAR2", None, None))
    return rows


class _Oracle:
    """A connection the script reads through: dictionary rows by query, table rows as Arrow batches. `schemas` are
    the driver's default types (decimals off), what a no-row fetch returns; `declared` the dictionary's declarations.
    Given a `requested_schema`, it hands back batches only of that schema, as the driver converts to it or raises."""

    def __init__(self, batches: dict[str, list[pa.Table]], schemas: dict[str, pa.Schema] | None = None, *,
                 stats=None, table_comments=None, column_comments=None, keys=(), lobs=(), user="READER",
                 fail_on: tuple[str, int] | None = None, database=("APPDB", "APPPDB"),
                 declared: dict[str, list[tuple]] | None = None) -> None:
        self.batches = batches
        self.schemas = schemas or {t: b[0].schema for t, b in batches.items()}
        self.declared = {t: _declared_like(s) for t, s in self.schemas.items()} | (declared or {})
        self.stats = stats if stats is not None else [(t, 10, 100) for t in self.schemas]
        self.table_comments = table_comments or {}
        self.column_comments = column_comments or {}
        self.keys = list(keys)
        self.lobs = list(lobs)
        self.user = user
        self.database = database  # (DB_UNIQUE_NAME, CON_NAME), as SYS_CONTEXT('USERENV', ...) gives them
        self.fail_on = fail_on
        self.on_fail = lambda: None  # what a test looks at the moment the copy stops, before anything cleans up
        self.on_query = None  # run once, at the first dictionary read
        self.on_batch = None  # run once, at the first batch
        self.log: list = []
        self.fetched: list[str] = []
        self.fetch_kwargs: list[dict] = []

    def cursor(self):
        return _Cursor(self)

    def rollback(self):
        self.log.append("ROLLBACK")

    def close(self):
        self.log.append("CLOSE")

    @staticmethod
    def _table(statement: str) -> str:
        return statement.split(".")[-1].split()[0].strip('"')

    def fetch_df_batches(self, statement, parameters=None, size=None, **kwargs):
        table = self._table(statement)
        self.fetched.append(table)
        self.fetch_kwargs.append(kwargs)
        requested = kwargs.get("requested_schema")
        for i, batch in enumerate(self.batches[table]):
            if self.fail_on == (table, i):
                self.on_fail()
                raise RuntimeError("the connection was lost")
            if isinstance(batch, pa.Table):
                if requested is not None:
                    assert batch.schema == requested, f"a batch the driver would not return for {requested}"
                else:  # unasked, the driver's own types
                    batch = batch.cast(self.schemas[table])
            self.log.append(("batch", table, i))
            if self.on_batch is not None:
                hook, self.on_batch = self.on_batch, None
                hook()
            yield batch

    def fetch_df_all(self, statement, parameters=None, arraysize=None, **kwargs):
        assert "WHERE 1 = 0" in statement
        self.fetch_kwargs.append(kwargs)
        return self.schemas[self._table(statement)].empty_table()


_SOURCE = {"id": "plant", "kind": "oracle", "target": "db.example:1521/APP", "catalog": "plant", "schema": "APP",
           "tables": ["ORDERS", "CUSTOMER"]}


@pytest.fixture
def deployment(tmp_path, monkeypatch):
    """A manifest naming one Oracle source, its credentials in the environment, and a seam for the fake."""
    manifest = tmp_path / "sources.json"
    manifest.write_text(json.dumps([_SOURCE]))
    monkeypatch.setenv("MNEMIQ_SOURCES_PATH", str(manifest))
    monkeypatch.setenv("MNEMIQ_ORACLE_USER", "READER")
    monkeypatch.setenv("MNEMIQ_ORACLE_PASSWORD", "not-a-real-password")
    for name in ("MNEMIQ_ORACLE_CONFIG_DIR", "MNEMIQ_ORACLE_WALLET_PASSWORD"):
        monkeypatch.delenv(name, raising=False)

    def run(fake: _Oracle, *flags: str) -> int:
        def connected(spec, settings):
            run.connects.append((spec.target, spec.schema, settings.oracle_user))
            return fake

        monkeypatch.setattr(copy, "connect", connected)
        return main(["--out", str(tmp_path / "copy.duckdb"), *flags])

    run.out = str(tmp_path / "copy.duckdb")
    run.manifest = manifest
    run.connects = []
    return run


def _shop(**kwargs) -> _Oracle:
    return _Oracle({"ORDERS": [_batch(_ORDERS, range(3)), _batch(_ORDERS, range(3, 5))],
                    "CUSTOMER": [_batch(_CUSTOMER, range(2))]}, **kwargs)


def _tables(path: str, read_only: bool = True) -> dict[str, int]:
    con = duckdb.connect(path, read_only=read_only)
    try:
        names = [r[0] for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'").fetchall()]
        return {n: con.execute(f'SELECT count(*) FROM main."{n}"').fetchone()[0] for n in names}
    finally:
        con.close()


def test_select_tables_matches_patterns_without_case():
    owner = ["ORDERS", "ORDER_LINES", "CUSTOMER"]
    assert select_tables(owner, ("order*",)) == ["ORDERS", "ORDER_LINES"]
    assert select_tables(owner, ()) == owner
    assert select_tables(owner, ("customer", "orders")) == ["ORDERS", "CUSTOMER"], "the owner's order is kept"


def test_estimate_sums_rows_times_length_and_names_unanalyzed():
    est = estimate([("A", 10, 100), ("B", None, 50)], None)
    assert est == Estimate(total_bytes=1000, per_table={"A": 1000, "B": 0}, unanalyzed=["B"], lob_bytes=None)
    assert estimate([("A", 10, 100), ("C", 5, None)], 500).total_bytes == 1500, "LOB segments add when seen"


def test_the_copy_refuses_past_max_gb_before_reading_a_row(deployment, capsys):
    fake = _shop(stats=[("ORDERS", 11_000_000, 1000), ("CUSTOMER", 0, 10)])
    assert deployment(fake, "--max-gb", "10") == 2
    assert fake.fetched == []
    out = capsys.readouterr()
    assert "11.00 GB" in out.out and "--max-gb" in out.err
    assert not os.path.exists(deployment.out), "no file is made for a copy that does not start"


def test_the_estimate_is_printed_before_any_row_is_read(deployment, capsys):
    fake = _shop(stats=[("ORDERS", 5, 100), ("CUSTOMER", None, None)])
    printed: list[str] = []
    real = fake.fetch_df_batches

    def watched(*args, **kwargs):
        printed.append(capsys.readouterr().out)
        return real(*args, **kwargs)

    fake.fetch_df_batches = watched
    assert deployment(fake) == 0
    assert printed, "a table was read"
    assert "0.00 GB" in printed[0] and "CUSTOMER" in printed[0], "the estimate and the unanalyzed table, first"


def test_comment_statements_escape_quotes_and_quote_names():
    statements = comment_statements({"ORDER": "the customer's order"}, {("ORDER", "Status"): "it's 'open'"})
    assert statements == [
        "COMMENT ON TABLE \"ORDER\" IS 'the customer''s order'",
        "COMMENT ON COLUMN \"ORDER\".\"Status\" IS 'it''s ''open'''",
    ]
    con = duckdb.connect(":memory:")
    con.execute('CREATE TABLE "ORDER" ("Status" VARCHAR)')
    for statement in statements:
        con.execute(statement)
    assert con.execute("SELECT comment FROM duckdb_tables() WHERE table_name = 'ORDER'").fetchone()[0] == \
        "the customer's order"
    assert con.execute("SELECT comment FROM duckdb_columns() WHERE column_name = 'Status'").fetchone()[0] == \
        "it's 'open'"


def test_a_name_holding_a_double_quote_is_quoted_whole():
    assert comment_statements({'A"B': "x"}, {}) == ["COMMENT ON TABLE \"A\"\"B\" IS 'x'"]


def test_a_table_is_copied_with_oracles_names_and_all_rows(tmp_path):
    fake = _shop()
    duck = duckdb.connect(str(tmp_path / "c.duckdb"))
    assert copy_table(fake, duck, "APP", "ORDERS", 3) == 5
    assert duck.execute('SELECT count(*) FROM main."ORDERS"').fetchone()[0] == 5
    assert [r[0] for r in duck.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_name = 'ORDERS' "
        "ORDER BY ordinal_position").fetchall()] == ["ID", "Status"]
    assert duck.execute("SELECT table_schema, table_name FROM information_schema.tables ORDER BY 1, 2").fetchall() == [
        ("main", "ORDERS"), ("mnemiq", "copied_tables")], "the table, and the record that it is complete"
    assert duck.execute("SELECT table_name, row_count FROM mnemiq.copied_tables").fetchall() == [("ORDERS", 5)]


def test_the_table_is_read_by_its_qualified_quoted_name(tmp_path):
    seen: list[str] = []
    fake = _shop()
    real = fake.fetch_df_batches
    fake.fetch_df_batches = lambda statement, **kw: (seen.append(statement), real(statement, **kw))[1]
    copy_table(fake, duckdb.connect(str(tmp_path / "c.duckdb")), "APP", "ORDERS", 3)
    assert seen == ['SELECT * FROM "APP"."ORDERS"']


def test_an_empty_table_is_copied_with_its_columns(tmp_path):
    fake = _Oracle({"ORDERS": []}, {"ORDERS": _ORDERS})
    duck = duckdb.connect(str(tmp_path / "c.duckdb"))
    assert copy_table(fake, duck, "APP", "ORDERS", 3) == 0
    assert duck.execute('SELECT count(*) FROM main."ORDERS"').fetchone()[0] == 0
    assert [r[0] for r in duck.execute('DESCRIBE main."ORDERS"').fetchall()] == ["ID", "Status"]


def test_numbers_and_dates_land_as_the_duckdb_types_they_hold(tmp_path):
    # NUMBER(10, 0) as int64 and a NUMBER with nothing declared as double, the driver's own mapping. An Oracle DATE
    # (seconds) and a TIMESTAMP(3) (milliseconds) land as DuckDB's plain TIMESTAMP, widened without loss.
    schema = pa.schema([("N10", pa.int64()), ("N", pa.float64()), ("D", pa.timestamp("s")),
                        ("T3", pa.timestamp("ms")), ("T6", pa.timestamp("us"))])
    when = dt.datetime(2026, 1, 2, 3, 4, 5, 123000)
    batch = pa.table({"N10": [7], "N": [0.5], "D": [when.replace(microsecond=0)], "T3": [when], "T6": [when]},
                     schema=schema)
    duck = duckdb.connect(str(tmp_path / "c.duckdb"))
    fake = _Oracle({"T": [batch]})
    copy_table(fake, duck, "APP", "T", 10)
    types = dict(duck.execute("SELECT column_name, data_type FROM information_schema.columns "
                              "WHERE table_name = 'T'").fetchall())
    assert types == {"N10": "BIGINT", "N": "DOUBLE", "D": "TIMESTAMP", "T3": "TIMESTAMP", "T6": "TIMESTAMP"}
    assert duck.execute('SELECT "D", "T3" FROM "T"').fetchone() == (when.replace(microsecond=0), when)


def test_numbers_are_fetched_without_the_drivers_decimal_mapping(tmp_path):
    # Named, whatever `oracledb.defaults.fetch_decimals` is set to: with it on, python-oracledb 26.1 fails the whole
    # fetch on a FLOAT or a negative-scale NUMBER (DPY-4042, measured). The exact types are requested column by column.
    fake = _Oracle({"ORDERS": [_batch(_ORDERS, range(2))], "EMPTY": []}, {"ORDERS": _ORDERS, "EMPTY": _ORDERS})
    duck = duckdb.connect(str(tmp_path / "c.duckdb"))
    copy_table(fake, duck, "APP", "ORDERS", 10)
    copy_table(fake, duck, "APP", "EMPTY", 10)
    assert fake.fetch_kwargs and all(kw.get("fetch_decimals") is False for kw in fake.fetch_kwargs)


@pytest.mark.parametrize(("declared", "expected"), [
    (("NUMBER", 10, 0), pa.int64()),
    (("NUMBER", 18, 0), pa.int64()),
    (("NUMBER", 19, 0), pa.decimal128(19, 0)),
    (("NUMBER", 38, 0), pa.decimal128(38, 0)),
    (("NUMBER", None, 0), pa.decimal128(38, 0)),  # NUMBER(*, 0) and INTEGER
    (("NUMBER", 5, -2), pa.int64()),  # whole hundreds, up to 7 digits
    (("NUMBER", 17, -2), pa.decimal128(19, 0)),
    (("NUMBER", 38, -2), None),  # 40 digits: past DuckDB's widest decimal
    (("NUMBER", 12, 2), pa.decimal128(12, 2)),
    (("NUMBER", 3, 5), pa.decimal128(5, 5)),  # holds 0.00123
    (("NUMBER", None, 2), pa.decimal128(38, 2)),
    (("NUMBER", 10, 40), None),
    (("NUMBER", None, None), None),  # nothing declared: any scale, no fixed type holds every value
    (("FLOAT", 126, None), None),
    (("BINARY_DOUBLE", None, None), None),
    (("VARCHAR2", None, None), None),
])
def test_a_number_type_holds_every_value_its_declaration_allows(declared, expected):
    assert copy.number_type(*declared) == expected


def test_each_number_column_is_requested_as_its_exact_type_in_the_fetchs_column_order(tmp_path):
    # The requested schema is matched by position (measured: a reversed one fails), so it follows the fetch's own
    # columns, not the dictionary's listing; a column without an exact type keeps the driver's own.
    default = pa.schema([("NAME", pa.large_string()), ("AMT", pa.float64()), ("BIG", pa.float64()),
                         ("N", pa.float64()), ("F", pa.float64())])
    declared = [("F", "FLOAT", 126, None), ("N", "NUMBER", None, None), ("BIG", "NUMBER", 19, 0),
                ("AMT", "NUMBER", 12, 2), ("NAME", "VARCHAR2", None, None)]
    fake = _Oracle({"T": []}, {"T": default}, declared={"T": declared})
    copy_table(fake, duckdb.connect(str(tmp_path / "c.duckdb")), "APP", "T", 10)
    requested = [kw for kw in fake.fetch_kwargs if "requested_schema" in kw]
    assert requested and all(kw["requested_schema"] == pa.schema([
        ("NAME", pa.large_string()), ("AMT", pa.decimal128(12, 2)), ("BIG", pa.decimal128(19, 0)),
        ("N", pa.float64()), ("F", pa.float64())]) for kw in requested)


def test_exact_numbers_land_as_duckdb_decimals_with_every_digit(tmp_path):
    from decimal import Decimal

    default = pa.schema([("AMT", pa.float64()), ("BIG", pa.float64()), ("I", pa.float64())])
    exact = pa.schema([("AMT", pa.decimal128(12, 2)), ("BIG", pa.decimal128(19, 0)), ("I", pa.decimal128(38, 0))])
    rows = {"AMT": [Decimal("1234567890.12"), None], "BIG": [Decimal("1234567890123456789"), Decimal("-1")],
            "I": [Decimal("98765432109876543210123"), Decimal("0")]}
    fake = _Oracle({"T": [pa.table(rows, schema=exact)]}, {"T": default},
                   declared={"T": [("AMT", "NUMBER", 12, 2), ("BIG", "NUMBER", 19, 0), ("I", "NUMBER", None, 0)]})
    duck = duckdb.connect(str(tmp_path / "c.duckdb"))
    assert copy_table(fake, duck, "APP", "T", 10) == 2
    types = dict(duck.execute("SELECT column_name, data_type FROM information_schema.columns "
                              "WHERE table_name = 'T'").fetchall())
    assert types == {"AMT": "DECIMAL(12,2)", "BIG": "DECIMAL(19,0)", "I": "DECIMAL(38,0)"}
    assert duck.execute('SELECT "AMT", "BIG", "I" FROM "T" ORDER BY "BIG" DESC').fetchall() == [
        (Decimal("1234567890.12"), Decimal("1234567890123456789"), Decimal("98765432109876543210123")),
        (None, Decimal("-1"), Decimal("0"))]


def test_an_empty_table_keeps_its_exact_number_types(tmp_path):
    fake = _Oracle({"T": []}, {"T": pa.schema([("AMT", pa.float64())])},
                   declared={"T": [("AMT", "NUMBER", 12, 2)]})
    duck = duckdb.connect(str(tmp_path / "c.duckdb"))
    assert copy_table(fake, duck, "APP", "T", 10) == 0
    assert duck.execute("SELECT data_type FROM information_schema.columns WHERE table_name = 'T'").fetchall() == [
        ("DECIMAL(12,2)",)]


class _Malformed:
    """What `pa.table` made of the driver's short batch: a table Arrow's own validation refuses."""

    num_rows = 3

    def validate(self, *, full=False):
        raise pa.ArrowInvalid("Column 1 named Status expected length 3 but got length 2")


def test_a_batch_arrow_finds_malformed_stops_the_copy_with_nothing_landed(tmp_path, monkeypatch):
    fake = _shop()
    real = copy.pa.table
    seen: list[int] = []

    def table(obj):  # the first call is the no-row fetch, the next two the table's batches 1 and 2
        seen.append(1)
        return _Malformed() if len(seen) == 3 else real(obj)

    monkeypatch.setattr(copy.pa, "table", table)
    duck = duckdb.connect(str(tmp_path / "c.duckdb"))
    with pytest.raises(RuntimeError, match="malformed batch") as raised:
        copy_table(fake, duck, "APP", "ORDERS", 3)
    assert "ORDERS" in str(raised.value) and "batch 2" in str(raised.value)
    assert duck.execute("SELECT count(*) FROM information_schema.tables").fetchone()[0] == 0
    assert fake.log[-1] == "ROLLBACK"


def test_a_stopped_copy_leaves_no_table_a_resume_would_skip(deployment):
    stopped = _shop(fail_on=("ORDERS", 1))
    at_the_stop: dict[str, int] | None = None

    def look():
        nonlocal at_the_stop
        at_the_stop = _tables(deployment.out, read_only=False)

    # The file as another connection sees it: read when the copy stops, before any handler can tidy up. (A second
    # connection in the same process, so not read-only: DuckDB refuses one file opened with two configurations.)
    stopped.on_fail = look
    with pytest.raises(RuntimeError, match="connection was lost"):
        deployment(stopped)
    assert at_the_stop is not None and "ORDERS" not in at_the_stop, "mid-table, no other connection sees the table"
    assert "ORDERS" not in _tables(deployment.out)
    assert not [t for t in _tables(deployment.out) if t.casefold().startswith("orders")], "no partial table left"
    assert stopped.log[-2:] == ["ROLLBACK", "CLOSE"], "the stopped table's transaction ended"
    resumed = _shop()
    assert deployment(resumed) == 0
    assert _tables(deployment.out) == {"ORDERS": 5, "CUSTOMER": 2}
    assert "ORDERS" in resumed.fetched


_KILLED_MID_TABLE = """
import os, signal, sys
import duckdb, pyarrow as pa
from scripts.copy_oracle_to_duckdb import copy_table

class Cursor:
    def __enter__(self): return self
    def __exit__(self, *exc): return False
    def execute(self, sql, *args, **kwargs): pass
    def fetchall(self): return []

class Killed:
    def cursor(self): return Cursor()
    def rollback(self): pass
    def fetch_df_all(self, statement, **kwargs):
        return pa.table({"ID": pa.array([], pa.int64()), "Status": pa.array([], pa.string())})
    def fetch_df_batches(self, statement, parameters=None, size=None, **kwargs):
        yield pa.table({"ID": list(range(3)), "Status": ["a", "b", "c"]})
        os.kill(os.getpid(), signal.SIGKILL)  # the process dies mid-table: no handler, no rollback, nothing tidied

copy_table(Killed(), duckdb.connect(sys.argv[1]), "APP", "ORDERS", 3)
"""


def test_a_process_killed_mid_table_leaves_no_table_at_all(tmp_path):
    import signal
    import subprocess
    import sys
    from pathlib import Path

    out = str(tmp_path / "c.duckdb")
    root = Path(__file__).resolve().parents[1]
    killed = subprocess.run([sys.executable, "-c", _KILLED_MID_TABLE, out], env={**os.environ, "PYTHONPATH": str(root)},
                            capture_output=True, text=True)
    assert killed.returncode == -signal.SIGKILL, killed.stderr
    assert _tables(out) == {}, "the table and its first batch were never committed"
    duck = duckdb.connect(out)
    assert copy_table(_shop(), duck, "APP", "ORDERS", 3) == 5, "a rerun copies it whole"
    duck.close()
    assert _tables(out) == {"ORDERS": 5}


def test_a_real_table_named_like_another_with_partial_appended_survives_copying_it(deployment):
    # `X__partial` was the copy's staging name for X; an Oracle table of that name, copied earlier, is a table like any.
    both = {"ORDERS__partial": [_batch(_ORDERS, range(4))], "ORDERS": [_batch(_ORDERS, range(5))]}
    deployment.manifest.write_text(json.dumps([{**_SOURCE, "tables": ["ORDERS__partial"]}]))
    assert deployment(_Oracle(both)) == 0
    deployment.manifest.write_text(json.dumps([{**_SOURCE, "tables": ["ORDERS"]}]))
    assert deployment(_Oracle(both)) == 0
    assert _tables(deployment.out) == {"ORDERS__partial": 4, "ORDERS": 5}


def test_a_stopped_replace_keeps_the_table_it_was_replacing(deployment):
    assert deployment(_shop()) == 0
    with pytest.raises(RuntimeError, match="connection was lost"):
        deployment(_shop(fail_on=("ORDERS", 1)), "--replace")
    assert _tables(deployment.out)["ORDERS"] == 5


def test_each_table_is_copied_in_its_own_read_only_transaction(deployment):
    fake = _shop()
    assert deployment(fake) == 0
    log = fake.log
    for table in ("ORDERS", "CUSTOMER"):
        batches = [i for i, entry in enumerate(log) if isinstance(entry, tuple) and entry[1] == table]
        first, last = batches[0], batches[-1]
        # Adjacent, not merely earlier and later: one transaction around both tables would put the other table's
        # batches next to these, with no ROLLBACK and SET between them. Inside it, before the rows, the one read of
        # this table's column declarations, so its types come from the snapshot its rows do.
        start = max(i for i in range(first) if log[i] == "SET TRANSACTION READ ONLY")
        assert log[start - 1] == "ROLLBACK", f"{table} starts its own"
        before_rows = log[start + 1:first]
        assert len(before_rows) == 1 and "data_precision" in before_rows[0], f"{table}: only its declarations first"
        assert log[last + 1] == "ROLLBACK", f"{table}'s transaction ends right after its last batch"
        between = log[first:last + 1]
        assert all(isinstance(e, tuple) and e[1] == table for e in between), "no other read inside it"
    assert not [e for e in log if isinstance(e, str) and e.split()[0].upper() not in
                ("SET", "ROLLBACK", "SELECT", "CLOSE")], "nothing but SELECT reaches Oracle"


def test_a_copied_table_is_skipped_unless_replace(deployment, capsys):
    assert deployment(_shop()) == 0
    assert "2 table(s) in the file: 2 copied, 0 already there" in capsys.readouterr().out
    again = _shop()
    assert deployment(again) == 0
    assert again.fetched == [], "both tables were in the file"
    out = capsys.readouterr().out
    assert "already in" in out
    assert "2 table(s) in the file: 0 copied, 2 already there" in out, "the summary counts what this run copied"
    replaced = _shop()
    assert deployment(replaced, "--replace") == 0
    assert replaced.fetched == ["ORDERS", "CUSTOMER"]
    assert _tables(deployment.out) == {"ORDERS": 5, "CUSTOMER": 2}, "replaced, not appended"


def _records(path: str) -> tuple[list[tuple], list[tuple]]:
    con = duckdb.connect(path, read_only=True)
    try:
        return (con.execute("SELECT * FROM mnemiq.copy_source").fetchall(),
                con.execute("SELECT table_name, row_count, completed_at IS NOT NULL FROM mnemiq.copied_tables "
                            "ORDER BY table_name").fetchall())
    finally:
        con.close()


def test_the_source_and_each_completed_table_are_recorded_in_the_file(deployment):
    assert deployment(_shop()) == 0
    assert _records(deployment.out) == ([("db.example:1521/APP", "APP", "READER", "APPDB", "APPPDB")],
                                        [("CUSTOMER", 2, True), ("ORDERS", 5, True)])
    assert deployment(_shop(), "--replace") == 0
    assert _records(deployment.out)[1] == [("CUSTOMER", 2, True), ("ORDERS", 5, True)], "replaced, not doubled"
    with open(deployment.out, "rb") as fh:
        assert b"not-a-real-password" not in fh.read(), "no password is recorded"
    assert sorted(DuckDBAdapter.duckdb(deployment.out).introspect()) == ["CUSTOMER", "ORDERS"], "records are not tables"


_DESCRIPTOR = ("(DESCRIPTION=(ADDRESS=(PROTOCOL=TCPS)(HOST=db.example)(PORT=1521))(CONNECT_DATA=(SERVICE_NAME={}))"
               "(SECURITY=(MY_WALLET_DIRECTORY=/w)(WALLET_PASSWORD=hunter2)))")
_TO_TWO_SERVICES = f"(DESCRIPTION_LIST={_DESCRIPTOR.format('APP')}{_DESCRIPTOR.format('OTHER')})"


def _point(deployment, target: str) -> None:
    deployment.manifest.write_text(json.dumps([{**_SOURCE, "target": target}]))


def _recorded_as(deployment, target: str) -> None:
    """The file as an earlier version of the script left it: the string of the source's entry, whole."""
    con = duckdb.connect(deployment.out)
    con.execute("UPDATE mnemiq.copy_source SET target = ?", [target])
    con.close()


@pytest.mark.parametrize("target,recorded", [
    ("db.example:1521/APP?wallet_password=hunter2", "db.example:1521/APP"), ("tcps://db.example/APP?wallet_password=hunter2",
                                                                             "db.example:1521/APP"),
    (_DESCRIPTOR.format("APP"), "db.example:1521/APP"), ("LIVE", "alias.example:1522/APP")])
def test_the_file_records_where_the_source_is_and_nothing_else_of_its_string(deployment, tmp_path, monkeypatch, capsys, target,
                                                                             recorded):
    (tmp_path / "tnsnames.ora").write_text(
        "LIVE=(DESCRIPTION=(ADDRESS=(PROTOCOL=TCP)(HOST=alias.example)(PORT=1522))(CONNECT_DATA=(SERVICE_NAME=APP)))\n")
    monkeypatch.setenv("MNEMIQ_ORACLE_CONFIG_DIR", str(tmp_path))
    _point(deployment, target)
    assert deployment(_shop()) == 0
    assert deployment.connects[0][0] == target, "it connects by the whole string"
    assert _records(deployment.out)[0] == [(recorded, "APP", "READER", "APPDB", "APPPDB")]
    assert deployment(_shop(database=("OTHERDB", "APPPDB"))) == 2, "and says where it is when it leads elsewhere"
    said = capsys.readouterr()
    assert "another database" in said.err and "hunter2" not in said.out + said.err
    for path in (deployment.out, deployment.out + ".source.json"):
        with open(path, "rb") as fh:
            assert b"hunter2" not in fh.read()
    again = _shop()
    assert deployment(again) == 0 and again.fetched == [], "and a copy is resumed by it"


@pytest.mark.parametrize("now", ["db.example:1521/APP?wallet_password=another", "tcp://DB.example/app", _DESCRIPTOR.format("APP")])
def test_a_copy_resumes_however_its_sources_string_is_written(deployment, now):
    _point(deployment, "db.example:1521/APP?wallet_password=hunter2")
    assert deployment(_shop()) == 0
    _point(deployment, now)
    again = _shop()
    assert deployment(again) == 0 and again.fetched == []


_WITHOUT_PASSWORDS = _TO_TWO_SERVICES.replace("(WALLET_PASSWORD=hunter2)", "")


def test_a_copy_of_a_source_that_is_no_one_place_is_made_and_not_added_to(deployment, capsys):
    # Two services, and so perhaps two databases: which of them a file holds is not told from what it records.
    _point(deployment, _TO_TWO_SERVICES)
    assert deployment(_shop()) == 0 and _records(deployment.out)[0][0][0] == ""
    with open(deployment.out, "rb") as fh:
        assert b"hunter2" not in fh.read()
    deployment.connects.clear()
    for target in (_TO_TWO_SERVICES, _TO_TWO_SERVICES.replace("db.example", "test.example"), "test.example:1521/APP"):
        _point(deployment, target)
        assert deployment(_shop(), "--replace") == 2 and deployment.connects == [], "one test database has production's names"
        said = capsys.readouterr().err
        assert ("several services" if target != "test.example:1521/APP" else "another source") in said and "hunter2" not in said


@pytest.mark.parametrize("was", ["NO_ALIAS_HERE", _WITHOUT_PASSWORDS])
def test_an_earlier_record_that_cannot_be_read_is_another_source_unless_the_same_word_for_word(deployment, capsys, was):
    assert deployment(_shop()) == 0
    _recorded_as(deployment, was)
    deployment.connects.clear()
    assert deployment(_shop()) == 2 and deployment.connects == []
    assert "another source" in capsys.readouterr().err
    _point(deployment, was)
    again = _shop()
    assert deployment(again) == 0 and again.fetched == []


@pytest.mark.parametrize("was,now", [("db.example:1521/APP?ssl_server_dn_match=off", "db.example:1521/APP")])
def test_a_copy_an_earlier_version_made_resumes(deployment, was, now):
    assert deployment(_shop()) == 0
    _recorded_as(deployment, was)
    _point(deployment, now)
    again = _shop()
    assert deployment(again) == 0 and again.fetched == []


@pytest.mark.parametrize("target", ["passwords-db.example:1521/APP", "db.example:1521/PASSWORDS",
                                    _DESCRIPTOR.format("APP:blue").replace("(WALLET_PASSWORD=hunter2)", "")])
def test_a_fresh_copy_is_resumed_whatever_its_source_is_called(deployment, target):
    _point(deployment, target)
    assert deployment(_shop()) == 0
    again = _shop()
    assert deployment(again) == 0 and again.fetched == []


def test_a_copy_read_as_an_administrator_is_not_added_to_as_the_reader(deployment, capsys):
    # A SYSDBA's session is SYS's, which no row policy binds, whoever's name it is given.
    _point(deployment, "db.example:1521/APP?pyo.mode=sysdba")
    assert deployment(_shop()) == 0
    assert _records(deployment.out)[0][0][2] == "READER AS SYSDBA"
    again = _shop()
    assert deployment(again) == 0 and again.fetched == []
    _point(deployment, "db.example:1521/APP")
    deployment.connects.clear()
    assert deployment(_shop(), "--replace") == 2 and deployment.connects == []
    assert "read_user" in capsys.readouterr().err


def test_nor_one_an_earlier_version_made_so(deployment):
    assert deployment(_shop()) == 0
    _recorded_as(deployment, "db.example:1521/APP?pyo.mode=sysdba")
    assert deployment(_shop()) == 2
    _point(deployment, "db.example:1521/APP?pyo.mode=sysdba&pool_name=a")
    assert deployment(_shop()) == 0


def test_an_address_that_would_not_read_back_is_not_recorded(deployment):
    _point(deployment, _DESCRIPTOR.format('"A(B)"'))
    assert deployment(_shop()) == 0 and _records(deployment.out)[0][0][0] == ""


def test_a_service_the_short_form_cannot_hold_is_no_other_hosts(deployment):
    _point(deployment, "other.example:1521/PAY")
    assert deployment(_shop()) == 0
    deployment.connects.clear()
    _point(deployment, _DESCRIPTOR.format("APP:blue"))
    assert deployment(_shop(), "--replace") == 2 and deployment.connects == []


def test_an_alias_an_earlier_version_recorded_is_read_as_it_leads_now(deployment, tmp_path, monkeypatch, capsys):
    (tmp_path / "tnsnames.ora").write_text(
        "LIVE=(DESCRIPTION=(ADDRESS=(PROTOCOL=TCP)(HOST=alias.example)(PORT=1522))(CONNECT_DATA=(SERVICE_NAME=APP)))\n")
    monkeypatch.setenv("MNEMIQ_ORACLE_CONFIG_DIR", str(tmp_path))
    assert deployment(_shop()) == 0
    _recorded_as(deployment, "LIVE")
    deployment.connects.clear()
    assert deployment(_shop()) == 2 and deployment.connects == [], "refused before Oracle is reached"
    assert "another source: its target" in capsys.readouterr().err
    _point(deployment, "alias.example:1522/APP")
    assert deployment(_shop()) == 0


@pytest.mark.parametrize("held", ["db.example:1521/APP?wallet_password=hunter2", _DESCRIPTOR.format("APP"),
                                  "db.example:1521/APP?WALLET_PASSWORD=hunter2"])
def test_nothing_is_added_to_a_file_that_holds_a_password(deployment, capsys, held):
    # Written over, it stays in the file: DuckDB frees the block and leaves its bytes, a checkpoint or a VACUUM after it too.
    assert deployment(_shop()) == 0
    _recorded_as(deployment, held)
    deployment.connects.clear()
    capsys.readouterr()
    assert deployment(_shop(), "--replace") == 2 and deployment.connects == []
    said = capsys.readouterr().err
    assert "password" in said and "new --out" in said and "hunter2" not in said


@pytest.mark.parametrize("changed", ["target", "schema", "user"])
def test_a_file_holding_another_sources_copy_is_refused_before_any_read(deployment, monkeypatch, capsys, changed):
    assert deployment(_shop()) == 0
    entry = open(deployment.out + ".source.json").read()
    if changed == "user":
        monkeypatch.setenv("MNEMIQ_ORACLE_USER", "OTHER_READER")
    else:
        deployment.manifest.write_text(json.dumps([{**_SOURCE, changed: "OTHER" if changed == "schema" else
                                                    "db.example:1521/OTHER"}]))
    deployment.connects.clear()
    other = _shop()
    assert deployment(other, "--replace") == 2, "not even --replace mixes two sources in one file"
    assert deployment.connects == [] and other.log == [], "refused before Oracle is reached"
    assert "another source" in capsys.readouterr().err
    assert _tables(deployment.out) == {"ORDERS": 5, "CUSTOMER": 2}
    assert open(deployment.out + ".source.json").read() == entry, "nothing in the file or beside it changed"


@pytest.mark.parametrize("database", [("OTHERDB", "APPPDB"), ("APPDB", "OTHERPDB")], ids=["unique-name", "container"])
def test_a_file_copied_from_another_database_behind_the_same_alias_is_refused(deployment, capsys, database):
    # With MNEMIQ_ORACLE_CONFIG_DIR, one TNS alias can resolve to another database: the target string alone matched.
    assert deployment(_shop()) == 0
    before = (_records(deployment.out), _tables(deployment.out), open(deployment.out + ".source.json").read())
    other = _shop(database=database)
    assert deployment(other, "--replace") == 2
    assert other.fetched == [], "no table read, skipped or written"
    statements = [e for e in other.log if isinstance(e, str)
                  and e not in ("ROLLBACK", "SET TRANSACTION READ ONLY", "CLOSE")]
    assert len(statements) == 1 and "SYS_CONTEXT" in statements[0], "refused right after connecting, before the dictionary"
    assert "another database" in capsys.readouterr().err
    assert (_records(deployment.out), _tables(deployment.out), open(deployment.out + ".source.json").read()) == before


def test_a_source_record_without_the_database_names_is_refused(deployment, capsys):
    con = duckdb.connect(deployment.out)
    con.execute("CREATE SCHEMA mnemiq")
    con.execute("CREATE TABLE mnemiq.copy_source (target VARCHAR, owner VARCHAR, read_user VARCHAR)")
    con.execute("INSERT INTO mnemiq.copy_source VALUES ('db.example:1521/APP', 'APP', 'READER')")
    con.close()
    fake = _shop()
    assert deployment(fake) == 2
    assert deployment.connects == [] and "without the database's names" in capsys.readouterr().err


def test_a_file_holding_tables_but_no_recorded_source_is_refused(deployment, capsys):
    con = duckdb.connect(deployment.out)
    con.execute('CREATE TABLE main."ORDERS" AS SELECT 1 AS "ID"')
    con.close()
    fake = _shop()
    assert deployment(fake) == 2
    assert deployment.connects == [] and fake.log == []
    assert "no record of the source" in capsys.readouterr().err


def test_a_table_is_skipped_only_when_recorded_complete(deployment):
    assert deployment(_shop()) == 0
    con = duckdb.connect(deployment.out)
    # ORDERS present but not recorded complete (as a table made outside the copy would be): copied again, whole.
    con.execute("DELETE FROM mnemiq.copied_tables WHERE table_name = 'ORDERS'")
    con.execute('DELETE FROM main."ORDERS" WHERE "ID" > 0')
    con.close()
    again = _shop()
    assert deployment(again) == 0
    assert again.fetched == ["ORDERS"], "CUSTOMER, recorded complete, is skipped"
    assert _tables(deployment.out) == {"ORDERS": 5, "CUSTOMER": 2}


def test_a_selected_name_equal_to_a_copied_one_without_case_is_refused(deployment, capsys):
    # Patterns match without regard to case, so the two can only meet across runs: the schema changed in between
    # (`ORDERS` dropped, `Orders` created), and DuckDB would take the new table for the copied one.
    deployment.manifest.write_text(json.dumps([{**_SOURCE, "tables": ["orders"]}]))
    assert deployment(_Oracle({"ORDERS": [_batch(_ORDERS, range(5))]})) == 0
    later = _Oracle({"Orders": [_batch(_ORDERS, range(2))]})
    assert deployment(later) == 2
    assert later.fetched == [] and "'Orders'" in capsys.readouterr().err
    assert _tables(deployment.out) == {"ORDERS": 5}


_SECOND_RUN = """
import sys
sys.path[:0] = [sys.argv[2], sys.argv[2] + "/tests"]
import scripts.copy_oracle_to_duckdb as copy
import test_copy_oracle_to_duckdb as t
copy.connect = lambda spec, settings: t._shop()
sys.exit(copy.main(["--out", sys.argv[1]]))
"""


@pytest.mark.parametrize("moment", ["on_query", "on_batch"])
def test_a_second_run_is_kept_out_while_the_first_holds_the_file(deployment, tmp_path, moment):
    # Two runs that both found no file both went on, and the second could record another source in it for the first to
    # skip tables of. The first now holds DuckDB's write lock from its check to its end; the second, another process
    # with another source, starts while the first reads the dictionary (before it touched the file) or copies a table.
    import subprocess
    import sys
    from pathlib import Path

    other = tmp_path / "other.json"
    other.write_text(json.dumps([{**_SOURCE, "target": "db.example:1521/OTHER"}]))
    root = str(Path(__file__).resolve().parents[1])
    second: list = []
    first = _shop()
    setattr(first, moment, lambda: second.append(subprocess.run(
        [sys.executable, "-c", _SECOND_RUN, deployment.out, root], capture_output=True, text=True,
        env={**os.environ, "MNEMIQ_SOURCES_PATH": str(other)})))
    assert deployment(first) == 0
    assert len(second) == 1 and second[0].returncode == 2, second[0].stderr[-600:]
    assert "held by another process" in second[0].stderr
    assert _records(deployment.out)[0] == [("db.example:1521/APP", "APP", "READER", "APPDB", "APPPDB")]
    assert _tables(deployment.out) == {"ORDERS": 5, "CUSTOMER": 2}


def test_keys_with_both_ends_copied_are_written_to_the_keys_table(deployment):
    keys = [("ORDERS", "CUSTOMER_ID", "CUSTOMER", "ID", "FK_ORD_CUST", 1),
            ("ORDERS", "STORE_ID", "STORE", "ID", "FK_ORD_STORE", 1)]
    assert deployment(_shop(keys=keys)) == 0
    con = duckdb.connect(deployment.out, read_only=True)
    assert con.execute("SELECT * FROM mnemiq.declared_keys").fetchall() == [keys[0]]
    con.close()
    # The DuckDB adapter reads what the copy wrote: the join between the two, not either end alone.
    assert DuckDBAdapter.duckdb(deployment.out).foreign_keys() == [keys[0][:5]]


def test_a_composite_keys_declared_order_survives_the_copy(deployment):
    from mnemiq.catalog import introspect
    from mnemiq.enrichment.joins import relationships_from_foreign_keys

    store = pa.schema([("ZONE", pa.large_string()), ("AREA", pa.large_string())])
    lines = pa.schema([("ZONE", pa.large_string()), ("AREA", pa.large_string())])
    fake = _Oracle({"LINES": [lines.empty_table()], "STORE": [store.empty_table()]},
                   keys=[("LINES", "ZONE", "STORE", "ZONE", "FK_STORE", 1),
                         ("LINES", "AREA", "STORE", "AREA", "FK_STORE", 2)])  # as Oracle orders them, by position
    deployment.manifest.write_text(json.dumps([{**_SOURCE, "tables": ["LINES", "STORE"]}]))
    assert deployment(fake) == 0
    adapter = DuckDBAdapter.duckdb(deployment.out)
    oracle = type("OracleOrder", (), {"foreign_keys": lambda self: [k[:5] for k in fake.keys]})()
    catalog = introspect(adapter)
    assert [r.id for r in relationships_from_foreign_keys(adapter, catalog)] == \
        [r.id for r in relationships_from_foreign_keys(oracle, catalog)] == ["LINES.ZONE+AREA->STORE"]


def test_a_key_write_that_fails_part_way_leaves_the_previous_key_set_whole(tmp_path):
    # Half of a composite key reads as a valid one-column join. DuckDB's executemany keeps the rows before a failing
    # one (measured), so without one transaction a failure on the second pair published the first alone.
    duck = duckdb.connect(str(tmp_path / "k.duckdb"))
    before = [("LINES", "ZONE", "STORE", "ZONE", "FK_STORE", 1), ("LINES", "AREA", "STORE", "AREA", "FK_STORE", 2)]
    copy._write_keys(duck, before)
    after = [("LINES", "ZONE", "SITE", "ZONE", "FK_SITE", 1), ("LINES", "AREA", "SITE", "AREA", "FK_SITE", "second")]
    with pytest.raises(duckdb.ConversionException):
        copy._write_keys(duck, after)
    assert duck.execute("SELECT * FROM mnemiq.declared_keys ORDER BY position").fetchall() == before


def test_keys_are_read_with_their_position(deployment):
    fake = _shop()
    deployment(fake)
    statement = next(e for e in fake.log if isinstance(e, str) and "all_constraints" in e.lower())
    assert "cc.column_name, rc.table_name, rcc.column_name, c.constraint_name, cc.position" in statement


def test_declared_key_rows_keeps_keys_whose_both_ends_are_copied():
    rows = [("A", "X", "B", "Y", "K1"), ("A", "Z", "C", "W", "K2"), ("C", "W", "A", "X", "K3")]
    assert declared_key_rows(rows, {"A", "B"}) == [rows[0]]


def test_keys_are_read_only_within_the_owner(deployment):
    fake = _shop()
    deployment(fake)
    statement = next(e for e in fake.log if isinstance(e, str) and "all_constraints" in e.lower())
    assert "r_owner = c.owner" in " ".join(statement.lower().split()), "a key into another schema is left out"


def test_comments_reach_the_file_where_the_duckdb_adapter_reads_them(deployment):
    fake = _shop(table_comments={"ORDERS": "One row per order", "OTHER": "not copied"},
                 column_comments={("ORDERS", "Status"): "O open, C closed", ("ORDERS", "GONE"): "no such column"})
    assert deployment(fake) == 0
    assert DuckDBAdapter.duckdb(deployment.out).comments(["ORDERS", "CUSTOMER"]) == (
        {"ORDERS": "One row per order"}, {("ORDERS", "Status"): "O open, C closed"})


def test_a_comment_removed_in_oracle_is_removed_from_the_file_when_a_copy_resumes(deployment):
    # Codex's third review: a resumed copy skips the tables it finished, and the dictionary reads return no row for a
    # comment that is gone, so nothing cleared the old one, and the file said complete while it carried a comment the
    # source no longer has.
    commented = _shop(table_comments={"ORDERS": "One row per order"},
                      column_comments={("ORDERS", "Status"): "O open, C closed"})
    assert deployment(commented) == 0
    assert deployment(_shop()) == 0  # the same source, its comments since removed; ORDERS is skipped as complete
    assert DuckDBAdapter.duckdb(deployment.out).comments(["ORDERS"]) == ({}, {})


def test_names_that_differ_only_in_case_are_refused_before_any_row(deployment, capsys):
    tables = _Oracle({"Orders": [_batch(_ORDERS, range(1))], "ORDERS": [_batch(_ORDERS, range(1))]})
    deployment.manifest.write_text(json.dumps([{**_SOURCE, "tables": ["orders"]}]))
    assert deployment(tables) == 2
    assert tables.fetched == []
    err = capsys.readouterr().err
    assert "'Orders'" in err and "'ORDERS'" in err
    columns = _Oracle({"ORDERS": [pa.schema([("STATUS", pa.int64()), ("Status", pa.int64())]).empty_table()]})
    deployment.manifest.write_text(json.dumps([{**_SOURCE, "tables": ["ORDERS"]}]))
    assert deployment(columns) == 2
    assert columns.fetched == []
    err = capsys.readouterr().err
    assert "'STATUS'" in err and "'Status'" in err


def test_a_table_and_one_named_like_its_old_staging_copy_are_both_copied(deployment):
    fake = _Oracle({"ORDERS": [_batch(_ORDERS, range(1))], "ORDERS__PARTIAL": [_batch(_ORDERS, range(2))]})
    deployment.manifest.write_text(json.dumps([{**_SOURCE, "tables": ["ORDERS*"]}]))
    assert deployment(fake) == 0
    assert _tables(deployment.out) == {"ORDERS": 1, "ORDERS__PARTIAL": 2}


def test_a_copy_resumes_in_a_file_holding_tables_named_as_duckdbs_own_catalogue(deployment, capsys, monkeypatch):
    """Tables stand in the file under the names their source gives them. Each reading the script makes of the file names
    DuckDB's catalogue in full, so a table with one of its names does not take its place: a resume finds the tables it
    finished, and the comments it writes and clears are theirs."""
    held = {"ORDERS": "sales orders"}, {("ORDERS", "Status"): "open or not"}
    assert deployment(_shop(table_comments=held[0], column_comments=held[1])) == 0
    con = duckdb.connect(deployment.out)
    for name, columns in RELATIONS.items():
        cells = ", ".join(f'"{column.upper()}" VARCHAR' for column, _ in columns[:3])
        con.execute(f'CREATE TABLE main."{name.upper()}" ({cells})')
    assert {name for name, in con.execute("SELECT table_name FROM system.main.duckdb_tables() WHERE schema_name = 'main'"
                                          ).fetchall()} == {"ORDERS", "CUSTOMER", *(n.upper() for n in RELATIONS)}
    con.close()
    capsys.readouterr()

    sent: list[str] = []
    real = copy.connect_duckdb

    class Kept:
        """The script's connection, each statement it is given kept."""

        def __init__(self, con) -> None:
            self._con = con

        def execute(self, sql, *args):
            sent.append(sql)
            return self._con.execute(sql, *args)

        def __getattr__(self, name):
            return getattr(self._con, name)

    monkeypatch.setattr(copy, "connect_duckdb", lambda out, *, local_only: Kept(real(out, local_only=local_only)))
    assert deployment(_shop(table_comments=held[0], column_comments=held[1])) == 0
    assert "0 copied, 2 already there" in capsys.readouterr().out
    assert DuckDBAdapter.duckdb(deployment.out).comments(["ORDERS", "CUSTOMER"]) == held
    assert deployment(_shop()) == 0  # both comments are gone from the source, so a resume clears them
    assert DuckDBAdapter.duckdb(deployment.out).comments(["ORDERS", "CUSTOMER"]) == ({}, {})
    asked = [sql for sql in sent if sql.startswith("SELECT")]
    assert sum("system.main." in sql for sql in asked) >= 8, asked
    assert {sql: found for sql in asked if (found := not_in_full(sql, every_function=False))} == {}


def test_a_pattern_matching_no_table_is_refused(deployment, capsys):
    deployment.manifest.write_text(json.dumps([{**_SOURCE, "tables": ["ORDERS", "ORDRES"]}]))
    fake = _shop()
    assert deployment(fake) == 2
    assert fake.fetched == [] and "ORDRES" in capsys.readouterr().err


def test_the_copys_source_entry_matches_the_oracle_source(deployment, capsys):
    spec = SourceSpec(id="plant", kind="oracle", target="db.example:1521/APP", catalog="plant", schema="APP",
                      tables=("ORDERS", "CUSTOMER"), profile="statistics", exact_tables=("ORDERS",))
    assert source_entry(spec, "/data/copy.duckdb", ["ORDERS", "CUSTOMER"]) == {
        "id": "plant", "kind": "duckdb", "target": "/data/copy.duckdb", "catalog": "plant", "schema": "main",
        "tables": ["ORDERS", "CUSTOMER"]}
    assert deployment(_shop()) == 0
    with open(deployment.out + ".source.json") as fh:
        written = json.load(fh)
    assert written == [{"id": "plant", "kind": "duckdb", "target": deployment.out, "catalog": "plant",
                        "schema": "main", "tables": ["ORDERS", "CUSTOMER"]}]
    out = capsys.readouterr().out
    assert "mnemiq enrich" in out and "mnemiq build" in out and deployment.out + ".source.json" in out


def test_the_written_entry_is_a_manifest_mnemiq_reads(deployment, monkeypatch):
    from mnemiq.config import Settings

    assert deployment(_shop()) == 0
    monkeypatch.setenv("MNEMIQ_SOURCES_PATH", deployment.out + ".source.json")
    (spec,) = Settings().source_specs()
    assert (spec.kind, spec.target, spec.schema, spec.tables) == ("duckdb", deployment.out, "main",
                                                                  ("ORDERS", "CUSTOMER"))


def test_the_only_oracle_source_is_chosen_and_another_is_refused(deployment, tmp_path):
    other = {"id": "local", "kind": "duckdb", "target": str(tmp_path / "x.duckdb"), "catalog": "local",
             "schema": "main"}
    deployment.manifest.write_text(json.dumps([other, _SOURCE]))
    assert deployment(_shop()) == 0
    assert deployment(_shop(), "--source-id", "local") == 2
    deployment.manifest.write_text(json.dumps([_SOURCE, {**_SOURCE, "id": "plant2", "catalog": "plant2"}]))
    assert deployment(_shop()) == 2, "two Oracle sources and no --source-id"


def test_missing_credentials_are_refused_before_connecting(deployment, monkeypatch, capsys):
    monkeypatch.delenv("MNEMIQ_ORACLE_PASSWORD")
    fake = _shop()
    assert deployment(fake) == 2
    assert fake.log == [] and "MNEMIQ_ORACLE_PASSWORD" in capsys.readouterr().err


def test_the_file_is_opened_through_mnemiqs_door_with_the_deployments_local_only(deployment, monkeypatch):
    seen: list[bool] = []
    real = copy.connect_duckdb

    def door(database, *, local_only):
        seen.append(local_only)
        return real(database, local_only=local_only)

    monkeypatch.setattr(copy, "connect_duckdb", door)
    monkeypatch.setenv("MNEMIQ_LOCAL_ONLY", "1")
    assert deployment(_shop()) == 0
    assert seen == [True]


def test_the_password_is_never_printed(deployment, capsys):
    deployment(_shop())
    out = capsys.readouterr()
    assert "not-a-real-password" not in out.out + out.err


def test_the_file_records_a_copy_complete_only_once_everything_is_published(deployment, monkeypatch):
    # An interrupted --replace left new tables beside the old keys and comments, and nothing said so.
    assert deployment(_shop()) == 0
    assert DuckDBAdapter.duckdb(deployment.out).copy_state() == "complete"
    with pytest.raises(RuntimeError, match="connection was lost"):
        deployment(_shop(fail_on=("CUSTOMER", 0)), "--replace")  # ORDERS replaced, CUSTOMER stopped mid-table
    assert DuckDBAdapter.duckdb(deployment.out).copy_state() == "copying"

    def keys_fail(duck, rows):
        raise RuntimeError("stopped while publishing the keys")

    real = copy._write_keys
    monkeypatch.setattr(copy, "_write_keys", keys_fail)
    with pytest.raises(RuntimeError, match="publishing the keys"):
        deployment(_shop(), "--replace")  # every table replaced, the keys never published
    assert DuckDBAdapter.duckdb(deployment.out).copy_state() == "copying"
    monkeypatch.setattr(copy, "_write_keys", real)
    assert deployment(_shop()) == 0
    assert DuckDBAdapter.duckdb(deployment.out).copy_state() == "complete"


def test_a_file_the_copy_did_not_make_records_no_copy_state(tmp_path):
    import sqlite3

    path = str(tmp_path / "plain.duckdb")
    duckdb.connect(path).execute("CREATE TABLE t (x INTEGER)").close()
    assert DuckDBAdapter.duckdb(path).copy_state() is None
    lite = tmp_path / "plain.sqlite"
    sqlite3.connect(lite).executescript("CREATE TABLE t (x INTEGER);")
    assert DuckDBAdapter.sqlite(str(lite)).copy_state() is None


def test_enrich_and_refresh_refuse_a_copy_that_did_not_finish(deployment, monkeypatch, capsys, tmp_path):
    from mnemiq.cli import _cmd_enrich, _cmd_refresh, _enrichment_source
    from mnemiq.config import Settings

    assert deployment(_shop()) == 0
    entry = deployment.out + ".source.json"

    def settings() -> Settings:
        return Settings(sources_path=entry, store_path=str(tmp_path / "store.duckdb"),
                        llm_base_url="http://127.0.0.1:9/v1", llm_api_key="x", llm_model="m")

    _enrichment_source(settings())  # a finished copy is a source like any
    with pytest.raises(RuntimeError):
        deployment(_shop(fail_on=("CUSTOMER", 0)), "--replace")
    capsys.readouterr()
    assert _cmd_enrich(settings()) == 1
    err = capsys.readouterr().err.strip()
    assert "\n" not in err and "copy_oracle_to_duckdb" in err and "rerun" in err and "'copying'" in err
    assert not os.path.exists(tmp_path / "store.duckdb"), "refused before the store is opened"
    assert _cmd_refresh(settings()) == 1
    assert "copy_oracle_to_duckdb" in capsys.readouterr().err

"""A read through DuckDB's attachment sends PostgreSQL no filter, so no operator of a role's resolves one.

DuckDB's PostgreSQL scanner sends a read's filter to PostgreSQL (`"vc" = 'a' COLLATE "C"`) unless told not to, and
PostgreSQL resolves its operator on the connection's search path, an exact match of the argument types first, wherever
it is: an ordinary role's `= (varchar, varchar)` in public takes the filter from pg_catalog's `= (text, text)`,
pg_catalog searched first or not, and runs as the attachment's role -- on a read, on the scan an UPDATE or DELETE makes,
and, made while a statement runs, in that statement's later scans of a large table, each a statement of its own that
PostgreSQL resolves when it arrives. So every attachment of a PostgreSQL source turns DuckDB's filter pushdown off
before it attaches (`mnemiq.adapters.duckdb.withhold_filters`, in `attach_postgres`), the source clean or not, and
declines the source where DuckDB will not show the setting off; DuckDB filters the rows itself, so it reads a row the
read's filter excludes too, and a value it cannot decode there fails the read.

What the scanner sends through its query path is read from DuckDB's own record of each such statement (its log, type
PostgresQueryLog), in the process, so the same check runs on any server, CI's included; DuckDB's plan of each read is
checked too. The record is not all PostgreSQL receives. While a read or write runs, the connection pool's health check
(`pg_pool_health_check_query`, which each attachment checked here shows as `SELECT 1`), its reset (`DISCARD ALL`), and a
ROLLBACK after a failed read or on a parallel read's further connection reach PostgreSQL unrecorded, and resolve no
operator or function (measured against the server's own log, which holds each recorded statement as recorded).

The live cases run on the server MNEMIQ_TEST_PG_KEYS_DSN names, on worlds made as
`test_a_postgresql_statement_is_decided_with_its_own_operators_and_casts` makes them, a role's operators raising with a
value the reader was never granted, or recording each run in a table a writable attachment's transaction can write:
without the server they skip, or fail where MNEMIQ_TEST_PG_KEYS_REQUIRED is 1 (`tests/pg_server.py`). The rest need no
server.
"""

from __future__ import annotations

import datetime as dt
import functools
import json
import re
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

import duckdb
import psycopg
import pytest
from psycopg import sql as pgsql

import mnemiq.adapters.duckdb as duckdb_module
from mnemiq.adapters import pg_locks
from mnemiq.adapters.duckdb import DuckDBAdapter, UnparseableDSN
from mnemiq.adapters.federated import FederatedAdapter
from mnemiq.config import SourceSpec
from tests.pg_server import server_dsn
from tests.test_a_postgresql_statement_is_decided_with_its_own_operators_and_casts import SECRET, World

# DuckDB's own name for the setting, which every case below reads the database's answer by.
SETTING = "pg_experimental_filter_pushdown"
PASSWORD = "pw-never-quoted-4711"


# ---- without a server ------------------------------------------------------------------------------------------------

# Each read off the module when a case runs, so a case names what it misses where the module lacks it.
def _withhold(con):
    return duckdb_module.withhold_filters(con)


def _refused():
    return duckdb_module.FiltersNotWithheld


def test_the_setting_the_adapter_turns_off_is_the_one_read_here():
    assert duckdb_module.FILTER_PUSHDOWN == SETTING


class _Con:
    """A DuckDB connection's stand-in: records each statement; the setting reads back as `reads`, or `SET` raises where
    `refuses`, or the statement starting `fault[0]` raises `fault[1]`; the source's statement limit and DuckDB's threads
    as an attach reads them."""

    def __init__(self, reads=False, refuses=False, fault=None) -> None:
        self.sql: list[str] = []
        self.reads, self.refuses, self.fault = reads, refuses, fault

    def execute(self, sql, *args):
        self.sql.append(sql)
        if self.refuses and sql.startswith("SET GLOBAL"):
            raise duckdb.CatalogException(f'unrecognized configuration parameter "{SETTING}" password={PASSWORD}')
        if self.fault and sql.startswith(self.fault[0]):
            raise self.fault[1]("the statement did not finish")
        return self

    def fetchone(self):
        if "duckdb_secrets()" in self.sql[-1]:  # DuckDB keeps no unnamed secret on this machine
            return None
        if SETTING in self.sql[-1]:
            return (self.reads,)
        if "current_setting('threads')" in self.sql[-1]:
            return (8,)
        if "current_database()" in self.sql[-1]:
            return ("memory", "main")
        return ("0",)

    def cursor(self):
        return self

    def close(self):
        pass


def test_the_setting_is_turned_off_for_the_whole_database_and_read_back():
    """GLOBAL: a plain `SET` is the connection's own, and each call runs on a cursor of it, which starts without it."""
    con = _Con()
    _withhold(con)
    assert con.sql == [f"SET GLOBAL {SETTING} = false", f"SELECT current_setting('{SETTING}')"]


def test_a_duckdb_that_does_not_know_the_setting_declines_the_source():
    """A database with no PostgreSQL scanner loaded, and none loaded on demand, has no such setting, as a release
    naming it otherwise would not."""
    con = duckdb.connect(config={"autoload_known_extensions": False, "autoinstall_known_extensions": False})
    with pytest.raises(_refused()) as raised:
        _withhold(con)
    assert raised.value.__cause__ is None and raised.value.__context__ is None
    assert isinstance(raised.value, UnparseableDSN)  # met by every door that meets a configuration error


@pytest.mark.parametrize("reads", [True, None, "false", 0], ids=["on", "null", "text", "zero"])
def test_a_setting_that_does_not_read_back_off_declines_the_source(reads):
    with pytest.raises(_refused()):
        _withhold(_Con(reads=reads))


def test_a_refusal_quotes_none_of_duckdbs_words():
    with pytest.raises(_refused()) as raised:
        _withhold(_Con(refuses=True))
    assert PASSWORD not in str(raised.value) and SETTING in str(raised.value)


@pytest.mark.parametrize("statement", ["SET GLOBAL", "SELECT current_setting"], ids=["setting", "reading back"])
@pytest.mark.parametrize("fault", [duckdb.InterruptException, duckdb.OutOfMemoryException, MemoryError],
                         ids=["interrupted", "out of memory", "Python out of memory"])
def test_an_interrupt_or_running_out_of_memory_is_no_refusal_and_leaves_as_it_came(fault, statement):
    """A caller cancelling, a deadline, or DuckDB or Python running out of memory stops the statement: that is the
    caller's to read, as the engine reads DuckDB's two elsewhere, not a DuckDB that refuses the setting."""
    with pytest.raises(fault):
        _withhold(_Con(fault=(statement, fault)))


def _patched(monkeypatch, con):
    """Every adapter built after this runs on `con`, its search path read as `public` (no connection made), and the
    probes that read it recorded."""
    import mnemiq.adapters.federated as federated

    probed: list[str] = []
    monkeypatch.setattr(duckdb_module, "_search_path_of", lambda dsn: probed.append(dsn) or ("public", None))
    for module in (duckdb_module, federated):
        monkeypatch.setattr(module, "connect_duckdb", lambda **kw: con, raising=False)
        monkeypatch.setattr(module, "load_extension", lambda *a, **kw: None, raising=False)
        monkeypatch.setattr(module, "lock_configuration", lambda *a, **kw: con.sql.append("LOCK"), raising=False)
    return probed


def _specs(*kinds):
    return [SourceSpec(id=f"s{i}", kind=kind, target=f"host=h dbname=d{i} password={PASSWORD}" if kind == "postgres"
                       else ":memory:", catalog=f"c{i}", schema="public" if kind == "postgres" else "main")
            for i, kind in enumerate(kinds)]


@pytest.mark.parametrize("build", ["single", "single writable", "federated", "federated with sqlite"])
def test_every_attach_of_a_postgres_source_turns_it_off_before_the_attach_and_the_lock(monkeypatch, build):
    con = _Con()
    _patched(monkeypatch, con)
    if build.startswith("single"):
        DuckDBAdapter.postgres("host=h dbname=d", read_only=build == "single", statement_timeout_s=30)
    else:
        FederatedAdapter(_specs("sqlite", "postgres", "postgres") if build.endswith("sqlite")
                         else _specs("postgres", "postgres"), statement_timeout_s=30)
    attaches = [i for i, sql in enumerate(con.sql) if sql.startswith("ATTACH '") and "dbname=" in sql]
    turned_off = [i for i, sql in enumerate(con.sql) if sql == f"SET GLOBAL {SETTING} = false"]
    assert attaches and turned_off
    # Each Postgres catalog's first ATTACH comes after the setting is turned off, and the lock after all of them.
    for attach in attaches:
        assert any(off < attach for off in turned_off), con.sql
    assert max(turned_off) < con.sql.index("LOCK")


def test_a_federation_of_sqlite_alone_leaves_the_setting_unread(monkeypatch):
    con = _Con()
    _patched(monkeypatch, con)
    FederatedAdapter(_specs("sqlite", "sqlite"), statement_timeout_s=30)
    assert not any(SETTING in sql for sql in con.sql)


@pytest.mark.parametrize("door", ["single", "federated", "adapter_for"])
def test_a_source_whose_setting_duckdb_refuses_is_never_attached_nor_connected_to(monkeypatch, door):
    """Declined before the pin's probe makes the first connection, so nothing reaches the server."""
    from mnemiq.adapters.resolve import SourceUnconfigured, adapter_for

    con = _Con(refuses=True)
    probed = _patched(monkeypatch, con)
    if door == "single":
        with pytest.raises(_refused()) as raised:
            DuckDBAdapter.postgres(f"host=h dbname=d password={PASSWORD}", statement_timeout_s=30)
    elif door == "federated":
        with pytest.raises(UnparseableDSN, match="source 's0'") as raised:
            FederatedAdapter(_specs("postgres", "postgres"), statement_timeout_s=30)
    else:
        with pytest.raises(SourceUnconfigured, match="source 's0'") as raised:
            adapter_for(_specs("postgres")[0], statement_timeout_s=30)
    assert not any(sql.startswith("ATTACH") for sql in con.sql) and probed == []
    assert PASSWORD not in str(raised.value)


# The ATTACH types mnemiq attaches a source by, spelled as it spells them.
ATTACH_TYPES = ["DUCKDB", "POSTGRES", "SQLITE"]


def test_the_attach_types_an_adapter_takes_are_mnemiqs_own():
    assert duckdb_module.ATTACH_TYPES == frozenset(ATTACH_TYPES)


@pytest.mark.parametrize("attach_type", ["POSTGRES_SCANNER", "postgres_scanner", "postgres", "NO_SUCH_TYPE"])
def test_an_attach_type_mnemiq_does_not_attach_by_is_refused_before_anything_opens(monkeypatch, attach_type):
    """DuckDB attaches PostgreSQL by POSTGRES_SCANNER too, and an adapter given it took the plain ATTACH, pushdown on.
    Any spelling but mnemiq's own is refused, naming it, before DuckDB is opened, the source probed or attached."""
    con = _Con()
    probed = _patched(monkeypatch, con)
    opened: list[dict] = []
    monkeypatch.setattr(duckdb_module, "connect_duckdb", lambda **kw: opened.append(kw) or con)
    with pytest.raises(duckdb_module.UnsupportedAttachType, match=re.escape(repr(attach_type))) as raised:
        DuckDBAdapter(attach_target=f"host=h dbname=d password={PASSWORD}", attach_type=attach_type,
                      extension="postgres", catalog="src", table_schema="public", fk_via_postgres=True,
                      statement_timeout_s=30)
    assert opened == [] and con.sql == [] and probed == []
    assert PASSWORD not in str(raised.value)


def test_a_federation_refuses_an_attach_type_mnemiq_does_not_attach_by_before_anything_opens(monkeypatch):
    """A federation takes each kind's ATTACH type from its own table; a PostgreSQL kind given the scanner's other name
    there is refused before DuckDB is opened, as the single-source door refuses it, not attached by the plain ATTACH."""
    import mnemiq.adapters.federated as federated

    con = _Con()
    probed = _patched(monkeypatch, con)
    opened: list[dict] = []
    monkeypatch.setattr(federated, "connect_duckdb", lambda **kw: opened.append(kw) or con)
    monkeypatch.setitem(federated._EXT, "postgres", (federated._EXT["postgres"][0], "POSTGRES_SCANNER"))
    with pytest.raises(duckdb_module.UnsupportedAttachType, match="'POSTGRES_SCANNER'") as raised:
        FederatedAdapter(_specs("sqlite", "postgres"), statement_timeout_s=30)
    assert opened == [] and con.sql == [] and probed == []
    assert PASSWORD not in str(raised.value)


@pytest.mark.parametrize("attach_type", ATTACH_TYPES)
def test_each_attach_type_mnemiq_attaches_by_still_attaches_and_reads(request, tmp_path, attach_type):
    """A DuckDB file and a SQLite file here; a PostgreSQL source on the server (skipped without one), as every live case
    below also attaches one."""
    rows = "INSERT INTO tv VALUES (1, 'a'), (2, 'b'), (3, 'ab');"
    if attach_type == "POSTGRES":
        target, extension, schema = request.getfixturevalue("worlds")().as_reader, "postgres", "public"
    elif attach_type == "SQLITE":
        target, extension, schema = str(tmp_path / "s.sqlite"), "sqlite", "main"
        with closing(sqlite3.connect(target)) as made:
            made.executescript(f"CREATE TABLE tv (id integer, vc text); {rows}")
    else:
        target, extension, schema = str(tmp_path / "d.duckdb"), "", "main"
        with duckdb.connect(target) as made:
            made.execute(f"CREATE TABLE tv (id integer, vc varchar); {rows}")
    adapter = DuckDBAdapter(attach_target=target, attach_type=attach_type, extension=extension, catalog="c",
                            table_schema=schema, fk_via_postgres=attach_type == "POSTGRES", statement_timeout_s=30)
    assert adapter.execute("SELECT id FROM tv WHERE vc = 'a'") == [(1,)]


# What the scanner may send while a read runs, as DuckDB's record shows it: a COPY of the columns a scan reads (NULL
# where it needs none; ctid too, for the scan an UPDATE or DELETE makes) from one table of the source, bounded by
# nothing but the ctid range of its part of the table -- or by a LIMIT, where nothing filters the read -- and, around
# the scans, the scanner's transaction, its snapshot (exported, and set on each further connection a parallel read
# opens), and its read of the catalogue, word for word. A write adds the statements of the one change it asks for, on
# its own table, each naming rows by ctid alone. Any other statement fails the check, and so does any other predicate.
_SCAN = re.compile(r'COPY \(SELECT (?P<columns>.+?) FROM "public"\."(?P<table>\w+)"(?P<rest>.*?) ?\) TO STDOUT '
                   r'\(FORMAT "binary"\);')
_COLUMNS = re.compile(r'NULL|"\w+"(?:, "\w+")*(?:, ctid)?|ctid')
_BOUND = re.compile(r" WHERE ctid BETWEEN '\(\d+,0\)'::tid AND '\(\d+,0\)'::tid")
_LIMIT = re.compile(r" LIMIT \d+")
_BEGIN = r"BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ(?: READ ONLY)?"
_AROUND = re.compile(rf"{_BEGIN}|COMMIT|ROLLBACK|SELECT pg_is_in_recovery\(\), pg_export_snapshot\(\), "
                     r"\(select count\(\*\) from pg_stat_wal_receiver\)"
                     r"|SET TRANSACTION SNAPSHOT '[0-9A-F]{8}-[0-9A-F]{8}-\d+'")
# The scanner's read of the catalogue as DuckDB 1.5.4 sends it to PostgreSQL 16, whitespace collapsed: this batch after
# its BEGIN, a writable attachment's BEGIN without READ ONLY; or alone, in a transaction a call already began on that
# connection (the check of a statement's columns reads the source's catalogue before DuckDB's record of a catalog it
# has not read yet).
_CATALOGUE_BATCH = (
    "SELECT oid, nspname FROM pg_namespace ORDER BY oid; SELECT pg_namespace.oid AS namespace_id, relname, "
    "relpages, attname, pg_type.typname type_name, atttypmod type_modifier, pg_attribute.attndims ndim, "
    "attnum, pg_attribute.attnotnull AS notnull, NULL constraint_id, NULL constraint_type, NULL "
    "constraint_key, type_ns.nspname AS type_schema, col_desc.description AS column_comment, "
    "tbl_desc.description AS table_comment FROM pg_class JOIN pg_namespace ON relnamespace = pg_namespace.oid "
    "JOIN pg_attribute ON pg_class.oid=pg_attribute.attrelid JOIN pg_type ON atttypid=pg_type.oid JOIN "
    "pg_namespace type_ns ON pg_type.typnamespace = type_ns.oid LEFT JOIN pg_description col_desc ON "
    "col_desc.objoid=pg_class.oid AND col_desc.objsubid=pg_attribute.attnum LEFT JOIN pg_description tbl_desc "
    "ON tbl_desc.objoid=pg_class.oid AND tbl_desc.objsubid=0 WHERE attnum > 0 AND relkind IN ('r', 'v', 'm', "
    "'f', 'p') UNION ALL SELECT pg_namespace.oid AS namespace_id, relname, NULL relpages, NULL attname, NULL "
    "type_name, NULL type_modifier, NULL ndim, NULL attnum, NULL AS notnull, pg_constraint.oid AS "
    "constraint_id, contype AS constraint_type, conkey AS constraint_key, NULL AS type_schema, NULL AS "
    "column_comment, NULL AS table_comment FROM pg_class JOIN pg_namespace ON relnamespace = pg_namespace.oid "
    "JOIN pg_constraint ON (pg_class.oid=pg_constraint.conrelid) WHERE relkind IN ('r', 'v', 'm', 'f', 'p') "
    "AND contype IN ('p', 'u') ORDER BY namespace_id, relname, attnum, constraint_id; SELECT n.oid, "
    "enumtypid, typname, enumlabel FROM pg_enum e JOIN pg_type t ON e.enumtypid = t.oid JOIN pg_namespace AS "
    "n ON (typnamespace=n.oid) ORDER BY n.oid, enumtypid, enumsortorder; SELECT n.oid, t.typrelid AS id, "
    "t.typname as type, pg_attribute.attname, sub_type.typname, sub_type_ns.nspname AS sub_type_schema FROM "
    "pg_type t JOIN pg_catalog.pg_namespace n ON n.oid = t.typnamespace JOIN pg_class ON pg_class.oid = "
    "t.typrelid JOIN pg_attribute ON attrelid=t.typrelid JOIN pg_type sub_type ON "
    "(pg_attribute.atttypid=sub_type.oid) JOIN pg_catalog.pg_namespace sub_type_ns ON sub_type_ns.oid = "
    "sub_type.typnamespace WHERE pg_class.relkind IN ('c', 'r', 'v', 'm', 'f', 'p') AND t.typtype='c' AND "
    "pg_attribute.attnum > 0 AND NOT pg_attribute.attisdropped ORDER BY n.oid, t.oid, attrelid, attnum; "
    "SELECT pg_namespace.oid, tablename, indexname FROM pg_indexes JOIN pg_namespace ON (schemaname=nspname) "
    "ORDER BY pg_namespace.oid;"
)
_CATALOGUE = {f"BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ{mode}; {_CATALOGUE_BATCH}"
              for mode in ("", " READ ONLY")} | {_CATALOGUE_BATCH}  # the last in a transaction the call already began
_BEGIN_WRITABLE = "BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ"  # a writable attachment's transaction
# The table of new values an UPDATE stages, named by DuckDB afresh each time (a UUID); nothing else of a write varies.
_UPDATE_DATA = r'"update_data_[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"'
# A write's own statements, by the part each plays in its change, as the writes here make them: the UPDATE's table of
# new values -- its one column, `id`, an INTEGER as tv's is, and the row each names -- filled from DuckDB, and the
# UPDATE setting tv's `id` from it by ctid; a DELETE naming its rows by ctid.
_CHANGES = {
    "new values": re.compile(rf'CREATE LOCAL TEMPORARY TABLE (?P<values>{_UPDATE_DATA})\("id" INTEGER, '
                             r"__page_id_string VARCHAR\) ON COMMIT DROP;"),
    "filled": re.compile(rf"COPY (?P<values>{_UPDATE_DATA}) FROM STDIN \(FORMAT TEXT, NULL '\x08'\)"),  # a backspace
    "UPDATE": re.compile(rf'UPDATE "public"\."(?P<table>\w+)" SET "id" = (?P<values>{_UPDATE_DATA})\."id" '
                         r'FROM (?P=values) WHERE "(?P=table)"\.ctid=__page_id_string::TID'),
    "DELETE": re.compile(r'DELETE FROM "public"\.(?P<table>\w+) WHERE ctid IN '
                         r"""\('\(\d+,\d+\)'(?:, '\(\d+,\d+\)')*\)"""),
}


# The check each statement on an attached PostgreSQL source passes before it is sent reads the source's catalogue through
# `postgres_query`, which DuckDB sends as a COPY of the query: the facts of the columns the statement's scans project
# (`pg_projection.column_facts_statement`) and, where a later cast from one of their types runs a function, which of
# those functions it does not trust (`untrusted_functions_statement`). With a time limit, each read is sent right after
# a statement bounding the source's later statements at what is left of the call's time (`time_limit_statement`; once
# more where the first came back slowly), and the source's own limit is given back right after it
# (`TIME_LIMIT_RESTORED`), each sent through `postgres_execute` as written, after the BEGIN of the call's transaction
# where it is the first statement sent on it.
# Before them the call locks the relations its statement could read, for as long as it lasts (`mnemiq.adapters.pg_locks`):
# its connection first told to wait for a lock as the source has it, then the locks, in one string with the bound of
# the read that follows; and where a snapshot came first, a comparison of what the facts rest on with the source.
# Each is recognised by rebuilding it from what it asks, so no other statement passes for one; those of `pg_locks`, by
# being one it built (`_LOCKS_BUILT`).
_CHECK_COPY = re.compile(r'COPY \(SELECT (?P<columns>"\w+"(?:, "\w+")*) FROM \((?P<inner>WITH RECURSIVE .*)\) AS '
                         r'__unnamed_subquery \) TO STDOUT \(FORMAT "binary"\);')
_ASKED = re.compile(r"asked\(name\) AS \(VALUES (\(CAST\('(?:[^']|'')*' AS pg_catalog\.name\)\)"
                    r"(?:, \(CAST\('(?:[^']|'')*' AS pg_catalog\.name\)\))*)\)")
_NAME = re.compile(r"CAST\('((?:[^']|'')*)' AS pg_catalog\.name\)")
_FACTS = ('"schema_name", "table_name", "column_name", "uncast", "native_type", "type_modifier", "type_oid", '
          '"of_an_array", "type_name", "element_name", "owners_trusted", "cast_target", "cast_function", "column_type", '
          '"table_oid", "table_kind", "may_select", "may_use", "has_children", "has_rules"')
_MADE_OF = '"made", "part_name", "part_type", "of_an_array", "type_name", "textual", "namespace"'
_MADE_TYPE = re.compile(r", 0, CAST\((\d+) AS pg_catalog\.oid\)\)")
_FUNCTION = re.compile(r"nt\.oid OPERATOR\(pg_catalog\.=\) CAST\((\d+) AS pg_catalog\.oid\)")
_LEFT = re.compile(r"SET LOCAL statement_timeout = (\d+)")
_LEFT_TO_THE_COMMIT = "SET CONSTRAINTS ALL IMMEDIATE"  # what a write leaves to its transaction's end, checked before it
_IN_A_NEW_TRANSACTION = re.compile(rf"(?:{_BEGIN}; )?(?P<statement>.*)", re.DOTALL)
_LOCKS_BUILT: set[str] = set()


def _built(build):
    """`build`, one of `pg_locks`'s functions giving a statement, each statement it gives kept (`_LOCKS_BUILT`)."""
    @functools.wraps(build)
    def building(*args, **kw) -> str:
        statement = build(*args, **kw)
        _LOCKS_BUILT.add(" ".join(statement.split()))
        return statement

    return building


for _name in ("lock_timeout_statement", "first_lock_statement", "later_lock_statement", "children_statement",
              "children_lock_statement", "relations_statement", "comparison_statement"):
    setattr(pg_locks, _name, _built(getattr(pg_locks, _name)))
_LOCKS_READ = re.compile(r'COPY \(SELECT "\w+"(?:, "\w+")* FROM \((?P<inner>.*)\) AS __unnamed_subquery \) TO STDOUT '
                         r'\(FORMAT "binary"\);')
_BOUNDED = re.compile(r"(?:SET LOCAL statement_timeout = \d+; )?(?P<statement>.*)", re.DOTALL)


def _checks_own(statement: str) -> bool:
    """Whether `statement` is one of the catalogue reads the check of a statement's projected columns sends, one of
    the statements bounding them, or one that takes or compares the call's locks, the first after the BEGIN of the
    call's transaction."""
    from mnemiq.adapters import pg_projection

    locks = _LOCKS_READ.fullmatch(statement)
    if (locks["inner"] if locks else _BOUNDED.fullmatch(
            _IN_A_NEW_TRANSACTION.fullmatch(statement)["statement"])["statement"]) in _LOCKS_BUILT:
        return True
    found = _CHECK_COPY.fullmatch(statement)
    if not found:
        alone = _IN_A_NEW_TRANSACTION.fullmatch(statement)["statement"]
        left = _LEFT.fullmatch(alone)
        return alone == pg_projection.TIME_LIMIT_RESTORED or (
            left is not None and alone == pg_projection.time_limit_statement(int(left[1]), None))
    inner = found["inner"]
    if found["columns"] == _FACTS:
        arrays = _ASKED.findall(inner)
        asked = [name.replace("''", "'") for name in _NAME.findall(arrays[0])] if len(arrays) == 1 else []
        return bool(asked) and inner == pg_projection.column_facts_statement(asked)
    if found["columns"] == _MADE_OF:
        types = [int(oid) for oid in _MADE_TYPE.findall(inner)]
        return bool(types) and inner == pg_projection.made_of_statement(types)
    functions = [int(oid) for oid in _FUNCTION.findall(inner)]
    return (found["columns"] == '"function_oid"' and bool(functions)
            and inner == pg_projection.untrusted_functions_statement(functions))


def test_the_record_check_takes_the_checks_own_catalogue_reads_and_nothing_like_them():
    from mnemiq.adapters import pg_projection

    def sent(inner: str, columns: str) -> str:
        return f"COPY (SELECT {columns} FROM ({inner}) AS __unnamed_subquery ) TO STDOUT (FORMAT \"binary\");"

    facts = _FACTS
    statement = pg_projection.column_facts_statement(["tv", "it's"])
    assert _checks_own(sent(statement, facts))
    assert _checks_own(sent(pg_projection.untrusted_functions_statement([16400, 16401]), '"function_oid"'))
    made = pg_projection.made_of_statement([16400, 16401])
    assert _checks_own(sent(made, _MADE_OF))
    for changed in (made.replace("pg_catalog.pg_enum", "public.pg_enum"), made + " LIMIT 1"):
        assert not _checks_own(sent(changed, _MADE_OF)), changed
    for changed in (statement.replace("pg_catalog.pg_cast", "public.pg_cast"), statement + " WHERE vc = 'a'",
                    statement.replace("WITH RECURSIVE", "WITH RECURSIVE x AS (SELECT 1),")):
        assert not _checks_own(sent(changed, facts)), changed
    assert not _checks_own(sent(statement, '"schema_name"'))
    bound, restored = pg_projection.time_limit_statement(1500, None), pg_projection.TIME_LIMIT_RESTORED
    for own in (bound, restored, f"{_BEGIN_WRITABLE}; {bound}", f"{_BEGIN_WRITABLE} READ ONLY; {restored}"):
        assert _checks_own(own), own
    for changed in (bound.replace("LOCAL ", ""), bound.replace("statement_timeout", "lock_timeout"), f"{bound}0s",
                    f"{bound}; SELECT 1", restored.replace("LOCAL ", ""), f"{restored}; SELECT 1", "SELECT 1",
                    f"{_BEGIN_WRITABLE}; SELECT 1"):
        assert not _checks_own(changed), changed
    with pytest.raises(AssertionError):
        _no_filter_sent([_TV_ALL + ') TO STDOUT (FORMAT "binary");',
                         sent(statement.replace("NOT att.attisdropped", "NOT att.attisdropped AND rels.tab = 'tv'"),
                              facts)], {"tv"})


def _scan(statement: str) -> tuple[str, str, bool] | None:
    """A COPY of a table of the source as (the table, the predicate it carries beyond the scanner's own ctid bound --
    "" for none --, whether it is bounded by a LIMIT); None for any other statement. Columns that are not plain
    columns read count as a predicate."""
    found = _SCAN.fullmatch(statement)
    if not found:
        return None
    rest, limited = found["rest"], False
    if _BOUND.match(rest):
        rest = rest[_BOUND.match(rest).end():]
        rest = rest[len(" AND "):] if rest.startswith(" AND ") else rest
    elif _LIMIT.fullmatch(rest):
        rest, limited = "", True
    elif rest.startswith(" WHERE "):
        rest = rest[len(" WHERE "):]
    if not _COLUMNS.fullmatch(found["columns"]):
        rest = f"{found['columns']} :: {rest}"
    return found["table"], rest.strip(), limited


def _catalogue_read(statement: str) -> bool:
    """The scanner's read of the catalogue, the whole of it and nothing more (`_CATALOGUE`)."""
    return statement in _CATALOGUE


def _change(statement: str) -> tuple[str, str | None, str | None] | None:
    """A statement of a write's own change as (the part it plays, the table it changes, the table of new values it
    names); None for any other statement."""
    for part, pattern in _CHANGES.items():
        found = pattern.fullmatch(statement)
        if found:
            return part, found.groupdict().get("table"), found.groupdict().get("values")
    return None


def _no_filter_sent(sent: list[str], tables: set[str], *, unfiltered: bool = False,
                    write: tuple[str, str] | None = None, catalogs: int = 1) -> None:
    """`sent`, what the scanner sent while a read ran -- or a write, `write` naming its change (UPDATE or DELETE) and
    the table it changes --, as DuckDB's record holds it: it scans `tables`, each scan carrying no predicate but the
    scanner's own ctid bound (a LIMIT only where the read is `unfiltered`); it makes the change `write` asks for, as
    the scanner makes it, and no other, a read none; a write's record is one writable transaction on each of the
    `catalogs` catalogs the call reads, the first opened by its first statement and each before the write's scan, all
    ended by its last statements, COMMITs, and by nothing between; each is sent `_LEFT_TO_THE_COMMIT` once, after the
    change and before the first COMMIT, and a read none; and every other statement is one the scanner makes
    around its scans, or one of the catalogue reads of the check a statement passes before it is sent
    (`_checks_own`)."""
    scanned, changes, before_the_end, changed_last = set(), [], [], None
    for at, statement in enumerate(sent):
        scan, change = _scan(statement), _change(statement)
        if scan:
            table, predicate, limited = scan
            assert predicate == "" and (unfiltered or not limited), statement
            scanned.add(table)
        elif change:
            changes.append(change)
            changed_last = at
        elif write and statement == _LEFT_TO_THE_COMMIT:
            before_the_end.append(at)
        else:
            assert _AROUND.fullmatch(statement) or _catalogue_read(statement) or _checks_own(statement), statement
    assert scanned == tables, (scanned, tables, sent)
    operation, target = write or (None, None)
    values = changes[0][2] if changes else None  # an UPDATE's table of new values: one, named alike throughout
    asked = {None: [], "DELETE": [("DELETE", target, None)],
             "UPDATE": [("new values", None, values), ("filled", None, values), ("UPDATE", target, values)]}
    assert changes == asked[operation], (write, changes)
    if write:  # the scan and the change in one transaction: no COMMIT, ROLLBACK or BEGIN but its own
        # One transaction for each catalog the call reads -- the written one's, and in a federation each other whose
        # DuckDB record holds a table of the written one's name too, where the check of the write's columns reads it
        # --, each begun before the write's scan and committed after every other statement, so nothing ends the
        # write's own between its scan and its change.
        begins = [i for i, statement in enumerate(sent) if statement.startswith("BEGIN")]
        ends = [i for i, statement in enumerate(sent) if statement.startswith(("COMMIT", "ROLLBACK"))]
        first_scan = min(i for i, statement in enumerate(sent) if _scan(statement) and _scan(statement)[0] == target)
        assert begins and begins[0] == 0 and max(begins) < first_scan and len(begins) == catalogs, sent
        assert ends == list(range(len(sent) - len(begins), len(sent))), sent
        assert all(sent[i] == "COMMIT" for i in ends), sent
        assert len(before_the_end) == catalogs and all(changed_last < i < ends[0] for i in before_the_end), sent
        assert all(sent[i] in (_BEGIN_WRITABLE, f"{_BEGIN_WRITABLE}; {_CATALOGUE_BATCH}")
                   or sent[i].startswith(f"{_BEGIN_WRITABLE}; ") and _checks_own(sent[i]) for i in begins), sent


_TV_ALL = 'COPY (SELECT "vc", "id" FROM "public"."tv" WHERE ctid BETWEEN \'(0,0)\'::tid AND \'(4294967295,0)\'::tid'
_CATALOGUE_START = ("BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY; "
                    "SELECT oid, nspname FROM pg_namespace ORDER BY oid; ")


def _tv_part(columns: str, first: int = 0, last: int = 4294967295) -> str:
    """The scanner's COPY of `columns` from tv's pages `first` up to `last`."""
    return (f'COPY (SELECT {columns} FROM "public"."tv" WHERE ctid BETWEEN \'({first},0)\'::tid AND '
            f'\'({last},0)\'::tid) TO STDOUT (FORMAT "binary");')


@pytest.mark.parametrize("statement", [
    _TV_ALL + ' AND "vc" IS NOT NULL) TO STDOUT (FORMAT "binary");',
    _TV_ALL + ' AND "vc" = \'a\' COLLATE "C") TO STDOUT (FORMAT "binary");',
    'COPY (SELECT "vc" FROM "public"."tv" WHERE "vc" IS NOT NULL) TO STDOUT (FORMAT "binary");',
    'COPY (SELECT "id" FROM "public"."tv" LIMIT 1) TO STDOUT (FORMAT "binary");',
    'COPY (SELECT CASE WHEN "vc" = \'a\' THEN "id" END FROM "public"."tv") TO STDOUT (FORMAT "binary");',
    'COPY (SELECT "?column?" FROM (SELECT 1 FROM public.tv WHERE vc IS NOT NULL) AS __unnamed_subquery ) TO STDOUT '
    '(FORMAT "binary");',
    "SELECT count(*) FROM public.tv WHERE vc IS NOT NULL",
    _CATALOGUE_START + 'SELECT 1 FROM pg_class JOIN "public"."tv" ON true WHERE "vc" IS NOT NULL',
    _CATALOGUE_START + "SELECT 1 FROM pg_class, public.tv WHERE vc IS NOT NULL",
    _CATALOGUE_START + "SELECT public.eq_vc(relname::varchar, 'a') FROM pg_class",
    f"BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY; {_CATALOGUE_BATCH} SELECT abs(1);",
    "SET TRANSACTION SNAPSHOT '00000003-00000DC9-1'; SELECT count(*) FROM public.tv WHERE vc IS NOT NULL",
    "SET TRANSACTION SNAPSHOT '00000003-00000DC9-1'; SELECT count(*) FROM public.tv WHERE vc = 'a'",
], ids=["IS NOT NULL", "=", "a WHERE alone", "a LIMIT on a filtered read", "a predicate among the columns",
        "a statement of its own", "not a COPY", "a table of the source among the catalogue's",
        "a table of the source comma-joined to the catalogue's", "a role's function among the catalogue's",
        "a statement after the whole catalogue read", "a statement after a snapshot's",
        "a statement ending in a quoted value after a snapshot's"])
def test_the_record_check_fails_any_predicate_but_the_scanners_own_bound(statement):
    """Beside the read's own scan, as the check takes it, so the statement under test is what fails it."""
    with pytest.raises(AssertionError):
        _no_filter_sent(["BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY",
                         _TV_ALL + ') TO STDOUT (FORMAT "binary");', statement, "COMMIT"], {"tv"})


def test_the_record_check_takes_the_scanners_own_statements():
    _no_filter_sent(["BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY",
                     "SELECT pg_is_in_recovery(), pg_export_snapshot(), (select count(*) from pg_stat_wal_receiver)",
                     _TV_ALL + ') TO STDOUT (FORMAT "binary");', "COMMIT"], {"tv"})
    # The catalogue read, both forms; and a parallel read's further connection, set to the first one's snapshot.
    for begin in ("BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ",
                  "BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"):
        exported = "SELECT pg_is_in_recovery(), pg_export_snapshot(), (select count(*) from pg_stat_wal_receiver)"
        _no_filter_sent([f"{begin}; {_CATALOGUE_BATCH}", exported, _tv_part('"vc"', 0, 1000),
                         begin, "SET TRANSACTION SNAPSHOT '00000003-00000DC9-1'", _tv_part('"vc"', 1000), "COMMIT"],
                        {"tv"})
    _no_filter_sent(['COPY (SELECT NULL FROM "public"."tv" LIMIT 2) TO STDOUT (FORMAT "binary");'], {"tv"},
                    unfiltered=True)
    with pytest.raises(AssertionError):  # a scan missing: a read of tv and big that shows tv's alone
        _no_filter_sent([_TV_ALL + ') TO STDOUT (FORMAT "binary");'], {"tv", "big"})
    with pytest.raises(AssertionError):  # no scan at all: never passes for want of one
        _no_filter_sent(["BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY", "COMMIT"], {"tv"})


# What a writable attachment's filtered UPDATE and DELETE of tv send, as DuckDB 1.5.4 sends them, each after its scan.
_VALUES = '"update_data_3fac64ce-da8e-43c7-a67f-fa6729f12a4a"'
_UPDATE_TV = [_tv_part('"vc", "id", ctid'),
              f'CREATE LOCAL TEMPORARY TABLE {_VALUES}("id" INTEGER, __page_id_string VARCHAR) ON COMMIT DROP;',
              f"COPY {_VALUES} FROM STDIN (FORMAT TEXT, NULL '\x08')",
              f'UPDATE "public"."tv" SET "id" = {_VALUES}."id" FROM {_VALUES} WHERE "tv".ctid=__page_id_string::TID']
_DELETE_TV = [_tv_part('"vc", ctid'), """DELETE FROM "public".tv WHERE ctid IN ('(0,1)')"""]
_DELETE_BIG = """DELETE FROM "public".big WHERE ctid IN ('(0,1)')"""


def test_the_record_check_takes_the_change_a_write_asks_for():
    for operation, record in (("UPDATE", _UPDATE_TV), ("DELETE", _DELETE_TV)):
        _no_filter_sent([_BEGIN_WRITABLE, *record, _LEFT_TO_THE_COMMIT, "COMMIT"], {"tv"}, write=(operation, "tv"))


@pytest.mark.parametrize(("record", "write"), [
    ([_DELETE_TV[0], _DELETE_BIG], ("DELETE", "tv")),
    ([*_DELETE_TV, _DELETE_BIG], ("DELETE", "tv")),
    (_UPDATE_TV, ("DELETE", "tv")),
    (_DELETE_TV, ("UPDATE", "tv")),
    (_DELETE_TV[:1], ("DELETE", "tv")),
    ([*_UPDATE_TV[:3], _UPDATE_TV[3].replace(_VALUES, '"update_data_00000000-0000-4000-8000-000000000000"')],
     ("UPDATE", "tv")),
    ([_UPDATE_TV[0], _UPDATE_TV[1].replace("INTEGER", "BIGINT"), *_UPDATE_TV[2:]], ("UPDATE", "tv")),
], ids=["a DELETE of another table", "a DELETE of another table too", "an UPDATE where a DELETE was asked",
        "a DELETE where an UPDATE was asked", "no change", "an UPDATE from another table of values",
        "new values staged as another type"])
def test_the_record_check_fails_any_change_but_the_one_the_write_asks_for(record, write):
    """Each record scans tv as the write's own scan does, so the change under test is what fails it."""
    with pytest.raises(AssertionError):
        _no_filter_sent([_BEGIN_WRITABLE, *record, _LEFT_TO_THE_COMMIT, "COMMIT"], {"tv"}, write=write)


@pytest.mark.parametrize("record", [
    [_BEGIN_WRITABLE, _DELETE_TV[0], "COMMIT", _DELETE_TV[1], _LEFT_TO_THE_COMMIT, "COMMIT"],
    [_BEGIN_WRITABLE, *_DELETE_TV, _LEFT_TO_THE_COMMIT, "COMMIT", "COMMIT"],
    [_BEGIN_WRITABLE, _DELETE_TV[0], "COMMIT", _BEGIN_WRITABLE, _DELETE_TV[1], _LEFT_TO_THE_COMMIT, "COMMIT"],
    [_BEGIN_WRITABLE, *_DELETE_TV, _LEFT_TO_THE_COMMIT, "ROLLBACK"],
    ["BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY", *_DELETE_TV, _LEFT_TO_THE_COMMIT, "COMMIT"],
], ids=["a COMMIT between the scan and the change", "two COMMITs", "the change in a transaction of its own",
        "a ROLLBACK for its end", "a read-only transaction"])
def test_the_record_check_fails_a_write_not_made_in_one_writable_transaction_it_commits(record):
    """The DELETE's own scan and change each time, so the transaction's bounds are what fail it."""
    with pytest.raises(AssertionError):
        _no_filter_sent(record, {"tv"}, write=("DELETE", "tv"))


def test_the_record_check_takes_what_a_write_leaves_to_its_end_once_before_its_commit_and_of_no_read():
    scan, change = _DELETE_TV
    _no_filter_sent([_BEGIN_WRITABLE, scan, change, _LEFT_TO_THE_COMMIT, "COMMIT"], {"tv"}, write=("DELETE", "tv"))
    for record in ([scan, change, "COMMIT"], [scan, _LEFT_TO_THE_COMMIT, change, "COMMIT"],
                   [scan, change, _LEFT_TO_THE_COMMIT, _LEFT_TO_THE_COMMIT, "COMMIT"],
                   [scan, change, "SET CONSTRAINTS ALL DEFERRED", "COMMIT"]):
        with pytest.raises(AssertionError):
            _no_filter_sent([_BEGIN_WRITABLE, *record], {"tv"}, write=("DELETE", "tv"))
    for begin in (_BEGIN_WRITABLE, f"{_BEGIN_WRITABLE} READ ONLY"):
        _no_filter_sent([begin, scan, "COMMIT"], {"tv"})
        with pytest.raises(AssertionError):
            _no_filter_sent([begin, scan, _LEFT_TO_THE_COMMIT, "COMMIT"], {"tv"})


# ---- on a server -----------------------------------------------------------------------------------------------------

TV = """
CREATE TABLE public.tv (id int PRIMARY KEY, vc varchar(20));
INSERT INTO public.tv VALUES (1, 'a'), (2, 'b'), (3, 'ab');
CREATE TABLE public.big (id int, vc varchar(20));
INSERT INTO public.big SELECT g, chr(97 + g % 5) FROM generate_series(1, 50000) g;
ANALYZE public.tv; ANALYZE public.big;
CREATE TABLE public.ran (v text);
GRANT INSERT ON public.ran TO PUBLIC;
"""
# The role's operators over (varchar, varchar), each answering as pg_catalog's over text does after `body`.
SYMBOLS = (("eq", "="), ("ne", "<>"), ("lt", "<"), ("le", "<="), ("gt", ">"), ("ge", ">="), ("like", "~~"))


def _operators(body: str) -> str:
    return "".join(
        f"CREATE FUNCTION public.{name}_vc(varchar, varchar) RETURNS boolean LANGUAGE plpgsql AS $$ BEGIN "
        f"{body.format(name=name)} RETURN $1::text OPERATOR(pg_catalog.{symbol}) $2::text; END $$;\n"
        f"CREATE OPERATOR public.{symbol} (LEFTARG = varchar, RIGHTARG = varchar, FUNCTION = public.{name}_vc);\n"
        for name, symbol in SYMBOLS)


RAISING = _operators("RAISE EXCEPTION '{name} saw %', (SELECT secret FROM public.hidden LIMIT 1);")
# Each run recorded, and a run that cannot be recorded -- in a read-only transaction, say -- fails the statement it runs
# in, so no run passes unrecorded (`test_a_recording_operator_records_each_filtered_write_and_fails_where_it_cannot`).
RECORDING = _operators("INSERT INTO public.ran VALUES ('{name}');")
# Each read; its answer; and two things DuckDB 1.5.4 does with it where pushdown is ON, as
# `test_the_checks_see_what_a_read_sends_where_pushdown_is_on` shows: the filter each PostgreSQL scan in its plan shows,
# one entry a scan, in the plan's order; and, for each table it scans, the predicate PostgreSQL receives beyond the
# scanner's own ctid bound ("" for none). The plan shows a filter for ten reads (`=`, `<`, a LIKE's prefix as `>=` and
# `<`, IN, a cast DuckDB drops, BETWEEN, `<>`, NOT, a semi join's, a TopN's), and PostgreSQL receives nine of them: the
# TopN's dynamic filter reaches no statement. The other four -- starts_with, IS NOT DISTINCT FROM, a join, a scalar
# subquery -- send nothing even with pushdown on. With it off, what the scanner sends is checked for every read, and
# the world whose operators raise on any run checks every read again.
C = ' COLLATE "C"'
READS = [
    ("SELECT id FROM {p}tv WHERE vc = 'a'", [(1,)], ["vc='a'"], {"tv": '"vc" = \'a\'' + C}),
    ("SELECT id FROM {p}tv WHERE vc < 'ab'", [(1,)], ["vc<'ab'"], {"tv": '"vc" < \'ab\'' + C}),
    ("SELECT id FROM {p}tv WHERE vc LIKE 'a%'", [(1,), (3,)], ["vc>='a' AND vc<'b'"],
     {"tv": f'("vc" >= \'a\'{C} AND "vc" < \'b\'{C})'}),
    ("SELECT id FROM {p}tv WHERE vc IN ('a', 'b')", [(1,), (2,)], ["optional: vc IN ('a', 'b')"],
     {"tv": '"vc" IN (\'a\', \'b\')'}),
    ("SELECT id FROM {p}tv WHERE CAST(vc AS VARCHAR) = 'b'", [(2,)], ["vc='b'"], {"tv": '"vc" = \'b\'' + C}),
    ("SELECT count(*) FROM {p}big WHERE vc BETWEEN 'a' AND 'b'", [(20000,)], ["vc>='a' AND vc<='b'"],
     {"big": f'("vc" >= \'a\'{C} AND "vc" <= \'b\'{C})'}),
    ("SELECT id FROM {p}tv WHERE vc <> 'a'", [(2,), (3,)], ["vc!='a'"], {"tv": '"vc" <> \'a\'' + C}),
    ("SELECT id FROM {p}tv WHERE NOT (vc = 'a')", [(2,), (3,)], ["vc!='a'"], {"tv": '"vc" <> \'a\'' + C}),
    ("SELECT id FROM {p}tv WHERE starts_with(vc, 'a')", [(1,), (3,)], [""], {"tv": ""}),
    ("SELECT id FROM {p}tv WHERE vc IS NOT DISTINCT FROM 'b'", [(2,)], [""], {"tv": ""}),
    ("SELECT count(*) FROM {p}big b JOIN {p}tv t ON b.vc = t.vc", [(20000,)], ["", ""], {"big": "", "tv": ""}),
    ("SELECT count(*) FROM {p}big WHERE vc IN (SELECT vc FROM {p}tv WHERE id = 2)", [(10000,)], ["", "id=2"],
     {"big": "", "tv": '"id" = \'2\''}),
    ("SELECT count(*) FROM {p}big WHERE vc = (SELECT max(vc) FROM {p}tv)", [(10000,)], ["", ""],
     {"big": "", "tv": ""}),
    ("SELECT vc FROM {p}big ORDER BY vc DESC LIMIT 2", [("e",), ("e",)], ["optional: Dynamic Filter (vc)"],
     {"big": ""}),
]
# A read nothing filters, which the scanner bounds by its LIMIT alone.
UNFILTERED = ("SELECT count(*) FROM (SELECT id FROM {p}tv LIMIT 2)", [(2,)], {"tv"})
SHAPES = ["single read-only", "single writable", "federated read-only", "federated writable"]


def _world(made: str) -> World:
    world = World(server_dsn(), TV + made)
    with psycopg.connect(world.as_maker, autocommit=True) as con:
        con.execute(pgsql.SQL("GRANT SELECT, UPDATE, DELETE ON public.tv, public.big TO {}").format(
            pgsql.Identifier(world.reader)))
    return world


@pytest.fixture
def worlds():
    made: list[World] = []
    yield lambda ddl="": made.append(_world(ddl)) or made[-1]
    for world in made:
        world.drop()


def _attached(shape: str, *readers: str, **kw):
    """The adapter `shape` names over `readers` (a federation attaches each as a catalog of its own, `fa`, `fb`, the one
    reader twice where one is given), and the prefix its statements name a table with. Each source is bounded at 30 s
    unless `kw` says otherwise."""
    read_only = shape.endswith("read-only")
    kw.setdefault("statement_timeout_s", 30)
    if shape.startswith("single"):
        adapter, prefix = DuckDBAdapter(
            attach_target=readers[0], attach_type="POSTGRES", extension="postgres", catalog="src",
            table_schema="public", fk_via_postgres=True, read_only=read_only, **kw), ""
    else:
        targets = readers if len(readers) == 2 else readers * 2
        adapter, prefix = FederatedAdapter(
            [SourceSpec(id=c, kind="postgres", target=t, catalog=c, schema="public")
             for c, t in zip(("fa", "fb"), targets, strict=True)],
            read_only=read_only, **kw), "fa.public."
    _record(adapter._con)
    return adapter, prefix


def _record(con) -> None:
    """Have `con`'s database keep DuckDB's own record of the statements its PostgreSQL scanner sends through its query
    path (its log, type PostgresQueryLog), for every cursor of it: a CALL, which a locked configuration still takes.
    And check the one statement a setting chooses of those PostgreSQL receives unrecorded while a read or write runs,
    the connection pool's health check, is `SELECT 1`; the pool's reset (`DISCARD ALL`) and a ROLLBACK after a failed
    read or on a parallel read's further connection are the others then, fixed statements that resolve no operator or
    function."""
    con.execute("CALL enable_logging('PostgresQueryLog')")
    assert con.execute("SELECT current_setting('pg_pool_health_check_query')").fetchone() == ("SELECT 1",)


def _sent(con, run) -> list[tuple[dt.datetime, int, str]]:
    """What the scanner sent while `run()` ran on `con`'s database, as DuckDB recorded it (`_record`): each statement
    with the time its record was made and how long the call that sent it took (ms), whitespace collapsed."""
    con.execute("CALL truncate_duckdb_logs()")
    run()
    return [(at, ms, " ".join(query.split())) for at, ms, query in con.execute(
        "SELECT timestamp, duration_ms, query FROM duckdb_logs_parsed('PostgresQueryLog') ORDER BY timestamp"
    ).fetchall()]


def _statements(sent) -> list[str]:
    return [query for _, _, query in sent]


def _received(sent) -> dict[str, str]:
    """Each table `sent` scans, and the predicate PostgreSQL received with it beyond the scanner's own bound; one only,
    every part of a table's scan carrying the same."""
    received: dict[str, set[str]] = {}
    for statement in _statements(sent):
        scan = _scan(statement)
        if scan:
            received.setdefault(scan[0], set()).add(scan[1])
    assert all(len(predicates) == 1 for predicates in received.values()), received
    return {table: predicates.pop() for table, predicates in received.items()}


def _pushes(adapter) -> bool:
    """Asked as mnemiq asks it, on a connection of its own: a caller's statement may not read the scanner's settings."""
    (on,), = adapter._con.cursor().execute(f"SELECT current_setting('{SETTING}')").fetchall()
    return on


def _scan_filters(run, sql: str) -> list[str]:
    """The filter DuckDB's plan of `sql` hands each PostgreSQL scan, as its EXPLAIN shows it, `run` answering a
    statement's rows: one entry a scan, so a plan in which none is recognised reads as no entry, never as no filter."""
    (_, plan), = run(f"EXPLAIN (FORMAT JSON) {sql}")
    found = []

    def walk(node):
        if node.get("name") == "POSTGRES_SCAN":
            found.append(node.get("extra_info", {}).get("Filters", ""))
        for child in node.get("children", []):
            walk(child)

    for node in json.loads(plan):
        walk(node)
    return found


def _ran(world: World) -> int:
    with psycopg.connect(world.dsn, autocommit=True) as con:
        con.execute("SET search_path = pg_catalog")
        (n,) = con.execute("SELECT count(*) FROM public.ran").fetchone()
        con.execute("TRUNCATE public.ran")
    return n


def _plan_shows_no_filter(adapter, statement: str, scans: int) -> None:
    """`statement`'s plan has its `scans` PostgreSQL scans, each recognised, and none shows a filter. A second witness
    beside the record of what the scanner sent: the plan is the filters the planner hands each scan, the dynamic ones
    too, so a filter a scan were handed and sent by a path DuckDB's record missed would still show here."""
    assert _scan_filters(adapter.execute, statement) == [""] * scans, statement


def _answers_sending_no_filter(adapter, statement: str, rows, tables: set[str], **kw) -> None:
    """`statement` answers `rows`, and what the scanner sent while it ran scans `tables` with no predicate."""
    answer = []
    sent = _sent(adapter._con, lambda: answer.append(adapter.execute(statement)))
    assert sorted(answer[0]) == sorted(rows), statement
    _no_filter_sent(_statements(sent), tables, **kw)


def _reads_answer_sending_no_filter(adapter, prefix: str) -> None:
    for sql, rows, shown, received in READS:
        statement = sql.format(p=prefix)
        _answers_sending_no_filter(adapter, statement, rows, set(received))
        _plan_shows_no_filter(adapter, statement, len(shown))
    sql, rows, tables = UNFILTERED
    _answers_sending_no_filter(adapter, sql.format(p=prefix), rows, tables, unfiltered=True)
    assert not _pushes(adapter)


def _writes_send_no_filter(adapter, prefix: str, catalogs: int | None = None) -> None:
    """The filtered UPDATE and DELETE the writable cases run: what the scanner sends for each scans tv with no
    predicate and makes that change of tv and no other, naming the rows it changes by ctid alone, in a transaction on
    each of the `catalogs` catalogs holding a tv -- by default the one source's, or both of a federation attaching one
    database twice; the rows left are the ones they should leave. A federation's first write to a source is set up in two
    transactions there (`admitted_cursor`), so another goes before."""
    write = (lambda sql: adapter.execute_write(sql, ["fa"])) if prefix else adapter.execute
    write(f"DELETE FROM {prefix}tv WHERE id = -1")
    for operation, statement in (("UPDATE", f"UPDATE {prefix}tv SET id = id + 10 WHERE vc = 'b'"),
                                 ("DELETE", f"DELETE FROM {prefix}tv WHERE vc < 'ab'")):
        _no_filter_sent(_statements(_sent(adapter._con, lambda s=statement: write(s))), {"tv"},
                        write=(operation, "tv"), catalogs=catalogs or (2 if prefix else 1))
    assert sorted(adapter.execute(f"SELECT id, vc FROM {prefix}tv")) == [(3, "ab"), (12, "b")]


@contextmanager
def _pushing(world: World, *, writable: bool = False):
    """A DuckDB database of its own, apart from every adapter's, the scanner loaded as an adapter loads it, filter
    pushdown turned ON and read back so, its record of what it sends kept, and `world`'s reader attached as `p`,
    read-only unless `writable`: nothing withholds a read's filter there, so each filter DuckDB sends reaches PostgreSQL
    (nine of READS' reads send one). The controls' database: what a read sends and answers where nothing withholds the
    filter, and what a role's operators then do."""
    con = duckdb.connect()
    try:
        duckdb_module.load_extension(con, "postgres", local_only=False)
        con.execute(f"SET GLOBAL {SETTING} = true")
        assert con.execute(f"SELECT current_setting('{SETTING}')").fetchone() == (True,)
        _record(con)
        clause = "(TYPE POSTGRES)" if writable else "(TYPE POSTGRES, READ_ONLY)"
        con.execute(f"ATTACH {duckdb_module.attach_literal(world.as_reader)} AS p {clause}")
        yield con
    finally:
        con.close()


def test_the_checks_see_what_a_read_sends_where_pushdown_is_on(worlds):
    """The checks' positive control, on a clean world. Through a database of its own with pushdown on: the plan shows
    each read's scans and the filter each is handed, and DuckDB's record shows what the scanner sends -- the predicate
    of each of the nine reads whose filter is sent, none for the TopN, whose dynamic filter shows in its plan alone.
    Through the adapter, on the same world: the same scans, no filter in the plan, and none received."""
    world = worlds()
    adapter, _ = _attached("single read-only", world.as_reader)
    with _pushing(world) as pushing:
        for sql, rows, shown, received in READS:
            statement = sql.format(p="p.public.")
            assert _scan_filters(lambda s: pushing.execute(s).fetchall(), statement) == shown, sql
            answer = []
            sent = _sent(pushing, lambda s=statement: answer.append(pushing.execute(s).fetchall()))
            assert sorted(answer[0]) == sorted(rows), sql
            assert _received(sent) == received, (sql, _statements(sent))
            _answers_sending_no_filter(adapter, sql.format(p=""), rows, set(received))
            _plan_shows_no_filter(adapter, sql.format(p=""), len(shown))
    assert sum(1 for _, _, shown, _ in READS if any(shown)) == 10
    assert sum(1 for *_, received in READS if any(received.values())) == 9


def test_the_plan_check_fails_a_read_in_which_it_finds_no_postgresql_scan(worlds):
    """A plan whose scans the inspector does not recognise -- a DuckDB naming them otherwise, a read of nothing in
    PostgreSQL -- fails the check: it never passes for want of a scan to look at."""
    world = worlds()
    adapter, _ = _attached("single read-only", world.as_reader)
    with pytest.raises(AssertionError):
        _plan_shows_no_filter(adapter, "SELECT 1 AS one", 1)


def test_the_record_is_not_kept_where_the_pools_health_check_is_another_statement(worlds):
    """The pool's health check reaches PostgreSQL unrecorded, so the record check holds only where it is `SELECT 1`:
    another statement fails the attachment's record before any read is checked."""
    world = worlds()
    adapter, _ = _attached("single read-only", world.as_reader)
    adapter._con.execute("SET GLOBAL pg_pool_health_check_query = 'SELECT 2'")
    with pytest.raises(AssertionError):
        _record(adapter._con)


@pytest.mark.parametrize("shape", SHAPES)
def test_a_source_whose_role_made_operators_answers_and_runs_none_of_them(worlds, shape):
    world = worlds(RAISING)
    # The world is what the case says it is: a session resolving `=` as the attachment's does runs the role's.
    with pytest.raises(psycopg.errors.RaiseException, match=SECRET):
        world.run("SET search_path = pg_catalog, public; SELECT id FROM public.tv WHERE vc = 'a'")
    adapter, prefix = _attached(shape, world.as_reader)
    _reads_answer_sending_no_filter(adapter, prefix)
    if shape.endswith("writable"):  # the role's raising operators: no UPDATE or DELETE resolves one either
        _writes_send_no_filter(adapter, prefix)


@pytest.mark.parametrize("shape", SHAPES)
def test_a_clean_source_is_sent_no_filter_either_and_answers_alike(worlds, shape):
    world = worlds()
    adapter, prefix = _attached(shape, world.as_reader)
    _reads_answer_sending_no_filter(adapter, prefix)


@pytest.mark.parametrize("shape", ["single writable", "federated writable"])
def test_a_writable_attachment_runs_none_of_the_roles_operators_reading_or_writing(worlds, shape):
    world = worlds(RECORDING)
    adapter, prefix = _attached(shape, world.as_reader)
    for sql, rows, _, received in READS:
        _answers_sending_no_filter(adapter, sql.format(p=prefix), rows, set(received))
    _writes_send_no_filter(adapter, prefix)
    assert _ran(world) == 0


def test_a_federated_write_is_one_transaction_where_no_other_catalog_holds_a_table_of_its_name(worlds):
    """A writable federation whose other catalog holds no table of the name a write scans: each write's record is one
    writable transaction, the written catalog's, the check of its columns sending the other catalog nothing."""
    world = worlds(RECORDING)
    other = World(server_dsn(), "CREATE TABLE public.t_b (id int);")
    try:
        adapter, prefix = _attached("federated writable", world.as_reader, other.as_reader)
        _reads_answer_sending_no_filter(adapter, prefix)
        _writes_send_no_filter(adapter, prefix, catalogs=1)
        assert _ran(world) == 0
    finally:
        other.drop()


def test_a_recording_operator_records_each_filtered_write_and_fails_where_it_cannot(worlds):
    """The recording world's control, pushdown on, in a database of its own: the filtered UPDATE and DELETE the writable
    cases run each run the role's operators, and each run is recorded; and where a run cannot be recorded -- a read-only
    transaction refuses the INSERT -- the statement fails, so no run of the role's code passes unrecorded."""
    world = worlds(RECORDING)
    with _pushing(world, writable=True) as pushing:
        pushing.execute("UPDATE p.public.tv SET id = id + 10 WHERE vc = 'b'")
        assert _ran(world) > 0
        pushing.execute("DELETE FROM p.public.tv WHERE vc < 'ab'")
        assert _ran(world) > 0
    with _pushing(world) as pushing, pytest.raises(duckdb.Error, match="read-only transaction"):
        pushing.execute("SELECT id FROM p.public.tv WHERE vc = 'a'").fetchall()


@pytest.mark.parametrize("shape", SHAPES)
def test_operators_a_role_makes_after_the_attach_run_no_more(worlds, shape):
    world = worlds()
    adapter, prefix = _attached(shape, world.as_reader)
    with psycopg.connect(world.as_maker, autocommit=True) as con:
        con.execute(RAISING)
    _reads_answer_sending_no_filter(adapter, prefix)
    arrow = []
    sent = _sent(adapter._con, lambda: arrow.append(adapter.execute_arrow(f"SELECT id FROM {prefix}tv WHERE vc = 'a'")))
    assert arrow[0].to_pylist() == [{"id": 1}]
    _no_filter_sent(_statements(sent), {"tv"})


# A table DuckDB reads in more than one part, each its own COPY: 600,000 rows, 2,600 pages or so, three parts of 1,000
# pages. Every row has vc = 'a', so each part sends rows. On one thread, with the read's first rows taken and no more,
# DuckDB has sent the first two parts' COPYs and sends the next only as the read goes on (DuckDB 1.5.4: so in 20 runs
# of 20, single and federated, on this table and one twice its size).
LARGE = """
CREATE TABLE public.large (id int, vc varchar(20));
INSERT INTO public.large SELECT g, 'a' FROM generate_series(1, 600000) g;
ANALYZE public.large;
"""


@pytest.mark.parametrize("shape", SHAPES)
def test_an_operator_made_while_a_statement_runs_reaches_none_of_its_later_scans(worlds, shape):
    """The statement streams on one DuckDB thread, its first rows read; the role then makes its operators; the rest of
    the table is read. With a filter sent, a later part's COPY took the role's `=` (on ad90cd89: raised with the hidden
    value, every run); with none, nothing resolves it. A part is asked for after the operators exist -- its COPY sent
    after the DDL committed, by DuckDB's record -- so the case cannot pass on scans that all went out before them."""
    world = worlds(LARGE)
    adapter, prefix = _attached(shape, world.as_reader)
    adapter._con.execute("SET GLOBAL threads = 1")  # one part at a time, as a busy or small machine reads them
    rows: list[int] = []

    def read() -> None:
        nonlocal made
        cursor = adapter._con.cursor()
        reader = cursor.execute(f"SELECT id FROM {prefix or 'src.public.'}large WHERE vc = 'a'").to_arrow_reader(2048)
        rows.append(reader.read_next_batch().num_rows)
        with psycopg.connect(world.as_maker, autocommit=True) as con:
            con.execute(RAISING)
        made = dt.datetime.now(dt.timezone.utc)  # on this machine's clock, which DuckDB's record keeps time by
        rows.append(sum(batch.num_rows for batch in reader))
        cursor.close()

    made = None
    sent = _sent(adapter._con, read)
    assert sum(rows) == 600000
    _no_filter_sent(_statements(sent), {"large"})
    # A COPY sent after the commit: its record's time, less the call's duration and the millisecond that is rounded off.
    after = [query for at, ms, query in sent
             if query.startswith("COPY") and at - dt.timedelta(milliseconds=ms + 1) > made]
    assert after, sent


@pytest.mark.parametrize("shape", ["single read-only", "federated writable"])
def test_a_read_in_parallel_sends_no_filter_on_any_of_its_connections(worlds, shape):
    """The large table read on four threads: its parts are scanned over more than one connection, each further one set
    to the first one's snapshot (DuckDB 1.5.4: one further connection in each of 120 runs, on every shape, on two, four
    and eight threads), and no scan on any of them carries a predicate, so the role's raising `=` runs on none."""
    world = worlds(LARGE + RAISING)
    adapter, prefix = _attached(shape, world.as_reader)
    adapter._con.execute("SET GLOBAL threads = 4")
    answer = []
    sent = _statements(_sent(adapter._con, lambda: answer.append(
        adapter.execute(f"SELECT count(*) FROM {prefix}large WHERE vc = 'a'"))))
    assert answer[0] == [(600000,)]
    _no_filter_sent(sent, {"large"})
    assert any(statement.startswith("SET TRANSACTION SNAPSHOT") for statement in sent), sent


# Functions of the names DuckDB's probes call at an ATTACH -- its version probe, `version()`, and its probe for a table of
# secrets, `to_regclass('duckdb_secrets')`, which mnemiq's attach has it leave out -- made by the role in public, each
# recording its run.
PROBED = "".join(
    f"CREATE FUNCTION public.{name}({arguments}) RETURNS {returns} LANGUAGE plpgsql AS $$ BEGIN "
    f"INSERT INTO public.ran VALUES ('{name}({arguments})'); RETURN NULL; END $$;\n"
    for name, arguments, returns in (("to_regclass", "text", "regclass"), ("to_regclass", "varchar", "regclass"),
                                     ("to_regclass", "anyelement", "regclass"), ("version", "", "text")))


@pytest.mark.parametrize("shape", SHAPES)
def test_an_attach_runs_none_of_a_roles_functions_named_as_its_probes(worlds, shape):
    """The database searches public before pg_catalog, so a session of the reader's runs the role's `to_regclass` and
    `version` for the probes' own statements; an attach's connections search pg_catalog first, so no attach shape runs
    any of them, and each answers a read."""
    world = worlds(PROBED)
    with psycopg.connect(world.server, autocommit=True) as admin:
        admin.execute(pgsql.SQL("ALTER DATABASE {} SET search_path = public, pg_catalog").format(
            pgsql.Identifier(world.name)))
    world.run("SELECT to_regclass('duckdb_secrets'), version()")
    assert _ran(world) == 2  # the world is what the case says it is
    adapter, prefix = _attached(shape, world.as_reader)
    assert adapter.execute(f"SELECT id FROM {prefix}tv WHERE vc = 'a'") == [(1,)]
    assert _ran(world) == 0


# An int[] column holding a one-dimensional array in one row and a two-dimensional one in another, as PostgreSQL lets it;
# DuckDB's scanner reads the column as one-dimensional and cannot decode the other.
MIXED = """
CREATE TABLE public.ma (id int, a int[]);
INSERT INTO public.ma VALUES (1, '{1,2}'), (2, '{{7771,7772},{7773,7774}}');
ANALYZE public.ma;
"""


@pytest.mark.parametrize("shape", SHAPES)
def test_a_row_the_filter_excludes_is_still_read_and_one_that_cannot_decode_fails_the_read(worlds, shape):
    """With the filter sent, the row the read's filter excludes stays in PostgreSQL and the read answers; with DuckDB
    filtering the rows itself, the row is read too, and its array fails the read: raised, never an answer, and quoting
    no value of that row. A read that does not name the column answers."""
    world = worlds(MIXED)
    sql = "SELECT id, a FROM {p}ma WHERE id = 1"
    with _pushing(world) as pushing:
        assert pushing.execute(sql.format(p="p.public.")).fetchall() == [(1, [1, 2])]
    adapter, prefix = _attached(shape, world.as_reader)
    with pytest.raises(duckdb.InvalidInputException, match="dimensions") as raised:
        adapter.execute(sql.format(p=prefix))
    assert "777" not in str(raised.value)
    assert adapter.execute(f"SELECT id FROM {prefix}ma WHERE id = 1") == [(1,)]


def test_one_catalog_with_the_roles_code_and_one_without_are_both_sent_no_filter(worlds):
    clean, dirty = worlds(), worlds(RAISING)
    adapter, _ = _attached("federated read-only", clean.as_reader, dirty.as_reader)
    for catalog in ("fa", "fb"):
        _reads_answer_sending_no_filter(adapter, f"{catalog}.public.")


@pytest.mark.parametrize("federated", [False, True], ids=["single", "federated"])
def test_a_locked_configuration_refuses_every_way_of_turning_it_back_on(worlds, federated):
    world = worlds(RAISING)
    _attached("single read-only", world.as_reader)  # installs the scanner where it is not yet, as a connected run does
    adapter, prefix = _attached("federated read-only" if federated else "single read-only", world.as_reader,
                                local_only=True)
    for statement in (f"SET {SETTING} = true", f"SET GLOBAL {SETTING} = true", f"SET SESSION {SETTING} = true",
                      f"RESET {SETTING}", f"PRAGMA {SETTING} = true"):
        with pytest.raises(duckdb.Error, match="locked"):
            adapter.execute(statement)
    _reads_answer_sending_no_filter(adapter, prefix)


@pytest.mark.parametrize("statement", [
    f"SET {SETTING} = true", f"SET GLOBAL {SETTING} = true", f"SET SESSION {SETTING} = true", f"RESET {SETTING}",
    f"PRAGMA {SETTING} = true", f"SELECT 1; SET {SETTING} = true"])
def test_no_statement_the_deciders_approve_turns_it_back_on_where_nothing_is_locked(statement):
    """The configuration is locked only under local-only; elsewhere a statement setting it would reach the database's
    configuration, so neither decider lets one through."""
    from mnemiq.authz.grants import GrantSet
    from mnemiq.sql.decide import decide
    from mnemiq.sql.decide_write import decide_write
    from mnemiq.sql.policy import AccessPolicy
    from mnemiq.sql.verdict import Approved, ApprovedWrite

    grants = {"tv": {"id", "vc"}}
    read = decide(statement, grants, dialect="duckdb", target="duckdb", policy=AccessPolicy(policy_schema=grants))
    write = decide_write(statement, grants, GrantSet(frozenset(grants), writable=frozenset(grants)),
                         policy=AccessPolicy(policy_schema=grants), dialect="duckdb", target="duckdb",
                         writes_enabled=True)
    assert not isinstance(read, Approved) and not isinstance(write, ApprovedWrite), (read, write)


@pytest.mark.parametrize("door", ["single", "federated", "adapter_for"])
def test_a_setting_duckdb_does_not_know_declines_the_live_source_before_any_connection(worlds, monkeypatch, door):
    """A DuckDB release that named the setting otherwise: the name refused and the source declined before any
    connection is tried -- the reader may open none here, so a connection tried first would fail for that instead."""
    from mnemiq.adapters.resolve import SourceUnconfigured, adapter_for

    world = worlds()
    with psycopg.connect(world.server, autocommit=True) as admin:
        admin.execute(pgsql.SQL("ALTER ROLE {} CONNECTION LIMIT 0").format(pgsql.Identifier(world.reader)))
    monkeypatch.setattr(duckdb_module, "FILTER_PUSHDOWN", "pg_no_such_setting", raising=False)
    expected = {"single": _refused(), "federated": UnparseableDSN, "adapter_for": SourceUnconfigured}[door]
    with pytest.raises(expected) as raised:
        if door == "adapter_for":
            adapter_for(SourceSpec(id="w", kind="postgres", target=world.as_reader, catalog="src", schema="public"),
                        statement_timeout_s=30)
        else:
            _attached("federated read-only" if door == "federated" else "single read-only", world.as_reader)
    assert "pg_no_such_setting" in str(raised.value) and "search path" not in str(raised.value)


def test_the_ci_job_with_a_postgresql_server_runs_this_module():
    workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "postgres-keys.yml"
    runs = [line.split() for line in workflow.read_text().splitlines() if line.lstrip().startswith("- run:")]
    assert any(f"tests/{Path(__file__).name}" in run for run in runs), runs

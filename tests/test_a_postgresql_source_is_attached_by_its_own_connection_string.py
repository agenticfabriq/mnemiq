"""A PostgreSQL source is attached without DuckDB's table of secrets.

DuckDB can keep its secrets, the settings it connects by, in a table of a PostgreSQL database it attaches, by default
one named `duckdb_secrets`. mnemiq attaches every PostgreSQL source without one (`SECRET_STORAGE_TABLE ''`, in
`mnemiq.adapters.duckdb.attach_postgres`): it connects to each source by that source's own connection string, and a
table or view of that name is a relation of the source like any other, read when a statement names it and not as
a source is attached. Nor is a secret an operator keeps for DuckDB on the machine mnemiq runs on used: one that adds to
the string stops the start (`test_duckdb_lists_a_postgresql_source_by_where_it_is` has the rest of that rule).

The live cases run on the server MNEMIQ_TEST_PG_KEYS_DSN names, on worlds made as
`test_a_postgresql_statement_is_decided_with_its_own_operators_and_casts` makes them: without it they skip, or fail
where MNEMIQ_TEST_PG_KEYS_REQUIRED is 1 (`tests/pg_server.py`). The rest need no server.
"""

from __future__ import annotations

import re
from pathlib import Path

import duckdb
import psycopg
import pytest
from psycopg import sql as pgsql

import mnemiq.adapters.duckdb as duckdb_module
import mnemiq.adapters.federated as federated_module
from mnemiq.adapters.duckdb import DuckDBAdapter, UnparseableDSN, attach_literal
from mnemiq.adapters.federated import FederatedAdapter
from mnemiq.config import SourceSpec
from tests.pg_server import server_dsn
from tests.test_a_postgresql_statement_is_decided_with_its_own_operators_and_casts import World

NO_TABLE = "SECRET_STORAGE_TABLE ''"
# The secret each ATTACH names, which mnemiq makes for it under a random name (`_Recorded.attached`).
ONE_OF_ITS_OWN = "SECRET <one of its own>"


# ---- the ATTACH each kind of source is sent, without a server -------------------------------------------------------

class _Recorded:
    """A DuckDB connection's stand-in: records each statement, and reads the source's own statement limit as none and
    every setting as an attach needs it."""

    def __init__(self) -> None:
        self.sql: list[str] = []

    def execute(self, sql, *args):
        self.sql.append(sql)
        return self

    def fetchone(self):
        if "duckdb_secrets()" in self.sql[-1]:  # DuckDB keeps no unnamed secret on this machine
            return None
        if duckdb_module.FILTER_PUSHDOWN in self.sql[-1]:
            return (False,)
        return (8,) if "current_setting('threads')" in self.sql[-1] else ("0",)

    def fetchall(self):
        return []

    def cursor(self):
        return self

    def close(self):
        pass

    def attached(self) -> list[str]:
        """The options of each ATTACH sent, in order: what follows the catalog's name, the secret's own replaced."""
        return [re.sub(r"\bSECRET mnemiq_[0-9a-f]{32}\b", ONE_OF_ITS_OWN, sql[sql.rindex(" (TYPE ") + 1:])
                for sql in self.sql if sql.startswith("ATTACH ")]


@pytest.fixture
def recorded(monkeypatch):
    con = _Recorded()
    monkeypatch.setattr(duckdb_module, "_search_path_of", lambda dsn: ("public", None))
    for module in (duckdb_module, federated_module):
        monkeypatch.setattr(module, "connect_duckdb", lambda **kw: con)
        monkeypatch.setattr(module, "load_extension", lambda *a, **kw: None)
        monkeypatch.setattr(module, "lock_configuration", lambda *a, **kw: None)
    return con


@pytest.mark.parametrize("read_only,mode", [(True, ", READ_ONLY"), (False, "")], ids=["read-only", "writable"])
@pytest.mark.parametrize("limit", [None, 30], ids=["no limit", "a limit"])
def test_a_postgresql_source_is_attached_without_a_table_of_secrets(recorded, read_only, mode, limit):
    """Nor when it is attached again, for how long its connections wait for a lock, and with the limit where there is one."""
    DuckDBAdapter.postgres("host=h dbname=d", read_only=read_only, statement_timeout_s=limit)
    assert recorded.attached() == [f"(TYPE POSTGRES{mode}, {NO_TABLE}, {ONE_OF_ITS_OWN})"] * 2


@pytest.mark.parametrize("read_only,mode", [(True, ", READ_ONLY"), (False, "")], ids=["read-only", "writable"])
def test_only_the_postgresql_sources_of_a_federation_are_attached_with_the_option(recorded, read_only, mode):
    FederatedAdapter([SourceSpec(id="lite", kind="sqlite", target="a.db", catalog="lite", schema="main"),
                      SourceSpec(id="one", kind="postgres", target="host=h dbname=one", catalog="one", schema="public"),
                      SourceSpec(id="two", kind="postgres", target="host=h dbname=two", catalog="two", schema="public")],
                     read_only=read_only)
    assert recorded.attached() == [f"(TYPE SQLITE{mode})"] + [
        f"(TYPE POSTGRES{mode}, {NO_TABLE}, {ONE_OF_ITS_OWN})"] * 4  # each twice


@pytest.mark.parametrize("build,options", [(DuckDBAdapter.sqlite, "(TYPE SQLITE, READ_ONLY)"),
                                           (DuckDBAdapter.duckdb, "(TYPE DUCKDB, READ_ONLY)")], ids=["sqlite", "duckdb"])
def test_a_source_of_another_kind_is_attached_as_it_was(recorded, build, options):
    build("a.db")
    assert recorded.attached() == [options]


def test_a_scanner_that_does_not_know_the_option_attaches_no_source(monkeypatch, recorded):
    """The ATTACH fails, its secret is dropped, and it is not tried again without the option."""
    execute = recorded.execute

    def refusing(sql, *args):
        execute(sql)
        if sql.startswith("ATTACH "):
            raise duckdb.BinderException("Unrecognized option for Postgres attach: secret_storage_table")
        return recorded

    monkeypatch.setattr(recorded, "execute", refusing)
    with pytest.raises(duckdb.BinderException, match="Unrecognized option"):
        DuckDBAdapter.postgres("host=h dbname=d", statement_timeout_s=30)
    assert recorded.attached() == [f"(TYPE POSTGRES, READ_ONLY, {NO_TABLE}, {ONE_OF_ITS_OWN})"]
    (attach,) = (sql for sql in recorded.sql if sql.startswith("ATTACH "))
    secret = attach.rsplit(" ", 1)[1].rstrip(")")
    assert recorded.sql[recorded.sql.index(attach) + 1] == f"DROP SECRET IF EXISTS {secret}"


# ---- live ------------------------------------------------------------------------------------------------------------

SHAPES = ["single read-only", "single writable", "federated read-only", "federated writable"]
LIMITS = [None, 30]


@pytest.fixture
def worlds():
    """Each world made: a table `here`, one row of its own, and what the case adds. The server is asked for before the
    case begins, so a case without one skips before it does anything."""
    dsn = server_dsn()
    made: list[World] = []

    def make(row: str, ddl: str = "") -> World:
        made.append(World(dsn, f"CREATE TABLE public.here (name text); INSERT INTO public.here VALUES ('{row}');"
                          + ddl))
        return made[-1]

    yield make
    for world in made:
        world.drop()


@pytest.fixture
def adapters(monkeypatch, tmp_path):
    """Builds adapters whose DuckDB reads the secrets kept on this machine from `tmp_path`, not from the user's own."""
    for module in (duckdb_module, federated_module):
        def connected(*args, connect=module.connect_duckdb, **kw):
            return _own_secrets_in(connect(*args, **kw), tmp_path)
        monkeypatch.setattr(module, "connect_duckdb", connected)
    opened: list = []

    def build(shape: str, limit: float | None, *worlds: World):
        """The adapter `shape` names over `worlds`' readers, a federation's catalogs `fa` and `fb`."""
        read_only = shape.endswith("read-only")
        if shape.startswith("single"):
            opened.append(DuckDBAdapter.postgres(worlds[0].as_reader, read_only=read_only, statement_timeout_s=limit))
        else:
            opened.append(FederatedAdapter(
                [SourceSpec(id=c, kind="postgres", target=w.as_reader, catalog=c, schema="public")
                 for c, w in zip(("fa", "fb"), worlds, strict=True)], read_only=read_only, statement_timeout_s=limit))
        return opened[-1]

    yield build
    for adapter in opened:
        adapter.close()


def _connected_as(adapter, catalog: str) -> str:
    """The application name the connection to `catalog` has, which none of these sources' connection strings gives."""
    return adapter._con.cursor().execute(
        f"SELECT * FROM postgres_query('{catalog}', $$SELECT pg_catalog.current_setting('application_name')$$)"
    ).fetchone()[0]


def _own_secrets_in(con, directory: Path):
    """`con`, the secrets DuckDB keeps on this machine read from `directory` and written there, not in the user's own."""
    con.execute(f"SET secret_directory = {attach_literal(str(directory))}")
    return con


def _secrets_listed(adapter) -> list:
    """The secrets the adapter's own DuckDB knows, those it would look up in an attached source among them."""
    return adapter._con.cursor().execute("SELECT name, storage FROM duckdb_secrets()").fetchall()


def _keep_a_secret(world: World, directory: Path, *, application_name: str) -> None:
    """Have DuckDB itself keep a secret for its PostgreSQL connections in `world`'s table `duckdb_secrets`, and check
    that DuckDB lists it there."""
    with _own_secrets_in(duckdb.connect(), directory) as con:
        duckdb_module.load_extension(con, "postgres", local_only=False)
        con.execute(f"ATTACH {attach_literal(world.as_maker)} AS p "
                    "(TYPE POSTGRES, SECRET_STORAGE_TABLE 'public.duckdb_secrets')")
        con.execute(f"CREATE SECRET IN postgres_p (TYPE postgres, application_name '{application_name}')")
    with psycopg.connect(world.as_maker, autocommit=True) as con:
        con.execute(pgsql.SQL("GRANT SELECT ON public.duckdb_secrets TO {}").format(pgsql.Identifier(world.reader)))
    with _own_secrets_in(duckdb.connect(), directory) as con:
        duckdb_module.load_extension(con, "postgres", local_only=False)
        con.execute(f"ATTACH {attach_literal(world.as_reader)} AS p (TYPE POSTGRES, READ_ONLY)")
        assert con.execute("SELECT type, storage FROM duckdb_secrets()").fetchall() == [("postgres", "postgres_p")]


@pytest.mark.parametrize("limit", LIMITS)
@pytest.mark.parametrize("read_only", ["read-only", "writable"])
def test_each_source_of_a_federation_is_connected_to_by_its_own_string(worlds, adapters, tmp_path, read_only, limit):
    first, second = worlds("the first"), worlds("the second")
    _keep_a_secret(first, tmp_path, application_name="kept in a table")
    adapter = adapters(f"federated {read_only}", limit, first, second)
    assert adapter.execute("SELECT a.name, b.name FROM fa.public.here a, fb.public.here b") == [
        ("the first", "the second")]
    assert [_connected_as(adapter, catalog) for catalog in ("fa", "fb")] == ["", ""]
    # The table is the source's, read as any other of its tables.
    assert adapter.execute("SELECT secret_type FROM fa.public.duckdb_secrets") == [("postgres",)]


@pytest.mark.parametrize("limit", LIMITS)
@pytest.mark.parametrize("shape", [shape for shape in SHAPES if shape.startswith("single")])
def test_a_secret_kept_in_a_source_is_none_of_the_adapters(worlds, adapters, tmp_path, shape, limit):
    """DuckDB's own ATTACH of the same source lists it (`_keep_a_secret`)."""
    first = worlds("the first")
    _keep_a_secret(first, tmp_path, application_name="kept in a table")
    adapter = adapters(shape, limit, first)
    assert adapter.execute("SELECT name FROM here") == [("the first",)]
    assert _secrets_listed(adapter) == []


# A view of the name DuckDB would look for that cannot be read: any read of it raises.
UNREADABLE = """
CREATE FUNCTION public.unreadable() RETURNS text LANGUAGE plpgsql AS $$ BEGIN RAISE EXCEPTION 'the view was read'; END $$;
CREATE VIEW public.duckdb_secrets AS SELECT public.unreadable() AS serialized_secret, public.unreadable() AS secret_name;
"""


@pytest.mark.parametrize("limit", LIMITS)
@pytest.mark.parametrize("shape", SHAPES)
def test_attaching_reads_no_view_of_the_name_duckdb_would_look_for(worlds, adapters, shape, limit):
    first = worlds("the first", UNREADABLE)
    with pytest.raises(psycopg.errors.RaiseException, match="the view was read"):
        first.run("SELECT serialized_secret FROM duckdb_secrets")  # the world is what the case says it is
    adapter = adapters(shape, limit, first, *([worlds("the second")] if shape.startswith("federated") else []))
    prefix = "" if shape.startswith("single") else "fa.public."
    assert adapter.execute(f"SELECT name FROM {prefix}here") == [("the first",)]
    assert _secrets_listed(adapter) == []  # nor is it read later, when DuckDB is asked for its secrets


@pytest.mark.parametrize("shape", SHAPES)
def test_a_table_of_that_name_with_columns_of_its_own_is_read_as_any_other(worlds, adapters, shape):
    first = worlds("the first", "CREATE TABLE public.duckdb_secrets (id int, name text); "
                                "INSERT INTO public.duckdb_secrets VALUES (1, 'a row');")
    adapter = adapters(shape, 30, first, *([worlds("the second")] if shape.startswith("federated") else []))
    prefix = "" if shape.startswith("single") else "fa.public."
    assert adapter.execute(f"SELECT id, name FROM {prefix}duckdb_secrets") == [(1, "a row")]
    assert _secrets_listed(adapter) == []


@pytest.mark.parametrize("shape", SHAPES)
def test_a_secret_kept_for_duckdb_on_this_machine_that_adds_to_the_string_stops_the_start(worlds, adapters, tmp_path,
                                                                                          shape):
    """DuckDB's own persistent secret, in its directory of them, would give a PostgreSQL connection a setting the
    source's string leaves out: mnemiq uses none, and says which setting that is."""
    with _own_secrets_in(duckdb.connect(), tmp_path) as con:
        duckdb_module.load_extension(con, "postgres", local_only=False)
        con.execute("CREATE PERSISTENT SECRET (TYPE postgres, application_name 'kept on this machine')")
    made = [worlds("the first"), *([] if shape.startswith("single") else [worlds("the second")])]
    with pytest.raises(UnparseableDSN, match=r"\(application_name\)"):
        adapters(shape, 30, *made)


def test_the_ci_job_with_a_postgresql_server_runs_this_module():
    workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "postgres-keys.yml"
    runs = [line.split() for line in workflow.read_text().splitlines() if line.lstrip().startswith("- run:")]
    assert any(f"tests/{Path(__file__).name}" in run for run in runs), runs

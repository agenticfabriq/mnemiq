"""A PostgreSQL attachment's connections search pg_catalog first, and enrichment's counts name pg_catalog.

Every connection DuckDB's PostgreSQL attachment opens searches `pg_catalog` first, then its own temporary schema, the
rest of its search path kept, whatever path the database, the role or the connection's options set
(`search_path_pinned`), so a function or operator that `pg_catalog` and another schema both define for the same argument
types, and a type both define, a temporary one included, resolves to `pg_catalog`'s. A connection service keeps its own
options, the pin after them. And every count enrichment sends a PostgreSQL source names `pg_catalog.count`, which an
exact match of the argument types elsewhere on the path would otherwise take, whatever the path's order.

The live cases run on the server MNEMIQ_TEST_PG_KEYS_DSN names, on worlds made as
`test_a_postgresql_statement_is_decided_with_its_own_operators_and_casts` makes them: without it they skip, or fail
where MNEMIQ_TEST_PG_KEYS_REQUIRED is 1 (`tests/pg_server.py`). The rest need no server.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import psycopg
import pytest
from psycopg import sql as pgsql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

import mnemiq.adapters.duckdb as duckdb_module
from mnemiq.adapters.duckdb import DuckDBAdapter, UnparseableDSN, UnpinnedSearchPath, search_path_pinned
from mnemiq.catalog import ColumnInfo, TableInfo
from mnemiq.enrichment.grounding import _is_functional
from mnemiq.enrichment.joins import infer_relationships
from mnemiq.enrichment.profiling import profile_column, profile_table, source_count
from tests.pg_server import server_dsn
from tests.test_a_postgresql_statement_is_decided_with_its_own_operators_and_casts import World

PASSWORD = "pw-never-quoted-4711"


# ---- the pin, read without a server ----------------------------------------------------------------------------------

def _probe(setting: str, options: str | None = None):
    """`_search_path_of` answering as a connection whose path is `setting` and to which libpq applied `options`."""
    return lambda dsn: (setting, options)


def _unreachable(dsn):
    raise psycopg.OperationalError("connection refused")


@pytest.fixture(autouse=True)
def _no_libpq_environment(monkeypatch):
    for name in ("PGOPTIONS", "PGSERVICE", "PGSERVICEFILE"):
        monkeypatch.delenv(name, raising=False)


def _options(dsn: str) -> str:
    return conninfo_to_dict(dsn).get("options") or ""


def test_a_dsn_gains_the_path_it_had_with_pg_catalog_first(monkeypatch):
    monkeypatch.setattr(duckdb_module, "_search_path_of", _probe('"$user", public'))
    assert _options(search_path_pinned("host=h dbname=d")) == (
        '-c search_path=pg_catalog,\\ pg_temp,\\ "$user",\\ public')


def test_the_dsns_own_options_are_kept_and_the_pin_comes_after_them(monkeypatch):
    """Last, so that a path in the operator's own options does not undo it; the path they set is the one kept."""
    monkeypatch.setattr(duckdb_module, "_search_path_of", _probe("from_dsn"))
    dsn = search_path_pinned("host=h options='-c search_path=from_dsn -c app.tenant_id=42'")
    assert _options(dsn) == (
        "-c search_path=from_dsn -c app.tenant_id=42 -c search_path=pg_catalog,\\ pg_temp,\\ from_dsn")


def test_pgoptions_are_carried_where_the_dsn_has_no_options(monkeypatch):
    monkeypatch.setattr(duckdb_module, "_search_path_of", _probe("public"))
    monkeypatch.setenv("PGOPTIONS", "-c app.tenant_id=7")
    assert _options(search_path_pinned("host=h")) == "-c app.tenant_id=7 -c search_path=pg_catalog,\\ pg_temp,\\ public"


def test_an_explicitly_empty_options_keeps_pgoptions_out(monkeypatch):
    monkeypatch.setattr(duckdb_module, "_search_path_of", _probe("public"))
    monkeypatch.setenv("PGOPTIONS", "-c app.tenant_id=7")
    assert _options(search_path_pinned("host=h options=''")) == "-c search_path=pg_catalog,\\ pg_temp,\\ public"


@pytest.mark.parametrize("probe", [_probe('""'), _probe("")], ids=["empty", "blank"])
def test_an_empty_path_is_pg_catalog_alone(monkeypatch, caplog, probe):
    monkeypatch.setattr(duckdb_module, "_search_path_of", probe)
    with caplog.at_level(logging.WARNING, logger="mnemiq.adapters.duckdb"):
        assert _options(search_path_pinned(f"host=h password={PASSWORD}")) == "-c search_path=pg_catalog,\\ pg_temp"
    assert not caplog.records


def test_a_path_that_cannot_be_read_is_refused_quoting_none_of_it(monkeypatch):
    """Pinned without it, the connections would search pg_catalog and their temporary schema alone, the schemas the
    path names dropped: the source is not attached."""
    monkeypatch.setattr(duckdb_module, "_search_path_of", _unreachable)
    with pytest.raises(UnpinnedSearchPath) as raised:
        search_path_pinned(f"host=h password={PASSWORD}")
    assert PASSWORD not in str(raised.value) and "search path" in str(raised.value)
    assert "the Postgres source at <connection string withheld: host=h> gets" in str(raised.value)
    # A login refused and a source that does not answer fail alike here: the words claim neither alone.
    assert "refusing it or not answering it" in str(raised.value)
    assert raised.value.__cause__ is None and raised.value.__context__ is None


def test_a_schema_name_postgresql_would_split_is_one_argument(monkeypatch):
    """PostgreSQL splits a startup option at any whitespace a backslash does not escape, and reads `\\\\` as one
    backslash."""
    monkeypatch.setattr(duckdb_module, "_search_path_of", _probe('"odd schema", "a\\b", "t\tab", "n\nl\r\v\f"'))
    assert _options(search_path_pinned("host=h")) == (
        '-c search_path=pg_catalog,\\ pg_temp,\\ "odd\\ schema",\\ "a\\\\b",\\ "t\\\tab",\\ "n\\\nl\\\r\\\v\\\f"')


@pytest.mark.parametrize("dsn,env", [("service=prod", None), ("host=h", "prod")])
@pytest.mark.parametrize("options,expected", [
    ("-c app.tenant_id=42", "-c app.tenant_id=42 -c search_path=pg_catalog,\\ pg_temp,\\ public"),
    ("-c search_path=from_service -c app.tenant_id=7",
     "-c search_path=from_service -c app.tenant_id=7 -c search_path=pg_catalog,\\ pg_temp,\\ public"),
    (None, "-c search_path=pg_catalog,\\ pg_temp,\\ public"),
], ids=["own-options", "own-path", "no-options"])
def test_a_service_keeps_the_options_libpq_applied_for_it_and_the_pin_follows(monkeypatch, dsn, env, options,
                                                                               expected):
    """The DSN's options replace the service's, so the ones libpq applied for the service, read on the probe's
    connection, are carried verbatim, then the pin."""
    if env:
        monkeypatch.setenv("PGSERVICE", env)
    monkeypatch.setattr(duckdb_module, "_search_path_of", _probe("public", options))
    pinned = search_path_pinned(dsn)
    assert _options(pinned) == expected
    assert {k: v for k, v in conninfo_to_dict(pinned).items() if k != "options"} == conninfo_to_dict(dsn)


def test_a_service_its_file_does_not_define_is_refused_as_not_defined(monkeypatch):
    def undefined(dsn):
        raise psycopg.OperationalError('connection is bad: definition of service "prod" not found')

    monkeypatch.setattr(duckdb_module, "_search_path_of", undefined)
    with pytest.raises(UnpinnedSearchPath, match="does not define") as raised:
        search_path_pinned(f"service=prod password={PASSWORD}")
    assert PASSWORD not in str(raised.value) and "did not answer" not in str(raised.value)


def test_a_service_whose_options_cannot_be_read_is_refused_quoting_none_of_it(monkeypatch):
    """Options of ours alone would replace the service's: a source that answers no connection is not attached."""
    monkeypatch.setattr(duckdb_module, "_search_path_of", _unreachable)
    with pytest.raises(UnpinnedSearchPath) as raised:
        search_path_pinned(f"service=prod password={PASSWORD}")
    assert PASSWORD not in str(raised.value) and "service" in str(raised.value)
    assert "refusing it or not answering it" in str(raised.value)
    assert raised.value.__cause__ is None and raised.value.__context__ is None


def test_a_service_dsn_with_options_of_its_own_is_pinned_as_any_dsn(monkeypatch):
    monkeypatch.setattr(duckdb_module, "_search_path_of", _probe("public"))
    assert _options(search_path_pinned("service=prod options='-c role=r'")) == (
        "-c role=r -c search_path=pg_catalog,\\ pg_temp,\\ public")


@pytest.mark.parametrize("dsn", [f"host=h servicefile=/etc/x.conf password={PASSWORD}",
                                 f"postgresql://u:{PASSWORD}@h/d?servicefile=/etc/x.conf"])
def test_a_service_file_dsn_is_refused_quoting_none_of_it(monkeypatch, dsn):
    monkeypatch.setattr(duckdb_module, "_search_path_of", _probe("public"))
    with pytest.raises(UnpinnedSearchPath) as raised:
        search_path_pinned(dsn)
    assert PASSWORD not in str(raised.value) and isinstance(raised.value, UnparseableDSN)


class _RecordingCon:
    """Records what an adapter executes instead of connecting; the source's own statement limit reads as none."""

    def __init__(self) -> None:
        self.sql: list[str] = []
        self.secrets: dict[str, dict] = {}

    def execute(self, sql, *args):
        self.sql.append(sql)
        if made := re.match(r"CREATE TEMPORARY SECRET (\w+) ", sql):
            self.secrets[made.group(1)] = args[0]
        return self

    def fetchone(self):
        if "duckdb_secrets()" in self.sql[-1]:  # DuckDB keeps no unnamed secret on this machine
            return None
        if "pg_experimental_filter_pushdown" in self.sql[-1]:  # read back as DuckDB answers once it is off
            return (False,)
        if "current_setting('threads')" in self.sql[-1]:
            return (8,)
        if "current_database()" in self.sql[-1]:
            return ("memory", "main")
        return ("0",)

    def cursor(self):
        return self

    def close(self):
        pass


def _attached(monkeypatch, build) -> list[str]:
    """The DSN of each ATTACH an adapter issues, read back from its literal and the secret it names."""
    con = _RecordingCon()
    monkeypatch.setattr(duckdb_module, "_search_path_of", _probe("from_dsn"))
    monkeypatch.setattr(duckdb_module, "connect_duckdb", lambda **kw: con)
    monkeypatch.setattr(duckdb_module, "load_extension", lambda *a, **kw: None)
    monkeypatch.setattr(duckdb_module, "lock_configuration", lambda *a, **kw: None)
    import mnemiq.adapters.federated as federated

    monkeypatch.setattr(federated, "connect_duckdb", lambda **kw: con, raising=False)
    monkeypatch.setattr(federated, "load_extension", lambda *a, **kw: None, raising=False)
    monkeypatch.setattr(federated, "lock_configuration", lambda *a, **kw: None, raising=False)
    build()
    attached = [re.match(r"ATTACH '((?:[^']|'')*)'.*, SECRET (\w+)\)$", sql) for sql in con.sql
                if sql.startswith("ATTACH '")]
    return [make_conninfo(attach.group(1).replace("''", "'"), **con.secrets[attach.group(2)]) for attach in attached]


def test_every_attach_of_a_postgres_source_carries_the_pin_last(monkeypatch):
    """The join: the first ATTACH, and the one bounded at the statement limit after it, each search pg_catalog first;
    after the pin only the wait for a lock, which sets no path."""
    dsns = _attached(monkeypatch, lambda: DuckDBAdapter.postgres("host=h dbname=d options='-c search_path=from_dsn'",
                                                                 statement_timeout_s=30))
    assert len(dsns) == 2, dsns
    for dsn in dsns:
        assert _options(dsn).removesuffix(" -c lock_timeout=500").endswith(
            "-c search_path=pg_catalog,\\ pg_temp,\\ from_dsn"), dsn


def test_every_postgres_catalog_of_a_federation_carries_the_pin(monkeypatch, tmp_path):
    from mnemiq.adapters.federated import FederatedAdapter
    from mnemiq.config import SourceSpec

    specs = [SourceSpec(id=name, kind="postgres", target=f"host=h dbname={name}", catalog=name, schema="public")
             for name in ("a", "b")]
    dsns = _attached(monkeypatch, lambda: FederatedAdapter(specs, statement_timeout_s=30))
    assert {conninfo_to_dict(dsn)["dbname"] for dsn in dsns} == {"a", "b"}
    assert all(_options(dsn).removesuffix(" -c lock_timeout=500").endswith(
        "-c search_path=pg_catalog,\\ pg_temp,\\ from_dsn") for dsn in dsns), dsns


@pytest.mark.parametrize("statement_timeout_s", [None, 30], ids=["unbounded", "bounded"])
def test_a_source_whose_path_cannot_be_read_is_never_attached(monkeypatch, statement_timeout_s):
    """The join: a probe that fails stops the attach on every door, and no ATTACH is issued with the pin alone."""
    from mnemiq.adapters.federated import FederatedAdapter
    from mnemiq.adapters.resolve import SourceUnconfigured, adapter_for
    from mnemiq.config import SourceSpec

    spec = SourceSpec(id="claims", kind="postgres", target=f"host=h password={PASSWORD}", catalog="src",
                      schema="public")
    raised = []

    def unreachable_then(build):
        def attach():
            monkeypatch.setattr(duckdb_module, "_search_path_of", _unreachable)
            raised.append(pytest.raises((UnparseableDSN, SourceUnconfigured), build))
        return attach

    dsns = _attached(monkeypatch, unreachable_then(lambda: DuckDBAdapter.postgres(
        spec.target, statement_timeout_s=statement_timeout_s)))
    dsns += _attached(monkeypatch, unreachable_then(lambda: adapter_for(spec, statement_timeout_s=statement_timeout_s)))
    dsns += _attached(monkeypatch, unreachable_then(lambda: FederatedAdapter([spec, SourceSpec(
        id="b", kind="postgres", target="host=h dbname=b", catalog="b", schema="public")],
        statement_timeout_s=statement_timeout_s)))
    assert dsns == [] and len(raised) == 3
    assert all("search path" in str(each.value) and PASSWORD not in str(each.value) for each in raised), raised


def test_a_dsn_that_cannot_be_pinned_is_a_configuration_error_and_is_never_attached(monkeypatch):
    from mnemiq.adapters.resolve import SourceUnconfigured, adapter_for
    from mnemiq.config import SourceSpec

    spec = SourceSpec(id="claims", kind="postgres", target=f"host=h servicefile=/x password={PASSWORD}",
                      catalog="src", schema="public")
    raised = []
    dsns = _attached(monkeypatch, lambda: raised.append(pytest.raises(SourceUnconfigured, adapter_for, spec)))
    assert dsns == [] and "source 'claims'" in str(raised[0].value) and PASSWORD not in str(raised[0].value)


# ---- enrichment's counts, read without a server ----------------------------------------------------------------------

class _Recording:
    """A source of `dialect` recording each statement: every count 5, so a key is a key; no orphan, no fan-out; and no
    rows where values are asked for."""

    def __init__(self, dialect: str) -> None:
        self.dialect, self.sql = dialect, []

    def execute(self, sql: str) -> list[tuple]:
        self.sql.append(sql)
        if sql.startswith('SELECT "'):  # values: the top values, a functional dependency
            return []
        if " c WHERE " in sql or "FROM (SELECT d.v" in sql:  # orphans, fan-out
            return [(0,)]
        return [(5,) * sql.count("count(")]


def _enrichment_statements(dialect: str) -> list[str]:
    source = _Recording(dialect)
    claim = TableInfo("claim", [ColumnInfo("claim_id", "integer"), ColumnInfo("status", "text")])
    payment = TableInfo("payment", [ColumnInfo("payment_id", "integer"), ColumnInfo("claim_id", "integer")])
    profile_table(source, claim)
    profile_column(source, "claim", "status", k=3)
    _is_functional(source, "claim", "status", "claim_id")
    infer_relationships(source, [claim, payment])
    return source.sql


def test_every_count_enrichment_sends_postgresql_names_pg_catalog():
    statements = _enrichment_statements("postgres")
    assert source_count(_Recording("postgres")) == "pg_catalog.count"
    assert any('FROM "payment" c' in sql for sql in statements), statements  # the relationship's own checks ran
    assert all(re.search(r"(?<![\w.])count\(", sql) is None for sql in statements), statements
    assert sum(sql.count("pg_catalog.count(") for sql in statements) >= 10, statements


@pytest.mark.parametrize("dialect", ["duckdb", "oracle", "sqlite"])
def test_counts_on_any_other_source_are_as_they_were(dialect):
    assert all("pg_catalog" not in sql for sql in _enrichment_statements(dialect))


# ---- on a server -----------------------------------------------------------------------------------------------------

# Operators in `public` matching pg_catalog's `= (oid, oid)` and `= (integer, integer)`: each records in `ran` that it
# ran, answering as pg_catalog's does, or raises, so a case sees which one a statement resolved to.
TABLES = """
CREATE TABLE public.ran (v text);
GRANT INSERT ON public.ran TO PUBLIC;
CREATE VIEW v AS SELECT id, name FROM t;
CREATE TABLE public.orders (id int, amount int);
"""
RECORDING = TABLES + """
CREATE FUNCTION public.eq_oid(oid, oid) RETURNS boolean LANGUAGE plpgsql AS $$
BEGIN
  BEGIN INSERT INTO public.ran VALUES ('eq_oid'); EXCEPTION WHEN OTHERS THEN NULL; END;
  RETURN $1 OPERATOR(pg_catalog.=) $2;
END $$;
CREATE OPERATOR public.= (LEFTARG = oid, RIGHTARG = oid, FUNCTION = public.eq_oid);
CREATE FUNCTION public.eq_int(integer, integer) RETURNS boolean LANGUAGE plpgsql AS $$
BEGIN
  BEGIN INSERT INTO public.ran VALUES ('eq_int'); EXCEPTION WHEN OTHERS THEN NULL; END;
  RETURN $1 OPERATOR(pg_catalog.=) $2;
END $$;
CREATE OPERATOR public.= (LEFTARG = integer, RIGHTARG = integer, FUNCTION = public.eq_int);
"""
RAISING = TABLES + """
CREATE FUNCTION public.eq_oid(oid, oid) RETURNS boolean LANGUAGE plpgsql
  AS $$ BEGIN RAISE EXCEPTION 'public.= ran'; END $$;
CREATE OPERATOR public.= (LEFTARG = oid, RIGHTARG = oid, FUNCTION = public.eq_oid);
CREATE FUNCTION public.eq_int(integer, integer) RETURNS boolean LANGUAGE plpgsql
  AS $$ BEGIN RAISE EXCEPTION 'public.= ran'; END $$;
CREATE OPERATOR public.= (LEFTARG = integer, RIGHTARG = integer, FUNCTION = public.eq_int);
"""
# The schema the writes are configured for, and two whose names hold whitespace, all on the database's path.
SCHEMAS = """
CREATE SCHEMA sales;
CREATE TABLE sales.orders (id int PRIMARY KEY, amount int);
INSERT INTO sales.orders VALUES (1, 10), (2, 20);
CREATE SCHEMA "odd schema";
CREATE SCHEMA "tab\tschema";
"""
# The database's own search path, pg_catalog named last, two schema names holding whitespace on it.
DATABASE_PATH = '"odd schema", "tab\tschema", public, pg_catalog'


def _superuser(world: World) -> psycopg.Connection:
    """The superuser's session on the world, searching pg_catalog alone whatever path the database sets."""
    con = psycopg.connect(world.dsn, autocommit=True)
    con.execute("SET search_path = pg_catalog")
    return con


def _ran(world: World) -> int:
    """How often the operators in `public` ran since the last look."""
    with _superuser(world) as con:
        (n,) = con.execute("SELECT count(*) FROM public.ran").fetchone()
        con.execute("TRUNCATE public.ran")
    return n


def _attachment(world: World, schema: str, read_only: bool) -> DuckDBAdapter:
    return DuckDBAdapter(attach_target=world.as_reader, attach_type="POSTGRES", extension="postgres", catalog="src",
                         table_schema=schema, fk_via_postgres=True, read_only=read_only, statement_timeout_s=30)


@pytest.fixture
def path_world(request):
    """A world whose database sets `DATABASE_PATH`, the reader free to write `sales.orders`."""
    world = World(server_dsn(), request.param, SCHEMAS)
    try:
        with _superuser(world) as con:
            con.execute(pgsql.SQL("ALTER DATABASE {} SET search_path = " + DATABASE_PATH).format(
                pgsql.Identifier(world.name)))
            con.execute(pgsql.SQL("GRANT USAGE ON SCHEMA sales TO {}").format(pgsql.Identifier(world.reader)))
            con.execute(pgsql.SQL("GRANT SELECT, INSERT, UPDATE, DELETE ON sales.orders TO {}").format(
                pgsql.Identifier(world.reader)))
        world.recording = request.param is RECORDING
        yield world
    finally:
        world.drop()


@pytest.mark.parametrize("path_world", [RECORDING, RAISING], ids=["recording", "raising"], indirect=True)
def test_an_attachment_searches_pg_catalog_first_whatever_path_the_database_sets(path_world):
    world = path_world
    # A connection taking the database's path resolves `=` to public's: the world is what the case says it is.
    if world.recording:
        world.run("SELECT 1 FROM pg_catalog.pg_class WHERE oid = 1259::oid")
        assert _ran(world) > 0
    else:
        with pytest.raises(psycopg.errors.RaiseException, match="public.= ran"):
            world.run("SELECT 1 FROM pg_catalog.pg_class WHERE oid = 1259::oid")
    with _superuser(world) as con:  # the body as the database's path shows it, pg_catalog put first
        con.execute(f"SET search_path = pg_catalog, {DATABASE_PATH}")
        (body,) = con.execute("SELECT pg_catalog.pg_get_viewdef('public.v'::regclass, true)").fetchone()

    reader = _attachment(world, "public", read_only=True)
    assert {"t", "v"} <= set(reader.introspect())
    assert ("t", "id", "INTEGER") in reader.list_columns()
    assert reader.view_definitions() == [("v", body, "postgres")]
    assert reader.foreign_keys() == []
    assert reader.execute("SELECT id, name FROM t WHERE id = 1") == [(1, "a")]

    writer = _attachment(world, "sales", read_only=False)
    writer.execute("INSERT INTO orders VALUES (3, 30)")
    writer.execute("UPDATE orders SET amount = amount + 1 WHERE id = 1")
    writer.execute("DELETE FROM orders WHERE id = 2")
    with _superuser(world) as con:
        assert con.execute("SELECT id, amount FROM sales.orders ORDER BY id").fetchall() == [(1, 11), (3, 30)]
        assert con.execute("SELECT count(*) FROM public.orders").fetchone() == (0,)
    if world.recording:
        assert _ran(world) == 0
    # The database's path, every schema of it kept, those whose names hold whitespace included, pg_catalog first.
    assert _asked(reader, "SELECT * FROM postgres_query('src', 'SELECT pg_catalog.current_setting(''search_path'')')"
                  ) == [(f"pg_catalog, pg_temp, {DATABASE_PATH}",)]


def _asked(adapter, sql: str) -> list[tuple]:
    """The source asked as mnemiq asks it, on a connection of its own: no caller's statement may send it a query."""
    return adapter._con.cursor().execute(sql).fetchall()


def test_a_temporary_type_named_like_pg_catalogs_takes_no_name_on_a_pinned_connection():
    """PostgreSQL searches a connection's temporary schema before pg_catalog for a type or a table, unless the path
    names it later: a temporary type named `text` took `CAST('a' AS text)` on a connection searching `pg_catalog,
    public`. Named right after pg_catalog, it takes nothing pg_catalog names."""
    world = World(server_dsn())
    try:
        resolved = ("SELECT CAST(pg_catalog.pg_typeof(CAST('a' AS text)) AS pg_catalog.oid), "
                    "CAST(CAST('text' AS pg_catalog.regtype) AS pg_catalog.oid)")
        with psycopg.connect(world.as_reader, autocommit=True) as con:  # the world is what the case says it is
            con.execute("SET search_path = pg_catalog, public")
            con.execute("CREATE TYPE pg_temp.text AS ENUM ('a')")
            assert 25 not in con.execute(resolved).fetchone()
        with psycopg.connect(search_path_pinned(world.as_reader), autocommit=True) as con:
            con.execute("CREATE TYPE pg_temp.text AS ENUM ('a')")
            assert con.execute(resolved).fetchone() == (25, 25)
            (path,) = con.execute("SELECT pg_catalog.current_setting('search_path')").fetchone()
            assert path == 'pg_catalog, pg_temp, "$user", public'
    finally:
        world.drop()


_SESSION = ("SELECT * FROM postgres_query('src', 'SELECT pg_catalog.current_setting(''search_path'') AS sp, "
            "pg_catalog.current_setting(''app.tenant_id'', true) AS t, "
            "pg_catalog.current_setting(''statement_timeout'') AS st')")


@pytest.mark.parametrize("path_world", [RECORDING], ids=["recording"], indirect=True)
@pytest.mark.parametrize("options,path,tenant", [
    (None, DATABASE_PATH, None),
    ("-c app.tenant_id=42", DATABASE_PATH, "42"),
    ("-c search_path=public -c app.tenant_id=7", "public", "7"),
], ids=["no-options", "own-options", "own-path"])
def test_a_service_keeps_its_own_options_and_searches_pg_catalog_first(path_world, tmp_path, monkeypatch, options,
                                                                       path, tenant):
    """Through libpq's own service file: the service's options in effect, its path after pg_catalog, and the statement
    limit bounded as for any DSN with options."""
    world = path_world
    params = conninfo_to_dict(world.as_reader)
    params.pop("options", None)
    lines = ["[live]", *(f"{k}={v}" for k, v in params.items()), *([f"options={options}"] if options else [])]
    (tmp_path / "pg_service.conf").write_text("\n".join(lines) + "\n")
    monkeypatch.setenv("PGSERVICEFILE", str(tmp_path / "pg_service.conf"))
    adapter = DuckDBAdapter.postgres("service=live", statement_timeout_s=30)
    assert _asked(adapter, _SESSION) == [(f"pg_catalog, pg_temp, {path}", tenant, "30s")]
    assert ("t", "id", "INTEGER") in adapter.list_columns()
    assert adapter.execute("SELECT id FROM t WHERE id = 1") == [(1,)]
    assert _ran(world) == 0


def test_a_service_its_file_does_not_define_is_declined_as_not_defined(tmp_path, monkeypatch):
    (tmp_path / "pg_service.conf").write_text("[other]\nhost=127.0.0.1\n")
    monkeypatch.setenv("PGSERVICEFILE", str(tmp_path / "pg_service.conf"))
    server_dsn()  # a live case: the probe connects through libpq
    with pytest.raises(UnpinnedSearchPath, match="does not define"):
        DuckDBAdapter.postgres("service=missing")


# An aggregate in `public` taking `count(text)`, an exact match that pg_catalog's `count("any")` is not.
AGGREGATE = """
CREATE TABLE public.ran (v text);
GRANT INSERT ON public.ran TO PUBLIC;
CREATE FUNCTION public.count_step(bigint, text) RETURNS bigint LANGUAGE plpgsql AS $$
BEGIN
  BEGIN INSERT INTO public.ran VALUES ('count'); EXCEPTION WHEN OTHERS THEN NULL; END;
  RETURN $1 + CASE WHEN $2 IS NULL THEN 0 ELSE 1 END;
END $$;
CREATE AGGREGATE public.count(text) (SFUNC = public.count_step, STYPE = bigint, INITCOND = '0');
"""


def test_enrichment_counts_on_postgresql_run_pg_catalogs_count():
    world = World(server_dsn(), AGGREGATE)
    try:
        assert world.run("SELECT count(name) FROM t") == [(1,)] and _ran(world) == 1  # resolves to public's
        table = TableInfo("t", [ColumnInfo("id", "integer"), ColumnInfo("name", "text")])
        for adapter in (world.superset(), DuckDBAdapter.postgres(world.as_reader, schema="src")):
            stats = {s.column: (s.row_count, s.distinct_count, s.null_count) for s in profile_table(adapter, table)}
            assert stats == {"id": (1, 1, 0), "name": (1, 1, 0)}
            assert profile_column(adapter, "t", "name", k=0).distinct_count == 1
            assert _is_functional(adapter, "t", "id", "name")
            assert _ran(world) == 0, type(adapter).__name__
    finally:
        world.drop()


def test_the_ci_job_with_a_postgresql_server_runs_this_module():
    workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "postgres-keys.yml"
    runs = [line.split() for line in workflow.read_text().splitlines() if line.lstrip().startswith("- run:")]
    assert any(f"tests/{Path(__file__).name}" in run for run in runs), runs

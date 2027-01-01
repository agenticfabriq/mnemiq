"""Codex's reviews of #134 and #140 (M152): the statement-timeout bound never drops a setting the
connection's startup applied.

The bound becomes the connection's `options`, and libpq lets that REPLACE the options a connection
service supplies -- measured on a throwaway Postgres 16, a service setting `-c
search_path=from_service` connected with `"$user", public` once bounded (#134's review). #140 then
rebuilt a service's options from the server's account of them (`pg_settings`, source 'client', plus
`current_setting('role')`), and that account is incomplete: `pg_settings` hides every custom
setting -- `-c app.tenant_id=42` was in effect and not listed, measured -- so a bounded service
lost the value a row policy may read (#140's review). There is no complete account to be had from
the server, and the service file may sit in libpq's compiled-in directory, so `bounded_dsn` leaves a service
without options in its DSN unbounded, with a warning. A DSN's own options and PGOPTIONS are known exactly and carried
verbatim; and an attachment now gives a service's DSN the options libpq itself applied for the service, read on a
connection of its own (`search_path_pinned`), so the bound reaches it as any DSN's.

The federated adapter had no translation of the server's cancellation, so a source's timeout
reached the model as "The source rejected this query" rather than the runner's timed-out guidance.
"""

from __future__ import annotations

import logging
import os

import pytest

from mnemiq.adapters.duckdb import bounded_dsn


def _options(dsn: str) -> str:
    from psycopg.conninfo import conninfo_to_dict

    return conninfo_to_dict(dsn).get("options") or ""


@pytest.fixture(autouse=True)
def _no_libpq_environment(monkeypatch):
    for name in ("PGOPTIONS", "PGSERVICE"):
        monkeypatch.delenv(name, raising=False)


def test_a_dsn_s_own_options_are_carried_verbatim_a_role_included():
    """A role and a custom setting are exactly what the server's account could not see."""
    dsn = bounded_dsn("host=h options='-c role=reporting -c app.tenant_id=42'", 30)
    assert _options(dsn) == "-c statement_timeout=30000 -c role=reporting -c app.tenant_id=42"


def test_a_service_dsn_s_own_options_outrank_the_services():
    """libpq lets a DSN's `options` replace its service's, so they are what the startup applied
    and are carried verbatim."""
    dsn = bounded_dsn("service=prod options='-c role=reporting'", 30)
    assert _options(dsn) == "-c statement_timeout=30000 -c role=reporting"


@pytest.mark.parametrize("dsn,env", [("service=prod", None), ("host=h", "prod"),
                                     ("host=h servicefile=/etc/x.conf", None),
                                     ("postgresql://h/d?servicefile=/etc/x.conf", None)])
def test_a_service_without_options_in_its_dsn_is_left_unbounded(dsn, env, monkeypatch, caplog):
    """Its options cannot be known from here, and adding ours would replace them."""
    if env:
        monkeypatch.setenv("PGSERVICE", env)
    with caplog.at_level(logging.WARNING, logger="mnemiq.adapters.duckdb"):
        assert bounded_dsn(dsn, 30) == dsn
    assert any("statement timeout" in r.getMessage() for r in caplog.records)


def _libpq_reads_connect_timeout(dsn: str) -> str | None:
    """The `connect_timeout` libpq takes `dsn` to set, a service file's included: its own reading of the DSN as it
    starts a connection, which it ends before anything is sent."""
    from psycopg import pq

    conn = pq.PGconn.connect_start(dsn.encode())
    try:
        values = {option.keyword.decode(): option.val for option in conn.info}
    finally:
        conn.finish()
    return values["connect_timeout"].decode() if values["connect_timeout"] else None


@pytest.mark.parametrize("dsn,env", [("service=prod", None), ("dbname=x", "prod")])
def test_a_service_keeps_its_own_connect_timeout(dsn, env, tmp_path, monkeypatch):
    """A connection service supplies its own `connect_timeout`, which a keyword in the DSN would override: the connect
    bound leaves the DSN as configured, and libpq still reads the service's 2, where the statement limit is 30 s."""
    from mnemiq.adapters.duckdb import connect_bounded

    (tmp_path / "pg_service.conf").write_text("[prod]\nhost=127.0.0.1\nport=1\ndbname=x\nconnect_timeout=2\n")
    monkeypatch.setenv("PGSERVICEFILE", str(tmp_path / "pg_service.conf"))
    monkeypatch.delenv("PGCONNECT_TIMEOUT", raising=False)
    if env:
        monkeypatch.setenv("PGSERVICE", env)
    assert connect_bounded(dsn, 30) == dsn
    assert _libpq_reads_connect_timeout(connect_bounded(dsn, 30)) == "2"


def test_a_service_dsn_s_own_connect_timeout_is_bounded(tmp_path, monkeypatch):
    """A DSN that names a service and sets its own `connect_timeout` is known exactly: a longer one than the
    statement limit is bounded to it."""
    from mnemiq.adapters.duckdb import connect_bounded

    (tmp_path / "pg_service.conf").write_text("[prod]\nhost=127.0.0.1\nport=1\ndbname=x\nconnect_timeout=2\n")
    monkeypatch.setenv("PGSERVICEFILE", str(tmp_path / "pg_service.conf"))
    monkeypatch.delenv("PGCONNECT_TIMEOUT", raising=False)
    assert _libpq_reads_connect_timeout(connect_bounded("service=prod connect_timeout=60", 30)) == "30"


@pytest.mark.parametrize("dsn,environment", [
    ("host=127.0.0.1 port=1 dbname=x connect_timeout=''", {"PGCONNECT_TIMEOUT": "2"}),
    ("host=127.0.0.1 port=1 dbname=x application_name='etl servicefile=nightly'", {}),
])
def test_a_dsn_is_read_as_libpq_reads_it_for_the_connect_bound(dsn, environment, monkeypatch):
    """An explicitly empty `connect_timeout` sets no bound in libpq, and PGCONNECT_TIMEOUT is then not read; a
    `servicefile=` inside a quoted value names no service file. Each is bounded at the statement limit, as libpq reads
    the result, and the second gains the statement's bound as well."""
    from mnemiq.adapters.duckdb import bounded_dsn, connect_bounded

    monkeypatch.delenv("PGCONNECT_TIMEOUT", raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    assert _libpq_reads_connect_timeout(dsn) in (None, ""), "unbounded as configured"
    assert _libpq_reads_connect_timeout(connect_bounded(dsn, 30)) == "30"
    assert "statement_timeout=30000" in _options(bounded_dsn(connect_bounded(dsn, 30), 30))


@pytest.mark.parametrize("limit,bound", [(30, "30"), (2.5, "2"), (3.9, "3"), (0.5, "1")])
def test_the_connect_bound_is_the_statement_limit_s_whole_seconds(limit, bound, monkeypatch):
    """No longer than the statement limit: its whole seconds, at least 1 (libpq waits at least 2 s whatever is set). A
    shorter one of the operator's is kept, a longer one bounded."""
    from mnemiq.adapters.duckdb import connect_bounded

    monkeypatch.delenv("PGCONNECT_TIMEOUT", raising=False)
    assert _libpq_reads_connect_timeout(connect_bounded("host=127.0.0.1 port=1 dbname=x", limit)) == bound
    assert _libpq_reads_connect_timeout(connect_bounded("host=127.0.0.1 port=1 dbname=x connect_timeout=1", 30)) == "1"
    assert _libpq_reads_connect_timeout(connect_bounded("host=127.0.0.1 port=1 dbname=x connect_timeout=60", 30)) == "30"


def test_a_plain_dsn_still_carries_pgoptions(monkeypatch):
    monkeypatch.setenv("PGOPTIONS", "-c work_mem=64MB")
    assert _options(bounded_dsn("host=h", 30)) == "-c statement_timeout=30000 -c work_mem=64MB"


@pytest.mark.parametrize("dsn", ["host=h options=''", "postgresql://h/d?options=",
                                 "service=prod options=''"])
def test_an_explicitly_empty_options_keeps_pgoptions_out(dsn, monkeypatch):
    """Codex's review of #142: libpq takes an empty `options` as SET and never reads PGOPTIONS
    then -- a service's options neither -- so the bounded connection carries the bound alone."""
    monkeypatch.setenv("PGOPTIONS", "-c role=admin -c app.tenant_id=99")
    assert _options(bounded_dsn(dsn, 30)) == "-c statement_timeout=30000"


class _Con:
    """Records what the adapter executes; `limit` is the source's own statement_timeout in ms."""

    def __init__(self, limit):
        self.sql, self.given, self.limit = [], [], limit

    def execute(self, statement, *args):
        self.sql.append(statement)
        self.given.append((statement, args[0] if args else None))
        return self

    def close(self):
        pass

    def options(self) -> list[str]:
        """The `options` each ATTACH of a Postgres source gives its connections, in the secret it names."""
        made = {sql.split()[3]: given for sql, given in self.given if sql.startswith("CREATE TEMPORARY SECRET ")}
        return [made[sql.rsplit(" ", 1)[1].rstrip(")")]["options"] for sql in self.sql
                if sql.startswith("ATTACH ") and ", SECRET " in sql]

    def fetchone(self):
        if "duckdb_secrets()" in self.sql[-1]:  # DuckDB keeps no unnamed secret on this machine
            return None
        if "pg_experimental_filter_pushdown" in self.sql[-1]:  # read back as DuckDB answers once it is off
            return (False,)
        return (self.limit,)


def _attach(monkeypatch, dsn, limit, options="-c app.tenant_id=42"):
    import mnemiq.adapters.duckdb as module
    from mnemiq.adapters.duckdb import DuckDBAdapter

    con = _Con(limit)
    # the options libpq applied for the service, read on the probe's connection, as `search_path_pinned` reads them
    monkeypatch.setattr(module, "_search_path_of", lambda dsn: ("public", options))
    monkeypatch.setattr(module, "connect_duckdb", lambda **kw: con)
    monkeypatch.setattr(module, "load_extension", lambda *a, **kw: None)
    monkeypatch.setattr(module, "lock_configuration", lambda *a, **kw: None)
    DuckDBAdapter.postgres(dsn, statement_timeout_s=30)
    return [s for s in con.sql if s.startswith(("ATTACH", "DETACH"))], con.options()


def test_attach_bounds_a_service_by_the_options_libpq_applied_for_it(monkeypatch):
    """The join: the service's options, as libpq applied them on a connection of its own (not the server's account of
    them, which hides a custom setting), reach the DSN with the search path, so the service is bounded as any DSN with
    options: the bound first, then its own options verbatim, the custom setting included, then the path, then how long
    its connections wait for a lock."""
    attaches, options = _attach(monkeypatch, "service=prod", "0")
    assert len(attaches) == 3 and attaches[1] == "DETACH src", attaches
    assert options[-1] == ("-c statement_timeout=30000 -c app.tenant_id=42 "
                           "-c search_path=pg_catalog,\\ pg_temp,\\ public -c lock_timeout=500"), options


def test_a_service_bounded_by_its_own_options_raises_no_warning(monkeypatch, caplog):
    """The limit is read before the DSN is judged, so an operator who followed the warning --
    `-c statement_timeout=...` in the service -- stops seeing it."""
    with caplog.at_level(logging.WARNING, logger="mnemiq.adapters.duckdb"):
        attaches, options = _attach(monkeypatch, "service=prod", "30000")
    # Attached again for the locks alone.
    assert len(attaches) == 3 and "statement_timeout" not in options[-1], options
    assert not any("statement timeout" in r.getMessage() for r in caplog.records)


def test_a_federated_source_s_cancellation_reaches_the_model_as_a_timeout():
    from mnemiq.adapters.federated import FederatedAdapter
    from mnemiq.execute.runner import ExecutionError, run

    class _Cancelling:
        def execute(self, sql):
            return self

        def to_arrow_table(self):
            raise RuntimeError("IO Error: Failed to fetch header for COPY: ERROR:  canceling "
                               "statement due to statement timeout")

        def interrupt(self):
            pass

        def cursor(self):  # each call runs on a cursor of the adapter's connection
            return self

        def close(self):
            pass

    adapter = FederatedAdapter.__new__(FederatedAdapter)
    adapter._con = _Cancelling()
    with pytest.raises(ExecutionError) as caught:
        run(adapter, "SELECT 1", timeout_s=30)
    assert "timed out" in caught.value.repair_text


_SETTINGS = ("SELECT * FROM postgres_query('src', 'SELECT current_setting(''search_path'') AS sp, "
             "current_setting(''app.tenant_id'', true) AS t, "
             "current_setting(''statement_timeout'') AS st')")


def _settings(adapter) -> list[tuple]:
    """Asked as mnemiq asks the source, on a connection of the adapter's: no caller's statement may send it a query."""
    return adapter._con.cursor().execute(_SETTINGS).fetchall()


@pytest.mark.skipif(not os.getenv("MNEMIQ_PG_DSN"), reason="no Postgres configured")
def test_a_live_service_keeps_every_setting_it_applies(tmp_path, monkeypatch):
    """Live: the measurement that found it, as a test. A service with a custom setting -- one
    `pg_settings` never lists -- keeps it, and its search_path after pg_catalog, and is bounded: its options are read
    as libpq applied them (`search_path_pinned`) and carried verbatim."""
    from psycopg.conninfo import conninfo_to_dict

    from mnemiq.adapters.duckdb import DuckDBAdapter

    params = conninfo_to_dict(os.environ["MNEMIQ_PG_DSN"])
    params.pop("options", None)
    lines = ["[live]", *(f"{k}={v}" for k, v in params.items()),
             "options=-c search_path=from_service -c app.tenant_id=42"]
    (tmp_path / "pg_service.conf").write_text("\n".join(lines) + "\n")
    monkeypatch.setenv("PGSERVICEFILE", str(tmp_path / "pg_service.conf"))
    adapter = DuckDBAdapter.postgres("service=live", statement_timeout_s=30)
    assert _settings(adapter) == [("pg_catalog, pg_temp, from_service", "42", "30s")]


@pytest.mark.skipif(not os.getenv("MNEMIQ_PG_DSN"), reason="no Postgres configured")
def test_a_live_dsn_keeps_its_custom_setting_and_gains_the_bound():
    """Live: the verbatim carry, through DuckDB's own libpq; the path the options set follows pg_catalog, which every
    attachment's connection searches first (`search_path_pinned`)."""
    from psycopg.conninfo import conninfo_to_dict, make_conninfo

    from mnemiq.adapters.duckdb import DuckDBAdapter

    params = conninfo_to_dict(os.environ["MNEMIQ_PG_DSN"])
    params["options"] = "-c search_path=from_dsn -c app.tenant_id=42"
    adapter = DuckDBAdapter.postgres(make_conninfo(**params), statement_timeout_s=30)
    assert _settings(adapter) == [("pg_catalog, pg_temp, from_dsn", "42", "30s")]


@pytest.mark.skipif(not os.getenv("MNEMIQ_PG_DSN"), reason="no Postgres configured")
@pytest.mark.parametrize("empty", ["keyword", "uri"])
def test_a_live_empty_options_suppresses_pgoptions_bounded_as_configured(empty, monkeypatch):
    """Live, through DuckDB's own libpq: the configured connection and the bounded one agree."""
    from psycopg.conninfo import conninfo_to_dict, make_conninfo

    from mnemiq.adapters.duckdb import DuckDBAdapter

    params = conninfo_to_dict(os.environ["MNEMIQ_PG_DSN"])
    params.pop("options", None)
    if empty == "keyword":
        dsn = make_conninfo(**params) + " options=''"
    else:
        from urllib.parse import quote

        if not {"user", "host", "dbname"} <= params.keys():
            pytest.skip("the URI form needs user, host and dbname in MNEMIQ_PG_DSN")
        dsn = (f"postgresql://{quote(params['user'], safe='')}:"
               f"{quote(params.get('password', ''), safe='')}@{params['host']}:"
               f"{params.get('port', 5432)}/{quote(params['dbname'], safe='')}?options=")
    monkeypatch.setenv("PGOPTIONS", "-c app.tenant_id=99")
    unbounded = _settings(DuckDBAdapter.postgres(dsn))
    bounded = _settings(DuckDBAdapter.postgres(dsn, statement_timeout_s=30))
    assert unbounded[0][1] is None and bounded[0][1] is None, (unbounded, bounded)
    assert bounded[0][2] == "30s"

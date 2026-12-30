"""A snapshot of a PostgreSQL database is used on that one alone, by what its connection string says and by what the database
calls itself: a string that names no database reaches the one named like its user, and one host can go by two names.

The databases are made on the server MNEMIQ_TEST_PG_KEYS_DSN names: without it these skip, or fail where
MNEMIQ_TEST_PG_KEYS_REQUIRED is 1 (`tests/pg_server.py`). `test_a_snapshot_is_used_on_its_own_database` has the rest."""

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

import psycopg
import pytest
from psycopg import sql as pgsql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from mnemiq.cli import _cmd_build, _cmd_enrich
from mnemiq.runtime import SnapshotMissing, build_runtime
from tests.pg_server import server_dsn
from tests.test_a_snapshot_is_used_on_its_own_database import TABLES, A, B, _item, _total, world  # noqa: F401 -- a fixture


@pytest.fixture
def pair():
    """Two databases on the server, A and B, each named like a role that owns it: the DSN of each, naming no database."""
    server, names = server_dsn(), [f"m_place_{letter}_{uuid.uuid4().hex[:8]}" for letter in "ab"]
    where = {key: value for key, value in conninfo_to_dict(server).items() if key in ("host", "port")}
    dsns = [make_conninfo(**where, user=name, password="hunter2") for name in names]
    with psycopg.connect(server, autocommit=True) as admin:
        try:
            for name, dsn, rows in zip(names, dsns, (A, B), strict=True):
                admin.execute(pgsql.SQL("CREATE ROLE {} LOGIN").format(pgsql.Identifier(name)))
                admin.execute(pgsql.SQL("CREATE DATABASE {} OWNER {}").format(*[pgsql.Identifier(name)] * 2))
                with psycopg.connect(make_conninfo(server, dbname=name), autocommit=True) as con:
                    con.execute(pgsql.SQL("GRANT ALL ON SCHEMA public TO {}").format(pgsql.Identifier(name)))
                with psycopg.connect(dsn, autocommit=True) as con:
                    for statement in (*TABLES, rows):
                        con.execute(statement)
            yield dsns, names
        finally:
            for name in names:
                admin.execute(pgsql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(pgsql.Identifier(name)))
                admin.execute(pgsql.SQL("DROP ROLE IF EXISTS {}").format(pgsql.Identifier(name)))


def _point(world, dsn, **entry):  # noqa: F811
    world.point(dsn, kind="postgres", schema="public", **entry)


def test_a_string_that_names_no_database_is_told_by_the_databases_own_name(world, pair):  # noqa: F811
    (a, b), (_a_name, b_name) = pair
    _point(world, b)
    world.made()
    assert world.latest().made_from[0].database == b_name and "hunter2" not in world.latest().model_dump_json()
    _point(world, a)
    assert _cmd_build(world.settings()) == 0, "it connects to nothing, and the two strings differ in the user alone"
    with pytest.raises(SnapshotMissing) as refused:
        build_runtime(world.settings())
    item = _item(str(refused.value))
    assert item == {"database": b_name}
    _point(world, a, same_as=[item])
    assert build_runtime(world.settings()).places["shop"].database == pair[1][0]


def test_two_databases_of_one_server_are_told_apart_by_what_is_written(world, pair):  # noqa: F811
    (a, b), (a_name, b_name) = pair
    _point(world, make_conninfo(b, dbname=b_name))
    world.made()
    _point(world, make_conninfo(a, dbname=a_name))
    assert _cmd_build(world.settings()) == 1
    with pytest.raises(SnapshotMissing, match=b_name) as refused:
        build_runtime(world.settings())
    assert "hunter2" not in str(refused.value)


def test_one_database_by_another_host_name_needs_the_line_and_takes_it(world, pair):  # noqa: F811
    (a, _b), _names = pair
    other = {"127.0.0.1": "localhost", "localhost": "127.0.0.1"}.get(conninfo_to_dict(a).get("host"))
    if other is None:
        pytest.skip("the server is reached by no name of this machine")
    _point(world, a)
    world.made()
    _point(world, make_conninfo(a, host=other))
    with pytest.raises(SnapshotMissing) as refused:
        build_runtime(world.settings())
    _point(world, make_conninfo(a, host=other), same_as=[_item(str(refused.value))])
    runtime = build_runtime(world.settings())
    assert _total(runtime) is None, "A's own snapshot: the join counts an order twice"
    assert _cmd_enrich(world.settings(), add=True) == 0, "and a run may add to it"


def test_a_running_server_is_told_by_the_names_too(world, pair):  # noqa: F811
    (a, b), _names = pair
    world.shared()
    _point(world, a)
    world.made()
    runtime = build_runtime(world.settings())
    own = runtime.snapshot.version
    _point(world, b)
    world.made()
    assert _total(runtime) is None and runtime.snapshot.version == own


def test_each_source_of_a_federation_is_asked(world, pair, tmp_path, monkeypatch):  # noqa: F811
    (a, b), names = pair
    entries = [{"id": name, "kind": "postgres", "target": dsn, "catalog": name, "schema": "public"} for name, dsn in (("a", a), ("b", b))]
    (tmp_path / "sources.json").write_text(json.dumps(entries))
    (tmp_path / "authz.json").write_text(json.dumps({"roles": {"all": ["a.orders", "b.orders"]}}))
    for name in ("a", "b"):
        monkeypatch.setenv("MNEMIQ_SOURCE_ID", name)
        assert _cmd_enrich(world.settings()) == 0
    monkeypatch.delenv("MNEMIQ_SOURCE_ID")
    assert _cmd_build(world.settings()) == 0
    assert {name: one.database for name, one in build_runtime(world.settings()).places.items()} == dict(zip("ab", names, strict=True))
    entries[1]["target"] = a
    (tmp_path / "sources.json").write_text(json.dumps(entries))
    with pytest.raises(SnapshotMissing, match="source 'b'"):
        build_runtime(world.settings())


def test_a_service_whose_entry_now_leads_elsewhere(world, pair, tmp_path, monkeypatch):  # noqa: F811
    (a, b), (a_name, b_name) = pair
    entry = "[shop]\n" + "\n".join(f"{key}={{{key}}}" for key in ("host", "port", "dbname", "user")) + "\n"
    services = tmp_path / "services.conf"
    monkeypatch.setenv("PGSERVICEFILE", str(services))
    services.write_text(entry.format(**conninfo_to_dict(b), dbname=b_name))
    _point(world, "service=shop")
    world.made()
    assert build_runtime(world.settings()).places["shop"].database == b_name
    services.write_text(entry.format(**conninfo_to_dict(a), dbname=a_name))
    with pytest.raises(SnapshotMissing, match=b_name):
        build_runtime(world.settings())


@pytest.mark.parametrize("script,dsn", [("answer.py", True), ("ask.py", True), ("ask.py", False)])
def test_the_scripts_are_held_to_the_schema_they_read(world, pair, monkeypatch, script, dsn):  # noqa: F811
    (a, _b), _names = pair
    with psycopg.connect(a, autocommit=True) as con:
        con.execute("CREATE SCHEMA sales")
        for table in ("customer", "orders"):
            con.execute(f"CREATE TABLE sales.{table} AS TABLE {table}")
    world.point(a, kind="postgres", schema="sales")
    world.made()
    asked = world.model.calls
    if dsn:  # they read `public` there, whatever the entry says
        monkeypatch.setenv("MNEMIQ_PG_DSN", a)
    else:  # it only plans, and the entry names another by now
        world.point(a, kind="postgres", schema="public")
    monkeypatch.setenv("MNEMIQ_SOURCE_ID", "shop")
    root = Path(__file__).resolve().parents[1]
    ran = subprocess.run([sys.executable, str(root / "scripts" / script), "How many orders?"], capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": str(root / "src")}, timeout=60)
    assert ran.returncode == 1 and "What differs: schema" in ran.stderr and world.model.calls == asked, ran.stderr


def test_the_ci_job_with_a_postgresql_server_runs_this_module():
    workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "postgres-keys.yml"
    runs = [line.split() for line in workflow.read_text().splitlines() if line.lstrip().startswith("- run:")]
    assert any(f"tests/{os.path.basename(__file__)}" in run for run in runs), runs

"""A snapshot says which database it was made from, and no door uses it on another: its checks hold for that one alone.

Each case has two real databases under one source id: SQLite files, or two databases of the PostgreSQL server
MNEMIQ_TEST_PG_KEYS_DSN names (`tests/pg_server.py`). In A the customers of `customer` repeat, so a sum over the join counts an
order twice and the fan-out check refuses it; in B they do not, and B's snapshot passes that check on A."""

import json
import logging
import os
import sqlite3
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import duckdb
import pytest

import mnemiq.store.control as control
from mnemiq.adapters import place
from mnemiq.cli import _cmd_build, _cmd_enrich, _cmd_refresh, main
from mnemiq.config import ManifestError, Settings, manifest_specs
from mnemiq.contract import IdentityContext
from mnemiq.contract.semantic import Place, Snapshot
from mnemiq.enrichment.pipeline import content_version
from mnemiq.runtime import SnapshotMissing, build_runtime
from mnemiq.store.bootstrap import init_store
from mnemiq.store.snapshot_store import current_version, load_snapshot, save_snapshot
from tests.sweep.stub_model import StubModel

JOIN = "SELECT sum(o.amount) AS total FROM orders o JOIN customer c ON o.customer_id = c.id"
WHO = IdentityContext(tenant_id="t", principal_id="ada", roles=["all"])
TABLES = ("CREATE TABLE customer(id INTEGER, name TEXT)",
          "CREATE TABLE orders(id INTEGER PRIMARY KEY, customer_id INTEGER, amount INTEGER)",
          "INSERT INTO orders VALUES (1, 1, 100), (2, 2, 50)")
A = "INSERT INTO customer VALUES (1, 'Ann'), (1, 'Ann (old)'), (2, 'Bo')"
B = "INSERT INTO customer VALUES (1, 'Ann'), (2, 'Bo')"


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A deployment, its model a stub that always writes JOIN: `point(target)` names its source's database."""
    for name in [name for name in os.environ if name.startswith("MNEMIQ_") and "TEST" not in name]:
        monkeypatch.delenv(name)
    for name, rows in (("a", A), ("b", B)):
        con = sqlite3.connect(tmp_path / f"{name}.sqlite")
        con.executescript(";".join((*TABLES, rows)) + ";")
        con.close()
    (tmp_path / "authz.json").write_text(json.dumps({"roles": {"all": ["customer", "orders"]}}))
    stub = StubModel(sql=JOIN)
    manifest, pointer = tmp_path / "sources.json", {}
    for name, value in {"SOURCES_PATH": manifest, "STORE_PATH": tmp_path / "store.duckdb", "AUTHZ_PATH": tmp_path / "authz.json",
                        "LLM_BASE_URL": stub.url, "LLM_API_KEY": "k", "LLM_MODEL": "stub-model"}.items():
        monkeypatch.setenv(f"MNEMIQ_{name}", str(value))
    monkeypatch.setattr(control, "current_pointer", lambda _dsn, source_id: pointer.get(source_id))
    monkeypatch.setattr(control, "publish_version", lambda _dsn, source_id, version: pointer.update({source_id: version}))

    class World:
        path = tmp_path
        model = stub

        def point(self, target, **entry):
            manifest.write_text(json.dumps([{"id": "shop", "kind": "sqlite", "target": str(target), "catalog": "shop",
                                             "schema": "main", **entry}]))

        def settings(self):
            return Settings.from_env()

        def made(self):
            assert _cmd_enrich(self.settings()) == 0 and _cmd_build(self.settings()) == 0

        def latest(self) -> Snapshot:
            con = init_store(self.settings().store_path)
            try:
                return load_snapshot(con, current_version(con, "shop"))
            finally:
                con.close()

        def replace(self, **update):
            """The latest snapshot with `update`, saved over it as another engine or run would have."""
            changed = self.latest().model_copy(update=update)
            con = init_store(self.settings().store_path)
            save_snapshot(con, changed.model_copy(update={"version": content_version(changed)}))
            con.close()

        def shared(self):
            monkeypatch.setenv("MNEMIQ_CONTROL_DSN", "postgresql://stand-in")

    yield World()
    stub.stop()


def _total(runtime):
    """What the runtime answers with: the rows of its SQL on its own connection, or None for a refusal."""
    answer = runtime.ask("What is the total of all orders?", WHO)
    return None if answer.deferred else runtime.adapter.execute(JOIN)


def _item(said: str) -> dict:
    """The `same_as` item a refusal prints, as an operator pastes it."""
    return json.loads(said[said.index('"same_as": ') + len('"same_as": '):].splitlines()[0])[0]


# -- the doors --------------------------------------------------------------------------------------------------------

def test_a_server_does_not_start_on_another_databases_snapshot(world):
    world.point(world.path / "b.sqlite")
    world.made()
    world.point(world.path / "a.sqlite")
    with pytest.raises(SnapshotMissing) as refused:
        build_runtime(world.settings())
    said = str(refused.value)
    assert "'shop'" in said and "b.sqlite" in said and "mnemiq enrich" in said and "same_as" in said


def test_and_starts_once_the_operator_says_they_are_one(world):
    world.point(world.path / "b.sqlite")
    world.made()
    world.point(world.path / "a.sqlite")
    with pytest.raises(SnapshotMissing) as refused:
        build_runtime(world.settings())
    world.point(world.path / "a.sqlite", same_as=[_item(str(refused.value))])
    assert build_runtime(world.settings()).snapshot.source_id == "shop"


@pytest.mark.parametrize("watched", [False, True], ids=["read by each request", "watched"])
def test_a_running_server_keeps_the_snapshot_of_its_own_database(world, caplog, watched):
    world.shared()
    world.point(world.path / "a.sqlite")
    world.made()
    runtime = build_runtime(world.settings())
    runtime.settings = runtime.settings.model_copy(update={"write_enabled": True})
    own = runtime.snapshot.version
    assert _total(runtime) is None, "refused: the join counts an order twice"
    world.point(world.path / "b.sqlite")
    world.made()
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="mnemiq.runtime"):
        if watched:
            runtime.start_watcher(interval_s=3600)
            runtime._poll()
            runtime._poll()
        assert _total(runtime) is None and _total(runtime) is None
    assert runtime.snapshot.version == own
    assert sum("is not served" in line for line in caplog.messages) == 1, "said once, not on every request"
    assert not runtime.write("UPDATE orders SET amount = 0 WHERE id = 1", WHO).approved
    assert runtime.adapter.execute("SELECT sum(amount) FROM orders") == [(150,)]
    if watched:
        assert runtime.control_status()["serves_published"] is False
        runtime.stop_watcher()


def test_and_takes_the_next_one_of_its_own(world):
    world.shared()
    world.point(world.path / "a.sqlite")
    world.made()
    runtime = build_runtime(world.settings())
    world.point(world.path / "b.sqlite")
    world.made()
    runtime.reload_if_stale()
    con = sqlite3.connect(world.path / "a.sqlite")
    con.execute("ALTER TABLE orders ADD COLUMN note TEXT")
    con.close()
    world.point(world.path / "a.sqlite")
    world.made()
    runtime.reload_if_stale()
    assert "note" in {column.name for column in runtime.snapshot.columns}
    assert runtime.loaded_versions.unpublished == {}


def test_and_is_held_to_the_file_it_opened_wherever_its_name_leads_now(world):
    world.shared()
    os.symlink(world.path / "a.sqlite", world.path / "link.sqlite")
    world.point(world.path / "link.sqlite")
    world.made()
    runtime = build_runtime(world.settings())
    own = runtime.snapshot.version
    os.unlink(world.path / "link.sqlite")
    os.symlink(world.path / "b.sqlite", world.path / "link.sqlite")
    world.point(world.path / "b.sqlite")
    world.made()
    assert _total(runtime) is None and runtime.snapshot.version == own


def test_the_snapshot_it_already_serves_is_not_doubted(world):
    world.shared()
    os.symlink(world.path / "a.sqlite", world.path / "link.sqlite")
    world.point(world.path / "link.sqlite")
    world.made()
    runtime = build_runtime(world.settings())
    os.unlink(world.path / "link.sqlite")
    os.symlink(world.path / "b.sqlite", world.path / "link.sqlite")
    runtime.reload_if_stale()
    assert runtime.loaded_versions.unpublished == {}, "nothing was published since, and the connection is where it was"


def test_and_goes_back_to_the_one_it_kept_with_its_metrics(world):
    # Withheld while another is published, as on a replica that lacks the published snapshot.
    from mnemiq.contract import MeasureExpr, Metric

    world.shared()
    world.point(world.path / "a.sqlite")
    world.made()
    world.replace(metrics=[Metric(id="total", label="Total", status="active", owner="ada", grain="order", measure=MeasureExpr(expr="sum(amount)", source="orders"),
                                  time_dimension="none")])
    assert _cmd_build(world.settings()) == 0
    runtime = build_runtime(world.settings())
    assert runtime.snapshot.metrics
    own = runtime.snapshot.version
    world.point(world.path / "b.sqlite")
    world.made()
    assert runtime.reload_if_stale().metrics == [] and runtime.snapshot.version == own
    control.publish_version("", "shop", own)
    assert runtime.reload_if_stale().metrics and runtime.loaded_versions.unpublished == {}


@pytest.mark.parametrize("door", ["build", "add", "refresh", "corrections"])
def test_no_command_works_on_it(world, capsys, door):
    world.point(world.path / "b.sqlite")
    world.made()
    before = world.latest().version
    world.point(world.path / "a.sqlite")
    capsys.readouterr()
    asked = world.model.calls
    settings = world.settings()
    if door == "corrections":
        assert main(["feedback", "--question", "How many orders?", "--sql", "SELECT count(*) FROM orders", "--by", "ada"]) != 0
    else:
        assert {"build": lambda: _cmd_build(settings), "add": lambda: _cmd_enrich(settings, add=True),
                "refresh": lambda: _cmd_refresh(settings)}[door]() == 1
    assert "another database" in capsys.readouterr().err
    assert world.model.calls == asked and world.latest().version == before


def test_nor_is_a_run_kept_from_another_finished(world, capsys, monkeypatch):
    from mnemiq.enrichment import saving

    world.point(world.path / "b.sqlite")
    with monkeypatch.context() as fault:
        fault.setattr(saving, "open_store", lambda _settings: (_ for _ in ()).throw(duckdb.IOException("fault")))
        assert _cmd_enrich(world.settings()) == 1
    kept = capsys.readouterr().err.rstrip().split("--finish ")[-1]
    world.point(world.path / "a.sqlite")
    assert main(["enrich", "--finish", kept]) == 1
    assert "another database" in capsys.readouterr().err and os.path.exists(kept)
    world.point(world.path / "b.sqlite")
    assert main(["enrich", "--finish", kept]) == 0


def test_enriching_the_database_now_named_is_the_other_way_out(world):
    world.point(world.path / "b.sqlite")
    world.made()
    world.point(world.path / "a.sqlite")
    world.made()
    assert _total(build_runtime(world.settings())) is None


def test_one_source_of_a_federation_holds_back_the_whole(world, tmp_path):
    entries = [{"id": name, "kind": "sqlite", "target": str(tmp_path / f"{name}.sqlite"), "catalog": name, "schema": "main"}
               for name in ("a", "b")]
    manifest = tmp_path / "sources.json"
    manifest.write_text(json.dumps(entries))
    for name in ("a", "b"):
        os.environ["MNEMIQ_SOURCE_ID"] = name
        assert _cmd_enrich(world.settings()) == 0
    del os.environ["MNEMIQ_SOURCE_ID"]
    (tmp_path / "authz.json").write_text(json.dumps({"roles": {"all": ["a.orders", "b.orders"]}}))
    assert _cmd_build(world.settings()) == 0
    assert build_runtime(world.settings()).snapshot.source_id == "federated"
    entries[1]["target"] = entries[0]["target"]
    manifest.write_text(json.dumps(entries))
    with pytest.raises(SnapshotMissing, match="'b'"):
        build_runtime(world.settings())
    assert _cmd_build(world.settings()) == 1


def test_an_mcp_client_is_told_no_place(world):
    from mnemiq.mcp.server import told_of_a_failed_build

    world.point(world.path / "b.sqlite")
    world.made()
    world.point(world.path / "a.sqlite")
    with pytest.raises(SnapshotMissing) as refused:
        build_runtime(world.settings())
    told = told_of_a_failed_build(refused.value)
    assert "another database" in told and "sqlite" not in told and "log" in told


# -- what is recorded -------------------------------------------------------------------------------------------------

def test_enriching_records_the_place_and_the_version_covers_it(world):
    world.point(world.path / "a.sqlite")
    world.made()
    first = world.latest()
    assert first.made_from == [Place(kind="sqlite", source_schema="main", address={"path": str(world.path / "a.sqlite")})]
    assert first.version == content_version(first) and first.version_scheme >= 2
    os.rename(world.path / "a.sqlite", world.path / "copy.sqlite")
    world.point(world.path / "copy.sqlite")
    world.made()
    assert world.latest().version != first.version, "two databases alike in every table share no cached rows"


def test_a_snapshot_from_before_is_served_and_says_so_once(world, caplog):
    world.point(world.path / "a.sqlite")
    world.made()
    world.replace(made_from=[])
    before = world.latest()
    assert "made_from" not in before.model_dump(exclude_defaults=True)
    world.point(world.path / "b.sqlite")
    with caplog.at_level(logging.WARNING, logger="mnemiq.runtime"):
        assert build_runtime(world.settings()).snapshot.version == before.version
    assert sum("does not say which database" in line for line in caplog.messages) == 1


def test_adding_to_one_from_before_vouches_for_no_table_it_kept(world, capsys):
    world.point(world.path / "a.sqlite")
    world.made()
    world.replace(made_from=[])
    world.point(world.path / "a.sqlite", tables=["orders"])
    assert _cmd_enrich(world.settings(), add=True) == 0
    assert world.latest().made_from == [] and "without --add" in capsys.readouterr().err
    assert _cmd_enrich(world.settings()) == 0 and world.latest().made_from


def test_a_run_that_adds_is_checked_by_the_place_it_records(world, monkeypatch, capsys):
    # Asked once: a database silent at the check and heard at the save would vouch for tables kept from another.
    answers = iter(["a", RuntimeError("no answer"), "b", "b"])

    def database_name(_adapter, _catalog=None):
        if isinstance(answer := next(answers), Exception):
            raise answer
        return answer

    monkeypatch.setattr("mnemiq.adapters.duckdb.DuckDBAdapter.database_name", database_name)
    world.point(world.path / "a.sqlite")
    assert _cmd_enrich(world.settings()) == 0 and world.latest().made_from[0].database == "a"
    asked = world.model.calls
    assert _cmd_enrich(world.settings(), add=True) == 1 and "run this again" in capsys.readouterr().err
    assert _cmd_enrich(world.settings(), add=True) == 1 and "itself 'a'" in capsys.readouterr().err
    assert world.model.calls == asked and world.latest().made_from[0].database == "a"


def test_adding_to_one_that_says_keeps_saying(world):
    world.point(world.path / "a.sqlite")
    world.made()
    was = world.latest().made_from
    world.point(world.path / "a.sqlite", tables=["orders"])
    assert _cmd_enrich(world.settings(), add=True) == 0 and world.latest().made_from == was


def _copy(path, *rows, columns="target VARCHAR, owner VARCHAR, read_user VARCHAR, db_unique_name VARCHAR, con_name VARCHAR"):
    """A DuckDB copy of an Oracle source, as `scripts/copy_oracle_to_duckdb.py` leaves one."""
    con = duckdb.connect(str(path))
    for statement in (*TABLES, A, "CREATE SCHEMA mnemiq", f"CREATE TABLE mnemiq.copy_source ({columns})"):
        con.execute(statement)
    for row in rows:
        con.execute(f"INSERT INTO mnemiq.copy_source VALUES ({', '.join('?' * len(row))})", row)
    con.close()


COPIED = ("db:1521/SHOP", "APP", "READER", "FREE", "PDB1")


def test_the_store_made_on_a_copy_of_an_oracle_source_is_that_sources(world):
    _copy(world.path / "copy.duckdb", COPIED)
    world.point(world.path / "copy.duckdb", kind="duckdb")
    world.made()
    held = world.latest().made_from
    assert held[1] == Place(kind="oracle", source_schema="APP", address={"host": "db", "port": "1521", "service": "SHOP"},
                            database="PDB1")

    def served_on(target, schema="app", name="FREE/PDB1"):
        spec, = manifest_specs([{"id": "shop", "kind": "oracle", "target": target, "catalog": "shop", "schema": schema}], "m")
        return place.elsewhere(Settings(), spec, held, place.place_of(spec, Settings(), name))

    assert served_on("db:1521/SHOP") is None and served_on("DB/shop") is None, "no line needed where it was copied from"
    assert served_on("primary:1521/SHOP") and served_on("db:1521/SHOP", schema="other") and served_on("db:1521/SHOP", name="FREE/PDB2")
    assert build_runtime(world.settings()).snapshot.source_id == "shop", "and on the copy itself"


def test_a_copy_made_through_an_alias_does_not_say_where_that_led(world, monkeypatch, caplog):
    # The alias was resolved where the copy was made. The machine that enriches it can have another of that name.
    (world.path / "tnsnames.ora").write_text("SHOP=(DESCRIPTION=(ADDRESS=(PROTOCOL=TCP)(HOST=elsewhere)(PORT=1521))"
                                             "(CONNECT_DATA=(SERVICE_NAME=S)))\n")
    monkeypatch.setenv("MNEMIQ_ORACLE_CONFIG_DIR", str(world.path))
    monkeypatch.setattr("oracledb.defaults.config_dir", str(world.path))  # as TNS_ADMIN sets it
    _copy(world.path / "copy.duckdb", ("SHOP", *COPIED[1:]))
    world.point(world.path / "copy.duckdb", kind="duckdb")
    assert _cmd_enrich(world.settings()) == 0
    assert world.latest().made_from[1] == Place(kind="oracle", source_schema="APP", address=None, database="PDB1")
    assert "pluggable database's name alone" in caplog.text
    assert place.read("oracle", "SHOP", "APP", config_dir=str(world.path)).address["host"] == "elsewhere", "as a source's own is"


def test_a_copy_enriched_where_its_oracle_address_cannot_be_read_is_warned_of(world, caplog, monkeypatch):
    monkeypatch.setitem(sys.modules, "oracledb", None)  # as where the driver is not installed
    _copy(world.path / "copy.duckdb", COPIED)
    world.point(world.path / "copy.duckdb", kind="duckdb")
    assert _cmd_enrich(world.settings()) == 0
    assert world.latest().made_from[1].address is None and "mnemiq[oracle]" in caplog.text


def test_a_copy_that_records_no_address_is_warned_of(world, caplog):
    _copy(world.path / "copy.duckdb", ("", *COPIED[1:]))
    world.point(world.path / "copy.duckdb", kind="duckdb")
    assert _cmd_enrich(world.settings()) == 0
    assert "pluggable database's name alone" in caplog.text and "one service" in caplog.text


@pytest.mark.parametrize("target,warned", [("db:1521/SHOP?wallet_password=hunter2", True), ("db:1521/SHOP", False)])
def test_a_copy_that_holds_a_password_is_warned_of(world, caplog, target, warned):
    _copy(world.path / "copy.duckdb", (target, *COPIED[1:]))
    world.point(world.path / "copy.duckdb", kind="duckdb")
    assert _cmd_enrich(world.settings()) == 0
    assert ("holds a password" in caplog.text) is warned and "hunter2" not in caplog.text
    assert world.latest().made_from[1].address == {"host": "db", "port": "1521", "service": "SHOP"}, "and it is read as before"


@pytest.mark.parametrize("origin", [("other:1521/SHOP", *COPIED[1:]), None], ids=["another source's", "no copy"])
def test_nothing_is_added_from_another_copy_at_the_same_path(world, capsys, origin):
    path = world.path / "copy.duckdb"
    _copy(path, COPIED)
    world.point(path, kind="duckdb")
    world.made()
    world.point(path, kind="duckdb", tables=["orders"])
    assert _cmd_enrich(world.settings(), add=True) == 0, "the same copy, as before"
    before, asked = world.latest().version, world.model.calls
    path.unlink()
    _copy(path, *([origin] if origin else []))
    assert _cmd_enrich(world.settings(), add=True) == 1
    assert "copy" in capsys.readouterr().err and world.latest().version == before and world.model.calls == asked


@pytest.mark.parametrize("rows,columns,kinds", [
    ([COPIED[:3]], "target VARCHAR, owner VARCHAR, read_user VARCHAR", ["duckdb", "oracle"]),  # an earlier version's record
    ([COPIED, COPIED], None, ["duckdb"]), ([], None, ["duckdb"]), ([("db/S",)], "elsewhere VARCHAR", ["duckdb"])])
def test_a_file_that_does_not_say_which_one_source_it_copies_is_a_file(world, caplog, rows, columns, kinds):
    _copy(world.path / "copy.duckdb", *rows, **({"columns": columns} if columns else {}))
    world.point(world.path / "copy.duckdb", kind="duckdb")
    assert _cmd_enrich(world.settings()) == 0
    assert [one.kind for one in world.latest().made_from] == kinds and "make the copy again" not in caplog.text


def test_a_copy_that_says_neither_where_it_was_made_nor_of_which_database_is_warned_of(world, caplog):
    _copy(world.path / "copy.duckdb", ("SHOP", "APP", "READER"), columns="target VARCHAR, owner VARCHAR, read_user VARCHAR")
    world.point(world.path / "copy.duckdb", kind="duckdb")
    assert _cmd_enrich(world.settings()) == 0
    assert "make the copy again" in caplog.text and "SHOP" not in caplog.text


def test_an_oracle_database_says_its_container_and_itself():
    from mnemiq.adapters.oracle import OracleAdapter

    sent = []

    class Cursor:
        description, rowcount, connection = [("a",), ("b",)], -1, None

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        close = __exit__

        def execute(self, sql, *_binds, **_named):
            sent.append(sql)

        def fetchall(self):
            return [("FREE", "PDB1")]

    class Connection:
        call_timeout = 0

        def cursor(self):
            return Cursor()

        def is_healthy(self):
            return True

        def rollback(self):
            pass

    adapter = OracleAdapter.over(Connection(), __import__("oracledb"), schema="app")
    spec, = manifest_specs([{"id": "shop", "kind": "oracle", "target": "db/SHOP", "catalog": "shop", "schema": "APP"}], "m")
    assert place.connected(adapter, [spec], Settings())["shop"].database == "FREE/PDB1"
    assert "CDB_NAME" in sent[-1] and "CON_NAME" in sent[-1]


def test_a_database_that_does_not_say_is_told_by_its_address(caplog):
    class Silent:
        def database_name(self, _catalog):
            raise RuntimeError("host=db password=hunter2")

    spec, = manifest_specs([{"id": "shop", "kind": "sqlite", "target": "x.db", "catalog": "shop", "schema": "main"}], "m")
    for adapter in (Silent(), object()):
        assert place.connected(adapter, [spec], Settings())["shop"].database is None
    assert "RuntimeError" in caplog.text and "hunter2" not in caplog.text


# -- telling two places apart -----------------------------------------------------------------------------------------

def _at(kind, target, schema="s", **named) -> Place:
    return place.read(kind, target, schema, **named)


LISTED = ("(DESCRIPTION_LIST=(DESCRIPTION=(ADDRESS=(PROTOCOL=TCP)(HOST=a)(PORT=1521))(CONNECT_DATA=({})))"
          "(DESCRIPTION=(ADDRESS=(PROTOCOL=TCP)(HOST=b)(PORT=1522))(CONNECT_DATA=({}))))")
SAME = [
    ("oracle", "a:1521,b:1522/PAY", LISTED.format("SERVICE_NAME=PAY", "SERVICE_NAME=PAY")),
    ("postgres", "host=db dbname=shop", "postgresql://ada:secret@DB:5432/shop?application_name=x"),
    ("postgres", "host=a,b port=1,2 dbname=shop", "host=b,a port=2,1 dbname=shop"),
    ("postgres", "host=a,b port=7 dbname=shop", "host=a,b port=7,7 dbname=shop"),
    ("oracle", "db:1521/SHOP", "tcps://DB/shop?wallet_password=hunter2"),
    ("oracle", "db:1521/SHOP", 'tcps://db/SHOP?ssl_server_cert_dn="CN=a,E=dba@example.com"'),
    ("oracle", "db:1521/SHOP", "tcps://db/SHOP?wallet_location=/wallets/ada@example.com"),
    ("oracle", "db:1521/SHOP", 'db/SHOP?retry_count=3&pool_name="a&b@c"&wallet_location="/wallets/ada@example.com"'),
    ("oracle", "db:1521/SHOP", "db/SHOP?pyo.wallet_location=/wallets/a@b&token_location=/a@b"),
    ("oracle", "db:1521/SHOP", "(DESCRIPTION=(ADDRESS=(PROTOCOL=TCP)(HOST=db)(PORT=1521))(CONNECT_DATA=(SERVICE_NAME=SHOP)))"),
    ("sqlite", "data/./shop.db", "data/shop.db"),
    ("duckdb", "data/shop.db", os.path.abspath("data/shop.db")),
    ("postgres", "user=ada", "port=5432"),
]
OTHER = [
    ("postgres", "dbname=shop", "host=staging dbname=shop"),
    ("postgres", "host=a,b port=1,2 dbname=shop", "host=a,b port=2,1 dbname=shop"),
    ("postgres", "host=a,b dbname=shop", "host=b,c dbname=shop"),
    ("postgres", "host=db dbname=shop", "host=db port=5433 dbname=shop"),
    ("postgres", "host=db dbname=shop", "host=db dbname=Shop"),
    ("postgres", "service=live", "service=staging"),
    ("postgres", "host=db hostaddr=10.0.0.1 dbname=shop", "host=db hostaddr=10.0.0.2 dbname=shop"),
    ("oracle", "db:1521/SHOP", "db:1521/STAGING"),
    ("oracle", "db:1521/SHOP", "db:1522/SHOP"),
    ("oracle", "db:1521/X", "(DESCRIPTION=(ADDRESS=(PROTOCOL=TCP)(HOST=db)(PORT=1521))(CONNECT_DATA=(SID=X)))"),
    ("oracle", "(DESCRIPTION=(ADDRESS=(PROTOCOL=TCP)(HOST=db)(PORT=1521))(CONNECT_DATA=(SID=X)))",
     "(DESCRIPTION=(ADDRESS=(PROTOCOL=TCP)(HOST=db)(PORT=1521))(CONNECT_DATA=(SID=Y)))"),
    ("sqlite", "a/shop.db", "b/shop.db"),
    ("duckdb", "s3://bucket/shop;1.duckdb", "s3://bucket/shop;2.duckdb"),
    ("duckdb", "s3://bucket/shop#1.duckdb", "s3://bucket/shop#2.duckdb"),
    ("oracle", "[::1]:1521/SHOP", "[::2]:1521/SHOP"),
    ("postgres", "user=ada", "host=db dbname=shop"),
    ("postgres", "host=db dbname=shop", "user=ada"),
    ("oracle", "db:1521/SHOP", "[::1]:1521/SHOP"),
    ("oracle", "db:1521/SHOP", LISTED.format("SERVICE_NAME=PAY", "SERVICE_NAME=PAY")),
    ("oracle", "db:1521/PAY", "db:1521/"),
    ("oracle", "db:1521/PAY", "(DESCRIPTION=(ADDRESS=(PROTOCOL=TCP)(HOST=db)(PORT=1521))(CONNECT_DATA=(SERVICE_NAME=S$X)))"),
    ("oracle", "db:1521/PAY", "(DESCRIPTION=(ADDRESS=(PROTOCOL=TCP)(HOST=db)(PORT=1521))(CONNECT_DATA=(SERVICE_NAME=PAY:POOLED)))"),
    ("oracle", "db:1521/PAY", "(DESCRIPTION=(ADDRESS=(PROTOCOL=TCP)(HOST=db)(PORT=1521))(CONNECT_DATA=(SERVICE_NAME=PAY/ROLL)))"),
    ("oracle", "db:1521/PAY", "(DESCRIPTION=(ADDRESS=(PROTOCOL=TCP)(HOST=db)(PORT=1521))(CONNECT_DATA=(SERVICE_NAME=PAY)(SID=X)))"),
    ("oracle", "db:1521/SHOP", "(DESCRIPTION=(ADDRESS=(PROTOCOL=TCP)(HOST=::1)(PORT=1521))(CONNECT_DATA=(SID=X)))"),
]


@pytest.mark.parametrize("kind,one,other", SAME)
def test_one_place_written_two_ways(kind, one, other):
    both = _at(kind, one), _at(kind, other)
    assert all(read.address is not None for read in both) and place.differences(*both) == []


@pytest.mark.parametrize("kind,one,other", OTHER)
def test_two_places(kind, one, other):
    assert place.differences(_at(kind, one), _at(kind, other)) and place.differences(_at(kind, other), _at(kind, one))


def test_a_schema_is_read_without_regard_to_case_and_a_kind_is_its_own():
    assert place.differences(_at("sqlite", "x", "MAIN"), _at("sqlite", "x", "main")) == []
    assert place.differences(_at("sqlite", "x", "main"), _at("sqlite", "x", "app"))
    assert place.differences(_at("sqlite", "x", "main"), _at("duckdb", "x", "main"))


@pytest.mark.parametrize("here,there,same", [
    (("host=db", "shop"), ("host=db", "shop"), True), (("host=db", "shop"), ("host=db", "staging"), False),
    (("host=db dbname=pooled", "shop"), ("host=db dbname=other", "shop"), True),  # a pooler's names for one database
    (("host=db dbname=shop", None), ("host=db dbname=shop", "real"), True),  # nothing asked, as at `mnemiq build`
    (("host=db", None), ("host=db dbname=shop", "shop"), True),  # which one it reaches is the server's to ask
])
def test_the_names_databases_give_themselves_decide_where_both_are_known(here, there, same):
    assert (place.differences(*(_at("postgres", target, database=name) for target, name in (here, there))) == []) is same


@pytest.mark.parametrize("one,other,same", [
    ("FREE/SHOP", "FREE/SHOP", True), ("FREE/SHOP", "free/shop", True), ("FREE/SHOP", "SHOP", True), ("FREE/SHOP", "PROD/SHOP", False),
    ("FREE/SHOP", "FREE/OTHER", False), ("SHOP", "OTHER", False)])
def test_an_oracle_databases_name_is_its_containers_and_its_own(one, other, same):
    assert (place.differences(_at("oracle", "db/S", database=one), _at("oracle", "db/S", database=other)) == []) is same


def test_a_path_through_a_link_is_where_the_link_leads(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "far" / "deep").mkdir(parents=True)
    os.symlink(tmp_path / "far" / "deep", tmp_path / "link")
    assert place.differences(_at("sqlite", "link/../x.db"), _at("sqlite", "far/x.db")) == []
    assert place.differences(_at("sqlite", "link/../x.db"), _at("sqlite", "x.db")) == ["path"]


@pytest.mark.parametrize("target", ["postgresql://ada:pa@hunter2@db/shop", "postgresql://ada:12/hunter2@db/shop",
                                    "dbname='postgresql://ada:hunter2@db/shop'", "dbname='host=db password=hunter2'"])
def test_a_string_whose_parts_may_hold_a_password_is_not_read(target):
    assert _at("postgres", target).address is None


@pytest.mark.parametrize("target,holds", [
    ("db/S?wallet_password=x", True), ("(SECURITY=(WALLET_PASSWORD = x))", True), ("db/S?pyo.wallet_password=x", True),
    ("config-azure://shop?azure_client_secret=x", True), ("passwords-db/S", False), ("db/PASSWORDS", False), ("LIVE", False), ("", False),
    ("(DESCRIPTION=(SECURITY=(SSL_SERVER_CERT_DN=E=dba@example.com)))", False),
    ('tcps://db/S?ssl_server_cert_dn="CN=a,E=dba@example.com"&wallet_location=/w', False), ("db/S?token_auth=OCI_TOKEN", False),
    ("db/S?token_location=/a", False), ("(SECURITY=(TOKEN_LOCATION=/a))", False),
    ("db/S?wallet_location=/wallets/ada@example.com", False),
    ("db/S?access_token=x", True), ("config-awss3://b/o?authentication=aws_static&aws_secret_access_key=x", True)])
def test_whether_an_oracle_string_holds_a_password(target, holds):
    assert place.holds_a_password(target) is holds


def test_two_schemas_one_database_can_hold_are_two():
    assert place.differences(_at("duckdb", "x", "stra\u00dfe"), _at("duckdb", "x", "strasse")) == ["schema"]


def test_an_oracle_schema_is_folded_as_oracle_stores_it():
    # The copy script records the owner as the adapter reads it, in capitals; an entry says it as it was typed.
    assert place.differences(_at("oracle", "db/S", "m\u00fcller"), _at("oracle", "db/S", "M\u00dcLLER")) == []


def test_an_address_of_several_services_is_not_read():
    listed = LISTED.format("SERVICE_NAME=A", "SERVICE_NAME=A").replace("(SERVICE_NAME=A)", "", 1)
    assert _at("oracle", listed).address is None, "one names a service, and the other leaves it to the listener"
    assert _at("oracle", LISTED.format("SERVICE_NAME=A", "SERVICE_NAME=B")).address is None
    assert _at("oracle", LISTED.format("SERVICE_NAME=A", "SID=A")).address is None


def test_an_address_that_cannot_be_read_differs_from_none():
    assert _at("postgres", "host=db nonsense").address is None and _at("postgres", "").address is None
    assert _at("postgres", "user=ada").address == {}, "read, and it names none: the client's own defaults"
    alias = _at("oracle", "SHOP_ALIAS_NO_FILE_HOLDS")
    assert alias.address is None and place.differences(alias, _at("oracle", "db/SHOP")) == []
    assert place.differences(_at("oracle", "SHOP_ALIAS_NO_FILE_HOLDS", database="FREE/A"), _at("oracle", "db/S", database="FREE/B"))


@pytest.mark.parametrize("kind,target", [
    ("postgres", "postgresql://ada:hunter2@db/shop?options=-c%20x%3Dhunter2"), ("postgres", "host=db dbname=shop user=ada password=hunter2"),
    ("postgres", "postgresql://db/shop?passfile=/hunter2&sslpassword=hunter2"), ("postgres", "host=db password=hunter2 nonsense"),
    ("oracle", "db:1521/SHOP?wallet_password=hunter2"), ("oracle", "ada/hunter2@db:1521/SHOP"),
    ("duckdb", "md:shop?motherduck_token=hunter2"), ("duckdb", "https://ada:hunter2@files/shop.duckdb"),
    ("duckdb", "s3://bucket/shop.duckdb?s3_secret_access_key=hunter2"), ("sqlite", "file:shop.db?key=hunter2")])
def test_no_credential_is_recorded(kind, target):
    assert "hunter2" not in _at(kind, target).model_dump_json() and "ada" not in _at(kind, target).model_dump_json()


# -- saying two places are one ----------------------------------------------------------------------------------------

def _refusal(entry: dict, there: Place, database=None):
    """What a door says of a snapshot made from `there`, the manifest holding `entry`."""
    spec, = manifest_specs([{"id": "shop", "catalog": "shop", "schema": "s", **entry}], "a manifest")
    return place.elsewhere(Settings(), spec, [there], place.place_of(spec, Settings(), database))


@pytest.mark.parametrize("kind,target,there,name", [
    *((kind, one, _at(kind, other), None) for kind, one, other in OTHER),
    ("postgres", "service=shop", _at("postgres", "service=shop", database="old"), "new"),
    ("postgres", "host=db", _at("postgres", "host=old", database="shop"), "shop"),
    ("postgres", "host=db dbname=x", _at("postgres", "host=old dbname=pooled", database="shop"), "shop"),
    ("postgres", "host=db dbname=x", _at("postgres", "host=db dbname=x", "Other", database="x"), "x"),
    ("oracle", "db/SHOP", _at("oracle", "db/SHOP", database="FREE/OLD"), "FREE/NEW"),
    ("oracle", "db/SHOP", _at("oracle", "NO_SUCH_ALIAS", database="OLD"), "FREE/NEW"),
    ("oracle", "db/SHOP", _at("oracle", "NO_SUCH_ALIAS", "other"), "FREE/NEW"),
    ("oracle", "db/SHOP", _at("oracle", "a:1,b:2/SHOP"), None),
    ("postgres", "host=db dbname=shop", _at("sqlite", "it's \"here\".db", "main"), "shop"),
    ("sqlite", "x.db", _at("postgres", "host=old dbname='a b'", "public", database="a b"), None),
])
def test_the_printed_item_pasted_as_it_is_is_enough_and_excuses_nothing_else(kind, target, there, name):
    entry = {"kind": kind, "target": target}
    said = _refusal(entry, there, name)
    assert said is not None
    entry["same_as"] = [_item(said)]
    assert _refusal(entry, there, name) is None
    unasked = {"kind": kind, "target": target}  # as `mnemiq build` says it, which asks no database: enough for a server too
    if (said := _refusal(unasked, there)) is not None:
        assert _refusal({**unasked, "same_as": [_item(said)]}, there, name) is None
        assert _refusal({**unasked, "same_as": [_item(said)]}, there, "another") is None
    if there.database and name:
        its = there.model_copy(update={"database": "ANOTHER/ANOTHER"})
        assert _refusal(entry, its, name) is not None, "the address it had is no word for another database there"
    for other in (_at("postgres", "host=third dbname=third", database="third"), _at("oracle", "third/THIRD", database="T/THIRD"),
                  _at("sqlite", "third.db", "main")):
        assert _refusal(entry, other, name) is not None


def test_an_item_does_not_excuse_another_name_at_the_entrys_own_address():
    entry = {"kind": "postgres", "target": "service=shop", "same_as": [{"target": "service=shop"}]}
    assert _refusal(entry, _at("postgres", "service=shop", database="old"), "new") is not None
    entry["same_as"] = [{"database": "older"}]
    assert _refusal(entry, _at("postgres", "service=shop", database="old"), "new") is not None
    entry["same_as"].append({"database": "old"})
    assert _refusal(entry, _at("postgres", "service=shop", database="old"), "new") is None


def test_nor_does_the_name_a_pooler_gives_one():
    # The old target's `dbname` is the pooler's word, and one day the name of another database there.
    entry, there = {"kind": "postgres", "target": "host=new dbname=shop"}, _at("postgres", "host=old dbname=pooled", database="shop")
    entry["same_as"] = [_item(_refusal(entry, there, "shop"))]
    assert _refusal(entry, there, "shop") is None
    assert _refusal(entry, there.model_copy(update={"database": "pooled"}), "shop") is not None
    there = _at("postgres", "host=old dbname=archive", database="archive")
    entry["same_as"] = [_item(_refusal({"kind": "postgres", "target": "host=new dbname=shop"}, there, "shop"))]
    assert _refusal(entry, there, "shop") is None
    assert _refusal(entry, there.model_copy(update={"database": "shop"}), "shop") is not None, "the line named the archive"


def test_nor_does_one_that_repeats_the_entrys_own_target():
    entry = {"kind": "postgres", "target": "host=db dbname=shop", "same_as": [{"target": "host=db dbname=shop"}]}
    assert _refusal(entry, _at("postgres", "host=db dbname=shop", database="shop"), "restored") is not None


@pytest.mark.parametrize("asked", [None, "shop"])
def test_a_renamed_host_needs_no_more_than_the_old_one(asked):
    said = _refusal({"kind": "postgres", "target": "host=new dbname=shop"}, _at("postgres", "host=old dbname=shop", database="shop"), asked)
    assert _item(said) == {"target": "host=old dbname=shop"}


def test_nor_at_another_address():
    entry = {"kind": "postgres", "target": "host=new dbname=shop", "same_as": [{"target": "host=old"}]}
    assert _refusal(entry, _at("postgres", "host=old", database="shop"), "shop") is None
    assert _refusal(entry, _at("postgres", "host=old", database="archive"), "shop") is not None
    entry["same_as"] = [{"target": "host=old dbname=archive"}]  # it names that one
    assert _refusal(entry, _at("postgres", "host=old dbname=archive", database="archive"), "shop") is None


@pytest.mark.parametrize("target", ["postgresql://ada:pa@hunter2@db/shop", "host=hunter2 dbname=shop"])
def test_a_refusal_shows_nothing_of_a_target_that_may_never_have_connected(target):
    said = _refusal({"kind": "postgres", "target": target}, _at("postgres", "host=old dbname=shop", "other"))
    assert "hunter2" not in said and "What differs: schema" in said and "host=old" in said


def test_nor_of_a_record_that_holds_more_than_a_place():
    there = Place(kind="postgres", source_schema="s", address={"host": "old", "password": "hunter2", "options": "hunter2"})
    said = _refusal({"kind": "postgres", "target": "host=new"}, there)
    assert "hunter2" not in said and "host=old" in said
    there = there.model_copy(update={"address": {"path": "postgresql://ada:hunter2@old/shop"}})
    assert "hunter2" not in _refusal({"kind": "postgres", "target": "host=new"}, there)


def test_an_entrys_other_places_are_not_those_of_another_dsn():
    spec, = manifest_specs([{"id": "shop", "kind": "postgres", "target": "host=live dbname=shop", "catalog": "shop", "schema": "public",
                             "same_as": [{"target": "host=replica dbname=shop"}]}], "m")
    made = [_at("postgres", "host=replica dbname=shop", "public")]
    for dsn, refused in (("host=staging dbname=shop", True), ("host=LIVE dbname=shop user=ada", False)):
        settings = Settings(pg_dsn=dsn)
        assert (place.elsewhere(settings, place.by_dsn(spec, settings), made) is not None) is refused
    service = replace(spec, target="service=shop")
    for dsn, kept in (("service=shop", True), ("service=shop dbname=staging", False)):
        assert bool(place.by_dsn(service, Settings(pg_dsn=dsn)).same_as) is kept, dsn
    assert not place.by_dsn(replace(spec, target="host=live"), Settings(pg_dsn="host=live user=other")).same_as
    for unread, dsn in (("nonsense", "host=live dbname=shop"), ("host=live dbname=shop", "nonsense"), ("nonsense", None)):
        assert not place.by_dsn(replace(spec, target=unread), Settings(pg_dsn=dsn)).same_as


@pytest.mark.parametrize("script", ["ask.py", "answer.py"])
def test_a_script_that_connects_directly_does_not_run_in_superset_mode(tmp_path, script):
    root = Path(__file__).resolve().parents[1]
    ran = subprocess.run([sys.executable, str(root / "scripts" / script), "How many?"], capture_output=True, text=True, timeout=60,
                         env={"PATH": os.environ["PATH"], "HOME": str(tmp_path), "PYTHONPATH": str(root / "src"),
                              "MNEMIQ_STORE_PATH": str(tmp_path / "s.duckdb"), "MNEMIQ_PG_DSN": "host=nowhere.invalid",
                              "MNEMIQ_SUPERSET_MCP_URL": "http://127.0.0.1:9/mcp", "MNEMIQ_SUPERSET_DATABASE_ID": "1",
                              "MNEMIQ_SUPERSET_SCHEMA": "public"})
    assert ran.returncode == 1 and "Superset mode" in ran.stderr and "Traceback" not in ran.stderr, ran.stderr
    assert not (tmp_path / "s.duckdb").exists()


def test_a_deployment_with_no_manifest_is_told_it_takes_one(monkeypatch):
    settings = Settings(pg_dsn="host=new dbname=shop", source_id="shop")
    said = place.elsewhere(settings, settings.source_specs()[0], [_at("postgres", "host=old dbname=shop", "public")])
    assert "MNEMIQ_SOURCES_PATH" in said and "same_as" in said


@pytest.mark.parametrize("same_as,said", [
    ("host=old", "list"), ([], "list"), ([{}], "target"), ([{"target": 5}], "text"), ([{"target": ""}], "text"),
    ([{"target": "host=old password=hunter2", "host": "hunter2"}], "unknown"), ([{"kind": "mysql", "target": "x"}], "kind")])
def test_a_mistaken_same_as_is_refused_and_not_repeated(same_as, said):
    with pytest.raises(ManifestError, match=said) as refused:
        manifest_specs([{"id": "shop", "kind": "postgres", "target": "host=new", "catalog": "shop",
                                                "schema": "public", "same_as": same_as}], "a manifest")
    assert "hunter2" not in str(refused.value)


def test_an_items_target_is_not_in_a_specs_repr():
    spec, = manifest_specs([{"id": "shop", "kind": "postgres", "target": "host=new", "catalog": "shop",
                                                    "schema": "public", "same_as": [{"target": "host=old password=hunter2"}]}], "m")
    assert "hunter2" not in repr(spec)

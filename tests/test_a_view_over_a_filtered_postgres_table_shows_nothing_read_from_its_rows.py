"""A view over a row-filtered PostgreSQL table shows a filtered identity nothing enrichment read from its rows.

Enrichment lists a PostgreSQL view's columns as it lists a table's and profiles them, reading every row past every row
filter, as on DuckDB (`tests/test_a_filtered_tables_harvested_values_are_not_shown.py`), and PostgreSQL hands back a
view's body in its own form. A database is made for each run on the server MNEMIQ_TEST_PG_KEYS_DSN names
(`tests.pg_server`), its tables and views in its `public` schema, and dropped after.
"""

from __future__ import annotations

import json
import os
import uuid

import pytest
from fastapi.testclient import TestClient

from mnemiq.config import Settings
from mnemiq.runtime import build_runtime
from mnemiq.server.app import build_app
from tests.pg_server import DSN_VARIABLE, REQUIRED_VARIABLE, server_dsn
from tests.sweep.stub_model import StubModel
from tests.test_a_filtered_tables_harvested_values_are_not_shown import (
    FREE, HIDDEN_CODE, REGION_CODE, RULED, SHOWN_CODE, SOURCE_ID, VIEW_POLICY, _identity, _notes_quoting_values,
    _writer_prompts,
)


@pytest.fixture
def postgres_views(tmp_path, monkeypatch):
    """A PostgreSQL schema enriched and built as `mnemiq enrich` and `mnemiq build` do: ORDERS, whose status a row
    filter hides half of; a view over it and a view over that view; REGIONS and a view over it, which no filter
    reaches."""
    import psycopg
    from psycopg.conninfo import make_conninfo

    from mnemiq.cli import _cmd_build, _cmd_enrich

    dsn = server_dsn()
    for name in [n for n in os.environ if n.upper().startswith("MNEMIQ_") and n not in (DSN_VARIABLE, REQUIRED_VARIABLE)]:
        monkeypatch.delenv(name)
    database = f"views_{uuid.uuid4().hex[:10]}"
    admin = psycopg.connect(dsn, autocommit=True)
    try:
        admin.execute(f"CREATE DATABASE {database}")
        target = make_conninfo(dsn, dbname=database)
        with psycopg.connect(target, autocommit=True) as pg:
            pg.execute("CREATE TABLE orders (id INTEGER, status TEXT, amount INTEGER)")
            pg.execute(f"INSERT INTO orders SELECT i, CASE WHEN i <= 10 THEN '{SHOWN_CODE}' ELSE '{HIDDEN_CODE}' END, i "
                       "FROM generate_series(1, 20) AS t(i)")
            pg.execute("CREATE VIEW orders_v AS SELECT id, status FROM orders")
            pg.execute("CREATE VIEW orders_vv AS SELECT * FROM orders_v")
            pg.execute("CREATE TABLE regions (id INTEGER, code TEXT)")
            pg.execute(f"INSERT INTO regions SELECT i, CASE WHEN i % 2 = 0 THEN '{REGION_CODE}' ELSE 'SOUTH_REGION' "
                       "END FROM generate_series(1, 20) AS t(i)")
            pg.execute("CREATE VIEW regions_v AS SELECT id, code FROM regions")
            for table in ("orders", "regions"):
                pg.execute(f"ANALYZE {table}")
        with StubModel(_notes_quoting_values, sql="SELECT COUNT(*) AS n FROM regions_v") as stub:
            (tmp_path / "sources.json").write_text(json.dumps([{"id": SOURCE_ID, "kind": "postgres", "target": target,
                                                                "catalog": "pg", "schema": "public"}]))
            (tmp_path / "authz.json").write_text(json.dumps(VIEW_POLICY))
            settings = Settings(acme_data_dir=None, llm_base_url=stub.url, llm_api_key="stub-key",
                                llm_model="stub-model", sources_path=str(tmp_path / "sources.json"),
                                store_path=str(tmp_path / "store.duckdb"), authz_path=str(tmp_path / "authz.json"),
                                answer_log_path="off", llm_window_check=False)
            assert _cmd_enrich(settings) == 0 and _cmd_build(settings) == 0
            runtime = build_runtime(settings)
            try:
                yield runtime, stub
            finally:
                close = getattr(runtime.adapter, "close", None)
                if close is not None:
                    close()
    finally:
        admin.execute(f"DROP DATABASE IF EXISTS {database} WITH (FORCE)")
        admin.close()


def test_a_view_over_a_filtered_postgres_table_shows_nothing_read_from_its_rows(postgres_views):
    """A view whose PostgreSQL definition reads the filtered table, and a view over that view, show a filtered identity
    none of what enrichment read from their rows, on the schema view, the scope view and the writer's prompt; a view
    over a table no filter reaches is shown as to the identity with no filter, which is shown every view whole."""
    runtime, model = postgres_views
    snapshot = runtime.snapshot
    assert {v.object_id for v in snapshot.views} == {"orders_v", "orders_vv", "regions_v"}
    assert all(v.dialect == "postgres" for v in snapshot.views)
    assert HIDDEN_CODE in [cv.code for c in snapshot.columns if c.object_id == "orders_vv" for cv in c.coded_values]
    for role in (FREE, RULED):
        doors = {"runtime.schema": runtime.schema(_identity(role)),
                 "http /v1/schema": TestClient(build_app(runtime, _identity(role))).get("/v1/schema").json()["tables"]}
        for door, cards in doors.items():
            card = {c["object_id"]: c["card"] for c in cards}
            assert REGION_CODE in card["regions_v"], (role, door)
            for name in ("orders", "orders_v", "orders_vv"):
                assert (HIDDEN_CODE in card[name]) is (role == FREE), (role, door, name)
                assert (SHOWN_CODE in card[name]) is (role == FREE), (role, door, name)
    since = len(model.requests)
    runtime.ask("how many escalated orders are there?", _identity(RULED))
    prompt = _writer_prompts(model, since)
    assert HIDDEN_CODE not in prompt and SHOWN_CODE not in prompt and REGION_CODE in prompt

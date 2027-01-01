"""In direct mode, an identity whose grants filter a table's rows is shown nothing enrichment read from that table's rows.

Enrichment reads every row of every table, past every row filter of the access policy: each column's code list and the
meanings grounded for it, the code scheme its values bound it to, the descriptions and table facts the model wrote
from them, the examples written and run on them, and each column's counts. A row filter keeps some of those rows from
an identity, so what a request under such grants shows a person or the model (its cards, its schema, its starters and
its prompt) leaves all of that out for each table a row filter names (`rows_filtered`, `filtered_scoped`). A table
whose code list carries a filtered table's labels (grounded from it as a lookup) is left out the same way, also where
the snapshot is merged from several sources. So is a table whose lookup-grounded code list has no join the snapshot
records, which cannot say whose labels it carries: left out for an identity whose grants filter any table's rows, and
named once in the log when the snapshot is loaded (`unjoined_lookups`). Every other table, and every table for an
identity whose grants filter no row, is shown exactly as it was.

The deployment is real: a DuckDB source, a store indexed as `mnemiq build` indexes it, an access policy file and
`build_runtime`; the model and the embedder are the scripted server (`StubModel`).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os

import duckdb
import pytest
from fastapi.testclient import TestClient

from mnemiq.agent.loop import Agent
from mnemiq.authz.grants import GrantSet, values_shown
from mnemiq.config import Settings
from mnemiq.contract import CodedValue, Column, HistoryTurn, IdentityContext, Snapshot
from mnemiq.contract.semantic import CodeScheme, Example, Job, JoinKey, Relationship, SourceBinding, TableFacts
from mnemiq.llm.embeddings import LLMEmbedder
from mnemiq.mcp.server import build_mcp
from mnemiq.runtime import build_runtime
from mnemiq.semantic.cards import build_cards
from mnemiq.semantic.store import build_example_index, build_index, build_indexes
from mnemiq.server.app import build_app
from mnemiq.sql.policy import build_access_policy
from mnemiq.store.bootstrap import init_store
from mnemiq.store.snapshot_store import save_snapshot
from tests.sweep.stub_model import StubModel

ORDERS, ITEMS, SUPPLIERS = "orders", "items", "suppliers"
SOURCE_ID = "shop"

# Words only one table's harvested content holds: a text holding one shows that table's values.
HARVESTED = {
    ORDERS: {"code": "HOLD_FOR_AUDIT", "meaning": "kept back for the audit desk", "scheme": "Audit desk codes",
             "description": "Where the order stands, one of HOLD_FOR_AUDIT across 100 rows",
             "fact": "an order the audit desk holds books no revenue",
             "question": "How many orders await the audit desk?"},
    ITEMS: {"code": "SHIPPED_TO_DEPOT", "meaning": "sent on to the depot", "scheme": "Depot route codes",
            "description": "Where the item stands, one of SHIPPED_TO_DEPOT across 5 rows",
            "fact": "an item sent to the depot is counted once",
            "question": "How many items went to the depot?"},
}
# A label read from SUPPLIERS' rows, carried on ITEMS' lookup-grounded supplier_id code list.
SUPPLIER_LABEL = "NORTHWIND_DEPOT_SUPPLIER"
# What enrichment read from the database's dictionary, never from a row: kept whatever the filters.
COMMENTS = {ORDERS: "lifecycle status of the order", ITEMS: "lifecycle status of the item"}
SIZES = {ORDERS: 100, ITEMS: 5}
ENTIRELY_NULL = "ENTIRELY NULL"

FREE, RULED, RULED_UPPER, SUPPLIER_RULED = "free", "ruled", "ruled_upper", "supplier_ruled"
# Granted ORDERS and ITEMS alone: with no filter, and with one on ORDERS.
PAIR, PAIR_RULED = "pair", "pair_ruled"
EVERY = [ORDERS, ITEMS, SUPPLIERS]
POLICY = {"roles": {
    FREE: {"read": EVERY},
    RULED: {"read": EVERY, "row_filters": {ORDERS: "id > 0"}},
    # Keyed in another case than the snapshot's: the policy reads it as the same table (`names_one_object`).
    RULED_UPPER: {"read": EVERY, "row_filters": {"ORDERS": "id > 0"}},
    SUPPLIER_RULED: {"read": EVERY, "row_filters": {SUPPLIERS: "id > 0"}},
    PAIR: {"read": [ORDERS, ITEMS]},
    PAIR_RULED: {"read": [ORDERS, ITEMS], "row_filters": {ORDERS: "id > 0"}},
}}
WRITER_SQL = f"SELECT COUNT(*) AS n FROM {ITEMS}"


def _identity(role: str) -> IdentityContext:
    return IdentityContext(tenant_id="t", principal_id=role, roles=[role])


def _status(table: str) -> Column:
    words = HARVESTED[table]
    return Column(id=f"{table}.status", object_id=table, name="status", data_type="VARCHAR", semantic_type="code",
                  pii_level="none", description=words["description"], comment=COMMENTS[table],
                  coded_values=[CodedValue(code=words["code"], meaning=words["meaning"], source="correlated")],
                  code_scheme=CodeScheme(id=f"scheme-{table}", label=words["scheme"]),
                  row_count=SIZES[table], distinct_count=1, null_count=0)


def _plain(table: str, name: str, data_type: str, **fields) -> Column:
    return Column(id=f"{table}.{name}", object_id=table, name=name, data_type=data_type, pii_level="none", **fields)


def _discovered(source_id: str, status: str = "done") -> Job:
    """The record every enrichment leaves of asking its source for views (`discover:views`): here, that it found none."""
    return Job(id="discover:views", source_id=source_id, kind="discover", status=status)


def _snapshot() -> Snapshot:
    """Three tables as a direct enrichment leaves them. ORDERS and ITEMS each: a key, a coded status column carrying a
    meaning, a code scheme, a description quoting its values and row count, and the database's comment; an amount;
    a column every row of which is NULL; a table fact and an example. ITEMS also: a supplier_id whose code list was
    grounded from SUPPLIERS' labels (a lookup) across a recorded join."""
    columns = []
    for table in (ORDERS, ITEMS):
        rows = SIZES[table]
        columns += [
            _plain(table, "id", "INTEGER", semantic_type="identifier", row_count=rows, distinct_count=rows,
                   null_count=0),
            _status(table),
            _plain(table, "amount", "INTEGER", semantic_type="amount", row_count=rows, distinct_count=rows,
                   null_count=0),
            _plain(table, "note", "VARCHAR", row_count=rows, distinct_count=0, null_count=rows),
        ]
    columns += [
        _plain(ITEMS, "supplier_id", "INTEGER", row_count=SIZES[ITEMS], distinct_count=1, null_count=0,
               coded_values=[CodedValue(code="9", meaning=SUPPLIER_LABEL, source="lookup")]),
        _plain(SUPPLIERS, "id", "INTEGER", semantic_type="identifier", row_count=3, distinct_count=3, null_count=0),
        _plain(SUPPLIERS, "name", "VARCHAR", row_count=3, distinct_count=3, null_count=0),
    ]
    return Snapshot(
        version="v1", source_id=SOURCE_ID, created_at="t", columns=columns, jobs=[_discovered(SOURCE_ID)],
        source_bindings=[SourceBinding(id=f"sb:{t}", source_id=SOURCE_ID, object_id=t, source_object=t,
                                       binding_type="table") for t in EVERY],
        relationships=[Relationship(id="r-suppliers", **{"from": ITEMS}, to=SUPPLIERS, cardinality="many_to_one",
                                    join_keys=[JoinKey(left="supplier_id", right="id")])],
        table_facts=[TableFacts(object_id=t, gotchas=[HARVESTED[t]["fact"]], reads={HARVESTED[t]["fact"]: [t]})
                     for t in (ORDERS, ITEMS)],
        examples=[Example(question=HARVESTED[t]["question"],
                          sql=f"SELECT COUNT(*) AS n FROM {t} WHERE status = '{HARVESTED[t]['code']}'",
                          tables=[t], object_id=t) for t in (ORDERS, ITEMS)])


@pytest.fixture(autouse=True)
def _no_mnemiq_environment(monkeypatch):
    """`Settings()` reads the environment: a variable set in the shell running the tests must not decide them."""
    for name in [n for n in os.environ if n.upper().startswith("MNEMIQ_")]:
        monkeypatch.delenv(name)


@pytest.fixture
def model():
    with StubModel(sql=WRITER_SQL) as stub:
        yield stub
    assert not stub.all_errors()


def _deployment(tmp_path, model: StubModel, snapshot: Snapshot | None = None, *, policy: dict | None = None,
                **settings_update) -> Settings:
    """A direct deployment serving `snapshot` (`_snapshot()` unless given), indexed as `mnemiq build` indexes it, under
    `policy` (`POLICY` unless given) and the settings below with `settings_update` laid over them."""
    source = tmp_path / "source.duckdb"
    con = duckdb.connect(str(source))
    for table in (ORDERS, ITEMS):
        con.execute(f"CREATE TABLE {table} (id INTEGER, status VARCHAR, amount INTEGER, note VARCHAR"
                    f"{', supplier_id INTEGER' if table == ITEMS else ''})")
    con.execute(f"INSERT INTO {ORDERS} VALUES (1, '{HARVESTED[ORDERS]['code']}', 10, NULL)")
    con.execute(f"INSERT INTO {ITEMS} VALUES (1, '{HARVESTED[ITEMS]['code']}', 3, NULL, 9)")
    con.execute(f"CREATE TABLE {SUPPLIERS} (id INTEGER, name VARCHAR)")
    con.execute(f"INSERT INTO {SUPPLIERS} VALUES (9, '{SUPPLIER_LABEL}')")
    con.close()
    (tmp_path / "sources.json").write_text(json.dumps([{"id": SOURCE_ID, "kind": "duckdb", "target": str(source),
                                                        "catalog": "src", "schema": "main"}]))
    (tmp_path / "authz.json").write_text(json.dumps(POLICY if policy is None else policy))
    settings = Settings(acme_data_dir=None, llm_base_url=model.url, llm_api_key="stub-key", llm_model="stub-model",
                        sources_path=str(tmp_path / "sources.json"), store_path=str(tmp_path / "store.duckdb"),
                        authz_path=str(tmp_path / "authz.json"), answer_log_path="off",
                        **{"llm_window_check": False, **settings_update})
    store = init_store(settings.store_path)
    snapshot = _snapshot() if snapshot is None else snapshot
    save_snapshot(store, snapshot)
    build_index(store, snapshot, LLMEmbedder(settings))
    build_example_index(store, snapshot, LLMEmbedder(settings))
    store.close()
    return settings


@pytest.fixture
def runtime(tmp_path, model):
    return build_runtime(_deployment(tmp_path, model))


@pytest.fixture
def answered(monkeypatch):
    """Each answer as the agent was handed it: the packet, and the snapshot and grants it answers under."""
    seen: list[dict] = []
    real = Agent.answer

    def recording(self, packet, snapshot, grants, *args, **kwargs):
        seen.append({"packet": packet, "snapshot": snapshot, "grants": grants})
        return real(self, packet, snapshot, grants, *args, **kwargs)

    monkeypatch.setattr(Agent, "answer", recording)
    return seen


@pytest.fixture
def fitted(monkeypatch):
    """Each snapshot the prompt fitter was handed: the one it re-renders the cards from when they do not fit."""
    from mnemiq.semantic.fit import PromptFitter

    seen: list = []
    real = PromptFitter.fit

    def recording(self, packet, snapshot, grants, card_style=None):
        seen.append(snapshot)
        return real(self, packet, snapshot, grants, card_style)

    monkeypatch.setattr(PromptFitter, "fit", recording)
    return seen


def _shows_no_orders_row(snapshot: Snapshot) -> bool:
    """Whether `snapshot` is one a request filtering ORDERS shows: ORDERS' code list and counts taken out."""
    status = next(c for c in snapshot.columns if (c.object_id, c.name) == (ORDERS, "status"))
    amount = next(c for c in snapshot.columns if (c.object_id, c.name) == (ORDERS, "amount"))
    return status.coded_values == [] and amount.row_count is None


def _card(cards: list[dict], table: str) -> str:
    return next(card["card"] for card in cards if card["object_id"] == table)


def _harvested_words(table: str) -> list[str]:
    words = HARVESTED[table]
    return [words["code"], words["meaning"], words["scheme"], words["description"]]


def _writer_prompts(model: StubModel, since: int = 0) -> str:
    """What the SQL writer was sent, since request `since`: every writer request, in full."""
    writer = [request for request in model.requests[since:]
              if any('{"sql": "<the SELECT' in str(message.get("content")) for message in request["messages"])]
    assert writer, "the writer was never asked"
    return "\n".join(json.dumps(request) for request in writer)


def _mcp_schema(runtime, role: str) -> list[dict]:
    """`get_schema` as an MCP client calls it, through the server's own tool."""
    result = asyncio.run(build_mcp(runtime, _identity(role)).call_tool("get_schema", {}))
    if isinstance(result, tuple):  # (content, structured) on this mcp
        result = result[1] if isinstance(result[1], dict) else result[0]
    if isinstance(result, dict):
        return result.get("result", result)["tables"]
    return json.loads(result[0].text)["tables"]


# --- the schema: MCP get_schema, runtime.schema and the HTTP schema view ------------------------------------------------


@pytest.mark.parametrize("role", [RULED, RULED_UPPER])
def test_a_filtered_tables_card_shows_nothing_read_from_its_rows_on_every_schema_door(runtime, role):
    """On every door the schema is read through, the filtered table's card keeps its names, types, classifications and
    the database's comment, and loses its code list with its meanings, its code scheme, its description (which quotes
    its values and its row count) and the note its counts make (every row NULL). The other tables keep everything."""
    doors = {"runtime.schema": runtime.schema(_identity(role)),
             "mcp get_schema": _mcp_schema(runtime, role),
             "http /v1/schema": TestClient(build_app(runtime, _identity(role))).get("/v1/schema").json()["tables"]}
    for door, cards in doors.items():
        orders, items = _card(cards, ORDERS), _card(cards, ITEMS)
        for word in _harvested_words(ORDERS):
            assert word not in orders, (door, word)
        assert ENTIRELY_NULL not in orders, door
        assert COMMENTS[ORDERS] in orders and "status (VARCHAR" in orders and "amount (INTEGER" in orders, door
        for word in [*_harvested_words(ITEMS), SUPPLIER_LABEL, ENTIRELY_NULL, COMMENTS[ITEMS]]:
            assert word in items, (door, word)


def test_an_identity_whose_grants_filter_no_row_sees_the_schema_it_always_did(runtime):
    """With no row filter, every door shows each card as rendered from the whole snapshot."""
    snapshot = _snapshot()
    grants = GrantSet(frozenset(EVERY))
    whole = {card.object_id: card.text for card in build_cards(snapshot, policy=build_access_policy(snapshot, grants))}
    for cards in (runtime.schema(_identity(FREE)), _mcp_schema(runtime, FREE),
                  TestClient(build_app(runtime, _identity(FREE))).get("/v1/schema").json()["tables"]):
        assert {card["object_id"]: card["card"] for card in cards} == whole


# --- the starters --------------------------------------------------------------------------------------------------------


def test_the_starters_offer_no_question_written_from_a_filtered_tables_rows(runtime):
    """The opening screen's starters: the curated example on the filtered table is not offered, and the measure starter
    is not chosen by the filtered table's row count, which was counted over every row."""
    free = TestClient(build_app(runtime, _identity(FREE))).get("/v1/schema").json()["starters"]
    ruled = TestClient(build_app(runtime, _identity(RULED))).get("/v1/schema").json()["starters"]
    assert HARVESTED[ORDERS]["question"] in free and "What is the total amount in orders?" in free
    assert HARVESTED[ORDERS]["question"] not in ruled
    assert "What is the total amount in orders?" not in ruled
    assert HARVESTED[ITEMS]["question"] in ruled and "What is the total amount in items?" in ruled


# --- the prompt ----------------------------------------------------------------------------------------------------------


def test_the_writers_prompt_carries_nothing_read_from_a_filtered_tables_rows(runtime, model, fitted):
    """Asked over HTTP (as /v1/chat, the OpenAI-compatible route, MCP's db_read and the CLI ask, which all answer
    through `Runtime.ask`): the writer's prompt carries neither the filtered table's code list, meaning, scheme or
    description, nor its table fact or its example, nor its all-NULL note; the free table's are all there."""
    answer = TestClient(build_app(runtime, _identity(RULED))).post("/v1/ask", json={"question": "how many items?"})
    assert answer.status_code == 200
    prompt = _writer_prompts(model)
    for word in [*_harvested_words(ORDERS), HARVESTED[ORDERS]["fact"], HARVESTED[ORDERS]["question"]]:
        assert word not in prompt, word
    for word in [*_harvested_words(ITEMS), HARVESTED[ITEMS]["fact"], HARVESTED[ITEMS]["question"], SUPPLIER_LABEL]:
        assert word in prompt, word
    assert prompt.count(ENTIRELY_NULL) == 1  # ITEMS' note alone: ORDERS' was made from counts over every row
    # What the fitter re-renders the cards from, when they do not fit the window, is the snapshot shown.
    assert fitted and all(_shows_no_orders_row(snapshot) for snapshot in fitted)


def test_an_identity_whose_grants_filter_no_row_is_prompted_as_it_always_was(runtime, model):
    TestClient(build_app(runtime, _identity(FREE))).post("/v1/ask", json={"question": "how many items?"})
    prompt = _writer_prompts(model)
    for table in (ORDERS, ITEMS):
        for word in [*_harvested_words(table), HARVESTED[table]["fact"], HARVESTED[table]["question"]]:
            assert word in prompt, word
    assert prompt.count(ENTIRELY_NULL) == 2


def test_the_snapshot_the_answer_is_decided_with_keeps_the_counts_and_the_verdict(runtime, answered):
    """The snapshot the agent decides with loses the filtered table's code lists, descriptions, schemes and table facts
    as the shown one does, and keeps its counts, which only the checks that never show them read (the fan-out guard's
    uniqueness of a key): the statement is decided alike for both identities."""
    free = runtime.ask("how many items?", _identity(FREE))
    ruled = runtime.ask("how many items?", _identity(RULED))
    decided = answered[-1]["snapshot"]
    status = next(c for c in decided.columns if (c.object_id, c.name) == (ORDERS, "status"))
    amount = next(c for c in decided.columns if (c.object_id, c.name) == (ORDERS, "amount"))
    assert status.coded_values == [] and status.code_scheme is None and status.description is None
    assert (amount.row_count, amount.distinct_count, amount.null_count) == (SIZES[ORDERS], SIZES[ORDERS], 0)
    assert [tf.object_id for tf in decided.table_facts] == [ITEMS]
    assert answered[0]["snapshot"] is runtime.snapshot  # the free identity's: the served snapshot itself
    assert not free.deferred and not ruled.deferred
    assert (free.trace.plan_sql, free.trace.target_sql) == (ruled.trace.plan_sql, ruled.trace.target_sql)


def test_a_code_list_grounded_from_a_filtered_lookup_table_withholds_its_own_table(runtime, model):
    """ITEMS' supplier_id code list carries SUPPLIERS' labels, read from SUPPLIERS' rows: an identity whose grants filter
    SUPPLIERS is shown none of ITEMS' harvested content, as Superset mode does; ORDERS, not filtered and holding no such
    list, keeps all of its."""
    cards = runtime.schema(_identity(SUPPLIER_RULED))
    items = _card(cards, ITEMS)
    for word in [*_harvested_words(ITEMS), SUPPLIER_LABEL]:
        assert word not in items, word
    for word in _harvested_words(ORDERS):
        assert word in _card(cards, ORDERS), word
    runtime.ask("how many items?", _identity(SUPPLIER_RULED))
    prompt = _writer_prompts(model)
    for word in [SUPPLIER_LABEL, *_harvested_words(ITEMS), HARVESTED[ITEMS]["fact"], HARVESTED[ITEMS]["question"]]:
        assert word not in prompt, word


def test_only_a_row_filter_withholds_what_another_identity_with_the_same_grant_is_shown(runtime, model):
    """An identity granted ORDERS and ITEMS and filtering ORDERS is shown ITEMS on every schema door, and prompted with
    it, exactly as the identity granted the same two tables with no filter is; ORDERS, which its filter names, is
    withheld."""
    def doors(role: str) -> dict[str, list[dict]]:
        return {"runtime.schema": runtime.schema(_identity(role)),
                "mcp get_schema": _mcp_schema(runtime, role),
                "http /v1/schema": TestClient(build_app(runtime, _identity(role))).get("/v1/schema").json()["tables"]}

    free, ruled = doors(PAIR), doors(PAIR_RULED)
    for door, cards in ruled.items():
        assert _card(cards, ITEMS) == _card(free[door], ITEMS), door
        for word in _harvested_words(ITEMS):
            assert word in _card(cards, ITEMS), (door, word)
        for word in _harvested_words(ORDERS):
            assert word not in _card(cards, ORDERS), (door, word)
    TestClient(build_app(runtime, _identity(PAIR_RULED))).post("/v1/ask", json={"question": "how many items?"})
    prompt = _writer_prompts(model)
    for word in [*_harvested_words(ITEMS), HARVESTED[ITEMS]["fact"]]:
        assert word in prompt, word
    # Nor is the question the model wrote about ITEMS, to either identity and for no filter: it was written from a card
    # that names SUPPLIERS, which neither is granted (`examples_shown`).
    TestClient(build_app(runtime, _identity(PAIR))).post("/v1/ask", json={"question": "how many items?"})
    for asked in (prompt, _writer_prompts(model)):
        assert HARVESTED[ITEMS]["question"] not in asked
    for word in [*_harvested_words(ORDERS), HARVESTED[ORDERS]["fact"], HARVESTED[ORDERS]["question"]]:
        assert word not in prompt, word


def test_the_table_search_check_measures_the_prompt_ask_sends(runtime, monkeypatch):
    """`search` (the table-search check) measures the fit of the cards `ask` would send: the filtered table's
    harvested content is not in them."""
    measured = []
    fitter = runtime.fitter
    real = type(fitter).measure

    def measure(self, packet, snapshot, grants, card_style=None):
        measured.append(packet)
        return real(self, packet, snapshot, grants, card_style=card_style)

    monkeypatch.setattr(type(fitter), "measure", measure)
    runtime.search("how many orders?", _identity(RULED))
    packet = measured[-1]
    cards = "\n".join(card.card for card in packet.cards)
    assert ORDERS in {card.object_id for card in packet.cards}
    for word in _harvested_words(ORDERS):
        assert word not in cards, word
    assert cards.count(ENTIRELY_NULL) == 1  # ITEMS' note alone
    assert [example.object_id for example in packet.examples] == [ITEMS]


def test_the_table_search_check_holds_back_the_example_of_a_table_carrying_a_filtered_tables_labels(runtime,
                                                                                                   monkeypatch):
    """For an identity filtering SUPPLIERS, whose labels ITEMS' code list carries, `search` measures a prompt without
    ITEMS' example, as `ask` sends it, and with ORDERS', which no filter reaches. The examples are judged against the
    request's whole snapshot: the one shown has ITEMS' lookup-grounded list taken out, so it no longer says whose
    labels ITEMS carries."""
    measured = []
    real = type(runtime.fitter).measure

    def measure(self, packet, snapshot, grants, card_style=None):
        measured.append(packet)
        return real(self, packet, snapshot, grants, card_style=card_style)

    monkeypatch.setattr(type(runtime.fitter), "measure", measure)
    runtime.search("how many items went to the depot?", _identity(SUPPLIER_RULED))
    assert [example.object_id for example in measured[-1].examples] == [ORDERS]


# --- the boundary: fingerprint, answer cache, history --------------------------------------------------------------------


def test_what_one_identity_was_shown_is_never_served_to_the_other(runtime, model):
    """A filter is part of the grants' fingerprint, the boundary the answer cache and the history are kept by: an
    answer computed for the free identity is not served from the cache to the filtered one, nor the reverse, and a turn
    answered while the free identity was shown a table's values is not carried into the filtered one's prompt. Each
    request renders its own cards: the free identity, asking after the filtered one, is shown everything again."""
    free_grants = runtime.authz.grants_for(_identity(FREE))
    ruled_grants = runtime.authz.grants_for(_identity(RULED))
    assert free_grants.objects == ruled_grants.objects and free_grants.fingerprint != ruled_grants.fingerprint

    first = runtime.ask("how many items?", _identity(FREE))
    turn = HistoryTurn(metrics=[], question="which orders await the desk?", sql=f"SELECT id FROM {ORDERS} WHERE status = "
                       f"'{HARVESTED[ORDERS]['code']}'", grant_fingerprint=first.grant_fingerprint)
    since = len(model.requests)
    ruled = runtime.ask("how many items?", _identity(RULED), history=[turn])
    assert not ruled.cached and ruled.grant_fingerprint == ruled_grants.fingerprint
    assert HARVESTED[ORDERS]["code"] not in _writer_prompts(model, since)

    again = runtime.ask("how many items?", _identity(FREE))
    assert again.cached  # its own answer, under its own fingerprint
    ruled_again = runtime.ask("how many items?", _identity(RULED))
    assert ruled_again.cached and ruled_again.grant_fingerprint == ruled_grants.fingerprint
    assert HARVESTED[ORDERS]["code"] in "\n".join(card["card"] for card in runtime.schema(_identity(FREE)))
    assert HARVESTED[ORDERS]["code"] not in "\n".join(card["card"] for card in runtime.schema(_identity(RULED)))


# --- the scoping itself --------------------------------------------------------------------------------------------------


def _column(snapshot: Snapshot, table: str, name: str = "status") -> Column:
    return next(c for c in snapshot.columns if c.object_id == table and c.name == name)


def _withheld_tables(snapshot: Snapshot, grants: GrantSet) -> list[str] | None:
    """The tables of `snapshot` a direct-mode request under `grants` is shown nothing enrichment read from, and is
    offered no example reading (`withheld_from`), sorted; None where the grants withhold nothing."""
    from mnemiq.semantic.withheld import withheld_from

    withheld = withheld_from(snapshot, grants)
    return None if withheld is None else sorted(t for t in {c.object_id for c in snapshot.columns} if withheld(t))


def test_grants_that_filter_no_row_read_the_snapshot_itself():
    """Grants that filter no row leave the snapshot as it is, whatever they grant, and where a lookup's join is not
    recorded (which grants filtering rows withhold)."""
    from mnemiq.semantic.withheld import filtered_scoped

    snapshot = _snapshot()
    unjoined = snapshot.model_copy(update={"relationships": []})
    for grants, served in ((GrantSet(frozenset(EVERY)), snapshot), (GrantSet(frozenset({ORDERS, ITEMS})), snapshot),
                           (GrantSet(frozenset(EVERY)), unjoined)):
        assert filtered_scoped(served, grants) is served and filtered_scoped(served, grants, shown=True) is served
        assert _withheld_tables(served, grants) is None


def test_a_filtered_table_loses_what_was_read_from_its_rows_and_only_that():
    """Code lists (certified ones too: values were harvested), schemes, descriptions, table facts and examples; in what
    is shown, the counts too. Names, types, classifications and comments stay; the snapshot itself is never changed."""
    from mnemiq.semantic.withheld import filtered_scoped

    snapshot = _snapshot()
    certified = snapshot.model_copy(update={"columns": [
        c.model_copy(update={"certified_fields": ["description", "coded_values"],
                             "coded_values": [CodedValue(code="C1", meaning="certified", source="certified")]})
        if (c.object_id, c.name) == (ORDERS, "status") else c for c in snapshot.columns]})
    grants = GrantSet(frozenset(EVERY), row_filters={ORDERS: "id > 0"})
    decided, shown = filtered_scoped(certified, grants), filtered_scoped(certified, grants, shown=True)
    for scoped in (decided, shown):
        held = _column(scoped, ORDERS)
        assert held.coded_values == [] and held.code_scheme is None and held.description is None
        assert (held.comment, held.data_type, held.semantic_type, held.pii_level) == (
            COMMENTS[ORDERS], "VARCHAR", "code", "none")
        assert [tf.object_id for tf in scoped.table_facts] == [ITEMS]
        assert [e.object_id for e in scoped.examples] == [ITEMS]
        for table in (ITEMS, SUPPLIERS):
            assert [c for c in scoped.columns if c.object_id == table] == [
                c for c in certified.columns if c.object_id == table]
    assert _column(decided, ORDERS, "amount").row_count == SIZES[ORDERS]
    assert (_column(shown, ORDERS, "amount").row_count, _column(shown, ORDERS, "note").null_count) == (None, None)
    assert _column(certified, ORDERS).coded_values  # never changed
    assert _withheld_tables(snapshot, grants) == [ORDERS]


def test_a_filter_keyed_in_another_case_or_a_withheld_table_withholds_alike():
    from mnemiq.authz.grants import rows_filtered
    from mnemiq.semantic.withheld import filtered_scoped

    snapshot = _snapshot()
    for grants in (GrantSet(frozenset(EVERY), row_filters={"ORDERS": "id > 0"}),
                   GrantSet(frozenset(EVERY), values_withheld=frozenset({ORDERS}))):
        assert rows_filtered(grants, ORDERS) and not values_shown(grants, ORDERS)
        assert not rows_filtered(grants, ITEMS) and values_shown(grants, ITEMS)
        assert _column(filtered_scoped(snapshot, grants), ORDERS).coded_values == []
        assert _column(filtered_scoped(snapshot, grants), ITEMS) == _column(snapshot, ITEMS)
    # The grant is `values_shown`'s other half: a table not granted is not shown, and no filter names it.
    assert not values_shown(GrantSet(frozenset({ORDERS})), ITEMS) and not rows_filtered(GrantSet(frozenset()), ITEMS)


def test_the_scoping_takes_out_only_what_a_row_filter_reaches_whatever_the_grants_give():
    """A table the grants do not give is left as the snapshot holds it where no filter reaches it: which tables a request
    is shown at all is the grant's to decide, where its cards, starters and examples are chosen, not the scoping's."""
    from mnemiq.semantic.withheld import filtered_scoped

    snapshot = _snapshot()
    grants = GrantSet(frozenset({ORDERS}), row_filters={ORDERS: "id > 0"})
    for scoped in (filtered_scoped(snapshot, grants), filtered_scoped(snapshot, grants, shown=True)):
        assert _column(scoped, ORDERS).coded_values == []
        for table in (ITEMS, SUPPLIERS):
            assert [c for c in scoped.columns if c.object_id == table] == [
                c for c in snapshot.columns if c.object_id == table], table
        assert [tf.object_id for tf in scoped.table_facts] == [ITEMS]
        assert [e.object_id for e in scoped.examples] == [ITEMS]
    assert _withheld_tables(snapshot, grants) == [ORDERS]


def test_a_table_is_withheld_by_its_name_whatever_the_snapshot_binds():
    """Withholding goes by the tables a filter reaches, not by the snapshot's bindings: with no binding at all, or one for
    the filtered table alone, a table no filter reaches keeps its content."""
    from mnemiq.semantic.withheld import filtered_scoped

    grants = GrantSet(frozenset(EVERY), row_filters={ORDERS: "id > 0"})
    whole = _snapshot()
    for bindings in ([], [b for b in whole.source_bindings if b.object_id == ORDERS]):
        snapshot = whole.model_copy(update={"source_bindings": bindings})
        scoped = filtered_scoped(snapshot, grants, shown=True)
        assert _column(scoped, ORDERS).coded_values == [] and _column(scoped, ITEMS) == _column(snapshot, ITEMS)
        assert [tf.object_id for tf in scoped.table_facts] == [ITEMS]
        assert [e.object_id for e in scoped.examples] == [ITEMS]
        assert _withheld_tables(snapshot, grants) == [ORDERS]


def test_a_lookup_whose_join_is_not_recorded_withholds_its_table_from_grants_that_filter_rows():
    """A code list grounded from a lookup table whose join the snapshot records nowhere cannot say whose labels it
    carries: grants filtering any table's rows are shown none of its table's harvested content, nor an example reading
    it. A table holding no such list, that no filter names, keeps its own."""
    from mnemiq.semantic.withheld import filtered_scoped, unjoined_lookups

    snapshot = _snapshot().model_copy(update={"relationships": []})
    assert unjoined_lookups(snapshot) == [ITEMS] and unjoined_lookups(_snapshot()) == []
    grants = GrantSet(frozenset(EVERY), row_filters={ORDERS: "id > 0"})
    scoped = filtered_scoped(snapshot, grants, shown=True)
    for table in (ORDERS, ITEMS):
        assert _column(scoped, table).coded_values == [] and _column(scoped, table).description is None, table
    assert _column(scoped, ITEMS, "supplier_id").coded_values == []
    assert [c for c in scoped.columns if c.object_id == SUPPLIERS] == [
        c for c in snapshot.columns if c.object_id == SUPPLIERS]
    assert scoped.table_facts == [] and scoped.examples == []
    assert _withheld_tables(snapshot, grants) == [ITEMS, ORDERS]


# --- a snapshot merged from several sources ------------------------------------------------------------------------------

SHOP, DESK, TICKETS = "shop", "desk", "tickets"


def _desk() -> Snapshot:
    """A second source's snapshot: one table, whose status column carries a code list of its own."""
    return Snapshot(version="v2", source_id=DESK, created_at="t", jobs=[_discovered(DESK)], columns=[
        _plain(TICKETS, "id", "INTEGER", semantic_type="identifier", row_count=2, distinct_count=2, null_count=0),
        _plain(TICKETS, "status", "VARCHAR", semantic_type="code", row_count=2, distinct_count=1, null_count=0,
               coded_values=[CodedValue(code="WAITING_ON_DESK", meaning="queued", source="correlated")])],
        source_bindings=[SourceBinding(id=f"sb:{TICKETS}", source_id=DESK, object_id=TICKETS, source_object=TICKETS,
                                       binding_type="table")])


def _specs(tmp_path=None) -> list:
    from mnemiq.config import SourceSpec

    return [SourceSpec(id=source, kind="sqlite", target=str(tmp_path / f"{source}.db") if tmp_path else source,
                       catalog=source, schema="main") for source in (SHOP, DESK)]


def _q(table: str, catalog: str = SHOP) -> str:
    return f"{catalog}.{table}"


def test_a_merged_snapshot_reads_each_lookup_as_its_own_source_joins_it():
    """Merged, each source's lookups are read as that source's own snapshot joins them (`FederatedSnapshot.lookups`):
    a filter on the lookup table withholds the table carrying its labels, and a filter anywhere else does not. A
    source's lookup with no join recorded is carried as one, and withheld."""
    from mnemiq.semantic.federation import merge_snapshots
    from mnemiq.semantic.withheld import filtered_scoped, unjoined_lookups

    merged = merge_snapshots(list(zip(_specs(), [_snapshot(), _desk()])))
    assert merged.lookups == {_q(ITEMS): [_q(SUPPLIERS)]} and unjoined_lookups(merged) == []
    every = frozenset(c.object_id for c in merged.columns)

    def table(snapshot: Snapshot, name: str) -> list[Column]:
        return [c for c in snapshot.columns if c.object_id == name]

    for filtered, withheld in ((_q(ORDERS), {_q(ORDERS)}), ("SHOP.SUPPLIERS", {_q(ITEMS), _q(SUPPLIERS)}),
                               (_q(TICKETS, DESK), {_q(TICKETS, DESK)})):
        grants = GrantSet(every, row_filters={filtered: "id > 0"})
        scoped = filtered_scoped(merged, grants, shown=True)
        for name in every:
            if name in withheld:
                assert all(not c.coded_values and c.row_count is None for c in table(scoped, name)), (filtered, name)
            else:
                assert table(scoped, name) == table(merged, name), (filtered, name)
        assert set(_withheld_tables(merged, grants)) == withheld, filtered

    unjoined = merge_snapshots(list(zip(_specs(), [_snapshot().model_copy(update={"relationships": []}), _desk()])))
    assert unjoined.lookups == {_q(ITEMS): [None]} and unjoined_lookups(unjoined) == [_q(ITEMS)]
    scoped = filtered_scoped(unjoined, GrantSet(every, row_filters={_q(TICKETS, DESK): "id > 0"}))
    assert _column(scoped, _q(ITEMS)).coded_values == [] and _column(scoped, _q(ORDERS)) == _column(unjoined, _q(ORDERS))


def _federated_deployment(tmp_path, model: StubModel) -> Settings:
    """Two SQLite sources served merged: SHOP, the three tables above, and DESK. Each source's snapshot is saved and the
    merged one indexed as `mnemiq build` does for a deployment of several sources (`build_federated_snapshot`)."""
    import sqlite3

    from mnemiq.store.federated_build import build_federated_snapshot

    specs = _specs(tmp_path)
    shop = sqlite3.connect(specs[0].target)
    shop.execute(f"CREATE TABLE {ORDERS} (id INTEGER, status TEXT, amount INTEGER, note TEXT)")
    shop.execute(f"CREATE TABLE {ITEMS} (id INTEGER, status TEXT, amount INTEGER, note TEXT, supplier_id INTEGER)")
    shop.execute(f"CREATE TABLE {SUPPLIERS} (id INTEGER, name TEXT)")
    shop.commit()
    shop.close()
    desk = sqlite3.connect(specs[1].target)
    desk.execute(f"CREATE TABLE {TICKETS} (id INTEGER, status TEXT)")
    desk.commit()
    desk.close()
    every = [_q(ORDERS), _q(ITEMS), _q(SUPPLIERS), _q(TICKETS, DESK)]
    policy = {"roles": {FREE: {"read": every}, RULED: {"read": every, "row_filters": {_q(ORDERS): "id > 0"}},
                        SUPPLIER_RULED: {"read": every, "row_filters": {_q(SUPPLIERS): "id > 0"}}}}
    (tmp_path / "sources.json").write_text(json.dumps([
        {"id": spec.id, "kind": spec.kind, "target": spec.target, "catalog": spec.catalog, "schema": spec.schema}
        for spec in specs]))
    (tmp_path / "authz.json").write_text(json.dumps(policy))
    settings = Settings(acme_data_dir=None, llm_base_url=model.url, llm_api_key="stub-key", llm_model="stub-model",
                        sources_path=str(tmp_path / "sources.json"), store_path=str(tmp_path / "store.duckdb"),
                        authz_path=str(tmp_path / "authz.json"), answer_log_path="off", llm_window_check=False)
    store = init_store(settings.store_path)
    pairs = list(zip(specs, [_snapshot(), _desk()]))
    for _, snapshot in pairs:
        save_snapshot(store, snapshot)
    build_federated_snapshot(store, pairs, LLMEmbedder(settings))
    store.close()
    return settings


def test_a_deployment_of_several_sources_withholds_by_each_sources_own_lookups(tmp_path, model):
    """Served merged, through the runtime's schema door: an identity filtering SHOP's orders is shown SHOP's items whole,
    its supplier labels included, as the unfiltered identity is; one filtering SHOP's suppliers is shown none of the
    items' harvested content, and the orders whole."""
    runtime = build_runtime(_federated_deployment(tmp_path, model))
    cards = {role: runtime.schema(_identity(role)) for role in (FREE, RULED, SUPPLIER_RULED)}
    assert _card(cards[RULED], _q(ITEMS)) == _card(cards[FREE], _q(ITEMS))
    for word in [*_harvested_words(ITEMS), SUPPLIER_LABEL]:
        assert word in _card(cards[RULED], _q(ITEMS)), word
        assert word not in _card(cards[SUPPLIER_RULED], _q(ITEMS)), word
    for word in _harvested_words(ORDERS):
        assert word not in _card(cards[RULED], _q(ORDERS)), word
        assert word in _card(cards[SUPPLIER_RULED], _q(ORDERS)), word
    assert _card(cards[SUPPLIER_RULED], _q(ORDERS)) == _card(cards[FREE], _q(ORDERS))


def test_where_the_snapshot_says_no_value_was_harvested_certified_meaning_stays():
    """A snapshot whose own record says enrichment harvested no value (one made for Superset mode on Oracle) is scoped
    as Superset mode scopes it: what is shown keeps what a person certified, and the snapshot decided with is the
    served one."""
    from mnemiq.semantic.withheld import filtered_scoped
    from tests.superset_shared import _oracle_job

    snapshot = _snapshot()
    unharvested = snapshot.model_copy(update={"jobs": [*snapshot.jobs, _oracle_job(values="not harvested")], "columns": [
        c.model_copy(update={"certified_fields": ["description"],
                             "coded_values": [CodedValue(code="C1", meaning="certified", source="certified"),
                                              *c.coded_values]})
        if (c.object_id, c.name) == (ORDERS, "status") else c for c in snapshot.columns]})
    grants = GrantSet(frozenset(EVERY), row_filters={ORDERS: "id > 0"})
    assert filtered_scoped(unharvested, grants) is unharvested
    held = _column(filtered_scoped(unharvested, grants, shown=True), ORDERS)
    assert [cv.code for cv in held.coded_values] == ["C1"] and held.description == HARVESTED[ORDERS]["description"]
    assert held.code_scheme is None and held.row_count is None


# --- the eval door -------------------------------------------------------------------------------------------------------


def test_the_eval_door_shows_the_writer_what_the_product_door_does(tmp_path, model, monkeypatch, answered, fitted):
    """A governed eval arm asks with grants that filter a table: the eval's `ask` must put before the model what
    `Runtime.ask` does, and decide with the snapshot it decides with, or it measures an engine the product does not
    run."""
    import mnemiq.eval.engine as engine

    settings = _deployment(tmp_path, model)
    snapshot = _snapshot()
    monkeypatch.setattr(engine, "build_indexes", lambda con, *a, **k: build_indexes(con, snapshot, LLMEmbedder(settings)))
    adapter = build_runtime(settings).adapter
    ask, _ = engine.build_engine(snapshot, adapter=adapter, settings=settings,
                                 grants=GrantSet(frozenset(EVERY)))
    ask("how many items?", grants=GrantSet(frozenset(EVERY), row_filters={ORDERS: "id > 0"}))
    prompt = _writer_prompts(model)
    for word in [*_harvested_words(ORDERS), HARVESTED[ORDERS]["fact"], HARVESTED[ORDERS]["question"]]:
        assert word not in prompt, word
    for word in [*_harvested_words(ITEMS), HARVESTED[ITEMS]["fact"]]:
        assert word in prompt, word
    assert prompt.count(ENTIRELY_NULL) == 1
    decided = answered[-1]["snapshot"]
    assert _column(decided, ORDERS).coded_values == [] and _column(decided, ORDERS, "amount").row_count == SIZES[ORDERS]
    assert fitted and _shows_no_orders_row(fitted[-1])


def test_the_eval_door_holds_back_the_example_of_a_table_carrying_a_filtered_tables_labels(tmp_path, model,
                                                                                          monkeypatch):
    """A governed eval arm filtering SUPPLIERS, whose labels ITEMS' code list carries: the eval's `ask` puts before the
    writer neither ITEMS' example nor anything read from its rows, as the product door does, and ORDERS' example, which
    no filter reaches. Its examples are judged against the whole snapshot, not the one it shows."""
    import mnemiq.eval.engine as engine

    settings = _deployment(tmp_path, model)
    snapshot = _snapshot()
    monkeypatch.setattr(engine, "build_indexes", lambda con, *a, **k: build_indexes(con, snapshot, LLMEmbedder(settings)))
    ask, _ = engine.build_engine(snapshot, adapter=build_runtime(settings).adapter, settings=settings,
                                 grants=GrantSet(frozenset(EVERY)))
    ask("how many items went to the depot?", grants=GrantSet(frozenset(EVERY), row_filters={SUPPLIERS: "id > 0"}))
    prompt = _writer_prompts(model)
    for word in [HARVESTED[ITEMS]["question"], *_harvested_words(ITEMS), SUPPLIER_LABEL]:
        assert word not in prompt, word
    assert HARVESTED[ORDERS]["question"] in prompt


# --- the log, when a snapshot is loaded ---------------------------------------------------------------------------------

UNJOINED = "whose join this snapshot records nowhere"


def _unjoined_lines(caplog) -> list[str]:
    return [record.getMessage() for record in caplog.records if UNJOINED in record.getMessage()]


def test_a_loaded_snapshot_names_once_each_table_its_unjoined_lookup_withholds(tmp_path, model, caplog):
    """A snapshot whose lookup-grounded code list has no join recorded is named in the log once, when it is loaded: the
    table, never a value, and that it is withheld from every identity with a row filter. The requests that follow say
    nothing more, and a snapshot whose every lookup is joined says nothing."""
    (tmp_path / "unjoined").mkdir()
    (tmp_path / "joined").mkdir()
    with caplog.at_level(logging.WARNING):
        runtime = build_runtime(_deployment(tmp_path / "unjoined", model,
                                            _snapshot().model_copy(update={"relationships": []})))
        runtime.schema(_identity(RULED))
        runtime.ask("how many items?", _identity(RULED))
        runtime.ask("how many items?", _identity(FREE))
    lines = _unjoined_lines(caplog)
    assert len(lines) == 1, lines
    assert lines[0].startswith(f"{ITEMS}: ") and "every identity whose grants filter any table's rows" in lines[0]
    for word in [SUPPLIER_LABEL, "9", *_harvested_words(ITEMS)]:
        assert word not in lines[0], word
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        build_runtime(_deployment(tmp_path / "joined", model))
    assert _unjoined_lines(caplog) == []


def test_a_snapshot_swapped_in_is_checked_again_once(monkeypatch, caplog):
    """`reload_if_stale` installs a newer snapshot: its unjoined lookups are named once, on the swap, and not again by
    a reload that finds nothing new."""
    from mnemiq.runtime import Runtime

    class _Settings:
        control_dsn = "postgresql://x"
        ack_advisories = ""

    rt = Runtime.__new__(Runtime)
    rt.settings, rt.con, rt.authz = _Settings(), object(), None
    rt.snapshot, rt.loaded_versions = _snapshot(), {SOURCE_ID: "v1"}
    rt.__post_init__()  # built without its constructor: finish it as the constructor does
    unjoined = _snapshot().model_copy(update={"relationships": []})
    monkeypatch.setattr("mnemiq.runtime.load_current_snapshot", lambda _s, _c: (unjoined, {SOURCE_ID: "v2"}))
    monkeypatch.setattr("mnemiq.runtime._warn_prompt_window", lambda *a, **k: None)
    with caplog.at_level(logging.WARNING):
        assert rt.reload_if_stale() is unjoined
        assert rt.reload_if_stale() is unjoined  # the same version again: nothing new loaded
    lines = _unjoined_lines(caplog)
    assert len(lines) == 1 and lines[0].startswith(f"{ITEMS}: "), lines


def test_a_snapshot_the_check_cannot_read_never_stops_a_swap(monkeypatch, caplog):
    """The line is advisory: a snapshot it cannot be worked out for is said, and the swap, on a user's request, goes
    on."""
    from mnemiq.runtime import Runtime

    class _Settings:
        control_dsn = "postgresql://x"
        ack_advisories = ""

    def unreadable(snapshot):
        raise ValueError("a snapshot the check cannot read")

    rt = Runtime.__new__(Runtime)
    rt.settings, rt.con, rt.authz = _Settings(), object(), None
    rt.snapshot, rt.loaded_versions = _snapshot(), {SOURCE_ID: "v1"}
    rt.__post_init__()  # built without its constructor: finish it as the constructor does
    new = _snapshot().model_copy(update={"relationships": []})
    monkeypatch.setattr("mnemiq.runtime.load_current_snapshot", lambda _s, _c: (new, {SOURCE_ID: "v2"}))
    monkeypatch.setattr("mnemiq.runtime._warn_prompt_window", lambda *a, **k: None)
    monkeypatch.setattr("mnemiq.runtime.unjoined_lookups", unreadable)
    with caplog.at_level(logging.WARNING):
        try:
            rt.reload_if_stale()
        except Exception as exc:
            raise AssertionError(f"the swap raised {exc!r}") from exc
    assert rt.snapshot is new
    assert "lookup-grounded code lists were not checked for a recorded join" in caplog.text


# --- the prompt-window check, at boot and on a swap --------------------------------------------------------------------

# A policy whose one role filters ORDERS: the window check measures that role alone.
ONLY_RULED = {"roles": {RULED: {"read": EVERY, "row_filters": {ORDERS: "id > 0"}}}}
# One whose one role filters SUPPLIERS, whose labels ITEMS' code list carries.
ONLY_SUPPLIER_RULED = {"roles": {SUPPLIER_RULED: {"read": EVERY, "row_filters": {SUPPLIERS: "id > 0"}}}}


@pytest.fixture
def tokenized(monkeypatch):
    """Every body the prompt-window check sent to the endpoint's /tokenize, to be counted there."""
    bodies: list[dict] = []
    real = StubModel._tokenize

    def capture(self, body):
        bodies.append(body)
        return real(self, body)

    monkeypatch.setattr(StubModel, "_tokenize", capture)
    return bodies


def _read_from_rows(table: str) -> list[str]:
    return [*_harvested_words(table), HARVESTED[table]["fact"], HARVESTED[table]["question"]]


@pytest.mark.parametrize(("policy", "withheld", "shown"), [(ONLY_RULED, ORDERS, ITEMS),
                                                            (ONLY_SUPPLIER_RULED, ITEMS, ORDERS)],
                         ids=["filtering ORDERS", "filtering SUPPLIERS, whose labels ITEMS carries"])
def test_the_window_check_sends_the_endpoint_only_what_a_filtered_role_is_shown(tmp_path, model, tokenized, policy,
                                                                               withheld, shown):
    """At boot the window check sends the largest prompt each role could send to the endpoint, to be counted there. For
    a role filtering a table, that prompt holds nothing enrichment read from its rows, nor from the rows of a table whose
    code list carries its labels, as that role's own questions send none of it; what the role is shown of the other
    table, its example included, is all there."""
    build_runtime(_deployment(tmp_path, model, policy=policy, llm_window_check=True))
    assert tokenized, "the window was not counted"
    sent = json.dumps(tokenized)
    for word in _read_from_rows(withheld):
        assert word not in sent, word
    for word in _read_from_rows(shown):
        assert word in sent, word


def test_a_snapshot_swapped_in_is_counted_as_a_filtered_role_is_shown_it(tmp_path, model, tokenized, monkeypatch):
    """The window is counted again when a newer snapshot is swapped in, and from what the role is shown of it."""
    runtime = build_runtime(_deployment(tmp_path, model, policy=ONLY_RULED, llm_window_check=True))
    tokenized.clear()
    swapped = _snapshot().model_copy(update={"columns": [
        c.model_copy(update={"coded_values": [CodedValue(code="HELD_SINCE_THE_SWAP", meaning="held anew",
                                                         source="correlated")]})
        if (c.object_id, c.name) == (ORDERS, "status") else c for c in _snapshot().columns]})
    runtime.settings = runtime.settings.model_copy(update={"control_dsn": "postgresql://x"})
    monkeypatch.setattr("mnemiq.runtime.load_current_snapshot", lambda _s, _c: (swapped, {SOURCE_ID: "v2"}))
    assert runtime.reload_if_stale() is swapped
    assert tokenized, "the window was not counted again on the swap"
    sent = json.dumps(tokenized)
    for word in ["HELD_SINCE_THE_SWAP", "held anew", HARVESTED[ORDERS]["fact"], HARVESTED[ORDERS]["question"]]:
        assert word not in sent, word
    for word in _read_from_rows(ITEMS):
        assert word in sent, word


# --- the examples' count --------------------------------------------------------------------------------------------------


def test_with_room_for_one_example_a_filtered_role_is_offered_one_it_may_be_shown(tmp_path, model, answered,
                                                                                 monkeypatch):
    """Retrieval leaves out the examples of tables a request is withheld from before it cuts them to its count. With
    room for one, an identity filtering SUPPLIERS, asking about the depot, is offered ORDERS' example, where the nearest
    one, ITEMS', would have taken the room and then been held back, leaving none; and the table-search check measures
    the same. The identity with no filter is offered ITEMS', the nearest."""
    runtime = build_runtime(_deployment(tmp_path, model, retrieval_k=1))
    question = "how many items went to the depot?"
    runtime.ask(question, _identity(FREE))
    assert [e.object_id for e in answered[-1]["packet"].examples] == [ITEMS]
    runtime.ask(question, _identity(SUPPLIER_RULED))
    assert [e.object_id for e in answered[-1]["packet"].examples] == [ORDERS]
    measured = []
    real = type(runtime.fitter).measure

    def measure(self, packet, snapshot, grants, card_style=None):
        measured.append(packet)
        return real(self, packet, snapshot, grants, card_style=card_style)

    monkeypatch.setattr(type(runtime.fitter), "measure", measure)
    runtime.search(question, _identity(SUPPLIER_RULED))
    assert [e.object_id for e in measured[-1].examples] == [ORDERS]


# --- views ------------------------------------------------------------------------------------------------------------

HIDDEN_CODE, SHOWN_CODE, REGION_CODE = "HIDDEN_ESCALATED", "VISIBLE_OPEN", "NORTH_REGION"
VIEW_OBJECTS = ["orders", "orders_v", "orders_vv", "regions", "regions_v"]
VIEW_POLICY = {"roles": {FREE: {"read": VIEW_OBJECTS},
                         RULED: {"read": VIEW_OBJECTS, "row_filters": {"orders": "id <= 10"}}}}


def _notes_quoting_values(request):
    """Column notes as a model writes them from the notes prompt: each column's description quotes the values the
    prompt showed it, so a description carries what enrichment read from rows."""
    from mnemiq.enrichment.prompts import system_prompt

    messages = request.get("messages", [])
    if not messages or messages[0].get("content") != system_prompt():
        return None
    columns, listing = [], False
    for line in messages[-1]["content"].splitlines():
        if line == "COLUMNS:":
            listing = True
            continue
        if listing and not line.startswith("- "):
            break
        if listing:
            name = line[2:].split(" (", 1)[0]
            seen = line.split("observed values: [", 1)[1].split("]", 1)[0] if "observed values: [" in line else None
            columns.append({"name": name, "description": f"one of {seen}" if seen else "recorded",
                            "semantic_type": None, "pii_level": "none", "code_meanings": {}})
    return json.dumps({"columns": columns})


@pytest.fixture
def view_deployment(tmp_path):
    """A DuckDB source enriched and built as `mnemiq enrich` and `mnemiq build` do: ORDERS, whose status a row filter
    hides half of; a view over it and a view over that view; REGIONS and a view over it, which no filter reaches."""
    from mnemiq.cli import _cmd_build, _cmd_enrich

    with StubModel(_notes_quoting_values, sql="SELECT COUNT(*) AS n FROM regions_v") as stub:
        con = duckdb.connect(str(tmp_path / "source.duckdb"))
        con.execute("CREATE TABLE orders (id INTEGER, status VARCHAR, amount INTEGER)")
        con.execute(f"INSERT INTO orders SELECT i, CASE WHEN i <= 10 THEN '{SHOWN_CODE}' ELSE '{HIDDEN_CODE}' END, i "
                    "FROM range(1, 21) t(i)")
        con.execute("CREATE VIEW orders_v AS SELECT id, status FROM orders")
        con.execute("CREATE VIEW orders_vv AS SELECT * FROM orders_v")
        con.execute("CREATE TABLE regions (id INTEGER, code VARCHAR)")
        con.execute(f"INSERT INTO regions SELECT i, CASE WHEN i % 2 = 0 THEN '{REGION_CODE}' ELSE 'SOUTH_REGION' END "
                    "FROM range(1, 21) t(i)")
        con.execute("CREATE VIEW regions_v AS SELECT id, code FROM regions")
        con.close()
        (tmp_path / "sources.json").write_text(json.dumps([{"id": SOURCE_ID, "kind": "duckdb",
                                                            "target": str(tmp_path / "source.duckdb"),
                                                            "catalog": "src", "schema": "main", "trust_views": True}]))
        (tmp_path / "authz.json").write_text(json.dumps(VIEW_POLICY))
        settings = Settings(acme_data_dir=None, llm_base_url=stub.url, llm_api_key="stub-key", llm_model="stub-model",
                            sources_path=str(tmp_path / "sources.json"), store_path=str(tmp_path / "store.duckdb"),
                            authz_path=str(tmp_path / "authz.json"), answer_log_path="off", llm_window_check=False)
        assert _cmd_enrich(settings) == 0 and _cmd_build(settings) == 0
        yield build_runtime(settings), stub


def test_a_view_over_a_filtered_table_shows_nothing_read_from_its_rows_on_every_door(view_deployment, caplog):
    """Enrichment read the views' rows past the filter too, so a view whose definition reads the filtered table, and a
    view over that view, show a filtered identity none of it: on the schema view, the scope view, its starters and the
    writer's prompt, as the table itself. A view over a table no filter reaches is shown as to the identity with no
    filter, and that identity is shown every view whole. Working that out refuses no statement, so it says nothing in
    the operator's log."""
    runtime, model = view_deployment
    snapshot = runtime.snapshot
    assert {v.object_id for v in snapshot.views} == {"orders_v", "orders_vv", "regions_v"}
    assert HIDDEN_CODE in [cv.code for c in snapshot.columns if c.object_id == "orders_vv" for cv in c.coded_values]

    def doors(role: str) -> dict[str, dict[str, str]]:
        scope = TestClient(build_app(runtime, _identity(role))).get("/v1/schema").json()
        assert not any(HIDDEN_CODE in starter for starter in scope["starters"])
        return {name: {card["object_id"]: card["card"] for card in cards} for name, cards in (
            ("runtime.schema", runtime.schema(_identity(role))), ("mcp get_schema", _mcp_schema(runtime, role)),
            ("http /v1/schema", scope["tables"]))}

    with caplog.at_level(logging.WARNING):
        free, ruled = doors(FREE), doors(RULED)
    assert "refused" not in caplog.text
    grants = GrantSet(frozenset(VIEW_OBJECTS))
    whole = {card.object_id: card.text for card in build_cards(snapshot, policy=build_access_policy(snapshot, grants))}
    for door, cards in ruled.items():
        for name in ("orders", "orders_v", "orders_vv"):
            for word in (HIDDEN_CODE, SHOWN_CODE, "one of"):
                assert word not in cards[name], (door, name, word)
        assert REGION_CODE in cards["regions_v"] and cards["regions_v"] == free[door]["regions_v"], door
        assert free[door] == whole, door
    since = len(model.requests)
    runtime.ask("how many escalated orders are there?", _identity(RULED))
    prompt = _writer_prompts(model, since)
    assert HIDDEN_CODE not in prompt and SHOWN_CODE not in prompt and REGION_CODE in prompt
    since = len(model.requests)
    runtime.ask("how many escalated orders are there?", _identity(FREE))
    assert HIDDEN_CODE in _writer_prompts(model, since)


def _with_views(views: list[tuple[str, str]], *, discovery: str | None = "done") -> Snapshot:
    """`_snapshot()` with views over its tables: each (name, definition) a view with a coded status column of its own,
    as enrichment profiles a view, and the snapshot's record of its view discovery (`discovery`: its status, or None
    for none recorded)."""
    from mnemiq.contract.semantic import ViewDefinition

    snapshot = _snapshot()
    columns = [_plain(name, "status", "VARCHAR", semantic_type="code", row_count=5, distinct_count=1, null_count=0,
                      coded_values=[CodedValue(code=f"{name.upper()}_CODE", meaning="read", source="correlated")])
               for name, _ in views]
    jobs = [] if discovery is None else [_discovered(SOURCE_ID, discovery)]
    return snapshot.model_copy(update={
        "columns": [*snapshot.columns, *columns], "jobs": jobs,
        "views": [ViewDefinition(object_id=name, definition=f"CREATE VIEW {name} AS {body}", dialect="duckdb")
                  for name, body in views],
        "source_bindings": [*snapshot.source_bindings, *(
            SourceBinding(id=f"sb:{name}", source_id=SOURCE_ID, object_id=name, source_object=name,
                          binding_type="table") for name, _ in views)]})


def test_a_view_is_withheld_where_its_lineage_reaches_a_filtered_table_as_the_deciders_read_it():
    """Read as the deciders' view guard reads a view (`check_views`): a view over the filtered table, a view over that
    view, and a view whose definition cannot be read are withheld from an identity filtering ORDERS; a view over a table
    no filter reaches is not, and neither is anything from an identity with no filter. A table whose lookup-grounded
    code list joins a withheld view is withheld with it."""
    snapshot = _with_views([("orders_v", f"SELECT id, status FROM {ORDERS}"), ("orders_vv", "SELECT * FROM orders_v"),
                            ("items_v", f"SELECT id, status FROM {ITEMS}"), ("broken_v", "SELECT FROM WHERE (")])
    ruled = GrantSet(frozenset(c.object_id for c in snapshot.columns), row_filters={ORDERS: "id > 0"})
    assert _withheld_tables(snapshot, ruled) == ["broken_v", ORDERS, "orders_v", "orders_vv"]
    assert _withheld_tables(snapshot, GrantSet(ruled.objects)) is None
    # The same snapshot under another filter: worked out for that filter, never the one read before.
    items_ruled = GrantSet(ruled.objects, row_filters={ITEMS: "id > 0"})
    assert _withheld_tables(snapshot, items_ruled) == ["broken_v", ITEMS, "items_v"]
    # SUPPLIERS' labels on ITEMS' code list come through a view over the filtered ORDERS: ITEMS is withheld with it.
    through = snapshot.model_copy(update={"relationships": [
        Relationship(id="r-view", **{"from": ITEMS}, to="orders_v", cardinality="many_to_one",
                     join_keys=[JoinKey(left="supplier_id", right="id")])]})
    assert ITEMS in _withheld_tables(through, ruled)


def test_where_the_views_cannot_be_known_whole_a_filtered_identity_is_shown_none_of_what_they_hold():
    """Where no view's lineage can be read, the snapshot's view discovery having failed or no discovery being recorded
    at all, any object may be a view over a filtered table: an identity with a row filter is shown nothing enrichment
    read from any object, the two alike. Where discovery ran, only what a filter reaches is withheld."""
    views = [("items_v", f"SELECT id, status FROM {ITEMS}")]
    every = frozenset({ORDERS, ITEMS, SUPPLIERS, "items_v"})
    ruled = GrantSet(every, row_filters={ORDERS: "id > 0"})
    assert _withheld_tables(_with_views(views, discovery="failed"), ruled) == sorted(every)
    assert _withheld_tables(_with_views(views, discovery=None), ruled) == sorted(every)
    assert _withheld_tables(_with_views(views, discovery="done"), ruled) == [ORDERS]


# --- a snapshot that records no discovery of its views ------------------------------------------------------------------


def _undiscovered(snapshot: Snapshot) -> Snapshot:
    """`snapshot` as one whose enrichment recorded no discovery of its views: it knows no view."""
    return snapshot.model_copy(update={"jobs": [j for j in snapshot.jobs if j.id != "discover:views"], "views": []})


def _schema_doors(runtime, role: str) -> tuple[dict[str, dict[str, str]], list[str]]:
    """Each object's card on every door the schema is read through, by door, and the opening screen's starters."""
    scope = TestClient(build_app(runtime, _identity(role))).get("/v1/schema").json()
    return ({door: {card["object_id"]: card["card"] for card in cards} for door, cards in (
        ("runtime.schema", runtime.schema(_identity(role))), ("mcp get_schema", _mcp_schema(runtime, role)),
        ("http /v1/schema", scope["tables"]))}, scope["starters"])


def test_a_snapshot_recording_no_view_discovery_shows_a_filtered_identity_nothing_read_from_rows(view_deployment):
    """A snapshot that records no discovery of its views cannot say which of its objects are views, nor what any view
    reads: any may be a view over the filtered table, so no view's lineage can be read. It is read as one whose
    discovery failed: an identity with a row filter is shown nothing enrichment read from any object's rows, on the
    schema view, the scope view, its starters and the writer's prompt, the views over unfiltered tables included. The
    identity with no filter is shown every card as rendered from the whole snapshot."""
    runtime, model = view_deployment
    undiscovered = _undiscovered(runtime.snapshot)
    runtime.snapshot = undiscovered
    read_from_rows = (HIDDEN_CODE, SHOWN_CODE, REGION_CODE, "SOUTH_REGION", "one of")
    doors, starters = _schema_doors(runtime, RULED)
    for door, cards in doors.items():
        assert set(cards) == set(VIEW_OBJECTS), door
        for name, card in cards.items():
            for word in read_from_rows:
                assert word not in card, (door, name, word)
    assert not any(word in starter for starter in starters for word in read_from_rows)
    since = len(model.requests)
    runtime.ask("how many escalated orders are there?", _identity(RULED))
    prompt = _writer_prompts(model, since)
    for word in read_from_rows[:-1]:  # the codes: the writer's own instructions say "one of"
        assert word not in prompt, word
    whole = {card.object_id: card.text for card in build_cards(
        undiscovered, policy=build_access_policy(undiscovered, GrantSet(frozenset(VIEW_OBJECTS))))}
    free, _ = _schema_doors(runtime, FREE)
    for door, cards in free.items():
        assert cards == whole, door
    since = len(model.requests)
    runtime.ask("how many escalated orders are there?", _identity(FREE))
    assert HIDDEN_CODE in _writer_prompts(model, since) and REGION_CODE in _writer_prompts(model, since)


def test_a_snapshot_recording_no_view_discovery_is_counted_and_retrieved_from_as_its_filtered_role_is_shown_it(
        tmp_path, model, tokenized, answered):
    """The window check counts, and retrieval draws its examples from, what a filtered role is shown of a snapshot that
    records no discovery of its views: nothing enrichment read from any object's rows, the database's own comments
    still there, and no example. The identity with no filter is offered examples as before."""
    undiscovered = _undiscovered(_snapshot())
    (tmp_path / "window").mkdir()
    (tmp_path / "ask").mkdir()
    build_runtime(_deployment(tmp_path / "window", model, undiscovered, policy=ONLY_RULED, llm_window_check=True))
    assert tokenized, "the window was not counted"
    sent = json.dumps(tokenized)
    assert COMMENTS[ORDERS] in sent and COMMENTS[ITEMS] in sent
    for table in (ORDERS, ITEMS):
        for word in _read_from_rows(table):
            assert word not in sent, word
    runtime = build_runtime(_deployment(tmp_path / "ask", model, undiscovered))
    runtime.ask("how many items went to the depot?", _identity(RULED))
    assert answered[-1]["packet"].examples == []
    runtime.ask("how many items went to the depot?", _identity(FREE))
    assert answered[-1]["packet"].examples


# --- the metric step's offer ------------------------------------------------------------------------------------------

# A station name only the rows a filter on STATION_BASE hides hold, in the value index under the `station` dimension.
HIDDEN_STATION = "STATION_ONLY_IN_HIDDEN_ROWS"


def _plant(through: str) -> Snapshot:
    """The metric tests' plant (`tests.metrics.conftest`), its views discovered, with STATION_BASE beside STATION, which
    the `station` dimension reads: STATION a view over STATION_BASE (`view`), or a table whose station-name code list
    was grounded from STATION_BASE's labels across a recorded join (`lookup`)."""
    from mnemiq.contract.semantic import ViewDefinition
    from tests.metrics.conftest import snapshot as plant

    snapshot = plant()
    base = [Column(id=f"station_base.{name}", object_id="station_base", name=name, data_type=kind)
            for name, kind in (("station_id", "integer"), ("station_name", "text"))]
    update: dict = {"columns": [*snapshot.columns, *base], "jobs": [_discovered(snapshot.source_id)]}
    if through == "view":
        update["views"] = [ViewDefinition(object_id="station", dialect="duckdb", definition=(
            "CREATE VIEW station AS SELECT station_id, station_name FROM station_base"))]
        coded = ("station_name", CodedValue(code=HIDDEN_STATION, meaning=None, source="correlated"))
    else:
        update["relationships"] = [*snapshot.relationships, Relationship(
            id="station_lookup", **{"from": "station"}, to="station_base", cardinality="many_to_one",
            join_keys=[JoinKey(left="station_id", right="station_id")])]
        coded = ("station_id", CodedValue(code="1", meaning=HIDDEN_STATION, source="lookup"))
    update["columns"] = [column.model_copy(update={"coded_values": [coded[1]]})
                         if (column.object_id, column.name) == ("station", coded[0]) else column
                         for column in update["columns"]]
    return snapshot.model_copy(update=update)


@pytest.mark.parametrize("through", ["view", "lookup"])
def test_the_metric_step_is_offered_no_value_of_a_dimension_its_request_is_withheld_from(through):
    """The metric step's prompt lists each offered dimension's values from the value index, which read every row. A
    request filtering STATION_BASE is shown nothing read from the rows of STATION, a view over it or a table carrying
    its labels, and the step is offered none of STATION's values either: by the packet's `withheld`, the one predicate
    retrieval was handed, not by the filter's own name alone. Another dimension keeps its values, and a request with no
    filter is offered STATION's as before."""
    from mnemiq.metrics.offer import build_offer
    from mnemiq.metrics.step import user_text
    from mnemiq.semantic.withheld import filtered_scoped, withheld_from
    from tests.metrics.conftest import TABLES, Values, packet

    snapshot = _plant(through)
    values = Values({("station", "station_name"): ["S1", HIDDEN_STATION], ("inspection", "grade_code"): ["G0", "G1"]})
    every = frozenset({*TABLES, "station_base"})
    ruled = GrantSet(every, pii_clearance=frozenset({"phi"}), row_filters={"station_base": "station_id = 1"})
    free = GrantSet(every, pii_clearance=frozenset({"phi"}))

    def offered(grants: GrantSet) -> tuple[dict[str, tuple[str, ...]], str]:
        decided = filtered_scoped(snapshot, grants)
        asked = packet(decided)
        asked.withheld = withheld_from(snapshot, grants)
        offer = build_offer(asked, decided, grants, values)
        rate = next(m for m in offer.metrics if m.metric.id == "defect_rate")
        return {d.dimension.id: d.values for d in rate.dimensions}, user_text("defect rate by station", offer)

    assert withheld_from(snapshot, ruled)("station")
    dimensions, prompt = offered(ruled)
    assert dimensions["station"] == () and HIDDEN_STATION not in prompt
    assert dimensions["grade"] == ("G0", "G1")
    dimensions, prompt = offered(free)
    assert dimensions["station"] == ("S1", HIDDEN_STATION) and HIDDEN_STATION in prompt


def test_the_metric_step_a_filtered_request_asks_lists_no_value_of_a_view_over_its_filtered_table(tmp_path, model):
    """Through `Runtime.ask`, with the metric step on: a dimension on ORDERS_V, a view over the filtered ORDERS, carries
    the value index's values of the view into the step's prompt for the identity with no filter, and none for the one
    filtering ORDERS, whose cards show none of the view's either. The step is asked, and offered the dimension, both."""
    from mnemiq.contract import MeasureExpr, Metric
    from mnemiq.contract.semantic import Dimension
    from mnemiq.metrics.step import METRIC_STEP_PROMPT
    from mnemiq.semantic.values import clear_value_index

    snapshot = _with_views([("orders_v", f"SELECT id, status FROM {ORDERS}")])
    snapshot = snapshot.model_copy(update={
        "columns": [*snapshot.columns, _plain("orders_v", "id", "INTEGER"), _plain(ITEMS, "made_on", "DATE")],
        "relationships": [*snapshot.relationships, Relationship(
            id="r-orders-v", **{"from": ITEMS}, to="orders_v", cardinality="many_to_one",
            join_keys=[JoinKey(left="id", right="id")])],
        "metrics": [Metric(id="item_count", label="Item count", status="s", owner="o", grain=ITEMS,
                           measure=MeasureExpr(expr="COUNT(*)", source=ITEMS), time_dimension="made_on",
                           compatible_dimensions=["order_status"])],
        "dimensions": [Dimension(id="order_status", label="Order status", source="orders_v", expr="status")]})
    objects = [*EVERY, "orders_v"]
    policy = {"roles": {FREE: {"read": objects}, RULED: {"read": objects, "row_filters": {ORDERS: "id > 0"}}}}
    settings = _deployment(tmp_path, model, snapshot, policy=policy, mode_settings={"thinking": {"metric_step": True}})
    store = duckdb.connect(settings.store_path)
    clear_value_index(store, SOURCE_ID)
    store.executemany("INSERT INTO value_index (source_id, object_id, column_name, value_text) VALUES (?, ?, ?, ?)",
                      [[SOURCE_ID, "orders_v", "status", value] for value in (SHOWN_CODE, HIDDEN_CODE)])
    store.close()
    runtime = build_runtime(settings)

    def step_prompt(role: str) -> str:
        since = len(model.requests)
        runtime.ask("how many items by order status?", _identity(role))
        asked = [request for request in model.requests[since:]
                 if request["messages"][0]["content"] == METRIC_STEP_PROMPT]
        assert len(asked) == 1, "the metric step was not asked"
        return asked[0]["messages"][-1]["content"]

    free, ruled = step_prompt(FREE), step_prompt(RULED)
    assert "order_status" in free and HIDDEN_CODE in free and SHOWN_CODE in free
    assert "order_status" in ruled and HIDDEN_CODE not in ruled and SHOWN_CODE not in ruled


# --- the examples' cut, where an example reads more than its own table ------------------------------------------------

# Three examples ITEMS owns that read ORDERS too, asked exactly as the question below is, so they rank first; and one
# that reads ITEMS alone, asked otherwise.
JOINING_QUESTION = "how many items per order status?"
JOINING = [Example(question=JOINING_QUESTION, tables=[ITEMS, ORDERS], object_id=ITEMS,
                   sql=f"SELECT o.status, COUNT(*) AS n{i} FROM items i JOIN orders o ON o.id = i.id GROUP BY 1")
           for i in range(3)]
ALONE = Example(question="how many items are there in all?", sql="SELECT COUNT(*) AS n FROM items", tables=[ITEMS],
                object_id=ITEMS)
# Granted ITEMS and SUPPLIERS, never ORDERS, and filtering nothing.
NO_ORDERS = "no_orders"


def test_examples_reading_a_table_a_request_may_not_be_shown_never_fill_the_cut(tmp_path, model, answered):
    """Every table an example reads, not only its own, is checked before the examples are cut, so examples reading a
    table the request is withheld from, or is not granted, never take the room of one it may be shown. With room for
    one, the three nearest read ORDERS: the identity filtering ORDERS, and the one not granted it, are offered the
    example reading ITEMS alone, where before none was left them. The identity granted and filtering nothing is offered
    the nearest, as before."""
    # Without the database's comments: a question written from a card that carries one is shown to nobody who is not
    # granted every table, whatever it reads (`examples_shown`), and it is the cut that is asked about here.
    columns = [column.model_copy(update={"comment": None}) for column in _snapshot().columns]
    snapshot = _snapshot().model_copy(update={"columns": columns, "examples": [*JOINING, ALONE]})
    policy = {"roles": {**POLICY["roles"], NO_ORDERS: {"read": [ITEMS, SUPPLIERS]}}}
    runtime = build_runtime(_deployment(tmp_path, model, snapshot, policy=policy, retrieval_k=1))
    offered = {}
    for role in (FREE, RULED, NO_ORDERS):
        runtime.ask(JOINING_QUESTION, _identity(role))
        offered[role] = [example.sql for example in answered[-1]["packet"].examples]
    assert offered == {FREE: [JOINING[0].sql], RULED: [ALONE.sql], NO_ORDERS: [ALONE.sql]}


# --- the view guard, asked of every object of a snapshot --------------------------------------------------------------


def _many_views(count: int) -> Snapshot:
    """A snapshot of `count` tables and as many views, each over its own table, and one view more, W, over V0's view;
    its views discovered."""
    from mnemiq.contract.semantic import ViewDefinition

    columns, bindings, views = [], [], []
    for i in range(count):
        for name in (f"t{i}", f"v{i}"):
            columns.append(_plain(name, "id", "INTEGER"))
            bindings.append(SourceBinding(id=f"sb:{name}", source_id=SOURCE_ID, object_id=name, source_object=name,
                                          binding_type="table"))
        views.append(ViewDefinition(object_id=f"v{i}", dialect="duckdb",
                                    definition=f"CREATE VIEW v{i} AS SELECT id FROM t{i}"))
    views.append(ViewDefinition(object_id="w", dialect="duckdb", definition="CREATE VIEW w AS SELECT * FROM v0"))
    columns.append(_plain("w", "id", "INTEGER"))
    return Snapshot(version="v", source_id=SOURCE_ID, created_at="t", columns=columns, source_bindings=bindings,
                    views=views, jobs=[_discovered(SOURCE_ID)])


def test_the_view_guard_indexes_the_inventory_once_for_every_object_it_is_asked_of(monkeypatch):
    """Working out the views a filtered request is withheld from asks the deciders' view guard of every object
    (`views_read_around`). Each asking indexed the whole inventory again, so a cold reading grew with the square of the
    views; the inventory is now indexed once for them all, and each object is answered as the guard answers it asked
    alone."""
    from sqlglot import exp

    from mnemiq.sql import views as guard

    snapshot = _many_views(200)
    built = []
    real = guard._Request.__post_init__

    def counting(self):
        built.append(self)
        real(self)

    monkeypatch.setattr(guard._Request, "__post_init__", counting)
    around = guard.views_read_around(snapshot, {"t0"})
    assert around == {"v0", "w"}
    assert len(built) == 1
    inventory, known = guard.inventory_for(snapshot), {c.object_id for c in snapshot.columns}
    alone = {name for name in known if guard.check_views(exp.select("*").from_(guard._reference(name, False)),
                                                         inventory, {"t0"}, known=known, granted={name}) is not None}
    assert around == alone


def test_the_view_guard_reads_an_index_only_of_the_inventory_it_is_asked_with():
    """An index handed the guard is read only where it was built over the very inventory, known objects and filters
    the guard is asked with: built over another inventory, where V reads the filtered ORDERS, it does not refuse a V
    that reads nothing filtered. Read, it is never walked itself, so each statement asked with it is walked from
    nothing, as one asked without it is."""
    import sqlglot

    from mnemiq.contract.semantic import ViewDefinition
    from mnemiq.sql.views import ViewInventory, _Request, check_views

    def inventory(body: str) -> ViewInventory:
        definition = f"CREATE VIEW v AS {body}"
        return ViewInventory({"v": ViewDefinition(object_id="v", dialect="duckdb", definition=definition)})

    known, filtered = {"orders", "regions", "v"}, {"orders"}
    harmless, reading = inventory("SELECT id FROM regions"), inventory("SELECT id FROM orders")
    query = sqlglot.parse_one("SELECT id FROM v", read="duckdb")
    other = _Request(reading, known, filtered)
    assert check_views(query, harmless, filtered, known=known, granted={"v"}, indexed=other) is None
    assert check_views(query, reading, filtered, known=known, granted={"v"}, indexed=other) is not None
    own = _Request(harmless, known, filtered)
    assert check_views(query, harmless, filtered, known=known, granted={"v"}, indexed=own) is None
    assert own.clean == {} and own.clean_buckets == {}


# --- every door hands the agent the request's own predicate --------------------------------------------------------------


def test_a_packet_or_a_retrieval_that_does_not_say_what_it_withholds_is_never_built():
    """`ContextPacket.withheld`, which the metric step's offer reads, and `retrieve`'s `withheld` have no default: None
    reads as nothing withheld, so a packet built, or a retrieval asked, without saying what it withholds fails at once,
    where a default would offer such a request's withheld values without a word."""
    import dataclasses
    import inspect

    from mnemiq.semantic.retrieval import ContextPacket, retrieve

    field = {f.name: f for f in dataclasses.fields(ContextPacket)}["withheld"]
    assert field.default is dataclasses.MISSING and field.default_factory is dataclasses.MISSING
    try:
        ContextPacket(question="q", cards=[], grant_fingerprint="g", enrichment_version=None)
    except TypeError as exc:
        assert "withheld" in str(exc)
    else:
        raise AssertionError("a packet was built without saying what it withholds")
    parameter = inspect.signature(retrieve).parameters["withheld"]
    assert parameter.default is inspect.Parameter.empty and parameter.kind is inspect.Parameter.KEYWORD_ONLY


# What each role's packet says it withholds, of ORDERS, ITEMS and SUPPLIERS: None for the role filtering nothing; ITEMS
# for the role filtering SUPPLIERS through its lookup-grounded code list, which only the whole snapshot records.
DOOR_WITHHOLDS = {FREE: None, RULED: [ORDERS], SUPPLIER_RULED: [ITEMS, SUPPLIERS]}


def _packet_withholds(packet) -> list[str] | None:
    return None if packet.withheld is None else sorted(t for t in EVERY if packet.withheld(t))


def _openai_door(runtime, tmp_path):
    """A client of the OpenAI-compatible door, as Open WebUI calls it, and the headers that ask as each role."""
    from mnemiq.auth.config import auth_config_from_settings
    from mnemiq.auth.doors import HttpDoors
    from tests.auth_keys import hs256, owui_claims

    secret, key = "s" * 32, "k" * 32
    roles = {f"u-{role}": [role] for role in DOOR_WITHHOLDS}
    (tmp_path / "identity-map.json").write_text(json.dumps({"open-webui": {"sub": roles}}))
    doors = HttpDoors(auth_config_from_settings(Settings(
        tenant="t", openwebui_jwt_secret=secret, openwebui_connection_key_header="X-Mnemiq-Connection",
        openwebui_connection_key=key, identity_map_path=str(tmp_path / "identity-map.json"))))
    client = TestClient(build_app(runtime, _identity(FREE), doors=doors))
    return client, lambda role: {"X-OpenWebUI-User-Jwt": hs256(owui_claims(sub=f"u-{role}"), secret.encode()),
                                 "X-Mnemiq-Connection": key, "X-Mnemiq-Task": ""}


def test_every_door_that_answers_in_direct_mode_hands_the_agent_the_requests_own_predicate(tmp_path, runtime,
                                                                                         answered, monkeypatch):
    """Each door a direct-mode question is answered through hands `Agent.answer` a packet carrying the predicate worked
    out for its request from the whole snapshot (`withheld_from`), which the metric step's offer reads: `Runtime.ask`,
    HTTP's /v1/ask and /v1/chat, the OpenAI-compatible door, MCP's db_read, and the eval door. Each role's own: ORDERS
    for the role filtering it, ITEMS beside SUPPLIERS for the role filtering SUPPLIERS, whose labels ITEMS' code list
    carries, and none for the role filtering nothing."""
    import mnemiq.eval.engine as engine

    question = "how many items are there?"
    openai, openai_as = _openai_door(runtime, tmp_path)

    def ok(response):
        assert response.status_code == 200, response.text
        return response

    doors = {
        "Runtime.ask": lambda role: runtime.ask(question, _identity(role)),
        "HTTP /v1/ask": lambda role: ok(TestClient(build_app(runtime, _identity(role))).post(
            "/v1/ask", json={"question": question})),
        "HTTP /v1/chat": lambda role: ok(TestClient(build_app(runtime, _identity(role))).post(
            "/v1/chat", json={"question": question})),
        "HTTP /openai/v1/chat/completions": lambda role: ok(openai.post(
            "/openai/v1/chat/completions", headers=openai_as(role),
            json={"model": runtime.default_profile, "messages": [{"role": "user", "content": question}]})),
        "MCP db_read": lambda role: asyncio.run(build_mcp(runtime, _identity(role)).call_tool(
            "db_read", {"question": question})),
    }
    seen = {}
    for door, ask in doors.items():
        for role in DOOR_WITHHOLDS:
            since = len(answered)
            ask(role)
            assert len(answered) == since + 1, (door, role, "the agent was not asked")
            seen[door, role] = _packet_withholds(answered[-1]["packet"])
    snapshot = _snapshot()
    monkeypatch.setattr(engine, "build_indexes",
                        lambda con, *a, **k: build_indexes(con, snapshot, LLMEmbedder(runtime.settings)))
    ask, _ = engine.build_engine(snapshot, adapter=runtime.adapter, settings=runtime.settings,
                                 grants=GrantSet(frozenset(EVERY)))
    for role in DOOR_WITHHOLDS:
        filters = POLICY["roles"][role].get("row_filters", {})
        ask(question, grants=GrantSet(frozenset(EVERY), row_filters=filters))
        seen["eval door", role] = _packet_withholds(answered[-1]["packet"])
    expected = {(door, role): DOOR_WITHHOLDS[role] for door in (*doors, "eval door") for role in DOOR_WITHHOLDS}
    assert seen == expected

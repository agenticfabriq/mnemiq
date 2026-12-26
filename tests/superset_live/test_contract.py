"""The live contract: mnemiq in Superset mode against a real Superset 7.0.0rc2, holding no database credential, each
question answered through Superset's MCP service as the person asking, and the snapshot enriched through Superset as a
service user on PostgreSQL and directly through a login of its own on Oracle.

Each test runs against each database the suite has (`live.on_each_database`): the PostgreSQL one, then the Oracle one,
each test's id naming it. Each states its expectation in its docstring, and says where Oracle's differs. Each answer is
held to the ground truth read from the database under test directly (`seed.sql`, and `seed_oracle.sql` holding the
same rows: 300 policies, 100 in each region, 60 of each region's 100 active). Observations a run should keep
(Superset's own words, counts and timings) are printed as `OBSERVED` lines, which `pytest -rA` shows for passing tests
too.

`conftest.py` says how the Superset is described to the suite, and `setup_superset.py` how it is set up.
"""

from __future__ import annotations

import json
import re
import socket
import threading
import time
from pathlib import Path

import pyarrow as pa
import pytest

from mnemiq.agent.loop import response_sentence
from mnemiq.contract import HistoryTurn, IdentityContext
from mnemiq.contract.seams import DeferralReason
from mnemiq.runtime import build_runtime
from mnemiq.server.superset_refusals import DENIED, SIGN_IN_AGAIN
from mnemiq.store.bootstrap import init_store
from mnemiq.store.snapshot_store import current_version, load_snapshot
from mnemiq.superset.client import (
    _ERROR_PREFIX,
    _ROLE_DENIAL,
    DelegatedToken,
    SupersetMcp,
    SupersetPermissionDenied,
    SupersetRefusedCaller,
    SupersetResponseTooLarge,
)
from mnemiq.execute.cut import sent_of
from mnemiq.superset.extension import TOOL_PREFIX
from mnemiq.superset.grants import NOT_A_BUILDER, _probe, _tables, resolve_grants
from mnemiq.superset.payload import _CUT as CUT
from mnemiq.superset.payload import ResultCut
from mnemiq.superset.payload import table_from_payload
from mnemiq.superset.service import ServiceKey, enrichment_adapter
from mnemiq.superset.settings import SUPERSET_ORACLE_JOB, SUPERSET_SOURCE_JOB
from tests.superset_live.live import (
    ORACLE,
    POSTGRES,
    SCHEMA,
    SOURCE_ID,
    TENANT,
    direct_settings,
    enrich_and_build,
    fingerprint_of,
    ground_truth,
    on_each_database,  # noqa: F401 -- the module's `live`: each test runs against each database
    oracle_connection,
    oracle_settings,
    request_adapter,
    required,
    run_setup,
    superset_settings,
)

pytestmark = pytest.mark.integration

QUESTION = "How many policies are there in each region?"
# The statements the stub model writes, as a model writes them from the snapshot's cards: on Oracle each table and
# column as Oracle stores it, which is how mnemiq reads a name there (an unquoted `policy` is refused with the repair
# "write it as listed: POLICY").
REGION_COUNTS = {POSTGRES: "SELECT region, COUNT(*) AS n FROM policy GROUP BY region",
                 ORACLE: "SELECT REGION, COUNT(*) AS N FROM POLICY GROUP BY REGION"}
# Every row of `policy`, each column named: the decider refuses `SELECT *`.
WIDE = {POSTGRES: "SELECT id, region, status, premium, issued, doc FROM policy",
        ORACLE: "SELECT ID, REGION, STATUS, PREMIUM, ISSUED, DOC FROM POLICY"}
# A statement that runs for several seconds on each database: about 6 seconds on the seeded Postgres, and about 6 run
# directly on the Oracle Free container (measured; slower on a loaded machine).
SLOW = {POSTGRES: "SELECT count(*) AS n FROM generate_series(1, 100000000) AS g",
        ORACLE: ("WITH g AS (SELECT LEVEL AS n FROM DUAL CONNECT BY LEVEL <= 20000) "
                 "SELECT COUNT(*) AS n FROM g a CROSS JOIN g b")}
# The transport's margin past the 1-second limit, cut by the time-limit test: on PostgreSQL the transport gives up at 2
# seconds, mid-statement; on Oracle, where Superset answers at its limit (about 1.5 to 1.6 seconds measured, 2.7 to 2.8
# on a heavily loaded machine), it would give up at 4, before the statement's own several seconds, so Superset's
# answer is the one that comes, with room to spare.
CUT_MARGIN_S = {POSTGRES: 1.0, ORACLE: 3.0}
TRUTH_BY_REGION = "SELECT region, count(*) FROM policy GROUP BY region"
TRUTH_ACTIVE_BY_REGION = "SELECT region, count(*) FROM policy WHERE status = 'active' GROUP BY region"
FIXTURE = Path(__file__).parents[1] / "fixtures" / "superset_execute_sql_types.json"
ORACLE_FIXTURE = Path(__file__).parents[1] / "fixtures" / "superset_execute_sql_types_oracle.json"
# One statement whose result holds a numeric, a date, a timestamp with and without a zone, a json value and NULLs.
TYPES_SQL = ("SELECT id, premium, issued, issued + TIME '09:30' AS issued_at, "
             "(issued + TIME '09:30') AT TIME ZONE 'UTC' AS issued_utc, doc, CAST(NULL AS text) AS nothing "
             "FROM policy WHERE id IN (24, 25) ORDER BY id")
# The same on Oracle: a NUMBER with and without a scale, a DATE, a TIMESTAMP with and without a zone, the JSON text,
# NULLs, and a count. The zone is an offset: Superset's Oracle driver, in thin mode, fetches no named zone (DPY-3022).
ORACLE_TYPES_SQL = ("SELECT id, premium, issued, "
                    "CAST(issued AS TIMESTAMP) + INTERVAL '0 09:30:00' DAY TO SECOND AS issued_at, "
                    "FROM_TZ(CAST(issued AS TIMESTAMP) + INTERVAL '0 09:30:00' DAY TO SECOND, '+00:00') AS issued_utc, "
                    "doc, CAST(NULL AS VARCHAR2(10)) AS nothing, (SELECT COUNT(*) FROM policy) AS counted "
                    "FROM policy WHERE id IN (24, 25) ORDER BY id")


def observe(test: str, **facts) -> None:
    """Print what a run should keep, one line per fact set, for the run's record."""
    print(f"OBSERVED {test} {json.dumps(facts, default=str, sort_keys=True)}")


def identity(username: str) -> IdentityContext:
    return IdentityContext(tenant_id=TENANT, principal_id=username, roles=[])


def ask(runtime, live, username: str, *, history=None, question: str = QUESTION):
    return runtime.ask(question, identity(username), history=history,
                       delegation=DelegatedToken(live.token(username)))


def rows_of(answer) -> list[list]:
    assert answer.preview is not None, (answer.answer, answer.failed, answer.deferred, answer.reason_code)
    return sorted(answer.preview.rows)


def snapshot_of(settings):
    con = init_store(settings.store_path)
    try:
        return load_snapshot(con, current_version(con, SOURCE_ID))
    finally:
        con.close()


def serve(settings, monkeypatch):
    """The app `mnemiq serve --http` serves for `settings`: `serve_http` checks the settings, builds the runtime and
    the doors, and hands the app to uvicorn, which alone is replaced."""
    from fastapi.testclient import TestClient

    import mnemiq.server.app as app_module

    built: dict = {}
    monkeypatch.setattr(app_module, "_run_uvicorn", lambda app, host, port: built.update(app=app))
    app_module.serve_http(settings, host="127.0.0.1", port=8080)
    return TestClient(built["app"])


def bearer(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


# --- L1 ---------------------------------------------------------------------------------------------------------------


def test_enrich_through_superset_matches_the_direct_path(live, model, enriched, tmp_path):
    """L1. Enriched through Superset as `svc`, and enriched directly from the same Postgres with
    MNEMIQ_SUPERSET_MCP_URL unset, the two snapshots name the same tables, the same columns and the same views.

    The Superset snapshot carries the `superset:source` job (database id, schema `public`, backend `postgresql`, values
    `not harvested`); it has no coded values and so no top-k samples, its store's value index holds nothing for the
    source, and it has no stored examples. Two-valued partition labels may be in `unique_within` (`party.role` holds
    two values), and none of their values reaches anything the model reads: the cards `mnemiq build` indexed, or a
    prompt the model is sent on an ask. The direct snapshot does hold coded values, so the checks can see some.

    On Oracle, which enrichment through Superset does not read, see `_enriched_directly_from_oracle`."""
    if live.oracle:
        _enriched_directly_from_oracle(live, model, enriched, tmp_path)
        return
    settings, printed = enriched
    superset = snapshot_of(settings)
    direct = direct_settings(live, model, tmp_path / "direct.duckdb")
    assert not direct.superset_mode
    enrich_and_build(direct, None)
    plain = snapshot_of(direct)

    def tables(snapshot):
        return {binding.source_object for binding in snapshot.source_bindings if binding.binding_type == "table"}

    assert tables(superset) == tables(plain)
    assert {"policy", "party", "policy_by_region", "Policy Lines", "coverage"} <= tables(superset)
    assert {column.id for column in superset.columns} == {column.id for column in plain.columns}
    assert {view.object_id for view in superset.views} == {view.object_id for view in plain.views} == {
        "policy_by_region"}

    jobs = [job for job in superset.jobs if job.id == SUPERSET_SOURCE_JOB]
    assert [(job.kind, job.status, json.loads(job.detail)) for job in jobs] == [
        ("superset", "done", {"database_id": live.database_id, "schema": SCHEMA, "backend": "postgresql",
                              "values": "not harvested"})]
    assert "0 indexed values" in printed
    assert not [column.id for column in superset.columns if column.coded_values]
    assert [column.id for column in plain.columns if column.coded_values]  # the direct path does harvest
    assert superset.examples == []
    con = init_store(settings.store_path)
    try:
        assert con.execute("SELECT count(*) FROM value_index WHERE source_id = ?", [SOURCE_ID]).fetchone() == (0,)
        # `mnemiq build` makes the example table only when there is an example to index.
        if con.execute("SELECT count(*) FROM duckdb_tables() WHERE table_name = 'example'").fetchone() != (0,):
            assert con.execute("SELECT count(*) FROM example WHERE source_id = ?", [SOURCE_ID]).fetchone() == (0,)
        cards = " ".join(card for (card,) in con.execute("SELECT card FROM semantic_object").fetchall())
    finally:
        con.close()
    assert cards

    labels = {label for column in superset.columns for label in (column.unique_within or {})}
    values = {value for label in labels for value in re.findall(r"'([^']*)'", label)}
    assert {"insured", "nominee"} <= values, labels  # the passing control: the labels are there to be found
    model.sql = REGION_COUNTS[live.backend]
    mark = len(model.requests)
    answer = ask(build_runtime(settings), live, "analyst")
    assert not answer.failed and not answer.deferred, answer.answer
    prompts = json.dumps(model.requests[mark:])
    assert prompts and not [value for value in values if value in cards or value in prompts]
    observe("L1", tables=sorted(tables(superset)), columns=len(superset.columns), labels=sorted(labels),
            views=sorted(view.object_id for view in superset.views))


def _enriched_directly_from_oracle(live, model, enriched, tmp_path) -> None:
    """L1 on Oracle. Enriched directly from Oracle through the enrichment login for Superset mode (`mnemiq enrich
    --for-superset`), and enriched directly from the same schema without it, the two snapshots name the same tables,
    the same columns and the same views, as Oracle stores their names.

    The Superset-mode snapshot carries the `superset:oracle` job (backend `oracle`, the service the session reports,
    schema `MNEMIQ_LIVE` as Oracle stores it, values `harvested`, profile `exact`) and holds coded values. A harvested
    value reaches what the model reads only for a table no Superset row rule applies to for the person asking:
    asked as `west`, whose rule applies to `policy`, no prompt the model is sent holds any value harvested from
    `policy`; asked as `analyst`, whom no rule narrows, a prompt does hold one of them, the passing control."""
    settings, _ = enriched
    superset = snapshot_of(settings)
    direct = oracle_settings(live, model, tmp_path / "direct.duckdb")
    enrich_and_build(direct, None)
    plain = snapshot_of(direct)

    def tables(snapshot):
        return {binding.source_object for binding in snapshot.source_bindings if binding.binding_type == "table"}

    assert tables(superset) == tables(plain)
    assert {"POLICY", "PARTY", "Policy Lines", "COVERAGE"} <= tables(superset)
    assert {column.id for column in superset.columns} == {column.id for column in plain.columns}
    assert {view.object_id for view in superset.views} == {view.object_id for view in plain.views} == {
        "POLICY_BY_REGION"}
    [(service,)] = ground_truth(live, "SELECT SYS_CONTEXT('USERENV', 'SERVICE_NAME') FROM DUAL")
    jobs = [job for job in superset.jobs if job.id == SUPERSET_ORACLE_JOB]
    assert [(job.kind, job.status, json.loads(job.detail)) for job in jobs] == [
        ("superset", "done", {"backend": "oracle", "service": service, "schema": "MNEMIQ_LIVE",
                              "values": "harvested", "profile": "exact"})]
    assert not [job for job in superset.jobs if job.id == SUPERSET_SOURCE_JOB]

    harvested = {coded.code for column in superset.columns if column.object_id == "POLICY"
                 for coded in (column.coded_values or [])}
    assert {"west", "east", "central"} <= harvested, sorted(harvested)
    model.sql = REGION_COUNTS[live.backend]
    prompts = {}
    for user in ("west", "analyst"):
        mark = len(model.requests)
        answer = ask(build_runtime(settings), live, user)
        assert not answer.failed and not answer.deferred, (user, answer.answer)
        prompts[user] = json.dumps(model.requests[mark:])
    quoted = {user: sorted(value for value in harvested if re.search(rf"\b{re.escape(value)}\b", text))
              for user, text in prompts.items()}
    assert quoted["west"] == [], quoted
    assert "central" in quoted["analyst"], quoted  # the passing control: shown where no rule applies
    observe("L1", tables=sorted(tables(superset)), columns=len(superset.columns), harvested=len(harvested),
            quoted=quoted, views=sorted(view.object_id for view in superset.views))


# Every foreign key Postgres holds in `public`, each column pair once, and whether the row is Postgres's own copy of a
# key for one partition (`conparentid` names the key it was copied from) rather than a key as declared. The seed's keys
# are single-column, so the first column of each is the whole key.
DECLARED_KEYS = ("SELECT src.relname, a.attname, dst.relname, b.attname, con.conparentid <> 0 "
                 "FROM pg_constraint AS con JOIN pg_class AS src ON src.oid = con.conrelid "
                 "JOIN pg_namespace AS n ON n.oid = src.relnamespace JOIN pg_class AS dst ON dst.oid = con.confrelid "
                 "JOIN pg_attribute AS a ON a.attrelid = con.conrelid AND a.attnum = con.conkey[1] "
                 "JOIN pg_attribute AS b ON b.attrelid = con.confrelid AND b.attnum = con.confkey[1] "
                 "WHERE con.contype = 'f' AND n.nspname = 'public'")


# Every foreign key the Oracle schema's owner declares, each column pair once, as Oracle stores each name.
ORACLE_DECLARED_KEYS = ("SELECT a.table_name, ac.column_name, b.table_name, bc.column_name FROM user_constraints a "
                        "JOIN user_cons_columns ac ON ac.constraint_name = a.constraint_name "
                        "JOIN user_constraints b ON b.constraint_name = a.r_constraint_name "
                        "JOIN user_cons_columns bc ON bc.constraint_name = b.constraint_name "
                        "AND bc.position = ac.position WHERE a.constraint_type = 'R'")


def test_foreign_keys_through_superset_are_the_declared_keys(live, enriched):
    """L1, the foreign keys. The keys the service user reads through Superset's catalogue, each as (from table, from
    column, to table, to column), are the keys the source declares, read by the suite from `pg_constraint` directly:
    `party`, `Policy Lines` and `coverage` to `policy`, and `coverage_claim` to `coverage`.

    `coverage` is partitioned, and a foreign key both references it and is declared on it, so Postgres also keeps a
    constraint row for each partition, naming the partition in place of the table. Superset mode reads the declared
    keys only (`conparentid = 0`), so those copies are not among its keys: a partition's own copy of a key declared on
    its parent is left out too. The snapshot carries the declared keys as its relationships.

    On Oracle, whose snapshot is enriched directly, the keys are those the owner's schema declares, read by the suite
    from `USER_CONSTRAINTS` as the owner, each name as Oracle stores it; Oracle keeps no copy of a key for a partition,
    and the snapshot carries the declared keys as its relationships."""
    settings, _ = enriched
    if live.oracle:
        declared = set(ground_truth(live, ORACLE_DECLARED_KEYS))
        assert declared == {("PARTY", "POLICY_ID", "POLICY", "ID"), ("Policy Lines", "POLICY_ID", "POLICY", "ID"),
                            ("COVERAGE", "POLICY_ID", "POLICY", "ID"),
                            ("COVERAGE_CLAIM", "COVERAGE_ID", "COVERAGE", "ID")}
        assert {relationship.id for relationship in snapshot_of(settings).relationships} == {
            f"{source}.{column}->{target}" for source, column, target, _ in declared}
        observe("L1-fk", declared=sorted(declared))
        return
    through = enrichment_adapter(settings, ServiceKey(Path(live.service_key_file).read_text().strip()))
    superset_keys = {tuple(key[:4]) for key in through.foreign_keys()}
    held = ground_truth(live, DECLARED_KEYS)
    declared = {row[:4] for row in held if not row[4]}
    copies = {row[:4] for row in held if row[4]}
    assert declared == {("party", "policy_id", "policy", "id"), ("Policy Lines", "policy_id", "policy", "id"),
                        ("coverage", "policy_id", "policy", "id"), ("coverage_claim", "coverage_id", "coverage", "id")}
    assert copies  # the passing control: the partition copies are there to be left out
    assert superset_keys == declared
    assert {relationship.id for relationship in snapshot_of(settings).relationships} == {
        f"{source}.{column}->{target}" for source, column, target, _ in declared}
    observe("L1-fk", superset=sorted(superset_keys), partition_copies_left_out=sorted(copies))


# --- L2 and L11's first half ------------------------------------------------------------------------------------------


def _two_builders(live, model, settings, recorder, monkeypatch, test: str) -> None:
    """West and east ask the same question through `/v1/ask`, each with a Bearer the identity provider signed; each is
    answered with their own region's count alone, every call to Superset carrying their own token."""
    client = serve(settings, monkeypatch)
    model.sql = REGION_COUNTS[live.backend]
    truth = dict(ground_truth(live, TRUTH_BY_REGION))
    for user in ("west", "east"):
        token = live.token(user)
        mark = recorder.mark()
        started = time.perf_counter()
        response = client.post("/v1/ask", json={"question": QUESTION}, headers=bearer(token))
        seconds = time.perf_counter() - started
        assert response.status_code == 200, response.text
        body = response.json()
        assert not body["failed"] and not body["deferred"], body
        assert body["preview"]["rows"] == [[user, truth[user]]]
        calls = recorder.since(mark)
        assert calls and {call.credential for call in calls} == {f"DelegatedToken:{fingerprint_of(token)}"}
        answering = [call for call in calls if call.answers]
        executed = [statement.get("executed_sql") for call in answering for statement in
                    (call.payload or {}).get("statements") or []]
        methods: dict[str, int] = {}
        for call in calls:
            for method, _ in call.rpc:
                methods[method] = methods.get(method, 0) + 1
        observe(test, user=user, seconds=round(seconds, 2), sessions=len(calls),
                calls_by_tool={tool: sum(1 for c in calls if c.tool == tool) for tool in {c.tool for c in calls}},
                rpc=methods, rpc_seconds={m: round(sum(s for c in calls for n, s in c.rpc if n == m), 2)
                                          for m in methods},
                call_seconds=round(sum(call.seconds for call in calls), 2),
                decided=[call.sql for call in answering], executed=executed)


def test_two_builders_get_their_own_rows(live, model, enriched, recorder, monkeypatch):
    """L2. The same question as `west` and as `east`, through `/v1/ask` with a Bearer the test identity provider
    signed, so the door verifies it and hands the same token on. The stub model writes `SELECT region, COUNT(*) AS n
    FROM policy GROUP BY region`; west is answered `[["west", 100]]` and east `[["east", 100]]`, each region's count
    in the source, and every call each ask makes to Superset carries that person's own token and nothing else."""
    settings, _ = enriched
    _two_builders(live, model, settings, recorder, monkeypatch, "L2")


# --- L3 and L11's second half -----------------------------------------------------------------------------------------


def _narrowed_follow_up(live, model, settings, recorder, test: str) -> None:
    """West asks; west's row rule is narrowed to west's active policies; west asks again in the same conversation and
    is answered with west's active policies alone, and the earlier turn run again reads them alone too."""
    runtime = build_runtime(settings)
    model.sql = REGION_COUNTS[live.backend]
    everything = dict(ground_truth(live, TRUTH_BY_REGION))["west"]
    active = dict(ground_truth(live, TRUTH_ACTIVE_BY_REGION))["west"]
    assert active < everything
    started = time.perf_counter()
    first = ask(runtime, live, "west")
    first_seconds = time.perf_counter() - started
    assert rows_of(first) == [["west", everything]]
    turn = HistoryTurn(question=QUESTION, sql=first.trace.asked_sql, columns=first.preview.columns,
                       rows=first.preview.rows, grant_fingerprint=first.grant_fingerprint,
                       metrics=list(first.metric_dependencies), snapshot_version=first.snapshot_version)
    try:
        observe(test, rule=run_setup("narrow", "west"))
        mark = recorder.mark()
        started = time.perf_counter()
        second = ask(runtime, live, "west", history=[turn])
        follow_up_seconds = time.perf_counter() - started
        assert rows_of(second) == [["west", active]]
        statements = [call for call in recorder.since(mark) if call.answers]
        # The earlier turn run again, then the answer: each reads west's active policies alone. Oracle names each
        # column of a result as it stores an unquoted name.
        row = {"REGION": "west", "N": active} if live.oracle else {"region": "west", "n": active}
        assert [call.payload["rows"] for call in statements] == [[row]] * 2
        observe(test, first_seconds=round(first_seconds, 2), follow_up_seconds=round(follow_up_seconds, 2),
                follow_up_sessions=len(recorder.since(mark)),
                statements=[round(call.seconds, 2) for call in statements])
    finally:
        observe(test, rule=run_setup("widen", "west"))


def test_narrowed_access_shows_on_the_next_ask(live, model, enriched, recorder):
    """L3. West asks and is answered `[["west", 100]]`. Then `setup_superset.py narrow west` narrows west's row rule
    to west's active policies, and west asks again in the same conversation, the first turn sent back with its rows:
    the answer is `[["west", 60]]`, and the earlier turn, run again as west, returns 60 too, never the 100 the client
    sent back. The rule is widened again afterwards, whatever happened."""
    settings, _ = enriched
    _narrowed_follow_up(live, model, settings, recorder, "L3")


# Two columns of one name in a statement's result: each table's `id`, of one policy's coverages.
SAME_NAMES = {POSTGRES: "SELECT p.id, c.id FROM policy p JOIN coverage c ON c.policy_id = p.id WHERE p.id = 1",
              ORACLE: "SELECT p.ID, c.ID FROM POLICY p JOIN COVERAGE c ON c.POLICY_ID = p.ID WHERE p.ID = 1"}


def test_a_statement_whose_columns_share_a_name_is_answered(live, model, enriched, recorder):
    """A statement whose result holds two columns of one name, as a join of two tables' `id`s does, is a statement the
    database runs, so it is answered: `analyst` asks for policy 1's coverages, and is answered with the source's rows,
    each policy 1 with one of its coverages, at the first attempt. The proof mnemiq asks of the database before it
    answers (`SupersetSqlAdapter.validate`) is the statement as a subquery that returns no rows: Oracle refuses
    `SELECT *` over a subquery with two columns of one name (ORA-00918), so there the probe is sent again selecting a
    constant."""
    settings, _ = enriched
    model.sql = SAME_NAMES[live.backend]
    truth = sorted([policy, coverage] for policy, coverage in ground_truth(live, SAME_NAMES[live.backend]))
    assert len(truth) == 2, truth
    answer = ask(build_runtime(settings), live, "analyst", question="Which coverages does policy 1 have?")
    assert not answer.failed and not answer.deferred, answer.answer
    assert rows_of(answer) == truth and answer.attempts == 1, (answer.attempts, answer.answer)
    observe("same names", decided=answer.trace.asked_sql, attempts=answer.attempts)


# A grouped statement whose column mixes a number and text: a statement the database refuses as written (ORA-00932 on
# Oracle; on PostgreSQL the text cannot be read as a number).
MIXED_TYPES = {POSTGRES: "SELECT region, SUM(CASE WHEN status = 'active' THEN premium ELSE 'n/a' END) AS m FROM policy "
                         "GROUP BY region",
               ORACLE: "SELECT REGION, SUM(CASE WHEN STATUS = 'active' THEN PREMIUM ELSE 'n/a' END) AS M FROM POLICY "
                       "GROUP BY REGION"}


def test_a_grouped_statement_whose_column_mixes_types_is_refused_before_it_runs(live, model, enriched, recorder):
    """A grouped statement one of whose columns mixes a number and text is refused by the proof mnemiq asks of the
    database before anything runs (`SupersetSqlAdapter.validate`), so it is never run for its rows: `analyst` asks,
    the answer is not given, and no statement is run for rows. On Oracle the proof selects every column of the
    statement, which Oracle type-checks."""
    settings, _ = enriched
    model.sql = MIXED_TYPES[live.backend]
    mark = recorder.mark()
    answer = ask(build_runtime(settings), live, "analyst", question="What is the active premium by region?")
    assert answer.preview is None and (answer.deferred or answer.failed), answer.answer
    assert [call.sql for call in recorder.since(mark) if call.answers] == []
    observe("mixed types", answer=answer.answer, reason=str(answer.reason_code), attempts=answer.attempts)


# --- L4 and L5 --------------------------------------------------------------------------------------------------------


def test_gamma_only_is_denied_before_execute_sql(live, model, enriched, recorder, monkeypatch):
    """L4. `gamma_only` (Gamma, no sql_lab) asks through `/v1/ask`: 403, and the model is never asked. Superset does
    not show `gamma_only` the database at all, and the first thing a request asks of Superset is the extension, which
    answers `not_found` for it; mnemiq reads that as Superset's refusal (`SupersetDenied`), so 403 with `DENIED`, which
    does not name the roles. On Oracle that is the question whether the person's session is the snapshot's
    (`session_binding`); on PostgreSQL, which tables Superset reads in the grants' first dry run (`tables_read`), after
    the `table_rules` that statement asks (answered `not_found` too, which reads as mnemiq not able to tell) and the
    probe of that tool, so nothing reaches `execute_sql`. (A builder Superset shows the database but who lacks sql_lab
    is told the roles, `NOT_A_BUILDER`, by `execute_sql`'s own role denial: see `docs/superset.md`.)"""
    settings, _ = enriched
    client = serve(settings, monkeypatch)
    model.sql = REGION_COUNTS[live.backend]
    asked = model.calls
    response = client.post("/v1/ask", json={"question": QUESTION}, headers=bearer(live.token("gamma_only")))
    assert response.status_code == 403, response.text
    detail = response.json()["detail"]
    assert detail == DENIED, detail
    assert model.calls == asked
    refused = [call for call in recorder.calls if call.raised is not None]
    if live.oracle:
        assert [call.tool for call in recorder.calls] == [f"{TOOL_PREFIX}session_binding"], recorder.calls
    else:
        assert [call.tool for call in recorder.calls] == [f"{TOOL_PREFIX}table_rules", f"{TOOL_PREFIX}table_rules",
                                                          f"{TOOL_PREFIX}tables_read"], recorder.calls
        assert recorder.calls[0].payload == {"not_found": "database"}, recorder.calls[0].payload
    first = recorder.calls[-1].payload
    assert refused == [] and first == {"not_found": "database"}, first
    said = None
    if not live.oracle:
        # `execute_sql` itself, asked directly, still refuses gamma_only for its roles, in the words the client reads as
        # `SupersetPermissionDenied` (`_ROLE_DENIAL`), which a builder shown the database but without sql_lab meets.
        with pytest.raises(SupersetPermissionDenied) as denied:
            SupersetMcp(live.mcp_url, DelegatedToken(live.token("gamma_only"))).call(
                "execute_sql", {"database_id": live.database_id, "schema": live.schema, "sql": "SELECT 1",
                                "timeout": 30, "dry_run": True})
        said = denied.value.detail
        assert said.startswith(_ERROR_PREFIX) and _ROLE_DENIAL.match(said.removeprefix(_ERROR_PREFIX)), said
        assert NOT_A_BUILDER.startswith("Superset refused this user's queries") and "sql_lab" in NOT_A_BUILDER
    observe("L4", status=response.status_code, detail=detail, superset_said=first, execute_sql_said=said)


def test_unknown_user_is_refused(live, model, enriched, recorder, monkeypatch):
    """L5. A token the identity provider validly signed for `nobody`, a user Superset has no account for: `/v1/ask`
    answers 401 with the sign-in sentence (`SIGN_IN_AGAIN`), and the model is never asked. The client reads what
    Superset sent as `SupersetRefusedCaller`."""
    settings, _ = enriched
    client = serve(settings, monkeypatch)
    model.sql = REGION_COUNTS[live.backend]
    asked = model.calls
    response = client.post("/v1/ask", json={"question": QUESTION}, headers=bearer(live.token("nobody")))
    assert response.status_code == 401, response.text
    assert response.json()["detail"] == SIGN_IN_AGAIN
    assert model.calls == asked
    refused = [call.raised for call in recorder.calls if call.raised is not None]
    assert refused and isinstance(refused[0], SupersetRefusedCaller)
    observe("L5", status=response.status_code, detail=response.json()["detail"], superset_said=refused[0].detail)


def test_a_token_without_supersets_scopes_is_refused(live, model, enriched, recorder, monkeypatch):
    """A token carrying mnemiq's scope and none of Superset's, for `west`, who holds Alpha and sql_lab: Superset
    holds a token that carries any scope to its own scope map, so `execute_sql` is refused, and the request ends as a
    403 refusal, never an answer."""
    settings, _ = enriched
    client = serve(settings, monkeypatch)
    model.sql = REGION_COUNTS[live.backend]
    response = client.post("/v1/ask", json={"question": QUESTION},
                           headers=bearer(live.token("west", scope="openid db.read")))
    assert response.status_code == 403, response.text
    refused = [call.raised for call in recorder.calls if call.raised is not None]
    assert refused
    observe("scopes", status=response.status_code, detail=response.json()["detail"], superset_said=refused[0].detail,
            read_as=type(refused[0]).__name__)


# --- L6 ---------------------------------------------------------------------------------------------------------------


def test_a_large_result_is_answered_with_its_first_rows_never_as_complete(live, model, enriched, recorder):
    """L6. `analyst`, whom no row rule narrows, asks for every row of `policy`, its columns named (the decider refuses
    `SELECT *`): 300 rows, past Superset's default response size guard once `execute_sql` carries each row twice.
    The answer is the result's first rows, said so, never all 300 rows nor a failure:

    - at least one statement that ran came back cut (`_response_truncated`) or refused as too large to send
      (`SupersetResponseTooLarge`), the premise;
    - the answer is given, neither failed nor deferred; its preview is capped at fewer than 300 rows, every one of them a
      row of `policy`; and its sentence ends with the rows Superset sends in one answer (`response_sentence`);
    - the model is never told the result was cut: an answer that is long is not a statement to repair."""
    settings, _ = enriched
    assert ground_truth(live, "SELECT count(*) FROM policy") == [(300,)]
    runtime = build_runtime(settings)
    model.sql = WIDE[live.backend]
    mark, asked = recorder.mark(), len(model.requests)
    answer = ask(runtime, live, "analyst")
    statements = [call for call in recorder.since(mark) if call.answers]
    assert any((call.payload or {}).get("_response_truncated") or isinstance(call.raised, SupersetResponseTooLarge)
               for call in statements), "the premise: Superset cut or refused the result"
    assert not answer.failed and not answer.deferred, answer.answer
    preview = answer.preview
    assert preview is not None and preview.capped and 0 < preview.row_count < 300, preview
    assert response_sentence(preview.row_count) in answer.answer, answer.answer
    ids = {row[0] for row in ground_truth(live, "SELECT id FROM policy")}
    assert preview.rows and all(row[0] in ids for row in preview.rows)
    assert CUT not in json.dumps(model.requests[asked:])  # never handed to the model to shrink
    observe("L6", answer=answer.answer, rows=preview.row_count, statements=len(statements),
            limits=[(call.request or {}).get("limit") for call in statements],
            how=[type(call.raised).__name__ if call.raised else
                 ("_response_truncated" if (call.payload or {}).get("_response_truncated") else "whole")
                 for call in statements])


# --- L7 ---------------------------------------------------------------------------------------------------------------


def test_reachable_functions_follow_the_schema(live, model, enriched, recorder):
    """L7. `other.median(int)` is in `user_functions()`, which spans every schema a user can define a function in, and
    not in `reachable_user_functions()`, since Superset sets the search path to `public`; Postgres lists no builtin
    `median`. An unqualified `SELECT median(1)` uses the builtin and never `other.median`: Superset runs every
    statement as its SQL parser writes it back for Postgres, which spells `median(x)` as the builtin
    `PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY x)`, answering the double 1.0, where `SELECT other.median(1)` answers
    `other.median`'s integer 1. Asked through mnemiq, the statement is answered with the builtin's 1.0.

    On Oracle, `MNEMIQ_LIVE_OTHER.median`, outside the owner's schema, is reached by its qualified name alone, and
    Oracle has a builtin `MEDIAN` of its own: see `_oracle_functions_follow_the_schema`."""
    settings, _ = enriched
    if live.oracle:
        _oracle_functions_follow_the_schema(live, model, settings, recorder)
        return
    adapter = request_adapter(settings, live.token("analyst"))
    assert "median" in adapter.user_functions()
    assert "median" not in adapter.reachable_user_functions()
    assert "median" not in adapter.builtin_functions()

    def run(sql: str) -> dict:
        return adapter.client.call("execute_sql", {"database_id": live.database_id, "sql": sql, "schema": SCHEMA,
                                                   "timeout": 30})

    unqualified, qualified = run("SELECT median(1) AS m"), run("SELECT other.median(1) AS m")
    executed = unqualified["statements"][0]["executed_sql"]
    assert "PERCENTILE_CONT" in executed.upper() and "MEDIAN" not in executed.upper(), executed
    assert (unqualified["rows"], unqualified["columns"][0]["type"]) == ([{"m": 1.0}], "float64")
    assert (qualified["rows"], qualified["columns"][0]["type"]) == ([{"m": 1}], "int64")
    model.sql = "SELECT median(1) AS m"
    mark = recorder.mark()
    answer = ask(build_runtime(settings), live, "analyst", question="What is the median of one?")
    ran = [statement["executed_sql"] for call in recorder.since(mark) if call.answers and call.payload
           for statement in call.payload["statements"]]
    assert rows_of(answer) == [[1.0]] and isinstance(answer.preview.rows[0][0], float)
    assert ran and all("PERCENTILE_CONT" in sql.upper() for sql in ran)
    observe("L7", decided=answer.trace.asked_sql, executed=ran, answer=answer.answer)


def _oracle_functions_follow_the_schema(live, model, settings, recorder) -> None:
    """L7 on Oracle. The catalogue, read through the extension as `analyst`, answers the qualified call
    `mnemiq_live_other.median` as a function of a user's and the unqualified `median` as none of the schema's, so
    Oracle runs its builtin for it. Run through Superset, `SELECT MEDIAN(1) AS M FROM DUAL` answers 1. Asked through
    mnemiq, the unqualified statement is answered 1 and every statement Superset ran for it calls `MEDIAN` unqualified;
    the qualified call is refused and never run. The statements asked read no table, as on PostgreSQL: Oracle 23ai
    runs a SELECT without FROM, and mnemiq answers no statement reading DUAL, a table no grant names."""
    adapter = request_adapter(settings, live.token("analyst"))
    called = adapter.resolve_called_functions(["median", "mnemiq_live_other.median"])
    assert "mnemiq_live_other.median" in called[0] and "median" not in called[0], called
    ran = adapter.client.call("execute_sql", {"database_id": live.database_id, "sql": "SELECT MEDIAN(1) AS M FROM DUAL",
                                              "schema": live.schema, "timeout": 30})
    assert [list(row.values()) for row in ran["rows"]] == [[1]], ran["rows"]
    runtime = build_runtime(settings)
    model.sql = "SELECT MEDIAN(1) AS M"
    mark = recorder.mark()
    answer = ask(runtime, live, "analyst", question="What is the median of one?")
    sent = [statement["executed_sql"] for call in recorder.since(mark) if call.answers and call.payload
            for statement in call.payload["statements"]]
    assert rows_of(answer) == [[1]], answer.answer
    assert sent and all("MEDIAN(" in sql.upper() and "OTHER" not in sql.upper() for sql in sent), sent
    model.sql = "SELECT MNEMIQ_LIVE_OTHER.MEDIAN(1) AS M"
    mark = recorder.mark()
    refused = ask(runtime, live, "analyst", question="What is the other median of one?")
    assert refused.preview is None and (refused.deferred or refused.failed), refused.answer
    assert [call for call in recorder.since(mark) if call.answers] == []
    observe("L7", decided=answer.trace.asked_sql, executed=sent, answer=answer.answer, refused=refused.answer,
            reason=str(refused.reason_code))


# --- L8 ---------------------------------------------------------------------------------------------------------------


def test_dataset_only_builder_reaches_only_datasets(live, model, enriched, recorder):
    """L8. `policy_only` (Gamma, sql_lab and `datasource_access` on the `policy` dataset alone) is a builder granted
    datasets, not the database.

    - The grants' first probe, a dry run naming every snapshot table, comes back as a payload with `success: false`
      and an `error_type` ending `_SECURITY_ACCESS_ERROR`, never as a tool error: `execute_sql` catches Superset's
      security exception itself. The fallback then grants the tables of `policy` alone, while `party` stays in the
      snapshot.
    - The catalogue is refused to them (`force_dataset_match`), so their function inventory cannot be read, and a
      statement that calls a function (`lower(region)`) is refused and never answered. So is every other statement:
      with the inventory unreadable the decider cannot prove a statement free of calls (an operator can bind to a
      function as a call does), so it answers none, `COUNT(*)` and a plain column read alike, each deferred as
      ungovernable with the same sentence, and nothing is run.
    - The run prints, for each statement, the sentence the answer carries, how many catalogue reads it made and how
      many were refused.

    On Oracle the catalogue is read through the extension's `catalogue_read`, which reads it on the connection
    Superset opens for the person, so it is read for them: each of the three statements is answered, with every
    region's rows, since no row rule applies to `policy_only`, and no catalogue read is refused."""
    settings, _ = enriched
    snapshot = snapshot_of(settings)
    tables = _tables(snapshot)
    policy, party = ("POLICY", "PARTY") if live.oracle else ("policy", "party")
    assert {policy, party} <= set(tables)
    token = live.token("policy_only")
    probe = SupersetMcp(live.mcp_url, DelegatedToken(token)).call(
        "execute_sql", {"database_id": live.database_id, "sql": _probe_as_sent(list(tables)), "schema": live.schema,
                        "timeout": 30, "dry_run": True})
    assert probe["success"] is False and probe["error_type"].endswith("_SECURITY_ACCESS_ERROR"), probe
    grants = resolve_grants(request_adapter(settings, token), snapshot)
    assert grants.objects == frozenset(tables[policy])

    runtime = build_runtime(settings)
    seen = {}
    plain = {POSTGRES: "SELECT id, region FROM policy WHERE id <= 3 ORDER BY id",
             ORACLE: "SELECT ID, REGION FROM POLICY WHERE ID <= 3 ORDER BY ID"}[live.backend]
    function = {POSTGRES: "SELECT lower(region) AS r FROM policy",
                ORACLE: "SELECT LOWER(REGION) AS R FROM POLICY"}[live.backend]
    for name, sql in (("count", REGION_COUNTS[live.backend]), ("function", function),
                      ("plain", plain)):
        model.sql = sql
        mark = recorder.mark()
        answer = ask(runtime, live, "policy_only")
        calls = recorder.since(mark)
        seen[name] = (answer, [call for call in calls if call.answers])
        observe("L8", statement=name, sql=sql, answer=answer.answer, failed=answer.failed, deferred=answer.deferred,
                reason=str(answer.reason_code), attempts=answer.attempts, answered=answer.preview is not None,
                catalogue_reads=len([call for call in calls if call.request.get("force_refresh")]),
                catalogue_refused=len([call for call in calls if call.request.get("force_refresh")
                                       and (call.payload or {}).get("success") is False]))
    if live.oracle:
        truth = {"count": sorted([region, n] for region, n in ground_truth(live, TRUTH_BY_REGION)),
                 "plain": [[1, "west"], [2, "east"], [3, "central"]]}
        for name, (answer, statements) in seen.items():
            assert not answer.failed and not answer.deferred and statements, (name, answer.answer)
            if name == "function":
                assert {row[0] for row in rows_of(answer)} <= {"west", "east", "central"}, name
            else:
                assert rows_of(answer) == truth[name], name
        observe("L8", probe_error_type=probe["error_type"], granted=sorted(grants.objects))
        return
    sentences = {answer.answer for answer, _ in seen.values()}
    assert len(sentences) == 1, sentences
    for name, (answer, statements) in seen.items():
        assert answer.deferred and answer.reason_code == DeferralReason.UNGOVERNABLE, (name, answer.answer)
        assert answer.preview is None and statements == [], name
    observe("L8", probe_error_type=probe["error_type"], probe_error=probe.get("error"),
            granted=sorted(grants.objects), sentence=sentences.pop())


def _probe_as_sent(tables: list[str]) -> str:
    """The grants' first probe naming `tables`, as the adapter sends it: on Oracle each table in Superset's
    spelling."""
    from mnemiq.superset.names import for_superset

    return for_superset(_probe(tables))


# --- L9 ---------------------------------------------------------------------------------------------------------------


def test_value_encodings(live):
    """L9. One `execute_sql` payload holding a `numeric`, a `date`, a `timestamp`, a `timestamptz`, a `json` value and
    NULLs is the payload recorded in `tests/fixtures/superset_execute_sql_types.json` (its columns, rows and row
    count; the values are the seed's, synthetic), and `table_from_payload` types each column by the dtype Superset
    reports for it: a timestamp as `timestamp[us]`, a zoned one as `timestamp[us]` in UTC, an integer as `int64`, and
    every `object` column as pyarrow infers it (the numeric as a double, the date as text, the json value as a struct,
    the all-NULL column as null). `test_a_recorded_live_payload_reads_with_its_types` in `tests/test_superset_payload.py` reads the recorded
    payload in CI.

    On Oracle, the same of `ORACLE_TYPES_SQL` against `tests/fixtures/superset_execute_sql_types_oracle.json`, read
    in CI by `test_a_recorded_live_oracle_payload_reads_with_its_types`: every column named in upper case, the DATE and
    both timestamps as `timestamp[us]`, the zoned one without its zone, the JSON text as a struct and the count as an
    `int64`."""
    client = SupersetMcp(live.mcp_url, DelegatedToken(live.token("analyst")))
    if live.oracle:
        payload = client.call("execute_sql", {"database_id": live.database_id, "sql": ORACLE_TYPES_SQL,
                                              "schema": live.schema, "timeout": 30})
        table = table_from_payload(payload["columns"], payload["rows"])
        observe("L9", columns=payload["columns"], rows=payload["rows"], arrow=[str(t) for t in table.schema.types])
        stable = ("success", "columns", "rows", "row_count", "error", "error_type")
        recorded = json.loads(ORACLE_FIXTURE.read_text())
        assert {key: payload.get(key) for key in stable} == {key: recorded.get(key) for key in stable}
        assert dict(zip(table.column_names, table.schema.types, strict=True)) == {
            "ID": pa.int64(), "PREMIUM": pa.float64(), "ISSUED": pa.timestamp("us"), "ISSUED_AT": pa.timestamp("us"),
            "ISSUED_UTC": pa.timestamp("us"), "DOC": pa.struct([("channel", pa.string()), ("riders", pa.int64())]),
            "NOTHING": pa.null(), "COUNTED": pa.int64()}
        return
    payload = client.call("execute_sql", {"database_id": live.database_id, "sql": TYPES_SQL, "schema": SCHEMA,
                                          "timeout": 30})
    recorded = json.loads(FIXTURE.read_text())
    stable = ("success", "columns", "rows", "row_count", "error", "error_type")
    assert {key: payload.get(key) for key in stable} == {key: recorded.get(key) for key in stable}
    table = table_from_payload(payload["columns"], payload["rows"])
    observe("L9", columns=payload["columns"], arrow=[str(t) for t in table.schema.types])
    assert dict(zip(table.column_names, table.schema.types, strict=True)) == {
        "id": pa.int64(), "premium": pa.float64(), "issued": pa.string(), "issued_at": pa.timestamp("us"),
        "issued_utc": pa.timestamp("us", tz="UTC"),
        "doc": pa.struct([("channel", pa.string()), ("riders", pa.int64())]), "nothing": pa.null()}


# --- L10 --------------------------------------------------------------------------------------------------------------


class _Listener:
    """A TCP listener on 127.0.0.1 that counts the connections it accepts and closes each at once."""

    def __init__(self) -> None:
        self.accepted = 0
        self._socket = socket.socket()
        self._socket.bind(("127.0.0.1", 0))
        self._socket.listen(16)
        self._socket.settimeout(0.2)
        self.port = self._socket.getsockname()[1]
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                connection, _ = self._socket.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            self.accepted += 1
            connection.close()

    def __enter__(self) -> _Listener:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(5)
        self._socket.close()


def test_no_connection_to_the_source_dsn(live, model, tmp_path, monkeypatch, request):
    """L10. `MNEMIQ_PG_DSN` (and the settings' `pg_dsn`) points at a TCP listener that counts the connections it
    accepts. Over an enrichment through Superset, its build and three asks (west, east, analyst), it counts zero. The
    passing control first: a direct deployment's adapter on the same DSN does connect to it.

    On Oracle, whose snapshot is enriched directly, before any server runs: over three asks (west, east, analyst) of a
    server booted on that snapshot, mnemiq's process opens no Oracle connection and no pool (`oracledb.connect` and
    `oracledb.create_pool` count each call). The passing control first: a direct deployment's adapter on a listener's
    address does call them, and the listener counts its connection."""
    from mnemiq.adapters.resolve import adapter_for, source_spec

    if live.oracle:
        import oracledb

        truth = dict(ground_truth(live, TRUTH_BY_REGION))
        # The snapshot is enriched directly from Oracle, so it is made, when this test runs alone, before anything is
        # counted.
        settings, _ = request.getfixturevalue("enriched")
        opened: list[str] = []
        real_connect, real_pool = oracledb.connect, oracledb.create_pool
        monkeypatch.setattr(oracledb, "connect", lambda *a, **k: opened.append("connect") or real_connect(*a, **k))
        monkeypatch.setattr(oracledb, "create_pool", lambda *a, **k: opened.append("pool") or real_pool(*a, **k))
        with _Listener() as listener:
            service = live.oracle_dsn.partition("/")[2]
            plain = oracle_settings(live, model, tmp_path / "direct.duckdb",
                                    target=f"127.0.0.1:{listener.port}/{service}")
            with pytest.raises(Exception):  # noqa: B017 -- whatever the driver raises for a server that hangs up
                adapter_for(source_spec(plain), plain).introspect()
            assert listener.accepted >= 1 and opened, (listener.accepted, opened)
        opened.clear()
        runtime = build_runtime(settings)
        model.sql = REGION_COUNTS[live.backend]
        for user, expected in (("west", [["west", truth["west"]]]), ("east", [["east", truth["east"]]]),
                               ("analyst", sorted([region, n] for region, n in truth.items()))):
            assert rows_of(ask(runtime, live, user)) == expected
        assert opened == []
        return
    with _Listener() as listener:
        dsn = f"postgresql://mnemiq@127.0.0.1:{listener.port}/live"
        plain = direct_settings(live, model, tmp_path / "direct.duckdb", pg_dsn=dsn)
        with pytest.raises(Exception):  # noqa: B017 -- whatever the driver raises for a server that hangs up
            adapter_for(source_spec(plain), plain).introspect()
        assert listener.accepted >= 1
        listener.accepted = 0
        monkeypatch.setenv("MNEMIQ_PG_DSN", dsn)
        settings = superset_settings(live, model, tmp_path / "store.duckdb", pg_dsn=dsn)
        assert settings.superset_mode and settings.pg_dsn == dsn
        enrich_and_build(settings, live.service_key_file)
        runtime = build_runtime(settings)
        model.sql = REGION_COUNTS[live.backend]
        truth = dict(ground_truth(live, TRUTH_BY_REGION))
        for user, expected in (("west", [["west", truth["west"]]]), ("east", [["east", truth["east"]]]),
                               ("analyst", sorted([region, n] for region, n in truth.items()))):
            assert rows_of(ask(runtime, live, user)) == expected
        assert listener.accepted == 0


# --- L11 --------------------------------------------------------------------------------------------------------------


def test_with_a_real_superset_cache(live, model, enriched, recorder, monkeypatch, tmp_path):
    """L11. L2 and L3 again, through a second MCP service on the same Superset whose result cache is a
    `FileSystemCache`. Both hold as they do uncached: each
    builder their own region, and west's narrowed rule seen on the next ask, since Superset keys a cached result on
    the statement after its row rules are applied.

    The cache is shown to be live: a catalogue statement sent without `force_refresh` and asked again after a function
    is created is answered from the cache, without the new function. And a function created after a first ask is in
    the next request's function inventory, which mnemiq reads with `force_refresh`."""
    cached = required("MNEMIQ_TEST_SUPERSET_CACHED_MCP_URL")["MNEMIQ_TEST_SUPERSET_CACHED_MCP_URL"]
    base, _ = enriched
    settings = base.model_copy(update={"superset_mcp_url": cached})
    _two_builders(live, model, settings, recorder, monkeypatch, "L11-L2")
    _narrowed_follow_up(live, model, settings, recorder, "L11-L3")
    if live.oracle:
        _oracle_functions_through_a_cache(live, settings, cached)
        return

    import psycopg

    listing = ("SELECT p.proname FROM pg_catalog.pg_proc AS p JOIN pg_catalog.pg_namespace AS n "
               "ON n.oid = p.pronamespace WHERE n.nspname = 'public' ORDER BY 1")
    client = SupersetMcp(cached, DelegatedToken(live.token("analyst")))

    def listed(force_refresh: bool) -> list:
        request = {"database_id": live.database_id, "sql": listing, "schema": SCHEMA, "timeout": 30}
        if force_refresh:
            request["force_refresh"] = True
        return [row["proname"] for row in client.call("execute_sql", request)["rows"]]

    name = f"mnemiq_live_{int(time.time())}"
    before = request_adapter(settings, live.token("analyst")).user_functions()
    assert name not in before
    assert name not in listed(False)  # now in Superset's cache
    try:
        with psycopg.connect(live.pg_dsn, autocommit=True) as con:
            con.execute(f"CREATE FUNCTION public.{name}() RETURNS integer LANGUAGE sql AS $$ SELECT 1 $$")
        assert name not in listed(False)  # the cache answered, as it was
        assert name in listed(True)
        after = request_adapter(settings, live.token("analyst")).user_functions()
        assert name in after
    finally:
        with psycopg.connect(live.pg_dsn, autocommit=True) as con:
            con.execute(f"DROP FUNCTION IF EXISTS public.{name}()")
    observe("L11", created=name)


def _oracle_functions_through_a_cache(live, settings, cached: str) -> None:
    """L11's cache, on Oracle. A dictionary statement sent through the cached MCP service without `force_refresh`, and
    sent again after the owner creates a function, is answered from the cache, without the new function; with
    `force_refresh` it is read afresh. mnemiq reads Oracle's functions through the extension's `catalogue_read`, never
    through a cached result: a function created after a first request is one the next request's catalogue answers for
    the name."""
    listing = ("SELECT object_name FROM all_objects WHERE owner = 'MNEMIQ_LIVE' AND object_type = 'FUNCTION' "
               "ORDER BY 1")
    client = SupersetMcp(cached, DelegatedToken(live.token("analyst")))

    def listed(force_refresh: bool) -> list:
        request = {"database_id": live.database_id, "sql": listing, "schema": live.schema, "timeout": 30}
        if force_refresh:
            request["force_refresh"] = True
        return [next(iter(row.values())) for row in client.call("execute_sql", request)["rows"]]

    def called(name: str) -> list[str]:
        return request_adapter(settings, live.token("analyst")).resolve_called_functions([name])[0]

    name = f"MNEMIQ_LIVE_{int(time.time())}"
    assert called(name.lower()) == []
    assert name not in listed(False)  # now in Superset's cache
    try:
        with oracle_connection(live) as con:
            con.cursor().execute(f"CREATE FUNCTION {name} RETURN NUMBER IS BEGIN RETURN 1; END;")
        assert name not in listed(False)  # the cache answered, as it was
        assert name in listed(True)
        assert called(name.lower()) == [name.lower()]
    finally:
        with oracle_connection(live) as con:
            con.cursor().execute(f"BEGIN EXECUTE IMMEDIATE 'DROP FUNCTION {name}'; "
                                 "EXCEPTION WHEN OTHERS THEN IF SQLCODE != -4043 THEN RAISE; END IF; END;")
    observe("L11", created=name)


# --- live checks the earlier tasks left owed --------------------------------------------------------------------------


def test_a_statement_past_its_time_limit_reads_as_timed_out(live, enriched, monkeypatch):
    """A statement past the time limit mnemiq gives it reads as that limit (`QueryTimedOut`), the statement's cost for
    the model to make cheaper, never as Superset being unavailable.

    Superset's own limit takes effect only once the database call returns (`SigalrmTimeout`): given 1 second, a count
    over 100 million generated rows (several seconds on the seeded Postgres; Superset refuses `pg_sleep` outright) is
    answered `timed_out` only after it has run to its end. A statement still running when the transport gives up
    reads as the limit too: here the transport's margin is cut to 1 second (`CUT_MARGIN_S`), so it gives up at 2
    seconds, mid-statement.

    On Oracle Superset answers `timed_out` at its limit, while the statement would still be running: its Oracle driver
    reads the database's answer in Python, where Superset's alarm can fire. A count over 400 million generated rows
    (`SLOW`, several seconds run directly) is answered `timed_out` by Superset within 4 seconds (about 1.5 to 1.6
    seconds measured, 2.7 to 2.8 on a heavily loaded machine), and again with the transport's margin cut to 3 seconds
    (`CUT_MARGIN_S`), before the transport gives up at 4 seconds. Whether Oracle stops running the statement is not
    measured here."""
    import mnemiq.superset.adapter as adapter_module
    from mnemiq.adapters.base import QueryTimedOut
    from mnemiq.superset.client import SupersetCallTimedOut

    settings, _ = enriched
    adapter = request_adapter(settings, live.token("analyst"))
    started = time.perf_counter()
    with pytest.raises(QueryTimedOut) as answered:
        adapter.execute_arrow(SLOW[live.backend], timeout_s=1)
    ran = time.perf_counter() - started
    if live.oracle:
        # Superset's own `timed_out`, at its limit: before the statement would end (several seconds run directly).
        assert answered.value.__cause__ is None and ran < 4, ran
    else:
        assert answered.value.__cause__ is None and ran > 2  # Superset's own `timed_out`, once the statement had ended
    margin = CUT_MARGIN_S[live.backend]
    monkeypatch.setattr(adapter_module, "TRANSPORT_MARGIN_S", margin)
    started = time.perf_counter()
    with pytest.raises(QueryTimedOut) as gave_up:
        adapter.execute_arrow(SLOW[live.backend], timeout_s=1)
    waited = time.perf_counter() - started
    if live.oracle:
        # Superset answers at its limit, before the transport, given up at the limit and the margin, would.
        assert gave_up.value.__cause__ is None and waited < 1 + margin, waited
    else:
        assert isinstance(gave_up.value.__cause__, SupersetCallTimedOut)
    observe("timeout", superset_answered_after=round(ran, 2), transport_gave_up_after=round(waited, 2))


LONG_ROWS = {POSTGRES: "SELECT g, repeat('x', 120) AS wide FROM generate_series(1, 1000) AS g ORDER BY g",
             ORACLE: "SELECT LEVEL AS g, RPAD('x', 120, 'x') AS wide FROM DUAL CONNECT BY LEVEL <= 1000 ORDER BY g"}


def test_an_answer_larger_than_one_response_is_its_first_rows(live, enriched):
    """1,000 rows of 120 characters each: more than rc2's MCP service sends in one response, whose answer carries each
    row twice. Read as an answer (`execute_answer`), they are the statement's own first rows, marked with how many came;
    read as any other result (`execute_arrow`), they are refused, as before."""
    settings, _ = enriched
    adapter = request_adapter(settings, live.token("analyst"))
    table = adapter.execute_answer(LONG_ROWS[live.backend])
    sent = sent_of(table)
    assert sent is not None and 0 < sent < 1000 and table.num_rows == sent, (sent, table.num_rows)
    assert table.column(0).to_pylist() == list(range(1, sent + 1))
    with pytest.raises(ResultCut):
        adapter.execute_arrow(LONG_ROWS[live.backend])

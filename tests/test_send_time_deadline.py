"""A statement the turn's budget withholds is withheld at the moment it would be sent: after the wait to be let in and
the setup, right before the source receives it, and before each statement an adapter sends again (M531-M533). A
model request is held to the turn's deadline before each resend too: a provider's retry of a writer or corrector call
that is not the turn's first is not sent once the deadline has passed.

The check is the read path's `before_send`, as a watched write's is (`test_send_time_write_check.py`): `run` hands
it to an adapter that takes it, and calls it right before an adapter that cannot."""

from __future__ import annotations

from contextlib import contextmanager

import duckdb
import httpx
import pyarrow as pa
import pytest

from mnemiq.execute.runner import StatementWithheld, run


def _withhold():
    raise StatementWithheld()


class _Waiting:
    """An admission that runs `meanwhile` while the call waits to be let in, then lets it in."""

    def __init__(self, meanwhile, pooled: bool = False):
        self.meanwhile, self.pooled = meanwhile, pooled

    @contextmanager
    def admitted(self, timeout_s):
        self.meanwhile()
        yield


# --- the runner ----------------------------------------------------------------------------------------------------


class _Takes:
    """An adapter whose read takes the check, and sends once it passes."""

    def __init__(self):
        self.sent = []

    def execute_arrow(self, sql, timeout_s=None, *, before_send=None):
        if before_send is not None:
            before_send()
        self.sent.append(sql)
        return pa.table({"n": [1]})


class _Plain:
    """An adapter whose read cannot take it."""

    def __init__(self, order):
        self.order = order

    def execute_arrow(self, sql, timeout_s=None):
        self.order.append("sent")
        return pa.table({"n": [1]})


def test_run_hands_the_check_to_an_adapter_that_takes_it():
    adapter, order = _Takes(), []
    run(adapter, "SELECT 1", before_send=lambda: order.append("checked"))
    assert order == ["checked"] and adapter.sent == ["SELECT 1"]


def test_run_checks_right_before_an_adapter_that_cannot_take_it():
    order = []
    run(_Plain(order), "SELECT 1", before_send=lambda: order.append("checked"))
    assert order == ["checked", "sent"]


def test_a_withheld_statement_is_neither_sent_nor_read_as_the_sources_failure():
    adapter = _Takes()
    with pytest.raises(StatementWithheld):
        run(adapter, "SELECT 1", before_send=_withhold)
    order = []
    with pytest.raises(StatementWithheld):
        run(_Plain(order), "SELECT 1", before_send=_withhold)
    assert adapter.sent == [] and order == []


# --- the adapters --------------------------------------------------------------------------------------------------


def test_a_duckdb_read_is_checked_after_the_wait_to_be_let_in_and_sends_nothing_withheld(tmp_path):
    from mnemiq.adapters.duckdb import execute_bounded

    con = duckdb.connect(str(tmp_path / "source.duckdb"))
    con.execute("CREATE SEQUENCE s")
    order = []
    execute_bounded(con, "SELECT 1 AS n", None, (), _Waiting(lambda: order.append("let in")),
                    before_send=lambda: order.append("checked"))
    assert order == ["let in", "checked"]
    with pytest.raises(StatementWithheld):
        execute_bounded(con, "SELECT nextval('s') AS n", None, before_send=_withhold)
    assert con.execute("SELECT nextval('s')").fetchone() == (1,)  # the withheld read never advanced it


def test_the_duckdb_adapters_read_takes_the_check(tmp_path):
    from mnemiq.adapters.duckdb import DuckDBAdapter

    path = tmp_path / "claims.duckdb"
    duckdb.connect(str(path)).execute("CREATE TABLE claim (n INTEGER); INSERT INTO claim VALUES (7)").close()
    adapter = DuckDBAdapter.duckdb(str(path))
    order = []
    table = run(adapter, "SELECT n FROM claim", before_send=lambda: order.append("checked"))
    assert order == ["checked"] and table.table.column("n").to_pylist() == [7]


def test_a_federated_read_hands_the_check_to_the_call(monkeypatch):
    import mnemiq.adapters.federated as federated
    from mnemiq.adapters.federated import FederatedAdapter

    handed = {}
    monkeypatch.setattr(federated, "execute_bounded",
                        lambda con, sql, timeout_s, setup=(), admission=None, before_send=None, checked=False:
                        handed.update(before_send=before_send) or pa.table({"n": [1]}))
    adapter = FederatedAdapter.__new__(FederatedAdapter)
    adapter._con, adapter.registry, adapter._admission = object(), {}, None
    adapter.execute_arrow("SELECT 1", before_send=_withhold)
    assert handed["before_send"] is _withhold


def test_an_oracle_read_is_checked_after_its_connection_and_before_its_statement(monkeypatch):
    import tests.test_oracle_call_timeout_on_a_closed_connection as fake

    executed: list[str] = []
    monkeypatch.setattr(fake._Cursor, "execute", lambda self, sql, **binds: executed.append(sql))
    adapter = fake._pooled(fake._Connection())
    with pytest.raises(StatementWithheld):
        adapter.execute_arrow("SELECT 1 FROM dual", before_send=_withhold)
    assert "SELECT 1 FROM dual" not in executed
    adapter.execute_arrow("SELECT 1 FROM dual", before_send=lambda: None)
    assert "SELECT 1 FROM dual" in executed


def test_a_sqlite_read_takes_the_check(tmp_path):
    import sqlite3

    from mnemiq.adapters.sqlite import SQLiteAdapter

    path = tmp_path / "claims.sqlite"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE claim (n INTEGER)")
    con.execute("INSERT INTO claim VALUES (7)")
    con.commit()
    con.close()
    adapter = SQLiteAdapter(str(path))
    with pytest.raises(StatementWithheld):
        adapter.execute_arrow("SELECT n FROM claim", before_send=_withhold)
    order = []
    table = adapter.execute_arrow("SELECT n FROM claim", before_send=lambda: order.append("checked"))
    assert order == ["checked"] and table.column("n").to_pylist() == [7]


def test_a_postgres_read_is_checked_after_its_timeout_is_set_and_before_its_statement():
    from mnemiq.adapters.pg import PostgresAdapter

    executed = []

    class _Cursor:
        description = [type("D", (), {"name": "n"})()]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def execute(self, sql):
            executed.append(sql)

        def fetchall(self):
            return [(7,)]

    adapter = PostgresAdapter.__new__(PostgresAdapter)
    adapter._con = type("C", (), {"cursor": lambda self: _Cursor()})()
    with pytest.raises(StatementWithheld):
        adapter.execute_arrow("SELECT n FROM claim", timeout_s=5.0, before_send=_withhold)
    assert executed == ["SET statement_timeout = 5000"]
    executed.clear()
    adapter.execute_arrow("SELECT n FROM claim", timeout_s=5.0, before_send=lambda: executed.append("checked"))
    assert executed == ["SET statement_timeout = 5000", "checked", "SELECT n FROM claim"]


def test_a_superset_answer_is_checked_before_each_ask(monkeypatch):
    """Superset's answer is asked again, smaller, when it refuses one too large to send: each ask is a statement sent,
    checked before it is. The dry run each ask is checked by before it is sent runs no statement (`statements_run`)."""
    from tests.superset_fake import statements_run
    from tests.test_superset_adapter import REGION_COUNTS, SQL, TOO_LARGE, _adapter

    checks = []
    adapter = _adapter([TOO_LARGE, REGION_COUNTS])
    adapter.execute_answer(SQL, before_send=lambda: checks.append(len(statements_run(adapter.client.calls))))
    assert checks == [0, 1]  # before the first ask, and before the second
    withheld = _adapter([TOO_LARGE, REGION_COUNTS])
    with pytest.raises(StatementWithheld):
        withheld.execute_answer(SQL, before_send=_withhold)
    assert statements_run(withheld.client.calls) == []
    read = _adapter(REGION_COUNTS)
    with pytest.raises(StatementWithheld):
        read.execute_arrow(SQL, before_send=_withhold)
    assert statements_run(read.client.calls) == []


# --- the agent -----------------------------------------------------------------------------------------------------


def test_a_later_candidate_let_in_past_the_budget_is_not_sent(monkeypatch):
    """The first candidate's statement went to the source; the second is written in time, but its wait to be let in
    carries it past the budget: it is withheld at the send, not run (M531)."""
    from mnemiq.agent.budget import Budget
    from tests.test_agent import _answer, _Clock, _gated, _SlowWriter, _sql, _VotingAdapter

    clock = _Clock(monkeypatch)

    class _AdmittingSlowly(_VotingAdapter):
        def __init__(self):
            self.queries = []

        def execute_arrow(self, sql, timeout_s=None, *, before_send=None):
            clock.now += 1.5  # the wait to be let in
            if before_send is not None:
                before_send()
            self.queries.append(sql)
            return super().execute_arrow(sql, timeout_s)

    agent = _gated([], 3, "decline")
    agent.generator = _SlowWriter([_sql("count(*)"), _sql("count(1)"), _sql("count(2)")], clock, [1.0, 27.0])
    agent.adapter, agent.budget = _AdmittingSlowly(), Budget(wall_clock_s=30.0)
    ans = _answer(agent)
    assert len(agent.adapter.queries) == 1 and ans.candidate_fates == ("ran", "out_of_time")


def test_a_repair_let_in_past_the_budget_is_not_sent(monkeypatch):
    """The source rejected the first query with time left; the repair is written in time but let in past the budget:
    withheld at the send, and the failure stands (M533)."""
    from mnemiq.agent.budget import Budget
    from mnemiq.execute.runner import ExecutionError
    from tests.test_agent import _OUT_OF_TIME, _SQL3, _agent, _answer, _Clock, _FakeAdapter

    clock = _Clock(monkeypatch)

    class _RejectingThenSlow(_FakeAdapter):
        def execute_arrow(self, sql, timeout_s=None, *, before_send=None):
            clock.now += 10.0 if not self.queries else 21.0  # the repair waits 21 s to be let in
            if before_send is not None:
                before_send()
            self.queries.append(sql)
            raise ExecutionError("The source rejected this query.")

    agent = _agent(_SQL3, adapter=_RejectingThenSlow(), budget=Budget(wall_clock_s=30.0, max_attempts=3))
    result = _answer(agent)
    assert len(agent.adapter.queries) == 1
    assert result.failed and _OUT_OF_TIME in result.answer


# --- the model client ----------------------------------------------------------------------------------------------


_COMPLETION = {"id": "c", "object": "chat.completion", "created": 0, "model": "m",
               "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}


def _client(sent: list):
    """An `LLMClient` over a provider that rate-limits the first request and answers the next."""
    from openai import OpenAI

    from mnemiq.config import Settings
    from mnemiq.llm.client import LLMClient

    def handler(request):
        sent.append(request)
        if len(sent) == 1:
            return httpx.Response(429, headers={"retry-after-ms": "1"}, json={"error": {"message": "slow down"}})
        return httpx.Response(200, json=_COMPLETION)

    client = LLMClient(Settings(llm_base_url="http://llm.test/v1", llm_api_key="k", llm_model="m",
                                llm_prompt_cut_check=False))
    client._client = OpenAI(base_url="http://llm.test/v1", api_key="k",
                            http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    return client


def test_a_request_the_deadline_forbids_resending_is_not_resent():
    from mnemiq.llm.client import RequestWithheld, send_while

    sent = []
    with send_while(lambda: False, first_request_free=True), pytest.raises(RequestWithheld):
        _client(sent).complete("system", "user")
    assert len(sent) == 1


def test_a_request_is_resent_while_the_deadline_allows():
    from mnemiq.llm.client import send_while

    sent = []
    with send_while(lambda: True):
        assert _client(sent).complete("system", "user") == "ok"
    assert len(sent) == 2


def test_with_no_deadline_set_the_provider_client_retries_as_before():
    sent = []
    assert _client(sent).complete("system", "user") == "ok"
    assert len(sent) == 2


def test_the_planner_holds_each_writer_call_but_the_turns_first_to_the_deadline():
    """The turn's first writer call is never held; a repair's, and a plan that is not the turn's first, are."""
    from mnemiq.generate.generator import FakeGenerator
    from mnemiq.generate.plan_query import plan_query
    from mnemiq.llm.client import _SENDS
    from tests.test_plan_query import _GRANTS, _Deadline, _packet, _snapshot

    class _Seeing(FakeGenerator):
        def __init__(self, replies):
            super().__init__(replies)
            self.held = []

        def propose(self, packet, feedback=None, strategy=None):
            self.held.append(_SENDS.get())
            return super().propose(packet, feedback, strategy)

    deadline = _Deadline()
    generator = _Seeing(['{"sql": "SELECT * FROM CLAIM"}', '{"sql": "SELECT claim_identifier FROM CLAIM"}'])
    plan_query(_packet(), _snapshot(), _GRANTS, generator, target="duckdb", deadline=deadline)
    first, repair = generator.held
    # The turn's first writer call: its first request goes whatever the time, its resends only in time (M533).
    assert first is not None and first.first_request_free and first.allowed() is True
    assert repair is not None and not repair.first_request_free and repair.allowed() is True
    deadline.expired = True
    assert repair.allowed() is False and first.allowed() is False
    later = _Seeing(['{"sql": "SELECT claim_identifier FROM CLAIM"}'])
    deadline.expired = False
    plan_query(_packet(), _snapshot(), _GRANTS, later, target="duckdb", deadline=deadline, first=False)
    assert later.held[0] is not None and not later.held[0].first_request_free


def test_with_no_deadline_the_planner_sets_no_allowance():
    """No deadline, no allowance: every call keeps the provider client's own retries."""
    from mnemiq.generate.generator import FakeGenerator
    from mnemiq.generate.plan_query import plan_query
    from mnemiq.llm.client import _SENDS
    from tests.test_plan_query import _GRANTS, _packet, _snapshot

    seen = []

    class _Seeing(FakeGenerator):
        def propose(self, packet, feedback=None, strategy=None):
            seen.append(_SENDS.get())
            return super().propose(packet, feedback, strategy)

    plan_query(_packet(), _snapshot(), _GRANTS,
               _Seeing(['{"sql": "SELECT * FROM CLAIM"}', '{"sql": "SELECT claim_identifier FROM CLAIM"}']),
               target="duckdb")
    assert seen == [None, None]


def test_the_planner_holds_a_correction_to_the_deadline():
    from mnemiq.generate.generator import FakeGenerator
    from mnemiq.generate.plan_query import plan_query
    from mnemiq.llm.client import _SENDS
    from tests.test_plan_query import _GRANTS, _Deadline, _packet, _snapshot

    seen = []

    class _Corrector:
        def correct(self, sql, message):
            seen.append(_SENDS.get())
            return "SELECT status FROM CLAIM ORDER BY status DESC NULLS LAST FETCH FIRST 5 ROWS ONLY"

    snapshot = _snapshot()
    snapshot = snapshot.model_copy(update={"columns": [
        column.model_copy(update={"name": column.name.upper(), "id": f"{column.object_id}.{column.name.upper()}"})
        for column in snapshot.columns]})
    deadline = _Deadline()
    plan_query(_packet(), snapshot, _GRANTS,
               FakeGenerator(['{"sql": "SELECT status FROM CLAIM ORDER BY status DESC FETCH FIRST 5 ROWS ONLY"}']),
               dialect="oracle", target="oracle", corrector=_Corrector(), deadline=deadline)
    (held,) = seen
    assert held is not None and not held.first_request_free and held.allowed() is True
    deadline.expired = True
    assert held.allowed() is False


# --- the look after: each request, each adapter's own wait and resend ---------------------------------------------


def _withhold_from(n):
    """A check that lets `n` sends through and withholds the next."""
    calls = []

    def check():
        calls.append(1)
        if len(calls) > n:
            raise StatementWithheld()
    return check, calls


def test_a_later_calls_first_request_is_not_sent_past_the_deadline():
    """The deadline passed while the prompt was built: the request is not sent, and the caller hears it was withheld."""
    from mnemiq.llm.client import RequestWithheld, send_while

    sent = []
    with send_while(lambda: False), pytest.raises(RequestWithheld):
        _client(sent).complete("system", "user")
    assert sent == []


def test_the_turns_first_request_goes_and_its_resend_is_held_to_the_deadline():
    from mnemiq.llm.client import RequestWithheld, send_while

    sent = []
    with send_while(lambda: False, first_request_free=True), pytest.raises(RequestWithheld):
        _client(sent).complete("system", "user")
    assert len(sent) == 1


def _client_answering(sent: list, first: httpx.Response):
    from openai import OpenAI

    from mnemiq.config import Settings
    from mnemiq.llm.client import LLMClient

    def handler(request):
        sent.append(request)
        return first if len(sent) == 1 else httpx.Response(200, json=_COMPLETION)

    client = LLMClient(Settings(llm_base_url="http://llm.test/v1", llm_api_key="k", llm_model="m",
                                llm_prompt_cut_check=False))
    client._client = OpenAI(base_url="http://llm.test/v1", api_key="k",
                            http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    return client


def test_a_provider_that_says_not_to_retry_is_not_retried():
    """The provider's own word (`x-should-retry: false`) stands, as the provider client reads it."""
    from mnemiq.llm.client import ModelUnavailable, send_while

    sent = []
    refusal = httpx.Response(429, headers={"x-should-retry": "false"}, json={"error": {"message": "no"}})
    with send_while(lambda: True), pytest.raises(ModelUnavailable):
        _client_answering(sent, refusal).complete("system", "user")
    assert len(sent) == 1


def test_a_retry_after_given_as_a_date_is_read():
    from email.utils import format_datetime
    from datetime import datetime, timedelta, timezone

    from mnemiq.llm.client import _backoff

    class _Refused:
        response = httpx.Response(429, headers={
            "retry-after": format_datetime(datetime.now(timezone.utc) + timedelta(seconds=3), usegmt=True)})

    assert 1.0 <= _backoff(_Refused(), 0) <= 3.5


def test_a_mysql_statement_rerun_after_a_reattach_is_checked_again():
    """The connection dropped mid-statement; the statement is run again on a new one, which the deadline has passed:
    withheld there, and the withholding is not cleaned into a source error."""
    import duckdb

    from tests.test_mysql_source import Killer, Session, adapter

    class DropsOnce(Session):
        dropped, dead = False, False

        def execute(self, query):
            if query.startswith("ATTACH"):
                self.dead = False
            elif "mysql_query" in query and "CONNECTION_ID()" not in query:
                if self.dead:
                    raise duckdb.IOException("MySQL server has gone away")
                if not self.dropped:
                    self.dropped = self.dead = True
                    raise duckdb.IOException("Lost connection to MySQL server during query")
            return super().execute(query)

    con = DropsOnce(finish_s=0.01)
    a = adapter(con)
    a._new_killer = lambda: Killer(con)
    check, calls = _withhold_from(1)
    with pytest.raises(StatementWithheld):
        a.execute_arrow("SELECT 1", before_send=check)
    assert len(calls) == 2  # before the first run, and before the run on the new connection


def test_sqlite_checks_after_starting_its_timeout_and_right_before_the_statement(tmp_path, monkeypatch):
    import sqlite3

    import mnemiq.adapters.sqlite as sqlite_module
    from mnemiq.adapters.sqlite import SQLiteAdapter

    path = tmp_path / "claims.sqlite"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE claim (n INTEGER)")
    con.commit()
    con.close()
    order = []
    real = sqlite_module.threading.Timer

    class _Timer(real):
        def start(self):
            order.append("timer")
            return super().start()

    monkeypatch.setattr(sqlite_module.threading, "Timer", _Timer)
    SQLiteAdapter(str(path)).execute_arrow("SELECT n FROM claim", timeout_s=5.0,
                                           before_send=lambda: order.append("checked"))
    assert order == ["timer", "checked"]


def test_a_superset_answer_withheld_after_a_row_was_measured_is_that_row():
    """Two refusals, then one row measured, then an ask for more that the deadline withholds: the measured row is the
    answer, marked as a prefix, as when Superset refuses that last ask."""
    from mnemiq.execute.cut import sent_of
    from tests.superset_fake import statements_run
    from tests.test_superset_adapter import SQL, _adapter, _sized

    adapter = _adapter(_sized(30, 2000))
    asked = []

    def check():
        asked.append(1)
        if len(statements_run(adapter.client.calls)) >= 3:  # the ask after the one that measured a row
            raise StatementWithheld()

    table = adapter.execute_answer(SQL, before_send=check)
    assert table.num_rows == 1 and sent_of(table) == 1


def test_the_superset_client_checks_after_its_handshake_and_before_the_tool(monkeypatch):
    import mcp

    from tests.superset_fake import FakeSuperset
    from tests.test_superset_client import REQUEST, _client

    order = []
    real = mcp.ClientSession.initialize

    async def initialize(self, *args, **kwargs):
        result = await real(self, *args, **kwargs)
        order.append("handshake")
        return result

    monkeypatch.setattr(mcp.ClientSession, "initialize", initialize)
    with FakeSuperset(as_rc2=False) as fake:
        fake.reply("execute_sql", lambda request, authorization: {"rows": [], "columns": []})
        _client(fake.url).call("execute_sql", REQUEST, before_send=lambda: order.append(f"checked:{len(fake.calls)}"))
        assert order == ["handshake", "checked:0"] and len(fake.calls) == 1
        with pytest.raises(StatementWithheld):
            _client(fake.url).call("execute_sql", REQUEST, before_send=_withhold)
        assert len(fake.calls) == 1  # nothing more reached the tool


def test_the_superset_adapter_hands_the_check_to_a_client_that_takes_it():
    from tests.superset_fake import RecordingClient, no_rules
    from tests.test_superset_adapter import REGION_COUNTS, SQL
    from mnemiq.superset.adapter import SupersetSqlAdapter

    handed = []

    class _Taking(RecordingClient):
        def call(self, tool, request, *, timeout_s=None, before_send=None):
            if tool == "execute_sql":
                handed.append(before_send)
            return super().call(tool, request, timeout_s=timeout_s)

    adapter = SupersetSqlAdapter(_Taking(no_rules(REGION_COUNTS)), database_id=7, schema="sales")
    check = lambda: None  # noqa: E731
    adapter.execute_arrow(SQL, before_send=check)
    assert handed == [None, check]  # its dry run is no send, and is handed no check; the statement is handed its own


def test_a_withheld_writer_or_corrector_request_stops_the_plan():
    """A request the deadline withholds (`RequestWithheld`) is the planner's stop for time, not a model failure."""
    from mnemiq.generate.generator import FakeGenerator
    from mnemiq.generate.plan_query import Deferred, plan_query
    from mnemiq.llm.client import RequestWithheld
    from tests.test_plan_query import _GRANTS, _Deadline, _packet, _snapshot

    class _Withheld(FakeGenerator):
        def propose(self, packet, feedback=None, strategy=None):
            raise RequestWithheld()

    outcome = plan_query(_packet(), _snapshot(), _GRANTS, _Withheld([]), target="duckdb", deadline=_Deadline(),
                         first=False)
    assert isinstance(outcome, Deferred) and outcome.out_of_time

    deadline = _Deadline()

    class _WithheldCorrection:
        def correct(self, sql, message):
            deadline.expired = True  # as a withheld request means: the deadline has passed
            raise RequestWithheld()

    snapshot = _snapshot()
    snapshot = snapshot.model_copy(update={"columns": [
        column.model_copy(update={"name": column.name.upper(), "id": f"{column.object_id}.{column.name.upper()}"})
        for column in snapshot.columns]})
    generator = FakeGenerator(['{"sql": "SELECT status FROM CLAIM ORDER BY status DESC FETCH FIRST 5 ROWS ONLY"}'] * 3)
    outcome = plan_query(_packet(), snapshot, _GRANTS, generator, dialect="oracle", target="oracle",
                         corrector=_WithheldCorrection(), deadline=deadline)
    assert isinstance(outcome, Deferred) and outcome.out_of_time and len(generator.calls) == 1


# --- the seventh look: each HTTP request, a withheld retry's outcome, a zero wait --------------------------------


def test_a_retry_withheld_for_time_is_a_stop_not_a_model_outage():
    """The provider failed a request in a way worth retrying and the deadline withholds the retry: the call is stopped
    for time (`RequestWithheld`), the provider's error kept as its cause, not reported as the model being down."""
    from openai import APIError

    from mnemiq.llm.client import RequestWithheld, send_while

    sent = []
    refused = httpx.Response(429, headers={"retry-after-ms": "1"}, json={"error": {"message": "slow down"}})
    with send_while(lambda: False, first_request_free=True), pytest.raises(RequestWithheld) as caught:
        _client_answering(sent, refused).complete("system", "user")
    assert len(sent) == 1 and isinstance(caught.value.__cause__, APIError)


def test_a_turn_whose_writer_retry_is_withheld_ends_out_of_time():
    """Through the agent: the writer's first request is rate-limited and the budget is spent, so its retry is withheld.
    The turn ends as one that ran out of time, not as a model outage."""
    from mnemiq.agent.budget import Budget
    from mnemiq.agent.loop import Agent
    from mnemiq.agent.synthesize import FakeSynthesizer
    from mnemiq.cache.store import L1Cache, TwoTierCache
    from mnemiq.contract import DeferralReason
    from mnemiq.generate.generator import LLMGenerator
    from tests.test_agent import _GRANTS, _IDENTITY, _FakeAdapter, _packet, _snapshot

    sent = []
    refused = httpx.Response(429, headers={"retry-after-ms": "1"}, json={"error": {"message": "slow down"}})
    agent = Agent(generator=LLMGenerator(_client_answering(sent, refused)), synthesizer=FakeSynthesizer("x"),
                  adapter=_FakeAdapter(), cache=TwoTierCache(L1Cache()), budget=Budget(wall_clock_s=0.0))
    answer = agent.answer(_packet(), _snapshot(), _GRANTS, _IDENTITY)
    assert len(sent) == 1
    assert answer.failed and answer.reason_code is DeferralReason.EXECUTION_FAILED


@pytest.mark.parametrize("retry_after", ["0", "Thu, 01 Jan 2026 00:00:00 GMT"])
def test_a_zero_or_past_retry_after_waits_as_the_provider_client_does(retry_after):
    """A wait of nothing, or a date already past, is no wait the provider client takes: it waits its own jittered time,
    so a passing rate limit is not spent through in milliseconds."""
    from mnemiq.llm.client import _backoff

    class _Refused:
        response = httpx.Response(429, headers={"retry-after": retry_after})

    assert _backoff(_Refused(), 0) >= 0.3


def _held_openai(handler):
    from openai import OpenAI

    from mnemiq.config import Settings
    from mnemiq.llm.client import LLMClient, held_http_client

    client = LLMClient(Settings(llm_base_url="http://llm.test/v1", llm_api_key="k", llm_model="m",
                                llm_prompt_cut_check=False))
    client._client = OpenAI(base_url="http://llm.test/v1", api_key="k",
                            http_client=held_http_client(local_only=False, transport=httpx.MockTransport(handler)))
    return client


def test_a_redirected_request_is_held_to_the_deadline_at_each_hop():
    """The provider redirects a request just as the budget runs out: the redirected request is not sent."""
    from mnemiq.llm.client import RequestWithheld, send_while

    state, seen = {"in_time": True}, []

    def handler(request):
        seen.append(str(request.url))
        if len(seen) == 1:
            state["in_time"] = False  # the budget runs out as the redirect comes back
            return httpx.Response(307, headers={"location": "http://llm.test/v1/elsewhere/chat/completions"})
        return httpx.Response(200, json=_COMPLETION)

    with send_while(lambda: state["in_time"]), pytest.raises(RequestWithheld):
        _held_openai(handler).complete("system", "user")
    assert len(seen) == 1


def test_a_redirect_is_followed_while_time_remains():
    from mnemiq.llm.client import send_while

    seen = []

    def handler(request):
        seen.append(str(request.url))
        if len(seen) == 1:
            return httpx.Response(307, headers={"location": "http://llm.test/v1/elsewhere/chat/completions"})
        return httpx.Response(200, json=_COMPLETION)

    with send_while(lambda: True):
        assert _held_openai(handler).complete("system", "user") == "ok"
    assert len(seen) == 2


@pytest.mark.parametrize("local_only", [True, False])
def test_the_model_clients_http_client_holds_each_request(local_only):
    """The client the model is called through carries the hook that reads each request against the allowance."""
    from mnemiq.config import Settings
    from mnemiq.llm.client import LLMClient, _held_request

    client = LLMClient(Settings(llm_base_url="http://127.0.0.1:9/v1", llm_api_key="k", llm_model="m",
                                local_only=local_only))
    assert _held_request in client._client._client.event_hooks["request"]
    assert client._client._client.follow_redirects is (not local_only)


def test_the_superset_client_checks_as_the_tool_call_is_sent(monkeypatch):
    """The SDK queues the tool call for its transport: the check is read as that request goes, after `call_tool`
    handed it over, not before."""
    import mcp

    from tests.superset_fake import FakeSuperset
    from tests.test_superset_client import REQUEST, _client

    order = []
    real = mcp.ClientSession.call_tool

    async def call_tool(self, *args, **kwargs):
        order.append("queued")
        return await real(self, *args, **kwargs)

    monkeypatch.setattr(mcp.ClientSession, "call_tool", call_tool)
    with FakeSuperset(as_rc2=False) as fake:
        fake.reply("execute_sql", lambda request, authorization: {"rows": [], "columns": []})
        _client(fake.url).call("execute_sql", REQUEST, before_send=lambda: order.append("checked"))
        assert order == ["queued", "checked"] and len(fake.calls) == 1
        with pytest.raises(StatementWithheld):
            _client(fake.url).call("execute_sql", REQUEST, before_send=_withhold)
        assert len(fake.calls) == 1


def test_the_turns_free_first_request_passes_the_http_hook_past_the_deadline():
    """The turn's first writer request goes whatever the time, through the HTTP hook as through the client."""
    from mnemiq.llm.client import send_while

    seen = []

    def handler(request):
        seen.append(1)
        return httpx.Response(200, json=_COMPLETION)

    with send_while(lambda: False, first_request_free=True):
        assert _held_openai(handler).complete("system", "user") == "ok"
    assert len(seen) == 1


def test_a_redirect_withheld_on_the_last_attempt_is_still_a_stop_for_time():
    """Two rate limits spend the retries; the last attempt is redirected just as the budget runs out, and the hook
    withholds the redirect. No retry is left to read the allowance, so the withheld request itself says what happened:
    a stop for time, not a model outage."""
    from mnemiq.llm.client import RequestWithheld, send_while

    state, seen = {"in_time": True}, []

    def handler(request):
        seen.append(1)
        if len(seen) <= 2:
            return httpx.Response(429, headers={"retry-after-ms": "1"}, json={"error": {"message": "slow down"}})
        state["in_time"] = False
        return httpx.Response(307, headers={"location": "http://llm.test/v1/elsewhere/chat/completions"})

    with send_while(lambda: state["in_time"]), pytest.raises(RequestWithheld):
        _held_openai(handler).complete("system", "user")
    assert len(seen) == 3


# --- the eighth look: a redirected tool call, a slow connection, a metric's hand-off past the budget -----------------


def test_a_redirected_tool_call_is_checked_again_and_withheld_past_the_deadline():
    """Superset answers the tool call with a 307 as the deadline passes: the call sent again is withheld, and nothing
    reaches the tool."""
    from tests.superset_fake import FakeSuperset
    from tests.test_superset_client import REQUEST, _client

    check, calls = _withhold_from(1)  # the first send goes; the redirected one is past the deadline
    with FakeSuperset(as_rc2=False) as fake:
        fake.reply("execute_sql", lambda request, authorization: {"rows": [], "columns": []})
        fake.redirect_next_tool_call()
        with pytest.raises(StatementWithheld):
            _client(fake.url).call("execute_sql", REQUEST, before_send=check)
        assert len(calls) == 2 and fake.calls == []


def test_the_superset_check_is_read_as_the_request_is_written_once_per_request():
    """The hook marks the tool call and checks nothing itself: the check is read once, as httpcore writes the request's
    headers, after the wait for a connection and its setup."""
    import anyio
    import httpx as httpx_module

    from mnemiq.superset.client import DelegatedToken, SupersetMcp, _Exchange

    checks = []
    exchange = _Exchange(before_send=lambda: checks.append(1))
    client = SupersetMcp("http://superset.test/mcp", DelegatedToken("t"))._http_client(exchange)
    request = httpx_module.Request("POST", "http://superset.test/mcp",
                                   json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {}})

    async def go():
        for hook in client.event_hooks["request"]:
            await hook(request)
        assert checks == []  # not at the hook: before the connection
        import httpcore

        trace = request.extensions["trace"]
        await trace("connection.connect_tcp.started", {})
        assert checks == []
        await trace("http11.send_request_headers.started", {"request": httpcore.Request(b"POST", b"http://s.test/mcp")})
        assert checks == [1]

    anyio.run(go)


class _SlowConnecting:
    """httpcore's in-memory network whose connect runs `meanwhile` (the deadline passing during it), recording what is
    written."""

    def __init__(self, meanwhile, reply: bytes):
        import httpcore

        self.meanwhile, self.written = meanwhile, []
        outer = self

        class _Stream(httpcore.MockStream):
            def write(self, buffer, timeout=None):
                outer.written.append(buffer)

        class _Backend(httpcore.MockBackend):
            def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
                outer.meanwhile()
                return _Stream([reply])

        self.backend = _Backend([reply])

    def transport(self):
        import httpcore

        transport = httpx.HTTPTransport()
        transport._pool = httpcore.ConnectionPool(network_backend=self.backend)
        return transport


def _http_reply(payload: dict) -> bytes:
    import json

    body = json.dumps(payload).encode()
    return (b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + str(len(body)).encode()
            + b"\r\n\r\n" + body)


def _held_over(network: _SlowConnecting):
    from openai import OpenAI

    from mnemiq.config import Settings
    from mnemiq.llm.client import LLMClient, held_http_client

    client = LLMClient(Settings(llm_base_url="http://llm.test/v1", llm_api_key="k", llm_model="m",
                                llm_prompt_cut_check=False))
    client._client = OpenAI(base_url="http://llm.test/v1", api_key="k", max_retries=0,
                            http_client=held_http_client(local_only=False, transport=network.transport()))
    return client


def test_a_model_request_whose_connection_outlasts_the_deadline_is_not_written():
    from mnemiq.llm.client import RequestWithheld, send_while

    state = {"in_time": True}
    network = _SlowConnecting(lambda: state.update(in_time=False), _http_reply(_COMPLETION))
    with send_while(lambda: state["in_time"]), pytest.raises(RequestWithheld):
        _held_over(network).complete("system", "user")
    assert network.written == []


def test_the_turns_first_request_is_written_however_long_it_took_to_connect():
    from mnemiq.llm.client import send_while

    state = {"in_time": True}
    network = _SlowConnecting(lambda: state.update(in_time=False), _http_reply(_COMPLETION))
    with send_while(lambda: state["in_time"], first_request_free=True):
        assert _held_over(network).complete("system", "user") == "ok"
    assert network.written


def test_a_prompt_cut_probe_withheld_for_time_leaves_the_writers_reply():
    """The writer's reply reads as near the window's edge, so the client would probe for a cut prompt; past the
    deadline the probe is withheld. The turn's first writer request went and its reply came back: the probe is left
    undecided, as a failed probe is, and the reply stands."""
    from openai import OpenAI

    from mnemiq.config import Settings
    from mnemiq.llm.client import LLMClient, send_while

    sent = []
    on_the_edge = {**_COMPLETION, "usage": {"prompt_tokens": 2048, "completion_tokens": 1, "total_tokens": 2049}}

    def handler(request):
        sent.append(request)
        return httpx.Response(200, json=on_the_edge)

    client = LLMClient(Settings(llm_base_url="http://llm.test/v1", llm_api_key="k", llm_model="m",
                                llm_prompt_cut_check=True))
    client._client = OpenAI(base_url="http://llm.test/v1", api_key="k",
                            http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    with send_while(lambda: False, first_request_free=True):
        assert client.complete("system", "user") == "ok"
    assert len(sent) == 1  # the probe was not sent


# --- the fixes-only look: a proxy's CONNECT, a ceiling-crossing reply, an ineligible call before its connection -----


def _hooked(exchange):
    import httpx as httpx_module

    from mnemiq.superset.client import DelegatedToken, SupersetMcp

    client = SupersetMcp("http://superset.test/mcp", DelegatedToken("t"))._http_client(exchange)
    request = httpx_module.Request("POST", "http://superset.test/mcp",
                                   json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {}})
    return client, request


def test_a_proxy_tunnels_connect_is_not_the_tool_calls_send():
    """Behind an HTTPS proxy, httpcore writes a CONNECT, carrying the request's trace, before the tool call's POST: only
    the POST is the statement's send, so the CONNECT reads nothing and records nothing."""
    import anyio
    import httpcore

    from mnemiq.superset.client import _Exchange

    checks = []
    exchange = _Exchange(before_send=lambda: checks.append(1))
    client, request = _hooked(exchange)

    async def go():
        for hook in client.event_hooks["request"]:
            await hook(request)
        trace = request.extensions["trace"]
        tunnel = httpcore.Request(b"CONNECT", b"https://superset.test:443")
        await trace("http11.send_request_headers.started", {"request": tunnel})
        assert checks == []
        post = httpcore.Request(b"POST", b"https://superset.test/mcp")
        await trace("http11.send_request_headers.started", {"request": post})
        assert checks == [1]

    anyio.run(go)


def test_a_tool_call_already_past_its_deadline_is_withheld_before_its_connection():
    """A statement the turn already withholds is withheld at the hook, before any wait for a connection, so a connection
    that then fails cannot report it as Superset failing. The hook reads, records nothing; the send is read again, and
    recorded, as its headers are written."""
    import anyio

    from mnemiq.superset.client import _Exchange

    consumed = []

    def check():
        consumed.append(1)

    check.peek = lambda: True  # the turn already withholds it
    exchange = _Exchange(before_send=check)
    client, request = _hooked(exchange)

    async def go():
        with pytest.raises(RuntimeError):
            for hook in client.event_hooks["request"]:
                await hook(request)

    anyio.run(go)
    assert exchange.withheld and consumed == []


def test_a_withheld_probe_past_the_ratio_ceiling_is_still_a_cut_prompt():
    """A withheld probe is undecided, as a failed one is: a reply whose token count alone shows a cut prompt (past 12
    characters a token) is refused as one whatever the time, since a reply to a cut prompt is not one to trust."""
    from openai import OpenAI

    from mnemiq.config import Settings
    from mnemiq.llm.client import LLMClient, PromptCut, send_while

    sent = []
    edge = {**_COMPLETION, "usage": {"prompt_tokens": 2048, "completion_tokens": 1, "total_tokens": 2049}}

    def handler(request):
        sent.append(request)
        return httpx.Response(200, json=edge)

    client = LLMClient(Settings(llm_base_url="http://llm.test/v1", llm_api_key="k", llm_model="m",
                                llm_prompt_cut_check=True))
    client._client = OpenAI(base_url="http://llm.test/v1", api_key="k",
                            http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    with send_while(lambda: False, first_request_free=True), pytest.raises(PromptCut):
        client.complete("system", "u" * 26_000)  # 26,006 characters, 2,048 tokens: past 12 a token
    assert len(sent) == 1  # the probe was not sent


def test_a_superset_trace_event_naming_no_request_is_read_as_the_post():
    """The check fails closed: an event with no request is read as the POST's."""
    import anyio

    from mnemiq.superset.client import _Exchange

    checks = []
    exchange = _Exchange(before_send=lambda: checks.append(1))
    client, request = _hooked(exchange)

    async def go():
        for hook in client.event_hooks["request"]:
            await hook(request)
        await request.extensions["trace"]("http11.send_request_headers.started", {})
        assert checks == [1]

    anyio.run(go)


def test_the_turns_send_check_can_be_read_without_recording_a_send():
    """`send_check`'s `peek` reads whether the statement would be withheld, and records nothing."""
    from mnemiq.agent.loop import _Turn
    from mnemiq.sql.verdict import Approved

    class _Past:
        expired = True

    turn, approved = _Turn(), Approved(plan_sql="SELECT 1", target_sql="SELECT 1")
    check = turn.send_check(approved, _Past())
    assert check.peek() is False and turn.sent is False  # the turn's first goes whatever the time
    check()
    assert turn.sent is True and turn.send_check(approved, _Past()).peek() is True


# --- the fixes-only look after: the held client, a session opened for a withheld call, a redirected tool call ---------


def test_a_tool_call_redirected_to_a_get_is_not_read_as_the_call():
    """A 301, 302 or 303 turns the tool call's POST into a GET that keeps its extensions, mark included: the GET sends
    no statement (the POST went), so it is not withheld as one."""
    import anyio

    from mnemiq.superset.client import _Exchange

    state = {"past": False}

    def check():
        pass

    check.peek = lambda: state["past"]
    exchange = _Exchange(before_send=lambda: (_ for _ in ()).throw(AssertionError("read for the GET")))
    exchange.before_send.peek = check.peek
    client, request = _hooked(exchange)

    async def go():
        for hook in client.event_hooks["request"]:
            await hook(request)
        state["past"] = True
        fetched = httpx.Request("GET", "http://superset.test/mcp/answer", extensions=request.extensions)
        for hook in client.event_hooks["request"]:
            await hook(fetched)  # not withheld
        # The GET keeps the POST's trace too, and its headers are not the statement's send.
        import httpcore

        await fetched.extensions["trace"]("http11.send_request_headers.started",
                                          {"request": httpcore.Request(b"GET", b"http://superset.test/mcp/answer")})

    anyio.run(go)
    assert not exchange.withheld


def test_a_held_superset_clients_call_takes_the_check_and_hands_it_on():
    """A held adapter's client (the one `superset_executor` builds) takes `before_send` and hands it to the client it
    holds, after the wait for the binding, so the check is read as the tool call goes out, not before the handshake."""
    from mnemiq.execute.runner import takes_before_send
    from mnemiq.superset.adapter import SupersetSqlAdapter

    class _Inner:
        credential = None

        def __init__(self):
            self.calls = []

        def call(self, tool, request, *, timeout_s=None, before_send=None):
            self.calls.append(before_send)
            return {}

    inner, checks = _Inner(), []

    def check():
        checks.append(1)

    adapter = SupersetSqlAdapter(inner, database_id=7, schema="shop", held=True)
    assert takes_before_send(adapter.client.call)
    adapter._call({"sql": "SELECT 1"}, 5, before_send=check)
    assert inner.calls == [check] and checks == []  # handed on, not read before the client's own session


def test_a_held_superset_client_reads_the_check_for_a_client_that_cannot_take_it():
    """Held over a client with no `before_send`, the check is read once, after the wait for the binding, then the call
    is made."""
    from mnemiq.superset.adapter import SupersetSqlAdapter

    order = []

    class _Plain:
        credential = None

        def call(self, tool, request, *, timeout_s=None):
            order.append("called")
            return {}

    adapter = SupersetSqlAdapter(_Plain(), database_id=7, schema="shop", held=True)
    adapter._call({"sql": "SELECT 1"}, 5, before_send=lambda: order.append("checked"))
    assert order == ["checked", "called"]


@pytest.mark.parametrize("takes_it", [True, False])
def test_a_held_superset_client_on_oracle_reads_no_check_before_its_binding(takes_it):
    """On Oracle, a call before the binding is refused (`ConnectionNotBound`) before the check is read or handed on,
    so a statement never sent is never recorded as the turn's send."""
    from mnemiq.superset.adapter import SupersetSqlAdapter
    from mnemiq.superset.binding import ConnectionNotBound

    seen = []

    class _Taking:
        credential = None

        def call(self, tool, request, *, timeout_s=None, before_send=None):
            seen.append("called")
            return {}

    class _Plain:
        credential = None

        def call(self, tool, request, *, timeout_s=None):
            seen.append("called")
            return {}

    adapter = SupersetSqlAdapter(_Taking() if takes_it else _Plain(), database_id=7, schema="shop", dialect="oracle",
                                 held=True)
    with pytest.raises(ConnectionNotBound):
        adapter._call({"sql": "SELECT 1"}, 5, before_send=lambda: seen.append("checked"))
    assert seen == []


def test_an_oracle_statement_already_withheld_makes_no_preliminary_call():
    """On Oracle a statement is preceded by calls of its own (the request's table rules, the dry run it is checked by):
    one the turn already withholds makes none of them, so a session that fails to open cannot read as Superset
    failing."""
    from mnemiq.superset.adapter import SupersetSqlAdapter
    from mnemiq.superset.client import SupersetUnavailable

    calls, consumed = [], []

    class _Down:
        credential = None

        def call(self, tool, request, *, timeout_s=None, before_send=None):
            calls.append(tool)
            raise SupersetUnavailable("Superset's MCP service could not be reached")

    def check():
        consumed.append(1)

    check.peek = lambda: True
    adapter = SupersetSqlAdapter(_Down(), database_id=7, schema="shop", dialect="oracle")
    with pytest.raises(StatementWithheld):
        adapter._execute_sql("SELECT id FROM orders", 5, before_send=check)
    assert calls == [] and consumed == []


def _oracle_running_out(monkeypatch, step):
    """An Oracle adapter whose statement enters in time and whose turn's budget runs out at `step` (one of its own calls
    before it is sent): the calls the client is then asked for, and the check, which records nothing."""
    from types import SimpleNamespace

    import mnemiq.superset.adapter as adapter_module
    from mnemiq.superset.adapter import SupersetSqlAdapter
    from mnemiq.superset.client import SupersetUnavailable

    calls, state = [], {"past": False}

    class _Down:
        credential = None

        def call(self, tool, request, *, timeout_s=None, before_send=None):
            calls.append(tool)
            raise SupersetUnavailable("Superset's MCP service could not be reached")

    def check():
        raise AssertionError("the statement's own send check was read")

    check.peek = lambda: state["past"]

    def runs_out(answer):
        def step_taken(*args, **kwargs):
            state["past"] = True
            return answer
        return step_taken

    adapter = SupersetSqlAdapter(_Down(), database_id=7, schema="shop", dialect="oracle")
    monkeypatch.setattr(adapter_module, "check_tables_read", lambda *a, **k: None)
    monkeypatch.setattr(adapter_module, "check_executed", lambda *a, **k: None)
    if step == "table_rules":
        monkeypatch.setattr(adapter, "_table_rules", runs_out({}))
    else:
        monkeypatch.setattr(adapter, "_table_rules", lambda *a, **k: {})
    if step == "tables_read":
        monkeypatch.setattr(adapter_module, "tables_read", runs_out(SimpleNamespace(tables=[], ruled=None)))
    if step == "tables_read_unknown":
        monkeypatch.setattr(adapter_module, "tables_read", runs_out(None))
    return adapter, calls, check


@pytest.mark.parametrize("step", ["table_rules", "tables_read", "tables_read_unknown"])
def test_an_oracle_statement_whose_time_runs_out_before_it_is_sent_makes_no_more_calls(monkeypatch, step):
    """A statement that entered in time, and whose turn's budget then runs out during one of its own calls before it
    is sent (the table rules, the table read), makes none of the rest (the extension's check that it offers the table
    read, the dry run): it is withheld, never reported as Superset failing."""
    adapter, calls, check = _oracle_running_out(monkeypatch, step)
    with pytest.raises(StatementWithheld):
        adapter._execute_sql("SELECT id FROM orders", 5, before_send=check)
    assert calls == []


def _oracle_rules_running_out(monkeypatch, answer):
    """An Oracle adapter whose turn's budget runs out during the statement's first `table_rules` call, which answers
    `answer` for the names asked; every other call fails as Superset not answering."""
    from mnemiq.superset.adapter import SupersetSqlAdapter
    from mnemiq.superset.client import SupersetUnavailable

    calls, state = [], {"past": False}

    class _Rules:
        credential = None

        def call(self, tool, request, **options):
            calls.append((tool, request.get("schema"), tuple(request.get("tables") or ())))
            if tool.endswith("table_rules") and not state["past"]:
                state["past"] = True
                return answer(request["tables"])
            raise SupersetUnavailable("Superset's MCP service could not be reached")

    def check():
        raise AssertionError("the statement's own send check was read")

    check.peek = lambda: state["past"]
    return SupersetSqlAdapter(_Rules(), database_id=7, schema="shop", dialect="oracle"), calls, check


def _told(tables):
    return {"tables": [{"table": name, "applies": False} for name in tables]}


@pytest.mark.parametrize("sql", ["SELECT o.id FROM orders o JOIN items i ON o.id = i.id",
                                 "SELECT o.id FROM shop.orders o JOIN other.items i ON o.id = i.id"])
def test_an_oracle_statement_whose_time_runs_out_during_its_table_rules_asks_no_more_of_them(monkeypatch, sql):
    """The table rules are asked in batches, one schema at a time: once the turn's budget runs out during the first
    call, no further batch or schema is asked, and the statement is withheld."""
    import mnemiq.superset.extension as extension

    monkeypatch.setattr(extension, "TABLE_RULES_BATCH", 1)
    adapter, calls, check = _oracle_rules_running_out(monkeypatch, _told)
    with pytest.raises(StatementWithheld):
        adapter._execute_sql(sql, 5, before_send=check)
    assert len(calls) == 1


def test_an_oracle_statement_whose_time_runs_out_during_its_table_rules_asks_no_offer_check(monkeypatch):
    """An answer mnemiq cannot read sends the extension's check that it offers `table_rules`: not once the turn's
    budget has run out."""
    adapter, calls, check = _oracle_rules_running_out(monkeypatch, lambda tables: {})
    with pytest.raises(StatementWithheld):
        adapter._execute_sql("SELECT id FROM orders", 5, before_send=check)
    assert len(calls) == 1


@pytest.mark.parametrize("offer", ["table_rules", "tables_read"])
def test_an_oracle_statement_whose_time_runs_out_during_an_offer_check_sends_no_presence_probe(monkeypatch, offer):
    """An offer check is two calls: the tool with an empty request, then, where that reads as not offered, the
    extension's presence probe. A budget that runs out during the first sends no probe: the statement is withheld."""
    import mnemiq.superset.adapter as adapter_module
    from mnemiq.superset.adapter import SupersetSqlAdapter
    from mnemiq.superset.client import SupersetToolError, SupersetUnavailable
    from mnemiq.superset.extension import PRESENCE_PROBE

    calls, state = [], {"past": False}

    class _Offers:
        credential = None

        def call(self, tool, request, **options):
            calls.append(tool)
            if not request and tool.endswith(offer):  # the offer check's empty request
                state["past"] = True
                raise SupersetToolError("not offered", detail="unknown tool")
            if tool.endswith("table_rules"):
                return {} if offer == "table_rules" else _told(request["tables"])
            raise SupersetUnavailable("Superset's MCP service could not be reached")

    def check():
        raise AssertionError("the statement's own send check was read")

    check.peek = lambda: state["past"]
    if offer == "tables_read":
        monkeypatch.setattr(adapter_module, "tables_read", lambda *a, **k: None)
    adapter = SupersetSqlAdapter(_Offers(), database_id=7, schema="shop", dialect="oracle")
    with pytest.raises(StatementWithheld):
        adapter._execute_sql("SELECT id FROM orders", 5, before_send=check)
    assert not any(tool.endswith(PRESENCE_PROBE[0]) for tool in calls)


def test_a_preliminary_call_whose_time_runs_out_during_its_handshake_is_withheld_before_its_post():
    """A statement's preliminary call (the first batch of its table rules) opens an MCP session: a budget that runs out
    during the handshake withholds the call before its tool POST, so nothing reaches Superset to fail."""
    import time

    from mnemiq.superset.adapter import SupersetSqlAdapter
    from mnemiq.superset.extension import TOOL_PREFIX
    from tests.superset_fake import FakeSuperset
    from tests.test_superset_client import _client

    with FakeSuperset(as_rc2=False) as fake:
        fake.reply(TOOL_PREFIX + "table_rules", lambda request, authorization: _told(request["tables"]))
        fake.hold("initialize", 1.0)
        expires = time.monotonic() + 0.5

        def check():
            raise AssertionError("the statement's own send check was read")

        check.peek = lambda: time.monotonic() > expires
        adapter = SupersetSqlAdapter(_client(fake.url), database_id=7, schema="shop", dialect="oracle")
        with pytest.raises(StatementWithheld):
            adapter._execute_sql("SELECT id FROM orders", 5, before_send=check)
        assert fake.calls == []


def test_the_check_a_statements_preliminary_calls_carry_reads_without_recording():
    """What a preliminary call is held to, while the statement is prepared, is read before its connection by its `peek`,
    which follows the statement's own, and records nothing when called."""
    from mnemiq.superset import client as client_module
    from mnemiq.superset.adapter import SupersetSqlAdapter
    from mnemiq.superset.extension import TOOL_PREFIX

    state, seen, consumed, tools = {"past": False}, [], [], []

    class _Inspecting:
        credential = None

        def call(self, tool, request, **options):
            tools.append(tool)
            held = client_module._PREPARING.get()
            seen.append(held.peek())
            held()  # in time: goes, recording nothing
            state["past"] = True
            seen.append(held.peek())
            return _told(request["tables"])

    def check():
        consumed.append(1)
        if state["past"]:
            raise StatementWithheld()

    check.peek = lambda: state["past"]
    adapter = SupersetSqlAdapter(_Inspecting(), database_id=7, schema="shop", dialect="postgres")
    with pytest.raises(StatementWithheld):  # past the budget after its table rules: withheld before its next call
        adapter._execute_sql("SELECT id FROM orders", 5, before_send=check)
    assert seen == [False, True] and client_module._PREPARING.get() is None
    assert tools == [TOOL_PREFIX + "table_rules"]  # no `tables_read`, no dry run, no statement
    assert consumed == []  # withheld by its peek alone: the statement's own check, read once it is sent, was not


@pytest.mark.parametrize("dialect", ["postgres", "oracle"])
@pytest.mark.parametrize(("past_after", "reached"), [
    ("table_rules", ["table_rules"]),
    ("tables_read", ["table_rules", "tables_read"]),
    ("dry run", ["table_rules", "tables_read", "dry run"]),
])
def test_a_statement_past_its_budget_is_withheld_before_its_tables_read_and_its_dry_run(dialect, past_after, reached):
    """A statement is checked before each call it is prepared by, on either engine: the budget running out after its
    table rules withholds it before `tables_read`, after `tables_read` before its dry run, and after its dry run at its
    own send, its check read once there; it is never sent."""
    from mnemiq.superset.adapter import SupersetSqlAdapter
    from mnemiq.superset.extension import TOOL_PREFIX
    from tests.superset_fake import dry_run_as_sent, empty_catalogue, tables_read_as_mnemiq

    state, tools, consumed = {"past": False}, [], []

    class _Answering:
        credential = None

        def call(self, tool, request, **options):
            if "kind" in request:
                return empty_catalogue(request)
            step = "dry run" if request.get("dry_run") else tool.removeprefix(TOOL_PREFIX)
            tools.append(step)
            if step == "execute_sql":
                raise AssertionError("the statement was sent")
            state["past"] = state["past"] or step == past_after
            if step == "tables_read":
                return tables_read_as_mnemiq(request)
            return dry_run_as_sent(request) if step == "dry run" else _told(request["tables"])

    def check():
        consumed.append(1)
        if state["past"]:
            raise StatementWithheld()

    check.peek = lambda: state["past"]
    adapter = SupersetSqlAdapter(_Answering(), database_id=7, schema="shop", dialect=dialect)
    with pytest.raises(StatementWithheld):
        adapter._execute_sql("SELECT o.id FROM orders o", 5, before_send=check)
    assert tools == reached
    assert consumed == ([1] if past_after == "dry run" else [])


@pytest.mark.parametrize("dialect", ["postgres", "oracle"])
@pytest.mark.parametrize("past", [True, False])
def test_a_statement_past_its_budget_once_tables_read_cannot_tell_is_withheld_before_its_offer_check(dialect, past):
    """Where `tables_read` answers what mnemiq cannot read, the extension is asked next whether it offers `tables_read`
    at all. A statement whose budget ran out at that answer is withheld before that call, on either engine, its own send
    check never read; one still in time asks it, and, since mnemiq cannot tell which tables Superset reads in it, is
    refused unsent. Neither is dry-run."""
    from mnemiq.superset.adapter import SupersetSqlAdapter
    from mnemiq.superset.extension import TOOL_PREFIX
    from mnemiq.superset.payload import SupersetQueryFailed
    from tests.superset_fake import empty_catalogue

    state, tools, consumed = {"past": False}, [], []

    class _Answering:
        credential = None

        def call(self, tool, request, **options):
            if "kind" in request:
                return empty_catalogue(request)
            step = tool.removeprefix(TOOL_PREFIX)
            if step == "tables_read" and not request:
                tools.append("offer check")
                return {"refused": "request", "field": "sql"}  # the extension's answer to its empty request
            tools.append(step)
            if step == "execute_sql":
                raise AssertionError("the statement was dry-run or sent")
            if step == "tables_read":
                state["past"] = past
                return {"too_large": True}  # a size cut: mnemiq cannot tell
            return _told(request["tables"])

    def check():
        consumed.append(1)
        if state["past"]:
            raise StatementWithheld()

    check.peek = lambda: state["past"]
    adapter = SupersetSqlAdapter(_Answering(), database_id=7, schema="shop", dialect=dialect)
    with pytest.raises(StatementWithheld if past else SupersetQueryFailed):
        adapter._execute_sql("SELECT o.id FROM orders o", 5, before_send=check)
    assert tools == ["table_rules", "tables_read", *([] if past else ["offer check"])]
    assert consumed == []


def test_an_oracle_preliminary_call_after_the_table_rules_is_held_at_its_post():
    """On Oracle the table rules answer in time; the budget then runs out during the handshake of the next call (the
    table read): that call is withheld before its tool POST, so only the table rules reached Superset."""
    import time

    from mnemiq.superset.adapter import SupersetSqlAdapter
    from mnemiq.superset.extension import TOOL_PREFIX
    from tests.superset_fake import FakeSuperset
    from tests.test_superset_client import _client

    state = {"expires": float("inf")}

    def rules_then_expire(request, authorization):
        state["expires"] = time.monotonic() + 2.0  # past during the next call's handshake, held 5 s
        return _told(request["tables"])

    with FakeSuperset(as_rc2=False) as fake:
        fake.reply(TOOL_PREFIX + "table_rules", rules_then_expire)
        fake.hold("initialize", 5.0)

        def check():
            raise AssertionError("the statement's own send check was read")

        check.peek = lambda: time.monotonic() > state["expires"]
        adapter = SupersetSqlAdapter(_client(fake.url), database_id=7, schema="shop", dialect="oracle")
        with pytest.raises(StatementWithheld):
            adapter._execute_sql("SELECT id FROM orders", 30, before_send=check)
        assert [call.tool for call in fake.calls] == [TOOL_PREFIX + "table_rules"]


def test_a_failed_dry_runs_fresh_rules_withheld_for_time_say_so(caplog):
    """After a failed dry run, the fresh ask whether a rule applies, withheld for time while the statement is prepared,
    reads as cannot tell (the error's class only), and the log says time ran out, not that Superset failed."""
    import logging

    from mnemiq.superset.adapter import SupersetSqlAdapter

    class _Withholding:
        credential = None

        def call(self, tool, request, **options):
            raise StatementWithheld()

    adapter = SupersetSqlAdapter(_Withholding(), database_id=7, schema="shop", dialect="oracle")
    adapter._rules[("shop", "ORDERS")] = False
    with caplog.at_level(logging.WARNING, logger="mnemiq.superset.adapter"):
        assert adapter._ruled_now("SELECT id FROM ORDERS") is True
    assert "time allowed for the question ran out" in caplog.text


def test_a_statements_preliminary_calls_through_the_transport_record_no_send():
    """With time remaining, the preliminary calls go and record nothing: the statement's own check is read once, as its
    own POST is written, so the turn's first statement keeps its allowance. Its dry run is one of them."""
    from mnemiq.superset.adapter import SupersetSqlAdapter
    from mnemiq.superset.extension import TOOL_PREFIX
    from tests.superset_fake import FakeSuperset, answering_dry_runs
    from tests.test_superset_client import _client

    read = []

    def check():
        read.append(1)

    check.peek = lambda: False
    with FakeSuperset(as_rc2=False) as fake:
        fake.reply(TOOL_PREFIX + "table_rules", lambda request, authorization: _told(request["tables"]))
        fake.reply("execute_sql", answering_dry_runs(lambda request, authorization: {"rows": [], "columns": []}))
        adapter = SupersetSqlAdapter(_client(fake.url), database_id=7, schema="shop", dialect="postgres")
        adapter._execute_sql("SELECT id FROM orders", 5, before_send=check)
        assert [call.tool for call in fake.calls] == [TOOL_PREFIX + "table_rules", TOOL_PREFIX + "tables_read",
                                                      "execute_sql", "execute_sql"]  # the dry run, then the statement
        assert [bool(call.request.get("dry_run")) for call in fake.calls[2:]] == [True, False]
    assert read == [1]


def test_a_superset_call_already_withheld_opens_no_session():
    """A statement the turn already withholds opens no MCP session: a session that failed to open would read as
    Superset failing."""
    from mnemiq.superset.client import DelegatedToken, SupersetMcp

    requests, consumed = [], []

    def handler(request):
        requests.append(request)
        return httpx.Response(503)

    def check():
        consumed.append(1)

    check.peek = lambda: True
    client = SupersetMcp("http://superset.test/mcp", DelegatedToken("t"), timeout_s=5)
    client._http_client = lambda exchange: httpx.AsyncClient(transport=httpx.MockTransport(handler))
    with pytest.raises(StatementWithheld):
        client.call("execute_sql", {"sql": "SELECT 1"}, before_send=check)
    assert requests == [] and consumed == []


def test_a_redirected_tool_call_already_withheld_waits_for_no_connection():
    """httpx sends a redirected POST with the first request's body as a stream, which cannot be read again, and with
    its extensions: the tool call's mark rides there, so the redirected call is read before its connection too."""
    import anyio

    from mnemiq.superset.client import _Exchange

    consumed, state = [], {"past": False}

    def check():
        consumed.append(1)

    check.peek = lambda: state["past"]
    exchange = _Exchange(before_send=check)
    client, request = _hooked(exchange)

    async def go():
        for hook in client.event_hooks["request"]:
            await hook(request)
        state["past"] = True
        redirect = httpx.Request("POST", "http://superset.test/mcp/", stream=request.stream,
                                 extensions=request.extensions)
        with pytest.raises(RuntimeError):
            for hook in client.event_hooks["request"]:
                await hook(redirect)

    anyio.run(go)
    assert exchange.withheld and consumed == []

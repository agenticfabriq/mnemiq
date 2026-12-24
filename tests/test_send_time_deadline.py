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
                        lambda con, sql, timeout_s, setup=(), admission=None, before_send=None:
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
    checked before it is."""
    from tests.test_superset_adapter import REGION_COUNTS, SQL, TOO_LARGE, _adapter, _sent

    checks = []
    adapter = _adapter([TOO_LARGE, REGION_COUNTS])
    adapter.execute_answer(SQL, before_send=lambda: checks.append(len(_sent(adapter))))
    assert checks == [0, 1]  # before the first ask, and before the second
    withheld = _adapter([TOO_LARGE, REGION_COUNTS])
    with pytest.raises(StatementWithheld):
        withheld.execute_answer(SQL, before_send=_withhold)
    assert _sent(withheld) == []
    read = _adapter(REGION_COUNTS)
    with pytest.raises(StatementWithheld):
        read.execute_arrow(SQL, before_send=_withhold)
    assert _sent(read) == []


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
    from mnemiq.llm.client import ModelUnavailable, resend_while

    sent = []
    with resend_while(lambda: False), pytest.raises(ModelUnavailable, match="not sent again"):
        _client(sent).complete("system", "user")
    assert len(sent) == 1


def test_a_request_is_resent_while_the_deadline_allows():
    from mnemiq.llm.client import resend_while

    sent = []
    with resend_while(lambda: True):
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
    from mnemiq.llm.client import _RESEND
    from tests.test_plan_query import _GRANTS, _Deadline, _packet, _snapshot

    class _Seeing(FakeGenerator):
        def __init__(self, replies):
            super().__init__(replies)
            self.held = []

        def propose(self, packet, feedback=None, strategy=None):
            self.held.append(_RESEND.get())
            return super().propose(packet, feedback, strategy)

    deadline = _Deadline()
    generator = _Seeing(['{"sql": "SELECT * FROM CLAIM"}', '{"sql": "SELECT claim_identifier FROM CLAIM"}'])
    plan_query(_packet(), _snapshot(), _GRANTS, generator, target="duckdb", deadline=deadline)
    first, repair = generator.held
    assert first is None and repair is not None and repair() is True
    deadline.expired = True
    assert repair() is False
    later = _Seeing(['{"sql": "SELECT claim_identifier FROM CLAIM"}'])
    deadline.expired = False
    plan_query(_packet(), _snapshot(), _GRANTS, later, target="duckdb", deadline=deadline, first=False)
    assert later.held[0] is not None


def test_the_planner_holds_a_correction_to_the_deadline():
    from mnemiq.generate.generator import FakeGenerator
    from mnemiq.generate.plan_query import plan_query
    from mnemiq.llm.client import _RESEND
    from tests.test_plan_query import _GRANTS, _Deadline, _packet, _snapshot

    seen = []

    class _Corrector:
        def correct(self, sql, message):
            seen.append(_RESEND.get())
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
    assert held is not None and held() is True
    deadline.expired = True
    assert held() is False

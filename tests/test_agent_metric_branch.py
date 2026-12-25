"""The metric branch of the agent: a question a metric answers is answered by SQL built from the metric's definition,
decided like any SQL; anything else takes the writer path unchanged, and the answer says which metric, or why not."""

from __future__ import annotations

import json
import sqlite3

import pytest

from mnemiq.adapters.sqlite import SQLiteAdapter
from mnemiq.agent.budget import Budget
from mnemiq.agent.loop import Agent
from mnemiq.agent.modes import modes_for
from mnemiq.agent.synthesize import FakeSynthesizer
from mnemiq.authz.grants import GrantSet
from mnemiq.cache.store import L1Cache, TwoTierCache
from mnemiq.config import Settings
from mnemiq.contract import DeferralReason, IdentityContext
from mnemiq.generate.generator import FakeGenerator
from mnemiq.metrics.offer import MetricUse
from mnemiq.metrics.step import FakeMetricStep
from mnemiq.semantic.retrieval import RetrievedCard
from mnemiq.sql.verdict import Refusal, RefusalCode
from mnemiq.verify.verdict import VerifyVerdict
from tests.metrics.conftest import EVERYONE, TABLES, metric, packet, snapshot
from tests.metrics.test_compile import _load

IDENTITY = IdentityContext(tenant_id="t1", principal_id="u1", roles=["analyst"])
WRITER_SQL = "SELECT COUNT(*) AS n FROM inspection"
BY_STATION = {"metrics": ["inspection_count"], "by": [{"dimension": "station"}]}


@pytest.fixture
def plant(tmp_path):
    path = tmp_path / "plant.sqlite"
    con = sqlite3.connect(path)
    _load(con, "TEXT")
    con.commit()
    con.close()
    return SQLiteAdapter(str(path))


def _reply(request=None) -> str:
    return json.dumps({"answer": "none"} if request is None else {"answer": "metric", "request": request})


def _agent(plant, step_replies, *, on=True, verifier=None, writer=(json.dumps({"sql": WRITER_SQL}),), budget=None,
           cache=None, **kw):
    synth = FakeSynthesizer("the answer")
    step = FakeMetricStep(list(step_replies))
    agent = Agent(generator=FakeGenerator(list(writer)), synthesizer=synth, adapter=plant,
                  cache=cache or TwoTierCache(L1Cache()), budget=budget or Budget(), verifier=verifier, metric_step=step,
                  metric_step_on=on, **kw)
    return agent, step, synth


def _ask(agent, *, grants=EVERYONE, snap=None, metrics=None):
    snap = snap or snapshot()
    asked = packet(snap, metrics=metrics, question="how many inspections by station?")
    asked.cards = [RetrievedCard(object_id="inspection", card="TABLE inspection", score=1.0)]
    return agent.answer(asked, snap, grants, IDENTITY)


def test_a_metric_question_is_answered_by_the_metric(plant):
    agent, step, synth = _agent(plant, [_reply(BY_STATION)])
    answer = _ask(agent)
    assert answer.metrics == (MetricUse(id="inspection_count", provenance="imported"),)
    assert answer.metric_fallback is None and not answer.deferred
    (call,) = synth.calls
    assert "station_name" in call["sql"] and "S1" in call["rendered"] and "검사대3" in call["rendered"]
    assert WRITER_SQL not in call["sql"]  # the writer's statement never ran


def test_a_certified_metric_says_so(plant):
    agent, _, _ = _agent(plant, [_reply({"metrics": ["defect_rate"]})])
    assert _ask(agent).metrics == (MetricUse(id="defect_rate", provenance="certified"),)


@pytest.mark.parametrize("reply, reason", [
    (_reply(), "none_fits"),
    ("not json", "malformed"),
    (_reply({"metrics": ["profit"]}), "unknown_metric"),
])
def test_the_step_declining_takes_the_writer_path(plant, reply, reason):
    agent, _, synth = _agent(plant, [reply])
    answer = _ask(agent)
    assert answer.metrics == () and answer.metric_fallback == reason
    assert synth.calls[0]["sql"].startswith("SELECT COUNT(*)") and "station" not in synth.calls[0]["sql"]


def test_a_model_outage_in_the_step_takes_the_writer_path(plant, monkeypatch):
    from mnemiq.metrics.step import StepOutcome

    agent, step, _ = _agent(plant, [_reply()])
    monkeypatch.setattr(step, "propose", lambda q, o: StepOutcome(request=None, reason="model_unavailable"))
    assert _ask(agent).metric_fallback == "model_unavailable"


@pytest.mark.parametrize("failure", ["outage", "prompt_cut", "context_too_long"])
def test_a_writer_model_failure_after_a_metric_fell_back_says_why_it_fell_back(plant, monkeypatch, failure):
    """The metric fell back and the writer's model then failed: the turn ends as the model's failure, and still says why
    it took the writer's path, as it does when the writer answers."""
    from mnemiq.llm.client import ContextTooLong, ModelUnavailable, PromptCut
    from mnemiq.metrics.step import StepOutcome

    raised = {"outage": ModelUnavailable("the provider went away", kind="connect"),
              "prompt_cut": PromptCut("cut"), "context_too_long": ContextTooLong("too long")}[failure]

    class _Down(FakeGenerator):
        def propose(self, packet, feedback=None, strategy=None):
            raise raised

    agent, step, _ = _agent(plant, [_reply()])
    agent.generator = _Down([])
    monkeypatch.setattr(step, "propose", lambda q, o: StepOutcome(request=None, reason="model_unavailable"))
    answer = _ask(agent)
    assert answer.failed and answer.reason_code is DeferralReason.MODEL_UNAVAILABLE
    assert answer.metric_fallback == "model_unavailable"


def test_a_writer_stopped_for_time_before_writing_after_a_metric_fell_back_says_why_it_fell_back(plant, monkeypatch):
    """The metric fell back without running a query, and the writer's first call stopped for time before it wrote (a
    resend withheld): the turn ends for want of time, and still says why it took the writer's path."""
    from mnemiq.llm.client import RequestWithheld
    from mnemiq.metrics.step import StepOutcome

    class _Withheld(FakeGenerator):
        def propose(self, packet, feedback=None, strategy=None):
            raise RequestWithheld()

    agent, step, _ = _agent(plant, [_reply()])
    agent.generator = _Withheld([])
    monkeypatch.setattr(step, "propose", lambda q, o: StepOutcome(request=None, reason="model_unavailable"))
    answer = _ask(agent)
    assert answer.failed and answer.reason_code is DeferralReason.EXECUTION_FAILED
    assert answer.metric_fallback == "model_unavailable"


def test_only_upstream_ruled_metrics_offer_nothing(plant):
    snap = snapshot(metrics=[metric("ruled", upstream_access_rules=True)], certified=("ruled",))
    agent, step, _ = _agent(plant, [_reply()])
    answer = _ask(agent, snap=snap)
    assert answer.metric_fallback == "no_offer" and step.questions == []


def test_a_refusal_the_writer_would_repair_takes_the_writer_path(plant):
    # SQLite has no MEDIAN: the built SQL fails the decider's EXPLAIN, which the writer path repairs.
    snap = snapshot(metrics=[metric("median_lot", expr="MEDIAN(lot_id)")], certified=())
    agent, _, synth = _agent(plant, [_reply({"metrics": ["median_lot"]})])
    answer = _ask(agent, snap=snap)
    assert answer.metric_fallback == "refused:explain_failed" and answer.metrics == ()
    assert synth.calls[0]["sql"].startswith("SELECT COUNT(*)")


def test_a_refusal_no_rewrite_fixes_is_the_answer(plant, monkeypatch):
    refusal = Refusal(code=RefusalCode.UNAUTHORIZED_TABLE, message="no", subject="station")
    monkeypatch.setattr("mnemiq.agent.loop.decide_with_snapshot", lambda sql, **kw: refusal)
    agent, _, synth = _agent(plant, [_reply(BY_STATION)])
    answer = _ask(agent)
    assert answer.deferred and "station" in answer.answer and synth.calls == []
    assert answer.metrics == ()  # nothing was computed from the metric: the answer is the refusal


def test_an_execution_error_takes_the_writer_path(plant, monkeypatch):
    from mnemiq.agent import loop
    from mnemiq.execute.runner import ExecutionError

    real = loop.run

    def failing_once(adapter, sql, **kw):
        if "station_name" in sql:
            raise ExecutionError("the source failed")
        return real(adapter, sql, **kw)

    monkeypatch.setattr(loop, "run", failing_once)
    agent, _, synth = _agent(plant, [_reply(BY_STATION)])
    assert _ask(agent).metric_fallback == "execution_error" and synth.calls[0]["sql"].startswith("SELECT COUNT(*)")


def _timing_out_after(monkeypatch, spend: float):
    """The metric's query failing after `spend` seconds of the turn's clock, as a statement timeout does: a message for
    the reader, and the source's own words beside it. Returns the clock."""
    import types

    import mnemiq.agent.budget as budget
    from mnemiq.agent import loop
    from mnemiq.execute.runner import ExecutionError

    clock = types.SimpleNamespace(now=0.0)
    monkeypatch.setattr(budget, "time", types.SimpleNamespace(perf_counter=lambda: clock.now))
    real = loop.run

    def timing_out(adapter, sql, **kw):
        if "station_name" in sql:
            if kw.get("before_send") is not None:
                kw["before_send"]()  # the statement is sent, as `run` sends it, before the source fails it
            clock.now += spend
            raise ExecutionError("The query ran past the time the source allows a statement.",
                                 source_detail="canceling statement due to statement timeout")
        return real(adapter, sql, **kw)

    monkeypatch.setattr(loop, "run", timing_out)
    return clock


def test_a_metric_query_failing_past_the_budget_is_not_followed_by_the_writer(plant, monkeypatch):
    """A metric's query that fails once the turn's budget is spent (a timeout, say) is the answer: the writer's first
    attempt would run a whole statement timeout past the budget (M532)."""
    _timing_out_after(monkeypatch, 31.0)
    agent, _, synth = _agent(plant, [_reply(BY_STATION)], budget=Budget(wall_clock_s=30.0))
    answer = _ask(agent)
    assert answer.failed and answer.reason_code is DeferralReason.EXECUTION_FAILED
    # The writer's first request goes (no writer request has), its statement waits on the deadline and is not run.
    assert len(agent.generator.calls) == 1 and synth.calls == []
    assert answer.metric_fallback is None  # the answer is the metric's own outcome, not a fallback's
    assert [use.id for use in answer.metrics] == ["inspection_count"]
    assert "time allowed for the question ran out" in answer.answer
    assert "the time the source allows a statement" in answer.answer and "canceling statement" not in answer.answer


def test_a_metric_query_failing_with_time_left_is_still_answered_by_the_writer(plant, monkeypatch):
    _timing_out_after(monkeypatch, 5.0)
    agent, _, synth = _agent(plant, [_reply(BY_STATION)], budget=Budget(wall_clock_s=30.0))
    answer = _ask(agent)
    assert answer.metric_fallback == "execution_error" and synth.calls[0]["sql"].startswith("SELECT COUNT(*)")


def test_a_metric_answer_declined_by_the_verifier_past_the_budget_is_not_followed_by_the_writer(plant, monkeypatch):
    """The metric's query ran; the verifier declines its answer once the budget is spent: the decline is the answer,
    naming the metric, and the writer's first attempt, which would run a statement past the budget, is not started
    (M532)."""
    import types

    import mnemiq.agent.budget as budget

    clock = types.SimpleNamespace(now=0.0)
    monkeypatch.setattr(budget, "time", types.SimpleNamespace(perf_counter=lambda: clock.now))

    class _SlowDecline(_Declining):
        def verify(self, packet, approved, table):
            clock.now += 31.0
            return super().verify(packet, approved, table)

    agent, _, synth = _agent(plant, [_reply(BY_STATION)], verifier=_SlowDecline(), budget=Budget(wall_clock_s=30.0))
    answer = _ask(agent)
    assert len(agent.generator.calls) == 1 and synth.calls == []
    assert answer.deferred and answer.answer == "judged wrong" and answer.verify_layer == "judge"
    assert [use.id for use in answer.metrics] == ["inspection_count"] and answer.metric_fallback is None


def test_the_writers_statement_after_a_failed_metric_query_runs_only_in_time(plant, monkeypatch):
    """The metric's query failed with time left, so the writer answers; its writing runs past the budget. The metric's
    query already ran, so the writer's is not the turn's first and is not run (M532)."""
    clock = _timing_out_after(monkeypatch, 5.0)

    class _Slow(FakeGenerator):
        def propose(self, packet, feedback=None, strategy=None):
            clock.now += 30.0
            return super().propose(packet, feedback, strategy)

    agent, _, synth = _agent(plant, [_reply(BY_STATION)], budget=Budget(wall_clock_s=30.0))
    agent.generator = _Slow([json.dumps({"sql": WRITER_SQL})])
    answer = _ask(agent)
    assert synth.calls == [] and answer.failed and "time allowed for the question ran out" in answer.answer


def test_a_votes_first_candidate_after_a_failed_metric_query_runs_only_in_time(plant, monkeypatch):
    """The same in a voting mode: the metric's query ran, so the vote's first candidate is not the turn's first, and its
    statement, written past the budget, is not run (M532)."""
    clock = _timing_out_after(monkeypatch, 5.0)

    class _Slow(FakeGenerator):
        def propose(self, packet, feedback=None, strategy=None):
            clock.now += 30.0
            return super().propose(packet, feedback, strategy)

    agent, _, synth = _agent(plant, [_reply(BY_STATION)], budget=Budget(wall_clock_s=30.0), candidates=3)
    agent.generator = _Slow([json.dumps({"sql": WRITER_SQL})] * 3)
    answer = _ask(agent)
    assert synth.calls == [] and answer.candidate_fates == ("out_of_time",)


def test_the_writers_statement_after_a_declined_metric_answer_runs_only_in_time(plant, monkeypatch):
    """The metric's query ran and the verifier declined its answer with time left, so the writer answers; its writing
    runs past the budget, and its statement is not the turn's first, so it is not run (M532)."""
    import types

    import mnemiq.agent.budget as budget

    clock = types.SimpleNamespace(now=0.0)
    monkeypatch.setattr(budget, "time", types.SimpleNamespace(perf_counter=lambda: clock.now))

    class _Slow(FakeGenerator):
        def propose(self, packet, feedback=None, strategy=None):
            clock.now += 31.0
            return super().propose(packet, feedback, strategy)

    agent, _, synth = _agent(plant, [_reply(BY_STATION)], verifier=_Declining(), budget=Budget(wall_clock_s=30.0))
    agent.generator = _Slow([json.dumps({"sql": WRITER_SQL})])
    answer = _ask(agent)
    assert synth.calls == [] and answer.deferred and answer.answer == "judged wrong"
    assert [use.id for use in answer.metrics] == ["inspection_count"]


def test_after_a_failed_metric_query_the_writers_statement_waits_on_the_deadline(plant, monkeypatch):
    """The metric's query failed with time left; the listener hearing the writer's plan step start takes the turn past
    the budget. No writer request has gone, so the writer is asked once; a statement has, so the writer's waits on the
    deadline, is not run, and the metric's failure answers (M532)."""
    clock = _timing_out_after(monkeypatch, 5.0)
    agent, _, synth = _agent(plant, [_reply(BY_STATION)], budget=Budget(wall_clock_s=30.0))

    def listener(event):
        if event.get("stage") == "plan" and event.get("phase") == "started":
            clock.now += 26.0

    snap = snapshot()
    asked = packet(snap, question="how many inspections by station?")
    asked.cards = [RetrievedCard(object_id="inspection", card="TABLE inspection", score=1.0)]
    answer = agent.answer(asked, snap, EVERYONE, IDENTITY, emit=listener)
    assert len(agent.generator.calls) == 1 and synth.calls == []
    # As the metric's query failing past the budget answers: the turn's outcome is the metric's (M532).
    assert answer.failed and answer.reason_code is DeferralReason.EXECUTION_FAILED
    assert [use.id for use in answer.metrics] == ["inspection_count"]
    assert "the time the source allows a statement" in answer.answer


def test_a_declined_metric_answer_answers_when_the_writer_is_stopped_before_writing(plant, monkeypatch):
    """The verifier declined the metric's answer with time left; the writer's plan step starts past the budget, so it
    writes nothing. The decline answers, naming the metric, as it does past the budget (M532)."""
    import types

    import mnemiq.agent.budget as budget

    clock = types.SimpleNamespace(now=0.0)
    monkeypatch.setattr(budget, "time", types.SimpleNamespace(perf_counter=lambda: clock.now))
    agent, _, synth = _agent(plant, [_reply(BY_STATION)], verifier=_Declining(), budget=Budget(wall_clock_s=30.0))

    def listener(event):
        if event.get("stage") == "plan" and event.get("phase") == "started":
            clock.now = 31.0

    snap = snapshot()
    asked = packet(snap, question="how many inspections by station?")
    asked.cards = [RetrievedCard(object_id="inspection", card="TABLE inspection", score=1.0)]
    answer = agent.answer(asked, snap, EVERYONE, IDENTITY, emit=listener)
    assert len(agent.generator.calls) == 1 and synth.calls == []  # asked once; its statement waits on the deadline
    assert answer.deferred and answer.answer == "judged wrong" and [use.id for use in answer.metrics] == ["inspection_count"]


def test_the_metric_querys_own_resend_is_held_to_the_deadline(plant, monkeypatch):
    """The metric's query is the turn's first statement and goes whatever the time; a source that asks it again (a
    smaller re-ask, a reconnect) is held to the deadline, and a withheld one ends as the metric's time outcome."""
    import types

    import mnemiq.agent.budget as budget

    clock = types.SimpleNamespace(now=0.0)
    monkeypatch.setattr(budget, "time", types.SimpleNamespace(perf_counter=lambda: clock.now))
    checks = []

    class _AsksAgain:
        """`plant`, its metric statement sent, then sent again past the budget (a re-ask, say)."""

        def __getattr__(self, name):
            return getattr(plant, name)

        def execute_arrow(self, sql, timeout_s=None, *, before_send=None):
            checks.append(before_send)
            if before_send is not None and "station_name" in sql:
                before_send()  # the first send
                clock.now = 31.0
                before_send()  # the re-ask, past the budget
            return plant.execute_arrow(sql, timeout_s)

    agent, _, synth = _agent(plant, [_reply(BY_STATION)], budget=Budget(wall_clock_s=30.0))
    agent.adapter = _AsksAgain()
    answer = _ask(agent)
    assert checks and checks[0] is not None
    assert answer.failed and answer.reason_code is DeferralReason.EXECUTION_FAILED
    # Handed off as a failed metric query is: the writer's first request goes, its statement waits on the deadline
    # and is not run, and the kept time outcome answers.
    assert [use.id for use in answer.metrics] == ["inspection_count"] and len(agent.generator.calls) == 1
    assert "time allowed for the question ran out" in answer.answer and synth.calls == []


def test_the_metric_query_is_the_turns_first_statement_whenever_it_comes(plant, monkeypatch):
    """The metric step's model call ran past the budget; nothing has been sent, so its query is the turn's first
    statement and goes (M529's rule), and the answer is the metric's."""
    import types

    import mnemiq.agent.budget as budget

    clock = types.SimpleNamespace(now=0.0)
    monkeypatch.setattr(budget, "time", types.SimpleNamespace(perf_counter=lambda: clock.now))
    agent, step, synth = _agent(plant, [_reply(BY_STATION)], budget=Budget(wall_clock_s=30.0))
    real = step.propose

    def slow(*args, **kwargs):
        clock.now = 31.0
        return real(*args, **kwargs)

    step.propose = slow
    answer = _ask(agent)
    assert [use.id for use in answer.metrics] == ["inspection_count"] and not answer.failed and len(synth.calls) == 1


def test_after_a_failed_metric_query_a_cached_answer_still_answers_past_the_budget(plant, monkeypatch):
    """The writer's statement after a failed metric query waits on the deadline only to be sent: one the cache already
    holds answers whatever the time, sending nothing."""
    from mnemiq.cache.store import L1Cache, TwoTierCache

    cache = TwoTierCache(L1Cache())
    seeded, _, _ = _agent(plant, [_reply()], cache=cache)
    _ask(seeded)  # the writer's statement and its rows in the shared cache
    clock = _timing_out_after(monkeypatch, 5.0)  # the metric's query fails with time left
    agent, _, synth = _agent(plant, [_reply(BY_STATION)], budget=Budget(wall_clock_s=30.0), cache=cache)

    def listener(event):
        if event.get("stage") == "plan" and event.get("phase") == "started":
            clock.now = 31.0

    snap = snapshot()
    asked = packet(snap, question="how many inspections by station?")
    asked.cards = [RetrievedCard(object_id="inspection", card="TABLE inspection", score=1.0)]
    answer = agent.answer(asked, snap, EVERYONE, IDENTITY, emit=listener)
    assert not answer.failed and len(synth.calls) == 1 and synth.calls[0]["sql"].startswith("SELECT COUNT(*)")


def test_a_metric_query_failing_past_the_budget_still_lets_a_cached_writer_answer(plant, monkeypatch):
    """The metric's query fails past the budget: no writer request has gone, so the writer is asked, and its statement,
    already cached, answers without sending anything."""
    from mnemiq.cache.store import L1Cache, TwoTierCache

    cache = TwoTierCache(L1Cache())
    seeded, _, _ = _agent(plant, [_reply()], cache=cache)
    _ask(seeded)
    _timing_out_after(monkeypatch, 31.0)
    agent, _, synth = _agent(plant, [_reply(BY_STATION)], budget=Budget(wall_clock_s=30.0), cache=cache)
    answer = _ask(agent)
    assert not answer.failed and len(synth.calls) == 1 and synth.calls[0]["sql"].startswith("SELECT COUNT(*)")


def test_a_vote_answered_by_a_kept_deferral_keeps_why_the_metric_fell_back(plant):
    """A follow-up takes the writer path, so the metric falls back (`follow_up`); with no table to offer and the budget
    spent, the vote answers with the planner's kept deferral. That answer is not the metric's own, so the reason the
    metric fell back is kept."""
    from mnemiq.contract import HistoryTurn

    agent, _, _ = _agent(plant, [_reply(BY_STATION)], budget=Budget(wall_clock_s=0.0), candidates=3)
    snap = snapshot()
    asked = packet(snap, question="and by week?")
    asked.history = [HistoryTurn(question="how many inspections by station?")]
    answer = agent.answer(asked, snap, EVERYONE, IDENTITY)
    assert answer.reason_code is DeferralReason.NO_TABLES and answer.metric_fallback == "follow_up"


def test_an_empty_result_is_the_answer_with_no_retry(plant):
    empty = BY_STATION | {"window": {"start": "2030-01-01", "end": "2030-01-31"}}
    agent, _, synth = _agent(plant, [_reply(empty)], empty_retries=1)
    answer = _ask(agent)
    assert answer.metrics and answer.metric_fallback is None and len(synth.calls) == 1
    assert "2030-01-01" in synth.calls[0]["sql"]


class _Declining:
    def verify(self, packet, approved, table):
        if "station_name" in approved.target_sql:
            return VerifyVerdict(defer=True, reason="judged wrong", confidence=0.1, layer="judge")
        return VerifyVerdict(defer=False, reason=None, confidence=0.9, layer="judge")


def test_a_verifier_decline_takes_the_writer_path(plant):
    agent, _, synth = _agent(plant, [_reply(BY_STATION)], verifier=_Declining())
    answer = _ask(agent)
    assert answer.metric_fallback == "verify_declined" and synth.calls[0]["sql"].startswith("SELECT COUNT(*)")


def test_metric_step_off_changes_nothing(plant):
    on, on_step, _ = _agent(plant, [_reply(BY_STATION)], on=False)
    answer = _ask(on)
    assert answer.metrics == () and answer.metric_fallback is None and on_step.questions == []


def test_no_metric_in_context_changes_nothing(plant):
    agent, step, synth = _agent(plant, [_reply(BY_STATION)])
    answer = _ask(agent, metrics=[])
    assert answer.metrics == () and answer.metric_fallback is None and step.questions == []
    assert synth.calls[0]["sql"].startswith("SELECT COUNT(*)")


def test_the_same_request_runs_the_same_sql_in_each_mode(plant):
    from mnemiq.agent.modes import build_agent

    sqls = {}
    modes = modes_for(Settings(llm_base_url="http://127.0.0.1:9/v1", llm_api_key="k", llm_model="m", mode_settings={
        name: {"metric_step": True} for name in ("instant", "thinking", "deep")}))
    for name, mode in modes.items():
        synth = FakeSynthesizer("a")
        agent = build_agent(mode, generator=FakeGenerator([json.dumps({"sql": WRITER_SQL})] * 10), synthesizer=synth,
                            adapter=plant, cache=TwoTierCache(L1Cache()), corrector=None, values=None, selector=None,
                            metric_step=FakeMetricStep([_reply(BY_STATION)]))
        assert _ask(agent).metrics, name
        sqls[name] = synth.calls[0]["sql"]
    assert len(set(sqls.values())) == 1, sqls


# --- Review Focus 5: as each role class ----------------------------------------------------------------------------


def test_a_row_filtered_identity_gets_its_rows(plant, tmp_path):
    """On DuckDB over the same SQLite file, as a direct deployment of a SQLite source runs it. A row filter is applied
    only where the engine fences the policy's derived table, which the native SQLite adapter's engine does not
    (`rls._unfenced`): there the filtered identity is refused, its rows never read."""
    from mnemiq.adapters.duckdb import DuckDBAdapter

    filtered = GrantSet(frozenset(TABLES), row_filters={"inspection": "station_id = 1"})
    attached = DuckDBAdapter(attach_target=str(tmp_path / "plant.sqlite"), attach_type="SQLITE", extension="sqlite",
                             catalog="src", table_schema="main", fk_via_postgres=False, read_only=True)
    agent, _, synth = _agent(attached, [_reply(BY_STATION)])
    answer = _ask(agent, grants=filtered)
    assert answer.metrics and "S1" in synth.calls[0]["rendered"] and "S2" not in synth.calls[0]["rendered"]
    agent, _, synth = _agent(plant, [_reply(BY_STATION)])
    answer = _ask(agent, grants=filtered)
    assert answer.metrics == () and "cannot be applied on this source" in answer.answer and not synth.calls, answer


def test_an_ungranted_identity_is_never_offered_the_metric(plant):
    # Without the inspection table, `select_metrics` keeps no inspection metric, so the step's request for one is a
    # metric it was never offered: declined as unknown, and the writer path answers (here, refused the table).
    from mnemiq.semantic.measures import select_metrics

    without = GrantSet(frozenset(TABLES) - {"inspection"})
    snap = snapshot()
    kept = select_metrics(["inspection", "lot"], snap.metrics, without, columns=snap.columns)
    assert [m.id for m in kept] == ["production_qty"]
    agent, step, _ = _agent(plant, [_reply(BY_STATION)])
    answer = _ask(agent, grants=without, metrics=kept)
    assert step.questions and answer.metric_fallback == "unknown_metric" and answer.metrics == ()


def test_an_admin_gets_every_row(plant):
    agent, _, synth = _agent(plant, [_reply(BY_STATION)])
    _ask(agent, grants=EVERYONE)
    rendered = synth.calls[0]["rendered"]
    assert all(name in rendered for name in ("S1", "S2", "검사대3"))


def test_a_metric_the_compiler_declines_takes_the_writer_path(plant):
    snap = snapshot(metrics=[metric("first_only", compatible_dimensions=[],
                                    filter="inspection_id = (SELECT MIN(inspection_id) FROM inspection)")], certified=())
    agent, _, synth = _agent(plant, [_reply({"metrics": ["first_only"]})])
    answer = _ask(agent, snap=snap)
    assert answer.metric_fallback == "expression" and synth.calls[0]["sql"].startswith("SELECT COUNT(*)")


# --- final review: faults fall back, follow-ups go to the writer, refusals name no metric ---------------------------


def test_a_window_past_the_calendar_falls_back(plant):
    agent, _, synth = _agent(plant, [_reply({"metrics": ["inspection_count"], "window": {"end": "9999-12-31"}})])
    assert _ask(agent).metric_fallback == "compile_error" and synth.calls[0]["sql"].startswith("SELECT COUNT(*)")


def test_an_expression_the_sources_dialect_cannot_parse_falls_back(plant):
    snap = snapshot(metrics=[metric("tilde", expr="SUM(CASE WHEN grade_code ~ 'G' THEN 1 ELSE 0 END)",
                                    compatible_dimensions=[])], certified=())
    agent, _, _ = _agent(plant, [_reply({"metrics": ["tilde"]})])
    assert _ask(agent, snap=snap).metric_fallback == "compile_error"


def test_a_follow_up_takes_the_writer_path_unasked(plant):
    from types import SimpleNamespace

    agent, step, _ = _agent(plant, [_reply(BY_STATION)])
    snap = snapshot()
    asked = packet(snap, question="and by week?")
    asked.cards = [RetrievedCard(object_id="inspection", card="TABLE inspection", score=1.0)]
    asked.history = [SimpleNamespace(question="how many inspections?", sql=WRITER_SQL, columns=["n"], rows=[[8]])]
    answer = agent.answer(asked, snap, EVERYONE, IDENTITY)
    assert answer.metric_fallback == "follow_up" and step.questions == []

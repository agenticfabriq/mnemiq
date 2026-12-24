import logging

import pyarrow as pa
import pytest

from mnemiq.agent.budget import Budget
from mnemiq.agent.loop import REPEAT_TEMPERATURE_FLOOR, Agent
from mnemiq.agent.synthesize import FakeSynthesizer
from mnemiq.authz.grants import GrantSet
from mnemiq.cache.keys import cache_key
from mnemiq.cache.store import L1Cache, TwoTierCache, to_ipc
from mnemiq.contract import Column, DeferralReason, IdentityContext, Snapshot
from mnemiq.execute.runner import ExecutionError
from mnemiq.generate.generator import FakeGenerator
from mnemiq.semantic.retrieval import ContextPacket, RetrievedCard

_GRANTS = GrantSet(frozenset({"claim"}))
_IDENTITY = IdentityContext(tenant_id="t1", principal_id="u1", roles=["analyst"])
_RESULT = pa.table({"n": [7]})


class _FakeAdapter:
    """A database that answers, or misbehaves exactly as instructed."""

    def __init__(self, errors: int = 0):
        self.errors = errors
        self.queries: list[str] = []

    def execute_arrow(self, sql, timeout_s=None):
        self.queries.append(sql)
        if self.errors > 0:
            self.errors -= 1
            raise Exception('column "typo" does not exist')
        return _RESULT

    def execute(self, sql):  # EXPLAIN, inside decide()
        return []


def _snapshot() -> Snapshot:
    return Snapshot(
        version="v1",
        source_id="acme",
        created_at="2026-07-13T00:00:00Z",
        columns=[Column(id="claim.n", object_id="claim", name="n")],
    )


def _packet() -> ContextPacket:
    return ContextPacket(
        question="how many claims?",
        cards=[RetrievedCard(object_id="claim", card="TABLE claim", score=1.0)],
        grant_fingerprint=_GRANTS.fingerprint,
        enrichment_version="v1", withheld=None
    )


def _agent(replies, adapter=None, cache=None, synth=None, budget=None):
    return Agent(
        generator=FakeGenerator(replies),
        synthesizer=synth or FakeSynthesizer("There are 7 claims."),
        adapter=adapter or _FakeAdapter(),
        cache=cache or TwoTierCache(L1Cache()),
        budget=budget or Budget(),
    )


def _answer(agent):
    return agent.answer(_packet(), _snapshot(), _GRANTS, _IDENTITY)


def test_the_happy_path_returns_an_answer_and_a_trace():
    result = _answer(_agent(['{"sql": "SELECT n FROM claim"}']))

    assert result.answer == "There are 7 claims."
    assert result.deferred is False
    assert result.trace is not None
    assert result.trace.tables_used == ["claim"]
    assert result.trace.timing["total_ms"] > 0


def test_a_deferral_never_touches_the_database():
    adapter = _FakeAdapter()
    result = _answer(_agent(['{"sql": null, "reason": "no payout table"}'], adapter=adapter))

    assert result.deferred is True
    assert "payout" in result.answer
    assert adapter.queries == []  # nothing ran
    assert result.trace is None


def test_an_unauthorized_table_defers_without_executing():
    adapter = _FakeAdapter()
    result = _answer(_agent(['{"sql": "SELECT x FROM person"}'], adapter=adapter))

    assert result.deferred is True
    assert adapter.queries == []


def test_a_decider_refusal_is_still_repaired_inside_plan_query():
    # the two repair loops nest: the decider's own loop must not be disabled by the agent
    agent = _agent(
        ['{"sql": "SELECT * FROM claim"}', '{"sql": "SELECT n FROM claim"}']  # star, then fixed
    )
    result = _answer(agent)
    assert result.deferred is False
    assert result.answer == "There are 7 claims."


def test_an_execution_error_is_repaired_using_the_database_as_the_authority():
    # the AST guard and EXPLAIN both passed; only running it revealed the truth
    adapter = _FakeAdapter(errors=1)
    agent = _agent(
        ['{"sql": "SELECT n FROM claim"}', '{"sql": "SELECT n FROM claim"}'], adapter=adapter
    )
    result = _answer(agent)

    assert result.deferred is False
    assert len(adapter.queries) == 2  # it tried again after the database complained
    assert agent.generator.calls[1] is not None  # with the error as feedback
    assert "typo" in agent.generator.calls[1]


def test_a_second_identical_question_is_served_from_cache():
    adapter = _FakeAdapter()
    cache = TwoTierCache(L1Cache())

    first = _agent(['{"sql": "SELECT n FROM claim"}'], adapter=adapter, cache=cache)
    assert _answer(first).cached is False

    second = _agent(['{"sql": "SELECT n FROM claim"}'], adapter=adapter, cache=cache)
    result = _answer(second)

    assert result.cached is True
    assert len(adapter.queries) == 1  # the database was never asked twice
    assert result.answer == "There are 7 claims."


def test_a_different_grant_set_never_reads_another_identity_s_cache():
    cache = TwoTierCache(L1Cache())
    cache.put(
        cache_key("SELECT n FROM claim LIMIT 1000", "fp-of-someone-else", "v1"),
        to_ipc(pa.table({"n": [999]})),
    )

    adapter = _FakeAdapter()
    result = _answer(_agent(['{"sql": "SELECT n FROM claim"}'], adapter=adapter, cache=cache))

    assert result.cached is False  # the poisoned entry is unreachable
    assert adapter.queries == ["SELECT n FROM claim LIMIT 1000"]


def test_forced_synthesis_answers_from_the_data_already_fetched():
    synth = FakeSynthesizer("Answered from what we had.")
    agent = _agent(
        ['{"sql": "SELECT n FROM claim"}'], synth=synth, budget=Budget(wall_clock_s=0.0)
    )
    result = _answer(agent)

    assert result.deferred is False
    assert synth.calls[0]["forced"] is True  # tools off, answer from the rows in hand
    assert result.answer == "Answered from what we had."


def test_the_budget_bounds_repair_attempts():
    adapter = _FakeAdapter(errors=99)  # the database never cooperates
    agent = _agent(
        ['{"sql": "SELECT n FROM claim"}'] * 9, adapter=adapter, budget=Budget(max_attempts=2)
    )
    result = _answer(agent)

    # M6: the source rejecting every attempt is a FAILURE, not the engine deferring. What this
    # test exists to pin -- that the loop is bounded and then honest -- is unchanged.
    assert result.failed is True
    assert result.deferred is False
    assert len(adapter.queries) == 2  # bounded, then honest
    assert "typo" in result.answer or "could not" in result.answer.lower()


def test_an_empty_result_is_an_answer_not_an_error():
    class _Empty(_FakeAdapter):
        def execute_arrow(self, sql, timeout_s=None):
            self.queries.append(sql)
            return pa.table({"n": pa.array([], type=pa.int64())})

    result = _answer(_agent(['{"sql": "SELECT n FROM claim"}'], adapter=_Empty()))
    assert result.deferred is False
    assert result.trace is not None  # "no rows matched" is a real, traceable answer


def test_the_timeout_message_reaches_the_repair_loop():
    class _Slow(_FakeAdapter):
        def execute_arrow(self, sql, timeout_s=None):
            self.queries.append(sql)
            raise ExecutionError("The query timed out after 0.5s.")

    agent = _agent(
        ['{"sql": "SELECT n FROM claim"}'] * 3, adapter=_Slow(), budget=Budget(max_attempts=2)
    )
    result = _answer(agent)
    assert result.failed is True  # M6: a timeout is the source failing us, not us abstaining
    assert "timed out" in result.answer.lower()



class _Clock:
    """The turn's clock (`mnemiq.agent.budget`'s), moved only by the fakes that spend time."""

    def __init__(self, monkeypatch):
        import types

        import mnemiq.agent.budget as budget

        self.now = 0.0
        monkeypatch.setattr(budget, "time", types.SimpleNamespace(perf_counter=lambda: self.now))


class _Rejecting(_FakeAdapter):
    """Every statement rejected, each after `spends` seconds of the turn's clock."""

    def __init__(self, clock, spends):
        super().__init__()
        self.clock, self.spends = clock, list(spends)

    def execute_arrow(self, sql, timeout_s=None):
        self.queries.append(sql)
        self.clock.now += self.spends.pop(0)
        raise ExecutionError("The source rejected this query.")


class _SlowWriter(FakeGenerator):
    """A writer whose `n`th call spends `spends[n]` seconds of the turn's clock."""

    def __init__(self, replies, clock, spends):
        super().__init__(replies)
        self.clock, self.spends = clock, list(spends)

    def propose(self, packet, feedback=None, strategy=None):
        self.clock.now += self.spends.pop(0) if self.spends else 0.0
        return super().propose(packet, feedback, strategy)


_OUT_OF_TIME = "the time allowed for the question ran out before it could be repaired"
_SQL3 = ['{"sql": "SELECT n FROM claim"}'] * 3


def test_a_rejection_after_the_budget_is_not_repaired(monkeypatch):
    """Each attempt runs under the statement timeout, so a repair started past the turn's budget spends up to another
    timeout past it (M529): a query the source rejects once the budget is spent is not written or run again."""
    clock = _Clock(monkeypatch)
    source = _Rejecting(clock, [31.0])
    agent = _agent(_SQL3, adapter=source, budget=Budget(wall_clock_s=30.0, max_attempts=3))
    result = _answer(agent)
    assert len(source.queries) == 1 and len(agent.generator.calls) == 1
    assert result.failed is True and result.reason_code is DeferralReason.EXECUTION_FAILED
    assert _OUT_OF_TIME in result.answer and "every attempt" not in result.answer


def test_a_repair_written_past_the_budget_is_not_run(monkeypatch):
    """The source rejects the first query with time left; the repair's writing runs past the budget: it is not run."""
    clock = _Clock(monkeypatch)
    source = _Rejecting(clock, [20.0, 1.0])
    agent = _agent([], adapter=source, budget=Budget(wall_clock_s=30.0, max_attempts=3))
    agent.generator = _SlowWriter(_SQL3, clock, [0.0, 15.0])
    result = _answer(agent)
    assert len(source.queries) == 1 and len(agent.generator.calls) == 2
    assert _OUT_OF_TIME in result.answer


def test_one_allowed_attempt_is_never_said_to_be_cut_short_by_time(monkeypatch):
    clock = _Clock(monkeypatch)
    source = _Rejecting(clock, [31.0])
    result = _answer(_agent(_SQL3, adapter=source, budget=Budget(wall_clock_s=30.0, max_attempts=1)))
    assert len(source.queries) == 1
    assert "rejected every attempt" in result.answer and _OUT_OF_TIME not in result.answer


def test_the_last_allowed_attempt_failing_past_the_budget_reads_as_every_attempt(monkeypatch):
    clock = _Clock(monkeypatch)
    source = _Rejecting(clock, [10.0, 25.0])
    result = _answer(_agent(_SQL3, adapter=source, budget=Budget(wall_clock_s=30.0, max_attempts=2)))
    assert len(source.queries) == 2
    assert "rejected every attempt" in result.answer and _OUT_OF_TIME not in result.answer


def test_a_repair_written_past_the_budget_is_still_answered_from_the_cache(monkeypatch):
    """Only a run is withheld once the budget is spent: a repair whose result is already cached costs no statement."""
    clock = _Clock(monkeypatch)

    class _OnceRejecting(_FakeAdapter):
        def execute_arrow(self, sql, timeout_s=None):
            self.queries.append(sql)
            clock.now += 20.0
            raise ExecutionError("The source rejected this query.")

    source, cache = _OnceRejecting(), TwoTierCache(L1Cache())
    repaired = "SELECT n AS claims FROM claim"
    seeded = _agent(['{"sql": "%s"}' % repaired], cache=cache)  # puts the repair's rows in the shared cache
    assert _answer(seeded).answer == "There are 7 claims."
    agent = _agent([], adapter=source, cache=cache, budget=Budget(wall_clock_s=30.0, max_attempts=3))
    agent.generator = _SlowWriter(['{"sql": "SELECT n FROM claim"}', '{"sql": "%s"}' % repaired], clock, [0.0, 15.0])
    result = _answer(agent)
    assert len(source.queries) == 1 and result.answer == "There are 7 claims."


def test_a_progress_listener_that_runs_past_the_budget_still_stops_the_repair(monkeypatch):
    """The listener hears the repair's execute step start before it runs: time it spends counts, so the check is the
    last thing before the statement."""
    clock = _Clock(monkeypatch)
    source = _Rejecting(clock, [20.0, 1.0])
    agent = _agent(_SQL3, adapter=source, budget=Budget(wall_clock_s=30.0, max_attempts=3))
    starts = []

    def listener(event):
        if event.get("stage") == "execute" and event.get("phase") == "started":
            starts.append(event)
            if len(starts) == 2:
                clock.now += 15.0  # the repair's step starts at 20 s and the listener takes it past 30 s

    result = agent.answer(_packet(), _snapshot(), _GRANTS, _IDENTITY, emit=listener)
    assert len(starts) == 2 and len(source.queries) == 1
    assert _OUT_OF_TIME in result.answer


def test_a_failed_query_is_still_repaired_while_the_budget_lasts():
    slow = _FakeAdapter(errors=2)
    agent = _agent(['{"sql": "SELECT n FROM claim"}'] * 3, adapter=slow, budget=Budget(wall_clock_s=60.0, max_attempts=3))
    result = _answer(agent)
    assert len(slow.queries) == 3 and result.answer == "There are 7 claims."

# --- Plan 12: self-consistency (candidate voting) -------------------------------------
class _VotingAdapter:
    """Returns a result keyed by a marker in the SQL, so candidates form clusters."""

    def execute(self, sql):  # EXPLAIN inside decide()
        return []

    def execute_arrow(self, sql, timeout_s=None):
        u = sql.upper()
        if "SUM" in u:
            return pa.table({"n": [5]})
        if "MAX" in u:
            return pa.table({"n": [9]})
        return pa.table({"n": [7]})  # count(*) / plain case


def _sql(expr):
    return f'{{"sql": "SELECT {expr} AS n FROM claim", "reason": "ok"}}'


def _vote_agent(replies, candidates, synth="There are 7."):
    return Agent(
        generator=FakeGenerator(replies),
        synthesizer=FakeSynthesizer(synth),
        adapter=_VotingAdapter(),
        cache=TwoTierCache(L1Cache()),
        candidates=candidates,
    )


def test_plurality_result_wins_and_agreement_is_reported():
    # 3 -> 7, one -> 5 (SUM), one -> 9 (MAX): the 7-cluster (3/5) wins
    agent = _vote_agent(
        [_sql("count(*)"), _sql("count(*)"), _sql("count(*)"), _sql("sum(n)"), _sql("max(n)")], 5
    )
    ans = _answer(agent)
    assert not ans.deferred
    assert ans.agreement == 0.6  # 3 of 5
    assert "3/5" in ans.answer
    assert "There are 7." in ans.answer


def test_a_candidate_the_source_refuses_is_dropped_loudly_not_silently(caplog):
    """`_execute` drops a rejected candidate with `return None`, and the vote just gets smaller.

    With 3 of 5 refused and 2 surviving, the answer reports `candidates_executed=2` and reads
    exactly like a narrower vote the engine chose. Self-consistency then decides on a sample
    the SOURCE truncated. The log is the only thing that tells those apart, so it is the log
    this pins -- and it must carry the source's words, since our half is the same sentence for
    every refusal (M95).
    """
    leaky = 'permission denied for table hr_prod.payroll_salary'

    class _RefusesSum(_VotingAdapter):
        def execute_arrow(self, sql, timeout_s=None):
            if "SUM" in sql.upper():
                raise ExecutionError("The source rejected this query.", source_detail=leaky)
            return super().execute_arrow(sql, timeout_s=timeout_s)

    agent = Agent(
        generator=FakeGenerator([_sql("count(*)"), _sql("count(*)"), _sql("sum(n)")]),
        synthesizer=FakeSynthesizer("There are 7."),
        adapter=_RefusesSum(), cache=TwoTierCache(L1Cache()), candidates=3,
    )
    with caplog.at_level(logging.WARNING, logger="mnemiq.agent.loop"):
        ans = _answer(agent)

    assert not ans.deferred
    dropped = [r.getMessage() for r in caplog.records
               if r.getMessage().startswith("a candidate's execution failed")]
    assert len(dropped) == 1, dropped
    assert leaky in dropped[0], "our sentence alone cannot tell one refusal from another"


def test_a_tie_breaks_to_the_earliest_cluster():
    # 5,5,7,7 -> two clusters of 2; the earlier (5-cluster) wins
    agent = _vote_agent(
        [_sql("sum(n)"), _sql("sum(n)"), _sql("count(*)"), _sql("count(*)")], 4, synth="five"
    )
    ans = _answer(agent)
    assert ans.agreement == 0.5
    assert "2/4" in ans.answer


def test_falls_back_to_single_repairing_path_when_no_candidate_is_valid():
    defers = ['{"sql": null, "reason": "cannot"}'] * 3
    agent = _vote_agent(defers + [_sql("count(*)")], 3, synth="fallback answer")
    ans = _answer(agent)
    assert not ans.deferred
    assert ans.agreement is None  # single-path answer carries no agreement
    assert "fallback answer" in ans.answer


def test_single_candidate_mode_is_unchanged():
    agent = _vote_agent([_sql("count(*)")], 1, synth="one")
    ans = _answer(agent)
    assert ans.agreement is None
    assert ans.answer == "one"  # no note appended


def test_agent_passes_its_corrector_into_plan_query(monkeypatch):
    import mnemiq.agent.loop as loop
    from mnemiq.generate.correct import FakeCorrector
    from mnemiq.sql.verdict import Approved

    seen = {}

    def fake_plan_query(packet, snapshot, grants, generator, **kwargs):
        seen["corrector"] = kwargs.get("corrector")
        return Approved(plan_sql="SELECT 1", target_sql="SELECT 1", tables=[], columns=[])

    monkeypatch.setattr(loop, "plan_query", fake_plan_query)
    corrector = FakeCorrector([])
    agent = Agent(
        generator=FakeGenerator(['{"sql":"SELECT 1"}']),
        synthesizer=FakeSynthesizer("ok"),
        adapter=_VotingAdapter(),
        cache=TwoTierCache(L1Cache()),
        corrector=corrector,
    )
    agent.answer(_packet(), _snapshot(), _GRANTS, _IDENTITY)
    assert seen["corrector"] is corrector


def test_agent_passes_its_values_into_plan_query(monkeypatch):
    import mnemiq.agent.loop as loop
    from mnemiq.sql.verdict import Approved

    seen = {}

    def fake_plan_query(packet, snapshot, grants, generator, **kwargs):
        seen["values"] = kwargs.get("values")
        return Approved(plan_sql="SELECT 1", target_sql="SELECT 1", tables=[], columns=[])

    monkeypatch.setattr(loop, "plan_query", fake_plan_query)
    sentinel = object()
    agent = Agent(
        generator=FakeGenerator(['{"sql":"SELECT 1"}']),
        synthesizer=FakeSynthesizer("ok"),
        adapter=_FakeAdapter(),
        cache=TwoTierCache(L1Cache()),
        values=sentinel,
    )
    agent.answer(_packet(), _snapshot(), _GRANTS, _IDENTITY)
    assert seen["values"] is sentinel


# --- Plan 16: selector-judge + strategy diversity ---------------------------------------
def test_candidates_cycle_the_three_strategies():
    from mnemiq.agent.loop import STRATEGIES

    agent = _vote_agent([_sql("count(*)")] * 5, 5)
    _answer(agent)
    assert agent.generator.strategies == list(STRATEGIES) + ["direct", "decompose"]


def test_unanimous_clusters_never_consult_the_selector():
    from mnemiq.execute.select import FakeSelector

    selector = FakeSelector([0])
    agent = _vote_agent([_sql("count(*)")] * 3, 3)
    agent.selector = selector
    ans = _answer(agent)
    assert not ans.deferred
    assert selector.calls == []  # single cluster: selection is vacuous
    assert ans.judge_engaged is False
    assert ans.judge_override is False


def test_disagreement_engages_the_selector_and_its_pick_wins():
    from mnemiq.execute.select import FakeSelector

    # 2x count(*) -> 7, 1x sum -> 5: majority is the 7-cluster (index 0);
    # the judge overrides to the 5-cluster (index 1)
    selector = FakeSelector([1])
    agent = _vote_agent([_sql("count(*)"), _sql("count(*)"), _sql("sum(n)")], 3, synth="five")
    agent.selector = selector
    ans = _answer(agent)

    assert len(selector.calls) == 1
    question, views = selector.calls[0]
    assert [v.size for v in views] == [2, 1]
    assert "SELECT" in views[0].sql and "rows" in views[0].preview
    assert ans.judge_engaged is True
    assert ans.judge_override is True
    assert ans.agreement == 1 / 3  # agreement reflects the CHOSEN cluster


def test_selector_agreeing_with_majority_is_not_an_override():
    from mnemiq.execute.select import FakeSelector

    selector = FakeSelector([0])
    agent = _vote_agent([_sql("count(*)"), _sql("count(*)"), _sql("sum(n)")], 3)
    agent.selector = selector
    ans = _answer(agent)
    assert ans.judge_engaged is True
    assert ans.judge_override is False
    assert ans.agreement == 2 / 3


def test_without_a_selector_voting_behavior_is_unchanged():
    agent = _vote_agent(
        [_sql("count(*)"), _sql("count(*)"), _sql("count(*)"), _sql("sum(n)"), _sql("max(n)")], 5
    )
    ans = _answer(agent)
    assert ans.agreement == 0.6  # exactly Plan 12's pick
    assert ans.judge_engaged is None  # no selector wired: telemetry stays None


# --- Plan 17: selective answering (the min_agreement gate) ------------------------------
def test_fragmented_candidates_defer_and_never_consult_the_judge():
    from mnemiq.execute.select import FakeSelector

    selector = FakeSelector([0])
    agent = _vote_agent([_sql("count(*)"), _sql("count(*)"), _sql("sum(n)")], 3)
    agent.selector = selector
    agent.min_agreement = 1.0
    ans = _answer(agent)

    assert ans.deferred is True
    assert "disagreed" in ans.answer and "2 of 3" in ans.answer
    assert selector.calls == []  # gate fires before the judge
    assert ans.agreement == 2 / 3
    assert ans.candidates_executed == 3


def test_full_set_unanimity_passes_the_gate():
    agent = _vote_agent([_sql("count(*)")] * 3, 3)
    agent.min_agreement = 1.0
    ans = _answer(agent)
    assert ans.deferred is False
    assert ans.candidates_executed == 3


def test_reduced_set_unanimity_is_survival_bias_and_defers():
    # one candidate defers -> only 2 of 3 executed; they agree, but 2/2 is not 3/3
    agent = _vote_agent(
        ['{"sql": null, "reason": "cannot"}', _sql("count(*)"), _sql("count(*)")], 3
    )
    agent.min_agreement = 1.0
    ans = _answer(agent)
    assert ans.deferred is True
    assert "2 of 3" in ans.answer
    assert ans.candidates_executed == 2
    assert ans.candidate_fates == ("unanswerable", "ran", "ran"), "the agreement gate's decline keeps the fates"


def test_without_min_agreement_fragmentation_still_answers():
    agent = _vote_agent([_sql("count(*)"), _sql("count(*)"), _sql("sum(n)")], 3)
    ans = _answer(agent)
    assert ans.deferred is False  # min_agreement=None: today's behavior


def test_a_vote_the_verifier_blocks_keeps_its_record():
    """The verifier blocking the vote's winner declines the question, and that decline is the vote's: it says how many
    candidates ran and how they split, as an answered vote does. A deep-mode sweep found these declines carrying no vote
    at all, so the questions a disagreement-gated step would be for read as never voted on."""
    from mnemiq.verify.verdict import VerifyVerdict

    class _Blocks:
        def verify(self, packet, approved, table):
            return VerifyVerdict(confidence=0.2, defer=True, reason="judged unlikely", layer="judge")

    agent = _vote_agent([_sql("count(*)"), _sql("count(*)"), _sql("count(*)"), _sql("sum(n)"), _sql("max(n)")], 5)
    agent.verifier = _Blocks()
    ans = _answer(agent)
    assert ans.deferred and ans.verify_layer == "judge"
    assert ans.candidates_executed == 5 and ans.agreement == 0.6
    assert ans.candidate_fates == ("ran",) * 5


class _FailsOnCall(FakeGenerator):
    """The scripted writer, whose model goes away on call `n` (1-based)."""

    def __init__(self, replies, n, failure=None):
        super().__init__(replies)
        self._n = n
        self._failure = failure

    def propose(self, packet, feedback=None, strategy=None):
        if len(self.calls) + 1 == self._n:
            self.calls.append(feedback)
            from mnemiq.llm.client import ModelUnavailable
            raise self._failure() if self._failure else ModelUnavailable("the provider went away", kind="connect")
        return super().propose(packet, feedback=feedback, strategy=strategy)


@pytest.mark.parametrize(("replies", "fails_on", "ran"), [
    # every candidate declines and the single path's writer fails: none had run (Codex's review)
    (['{"sql": null, "reason": "cannot"}'] * 3, 4, 0),
    # the second candidate's writer fails after the first ran
    ([_sql("count(*)")], 2, 1),
])
def test_a_model_failure_during_the_vote_keeps_how_many_had_run(replies, fails_on, ran):
    agent = _vote_agent([], 3)
    agent.generator = _FailsOnCall(replies, fails_on)
    ans = _answer(agent)
    assert ans.failed and ans.model_error == "connect"
    assert ans.candidates_executed == ran


@pytest.mark.parametrize("failure", ["ContextTooLong", "PromptCut"])
def test_the_window_failures_keep_how_many_had_run_too(failure):
    """The handler words these two apart from an outage; each still says how many candidates had run."""
    from mnemiq.llm import client

    agent = _vote_agent([], 3)
    agent.generator = _FailsOnCall([_sql("count(*)")], 2, failure=lambda: getattr(client, failure)("the window"))
    ans = _answer(agent)
    assert ans.failed and ans.model_error == getattr(client, failure).kind
    assert ans.candidates_executed == 1
    assert ans.candidate_fates == ("ran",)


def test_one_model_error_raised_in_two_turns_carries_neither_turns_count_into_the_other():
    """A writer or client may raise one exception object more than once. The count is the turn's, not the
    exception's: a vote cut short after one candidate reports 1, and a later one-candidate turn failing on the same
    object reports none (Codex's review)."""
    from mnemiq.llm.client import ModelUnavailable

    shared = ModelUnavailable("the provider went away", kind="connect")

    class _Raises(_FailsOnCall):
        def propose(self, packet, feedback=None, strategy=None):
            if len(self.calls) + 1 == self._n:
                self.calls.append(feedback)
                raise shared
            return FakeGenerator.propose(self, packet, feedback=feedback, strategy=strategy)

    voting = _vote_agent([], 3)
    voting.generator = _Raises([_sql("count(*)")], 2)
    assert _answer(voting).candidates_executed == 1
    single = _agent([])
    single.generator = _Raises([], 1)
    assert _answer(single).candidates_executed is None


def test_a_model_failure_in_a_one_candidate_mode_records_no_vote():
    agent = _agent([])
    agent.generator = _FailsOnCall([], 1)
    ans = _answer(agent)
    assert ans.failed and ans.candidates_executed is None


def test_each_candidate_s_fate_is_recorded_in_order():
    """Why a vote came up short: each candidate in the order written, as ran, as the model declining to write one
    (unanswerable), or as refused, with the check that refused it (invalid_query and the refusal's own code)."""
    agent = _vote_agent([_sql("count(*)"), '{"sql": null, "reason": "cannot"}',
                         '{"sql": "SELECT missing AS n FROM claim", "reason": "ok"}'], 3)
    ans = _answer(agent)
    assert ans.candidates_executed == 1
    assert ans.candidate_fates[:2] == ("ran", "unanswerable")
    assert ans.candidate_fates[2].startswith("invalid_query:") and ans.candidate_fates[2] != "invalid_query:", ans
    assert len(ans.candidate_fates) == 3


def test_a_candidate_that_fails_while_running_is_recorded_as_failed():
    class _RefusesSum(_VotingAdapter):
        def execute_arrow(self, sql, timeout_s=None):
            if "SUM" in sql.upper():
                raise ExecutionError("The source rejected this query.", source_detail="boom")
            return super().execute_arrow(sql, timeout_s=timeout_s)

    agent = _vote_agent([_sql("count(*)"), _sql("sum(n)"), _sql("count(*)")], 3)
    agent.adapter = _RefusesSum()
    assert _answer(agent).candidate_fates == ("ran", "failed", "ran")


def test_a_model_failure_keeps_the_fates_so_far_and_a_single_mode_records_none():
    agent = _vote_agent([], 3)
    agent.generator = _FailsOnCall([_sql("count(*)")], 2)
    assert _answer(agent).candidate_fates == ("ran",)
    assert _answer(_agent(['{"sql": "SELECT n FROM claim"}'])).candidate_fates is None


def test_a_vote_where_no_candidate_ran_says_none_ran():
    """With every candidate declining, the vote falls back to the single repairing path. Its answer says 0 of them ran,
    not nothing: nothing is what a one-candidate mode reports, so a sweep row, the audit record and the answer on the
    wire could not tell the fallback, the least settled vote there is, from a mode that never voted."""
    agent = _vote_agent(['{"sql": null, "reason": "cannot"}'] * 3 + [_sql("count(*)")], 3)
    ans = _answer(agent)
    assert ans.candidates_executed == 0
    assert ans.agreement is None, "no cluster to take a share of"
    assert ans.candidate_fates == ("unanswerable",) * 3, "each candidate declined; the fallback is not a candidate"


def test_the_single_path_reports_no_candidate_count():
    ans = _answer(_agent(['{"sql": "SELECT n FROM claim"}']))
    assert ans.candidates_executed is None


def test_agent_transpiles_to_the_adapters_dialect(monkeypatch):
    # The bug: target was hardcoded "duckdb", so DuckDB SQL hit non-DuckDB sources
    # un-transpiled (BIRD's SQLite: "no such function: YEAR"). The Agent must transpile
    # to the dialect the adapter actually executes.
    import mnemiq.agent.loop as loop_mod
    from mnemiq.generate.plan_query import Deferred

    captured = {}

    def fake_plan_query(packet, snapshot, grants, generator, **kw):
        captured["dialect"] = kw.get("dialect")
        captured["target"] = kw.get("target")
        return Deferred(reason="stop")

    monkeypatch.setattr(loop_mod, "plan_query", fake_plan_query)

    class _SqliteAdapter:
        dialect = "sqlite"

        def execute_arrow(self, sql, timeout_s=None):
            return _RESULT

        def execute(self, sql):
            return []

    agent = _agent(["ignored"], adapter=_SqliteAdapter())
    ans = agent.answer(_packet(), _snapshot(), _GRANTS, _IDENTITY)
    assert ans.deferred is True
    # source dialect drives BOTH parsing and execution -- no cross-dialect transpile
    assert captured["dialect"] == "sqlite"
    assert captured["target"] == "sqlite"


def test_agent_defaults_to_duckdb_when_the_adapter_is_silent(monkeypatch):
    import mnemiq.agent.loop as loop_mod
    from mnemiq.generate.plan_query import Deferred

    captured = {}

    def fake_plan_query(packet, snapshot, grants, generator, **kw):
        captured["dialect"] = kw.get("dialect")
        captured["target"] = kw.get("target")
        return Deferred(reason="stop")

    monkeypatch.setattr(loop_mod, "plan_query", fake_plan_query)
    agent = _agent(["ignored"], adapter=_FakeAdapter())  # _FakeAdapter declares no dialect
    agent.answer(_packet(), _snapshot(), _GRANTS, _IDENTITY)
    assert captured["dialect"] == "duckdb"  # the product default, unchanged
    assert captured["target"] == "duckdb"


def test_real_adapters_declare_their_execution_dialect():
    from mnemiq.adapters.duckdb_postgres import DuckDBPostgresAdapter
    from mnemiq.adapters.sqlite import SQLiteAdapter

    assert SQLiteAdapter.dialect == "sqlite"
    assert DuckDBPostgresAdapter.dialect == "duckdb"


def test_an_answer_reports_the_attempt_that_produced_it():
    """M33: the outer loop repairs what the DATABASE rejected, and `instant` caps it at one
    while `thinking` allows three -- a difference nothing on the answer used to record."""
    adapter = _FakeAdapter(errors=1)
    agent = _agent(
        ['{"sql": "SELECT n FROM claim"}', '{"sql": "SELECT n FROM claim"}'], adapter=adapter
    )
    result = _answer(agent)
    assert result.deferred is False
    assert result.attempts == 2, "the first attempt failed in the source; the second answered"


def test_a_first_time_answer_says_one_attempt_and_no_repair():
    result = _answer(_agent(['{"sql": "SELECT n FROM claim"}']))
    assert result.attempts == 1
    assert result.corrected is False


def _seed_recording_client(seed):
    """A real LLMClient over a fake OpenAI that answers count(*) and records each call's seed."""
    from types import SimpleNamespace

    import mnemiq.llm.client as module
    from mnemiq.config import Settings

    seen = []

    class _Fake:
        def __init__(self, *_, **__):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **kwargs):
            seen.append(kwargs.get("seed"))
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=_sql("count(*)")))],
                usage=None)

    original = module.OpenAI
    module.OpenAI = _Fake
    try:
        client = module.LLMClient(Settings(llm_base_url="http://x", llm_api_key="k",
                                           llm_model="m", llm_seed=seed, pg_dsn=None,
                                           acme_data_dir=None))
    finally:
        module.OpenAI = original
    return client, seen


def test_each_candidate_is_seeded_apart_so_a_repeated_strategy_is_not_a_repeated_answer():
    """M124: five candidates cycle three strategies, so the fourth and fifth send the first and
    second prompts again -- and with one shared seed, vLLM returned the same SQL, counted twice
    toward the agreement gate. Each candidate now sends seed + its index, through the real
    generator and client."""
    from mnemiq.generate.generator import LLMGenerator

    client, seen = _seed_recording_client(seed=40)
    agent = _vote_agent([], 5)
    agent.generator = LLMGenerator(client)
    _answer(agent)

    assert seen[:5] == [40, 41, 42, 43, 44]


def test_outside_deep_mode_the_seed_is_sent_as_set():
    from mnemiq.llm.client import seed_offset

    client, seen = _seed_recording_client(seed=40)
    client.complete("s", "u")
    with seed_offset(3):
        client.complete("s", "u")
    client.complete("s", "u")
    assert seen == [40, 43, 40], "the offset applies inside the block and is reset after it"


def test_no_seed_set_means_none_sent_whatever_the_candidate():
    from mnemiq.llm.client import seed_offset

    client, seen = _seed_recording_client(seed=None)
    with seed_offset(2):
        client.complete("s", "u")
    assert seen == [None]


def _temperature_recording_client(replies=()):
    """As `_seed_recording_client`: a real LLMClient over a fake OpenAI that answers count(*), with
    model "m", which takes a temperature, recording each call's temperature, None when none was
    sent. `replies` are given first, in order, then count(*)."""
    from types import SimpleNamespace

    import mnemiq.llm.client as module
    from mnemiq.config import Settings

    seen = []
    queued = list(replies)

    class _Fake:
        def __init__(self, *_, **__):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **kwargs):
            seen.append(kwargs.get("temperature"))
            content = queued.pop(0) if queued else _sql("count(*)")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
                usage=None)

    original = module.OpenAI
    module.OpenAI = _Fake
    try:
        client = module.LLMClient(Settings(llm_base_url="http://x", llm_api_key="k",
                                           llm_model="m", pg_dsn=None, acme_data_dir=None))
    finally:
        module.OpenAI = original
    return client, seen


def test_a_candidate_that_repeats_a_strategy_samples_at_least_at_the_floor():
    """Five candidates cycle three strategies. At temperature 0 the fourth and fifth sent the first
    and second prompts again and got the same SQL back, counted twice by the agreement gate; a seed
    changes nothing there."""
    from mnemiq.generate.generator import LLMGenerator

    client, seen = _temperature_recording_client()
    agent = _vote_agent([], 5)
    agent.generator = LLMGenerator(client, temperature=0.0)
    _answer(agent)
    # The floor's value, 0.7, typed here so a change to it is seen.
    assert seen[:5] == [0.0, 0.0, 0.0, 0.7, 0.7]


@pytest.mark.parametrize("temperature", [None, 0.9])
def test_the_floor_never_sends_a_temperature_where_none_was_set_nor_lowers_one(temperature):
    from mnemiq.generate.generator import LLMGenerator

    client, seen = _temperature_recording_client()
    agent = _vote_agent([], 5)
    agent.generator = LLMGenerator(client, temperature=temperature)
    _answer(agent)
    assert seen[:5] == [temperature] * 5


def test_one_candidate_sends_the_writers_temperature_unchanged():
    """Instant and thinking, as measured: with one candidate, every call is sent the writer's
    temperature as set."""
    from mnemiq.generate.generator import LLMGenerator

    client, seen = _temperature_recording_client()
    agent = _vote_agent([], 1)
    agent.generator = LLMGenerator(client, temperature=0.0)
    _answer(agent)
    assert seen and set(seen) == {0.0}


def test_the_floor_holds_inside_its_block_only():
    from mnemiq.generate.generator import LLMGenerator, temperature_floor

    client, seen = _temperature_recording_client()
    generator = LLMGenerator(client, temperature=0.0)
    generator.propose(_packet())
    with temperature_floor(0.7):
        generator.propose(_packet())
    generator.propose(_packet())
    assert seen == [0.0, 0.7, 0.0]


def test_the_fallback_to_the_single_path_is_sent_the_writers_temperature():
    """When no candidate runs, the single path answers instead, after every candidate's block has
    closed: it is sent the writer's temperature as set, not the floor the last candidate had."""
    from mnemiq.generate.generator import LLMGenerator

    defer = '{"sql": null, "reason": "unsure"}'
    client, seen = _temperature_recording_client(replies=[defer] * 5)
    agent = _vote_agent([], 5)
    agent.generator = LLMGenerator(client, temperature=0.0)
    result = _answer(agent)
    assert not result.deferred, "the single path answered after five deferring candidates"
    assert seen[:5] == [0.0, 0.0, 0.0, 0.7, 0.7]  # the five candidates
    assert seen[5:] and set(seen[5:]) == {0.0}  # the single path's calls


def test_the_floor_is_reset_when_its_block_raises():
    from mnemiq.generate.generator import LLMGenerator, temperature_floor

    client, seen = _temperature_recording_client()
    generator = LLMGenerator(client, temperature=0.0)
    with pytest.raises(RuntimeError):
        with temperature_floor(0.7):
            generator.propose(_packet())
            raise RuntimeError("a candidate's call failed")
    generator.propose(_packet())
    assert seen == [0.7, 0.0]


# --- short_vote: what a vote some candidates did not run in does at the agreement gate ------------------------------

_DECLINE = '{"sql": null, "reason": "cannot"}'


def _gated(replies, candidates, short_vote):
    agent = _vote_agent(replies, candidates)
    agent.min_agreement, agent.short_vote = 0.6, short_vote
    return agent


def test_a_short_vote_falls_back_to_the_single_path_under_fallback():
    """Two of three ran, so the gate would decline; under `fallback` the single repairing path answers instead, as it
    does when none ran, and the answer still says how many ran and why the rest did not."""
    agent = _gated([_sql("count(*)"), _DECLINE, _sql("count(*)"), _sql("sum(n)")], 3, "fallback")
    ans = _answer(agent)
    assert not ans.deferred and not ans.failed
    assert "SUM" in ans.trace.target_sql.upper(), "the single path's statement answers, not the vote's"
    assert ans.candidates_executed == 2 and ans.candidate_fates == ("ran", "unanswerable", "ran")
    assert ans.agreement is None, "no vote decided it"
    assert len(agent.generator.calls) == 4


def test_the_same_short_vote_is_declined_under_decline():
    agent = _gated([_sql("count(*)"), _DECLINE, _sql("count(*)"), _sql("sum(n)")], 3, "decline")
    ans = _answer(agent)
    assert ans.deferred and ans.reason_code is DeferralReason.DISAGREEMENT
    assert ans.candidates_executed == 2 and len(agent.generator.calls) == 3


def test_a_whole_vote_that_fragments_is_declined_under_fallback_too():
    agent = _gated([_sql("count(*)"), _sql("sum(n)"), _sql("max(n)"), _sql("count(*)")], 3, "fallback")
    ans = _answer(agent)
    assert ans.deferred and ans.reason_code is DeferralReason.DISAGREEMENT
    assert ans.candidates_executed == 3 and len(agent.generator.calls) == 3


def test_fallback_changes_nothing_without_an_agreement_gate():
    """With `min_agreement` unset a short vote is answered by the vote already; `fallback` must not take it away."""
    agent = _vote_agent([_sql("count(*)"), _DECLINE, _sql("count(*)"), _sql("sum(n)")], 3)
    agent.short_vote = "fallback"
    ans = _answer(agent)
    assert not ans.deferred and "COUNT" in ans.trace.target_sql.upper()
    assert ans.agreement == 1.0 and len(agent.generator.calls) == 3


class _Recording(FakeGenerator):
    """Records the seed offset and temperature floor each writer call was sent under."""

    def __init__(self, replies):
        super().__init__(replies)
        self.seeds, self.floors = [], []

    def propose(self, packet, feedback=None, strategy=None):
        from mnemiq.generate.generator import _TEMPERATURE_FLOOR
        from mnemiq.llm.client import _SEED_OFFSET

        self.seeds.append(_SEED_OFFSET.get())
        self.floors.append(_TEMPERATURE_FLOOR.get())
        return super().propose(packet, feedback=feedback, strategy=strategy)


def _reasking(replies, candidates, **agent):
    built = _gated([], candidates, "reask")
    built.generator = _Recording(replies)
    for name, value in agent.items():
        setattr(built, name, value)
    return built


def test_a_candidate_the_model_declined_is_asked_once_more_and_can_make_the_vote_whole():
    """Its strategy again, at its own seed past the first pass's (N + k) and at least the repeat floor, since at
    temperature 0 the same prompt declines again; once it runs, the vote is whole and the gate reads it as such."""
    agent = _reasking([_sql("count(*)"), _DECLINE, _sql("count(*)"), _sql("count(*)")], 3)
    ans = _answer(agent)
    assert not ans.deferred and ans.agreement == 1.0
    assert ans.candidates_executed == 3
    assert ans.candidate_fates == ("ran", "unanswerable", "ran", "reask:ran")
    assert agent.generator.strategies == ["direct", "decompose", "skeleton", "decompose"]
    assert agent.generator.seeds == [0, 1, 2, 3]
    assert agent.generator.floors == [None, None, None, REPEAT_TEMPERATURE_FLOOR]


def test_re_asks_never_repeat_a_seed():
    agent = _reasking([_sql("count(*)"), _DECLINE, _sql("count(*)"), _DECLINE, _sql("count(*)"),
                       _sql("count(*)"), _sql("count(*)")], 5)
    ans = _answer(agent)
    assert ans.candidate_fates[5:] == ("reask:ran", "reask:ran")
    assert agent.generator.seeds == [0, 1, 2, 3, 4, 5, 6]
    assert agent.generator.floors[5:] == [REPEAT_TEMPERATURE_FLOOR] * 2


def test_a_refused_candidate_is_not_asked_again():
    agent = _reasking([_sql("count(*)"), '{"sql": "SELECT missing AS n FROM claim", "reason": "ok"}',
                       _sql("count(*)"), _sql("count(*)")], 3)
    ans = _answer(agent)
    assert ans.deferred and ans.reason_code is DeferralReason.DISAGREEMENT
    assert len(agent.generator.calls) == 3 and len(ans.candidate_fates) == 3


def test_a_re_ask_declined_again_leaves_the_vote_short_and_declined():
    agent = _reasking([_sql("count(*)"), _DECLINE, _sql("count(*)"), _DECLINE], 3)
    ans = _answer(agent)
    assert ans.deferred and ans.reason_code is DeferralReason.DISAGREEMENT
    assert ans.candidates_executed == 2
    assert ans.candidate_fates == ("ran", "unanswerable", "ran", "reask:unanswerable")


def test_a_vote_where_none_ran_re_asks_before_it_falls_back():
    agent = _reasking([_DECLINE] * 3 + [_sql("count(*)")] * 3, 3)
    ans = _answer(agent)
    assert not ans.deferred and ans.candidates_executed == 3 and ans.agreement == 1.0
    assert ans.candidate_fates == ("unanswerable",) * 3 + ("reask:ran",) * 3
    fallback = _reasking([_DECLINE] * 6 + [_sql("sum(n)")], 3)
    ans = _answer(fallback)
    assert not ans.deferred and "SUM" in ans.trace.target_sql.upper(), "the single path answers once all declined"
    assert ans.candidates_executed == 0 and len(fallback.generator.calls) == 7


def test_an_expired_turn_asks_no_candidate_again():
    """A turn whose budget is spent runs its first candidate and no further one, so none is re-asked either."""
    agent = _reasking([_sql("count(*)"), _DECLINE, _sql("count(*)"), _sql("count(*)")], 3,
                      budget=Budget(wall_clock_s=0.0))
    ans = _answer(agent)
    assert len(agent.generator.calls) == 1
    assert ans.candidate_fates == ("ran",)
    assert ans.deferred and ans.reason_code is DeferralReason.DISAGREEMENT


# --- M531: the vote starts no database work after the turn's budget ----------------------------------------------


class _SpendingVote(_VotingAdapter):
    """`_VotingAdapter`, each statement spending `spend` seconds of the turn's clock."""

    def __init__(self, clock, spend):
        self.clock, self.spend, self.queries = clock, spend, []

    def execute_arrow(self, sql, timeout_s=None):
        self.queries.append(sql)
        self.clock.now += self.spend
        return super().execute_arrow(sql, timeout_s)


def test_a_vote_starts_no_further_candidate_once_the_budget_is_spent(monkeypatch):
    """Each candidate runs under the statement timeout, so one started past the budget spends up to another timeout
    past it (M531): the first pass stops at the deadline, and the vote settles on the fates recorded so far."""
    clock = _Clock(monkeypatch)
    agent = _gated([_sql("count(*)"), _sql("count(1)"), _sql("count(2)")], 3, "decline")
    agent.adapter, agent.budget = _SpendingVote(clock, 31.0), Budget(wall_clock_s=30.0)
    ans = _answer(agent)
    assert len(agent.adapter.queries) == 1 and len(agent.generator.calls) == 1
    assert ans.candidate_fates == ("ran",) and ans.reason_code is DeferralReason.DISAGREEMENT


def test_a_short_vote_past_the_budget_is_not_answered_by_the_single_path(monkeypatch):
    """Under `fallback` a short vote is answered by the single repairing path, whose first attempt always runs: past the
    budget it is not entered, and the vote's own gate settles what ran."""
    clock = _Clock(monkeypatch)
    agent = _gated([_sql("count(*)"), _DECLINE, _sql("count(1)")], 3, "fallback")
    agent.adapter, agent.budget = _SpendingVote(clock, 16.0), Budget(wall_clock_s=30.0)
    ans = _answer(agent)
    assert len(agent.adapter.queries) == 2 and len(agent.generator.calls) == 3
    assert ans.reason_code is DeferralReason.DISAGREEMENT and ans.candidate_fates == ("ran", "unanswerable", "ran")


def test_a_vote_none_of_whose_candidates_ran_is_not_answered_by_the_single_path_past_the_budget(monkeypatch):
    """No candidate ran and the budget is spent: the single path would write and run a first attempt, so the turn ends
    as failed for want of time, its fates kept."""
    clock = _Clock(monkeypatch)
    agent = _gated([], 3, "decline")
    agent.generator = _SlowWriter([_DECLINE] * 4, clock, [16.0] * 4)
    agent.budget = Budget(wall_clock_s=30.0)
    ans = _answer(agent)
    assert len(agent.generator.calls) == 2  # two candidates, then the budget: no third, no single path
    assert ans.failed and ans.reason_code is DeferralReason.EXECUTION_FAILED
    assert ans.candidates_executed == 0 and ans.candidate_fates == ("unanswerable", "unanswerable")
    assert "time allowed for the question ran out" in ans.answer


def test_a_vote_with_time_left_still_falls_back_to_the_single_path(monkeypatch):
    clock = _Clock(monkeypatch)
    agent = _gated([], 3, "decline")
    agent.generator = _SlowWriter([_DECLINE] * 3 + [_sql("sum(n)")], clock, [1.0] * 4)
    agent.budget = Budget(wall_clock_s=30.0)
    ans = _answer(agent)
    assert not ans.deferred and not ans.failed and "SUM" in ans.trace.target_sql.upper()
    assert ans.candidates_executed == 0 and len(agent.generator.calls) == 4


# --- M533: a statement the decider refuses is not written again past the turn's budget -------------------------


def test_a_refused_statement_written_past_the_budget_is_not_written_again(monkeypatch):
    """`plan_query`'s own repair loop (the decider refusing a statement: a star, an unknown column) stops once the
    turn's budget is spent (M533): no further writer call, nor the EXPLAIN its repair would send."""
    clock = _Clock(monkeypatch)
    agent = _agent([], budget=Budget(wall_clock_s=30.0, max_attempts=3))
    agent.generator = _SlowWriter(['{"sql": "SELECT * FROM claim"}', '{"sql": "SELECT n FROM claim"}'], clock, [31.0])
    result = _answer(agent)
    assert len(agent.generator.calls) == 1 and agent.adapter.queries == []
    assert result.deferred and result.reason_code is DeferralReason.INVALID_QUERY
    assert "time allowed for the question ran out" in result.answer


def test_a_refused_statement_is_written_again_while_time_remains(monkeypatch):
    clock = _Clock(monkeypatch)
    agent = _agent([], budget=Budget(wall_clock_s=30.0, max_attempts=3))
    agent.generator = _SlowWriter(['{"sql": "SELECT * FROM claim"}', '{"sql": "SELECT n FROM claim"}'], clock, [5.0])
    assert _answer(agent).answer == "There are 7 claims." and len(agent.generator.calls) == 2


def test_a_candidate_refused_past_the_budget_is_the_votes_last(monkeypatch):
    """A candidate whose writing ran past the budget, its statement refused, is the last the first pass asks (M531)."""
    clock = _Clock(monkeypatch)
    agent = _gated([], 3, "decline")
    agent.generator = _SlowWriter(['{"sql": "SELECT * FROM claim"}', _sql("count(*)"), _sql("count(1)")], clock,
                                  [31.0])
    agent.adapter, agent.budget = _SpendingVote(clock, 0.0), Budget(wall_clock_s=30.0)
    ans = _answer(agent)
    assert len(agent.generator.calls) == 1 and agent.adapter.queries == []
    assert ans.failed and ans.candidate_fates == ("invalid_query:select_star",)


def test_a_model_failure_in_a_re_ask_keeps_the_fates_so_far():
    agent = _reasking([], 3)
    agent.generator = _FailsOnCall([_sql("count(*)"), _DECLINE, _sql("count(*)")], 4)
    ans = _answer(agent)
    assert ans.failed and ans.model_error == "connect"
    assert ans.candidates_executed == 2 and ans.candidate_fates == ("ran", "unanswerable", "ran")


def test_decline_asks_no_candidate_again():
    agent = _gated([_sql("count(*)"), _DECLINE, _sql("count(*)"), _sql("count(*)")], 3, "decline")
    _answer(agent)
    assert len(agent.generator.calls) == 3



def test_a_candidate_written_past_the_budget_is_not_run(monkeypatch):
    """A later candidate whose writing ran past the budget is not run (M531): the deadline is read again just before its
    statement, as the single path reads it before a repair's. It is not counted as having run."""
    clock = _Clock(monkeypatch)
    agent = _gated([], 3, "decline")
    agent.generator = _SlowWriter([_sql("count(*)"), _sql("count(1)"), _sql("count(2)")], clock, [1.0, 30.0])
    agent.adapter, agent.budget = _SpendingVote(clock, 0.0), Budget(wall_clock_s=30.0)
    ans = _answer(agent)
    assert len(agent.adapter.queries) == 1 and len(agent.generator.calls) == 2
    assert ans.candidate_fates == ("ran", "out_of_time") and ans.candidates_executed == 1


def test_a_late_candidate_whose_statement_is_cached_still_counts(monkeypatch):
    """A cached table costs the source nothing: a candidate written past the budget whose statement an earlier one ran
    is taken from the cache and counted, as the single path takes a cached result whatever the time."""
    clock = _Clock(monkeypatch)
    agent = _gated([], 3, "decline")
    agent.generator = _SlowWriter([_sql("count(*)"), _sql("count(*)")], clock, [1.0, 30.0])
    agent.adapter, agent.budget = _SpendingVote(clock, 0.0), Budget(wall_clock_s=30.0)
    ans = _answer(agent)
    assert len(agent.adapter.queries) == 1 and ans.candidate_fates == ("ran", "ran") and ans.candidates_executed == 2


def test_a_re_ask_written_past_the_budget_is_not_run(monkeypatch):
    """A re-ask of the first candidate is not the turn's first statement: written past the budget, it is not run."""
    clock = _Clock(monkeypatch)
    agent = _reasking([], 3, budget=Budget(wall_clock_s=30.0))
    agent.generator = _SlowWriter([_DECLINE, _sql("count(*)"), _sql("count(1)"), _sql("count(2)")], clock,
                                  [0.0, 0.0, 0.0, 31.0])
    agent.adapter = _SpendingVote(clock, 0.0)
    ans = _answer(agent)
    assert len(agent.adapter.queries) == 2
    assert ans.candidate_fates == ("unanswerable", "ran", "ran", "reask:out_of_time")


def test_a_repair_the_writer_returns_past_the_budget_is_not_run(monkeypatch):
    """`plan_query` repairs a refused statement; the repair comes back past the budget: decided, as a repair the single
    path writes late is (a cached result could answer it), but not run (M533), and the turn fails for want of time."""
    clock = _Clock(monkeypatch)
    agent = _agent([], budget=Budget(wall_clock_s=30.0, max_attempts=3))
    agent.generator = _SlowWriter(['{"sql": "SELECT * FROM claim"}', '{"sql": "SELECT n FROM claim"}'], clock,
                                  [1.0, 30.0])
    result = _answer(agent)
    assert len(agent.generator.calls) == 2 and agent.adapter.queries == []
    assert result.failed and result.reason_code is DeferralReason.EXECUTION_FAILED
    assert "time allowed for the question ran out" in result.answer


def test_each_candidate_is_planned_under_the_turns_deadline(monkeypatch):
    """A candidate's plan may ask the corrector, a model call whose statement is decided again, EXPLAIN included: each
    is planned under the turn's deadline (M533), re-asks included, so none is asked past it."""
    from mnemiq.agent import loop

    real, given = loop.plan_query, []

    def spy(*args, **kw):
        given.append(kw.get("deadline"))
        return real(*args, **kw)

    monkeypatch.setattr(loop, "plan_query", spy)
    agent = _reasking([_sql("count(*)"), _DECLINE, _sql("count(1)"), _sql("count(2)")], 3)
    _answer(agent)
    assert len(given) == 4 and all(deadline is not None and hasattr(deadline, "expired") for deadline in given)
    assert len({id(deadline) for deadline in given}) == 1  # the one turn's


def test_a_first_candidate_corrected_past_the_budget_is_not_run(monkeypatch):
    """The turn's first candidate always runs, but a correction of it the model returned past the budget is a repair,
    and is not (M533)."""
    from dataclasses import replace

    from mnemiq.agent import loop
    from mnemiq.sql.verdict import Approved

    real = loop.plan_query

    def corrected_late(*args, **kw):
        outcome = real(*args, **kw)
        return replace(outcome, from_repair=True) if isinstance(outcome, Approved) else outcome

    monkeypatch.setattr(loop, "plan_query", corrected_late)
    clock = _Clock(monkeypatch)
    agent = _gated([], 3, "decline")
    agent.generator = _SlowWriter([_sql("count(*)")], clock, [31.0])
    agent.adapter, agent.budget = _SpendingVote(clock, 0.0), Budget(wall_clock_s=30.0)
    ans = _answer(agent)
    assert agent.adapter.queries == [] and ans.candidate_fates == ("out_of_time",)


def test_a_candidate_the_planner_stopped_for_time_is_out_of_time(monkeypatch):
    """A candidate whose correction the planner could not ask for in time is recorded as such, not as a refusal."""
    from mnemiq.agent import loop
    from mnemiq.generate.plan_query import Deferred

    real, calls = loop.plan_query, []

    def stopping_the_second(*args, **kw):
        calls.append(1)
        if len(calls) == 2:
            return Deferred(reason="out of time", code=DeferralReason.INVALID_QUERY, refusal="logic_lint",
                            out_of_time=True)
        return real(*args, **kw)

    monkeypatch.setattr(loop, "plan_query", stopping_the_second)
    agent = _gated([_sql("count(*)"), _sql("count(1)"), _sql("count(2)")], 3, "decline")
    ans = _answer(agent)
    assert ans.candidate_fates == ("ran", "out_of_time", "ran")


def test_a_vote_whose_only_run_failed_says_no_query_returned_a_result(monkeypatch):
    """The source rejected the one candidate that ran, and the budget is spent: no query of the vote returned a result,
    which is what the answer says (one did run)."""
    clock = _Clock(monkeypatch)

    class _RejectingVote(_SpendingVote):
        def execute_arrow(self, sql, timeout_s=None):
            self.queries.append(sql)
            self.clock.now += self.spend
            raise ExecutionError("The source rejected this query.")

    agent = _gated([_sql("count(*)"), _sql("count(1)"), _sql("count(2)")], 3, "decline")
    agent.adapter, agent.budget = _RejectingVote(clock, 31.0), Budget(wall_clock_s=30.0)
    ans = _answer(agent)
    assert ans.candidate_fates == ("failed",) and ans.failed
    assert ans.answer == ("Could not answer this question: the time allowed for the question ran out before any query "
                          "it wrote returned a result.")


def test_a_repair_the_planner_stops_after_a_run_ends_as_a_repair_past_the_budget(monkeypatch):
    """The source rejected the first query with time left; the repair's own first statement is refused and written past
    the budget, so the planner stops before writing again (M533). A query of this turn ran, so the turn ends as one
    whose repair ran out of time (M529), not as a plan that could not be written."""
    clock = _Clock(monkeypatch)
    source = _Rejecting(clock, [10.0])
    agent = _agent([], adapter=source, budget=Budget(wall_clock_s=30.0, max_attempts=3))
    agent.generator = _SlowWriter(['{"sql": "SELECT n FROM claim"}', '{"sql": "SELECT * FROM claim"}',
                                   '{"sql": "SELECT n FROM claim"}'], clock, [0.0, 25.0])
    result = _answer(agent)
    assert len(source.queries) == 1 and len(agent.generator.calls) == 2
    assert result.failed is True and result.reason_code is DeferralReason.EXECUTION_FAILED
    assert _OUT_OF_TIME in result.answer


class _SlowProof(_FakeAdapter):
    """A source whose EXPLAIN spends `proof` seconds of the turn's clock."""

    def __init__(self, clock, proof):
        super().__init__()
        self.clock, self.proof = clock, proof

    def execute(self, sql):
        self.clock.now += self.proof
        return []


def test_a_repair_whose_proof_runs_past_the_budget_is_not_run(monkeypatch):
    """The planner's repair is written in time, but its EXPLAIN ends past the budget: a repair runs only while time
    remains, read just before its statement (M533), so it is not run."""
    clock = _Clock(monkeypatch)
    agent = _agent([], adapter=_SlowProof(clock, 2.0), budget=Budget(wall_clock_s=30.0, max_attempts=3))
    agent.generator = _SlowWriter(['{"sql": "SELECT * FROM claim"}', '{"sql": "SELECT n FROM claim"}'], clock,
                                  [1.0, 28.0])  # the repair is ready at 29 s; its EXPLAIN ends at 31 s
    result = _answer(agent)
    assert agent.adapter.queries == [] and len(agent.generator.calls) == 2
    assert result.failed and result.reason_code is DeferralReason.EXECUTION_FAILED
    assert "time allowed for the question ran out" in result.answer


def test_a_fallback_written_past_the_budget_after_a_candidate_ran_is_not_run(monkeypatch):
    """A short vote under `fallback` enters the single path with time left; its writing runs past the budget. A
    candidate already ran, so its statement is not the turn's first, and is not run (M531)."""
    clock = _Clock(monkeypatch)
    agent = _gated([], 3, "fallback")
    agent.generator = _SlowWriter([_sql("count(*)"), _DECLINE, _DECLINE, _sql("count(1)")], clock,
                                  [1.0, 1.0, 1.0, 30.0])
    agent.adapter, agent.budget = _SpendingVote(clock, 0.0), Budget(wall_clock_s=30.0)
    ans = _answer(agent)
    assert len(agent.adapter.queries) == 1 and len(agent.generator.calls) == 4
    assert ans.failed and "time allowed for the question ran out" in ans.answer


def test_a_fallback_after_a_vote_where_nothing_ran_runs_as_the_turns_first(monkeypatch):
    """No candidate's statement reached the source: the fallback's is the turn's first, and runs whenever it is
    written."""
    clock = _Clock(monkeypatch)
    agent = _gated([], 3, "decline")
    agent.generator = _SlowWriter([_DECLINE, _DECLINE, _DECLINE, _sql("count(1)")], clock, [1.0, 1.0, 1.0, 30.0])
    agent.adapter, agent.budget = _SpendingVote(clock, 0.0), Budget(wall_clock_s=30.0)
    ans = _answer(agent)
    assert len(agent.adapter.queries) == 1 and not ans.failed and not ans.deferred


def test_a_retry_whose_plan_step_runs_past_the_budget_asks_the_writer_nothing(monkeypatch):
    """The source rejects the first query with time left; the listener hearing the retry's plan step start takes the
    turn past the budget. The writer is not asked again (M533): only the turn's first writer call goes whatever the time,
    and the failure stands."""
    clock = _Clock(monkeypatch)
    source = _Rejecting(clock, [5.0])
    agent = _agent(_SQL3, adapter=source, budget=Budget(wall_clock_s=30.0, max_attempts=3))
    plans = []

    def listener(event):
        if event.get("stage") == "plan" and event.get("phase") == "started":
            plans.append(event)
            if len(plans) == 2:
                clock.now += 26.0  # the retry's plan step starts at 5 s and the listener takes it to 31 s

    result = agent.answer(_packet(), _snapshot(), _GRANTS, _IDENTITY, emit=listener)
    assert len(plans) == 2 and len(agent.generator.calls) == 1 and len(source.queries) == 1
    assert result.failed and _OUT_OF_TIME in result.answer


def test_the_turns_first_statement_runs_when_an_earlier_candidate_wrote_none(monkeypatch):
    """The first candidate declines without writing SQL; the second writes the turn's first statement, which comes back
    past the budget. It is the first statement sent to the source, so it runs."""
    clock = _Clock(monkeypatch)
    agent = _gated([], 3, "decline")
    agent.generator = _SlowWriter([_DECLINE, _sql("count(*)"), _sql("count(1)")], clock, [1.0, 30.0])
    agent.adapter, agent.budget = _SpendingVote(clock, 0.0), Budget(wall_clock_s=30.0)
    ans = _answer(agent)
    assert len(agent.adapter.queries) == 1 and ans.candidate_fates == ("unanswerable", "ran")


def test_a_cached_candidate_leaves_the_fallback_the_turns_first_statement(monkeypatch):
    """A candidate answered from the cache sent nothing to the source: the fallback's statement, written past the
    budget, is the turn's first sent and runs."""
    clock = _Clock(monkeypatch)
    cache = TwoTierCache(L1Cache())
    seeded = _gated([_sql("count(*)")] * 3, 3, "decline")
    seeded.cache = cache
    _answer(seeded)  # the count's rows in the shared cache
    agent = _gated([], 3, "fallback")
    agent.cache = cache
    agent.generator = _SlowWriter([_sql("count(*)"), _DECLINE, _DECLINE, _sql("count(1)")], clock,
                                  [1.0, 1.0, 1.0, 30.0])
    agent.adapter, agent.budget = _SpendingVote(clock, 0.0), Budget(wall_clock_s=30.0)
    ans = _answer(agent)
    assert agent.adapter.queries == ["SELECT COUNT(1) AS n FROM claim LIMIT 1000"] and not ans.failed


def _crossing_at_the_first_plan(clock):
    """A listener that takes the turn past a 30 s budget when the single path's first plan step starts: a fallback's,
    since a vote's candidates start no plan step of their own."""
    def listener(event):
        if event.get("stage") == "plan" and event.get("phase") == "started":
            clock.now = max(clock.now, 31.0)
    return listener


def test_a_fallback_stopped_before_writing_ends_as_a_vote_past_the_budget_does(monkeypatch):
    """No candidate ran; the fallback is entered with time left, and its plan step starts past the budget, so it writes
    nothing. The turn ends as the vote ends when the budget is spent before the fallback, not as a refused plan."""
    clock = _Clock(monkeypatch)
    agent = _gated([], 3, "decline")
    agent.generator = _SlowWriter([_DECLINE] * 4, clock, [1.0, 1.0, 1.0])
    agent.adapter, agent.budget = _SpendingVote(clock, 0.0), Budget(wall_clock_s=30.0)
    ans = agent.answer(_packet(), _snapshot(), _GRANTS, _IDENTITY, emit=_crossing_at_the_first_plan(clock))
    assert len(agent.generator.calls) == 3
    assert ans.failed and ans.reason_code is DeferralReason.EXECUTION_FAILED and not ans.deferred
    assert ans.candidate_fates == ("unanswerable",) * 3


def test_a_short_votes_fallback_stopped_before_writing_is_settled_by_the_gate(monkeypatch):
    clock = _Clock(monkeypatch)
    agent = _gated([], 3, "fallback")
    agent.generator = _SlowWriter([_sql("count(*)"), _DECLINE, _DECLINE, _sql("count(1)")], clock, [1.0, 1.0, 1.0])
    agent.adapter, agent.budget = _SpendingVote(clock, 0.0), Budget(wall_clock_s=30.0)
    ans = agent.answer(_packet(), _snapshot(), _GRANTS, _IDENTITY, emit=_crossing_at_the_first_plan(clock))
    assert len(agent.generator.calls) == 3 and len(agent.adapter.queries) == 1
    assert ans.deferred and ans.reason_code is DeferralReason.DISAGREEMENT


def test_an_expired_vote_keeps_a_deferral_every_plan_reaches_before_writing():
    """With no tables to offer, the planner defers before any writer call: a vote whose budget then runs out answers
    with that deferral, not as a turn that ran out of time."""
    from dataclasses import replace

    agent = _gated([], 3, "decline")
    agent.budget = Budget(wall_clock_s=0.0)
    ans = agent.answer(replace(_packet(), cards=[]), _snapshot(), _GRANTS, _IDENTITY)
    assert ans.deferred and ans.reason_code is DeferralReason.NO_TABLES
    assert ans.candidate_fates == ("no_tables",) and agent.generator.calls == []

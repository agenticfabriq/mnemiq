from __future__ import annotations

import copy
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, replace

import sqlglot

from mnemiq.agent.budget import Budget
from mnemiq.agent.synthesize import Synthesizer
from mnemiq.agent.trace import build_trace
from mnemiq.authz.grants import GrantSet
from mnemiq.cache.keys import cache_key
from mnemiq.cache.store import Cache, from_ipc, to_ipc
from mnemiq.config import DEFAULT_MAX_QUESTION_CHARS
from mnemiq.contract.seams import (
    append_notes,
    disclosure_sentence,
    lineage_disclosure_sentence,
)
from mnemiq.contract import DeferralReason, IdentityContext, Snapshot, Trace
from mnemiq.llm.client import ContextTooLong, ModelUnavailable, PromptCut, seed_offset
from mnemiq.progress import Emit, Stage, result_ready, step
from mnemiq.redact import policy_safe_detail
from mnemiq.execute.render import render_result
from mnemiq.execute.resultset import cluster
from mnemiq.execute.runner import (
    DEFAULT_TIMEOUT_S,
    ExecutionError,
    QueryCancelledError,
    SourceUnavailableError,
    StatementWithheld,
    run,
)
from mnemiq.execute.cut import sent_of
from mnemiq.execute.select import (
    ClusterView,
    SelectorRead,
    auto_accepted,
    fallback_reason,
    majority_index,
    trust,
)
from mnemiq.generate.generator import Generator, StrategyGenerator, temperature_floor
from mnemiq.generate.plan_query import Deferred, Feedback, decide_with_snapshot, deferral_of_refusal, plan_query
from mnemiq.semantic.retrieval import ContextPacket
from mnemiq.sql.decide import decide
from mnemiq.sql.locatable import locatable_columns, without_computed
from mnemiq.sql.policy import AccessPolicy, build_access_policy
from mnemiq.sql.schema import column_types, visible_schema
from mnemiq.sql.verdict import Approved, Refusal
from mnemiq.metrics.compile import UnsupportedDialect, UnsupportedExpression, compile_request
from mnemiq.metrics.offer import MetricUse, build_offer
from mnemiq.metrics.request import Decline, check_request
from mnemiq.semantic.values import NoValueIndex, ValueIndex
from mnemiq.sql.values_check import (ABSENT, confirm_by_source, locate_elsewhere, probe_sql,
                                     source_holds)
from mnemiq.sql.views import ViewInventory, inventory_for
from mnemiq.verify.sanity import answered_note, grounding_decides, sanity_check

logger = logging.getLogger(__name__)

# The most the probes of filter values may take in one turn, together (`Agent._confirmed`): an
# equality on a column the source has no index for can scan its table, and a probe not asked or
# not answered only keeps its value unchecked, the empty result declined.
PROBE_BUDGET_S = 10.0
# `repair_hints`: the most source probes a turn spends looking for a missing value in other columns, inside the same
# `PROBE_BUDGET_S`. The budget is read between probes, so one probe can overrun it, as the others can.
ELSEWHERE_LIMIT = 6


@dataclass(frozen=True)
class Reach:
    """What a turn may look into for a missing value (`repair_hints`), built from the caller's grants, never from the
    snapshot alone: the columns it may be told about (`locatable_columns`, less every computed column), and what a
    probe statement is decided under before it runs (`visible`, `policy`, `views`, `target`), and the tables of the
    packet's cards, looked in after the statement's own."""

    locatable: tuple[tuple[str, str], ...]
    visible: dict[str, set[str]]
    policy: AccessPolicy
    views: ViewInventory
    target: str
    card_tables: tuple[str, ...]
    types: dict[str, dict[str, str]] | None = None  # each column's declared type, as `decide` takes it

# Cycled across candidates in multi-candidate mode: engineered disagreement, so the
# selector has something real to select over (uniform resampling measured 56% unanimous).
STRATEGIES = ("direct", "decompose", "skeleton")

# The least temperature sent to a candidate whose strategy's prompt an earlier candidate already
# sent, which only a mode set to more than len(STRATEGIES) candidates has (deep's fourth and fifth
# of five): at a writer temperature of 0 it would return that candidate's SQL again, and the
# agreement gate would count the copy. A candidate asked again (`short_vote = "reask"`) is sent it
# too, for the same reason. Every other candidate, every mode with one candidate, and the fallback
# to the single path are sent the writer's temperature as set. 0.7 is the server
# default that `writer_temperature`'s description names for Qwen2.5. Engine code, not a setting or
# a mode field, so no profile version hashes it, as none hashes `seed_offset`.
REPEAT_TEMPERATURE_FLOOR: float = 0.7

# What deep mode does about a vote with fewer candidates run than written. "decline" leaves it to `min_agreement`, which
# declines it, as the gate always has; "fallback" answers it from the single repairing path where the gate would decline
# it; "reask" first asks each candidate the model declined to write once more, with or without a gate, then votes.
# docs/settings.md, "Several candidates".
SHORT_VOTES = ("decline", "fallback", "reask")


@dataclass(frozen=True)
class ResultPreview:
    """A bounded slice of the executed result, for display -- never re-executed."""

    columns: list[str]
    rows: list[list[object]]
    row_count: int  # rows the query returned; a floor, not the total, when `capped`
    truncated: bool  # the preview shows fewer rows than the query returned
    capped: bool = False  # the query stopped at the guard's row limit and may have more (M118)


def result_preview(table, cap: int, capped: bool = False) -> ResultPreview:
    cols = [str(c) for c in table.column_names]
    raw = table.slice(0, cap).to_pylist()
    return ResultPreview(columns=cols, rows=[[r[c] for c in cols] for r in raw],
                         row_count=table.num_rows, truncated=table.num_rows > cap, capped=capped)


def cap_sentence(row_cap: int) -> str:
    """Said after the model, like the other disclosures: a cut result must not pass a step that
    could present 1,000 rows as the whole answer."""
    return (f"These results stop at the {row_cap:,}-row limit, so there may be more: counts and "
            "totals over them are not the whole.")


def response_sentence(sent: int) -> str:
    """Said after the model, as `cap_sentence` is: the answer is the first rows its source sent in one response, so the
    rows are not all of them."""
    return (f"These results stop at the {sent:,} rows Superset sends in one answer, so there may be more: counts and "
            "totals over them are not the whole.")


def _cut(approved, table) -> int | None:
    """The guard's limit, when the result filled it -- the one case where rows may be missing."""
    cap = getattr(approved, "row_cap", None)
    return cap if cap is not None and table.num_rows >= cap else None


def _narrowed_of(executed):
    """The access decision behind a multi-candidate deferral.

    Every candidate was governed by the same grants against the same objects, so the narrowing is
    a property of the request rather than of whichever candidate won -- and none of them won here,
    which is why this path exists. Taking the first EXECUTED candidate reports the decision that
    actually reached the source; `None` when nothing executed, because then nothing was decided
    against a real statement.
    """
    for approved, _table in executed:
        found = getattr(approved, "narrowed", None)
        if found is not None:
            return found
    return None


@dataclass
class AgentAnswer:
    answer: str
    trace: Trace | None = None
    deferred: bool = False
    # A deferral is a decision we made; a failure is something that happened to us. Collapsing
    # them let a source outage raise the deferral rate -- the one number the product claim rests
    # on -- and the eval harness graded it "safe: gave up on an answerable question" (M6).
    failed: bool = False
    reason_code: DeferralReason | None = None
    # On an answer the model provider failed, the writer's model or the judge's, which way it failed
    # (`ModelUnavailable.kind`): a server that stopped answering (`connect`, `status_503`) reads apart from one
    # question's refusal (`status_400`, `context_too_long`) without parsing the provider's words. None on every other
    # answer, a judge reply that could not be read included.
    model_error: str | None = None
    cached: bool = False
    agreement: float | None = None
    judge_engaged: bool | None = None  # multi-candidate only: did the judge get consulted?
    judge_override: bool | None = None  # ...and did it pick against the majority?
    # ...and did it ANSWER. `judge_engaged` says only that the clusters disagreed enough to ask,
    # and `LLMSelector` fails closed to the majority on an outage, an unreadable reply or a pick
    # outside the clusters -- so without this, a dead selector and a judge that studied the
    # clusters and agreed with the majority are the same two booleans on the wire and in the audit
    # record (M11). `None` = no judgement was attempted, which is not the same as one that held.
    # Non-None exactly when `judge_engaged` is True, and a selector speaking only the int protocol
    # is taken at its word rather than assumed broken.
    judge_fell_back: bool | None = None
    # ...and which way it broke, when it did. An outage, a model that cannot emit the format and
    # a pick naming a cluster that does not exist want three different responses, and the audit
    # record is where that is asked after the fact by someone who cannot re-run the request.
    #
    # `None` whenever there is no fallback to explain -- INCLUDING a successful judgement, which
    # is not a fallback and whose "ok" would make an operator's `IS NOT NULL` count every judged
    # answer as a failure. Otherwise a member of `FALLBACK_REASONS` **or `UNRECOGNISED_REASON`**,
    # which is deliberately not in that frozenset: enumerating the vocabulary from the set alone
    # misses the one value that means a selector this build has not been taught. `fallback_reason`
    # reads it off the pick `trust` has already narrowed, so nothing downstream carries a
    # third party's free text into the audit record's always tier. Deliberately NOT on the wire: a client acts
    # on whether the answer was judged, not on how the judge broke.
    judge_fallback_reason: str | None = None
    # Multi-candidate only: how many of N produced a TABLE. Not how many were attempted --
    # a candidate that deferred, or that ran and hit an ExecutionError, is dropped by _execute and
    # never counted. The looser "how many of N ran" left that ambiguous at the definition site.
    candidates_executed: int | None = None
    # Each candidate's fate, in the order written, where a mode writes several (None otherwise): "ran"; "failed"
    # (the source rejected it while it ran); "source_unavailable" or "cancelled" (which end the vote); or the
    # planner's decline as its code, with the refusing check's code after a colon where refusals ended it
    # ("unanswerable" is the model declining to write one, "invalid_query:explain_failed" the database's plan check).
    # Under `short_vote = "reask"` each candidate asked again follows, its fate after a "reask:" prefix, so a vote of N
    # may record up to 2N.
    candidate_fates: tuple[str, ...] | None = None
    # The rows were verified and stand, and the prose call that should have put them into a sentence failed. Not
    # `failed`: the answer is the rows. Flagged so a prose model that is down never reads as prose switched off.
    prose_failed: bool = False
    # What the mode actually spent. `instant` and `thinking` differ only in the corrector and
    # the retry ceiling, and both are invisible on a question that succeeds first time -- so the
    # control read as inert when it was working exactly as designed (M33). `attempts` counts the
    # OUTER loop, which repairs what the database rejected; `corrected` is the inner surgical
    # pass, which repairs what the decider rejected. Two different judges, two different numbers.
    # An empty result tried again (`empty_retries`) is one more round of the outer loop.
    attempts: int | None = None
    # What the access decision narrowed, carried on the ANSWER and not only via `trace`.
    #
    # The trace is built after execution -- it needs timing and result shape -- so a deferral or a
    # provider failure that happens AFTER the decision returns an answer with no trace at all. The
    # audit sink read that as "governance was never evaluated" and recorded it on queries that were
    # governed and had already run against the source. A false audit fact is worse than a missing
    # one, so the fact rides here from the moment the decider produces it.
    narrowed: list | None = None
    corrected: bool | None = None
    # How many ranges the decider moved to end before the day after a bare date (`Approved.day_bounds`).
    day_bounds_closed: int | None = None
    mode: str | None = None  # resolved mode name, stamped by the Runtime (the Agent IS a mode)
    # What produced this answer, stamped by the Runtime. The version pins the settings and the prompts, and the commit the
    # rest of the engine: card rendering and the decider are in neither alone.
    profile: str | None = None
    profile_version: str | None = None
    model: str | None = None
    engine_commit: str | None = None
    preview: ResultPreview | None = None  # None on every deferral path -- never fabricated
    # The authorization boundary this answer was computed under. A client echoes it back
    # with the turn; the engine replays a turn only to the same boundary (history.py).
    grant_fingerprint: str = ""
    # The verifier's read, kept on the PASS path as well as the defer path. Without the
    # passes there is no way to ask the only question that matters about a judge -- does it
    # score wrong answers below right ones -- so a threshold can only be tuned by running the
    # whole suite again. Measured once with these dropped: caught 4, killed 4, missed 37.
    verify_confidence: float | None = None
    # EVERY value here is mapped on the wire, by `verified_state` in `server/serialize.py` --
    # a new layer added below is not inert there, it ships as `unknown`. `judge_unavailable`
    # means the judge was configured and did not answer, so `verify_confidence` beside it is
    # None: there was no judgement, and no float says that. `None` on the LAYER is not "no
    # verifier" either -- a deferral or an execution failure also leaves it unset, because the
    # verifier never saw a table.
    verify_layer: str | None = None  # sanity | grounding | judge | judge_unavailable | pass
    # The metrics the answer was computed from, by their own definitions (`mnemiq.metrics`), each certified or
    # imported; empty when the writer wrote the SQL.
    metrics: tuple = ()
    # Why a question with a metric in context took the writer path: the step's, the check's or the decider's reason.
    metric_fallback: str | None = None
    # The version of the snapshot the request was answered from, stamped by the Runtime: what a later turn naming this
    # answer's metrics is vouched by (`agent.history.vouched_history`). None for a snapshot keyed before metrics joined
    # the version, whose key does not cover their definitions.
    snapshot_version: str | None = None
    # Every metric the answer's SQL may depend on, stamped by the Runtime: those it was computed from, those its prompt
    # showed and those its history named (a writer can copy any of them). A later turn carries these.
    metric_dependencies: tuple[str, ...] = ()


# What `Agent._execute` returns for a vote candidate it did not run because the turn's budget had passed (M531).
_OUT_OF_TIME = object()


@dataclass
class _Turn:
    """What a turn has started, which decides what it may still start once its budget is spent (M529, M531-M533).
    Its first writer call and its first statement sent to the source always go, whenever they come; a writer call or a
    statement after either goes only while time remains. A result taken from the cache sends nothing, and a repair (a
    planner's later attempt, or a correction) is never a first."""

    attempted: bool = False  # a writer call has started (a metric's query is no writer call: its statement is `sent`)
    sent: bool = False  # a statement has been sent to the source
    # What answers the turn should time stop everything after it: a metric's failed query or declined answer, or a
    # deferral every plan reaches before writing (no tables, an unreadable policy).
    fallback_answer: AgentAnswer | None = None
    fallback_is_metric: bool = False  # the kept answer is the metric's own outcome, not a planner's deferral
    kept_answered: bool = False  # the kept answer is the turn's

    def kept(self, **update) -> AgentAnswer:
        """The kept answer as the turn's own, with `update`."""
        self.kept_answered = True
        return replace(self.fallback_answer, **update) if update else self.fallback_answer

    def plan_first(self) -> bool:
        """Whether the plan about to start holds the turn's first writer call. Every later one is not."""
        first, self.attempted = not self.attempted, True
        return first

    def withheld(self, approved: Approved, deadline, repair: bool = False) -> bool:
        """Whether a statement the cache does not hold must not be sent: past the budget, unless it is the turn's
        first statement and no repair."""
        return bool(deadline.expired and (self.sent or repair or approved.from_repair))

    def send_check(self, approved: Approved, deadline, repair: bool = False) -> Callable[[], None]:
        """`run`'s `before_send`: read at the moment the statement would be sent, after any wait to be let in, and
        before each resend an adapter makes. Withheld, it raises `StatementWithheld` and nothing is sent; else the turn
        has now sent a statement."""
        def check() -> None:
            if self.withheld(approved, deadline, repair):
                raise StatementWithheld()
            self.sent = True

        # Whether it would be withheld, recording nothing: for a transport that reads it before a connection's wait.
        check.peek = lambda: self.withheld(approved, deadline, repair)
        return check


class _NothingStarted(Exception):
    """A fallback's plan stopped for time before it wrote anything: its caller settles the turn with what it holds,
    as when the budget runs out just before the fallback (M531, M532)."""


_RAN_OUT = ("Could not answer this question: the time allowed for the question ran out before any query it wrote "
            "returned a result.")

# Where a model failure after a run carries the access decision that run was made under, read by
# `Agent.answer`'s handler (`_carry_access`).
_ACCESS = "_mnemiq_narrowed"


def _carry_access(exc: BaseException, narrowed) -> None:
    """Put the access decision a run of this turn was made under on `exc`; a class the attribute
    cannot be set on is left as it is."""
    try:
        setattr(exc, _ACCESS, narrowed)
    except Exception:  # noqa: BLE001 -- the record is an aid to the audit, never the failure
        pass


def _fate_of(outcome) -> str:
    """A candidate the planner did not approve, as its fate: the decline's code, and the refusing check's after a
    colon where refusals ended it."""
    code = getattr(getattr(outcome, "code", None), "value", None) or "declined"
    refusal = getattr(outcome, "refusal", None)
    return f"{code}:{refusal}" if refusal else code


def _stamp(answer: AgentAnswer, verdict) -> AgentAnswer:
    """Carry the verifier's read onto an answer that PASSED it.

    A confidence recorded only when the verifier refuses is a sample of one tail. Ranking is
    the only property of a judge that matters -- does it score wrong answers below right ones
    -- and that is unanswerable without the scores it gave to the answers it let through.
    """
    if verdict is not None:
        answer.verify_confidence = verdict.confidence
        answer.verify_layer = verdict.layer
    return answer


def _shape(row_count: int, column_count: int) -> str:
    return "scalar" if row_count == 1 and column_count == 1 else "table"


class Agent:
    """Budgeted, self-terminating, hand-rolled.

    It ends in an answer, a deferral, or a forced answer -- there is no fourth branch where
    it spins.
    """

    def __init__(
        self,
        generator: Generator,
        synthesizer: Synthesizer,
        adapter,
        cache: Cache,
        budget: Budget | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,  # the server-side bound's value too (M152)
        candidates: int = 1,
        corrector=None,
        values=None,
        selector=None,
        min_agreement: float | None = None,
        verifier=None,
        preview_rows: int = 100,
        guard_undefined_terms: bool = False,
        guard_fanout: bool | None = False,
        max_question_chars: int = DEFAULT_MAX_QUESTION_CHARS,
        plan_attempts: int = 3,
        prose: bool = True,
        empty_retries: int = 0,
        retry_answered_empties: bool = False,
        repair_hints: bool = False,
        metric_step_on: bool = False,
        metric_step=None,
        short_vote: str = "decline",
    ) -> None:
        self.generator = generator
        self.plan_attempts = plan_attempts
        self.prose = prose
        self.empty_retries = empty_retries
        self.retry_answered_empties = retry_answered_empties
        if repair_hints and candidates > 1:
            # The vote path never repairs a candidate from a refusal, so the hints would run and change nothing,
            # and a benchmark arm setting them would score as "no effect". `modes_for` refuses it too; this covers
            # an agent built some other way (Codex's review).
            raise ValueError(f"an agent with {candidates} candidates never repairs one from a refusal, so "
                             "repair_hints would change nothing; leave it out")
        self.repair_hints = repair_hints
        self.metric_step_on = metric_step_on
        self.metric_step = metric_step  # a `mnemiq.metrics.step.MetricStep`
        if short_vote not in SHORT_VOTES:
            raise ValueError(f"short_vote is {short_vote!r}; it is one of {', '.join(SHORT_VOTES)}")
        if short_vote != "decline" and candidates <= 1:
            # As `modes_for` refuses it: with one candidate there is no vote to come up short, so a profile setting
            # it would score as "no effect".
            raise ValueError(f"an agent with {candidates} candidate has no vote, so short_vote {short_vote!r} would "
                             "change nothing; leave it out")
        self.short_vote = short_vote
        # Defaults to the shipped limit, not to none: a construction site that forgets it still declines what no
        # stage would read alike (M147).
        self.max_question_chars = max_question_chars
        self.guard_undefined_terms = guard_undefined_terms
        self.guard_fanout = guard_fanout
        self.synthesizer = synthesizer
        self.adapter = adapter
        self.cache = cache
        self.budget = budget or Budget()
        self.timeout_s = timeout_s
        self.candidates = candidates
        self.corrector = corrector
        self.values = values
        self.selector = selector
        self.min_agreement = min_agreement
        self.verifier = verifier
        self.preview_rows = preview_rows
        # The source's SQL dialect: the model writes it, `decide` parses it, the source runs
        # it. Product adapter is duckdb (transpile is a no-op); a SQLite source is SQLite
        # end-to-end -- no cross-dialect transpile gap (SQLGlot can't map DuckDB YEAR()/
        # EXTRACT to SQLite strftime). The generator is constructed with the same dialect.
        self.dialect = getattr(adapter, "dialect", "duckdb")

    def with_adapter(self, adapter) -> Agent:
        """This agent with its statements run through `adapter`, every other part shared: a copy, so a request that
        brings an adapter of its own never changes the agent another request is answered by. The model writes and
        `decide` parses in this agent's dialect, so an adapter that runs another is refused (`ValueError`)."""
        dialect = getattr(adapter, "dialect", "duckdb")
        if dialect != self.dialect:
            raise ValueError(f"this agent writes {self.dialect} SQL, and the adapter runs {dialect}")
        twin = copy.copy(self)
        twin.adapter = adapter
        return twin

    def with_values(self, values) -> Agent:
        """This agent grounding filter values in `values`, every other part shared: a copy, as `with_adapter` makes one,
        so the value index one request may read never becomes the one another request is answered with."""
        twin = copy.copy(self)
        twin.values = values
        return twin

    def _values_of(self, snapshot: Snapshot | None):
        """`self.values` held to `snapshot`'s value generation; itself when it already is, when it is no store reader (a
        request's `ShownValues`, `NoValueIndex`, none), or with no snapshot."""
        values = self.values
        if not isinstance(values, ValueIndex) or snapshot is None:
            return values
        if values.bound and values.generation == snapshot.value_index_digest:
            return values
        return values.at(snapshot.value_index_digest)

    def decline_if_too_long(self, question: str) -> AgentAnswer | None:
        """The decline for a question too long to read whole, or None. Every stage reads the question whole, so
        a longer one is declined, never cut (M147). Both doors call this before retrieval, which embeds the
        question; `answer` calls it again for a caller that skipped it."""
        if len(question) <= self.max_question_chars:
            return None
        return AgentAnswer(
            answer=(f"Your question is {len(question):,} characters long; the limit is "
                    f"{self.max_question_chars:,}. Shorten it, or ask an operator to raise "
                    "MNEMIQ_MAX_QUESTION_CHARS. It was not cut: a cut question is answered as a "
                    "different question."),
            deferred=True,
            reason_code=DeferralReason.QUESTION_TOO_LONG,
        )

    def answer(
        self,
        packet: ContextPacket,
        snapshot: Snapshot,
        grants: GrantSet,
        identity: IdentityContext,
        emit: Emit | None = None,
    ) -> AgentAnswer:
        # Answered with the value generation of the snapshot this request is answered from, not the one the agent was
        # built with: a replica swaps snapshots under a running agent, and each snapshot reads the values it was keyed
        # by (M392). A copy when it differs (`with_values`), so one request's reader never becomes another's. After the
        # length check, which a caller that skipped it is promised before anything is read: binding reads the store.
        if (declined := self.decline_if_too_long(packet.question)) is not None:
            return declined
        bound = self._values_of(snapshot)
        agent = self if bound is self.values else self.with_values(bound)
        return agent._answer(packet, snapshot, grants, identity, emit)

    def _answer(self, packet: ContextPacket, snapshot: Snapshot, grants: GrantSet, identity: IdentityContext,
                emit: Emit | None) -> AgentAnswer:
        deadline = self.budget.started()
        turn = _Turn()
        # A metric in the question's context answers it by its own definition, before the writer's single and voting
        # paths split; anything else goes on to them unchanged, and the answer says why (`metric_fallback`).
        fallback: str | None = None
        if self.metric_step_on and self.metric_step is not None and packet.metrics:
            if packet.history:
                # A follow-up reads its earlier turns ("and by week?"), which the step is not given: the writer, which
                # is, answers it.
                fallback = "follow_up"
            else:
                answered, fallback = self._metric_answer(packet, snapshot, grants, identity, deadline, emit, turn)
                if answered is not None:
                    return answered
        # A vote's candidates as they run: this turn's own, so a model failure that ends the vote reports how many had
        # run, and a one-candidate turn reports none. Held here, not on the exception, which a writer or client may
        # raise again in another turn (Codex's review).
        executed: list | None = None
        fates: list | None = None
        try:
            if self.candidates <= 1:
                try:
                    written = self._answer_single(packet, snapshot, grants, identity, deadline, emit, turn)
                except _NothingStarted:
                    # After a metric's query, whose failure or decline then answers, as one past the budget does;
                    # else the writer's path ran out of time, and says why it was taken.
                    return (turn.kept() if turn.fallback_answer is not None else None) or AgentAnswer(
                        answer=_RAN_OUT, failed=True, reason_code=DeferralReason.EXECUTION_FAILED,
                        metric_fallback=fallback)
            else:
                executed, fates = [], []
                written = self._answer_consistent(packet, snapshot, grants, identity, deadline, emit, executed, fates,
                                                  turn)
            # The metric fell back and the writer answered; not where the metric's own kept outcome is the answer.
            metric_answered = turn.kept_answered and turn.fallback_is_metric
            return replace(written, metric_fallback=fallback) if fallback is not None and not metric_answered \
                else written
        except ModelUnavailable as exc:
            ran = None if executed is None else len(executed)
            fated = None if fates is None else tuple(fates)
            # Symmetry with the source-outage path: something happened TO us, so it is a
            # stated failure the caller can act on, never a deferral and never a traceback
            # out of the transport. `failed` is what keeps it out of the deferral rate (M6).
            #
            # The provider's own words ride along. This message used to assert an outage
            # and drop the cause, so a misconfigured model name, a context-length refusal
            # and a dead endpoint were indistinguishable in a results file -- three very
            # different problems wearing one sentence. Diagnosing a 30-case failure took
            # twenty minutes for want of the string that was already in hand.
            detail = str(exc).strip()
            if isinstance(exc, PromptCut):
                # Not an outage, and "try again" would send the same prompt to the same window.
                return AgentAnswer(
                    answer=("Could not answer this question: the model server cut the prompt to fit "
                            "its context window, so the model never saw all of it. This is a "
                            f"configuration problem, not a judgement about your data. {detail}"),
                    failed=True,
                    reason_code=DeferralReason.MODEL_UNAVAILABLE,
                    model_error=exc.kind,
                    narrowed=getattr(exc, _ACCESS, None),
                    candidates_executed=ran, candidate_fates=fated, metric_fallback=fallback,
                )
            if isinstance(exc, ContextTooLong):
                # Refused rather than cut: the same configuration problem, told the same way.
                return AgentAnswer(
                    answer=("Could not answer this question: the model server refused the prompt "
                            "as longer than its context window. This is a configuration problem, "
                            "not a judgement about your data -- raise the server's window (vLLM: "
                            "--max-model-len) up to the model's own limit; past it, send less: "
                            "fewer tables a question (MNEMIQ_RETRIEVAL_K) when many fill the "
                            "prompt, or fewer in the source manifest's `tables` list. Where the "
                            "server reports no window, set MNEMIQ_LLM_CONTEXT_WINDOW so mnemiq can "
                            f"trim column descriptions to fit. {detail[:300]}"),
                    failed=True,
                    reason_code=DeferralReason.MODEL_UNAVAILABLE,
                    model_error=exc.kind,
                    narrowed=getattr(exc, _ACCESS, None),
                    candidates_executed=ran, candidate_fates=fated, metric_fallback=fallback,
                )
            return AgentAnswer(
                answer=(
                    "Could not answer this question: the model provider did not respond. "
                    "This is an outage, not a judgement about your data -- try again."
                    + (f" The provider said: {detail[:300]}" if detail else "")
                ),
                failed=True,
                reason_code=DeferralReason.MODEL_UNAVAILABLE,
                model_error=exc.kind,
                narrowed=getattr(exc, _ACCESS, None),
                candidates_executed=ran, candidate_fates=fated, metric_fallback=fallback,
            )

    def _answer_single(
        self,
        packet: ContextPacket,
        snapshot: Snapshot,
        grants: GrantSet,
        identity: IdentityContext,
        deadline,
        emit: Emit | None = None,
        turn: _Turn | None = None,
    ) -> AgentAnswer:
        # `turn`: what the turn has started, shared with a vote or a metric step before this path (`_Turn`).
        turn = turn if turn is not None else _Turn()
        #
        # `Feedback` carries its own provenance: whether the SOURCE wrote any of it. `plan_query`
        # needs that because the model is shown the feedback and its own words reach the caller,
        # so the two together form a path back out for whatever the source said.
        feedback: Feedback | None = None
        held: dict = {"spent_s": 0.0}  # what the source said about a filter value, asked once a turn
        # `repair_hints`: what this turn may look into for a missing value, built only when one is missing.
        reach_for = (lambda: self._reach(packet, snapshot, grants)) if self.repair_hints else None
        failure: ExecutionError | None = None
        out_of_time = False  # the budget ran out before a failed query could be repaired
        # An empty result tried again (`empty_retries`): each retry adds one try to the budget, so
        # `max_attempts` still counts what the database rejects. `standing` is the result before
        # the retry, kept to answer with if the retry produces nothing to answer with.
        empties_left = self.empty_retries
        standing: tuple | None = None
        # Each statement's result for the rest of the turn, so a retry that writes it again reads it
        # here rather than running it twice when the shared cache has evicted it (Codex's review).
        ran: dict[str, object] = {}
        tries, _attempt = self.budget.max_attempts, 0

        while _attempt < tries:
            _attempt += 1
            # Two nested repair loops, answering two different judges. plan_query repairs what the
            # *decider* rejects (a star, a bad column) -- never disable that by capping it to
            # one attempt. This outer loop repairs what the *database* rejects, which is a
            # thing no amount of static analysis could have known.
            try:
                with step(emit, Stage.PLAN, attempt=_attempt, of=tries):
                    outcome = plan_query(
                        packet,
                        snapshot,
                        grants,
                        self.generator,
                        adapter=self.adapter,
                        dialect=self.dialect,
                        target=self.dialect,
                        max_attempts=self.plan_attempts,
                        repair_hints=self.repair_hints,
                        feedback=feedback,
                        corrector=self.corrector,
                        values=self.values,
                        guard_undefined_terms=self.guard_undefined_terms,
                        guard_fanout=self.guard_fanout,
                        deadline=deadline,
                        first=turn.plan_first(),
                    )
            except ModelUnavailable as exc:
                # A retry's model call failed after a query of this turn ran: the access decision
                # that query ran under rides on the failure `answer` reports (Codex's review).
                if standing is not None:
                    _carry_access(exc, getattr(standing[0], "narrowed", None))
                raise
            if isinstance(outcome, Deferred) and outcome.out_of_time and standing is None and failure is None \
                    and outcome.refusal is None:
                raise _NothingStarted()  # nothing written on this path: its caller settles the turn
            if isinstance(outcome, Deferred) and outcome.out_of_time and (standing is not None or failure is not None):
                # A repair not written, or not decided, before the budget ran out (M533) ends as one written past it
                # and not run does (M529): what it was for stands.
                if standing is not None:
                    return self._settled(packet, identity, deadline, emit, _attempt, *standing)
                out_of_time = True
                break
            if isinstance(outcome, Deferred):
                # A source that could not be asked happened TO us, so it is a stated failure and
                # stays out of the deferral rate, like a model or a judge that did not answer (M6).
                outage = outcome.code is DeferralReason.SOURCE_UNAVAILABLE
                if standing is not None and outcome.code is DeferralReason.INVALID_QUERY:
                    # The retry wrote nothing the decider would run, so what it retried stands. Any
                    # other deferral says something about the question or what this identity may
                    # read -- an undefined term (M35, as deep's candidates read one), a table not
                    # granted, a writer that says the data cannot answer -- and stands over it
                    # (Codex's review).
                    return self._settled(packet, identity, deadline, emit, _attempt, *standing)
                # A query of this turn already ran when a retry defers, so the access decision it
                # ran under rides on the answer, as on any answer after a run (Codex's review).
                return AgentAnswer(answer=outcome.reason, deferred=not outage, failed=outage,
                                   reason_code=outcome.code,
                                   narrowed=getattr(standing[0], "narrowed", None) if standing else None)

            approved: Approved = outcome
            key = cache_key(approved.plan_sql, grants.fingerprint, packet.enrichment_version)

            hit = ran.get(key)
            if hit is None:
                stored = self.cache.get(key)
                hit = None if stored is None else from_ipc(stored)
            if hit is not None:
                table, cached, execute_ms = hit, True, 0.0
            else:
                late = False
                try:
                    with step(emit, Stage.EXECUTE):
                        # A repair whose writing ran past the budget is not run, for the same reason (M529). Read
                        # here, after the step's listener has heard it start, the last thing before the statement.
                        # So is a repair `plan_query` itself wrote or corrected (M533), and any statement after one
                        # the turn already sent (`_Turn`).
                        late = (_attempt > 1 and deadline.expired) or turn.withheld(approved, deadline)
                        if not late:
                            try:
                                result = run(self.adapter, approved.target_sql, timeout_s=self.timeout_s, answer=True,
                                             before_send=turn.send_check(approved, deadline, repair=_attempt > 1))
                            except StatementWithheld:
                                late = True  # let in only past the budget: withheld at the send
                except SourceUnavailableError as exc:
                    # Not the statement's failure, so not fed back: the model would rewrite a correct
                    # query because the network failed (M188). A failure, not a deferral (M6), as the
                    # proof seam reports the same fault before the run. Not run again either: a cancel
                    # or a statement timeout worded in another language, and an administrator's kill,
                    # read as outages too, and a second run would repeat what someone stopped (Codex's
                    # review of #179).
                    logger.warning("the source did not answer while a query ran: %s", exc.full_text)
                    return AgentAnswer(answer=exc.message, failed=True,
                                       reason_code=DeferralReason.SOURCE_UNAVAILABLE,
                                       narrowed=getattr(standing[0], "narrowed", None) if standing else None)
                except QueryCancelledError as exc:
                    # Someone stopped the statement, so the turn ends here: repaired, a model writing
                    # the same SQL again would run it a second time (Codex's second review of #179).
                    logger.warning("the source cancelled a query while it ran: %s", exc.full_text)
                    return AgentAnswer(answer=exc.message, failed=True,
                                       reason_code=DeferralReason.EXECUTION_FAILED,
                                       narrowed=getattr(standing[0], "narrowed", None) if standing else None)
                except ExecutionError as exc:
                    # The database is the one authority that cannot be wrong about itself: its
                    # complaint is the cheapest accuracy lever we have. Feed it back and retry.
                    # Every attempt, not just the last: `failure` is overwritten each time round,
                    # so an error that a later attempt repaired would otherwise be recorded nowhere.
                    logger.warning("execution attempt %d failed; the source said: %s",
                                   _attempt, exc.full_text)
                    if standing is not None:
                        # A retry of an empty result the database rejected: what it retried stands.
                        return self._settled(packet, identity, deadline, emit, _attempt, *standing)
                    failure = exc
                    # The source ran the policy's rewrite, so its words can quote the policy and the
                    # rows it removes: under a policy the model reads the error's class and nothing
                    # else (`policy_safe_detail`). The log above keeps the whole text.
                    detail = policy_safe_detail(exc.source_detail, asked=approved.asked_sql,
                                                executed=approved.target_sql, dialect=self.dialect)
                    shown = ExecutionError(exc.message, source_detail=detail)
                    feedback = Feedback(shown.repair_text, from_source=detail is not None)
                    if _attempt < tries and deadline.expired:
                        # Each attempt runs under the statement timeout, not the turn's remaining time, so a
                        # repair started now could run a whole timeout past the budget (M529): the failure stands.
                        # Only where a repair was still allowed: the last one failing is every attempt failing.
                        out_of_time = True
                        break
                    continue
                if late:
                    # What the repair was for stands: an empty result's retry leaves that result, a rejection its
                    # failure.
                    if standing is not None:
                        return self._settled(packet, identity, deadline, emit, _attempt, *standing)
                    if failure is None:
                        # Nothing on this path ran: a repair of the planner's, or a fallback's statement, was ready
                        # only once the budget had passed (M531-M533). What the turn already holds answers it: a
                        # metric's failure or decline before this path.
                        return (turn.kept() if turn.fallback_answer is not None else None) or AgentAnswer(
                            answer=("Could not answer this question: the time allowed for the question ran out before "
                                    "the query written for it could run."),
                            failed=True, reason_code=DeferralReason.EXECUTION_FAILED)
                    out_of_time = True
                    break
                self.cache.put(key, to_ipc(result.table))
                table, cached, execute_ms = result.table, False, result.elapsed_ms
            ran[key] = table

            with step(emit, Stage.VERIFY, **({"cached": True} if cached else {})):
                approved = self._confirmed(approved, table, snapshot, held, reach_for)
                retry = self._empty_retry(packet, approved, table) if empties_left else None
                if retry is None:
                    blocked, verdict = self._verified(packet, approved, table)
            if retry is not None and not deadline.expired:
                # Engine-written: the sentence a caller would be shown, of values the writer wrote.
                empties_left, tries = empties_left - 1, tries + 1
                standing = (approved, table, cached, execute_ms)
                feedback = Feedback(retry, from_source=False)
                continue
            if retry is not None:  # no time left to try again: read as it would be with no retry
                return self._settled(packet, identity, deadline, emit, _attempt, approved, table,
                                     cached, execute_ms)
            if blocked is not None:
                return blocked
            return _stamp(self._synthesize(
                packet, approved, identity, table, deadline, cached=cached,
                forced=False if cached else deadline.expired, execute_ms=execute_ms, emit=emit,
                attempts=_attempt,
            ), verdict)

        # NOT a deferral. We did not decline to answer -- the source refused to serve us, and
        # counting that as abstention is what let an outage look like the engine working (M6).
        #
        # Our half of the failure goes to the caller; the source's half does not. A rejection
        # in the database's own words is made of the caller's schema -- it names the table and
        # the column and often quotes the statement -- so an identity denied a table would
        # learn the table exists by being told why it could not read it -- the side-channel
        # disclosure SECURITY.md names, and it arrives through the ANSWER, which means
        # `/v1/ask` carried it as readily as the stream's error frame.
        #
        # Not by dropping the text, though: `message` is the sentence this engine wrote, and
        # it is often the useful one -- a timeout says to ask something cheaper. Only
        # `source_detail` is withheld, and each attempt logs its own as it happens, so the
        # log holds the whole retry rather than just whichever error came last.
        logger.warning(
            "every execution attempt failed; last source error: %s",
            failure.full_text if failure is not None else "(no attempt was made)",
        )
        return AgentAnswer(
            answer=(
                ("Could not answer this question: the database rejected the query, and the time allowed for the "
                 "question ran out before it could be repaired. " if out_of_time else
                 "Could not answer this question: the database rejected every attempt. ")
                + (failure.message if failure is not None else "No attempt was made.")
            ),
            failed=True,
            reason_code=DeferralReason.EXECUTION_FAILED,
        )

    def _metric_answer(self, packet: ContextPacket, snapshot: Snapshot, grants: GrantSet, identity: IdentityContext,
                       deadline, emit, turn: _Turn | None = None) -> tuple[AgentAnswer | None, str | None]:
        """The answer by a metric's own definition, or (None, why) and the question takes the writer path unchanged.

        The step picks metrics and slots; the request is checked against the offer; the SQL is built, then decided as
        the writer's would be (`decide_with_snapshot`). Nothing here is retried or repaired: the same request runs the
        same SQL, so a refusal the writer would repair, an execution error or a verifier's decline means the definition
        or the request is wrong, and the writer path answers instead. A refusal no rewrite fixes is the answer, as it
        is for the writer's SQL. An empty result is the answer too: an empty retry would change the SQL."""
        with step(emit, Stage.METRIC):
            offer = build_offer(packet, snapshot, grants, self.values if self.values is not None else NoValueIndex())
            if offer is None:
                return None, "no_offer"
            outcome = self.metric_step.propose(packet.question, offer)
            if outcome.request is None:
                return None, outcome.reason
            checked = check_request(outcome.request, offer)
            if isinstance(checked, Decline):
                return None, checked.reason
            try:
                sql = compile_request(checked, snapshot.columns, self.dialect)
            except UnsupportedDialect:
                return None, "dialect"
            except UnsupportedExpression:
                return None, "expression"
            except (ValueError, OverflowError, sqlglot.errors.SqlglotError) as exc:
                # A request or a definition the compiler cannot build (a date past the calendar, an expression the
                # source's dialect does not parse): the writer answers, never a crash.
                logger.warning("a metric request could not be compiled, so the writer answers: %s", type(exc).__name__)
                return None, "compile_error"
            verdict = decide_with_snapshot(sql, snapshot=snapshot, grants=grants, adapter=self.adapter,
                                           dialect=self.dialect, target=self.dialect, values=self.values,
                                           guard_fanout=self.guard_fanout)
        uses = tuple(MetricUse(id=m.metric.id, provenance=m.provenance) for m in checked.metrics)
        if isinstance(verdict, Deferred):
            return None, "governance"  # the writer path gives the same deferral, in its own words
        if isinstance(verdict, Refusal):
            deferred = deferral_of_refusal(verdict)
            if deferred is None:
                return None, f"refused:{verdict.code.value}"
            # The refusal is the answer; nothing was computed from the metric, so none is named.
            return AgentAnswer(answer=deferred.reason, deferred=True, reason_code=deferred.code), None
        approved: Approved = verdict
        try:
            with step(emit, Stage.EXECUTE):
                # The turn's first statement, sent whatever the time; a source that sends it again (a smaller re-ask,
                # a reconnect) does so only while time remains, the send recorded as it happens (`_Turn.send_check`).
                result = run(self.adapter, approved.target_sql, timeout_s=self.timeout_s, answer=True,
                             before_send=None if turn is None else turn.send_check(approved, deadline))
        except StatementWithheld:
            # Its resend withheld for time: kept, and handed off as a failed query is (M532).
            ran_out = AgentAnswer(answer=("Could not answer this question: the time allowed for the question ran out "
                                          "before the metric's query was answered."),
                                  failed=True, reason_code=DeferralReason.EXECUTION_FAILED, metrics=uses)
            if turn is None:
                return ran_out, None
            turn.fallback_answer, turn.fallback_is_metric = ran_out, True
            return None, "out_of_time"
        except SourceUnavailableError as exc:
            logger.warning("the source did not answer while a metric's query ran: %s", exc.full_text)
            return AgentAnswer(answer=exc.message, failed=True, reason_code=DeferralReason.SOURCE_UNAVAILABLE,
                               metrics=uses), None
        except QueryCancelledError as exc:
            logger.warning("the source cancelled a metric's query while it ran: %s", exc.full_text)
            return AgentAnswer(answer=exc.message, failed=True, reason_code=DeferralReason.EXECUTION_FAILED,
                               metrics=uses), None
        except ExecutionError as exc:
            # The metric's failure, told as the writer path tells one it ran out of time for: the answer past the budget,
            # where the writer's first attempt would run under a fresh statement timeout (M532), and should time stop
            # the writer before it writes.
            ran_out = AgentAnswer(
                answer=("Could not answer this question: the metric's query failed, and the time allowed for the "
                        f"question ran out before it could be answered another way. {exc.message}"),
                failed=True, reason_code=DeferralReason.EXECUTION_FAILED, metrics=uses)
            if turn is None:
                return ran_out, None  # no turn to keep it for the writer
            # Kept, and the writer still asked: no writer request has gone, so its first does whatever the time, and
            # a statement it writes waits on the deadline, a cached one answering (M532).
            turn.fallback_answer, turn.fallback_is_metric = ran_out, True
            logger.warning("a metric's query failed, so the writer answers; the source said: %s", exc.full_text)
            return None, "execution_error"
        table = result.table
        with step(emit, Stage.VERIFY):
            approved = self._confirmed(approved, table, snapshot, {"spent_s": 0.0})
            blocked, check = self._verified(packet, approved, table)
        if blocked is not None:
            # The verifier's decline, naming the metric whose result it read: the answer past the budget, where the
            # writer's first attempt would run a statement past it (M532), and should time stop the writer.
            declined = replace(blocked, metrics=uses)
            if turn is None:
                return declined, None
            turn.fallback_answer, turn.fallback_is_metric = declined, True  # kept; the writer still asked
            return None, "verify_declined"
        answered = _stamp(self._synthesize(
            packet, approved, identity, table, deadline, cached=False, forced=deadline.expired,
            execute_ms=result.elapsed_ms, emit=emit, attempts=1,
        ), check)
        return replace(answered, metrics=uses), None

    def _empty_retry(self, packet: ContextPacket, approved: Approved, table) -> str | None:
        """What the writer is told when this result is an empty one this mode tries again, else
        None. Empty is what the sanity layer decides on the grounding (`grounding_decides`): no
        rows, or one NULL row from aggregates over nothing. One the layer would decline is tried
        again, the writer given its sentence; one it would answer, every value checked, only under
        `retry_answered_empties`. Read from the grounding whether or not the layer runs, so a
        profile's retry means the same in every mode."""
        if not grounding_decides(table):
            return None
        ran = ("The query ran and returned no rows" if table.num_rows == 0
               else "The query ran and returned only an empty value")
        again = "If that is the true answer, write the same query again; otherwise "
        declined = sanity_check(packet.question, table, getattr(approved, "value_grounding", None))
        if declined is not None:
            return (f"{ran}. {declined.reason} {again}correct the values the filters use, the "
                    "columns they are on, or the joins.")
        if self.retry_answered_empties:
            return (f"{ran}, though every value it filters on was found in its column. {again}"
                    "check the joins and which column each filter is on.")
        return None

    def _settled(self, packet: ContextPacket, identity: IdentityContext, deadline, emit,
                 attempts: int, approved: Approved, table, cached: bool,
                 execute_ms: float) -> AgentAnswer:
        """The answer for a result kept while an empty retry was tried, once the retry produced
        nothing to answer with: read and answered or declined as it would have been with no retry."""
        with step(emit, Stage.VERIFY, **({"cached": True} if cached else {})):
            blocked, verdict = self._verified(packet, approved, table)
        if blocked is not None:
            return blocked
        return _stamp(self._synthesize(
            packet, approved, identity, table, deadline, cached=cached,
            forced=False if cached else deadline.expired, execute_ms=execute_ms, emit=emit,
            attempts=attempts,
        ), verdict)

    def _execute(self, approved: Approved, grants: GrantSet, packet: ContextPacket, turn: _Turn | None = None,
                 deadline=None):
        """Cache-or-run one plan; None on execution error (this candidate just drops out). A
        source that did not answer, or a statement someone cancelled, raises its own error
        (`SourceUnavailableError`, `QueryCancelledError`), which ends the turn rather than this
        candidate alone (M188). `_OUT_OF_TIME`, and nothing run, where the turn withholds it (`_Turn.withheld`),
        read just before the statement: a cached table costs the source nothing and is taken whatever the time."""
        key = cache_key(approved.plan_sql, grants.fingerprint, packet.enrichment_version)
        hit = self.cache.get(key)
        if hit is not None:
            return from_ipc(hit)
        if turn is not None and turn.withheld(approved, deadline):
            return _OUT_OF_TIME  # past already: not even waited for
        try:
            result = run(self.adapter, approved.target_sql, timeout_s=self.timeout_s, answer=True,
                         before_send=None if turn is None else turn.send_check(approved, deadline))
        except StatementWithheld:
            return _OUT_OF_TIME  # let in only past the budget
        except (SourceUnavailableError, QueryCancelledError):
            raise
        except ExecutionError as exc:
            # This candidate drops out of the vote. Logged for the same reason the single-answer
            # path logs: when three of five candidates are rejected by the source and two
            # succeed, the answer reports `candidates_executed=2` and the three rejections are
            # otherwise recorded nowhere -- a source half-refusing looks like a narrower vote.
            logger.warning("a candidate's execution failed; the source said: %s", exc.full_text)
            return None
        self.cache.put(key, to_ipc(result.table))
        return result.table

    def _candidate(self, packet: ContextPacket, snapshot: Snapshot, grants: GrantSet, emit: Emit | None, *,
                   index: int, strategy: str, seed: int, floor: float | None, held: dict, executed: list,
                   fates: list, deadline, turn: _Turn, prefix: str = "") -> AgentAnswer | Deferred | None:
        """One candidate of the vote: written with `strategy` at seed offset `seed` and temperature floor `floor`,
        decided, and run. Its fate goes on `fates` after `prefix`, and it and its table on `executed` when it ran.
        Returns the turn's
        end when the source did not answer or cancelled the statement, the candidate's deferral when it found an
        undefined term, and None otherwise."""
        with (step(emit, Stage.CANDIDATE, index=index, of=self.candidates), seed_offset(seed),
              temperature_floor(floor)):
            outcome = plan_query(
                packet,
                snapshot,
                grants,
                StrategyGenerator(self.generator, strategy),
                adapter=self.adapter,
                dialect=self.dialect,
                target=self.dialect,
                max_attempts=1,
                corrector=self.corrector,
                values=self.values,
                guard_undefined_terms=self.guard_undefined_terms,
                guard_fanout=self.guard_fanout,
                deadline=deadline,
                first=turn.plan_first(),
            )
            if getattr(outcome, "out_of_time", False):
                fates.append(prefix + "out_of_time")
                return None
            if getattr(outcome, "code", None) is DeferralReason.SOURCE_UNAVAILABLE:
                fates.append(prefix + "source_unavailable")
                # The source did not answer this candidate's proof, so it would not answer the
                # next one's either: stop here, before another model call and before the
                # single path's fallback, which would ask the same source again (Codex's
                # review of #159). A failure, not a deferral (M6), and the turn fails even
                # when earlier candidates ran: a reduced set is never an answer here -- under
                # `min_agreement` it is DISAGREEMENT by rule, which would count the outage as
                # a deferral after all.
                return AgentAnswer(answer=outcome.reason, failed=True,
                                   reason_code=outcome.code,
                                   candidates_executed=len(executed), candidate_fates=tuple(fates),
                                   narrowed=_narrowed_of(executed))
            if not isinstance(outcome, Approved):
                if getattr(outcome, "preflight", False) and turn.fallback_answer is None:
                    # Every plan of the turn reaches it before writing: what answers should time stop the vote (M531).
                    outage = outcome.code is DeferralReason.SOURCE_UNAVAILABLE
                    turn.fallback_answer = AgentAnswer(answer=outcome.reason, deferred=not outage, failed=outage,
                                                       reason_code=outcome.code)
                # M35: an UNDEFINED_TERM deferral is a finding about the QUESTION, not a
                # failed attempt by this candidate, so it must not be dropped and outvoted.
                #
                # The asymmetry is the point. A candidate declaring "lifetime value" is
                # evidence the question names an undefined term; the others NOT declaring it
                # is not evidence against -- they simply did not say. Letting three silent
                # candidates outvote two that spoke would restore the exact failure the guard
                # exists for, and deep mode is where it would land, because deep mode is what
                # a caller reaches for on the hard questions.
                fates.append(prefix + _fate_of(outcome))
                return outcome if getattr(outcome, "code", None) == DeferralReason.UNDEFINED_TERM else None
            # The turn's first statement always runs; a later one, or a correction, only while time remains (M531,
            # M533): read just before it would be sent (`_Turn`).
            try:
                table = self._execute(outcome, grants, packet, turn=turn, deadline=deadline)
            except SourceUnavailableError as exc:
                # The run-time half of the stop above (M188): the source did not answer this
                # candidate's run, so it would not answer the next candidate's, and dropping it
                # would ask every later candidate and then the single path.
                logger.warning("the source did not answer while a query ran: %s", exc.full_text)
                fates.append(prefix + "source_unavailable")
                return AgentAnswer(answer=exc.message, failed=True,
                                   reason_code=DeferralReason.SOURCE_UNAVAILABLE,
                                   candidates_executed=len(executed), candidate_fates=tuple(fates),
                                   narrowed=_narrowed_of(executed))
            except QueryCancelledError as exc:
                # A later candidate, or the single path's fallback, could write the stopped
                # statement again: the turn ends on the cancel, as the single path does.
                logger.warning("the source cancelled a query while it ran: %s", exc.full_text)
                fates.append(prefix + "cancelled")
                return AgentAnswer(answer=exc.message, failed=True,
                                   reason_code=DeferralReason.EXECUTION_FAILED,
                                   candidates_executed=len(executed), candidate_fates=tuple(fates),
                                   narrowed=_narrowed_of(executed))
        if table is _OUT_OF_TIME:
            fates.append(prefix + "out_of_time")
            return None
        fates.append(prefix + ("ran" if table is not None else "failed"))
        if table is not None:
            executed.append((self._confirmed(outcome, table, snapshot, held), table))
        return None

    def _answer_consistent(
        self,
        packet: ContextPacket,
        snapshot: Snapshot,
        grants: GrantSet,
        identity: IdentityContext,
        deadline,
        emit: Emit | None,
        executed: list,
        fates: list,
        turn: _Turn | None = None,
    ) -> AgentAnswer:
        """The vote. Its candidates run into `executed` and each one's fate into `fates`, the turn's own lists,
        which `answer` reads if a model failure ends the vote; both are only ever appended to here. `turn`: what
        the turn has started (`_Turn`), shared with the fallbacks."""
        turn = turn if turn is not None else _Turn()
        # Generate N candidates across engineered strategies and let execution vote. Each is
        # decided independently; a refusal or deferral just drops that candidate -- EXCEPT an
        # undefined-term deferral, which is a finding about the question rather than about the
        # candidate, and is carried out below rather than outvoted.
        held: dict = {"spent_s": 0.0}  # what the source said about a filter value, asked once a turn
        undefined: Deferred | None = None
        for i in range(self.candidates):
            if i and deadline.expired:
                # Each candidate runs under the statement timeout, so one started now could run a whole timeout past
                # the budget (M531): the vote settles on the fates recorded so far.
                break
            # A candidate that repeats an earlier one's strategy -- from the fourth on, in any mode
            # set to more candidates than STRATEGIES holds, as deep's five are -- must not also
            # repeat its sample: seed_offset sends it its own seed (M124), and
            # temperature_floor at least REPEAT_TEMPERATURE_FLOOR, since at temperature 0 a seed
            # changes nothing. Every other candidate is sent the writer's temperature as set.
            floor = REPEAT_TEMPERATURE_FLOOR if i >= len(STRATEGIES) else None
            ended = self._candidate(packet, snapshot, grants, emit, index=i + 1, strategy=STRATEGIES[i % len(STRATEGIES)],
                                    seed=i, floor=floor, held=held, executed=executed, fates=fates,
                                    deadline=deadline, turn=turn)
            if isinstance(ended, AgentAnswer):
                return ended
            if ended is not None:
                undefined = ended

        if undefined is None and self.short_vote == "reask":
            # Each candidate the model declined to write is asked once more, after the first pass and before
            # anything that reads it: its own strategy, a seed past every first-pass candidate's (N + k), and at
            # least the repeat floor, since at temperature 0 the same prompt declines again. A candidate a check
            # refused or the source failed is not asked again. A re-ask meets the source, a cancel or an undefined
            # term as a first-pass candidate does, and none is asked once the turn's budget has run out. Not after
            # an undefined term in the first pass: that finding settles the question.
            declined = [i for i, fate in enumerate(fates) if fate == DeferralReason.UNANSWERABLE.value]
            for k, i in enumerate(declined):
                if deadline.expired:
                    break
                ended = self._candidate(packet, snapshot, grants, emit, index=i + 1,
                                        strategy=STRATEGIES[i % len(STRATEGIES)], seed=self.candidates + k,
                                        floor=REPEAT_TEMPERATURE_FLOOR, held=held, executed=executed, fates=fates,
                                        deadline=deadline, turn=turn, prefix="reask:")
                if isinstance(ended, AgentAnswer):
                    return ended
                if ended is not None:
                    undefined = ended

        if undefined is not None:
            # Before the vote and before the fallback: one candidate that could not ground a term
            # settles the question, however many produced runnable SQL from a guessed meaning.
            # `candidates_executed` like the DISAGREEMENT deferral below, and it means what that
            # field means -- how many produced a table, so on the M35 shape it reports 3 of 5 and
            # not 5. Without it the workbench drops the candidate chip and the harness records
            # nothing for a deep-mode turn that spent the full budget.
            return AgentAnswer(answer=undefined.reason, deferred=True,
                               reason_code=undefined.code,
                               candidates_executed=len(executed), candidate_fates=tuple(fates),
                               narrowed=_narrowed_of(executed))

        if not executed:
            if not deadline.expired:
                # no candidate ran -> fall back to the single repairing path (today's floor). Its answer says none
                # ran, where the single path alone says nothing: a reader of the vote (a sweep row, the audit record,
                # the answer on the wire) must tell this, the least settled vote, from a mode that never voted.
                try:
                    return replace(self._answer_single(packet, snapshot, grants, identity, deadline, emit, turn),
                                   candidates_executed=0, candidate_fates=tuple(fates))
                except _NothingStarted:
                    pass  # stopped for time before it wrote: settled below, as past the budget
            # The single path's first attempt always runs, under the statement timeout: past the budget it is not
            # entered (M531), and the turn ends with what it holds, or for want of time, its fates kept.
            if turn.fallback_answer is not None:
                return turn.kept(candidates_executed=0, candidate_fates=tuple(fates))
            return AgentAnswer(answer=_RAN_OUT, failed=True, reason_code=DeferralReason.EXECUTION_FAILED,
                               candidates_executed=0, candidate_fates=tuple(fates))

        if (self.short_vote == "fallback" and self.min_agreement is not None and len(executed) < self.candidates
                and not deadline.expired):
            # The gate below declines a vote some candidates did not run in; under `fallback` the single repairing
            # path answers it instead, as it does when none ran. A vote every candidate ran in, however it splits, is
            # still the gate's. Without a gate the vote answers a short vote already, and this changes nothing. Not
            # past the budget, where the single path's first attempt would run a timeout past it (M531): the gate
            # settles what ran.
            try:
                return replace(self._answer_single(packet, snapshot, grants, identity, deadline, emit, turn),
                               candidates_executed=len(executed), candidate_fates=tuple(fates))
            except _NothingStarted:
                pass  # stopped for time before it wrote: the gate settles what ran, as past the budget

        groups = cluster([table for _, table in executed])
        views = [
            ClusterView(
                # As asked, not the policy's rewrite: the selector is a model call (M156).
                sql=executed[group[0]][0].model_sql(),
                preview=render_result(executed[group[0]][1], max_rows=5),
                size=len(group),
            )
            for group in groups
        ]
        majority = majority_index(views)

        if self.min_agreement is not None:
            # Selective answering: fragmentation is a confidence verdict on the QUESTION,
            # judged before any pick. A reduced set never passes -- unanimity among
            # survivors is survival bias, not agreement (Plan 12: 4/4, 3/3 -> 11%, 0%).
            largest = views[majority].size
            if len(executed) < self.candidates or largest / len(executed) < self.min_agreement:
                return AgentAnswer(
                    answer=(
                        "The candidates disagreed too much to answer confidently "
                        f"(best agreement {largest} of {self.candidates})."
                    ),
                    deferred=True,
                    reason_code=DeferralReason.DISAGREEMENT,
                    agreement=largest / len(executed),
                    candidates_executed=len(executed), candidate_fates=tuple(fates),
                    narrowed=_narrowed_of(executed),
                )

        judge_engaged = judge_override = judge_fell_back = judge_fallback_reason = None
        if self.selector is not None:
            judge_engaged = not auto_accepted(views)
            if not judge_engaged:
                chosen = majority
            else:
                # `read` when the selector offers it, because the fact must come back WITH the
                # pick -- the fallback returns the majority index, which is also what a judgement
                # agreeing with the majority returns. A selector speaking only `select` (any
                # stub, `FakeSelector`, `MajoritySelector`) is taken at its word, the same rule
                # the verifier applies to a judge without `read`: absence of the richer protocol
                # is not evidence of a failure.
                reader = getattr(self.selector, "read", None)
                if reader is not None:
                    got = trust(reader(packet.question, views), views)
                else:
                    # Taken at its word about whether it JUDGED -- absence of `read` is not
                    # evidence of a failure -- and not taken at its word that the word is an
                    # index. Same narrowing, because it is the same untrusted object.
                    got = trust(SelectorRead(self.selector.select(packet.question, views),
                                             fell_back=False), views)
                chosen, judge_fell_back = got.choice, got.fell_back
                judge_fallback_reason = fallback_reason(got)
            judge_override = chosen != majority
        else:
            chosen = majority  # no selector wired: Plan 12's vote, byte-for-byte

        winner = groups[chosen]
        approved, table = self._representative(packet, [executed[i] for i in winner])
        agreement = len(winner) / len(executed)

        with step(emit, Stage.VERIFY):
            blocked, verdict = self._verified(packet, approved, table)
        if blocked is not None:
            # The vote's decline, so it carries the vote, as the answer below does: without it a reader of the
            # vote (a sweep row, the audit record, the answer on the wire) sees a question never voted on.
            return replace(blocked, agreement=agreement, judge_engaged=judge_engaged,
                           judge_override=judge_override, judge_fell_back=judge_fell_back,
                           judge_fallback_reason=judge_fallback_reason, candidates_executed=len(executed),
                           candidate_fates=tuple(fates))

        base = _stamp(self._synthesize(
            packet, approved, identity, table, deadline, cached=False,
            forced=deadline.expired, emit=emit,
        ), verdict)
        caution = "" if agreement >= 0.5 else " -- treat with caution"
        note = f" (confidence: {len(winner)}/{len(executed)} candidates agreed{caution}.)"
        return AgentAnswer(
            answer=base.answer + note,
            trace=base.trace,
            deferred=False,
            cached=False,
            agreement=agreement,
            judge_engaged=judge_engaged,
            judge_override=judge_override,
            judge_fell_back=judge_fell_back,
            judge_fallback_reason=judge_fallback_reason,
            candidates_executed=len(executed),
            candidate_fates=tuple(fates),
            preview=base.preview,
            # Carried from `base`: this branch rebuilds the answer to append the agreement
            # note, and a field added to AgentAnswer is silently dropped here unless copied.
            verify_confidence=base.verify_confidence,
            verify_layer=base.verify_layer,
            day_bounds_closed=base.day_bounds_closed,
            prose_failed=base.prose_failed,
        )

    def _representative(self, packet: ContextPacket, members: list):
        """The cluster member whose plan stands for it. The results agree, so for most clusters any
        member does and the first is kept, as before. An empty cluster is the exception (M146):
        empty results with the same columns cluster together, so one candidate may rest on a
        misspelled value and another on grounded ones, and which came first decided the answer.
        The first member the sanity layer would pass stands for it; where none would, the first,
        which the verifier then declines. Without a sanity layer, the first."""
        if self.verifier is None or not getattr(self.verifier, "sanity", False):
            return members[0]
        for approved, table in members:
            if sanity_check(packet.question, table, getattr(approved, "value_grounding", None)) is None:
                return approved, table
        return members[0]

    def _confirmed(self, approved: Approved, table, snapshot: Snapshot, held: dict, reach_for=None) -> Approved:
        """`approved` with each filter value the value index could not check asked of the source,
        where the sanity layer decides on the grounding: an empty result, or one NULL row from
        aggregates over nothing. Found is grounded and missing is absent; unanswered stays unchecked
        (`confirm_by_source`). Only a not_indexed value is ever asked, never one on a masked column
        or a row-filtered table, whose existence those withhold. `held` keeps the answers for the
        turn, so the candidates of a vote ask the source once between them, and the time spent,
        so the turn's probes stop at `PROBE_BUDGET_S`."""
        grounding = getattr(approved, "value_grounding", None)
        if (grounding is None or not getattr(self.verifier, "sanity", False)
                or not any(v.placed for v in grounding.values) or not grounding_decides(table)):
            return approved
        physical = {b.object_id: b.source_object for b in snapshot.source_bindings}
        def holds(table_name: str, column: str, text: str) -> bool | None:
            key = (table_name, column, text)
            if key not in held:
                left = PROBE_BUDGET_S - held["spent_s"]
                if left <= 0:
                    return None  # not kept: a later turn may ask it
                started = time.monotonic()
                held[key] = source_holds(self.adapter, self.dialect, physical,
                                         min(self.timeout_s, left))(*key)
                held["spent_s"] += time.monotonic() - started
                # The column and the verdict, never the value: a log is no place for the data.
                logger.info("asked the source whether %s.%s holds a filter value: %s", table_name,
                            column, {True: "found", False: "missing", None: "no answer"}[held[key]])
            return held[key]
        confirmed = confirm_by_source(grounding, holds)
        if reach_for is not None and any(v.outcome == ABSENT and v.why == "probed" for v in confirmed.values):
            # Optional, so a fault anywhere in it (building what the turn may look into, the index, deciding a probe)
            # leaves the decline as it would be with the setting off, never a failed turn (Codex's review). The kind
            # of fault only: a source's or a store's words can quote the value.
            try:
                confirmed = self._located(confirmed, approved, reach_for, holds, held)
            except Exception as exc:  # noqa: BLE001
                logger.info("looking for a missing value in other columns failed (%s); the decline stands as it is",
                            type(exc).__name__)
        return replace(approved, value_grounding=confirmed)

    def _reach(self, packet: ContextPacket, snapshot: Snapshot, grants: GrantSet) -> Reach | None:
        """This turn's `Reach`: a column that runs code on read is never probed (`without_computed`, which leaves
        nothing to look in when the source cannot say which those are, never reading that as "none")."""
        # A catalogue that cannot say which columns are computed leaves nothing to look in (`without_computed`).
        visible, policy, views = visible_schema(snapshot, grants), build_access_policy(snapshot, grants), \
            inventory_for(snapshot)
        return Reach(
            locatable=without_computed(locatable_columns(snapshot, visible, policy, views), self.adapter, snapshot),
            visible=visible, policy=policy, views=views, target=self.dialect,
            card_tables=tuple(dict.fromkeys(card.object_id for card in packet.cards)), types=column_types(snapshot))

    def _located(self, grounding, approved: Approved, reach_for, holds, held: dict):
        """`grounding` with each value the source ruled out of its column looked for in the other columns this turn may
        look into (`locate_elsewhere`): the statement's own tables first, then the cards'. A probe statement runs only
        when the decider, with no source, approves it unchanged under the caller's own schema, policy and views, so a
        gap in the allow-list fails closed (the plan's ruling 10); computed columns rest on the allow-list alone."""
        if "reach" not in held:
            held["reach"] = reach_for()
        reach: Reach | None = held["reach"]
        if reach is None:
            return grounding
        by_table: dict[str, list[tuple[str, str]]] = {}
        for pair in reach.locatable:
            by_table.setdefault(pair[0].lower(), []).append(pair)
        order = dict.fromkeys(t.lower() for t in [*(getattr(approved, "tables", None) or []), *reach.card_tables])
        candidates = [pair for table in order for pair in by_table.get(table, [])]

        def in_index(table: str, column: str, text: str) -> bool | None:
            if self.values is not None and self.values.has(table, column):
                return self.values.contains(table, column, text)
            return None

        def locate(table: str, column: str, text: str) -> bool | None:
            verdict = decide(probe_sql(table, column, text, self.dialect), reach.visible, dialect=self.dialect,
                             target=reach.target, policy=reach.policy, views=reach.views, types=reach.types)
            if not isinstance(verdict, Approved) or verdict.narrowed != []:
                return None
            held["located"] = held.get("located", 0) + 1
            return holds(table, column, text)

        return locate_elsewhere(grounding, candidates, locate, in_index,
                                max(0, ELSEWHERE_LIMIT - held.get("located", 0)))

    def _verified(self, packet: ContextPacket, approved: Approved, table):
        """The verifier's read, or None when none is wired. Returns (deferral, verdict).

        The correctness gate: the decider guards validity, the verifier guards
        likely-correctness, and both end in the same defer-don't-guess path. The verdict comes
        back even when it passes, because a confidence recorded only on refusals cannot answer
        whether the judge ranks wrong answers below right ones.
        """
        if self.verifier is None:
            return None, None
        verdict = self.verifier.verify(packet, approved, table)
        if verdict.defer:
            # `failed`, not `deferred`, when the check did not HAPPEN. Same call as the
            # `ModelUnavailable` branch above and for the same reason: something happened TO us,
            # so it is a stated failure and must stay out of the deferral rate (M6). A judge
            # outage stopping the answer and the judge scoring it low both arrive here, and
            # grading them alike would put an infrastructure blip in the column that measures
            # whether the engine abstains well.
            return AgentAnswer(answer=verdict.reason,
                               deferred=not verdict.failed, failed=verdict.failed,
                               reason_code=verdict.code,
                               # The judge's model failing, as the writer's does in `answer`.
                               model_error=verdict.model_error if verdict.failed else None,
                               verify_confidence=verdict.confidence,
                               verify_layer=verdict.layer,
                               # The query RAN before the verifier saw it, so the decision is a
                               # fact about this attempt whatever the verifier then decided.
                               narrowed=getattr(approved, "narrowed", None)), verdict
        return None, verdict

    def _synthesize(
        self,
        packet: ContextPacket,
        approved: Approved,
        identity: IdentityContext,
        table,
        deadline,
        cached: bool,
        forced: bool,
        execute_ms: float = 0.0,
        emit: Emit | None = None,
        attempts: int | None = None,
    ) -> AgentAnswer:
        cut = _cut(approved, table)
        sent = sent_of(table)  # the first rows of an answer its source cut to fit one response (`execute_answer`)
        trace = build_trace(
            question=packet.question,
            approved=approved,
            identity=identity,
            enrichment_version=packet.enrichment_version,
            # `total_ms` is set after the prose; `rows_ms` is when the verified rows were ready to show.
            timing={"execute_ms": execute_ms, "rows_ms": deadline.elapsed_ms},
            result_shape=_shape(table.num_rows, table.num_columns),
            definitions=packet.definitions,
        )
        # Appended HERE, once, rather than rendered by each surface. The four surfaces were fixed
        # one at a time before -- the comment in `cli.py` records the commit messages saying "the
        # two surfaces", then three -- and a disclosure that four places must remember to print is
        # a disclosure that will be missing from one of them. Every surface prints `answer`.
        #
        # After the synthesizer and never through it: a governed fact must not pass a stochastic
        # step that can soften it, drop it, or attach it to the wrong object.
        # Both disclosures appended in one place, so a third cannot be added and forgotten.
        # The lineage one is silent on a source-level `unknown`: that is a standing property of
        # the database, said once at boot, not on every answer it will ever give.
        notes = [note for note in (
            # First: what the answer is a "none" of (M146). Whatever the verifier did with it, an
            # empty result that is answered says so in the engine's words, not only the model's.
            answered_note(table, getattr(approved, "value_grounding", None)),
            disclosure_sentence(trace.narrowed),
            lineage_disclosure_sentence(trace.lineage_completeness,
                                        list(trace.lineage_unresolved),
                                        list(trace.lineage_reasons)),
            response_sentence(sent) if sent is not None else cap_sentence(cut) if cut is not None else "",
        ) if note]
        preview = result_preview(table, self.preview_rows, capped=cut is not None or sent is not None)
        # Verified, so nothing after this point withdraws the rows: the prose, the trace's total and the notes follow,
        # and none of them declines. Sent with the notes, so a reader of the table alone still reads what was withheld
        # or cut, and with the preview and trace the final answer is built from, so the two cannot differ.
        result_ready(emit, trace=trace, preview=preview, notes=notes)
        rows_line = f"Returned {table.num_rows} row{'' if table.num_rows == 1 else 's'}."
        prose_failed = False
        if self.prose:
            try:
                with step(emit, Stage.SYNTHESIZE, forced=forced):
                    # As asked, not the policy's rewrite (M156): the synthesizer is a model call, and the
                    # policy's predicate is not the caller's to read in the prose either.
                    answer = self.synthesizer.answer(
                        packet.question, approved.model_sql(), render_result(table, cut_at=cut), forced=forced,
                        row_count=table.num_rows,
                    )
            except ModelUnavailable as exc:
                # The rows stand: they were verified, and a listener may already be showing them. The failure is stated
                # with the provider's own words, as `answer` states one before the rows, and flagged, so a prose model
                # that is down never reads as prose switched off.
                prose_failed = True
                answer = f"{rows_line} The sentence for these rows could not be written: {str(exc).strip()}"
        else:
            # The rows are the answer, in the preview. A fact the engine can state itself, not a model's reading of them.
            answer = rows_line
        trace.timing["total_ms"] = deadline.elapsed_ms
        answer = append_notes(answer, *notes)
        return AgentAnswer(answer=answer, trace=trace, deferred=False, cached=cached,
                           narrowed=getattr(approved, "narrowed", None), preview=preview,
                           attempts=attempts, corrected=approved.corrected,
                           day_bounds_closed=getattr(approved, "day_bounds", None), prose_failed=prose_failed)

from __future__ import annotations

import logging
from contextlib import nullcontext

from dataclasses import dataclass, replace

import sqlglot
from sqlglot.dialects.dialect import Dialect
from sqlglot.tokens import TokenType

from mnemiq.authz.grants import GrantSet
from mnemiq.contract import DeferralReason, Snapshot
from mnemiq.generate.undefined_terms import ungrounded_terms
from mnemiq.generate.generator import Generator
from mnemiq.llm.client import RequestWithheld, send_while
from mnemiq.semantic.retrieval import ContextPacket
from mnemiq.sql.decide import decide
from mnemiq.sql.fanout_check import guard_on, key_facts
from mnemiq.sql.locatable import locatable_columns, without_computed
from mnemiq.sql.views import inventory_for
from mnemiq.sql.policy import build_access_policy
from mnemiq.sql.schema import column_types, visible_schema
from mnemiq.sql.verdict import REPAIRABLE, Approved, Refusal, RefusalCode, Verdict

logger = logging.getLogger(__name__)


@dataclass
class Deferred:
    reason: str
    # What the caller should do next. `reason` is prose for a human; this is for a machine
    # (register M6).
    code: DeferralReason = DeferralReason.UNANSWERABLE
    # The refusal's own code where refusals ended it (`RefusalCode` value): INVALID_QUERY says only that no valid
    # query came of the attempts, and this says which check refused the last one (EXPLAIN, an unknown column...).
    refusal: str | None = None
    # The turn's budget ran out before a statement could be written or decided (M533): nothing more was asked or sent.
    out_of_time: bool = False
    # Reached before any writer call, so every plan of the question reaches it (no tables, an unreadable policy, a
    # governance stop): a vote stopped for time answers with it.
    preflight: bool = False


Outcome = Approved | Deferred

# Refusals the corrector can fix in one pass: each is silently-wrong SQL that runs fine and
# answers wrong. A guard (unauthorized table) is never in this set. FAN_OUT's fix is a
# restructure rather than a one-token edit, and its message says so; the corrector is told to
# change only what the problem requires, which here is the aggregation.
CORRECTABLE = frozenset({RefusalCode.LOGIC_LINT, RefusalCode.VALUE_GROUNDING, RefusalCode.FAN_OUT})


@dataclass(frozen=True)
class Feedback:
    """Text fed back to the model, and whether the SOURCE wrote any of it.

    One value rather than two parameters, and `from_source` has no default, because the unsafe
    setting is the one a caller reaches by forgetting. A bare string plus an optional bool lets
    a future caller seed the feedback, omit the flag, and silently reopen the exit this closes --
    with every existing test still green, because they pin the caller that remembers.
    """

    text: str
    from_source: bool


# The feedback for a statement sent again unchanged and refused the same way (`repair_hints`): measured on a local
# model, one told "no column 'HOUR'" sent the identical statement three times, told the same sentence each time.
_REPEATED = ("You sent this same query before, and it is refused again for the same reason: {reason} Sent unchanged "
             "it cannot pass; change what that reason names.")


def _locatable_factory(snapshot, visible, policy, views, adapter):
    """`locatable_columns` less the source's computed columns, as a factory that builds them on its first call only."""
    built: list = []

    def build() -> tuple[tuple[str, str], ...]:
        if not built:
            built.append(without_computed(locatable_columns(snapshot, visible, policy, views), adapter, snapshot))
        return built[0]

    return build


def same_query(a: str, b: str, dialect: str) -> bool:
    """Whether two statements are one: equal sqlglot trees read in the writer's dialect, so spacing, keyword case and a
    trailing semicolon do not count and a changed literal does. A statement that does not parse is compared token by
    token, so the spacing between tokens is set aside and a literal's or a quoted name's own spacing is not (Codex's
    review); one the tokenizer cannot read either is compared exactly."""
    try:
        return sqlglot.parse_one(a, read=dialect) == sqlglot.parse_one(b, read=dialect)
    except Exception:  # noqa: BLE001 -- a statement sqlglot cannot parse is compared as tokens
        pass
    try:
        return _tokens(a, dialect) == _tokens(b, dialect)
    except Exception:  # noqa: BLE001 -- nor tokenize: only the very same text is the same statement
        return a == b


def _tokens(sql: str, dialect: str) -> list[tuple[TokenType, str]]:
    """`sql`'s tokens without one trailing semicolon: a literal's and a quoted name's text exactly, any other
    token's case-folded, as an unquoted name or a keyword reads either way."""
    tokens = [(t.token_type, t.text if t.token_type in (TokenType.STRING, TokenType.IDENTIFIER) else t.text.upper())
              for t in Dialect.get_or_raise(dialect).tokenize(sql)]
    if tokens and tokens[-1][0] is TokenType.SEMICOLON:
        tokens.pop()
    return tokens


# What a caller is told when the decider refuses in a way no rewrite can fix: the deferral code,
# and a sentence to use INSTEAD of the refusal's own when that one would echo source words back.
# `UNGOVERNABLE` is the default and says the true thing -- the engine cannot establish that this
# query is governed -- for the source and policy failures that make up the rest, whose subject
# is the engine's own where they have one at all: today a shadowed function name read off the
# source's catalogue, and nothing else. Every view code with a subject is repairable, and
# VIEW_INVENTORY_UNAVAILABLE carries none and is caught by the fast path above this loop.
#
# INVALID_ROW_FILTER is deliberately NOT mapped to `policy_unavailable`, which was the first
# answer and reads well until an operator sees the card: that code's title is "The access policy
# could not be read", and here it was read and one predicate in it is invalid. UNGOVERNABLE is
# what this codebase already calls that, and the contract enum lists this case under it.
#
# UNAUTHORIZED_TABLE is absent because it keeps its own branch, the one that logs and suppresses
# its subject: its sentence is worded for the caller's next move rather than the model's.
_UNREPAIRABLE: dict[RefusalCode, tuple[DeferralReason, str | None]] = {
    # Grants, exactly like the table case, and it used to spend three attempts inviting the model
    # to find another route to a column this identity may not read -- one it FINDS answers a
    # subtly different question than the one that was asked.
    #
    # And the subject is MODEL-AUTHORED, read off `exp.Column` in the model's own SQL, so a model
    # handed the source's words can name a "column" spelled out of them. Same provenance as the
    # table branch's subject and the same suppression, which is the third exit of that kind.
    RefusalCode.UNAUTHORIZED_COLUMN: (
        DeferralReason.AUTHORIZATION,
        "Answering this would require access to a column you do not have.",
    ),
    # The source could not be asked to prove the statement (#159). Its own reason, because the
    # default, `ungovernable`, tells the caller the source or the policy cannot be governed and
    # counts as a deferral, where this is an outage the agent reports as a failure (M6). The
    # refusal's sentence is the engine's and names nothing, so it goes to the caller as it is.
    RefusalCode.SOURCE_UNAVAILABLE: (DeferralReason.SOURCE_UNAVAILABLE, None),
}


@dataclass(frozen=True)
class DeciderInputs:
    """What `decide` reads besides the statement, built once from the snapshot and the caller's grants: the writer's
    path and the metric path decide with the same, so a statement means the same thing whichever wrote it."""

    visible: dict
    policy: object
    registry: dict
    views: object
    keys: object
    types: object
    gregorian_calendar: bool


def decider_inputs(snapshot: Snapshot, grants: GrantSet, *, adapter=None,
                   guard_fanout: bool | None = False) -> DeciderInputs:
    return DeciderInputs(
        visible=visible_schema(snapshot, grants),
        policy=build_access_policy(snapshot, grants),
        registry=getattr(snapshot, "registry", {}),  # {} for a plain single-source Snapshot
        # A view's body is what makes a filter on its base tables reach anything (M27), from the snapshot.
        views=inventory_for(snapshot),
        # M109: key uniqueness from the profile; None leaves the check off, a `guard_fanout` of None is auto.
        keys=key_facts(snapshot) if guard_on(guard_fanout, snapshot) else None,
        # M146: the declared types, so a date compared with a date column is read as a bound.
        types=column_types(snapshot),
        # Whether the source reads a date parse (Oracle's TO_DATE) in the Gregorian calendar: only an adapter that
        # pins its sessions to it says so.
        gregorian_calendar=getattr(adapter, "gregorian_calendar", False) is True,
    )


def governance_deferral(inputs: DeciderInputs) -> Deferred | None:
    """A deferral knowable before any statement is decided, which no statement can change: the policy cannot be
    governed here. None when there is none."""
    views, policy = inputs.views, inputs.policy
    if not views.available and policy.row_filters:
        # Knowable before the first `generator.propose`, and unfixable by rephrasing: the refusal
        # fires ahead of the AST walk, so all `max_attempts` iterations would propose, be refused
        # identically, and feed the same message back to the model. Same shape as the
        # `grants.available` fast-path below, and the same reason -- an outage needs an operator,
        # not a retry.
        return Deferred(
            reason=("This source could not report its views, so the engine cannot confirm that "
                    "a query does not read around a row filter. This is a configuration or "
                    "connectivity fault, not a limit on your access."),
            code=DeferralReason.POLICY_UNAVAILABLE,
        )
    if policy.unknown_filter_targets:
        # M50. Knowable before the first `generator.propose`, and every proposal would be refused
        # identically by the decider, so no model call is spent on it -- the same shape as the
        # fast path above, and after it, so a view inventory that failed keeps its own reason.
        # UNGOVERNABLE, as INVALID_ROW_FILTER maps: the policy was read, and a filter in it cannot
        # be placed.
        return Deferred(
            reason=("Your access policy has a row filter that names no table this deployment "
                    "knows, so no answer can be governed for you. This is a configuration fault "
                    "for the operator, not a limit on your account."),
            code=DeferralReason.UNGOVERNABLE,
        )
    return None


def decide_with_snapshot(sql: str, *, snapshot: Snapshot, grants: GrantSet, adapter=None, dialect: str = "duckdb",
                         target: str = "postgres", values=None, guard_fanout: bool | None = False) -> Verdict | Deferred:
    """`sql` decided as `plan_query` decides a proposal, with the same inputs and the same governance deferrals, for a
    statement the engine built rather than the model wrote (`mnemiq.metrics`)."""
    inputs = decider_inputs(snapshot, grants, adapter=adapter, guard_fanout=guard_fanout)
    if (deferred := governance_deferral(inputs)) is not None:
        return deferred
    return decide(sql, inputs.visible, adapter=adapter, dialect=dialect, target=target, values=values,
                  policy=inputs.policy, registry=inputs.registry, views=inputs.views, keys=inputs.keys,
                  types=inputs.types, gregorian_calendar=inputs.gregorian_calendar)


def plan_query(
    packet: ContextPacket,
    snapshot: Snapshot,
    grants: GrantSet,
    generator: Generator,
    adapter=None,
    max_attempts: int = 3,
    dialect: str = "duckdb",
    target: str = "postgres",
    feedback: Feedback | None = None,
    corrector=None,
    values=None,
    guard_undefined_terms: bool = False,
    guard_fanout: bool | None = False,
    repair_hints: bool = False,
    deadline=None,
    first: bool = True,
) -> Outcome:
    """Propose, decide, repair -- and defer rather than guess.

    `deadline` is the turn's (`Budget.started`): once it has passed, no further writer or corrector call is made and the
    refusal in hand is settled as the last attempt's would be. A repair or correction is decided whenever it comes
    back, so a cached result can answer it, and marked `from_repair`, so the caller runs it only while time remains
    (M529's rule: only a run is withheld). `first` says whether this plan's first writer call is the turn's first,
    which always goes; any other is not made once the deadline has passed.

    The model proposes; `decide` has the final say. A refusal it can act on comes back as
    feedback. An unauthorized reference does not: retrying it would be inviting the model to
    find another route to data this identity may not have.

    `feedback` seeds the loop -- the agent uses it to hand back what the *database* said, a
    thing no amount of static analysis could have known.
    """
    def out_of_time() -> bool:
        return deadline is not None and deadline.expired

    def held_to_the_deadline(first_request_free: bool = False):
        """What a writer or corrector call is held to: each of its requests, resends included, goes only while time
        remains, read right before it is sent (M533). With no deadline, nothing: the provider client's own retries."""
        if deadline is None:
            return nullcontext()
        return send_while(lambda: not out_of_time(), first_request_free=first_request_free)

    inputs = decider_inputs(snapshot, grants, adapter=adapter, guard_fanout=guard_fanout)
    visible, policy, registry = inputs.visible, inputs.policy, inputs.registry
    # A view's body is what makes a filter on its base tables reach anything (M27). It comes
    # from the snapshot rather than from the source at ask time: it is versioned content, and
    # a body that drifted from the one the policy was reasoned about is a governance change.
    views = inputs.views
    # `repair_hints`: the columns a hint may name, from this caller's grants, less every column the source computes on
    # read. A factory, built once and only when a value is refused (the final review); None when off.
    locatable = _locatable_factory(snapshot, visible, policy, views, adapter) if repair_hints else None
    # M109: key uniqueness from the profile, read once per question. None leaves the check off;
    # a `guard_fanout` of None is auto, resolved against this snapshot (`guard_on`).
    keys = inputs.keys
    # M146: the declared types, so a date compared with a date column is read as a bound.
    types = inputs.types
    if (deferred := governance_deferral(inputs)) is not None:
        return replace(deferred, preflight=True)
    if not packet.cards or not visible:
        if not grants.available:
            # The policy could not be READ. Denying everything is correct; saying "your access"
            # is not -- this is an outage, and it needs an operator, not a rephrase (M2).
            return Deferred(
                reason=("The authorization policy could not be read, so no access could be "
                        "resolved. This is a configuration fault, not a limit on your account."),
                code=DeferralReason.POLICY_UNAVAILABLE,
                preflight=True,
            )
        return Deferred(reason="No tables are available to answer this question with your access.",
                        code=DeferralReason.NO_TABLES, preflight=True)

    last: Refusal | None = None
    # Whether the feedback in hand carries words the SOURCE wrote rather than words this engine
    # wrote. The model is shown those words on purpose -- a rejection is the repair's whole input
    # -- but `proposal.reason` is model-authored free text that this function forwards to the
    # caller verbatim, so a model that quotes its feedback carries the source's words back out.
    # Measured: a generator answering "the database said: <feedback>" returns a DSN through
    # `AgentAnswer.answer`.
    #
    # This tracks the PROVENANCE of the string, not a guess about its content. There is no
    # pattern to match and so no false-positive rate to measure, and it stays correct when a
    # source starts phrasing its errors differently or a DSN turns up in a shape nobody listed.
    carries_source_words = feedback.from_source if feedback else False
    # Each statement this call refused, with its refusal, so one sent again unchanged and refused the same way is told
    # so (`repair_hints`). Only the words fed back change: the statement is decided every time, since a refusal resting
    # on a source call can change between attempts.
    refused: list[tuple[str, Refusal]] = []
    # Whether the source reads a date parse (Oracle's TO_DATE) in the Gregorian calendar: only an
    # adapter that pins its sessions to it says so, and anything else reads as no.
    gregorian_calendar = inputs.gregorian_calendar

    stopped = False  # the turn's budget ran out before the refusal in hand could be repaired (M533)
    for _attempt in range(max_attempts):
        held = bool(_attempt) or not first  # any writer call but the turn's first is held to the deadline
        if held and out_of_time():
            stopped = True
            break
        # Each of its requests too, read right before it is sent: the turn's first writer call's first request alone
        # goes whatever the time.
        try:
            with held_to_the_deadline(first_request_free=not held):
                proposal = generator.propose(packet, feedback.text if feedback else None)
        except RequestWithheld:
            stopped = True
            break
        from_repair = bool(_attempt)  # the first proposal is the plan's own

        # M35, and OFF BY DEFAULT -- withdrawn on its own pre-registered criterion.
        #
        # The rule: a term the model had to ASSUME a meaning for, with nothing certified behind
        # it, is a question the data cannot answer however plausible the SQL looks. Checked before
        # the SQL is decided, because the SQL is what makes it look answerable -- it parses, it
        # runs, it returns rows -- and the guard the engine already had is "no such column", which
        # cannot see a term whose derivation is spelled from columns that all exist.
        #
        # It works on the item it was built for: `lifetime value` defers with a reason naming the
        # term, where the engine used to answer with an invented derivation 4 times in 6.
        #
        # It is off because of what it costs. Beacon's answerable band, one pass over 24 items at
        # `30632b9` (run 06a95802-d794-7a2b-8000-ead4e3573b73): **12 deferrals**, against a prior
        # of 0 in 144 observations. Strict accuracy 66.7% -> 45.8%. The threshold named in advance
        # was 2-3%, with "pull it rather than tune it" written down before the number was seen.
        #
        # Two causes, and only the smaller one is fixable here. Some refusals are containment --
        # `total revenue` declared against a certified `revenue` -- which grounding could discharge
        # if a phrase containing a defined term counted as that term. It must not: "revenue per
        # customer" is a DERIVATION over a certified term and is the exact shape M35 is about, so
        # discharging containment silences the guard on its own finding.
        #
        # The rest is the declaration itself. The model declared `data` ("which currencies appear
        # in the data"), `processed`, `take in`, `fourth quarter of 2025` and `merchants` as terms
        # requiring a certified definition. No glossary defines those, and none ever will. The
        # 2026-08-13 review killed the DETERMINISTIC version of this on the sentence "two
        # consecutive words absent from a schema vocabulary is the normal condition of a sentence,
        # not a signal" -- and the same failure arrived through the model-declared version, which
        # was built specifically to route around it. Even discounting every containment case, the
        # residual is ~29%, an order of magnitude past the line.
        #
        # Kept, not deleted, because the mechanism is proven on ltv and the failure is in the
        # DECLARATION's scope rather than in the engine keeping the decision. Reviving it means a
        # narrower thing for the model to declare, and a new measurement -- not a prompt tweak.
        missing = (
            ungrounded_terms(proposal.assumed_terms, packet.definitions)
            if guard_undefined_terms
            else []
        )
        if missing:
            # `missing` is model-authored too -- the terms come from `proposal.assumed_terms`,
            # parsed straight out of the reply -- so this exit needs the same check as the
            # stated-reason one below, and it runs FIRST. A model that echoes its feedback into
            # the term list rather than into `reason` leaves through here.
            named = ", ".join(repr(t) for t in missing)
            # Which term is the one fact this deferral exists to carry, so when it cannot be
            # said to the caller it still has to be said somewhere.
            logger.warning("undefined terms refused: %s", named)
            return Deferred(
                reason=(
                    (f"No certified definition for {named}. " if not carries_source_words
                     else "A term in this question has no certified definition. ")
                    + "The data does not say how to compute it, so any answer would be a guess "
                    "at your business rule rather than a reading of your data."
                ),
                code=DeferralReason.UNDEFINED_TERM,
            )

        if proposal.sql is None:
            # The model's own words, EXCEPT when it was shown the source's. Then they are the
            # one thing it might be repeating, and this is the path they would leave by.
            return Deferred(
                reason=(
                    "The model could not answer from these tables."
                    if carries_source_words
                    else (proposal.reason or "The model could not answer from these tables.")
                ),
                code=DeferralReason.UNANSWERABLE,
            )

        verdict = decide(
            proposal.sql, visible, adapter=adapter, dialect=dialect, target=target,
            values=values, policy=policy, registry=registry, views=views, keys=keys, types=types,
            gregorian_calendar=gregorian_calendar,
            repair_hints=repair_hints,
            locatable=locatable,
        )

        corrected = False
        rewritten = False  # whether the corrector ran: then the refusal is about its statement
        correctable = isinstance(verdict, Refusal) and verdict.code in CORRECTABLE and corrector is not None
        # The corrector is a model call, and its statement is decided again, EXPLAIN included: not past the deadline.
        stopped = correctable and out_of_time()
        if correctable and not stopped:
            try:
                with held_to_the_deadline():
                    correction = corrector.correct(proposal.sql, verdict.repair_text)
            except RequestWithheld:
                stopped = True
        if correctable and not stopped:
            from_repair = True
            rewritten = True
            # one surgical pass: fix only the flagged problem, then re-decide (which re-runs
            # shape/access/lint/values/EXPLAIN, so a bad edit cannot slip through)
            verdict = decide(
                correction,
                visible,
                adapter=adapter,
                dialect=dialect,
                target=target,
                values=values,
                policy=policy,
                registry=registry,
                views=views,
                keys=keys,
                types=types,
                gregorian_calendar=gregorian_calendar,
                repair_hints=repair_hints,
                locatable=locatable,
            )
            # Only when the repair is what carried it: a correction that still refuses is not
            # a corrected plan, it is a failed one, and reporting it would overstate the work.
            corrected = isinstance(verdict, Approved)

        if isinstance(verdict, Approved):
            return replace(verdict, corrected=corrected, from_repair=from_repair)

        if verdict.code == RefusalCode.UNAUTHORIZED_TABLE:
            # Do not retry. A guard that can be retried is a puzzle, not a guard.
            #
            # `subject` is model-authored: `authz_guard` reads it off the table name in the
            # model's own SQL, so a model handed the source's words can name a "table" spelled
            # out of them. Third exit of the same kind, and the naming is what makes this one
            # worth keeping when it is safe -- a caller told WHICH table it lacks can ask for it.
            logger.warning("unauthorized table refused: %r", verdict.subject)
            return deferral_of_refusal(verdict, carries_source_words)

        if not verdict.repairable:
            # The generalisation of the branch above, and it took until M98 to notice the branch
            # WAS one. `REPAIRABLE` existed with ten codes and `Refusal.repairable` read it, and
            # nothing else did: every other refusal was retried whatever the classification said,
            # so an unrepairable one cost three model calls to reach the verdict the first one
            # already had, and arrived as INVALID_QUERY -- "could not produce a valid query after
            # 3 attempts", which claims an attempt that could not have worked.
            #
            # The message goes back whole, because these refusals are the ones that say what an
            # OPERATOR must change, and burying that under a retry count is what made the useful
            # sentence look like a footnote to a failure.
            # The subject too, and that is not decoration: when it is withheld from the caller
            # below, the deployment's own log is the only place the denied name is written. Same
            # rule the table branch follows -- what cannot be said to the caller still has to be
            # said somewhere -- and the server log is inside the boundary that holds the DSN.
            logger.warning("unrepairable refusal, not retried: %s (%r)",
                           verdict.code.value, verdict.subject)
            return _not_our_sql(verdict, carries_source_words)

        last = verdict
        carries_source_words = verdict.source_detail is not None
        # Never across the corrector: its refusal is about the statement it wrote, which may differ each time while the
        # writer's does not (Codex's review), and that path's feedback stays as it was.
        repeated = repair_hints and not rewritten and any(
            same_query(sql, proposal.sql, dialect) and before.code is verdict.code and before.message == verdict.message
            for sql, before in refused)
        if not rewritten:
            refused.append((proposal.sql, verdict))
        feedback = Feedback(_REPEATED.format(reason=verdict.repair_text) if repeated else verdict.repair_text,
                            from_source=carries_source_words)

    if last is not None and last.code not in REPAIRABLE:
        # Retried only because the INSTANCE said to -- a source whose catalogue call raised is
        # worth asking again, and `decide` re-asks it live every attempt. After the last one the
        # CODE's judgment stands, and reporting this as INVALID_QUERY would be the thing M98 set
        # out to retire: "could not produce a valid query after 3 attempts" over a query that was
        # never the problem, hiding the sentence naming what an operator has to fix.
        logger.warning("unrepairable refusal survived %d attempts: %s (%r)",
                       max_attempts, last.code.value, last.subject)
        return _not_our_sql(last, carries_source_words)

    reason = last.message if last else "The query could not be made valid."
    if stopped:
        ran_out = "Could not produce a valid query: the time allowed for the question ran out"
        return Deferred(
            reason=f"{ran_out} before it could be repaired. {reason}" if last else f"{ran_out}.",
            code=DeferralReason.INVALID_QUERY,
            refusal=last.code.value if last else None,
            out_of_time=True,
        )
    return Deferred(
        reason=f"Could not produce a valid query after {max_attempts} attempts. {reason}",
        code=DeferralReason.INVALID_QUERY,
        refusal=last.code.value if last else None,
    )


def deferral_of_refusal(verdict: Refusal, carries_source_words: bool = False) -> Deferred | None:
    """What the Ask path answers a refusal it does not hand back to the model: a table this identity may not read, in
    words that name it unless the model was shown the source's, or a refusal no rewrite can fix (`_not_our_sql`).
    None for one the model would be asked to repair. Also what a statement asked again later is answered with, so a
    reopened answer that no longer runs says so in the Ask path's own words."""
    if verdict.code == RefusalCode.UNAUTHORIZED_TABLE:
        return Deferred(
            reason=(
                f"Answering this would require access to {verdict.subject!r}, "
                "which you do not have."
                if not carries_source_words
                else "Answering this would require access you do not have."
            ),
            code=DeferralReason.AUTHORIZATION,
            refusal=verdict.code.value,
        )
    if not verdict.repairable:
        return _not_our_sql(verdict, carries_source_words)
    return None


def _not_our_sql(verdict, carries_source_words: bool) -> Deferred:
    """Answer with a refusal no rewrite can fix, under the code that says whose problem it is.

    Both exits above land here, and they have to agree: one gives up at once and the other after
    the attempts run out, and a caller cannot tell those apart from the answer -- nor should the
    reason change because the engine happened to try first.

    The message goes back whole, because these refusals are the ones that say what an OPERATOR
    must change, and burying that under a retry count is what made the useful sentence look like
    a footnote to a failure.
    """
    code, without_subject = _UNREPAIRABLE.get(verdict.code,
                                              (DeferralReason.UNGOVERNABLE, None))
    return Deferred(
        reason=(without_subject if without_subject and carries_source_words
                else verdict.message),
        code=code,
        refusal=verdict.code.value,
    )

from enum import StrEnum

from typing import Literal

from pydantic import BaseModel, Field


class DeferralReason(StrEnum):
    """Why there is no answer -- categorised by what the CALLER should do next, not by where in
    the code it arose (register M6).

    It lives here, beside IdentityContext and Trace, because it crosses the same boundaries: the
    planner raises it, the agent carries it, and MCP / the CLI / the metrics all read it. Before
    this, every terminal state was `deferred=True` plus a sentence, so a governing agent could not
    tell "ask for a grant" from "rephrase the question" from "page an operator" -- three different
    required responses behind one boolean.
    """

    AUTHORIZATION = "authorization"  # you lack access -> request a grant
    POLICY_UNAVAILABLE = "policy_unavailable"  # the policy could not be read -> page an operator
    NO_TABLES = "no_tables"  # nothing retrieved -> rephrase, or check enrichment
    UNANSWERABLE = "unanswerable"  # the model could not form a query from these tables
    # M35: the question names a business term nobody certified a meaning for -> get it defined.
    #
    # A separate code on M6's own test, which is what the caller should DO next. UNANSWERABLE says
    # "rephrase, these tables cannot answer that"; this says "the tables can answer it, and nobody
    # has said what the term MEANS" -- and the fix is external and specific, closer in shape to
    # AUTHORIZATION's "request a grant" than to "try different words". Rephrasing cannot help.
    #
    # It is also the only thing that makes the guard MEASURABLE. Beacon's grader reads deferred as
    # a boolean and never inspects the reason, but the reason is persisted and queryable -- and
    # today every deferral in the corpus carries the identical string `unanswerable`, so a pass
    # cannot be told from luck. A distinct code lands in `output.reason` with no harness change.
    UNDEFINED_TERM = "undefined_term"
    INVALID_QUERY = "invalid_query"  # could not produce valid SQL within the budget
    VERIFICATION = "verification"  # we answered, then the verifier declined to stand behind it
    DISAGREEMENT = "disagreement"  # candidates diverged too much to pick one
    # The source rejected every attempt, or cancelled one, which ends the turn at once so a model
    # cannot write the stopped statement again (M188) -- NOT a deferral.
    EXECUTION_FAILED = "execution_failed"
    MODEL_UNAVAILABLE = "model_unavailable"  # the model provider did not answer -- NOT a deferral
    # The answer was produced and executed and then could not be CHECKED -- NOT a deferral, and
    # kept apart from VERIFICATION for the reason that one exists: "the verifier declined to
    # stand behind it" is a judgement about the data, and this is an outage on our side. Folding
    # them together is M6 exactly, and a flaky judge would raise the measured deferral rate while
    # the cause stayed readable only in `verify_layer`, case by case.
    VERIFIER_UNAVAILABLE = "verifier_unavailable"
    # The source could not be asked whether it would run the statement: a connection fault or a
    # timeout at the proof, read off the driver's errors by the adapter -- NOT a deferral. A
    # sibling of MODEL_UNAVAILABLE: nothing about the question or the grants, and the caller's
    # move is to try again and page an operator if it persists. Before it had a code of its own it
    # arrived as UNGOVERNABLE, which is a deferral, so a source outage raised the deferral rate.
    SOURCE_UNAVAILABLE = "source_unavailable"
    # The decider refused for a reason that is about the SOURCE or the POLICY rather than the
    # question, and no rewrite can change it: a source that redefines a builtin's name so no
    # call on it can be resolved, or a row filter that is not a valid predicate. NOT a source
    # that will not list its views -- `plan_query`'s own fast path catches that one first and
    # calls it `policy_unavailable`, which is worth knowing before adding it to this list. Distinct
    # from `policy_unavailable`, which means the policy could not be READ, and from
    # `invalid_query`, which claims the engine tried and failed to write valid SQL -- it did
    # not try, because trying could not have worked. The caller's move is to page an operator,
    # and telling them to rephrase would waste their time as well as the model's.
    UNGOVERNABLE = "ungovernable"
    # M147: the question is longer than MNEMIQ_MAX_QUESTION_CHARS. Declined before the generator is called, because
    # the alternative was the defect: the generator read a cut question while the judge read the whole one, so the
    # SQL answered a different question than the one it was checked against. The caller shortens the question or
    # raises the limit; neither rephrasing nor a grant helps.
    QUESTION_TOO_LONG = "question_too_long"


class IdentityContext(BaseModel):
    tenant_id: str
    principal_id: str
    email: str | None = None
    roles: list[str] = Field(default_factory=list)
    groups: list[str] = Field(default_factory=list)
    attributes: dict[str, str] = Field(default_factory=dict)


class HistoryTurn(BaseModel):
    """One prior turn of a conversation, carried forward as structure, not prose.

    A follow-up like "and how many claims does it have?" needs an antecedent for "it",
    and the previous SQL does not contain one -- `ORDER BY total DESC LIMIT 1` computes
    the top region without naming it. So the answer's RESULT is what resolves the
    pronoun, and a few rows of it ride along beside the query that produced them.

    `grant_fingerprint` is the authorization boundary this turn was answered under. A
    turn is replayed only to the same boundary: otherwise a privileged turn's values
    (a person's name, a masked column) could steer a query asked by an identity that
    may not see them, and the new answer would disclose through the filter what the
    policy withheld from the column.

    `metrics` names every governed metric the turn's SQL may depend on (empty: none), and `snapshot_version` the
    snapshot that produced it: a turn naming a metric is replayed only while the request's snapshot is that version and
    still serves each one (`agent.history.vouched_history`). None, the default, is a turn that does not say: it may
    have copied a metric's formula, so it is not replayed at all.
    """

    question: str
    sql: str = ""  # the query that ran -- what was actually asked of the data
    tables_used: list[str] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)
    rows: list[list[object]] = Field(default_factory=list)  # bounded; the antecedent
    grant_fingerprint: str = ""
    metrics: list[str] | None = None
    snapshot_version: str | None = None


class Narrowed(BaseModel):
    """One object the access decision narrowed, as it reaches a consumer.

    Mirrors `sql.rls.Narrowing` across the contract boundary. The flags mean exactly what that
    type's field comments say -- in particular `columns` is "the query referenced a column name
    this table masks", which is neither "your answer lost a column" nor "the rewrite masked
    something". Do not restate them here; one contract, one place.

    The vocabulary is deliberate: this docstring reaches the OPEN contract schema, which bans the
    paid plane's terms outright (`tests/test_contract_schema.py`). An earlier draft used the paid
    word for access rules and failed that test -- twice, because the note explaining the failure
    used the word again. The boundary is enforced on words, in the artifact other systems read.
    """

    object: str
    rows: bool
    columns: bool


def disclosure_sentence(narrowed: "list[Narrowed] | None") -> str:
    """The caller-facing sentence, rendered DETERMINISTICALLY and never by the model.

    A governed fact must not pass through a stochastic step: a model asked to phrase "some rows
    were withheld" can soften it, drop it, or attach it to the wrong object. So this is a pure
    function of the record, appended to the answer after synthesis.

    Empty when nothing was narrowed, and empty when nothing was EVALUATED -- silence is correct in
    both cases, because a disclosure is a claim and neither state supports one. What distinguishes
    them is `Trace.narrowed`, which a machine consumer reads.

    It says what the record knows and no more (M155). `rows` means a row filter was APPLIED -- one
    every row passes sets it too -- and `columns` that the query referenced a column NAME the
    table masks, so "some rows were withheld" and "some columns were masked" claimed what nobody
    measured. The wording is the one the ui lane's workbench note takes in mnemiq #145 (the owner's
    choice, 2026-10-14), and names each table once, in the order the record gives them: tables the
    caller's own query named.
    """
    if not narrowed:
        return ""
    filtered = list(dict.fromkeys(n.object for n in narrowed if n.rows))
    masked = list(dict.fromkeys(n.object for n in narrowed if n.columns))
    parts = []
    if filtered:
        parts.append(f"Row filter applied to: {', '.join(filtered)}.")
    if masked:
        parts.append(f"Masked column names referenced, on: {', '.join(masked)}.")
    return " ".join(parts)


# Reason codes that describe the SOURCE, not the statement. Every one of them fires on almost
# every answer once it fires at all, because `calls_are_confirmable` is a property of the source:
# a schema defining one unrelated helper turns it false, and any statement calling COUNT or SUM
# then carries the marker. Measured over three corpora -- BIRD/Spider 6% -> 92%, the ACME demo
# 0% -> 88%, and the live Oracle container whose nine functions are all test detritus -- so a
# per-answer sentence keyed on these is wallpaper, and wallpaper is what got M35's deferral
# guard withdrawn. They are reported ONCE at boot instead; see `warn_unconfirmable_functions`.
_SOURCE_LEVEL_LINEAGE_REASONS = frozenset({
    "unconfirmed-function-identity",
    "function-inventory-unavailable",
    "function-inventory-never-asked",
    "function-inventory-covers-no-view-bodies",
    "view-inventory-unavailable",
    "view-inventory-never-asked",
})


def lineage_disclosure_sentence(
    completeness: str, unresolved: "list[str]", reasons: "list[str]"
) -> str:
    """The caller-facing sentence about what this answer could not account for.

    Same contract as `disclosure_sentence` and for the same reason: a pure function of the
    record, appended after synthesis, never phrased by the model. A governed fact must not pass
    through a stochastic step that can soften it or attach it to the wrong object.

    Silent unless the state supports a claim ABOUT THIS ANSWER. `complete` supports none. Nor
    does an `unknown` whose only signals are source-level -- that says the engine can never
    confirm function identity against this database, which is true of every answer it will ever
    give and belongs in a boot advisory, not in each one.

    What does support a claim: a DEMONSTRABLE reach past the table list (`incomplete`, a view
    whose body reads further), an object this statement named that could not be resolved, or a
    scope this statement defeated. Those are facts about the question that was asked.
    """
    if completeness == "complete":
        return ""
    statement_reasons = [r for r in reasons if r not in _SOURCE_LEVEL_LINEAGE_REASONS]
    if not unresolved and not statement_reasons:
        return ""
    named = ", ".join(unresolved[:3]) + ("..." if len(unresolved) > 3 else "")
    if completeness == "incomplete":
        # `unresolved` mixes object names with this engine's own tokens -- the prefix set
        # in `lineage` is closed and reads `unconfirmed-identity`, `table-function`,
        # `unmodelled-source` and `ambiguous-view` -- so the sentence names them as
        # unaccounted rather than calling them tables, which several are not.
        return (f"This result reaches past the tables in its trace. Unaccounted: {named}.")
    if named:
        return f"Part of this result could not be accounted for: {named}."
    return "Part of this result could not be accounted for."


def append_notes(answer: str, *notes: str) -> str:
    """Append each non-empty disclosure to the answer, in order, once.

    A function rather than two `if` blocks in the loop so the JOIN is executable. A test that
    asserts the call appears in `loop.py`'s source proves the call exists and not that its
    result is used: disabling the append left every such test green, measured. This is the
    part a mutation can reach.

    Order is the order given, and it is the order the caller reads: what policy withheld comes
    before what the engine could not account for, because the first is a decision made about
    them and the second is a limit of the engine.
    """
    for note in notes:
        if note:
            answer = f"{answer}\n\n{note}"
    return answer


class Trace(BaseModel):
    question: str
    plan_sql: str
    target_sql: str
    # M51: the statement as asked, before a row or column policy rewrote it -- what a caller is
    # shown. `target_sql` stays the executed statement, for the audit record and the in-process
    # graders that re-run it; it can name a policy's own tables and literals, which this does not.
    # None where nothing recorded it, so a surface shows no SQL rather than the executed one.
    asked_sql: str | None = None
    result_shape: str
    timing: dict[str, float]
    enrichment_version: str
    identity: IdentityContext
    tables_used: list[str] = Field(default_factory=list)
    # M56: whether `tables_used` is the whole story. `complete` | `incomplete` | `unknown`, and
    # `unknown` by default because a Trace built without one has not established completeness.
    lineage_completeness: Literal["complete", "incomplete", "unknown"] = "unknown"
    # Object ids and function names -- the caller's vocabulary.
    lineage_unresolved: list[str] = Field(default_factory=list)
    # This engine's reason codes. A separate field because a consumer rendering `unresolved` as
    # objects would otherwise show `scope-unresolved` as a table name.
    lineage_reasons: list[str] = Field(default_factory=list)
    definitions_used: list[str] = Field(
        default_factory=list,
        description="Ids of the definitions the prompt held for this answer -- what the model was "
                    "offered, after the prompt fit -- not a claim that the SQL relied on each one.",
    )
    # What the access decision narrowed, per object. `None` is "it was not evaluated";
    # `[]` is the claim "it narrowed nothing" -- the same distinction `lineage_completeness`
    # draws with `unknown`, and for the same reason.
    narrowed: list[Narrowed] | None = None

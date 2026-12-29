from __future__ import annotations

from collections.abc import Callable, Sequence

from mnemiq.agent.budget import Budget
from mnemiq.agent.loop import Agent, AgentAnswer
from mnemiq.assembly import build_components
from mnemiq.authz.grants import GrantSet, classified_levels
from mnemiq.cache.store import L1Cache, TwoTierCache
from mnemiq.config import Settings
from mnemiq.contract import Definition, IdentityContext, Snapshot
from mnemiq.llm.client import LLMClient
from mnemiq.llm.embeddings import LLMEmbedder
from mnemiq.semantic.retrieval import retrieve, without_its_own_correction
from mnemiq.semantic.store import build_indexes
from mnemiq.semantic.values import build_value_index
from mnemiq.semantic.withheld import filtered_scoped, withheld_from
from mnemiq.store.bootstrap import init_store
from mnemiq.verify.judge import SemanticJudge
from mnemiq.verify.verifier import Verifier

IDENTITY = IdentityContext(tenant_id="local", principal_id="eval", roles=["analyst"])

Engine = Callable[[str], AgentAnswer]


class _GrantAll:
    """The eval grants every indexed table. Authorization has its own tests; what is on
    trial here is whether the engine can answer what it IS allowed to see."""

    def __init__(self, grants: GrantSet) -> None:
        self._grants = grants

    def grants_for(self, _identity: IdentityContext) -> GrantSet:
        return self._grants


class RunCost:
    """Usage summed across every client an engine uses -- not just the generator's.

    `build_engine` returned `kit.client` under the comment "one client, so the token count is
    the run's true cost". That was true until a judge was configured, and then false: the judge
    runs on its OWN client, so its calls landed on a counter nobody read. The claim in the
    comment is exactly the kind that stops people checking.

    Measured, which is how it surfaced: a judge arm reported 324 calls against its control's
    350 -- FEWER, while adding an LLM call per answered case. The drop was fewer synthesis
    calls from extra deferrals; roughly a hundred judge calls were simply invisible.

    Exposes the reader interface the four runners already use, so none of them change.
    """

    def __init__(self, *clients) -> None:
        self._clients = [c for c in clients if c is not None]

    @property
    def calls(self) -> int:
        return sum(c.calls for c in self._clients)

    @property
    def prompt_tokens(self) -> int:
        return sum(c.prompt_tokens for c in self._clients)

    @property
    def completion_tokens(self) -> int:
        return sum(c.completion_tokens for c in self._clients)

    @property
    def total_tokens(self) -> int:
        return sum(c.total_tokens for c in self._clients)


def verifier_from(settings, judge) -> Verifier:
    """The eval path's verifier, in one named place.

    Extracted so the wiring can be tested. Inline, the only way to reach it was to stand up a
    whole engine -- an adapter, a connection, an LLM client -- so `fail_closed=` could be dropped
    here and every test stay green while a sweep silently ran on the constructor default. Review
    found exactly that. `runtime._build_verifier` is the read path's equivalent and is tested the
    same way; the two are separate because their inputs are, mode levels there and flat settings
    here.
    """
    return Verifier(threshold=settings.verify_threshold, sanity=settings.verify_sanity,
                    grounding=settings.verify_grounding, judge=judge,
                    fail_closed=settings.verify_fail_closed)


def build_engine(
    snapshot: Snapshot,
    adapter,
    settings: Settings,
    store_path: str = ":memory:",
    definitions: Sequence[Definition] = (),
    candidates: int = 1,
    verify: bool = False,
    grants: GrantSet | None = None,
    index_adapter=None,
) -> tuple[Engine, LLMClient]:
    """Retrieval + agent over one snapshot, assembled exactly once.

    Refuses `profiles_path` and `mode_settings`: this door builds its own agent from its own arguments and takes no mode,
    so they would not run, and a benchmark through it would report settings that did not.

    `index_adapter` builds the value index, and defaults to `adapter`. A caller whose `adapter`
    is bounded on the server (M152) passes an unbounded one here: each column's `SELECT DISTINCT`
    has no limit of its own, and one the bound cancels is skipped silently, losing that column's
    value check.

    The script and the live test must measure the SAME engine; assembling it twice, two
    subtly different ways, is how an eval drifts away from the thing it claims to measure.
    Returns the ask function and the client whose token counter it shares, so the caller
    can report what the run cost.
    """
    if settings.profiles_path or settings.mode_settings:
        raise ValueError("the eval door takes no MNEMIQ_PROFILES_PATH or MNEMIQ_MODE_SETTINGS: it builds its own agent "
                         "from its arguments, so they would not run. Measure them through /v1/ask.")
    embedder = LLMEmbedder(settings)
    con = init_store(store_path, local_only=settings.local_only)
    build_indexes(con, snapshot, embedder)
    build_value_index(index_adapter if index_adapter is not None else adapter, snapshot, con)

    ontology_index = None
    from mnemiq.enrichment.certified import (
        certified_concept_schemes, fetch_certified_records, require_certified)
    from mnemiq.ontology.records import load_records, merge_records

    _onto = load_records(settings.ontology_records_path) if settings.ontology_records_path else None
    # Governed concept schemes join the local digest so the eval measures the same index production
    # builds. fetch is fail-soft: no verity_records_url -> [] -> no-op (no overhead for local runs).
    _certified_set = fetch_certified_records(settings)
    require_certified(_certified_set, settings)
    _cert_schemes = certified_concept_schemes(_certified_set.records)
    if _cert_schemes:
        _onto = merge_records(_onto, _cert_schemes)
    if _onto is not None:
        from mnemiq.semantic.ontology_index import OntologyIndex, build_ontology_index

        build_ontology_index(_onto, snapshot, con)
        ontology_index = OntologyIndex(con)

    # The glossary channel has been wired-but-unfed since Plan 08: Snapshot.definitions was
    # never read at runtime. Ontology definitions are the first producer that makes it matter.
    definitions = definitions or snapshot.definitions

    tables = [r[0] for r in con.execute("SELECT object_id FROM semantic_object").fetchall()]
    # Grade SQL capability with FULL data access: clear every PII level the enrichment tagged,
    # so CLS does not refuse legitimate columns (e.g. CustomerID). Governance/RLS/CLS have their
    # own tests; a benchmark that denied enrichment-tagged PII would under-count every attempt.
    if grants is None:
        grants = GrantSet(frozenset(tables), pii_clearance=classified_levels(snapshot))
    else:
        # A GOVERNED arm. Every arm above this line grants everything by design, so nothing the
        # benchmark has ever measured exercised a narrowed answer end to end -- which is why the
        # disclosure work could ship four defects that unit tests passed and review caught. The
        # caller supplies the grants; this seam only stops assuming them.
        #
        # The objects are still the caller's to choose: a governed arm that granted no tables would
        # measure refusal, not narrowing, and the two are different signals.
        pass
    engine_grants = grants

    kit = build_components(settings, adapter, con, source_id=snapshot.source_id)

    verifier = None
    judge_client = None
    if verify or settings.verify:
        judge = None
        if settings.verify_judge:
            base, key = settings.verify_endpoint()
            # Its own client on purpose: the judge may point at a different endpoint and model
            # (verify_base_url / verify_model). That is why its cost has to be summed, not
            # assumed to land on the generator's counter.
            judge_client = LLMClient(settings.model_copy(update={
                "llm_base_url": base, "llm_api_key": key,
                "llm_model": settings.verify_model or settings.llm_model}))
            judge = SemanticJudge(judge_client)
        verifier = verifier_from(settings, judge)

    # Every client the engine actually uses, so "the run's cost" is the run's cost.
    client = RunCost(kit.client, judge_client)

    # The kit generates in the source's dialect (BIRD: SQLite), so nothing needs a
    # cross-dialect transpile the SQLite writer can't do (DuckDB YEAR()/EXTRACT -> strftime).
    agent = Agent(
        generator=kit.generator,
        synthesizer=kit.synthesizer,
        adapter=adapter,
        cache=TwoTierCache(L1Cache()),
        budget=Budget(wall_clock_s=120.0),
        candidates=candidates,
        corrector=kit.corrector,
        values=kit.values,
        selector=kit.selector if candidates > 1 else None,
        verifier=verifier,
        # M35, off by default. Without this the eval path could pay for the declaration -- the
        # generator asks for it from the same setting -- and never read it, which is precisely the
        # harness the withdrawal says a revival has to be measured through.
        guard_undefined_terms=settings.guard_undefined_terms,
        guard_fanout=settings.guard_fanout,
        # Both doors decline the same questions, or the eval measures a limit `ask` does not apply (M147).
        max_question_chars=settings.max_question_chars,
    )

    # k=12 measured +2.3 strict / +2.3 facts over k=6 (recall probe: k=12 -> 100% gold-table
    # coverage; k=6 left 48 cases, mostly big DBs, without their gold table). Tunable per source.
    k = settings.retrieval_k

    def ask(question: str, grants: GrantSet | None = None) -> AgentAnswer:
        # `grants` narrows this one question, as `Runtime.ask` resolves grants per identity on every
        # call; None keeps the engine's. It is for a caller outside this repo that scopes each
        # question differently (a benchmark harness granting only the tables annotated for that
        # question), since an engine is built once per database, not per question.
        # The answer cache keys on the grant fingerprint, so two scopes never share an answer.
        scope = engine_grants if grants is None else grants
        # Before retrieval, as `Runtime.ask` does: retrieval embeds the question (M147).
        if (declined := agent.decline_if_too_long(question)) is not None:
            return declined
        # EVERY grounding argument `Runtime.ask` passes, and for the same reasons. This call used
        # to omit `metrics`, `dimensions` and `snapshot`, which meant an eval measured a strictly
        # less-grounded engine than production:
        #
        #   * `metrics`/`dimensions` are what `apply_certified` APPENDS to the snapshot, so the
        #     certified meaning a human reviewed reached the model not at all. Measured on the
        #     Part 2 ablation's two arms: the grounded arm gained 5 metrics and 5 dimensions, and
        #     all ten were invisible through this door. An ablation scored here reported a false
        #     null -- "the semantic layer does not help" is indistinguishable from "the eval
        #     dropped the layer" (register M81).
        #   * `snapshot` lets retrieval re-render a card against the caller's column policy (M4);
        #     without it the unscoped card is served.
        #
        # The gap has now appeared in BOTH directions -- the ontology index and glossary once
        # reached this door and not the product's -- which is why the test that guards it compares
        # the two call sites rather than either one alone.
        # The snapshot as the product door hands it (`Runtime._served`): a scope whose row filters keep rows from
        # it is shown, and decides with, none of what enrichment read from those rows.
        # Every question asked through this door is graded, so none is shown a correction of its own question.
        shown = without_its_own_correction(filtered_scoped(snapshot, scope, shown=True), None, question)
        packet = retrieve(con, question, IDENTITY, _GrantAll(scope), embedder, k=k,
                          # Same Settings field the product door reads, not a second env
                          # lookup: MNEMIQ_CARD_STYLE resolves through Settings, which
                          # validates it, so `DDL` or a stray space cannot silently select
                          # the other form.
                          card_style=settings.card_style,
                          dialect=getattr(adapter, "dialect", None),
                          definitions=definitions, table_facts=shown.table_facts,
                          metrics=shown.metrics, dimensions=shown.dimensions,
                          columns=shown.columns, ontology_index=ontology_index,
                          snapshot=shown, grants=scope,
                          # Judged against the whole snapshot, as `Runtime._retrieve` judges them.
                          withheld=withheld_from(snapshot, scope),
                          corrections_min_similarity=settings.corrections_min_similarity)
        # The product door's fit, from the same kit: an eval must measure the prompt `ask` sends.
        packet = kit.fitter.fit(packet, shown, scope)
        return agent.answer(packet, filtered_scoped(snapshot, scope), scope, IDENTITY)

    return ask, client

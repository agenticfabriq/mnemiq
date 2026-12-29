from __future__ import annotations

from mnemiq.adapters.duckdb_postgres import DuckDBPostgresAdapter
from mnemiq.config import Settings
from mnemiq.enrichment.enricher import LLMEnricher
from mnemiq.enrichment.pipeline import enrich_structural
from mnemiq.enrichment.semantic import enrich_semantic
from mnemiq.eval.engine import build_engine
from mnemiq.eval.golden import load_cases
from mnemiq.eval.harness import run_case
from mnemiq.eval.report import summarize
from mnemiq.execute.runner import DEFAULT_TIMEOUT_S
from mnemiq.feedback.commands import say_left_out, supplied
from mnemiq.llm.client import LLMClient
from mnemiq.semantic.values import harvest_values


# One spelling, read and written from the same constant. Two string literals is how a reader
# and a writer come to disagree about where the baseline lives.
TREND_PATH = "evals/trend.json"


def run_acme(settings: Settings, golden: str = "evals/acme.json",
             gate: bool = False, record: bool = False) -> int:
    """Run the ACME golden set once (enrichment ON) and print the report.

    --record appends the run to the accuracy trend; --gate additionally fails (exit 1) when
    accuracy regressed beyond tolerance versus the last recorded run (the evaluation loop).

    --gate also fails when it could not compare at all -- no baseline, or a trend store it
    could not read. Both used to pass, so the gate could not fail and did not, while the
    number it was guarding drifted sixteen points (M34).

    Refused in Superset mode, which opens no source connection of its own: this command reads MNEMIQ_PG_DSN itself
    rather than through `adapter_for`."""
    from mnemiq.superset.settings import refuse_a_direct_source

    refuse_a_direct_source(settings)
    if not settings.pg_dsn:
        print("set MNEMIQ_PG_DSN")
        return 1
    cases = load_cases(golden)
    # A case kept by `mnemiq feedback` says which source it is of. Asked of this one, it could be graded all the same.
    # By the ids the deployment gives them: a DSN says none.
    other = next((c for c in cases if c.db_id not in (None, settings.source_id)), None)
    if other is not None:
        print(f"{golden}: {other.id} is of source {other.db_id!r}, and this command reads MNEMIQ_PG_DSN as "
              f"{settings.source_id!r}. If they are one database, set MNEMIQ_SOURCE_ID to {other.db_id!r}; if not, `mnemiq "
              "sweep` runs a question file over any source")
        return 1
    from mnemiq.enrichment.certified import (
        apply_certified_set, fetch_certified_records, require_certified)
    from mnemiq.enrichment.dictionary import load_dictionary
    from mnemiq.enrichment.grounding import apply_dictionary, ground_codes
    from mnemiq.enrichment.pipeline import content_version
    from mnemiq.ontology.records import load_records

    adapter = DuckDBPostgresAdapter(settings.pg_dsn, local_only=settings.local_only)
    _snap = enrich_structural(adapter, settings.source_id)
    _dict = load_dictionary(settings.dictionary_path) if settings.dictionary_path else None
    _onto = load_records(settings.ontology_records_path) if settings.ontology_records_path else None
    _certified_set = fetch_certified_records(settings)
    require_certified(_certified_set, settings)
    # precedence: ontology < correlated < lookup < certified < dictionary. The dictionary is laid here too, as
    # `mnemiq enrich` lays it before the annotation, which drops a code a lookup named from a personal column
    # unless the operator gives it a meaning.
    _snap = ground_codes(adapter, _snap, dictionary=_dict, ontology=_onto)
    _snap, _protected = apply_certified_set(_snap, _certified_set)
    _snap = enrich_semantic(_snap, LLMEnricher(LLMClient(settings)), protected=_protected)
    if _dict:
        _snap = apply_dictionary(_snap, _dict)
        _snap.version = content_version(_snap)
    # The certified examples, as `mnemiq enrich` lays them. The corrections are not laid: these cases can be their questions.
    snapshot = supplied(settings, _snap, adapter, records=_certified_set.records, corrections=[],
                        harvested=lambda: harvest_values(adapter, _snap))
    say_left_out(snapshot)
    # Engine and gold queries are bounded on the server, as a served deployment's are (M152): DuckDB's
    # interrupt alone left the database running every query it gave up on. `run_case` already asks
    # both for DEFAULT_TIMEOUT_S's 30 s, so the bound enforces the limit it already sets.
    # One adapter for both, as before: two distinct ones switch on run_case's cross-engine probe,
    # which re-runs every candidate. The profiling above keeps `adapter`, which has no such limit,
    # and so does the value index build_engine builds (its scans have none either).
    serving = DuckDBPostgresAdapter(settings.pg_dsn, local_only=settings.local_only,
                                    statement_timeout_s=DEFAULT_TIMEOUT_S)
    ask, client = build_engine(snapshot, serving, settings, index_adapter=adapter)
    results = [run_case(c, ask, serving) for c in cases]
    report = summarize(results, tokens=client.total_tokens, llm_calls=client.calls)
    print(report.render())

    from mnemiq.eval.trend import (
        TrendUnavailable, gate_outcome, last_run, record_run, should_record,
    )

    store_error: str | None = None
    previous = None
    try:
        previous = last_run(settings.control_dsn, settings.source_id, path=TREND_PATH)
    except TrendUnavailable as exc:
        store_error = str(exc)
    # Compare BEFORE writing. `--gate` used to imply a write, and wrote first, so a regression
    # became the baseline it had just been rejected against -- one red build, then green
    # forever (M34).
    msg = gate_outcome(report, previous, store_error=store_error) if gate else None
    if should_record(record=record, gate=gate, gate_failed=msg is not None):
        record_run(settings.control_dsn, settings.source_id, report, path=TREND_PATH)
    if gate:
        # A gate that cannot compare FAILS. It used to pass, and passed for as long as no
        # baseline existed -- which was always, because nothing had ever written one.
        if msg:
            print(f"GATE FAILED: {msg}")
            return 1
        print("GATE PASSED: compared against the last recorded run")
    return 0

"""Measuring a batch of records: the same questions answered without and with them.

A records service can serve, beside its certified records, a batch of records it would certify --
a measurement feed. This answers one question set twice through the product path: once against the
certified records alone ("without"), once against the feed ("with"), and writes what each answer was,
cost and said, so the service can credit each record with the answers that used it.

**One enrichment.** Enrichment asks the model to describe every column, so two enrichments differ by
more than the records and would swamp a record's effect. The source is enriched once with no records;
each arm is a copy of that store with its feed's certified records laid on it by the function `enrich`
lays them with, and its index built. `enrich` lays them BEFORE describing, so there they also shape
the descriptions (a certified column is not re-described; a certified relationship informs the
foreign-key map the describer reads). Here neither arm's descriptions see any record: what the arms
differ by is the records alone, and a record's effect through the descriptions is not measured.

**The arms take turns.** Each question's answers alternate which arm goes first, so a model server's
warm-up and caching favour neither arm's seconds.

**The arms differ by the feed's extra records, or the run is refused.** Fetching records fails soft
by design: an unreachable feed serves what was cached, or nothing. A "with" arm that read no more than
the "without" arm would measure nothing and report it as no effect.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mnemiq.config import Settings, shown_url_setting
from mnemiq.contract import EvaluationCase, IdentityContext
from mnemiq.catalog import is_key_like, is_sensitive_name
from mnemiq.contract.semantic import PII_LEVELS, Job, Snapshot
from mnemiq.enrichment.certified import CertifiedSet, apply_certified_set, fetch_certified_records, stated_meaning
from mnemiq.enrichment.pipeline import content_version
from mnemiq.enrichment.semantic import drops_observed_codes, without_observed_codes
from mnemiq.eval.ablation import arm_settings
from mnemiq.eval.harness import run_case as harness_run_case
from mnemiq.semantic.values import (SENSITIVE_PII, clear_value_index, ensure_value_index, harvest_values,
                                    harvestable_columns, keyed_by_values, save_with_values)
from mnemiq.store.bootstrap import init_store
from mnemiq.store.snapshot_store import current_version, load_snapshot, save_snapshot

ENRICHED, WITHOUT, WITH = "enriched", "without", "with"

# Who every answer is asked as. Fixed across arms, as the model, data and questions are.
IDENTITY = IdentityContext(tenant_id="acme", principal_id="measurement", roles=["analyst"])


class MeasurementRefused(RuntimeError):
    """The run cannot measure what it was asked to: it says why, and writes no results."""


@dataclass
class MeasurementRun:
    """One measurement's results file: the run's details and, per arm, what each answer was."""

    model: str | None
    profile: str | None
    profile_version: str | None
    mode: str | None
    dialect: str | None
    engine_commit: str | None
    questions_sha256: str
    repeats: int
    arms: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {
            "version": 1,
            "model": self.model,
            "profile": self.profile,
            "profile_version": self.profile_version,
            "mode": self.mode,
            "dialect": self.dialect,
            "engine_commit": self.engine_commit,
            "questions_sha256": self.questions_sha256,
            "repeats": self.repeats,
            "arms": self.arms,
        }


def _refs(snapshot: Snapshot) -> set[tuple[str, str, str]]:
    return {(ref.object_type, ref.object_id, ref.version_hash) for ref in snapshot.certified_refs}


def _records(certified: CertifiedSet) -> set[tuple[str, str, str]]:
    return {(r.envelope.object_type, r.envelope.object_id, r.envelope.version) for r in certified.records}


def check_arms(without: Snapshot, with_: Snapshot, without_set: CertifiedSet, with_set: CertifiedSet) -> None:
    """Refuse unless the "with" arm differs from the "without" arm by the records its feed adds alone."""
    extra = _records(with_set) - _records(without_set)
    if not extra:
        raise MeasurementRefused(
            "the with feed adds nothing to the without feed: a feed that could not be read serves what "
            "was cached, so a batch would be measured as having no effect")
    added, dropped = _refs(with_) - _refs(without), _refs(without) - _refs(with_)
    if not added:
        raise MeasurementRefused("the with arm applied none of the records its feed adds")
    if stray := sorted(added - extra):
        raise MeasurementRefused(f"the with arm differs by records its feed does not add: {stray}")
    replaced = {(object_type, object_id) for object_type, object_id, _ in extra}
    if stray := sorted(ref for ref in dropped if (ref[0], ref[1]) not in replaced):
        raise MeasurementRefused(f"the with arm lacks records the without arm holds: {stray}")


def answer_once(runtime: Any, case: EvaluationCase, *, identity: IdentityContext = IDENTITY,
                run_case: Callable[..., Any] = harness_run_case) -> dict[str, Any]:
    """One answer to `case`: its outcome, seconds, the tokens it alone spent and its SQL."""
    def engine(question: str):
        return runtime.ask(question, identity)

    before = runtime.usage()
    result = run_case(case, engine, runtime.adapter)
    after = runtime.usage()
    return {
        "outcome": result.outcome.value,
        "seconds": round(result.ms / 1000, 3),
        "prompt_tokens": after.prompt_tokens - before.prompt_tokens,
        "completion_tokens": after.completion_tokens - before.completion_tokens,
        "sql": result.sql or None,
    }


def answer_in_turns(runtimes: dict[str, Any], cases: Sequence[EvaluationCase], repeats: int, *,
                    identity: IdentityContext = IDENTITY,
                    run_case: Callable[..., Any] = harness_run_case) -> dict[str, list[dict[str, Any]]]:
    """Each case answered `repeats` times in each arm, the arm that goes first alternating."""
    names = list(runtimes)
    answered: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
    turn = 0
    for case in cases:
        answers: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
        for _ in range(repeats):
            for name in names[turn % 2:] + names[:turn % 2]:
                answers[name].append(answer_once(runtimes[name], case, identity=identity, run_case=run_case))
            turn += 1
        for name in names:
            answered[name].append({"case_id": case.id, "answerable": case.answerable, "repeats": answers[name]})
    return answered


def run_details(runtime: Any) -> dict[str, str | None]:
    """What answered: the runtime's default profile, its version and model, and the mode a question is
    answered in when it names none. Read from the runtime, since a profile sets its own model."""
    loaded = (getattr(runtime, "profiles", None) or {}).get(getattr(runtime, "default_profile", None))
    router = getattr(runtime, "router", None)
    return {
        "profile": getattr(runtime, "default_profile", None) if loaded is not None else None,
        "profile_version": getattr(loaded, "version", None),
        "model": getattr(getattr(loaded, "settings", None), "llm_model", None),
        "mode": getattr(router, "default", None),
    }


def _build_runtime(settings: Settings) -> Any:
    from mnemiq.runtime import build_runtime

    return build_runtime(settings)


def _enrich(settings: Settings) -> int:
    from mnemiq.cli import _cmd_enrich

    return _cmd_enrich(settings)


def _build(settings: Settings) -> int:
    from mnemiq.cli import _cmd_build

    return _cmd_build(settings)


# What a harvest read, by column: that column's rows, and the record of what the enrichment time limit cut in its
# read, or None.
Harvest = dict[tuple[str, str], tuple[list[tuple[str, str, str]], Job | None]]


def _harvest(settings: Settings, snapshot: Snapshot) -> Harvest:
    """The values `mnemiq enrich` would harvest for each of `snapshot`'s columns, read as enrichment reads its source:
    through `cli._enrichment_source`, read-only, every statement under the enrichment time limit. Each column is read
    on its own, so a cut is recorded against the column whose statement it stopped, as `time_limit_job` records one."""
    from types import SimpleNamespace

    from mnemiq.cli import _enrichment_source
    from mnemiq.enrichment.deadline import time_limit_job

    _spec, source = _enrichment_source(settings)
    read: Harvest = {}
    try:
        for column in snapshot.columns:
            before = len(getattr(source, "timed_out", []))
            rows = harvest_values(source, snapshot.model_copy(update={"columns": [column]}))
            stopped = list(getattr(source, "timed_out", [])[before:])
            cut = time_limit_job(SimpleNamespace(timed_out=stopped, timeout_s=getattr(source, "timeout_s", None)),
                                 snapshot.source_id) if stopped else None
            read[(column.object_id, column.name)] = (rows, cut)
        return read
    finally:
        close = getattr(source, "close", None)
        if close is not None:
            close()


def _arm_values(settings: Settings, plain: Snapshot, plain_rows: list[tuple[str, str, str]], snapshot: Snapshot,
                harvest: Callable[[Settings, Snapshot], Harvest], reads: dict) -> tuple[list[tuple[str, str, str]], list]:
    """The values `mnemiq enrich` would hold for `snapshot`, one arm's, under its own classifications (M468), and the
    time limit's cuts among them. A column the plain snapshot harvested too is taken from enrichment's rows, so both
    arms read it from one reading of the source and differ by their records alone. A column the arm's records make
    harvestable, which the plain harvest skipped, is read from the source once a run: `reads` keeps each such
    column's reading (an empty one, and the cut of its own statement, included) for every arm that harvests it."""
    eligible = harvestable_columns(snapshot)
    rows = [row for row in plain_rows if (row[0], row[1]) in eligible]
    fresh = eligible - harvestable_columns(plain)
    unread = fresh - reads.keys()
    if unread:
        read = harvest(settings, snapshot.model_copy(update={
            "columns": [column for column in snapshot.columns if (column.object_id, column.name) in unread]}))
        for key in unread:
            reads[key] = read.get(key, ([], None))
    cuts = []
    for key in sorted(fresh):
        held, cut = reads[key]
        rows += held
        if cut is not None:
            cuts.append(cut)
    return rows, cuts


def _with_cuts(snapshot: Snapshot, cuts: list) -> Snapshot:
    """`snapshot` with `cuts` in its record of what the enrichment time limit cut: one job naming every one, the
    snapshot's own first, joined as `mnemiq enrich` joins its reads' cuts. Two cuts alike in words are two cuts."""
    if not cuts:
        return snapshot
    jobs = list(snapshot.jobs)
    named = [job for job in jobs if job.id == cuts[0].id]
    first = named[0] if named else cuts[0]
    details = [job.detail for job in (*named, *cuts) if job.detail]
    merged = first.model_copy(update={"detail": "; ".join(details) or None})
    return snapshot.model_copy(update={"jobs": [job for job in jobs if job.id != first.id] + [merged]})


# The largest vocabulary profiling gives a column its codes for (`profile_table`, `estimate_table`), as grounding keeps
# it too.
_CODE_MAX_DISTINCT = 25


def _could_hold_codes(column) -> bool:
    """Whether profiling could have given `column` observed codes: an estimated column (its histogram's), or one counted
    to a small vocabulary that is no key and no sensitive name. An annotation that took it for personal data or a
    measure dropped them, and nothing after rebuilds them."""
    if column.estimate is not None:
        return True
    counted, rows = column.distinct_count, column.row_count
    return (counted is not None and 0 < counted <= _CODE_MAX_DISTINCT and (rows is None or counted < rows)
            and not is_key_like(column.name) and not is_sensitive_name(column.name))


def _stated_levels(certified: CertifiedSet) -> dict[str, str]:
    """Each column's level as the overlay reads its records: the last record for a column is the one laid, its level
    only where it states one, and an unrecognised level read as the most sensitive."""
    last = {r.payload.id: r.payload for r in certified.records if r.envelope.object_type == "column"}
    return {cid: (payload.pii_level if payload.pii_level in PII_LEVELS else "pii")
            for cid, payload in last.items() if "pii_level" in stated_meaning(payload)}


def _unmeasurable(plain: Snapshot, snapshot: Snapshot, certified: CertifiedSet, protected) -> list[str]:
    """Why the arm `snapshot`, `certified` laid over `plain`, would not be what `mnemiq enrich` builds under the same
    records, a sentence each. Enrichment lays the records before the model's classification and the measurement after
    it, so the two differ where a record clears what the model classified: a lowering with no certifier, which the
    overlay refuses here and enrichment keeps, and a column cleared of personal data or a measure's type whose observed
    codes the plain annotation dropped, which enrichment keeps and this arm cannot rebuild."""
    held = {column.id: column.pii_level for column in snapshot.columns}
    reasons = []
    lowered = sorted(cid for cid, level in _stated_levels(certified).items()
                     if level not in SENSITIVE_PII and held.get(cid) in SENSITIVE_PII)
    if lowered:
        reasons.append(f"its records lower the personal-data level of {', '.join(lowered)} with no certifier, which "
                       "enrichment would keep and this arm, laid over the model's classification, refuses: name the "
                       "record's certifier, or measure without it")
    before = {column.id: column for column in plain.columns}
    erased = sorted(column.id for column in snapshot.columns
                    if (was := before.get(column.id)) is not None and "coded_values" not in protected.get(column.id, ())
                    and drops_observed_codes(was.pii_level, was.semantic_type)
                    and not drops_observed_codes(column.pii_level, column.semantic_type) and _could_hold_codes(was))
    if erased:
        reasons.append(f"its records clear {', '.join(erased)} of personal data or a measure's type, whose observed "
                       "codes the plain annotation dropped and enrichment under the records would keep: this arm cannot "
                       "rebuild them, so state them in the record, or measure without it")
    return reasons


def run_measurement(base: Settings, cases: Sequence[EvaluationCase], *, store_dir: Path, without_url: str,
                    with_url: str, authz_path: str, repeats: int = 3, questions_sha256: str = "",
                    source_id: str | None = None, identity: IdentityContext = IDENTITY,
                    enrich: Callable[[Settings], int] = _enrich, build: Callable[[Settings], int] = _build,
                    fetch: Callable[[Settings], CertifiedSet] = fetch_certified_records,
                    harvest: Callable[[Settings, Snapshot], Harvest] = _harvest,
                    runtime_factory: Callable[[Settings], Any] = _build_runtime,
                    run_case: Callable[..., Any] = harness_run_case) -> MeasurementRun:
    """Enrich once, lay each feed's records on a copy, check the arms differ by the feed's extra
    records alone, then answer every case `repeats` times in each arm."""
    if not authz_path:
        # With none, every answer is refused in both arms (`DenyAll`), and the batch reads as needed
        # by no question.
        raise MeasurementRefused("no access policy: every answer would be refused")
    # Read once, before an earlier run's stores are removed: a manifest is refused before anything is deleted, and
    # every arm reads this one reading, never a file edited part way through the run.
    base = base.pin_sources()
    store_dir.mkdir(parents=True, exist_ok=True)
    # A fresh run every time: a store or watermark left from an earlier run would let an arm answer
    # from that run's records (see `run_ablation`).
    for name in (ENRICHED, WITHOUT, WITH):
        for stale in (store_dir / f"{name}.duckdb", store_dir / f"{name}-verity-watermark.json"):
            stale.unlink(missing_ok=True)

    def settings_for(name: str, url: str | None) -> Settings:
        # Nothing a deployment shares reaches an arm. With a control database the runtime answers
        # from the version that database points at, not the arm's own store, and `build` publishes
        # each arm's snapshot to it; its cache would carry answers between arms. The answer log and
        # binding suggestions default to beside each arm's store, inside `store_dir`.
        return arm_settings(base, name=name, store_dir=store_dir, records_url=url, traces_url=None,
                            authz_path=authz_path).model_copy(update={
                                "control_dsn": None, "answer_log_path": None, "binding_suggestions_path": None})

    enriched = settings_for(ENRICHED, None)
    if enrich(enriched) != 0:
        raise MeasurementRefused("enrich failed; see the log above")
    if source_id is None:
        from mnemiq.adapters.resolve import source_spec

        source_id = source_spec(enriched).id
    con = init_store(enriched.store_path, local_only=enriched.local_only)
    version = current_version(con, source_id)
    if version is None:
        raise MeasurementRefused(f"enrich left no snapshot for {source_id!r}")
    plain = load_snapshot(con, version)
    # What enrichment harvested for it, the one reading every arm's shared columns are taken from. None through
    # Superset, which harvests nothing.
    plain_rows: list[tuple[str, str, str]] = []
    if not enriched.superset_mode:
        ensure_value_index(con)
        plain_rows = [tuple(row) for row in con.execute(
            "SELECT object_id, column_name, value_text FROM value_index WHERE source_id = ? "
            "AND generation IS NOT DISTINCT FROM ?", [source_id, plain.value_index_digest]).fetchall()]
    con.close()

    arms: dict[str, tuple[Settings, Snapshot, CertifiedSet]] = {}
    reads: dict = {}  # each column an arm's records make harvestable, read once a run (`_arm_values`)
    for name, url in ((WITHOUT, without_url), (WITH, with_url)):
        settings = settings_for(name, url)
        shutil.copyfile(enriched.store_path, settings.store_path)
        certified = fetch(settings)
        if not certified.available:
            # A feed that fails soft reads as empty: measured, the other arm's whole corpus would
            # count as the difference.
            raise MeasurementRefused(f"{name}: its records feed could not be read ({shown_url_setting(url)})")
        snapshot, protected = apply_certified_set(plain.model_copy(deep=True), certified)
        if reasons := _unmeasurable(plain, snapshot, certified, protected):
            # Measured, the arm would misstate the records: refused, saying why.
            raise MeasurementRefused(f"{name}: " + "; ".join(reasons))
        # A column the arm's records leave personal, or a measure, holds no observed code, as enrichment's annotation
        # leaves it; a code a record states stays (M468).
        snapshot.columns = [without_observed_codes(column, protected.get(column.id, ())) for column in snapshot.columns]
        snapshot.version = content_version(snapshot)
        # The arm saved with the values `mnemiq enrich` would hold under its records, as enrichment saves them (M468).
        # The copied index holds the plain snapshot's: a column this arm's records mark personal would keep its values
        # there, and reach this arm's writer, where enrichment would hold none.
        con = init_store(settings.store_path, local_only=settings.local_only)
        if settings.superset_mode:
            # As enrichment through Superset saves: nothing harvested, and nothing kept, the copy's index included.
            ensure_value_index(con)
            con.execute("BEGIN TRANSACTION")
            try:
                save_snapshot(con, snapshot)
                clear_value_index(con, snapshot.source_id)
                con.execute("COMMIT")
            except BaseException:
                con.execute("ROLLBACK")
                raise
        else:
            rows, cuts = _arm_values(settings, plain, plain_rows, snapshot, harvest, reads)
            snapshot = keyed_by_values(_with_cuts(snapshot, cuts), rows)
            save_with_values(con, snapshot, rows)
        con.close()
        if build(settings) != 0:
            raise MeasurementRefused(f"{name}: build failed; see the log above")
        arms[name] = (settings, snapshot, certified)
    check_arms(arms[WITHOUT][1], arms[WITH][1], arms[WITHOUT][2], arms[WITH][2])

    runtimes = {name: runtime_factory(settings) for name, (settings, _snapshot, _certified) in arms.items()}
    details = {name: run_details(runtime) for name, runtime in runtimes.items()}
    if details[WITHOUT] != details[WITH]:
        raise MeasurementRefused(f"the arms answer on different profiles, models or modes: {details}")
    answered = answer_in_turns(runtimes, cases, repeats, identity=identity, run_case=run_case)
    results = {
        name: {
            "records_url": shown_url_setting(settings.verity_records_url),  # a record: no user, password or key in it
            "certified_refs": sorted([list(ref) for ref in _refs(snapshot)]),
            "cases": answered[name],
        }
        for name, (settings, snapshot, _certified) in arms.items()
    }
    return MeasurementRun(**details[WITHOUT], dialect=getattr(runtimes[WITHOUT].adapter, "dialect", None),
                          engine_commit=base.engine_commit, questions_sha256=questions_sha256,
                          repeats=repeats, arms=results)

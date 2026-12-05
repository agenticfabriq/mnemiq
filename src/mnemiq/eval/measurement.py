"""Measuring a batch of records: the same questions answered without and with them.

A records service can serve, beside its certified records, a batch of records it would certify --
a measurement feed. This answers one question set twice through the product path: once against the
certified records alone ("without"), once against the feed ("with"), and writes what each answer was,
cost and said, so the service can credit each record with the answers that used it.

**One enrichment.** Enrichment asks the model to describe every column, so two enrichments differ by
more than the records and would swamp a record's effect. The source is enriched once with no records;
each arm is a copy of that store with its feed's certified records laid on it, as `enrich` lays them
(after the descriptions are written), and its index built.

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

from mnemiq.config import Settings
from mnemiq.contract import EvaluationCase, IdentityContext
from mnemiq.contract.semantic import Snapshot
from mnemiq.enrichment.certified import CertifiedSet, apply_certified_set, fetch_certified_records
from mnemiq.enrichment.pipeline import content_version
from mnemiq.eval.ablation import arm_settings
from mnemiq.eval.harness import run_case as harness_run_case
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


def answer_cases(runtime: Any, cases: Sequence[EvaluationCase], repeats: int, *,
                 identity: IdentityContext = IDENTITY,
                 run_case: Callable[..., Any] = harness_run_case) -> list[dict[str, Any]]:
    """Each case answered `repeats` times: its outcome, seconds, the tokens it spent and its SQL."""
    def engine(question: str):
        return runtime.ask(question, identity)

    answered = []
    for case in cases:
        answers = []
        for _ in range(repeats):
            before = runtime.usage()
            result = run_case(case, engine, runtime.adapter)
            after = runtime.usage()
            answers.append({
                "outcome": result.outcome.value,
                "seconds": round(result.ms / 1000, 3),
                "prompt_tokens": after.prompt_tokens - before.prompt_tokens,
                "completion_tokens": after.completion_tokens - before.completion_tokens,
                "sql": result.sql or None,
            })
        answered.append({"case_id": case.id, "answerable": case.answerable, "repeats": answers})
    return answered


def _build_runtime(settings: Settings) -> Any:
    from mnemiq.runtime import build_runtime

    return build_runtime(settings)


def _enrich(settings: Settings) -> int:
    from mnemiq.cli import _cmd_enrich

    return _cmd_enrich(settings)


def _build(settings: Settings) -> int:
    from mnemiq.cli import _cmd_build

    return _cmd_build(settings)


def run_measurement(base: Settings, cases: Sequence[EvaluationCase], *, store_dir: Path, without_url: str,
                    with_url: str, authz_path: str, repeats: int = 3, questions_sha256: str = "",
                    source_id: str | None = None, identity: IdentityContext = IDENTITY,
                    enrich: Callable[[Settings], int] = _enrich, build: Callable[[Settings], int] = _build,
                    fetch: Callable[[Settings], CertifiedSet] = fetch_certified_records,
                    runtime_factory: Callable[[Settings], Any] = _build_runtime,
                    run_case: Callable[..., Any] = harness_run_case) -> MeasurementRun:
    """Enrich once, lay each feed's records on a copy, check the arms differ by the feed's extra
    records alone, then answer every case `repeats` times in each arm."""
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
    con.close()

    arms: dict[str, tuple[Settings, Snapshot, CertifiedSet]] = {}
    for name, url in ((WITHOUT, without_url), (WITH, with_url)):
        settings = settings_for(name, url)
        shutil.copyfile(enriched.store_path, settings.store_path)
        certified = fetch(settings)
        if not certified.available:
            # A feed that fails soft reads as empty: measured, the other arm's whole corpus would
            # count as the difference.
            raise MeasurementRefused(f"{name}: its records feed could not be read ({url})")
        snapshot, _protected = apply_certified_set(plain.model_copy(deep=True), certified)
        snapshot.version = content_version(snapshot)
        con = init_store(settings.store_path, local_only=settings.local_only)
        save_snapshot(con, snapshot)
        con.close()
        if build(settings) != 0:
            raise MeasurementRefused(f"{name}: build failed; see the log above")
        arms[name] = (settings, snapshot, certified)
    check_arms(arms[WITHOUT][1], arms[WITH][1], arms[WITHOUT][2], arms[WITH][2])

    results: dict[str, dict[str, Any]] = {}
    dialect = None
    for name, (settings, snapshot, _certified) in arms.items():
        runtime = runtime_factory(settings)
        dialect = dialect or getattr(runtime.adapter, "dialect", None)
        results[name] = {
            "records_url": settings.verity_records_url,
            "certified_refs": sorted([list(ref) for ref in _refs(snapshot)]),
            "cases": answer_cases(runtime, cases, repeats, identity=identity, run_case=run_case),
        }
    return MeasurementRun(model=base.llm_model, profile=base.profiles_path, mode=base.default_mode,
                          dialect=dialect, engine_commit=base.engine_commit,
                          questions_sha256=questions_sha256, repeats=repeats, arms=results)

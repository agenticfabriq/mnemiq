"""`mnemiq enrich --add`: merge a run over some tables into the source's latest snapshot instead of replacing it.

A run is otherwise the whole truth: its snapshot replaces the last, so enriching a large schema a subset at a time kept
only the last subset. With `--add` the run's tables replace their earlier entries and every other table keeps its own,
descriptions included, which are the expensive part to redo.
"""
from __future__ import annotations

import dataclasses
import glob
import logging

from mnemiq.config import SourceSpec
from mnemiq.contract import Relationship, Snapshot
from mnemiq.contract.semantic import Job
from mnemiq.sql.fanout_check import PARTITIONS_JOB
from mnemiq.superset.settings import (
    EXACT,
    HARVESTED,
    NOT_HARVESTED,
    STATISTICS,
    SUPERSET_ORACLE_JOB,
    OracleSource,
    oracle_source,
    oracle_source_detail,
)

logger = logging.getLogger(__name__)

# Every Snapshot field and how a merge treats it. A field added to Snapshot later fails
# `test_every_snapshot_field_has_a_merge_rule` until it is given a rule here, so --add never keeps or drops it silently.
#   per_table      the run's entry for each object it holds or table it bound, the kept one for every other (by
#                  `object_id`; a view need not be bound as a table)
#   union          views: in the merge, as per_table with discovery done only if both runs' was; then discovered again
#                  over the union by the caller (`union_views`), since a run discovers views only within its subset
#   examples       a kept example survives only if it reads no table the run enriched again, its own included; then, of
#                  the model's, those whose table's card still says all it said (`with_questions_of_cards_kept`, by the
#                  caller); a person's own are laid again over the merge by the caller (`feedback.lay`), the corrections
#                  with them
#   jobs           a per-table job (`profile:*`, `facts:<t>`) goes with its table; source-level jobs are the run's,
#                  except the partitions and view-discovery jobs, which keep the weaker of the two runs', and the
#                  `superset:oracle` job, kept only where both runs carry it for one Oracle service and schema
#   run            the run's, since it applied the current records, certified set and ontology
#   relationships  re-derived over the union by the caller (`union_relationships`); here, a consistent interim
#   version        recomputed by the caller (`content_version`); `version_scheme` is stamped as the row is
#                  saved (`save_snapshot`); `value_index_digest` is recomputed by the caller from the values it
#                  harvests over the merged snapshot, before the version
#   made_from      the run's, or none where the earlier snapshot says none: it would vouch for tables this run did not read
MERGE_FIELDS: dict[str, str] = {
    "version": "version",
    "source_id": "run",
    "created_at": "run",
    "ontology_version": "run",
    "columns": "per_table",
    "views": "union",
    "dimensions": "run",
    "metrics": "run",
    "definitions": "run",
    "relationships": "relationships",
    "source_bindings": "per_table",
    "qualities": "per_table",
    "skills": "run",
    "jobs": "jobs",
    "compatibility_profiles": "run",
    "table_facts": "per_table",
    "examples": "examples",
    "corrections": "run",
    "certified_refs": "run",
    "version_scheme": "version",
    "value_index_digest": "version",
    "made_from": "made_from",
}
_PER_TABLE = tuple(field for field, rule in MERGE_FIELDS.items() if rule in ("per_table", "union"))
VIEWS_JOB = "discover:views"


# Jobs about the whole source: the run's, except the partitions and view-discovery jobs, which merge_run reconciles.
# Every other job whose id names a table after its kind (`profile:<t>`, `profile:<t>.<column>`, `profile:<t>:exact`,
# `facts:<t>`, `semantic:<t>`, and any kind added later) goes with that table, so a kept table keeps its record of what
# failed, which the closing report warns from (Codex's fourth review found `semantic:<t>` dropped).
_SOURCE_JOBS = frozenset({"infer:relationships", VIEWS_JOB, PARTITIONS_JOB, "superset:source", SUPERSET_ORACLE_JOB,
                          "enrich:time-limit"})


def _job_table(job: Job, known: set[str]) -> str | None:
    """The table a per-table job is about, or None for a job about the whole source. Matched against the known tables
    rather than split on a dot, because a table name can hold one: the longest table the id names after its kind."""
    if job.id in _SOURCE_JOBS or job.id.startswith("certified:") or ":" not in job.id:
        return None
    rest = job.id.split(":", 1)[1]
    matches = [t for t in known if rest == t or rest.startswith(f"{t}.") or rest.startswith(f"{t}:")]
    return max(matches, key=len) if matches else None


def _failure_entries(detail: str | None, known: set[str]) -> list[tuple[str | None, str]]:
    """The partitions job's detail as (table, entry) pairs. `enrich_structural` joins `<table>.<column>: <why>` entries
    with "; ", and a reason can itself hold "; ", so a piece that starts with no known table continues the one before."""
    entries: list[tuple[str | None, str]] = []
    for piece in (detail or "").split("; "):
        if not piece:
            continue
        owners = [t for t in known if piece.startswith(f"{t}.")]
        if owners or not entries:
            entries.append((max(owners, key=len) if owners else None, piece))
        else:
            table, text = entries[-1]
            entries[-1] = (table, f"{text}; {piece}")
    return entries


def _merged_oracle_source(kept: Job | None, run: Job | None) -> Job | None:
    """The `superset:oracle` job of a merged snapshot, or None. It vouches for every table the snapshot holds, so it is
    kept only where both runs carry it, finished, for one Oracle service and schema; values harvested where either run
    harvested them, and the profile statistics where either run profiled from statistics."""
    if kept is None or run is None or kept.status != "done" or run.status != "done":
        return None
    earlier, this = oracle_source(kept.detail), oracle_source(run.detail)
    if earlier is None or this is None or (earlier.service, earlier.schema) != (this.service, this.schema):
        return None
    merged = OracleSource(this.service, this.schema,
                          HARVESTED if HARVESTED in (earlier.values, this.values) else NOT_HARVESTED,
                          STATISTICS if STATISTICS in (earlier.profile, this.profile) else EXACT)
    return run.model_copy(update={"detail": oracle_source_detail(merged)})


def _merged_partitions(kept: Job | None, run: Job | None, run_tables: set[str], known: set[str]) -> Job | None:
    """One partitions job for the merged snapshot, the weaker of the two runs': a kept table's recorded failure goes once
    this run profiled the table again, any failure left makes it `partial` (the warning `enrich` prints names them),
    then `estimated` if either run had no partition facts, else `done`. The fan-out guard's auto setting counts all
    three as profiled (`partitions_profiled`)."""
    if kept is None and run is None:
        return None
    base = run if run is not None else kept
    kept_entries = [text for table, text in _failure_entries(kept.detail if kept else None, known)
                    if table not in run_tables]
    run_entries = [text for _table, text in _failure_entries(run.detail if run else None, known)]
    failures = kept_entries + run_entries
    statuses = {job.status for job in (kept, run) if job is not None}
    if failures:
        status = "partial"
    elif "estimated" in statuses:
        status = "estimated"
    else:
        status = "done"
    return base.model_copy(update={"status": status, "detail": "; ".join(failures)[:2000] or None})


def merge_run(kept: Snapshot, run: Snapshot) -> tuple[Snapshot, list[str]]:
    """`run`, a run over some of the source's tables, merged into `kept`, the source's latest snapshot. Returns the
    merged snapshot and the tables whose profile failed in this run but which `kept` still holds: those keep their
    earlier entries and job, so the caller warns about them rather than reporting them excluded."""
    from mnemiq.feedback.lay import unmarked_certified
    from mnemiq.semantic.withheld import reads

    run_tables = {b.object_id for b in run.source_bindings}
    kept_tables = {b.object_id for b in kept.source_bindings}
    run_profiled = {j.id[len("profile:"):] for j in run.jobs if j.kind == "profile" and j.id.startswith("profile:")}
    stay = kept_tables - run_tables
    kept_failed = sorted((run_profiled - run_tables) & kept_tables)
    known = kept_tables | run_tables | run_profiled

    update: dict[str, object] = {}
    for field in _PER_TABLE:
        replaced = run_tables | {entry.object_id for entry in getattr(run, field)}
        update[field] = ([entry for entry in getattr(kept, field) if entry.object_id not in replaced]
                         + list(getattr(run, field)))

    held = kept.examples
    if unmarked_certified(kept):  # so none that does not say whose it is, is kept
        held = [e for e in held if e.source]
    update["examples"] = [e for e in held if not reads(e) & run_tables] + list(run.examples)

    jobs: list[Job] = []
    for job in kept.jobs:
        table = _job_table(job, known)
        if table is not None and table in stay:
            jobs.append(job)
    for job in run.jobs:
        table = _job_table(job, known)
        if job.id in (PARTITIONS_JOB, VIEWS_JOB, SUPERSET_ORACLE_JOB) or (table is not None and table in stay):
            continue
        jobs.append(job)
    # View discovery is the run's over its subset only, so its `done` cannot vouch for a kept run whose discovery did
    # not complete: the view floor reads this job (`inventory_for`), and a `done` over a partial inventory lets a
    # row-filtered view through. Done only when both were; the caller then discovers again over the union.
    discoveries = [next((j for j in snap.jobs if j.id == VIEWS_JOB), None) for snap in (kept, run)]
    if any(j is not None for j in discoveries):
        both = all(j is not None and j.status == "done" for j in discoveries)
        base = next(j for j in reversed(discoveries) if j is not None)
        jobs.append(base.model_copy(update={"status": "done" if both else "failed",
                                            "detail": None if both else "a run's view discovery did not complete"}))
    partitions = _merged_partitions(next((j for j in kept.jobs if j.id == PARTITIONS_JOB), None),
                                    next((j for j in run.jobs if j.id == PARTITIONS_JOB), None), run_tables, known)
    if partitions is not None:
        jobs.append(partitions)
    oracle = _merged_oracle_source(next((j for j in kept.jobs if j.id == SUPERSET_ORACLE_JOB), None),
                                   next((j for j in run.jobs if j.id == SUPERSET_ORACLE_JOB), None))
    if oracle is not None:
        jobs.append(oracle)
    update["jobs"] = jobs

    # An interim the caller replaces with joins re-derived over the union: the kept joins among tables that stay, and
    # the run's own.
    update["relationships"] = ([r for r in kept.relationships if r.from_ in stay and r.to in stay]
                               + list(run.relationships))
    if not kept.made_from:
        update["made_from"] = []
    return run.model_copy(update=update, deep=True), kept_failed


def estimated_tables(snapshot: Snapshot) -> frozenset[str]:
    """The tables profiled from the source's statistics, each as its own run recorded it (`profile:<t>` done with detail
    "estimated"), never by the current run's `exact_tables`: a table kept from an exact run stays measured."""
    return frozenset(j.id.removeprefix("profile:") for j in snapshot.jobs
                     if j.kind == "profile" and j.status == "done" and j.detail == "estimated")


def union_spec(spec: SourceSpec, snapshot: Snapshot) -> SourceSpec:
    """`spec` scoped to every table `snapshot` binds. Each name is escaped, because the manifest's `tables` are matched
    as patterns: a table named `a[1]` would otherwise also match `a1`."""
    return dataclasses.replace(spec, tables=tuple(glob.escape(t) for t in
                                                  sorted(b.object_id for b in snapshot.source_bindings)))


def union_relationships(union_adapter, snapshot: Snapshot, *,
                        harvest_values: bool) -> tuple[list[Relationship], Job]:
    """The joins of the merged snapshot's tables, read again through `union_adapter`, which the caller scopes to them
    (`union_spec`): declared keys from the source, and inference among the tables profiled exactly, as
    `enrich_structural` reads them for one run. Returns the relationships and the `infer:relationships` job."""
    from mnemiq.catalog import introspect
    from mnemiq.enrichment.joins import build_relationships
    from mnemiq.enrichment.pipeline import _listed
    from mnemiq.enrichment.profiling import unharvested

    profiled = {j.id.removeprefix("profile:") for j in snapshot.jobs if j.kind == "profile" and j.status == "done"}
    failures: list[str] = []
    try:
        catalog = [t for t in introspect(union_adapter) if t.name in profiled]
        relationships = build_relationships(union_adapter, catalog, **unharvested(harvest_values), failures=failures,
                                            estimated=estimated_tables(snapshot))
        status = "partial" if failures else "done"
    except Exception as exc:  # noqa: BLE001 -- as the run's own join pass: a failure costs the joins, not the snapshot
        logger.warning("the joins across the merged tables could not be read (%s); none are kept",
                       type(exc).__name__)
        relationships, status = [], "failed"
    return relationships, Job(id="infer:relationships", source_id=snapshot.source_id, kind="join", status=status,
                              detail=_listed(failures))


def with_questions_of_cards_kept(snapshot: Snapshot, kept: Snapshot, ran: Snapshot) -> Snapshot:
    """--add: `snapshot`, the merged one with its joins and overlays final, without the model's examples whose table's
    card no longer says all it said when they were written: `ran`'s for one this run wrote, `kept`'s for another.

    Such a question was written from that card whole and can name or quote anything on it, and who may be shown it is
    read from the snapshot (`semantic.retrieval.examples_shown`). That holds only of what the snapshot still says. What
    a merge can take off a card, or change, is a join (dropped at the source, or the pass that reads joins failed), a
    code's name (its column found personal since), a certified meaning. A card that says more, as a later batch's join
    and the names it gives make it, says what it said.
    An example dropped costs what a later run writes again; one a person certified stays, as its words were chosen."""
    if all(example.source for example in snapshot.examples):
        return snapshot
    from mnemiq.semantic.cards import card_says

    now, before, this_run = card_says(snapshot), card_says(kept), card_says(ran)
    fresh = {(example.object_id, example.question, example.sql) for example in ran.examples}

    def still_said(example) -> bool:
        written = this_run if (example.object_id, example.question, example.sql) in fresh else before
        return example.object_id in written and written[example.object_id] <= now.get(example.object_id, set())

    examples = [example for example in snapshot.examples if example.source or still_said(example)]
    return snapshot if len(examples) == len(snapshot.examples) else snapshot.model_copy(update={"examples": examples})


def views_spec(spec: SourceSpec, kept: Snapshot, snapshot: Snapshot) -> SourceSpec:
    """`spec` scoped for discovering views again under --add: every table `snapshot` binds, every view either snapshot
    already knows (a view need not be bound as a table), and the current manifest's own patterns, so the views this run
    would have discovered alone are discovered too. A manifest with no `tables` means the whole source, and stays so:
    narrowed to known names, a view no earlier run saw would drop out of a discovery then recorded done."""
    if not spec.tables:
        return spec
    known_views = sorted({v.object_id for v in kept.views} | {v.object_id for v in snapshot.views})
    names = [*union_spec(spec, snapshot).tables, *(glob.escape(v) for v in known_views), *spec.tables]
    return dataclasses.replace(spec, tables=tuple(dict.fromkeys(names)))


def union_views(views_adapter, kept: Snapshot, snapshot: Snapshot) -> tuple[list, Job]:
    """The views of the merged snapshot, discovered again through `views_adapter` (`views_spec`), and the
    `discover:views` job. Failed when the source does not answer, as `enrich_structural` records it, and failed too while
    the kept snapshot's own discovery never completed: that run's scope is not recorded, so a fresh discovery over the
    union cannot know it covered those views, and the view floor must keep refusing until a run without --add does."""
    from mnemiq.contract.semantic import ViewDefinition

    try:
        views = [ViewDefinition(object_id=name, definition=body, dialect=dialect)
                 for name, body, dialect in views_adapter.view_definitions()]
        status, detail = "done", None
    except Exception as exc:  # noqa: BLE001 -- as enrich_structural: no answer leaves the inventory unavailable
        logger.warning("the views across the merged tables could not be read (%s)", type(exc).__name__)
        views, status = [], "failed"
        detail = f"the source did not answer when its views were read ({type(exc).__name__}): enrich again"
    kept_job = next((j for j in kept.jobs if j.id == VIEWS_JOB), None)
    if status == "done" and (kept_job is None or kept_job.status != "done"):
        status, detail = "failed", ("an earlier run's view discovery did not complete and its scope is not recorded: "
                                    "enrich without --add to discover the views again")
    return views, Job(id=VIEWS_JOB, source_id=snapshot.source_id, kind="discover", status=status, detail=detail)


def _laid_by(entry, payload) -> bool:
    """Whether `entry` is what laying `payload` put in a list: the same id where the type has one (a dimension whose
    level was unrecognised is laid as a copy with the strictest level, so equality would miss it), else equal."""
    if hasattr(payload, "id") and hasattr(entry, "id"):
        return entry.id == payload.id
    return entry == payload


def reapply_overlays(snapshot: Snapshot, certified, dictionary, *, metrics=None, dialect: str = "duckdb") -> Snapshot:
    """--add: the certified set and the operator's dictionary laid again over the merged snapshot. A run lays them over
    its own subset only (`apply_certified_set`, `apply_dictionary`), so a column kept from an earlier run would miss a
    classification certified since (a personal dimension over it, which gates value harvesting), and the join pass,
    which reads joins again over the union, has dropped the certified joins. What the run's laying appended (the
    certified standalone records and `certified:*` jobs) is taken out first, since laying appends rather than replaces.
    Precedence stays as one run's: certified, then the dictionary, the operator's final override. The operator's metrics
    file (`metrics`, an `ImportedSemantics`) is laid after the certified set, as in one run: what an earlier run laid
    of it is taken out first by id, so it is held once.

    The levels are final only now, so what enrichment read is settled again (`settle_observed_values`): a kept column
    may be personal only since this laying, and a name `ground_across_subsets` read may be from a personal column."""
    from mnemiq.enrichment.certified import _STANDALONE, apply_certified_set
    from mnemiq.enrichment.grounding import apply_dictionary
    from mnemiq.enrichment.observed import settle_observed_values

    payloads: dict[str, list] = {}
    for record in certified.records:
        payloads.setdefault(record.envelope.object_type, []).append(record.payload)
    update: dict[str, object] = {
        attr: [entry for entry in getattr(snapshot, attr)
               if not any(_laid_by(entry, p) for p in payloads.get(object_type, []))]
        for object_type, attr in _STANDALONE.items() if payloads.get(object_type)
    }
    update["jobs"] = [j for j in snapshot.jobs if not j.id.startswith("certified:")]
    if metrics is not None:
        for attr, items in (("metrics", metrics.metrics), ("dimensions", metrics.dimensions),
                            ("relationships", metrics.relationships)):
            ids = {item.id for item in items}
            update[attr] = [entry for entry in update.get(attr, getattr(snapshot, attr)) if entry.id not in ids]
    laid, stated = apply_certified_set(snapshot.model_copy(update=update, deep=True), certified)
    if metrics is not None:
        from mnemiq.enrichment.metrics_file import apply_metrics_file

        laid = apply_metrics_file(laid, metrics, dialect=dialect)
    if dictionary:
        laid = apply_dictionary(laid, dictionary)
    return settle_observed_values(laid, stated)


def ground_across_subsets(adapter, snapshot: Snapshot) -> Snapshot:
    """Every key column's codes read again across the joins of the merged tables, as one run over them reads them; every
    other column's codes stay as its own run read them.

    Profiling leaves a key's values unread, so all the codes a run gives a key column are the ones lookup grounding
    names across its joins (`ground_from_lookup`). They depend on every join the column has, which no subset's run may
    have seen: a run whose scope left out the key's other end harvested its values, identifiers; one that saw some of
    its joins named its codes from those; and a join the source has dropped since named codes nothing names now. So they
    are replaced, never merged with what the column holds, and each says which column its name was read from, whatever
    an earlier engine stored. The certified set and the dictionary, which outrank a lookup, are laid after
    (`reapply_overlays`), the mark of what a record stated with them.

    Where the source does not answer such a read across a recorded join, nothing is known to have changed: the names the
    key holds from that label column stay, and the meanings the operator gave. Nothing else does: no identifier a run
    read without seeing the key, no name that cannot say where it is from, and none whose join the merged snapshot does
    not record, since whose rows a name is from is worked out from the joins (`semantic.withheld.lookup_sources`). A
    table the last run read again holds what that run read, so its keys have no earlier names to keep.

    A column that is a key no more, the source having dropped the declared join that alone told it, loses the names a
    lookup gave it and keeps the rest: a join a record lays for it after must not be taken for the one they were read
    across.

    A kept table's profile is not read again, so a column can still end otherwise than in one run. For one, that column:
    one run would read its values as any other column's. For another, a key its own run counted no values of, or more
    than a vocabulary has: it is not counted again, so it names no codes though it may have few by now.

    No other column is grounded again: correlated grounding reads the codes a column holds, those a lookup created
    included, so a second pass over a run's columns would not end as the first did (Codex's fifth review of --add)."""
    from mnemiq.catalog import is_key_like
    from mnemiq.enrichment.grounding import LOOKUP, ground_from_lookup, is_nameless, read_values

    keys = {(relationship.from_, key.left) for relationship in snapshot.relationships for key in relationship.join_keys}
    try:  # and those of a join the merged snapshot could not record
        keys |= {(table, column) for table, column, _to, _to_column, _cid in adapter.foreign_keys()}
    except Exception as exc:  # noqa: BLE001 -- as profiling's own read: a key is then known by its join or name
        logger.warning("the declared keys could not be read for the merged tables (%s)", type(exc).__name__)

    unread: set[tuple[str, str]] = set()
    named = ground_from_lookup(adapter, snapshot, unread)
    unanswered = {column for column, _label in unread}

    def codes(col) -> list:
        given = read_values(named[col.id], LOOKUP) if col.id in named else {}
        if col.id not in unanswered:
            return list(given.values())
        held = {value.code: value for value in col.coded_values
                if value.source == "dictionary" or (col.id, value.read_from) in unread}
        if any(value.read_from for value in held.values()):
            # Another join's names for the key are not the ones it holds. Its codes with none are the dictionary's.
            given = {code: value for code, value in given.items() if is_nameless(value)}
        return list({**given, **held}.values())

    def read_again(col):
        if (col.object_id, col.name) not in keys and not is_key_like(col.name):
            return col.model_copy(update={"coded_values": [v for v in col.coded_values if v.source != LOOKUP]})
        return col.model_copy(update={"coded_values": codes(col), "certified_fields": col.certified_fields and [
            field for field in col.certified_fields if field != "coded_values"]})

    return snapshot.model_copy(update={"columns": [read_again(col) for col in snapshot.columns]}, deep=True)

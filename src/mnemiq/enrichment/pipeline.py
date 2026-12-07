from __future__ import annotations

import hashlib
import json
import logging
from datetime import UTC, datetime
from fnmatch import fnmatchcase

from mnemiq.adapters.scoped import TablesNotFound
from mnemiq.catalog import introspect
from mnemiq.adapters.base import QueryTimedOut
from mnemiq.contract import CodedValue, Column, Job, Snapshot, SourceBinding, ViewDefinition
from mnemiq.enrichment.joins import build_relationships
from mnemiq.enrichment.profiling import FAILED, profile_table, unharvested
from mnemiq.enrichment.statistics import estimate_table, prefetch_dictionary
from mnemiq.sql.fanout_check import PARTITIONS_JOB
from mnemiq.superset.settings import (
    EXACT,
    HARVESTED,
    NOT_HARVESTED,
    SERVED_JOBS,
    STATISTICS,
    SUPERSET_ORACLE_JOB,
    SUPERSET_SOURCE_JOB,
    OracleSource,
    oracle_source_detail,
)

logger = logging.getLogger(__name__)


# Column fields hashed only when set, so a snapshot written before they existed keeps its version.
_HASHED_WHEN_SET = ("estimate", "declared_unique", "comment", "certified_fields")
# A comment the database holds is cut to this, after the prompt screen (`sanitize`): it rides on cards and prompts.
COMMENT_LIMIT = 300


def _column_content(column: Column) -> dict:
    dumped = column.model_dump(by_alias=True)
    for field in _HASHED_WHEN_SET:
        if dumped[field] is None:
            del dumped[field]
    return dumped


def _binding_content(binding: SourceBinding) -> dict:
    dumped = binding.model_dump(by_alias=True)
    if dumped.get("comment") is None:
        dumped.pop("comment", None)  # a snapshot taken before comments existed keeps its version
    return dumped


def _with_comments(adapter, columns: list[Column], bindings: list[SourceBinding]):
    """`columns` and `bindings` with the source's comments, where the adapter reads them (`comments`, Oracle's): read
    once for the tables enriched, screened for prompts and cut to `COMMENT_LIMIT`. A failed read costs the comments
    only, and is logged."""
    if not callable(getattr(adapter, "comments", None)) or not bindings:
        return columns, bindings
    from mnemiq.enrichment.prompts import sanitize

    try:
        tables, cols = adapter.comments([b.object_id for b in bindings])
    except Exception as exc:  # noqa: BLE001 -- documentation, never a reason to lose the profile
        logger.warning("the source's comments could not be read (%s); none are kept", exc)
        return columns, bindings

    def clean(text):
        return (sanitize(text, limit=COMMENT_LIMIT) or None) if text else None

    columns = [c.model_copy(update={"comment": clean(cols.get((c.object_id, c.name)))})
               if (c.object_id, c.name) in cols else c for c in columns]
    bindings = [b.model_copy(update={"comment": clean(tables.get(b.object_id))}) if b.object_id in tables else b
                for b in bindings]
    return columns, bindings


def content_version(snapshot: Snapshot) -> str:
    """Hash what the snapshot asserts, not when it was built.

    Covers the observed codes -- and, after semantic enrichment, the descriptions and code
    meanings -- so a shifted vocabulary invalidates downstream caches. Excludes created_at
    and jobs: those are run bookkeeping, not content -- except the two job STATUSES that decide
    behaviour at ask time, `discover:views` and `profile:partitions`, folded in below.

    The ontology vocabulary lives outside the columns (a column carries only its scheme id/label
    via `code_scheme`, never the concepts), so `ontology_version` -- the merged local+certified
    OntologyRecords version -- is folded in too, when present. That closes the gap where a changed
    governed scheme (an edited concept label, an added code) that does not rebind any column would
    otherwise reuse a stale enrichment. Included only when set, so non-ontology snapshots keep the
    exact same version they had before this field existed.
    """
    body: dict = {
        "source_id": snapshot.source_id,
        "columns": [_column_content(c) for c in snapshot.columns],
        # In the order they arrive, which is content: a reader such as `join_path` keeps the first of two declarations
        # it treats as one join, so the order can decide what the SQL names. A full certified pull and an incremental
        # one may then key the same relationships twice, which costs a cache miss, never an answer.
        "relationships": [r.model_dump(by_alias=True) for r in snapshot.relationships],
        "source_bindings": [_binding_content(b) for b in snapshot.source_bindings],
    }
    # Included only when present, so every snapshot taken before views were discovered keeps
    # the exact version it had -- the same rule `ontology_version` follows.
    if snapshot.views:
        body["views"] = [v.model_dump(by_alias=True) for v in snapshot.views]
    # The `discover:views` STATUS, though `jobs` as a whole is excluded above. It stopped being
    # bookkeeping when `inventory_for` began reading it: it now decides whether a granted view is
    # governed or refused, and a governance input that does not move the version does not reach a
    # running replica. Measured, a source with no views: `done` and `failed` hash IDENTICALLY, so
    # `reload_if_stale` never swaps between them. Both directions bite -- a replica keeps
    # `available=True` after discovery starts failing, and worse, one holding `failed` keeps
    # refusing every view query after the operator repairs the source, because the repaired
    # snapshot hashes the same. Only this one status, and only when set, so a snapshot that
    # predates the job keeps the exact version it had.
    discovery = next((j.status for j in snapshot.jobs if j.id == "discover:views"), None)
    if discovery is not None:
        body["views_discovery"] = discovery
    # The `profile:partitions` STATUS, for the same reason: under the fan-out guard's auto setting
    # it decides whether the guard runs (`guard_on`). A source with no two-valued column
    # re-enriches to IDENTICAL columns, so without this the re-enriched snapshot hashed like the
    # one it replaces -- `reload_if_stale` never swapped it in, auto stayed off, and answers cached
    # unguarded kept being served. Only when set, so a snapshot predating the job keeps its version.
    partitions = next((j.status for j in snapshot.jobs if j.id == PARTITIONS_JOB), None)
    if partitions is not None:
        body["partitions_profiling"] = partitions
    # The `superset:source` job's DETAIL, the Superset database and schema the snapshot was read
    # from, for the same reason: a server in Superset mode serves the snapshot only where it names
    # that server's own database and schema, so two snapshots alike but for it are not the same
    # snapshot. Only when set, so a snapshot read any other way keeps its version.
    # Every such job, in order, each with its status: Superset mode checks every one (`superset_source_refusal`), and
    # serves a snapshot whose jobs are done and refuses one where a job failed or two disagree.
    superset_source = [[j.detail, j.status] for j in snapshot.jobs if j.id == SUPERSET_SOURCE_JOB]
    if superset_source:
        body["superset_source"] = superset_source
    # The `superset:oracle` job's DETAIL, the Oracle service and schema a snapshot enriched for Superset mode was read
    # from, with its values and profile words, for the same reason; and the store keys a snapshot by its version, so a
    # run for Superset mode would otherwise be stored as the run without it that it repeats. Only when set.
    superset_oracle = [[j.detail, j.status] for j in snapshot.jobs if j.id == SUPERSET_ORACLE_JOB]
    if superset_oracle:
        body["superset_oracle"] = superset_oracle
    if snapshot.ontology_version:
        body["ontology_version"] = snapshot.ontology_version
    # The metrics, always, an empty set included: the metric step answers from them, and a replica swaps only when the
    # version moves, so a changed formula or filter, a new metric, or a certified metric whose `upstream_access_rules`
    # has turned true (which the step must stop offering) would otherwise never reach it. Always, unlike views and the
    # ontology version: an empty set hashed as the earlier engine hashed every snapshot would reuse a legacy key, and a
    # replica holding a legacy row with metrics under it would load those back. That moves every snapshot's version once.
    # With each metric goes whether it is certified, never its record version: the offer withholds a certified metric no
    # marker clears and offers an imported one; the certified refs themselves stay out, as provenance
    # (`test_certified_provenance_refs`). So do the definitions of the dimensions a metric reads, since the offer
    # resolves their expressions from the snapshot. Each in id order: a full certified pull keeps the response's order
    # and an incremental one sorts, and the same metrics are the same version.
    from mnemiq.semantic.measures import certified_metric_ids
    from mnemiq.superset.harvested import snapshot_objects

    certified = certified_metric_ids(snapshot)
    body["metrics"] = [m.model_dump(by_alias=True) | {"certified": m.id in certified}
                       for m in sorted(snapshot.metrics, key=lambda m: m.id)]
    read = {d for m in snapshot.metrics for d in m.compatible_dimensions}
    body["metric_dimensions"] = [d.model_dump(by_alias=True)
                                 for d in sorted(snapshot.dimensions, key=lambda d: d.id) if d.id in read]
    # The names whose harvested values may be withheld (`snapshot_objects`), spelled exactly: they include the tables
    # examples read and table facts name, which nothing above covers, and a new spelling changes what may be shown.
    body["objects"] = sorted(snapshot_objects(snapshot))
    payload = json.dumps(body, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def profile_outcome(snapshot: Snapshot) -> tuple[str, str]:
    """What the profile jobs say about whether this snapshot describes the source at all.

    `enrich_structural` is fail-soft per table: one that will not profile is logged and EXCLUDED,
    so a single bad table never sinks a run. That is right, and it records the outcome honestly as
    `Job(id="profile:<table>", status="failed")`.

    **M59 was overstated when filed, and the correction sharpens it.** I wrote that nothing read
    those statuses; `_cmd_enrich` already ended with a WARNING naming the excluded tables, and had
    before this. What no one did was ACT on them -- the run exited 0 and saved the snapshot
    whatever they said. So the all-failed case printed "the semantic model is INCOMPLETE", which
    is a wild understatement for "describes nothing", and then persisted it. When every table failed, the run returned a snapshot with zero columns
    and exited 0, and the engine then answered "I don't know about any tables" when the truth was
    "I could not read them". Measured on Oracle, where a read-only transaction refused every table
    at once (M60); reachable on any adapter, and by a second route -- a manifest naming a schema
    that does not exist profiles nothing and looks identically empty.

    FIVE outcomes, not a threshold. A bare count would collapse the ones that matter most:

      empty     no profile job at all -- an empty source, OR a schema name matching nothing,
                which introspects to zero tables and so never reaches a profile at all.
      complete  every table profiled.
      partial   some failed. The model is smaller than the database and the caller should know.
      unread    at least one table, and EVERY one failed. The snapshot describes nothing, and it
                is not evidence that there is nothing to describe.
      unmeasured  every table profiled, but some COLUMN could not be measured. The model has all
                its tables and one of them carries a column with no statistics -- which in the
                snapshot is indistinguishable from a column whose TYPE cannot be counted, a normal
                and permanent state needing no action. Distinct from `partial` because nothing is
                missing from the model; what is missing is knowledge about something in it
                (**M73**).

    `discover:views` earned its third state for this same reason: "no views" and "could not ask"
    must not share a value. This is that distinction one level up, over the whole model.
    """
    profiles = [j for j in snapshot.jobs if j.kind == "profile"]
    if not profiles:
        return ("empty", "the source reported no tables to profile")
    failed = [j for j in profiles if j.status == "failed"]
    # Columns that failed to MEASURE, which is a different fact from a table that failed to
    # profile and is reported separately for that reason. Their tables are present and their other
    # columns carry real statistics; what is missing is the counts for these columns, which the
    # snapshot otherwise renders as `None` -- exactly what an unaggregatable TYPE renders as.
    unmeasured = [j for j in snapshot.jobs
                  if j.kind == "profile:column" and j.status == "failed"]
    # The CAUSE, from the job rather than from the log of a run that may be long over. Naming the
    # column says which measurement is missing; naming the cause is what tells an operator whether
    # it is worth retrying, and it was the half of this finding a first pass left in logging.
    causes = ", ".join(sorted(
        f"{j.id.split(':', 1)[1]} ({j.detail})" if j.detail else j.id.split(":", 1)[1]
        for j in unmeasured))
    if not failed:
        if unmeasured:
            return ("unmeasured", (
                f"all {len(profiles)} table(s) profiled, but {len(unmeasured)} column(s) could "
                f"not be measured and carry no counts: {causes}. That is NOT the same as a "
                "column whose type cannot be counted, which looks identical in the snapshot -- "
                "these failed for a cause unrelated to the column"))
        return ("complete", f"all {len(profiles)} table(s) profiled")
    if len(failed) == len(profiles):
        return ("unread", (
            f"every one of the {len(profiles)} table(s) failed to profile, so this snapshot "
            "describes nothing -- which is NOT evidence that the source is empty. The per-table "
            "reasons were logged above; the usual causes are a connection that cannot read the "
            "schema, or a schema name that matches nothing"))
    return ("partial", (
        f"{len(failed)} of {len(profiles)} table(s) failed to profile and are EXCLUDED from the "
        f"model: {', '.join(sorted(j.id.split(':', 1)[1] for j in failed))}. The engine will "
        "answer as though those tables do not exist"
        # Reported alongside rather than instead: a run can lose whole tables AND fail to measure
        # columns of the tables it kept, and naming only the larger problem hides the smaller one
        # in the run where it is most likely to matter.
        + (f". A further {len(unmeasured)} column(s) of the surviving tables could not be "
           f"measured and carry no counts: {causes}" if unmeasured else "")))


def partition_warning(snapshot: Snapshot) -> str | None:
    """What `enrich` must say when a partition query failed, or None. A failed query leaves its
    column without partition facts, so the fan-out guard refuses that table's current-row joins at
    ask time -- and the refusal cannot say why. Said whatever this run's setting: the guard reads
    its own setting when the snapshot is asked, and auto counts a partial job as profiled."""
    partial = next((j for j in snapshot.jobs if j.id == PARTITIONS_JOB and j.status == "partial"),
                   None)
    if partial is None:
        return None
    return (f"WARNING: partition profiling failed for: {partial.detail}. Wherever the fan-out "
            "guard is on, it will refuse current-row SCD joins on these tables until a re-enrich "
            "succeeds")


def _listed(items: list[str], shown: int = 10) -> str | None:
    """`items` for a job's detail: the first `shown`, then how many more. None when there are none."""
    if not items:
        return None
    more = f"; and {len(items) - shown} more" if len(items) > shown else ""
    return "; ".join(items[:shown]) + more


def _exactly_profiled(catalog: list, statistics: tuple[str, ...] | None, source_id: str) -> set[str] | None:
    """The tables statistics mode profiles exactly, or None when it is off (every table is). Each pattern must name a
    table: a typo would otherwise estimate the table the operator meant to count exactly."""
    if statistics is None:
        return None
    return exact_table_names([t.name for t in catalog], statistics, source_id)


def exact_table_names(names: list[str], statistics: tuple[str, ...], source_id: str) -> set[str]:
    """The names among `names` that `"exact_tables"` (`statistics`) matches, raising `TablesNotFound` for a pattern that
    matches none: one reading for enrich and its size check."""
    patterns = [(raw, raw.casefold()) for raw in statistics]
    missing = [raw for raw, p in patterns if not any(fnmatchcase(n.casefold(), p) for n in names)]
    if missing:
        raise TablesNotFound(
            f"source {source_id!r}: \"exact_tables\" names no table it enriches: {', '.join(missing)} -- check the "
            "names (matched without regard to case; * and ? are patterns)")
    return {n for n in names if any(fnmatchcase(n.casefold(), p) for _raw, p in patterns)}


def _database_charset(adapter) -> str | None:
    """The source's character set, or None when it cannot be read: then no code is decoded from a histogram."""
    try:
        return adapter.database_charset()
    except Exception as exc:
        logger.warning("could not read the database character set, so no code is read from a histogram endpoint "
                       "without text: %s", exc)
        return None


def _estimated_columns(adapter, table, key_columns: set[str] | None, harvest_values: bool,
                       charset: str | None) -> list[Column]:
    """`table`'s columns from the source's dictionary. Without values harvested no histogram is read, so no codes."""
    estimates = estimate_table(adapter, table, key_columns=key_columns, code_max_distinct=25 if harvest_values else 0,
                               charset=charset)
    return [
        Column(id=f"{table.name}.{col.name}", object_id=table.name, name=col.name, data_type=col.data_type,
               coded_values=[CodedValue(code=code) for code in e.codes],
               estimate=e.estimate, declared_unique=e.declared_unique)
        for col, e in zip(table.columns, estimates, strict=True)
    ]


# Reads what the `superset:oracle` job records of the connection enrichment reads Oracle through: the service it reached
# and the schema its unqualified names resolve in, as the session itself reports them.
ORACLE_BINDING_SQL = ("SELECT SYS_CONTEXT('USERENV', 'SERVICE_NAME'), SYS_CONTEXT('USERENV', 'CURRENT_SCHEMA') "
                      "FROM DUAL")


def oracle_binding(adapter) -> tuple[str, str]:
    """The service and current schema of the Oracle session `adapter` reads through, as the session reports them, for
    the `superset:oracle` job. Raises ValueError unless the answer is one row of two texts, neither empty."""
    rows = adapter.execute(ORACLE_BINDING_SQL)
    if not (len(rows) == 1 and len(rows[0]) == 2 and all(isinstance(value, str) and value for value in rows[0])):
        raise ValueError("the Oracle session did not report a service and current schema")
    service, schema = rows[0]
    return service, schema


def enrich_structural(adapter, source_id: str, *, harvest_values: bool = True,
                      superset_source: tuple[int, str] | None = None,
                      superset_oracle: tuple[str, str] | None = None,
                      statistics: tuple[str, ...] | None = None) -> Snapshot:
    """The no-LLM enrichment pass: discover, profile, infer joins.

    Produces a Snapshot stating what the source *contains*. What any of it *means* is
    left to semantic enrichment, which fills in the blanks this pass leaves behind.

    With `harvest_values` False, profiling reads each column's counts and none of its values,
    so no column carries `coded_values`. `superset_source`, the Superset database id and schema
    the adapter reads, records them as the `superset:source` job a server in Superset mode looks
    for; it is given only where no value is harvested, which the job says. `superset_oracle`, the
    service and schema of the Oracle session the adapter reads (`oracle_binding`), records them as
    the `superset:oracle` job instead, a snapshot enriched directly from Oracle for Superset mode,
    with whether values were harvested and how the tables were profiled. Not both.

    `statistics` set is statistics mode (the manifest's `"profile": "statistics"`): each table is described from the
    source's dictionary (`estimate_table`), reading none of its rows, except the tables its patterns name (the
    manifest's `"exact_tables"`, matched without regard to case), which are profiled exactly. A pattern naming no table
    raises `TablesNotFound` before any is read. An estimated table's columns carry `estimate` and `declared_unique` and
    no exact counts, its job says `estimated`, and no join is inferred to or from it, since checking one reads rows; its
    declared foreign keys are kept. None: every table exactly, as before.
    """
    if superset_source is not None and harvest_values:
        raise ValueError("a snapshot enriched through Superset harvests no values: pass "
                         "harvest_values=False with superset_source")
    if superset_source is not None and superset_oracle is not None:
        raise ValueError("a snapshot is enriched through Superset or directly from Oracle for it, not both")
    catalog = introspect(adapter)
    exact = _exactly_profiled(catalog, statistics, source_id)
    estimated = frozenset(t.name for t in catalog if exact is not None and t.name not in exact)
    charset = _database_charset(adapter) if estimated and harvest_values else None
    columns: list[Column] = []
    source_bindings: list[SourceBinding] = []
    jobs: list[Job] = []
    partition_failures: list[str] = []

    # Declared-FK child columns are keys, not coded vocabularies -- even when their names
    # (CDSCode, ID) don't match the naming gate. Fail-soft: no catalog FKs -> the gate stands.
    fk_children: dict[str, set[str]] = {}
    try:
        for from_table, from_col, _to_table, _to_col, _cid in adapter.foreign_keys():
            fk_children.setdefault(from_table, set()).add(from_col)
    except Exception:
        fk_children = {}

    # The estimated tables' dictionary, read at once where the adapter can (a handful of statements for 600 tables).
    dictionary = prefetch_dictionary(adapter, [t for t in catalog if t.name in estimated], fk_children,
                                     25 if harvest_values else 0)
    # Statistics mode's exact tables whose exact read reached the statement time limit: each keeps its dictionary
    # estimate instead of being lost, and is estimated from here on, so nothing after this pass reads it.
    fell_back: set[str] = set()
    for table in catalog:
        failure: str | None = None
        try:
            if table.name not in estimated:
                try:
                    stats = {
                        s.column: s
                        for s in profile_table(adapter, table, key_columns=fk_children.get(table.name),
                                               **unharvested(harvest_values))
                    }
                except QueryTimedOut:
                    if exact is None:
                        raise  # exact mode: the table is excluded below, and its job says why
                    fell_back.add(table.name)
                    if charset is None and harvest_values:
                        charset = _database_charset(adapter)
            if table.name in estimated or table.name in fell_back:
                # From the dictionary, reading no row; nothing measured, so nothing below to record.
                stats = {}
                table_columns = _estimated_columns(dictionary, table, fk_children.get(table.name), harvest_values,
                                                   charset)
            else:
                table_columns = [
                    Column(
                        id=f"{table.name}.{col.name}",
                        object_id=table.name,
                        name=col.name,
                        data_type=col.data_type,
                        # codes now, meanings later
                        coded_values=[
                            CodedValue(code=str(value))
                            for value, _count in (stats[col.name].top_k if col.name in stats else [])
                        ],
                        row_count=stats[col.name].row_count if col.name in stats else None,
                        distinct_count=stats[col.name].distinct_count if col.name in stats else None,
                        null_count=stats[col.name].null_count if col.name in stats else None,
                        unique_within=stats[col.name].unique_within if col.name in stats else None,
                    )
                    for col in table.columns
                ]
            # A column that FAILED to measure is recorded as its own job, and the TABLE's job
            # stays `done` deliberately (**M73**). Two reasons it is not a table-level status:
            # the table really was profiled and its other columns carry real statistics, and
            # `status == "done"` is the allowlist below that decides whether the columns are kept
            # at all -- inventing a third status here would silently DROP every column of a
            # partially measured table, which is a worse failure than the one being fixed.
            #
            # `kind` is deliberately not "profile": `profile_outcome` and `_cmd_enrich` both
            # filter on that exact string to count TABLES, and a column job landing in that count
            # would report a table that does not exist.
            partition_failures += [f"{table.name}.{st.column}: {st.partition_failure}"
                                   for st in stats.values() if st.partition_failure]
            unmeasured = [st for st in stats.values() if st.measurement == FAILED]
            for st in unmeasured:
                jobs.append(Job(id=f"profile:{table.name}.{st.column}", source_id=source_id,
                                kind="profile:column", status="failed", detail=st.failure))
            status = "done"
        except Exception as exc:
            # fail-soft: one bad table never sinks the run. It contributes nothing --
            # a half-profiled table would silently poison the version hash. But do NOT swallow
            # it silently: log loudly so a systematic failure (e.g. a missing driver dep that
            # sinks EVERY table of a given column type) is visible, not a quiet 93% data loss.
            logger.warning("profile failed for table %r; EXCLUDED from the model: %s",
                           table.name, exc)
            table_columns, status = [], "failed"
            if isinstance(exc, QueryTimedOut):
                failure = f"its profile reached the statement time limit ({exc})"

        if status == "done":
            columns.extend(table_columns)
            source_bindings.append(
                SourceBinding(
                    id=f"sb:{table.name}",
                    source_id=source_id,
                    object_id=table.name,
                    source_object=table.name,
                    binding_type="table",
                )
            )
        is_estimated = table.name in estimated or table.name in fell_back
        jobs.append(
            Job(id=f"profile:{table.name}", source_id=source_id, kind="profile", status=status,
                detail="estimated" if is_estimated and status == "done" else failure)
        )
        if table.name in fell_back:
            # Not kind "profile", which counts tables: this records why an exact table is estimated.
            jobs.append(Job(id=f"profile:{table.name}:exact", source_id=source_id, kind="profile:exact",
                            status="failed", detail="its exact read reached the statement time limit; profiled from "
                                                    "the dictionary instead"))
    estimated = estimated | frozenset(fell_back)
    # Only the tables that profiled can join: one left out has no join to offer the model, and checking a candidate
    # against it would read it again, a table whose read may just have reached the time limit (Codex's review of #276).
    profiled = {j.id.removeprefix("profile:") for j in jobs if j.kind == "profile" and j.status == "done"}

    # A candidate whose check could not run is skipped, and recorded here as well as logged: a
    # warning alone left an incomplete inference looking like a complete one on the snapshot.
    inference_failures: list[str] = []
    try:
        relationships = build_relationships(adapter, [t for t in catalog if t.name in profiled],
                                            **unharvested(harvest_values), failures=inference_failures,
                                            estimated=estimated)
        status = "partial" if inference_failures else "done"
    except Exception:
        relationships, status = [], "failed"
    jobs.append(Job(id="infer:relationships", source_id=source_id, kind="join", status=status,
                    detail=_listed(inference_failures)))

    # A view is the one object the snapshot cannot describe from its columns: the rows it
    # returns are defined by SQL the source holds. Fail-soft like the FK read -- a source that
    # will not answer leaves `views` empty, and an empty list means "none known", which the
    # governance layer must treat as "cannot reason about", never as "there are none" (M27).
    try:
        views = [
            ViewDefinition(object_id=name, definition=body, dialect=dialect)
            for name, body, dialect in adapter.view_definitions()
        ]
        status = "done"
    except Exception:
        views, status = [], "failed"
    jobs.append(Job(id="discover:views", source_id=source_id, kind="discover", status=status))
    # Per-partition key uniqueness ran inside `profile_table`, fail-soft per column. Recorded as
    # its own job because "profiled, found none" and "never profiled" carry the same facts, and
    # the fan-out guard's auto setting must tell them apart (`guard_on`). `partial` when a
    # partition query failed, each failed column in the detail: that column simply has no
    # partition facts, so only its table's current-row joins refuse -- visibly. Counting the whole
    # snapshot unprofiled instead would leave every other table's sums unguarded. A table that
    # failed outright is not in the model at all. Not kind "profile": that string counts tables.
    # In statistics mode with no table profiled exactly there are no partition facts at all: `estimated`, which the
    # guard's auto setting counts as profiled, reading declared keys and estimates instead (`fanout_check.key_facts`).
    jobs.append(Job(id=PARTITIONS_JOB, source_id=source_id, kind="profile:partitions",
                    status="estimated" if exact is not None and not exact
                    else "partial" if partition_failures else "done",
                    detail="; ".join(partition_failures)[:2000] or None))
    if superset_source is not None:
        database_id, schema = superset_source
        jobs.append(Job(id=SUPERSET_SOURCE_JOB, source_id=source_id, kind="superset", status="done",
                        detail=json.dumps({"database_id": database_id, "schema": schema,
                                           "backend": SERVED_JOBS[SUPERSET_SOURCE_JOB].backend,
                                           "values": NOT_HARVESTED})))
    if superset_oracle is not None:
        service, schema = superset_oracle
        source = OracleSource(service, schema, HARVESTED if harvest_values else NOT_HARVESTED,
                              EXACT if statistics is None else STATISTICS)
        jobs.append(Job(id=SUPERSET_ORACLE_JOB, source_id=source_id, kind="superset", status="done",
                        detail=oracle_source_detail(source)))

    columns, source_bindings = _with_comments(adapter, columns, source_bindings)
    snapshot = Snapshot(
        version="",
        source_id=source_id,
        created_at=datetime.now(UTC).isoformat(),
        columns=columns,
        views=views,
        source_bindings=source_bindings,
        relationships=relationships,
        jobs=jobs,
    )
    snapshot.version = content_version(snapshot)
    return snapshot

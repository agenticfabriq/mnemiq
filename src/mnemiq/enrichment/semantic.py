from __future__ import annotations

from collections.abc import Collection, Mapping

from mnemiq.contract import Column, Job, Snapshot
from mnemiq.enrichment.enricher import Enricher
from mnemiq.enrichment.pipeline import content_version
from mnemiq.enrichment.prompts import ColumnFacts
from mnemiq.enrichment.proposals import ColumnAnnotation

_SENSITIVE = {"pii", "phi"}
# What the model writes on a column (`_annotated`): a column whose certified record states all three is owed nothing.
_MODEL_WRITES = frozenset({"description", "semantic_type", "pii_level"})
# How many of the columns a table's job names, after which it counts the rest.
_NAMED_AT_MOST = 20
# A measurement is not a controlled vocabulary. A small sample makes one look like the other,
# and "0.7 means the value 0.7" is noise that would compete with real signal in the index.
_MEASURES = {"ratio", "amount", "count"}


def _facts(
    columns: list[Column], fk_map: dict[tuple[str, str], str] | None = None
) -> list[ColumnFacts]:
    # Only what the snapshot actually knows; absent counts stay absent -- a fabricated
    # zero would poison a closed-world prompt.
    fk_map = fk_map or {}
    return [
        ColumnFacts(
            name=c.name,
            data_type=c.data_type or "unknown",
            codes=[cv.code for cv in c.coded_values],
            row_count=c.row_count,
            distinct_count=c.distinct_count,
            null_count=c.null_count,
            foreign_key=fk_map.get((c.object_id, c.name)),
            estimated_rows=c.estimate.rows if c.estimate else None,
            estimated_distinct=c.estimate.distinct if c.estimate else None,
            estimated_nulls=c.estimate.nulls if c.estimate else None,
            comment=c.comment,
        )
        for c in columns
    ]


def drops_observed_codes(level: str | None, kind: str | None, kept: Collection[str] = frozenset()) -> bool:
    """Whether a column left with `level` and `kind` loses its observed codes: personal data, whose observed values ARE
    that data, or a measure, whose observed values are samples, not a vocabulary. Codes a certified record states
    (`coded_values` in `kept`) are a person's vocabulary, not observed values, and stay."""
    return "coded_values" not in kept and (level in _SENSITIVE or kind in _MEASURES)


def without_observed_codes(column: Column, kept: Collection[str] = frozenset()) -> Column:
    """`column`, its observed codes dropped where its level or type says so (`drops_observed_codes`)."""
    if drops_observed_codes(column.pii_level, column.semantic_type, kept) and column.coded_values:
        return column.model_copy(update={"coded_values": []})
    return column


def _annotated(column: Column, annotation: ColumnAnnotation, kept: Collection[str] = frozenset()) -> Column:
    """A new Column carrying the annotation. Grounded coded_values win; the LLM only adds
    description/semantic_type/pii_level -- it no longer proposes code meanings (those are
    grounded from data or the operator dictionary in ground_codes, or left bare).

    A field in `kept`, one a certified record states, stays as the column holds it, and the model writes only the
    others."""
    written: dict[str, object] = {field: getattr(annotation, field)
                                  for field in ("description", "semantic_type", "pii_level") if field not in kept}
    # The level and type the column is left with, whoever wrote them, decide whether its observed values stay.
    level = written.get("pii_level", column.pii_level)
    kind = written.get("semantic_type", column.semantic_type)
    if drops_observed_codes(level, kind, kept):
        # pii/phi: the column holds personal data, which its name may not have given away. Its
        #   observed values ARE that personal data -- drop them rather than carry real people in
        #   the snapshot. Profiling is the first line of defense (catalog.py).
        # measures: the observed values are samples, not a vocabulary.
        # Codes a certified record states are a person's vocabulary, not observed values, and stay.
        written["coded_values"] = []
    # Otherwise grounded meanings and their provenance are preserved; annotation.code_meanings is ignored.

    # The fields a certified record stated (`certified_fields`) name what the column holds: every one written here is
    # the model's now, so it is no longer named.
    certified = (None if column.certified_fields is None
                 else [field for field in column.certified_fields if field not in written])
    return column.model_copy(update={**written, "certified_fields": certified})


def enrich_semantic(
    snapshot: Snapshot, enricher: Enricher, protected: Mapping[str, Collection[str]] | None = None,
    retriever=None, concurrency: int = 1,
) -> Snapshot:
    """The only LLM phase: give the structural facts their business meaning.

    The enricher proposes; this function decides. Annotations are merged onto a *copy* of the
    snapshot -- structural facts (types, codes, relationships) are annotated, never
    overwritten -- and the result is re-versioned.

    `protected` maps a column's id to the meaning fields a certified record states for it, as
    `apply_certified_set` returns them. Those fields are the record's and the model never writes
    them; every other field of the column is the model's, as on a column with no record.

    `concurrency` above 1 asks an enricher that can (`annotate_tables`) for every table's chunks at
    once, that many at a time (`enrich_concurrency`); the merge below is the same, in table order.
    """
    if protected is None:
        protected = {}
    elif not isinstance(protected, Mapping):
        # A set of column ids once meant "leave each column whole"; read as fields it would keep nothing.
        raise TypeError("protected maps a column id to the meaning fields its certified record states "
                        "(apply_certified_set returns it), not a set of column ids")
    by_table: dict[str, list[Column]] = {}
    for column in snapshot.columns:
        by_table.setdefault(column.object_id, []).append(column)

    # (from_table, from_col) -> "to_table.to_col", so the enricher describes FK columns right
    fk_map: dict[tuple[str, str], str] = {}
    for rel in snapshot.relationships:
        for jk in rel.join_keys:
            fk_map[(rel.from_, jk.left)] = f"{rel.to}.{jk.right}"

    annotated: dict[str, Column] = {}
    jobs: list[Job] = []
    requests: list[tuple[str, list, str]] = []
    for table, columns in by_table.items():
        grounding = ""
        if retriever is not None:
            try:
                grounding = retriever.grounding_for(table, columns)
            except Exception:
                grounding = ""  # degrade-to-local: grounding is optional, never fatal
        requests.append((table, _facts(columns, fk_map), grounding))

    for (table, columns), (annotation, failed_call) in zip(by_table.items(),
                                                           _annotated_tables(enricher, requests, concurrency)):

        if annotation is None or not annotation.columns:
            # The cause on the job (M112): an undescribed table used to be a bare `failed` that
            # nothing read, so a run that described none of the wide tables read as a success.
            jobs.append(
                Job(
                    id=f"semantic:{table}",
                    source_id=snapshot.source_id,
                    kind="semantic",
                    status="failed",
                    detail=failed_call or "; ".join(annotation.failures if annotation else [])
                    or "no column was described",
                )
            )
            continue

        by_name = {a.name: a for a in annotation.columns}
        for column in columns:
            if column.name in by_name:
                # Certified meaning is authoritative for each field a record states; the model writes the rest.
                annotated[column.id] = _annotated(column, by_name[column.name], protected.get(column.id, ()))
        # Done, but possibly only partly: a chunk can fail, or the model can skip columns it was
        # asked about. A column is owed what the model writes and no certified record states
        # (`_MODEL_WRITES`); one whose record states all of it is owed nothing. Descriptions are
        # counted from what LANDED -- the model's description on a column no certified record
        # describes -- so a proposal with a blank description is not counted; a column whose
        # record states other fields only (its business names, say) is asked for its description
        # as any other. A column whose record states its description still owes the rest, its
        # pii_level above all, which `build_access_policy` reads: one the model gave no answer for
        # is named. The job says how much and why, as `detail` on a done job.
        owed = [c for c in columns if not _MODEL_WRITES <= set(protected.get(c.id, ()))]
        askable = [c for c in owed if "description" not in protected.get(c.id, ())]
        landed = sum(1 for c in askable if c.id in annotated and annotated[c.id].description)
        unanswered = [c.name for c in owed if "description" in protected.get(c.id, ()) and c.id not in annotated]
        shortfall = []
        if landed < len(askable):
            shortfall.append(f"{landed} of {len(askable)} columns described")
        if unanswered:
            named = ", ".join(unanswered[:_NAMED_AT_MOST])
            more = f" and {len(unanswered) - _NAMED_AT_MOST} more" if len(unanswered) > _NAMED_AT_MOST else ""
            shortfall.append(f"the model gave no answer for {len(unanswered)} column(s) whose description a "
                             f"certified record states, leaving what the record does not state (a pii_level or "
                             f"semantic_type) unset: {named}{more}")
        partial = "; ".join([*shortfall, *annotation.failures]) if shortfall else None
        jobs.append(
            Job(
                id=f"semantic:{table}",
                source_id=snapshot.source_id,
                kind="semantic",
                status="done",
                detail=partial,
            )
        )

    enriched = snapshot.model_copy(
        update={
            # A column the model gave no answer for (skipped, or its table failed) is left with the level and type
            # the profile and its records gave it, and loses its observed codes where those say so, as an answered
            # column does: a record's personal level is not undone by the model's silence.
            "columns": [annotated.get(c.id) or without_observed_codes(c, protected.get(c.id, ()))
                        for c in snapshot.columns],
            "jobs": [*snapshot.jobs, *jobs],
        },
        deep=True,
    )
    enriched.version = content_version(enriched)
    return enriched


def _annotated_tables(enricher: Enricher, requests: list[tuple[str, list, str]],
                      concurrency: int) -> list[tuple[object, str]]:
    """(annotation, why the call failed) per request. In parallel through `annotate_tables` where the enricher has it
    and `concurrency` is above 1; otherwise one `annotate` per table, as before, each failing alone: a rate-limit costs
    a table, not the run. The type only: a provider's exception text can carry hosts and keys, and the job outlives
    the run."""
    if concurrency > 1 and callable(getattr(enricher, "annotate_tables", None)):
        try:
            return [(a, "") for a in enricher.annotate_tables(requests, concurrency=concurrency)]
        except Exception as exc:  # noqa: BLE001 -- each chunk already fails alone; this is the pool itself failing
            return [(None, f"the call failed: {type(exc).__name__}")] * len(requests)
    out: list[tuple[object, str]] = []
    for table, facts, grounding in requests:
        try:
            out.append((enricher.annotate(table, facts, grounding), ""))
        except Exception as exc:  # noqa: BLE001 -- fail-soft per table, as above
            out.append((None, f"the call failed: {type(exc).__name__}"))
    return out


def semantic_warnings(snapshot: Snapshot) -> list[str]:
    """What `mnemiq enrich` says about semantic enrichment that fell short (M112): tables left
    with no description, and tables only partly described, each with its cause."""
    def name(job: Job) -> str:
        return job.id.removeprefix("semantic:")

    failed = [f"{name(j)} ({j.detail})" if j.detail else name(j)
              for j in snapshot.jobs if j.kind == "semantic" and j.status == "failed"]
    partial = [f"{name(j)} ({j.detail})"
               for j in snapshot.jobs if j.kind == "semantic" and j.status == "done" and j.detail]
    lines = []
    if failed:
        lines.append(f"WARNING: {len(failed)} table(s) got NO column descriptions -- semantic "
                     f"enrichment failed: {', '.join(sorted(failed))}")
    if partial:
        lines.append(f"WARNING: {len(partial)} table(s) were only PARTLY described: "
                     f"{', '.join(sorted(partial))}")
    return lines
